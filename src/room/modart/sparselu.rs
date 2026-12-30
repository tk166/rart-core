//! 稀疏 LU（Apple Sparse / Spark，在 Accelerate 里）—— SSM 线性求解的正式实现。
//!
//! # 为什么换掉稠密 LU
//!
//! `[实测]` SSM（7234 阶、密度 1.6e-4）：
//!
//! | 方案 | 内存 | 每次求解 | 备注 |
//! |---|---|---|---|
//! | 稠密 `dgetrf`/`dgetrs` | **419 MB** | 21 ms | ARPACK 一轮 ~200 次 ⇒ 4 s |
//! | **Apple Sparse LU** | **0.4 MB** | **0.08 ms** | fill-in 4.3× |
//!
//! ⇒ 省 **969 倍**内存、快 **263 倍**。而且它是**系统的**，
//! 不需要像 ARPACK 那样自编（`[实测]` `SparseFactorLU_Double` /
//! `SparseSolveOpaque_Double` 都在 Accelerate 主框架里可用）。
//!
//! # 为什么不用 GPU
//!
//! `[实测]` 两条 GPU 路线都不可行（见 §19.6 的讨论）：
//!
//! 1. **迭代法（ILU+GMRES）当 ARPACK 的 OP**：能收敛、极点与直接法**完全一致**
//!    （相对差 0.00e+00），但**比直接法慢**（69 ms vs 20 ms）——
//!    因为每次 OP 调用要迭代几十步，而直接法一次回代只要 0.08 ms。
//!    ⇒ 稀疏 LU 本身就是这个问题的**最优解**，GPU 没有优势。
//! 2. GPU 上的稀疏直接分解（cuSPARSE/rocSPARSE 式）在 Metal 上没有现成实现。
//!
//! # 布局必须与 SDK 一致
//!
//! `SparseMatrix_Double` 等是 **C 结构体**，Rust 侧要按值传递就必须逐字节对齐。
//! 手抄布局会随 SDK 漂移，且错了的表现是**静默算错**。
//! ⇒ `build.rs` 用 `clang` 从 SDK 头文件生成 `sizeof`/`offsetof`
//! （见 `OUT_DIR/sparse_layout.rs`）。
//!
//! # 不透明结构怎么处理
//!
//! `SparseOpaqueFactorization_Double` 的字段是私有的（Apple 明确说不要访问）。
//! 本模块把它当成**固定大小的字节块**（大小由 SDK 给出），
//! 只按值传出/接收，从不读内部字段 —— 这与 C 侧用法一致。

use crate::Result;
use crate::bundle::Csr;
use std::os::raw::{c_int, c_long};

fn usize_to_c_long(val: usize, what: &str) -> Result<c_long> {
    c_long::try_from(val).map_err(|_| {
        format!("{what}={val} 超出当前平台 C long 范围（最大 {}）", c_long::MAX)
    })
}

fn usize_to_c_int(val: usize, what: &str) -> Result<c_int> {
    c_int::try_from(val).map_err(|_| {
        format!("{what}={val} 超出当前平台 C int 范围（最大 {}）", c_int::MAX)
    })
}

fn i64_to_c_long(val: i64, what: &str) -> Result<c_long> {
    if val < 0 {
        return Err(format!("{what}={val} 不能为负"));
    }
    c_long::try_from(val).map_err(|_| {
        format!("{what}={val} 超出当前平台 C long 范围（最大 {}）", c_long::MAX)
    })
}

// 布局常量由 build.rs 从 SDK 生成
// C shim 通过官方头文件直接构造 Apple Sparse 结构体，无需在 Rust 侧复制结构体偏移量。


mod ffi {
    use std::os::raw::{c_double, c_int, c_long, c_void};

    extern "C" {
        /// 建 LU 分解。返回 0 成功；`out_status` 是 Apple 的 `SparseStatus_t`。
        pub fn sa_sparse_lu_create(
            n: c_long,
            column_starts: *const c_long,
            row_indices: *const c_int,
            values: *const c_double,
            factor_type: c_int,
            out_status: *mut c_long,
            out_handle: *mut *mut c_void,
        ) -> c_int;

        /// 解 `A x = b`。
        pub fn sa_sparse_lu_solve(
            handle: *mut c_void, n: c_long,
            b: *const c_double, x: *mut c_double,
        ) -> c_int;

        pub fn sa_sparse_lu_destroy(handle: *mut c_void);
    }
}

/// Apple Sparse 的分解类型（`SparseFactorization_t`）。
///
/// # 版本生命周期（`[实测]`，详见 `doc/NOTE_apple_sparse_lu_lifecycle.md`）
///
/// | 类型 | 值 | 最早可用 | 支持非对称 | 备注 |
/// |---|---|---|---|---|
/// | `Cholesky` / `LDLT` 族 | 0–4 | **macOS 10.13** | ❌ **仅对称** | 我们的 SSM 非对称，用不了 |
/// | **`QR`** | **40** | **macOS 10.13** | ✅ | **降级档**：分解快、求解慢 |
/// | **`LU`** | **80** | **macOS 15.5** | ✅ | **首选**：求解最快 |
///
/// ⇒ 两档都支持非对称，差异只在性能：
///
/// | 规模 | QR 分解 | QR 求解 | LU 分解 | LU 求解 |
/// |---|---|---|---|---|
/// | 9205 | 3.4 ms | 0.65 ms | 6.5 ms | **0.09 ms** |
/// | 89947 | **22.3 ms** | 6.93 ms | 38.8 ms | **0.58 ms** |
///
/// QR 分解更快、但求解慢 7–12 倍。ARPACK 一轮约 200 次**求解**
/// ⇒ LU 的总耗时更优（这才是首选的原因）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Factorization {
    /// 稀疏 LU（macOS ≥ 15.5）。**默认首选**。
    Lu,
    /// 稀疏 QR（macOS ≥ 10.13）。**降级档**，同为非对称可用。
    Qr,
}

impl Factorization {
    fn code(self) -> i32 {
        match self { Self::Lu => 80, Self::Qr => 40 }
    }
    pub fn name(self) -> &'static str {
        match self { Self::Lu => "LU", Self::Qr => "QR" }
    }
    /// 该分解类型在当前系统上是否可用。
    pub fn available(self) -> bool {
        match self {
            Self::Lu => lu_supported(),
            Self::Qr => cfg!(target_os = "macos"), // Only Accelerate supplies sparse QR.
        }
    }
}

/// `SparseFactorizationLU = 80`：**macOS 15.5 / iOS 18.5 起才有**。
///
/// 版本证据（三方面交叉验证，`[实测]`）：
///
/// | 证据 | macOS 15 / 15.4 SDK | macOS 26 SDK |
/// |---|---|---|
/// | `Solve.h:1204` 的 `API_AVAILABLE` | 枚举项**不存在** | `macos(15.5)` |
/// | `libSparse.tbd` 导出 `_SparseFactorLU_Double` | ❌ **0** | ✅ 1 |
/// | 同 SDK 里 `_SparseFactorLU` 函数声明 | 不存在 | 带 `API_AVAILABLE(macos(15.5))` |
///
/// ⇒ 判定标准是 **15.5**（不是 15.x 任意版本）。

/// 本机 macOS 版本（`major.minor`，进程级 `OnceLock` 缓存避免重复派生 `sw_vers` 子进程）。
pub fn os_version() -> String {
    static VER: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    VER.get_or_init(|| {
        #[cfg(target_os = "macos")]
        {
            std::process::Command::new("sw_vers")
                .arg("-productVersion")
                .output().ok()
                .and_then(|o| String::from_utf8(o.stdout).ok())
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "未知".into())
        }
        #[cfg(not(target_os = "macos"))]
        {
            "non-macos".into()
        }
    })
    .clone()
}

/// 解析 `sw_vers` 输出为 `(major, minor)`。
#[cfg(target_os = "macos")]
fn os_major_minor() -> Option<(u32, u32)> {
    let v = os_version();
    let mut it = v.split('.');
    let major = it.next()?.parse().ok()?;
    let minor = it.next().and_then(|s| s.parse().ok()).unwrap_or(0);
    Some((major, minor))
}

/// 当前系统是否支持稀疏 LU（macOS ≥ 15.5 走 Apple Sparse；非 macOS 走 SuperLU 桥接）。
pub fn lu_supported() -> bool {
    #[cfg(target_os = "macos")]
    {
        match os_major_minor() {
            Some((major, minor)) => major >= 26 || (major == 15 && minor >= 5) || major > 15,
            None => false,
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        true
    }
}

/// `(A − σI)` 的稀疏 LU 分解（Apple Sparse / Spark）。
///
/// # 为什么这一层要经过 C shim
///
/// `SparseSymbolicFactorOptions` 里 `.malloc`/`.free` 是**函数指针**，
/// 全零会让库内部调空指针 ⇒ **SIGSEGV**。
/// `[实测]` 在 Rust 里手工复制结构体布局时踩到了这个坑（直接崩，无错误信息）。
///
/// ⇒ 让 `src/shim/sparse_shim.c` include 官方头文件构造选项，
/// Rust 只持有不透明句柄。
pub struct SparseLu {
    handle: *mut std::ffi::c_void,
    n: usize,
    /// 实际使用的分解类型（便于诊断与日志）
    chosen: Factorization,
}

// ─────────────────────────────────────────────────────────────
// 线程安全：**建分解不安全，求解安全**（实测，不是文档抄的）
// ─────────────────────────────────────────────────────────────
//
// `[实测]` 用 C 直接测三种场景（`/tmp/mt2.c`）：
//
// | 场景 | 结果 |
// |---|---|
// | 同一分解**并发求解**（8 线程 × 50 次） | ✅ 正常 |
// | **并发建分解**（8 线程各自 `SparseFactor`） | ❌ **SIGSEGV** |
// | 8 个 Rust 实例并发 `new()` | ❌ SIGSEGV（lldb：`libSparse.dylib` 内空指针） |
//
// ⇒ `SparseFactor` 内部有**不可重入的共享状态**（Apple 头文件对线程安全
// 一句都没承诺：`Solve.h` 里唯一提到 thread 的地方是「自己用多线程加速」）。
//
// 因此：
// - `new()` 用全局互斥串行化（烤焙阶段顺序建几个分解，代价可忽略）
// - `solve()` **不加锁** —— 实测安全，而 ARPACK 一轮 200 次求解，
//   加锁会把并行收益全抹掉
static FACTOR_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

// 分解对象只读、`solve()` 实测线程安全 ⇒ Send + Sync 成立。
unsafe impl Send for SparseLu {}
unsafe impl Sync for SparseLu {}

impl std::fmt::Debug for SparseLu {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // 不打印指针内容（无意义且可能泄漏地址）
        write!(f, "SparseLu {{ n: {}, factor: {}, alive: {} }}",
               self.n, self.chosen.name(), !self.handle.is_null())
    }
}

/// 稀疏 LU 的后端。
///
/// `[实测]` 同一份 SSM（367 680 阶 / 673 506 nnz）：
///
/// | 后端 | 分解 | 每次回代 |
/// |---|---|---|
/// | `Apple`（Accelerate Sparse）| 35.5 s | 33.7 ms |
/// | **`SuperLu`**（自编 `tools/superlu`）| 见 `bench-lu` | 见 `bench-lu` |
///
/// 切换到 SuperLU 用命令行 `--lu superlu`；默认仍是 `Apple`（无外部依赖）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LuBackend { Apple, SuperLu }

impl LuBackend {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "apple" | "accelerate" => Some(LuBackend::Apple),
            "superlu" | "super" => Some(LuBackend::SuperLu),
            _ => None,
        }
    }
    pub fn name(&self) -> &'static str {
        match self { LuBackend::Apple => "apple", LuBackend::SuperLu => "superlu" }
    }
}

mod superlu_ffi {
    use std::os::raw::{c_double, c_int, c_long, c_void};
    extern "C" {
        pub fn sa_superlu_create(n: c_long, nnz: c_long,
                                 colptr: *const c_long, rowind: *const c_long,
                                 data: *const c_double, info: *mut c_int) -> *mut c_void;
        pub fn sa_superlu_solve(h: *mut c_void, n: c_long,
                                b: *const c_double, x: *mut c_double) -> c_int;
        pub fn sa_superlu_destroy(h: *mut c_void);
    }
}

/// SuperLU 后端的句柄（与 `SparseLu` 同接口，`solve` 语义一致）。
pub struct SparseLuSuper {
    handle: *mut std::ffi::c_void,
    n: usize,
}

// SAFETY：句柄内部只有 SuperLU 的因子数据，`solve` 会原地写自己的 `Vec`，
// 不共享可变状态（与 Apple 后端同样的假设：一个句柄一个线程用）。
unsafe impl Send for SparseLuSuper {}

impl SparseLuSuper {
    /// 对 `A − σI` 做稀疏 LU 分解（CSC 布局，与 Apple 后端共用同一段转换）。
    pub fn new(a: &Csr, sigma: f64) -> Result<Self> {
        a.validate()?;
        let n = a.rows;
        if n == 0 || a.cols != n {
            return Err(format!("需要方阵，实际 {}×{}", a.rows, a.cols));
        }
        let n_long = usize_to_c_long(n, "矩阵阶数 n")?;
        let n_int = usize_to_c_int(n, "矩阵阶数 n")?;
        let (colptr, rowind, data) = to_csc_shifted(a, sigma)?;
        let nnz_long = usize_to_c_long(rowind.len(), "非零元数 nnz")?;
        let mut info: c_int = 0;
        let handle = unsafe {
            superlu_ffi::sa_superlu_create(
                n_long, nnz_long,
                colptr.as_ptr(), rowind.as_ptr(), data.as_ptr(), &mut info,
            )
        };
        if handle.is_null() {
            return Err(format!("sa_superlu_create 返回空句柄（info={info}）"));
        }
        if info != 0 {
            unsafe { superlu_ffi::sa_superlu_destroy(handle) };
            return Err(format!(
                "SuperLU 分解失败：info={info}{}",
                if info > n_int {
                    "（内存不足）"
                } else if info > 0 {
                    "（矩阵奇异：U 对角出现 0）"
                } else {
                    "（参数错误）"
                }
            ));
        }
        Ok(Self { handle, n })
    }

    pub fn solve(&self, b: &[f64]) -> Result<Vec<f64>> {
        if b.len() != self.n {
            return Err(format!("右端长度 {} ≠ {}", b.len(), self.n));
        }
        let n_long = usize_to_c_long(self.n, "矩阵阶数 n")?;
        let mut x = vec![0.0f64; self.n];
        let rc = unsafe {
            superlu_ffi::sa_superlu_solve(self.handle, n_long, b.as_ptr(), x.as_mut_ptr())
        };
        if rc != 0 {
            return Err(format!("sa_superlu_solve 返回 {rc}"));
        }
        if x.iter().any(|v| !v.is_finite()) {
            return Err("SuperLU 求解出现非有限值（矩阵可能奇异）".into());
        }
        Ok(x)
    }
}

impl Drop for SparseLuSuper {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { superlu_ffi::sa_superlu_destroy(self.handle) };
            self.handle = std::ptr::null_mut();
        }
    }
}

/// CSR → CSC 并扣 σ（**两个后端共用**，保证输入逐位一致）。
///
/// ⚠️ 缺失对角的列要补一个 `−σ`：SSM 的每一列都没有对角项（见 `ssm.rs` 的结构说明），
/// 而 `A − σI` 必须在对角线上有 `−σ`。
fn to_csc_shifted(a: &Csr, sigma: f64) -> Result<(Vec<c_long>, Vec<c_long>, Vec<f64>)> {
    let n = a.rows;
    let _ = usize_to_c_long(n, "矩阵阶数 n")?;
    let mut col_count = vec![0usize; n];
    for &c in &a.indices { col_count[c as usize] += 1 }
    let mut has_diag = vec![false; n];
    for r in 0..n {
        for p in a.indptr[r] as usize..a.indptr[r + 1] as usize {
            if a.indices[p] as usize == r { has_diag[r] = true }
        }
    }
    for c in 0..n { if !has_diag[c] { col_count[c] += 1 } }
    let mut column_starts = vec![0 as c_long; n + 1];
    let mut acc = 0usize;
    for c in 0..n {
        acc = acc.checked_add(col_count[c])
            .ok_or_else(|| "CSR→CSC 非零元累计溢出 usize".to_string())?;
        column_starts[c + 1] = usize_to_c_long(acc, "CSC column_starts")?;
    }
    let nnz = acc;
    let mut row_indices = vec![0 as c_long; nnz];
    let mut data = vec![0.0f64; nnz];
    let mut cursor: Vec<usize> = column_starts[..n].iter().map(|&v| v as usize).collect();
    for c in 0..n {
        if !has_diag[c] {
            let pos = cursor[c];
            row_indices[pos] = c as c_long;
            data[pos] = -sigma;
            cursor[c] += 1;
        }
    }
    for r in 0..n {
        for p in a.indptr[r] as usize..a.indptr[r + 1] as usize {
            let c = a.indices[p] as usize;
            let pos = cursor[c];
            row_indices[pos] = r as c_long;
            data[pos] = a.data[p] as f64 - if c == r { sigma } else { 0.0 };
            cursor[c] += 1;
        }
    }
    Ok((column_starts, row_indices, data))
}

impl SparseLu {
    /// 对 `A − σI` 做稀疏 LU 分解。输入的 CSR 会转成 Apple 需要的 CSC。
    pub fn new(a: &Csr, sigma: f64) -> Result<Self> {
        Self::new_with(a, sigma, None)
    }

    /// 指定分解类型；`None` = 自动挑（LU 优先，不可用时退 QR）。
    pub fn new_with(a: &Csr, sigma: f64, prefer: Option<Factorization>) -> Result<Self> {
        a.validate()?;
        let n = a.rows;
        if n == 0 || a.cols != n {
            return Err(format!("需要方阵，实际 {}×{}", a.rows, a.cols));
        }

        let n_long = usize_to_c_long(n, "矩阵阶数 n")?;
        let _ = usize_to_c_int(n, "矩阵阶数 n")?;

        // CSR → CSC，同时扣 σI
        let mut col_count = vec![0usize; n];
        for &c in &a.indices { col_count[c as usize] += 1 }
        // 缺失对角的列要补一个 −σ
        let mut has_diag = vec![false; n];
        for r in 0..n {
            for p in a.indptr[r] as usize..a.indptr[r + 1] as usize {
                if a.indices[p] as usize == r { has_diag[r] = true }
            }
        }
        for c in 0..n { if !has_diag[c] { col_count[c] += 1 } }

        let mut column_starts = vec![0 as c_long; n + 1];
        let mut acc = 0usize;
        for c in 0..n {
            acc = acc.checked_add(col_count[c])
                .ok_or_else(|| "CSR→CSC 非零元累计溢出 usize".to_string())?;
            column_starts[c + 1] = usize_to_c_long(acc, "CSC column_starts")?;
        }
        let nnz = acc;
        let mut row_indices = vec![0 as c_int; nnz];
        let mut data = vec![0.0f64; nnz];
        let mut cursor: Vec<usize> = column_starts[..n].iter().map(|&v| v as usize).collect();
        for c in 0..n {
            if !has_diag[c] {
                let pos = cursor[c];
                row_indices[pos] = c as c_int;
                data[pos] = -sigma;
                cursor[c] += 1;
            }
        }
        for r in 0..n {
            for p in a.indptr[r] as usize..a.indptr[r + 1] as usize {
                let c = a.indices[p] as usize;
                let is_diag = c == r;
                let pos = cursor[c];
                row_indices[pos] = r as c_int;
                data[pos] = a.data[p] as f64 - if is_diag { sigma } else { 0.0 };
                cursor[c] += 1;
            }
        }

        // ── 三档降级：LU(15.5+) → QR(10.13+) → 稠密 LAPACK（调用方）──
        //
        // ⚠️ LDLT/Cholesky **不能**用作降级档：它们只支持**对称**矩阵，
        // 而 SSM 是非对称的（ART 可见性单向）⇒ 换对称分解会算错。
        // QR 是唯一「早就存在 + 支持非对称」的选项。
        let chosen = match prefer {
            Some(f) => {
                if !f.available() {
                    return Err(format!(
                        "指定的分解 {} 在本机（{}）不可用。\
                         可用：{}",
                        f.name(), std::env::consts::OS,
                        [Factorization::Lu, Factorization::Qr].iter()
                            .filter(|f| f.available())
                            .map(|f| f.name())
                            .collect::<Vec<_>>().join(", ")
                    ));
                }
                f
            }
            None => [Factorization::Lu, Factorization::Qr]
                .into_iter()
                .find(|f| f.available())
                .ok_or_else(|| format!(
                    "没有可用的稀疏分解（macOS {}）。请用稠密 LAPACK（`DenseSolver`）",
                    os_version()
                ))?,
        };
        let ftype = chosen.code();
        if std::env::var("SA_DEBUG_FACTOR").is_ok() {
            eprintln!("[sparselu] 使用 {} (type={ftype})，macOS {}", chosen.name(), os_version());
        }
        let mut status: c_long = 0;
        let mut handle: *mut std::ffi::c_void = std::ptr::null_mut();
        // ⚠️ 建分解必须串行（实测并发会 SIGSEGV）
        let _guard = FACTOR_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let rc = unsafe {
            ffi::sa_sparse_lu_create(
                n_long, column_starts.as_ptr(), row_indices.as_ptr(), data.as_ptr(),
                ftype, &mut status, &mut handle,
            )
        };
        if rc != 0 {
            return Err(format!("sa_sparse_lu_create 返回 {rc}（-1 参数错 / -2/-3 内存）"));
        }
        if handle.is_null() {
            return Err("sa_sparse_lu_create 返回空句柄".into());
        }
        // status: 0 = SparseStatusOK，负数是错误
        if status != 0 {
            unsafe { ffi::sa_sparse_lu_destroy(handle) };
            return Err(format!(
                "SparseFactor 失败（status={status}，factor={}，macOS {}）。\n\
                 -1=分解失败 / -2=矩阵奇异 / -3=内部错误 / -4=参数错误",
                chosen.name(), os_version()
            ));
        }
        Ok(Self { handle, n, chosen })
    }

    pub fn size(&self) -> usize { self.n }

    /// 实际使用的分解类型。
    pub fn factorization(&self) -> Factorization { self.chosen }

    /// 解 `(A − σI) x = b`。
    pub fn solve(&self, b: &[f64]) -> Result<Vec<f64>> {
        if b.len() != self.n {
            return Err(format!("右端长度 {} ≠ {}", b.len(), self.n));
        }
        let n_long = usize_to_c_long(self.n, "矩阵阶数 n")?;
        let mut x = vec![0.0f64; self.n];
        let rc = unsafe {
            ffi::sa_sparse_lu_solve(self.handle, n_long, b.as_ptr(), x.as_mut_ptr())
        };
        if rc != 0 {
            return Err(format!("sa_sparse_lu_solve 返回 {rc}"));
        }
        if x.iter().any(|v| !v.is_finite()) {
            return Err("稀疏 LU 求解出现非有限值（矩阵可能奇异）".into());
        }
        Ok(x)
    }
}

impl Drop for SparseLu {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            let _guard = FACTOR_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            unsafe { ffi::sa_sparse_lu_destroy(self.handle) }
            self.handle = std::ptr::null_mut();
        }
    }
}

// ─────────────────────────────────────────────────────────────
// 复数版：`(A − λI)` 的稀疏 LU（反迭代求特征向量用）
// ─────────────────────────────────────────────────────────────

mod ffi_complex {
    use std::os::raw::{c_double, c_int, c_long, c_void};

    extern "C" {
        pub fn sa_sparse_lu_complex_create(
            n: c_long,
            column_starts: *const c_long,
            row_indices: *const c_int,
            interleaved_re_im: *const c_double,
            out_status: *mut c_long,
            out_handle: *mut *mut c_void,
        ) -> c_int;
        pub fn sa_sparse_lu_complex_solve(
            handle: *mut c_void, n: c_long,
            b_re_im: *const c_double, x_re_im: *mut c_double,
        ) -> c_int;
        pub fn sa_sparse_lu_complex_destroy(handle: *mut c_void);
    }
}

/// 复数稀疏 LU（`(A − λI)`，λ 可复）。
///
/// 用途：反迭代求特征向量（见 `modart/eigenvector.rs`）。
///
/// ⚠️ 同样受 **macOS ≥ 15.5** 限制（`SparseFactorizationLU`）。
pub struct ComplexLu {
    handle: *mut std::ffi::c_void,
    n: usize,
}

unsafe impl Send for ComplexLu {}
unsafe impl Sync for ComplexLu {}

impl std::fmt::Debug for ComplexLu {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ComplexLu {{ n: {}, alive: {} }}", self.n, !self.handle.is_null())
    }
}

impl ComplexLu {
    /// 由 CSC 三元组建分解。`interleaved_re_im` 长度 `2 × nnz`。
    pub fn new(n: usize, column_starts: &[i64], row_indices: &[i32],
               interleaved_re_im: &[f64]) -> Result<Self> {
        if n == 0 { return Err("n 不能为 0".into()) }
        let n_long = usize_to_c_long(n, "矩阵阶数 n")?;
        let n_int = usize_to_c_int(n, "矩阵阶数 n")?;
        if column_starts.len() != n + 1 {
            return Err(format!("column_starts 长度 {} ≠ n+1 = {}", column_starts.len(), n + 1));
        }
        let mut cs_long = Vec::with_capacity(column_starts.len());
        let mut prev: c_long = 0;
        for (idx, &v) in column_starts.iter().enumerate() {
            let vl = i64_to_c_long(v, "column_starts")?;
            if idx == 0 && vl != 0 {
                return Err(format!("column_starts[0] = {vl} ≠ 0"));
            }
            if vl < prev {
                return Err(format!("column_starts 非单调：[{idx}]={vl} < {prev}"));
            }
            prev = vl;
            cs_long.push(vl);
        }
        let nnz = *cs_long.last().unwrap() as usize;
        if row_indices.len() != nnz || interleaved_re_im.len() != nnz * 2 {
            return Err(format!("nnz 不一致：cs 末项 {nnz}, rowIndices {}, data {}",
                               row_indices.len(), interleaved_re_im.len() / 2));
        }
        if let Some(&bad) = row_indices.iter().find(|&&r| r < 0 || r >= n_int) {
            return Err(format!("row_indices 越界：{bad} 不在 0..{n_int}"));
        }
        if !lu_supported() {
            return Err(format!("复数稀疏 LU 也需要 macOS ≥ 15.5，本机是 {}", os_version()));
        }
        let mut status: c_long = 0;
        let mut handle: *mut std::ffi::c_void = std::ptr::null_mut();
        let _guard = FACTOR_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let rc = unsafe {
            ffi_complex::sa_sparse_lu_complex_create(
                n_long, cs_long.as_ptr(), row_indices.as_ptr(),
                interleaved_re_im.as_ptr(), &mut status, &mut handle)
        };
        if rc != 0 { return Err(format!("复数 LU 创建失败 rc={rc}")) }
        if handle.is_null() { return Err("复数 LU 返回空句柄".into()) }
        if status != 0 {
            unsafe { ffi_complex::sa_sparse_lu_complex_destroy(handle) };
            return Err(format!("复数 SparseFactor 失败（status={status}，macOS {}）", os_version()));
        }
        Ok(Self { handle, n })
    }

    /// 解 `(A − λI)x = b`，输入输出都是交错 `(re, im)`。
    pub fn solve(&self, b_re_im: &[f64]) -> Result<Vec<f64>> {
        if b_re_im.len() != self.n * 2 {
            return Err(format!("右端长度 {} ≠ 2n = {}", b_re_im.len(), self.n * 2));
        }
        let n_long = usize_to_c_long(self.n, "矩阵阶数 n")?;
        let mut x = vec![0.0f64; self.n * 2];
        let rc = unsafe {
            ffi_complex::sa_sparse_lu_complex_solve(self.handle, n_long,
                                                    b_re_im.as_ptr(), x.as_mut_ptr())
        };
        if rc != 0 { return Err(format!("复数 LU 求解失败 rc={rc}")) }
        if x.iter().any(|v| !v.is_finite()) {
            return Err("复数 LU 求解出现非有限值（矩阵可能奇异）".into());
        }
        Ok(x)
    }
}

impl Drop for ComplexLu {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            let _guard = FACTOR_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            unsafe { ffi_complex::sa_sparse_lu_complex_destroy(self.handle) }
            self.handle = std::ptr::null_mut();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn nonsymmetric_tridiag(n: usize) -> Csr {
        let mut indptr = vec![0u32];
        let mut indices = Vec::new();
        let mut data = Vec::new();
        for i in 0..n {
            if i > 0 { indices.push((i - 1) as u32); data.push(-0.4f32); }
            indices.push(i as u32); data.push(3.5f32);
            if i + 1 < n { indices.push((i + 1) as u32); data.push(-1.2f32); }
            indptr.push(indices.len() as u32);
        }
        Csr { rows: n, cols: n, indptr, indices, data }
    }

    #[test]
    fn superlu_solves_small_nonsymmetric_system() {
        let n = 8;
        let a = nonsymmetric_tridiag(n);
        let sigma = 1.0;
        let lu = SparseLuSuper::new(&a, sigma).unwrap();
        let b: Vec<f64> = (0..n).map(|i| (i as f64) * 0.7 - 2.0).collect();
        let x = lu.solve(&b).unwrap();
        let mut worst = 0.0f64;
        for r in 0..n {
            let mut acc = 0.0;
            for p in a.indptr[r] as usize..a.indptr[r + 1] as usize {
                acc += a.data[p] as f64 * x[a.indices[p] as usize];
            }
            acc -= sigma * x[r];
            worst = worst.max((acc - b[r]).abs());
        }
        assert!(worst < 1e-10, "SparseLuSuper 残差过大: {worst:.3e}");
    }

    #[test]
    fn superlu_reports_singular_matrix() {
        let a = Csr {
            rows: 3,
            cols: 3,
            indptr: vec![0, 1, 2, 3],
            indices: vec![0, 1, 2],
            data: vec![0.5, 0.5, 0.5],
        };
        let err = match SparseLuSuper::new(&a, 0.5) {
            Ok(_) => panic!("奇异矩阵应返回 Err"),
            Err(e) => e,
        };
        assert!(err.contains("奇异"), "错误信息应包含奇异: {err}");
    }

    #[test]
    fn c_long_narrowing_rejects_negative_and_overflow() {
        assert!(i64_to_c_long(-1, "test").is_err());
        if (c_long::MAX as i64) < i64::MAX {
            let too_big = (c_long::MAX as i64) + 1;
            assert!(i64_to_c_long(too_big, "test").is_err());
            assert!(usize_to_c_long((c_long::MAX as usize) + 1, "test").is_err());
            // ComplexLu::new 必须拒绝超出 c_long::MAX 的 column_starts
            let err = ComplexLu::new(1, &[0, too_big], &[], &[]).unwrap_err();
            assert!(err.contains("C long"), "期望报告 C long 溢出，实际: {err}");
        }
    }
}
