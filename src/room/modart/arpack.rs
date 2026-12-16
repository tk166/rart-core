//! ARPACK 绑定（动态链接 `tools/arpack/dist/libarpack_bundle.dylib`）。
//!
//! # 为什么不能靠系统 Accelerate
//!
//! `[实测]` 用 `dlopen` 探测 Accelerate：
//!
//! | 符号 | Accelerate | `libarpack_bundle.dylib` |
//! |---|---|---|
//! | `dgeev_` / `dgetrf_` / `dgetrs_` / `dsyev_` / `dggev_` | ✅ 有 | ✅ 有 |
//! | `dnaupd_` / `dneupd_` / `dsaupd_` / `dseupd_` | ❌ **全无** | ✅ 有 |
//!
//! ⇒ ARPACK 必须自己编一份（`tools/arpack/`，7.4 MB 进仓库）。
//!
//! # 为什么必须用 **shift-invert（`MODE=3`）**
//!
//! `[实测]` raves 的 `decomposition.py:314` 是 `eigs(ssm, k=k, sigma=1.)`。
//! 我们要的是**衰减最慢的极点**（λ≈1），而不是**模最大**的。
//! 对 T60 很长的房间，「模最大」和「λ 最接近 1」不是同一批极点。
//!
//! `MODE=3` 的语义：ARPACK 内置 OP = (A − σI)⁻¹，**由用户提供该算子**。
//! 也就是说每次 ARPACK 要 `y = (A−σI)⁻¹ x`，我们要自己解这个线性方程组
//! （用 LAPACK `dgetrf_` LU 分解 + `dgetrs_` 回代，只分解一次）。
//!
//! # 反向通信协议（最容易写错的地方）
//!
//! `dnaupd` 是**状态机**：它返回 `ido`，我们按 `ido` 干活，直到 `info == 0`。
//!
//! | `ido` | 我们要做 |
//! |---|---|
//! | `-1` | `y ← OP·x`，其中 `x = workd[ipntr[0]..]`，`y` 写到 `workd[ipntr[1]..]` |
//! | `1`  | `y ← A·x`（`MODE=3` 不需要）|
//! | `2`  | `y ← B·x`（`MODE=3` 不需要）|
//! | `99` | 已收敛，可以调 `dneupd` |
//!
//! # 左右特征向量要跑两次
//!
//! `[实测]` raves 对 `ssm` 与 `ssmᵀ` 各跑一次（`decomposition.py:314,359`）。
//! MoD-ART 的残差需要**成对**的 `w_m`（左）与 `v_m`（右），只有一侧算不出残差。

use super::num_complex::Complex64;
use super::{PoleSet, PoleSolver};
use crate::Result;
use crate::bundle::Csr;
use std::os::raw::c_char;
use std::sync::Mutex;

/// ARPACK 是**非线程安全**的全局状态机。
///
/// `[实测]` 并发调用 `dnaupd_`/`dneupd_` 会互相破坏内部 SAVE 变量：
/// `cargo test`（默认多线程）跑 8 个用例里有 3 个失败，
/// 而 `--test-threads=1` 全过；失败形态是 `dneupd info = -15` 与
/// `range end index 34 out of range`（workl 被别的线程写坏）。
///
/// ⇒ 所有 ARPACK 调用必须串行化。这把锁同时也是未来多线程烘焙的瓶颈，
/// 若要并行，应改成**每线程一个进程**或改用 LAPACK 的 `dgeev` 分块。
/// 全局唯一 ARPACK 互斥锁（`PLAN23_1 C-P0-2`：`modart::arpack` 与 `fem` 共用同一把锁）。
pub(crate) static ARPACK_LOCK: Mutex<()> = Mutex::new(());

#[allow(non_snake_case)]
mod ffi {
    use std::os::raw::c_char;

    extern "C" {
        /// `MODE=3`（shift-invert）时的反向通信。参数个数见 ARPACK 3.9.1
        /// 源码 `SRC/dnaupd.f:406-408`；末尾附 gfortran C-interop 隐式 `CHARACTER` 长度 `(bmat_len=1, which_len=2)`。
        pub fn dnaupd_(
            ido: *mut i32,
            bmat: *const c_char,
            n: *const i32,
            which: *const c_char,
            nev: *const i32,
            tol: *const f64,
            resid: *mut f64,
            ncv: *const i32,
            v: *mut f64,
            ldv: *const i32,
            iparam: *mut i32,
            ipntr: *mut i32,
            workd: *mut f64,
            workl: *mut f64,
            lworkl: *const i32,
            info: *mut i32,
            bmat_len: usize,
            which_len: usize,
        );
        /// 提取特征对。原型见 `SRC/dneupd.f:302-305`；末尾附隐式长度 `(howmny_len=1, bmat_len=1, which_len=2)`。
        pub fn dneupd_(
            rvec: *const i32,
            howmny: *const c_char,
            select: *mut i32,
            dr: *mut f64,
            di: *mut f64,
            z: *mut f64,
            ldz: *const i32,
            sigmar: *const f64,
            sigmai: *const f64,
            workev: *mut f64,
            bmat: *const c_char,
            n: *const i32,
            which: *const c_char,
            nev: *const i32,
            tol: *const f64,
            resid: *mut f64,
            ncv: *const i32,
            v: *mut f64,
            ldv: *const i32,
            iparam: *mut i32,
            ipntr: *mut i32,
            workd: *mut f64,
            workl: *mut f64,
            lworkl: *const i32,
            info: *mut i32,
            howmny_len: usize,
            bmat_len: usize,
            which_len: usize,
        );
        /// 对称实算（仅用于「库是否可达」的探针）；末尾附隐式长度 `(bmat_len=1, which_len=2)`。
        #[allow(dead_code)]
        pub fn dsaupd_(
            ido: *mut i32, bmat: *const c_char, n: *const i32, which: *const c_char,
            nev: *const i32, tol: *const f64, resid: *mut f64, ncv: *const i32,
            v: *mut f64, ldv: *const i32, iparam: *mut i32, ipntr: *mut i32,
            workd: *mut f64, workl: *mut f64, lworkl: *const i32, info: *mut i32,
            bmat_len: usize, which_len: usize,
        );
        // LAPACK（来自 Accelerate，由 build.rs 链接）
        pub fn dgetrf_(
            m: *const i32, n: *const i32, a: *mut f64, lda: *const i32,
            ipiv: *mut i32, info: *mut i32,
        );
        pub fn dgetrs_(
            trans: *const c_char, n: *const i32, nrhs: *const i32,
            a: *const f64, lda: *const i32, ipiv: *const i32,
            b: *mut f64, ldb: *const i32, info: *mut i32,
            trans_len: usize,
        );
    }
}

/// 极点保留策略。
///
/// # 为什么需要这个
///
/// raves 只保留**正实极点**（`decomposition.py:321`：`np.real(vals) > 0`
/// 且 `|Im| < 1e-7`）。这足以出声，因为**晚期混响由最慢的实极点主导**
/// （`[实测]` 实极点 T60 1.755 s vs 复极点最长 0.306 s）。
///
/// 但复极点是**颤动回声 / 房间模态**，数量上占绝大多数
/// （`[实测]` 600 个模最大极点里 582 个是复的）。
/// 要研究或渲染它们就必须保留 —— 所以做成策略。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PoleRetain {
    /// 只留正实极点（**raves 的默认**，供 RAC 使用）。
    RealPositive,
    /// 实极点 + 复极点（共轭对各算一个，供自研渲染器/分析用）。
    All,
}

/// ARPACK 求解器。
pub struct ArpackSolver {
    /// 动态库路径（`None` = 用编译期的 rpath，即 `tools/arpack/dist`）
    pub lib_path: Option<String>,
    /// Krylov 子空间的最小维数。`ncv = min(n, max(2·nev+1, ncv_min))`。
    ///
    /// `[实测]` **必须 ≥ 20**（scipy 的 `choose_ncv` 就是 `max(2k+1, 20)`）。
    /// 我最初用 `2.5·nev`（k=4 时只有 10）—— 在 CR4 规模（376k 阶）上
    /// **跑 966 秒仍不收敛**；改成 20 后 17 秒收敛（与 scipy 一致）。
    pub ncv_min: usize,
    /// 迭代上限。**`0` = 自动取 `n·10`**（与 scipy 的默认一致）。
    ///
    /// `[实测]` 我最初写死 3000 —— CR4 规模（376k 阶）需要约 3.7M，
    /// 结果跑 966 秒后报「不收敛」。
    pub max_iter: i32,
    /// 容差（0 = 机器精度）
    pub tol: f64,
    /// 保留哪类极点。
    pub retain: PoleRetain,
    /// 稀疏 LU 后端（`--lu apple|superlu`）。默认 Apple（无外部依赖）。
    pub lu_backend: crate::modart::sparselu::LuBackend,
    /// 停止策略：**与 raves 的 `real_positive_search` 对齐**。
    ///
    /// `[实测]` 这是 172 s vs 1240 s 差距的主因（不是求解器）：
    /// raves 的停止条件是
    /// ```text
    /// 1) 已有 ≥ num_thresh 个正实极点，或
    /// 2) 任一正实极点的 T60 ≤ t60_thresh（注意是**任一**，不是全部），或
    /// 3) 搜索失败 / k ≥ n−2
    /// ```
    /// 而我们原来要求「**凑够 k 个**正实极点」⇒ 只能一路 nev 6→96。
    /// 条件 2 极弱（谱里总有快速衰减的实极点）⇒ raves 在 k=16 就停。
    pub t60_thresh: Option<f64>,
    /// 见 `t60_thresh`：凑够这么多个正实极点也可以停（None = 用调用方的 `k`）。
    pub num_thresh: Option<usize>,
    /// **停滞即停**：某一轮 nev 翻倍后正实极点**没有增加**，就停止升级。
    ///
    /// `[实测]` CR4 band 1：nev=6→2 个、12→3、24→4、48→**4**（没增加）、96→6。
    /// 也就是说 48 和 96 这两轮（最贵的两轮，`V` 达 1.4 GB）几乎全是浪费；
    /// 若在 48 就停，能省掉大部分时间，代价是只剩 4 个模态。
    pub stop_on_stagnation: bool,
    /// 分解用的**能量采样率**（raves 的 `echogram_sample_rate`，默认 5000）。
    ///
    /// 只用于特征向量标定（`cal /= sample_rate`），不影响极点本身。
    /// 必须与调用方算 T60 用的 fs **一致**，否则残差量级会差一个数量级。
    pub sample_rate: f64,
}

impl Default for ArpackSolver {
    fn default() -> Self {
        Self { lib_path: None, ncv_min: 20, max_iter: 0, tol: 0.0,
               retain: PoleRetain::RealPositive, sample_rate: 5000.0,
               t60_thresh: None, num_thresh: None, stop_on_stagnation: false,
               lu_backend: crate::modart::sparselu::LuBackend::Apple }
    }
}

impl PoleSolver for ArpackSolver {
    fn solve(&self, ssm: &Csr, k: usize, sigma: f64) -> Result<PoleSet> {
        ssm.validate()?;
        // ⚠️ ARPACK 非线程安全，必须串行（见 ARPACK_LOCK 的说明）
        let _guard = ARPACK_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let n = ssm.rows;
        if n == 0 || ssm.cols != n {
            return Err(format!("需要方阵，实际 {}×{}", ssm.rows, ssm.cols));
        }
        if k == 0 {
            return Err("k 必须 > 0".into());
        }
        // ARPACK 要求 NEV < N；且 NEV <= NCV-2
        if k >= n {
            return Err(format!(
                "k={k} >= N={n}：ARPACK 要求 NEV < N。小问题请用 DenseSolver"
            ));
        }
        // ⚠️ raves 的做法（`decomposition.py:337-358`）：**逐步把 nev 翻倍**，
        // 因为「模最大」里混着负实极点和复极点，过滤后往往不够 k 个。
        // 不这么做会稳定地少给几个极点（实测：nev=6 过滤后只剩 5 个）。
        // ⚠️⚠️ `nev` 的**实际上限**远小于 `n - 2`。
        //
        // `ncv >= nev + 2`，而 ARPACK 要分配 `V = n × ncv` 个 f64。
        // `[实测]` CR4 规模（n = 50000）时，若 `nev` 被翻倍到接近 n，
        // `n × ncv` = 2.5e9 元素 ⇒ **capacity overflow** 崩溃。
        //
        // 物理约束：ARPACK 的 shift-invert 只需要少数主导极点，
        // `nev` 超过 `min(k*8, 200)` 就没有意义（再多的极点也被 T60 过滤掉）。
        let max_nev = (n - 2).min(200).max(1);
        // ⚠️ 左右必须用**同一个 nev**：不同 nev 会让两次搜索覆盖的极点集合不同，
        // 配对时就会丢对（实测：右给 6 个、左给 5 个 ⇒ 最终只剩 5 个）。
        // ⚠️ LU 只做两次（右/左各一次），nev 翻倍时**复用**同一个 LU。
        // `[实测]` 7234 阶稠密 LU 要 0.98 s；之前 nev 翻倍会导致 3 次分解白做 2 次。
        let lu_r = LuShifted::new_backend(ssm, sigma, false, self.lu_backend)?;
        // 停止条件（对齐 raves `decomposition.py:330-352`）：
        //   ① 正实极点 ≥ num_thresh（若给了）
        //   ② 任一正实极点 T60 ≤ t60_thresh（若给了）——**极弱**，谱里总有快衰减的实极点
        //   ③ nev 到上限
        // 两者都没给 ⇒ 退回旧行为：凑够 `k` 个。
        let want = self.num_thresh.unwrap_or(k);
        let mag_thresh = self.t60_thresh.map(|t| {
            if t <= 0.0 { 0.0 } else if t.is_finite() {
                10f64.powf(-6.0 / (t * self.sample_rate))
            } else { 1.0 }
        });
        let done = |r: &Vec<(Complex64, Vec<Complex64>)>| -> bool {
            if r.len() >= want { return true }
            if let Some(mt) = mag_thresh {
                if r.iter().any(|(lam, _)| lam.norm() <= mt) { return true }
            }
            false
        };
        let (right, left, used_nev) = {
            let mut nev = if self.num_thresh.is_some() { want.min(max_nev).max(4) } else { k };
            let mut prev_len = 0usize;
            loop {
                let r = self.run_with_lu(ssm, nev, &lu_r)?;
                let stagnated = self.stop_on_stagnation && prev_len > 0 && r.len() <= prev_len;
                let stop = done(&r) || nev >= max_nev || stagnated;
                if std::env::var("SACORE_ARPACK_DEBUG").is_ok() {
                    let short = mag_thresh.map(|mt|
                        r.iter().filter(|(l, _)| l.norm() <= mt).count()).unwrap_or(0);
                    eprintln!("[arpack] nev={nev} → 正实极点 {} 个（要求 ≥{want}；≤T60 阈值的 {short} 个）",
                              r.len());
                }
                if stop {
                    let lu_l = LuShifted::new_backend(ssm, sigma, true, self.lu_backend)?;
                    let l = self.run_with_lu(ssm, nev, &lu_l)?;
                    break (r, l, nev);
                }
                if stagnated {
                    let lu_l = LuShifted::new_backend(ssm, sigma, true, self.lu_backend)?;
                    let l = self.run_with_lu(ssm, nev, &lu_l)?;
                    if std::env::var("SACORE_ARPACK_DEBUG").is_ok() {
                        eprintln!("[arpack] 停滞：nev={nev} 没比上一轮多出极点 ⇒ 停止升级");
                    }
                    break (r, l, nev);
                }
                prev_len = r.len();
                nev = (nev * 2).min(max_nev);
            }
        };
        if std::env::var("SACORE_ARPACK_DEBUG").is_ok() {
            eprintln!("[arpack] 最终 nev={used_nev}：右 {} 个 / 左 {} 个",
                      right.len(), left.len());
        }

        // 按特征值最近的原则配对（raves 的做法）
        let mut set = PoleSet::default();
        let mut used = vec![false; left.len()];
        for (lam_r, v) in right {
            let mut best: Option<(f64, usize)> = None;
            for (i, (lam_l, _)) in left.iter().enumerate() {
                if used[i] { continue }
                let d = (lam_r - *lam_l).norm();
                if best.map_or(true, |(bd, _)| d < bd) {
                    best = Some((d, i));
                }
            }
            if let Some((_, i)) = best {
                used[i] = true;
                let (lam_l, w) = &left[i];
                // 用两侧特征值的平均（raves 的做法）
                let lam = (lam_r + *lam_l) * Complex64::new(0.5, 0.0);
                let mut v = v;
                let mut w = w.clone();
                // ── 标定：与 raves 的 `decomposition.py:443-459` 逐式一致 ──
                //
                // 三步，缺一不可：
                //   ① `cal = wᵀv`              （让 (V,W) 构成合法的对角化）
                //   ② `cal /= sample_rate`     （让特征向量与分解用的 fs 无关）
                //   ③ 按 sqrt 拆分到两侧：
                //        right /= sign(cal)·sqrt|cal|
                //        left  /= sqrt|cal|
                //
                // ⚠️ ③ 的 sqrt 拆分很重要：全压到一侧会放大舍入误差。
                // ⚠️ ② 是最容易漏的一步 —— `[实测]` 漏掉后残差量级差约 5000 倍
                //    （fs = 5000），声音出不来（RAC 的 residue 太小 ⇒ 输出为零）。
                // ── 双正交标定（兼容实特征向量与复特征向量，PLAN23_1 C-P0-6）──
                super::biorthogonal_scale(&mut v, &mut w, self.sample_rate);
                set.right.push((lam, v));
                set.left.push((lam, w));
            }
        }
        if set.right.is_empty() {
            return Err("没有配成任何左右特征对".into());
        }
        // 按 |λ| 降序（= T60 降序）
        let mut idx: Vec<usize> = (0..set.right.len()).collect();
        idx.sort_by(|&a, &b| set.right[b].0.norm().total_cmp(&set.right[a].0.norm()));
        let right2 = idx.iter().map(|&i| set.right[i].clone()).collect();
        let left2 = idx.iter().map(|&i| set.left[i].clone()).collect();
        Ok(PoleSet { right: right2, left: left2 })
    }
}

impl ArpackSolver {
    /// 跑一次 Arnoldi（对 `A` 或 `Aᵀ`），**复用调用方给的 LU 分解**。
    fn run_with_lu(&self, ssm: &Csr, nev: usize, lu: &LuShifted) -> Result<Vec<(Complex64, Vec<Complex64>)>> {
        let n = ssm.rows;
        let n_i32 = n as i32;
        let sigma = lu.sigma;

        // ARPACK 的硬约束（`dnaupd.f` 错误码 -3）：`NCV - NEV >= 2` 且 `NCV <= N`
        // 违反会直接 abort（实测：SIGTRAP，不是返回错误码）
        if nev + 2 > n {
            return Err(format!(
                "nev={nev} 太大：要求 nev+2 <= N={n}（小问题请用 DenseSolver）"
            ));
        }
        // `ncv = min(n, max(2·nev+1, ncv_min))`（对齐 scipy 的 choose_ncv）
        let ncv = (2 * nev + 1).max(self.ncv_min).min(n);
        if ncv < nev + 2 {
            return Err(format!("ncv={ncv} 不满足 nev+2 <= ncv（nev={nev}）"));
        }
        let ncv_i32 = ncv as i32;
        // `LWORKL >= 3*NCV² + 6*NCV`（`dnaupd.f:248`），按**本次调用的实际 ncv** 分配。
        //
        // ⚠️⚠️ 这里踩过两个方向相反的坑：
        //
        // | 写法 | 后果 |
        // |---|---|
        // | 按本次 `ncv` 分配（最初）| `nev` 翻倍后 `ncv` 变大 ⇒ **slice 越界**（`34 > len 30`）|
        // | 按 `ncv_max = n` 分配（修上面的 bug）| `n=50000` 时 `3n²×8` = **60 GB** ⇒ `capacity overflow` |
        //
        // 正解：**每次 `dnaupd` 调用都用该次自己的 `ncv` 分配**。
        // `run_with_lu` 每次只跑一个固定的 `nev`，`ncv` 在函数内算完就不变，
        // 所以按它分配是安全的，也不需要预留 `n²`。
        let workl_len = (3 * ncv * ncv + 6 * ncv).max(1) as i32;
        let mut workl = vec![0.0f64; workl_len as usize];
        let mut workd = vec![0.0f64; 3 * n];
        let mut v = vec![0.0f64; n * ncv];
        let mut resid = vec![0.0f64; n];
        let mut iparam = vec![0i32; 11];
        let mut ipntr = vec![0i32; 14];

        iparam[0] = 1;   // ISHIFT
        let max_iter = if self.max_iter > 0 { self.max_iter } else { (n as i32).saturating_mul(10) };
        iparam[2] = max_iter;
        iparam[3] = 1;   // NB
        iparam[6] = 3;   // MODE = 3 → OP = (A − σI)⁻¹

        let bmat = b'I' as c_char;
        // WHICH: 'LM' = 模最大。MODE=3 时 ARPACK 变换后它对应『λ 最接近 σ』
        let which = [b'L' as c_char, b'M' as c_char];
        let mut ido = 0i32;
        let mut info = 0i32;

        // ── dnaupd 状态机 ──
        let mut iters = 0usize;
        let t_iter = std::time::Instant::now();
        loop {
            unsafe {
                ffi::dnaupd_(
                    &mut ido, &bmat, &n_i32, which.as_ptr(), &(nev as i32), &self.tol,
                    resid.as_mut_ptr(), &ncv_i32, v.as_mut_ptr(), &n_i32,
                    iparam.as_mut_ptr(), ipntr.as_mut_ptr(),
                    workd.as_mut_ptr(), workl.as_mut_ptr(), &workl_len, &mut info,
                    1, 2,
                );
            }
            if info < 0 {
                return Err(format!("dnaupd 参数错，info = {info}"));
            }
            if info == 1 {
                return Err(format!(
                    "dnaupd：达到最大迭代未收敛（max_iter={max_iter}, n={n}, nev={nev}, ncv={ncv}）"
                ));
            }
            if info == 3 {
                return Err("dnaupd：shift 无法在 max_iter 内应用".into());
            }
            if ido == 99 {
                break;
            }
            // ⚠️ `ido = -1` 与 `ido = 1` **都是** y ← OP·x
            // （`dnaupd.f:74-85`：-1 是「初始化阶段把起始向量压进 OP 的值域」，
            //   1 是正常迭代）。把两者当互斥会直接失败 —— 实测踩过。
            if ido == -1 || ido == 1 {
                // y = OP · x = (A − σI)⁻¹ x
                let xi = ipntr[0] as usize - 1;
                let yi = ipntr[1] as usize - 1;
                let x: Vec<f64> = workd[xi..xi + n].to_vec();
                let y = lu.solve(&x)?;
                workd[yi..yi + n].copy_from_slice(&y);
            } else if ido == 2 {
                // y = B·x。BMAT='I' ⇒ B = I ⇒ 直接复制
                let xi = ipntr[0] as usize - 1;
                let yi = ipntr[1] as usize - 1;
                workd.copy_within(xi..xi + n, yi);
            } else if ido == 3 {
                // IPARAM(1)=1（默认 shift 策略）时不会走到这里
                return Err("dnaupd 要求提供 shift（ido=3）；请用 IPARAM(1)=1".into());
            } else {
                return Err(format!("dnaupd 返回未知 ido={ido}"));
            }
            iters += 1;
            // ⚠️ 这里必须用**已解析的** `max_iter`（`n×10`），不能用字段 `self.max_iter`。
            // 字段默认 0 ⇒ 第一版阈值退化成 1000 次反向通信，于是大矩阵跑 ~90 s 就报
            // 「疑似死循环」，把「ARPACK 需要更多次 OP」误判成死循环（`EVAL03` §10 踩过）。
            if iters > (max_iter as usize) * 4 + 1000 {
                return Err(format!(
                    "dnaupd 反向通信次数异常多（{iters} 次，已跑 {:.1}s；\
                     max_iter={max_iter}, n={n}, nev={nev}, ncv={ncv}，疑似死循环）",
                    t_iter.elapsed().as_secs_f64()
                ));
            }
        }

        if std::env::var("SACORE_ARPACK_DEBUG").is_ok() {
            let nop = iparam[8]; // IPARAM(9) = 累计 OP 调用次数
            eprintln!("[arpack] dnaupd 完毕：反向通信 {iters} 次，ARPACK 记的 OP 调用 {nop} 次，{:?}",
                      t_iter.elapsed());
        }

        // ── dneupd 提取 ──
        let mut dr = vec![0.0f64; ncv];
        let mut di = vec![0.0f64; ncv];
        let mut z = vec![0.0f64; n * ncv];
        let mut select = vec![0i32; ncv];
        let mut workev = vec![0.0f64; 3 * ncv];
        let rvec = 1i32;
        let howmny = b'A' as c_char;
        unsafe {
            ffi::dneupd_(
                &rvec, &howmny, select.as_mut_ptr(), dr.as_mut_ptr(), di.as_mut_ptr(),
                z.as_mut_ptr(), &n_i32, &sigma, &0.0f64, workev.as_mut_ptr(),
                &bmat, &n_i32, which.as_ptr(), &(nev as i32), &self.tol,
                resid.as_mut_ptr(), &ncv_i32, v.as_mut_ptr(), &n_i32,
                iparam.as_mut_ptr(), ipntr.as_mut_ptr(),
                workd.as_mut_ptr(), workl.as_mut_ptr(), &workl_len, &mut info,
                1, 1, 2,
            );
        }
        if info != 0 {
            return Err(format!("dneupd 失败，info = {info}"));
        }
        if let Ok(dir) = std::env::var("SACORE_DUMP_Z") {
            use std::io::Write;
            let _ = std::fs::create_dir_all(&dir);
            // Z（n × ncv）
            if let Ok(mut f) = std::fs::File::create(format!("{dir}/Z.txt")) {
                let _ = writeln!(f, "# n={n} ncv={ncv} nev={nev} nconv={}", iparam[4]);
                for c in 0..ncv {
                    for r in 0..n {
                        let _ = writeln!(f, "{c} {r} {:.17e}", z[r + c * n]);
                    }
                }
            }
            // V（n × ncv，dnaupd 的 Krylov 基）
            if let Ok(mut f) = std::fs::File::create(format!("{dir}/V.txt")) {
                let _ = writeln!(f, "# n={n} ncv={ncv}");
                for c in 0..ncv {
                    for r in 0..n {
                        let _ = writeln!(f, "{c} {r} {:.17e}", v[r + c * n]);
                    }
                }
            }
            // DR/DI
            if let Ok(mut f) = std::fs::File::create(format!("{dir}/dr_di.txt")) {
                for i in 0..ncv { let _ = writeln!(f, "{i} {:.17e} {:.17e}", dr[i], di[i]); }
            }
        }

        // ── 解析 `dneupd` 的输出 ──
        //
        // ⚠️ **`Z` 对共轭对用两个相邻列编码**（`dneupd.f:85-103` 原文）：
        //
        // > the corresponding Ritz vectors will also come in conjugate pairs
        // > and the real and imaginary parts of these are represented in
        // > two consecutive columns of the array Z
        //
        // 即：`DI(i) != 0` 时，`Z(:,i)` 是实部、`Z(:,i+1)` 是虚部，
        // λ 的向量 = `Z(:,i) + j·Z(:,i+1)`；**必须跳过 i+1**（否则会重复计入）。
        //
        // `[实测]` 我最初的版本只取 `Z(:,i)` 的实部当实向量 ——
        // 那会把复极点的特征向量丢掉虚部（得到错误的残差），
        // 而且过滤条件 `|Im| < 1e-7` 直接把所有复极点扔了，所以那个 bug 一直没暴露。
        let nconv = iparam[4] as usize; // IPARAM(5) = 收敛个数
        if std::env::var("SACORE_Z_DEBUG").is_ok() {
            eprintln!("[dneupd] nconv={nconv} ncv={ncv} n={n} ldz={n}");
            // 打印 Z 的前两列各自的内积，判断哪两列才是「实部+虚部」配对
            let col = |c: usize| -> Vec<f64> { (0..n).map(|r| z[r + c * n]).collect() };
            let dot = |a: &[f64], b: &[f64]| -> f64 { a.iter().zip(b).map(|(x,y)| x*y).sum() };
            for c in 0..nconv.min(ncv).saturating_sub(1).min(6) {
                let a = col(c); let b = col(c + 1);
                let na = dot(&a,&a).sqrt(); let nb = dot(&b,&b).sqrt();
                eprintln!("  col{c}·col{}: |a|={na:.3e} |b|={nb:.3e} cos={:.3e}",
                          c+1, dot(&a,&b)/(na*nb).max(1e-30));
            }
            for i in 0..nconv.min(ncv) {
                eprintln!("  [{i}] dr={:+.10} di={:+.10}", dr[i], di[i]);
            }
        }
        let mut out = Vec::with_capacity(nconv);
        let mut i = 0usize;
        while i < nconv.min(ncv) {
            let lam = Complex64::new(dr[i], di[i]);
            let is_complex = di[i].abs() >= 1e-7;
            // 队尾的共轭对不能只有一列
            if is_complex && i + 1 >= nconv.min(ncv) {
                break;
            }
            // ⚠️⚠️ ARPACK 的 `Z` 布局（`dneupd.f:91-103`）—— **踩了很久才搞对**：
            //
            // > The complex Ritz vector associated with the Ritz value with
            // > **positive** imaginary part is stored in two consecutive columns.
            // > The first column holds the real part [...] the second column
            // > holds the imaginary part.
            //
            // `[实测]` ARPACK 输出 `dr/di` 时**负虚部在前**（见下），例如：
            //
            // ```text
            // [3] dr=+0.9826803507 di=-0.0022468920
            // [4] dr=+0.9826803507 di=+0.0022468920
            // ```
            //
            // 而 `Z` 的**那两列 `(3,4)`** 编码的是 **DI>0 那个**（即 `i=4`）的向量：
            // `v = Z(:,3) + j·Z(:,4)`，对应 `λ = 0.98268 + 0.00224j`。
            // 负虚部的 `λ` 取共轭。
            //
            // ⇒ 正确做法：在**共轭对的第一行**（`i` 且 `i+1` 是其共轭）
            // 读 `Z(:,i) + j·Z(:,i+1)`，然后**跳过两列**；
            // 并把当前 `DI` 的符号带到 `λ` 上（`v` 只在 DI>0 时是它）。
            //
            // ─────────────────────────────────────────────────────────────
            // ⚠️ `Z` 里的复极点特征向量**不可用**（实极点没问题）
            // ─────────────────────────────────────────────────────────────
            //
            // `[实测]` | 极点类型 | `A·v = λ·v` 偏差 |
            // |---|---|
            // | 实极点 | **1e-16 … 1e-12** ✅ |
            // | 复极点 | **0.09 … 1.8** ❌ |
            //
            // **解决方案：不要用这里的 `Z`，改用 `modart/eigenvector.rs` 的反迭代。**
            // `[实测]` 反迭代把复极点残差降到 **3.05e-15**（比 ARPACK 的实极点还准）。
            //
            // 架构：**ARPACK 只负责找极点**（已验证到 1e-9），
            // **特征向量一律用反迭代**（`inverse_iteration`）。
            //
            // 原始排查记录（未定位到 `dneupd` 内部哪一步）：
            //
            // `[实测]`（真实 SSM 7234 阶，k=12）：
            //
            // | 极点类型 | `A·v = λ·v` 偏差 |
            // |---|---|
            // | 实极点 | **1e-16 … 1e-12** ✅ |
            // | 复极点 | **1.47** ❌ |
            //
            // 已排除：
            // - 列优先 vs 行优先（改成 `z[r + i*n]` 后实极点仍对、复极点仍错）
            // - `DI` 符号取共轭（正/负/只用实部三种都试过，偏差 1.46–1.52）
            // - 极点本身（`dr/di` 与 scipy `eigs` **逐个吻合**，|λ| 到 1e-8）
            // - `Z` 的列归一（`col3`、`col4` 的模长 √(0.978²+0.210²) = 1.000，符合"实部+虚部"）
            //
            // ⇒ **极点识别可信（已验证），特征向量不可信**。
            // 因此 [`PoleRetain::All`] 目前只用于**极点分析**，
            // **不要**用它的特征向量算残差。`PoleRetain::RealPositive`（raves 的口径）
            // 完全不受影响 —— 实极点路径已验证到 1e-16。
            // ⚠️⚠️ **`Z` 是列优先**（Fortran）：`Z(LDZ, NCV)`，`LDZ = N`
            // （`dneupd.f:112-114`：`LDZ >= max(1, N)`）
            // ⇒ `Z(第 r 行, 第 i 列)` 在内存里是 `z[r + i*N]`。
            //
            // `[实测]` 我最初写成 `z[i*N + r]`（行优先）——
            // 那拿到的是完全错位的向量，判据 `A·v = λ·v` 的偏差高达 **0.66**。
            // 之所以没早发现：过滤条件只留实极点，而实极点的向量解析又是"看起来对"的
            // （实部独自分块时行/列优先的差异不会让 |v| 归零）。
            let at = |r: usize, col: usize| z[r + col * n];
            let vec: Vec<Complex64> = if is_complex {
                // ⚠️⚠️ **实测发现：`Z` 的两列顺序是 (虚部, 实部)，不是 (实部, 虚部)**！
                //
                // 证据（真实 SSM，λ = 0.99064641 − 0.02658494j）：
                //
                // | 量 | scipy 的 v+ | 我读的 col(i) | 我读的 col(i+1) |
                // |---|---|---|---|
                // | 与 scipy 实部的余弦 | 1.0 | **0.003**（垃圾）| **1.0000** |
                // | max | 4.0193e-02 | 4.9119e+00 | 4.0193e-02 |
                //
                // ⇒ `col(i+1)` 才是**实部**，`col(i)` 是**虚部**。
                // 我最初按 ARPACK 文档（"first column holds the real part"）写成
                // `(col(i), col(i+1))`，于是实部拿到了垃圾、虚部拿了实部。
                //
                // 拼起来：`v = Z(col i+1) + j·Z(col i)`。
                let mut v: Vec<Complex64> = (0..n)
                    .map(|r| Complex64::new(at(r, i + 1), at(r, i))).collect();
                // 当前行是 DI<0 ⇒ 它的向量是共轭
                if di[i] < 0.0 {
                    for c in v.iter_mut() { c.im = -c.im }
                }
                // 归一到「实部首分量为正」，避免同一模态因符号不同算成两个
                if let Some(c0) = v.first() {
                    if c0.re < 0.0 { for c in v.iter_mut() { c.re = -c.re; c.im = -c.im } }
                }
                v
            } else {
                (0..n).map(|r| Complex64::new(at(r, i), 0.0)).collect()
            };

            // 过滤（按 retain 策略）
            let keep = match self.retain {
                PoleRetain::RealPositive =>
                    // raves 的判据：正实极点（`decomposition.py:321`）
                    lam.re > 0.0 && !is_complex,
                PoleRetain::All => {
                    // 只要模 < 1（衰减），且不是"负实极点"（λ<0 意味能量每步翻符号）
                    let mag = lam.norm();
                    mag < 1.0 && (is_complex || lam.re > 0.0)
                }
            };
            if keep { out.push((lam, vec)) }
            i += if is_complex { 2 } else { 1 };
        }
        Ok(out)
    }
}

// ─────────────────────────────────────────────────────────────
// 关于「SSM 专用 O(M) 求解器」的尝试与结论（2026-12-05）
// ─────────────────────────────────────────────────────────────
//
// 动机：`[实测]` SSM（7234 阶、密度 1.6e-4）用**稠密** LU 要 419 MB、
// 每次回代约 21 ms；ARPACK 一轮 ~200 次反向通信 ⇒ 光线性求解就 4 s。
// 而 SuperLU 只要 0.082 ms（256×）。
//
// 我尝试利用「内部块是置换」这个结构做 O(M) 消元，**失败了**，原因值得记下来：
//
// | 我以为是 | 实际是 |
// |---|---|
// | 内部块是完整 `P×P` 置换 | 只有 **6874×6874**：120 行只连端点、120 列无内部来源 |
// | 置换有向无环（可前代）| **列 > 行 有 6994 处**、列 < 行只有 1320 处 ⇒ 不是三角 |
//
// `[实测]` 按那个假设做的消元，解的残差是 **14.8**（应当 < 1e-8），
// 即「能解出东西，但解是错的」——这正是最危险的失败模式。
// ⇒ 已删除该实现。判据在 `tests/ssm_solver.rs`（保留，供将来实现时用）。
//
// 当前策略：**稠密 LAPACK LU**，并加显式规模上限。
// 大场景（CR4 那种）需要真正的稀疏 LU（SuperLU 或自写带主元的稀疏分解），
// 已在 `crates/README.md` 列为待办。

/// 稠密 LU 的规模上限（**已不用于正式路径**：现在走稀疏 LU）。
///
/// 保留常量是给 `tests/ssm_solver.rs` 的历史判据用，说明「稠密路径的极限在哪」。
#[allow(dead_code)]
/// 稠密 LU 的规模上限。
///
/// `[实测]` 7234 阶：分解 419 MB / 0.98 s，回代 21 ms。
/// 按 `n²×8` 字节估，20000 阶就要 3.2 GB ⇒ 上限设 12000（约 1.15 GB）。
///
/// 超过上限时的报错会明确说明「需要稀疏求解器」，而不是默默吃爆内存。
pub const DENSE_LU_MAX_N: usize = 12_000;

/// `(A − σI)` 的**稀疏** LU 分解（Apple Sparse / Spark）。
///
/// # 为什么不用稠密 LAPACK
///
/// `[实测]` SSM 7234 阶、密度 1.6e-4：
///
/// | 方案 | 分解 | 每次求解 | 内存 |
/// |---|---|---|---|
/// | 稠密 `dgetrf` | 980 ms | 21 ms | **419 MB** |
/// | **Apple Sparse LU** | **26 ms** | **0.89 ms** | **0.4 MB** |
///
/// ARPACK 一轮约 200 次反向通信 ⇒ 稠密要 4 s，稀疏只要 0.18 s。
///
/// `transpose=true` 时对 `(A−σI)ᵀ` 分解（求左特征向量用）。
enum LuAny {
    Apple(crate::modart::sparselu::SparseLu),
    Super(crate::modart::sparselu::SparseLuSuper),
}

impl LuAny {
    fn solve(&self, b: &[f64]) -> Result<Vec<f64>> {
        match self {
            LuAny::Apple(lu) => lu.solve(b),
            LuAny::Super(lu) => lu.solve(b),
        }
    }
}

struct LuShifted {
    lu: LuAny,
    n: i32,
    /// 分解时用的 σ（`dneupd` 需要它做 back-transform）
    sigma: f64,
}

impl LuShifted {
    fn new(ssm: &Csr, sigma: f64, transpose: bool) -> Result<Self> {
        Self::new_backend(ssm, sigma, transpose, crate::modart::sparselu::LuBackend::Apple)
    }

    fn new_backend(ssm: &Csr, sigma: f64, transpose: bool,
                   backend: crate::modart::sparselu::LuBackend) -> Result<Self> {
        let n = ssm.rows;
        // ⚠️ 转置要在建分解前做：Apple 的 `attributes.transpose` 位域
        // 对 LU 的支持不明确，直接传转置后的矩阵更稳。
        let transposed;
        let src = if transpose {
            transposed = transpose_csr(ssm)?;
            &transposed
        } else {
            ssm
        };
        let lu = match backend {
            crate::modart::sparselu::LuBackend::Apple =>
                LuAny::Apple(crate::modart::sparselu::SparseLu::new(src, sigma)?),
            crate::modart::sparselu::LuBackend::SuperLu =>
                LuAny::Super(crate::modart::sparselu::SparseLuSuper::new(src, sigma)?),
        };
        Ok(Self { lu, n: n as i32, sigma })
    }

    fn solve(&self, x: &[f64]) -> Result<Vec<f64>> {
        let y = self.lu.solve(x)?;
        debug_assert_eq!(y.len(), self.n as usize);
        Ok(y)
    }
}

/// CSR 转置（行↔列）。
fn transpose_csr(a: &Csr) -> Result<Csr> {
    let (m, n) = (a.rows, a.cols);
    let mut counts = vec![0u32; n];
    for &c in &a.indices { counts[c as usize] += 1 }
    let mut indptr = vec![0u32; n + 1];
    for i in 0..n { indptr[i + 1] = indptr[i] + counts[i] }
    let mut cursor: Vec<u32> = indptr[..n].to_vec();
    let mut indices = vec![0u32; a.nnz()];
    let mut data = vec![0.0f32; a.nnz()];
    for r in 0..m {
        for p in a.indptr[r] as usize..a.indptr[r + 1] as usize {
            let c = a.indices[p] as usize;
            let pos = cursor[c] as usize;
            indices[pos] = r as u32;
            data[pos] = a.data[p];
            cursor[c] += 1;
        }
    }
    let out = Csr { rows: n, cols: m, indptr, indices, data };
    out.validate()?;
    Ok(out)
}

// ─────────────────────────────────────────────────────────────
// 给测试用的 LAPACK 直通（`tests/ssm_solver.rs` 需要独立复算残差）
// ─────────────────────────────────────────────────────────────

/// 直通 `dgetrf_`（LU 分解）。仅供测试与诊断使用。
///
/// # Safety
/// 指针必须指向足够长的 `n×n` 列优先缓冲。
pub unsafe fn lapack_dgetrf(
    m: *const i32, n: *const i32, a: *mut f64, lda: *const i32,
    ipiv: *mut i32, info: *mut i32,
) {
    ffi::dgetrf_(m, n, a, lda, ipiv, info)
}

/// 直通 `dgetrs_`（LU 回代）。仅供测试与诊断使用。
///
/// # Safety
/// `a`/`ipiv` 必须来自同一个 `dgetrf_` 调用。
pub unsafe fn lapack_dgetrs(
    n: *const i32, nrhs: *const i32, a: *const f64, lda: *const i32,
    ipiv: *const i32, b: *mut f64, ldb: *const i32, info: *mut i32,
) {
    let trans = b'N' as c_char;
    ffi::dgetrs_(&trans, n, nrhs, a, lda, ipiv, b, ldb, info, 1)
}

/// ARPACK 库可达性探针（**环境自证**）。
///
/// 用一个参数非法的 `dsaupd_` 调用触发参数检查：能拿到 `info < 0`
/// 就说明符号真的被解析并执行了（而不是链接期通过、运行时静默失败）。
pub fn probe_library() -> Result<String> {
    let n = 0i32;
    let mut ido = 0i32;
    let mut info = 0i32;
    let mut resid = [0.0f64];
    let mut v = [0.0f64];
    let mut iparam = [0i32; 11];
    let mut ipntr = [0i32; 14];
    let mut workd = [0.0f64; 3];
    let mut workl = [0.0f64; 16];
    let lworkl = 16i32;
    let ldv = 1i32;
    let nev = 1i32;
    let ncv = 1i32;
    let tol = 0.0f64;
    let bmat = b'I' as c_char;
    let which = [b'L' as c_char, b'M' as c_char];
    unsafe {
        ffi::dsaupd_(
            &mut ido, &bmat, &n, which.as_ptr(), &nev, &tol,
            resid.as_mut_ptr(), &ncv, v.as_mut_ptr(), &ldv,
            iparam.as_mut_ptr(), ipntr.as_mut_ptr(),
            workd.as_mut_ptr(), workl.as_mut_ptr(), &lworkl, &mut info,
            1, 2,
        );
    }
    if info >= 0 {
        return Err(format!(
            "ARPACK 探针返回 info={info}（期望 < 0 的参数错误）⇒ 符号可能未真正解析"
        ));
    }
    Ok(format!("ARPACK 符号可达（探针 info={info}）"))
}
