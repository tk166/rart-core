# tools/arpack · 自包含的 ARPACK 动态库

MoD-ART 的极点搜索依赖 **ARPACK**（`scipy.sparse.linalg.eigs` 的底层）。
Rust 侧要动态链接它，但**系统不提供**：

`[实测]` 在 `/System/Library/Frameworks/Accelerate.framework` 里查
`_dnaupd / _dneupd / _dsaupd / _dseupd` → **0 个符号**（Apple 只给了部分 LAPACK）。

⇒ 本目录负责**自己编一份、随仓库分发**。用户不需要 Fortran 编译器、不需要 Homebrew。

---

## 产物

```
dist/
  libarpack_bundle.dylib   5.0 MB   ARPACK 本体（含静态编入的 gfortran 大部分符号）
  libgfortran.5.dylib      2.1 MB   Fortran 运行时
  libquadmath.0.dylib      352 KB   quad precision
                       ─────────
                       共 7.4 MB
```

**依赖仅剩系统自带**：

```
@rpath/libarpack_bundle.dylib
@loader_path/libgfortran.5.dylib      ← 同目录，可搬移
@loader_path/libquadmath.0.dylib      ← 同目录，可搬移
/System/Library/Frameworks/Accelerate.framework/...   ← 系统
/usr/lib/libSystem.B.dylib                            ← 系统
```

`[实测]` 把 `dist/*.dylib` 复制到任意目录（如 `/tmp/relocate_test/`），
`ctypes.CDLL` 仍能加载，四个 ARPACK 符号齐全。

---

## 构建

```bash
./build_arpack.sh
```

需要：`cmake`、`gfortran`（Homebrew 的 gcc 自带）、Xcode CLT。
耗时约 **1 分钟**（8 核）。

---

## 四个必须知道的坑（全部实测踩过）

### 坑 1：系统 Accelerate 没有 ARPACK

```bash
nm -gU /System/Library/Frameworks/Accelerate.framework/Versions/Current/Accelerate \
  | grep -icE "_dnaupd|_dsaupd|_dneupd|_dseupd"
# → 0
```

⇒ 不能用 `-framework Accelerate` 代替 ARPACK，必须自己编。

### 坑 2：必须「先静态库，再用 gfortran 链成 dylib」

直接让 CMake 出 `BUILD_SHARED_LIBS=ON` 时，**gfortran 运行时不会被静态编入**，
产物只有 327 KB 且仍依赖 `/opt/homebrew/.../libgfortran.5.dylib`。

正确做法：

```bash
cmake -DBUILD_SHARED_LIBS=OFF ...        # 先出 libarpack.a（455 KB）
gfortran -dynamiclib -o libarpack_bundle.dylib \
  -Wl,-all_load libarpack.a \
  -Wl,-force_load,$GF/libgfortran.a \
  -Wl,-force_load,$GF/libquadmath.a \
  -framework Accelerate -Wl,-dead_strip
```

验证：`nm libarpack_bundle.dylib | grep -c _gfortran_` → **1534**（不是 0）。

### 坑 3：用 clang 链接会失败

```
ld: symbol(s) not found for architecture arm64
  __gfortran_tand_r16 in libgfortran.a
  __gfortrani_ieee_class_helper_16 in libgfortran.a
```

clang 缺 `__float128` 的运行时支持。⇒ **必须用 gfortran 做链接器**。

### 坑 4（最隐蔽）：`install_name_tool -change` 会静默失效

两个原因叠加：

1. **路径字面不匹配**：`gfortran -print-file-name=libgfortran.a` 返回
   `/opt/homebrew/Cellar/gcc/16.2.0/bin/../lib/gcc/current/gcc/.../../../../libgfortran.a`（带 `..`），
   而 dylib 里记录的是符号链接解析后的 `/opt/homebrew/opt/gcc/lib/gcc/current/libgfortran.5.dylib`。
   ⇒ `-change` 找不到目标，**静默返回成功**。

   **修法**：从 `otool -L` 读出实际记录的路径，再据此 `-change`。

2. **刚 `cp` 完文件句柄未释放**时改会失败 ⇒ 加 `sleep 1` 并重试 3 次 + 断言。

为此脚本末尾有**硬断言**：

```bash
if otool -L libarpack_bundle.dylib | grep -q "/opt/homebrew"; then
  echo "❌ 仍有 /opt/homebrew 绝对路径依赖（换机器会挂）"; exit 1
fi
```

`[实测]` 没有这个断言时，第一次构建「看起来成功」但 `otool -L` 仍是绝对路径，
`dlopen` 因为本机正好有那个路径而侥幸通过 —— **换台机器就挂**。

### 坑 5：改完 install_name 必须 ad-hoc 重签名

```bash
codesign --force --sign - <file>
```

不做的话 `dlopen` 会直接把进程杀掉（实测：`Killed: 9`）。

---

## 在 Rust 里怎么用

`build.rs` 只写链接参数，**不参与编译**（避免重复编译）：

```rust
fn main() {
    // 允许用户替换 .dylib（LGPL 精神 + 便于升级）
    let dir = std::env::var("ARPACK_LIB_DIR")
        .unwrap_or_else(|_| concat!(env!("CARGO_MANIFEST_DIR"), "/../tools/arpack/dist").into());
    println!("cargo:rustc-link-search=native={dir}");
    println!("cargo:rustc-link-lib=dylib=arpack_bundle");
    // rpath 让可执行文件能找到同目录的 dylib
    println!("cargo:rustc-link-arg=-Wl,-rpath,{dir}");
    println!("cargo:rerun-if-changed={dir}");
}
```

Fortran 符号名是**小写 + 前后下划线**：`dnaupd_`、`dneupd_`、`dsaupd_`、`dseupd_`。
（不是 `_dnaupd` 也不是 `DNAUPD`。）

---

## 与 REF01 的关系

| 项 | 说明 |
|---|---|
| 用途 | 替代 Python 的 `scipy.sparse.linalg.eigs` |
| 对应 | `raves/src/utils/decomposition.py:314, 359` 的 `eigs(ssm, k, sigma=1.)` 与 `eigs(ssm.T, ...)` |
| 关键参数 | `sigma=1.`（shift-invert，加速求模最大极点） |
| 注意 | raves 会同时求**右**与**左**特征向量（转置再求一次）⇒ Rust 侧要调两次 |
| 小问题 | patch=6 时会触发 `k >= N-1` 的边界问题（REF01 V-N6）⇒ 用稠密 `eig` 兜底 |

详见 `doc/PLAN12_REF01的Rust重写_架构梳理与生态调研.md` §6.3。

---

## 许可

ARPACK-NG 是 **BSD-3-Clause**，可自由再分发（含二进制）。
本目录的构建脚本同样按仓库许可。

`libgfortran` / `libquadmath` 来自 GCC，采用 **GPL-3.0 with GCC Runtime Library Exception**，
该例外明确允许**随程序一起分发**而不使程序本身受 GPL 约束。
