//! 极点求解器。
//!
//! # 两个实现，各有明确用途
//!
//! | 实现 | 用途 | 依据 |
//! |---|---|---|
//! | [`ArpackSolver`] | **生产**：大规模稀疏问题 | 动态链接 `tools/arpack/dist/libarpack_bundle.dylib` |
//! | [`DenseSolver`] | 小问题（patch < 50）兜底 | raves 在 `k >= N-1` 时会崩（REF01 的 V-N6）|
//!
//! # 为什么必须动态链接 ARPACK
//!
//! `[实测]` 系统 Accelerate **没有** ARPACK：
//! `nm -gU .../Accelerate | grep -icE "_dnaupd|_dsaupd|_dneupd|_dseupd"` → **0**。
//! 所以 `tools/arpack/` 自编了一份（7.4 MB，随仓库分发）。
//!
//! ⚠️ Fortran 符号名是**小写 + 后缀下划线**：`dnaupd_` / `dneupd_`。

//! 求解器的**门面**：真正的实现在 `arpack.rs`（ARPACK shift-invert）
//! 与 `dense.rs`（LAPACK `dgeev_`）。

use super::num_complex::Complex64;

pub use super::arpack::ArpackSolver;
pub use super::dense::DenseSolver;

/// 极点的 T60 换算与诊断。
/// 把极点的 T60 转回特征值模长（与 `t60` 互为逆运算）。
pub fn t60_to_eig_mag(t60: f64, energy_fs: f64) -> f64 {
    (-6.0 * 10f64.ln() / (t60 * energy_fs)).exp()
}

/// 对复数取模（避免调用方都去 import）。
pub fn mag(c: Complex64) -> f64 { c.norm() }
