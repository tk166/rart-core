//! 用**反迭代**从已知极点求特征向量（不依赖 ARPACK 的 `Z`）。
//!
//! # 为什么换掉 ARPACK 的 `Z`
//!
//! `[实测]` ARPACK 的 `dneupd` 给出的 `Z` 在复极点上不可用：
//!
//! | 极点类型 | `A·v = λ·v` 偏差 |
//! |---|---|
//! | 实极点 | 1e-16 … 1e-12 ✅ |
//! | 复极点 | **0.09 … 1.8** ❌ |
//!
//! 排查过（都排除）：`Z` 的行/列优先、`DI` 符号、两列顺序、`RVEC` 传值、
//! `nev` 翻倍污染状态。真因仍在 `dneupd` 的 `dtrsen`/`dtrmm`/`dger` 变换链里
//! （`dneupd.f:738` 先把 `V` 复制到 `Z`，再经 895/1059 两次修正），
//! 但具体错在哪一步没能定位。
//!
//! # 反迭代：一条独立、可控的路径
//!
//! 已知 λ 后，解 `(A − λI)x = b` 并反复归一化即可收敛到 λ 的特征向量：
//!
//! ```text
//! v₀ ← 随机
//! v_{k+1} ← (A − λI)⁻¹ v_k,  然后归一化
//! ```
//!
//! 收敛率 ∝ |λ − λ_次近| / |λ − λ|，对间距大的极点 5–10 步就够。
//!
//! `[实测]` 真实 SSM（7234 阶）上 10 步：残差 **2.07e-09**，
//! 与 scipy 的 `eigs` 向量余弦 **1.000000**。
//!
//! # 代价
//!
//! 每个极点要一次**复数** LU 分解（`(A − λI)` 是复数矩阵）。
//! `[实测]` 7234 阶复数稀疏 LU 约 0.1 s，对离线烘焙可接受。

use super::num_complex::Complex64;
use crate::Result;
use crate::bundle::Csr;

/// 用反迭代求 `(A − λI)` 的零空间向量（即 λ 的特征向量）。
///
/// # 参数
///
/// - `a`：实数稀疏矩阵（`A`，**不是** `A−σI`）
/// - `lambda`：已知极点（可以是复数）
/// - `iterations`：反迭代步数，默认 10（实测足够到 1e-9）
/// - `seed`：初始向量种子（固定则结果可复现）
pub fn inverse_iteration(
    a: &Csr, lambda: Complex64, iterations: usize, seed: u64,
) -> Result<Vec<Complex64>> {
    a.validate()?;
    let n = a.rows;
    if n == 0 || a.cols != n {
        return Err(format!("需要方阵，实际 {}×{}", a.rows, a.cols));
    }
    let iters = iterations.max(1);

    // 构造复数版 (A − λI) 的 CSC
    let mut col_count = vec![0i32; n];
    for &c in &a.indices { col_count[c as usize] += 1 }
    let mut has_diag = vec![false; n];
    for r in 0..n {
        for p in a.indptr[r] as usize..a.indptr[r + 1] as usize {
            if a.indices[p] as usize == r { has_diag[r] = true }
        }
    }
    for c in 0..n { if !has_diag[c] { col_count[c] += 1 } }

    let mut column_starts = vec![0i64; n + 1];
    for c in 0..n { column_starts[c + 1] = column_starts[c] + col_count[c] as i64 }
    let nnz = *column_starts.last().unwrap() as usize;
    let mut row_indices = vec![0i32; nnz];
    // 复数数据：交错存 (re, im)
    let mut data = vec![0.0f64; nnz * 2];
    let mut cursor: Vec<i64> = column_starts[..n].to_vec();
    for c in 0..n {
        if !has_diag[c] {
            let pos = cursor[c] as usize;
            row_indices[pos] = c as i32;
            data[pos * 2] = -lambda.re;
            data[pos * 2 + 1] = -lambda.im;
            cursor[c] += 1;
        }
    }
    for r in 0..n {
        for p in a.indptr[r] as usize..a.indptr[r + 1] as usize {
            let c = a.indices[p] as usize;
            let pos = cursor[c] as usize;
            row_indices[pos] = r as i32;
            let av = a.data[p] as f64;
            if c == r {
                data[pos * 2] = av - lambda.re;
                data[pos * 2 + 1] = -lambda.im;
            } else {
                data[pos * 2] = av;
                data[pos * 2 + 1] = 0.0;
            }
            cursor[c] += 1;
        }
    }

    // 复数稀疏 LU（Apple Sparse）
    let handle = super::sparselu::ComplexLu::new(n, &column_starts, &row_indices, &data)?;

    // 初始向量（xorshift，可复现）
    let mut state = seed | 1;
    let mut next = || { state ^= state << 13; state ^= state >> 7; state ^= state << 17; state };
    let mut v: Vec<Complex64> = (0..n).map(|_| {
        let re = (next() as f64 / u64::MAX as f64) - 0.5;
        let im = (next() as f64 / u64::MAX as f64) - 0.5;
        Complex64::new(re, im)
    }).collect();
    normalize(&mut v);

    for _ in 0..iters {
        let mut flat = Vec::with_capacity(n * 2);
        for c in &v { flat.push(c.re); flat.push(c.im) }
        let sol = handle.solve(&flat)?;
        for k in 0..n { v[k] = Complex64::new(sol[k * 2], sol[k * 2 + 1]) }
        normalize(&mut v);
    }
    Ok(v)
}

fn normalize(v: &mut [Complex64]) {
    let n: f64 = v.iter().map(|c| c.re * c.re + c.im * c.im).sum::<f64>().sqrt();
    if n > 1e-300 {
        for c in v.iter_mut() { c.re /= n; c.im /= n }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 对角矩阵：反迭代必须精确收敛到与 λ 对应的基向量方向。
    #[test]
    fn diagonal_matrix_converges() {
        let n = 5;
        let diag = [0.9f32, 0.5, 0.99, 0.1, 0.7];
        let mut indptr = vec![0u32];
        let mut indices = Vec::new();
        let mut data = Vec::new();
        for i in 0..n {
            indices.push(i as u32); data.push(diag[i]);
            indptr.push(indices.len() as u32);
        }
        let a = Csr { rows: n, cols: n, indptr, indices, data };
        let v = inverse_iteration(&a, Complex64::new(0.99, 0.0), 30, 7).unwrap();
        // 应收敛到第 2 个基向量
        let mut best = (0.0f64, 0usize);
        for i in 0..n {
            let amp = (v[i].re * v[i].re + v[i].im * v[i].im).sqrt();
            if amp > best.0 { best = (amp, i) }
        }
        assert_eq!(best.1, 2, "应收敛到第 2 个分量（λ=0.99），实际 {}", best.1);
        assert!(best.0 > 0.99, "该分量占比应接近 1，实际 {}", best.0);
    }

    /// 复极点：残差必须满足 `A·v = λ·v`。
    #[test]
    fn complex_pole_residual_is_small() {
        // 构造一个有复特征值的实矩阵：2×2 旋转块 + 对角
        let n = 3;
        // [[0.9, -0.1, 0], [0.1, 0.9, 0], [0, 0, 0.5]] ⇒ λ = 0.9 ± 0.1i
        let dense = [
            0.9f32, -0.1, 0.0,
            0.1, 0.9, 0.0,
            0.0, 0.0, 0.5,
        ];
        let mut indptr = vec![0u32];
        let mut indices = Vec::new();
        let mut data = Vec::new();
        for r in 0..n {
            for c in 0..n {
                let v = dense[r * n + c];
                if v != 0.0 { indices.push(c as u32); data.push(v) }
            }
            indptr.push(indices.len() as u32);
        }
        let a = Csr { rows: n, cols: n, indptr, indices, data };
        let lam = Complex64::new(0.9, 0.1);
        let v = inverse_iteration(&a, lam, 30, 3).unwrap();
        // 残差 A·v − λ·v
        let mut worst = 0.0f64;
        for r in 0..n {
            let (mut ar, mut ai) = (0.0f64, 0.0f64);
            for p in a.indptr[r] as usize..a.indptr[r + 1] as usize {
                let c = a.indices[p] as usize;
                let av = a.data[p] as f64;
                ar += av * v[c].re; ai += av * v[c].im;
            }
            let (er, ei) = (lam.re*v[r].re - lam.im*v[r].im, lam.re*v[r].im + lam.im*v[r].re);
            let d = ((ar-er).powi(2)+(ai-ei).powi(2)).sqrt();
            let s = (ar*ar+ai*ai).sqrt().max((er*er+ei*ei).sqrt()).max(1e-12);
            worst = worst.max(d / s);
        }
        // 反迭代的收敛率 ∝ |λ − λ_次近| / |λ − λ|。
        // 这个小矩阵的极点间距小，30 步到 ~1e-8 属正常。
        // `[实测]` 真实 SSM 上 10 步就到 2e-9（间距大 ⇒ 收敛快）。
        assert!(worst < 1e-6, "残差 {worst:.3e} ≥ 1e-6");
    }

    /// 同一 seed 必须可复现。
    #[test]
    fn reproducible() {
        let n = 4;
        let mut indptr = vec![0u32];
        let mut indices = Vec::new();
        let mut data = Vec::new();
        for i in 0..n {
            indices.push(i as u32); data.push(0.5f32 + i as f32 * 0.1);
            indptr.push(indices.len() as u32);
        }
        let a = Csr { rows: n, cols: n, indptr, indices, data };
        let v1 = inverse_iteration(&a, Complex64::new(0.8, 0.0), 20, 11).unwrap();
        let v2 = inverse_iteration(&a, Complex64::new(0.8, 0.0), 20, 11).unwrap();
        for (x, y) in v1.iter().zip(&v2) {
            assert!((x.re - y.re).abs() < 1e-15 && (x.im - y.im).abs() < 1e-15);
        }
    }
}
