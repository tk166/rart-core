#![cfg(feature = "room")]
//! `DenseSolver`（LAPACK `dgeev_`）的正确性。
//!
//! 判据必须能证伪：用**解析已知**特征值的矩阵，而不是「能跑就算过」。

use rart_core::modart::dense::DenseSolver;
use rart_core::modart::PoleSolver;
use rart_core::sabundle::Csr;

/// f32 存储带来的相对误差量级（`rart_core::sabundle::Csr` 的 data 是 f32）。
///
/// ⚠️ 判据必须按这个容差写：`0.99f32 as f64` = 0.9900000095367432，
/// 拿 1e-9 当容差会把正确实现判成错。
const F32_TOL: f64 = 1e-6;

/// 由行优先的稠密矩阵构造 CSR。
fn csr(dense: &[f64], n: usize) -> Csr {
    let mut indptr = vec![0u32];
    let mut indices = Vec::new();
    let mut data = Vec::new();
    for r in 0..n {
        for c in 0..n {
            let v = dense[r * n + c];
            if v != 0.0 {
                indices.push(c as u32);
                data.push(v as f32);
            }
        }
        indptr.push(indices.len() as u32);
    }
    Csr { rows: n, cols: n, indptr, indices, data }
}

/// 对角矩阵：特征值就是对角元，且必须按 |λ| 降序返回。
#[test]
fn diagonal_matrix_gives_exact_eigenvalues() {
    let n = 4;
    let diag = [0.9, 0.5, 0.99, 0.1];
    let mut d = vec![0.0; n * n];
    for i in 0..n { d[i * n + i] = diag[i] }
    let set = DenseSolver::default().solve(&csr(&d, n), 4, 1.0).unwrap();
    let got: Vec<f64> = set.right.iter().map(|(l, _)| l.re).collect();
    // 降序：0.99, 0.9, 0.5, 0.1
    let want = [0.99, 0.9, 0.5, 0.1];
    assert_eq!(got.len(), 4, "got = {got:?}");
    for (g, w) in got.iter().zip(&want) {
        assert!((g - w).abs() < F32_TOL, "特征值 {g} ≠ {w}（got = {got:?}）");
    }
}

/// 三角矩阵：特征值 = 对角元（非对称矩阵，`dgeev` 与 `dsyev` 在此分道）。
#[test]
fn triangular_matrix_eigenvalues_are_diagonal() {
    let n = 3;
    // 上三角，对角 0.8 / 0.3 / 0.6
    let d = vec![
        0.8, 0.5, 0.2,
        0.0, 0.3, 0.7,
        0.0, 0.0, 0.6,
    ];
    let set = DenseSolver::default().solve(&csr(&d, n), 3, 1.0).unwrap();
    let mut got: Vec<f64> = set.right.iter().map(|(l, _)| l.re).collect();
    got.sort_by(|a, b| b.partial_cmp(a).unwrap());
    for (g, w) in got.iter().zip([0.8, 0.6, 0.3]) {
        assert!((g - w).abs() < F32_TOL,
                "非对称矩阵的特征值应为 0.8/0.6/0.3，实际 {got:?}");
    }
}

/// 标定必须与 raves 的 `decomposition.py:443-459` 一致：
/// **`wᵀv == sample_rate`**（不是 1）。
///
/// # 为什么是 sample_rate
///
/// raves 的标定分三步：
///
/// ```python
/// calibration = einsum('ji,ji->i', left, right)   # wᵀv（未标定时）
/// calibration /= sample_rate                       # ← 关键
/// right /= sign(cal)·sqrt|cal|;  left /= sqrt|cal|
/// ```
///
/// 第一步与第三步合起来等价于把 `wᵀv` 标成 `sample_rate`。
///
/// ⚠️ 漏掉 `/= sample_rate` 时 `wᵀv` 会标成 1，残差量级差约 `fs` 倍
/// （实测 5000×）⇒ RAC 的 residue 太小、输出恒为零。
#[test]
fn left_right_eigenvectors_are_calibrated() {
    let n = 3;
    let d = vec![
        0.8, 0.5, 0.2,
        0.0, 0.3, 0.7,
        0.0, 0.0, 0.6,
    ];
    let s = DenseSolver::default();
    let want = s.sample_rate;
    let set = s.solve(&csr(&d, n), 3, 1.0).unwrap();
    for i in 0..set.right.len() {
        let v = &set.right[i].1;
        let w = &set.left[i].1;
        let dot: f64 = v.iter().zip(w).map(|(a, b)| a.re * b.re).sum();
        let rel = (dot - want).abs() / want;
        assert!(rel < 1e-9,
                "第 {i} 个模态的 wᵀv = {dot} ≠ sample_rate = {want}（相对误差 {rel:.2e}）");
    }
}

/// `A·v = λ·v` 必须成立（这才是特征向量真正的判据）。
#[test]
fn eigenpairs_satisfy_definition() {
    let n = 3;
    let d = vec![
        0.8, 0.5, 0.2,
        0.0, 0.3, 0.7,
        0.0, 0.0, 0.6,
    ];
    let set = DenseSolver::default().solve(&csr(&d, n), 3, 1.0).unwrap();
    for (i, (lam, v)) in set.right.iter().enumerate() {
        for r in 0..n {
            let mut av = 0.0f64;
            for c in 0..n { av += d[r * n + c] * v[c].re }
            let lv = lam.re * v[r].re;
            // 相对误差：λ·v 可能接近 0
            let scale = av.abs().max(lv.abs()).max(1e-12);
            assert!((av - lv).abs() / scale < 1e-5,
                    "模态 {i} 第 {r} 行：A·v = {av} ≠ λ·v = {lv}");
        }
    }
}

/// 复共轭对必须被跳过（RAC 的 RAVES 模式只要实极点）。
#[test]
fn complex_pairs_are_skipped() {
    // 2x2 旋转矩阵，特征值 ±i·0.9
    let d = vec![0.0, -0.9, 0.9, 0.0];
    let r = DenseSolver::default().solve(&csr(&d, 2), 2, 1.0);
    assert!(r.is_err(), "特征值全为复共轭时应该报错而不是返回空集");
    assert!(r.unwrap_err().contains("实极点"));
}

/// 超过 `max_n` 必须拒绝。
#[test]
fn exceeds_max_n_is_rejected() {
    let n = 20;
    let mut d = vec![0.0; n * n];
    for i in 0..n { d[i * n + i] = 0.9 }
    let s = DenseSolver { max_n: 10, ..Default::default() };
    let e = s.solve(&csr(&d, n), 2, 1.0).unwrap_err();
    assert!(e.contains("上限"), "{e}");
}

/// 非方阵必须拒绝。
#[test]
fn non_square_is_rejected() {
    let c = Csr { rows: 2, cols: 3, indptr: vec![0, 1, 2], indices: vec![0, 1], data: vec![1.0, 1.0] };
    assert!(DenseSolver::default().solve(&c, 1, 1.0).is_err());
}
