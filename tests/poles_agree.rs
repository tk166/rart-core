#![cfg(feature = "room")]
//! `ArpackSolver` 与 `DenseSolver` 必须给出**同一批极点**。
//!
//! # 为什么这是必需的判据
//!
//! ARPACK 的反向通信状态机（`ido == -1` 时解 `(A−σI)⁻¹x`）非常容易写错，
//! 而写错的典型表现是**不报错、只给出错误的极点**。
//! 所以必须有一个独立的真值来源：LAPACK 的 `dgeev_` 做完整特征分解。
//!
//! `[实测]` 这个对照在本轮抓到了一处真实错误：`which` 参数按 `u8` 传递
//! 导致 ARPACK 看不到 `'LM'`，极点全是错的。

use rart_core::modart::dense::DenseSolver;
use rart_core::modart::arpack::ArpackSolver;
use rart_core::modart::PoleSolver;
use rart_core::sabundle::Csr;

fn csr_from(dense: &[f64], n: usize) -> Csr {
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

/// 非对称、对角占优、特征值各不相同的 12×12 矩阵。
///
/// 刻意让对角元有长有短（0.99…0.30），模拟 ART 的「有主极点 + 一堆快衰减极点」。
fn test_matrix(n: usize) -> Vec<f64> {
    let mut d = vec![0.0f64; n * n];
    for i in 0..n {
        // 对角：从 0.99 线性降到 0.30
        d[i * n + i] = 0.99 - (i as f64) * (0.69 / (n as f64 - 1.0));
        // 上三角弱耦合（保持非对称）
        for j in (i + 1)..n {
            d[i * n + j] = 0.01 * ((i + j) % 3) as f64;
        }
        // 下三角更弱（避免退化成近似对称）
        for j in 0..i {
            d[i * n + j] = 0.004 * ((i * 2 + j) % 4) as f64;
        }
    }
    d
}

#[test]
fn arpack_matches_dense_on_eigenvalues() {
    let n = 12;
    let m = test_matrix(n);
    let ssm = csr_from(&m, n);

    let dense = DenseSolver::default().solve(&ssm, n - 1, 1.0).unwrap();
    let arp = ArpackSolver::default().solve(&ssm, 6, 1.0).unwrap();

    // 取各自最大的 6 个 |λ|
    let mut dv: Vec<f64> = dense.right.iter().map(|(l, _)| l.re).collect();
    let mut av: Vec<f64> = arp.right.iter().map(|(l, _)| l.re).collect();
    dv.sort_by(|a, b| b.abs().partial_cmp(&a.abs()).unwrap());
    av.sort_by(|a, b| b.abs().partial_cmp(&a.abs()).unwrap());
    dv.truncate(6);

    assert_eq!(av.len(), 6, "ARPACK 应给出 6 个极点，实际 {av:?}");
    for (i, (a, d)) in av.iter().zip(&dv).enumerate() {
        assert!((a - d).abs() < 1e-4,
                "第 {i} 个极点不一致：ARPACK {a} vs DENSE {d}\nARPACK={av:?}\nDENSE={dv:?}");
    }
}

/// ARPACK 的极点必须也满足 `A·v = λ·v`（不能只对特征值，向量也要对）。
#[test]
fn arpack_eigenvectors_satisfy_definition() {
    let n = 12;
    let m = test_matrix(n);
    let ssm = csr_from(&m, n);
    let arp = ArpackSolver::default().solve(&ssm, 4, 1.0).unwrap();

    for (i, (lam, v)) in arp.right.iter().enumerate() {
        for r in 0..n {
            let mut av = 0.0f64;
            for c in 0..n { av += m[r * n + c] * v[c].re }
            let lv = lam.re * v[r].re;
            let scale = av.abs().max(lv.abs()).max(1e-12);
            assert!((av - lv).abs() / scale < 2e-3,
                    "模态 {i} 第 {r} 行：A·v={av} λ·v={lv}（λ={lam:?}）");
        }
    }
}

/// 左右极点必须配对一致（同一批特征值）。
#[test]
fn left_and_right_poles_match() {
    let n = 10;
    let ssm = csr_from(&test_matrix(n), n);
    let s = ArpackSolver::default().solve(&ssm, 5, 1.0).unwrap();
    assert_eq!(s.right.len(), s.left.len(), "左右数量必须相同");
    for i in 0..s.right.len() {
        let d = (s.right[i].0 - s.left[i].0).norm();
        assert!(d < 1e-6, "第 {i} 对左右极点不一致（差 {d}）");
    }
}

/// `σ` 落在特征值上时，`(A−σI)` 奇异 —— 必须报错而不是算出垃圾。
#[test]
fn singular_shift_is_reported() {
    let n = 4;
    let mut m = vec![0.0f64; n * n];
    for i in 0..n { m[i * n + i] = 0.5 }
    let ssm = csr_from(&m, n);
    let e = ArpackSolver::default().solve(&ssm, 2, 0.5).unwrap_err();
    assert!(e.contains("奇异"), "应报告奇异，实际：{e}");
}

/// `k >= N` 必须被拒绝（ARPACK 的硬约束），并提示用 DenseSolver。
#[test]
fn k_too_large_is_rejected() {
    let n = 4;
    let mut m = vec![0.0f64; n * n];
    for i in 0..n { m[i * n + i] = 0.9 - i as f64 * 0.1 }
    let ssm = csr_from(&m, n);
    let e = ArpackSolver::default().solve(&ssm, n, 1.0).unwrap_err();
    assert!(e.contains("DenseSolver"), "{e}");
}

/// 库可达性探针（环境自证）。
#[test]
fn library_is_reachable() {
    let msg = rart_core::modart::arpack::probe_library().expect("ARPACK 库应可加载");
    assert!(msg.contains("ARPACK"), "{msg}");
}

/// ★ 防止回归：`nev` 逼近 `N` 时必须**返回 Err**，不能让进程 SIGTRAP。
///
/// `[实测]` 违反 ARPACK 的 `NCV - NEV >= 2` 约束时，`dnaupd` 不是返回错误码，
/// 而是直接 abort（`signal: 5, SIGTRAP`）。这条测试锁住那道保护。
#[test]
fn nev_near_n_must_not_abort() {
    let n = 5;
    let mut m = vec![0.0f64; n * n];
    for i in 0..n { m[i * n + i] = 0.9 - i as f64 * 0.1 }
    let ssm = csr_from(&m, n);
    // k = n-1 ⇒ nev 可能翻倍到 n-2，但绝不能越过 n-2
    let r = ArpackSolver::default().solve(&ssm, n - 1, 1.0);
    // 要么成功，要么是干净的 Err —— 关键是不能崩
    match r {
        Ok(s) => assert!(!s.right.is_empty()),
        Err(e) => assert!(!e.is_empty(), "Err 信息不能为空"),
    }
}

/// 极小矩阵（2×2）也必须安全。
#[test]
fn tiny_matrix_is_safe() {
    let n = 2;
    let m = vec![0.9, 0.1, 0.05, 0.7];
    let ssm = csr_from(&m, n);
    // k=1 是唯一合法的选择
    let r = ArpackSolver::default().solve(&ssm, 1, 1.0);
    match r {
        Ok(s) => assert_eq!(s.right.len(), 1),
        Err(e) => assert!(!e.is_empty()),
    }
}
