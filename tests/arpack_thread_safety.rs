#![cfg(feature = "room")]
//! ARPACK 的线程安全约束（`[实测]` 出来的，不是文档抄的）。
//!
//! # 现象
//!
//! `cargo test`（默认多线程）跑 `poles_agree.rs` 的 8 个用例，有 3 个失败；
//! `--test-threads=1` 全过。失败形态：
//!
//! ```text
//! dneupd 失败，info = -15
//! range end index 34 out of range for slice of length 30    ← workl 被别人写坏
//! ```
//!
//! ⇒ `dnaupd`/`dneupd` 内部有 Fortran SAVE 变量，**不是可重入的**。
//! `ArpackSolver` 用全局 `Mutex` 串行化。
//!
//! # 这个测试的作用
//!
//! 如果哪天有人「优化」掉那把锁，这个测试会立刻失败。

use rart_core::modart::arpack::ArpackSolver;
use rart_core::modart::PoleSolver;
use rart_core::sabundle::Csr;
use std::sync::Arc;

fn csr_from(dense: &[f64], n: usize) -> Csr {
    let mut indptr = vec![0u32];
    let mut indices = Vec::new();
    let mut data = Vec::new();
    for r in 0..n {
        for c in 0..n {
            let v = dense[r * n + c];
            if v != 0.0 { indices.push(c as u32); data.push(v as f32) }
        }
        indptr.push(indices.len() as u32);
    }
    Csr { rows: n, cols: n, indptr, indices, data }
}

fn matrix(n: usize) -> Vec<f64> {
    let mut d = vec![0.0f64; n * n];
    for i in 0..n {
        d[i * n + i] = 0.95 - (i as f64) * (0.6 / (n as f64 - 1.0));
        for j in (i + 1)..n { d[i * n + j] = 0.01 * ((i + j) % 3) as f64 }
        for j in 0..i { d[i * n + j] = 0.004 * ((i * 2 + j) % 4) as f64 }
    }
    d
}

/// 多线程并发求解必须**全部成功且结果一致**。
#[test]
fn concurrent_solves_are_serialized_and_correct() {
    let n = 14;
    let m = Arc::new(matrix(n));
    let ssm = Arc::new(csr_from(&m, n));

    // 参照解（在主线程算一次）
    let reference: Vec<f64> = ArpackSolver::default()
        .solve(&ssm, 4, 1.0).unwrap()
        .right.iter().map(|(l, _)| (l.re * 1e12).round() / 1e12).collect();

    // 8 个线程并发跑
    let mut handles = Vec::new();
    for _ in 0..8 {
        let ssm = Arc::clone(&ssm);
        handles.push(std::thread::spawn(move || {
            let s = ArpackSolver::default().solve(&ssm, 4, 1.0).unwrap();
            s.right.iter().map(|(l, _)| (l.re * 1e12).round() / 1e12).collect::<Vec<f64>>()
        }));
    }
    for (i, h) in handles.into_iter().enumerate() {
        let got = h.join().expect("线程不应 panic（说明 ARPACK 被并发破坏了）");
        assert_eq!(got.len(), reference.len(), "线程 {i} 的极点个数不对");
        for (a, b) in got.iter().zip(&reference) {
            assert!((a - b).abs() < 1e-9,
                    "线程 {i} 的结果与参照不一致：{a} vs {b}");
        }
    }
}
