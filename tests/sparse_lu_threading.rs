#![cfg(feature = "room")]
//! Apple Sparse 的线程安全边界（`[实测]`，不是文档抄的）。
//!
//! # 实测结论：**建分解不安全，求解安全**
//!
//! 用 C 直接测（`/tmp/mt2.c`，8 线程）：
//!
//! | 场景 | 结果 |
//! |---|---|
//! | 同一分解**并发求解**（8 线程 × 50 次） | ✅ 正常 |
//! | **并发建分解**（8 线程各自 `SparseFactor`） | ❌ **SIGSEGV** |
//!
//! Apple 头文件对线程安全**没有承诺**：`Sparse/Solve.h` 里唯一出现 "thread"
//! 的地方是「内部用多线程加速」（`:1251`）。
//!
//! ⇒ 本 crate 的处理：
//! - `SparseLu::new()` 用全局 `FACTOR_LOCK` 串行化
//! - `SparseLu::solve()` **不加锁**（实测安全；ARPACK 一轮 200 次求解，
//!   加锁会抹掉并行收益）
//!
//! # 这个测试的作用
//!
//! 如果哪天有人「优化」掉 `FACTOR_LOCK`，这里会直接 SIGSEGV —— 那就是判据。

use rart_core::modart::sparselu::SparseLu;
use rart_core::sabundle::Csr;
use std::sync::Arc;

fn tridiag(n: usize) -> Csr {
    let mut indptr = vec![0u32];
    let mut indices = Vec::new();
    let mut data = Vec::new();
    for i in 0..n {
        if i > 0 { indices.push((i - 1) as u32); data.push(-1.0f32) }
        indices.push(i as u32); data.push(4.0);
        if i + 1 < n { indices.push((i + 1) as u32); data.push(-1.0f32) }
        indptr.push(indices.len() as u32);
    }
    Csr { rows: n, cols: n, indptr, indices, data }
}

/// ★ 并发**建分解**必须不死（靠 `FACTOR_LOCK`）。
#[test]
fn concurrent_factorization_is_serialized() {
    let a = Arc::new(tridiag(300));
    let mut hs = Vec::new();
    for t in 0..8 {
        let a = Arc::clone(&a);
        hs.push(std::thread::spawn(move || {
            let lu = SparseLu::new(&a, 1.0).expect("建分解失败");
            let b: Vec<f64> = (0..300).map(|i| ((i * 7 + t) % 11) as f64 - 5.0).collect();
            let x = lu.solve(&b).expect("求解失败");
            assert!(x.iter().all(|v| v.is_finite()));
        }));
    }
    for h in hs { h.join().expect("线程 panic（可能 FACTOR_LOCK 被去掉了）") }
}

/// ★ 同一分解被**并发求解**必须正确（`unsafe impl Sync` 的依据）。
#[test]
fn concurrent_solve_on_shared_factor() {
    let a = tridiag(300);
    let lu = Arc::new(SparseLu::new(&a, 1.0).unwrap());
    // 参照解
    let b0: Vec<f64> = (0..300).map(|i| i as f64 + 1.0).collect();
    let x0 = lu.solve(&b0).unwrap();

    let mut hs = Vec::new();
    for _ in 0..8 {
        let lu = Arc::clone(&lu);
        let b0 = b0.clone();
        let x0 = x0.clone();
        hs.push(std::thread::spawn(move || {
            let x = lu.solve(&b0).unwrap();
            for (g, r) in x.iter().zip(&x0) {
                assert!((g - r).abs() < 1e-10, "并发求解结果不一致");
            }
        }));
    }
    for h in hs { h.join().unwrap() }
}
