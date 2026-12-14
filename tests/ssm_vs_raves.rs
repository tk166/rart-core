#![cfg(feature = "room")]
//! `build_ssm` 必须与 raves **逐元素一致**，由此得到的 T60 必须与 `MoD-ART.csv` 吻合。
//!
//! # 参考数据怎么来
//!
//! ```bash
//! /tmp/ravesenv/bin/python /tmp/cmp_ssm.py
//! #  → /tmp/sa_fixture/ssm_ref.mtx      （raves 自己 build_ssm 的产物）
//! #  → /tmp/sa_fixture/ssm_delays.csv   （整数延迟 m）
//! #  → /tmp/sa_fixture/raves_t60_band1.csv（raves 算出的 T60）
//! ```
//!
//! # 为什么这条判据最强
//!
//! 它是**逐元素**的：`(row, col, value)` 全等，不是「量级差不多」。
//! `build_ssm` 的循环里有一堆 `M - 2N`、`M - N` 之类的偏移，写错一个下标
//! 就只是移位链条错位——用 T60 去验可能只差几个百分点而看不出来。

use rart_core::modart::arpack::ArpackSolver;
use rart_core::modart::ssm::{build_ssm, eig_to_t60};
use rart_core::modart::PoleSolver;
use rart_core::sabundle::Csr;

mod common;

const ECHOGRAM_FS: f64 = 5000.0;

/// fixture 相对路径（`S0-A`：不再写死 `/tmp`）。
fn d(rel: &str) -> String { common::s(&common::path(rel)) }

fn read_mtx(path: &str) -> Csr {
    let txt = std::fs::read_to_string(path).unwrap();
    let mut lines = txt.lines().filter(|l| !l.trim().is_empty() && !l.starts_with('%'));
    let d: Vec<usize> = lines.next().unwrap().split_whitespace()
        .filter_map(|s| s.parse().ok()).collect();
    let (rows, cols) = (d[0], d[1]);
    let mut trips: Vec<(usize, usize, f64)> = Vec::new();
    for line in lines {
        let v: Vec<f64> = line.split_whitespace().filter_map(|s| s.parse().ok()).collect();
        if v.len() >= 3 && v[0] >= 1.0 && v[1] >= 1.0 {
            trips.push((v[0] as usize - 1, v[1] as usize - 1, v[2]));
        }
    }
    trips.sort_by_key(|&(r, c, _)| (r, c));
    let mut counts = vec![0u32; rows];
    for &(r, _, _) in &trips { counts[r] += 1 }
    let mut indptr = vec![0u32];
    for c in counts { let last = *indptr.last().unwrap(); indptr.push(last + c) }
    let indices: Vec<u32> = trips.iter().map(|&(_, c, _)| c as u32).collect();
    let data: Vec<f32> = trips.iter().map(|&(_, _, v)| v as f32).collect();
    Csr { rows, cols, indptr, indices, data }
}

fn read_delays(path: &str) -> Vec<u32> {
    std::fs::read_to_string(path).unwrap()
        .lines().filter(|l| !l.trim().is_empty())
        .filter_map(|l| l.trim().parse().ok()).collect()
}

fn read_t60(path: &str) -> Vec<f64> {
    std::fs::read_to_string(path).unwrap()
        .lines().filter(|l| !l.trim().is_empty())
        .filter_map(|l| l.trim().parse().ok()).collect()
}

/// `S0-A`：缺数据 ⇒ **panic**（以前是 `return`，让用例假通过）。
fn ready() { common::require_all(&["ssm_ref.mtx", "ssm_delays.csv"]); }

/// ★ 逐元素对比：与 raves 的 `build_ssm` 完全一致。
#[test]
#[ignore = "requires raves fixture: ssm_ref.mtx / ssm_delays.csv"]
fn ssm_matches_raves_element_wise() {
    ready();
    let kernel = read_mtx(&d("sb12/ART_kernel_band_1.mtx"));
    let delays = read_delays(&d("ssm_delays.csv"));
    let mine = build_ssm(&kernel, &delays).unwrap();
    let refr = read_mtx(&d("ssm_ref.mtx"));

    assert_eq!(mine.size, refr.rows, "状态空间维数不一致");
    assert_eq!(mine.size, refr.cols);
    println!("SSM {}×{}，nnz 我方 = {}，raves = {}", mine.size, mine.size, mine.ssm.nnz(), refr.nnz());

    // 逐行逐列比较（稀疏版：各自只存非零，所以对比 (row, col) 集合与值）
    let to_map = |c: &Csr| -> std::collections::BTreeMap<(u32, u32), f64> {
        let mut m = std::collections::BTreeMap::new();
        for r in 0..c.rows {
            for p in c.indptr[r] as usize..c.indptr[r + 1] as usize {
                m.insert((r as u32, c.indices[p]), c.data[p] as f64);
            }
        }
        m
    };
    let a = to_map(&mine.ssm);
    let b = to_map(&refr);

    let mut only_mine = Vec::new();
    let mut only_raves = Vec::new();
    let mut diff_val = Vec::new();
    for (k, v) in &a {
        match b.get(k) {
            None => only_mine.push((*k, *v)),
            Some(rv) if (v - rv).abs() > 1e-6 => diff_val.push((*k, *v, *rv)),
            _ => {}
        }
    }
    for (k, v) in &b {
        if !a.contains_key(k) { only_raves.push((*k, *v)) }
    }

    assert!(only_mine.is_empty(),
            "我方多出 {} 个元素，前 5 个：{:?}", only_mine.len(), &only_mine[..only_mine.len().min(5)]);
    assert!(only_raves.is_empty(),
            "raves 多出 {} 个元素，前 5 个：{:?}", only_raves.len(), &only_raves[..only_raves.len().min(5)]);
    assert!(diff_val.is_empty(),
            "{} 个元素值不同，前 5 个：{:?}", diff_val.len(), &diff_val[..diff_val.len().min(5)]);
    println!("✅ 与 raves 逐元素一致（{} 个非零）", a.len());
}

/// ★ T60 逐值对拍：用我们的 SSM 求极点，T60 必须与 `MoD-ART.csv` 吻合。
///
/// 判据：前 4 个模态的 T60 相对误差 < 2%。
/// `[实测]` 延迟取整（truncate）带来约 0.1–1% 的偏差，所以不能要求 1e-6。
#[test]
#[ignore = "requires raves fixture: ssm_delays.csv / raves_t60_band1.csv"]
fn t60_matches_raves_within_rounding() {
    ready();
    let kernel = read_mtx(&d("sb12/ART_kernel_band_1.mtx"));
    let delays = read_delays(&d("ssm_delays.csv"));
    let mine = build_ssm(&kernel, &delays).unwrap();
    let raves_t60 = read_t60(&d("raves_t60_band1.csv"));

    // 7234 阶：ARPACK 才能做
    let s = ArpackSolver::default().solve(&mine.ssm, 6, 1.0).unwrap();
    let mut my_t60: Vec<f64> = (0..s.right.len())
        .map(|i| eig_to_t60(s.right[i].0.re, ECHOGRAM_FS))
        .collect();
    my_t60.sort_by(|a, b| b.partial_cmp(a).unwrap());

    println!("{:>4} {:>12} {:>12} {:>10}", "#", "我方 T60", "raves T60", "相对误差");
    let n = my_t60.len().min(raves_t60.len()).min(4);
    for i in 0..n {
        let rel = (my_t60[i] - raves_t60[i]).abs() / raves_t60[i];
        println!("{:>4} {:>12.6} {:>12.6} {:>9.3}%", i, my_t60[i], raves_t60[i], rel * 100.0);
        assert!(rel < 0.02,
                "第 {i} 个 T60 相对误差 {:.3}% ≥ 2%（我方 {:.6} vs raves {:.6}）",
                rel * 100.0, my_t60[i], raves_t60[i]);
    }
    println!("✅ 前 {n} 个模态的 T60 与 raves 吻合（< 2%）");
}

/// 用**平均反射间隔**算 T60 的老判据必须失效 —— 这里证明 SSM 才是对的单位。
#[test]
#[ignore = "requires raves fixture: ssm_delays.csv"]
fn ssm_time_unit_is_echogram_fs_not_free_path() {
    ready();
    let kernel = read_mtx(&d("sb12/ART_kernel_band_1.mtx"));
    let delays = read_delays(&d("ssm_delays.csv"));
    let mine = build_ssm(&kernel, &delays).unwrap();
    let s = ArpackSolver::default().solve(&mine.ssm, 2, 1.0).unwrap();
    let lam = s.right[0].0.re;

    let t_ssm = eig_to_t60(lam, ECHOGRAM_FS);
    // 错误口径：拿 ART kernel 的极点、用自由程当时间单位
    let free_path_fs = 1.0 / ((4.0 * 144.0 / 180.0) / 343.2);
    let t_wrong = eig_to_t60(lam, free_path_fs);
    println!("同一 λ：SSM 口径 T60 = {t_ssm:.4} s；自由程口径 = {t_wrong:.4} s");
    assert!((t_ssm - t_wrong).abs() > 0.5,
            "两种口径必须显著不同（否则说明 SSM 没起作用）");
}
