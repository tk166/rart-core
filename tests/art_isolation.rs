#![cfg(feature = "room")]
//! **隔离实验**：把「核」和「SSM+极点」两步分开验证。
//!
//! # 为什么要这个
//!
//! 端到端比对显示自研 ART 的主极点 T60 比 raves 长 **49%**。
//! 但：
//! - 核的**非零图案 1200/1200 完全相同**
//! - 核的**值比中位数 1.032**（只差 3%）
//! - 路径长度 mean 差 **1%**
//!
//! ⇒ 3% 的核差 → 49% 的 T60 差，这是**近临界系统的放大**（λ→1 时
//! `T60 ∝ 1/ln|λ|` 对 |λ| 极敏感）。
//!
//! 本测试做**控制实验**：喂 **raves 自己的核 + delays** 给我的 SSM+ARPACK，
//! 必须复现出 raves 的 T60。若复现成功 ⇒ 我的 SSM/极点没问题，
//! 49% 全归因于 ART 的 3% 采样偏差。

use std::path::Path;

mod common;

/// fixture 相对路径（S0-A：不再写死 `/tmp`）。
fn d(rel: &str) -> String { common::s(&common::path(rel)) }

const FS: f64 = 5000.0;

fn read_mtx(path: &str) -> rart_core::sabundle::Csr {
    let txt = std::fs::read_to_string(path).unwrap();
    let mut lines = txt.lines().filter(|l| !l.trim().is_empty() && !l.starts_with('%'));
    let d: Vec<usize> = lines.next().unwrap().split_whitespace()
        .filter_map(|s| s.parse().ok()).collect();
    let (rows, cols) = (d[0], d[1]);
    let mut trips: Vec<(usize, usize, f64)> = Vec::new();
    for line in lines {
        let v: Vec<f64> = line.split_whitespace().filter_map(|s| s.parse().ok()).collect();
        if v.len() >= 3 { trips.push((v[0] as usize - 1, v[1] as usize - 1, v[2])) }
    }
    trips.sort_by_key(|&(r, c, _)| (r, c));
    let mut counts = vec![0u32; rows];
    for &(r, _, _) in &trips { counts[r] += 1 }
    let mut indptr = vec![0u32];
    for c in counts { let last = *indptr.last().unwrap(); indptr.push(last + c) }
    rart_core::sabundle::Csr { rows, cols, indptr,
        indices: trips.iter().map(|&(_, c, _)| c as u32).collect(),
        data: trips.iter().map(|&(_, _, v)| v as f32).collect() }
}

fn read_csv(path: &str) -> Vec<f64> {
    std::fs::read_to_string(path).unwrap()
        .split(|c: char| c == ',' || c == '\n')
        .filter_map(|s| s.trim().parse().ok()).collect()
}

/// ★★ **控制实验**：raves 的核 + raves 的 delays → 我的 SSM+ARPACK → 必须得到 raves 的 T60。
///
/// 若这条通过，说明「SSM + 极点」这条链对 raves 数据是**精确复现**的，
/// 端到端 49% 的偏差全部来自 ART 的 3% 采样差。
#[test]
#[ignore = "requires raves fixture: sb12"]
fn raves_kernel_through_my_ssm_reproduces_raves_t60() {
    common::require_all(&["sb12/MoD-ART.csv"]);
    // raves 自己的 T60（真值）
    let txt = std::fs::read_to_string(d("sb12/MoD-ART.csv")).unwrap();
    let rows: Vec<&str> = txt.lines().filter(|l| !l.trim().is_empty()).collect();
    let mut raves: std::collections::BTreeMap<usize, f64> = Default::default();
    for chunk in rows.chunks(3) {
        if chunk.len() < 3 { continue }
        let mut it = chunk[0].split(',');
        let b: usize = it.next().unwrap_or("0").trim().parse().unwrap_or(0);
        let t: f64 = it.next().unwrap_or("0").trim().parse().unwrap_or(0.0);
        let e = raves.entry(b).or_insert(0.0);
        if t > *e { *e = t }
    }

    let delays: Vec<u32> = read_csv(&d("sb12/path_delays.csv"))
        .iter().map(|&x| (FS * x) as u32).collect();

    println!("{:>7} {:>14} {:>14} {:>9}", "频段", "我的(T60)", "raves(T60)", "偏差");
    let mut worst = 0.0f64;
    for band in 1..=5usize {
        let kp = d(&format!("sb12/ART_kernel_band_{band}.mtx"));
        if !std::path::Path::new(&kp).exists() { continue }
        let kernel = read_mtx(&kp);
        let ss = rart_core::modart::ssm::build_ssm(&kernel, &delays).unwrap();
        use rart_core::modart::PoleSolver;
        let set = rart_core::modart::arpack::ArpackSolver::default()
            .solve(&ss.ssm, 6, 1.0).unwrap();
        let mine = set.right.iter()
            .filter(|(l, _)| l.im.abs() < 1e-7 && l.re > 0.0 && l.re < 1.0)
            .map(|(l, _)| -6.0 / (l.re.log10() * FS))
            .fold(0.0f64, f64::max);
        let r = raves.get(&band).copied().unwrap_or(f64::NAN);
        let rel = (mine - r).abs() / r;
        println!("{band:>7} {mine:>14.6} {r:>14.6} {:>8.4}%", rel * 100.0);
        worst = worst.max(rel);
    }
    println!("\n最大偏差 {:.4}%（判据 <1%）", worst * 100.0);
    assert!(worst < 0.01,
            "用 raves 自己的核，我的 SSM+极点仍差 {:.4}% ⇒ SSM 或极点有问题", worst * 100.0);
}
