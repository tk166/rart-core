#![cfg(feature = "room")]
//! **两种采样器的端到端对比**：raves 采样器是否让 T60 更接近 raves？
//!
//! # 判据
//!
//! | 采样器 | 预期 |
//! |---|---|
//! | `GoldenSpiral` | T60 偏长 8–49%（已知）|
//! | **`Raves`（复刻）** | 应**明显更接近** |
//!
//! 注意：不可能完全相等 —— raves 的 `sample_triangle` 用 `np.meshgrid` 生成
//! 格点，顺序与我的嵌套循环不同；而射线追踪只看"命中哪个 patch"，
//! 所以**顺序不影响结果**，理论上是逐位一致的。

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
    let mut tr: Vec<(usize, usize, f64)> = Vec::new();
    for line in lines {
        let v: Vec<f64> = line.split_whitespace().filter_map(|s| s.parse().ok()).collect();
        if v.len() >= 3 { tr.push((v[0] as usize - 1, v[1] as usize - 1, v[2])) }
    }
    tr.sort_by_key(|&(r, c, _)| (r, c));
    let mut cnt = vec![0u32; rows];
    for &(r, _, _) in &tr { cnt[r] += 1 }
    let mut ip = vec![0u32];
    for c in cnt { let x = *ip.last().unwrap(); ip.push(x + c) }
    rart_core::sabundle::Csr { rows, cols, indptr: ip,
        indices: tr.iter().map(|&(_, c, _)| c as u32).collect(),
        data: tr.iter().map(|&(_, _, v)| v as f32).collect() }
}

fn read_csv(path: &str) -> Vec<f64> {
    std::fs::read_to_string(path).unwrap()
        .split(|c: char| c == ',' || c == '\n')
        .filter_map(|s| s.trim().parse().ok()).collect()
}

fn raves_t60() -> std::collections::BTreeMap<usize, f64> {
    let txt = std::fs::read_to_string(d("sb12/MoD-ART.csv")).unwrap();
    let rows: Vec<&str> = txt.lines().filter(|l| !l.trim().is_empty()).collect();
    let mut out: std::collections::BTreeMap<usize, f64> = Default::default();
    for chunk in rows.chunks(3) {
        if chunk.len() < 3 { continue }
        let mut it = chunk[0].split(',');
        let b: usize = it.next().unwrap_or("0").trim().parse().unwrap_or(0);
        let t: f64 = it.next().unwrap_or("0").trim().parse().unwrap_or(0.0);
        let e = out.entry(b).or_insert(0.0);
        if t > *e { *e = t }
    }
    out
}

fn t60_of(dir: &str, band: usize) -> f64 {
    let kp = d(&format!("{dir}/ART_kernel_band_{band}.mtx"));
    common::require(&format!("{dir}/ART_kernel_band_{band}.mtx"));
    let delays: Vec<u32> = read_csv(&d(&format!("{dir}/path_delays.csv")))
        .iter().map(|&x| (FS * x) as u32).collect();
    let ss = rart_core::modart::ssm::build_ssm(&read_mtx(&kp), &delays).unwrap();
    use rart_core::modart::PoleSolver;
    let set = rart_core::modart::arpack::ArpackSolver::default().solve(&ss.ssm, 6, 1.0).unwrap();
    set.right.iter()
        .filter(|(l, _)| l.im.abs() < 1e-7 && l.re > 0.0 && l.re < 1.0)
        .map(|(l, _)| -6.0 / (l.re.log10() * FS))
        .fold(0.0f64, f64::max)
}

/// ★★ 复刻的 raves 采样器必须**显著优于**黄金螺旋。
#[test]
#[ignore = "requires raves fixture: sb12 + hi_golden + hi_raves"]
fn raves_sampler_closer_than_golden() {
    common::require_all(&["sb12/MoD-ART.csv",
                          "hi_raves/ART_kernel_band_1.mtx",
                          "hi_golden/ART_kernel_band_1.mtx"]);
    let rv = raves_t60();
    println!("{:>7} {:>11} {:>11} {:>10} {:>11} {:>10}",
             "频段", "raves", "golden", "偏差", "raves采样", "偏差");
    let (mut worst_g, mut worst_r) = (0.0f64, 0.0f64);
    for band in 1..=5usize {
        let r = rv.get(&band).copied().unwrap_or(f64::NAN);
        if r.is_nan() { continue }
        let tg = t60_of("hi_golden", band);
        let tr = t60_of("hi_raves", band);
        let dg = (tg - r).abs() / r;
        let dr = (tr - r).abs() / r;
        println!("{band:>7} {r:>11.4} {tg:>11.4} {:>9.1}% {tr:>11.4} {:>9.1}%",
                 dg * 100.0, dr * 100.0);
        worst_g = worst_g.max(dg);
        worst_r = worst_r.max(dr);
    }
    println!("\n最大偏差：golden {:.1}%  vs  raves采样 {:.1}%", worst_g*100.0, worst_r*100.0);
    assert!(worst_r < worst_g,
            "raves 采样器应优于黄金螺旋（{:.1}% vs {:.1}%）", worst_r*100.0, worst_g*100.0);
}
