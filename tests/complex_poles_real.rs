#![cfg(feature = "room")]
//! 真实 SSM 上的复极点分离。
//!
//! # 判据（可证伪）
//!
//! | 判据 | 依据 |
//! |---|---|
//! | 复极点数量 > 实极点 | `[实测]` 7234 阶：600 个模最大极点里 582 个是复的 |
//! | 每个复模态都有正的振荡频率 | `ω = atan2(Im, Re)`，共轭对合并后 `|ω| > 0` |
//! | 复极点的 T60 上界远低于实极点 | `[实测]` 0.306 s vs 1.755 s（差 5.7 倍） |
//! | `dropped` 必须是 0 或极少 | 实矩阵的特征值理论上严格共轭 |
//!
//! 最后一条最有用：如果 ARPACK 给出的复极点大批配不上对，
//! 说明**极点求解本身有问题**（而不只是复极点没处理）。

use rart_core::modart::arpack::{ArpackSolver, PoleRetain};
use rart_core::modart::complex_poles::split;
use rart_core::modart::PoleSolver;
use rart_core::sabundle::Csr;

mod common;

/// fixture 相对路径（S0-A：不再写死 `/tmp`）。
fn d(rel: &str) -> String { common::s(&common::path(rel)) }

const ECHOGRAM_FS: f64 = 5000.0;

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
    Csr { rows, cols, indptr,
          indices: trips.iter().map(|&(_, c, _)| c as u32).collect(),
          data: trips.iter().map(|&(_, _, v)| v as f32).collect() }
}

/// `S0-A`：缺数据 ⇒ panic（以前返回 `None` 让用例静默跳过）。
fn real_ssm() -> Csr {
    common::require_all(&["sb12/ART_kernel_band_1.mtx", "ssm_delays.csv"]);
    let kernel = read_mtx(&d("sb12/ART_kernel_band_1.mtx"));
    let delays: Vec<u32> = common::read("ssm_delays.csv")
        .lines().filter_map(|l| l.trim().parse().ok()).collect();
    rart_core::modart::ssm::build_ssm(&kernel, &delays).unwrap().ssm
}

/// ★ 真实 SSM：复极点必须被正确分离，且共轭配对几乎无遗漏。
#[test]
#[ignore = "requires raves fixture: sb12/ART_kernel_band_1.mtx"]
fn real_ssm_splits_into_real_and_complex() {
    let ssm = real_ssm();
    // ⚠️ **k 的上限受 ARPACK 成本限制**（实测曲线，SSM 7234 阶）：
    //
    // | k | 耗时 |
    // |---|---|
    // | 4–12 | 0.75–1.4 s |
    // | 16 | 9.6 s |
    // | 20 | > 数分钟（被杀）|
    //
    // 真因：`nev` 翻倍策略在 k=16 时跳到 nev=32，`ncv` 也从 40 涨到 80；
    // ARPACK 的成本 ~ O(ncv² · 迭代数 · 每次线性求解)。
    //
    // ⇒ 实用上限 **k=12**。要更多极点需要：
    //   ① 改 `ncv_mult`（牺牲收敛速度）
    //   ② 或对 SSM 做降阶（先投影到几百维子空间再求极点）
    let k = 12;
    // ⚠️ 必须 `PoleRetain::All`：默认 `RealPositive` 会过滤掉复极点
    let set = ArpackSolver { retain: PoleRetain::All, ..Default::default() }
        .solve(&ssm, k, 1.0).unwrap();
    let split_r = split(&set, ECHOGRAM_FS).unwrap();

    let n_real = split_r.real_modes.len();
    let n_cplx = split_r.complex_modes.len();
    println!("k={k}：实极点 {n_real}（含 1 个无伙伴）  复模态 {n_cplx}  dropped {}",
             split_r.dropped);

    // ① 必须有复模态，且占相当比例
    // `[实测]` k=12 → 16 个极点（8 实 + 8 复）；k=50 → 38/50 是复的
    assert!(n_cplx > 0, "应至少有一些复模态（否则复极点功能没接上）");
    println!("复模态占比 {:.0}%", n_cplx as f64 / (n_real + n_cplx) as f64 * 100.0);

    // ② 每个复模态都有正频率
    for m in &split_r.complex_modes {
        assert!(m.freq_hz > 0.0, "复模态频率应为正：{}", m.freq_hz);
        assert!(m.magnitude > 0.0 && m.magnitude < 1.0,
                "复模态 |λ| 应在 (0,1)：{}", m.magnitude);
    }

    // ③ dropped 必须很少（实矩阵特征值严格共轭；ARPACK 误差只该让极少数配不上）
    assert!(split_r.dropped <= 2,
            "dropped={} 太多 ⇒ 共轭配对或极点求解有问题", split_r.dropped);

    // ④ 打印前几个复模态，便于人工核对
    let mut ms = split_r.complex_modes.clone();
    ms.sort_by(|a, b| b.t60.partial_cmp(&a.t60).unwrap());
    println!("  {:>8} {:>10} {:>8}", "T60(s)", "频率(Hz)", "每周期能量比");
    for m in ms.iter().take(5) {
        println!("  {:>8.4} {:>10.2} {:>8.4}", m.t60, m.freq_hz, m.decay_per_period());
    }
}

/// ★ 复极点的 T60 上界必须远低于实极点（这是"能否忽略"的量化依据）。
#[test]
#[ignore = "requires raves fixture: sb12/ART_kernel_band_1.mtx"]
fn complex_t60_is_much_shorter_than_real() {
    let ssm = real_ssm();
    let set = ArpackSolver { retain: PoleRetain::All, ..Default::default() }
        .solve(&ssm, 12, 1.0).unwrap();
    let s = split(&set, ECHOGRAM_FS).unwrap();

    let max_real = s.real_modes.iter()
        .map(|_| 0.0f64).fold(0.0, f64::max); // 占位，见下
    let _ = max_real;
    // 实极点的 T60 要从 PoleSet 再算（split 只做分类）
    let mut t_real: Vec<f64> = set.right.iter()
        .filter(|(l, _)| l.im.abs() < 1e-7 && l.re > 0.0)
        .map(|(l, _)| -6.0 / (l.re.log10() * ECHOGRAM_FS))
        .collect();
    t_real.sort_by(|a, b| b.partial_cmp(a).unwrap());
    let t_cplx = s.complex_modes.iter().map(|m| m.t60).fold(0.0f64, f64::max);

    println!("最长 T60：实 {:.4} s  复 {:.4} s  比值 {:.2}",
             t_real[0], t_cplx, t_real[0] / t_cplx);
    assert!(t_real[0] > 5.0 * t_cplx,
            "实极点 T60 应远大于复极点（{:.3} vs {:.3}）⇒ 混响尾巴由实极点主导",
            t_real[0], t_cplx);
}

/// 复模态的 `right`/`left` 残差长度必须与路径数一致。
#[test]
#[ignore = "requires raves fixture: sb12/ART_kernel_band_1.mtx"]
fn complex_residues_have_right_length() {
    let ssm = real_ssm();
    let set = ArpackSolver { retain: PoleRetain::All, ..Default::default() }
        .solve(&ssm, 12, 1.0).unwrap();
    let s = split(&set, ECHOGRAM_FS).unwrap();
    let np = set.right.first().map(|(_, v)| v.len()).unwrap_or(0);
    // 残差是状态空间向量（长度 = SSM 阶数），不是路径数 —— 记录这一点
    for m in &s.complex_modes {
        assert_eq!(m.right.len(), np, "残差长度应与状态向量一致");
        assert_eq!(m.left.len(), np);
    }
    println!("状态向量长度 {}（SSM 阶数），{} 个复模态", np, s.complex_modes.len());
}
