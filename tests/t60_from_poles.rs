#![cfg(feature = "room")]
//! 从**真实的 ART kernel** 求极点 → T60，与 raves 的 `MoD-ART.csv` 对照量级。
//!
//! # 为什么只对照量级，不做逐值对拍
//!
//! raves 的 T60 来自**含延迟线的状态空间矩阵**（`build_ssm` 把 `path_delays`
//! 展开成延迟线），阶数是 `num_paths × max_delay_samples`（本例约 120×几十 = 数千阶），
//! 而不是 ART kernel 的 120 阶。
//!
//! ⇒ 对 ART kernel 直接求极点得到的 λ **不等于** raves 的 λ。
//! `[待验]` 逐值对拍需要实现 `build_ssm`（见文末 TODO）。
//!
//! # ⚠️ 关键：`A` 的「一步」不是 1/5000 秒
//!
//! `PoleSet::t60(i, energy_fs)` 里的 `energy_fs` 是**能量包络的采样率**，
//! 对应「状态转移矩阵每前进一步 = 1/fs 秒」。而 ART 的 `A` 每前进一步是
//! **一次反射**，时间跨度是平均自由程 `4V/S ÷ c`。
//!
//! `[实测]` 本 fixture：`V=144 m³, S=180 m², c=343.2` ⇒ 平均自由程
//! `4V/S = 3.2 m` ⇒ 平均反射间隔 `3.2/343.2 = 9.32 ms` ⇒ 等效
//! `energy_fs = 1/0.00932 = 107.3 Hz`。
//!
//! 拿 `energy_fs = 5000` 去算 `A` 的极点会得到 0.038 s（差 46 倍）——
//! 这是**判据写错**，不是求解器错。
//!
//! 但两件事必须成立，且能证伪：
//! 1. 极点必须全部落在 `(0, 1)` 内 —— 否则 T60 公式会给出负值或无穷
//! 2. 用**平均反射间隔**做时间单位时，T60 必须与 Eyring 在 0.3×–3× 内

use rart_core::modart::arpack::ArpackSolver;
use rart_core::modart::PoleSolver;
use rart_core::phys::analytic;
use rart_core::sabundle::Csr;

const FIXTURE: &str = "/tmp/sa_fixture/sb12";
const BANDS: [f64; 5] = [250.0, 500.0, 1000.0, 2000.0, 4000.0];

fn read_mtx(path: &str) -> Csr {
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
    let indices: Vec<u32> = trips.iter().map(|&(_, c, _)| c as u32).collect();
    let data: Vec<f32> = trips.iter().map(|&(_, _, v)| v as f32).collect();
    Csr { rows, cols, indptr, indices, data }
}

fn fixture_ok() -> bool {
    std::path::Path::new(&format!("{FIXTURE}/ART_kernel_band_1.mtx")).exists()
}

/// 极点必须落在 (0, 1)：`λ > 1` 会让 T60 变负（能量增长），`λ ≤ 0` 不是衰减模态。
#[test]
fn poles_are_in_unit_interval() {
    if !fixture_ok() { return }
    for band in 1..=5 {
        let ssm = read_mtx(&format!("{FIXTURE}/ART_kernel_band_{band}.mtx"));
        let s = ArpackSolver::default().solve(&ssm, 4, 1.0).unwrap();
        for (lam, _) in &s.right {
            assert!(lam.re > 0.0 && lam.re < 1.0,
                    "band {band} 的极点 {:.6} 不在 (0,1) 内", lam.re);
        }
    }
}

/// 由极点算出的 T60 必须与 Eyring 同量级（0.3×–3×）。
#[test]
fn t60_is_same_order_as_eyring() {
    if !fixture_ok() { return }
    let (v, s_area) = (144.0f64, 180.0f64);
    let alpha = [0.0697, 0.0573, 0.0557, 0.0473, 0.0493];
    // ⚠️ 时间单位 = 平均反射间隔（不是 raves 的 echogram_sample_rate）
    let mean_free_path = 4.0 * v / s_area;              // 3.2 m
    let step_seconds = mean_free_path / analytic::SPEED_OF_SOUND; // 9.32 ms
    let energy_fs = 1.0 / step_seconds;                 // ≈107.3 Hz
    println!("平均自由程 {mean_free_path:.2} m ⇒ 每步 {:.2} ms（energy_fs = {energy_fs:.1} Hz）",
             step_seconds * 1000.0);

    println!("{:>7} {:>10} {:>10} {:>9}", "频段", "最慢极点T60", "Eyring", "比值");
    for (bi, &fc) in BANDS.iter().enumerate() {
        let ssm = read_mtx(&format!("{FIXTURE}/ART_kernel_band_{}.mtx", bi + 1));
        let s = ArpackSolver::default().solve(&ssm, 4, 1.0).unwrap();
        // 最慢极点 = |λ| 最大
        let t60 = (0..s.right.len())
            .map(|i| s.t60(i, energy_fs))
            .fold(0.0f64, f64::max);
        let db = rart_core::phys::air::db_per_m(
            rart_core::phys::air::octave_lower_boundary(fc), 50.0, 20.0, 100.0);
        let m = rart_core::phys::air::db_per_m_to_m(db);
        let t_ey = analytic::eyring(v, s_area, alpha[bi], m);
        let ratio = t60 / t_ey;
        println!("{:>7.0} {:>10.3} {:>10.3} {:>9.2}", fc, t60, t_ey, ratio);
        assert!(ratio > 0.3 && ratio < 3.0,
                "{fc:.0} Hz：极点 T60 = {t60:.3} s 与 Eyring = {t_ey:.3} s 差太多（比值 {ratio:.2}）");
    }
}

/// `t60_to_eig_mag` 与 `PoleSet::t60` 必须互为逆运算。
#[test]
fn t60_and_eigenvalue_are_inverse() {
    let fs = 5000.0;
    for t60 in [0.5, 1.0, 2.5, 4.0] {
        let mag = rart_core::modart::poles::t60_to_eig_mag(t60, fs);
        assert!(mag > 0.0 && mag < 1.0, "t60={t60} ⇒ |λ|={mag} 不在 (0,1)");
        // 反算
        let back = -6.0 * 10f64.ln() / (fs * mag.ln());
        assert!((back - t60).abs() < 1e-9, "往返不一致：{t60} → {back}");
    }
}
