//! N4：分割点（`f_x`）规则 + 两条路的频带能量核对（`PLAN17 §1.4` / `§4`）。
//!
//! # 规则（可证伪，且能对照已算过的三个房间）
//!
//! ```text
//! ① f_s = 2000·√(T60/V)                      ← Schröder 频率（进统计场）
//! ② N_oct(f) = Weyl(f·√2) − Weyl(f/√2)       ← 该倍频程内的模态数
//! ③ f_x = 满足 (f ≥ f_s 且 N_oct(f) ≥ 10) 的**最低**倍频程
//! ④ 若 f_s 已低于最低倍频程（63 Hz）⇒ **不分频**，全频段走几何/ART
//! ```
//!
//! 第 ④ 条不是凑出来的：`f_s < 63 Hz` 意味着**连最低倍频程都已经进了统计场**，
//! 这时"把低频交给模态"没有任何收益（模态数已经几百个），反而要白算一个巨大的 FEM。
//! `[实测]` CR4（V=8657 m³、T=2.26 s、f_s=32 Hz）就是这一支。
//!
//! # Weyl 计数为什么要带表面项
//!
//! 只算体积项 `4πV/3·(f/c)³` 在 250 Hz 会低估 30%+：`[实测]` CR2 在 250 Hz
//! 体积项给 240、加表面项 `πS/4·(f/c)²` 给 323、FEM 实得 **319**（−1.3%）。

/// Weyl 模态计数（Neumann 边界）：
/// `N(f) ≈ 4πV/3·(f/c)³ + πS/4·(f/c)²`。
pub fn weyl_count(volume: f64, surface: f64, f: f64, c: f64) -> f64 {
    let x = f / c;
    4.0 * std::f64::consts::PI * volume / 3.0 * x * x * x
        + std::f64::consts::PI * surface / 4.0 * x * x
}

/// Schröder 频率（Hz）。
pub fn schroeder(volume: f64, t60: f64) -> f64 {
    2000.0 * (t60 / volume).sqrt()
}

/// 标准倍频程中心频率（从 63 Hz 起；63 以下在房间里通常没有"模态"可言）。
pub const OCTAVE_BANDS: [f64; 6] = [63.0, 125.0, 250.0, 500.0, 1000.0, 2000.0];

/// 分割点决策。
#[derive(Debug, Clone)]
pub struct Crossover {
    pub f_s: f64,
    /// `None` ⇒ 不分频（全频段走几何/ART）
    pub f_x: Option<f64>,
    /// 该带内的模态数估计
    pub n_oct: f64,
    pub reason: String,
}

/// 按 `§1.4` 的规则算分割点。
pub fn suggest_crossover(volume: f64, surface: f64, t60: f64, c: f64) -> Crossover {
    let f_s = schroeder(volume, t60);
    let lowest = OCTAVE_BANDS[0];
    if f_s < lowest {
        return Crossover {
            f_s,
            f_x: None,
            n_oct: weyl_count(volume, surface, lowest * 2f64.sqrt(), c)
                - weyl_count(volume, surface, lowest / 2f64.sqrt(), c),
            reason: format!("f_s = {f_s:.0} Hz 已低于最低倍频程 {lowest} Hz ⇒ 连最低带都进了统计场，不分频"),
        };
    }
    for &b in OCTAVE_BANDS.iter() {
        if b < f_s { continue }
        let n_oct = weyl_count(volume, surface, b * 2f64.sqrt(), c)
            - weyl_count(volume, surface, b / 2f64.sqrt(), c);
        if n_oct >= 10.0 {
            return Crossover {
                f_s,
                f_x: Some(b),
                n_oct,
                reason: format!("最低满足 f ≥ f_s = {f_s:.0} Hz 且 N_oct = {n_oct:.0} ≥ 10 的带"),
            };
        }
    }
    Crossover {
        f_s,
        f_x: None,
        n_oct: 0.0,
        reason: "到 2000 Hz 都没有满足条件的带（几何参数异常？）".into(),
    }
}

/// 一条通路在指定频带上的能量（`∫|H|²df`，dB）。
///
/// 两条路（模态 / 几何）用**同一口径**各自算一遍再比，就是 `§4` N4 的"能量差 <2 dB"判据。
pub fn band_energy_db(samples: &[(f64, f64)], f_center: f64) -> Option<f64> {
    let lo = f_center / 2f64.powf(1.0 / 6.0);
    let hi = f_center * 2f64.powf(1.0 / 6.0);
    let mut e = 0.0;
    let mut n = 0;
    for &(f, h) in samples {
        if f >= lo && f < hi {
            e += h * h;
            n += 1;
        }
    }
    if n == 0 || e <= 0.0 { None } else { Some(10.0 * e.log10()) }
}

/// 两条路在同一带上的能量差（dB）。`PLAN17 §4` N4 的判据是 **|Δ| < 2 dB**。
pub fn energy_gap_db(modal: &[(f64, f64)], geometric: &[(f64, f64)], f_center: f64) -> Option<f64> {
    let a = band_energy_db(modal, f_center)?;
    let b = band_energy_db(geometric, f_center)?;
    Some(a - b)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **N4 判据**：对照 `§1.4` 已经算过的三个房间。
    #[test]
    fn crossover_matches_section_1_4_table() {
        let c = 343.0;
        // 房间一：74 m³ / T30 0.91 s / S ≈ 127.8 m² ⇒ f_x = 250 Hz
        let a = suggest_crossover(74.0, 127.8, 0.91, c);
        println!("房间一：f_s={:.0} Hz → f_x={:?}（N_oct {:.0}）", a.f_s, a.f_x, a.n_oct);
        assert_eq!(a.f_x, Some(250.0));

        // CR2：147.87 m³ / T20 1.6 s / S 200.2 m² ⇒ 250 Hz
        let b = suggest_crossover(147.87, 200.2, 1.6, c);
        println!("CR2   ：f_s={:.0} Hz → f_x={:?}（N_oct {:.0}）", b.f_s, b.f_x, b.n_oct);
        assert_eq!(b.f_x, Some(250.0));

        // CR4：8657 m³ / T60 2.26 s / S ≈ 7417.9 m² ⇒ **不分频**
        let d = suggest_crossover(8657.0, 7417.9, 2.26, c);
        println!("CR4   ：f_s={:.0} Hz → f_x={:?}", d.f_s, d.f_x);
        assert_eq!(d.f_x, None, "CR4 应判为不分频（{}）", d.reason);
    }

    /// 表面项不能省：250 Hz 处体积项与体积+表面项差 30%+。
    #[test]
    fn surface_term_matters_at_250hz() {
        let c = 343.0;
        let (v, s) = (147.87, 200.2);
        let full = weyl_count(v, s, 250.0, c);
        let vol_only = 4.0 * std::f64::consts::PI * v / 3.0 * (250.0f64 / c).powi(3);
        println!("CR2 @250 Hz：体积项 {vol_only:.0}、加表面项 {full:.0}（FEM 实得 319）", vol_only = vol_only);
        assert!((full / vol_only) > 1.25);
        assert!((full - 319.0).abs() / 319.0 < 0.05, "Weyl {full:.0} 与 FEM 319 差太多");
    }

    /// 频带能量与差的接口（两条路同口径）。
    #[test]
    fn band_energy_and_gap() {
        // 两条路在 100 Hz 附近差 3 dB ⇒ gap = 3
        let modal: Vec<(f64, f64)> = (90..=112).map(|f| (f as f64, 2.0)).collect();
        let geo: Vec<(f64, f64)> = (90..=112).map(|f| (f as f64, 2.0 / 10f64.powf(3.0 / 20.0))).collect();
        let gap = energy_gap_db(&modal, &geo, 100.0).unwrap();
        println!("带能量差 = {gap:.2} dB");
        assert!((gap - 3.0).abs() < 1e-9);
    }
}
