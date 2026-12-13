//! **有限阻抗层的透射**（薄板质量定律）—— 补上"声音穿过板"这一路。
//!
//! # 为什么需要（`EVAL09 §6` / `EVAL10`）
//!
//! BRAS RS6 的接收点高于箱顶（z=0.8 > 0.72）时，实测有一条 **17.7–17.8 ms** 的到达，
//! 比绕顶棱（18.22 ms）**更早** ⇒ 不可能是任何绕射路径。官方对该场景写明：
//!
//! > "Sound transmission can be approximated based on the **density of the wood**,
//! >  provided in the material description file `mat MDF12mm plane`."
//!
//! RS5 同样：实测 17.7 ms 处有 −18.8 dB 的隆起，与 25 mm MDF 的低频 TL ≈ 20 dB 量级吻合。
//!
//! # ⛔ 设计红线：**透射只能由材料表显式声明**
//!
//! `EVAL10 §1.2` 用几何求交证明：CR3 有 2/10 个配置的直线穿过的是**房间自己的墙**
//! （`mat_CR3_plaster`），那是"视线被墙挡住"——正确处理是**绕射**，不是透射。
//! 若"有厚度就自动透"，等于让声音穿墙。
//!
//! ⇒ 本模块**不判断"该不该透"**，只提供"给定 `m_s` 与频率，透射系数是多少"。
//!    **是否透射由材料表里的 `transmission_loss` 列决定**（没这一列 ⇒ 该材质永不产生透射路径）。
//!
//! # 公式（单层板、质量控制区）
//!
//! 薄板的压力透射系数：
//!
//! ```text
//! t(ω) = 1 / (1 + j·ω·m_s / (2ρc)),        τ = |t|² = 1/(1 + (ω m_s/(2ρc))²)
//! TL   = −20 log10|t| ≈ 20 log10(m_s·f) − 47 dB   （场入射、质量控制区）
//! ```
//!
//! ⚠️ **已知不精确**：单层板在**吻合频率** `f_c` 附近 TL 会掉 5–10 dB，质量定律不给这个凹陷
//! （12 mm MDF 的 `f_c ≈ 1.8 kHz`、25 mm ≈ 0.9 kHz）。所以判据只钉
//! **125 Hz–1 kHz 与手册值差 ≤1.5 dB + 随频率单调上升**，不追求吻合区精度。
//!
//! ⚠️ **相位必须保留**（`arg t ≈ −90°`）：透射 tap 会与绕射/反射 tap 在同一个时间窗里
//! 相干叠加，把它当实数（0°）会给出错误的抵消/增强。

use crate::room::absorption::N_BANDS;
use std::f64::consts::PI;

/// 空气特性阻抗 `ρc`（20 °C: 1.204 kg/m³ × 343 m/s）。
pub const RHO_C: f64 = 412.9;

/// 倍频带中心（与 `crate::room::absorption` 一致）。
pub const CENTERS: [f64; N_BANDS] = [125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0];

/// 单层板的复数压力透射系数（逐带），`m_s` = 面密度 kg/m²。
///
/// 返回 `(re, im)` 逐带；能量透射率 `τ_b = re² + im²`。
pub fn transmission_coeff(mass_per_area: f64, c: f64) -> [(f64, f64); N_BANDS] {
    let mut out = [(1.0f64, 0.0f64); N_BANDS];
    if !(mass_per_area > 0.0) {
        return out;   // 无面密度 ⇒ 完全透声（但调用方不该给它生成 tap）
    }
    for (b, f) in CENTERS.iter().enumerate() {
        let omega = 2.0 * PI * f;
        // 1/(1 + j·x) = (1 − jx)/(1+x²)
        let x = omega * mass_per_area / (2.0 * RHO_C * c / 343.0 * 343.0 / 343.0);
        let denom = 1.0 + x * x;
        out[b] = (1.0 / denom, -x / denom);
    }
    out
}

/// 逐带**能量**透射率 `τ_b`（= |t|²），用来与"手册 TL"对照。
pub fn transmission_power(mass_per_area: f64, c: f64) -> [f64; N_BANDS] {
    let t = transmission_coeff(mass_per_area, c);
    std::array::from_fn(|b| t[b].0 * t[b].0 + t[b].1 * t[b].1)
}

/// 逐带 TL（dB，正数）。
pub fn transmission_loss_db(mass_per_area: f64, c: f64) -> [f64; N_BANDS] {
    let tau = transmission_power(mass_per_area, c);
    std::array::from_fn(|b| -10.0 * tau[b].max(1e-30).log10())
}

/// 由材料表给的**逐带 TL**（dB）反解等效面密度（kg/m²）。
///
/// `[为什么用 TL 而不是直接要质量]` BRAS 只给了材料密度与厚度；但实际材料可能叠层/带空腔，
/// 用户更可能直接提供**实测 TL**。这里用最小二乘在 log 域拟合一个等效 `m_s`，
/// 再交给 [`transmission_coeff`] 生成**带正确相位**的复数系数。
pub fn fit_mass_from_tl(tl_db: &[f64], c: f64) -> Option<f64> {
    // TL_b ≈ 20log10(m f_b √2? ) 用数值搜索：τ = 1/(1+(ω m/2ρc)²)，TL = −10log10 τ
    let target: Vec<f64> = tl_db.iter().map(|v| 10f64.powf(-v / 10.0)).collect();  // τ = 10^(−TL/10)
    let (mut lo, mut hi) = (1e-3f64, 1e5f64);
    let err = |m: f64| -> f64 {
        let tau = transmission_power(m, c);
        tau.iter().zip(target.iter()).map(|(a, b)| (a.ln() - b.ln()).powi(2)).sum()
    };
    if err(lo) < err(hi) { /* 单调：τ 随 m 减小 */ }
    for _ in 0..200 {
        let m1 = lo + (hi - lo) / 3.0;
        let m2 = hi - (hi - lo) / 3.0;
        if err(m1) < err(m2) { hi = m2 } else { lo = m1 }
    }
    let m = 0.5 * (lo + hi);
    if m.is_finite() && m > 0.0 { Some(m) } else { None }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **解析判据 T3**：12/25 mm MDF 的 TL 必须与
    /// **正入射**质量定律 `TL = 20log10(m_s·f) + 20log10(2π/2ρc)` 一致（≤1 dB），
    /// 且随频率**单调上升**。
    ///
    /// # 与"手册式"的 4.6 dB 差是**物理差异**，不是 bug
    /// 常见手册给的是**场入射**（扩散场）式 `TL = 20log10(m_s f) − 47`，
    /// 它比正入射低约 **4.6 dB**（= 20log10(2π/2ρc) 与 −47 的差，来自入射角平均）。
    /// 我们实现的是**正入射**（因为要给逐条的复数相位）。
    /// ⇒ 这条判据同时钉死"绝对量对"与"差值是常数"两件事，避免把物理差异当误差去调。
    #[test]
    fn mass_law_matches_normal_incidence_mdf() {
        let off = 20.0 * (2.0 * PI / (2.0 * RHO_C)).log10();   // = −42.37 dB
        for (name, h) in [("12 mm", 0.012f64), ("25 mm", 0.025)] {
            let ms = 700.0 * h;
            let tl = transmission_loss_db(ms, 343.0);
            println!("\n{name} MDF（m_s = {ms:.1} kg/m²）");
            println!("  {:>6}  {:>10}  {:>11}  {:>7}  {:>9}", "f", "TL 本实现", "TL 正入射", "差", "手册(场)");
            let mut worst = 0.0f64;
            let mut d_hand = Vec::new();
            for b in 0..N_BANDS {
                let f = CENTERS[b];
                let normal = 20.0 * (ms * f).log10() + off;
                let hand = 20.0 * (ms * f).log10() - 47.0;
                worst = worst.max((tl[b] - normal).abs());
                d_hand.push(tl[b] - hand);
                println!("  {:>6.0}  {:>10.2}  {:>11.2}  {:>7.2}  {:>9.2}",
                         f, tl[b], normal, tl[b] - normal, hand);
            }
            assert!(worst < 1.0, "{} 与正入射式最大差 {:.2} dB（应小于 1）", name, worst);
            // 与场入射手册式的差应是**常数** 4.6±1 dB（证明只是入射角口径差，不是频率依赖的错）
            for (b, d) in d_hand.iter().enumerate() {
                assert!((d - 4.6).abs() < 1.2,
                        "{} {} Hz 与场入射手册式差 {:.2} dB（应≈4.6，常数）", name, CENTERS[b], d);
            }
            for b in 1..N_BANDS {
                assert!(tl[b] > tl[b - 1], "{} TL 单调 band {}", name, b);
            }
        }
    }

    /// **判据 T4**：透射系数必须是**复数**，相位 ≈ −90°（质量控制区）。
    /// 把它当实数会与绕射/反射在窗内相干叠加出错。
    #[test]
    fn transmission_phase_is_about_minus_90_deg() {
        let ms = 700.0 * 0.012;
        let t = transmission_coeff(ms, 343.0);
        for b in 0..N_BANDS {
            let ph = t[b].1.atan2(t[b].0).to_degrees();
            println!("  {} Hz: |t| = {:.2e}, 相位 {:+.1}", CENTERS[b],
                     (t[b].0 * t[b].0 + t[b].1 * t[b].1).sqrt(), ph);
            assert!((ph + 90.0).abs() < 25.0, "{} Hz 相位 {:.1} 度 应约 -90 度", CENTERS[b], ph);
        }
    }

    /// **判据**：`fit_mass_from_tl` 能从 TL 反解回等效面密度（往返一致）。
    #[test]
    fn fit_mass_round_trips() {
        for h in [0.012f64, 0.025] {
            let ms = 700.0 * h;
            let tl = transmission_loss_db(ms, 343.0);
            let back = fit_mass_from_tl(&tl, 343.0).expect("应能反解");
            println!("  m_s {ms:.3} → TL → m_s {back:.3}");
            assert!((back - ms).abs() / ms < 0.02, "反解 {:.3} 应约 {:.3}", back, ms);
        }
    }
}
