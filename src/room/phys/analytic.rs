//! 解析解参照：Eyring / Sabine / Schroeder 频率。
//!
//! 本模块的用途只有一个：**给 ART 的结果提供一个可证伪的参照**。
//! 它本身不参与渲染。

/// 声速（20 °C 干燥空气），m/s。
pub const SPEED_OF_SOUND: f64 = 343.2;

/// Sabine 常数 `24·ln10 / c` ≈ 0.161。
pub fn sabine_constant() -> f64 { 24.0 * 10f64.ln() / SPEED_OF_SOUND }

/// **Eyring** 混响时间（秒）。
///
/// `T60 = K·V / (−S·ln(1−ᾱ) + 4mV)`，`K = 24·ln10/c`。
///
/// # 这是 ART 的正确参照
///
/// `[实测]` REF01 §0.2 结论 2：ART 的扩散场极限等于 Eyring（比值 1.001），
/// 用 Sabine 会误判。
pub fn eyring(volume_m3: f64, surface_m2: f64, alpha_bar: f64, m_per_m: f64) -> f64 {
    let denom = -surface_m2 * (1.0 - alpha_bar).max(1e-12).ln() + 4.0 * m_per_m * volume_m3;
    sabine_constant() * volume_m3 / denom
}

/// Sabine 混响时间（秒）。**仅用于证明 Eyring 才是对的参照**。
pub fn sabine(volume_m3: f64, surface_m2: f64, alpha_bar: f64, m_per_m: f64) -> f64 {
    sabine_constant() * volume_m3 / (surface_m2 * alpha_bar + 4.0 * m_per_m * volume_m3)
}

/// Schroeder 频率（Hz）：`f_s = 2000·√(T/V)`。
///
/// 低于它的频率是**波动声学**，几何声学（ART / 射线）在原理上失效。
/// ⇒ 判据必须先看 `f_s`：小房间的 `f_s` 可能高达几百 Hz，那时低频段的结果
/// **不该拿来跟 Eyring 比**。
pub fn schroeder_frequency(t60: f64, volume_m3: f64) -> f64 {
    2000.0 * (t60 / volume_m3).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Eyring 与 Sabine 在 ᾱ→0 时必须一致（Taylor 展开的一阶项相同）。
    #[test]
    fn eyring_matches_sabine_for_small_alpha() {
        let (v, s) = (144.0, 180.0);
        let a = 1e-4;
        let e = eyring(v, s, a, 0.0);
        let sa = sabine(v, s, a, 0.0);
        assert!((e - sa).abs() / sa < 1e-3, "eyring={e} sabine={sa}");
    }

    /// 吸声越强，T60 越短。
    #[test]
    fn t60_decreases_with_absorption() {
        let (v, s) = (144.0, 180.0);
        assert!(eyring(v, s, 0.01, 0.0) > eyring(v, s, 0.2, 0.0));
    }

    /// 空气吸收会让 T60 变短。
    #[test]
    fn air_absorption_shortens_t60() {
        let (v, s) = (144.0, 180.0);
        let a = 0.05;
        assert!(eyring(v, s, a, 0.0) > eyring(v, s, a, 0.01));
    }

    /// 本项目的鞋盒 fixture 在 4 kHz 上：按中心频率算 vs 按下边界算，
    /// 结果必须显著不同（这正是那个 −21.9% 误判的来源）。
    #[test]
    fn lower_boundary_vs_center_matters_at_4k() {
        let f_center = 4000.0;
        let f_low = crate::phys::air::octave_lower_boundary(f_center);
        let d_center = crate::phys::air::db_per_m(f_center, 50.0, 20.0, 100.0);
        let d_low = crate::phys::air::db_per_m(f_low, 50.0, 20.0, 100.0);
        assert!((d_center / d_low - 1.0) > 0.5,
                "4kHz 中心({d_center:.5}) 与下边界({d_low:.5}) 的空气吸收应有 >50% 差异");
    }
}
