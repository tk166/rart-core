//! 空气吸收（ISO 9613-1）。

/// 空气吸收，单位 **dB/m**。
///
/// 公式与 raves 的 `air_absorption_tools.py:8` **完全一致**（同一份 ISO 9613-1
/// 简化实现），所以可以直接对拍。
///
/// 默认参数：20 °C / 50 %RH / 100 kPa（raves 的默认值）。
pub fn db_per_m(frequency: f64, humidity: f64, temperature: f64, pressure: f64) -> f64 {
    let t = 273.15 + temperature;
    let (pa, hr) = (pressure, humidity);
    let (t0, tow, pr) = (293.15, 273.15, 101.325);

    let psat = pr * (10f64.powf(-6.8346 * ((tow / t).powf(1.261)) + 4.6151));
    let h = hr * (psat / pa);
    let fr_o = (pa / pr) * (24.0 + 4.04e4 * h * ((0.02 + h) / (0.391 + h)));
    let fr_n = (pa / pr)
        * ((t / t0).powf(-0.5))
        * (9.0 + 280.0 * h * (-4.170 * ((t / t0).powf(-1.0 / 3.0) - 1.0)).exp());

    let x = 1.84e-11 * ((pa / pr).powf(-1.0)) * ((t / t0).powf(0.5));
    let y = 0.01275 * (-2239.1 / t).exp() * (fr_o + frequency * frequency / fr_o).powf(-1.0);
    let z = 0.1068 * (-3352.0 / t).exp() * (fr_n + frequency * frequency / fr_n).powf(-1.0);

    8.686 * frequency * frequency * (x + ((t / t0).powf(-2.5)) * (y + z))
}

/// dB/m → Eyring 公式里的 `m`（1/m）。
///
/// `10·log10(e) = 4.343`。
pub fn db_per_m_to_m(db: f64) -> f64 { db / (10.0 * std::f64::consts::E.log10()) }

/// 倍频程的**下边界**频率 —— raves 算空气吸收用的就是这个。
///
/// `[实测]` `air_absorption_tools.py:139`：`low_boundary = fc / fd`，`fd = √2`。
pub fn octave_lower_boundary(center_hz: f64) -> f64 { center_hz / std::f64::consts::SQRT_2 }

/// 空气吸收的**取值口径**：用频段中心还是下边界。
///
/// # 为什么这是一个必须显式化的参数（`S0-C`，2026-12-14）
///
/// 同一个 `α` 表、同一个 Eyring 公式，只改这一项就能让 4 kHz 差 **16.3 %**：
///
/// | 口径 | 250 | 500 | 1k | 2k | 4k |
/// |---|---|---|---|---|---|
/// | **`Center`（`fc`）** | +0.4 % | −0.0 % | −0.1 % | +0.0 % | **+0.3 %** |
/// | `LowerBoundary`（`fc/√2`） | +1.1 % | +0.7 % | +1.5 % | +5.0 % | **+16.3 %** |
///
/// （CR4，官方 S/V + 面积加权 ᾱ，对官方 T20）
///
/// ⇒ **BRAS 的 `fitted_estimates` 是用中心频率拟合的**，我们复算也必须用中心。
/// raves 用下边界是它自己的口径（`air_absorption_tools.py:139`），**不是物理定律**。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BandFreqEval {
    /// 用频段**中心** `fc`（BRAS / ISO 拟合口径，**默认**）
    Center,
    /// 用频段**下边界** `fc/√2`（raves 口径，仅为逐元素对拍保留）
    LowerBoundary,
}

impl BandFreqEval {
    pub fn of(self, center_hz: f64) -> f64 {
        match self {
            BandFreqEval::Center => center_hz,
            BandFreqEval::LowerBoundary => center_hz / std::f64::consts::SQRT_2,
        }
    }
    pub fn name(self) -> &'static str {
        match self { BandFreqEval::Center => "center", BandFreqEval::LowerBoundary => "lower-boundary" }
    }
}

/// **空气吸收参数的单一真源**（`S0-C`）。
///
/// # 为什么必须收成一个结构
///
/// `[实测 2026-12-14]` 全仓曾有 **4 处独立实现**、**3 套默认值**：
///
/// | 位置 | 频率 | 温/湿/压 |
/// |---|---|---|
/// | `art/kernel.rs:517` | `fc / air_at`（`air_at` 默认 √2）| 调用方传 |
/// | `verify/mod.rs:43` | `fc/√2` | 写死 50 / 20 / **100.0** |
/// | `pipeline.rs:454` | `fc/√2` | 写死 50 / 20 / **101.325** |
/// | `phys/analytic.rs:74`（测试）| `fc` 与 `fc/√2` 对比 | 写死 |
///
/// 其中压力差 100.0 vs 101.325 在 4 kHz 只差 0.13 %（不是主矛盾），
/// **主矛盾是 `fc` vs `fc/√2`（4 kHz 16.3 %）**。
///
/// 默认值取 `Center` + `101.325 kPa`（ISO 标准大气），并用 `Eq` 保证可比较。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AirParams {
    pub temperature_c: f64,
    pub relative_humidity_pct: f64,
    /// **kPa**（不是 Pa）。ISO 标准大气 = 101.325
    pub pressure_kpa: f64,
    pub band_eval: BandFreqEval,
}

impl Default for AirParams {
    fn default() -> Self {
        Self {
            temperature_c: 20.0,
            relative_humidity_pct: 50.0,
            pressure_kpa: 101.325,
            band_eval: BandFreqEval::Center,
        }
    }
}

impl AirParams {
    /// 某频段中心处的 **dB/m**（按 `band_eval` 决定用 `fc` 还是 `fc/√2`）。
    pub fn db_per_m_at_band(&self, center_hz: f64) -> f64 {
        db_per_m(self.band_eval.of(center_hz), self.relative_humidity_pct,
                 self.temperature_c, self.pressure_kpa)
    }
    /// 某频段中心处的 `m`（**1/m**，Eyring 里的 `4mV` 用它）。
    pub fn m_per_m_at_band(&self, center_hz: f64) -> f64 {
        db_per_m_to_m(self.db_per_m_at_band(center_hz))
    }
}


#[cfg(test)]
mod air_params_tests {
    use super::*;

    /// **判据（`S0-C`）**：默认参数必须是 `Center` + `101.325 kPa`。
    ///
    /// 这条钉住的是"默认值不要被人悄悄改回 `LowerBoundary`"——
    /// 4 kHz 的差别是 **16.3 %**，不是风格问题。
    #[test]
    fn default_is_center_and_standard_pressure() {
        let p = AirParams::default();
        assert_eq!(p.band_eval, BandFreqEval::Center, "默认必须用中心频率");
        assert!((p.pressure_kpa - 101.325).abs() < 1e-9, "默认压力应为 101.325 kPa");
        assert!((p.temperature_c - 20.0).abs() < 1e-9);
        assert!((p.relative_humidity_pct - 50.0).abs() < 1e-9);
    }

    /// **判据**：`Center` 与 `LowerBoundary` 在 4 kHz 必须差 **>15 %**。
    ///
    /// 这条是"为什么必须显式化口径"的量化证据：若哪天两者差变小了，
    /// 说明 `db_per_m` 或 `BandFreqEval` 被改坏了。
    #[test]
    fn center_vs_lower_boundary_differs_like_measured() {
        let p = AirParams { temperature_c: 20.9, relative_humidity_pct: 37.5, ..Default::default() };
        let c = p.db_per_m_at_band(4000.0);
        let l = AirParams { band_eval: BandFreqEval::LowerBoundary, ..p }.db_per_m_at_band(4000.0);
        // ⚠️ 方向：`db/m ∝ f²` ⇒ **中心**的 dB/m **更大**（4 kHz 时约为下边界的 1.85 倍）。
        // 相对差取绝对值：判据关心"差多大"，不关心谁大。
        let rel = (l - c).abs() / c;
        println!("4 kHz：Center {c:.6} dB/m，LowerBoundary {l:.6} dB/m，相对差 {:.1}%", rel * 100.0);
        assert!(rel > 0.15, "4 kHz 两种口径应差 >15%，实际 {:.1}%", rel * 100.0);
        assert!(c > l, "中心频率的 dB/m 应大于下边界（db/m ∝ f²）");

        // ⚠️ `[踩过]` 我原本还断言"250 Hz 处两者差 <3%"，**那是错的**：
        // `db/m ∝ f²` ⇒ 任何频率上 `fc` 与 `fc/√2` 的 dB/m 都差 **约 1.85 倍**（+85 %）。
        // 250 Hz 之所以"看起来影响小"，是因为**空气吸收在总量里占比小**
        // （`4mV` 相对 `−S ln(1−ᾱ)` 可忽略），**不是**两种口径的 dB/m 接近。
        // 把"绝对量差异"与"在总量里的占比"混为一谈，正是我这类判据出错的方式。
    }

    /// **判据**：`m_per_m_at_band` 必须等于 `db/m ÷ 4.343`（口径定义自洽）。
    #[test]
    fn m_per_m_is_consistent_with_db_per_m() {
        let p = AirParams::default();
        for fc in [125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0] {
            let db = p.db_per_m_at_band(fc);
            let m = p.m_per_m_at_band(fc);
            assert!((m - db / (10.0 * std::f64::consts::E.log10())).abs() < 1e-15,
                    "fc={fc}: m={m} ≠ db/4.343");
        }
    }
}
