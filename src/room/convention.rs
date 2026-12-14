//! **口径模式的单一真源**（`S0-C/L1`，2026-12-14 用户要求）。
//!
//! # 为什么必须显式化（这是本项目最贵的教训）
//!
//! 系统里同时存在两套"都对但不同"的口径：**ISO 3382-1 / BRAS** 与 **raves**。
//! 它们的分歧点散落在各处，每一次不一致都造成过真实的错误：
//!
//! | 分歧点 | ISO / BRAS | raves | 后果 |
//! |---|---|---|---|
//! | 空气吸收取值频率 | **中心 `fc`** | 下边界 `fc/√2` | 4 kHz 的 T20 差 **16.3 %** |
//! | 混响时间汇总 | **EDC 反向积分斜率** | 最慢极点 / 调和平均 | CR2 上差 **66.9 %** |
//! | T60 定义 | 无此参数，只有 **T20/T30** | 内部叫 `t60s` | 报告字段名误导 |
//! | 声速 | 343.2（20 °C 干燥空气）| 343.0 | 0.06 %，小但会累积 |
//! | 频段 | 6 带 `[125…4000]`（或任意）| 5 带 `[250…4000]` | **按下标硬塞会错位一个倍频程** |
//!
//! `[历史事故]` 这些分歧点曾经**各自默认**：
//! 空气默认下边界、汇总默认调和平均、报告默认 Perron —— 于是"同一份产物三个数"，
//! 而没有任何一处报错。追查这个花了整整两轮通读。
//!
//! # 用法（**只有一条路**）
//!
//! ```ignore
//! // 生产/验收：默认就是 ISO
//! let conv = Convention::default();                 // = Convention::Iso
//! let air = conv.air_params(20.9, 37.5);            // 中心频率
//! let method = conv.t60_summary();                  // Edc
//!
//! // 只在"与 raves 逐元素对拍"时显式切换
//! let conv = Convention::Raves;
//! ```
//!
//! ⛔ **不要**再让调用方自己挑 `fc` 还是 `fc/√2`、挑最慢还是 EDC——
//! 那些选择必须由 [`Convention`] 一次性决定，否则又会分成几套。

use crate::phys::air::{AirParams, BandFreqEval};

/// **T60 的汇总口径**：把一个频带内的多个 MoD-ART 极点汇总成一个数的方法。
///
/// # 三种方法都"算得出数"，但只有 `Edc` 与 ISO 3382-1 同口径
///
/// | 方法 | 定义 | 特征 |
/// |---|---|---|
/// | [`Edc`](T60Summary::Edc) | 全模态能量和 `E(t)=Σ e^{−t/τ_m}` → Schroeder 反向积分 → **区间最小二乘斜率**外推 60 dB | **体统计量**，与实测 T20/T30 同口径 |
/// | [`SlowestPole`](T60Summary::SlowestPole) | 该带 `max(t60_m)` | **极值统计量**：被"能量极小但衰减极慢的孤立模态"主导 ⇒ 系统性偏长 |
/// | [`HarmonicMean`](T60Summary::HarmonicMean) | `n / Σ(1/t60_m)` | **极值统计量（另一端）**：被快模态主导 ⇒ 系统性偏短 |
///
/// `[实测 CR2，同一份极点]`：
///
/// | 汇总 | 平均\|Δ\| vs 官方 T20 |
/// |---|---|
/// | `SlowestPole` | 6.5 % |
/// | **`Edc`** | **6.6 %** |
/// | `HarmonicMean` | **66.9 %**（0.54 s vs 1.345 s）|
///
/// ⚠️ `SlowestPole` 与 `Edc` 在 CR2 上碰巧接近（差 0.07 %、残差 0.00 dB RMS ⇒ 该房间本身就是单指数）。
/// **不能据此认为两者等价**：`modart/edc.rs:5-19` 记录的反例——局部弱吸声区 / 耦合空间 /
/// 采样稀疏导致的近可约子图会冒出"能量极小但衰减极慢"的孤立模态，
/// 此时 `SlowestPole` 被极值主导，而 EDC 不会。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum T60Summary {
    /// **EDC 反向积分 + 区间回归**（ISO 3382-1 同口径；生产默认）
    Edc,
    /// 该带最慢极点的 T60（极值统计量；仅供诊断）
    SlowestPole,
    /// 该带极点的等权调和平均（**错误**；仅为识别旧产物而保留）
    HarmonicMean,
}

impl T60Summary {
    /// 解析方法名（报告/产物里的字符串）→ 枚举。**未知字符串返回 `None`**。
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "edc" => Some(T60Summary::Edc),
            "slowest-pole" | "slowest" => Some(T60Summary::SlowestPole),
            "harmonic-mean" | "harmonic" => Some(T60Summary::HarmonicMean),
            _ => None,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            T60Summary::Edc => "edc",
            T60Summary::SlowestPole => "slowest-pole",
            T60Summary::HarmonicMean => "harmonic-mean",
        }
    }
    /// 能否用于**验收**（对照实测/ISO）。
    ///
    /// 只有 `Edc` 可以。另两个返回 `false`，调用方应据此在报告里标注"不可引用"。
    pub fn is_acceptable_for_verification(self) -> bool {
        matches!(self, T60Summary::Edc)
    }
}

/// 一套**自洽的**声学口径。
///
/// 见模块文档：分成两套是因为我们既要**对 ISO 验收**，又要**与 raves 逐元素对拍**。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Convention {
    /// **ISO 3382-1 / BRAS**：中心频率空气吸收 + EDC 汇总 + `T20/T30` 命名。**默认**。
    Iso,
    /// **raves 对拍**：下边界空气吸收 + 最慢极点汇总 + `t60s` 命名。**只用于对拍**。
    Raves,
}

impl Default for Convention {
    fn default() -> Self { Convention::Iso }
}

impl std::fmt::Display for Convention {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl Convention {
    pub fn name(self) -> &'static str {
        match self { Convention::Iso => "iso", Convention::Raves => "raves" }
    }

    /// 解析（CLI / 配置文件用）。**未知字符串必须报错**，不许静默回退默认。
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "iso" | "bras" | "iso3382" => Some(Convention::Iso),
            "raves" => Some(Convention::Raves),
            _ => None,
        }
    }

    /// 空气吸收的取值频率口径。
    pub fn band_freq_eval(self) -> BandFreqEval {
        match self {
            Convention::Iso => BandFreqEval::Center,
            Convention::Raves => BandFreqEval::LowerBoundary,
        }
    }

    /// 混响时间汇总口径。
    pub fn t60_summary(self) -> T60Summary {
        match self {
            // ⚠️ raves 内部用最慢/Perron；我们要与它逐元素对拍时只能跟它，
            // 但**必须在报告里标出**（`T60Summary::is_acceptable_for_verification` = false）。
            Convention::Iso => T60Summary::Edc,
            Convention::Raves => T60Summary::SlowestPole,
        }
    }

    /// 声速（m/s）。
    pub fn sound_speed(self) -> f64 {
        match self {
            Convention::Iso => 343.2,   // 20 °C 干燥空气
            Convention::Raves => 343.0,
        }
    }

    /// 该口径对应的 `AirParams`。
    pub fn air_params(self, temperature_c: f64, relative_humidity_pct: f64) -> AirParams {
        AirParams {
            temperature_c,
            relative_humidity_pct,
            pressure_kpa: 101.325,
            band_eval: self.band_freq_eval(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **判据**：默认必须是 ISO —— 这一条防止有人把"与 raves 对拍"的口径变成生产默认。
    #[test]
    fn default_is_iso() {
        let c = Convention::default();
        assert_eq!(c, Convention::Iso);
        assert_eq!(c.band_freq_eval(), BandFreqEval::Center, "ISO 必须用中心频率");
        assert_eq!(c.t60_summary(), T60Summary::Edc, "ISO 必须用 EDC 汇总");
        assert!(c.t60_summary().is_acceptable_for_verification());
    }

    /// **判据**：raves 口径的汇总**必须**被标为"不可用于验收"。
    ///
    /// 若哪天 `is_acceptable_for_verification()` 对 `SlowestPole` 返回 true，
    /// 说明"口径标签"被改坏了 —— 那正是过去三轮出错的形态。
    #[test]
    fn raves_convention_is_not_acceptable_for_verification() {
        let c = Convention::Raves;
        assert_eq!(c.band_freq_eval(), BandFreqEval::LowerBoundary);
        assert_eq!(c.t60_summary(), T60Summary::SlowestPole);
        assert!(!c.t60_summary().is_acceptable_for_verification(),
                "最慢极点汇总不能用于验收");
        assert!(!T60Summary::HarmonicMean.is_acceptable_for_verification());
    }

    /// **判据**：未知字符串必须返回 `None`，**不许**静默回退。
    #[test]
    fn unknown_convention_is_rejected() {
        assert_eq!(Convention::parse("iso"), Some(Convention::Iso));
        assert_eq!(Convention::parse("BRAS"), Some(Convention::Iso));
        assert_eq!(Convention::parse(" raves "), Some(Convention::Raves));
        assert_eq!(Convention::parse("fancy"), None);
        assert_eq!(Convention::parse(""), None);
    }

    /// **判据**：两套口径的四个分歧点必须**成对**出现，不许混搭。
    ///
    /// 混搭（例如"中心频率 + 最慢极点"）在历史上真的发生过，且很难从数字上发现。
    #[test]
    fn convention_is_self_consistent() {
        for c in [Convention::Iso, Convention::Raves] {
            let air = c.air_params(20.0, 50.0);
            assert_eq!(air.band_eval, c.band_freq_eval());
            assert!(c.sound_speed() > 340.0 && c.sound_speed() < 345.0);
        }
        // 两套必须真的不同（否则这个枚举没有意义）
        assert_ne!(Convention::Iso.band_freq_eval(), Convention::Raves.band_freq_eval());
        assert_ne!(Convention::Iso.t60_summary(), Convention::Raves.t60_summary());
    }
}
