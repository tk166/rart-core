//! 验证：把「结果对不对」写成可执行的判据。
//!
//! # 为什么这个模块是必需的
//!
//! REF01 的教训：**T60 检验不了散射**（散射 0→0.9，T60 只变 3.18%）。
//! 单一标量指标会给出虚假的通过。⇒ 必须有多指标指纹。

pub mod scattering;

use crate::Result;

/// 与解析解对拍的判据。
#[derive(Debug, Clone)]
pub struct EyringCheck {
    /// 每频段的最大允许相对偏差
    pub max_rel_error: f64,
}

impl Default for EyringCheck {
    fn default() -> Self { Self { max_rel_error: 0.10 } }
}

impl EyringCheck {
    /// 跑一整套对拍，返回每频段的偏差。
    pub fn run(
        &self,
        band_centers: &[f64],
        alpha_bar: &[f64],
        mean_absorption: &[f64],
        volume_m3: f64,
        surface_m2: f64,
        measured_t60: &[f64],
    ) -> Result<Vec<BandError>> {
        if band_centers.len() != measured_t60.len() {
            return Err(format!(
                "频段数 {} ≠ T60 个数 {}", band_centers.len(), measured_t60.len()
            ));
        }
        let mut out = Vec::with_capacity(band_centers.len());
        for (i, &fc) in band_centers.iter().enumerate() {
            let a = alpha_bar.get(i).copied().unwrap_or(mean_absorption[i]);
            // ⚠️ 空气吸收用下边界（raves 口径），见 phys::air
            let db = crate::phys::air::db_per_m(
                crate::phys::air::octave_lower_boundary(fc), 50.0, 20.0, 100.0);
            let m = crate::phys::air::db_per_m_to_m(db);
            let t_ey = crate::phys::analytic::eyring(volume_m3, surface_m2, a, m);
            let dev = (measured_t60[i] - t_ey) / t_ey;
            out.push(BandError {
                center_hz: fc,
                eyring_t60: t_ey,
                measured_t60: measured_t60[i],
                rel_error: dev,
                pass: dev.abs() <= self.max_rel_error,
            });
        }
        Ok(out)
    }
}

#[derive(Debug, Clone)]
pub struct BandError {
    pub center_hz: f64,
    pub eyring_t60: f64,
    pub measured_t60: f64,
    pub rel_error: f64,
    pub pass: bool,
}

impl BandError {
    pub fn summary(&self) -> String {
        format!(
            "{:>6.0} Hz  Eyring {:.3} s  实测 {:.3} s  偏差 {:+.1}%  {}",
            self.center_hz, self.eyring_t60, self.measured_t60,
            self.rel_error * 100.0, if self.pass { "✅" } else { "❌" }
        )
    }
}
