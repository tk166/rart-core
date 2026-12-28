//! 纯声学统计晚期场与极点汇总公式（`PLAN23_1 Phase C`）。
//!
//! 归属 `acoustics` / `room` 层，零 `render` / `hrtf` / `pose` / `runtime` 依赖，
//! 供 `rart-baker` 与 `rart-core::render::late` 共同复用（后者 `pub use` 保持完全兼容）。

use crate::room::absorption::N_BANDS;

/// Sabine 混响时间（秒）。
pub fn sabine_t60(volume: f64, absorption_area: f64, c: f64) -> f64 {
    if absorption_area <= 1e-12 {
        return f64::INFINITY;
    }
    24.0 * 10f64.ln() * volume / (c * absorption_area)
}

/// Eyring（强吸声时比 Sabine 准）：`T60 = 24 ln10 V / (−c S ln(1−ᾱ))`。
pub fn eyring_t60(volume: f64, surface: f64, mean_alpha: f64, c: f64) -> f64 {
    if surface <= 1e-12 || mean_alpha <= 0.0 {
        return f64::INFINITY;
    }
    let a = (1.0 - mean_alpha.min(0.999)).ln();
    if a >= 0.0 {
        return f64::INFINITY;
    }
    -24.0 * 10f64.ln() * volume / (c * surface * a)
}

/// 扩散场压力平方（相量幅值²，`Q = 1`、`ρ = 1`）。
pub fn diffuse_pressure_sq(omega: f64, absorption_area: f64) -> f64 {
    if absorption_area <= 1e-12 {
        return 0.0;
    }
    omega * omega / (std::f64::consts::PI * absorption_area)
}

/// 临界距离 `r_c = √(A/16π)`（直达能量 = 扩散能量）。
pub fn critical_distance(absorption_area: f64) -> f64 {
    (absorption_area / (16.0 * std::f64::consts::PI)).sqrt()
}

/// 直达声压力平方（相量幅值²，`Q = 1`）。
pub fn direct_pressure_sq(omega: f64, r: f64) -> f64 {
    if r <= 1e-9 {
        return 0.0;
    }
    let k = omega / (4.0 * std::f64::consts::PI * r);
    k * k
}

/// 镜像（一阶反射）压力平方（相量幅值²，`Q = 1`）：`|R_b|` 由调用方给。
pub fn image_pressure_sq(omega: f64, d1: f64, d2: f64, reflect: f64) -> f64 {
    let d = d1 + d2;
    if d <= 1e-9 {
        return 0.0;
    }
    let k = omega / (4.0 * std::f64::consts::PI * d) * reflect;
    k * k
}

/// 把「MoD-ART 极点尾」的逐模态 `(band, t60)` 聚成逐带的一个 T60 —— **旧接口**。
///
/// 新代码一律用 [`band_t60_summary`]，口径由 [`crate::room::convention::Convention`] 决定。
pub fn pole_t60_bands(
    modes: &[(usize, f64)],
    n_bands: usize,
) -> ([f64; N_BANDS], [f64; N_BANDS], [usize; N_BANDS]) {
    let mut rate = [0.0f64; N_BANDS];
    let mut slowest = [0.0f64; N_BANDS];
    let mut count = [0usize; N_BANDS];
    for &(b, t60) in modes {
        if b >= n_bands.min(N_BANDS) || !t60.is_finite() || t60 <= 0.0 {
            continue;
        }
        rate[b] += 1.0 / t60;
        slowest[b] = slowest[b].max(t60);
        count[b] += 1;
    }
    let mut t = [f64::NAN; N_BANDS];
    for b in 0..N_BANDS {
        if count[b] > 0 {
            t[b] = count[b] as f64 / rate[b];
        }
    }
    (t, slowest, count)
}

/// **逐带一个 T60** 的正式结果，**必须带口径标签**（`S0-C / C-L1`）。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BandT60 {
    pub t60: f64,
    pub count: usize,
    pub method: crate::room::convention::T60Summary,
}

impl BandT60 {
    /// 能否用于验收（只有 `Edc` 可以；见 [`T60Summary::is_acceptable_for_verification`]）。
    pub fn acceptable(&self) -> bool {
        self.method.is_acceptable_for_verification()
    }
}

/// **统一入口（`C-L1`）**：把逐模态 `(band, t60)` 汇总成逐带一个 T60，
/// 口径由 [`crate::room::convention::T60Summary`] **显式**决定。
pub fn band_t60_summary(
    modes: &[(usize, f64)],
    method: crate::room::convention::T60Summary,
    edc_fn: Option<&dyn Fn(usize) -> Option<crate::room::modart::edc::EdcResult>>,
) -> [BandT60; N_BANDS] {
    use crate::room::convention::T60Summary;

    let (harmonic, slowest, count) = pole_t60_bands(modes, N_BANDS);
    let mut out = [BandT60 {
        t60: f64::NAN,
        count: 0,
        method,
    }; N_BANDS];
    for b in 0..N_BANDS {
        let mut t60 = f64::NAN;
        let mut used = method;
        if count[b] == 0 {
            continue;
        }
        match method {
            T60Summary::Edc => match edc_fn.and_then(|f| f(b)) {
                Some(r) if r.t30.is_some() => {
                    t60 = r.t30.unwrap();
                }
                Some(r) if r.record_short => {}
                Some(r) => {
                    if let Some(v) = r.t30.or(r.t20) {
                        t60 = v;
                    }
                }
                None => {
                    t60 = slowest[b];
                    used = T60Summary::SlowestPole;
                }
            },
            T60Summary::SlowestPole => {
                t60 = slowest[b];
            }
            T60Summary::HarmonicMean => {
                t60 = harmonic[b];
            }
        }
        out[b] = BandT60 {
            t60,
            count: count[b],
            method: used,
        };
    }
    out
}

/// ⛔ **已废弃**（2026-12-11 RAC 对拍证伪）：ART 衰减核脉冲响应本身已是能量序列，不可对残差做二次平方。
/// 保留仅作历史对照。
#[deprecated(note = "已于 2026-12-11 RAC 对拍证伪作废：ART 响应本身已是能量序列，勿对残差二次平方")]
pub fn pole_mode_energy(residue_sq: f64, lambda_mag: f64, dt: f64) -> f64 {
    if !(lambda_mag < 1.0) || lambda_mag <= 0.0 {
        return 0.0;
    }
    residue_sq / (1.0 - lambda_mag * lambda_mag) * dt
}

/// ⛔ **已废弃**（见 [`pole_mode_energy`]）。
#[deprecated(note = "已于 2026-12-11 RAC 对拍证伪作废")]
#[allow(deprecated)]
pub fn pole_band_level(poles: &[(usize, f64, f64)], n_bands: usize, dt: f64) -> [f64; N_BANDS] {
    let mut out = [0.0f64; N_BANDS];
    for &(b, residue_sq, lambda_mag) in poles {
        if b < n_bands.min(N_BANDS) {
            out[b] += pole_mode_energy(residue_sq, lambda_mag, dt);
        }
    }
    out
}

/// 极点模长 `|λ|` ← T60（[`crate::room::modart::poles_t60`] 的**逆**）。
pub fn lambda_mag_from_t60(t60: f64, fs: f64) -> f64 {
    if !(t60 > 0.0) || !(fs > 0.0) || !t60.is_finite() {
        return 0.0;
    }
    10f64.powf(-6.0 / (t60 * fs))
}

/// 单个模态的**总残差平方** `Σ_p (left[p]·right[p])²`。
pub fn mode_residue_sq(mode: &crate::bundle::Mode) -> f64 {
    let n = mode.left.len().min(mode.right.len());
    let mut acc = 0.0f64;
    for p in 0..n {
        let r = mode.left[p] * mode.right[p];
        acc += r * r;
    }
    acc
}

/// ⛔ **已废弃**（2026-12-11 RAC 对拍证伪作废）：ART 极点残差本身为能量空间特征向量，
/// 对残差平方后求几何级数会得出与实测相反的频带斜率（−7 dB vs RAC +15 dB）。
/// 晚期绝对电平请改用物理房间常数能量平衡（[`crate::render::late::LateTail::build_pressure`]）。
#[deprecated(note = "已于 2026-12-11 RAC 对拍证伪作废；晚期电平请改用 LateTail::build_pressure")]
#[allow(deprecated)]
pub fn pole_bands_from_bundle(
    poles: &crate::bundle::Poles,
    n_bands: usize,
    fs: f64,
) -> ([f64; N_BANDS], usize) {
    let mut out = [0.0f64; N_BANDS];
    let dt = 1.0 / fs;
    let mut used = 0;
    for m in &poles.modes {
        let b = (m.band as usize).saturating_sub(1);
        if b >= n_bands.min(N_BANDS) {
            continue;
        }
        let mag = lambda_mag_from_t60(m.t60, fs);
        let e = pole_mode_energy(mode_residue_sq(m), mag, dt);
        if e > 0.0 {
            out[b] += e;
            used += 1;
        }
    }
    (out, used)
}
