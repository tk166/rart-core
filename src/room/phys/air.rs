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
