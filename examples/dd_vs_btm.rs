//! **C5 判据**：二阶系数 vs `diffractroom.btm2_batch`（同理论、同参数、厚屏 d0=12 mm）。
//!
//! ⚠️ `[实测 2026-12-14]` 参照实现在**薄屏**上不收敛（d0=1 mm 时 ppw 8.5→34 变 30 %），
//! 因为核里的 `1/d` 在对角线上奇异、而 `dz` 比 `d0` 粗。厚屏（`dz < d0`）在 ppw=8.5 就收敛到 1e-6。
//! ⇒ 对拍**必须用厚屏**，薄屏只用来做结构性判据（非零 / 连续）。
use rart_core::render::double_diffraction::{grid_step, DoubleGeom};
use std::f64::consts::PI;

fn main() {
    let a = 0.12;
    let d0 = 0.012;
    let g = DoubleGeom::slit(0.45, d0, 0.55, 0.25 - a / 2.0, -0.15 + a / 2.0);
    let want = [
        (500.0f64, 0.0f64, 0.0f64),
        (1000.0, 0.0, 0.0),
        (2000.0, 0.0, 0.0),
        (4000.0, 0.0, 0.0),
    ];
    let _ = want;
    println!("### 我方收敛性（厚屏 12 mm，检查 dz 与 s 点数是否够）");
    println!("{:>7} {:>10} {:>14} {:>14}", "f", "dz", "|G2|", "相对上一档");
    for f in [500.0f64, 1000.0, 2000.0, 4000.0] {
        let k = 2.0 * PI * f / 343.0;
        let mut prev: Option<f64> = None;
        for ppw in [8.5, 17.0, 34.0] {
            let dz = 343.0 / (ppw * 4000.0);
            let (re, im) = g.line_2d(k, 1.2, dz);
            let mag = (re * re + im * im).sqrt();
            let rel = prev.map(|p: f64| (mag / p - 1.0) * 100.0);
            println!("{:>7.0} {:>10.4} {:>14.6e} {:>13}", f, dz, mag,
                     rel.map(|v| format!("{v:+.3}%")).unwrap_or("-".into()));
            prev = Some(mag);
        }
    }
}
