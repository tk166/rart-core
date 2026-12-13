//! **薄屏收敛性**：证明 `v = d0·sinh(s)` 变换解决了"`dz` 必须 ≲ `d0`"的欠收敛问题。
//!
//! 参照实现（直角网格）在 d0=1 mm 上把 ppw 8.5→34 结果变 30 %；本实现应在同一预算下稳定。
use rart_core::render::double_diffraction::DoubleGeom;
use std::f64::consts::PI;

fn main() {
    let a = 0.12;
    let k = 2.0 * PI * 1000.0 / 343.0;
    println!("### 薄屏 d0=1 mm、1 kHz：固定 dz，改变屏厚 ⇒ 结果应平滑（无奇异）");
    println!("{:>10} {:>16} {:>14}", "d0 (m)", "|G2| (segment)", "相对上一档");
    let mut prev: Option<f64> = None;
    for d0 in [1e-2, 5e-3, 2e-3, 1e-3, 5e-4, 1e-4] {
        let g = DoubleGeom::slit(0.45, d0, 0.55, 0.25 - a / 2.0, -0.15 + a / 2.0);
        let (re, im) = g.integrate_segment(k, (0.1, 0.3), (-0.2, 0.0), 0.003);
        let m = (re * re + im * im).sqrt();
        let rel = prev.map(|p: f64| (m / p - 1.0) * 100.0);
        println!("{:>10.1e} {:>16.6e} {:>13}", d0, m,
                 rel.map(|v| format!("{v:+.3}%")).unwrap_or("-".into()));
        prev = Some(m);
    }
    println!("\n### dz 收敛（d0 = 1 mm）");
    println!("{:>10} {:>16} {:>14}", "dz", "|G2|", "相对上一档");
    let g = DoubleGeom::slit(0.45, 1e-3, 0.55, 0.25 - a / 2.0, -0.15 + a / 2.0);
    let mut prev: Option<f64> = None;
    for dz in [0.02, 0.01, 0.005, 0.0025] {
        let (re, im) = g.integrate_segment(k, (0.1, 0.3), (-0.2, 0.0), dz);
        let m = (re * re + im * im).sqrt();
        let rel = prev.map(|p: f64| (m / p - 1.0) * 100.0);
        println!("{:>10.4} {:>16.6e} {:>13}", dz, m,
                 rel.map(|v| format!("{v:+.3}%")).unwrap_or("-".into()));
        prev = Some(m);
    }
}
