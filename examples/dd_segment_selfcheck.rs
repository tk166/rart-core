//! **`integrate_segment` 的自校判据**：线段窗口拉宽时，必须趋近 `line_2d`（无限长）的结果。
//!
//! 这是唯一能检验"有限线段版"的独立方式（没有外部参照）：若两者在宽窗口下不一致，
//! 说明窗口/taper/权重口径有错。
use rart_core::render::double_diffraction::DoubleGeom;
use std::f64::consts::PI;

fn main() {
    let a = 0.12;
    let d0 = 0.012;
    let g = DoubleGeom::slit(0.45, d0, 0.55, 0.25 - a / 2.0, -0.15 + a / 2.0);
    // 驻相点
    let h = g.r_s + g.d0 + g.r_r;
    let z1c = g.z_s + (g.z_r - g.z_s) * g.r_s / h;
    let z2c = g.z_s + (g.z_r - g.z_s) * (g.r_s + g.d0) / h;
    println!("驻相点 z1c={z1c:.4} z2c={z2c:.4}\n");
    let dz = 343.0 / (8.5 * 4000.0);
    println!("{:>7} {:>8} {:>16} {:>16} {:>10}", "f", "窗口半宽", "segment", "line_2d", "相对差");
    for f in [500.0f64, 1000.0, 2000.0, 4000.0] {
        let k = 2.0 * PI * f / 343.0;
        let (lr, li) = g.line_2d(k, 1.2, dz);
        let lm = (lr * lr + li * li).sqrt();
        for half in [0.3f64, 0.6, 1.2] {
            let (sr, si) = g.integrate_segment(k, (z1c - half, z1c + half),
                                                  (z2c - half, z2c + half), dz);
            let sm = (sr * sr + si * si).sqrt();
            println!("{:>7.0} {:>8.1} {:>16.6e} {:>16.6e} {:>9.2}%",
                     f, half, sm, lm, (sm / lm - 1.0) * 100.0);
        }
    }
}
