//! 二重积分在 `d0 → 0` 时的**收敛性**（`EVAL15 §10`）：确认"15.9 % 跳变"是
//! **网格分辨率不足**（`dz` 比 `d0` 还粗），不是物理不连续。
use rart_core::render::double_diffraction::{grid_step, DoubleGeom};
use std::f64::consts::PI;

fn main() {
    let k = 2.0 * PI * 1000.0 / 343.0;
    println!("{:>10} {:>10} {:>10} {:>12}", "d0", "dz", "dz/d0", "|G2|");
    for d0 in [1e-2, 5e-3, 2e-3, 1e-3, 5e-4] {
        let g = DoubleGeom::slit(0.45, d0, 0.55, 0.19, -0.09);
        // 网格必须细于 d0：取 dz ≤ d0/4
        let dz = grid_step(4000.0).min(d0 / 4.0);
        let (re, im) = g.line_2d(k, 0.6, dz);
        println!("{:>10.1e} {:>10.1e} {:>10.1} {:>12.6e}",
                 d0, dz, dz / d0, (re * re + im * im).sqrt());
    }
}
