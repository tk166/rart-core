//! **A3 定位**：影界处的 `|u_d/u_free|` 随 `θ→0⁺` 是否收敛？收敛到什么？
//!
//! `shadow_boundary_gives_half` 期望 0.5。但它给不出结论，因为三个来源的数字互相矛盾。
//! 这里不预设 0.5，而是**直接取数值极限**（θ 逐步减小），看它稳定在哪里。
use rart_core::render::diffraction::WedgeGeom;
use std::f64::consts::PI;

fn main() {
    // 几何：刀口（n=2），s=r=3 ⇒ L=1.5；源/收都在屏平面上（φs=3π/2, φr=π/2）
    let base = WedgeGeom { n: 2.0, s: 3.0, r: 3.0, phi_s: 3.0 * PI / 2.0, phi_r: PI / 2.0,
                           sin2_beta0: 1.0, reflection_sign: 1.0 };
    println!("θ→0 的数值极限（β 从上方趋近 −π，即从**阴影侧**趋近影界）：");
    println!("{:>10} {:>14} {:>14} {:>14} {:>14}", "φr−π/2", "|U| 125Hz", "|U| 1kHz", "|U| 4kHz", "Σ|U|/3");
    for e in [1e-1f64, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 1e-5, 1e-6, 1e-8] {
        let g = WedgeGeom { phi_r: PI / 2.0 - e, ..base };
        let mut vals = vec![];
        for f in [125.0f64, 1000.0, 4000.0] {
            let k = 2.0 * PI * f / 343.0;
            let (re, im) = g.diffracted_over_free(k);
            vals.push((re * re + im * im).sqrt());
        }
        println!("{:>10.0e} {:>14.6} {:>14.6} {:>14.6} {:>14.6}",
                 e, vals[0], vals[1], vals[2], vals.iter().sum::<f64>() / 3.0);
    }
    println!("\n对照：从**受照侧**趋近（φr = π/2 + e）：");
    for e in [1e-1f64, 1e-2, 1e-3, 1e-4, 1e-6] {
        let g = WedgeGeom { phi_r: PI / 2.0 + e, ..base };
        let mut vals = vec![];
        for f in [125.0f64, 1000.0, 4000.0] {
            let k = 2.0 * PI * f / 343.0;
            let (re, im) = g.diffracted_over_free(k);
            vals.push((re * re + im * im).sqrt());
        }
        println!("{:>10.0e} {:>14.6} {:>14.6} {:>14.6}", e, vals[0], vals[1], vals[2]);
    }
}
