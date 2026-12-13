//! **A3 的决定性判据**：影界的**两侧极限**。
//!
//! UTD（K–P）的边界行为：影界两侧的 `u_d/u_free` 是 `0.5 ± δ(kL)`，而
//! **`δ → 0` 当 `kL → ∞`**，且**两侧极限的复数平均精确等于 0.5**（这就是 `sgn(d)=0` 那一支）。
//! 所以判据不是"某一侧等于 0.5"，而是：
//!   ① 两侧的**平均**恒等于 0.5（与 k 无关）；
//!   ② 单侧偏离 δ 随 `kL` 减小而增大（过渡区宽度 ∝ 1/√(kL)，物理）。
use rart_core::render::diffraction::WedgeGeom;
use std::f64::consts::PI;

fn main() {
    let base = WedgeGeom { n: 2.0, s: 3.0, r: 3.0, phi_s: 3.0 * PI / 2.0, phi_r: PI / 2.0,
                           sin2_beta0: 1.0, reflection_sign: 1.0 };
    println!("{:>7} {:>9} {:>12} {:>12} {:>14} {:>10}",
             "f", "kL", "阴影侧", "受照侧", "复数平均的模", "偏差 δ");
    for f in [125.0f64, 250.0, 500.0, 1000.0, 2000.0, 4000.0] {
        let k = 2.0 * PI * f / 343.0;
        // 两侧：φr = π/2 ∓ ε（ε 足够小，落在同一过渡区内）
        let sh = WedgeGeom { phi_r: PI / 2.0 - 1e-9, ..base };
        let li = WedgeGeom { phi_r: PI / 2.0 + 1e-9, ..base };
        let (sr, si) = sh.diffracted_over_free(k);
        let (lr, li_) = li.diffracted_over_free(k);
        let mean = ((sr + lr) / 2.0, (si + li_) / 2.0);
        let mm = (mean.0 * mean.0 + mean.1 * mean.1).sqrt();
        let dev = (((sr * sr + si * si).sqrt() + (lr * lr + li_ * li_).sqrt()) / 2.0 - 0.5).abs();
        println!("{:>7.0} {:>9.2} {:>12.6} {:>12.6} {:>14.6} {:>10.4}",
                 f, k * base.l_param(),
                 (sr * sr + si * si).sqrt(), (lr * lr + li_ * li_).sqrt(), mm, dev);
    }
    println!("\n判据①：复数平均的模应恒为 0.5（与 f 无关）");
    println!("判据②：单侧偏离随 kL 增大而减小（过渡区宽度 ∝ 1/√(kL)）");
    // 验证 ② 的标度律
    println!("\n偏移 δ 的标度（δ·√(kL) 应为常数）：");
    for f in [125.0f64, 500.0, 4000.0] {
        let k = 2.0 * PI * f / 343.0;
        let sh = WedgeGeom { phi_r: PI / 2.0 - 1e-9, ..base };
        let (sr, si) = sh.diffracted_over_free(k);
        let u = (sr * sr + si * si).sqrt();
        let kl = k * base.l_param();
        println!("  f={:5.0}: δ={:+.4}  δ·√(kL)={:+.4}", f, u - 0.5, (u - 0.5) * kl.sqrt());
    }
}
