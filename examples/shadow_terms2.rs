//! 影界附近 `β₁ = φr−φs`、`β₂ = φr+φs` 的实际取值（定位 A3）。
//!
//! 影界的定义是 `β₂ ≡ π (mod 2π)` 或 `β₁` 同 —— 取决于 `n`。
//! 对 `n=2`（刀口）：影界在 `β = π`；对 `n=1.5`（270° 楔）：影界在 `β = π·n = 1.5π`。
use std::f64::consts::PI;

fn main() {
    let (n, phis, phir) = (2.0f64, 4.7123889803846897f64, 1.5707963267948966f64);
    let b1 = phir - phis;
    let b2 = phir + phis;
    println!("n={n}  φs={:.6}  φr={:.6}", phis, phir);
    println!("β1 = φr−φs = {:.6} (={:.2}°)", b1, b1.to_degrees());
    println!("β2 = φr+φs = {:.6} (={:.2}°)", b2, b2.to_degrees());
    println!("影界条件：β = π (mod 2π)  ⇒ 真实影界在 β=±π=±{:.4}", PI);
    println!();
    // 每个 term：哪个分支的 θ 接近整数倍 π
    for (nm, beta) in [("β1", b1), ("β2", b2)] {
        for plus in [false, true] {
            let theta = (PI + if plus { beta } else { -beta }) / (2.0 * n);
            let shift = if plus { PI } else { -PI };
            let nn = ((beta + shift) / (2.0 * PI * n)).round();
            // φ_N = nπN − β/2 的等价形式：a = 2cos²((2πnN−β)/2)
            let half = (2.0 * PI * n * nn - beta) / 2.0;
            let a = 2.0 * half.cos().powi(2);
            let near = (theta / PI - (theta / PI).round()).abs() < 1e-3;
            println!("  {nm} sign={:+}  θ={:.6} (θ/π={:.6})  φN={:.6}  a={:.6}  {}",
                     if plus { 1 } else { -1 }, theta, theta / PI, half, a,
                     if near { "← θ≈mπ（边界）" } else { "" });
        }
    }
    println!();
    println!("⇒ β1/β2 = −π 精确成立（受照/阴影的分界）⇒ 两个 term 各有一个边界分支。");
    println!("   而 φs+φr = {:.6} = {:.2}π，φr−φs = {:.6} = {:.2}π", b2, b2 / PI, b1, b1 / PI);
}
