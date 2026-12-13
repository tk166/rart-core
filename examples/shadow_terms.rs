//! 影界（θ→0）处各项的取值 —— 定位 `AUDIT A3` 的频率漂移。
//!
//! 解析：`θ→0` 时 `cot(θ)→1/θ`，`X = kL·a`，`a→2`，
//! `F(X) ≈ √(πX)·e^{jπ/4}(1 − j/√(πX))`（大 X 时的渐近）……
//! 更稳的看法：`cot(θ)F(kLa)` 在 `θ→0` 的**有限极限**应为
//! `n·√(2πkL)·e^{jπ/4}`（Kouyoumjian–Pathak 的边界极限）。
//! 本探针把实现里的 `ratio·√(πkL)·g` 与这个解析极限逐频对照。
use rart_core::render::diffraction::WedgeGeom;
use std::f64::consts::PI;

fn main() {
    // 与 shadow_probe 同一几何
    let mut m = rart_core::geom::obj::MeshData::default();
    for v in [[0.0, -6.0, -10.0], [0.0, 6.0, -10.0], [0.0, 6.0, 0.0], [0.0, -6.0, 0.0]] {
        m.verts.push(v)
    }
    m.faces = vec![[0, 1, 2], [0, 2, 3]];
    m.mats = vec!["s".into(); 2];
    m.patches = vec![0, 0];
    let e = rart_core::geom::edges::extract_edges(&m, 20.0);
    let occ = rart_core::geom::bvh::Occluder::new(&m);
    let ps = rart_core::geom::edges::diffraction_paths_checked(
        &occ, &e, [-3.0, 0.0, 0.0], [3.0, 0.0, 0.0], 0.0, &[], true, &|_| true);
    let b = ps.iter().min_by(|a, b| a.excess.total_cmp(&b.excess)).unwrap();
    let g = WedgeGeom { n: b.wedge_n, s: b.s, r: b.r, phi_s: b.phi_s, phi_r: b.phi_r,
                        sin2_beta0: b.sin2_beta0, reflection_sign: 1.0 };
    println!("n={} s={:.4} r={:.4} φs={:.6} φr={:.6} sin²β0={:.4} L={:.4}",
             g.n, g.s, g.r, g.phi_s, g.phi_r, g.sin2_beta0, g.l_param());
    println!("\n{:>7} {:>12} {:>14} {:>14} {:>10}", "f", "|U|", "KP 边界极限", "比值", "kL");
    let l = g.l_param();
    for f in [125.0f64, 250.0, 500.0, 1000.0, 2000.0, 4000.0] {
        let k = 2.0 * PI * f / 343.0;
        let (re, im) = g.diffracted_over_free(k);
        let u = (re * re + im * im).sqrt();
        // KP 影界极限：|u_d| = 1/(2n√(2πk)) · n√(2πkL) / √L = 1/2
        // —— 与 k 无关。所以任何偏离都是实现的问题，不是物理。
        let want = 0.5;
        println!("{:>7.0} {:>12.6} {:>14.6} {:>14.4} {:>10.2}", f, u, want, u / want, k * l);
    }
    println!("\n⇒ 解析上影界处 |u_d/u_free| 恒为 0.5（与 k 无关）。实测随 f 单调下降 ⇒ 实现的
   θ→0 分支里混进了 k（`ratio = -n` 之后仍乘 √(πkL)，而真正的极限抵消掉了 k）。");
}
