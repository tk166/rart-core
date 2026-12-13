//! 影界（h=0）与近影界（h=1e-4）处的单棱 |U| —— 审计 `shadow_boundary_gives_half` 的当前状态。
use rart_core::render::diffraction::WedgeGeom;
use std::f64::consts::PI;

fn main() {
    // 与测试同一几何：薄屏 edge 在 x=0、z∈[-10,0]，源(-3,0,0)、收(3,0,0)
    let mut m = rart_core::geom::obj::MeshData::default();
    for v in [[0.0, -6.0, -10.0], [0.0, 6.0, -10.0], [0.0, 6.0, 0.0], [0.0, -6.0, 0.0]] {
        m.verts.push(v)
    }
    m.faces = vec![[0, 1, 2], [0, 2, 3]];
    m.mats = vec!["s".into(); 2];
    m.patches = vec![0, 0];
    let e = rart_core::geom::edges::extract_edges(&m, 20.0);
    let occ = rart_core::geom::bvh::Occluder::new(&m);
    println!("{:>8} {:>10} {:>10} {:>10}", "f", "|U| h=0", "|U| h=1e-4", "偏差(h=0)");
    let mut worst = 0.0f64;
    for dz in [0.0f64, 1e-4] {
        let ps = rart_core::geom::edges::diffraction_paths_checked(
            &occ, &e, [-3.0, 0.0, 0.0], [3.0, dz, 0.0], 0.0, &[], true, &|_| true);
        if ps.is_empty() { println!("  z={dz}: 无路径"); continue }
        let b = ps.iter().min_by(|a, b| a.excess.partial_cmp(&b.excess).unwrap()).unwrap();
        let g = WedgeGeom { n: b.wedge_n, s: b.s, r: b.r, phi_s: b.phi_s, phi_r: b.phi_r,
                            sin2_beta0: b.sin2_beta0, reflection_sign: 1.0 };
        for fc in [125.0f64, 250.0, 500.0, 1000.0, 2000.0, 4000.0] {
            let k = 2.0 * PI * fc / 343.0;
            let (re, im) = g.diffracted_over_free(k);
            let u = (re * re + im * im).sqrt();
            if dz == 0.0 { worst = worst.max((u - 0.5).abs()) }
            print!("{:>8.0} {:>10.4}", fc, u);
            if dz == 0.0 { print!(" {:>10} {:>10.4}", "-", (u - 0.5).abs());
                           println!() } else { println!() }
        }
    }
    println!("\n最大偏差（h=0）{worst:.4}（判据 0.5±容差）");
}
