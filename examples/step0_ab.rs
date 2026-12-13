//! 步 0 A/B：同一场景，`junction_cand` 有/无，`fermat` 闭式（只有一种实现）。
use rart_core::geom::{bvh::Occluder, edges, obj::load_obj};
use std::time::Instant;

fn main() {
    let m = load_obj(std::path::Path::new(
        "/Users/tkalpha/prj/261208-sa-temp/geo/rs6/mesh_real.obj")).unwrap();
    let occ = Occluder::new(&m);
    let comp = edges::triangle_components(&m);
    let ps = [2.487, 2.985, 0.176];
    let pr = [8.512, 2.985, 0.006];
    let ed_idx = edges::extract_edges_indexed(&m, 20.0, occ.bvh(), 1e-3);
    let ed_bf = edges::extract_edges(&m, 20.0);
    let pair = |e: &[edges::Edge]| {
        let t0 = Instant::now();
        let mut n = 0;
        for _ in 0..20 {
            n += edges::diffraction_paths_unified(&occ, e, ps, pr, 0.001, &[], false, &comp, &|_| true).len();
        }
        (t0.elapsed().as_secs_f64() / 20.0, n / 20)
    };
    // 预热
    let _ = edges::diffraction_paths_unified(&occ, &ed_idx, ps, pr, 0.001, &[], false, &comp, &|_| true);
    let (t_bf, n_bf) = pair(&ed_bf);
    let (t_idx, n_idx) = pair(&ed_idx);
    println!("暴力全网格扫描 : {:.2} ms/次，{} 条路径", t_bf * 1e3, n_bf);
    println!("junction 候选表: {:.2} ms/次，{} 条路径", t_idx * 1e3, n_idx);
    println!("⇒ 提速 {:.2}×；路径数相同 = {}", t_bf / t_idx, n_bf == n_idx);
}
