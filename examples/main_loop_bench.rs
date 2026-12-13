//! RS6 主循环成本分解：`平面组²×棱数` 次访问里，各阶段占多少。
use rart_core::geom::bvh::Occluder;
use rart_core::geom::edges;
use std::time::Instant;

fn main() {
    let path = std::env::args().nth(1)
        .unwrap_or_else(|| "/Users/tkalpha/prj/261208-sa-temp/geo/rs6/mesh_real.obj".to_string());
    let m = rart_core::geom::obj::load_obj(std::path::Path::new(&path)).unwrap();

    let gs = rart_core::geom::early::plane_groups(&m, 0.5, 1e-3);
    let comp = edges::triangle_components(&m);
    let occ = Occluder::new(&m);
    let ed = edges::extract_edges_indexed(&m, 20.0, occ.bvh(), 1e-3);
    println!("三角 {}，棱 {}，平面组 {}", m.num_triangles(), ed.len(), gs.len());
    let (ps, pr) = if path.contains("cr3") {
        ([-2.02, 2.0, 2.38], [7.84, 0.0, 1.23])
    } else {
        ([2.487, 2.985, 0.176], [8.512, 2.985, 0.006])
    };
    let combos = gs.len() * gs.len();
    println!("(源链,收链) 组合 = {}² = {}；总访问 = {} × {} = {:.2e}",
             gs.len(), combos, combos, ed.len(), (combos*ed.len()) as f64);
    // 只做"单棱 fermat + junction + 可见性"的一次完整访问成本
    let reps = 3usize;
    let t0 = Instant::now();
    let mut acc = 0usize;
    for _ in 0..reps {
        let r = edges::diffraction_paths_unified(&occ, &ed, ps, pr, 0.001, &[], false, &comp, &|_| true);
        acc += r.len();
    }
    let dt = t0.elapsed().as_secs_f64()/reps as f64;
    println!("一次 `diffraction_paths_unified`（{} 棱）: {:.3} ms ⇒ 折算 {} 组合 ≈ {:.1} s",
             ed.len(), dt*1e3, combos, dt*combos as f64);
    let _ = acc;
}
