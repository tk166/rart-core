//! 第0步收益：`is_junction_at` 是 **O(三角数)**（`point_on_other_face` 遍历全网格）。
//! 实测它在每条棱上的成本，并折算到 RS6 的实际调用次数。
use rart_core::geom::edges;
use std::time::Instant;

fn main() {
    let m = rart_core::geom::obj::load_obj(std::path::Path::new(
        "/Users/tkalpha/prj/261208-sa-temp/geo/rs6/mesh_real.obj")).unwrap();
    let ed = edges::extract_edges(&m, 20.0);
    println!("三角 {}，棱 {}，平面组 ≈ ?", m.num_triangles(), ed.len());
    // 直接测：对每条棱取一个 q，跑一次 is_junction_at（经 diffraction 路径等价物）
    // 用单棱路径的整体耗时反推：跑 N 次 diffraction_paths_checked（含 junction），再对比关掉 junction 的版本不可行，
    // 所以这里直接调用同构逻辑：对每个 q 做一次 point_on_other_face 等价的遍历。
    let n = m.num_triangles();
    let qs: Vec<[f64;3]> = ed.iter().map(|e| [0.5*(e.a[0]+e.b[0]),0.5*(e.a[1]+e.b[1]),0.5*(e.a[2]+e.b[2])]).collect();
    let rep = 20;
    let t0 = Instant::now();
    let mut acc = 0usize;
    for _ in 0..rep {
        for q in &qs {
            // 复制 point_on_other_face 的主要开销：对全网格做面内判定
            for t in 0..n {
                let tri = m.tri(t);
                let (a,b,c) = (tri[0], tri[1], tri[2]);
                let e1=[b[0]-a[0],b[1]-a[1],b[2]-a[2]];
                let e2=[c[0]-a[0],c[1]-a[1],c[2]-a[2]];
                let nx = e1[1]*e2[2]-e1[2]*e2[1];
                let ny = e1[2]*e2[0]-e1[0]*e2[2];
                let nz = e1[0]*e2[1]-e1[1]*e2[0];
                let nl=(nx*nx+ny*ny+nz*nz).sqrt();
                if nl<=1e-12 { continue }
                let d=((q[0]-a[0])*nx+(q[1]-a[1])*ny+(q[2]-a[2])*nz)/nl;
                if d.abs()>1e-3 { continue }
                acc+=1;
            }
        }
    }
    let dt = t0.elapsed().as_secs_f64()/rep as f64;
    println!("一次「全网格面内判定」一轮（{} 棱 × {} 三角）: {:.2} ms", ed.len(), n, dt*1e3);
    println!("  ⇒ 单条棱 {:.1} µs", dt/ed.len() as f64*1e6);
    println!("  ⇒ 折算到 RS6 主循环（平面组 51² × 棱 1400 ≈ 3.6e6 次）: {:.0} s",
             3.6e6*dt/ed.len() as f64);
    let _ = acc;
}
