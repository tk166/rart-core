//! junction 候选表的剪枝率（任意网格）。`EVAL13 §11.4` 的数字由此产出。
use rart_core::geom::{bvh::Occluder, edges, obj::load_obj};

fn main() {
    let path = std::env::args().nth(1).expect("用法: junction_stats <mesh.obj>");
    let m = load_obj(std::path::Path::new(&path)).unwrap();
    let occ = Occluder::new(&m);
    let mut longest = 0.0f64;
    for t in 0..m.num_triangles() {
        let [a, b, c] = m.tri(t);
        let s = ((b[0]-a[0]).powi(2)+(b[1]-a[1]).powi(2)+(b[2]-a[2]).powi(2)).sqrt()
              + ((c[0]-a[0]).powi(2)+(c[1]-a[1]).powi(2)+(c[2]-a[2]).powi(2)).sqrt();
        longest = longest.max(s);
    }
    let ed = edges::extract_edges_indexed(&m, 20.0, occ.bvh(), 1e-3);
    let empty = ed.iter().filter(|e| e.junction_cand.as_ref().map_or(false, |c| c.is_empty())).count();
    let tot: usize = ed.iter().map(|e| e.junction_cand.as_ref().map_or(0, |c| c.len())).sum();
    let mx = ed.iter().map(|e| e.junction_cand.as_ref().map_or(0, |c| c.len())).max().unwrap_or(0);
    println!("{}：三角 {}，棱 {}", path, m.num_triangles(), ed.len());
    println!("  pad = tol·(1+最长(|e1|+|e2|)) = 1e-3·(1+{:.1}) = {:.4} m", longest, 1e-3*(1.0+longest));
    println!("  候选表为空 {} 条棱（{:.1}%）；平均 {:.1}；最大 {}；剪枝 {:.0}×",
             empty, 100.0*empty as f64/ed.len() as f64, tot as f64/ed.len() as f64, mx,
             m.num_triangles() as f64/(tot as f64/ed.len() as f64));
}
