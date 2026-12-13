//! 探针：把交错双墙里"缝→缝"那一对的全部几何量打出来，用于手算核对。
use rart_core::geom::{edges, obj::load_obj, parallel2d};

fn main() {
    let m = load_obj(std::path::Path::new(
        "/Users/tkalpha/prj/261208-sa-temp/geo/slit2d/sheets.obj")).unwrap();
    let ed = edges::extract_edges(&m, 20.0);
    println!("棱 {} 条", ed.len());
    let src = [-0.30, 0.0, 0.0];
    let rcv = [0.75, 0.0, 0.0];
    // 打印 A 墙(lower 顶点 x=0,z=0.30) 与 B 墙(x=0.35,z=-0.30) 的棱
    for (i, e) in ed.iter().enumerate() {
        let near = |p: [f64; 3], q: [f64; 3]| -> bool {
            (p[0] - q[0]).abs() < 0.02 && (p[1] - q[1]).abs() < 0.02 && (p[2] - q[2]).abs() < 0.02
        };
        if near(e.a, [0.0, 0.0, 0.30]) || near(e.b, [0.0, 0.0, 0.30])
            || near(e.a, [0.35, 0.0, -0.30]) || near(e.b, [0.35, 0.0, -0.30]) {
            println!("棱{i}: a={:?} b={:?} dir={:?} n1={:?} n2={:?} boundary={} dihedral={:.1}°",
                     e.a.map(|v| (v * 1e4).round() / 1e4),
                     e.b.map(|v| (v * 1e4).round() / 1e4),
                     e.dir.map(|v| (v * 1e4).round() / 1e4),
                     e.n1.map(|v| (v * 1e4).round() / 1e4),
                     e.n2.map(|v| (v * 1e4).round() / 1e4),
                     e.boundary, e.dihedral.to_degrees());
        }
    }
    let pairs = parallel2d::parallel_pairs(&m, &ed, src, rcv, 1e-3);
    println!("\n平行棱对 {} 组，其中 valid={}", pairs.len(), pairs.iter().filter(|p| p.valid).count());
    for p in pairs.iter() {
        println!("d0={:.4} r_s={:.4} r_r={:.4} z1={:?} z2={:?} th=({:.1},{:.1},{:.1},{:.1})° valid={}",
                 p.d0, p.r_s, p.r_r, p.z1, p.z2,
                 p.th_s1.to_degrees(), p.th_a1.to_degrees(),
                 p.th_b2.to_degrees(), p.th_r2.to_degrees(), p.valid);
    }
}
