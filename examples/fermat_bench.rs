//! 第0步收益实测：现行 `fermat_point`（3×80 三分搜索）vs **展开法闭式**（O(1)）。
//!
//! 原理：棱是一条**直线段**。最小化 `|S−Q| + |R−Q|`（Q 在线段上）等价于
//! 把 R 关于该直线**镜像**成 R'，再取直线 S→R' 与棱所在直线的交点；若交点在段外则取端点。
//! 这是精确解（不是近似），只需几次点积。
use rart_core::geom::edges;
use std::time::Instant;

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] { [a[0]-b[0], a[1]-b[1], a[2]-b[2]] }
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 { a[0]*b[0]+a[1]*b[1]+a[2]*b[2] }
fn norm(a: [f64; 3]) -> f64 { dot(a,a).sqrt() }

/// 现行实现（与 `edges.rs` 里 `fermat_point` 同一算法）
fn fermat_search(e: &edges::Edge, ps: [f64; 3], pr: [f64; 3]) -> [f64; 3] {
    let f = |t: f64| -> f64 {
        let q = [e.a[0]+e.dir[0]*t, e.a[1]+e.dir[1]*t, e.a[2]+e.dir[2]*t];
        norm(sub(ps,q)) + norm(sub(pr,q))
    };
    let (mut lo, mut hi) = (0.0f64, e.length);
    for _ in 0..80 {
        let m1 = lo + (hi-lo)/3.0;
        let m2 = hi - (hi-lo)/3.0;
        if f(m1) < f(m2) { hi = m2 } else { lo = m1 }
    }
    let t = 0.5*(lo+hi);
    [e.a[0]+e.dir[0]*t, e.a[1]+e.dir[1]*t, e.a[2]+e.dir[2]*t]
}

/// 闭式：把 pr 关于棱所在直线镜像，取 S→R' 与直线的交点，clamp 到段内。
fn fermat_closed(e: &edges::Edge, ps: [f64; 3], pr: [f64; 3]) -> [f64; 3] {
    let d = e.dir;
    let w = sub(pr, e.a);
    let t_r = dot(w, d);                       // pr 在直线上的参数
    let perp = [w[0]-t_r*d[0], w[1]-t_r*d[1], w[2]-t_r*d[2]];
    let r_img = [pr[0]-2.0*perp[0], pr[1]-2.0*perp[1], pr[2]-2.0*perp[2]];
    let v = sub(r_img, ps);
    let den = dot(v, d);
    let t = if den.abs() < 1e-12 { 0.0 } else { dot(sub(e.a, ps), d) / den + 0.0 };
    // 交点参数：ps + s·v 满足 (ps + s v − a)·d = 0
    let s = if den.abs() < 1e-12 { 0.0 } else { dot(sub(e.a, ps), d) / den };
    let _ = t;
    let tq = dot(sub([ps[0]+s*v[0], ps[1]+s*v[1], ps[2]+s*v[2]], e.a), d);
    let tq = tq.clamp(0.0, e.length);
    [e.a[0]+tq*d[0], e.a[1]+tq*d[1], e.a[2]+tq*d[2]]
}

fn main() {
    let m = rart_core::geom::obj::load_obj(std::path::Path::new(
        "/Users/tkalpha/prj/261208-sa-temp/geo/rs6/mesh_real.obj")).unwrap();
    let ed = edges::extract_edges(&m, 20.0);
    println!("棱 {} 条", ed.len());
    let ps = [2.487, 2.985, 0.176];
    let pr = [8.512, 2.985, 0.006];
    // 精度对照
    let mut worst = 0.0f64;
    for e in &ed {
        let a = fermat_search(e, ps, pr);
        let b = fermat_closed(e, ps, pr);
        let d = norm(sub(a, b));
        worst = worst.max(d);
    }
    println!("闭式 vs 三分搜索：最大位置差 {:.3e} m", worst);

    let rep = 200;
    let t0 = Instant::now();
    for _ in 0..rep { for e in &ed { std::hint::black_box(fermat_search(e, ps, pr)); } }
    let t_search = t0.elapsed().as_secs_f64() / rep as f64;
    let t0 = Instant::now();
    for _ in 0..rep { for e in &ed { std::hint::black_box(fermat_closed(e, ps, pr)); } }
    let t_closed = t0.elapsed().as_secs_f64() / rep as f64;
    println!("一轮 {} 条棱：三分搜索 {:.3} ms，闭式 {:.3} ms ⇒ 提速 {:.0}×",
             ed.len(), t_search*1e3, t_closed*1e3, t_search/t_closed.max(1e-12));
    // 折算到 279k 对（每对 3 次）
    let pairs = 279_446f64;
    println!("折算到 RS6 的 279k 候选对（每对 3 次调用）：{:.2} s → {:.2} s（省 {:.2} s）",
             pairs*3.0*t_search/ed.len() as f64, pairs*3.0*t_closed/ed.len() as f64,
             pairs*3.0*(t_search-t_closed)/ed.len() as f64);
}
