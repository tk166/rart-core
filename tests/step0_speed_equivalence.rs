//! **步 0 的两个加速必须是"等价变换"**（`EVAL13 §11`）。
//!
//! 判据（与实现**不同源**）：
//! 1. 闭式费马点 vs 三分搜索：**目标值**必须一致到 1e-9·L，且闭式值**不劣**（三分只是逼近凸函数极小）。
//! 2. junction 候选表必须**是暴力扫描结果的父集**：凡暴力能命中的三角形，候选表里必须有。
//!    （父集是保守性；反过来"候选 ⊋ 暴力"是允许的，只是多做几次窄相位。）
use rart_core::geom::{bvh::Bvh, edges, obj::MeshData};

fn tri_mesh() -> MeshData {
    let mut m = MeshData::default();
    m.verts = vec![
            // 地板 z=0（两三角）
            [0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [4.0, 4.0, 0.0], [0.0, 4.0, 0.0],
            // 立在地板上的屏 x∈[1,2], z∈[0,2]
            [1.0, 1.0, 0.0], [2.0, 1.0, 0.0], [2.0, 1.0, 2.0], [1.0, 1.0, 2.0],
    ];
    m.faces = vec![[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]];
    m.mats = vec!["w".into(); 4];
    m.patches = vec![0, 0, 1, 1];
    m
}

fn check_fermat_on_mesh(m: &MeshData) {
    let ed = edges::extract_edges(m, 20.0);
    assert!(!ed.is_empty(), "网格没有可测棱");
    let cases = [
        ([2.487, 2.985, 0.176], [8.512, 2.985, 0.006]),
        ([1.0, 0.5, 1.2], [7.0, 3.5, 1.0]),
        ([-2.0, 4.0, 2.0], [9.0, -1.0, 0.3]),
    ];
    let mut worst_val = 0.0f64;
    let mut n_closed_better = 0usize;
    for (ps, pr) in cases {
        for e in &ed {
            let q = edges::fermat_point_public(e, ps, pr);
            let f = |x: f64| {
                let qq = [e.a[0] + e.dir[0] * x, e.a[1] + e.dir[1] * x, e.a[2] + e.dir[2] * x];
                let a = qq[0] - ps[0]; let b = qq[1] - ps[1]; let c = qq[2] - ps[2];
                let d = qq[0] - pr[0]; let f2 = qq[1] - pr[1]; let g = qq[2] - pr[2];
                (a * a + b * b + c * c).sqrt() + (d * d + f2 * f2 + g * g).sqrt()
            };
            // 金标准：**稠密采样 + 局部黄金分割精修**（与三分搜索不同实现，避免同源）
            let n = 2000;
            let mut tbest = 0.0;
            let mut vbest = f64::INFINITY;
            for i in 0..=n {
                let t = e.length * i as f64 / n as f64;
                let v = f(t);
                if v < vbest { vbest = v; tbest = t }
            }
            let lo = (tbest - 2.0 * e.length / n as f64).max(0.0);
            let hi = (tbest + 2.0 * e.length / n as f64).min(e.length);
            let (mut a, mut b) = (lo, hi);
            let gr = 0.5 * (5.0f64.sqrt() - 1.0);
            for _ in 0..60 {
                let c = b - gr * (b - a);
                let d = a + gr * (b - a);
                if f(c) < f(d) { b = d } else { a = c }
            }
            let v_gold = f(0.5 * (a + b)).min(vbest);
            let u = [q[0] - e.a[0], q[1] - e.a[1], q[2] - e.a[2]];
            let x = u[0] * e.dir[0] + u[1] * e.dir[1] + u[2] * e.dir[2];
            assert!((x - x.clamp(0.0, e.length)).abs() < 1e-12, "闭式解的参数越界");
            let v_closed = f(x.clamp(0.0, e.length));
            let scale = v_gold.max(1e-9);
            let rel = (v_closed - v_gold).abs() / scale;
            if rel > worst_val { worst_val = rel }
            assert!(v_closed <= v_gold + 1e-9 * scale,
                    "闭式解劣于金标准：{:.12} > {:.12}（相对 {:.2e}）", v_closed, v_gold, rel);
            if v_closed < v_gold - 1e-12 { n_closed_better += 1 }
        }
    }
    println!("闭式 vs 稠密采样+黄金分割：最大相对差 {:.2e}；闭式更优 {} 次", worst_val, n_closed_better);
    assert!(worst_val < 1e-9, "闭式解与金标准不一致（相对 {:.2e}）", worst_val);
}

#[test]
fn closed_form_fermat_matches_golden_on_synthetic_mesh() {
    check_fermat_on_mesh(&tri_mesh());
}

#[test]
#[ignore = "需要外部数据集 geo/rs6/mesh_real.obj（设置 RART_DATA_DIR）"]
fn closed_form_fermat_matches_ternary_search() {
    // 用真实几何：RS6 的墙 + 箱子，棱多且长度差异大
    let path = match std::env::var("RART_DATA_DIR") {
        Ok(d) => std::path::PathBuf::from(d),
        Err(_) => std::path::PathBuf::from("/Users/tkalpha/prj/261208-sa-temp"),
    }.join("geo/rs6/mesh_real.obj");
    assert!(path.exists(), "缺少外部测试数据 {}（可用 RART_DATA_DIR 指定）", path.display());
    let m = rart_core::geom::obj::load_obj(&path).unwrap();
    let ed = edges::extract_edges(&m, 20.0);
    assert!(ed.len() > 100, "棱太少（{}），判据没有说服力", ed.len());
    check_fermat_on_mesh(&m);
}

#[test]
fn junction_candidates_are_superset_of_bruteforce() {
    check_superset_on(tri_mesh());
}

#[test]
#[ignore = "需要外部数据集 geo/rs6/mesh_real.obj（设置 RART_DATA_DIR）"]
fn junction_candidates_are_superset_of_bruteforce_rs6() {
    let real = match std::env::var("RART_DATA_DIR") {
        Ok(d) => std::path::PathBuf::from(d),
        Err(_) => std::path::PathBuf::from("/Users/tkalpha/prj/261208-sa-temp"),
    }.join("geo/rs6/mesh_real.obj");
    assert!(real.exists(), "缺少外部测试数据 {}（可用 RART_DATA_DIR 指定）", real.display());
    let real = rart_core::geom::obj::load_obj(&real).unwrap();
    check_superset_on(real);
}

fn check_superset_on(m: MeshData) {
    let bv = Bvh::build(&m);
    let ed_full = edges::extract_edges_indexed(&m, 20.0, &bv, 1e-3);
    let ed_plain = edges::extract_edges(&m, 20.0);
    assert_eq!(ed_full.len(), ed_plain.len());
    assert!(ed_full.iter().any(|e| e.junction_cand.as_ref().map_or(false, |c| !c.is_empty())),
            "场景里明明有立在地板上的屏，候选表却全空 ⇒ 判据没测到东西");
    // 沿每条棱密采样，比对"暴力命中集合 ⊆ 候选命中集合"
    let tol = 1e-3;
    let mut checked = 0usize;
    for (e_full, e_plain) in ed_full.iter().zip(ed_plain.iter()) {
        assert!(e_full.junction_cand.is_some());
        for i in 0..=40 {
            let t = e_plain.length * i as f64 / 40.0;
            let q = [e_plain.a[0] + e_plain.dir[0] * t,
                     e_plain.a[1] + e_plain.dir[1] * t,
                     e_plain.a[2] + e_plain.dir[2] * t];
            let bf = edges::junction_bruteforce(e_plain, &m, q, tol);
            let cf = edges::junction_with_candidates(e_full, &m, q, tol);
            match (bf, cf) {
                (Some(_), Some(_)) => {}
                (None, None) => {}
                (Some(tb), None) => panic!("漏判：暴力命中三角 {}，候选版没命中（q={:?}）", tb, q),
                (None, Some(tc)) => panic!("多判：候选版命中三角 {} 而暴力没有（q={:?}）", tc, q),
            }
            checked += 1;
        }
    }
    let ne = ed_full.iter().filter(|e| e.junction_cand.as_ref().map_or(false, |c| !c.is_empty())).count();
    let tot: usize = ed_full.iter().map(|e| e.junction_cand.as_ref().map_or(0, |c| c.len())).sum();
    println!("三角 {} / 棱 {}：逐棱采样 {} 个点 ⇒ 候选版与暴力版**结论完全一致**；\
              候选表：非空 {} 条棱（{:.1}%），平均 {:.2} 个三角（全网格 {} 个）⇒ 剪枝 {:.0}×",
             m.num_triangles(), ed_full.len(), checked, ne, 100.0 * ne as f64 / ed_full.len() as f64,
             tot as f64 / ed_full.len() as f64, m.num_triangles(),
             m.num_triangles() as f64 / (tot as f64 / ed_full.len() as f64));
}
