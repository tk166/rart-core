//! CSG 去重（`tools/art/csg_dedupe.py` 的 Rust 版）。
//!
//! # 它在解决什么
//!
//! 模型里地板/墙面是**多层叠着建模**的（`[实测]` 最大平面组：1250.34 m² 之和、并集只有 514.52 m²，
//! 含 5 对完全重复面）。不去重会有两个后果：渲染闪烁；射线在重合面上**零距离**命中第二个面
//! ⇒ 一次弹跳吸收两次 ⇒ T60 偏短。
//!
//! # 算法（与 Python 版同源）
//!
//! 1. 共面分组（角度 ≤ `angle`、偏移 ≤ `offset`），**并查集按"对照组代表"判**——
//!    逐对比较会链式漂移，把相距几厘米的两层面（台阶踏板 vs 地面）连成一个"平面"；
//! 2. 每组建 2D 基，把三角投影成多边形；
//! 3. 组内按 `(材质优先级, −朝向)` 排序，维护 `covered` 并集，`diff = poly − covered`；
//! 4. `diff` 与自身面积几乎相同 ⇒ **原样保留**（保几何保真）；
//!    否则用 earcut 重三角化（支持带洞）；
//! 5. 迭代到残留重叠 ≤ `tol`，并**保留残留最小的一遍**（重三角化会产生新的发丝重叠）。
//!
//! # 与 Python 版的对拍判据
//!
//! `area_out` / `tris_out` / `residue` 三项必须一致（逐三角不保证，因为重三角化的顶点顺序会不同）。

use std::collections::{BTreeMap, HashMap, HashSet};

use geo::{Area, BooleanOps, BoundingRect, Contains, Coord, Intersects, LineString, Polygon, TriangulateEarcut};

use crate::geom::obj::{cross, norm, MeshData};

pub const DEFAULT_PRIORITY: [&str; 8] = [
    "seating", "parquet", "windows", "woodPanels", "whitePanels", "concrete", "brickwall",
    "linoleum",
];

#[derive(Debug, Clone)]
pub struct CsgOpts {
    pub angle_deg: f64,
    pub offset: f64,
    pub priority: Vec<String>,
    pub passes: usize,
    pub tol: f64,
    pub max_warp: f64,
    pub seed: [f64; 3],
}

impl Default for CsgOpts {
    fn default() -> Self {
        Self {
            angle_deg: 0.5,
            offset: 1e-3,
            priority: DEFAULT_PRIORITY.iter().map(|s| s.to_string()).collect(),
            passes: 3,
            tol: 0.01,
            max_warp: 0.05,
            seed: [12.637, 0.011, 1.057],
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct CsgReport {
    pub area_in: f64,
    pub area_out: f64,
    pub tris_in: usize,
    pub tris_out: usize,
    pub residue: f64,
    pub passes_used: usize,
}

fn mat_name(s: &str) -> &str { s.trim_start_matches("mat_scene11_") }

fn geometry(m: &MeshData) -> (Vec<[f64; 3]>, Vec<f64>, Vec<[f64; 3]>, Vec<f64>, Vec<bool>) {
    let n = m.num_triangles();
    let mut nrm = vec![[0.0; 3]; n];
    let mut area = vec![0.0; n];
    let mut cen = vec![[0.0; 3]; n];
    let mut off = vec![0.0; n];
    let mut ok = vec![false; n];
    for t in 0..n {
        let [a, b, c] = m.tri(t);
        let nr = cross(
            [b[0] - a[0], b[1] - a[1], b[2] - a[2]],
            [c[0] - a[0], c[1] - a[1], c[2] - a[2]],
        );
        let l = norm(nr);
        if l <= 1e-12 { continue }
        ok[t] = true;
        nrm[t] = [nr[0] / l, nr[1] / l, nr[2] / l];
        area[t] = 0.5 * l;
        cen[t] = [(a[0] + b[0] + c[0]) / 3.0, (a[1] + b[1] + c[1]) / 3.0, (a[2] + b[2] + c[2]) / 3.0];
        off[t] = nrm[t][0] * cen[t][0] + nrm[t][1] * cen[t][1] + nrm[t][2] * cen[t][2];
    }
    (nrm, area, cen, off, ok)
}

/// 平面组：并查集 + **对照组代表**的偏移判据（防链式漂移）。
fn plane_groups(
    m: &MeshData, nrm: &[[f64; 3]], off: &[f64], ok: &[bool],
    cell: f64, cos_tol: f64, offset_tol: f64,
) -> Vec<Vec<usize>> {
    let n = m.num_triangles();
    let mut parent: Vec<usize> = (0..n).collect();
    fn find(p: &mut Vec<usize>, x: usize) -> usize {
        let mut r = x;
        while p[r] != r { r = p[r] }
        let mut c = x;
        while p[c] != c { let nx = p[c]; p[c] = r; c = nx }
        r
    }

    // bbox 落格。
    // ⚠️ 必须是**插入序**（Python 的 dict 就是插入序）：并查集的"组代表"取决于
    // 合并次序，而偏移判据是**对照代表**做的 ⇒ 遍历次序一变，分组就变，
    // 结果不可复现（用 `HashMap` 迭代顺序是随机的，实测同一份输入一次 1 遍收敛、
    // 一次 2 遍，残留 4.5e-5 vs >0.01）。
    let mut index: HashMap<(i64, i64, i64), usize> = HashMap::new();
    let mut buckets: Vec<Vec<usize>> = Vec::new();
    for t in 0..n {
        if !ok[t] { continue }
        let [a, b, c] = m.tri(t);
        let lo = [a[0].min(b[0]).min(c[0]), a[1].min(b[1]).min(c[1]), a[2].min(b[2]).min(c[2])];
        let hi = [a[0].max(b[0]).max(c[0]), a[1].max(b[1]).max(c[1]), a[2].max(b[2]).max(c[2])];
        for gx in (lo[0] / cell).floor() as i64..=(hi[0] / cell).floor() as i64 {
            for gy in (lo[1] / cell).floor() as i64..=(hi[1] / cell).floor() as i64 {
                for gz in (lo[2] / cell).floor() as i64..=(hi[2] / cell).floor() as i64 {
                    let k = (gx, gy, gz);
                    let i = *index.entry(k).or_insert_with(|| { buckets.push(Vec::new()); buckets.len() - 1 });
                    buckets[i].push(t);
                }
            }
        }
    }
    let mut seen: HashSet<(usize, usize)> = HashSet::new();
    for ids in &buckets {
        if ids.len() < 2 { continue }
        for i in 0..ids.len() {
            for j in (i + 1)..ids.len() {
                let (a, b) = (ids[i], ids[j]);
                if !seen.insert((a.min(b), a.max(b))) { continue }
                let dot = (nrm[a][0] * nrm[b][0] + nrm[a][1] * nrm[b][1] + nrm[a][2] * nrm[b][2]).abs();
                if dot < cos_tol { continue }
                let (ra, rb) = (find(&mut parent, a), find(&mut parent, b));
                if (off[a] - off[ra]).abs() > offset_tol
                    || (off[b] - off[rb]).abs() > offset_tol
                    || (off[ra] - off[rb]).abs() > offset_tol { continue }
                parent[rb] = ra;
            }
        }
    }
    let mut groups: std::collections::BTreeMap<usize, Vec<usize>> = std::collections::BTreeMap::new();
    for t in 0..n {
        if !ok[t] { continue }
        let r = find(&mut parent, t);
        groups.entry(r).or_default().push(t);
    }
    groups.into_values().filter(|g| g.len() > 1).collect()
}

fn frame(n: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    let mut e1 = cross(n, [0.0, 0.0, 1.0]);
    if norm(e1) < 1e-6 { e1 = cross(n, [1.0, 0.0, 0.0]) }
    let l = norm(e1);
    e1 = [e1[0] / l, e1[1] / l, e1[2] / l];
    let e2 = cross(n, e1);
    (e1, e2)
}

/// 把一个三角投影到平面基上，返回 `Polygon`。
fn project(p: [[f64; 3]; 3], refp: [f64; 3], e1: [f64; 3], e2: [f64; 3]) -> Option<Polygon<f64>> {
    let mut cs = Vec::with_capacity(4);
    for v in p.iter() {
        let d = [v[0] - refp[0], v[1] - refp[1], v[2] - refp[2]];
        cs.push(Coord {
            x: d[0] * e1[0] + d[1] * e1[1] + d[2] * e1[2],
            y: d[0] * e2[0] + d[1] * e2[1] + d[2] * e2[2],
        });
    }
    cs.push(cs[0]);
    let poly = Polygon::new(LineString::from(cs), vec![]);
    if poly.unsigned_area() > 1e-12 { Some(poly) } else { None }
}

/// 一遍去重。返回 (新网格, 报告)。
fn dedupe_pass(m: &MeshData, o: &CsgOpts, rank: &HashMap<String, usize>) -> (MeshData, f64, f64) {
    let (nrm, area, cen, off, ok) = geometry(m);
    let cos_tol = o.angle_deg.to_radians().cos();
    let groups = plane_groups(m, &nrm, &off, &ok, 2.0, cos_tol, o.offset);

    // 平面度门禁：并查集是链式的，缓弯面会被连成一个「平面组」，2D 投影会算歪
    let mut usable: Vec<Vec<usize>> = Vec::new();
    let mut skipped_area = 0.0;
    for g in groups {
        let n = nrm[g[0]];
        let mean_off: f64 = g.iter().map(|&t| off[t]).sum::<f64>() / g.len() as f64;
        let mut warp: f64 = 0.0;
        for &t in &g {
            for v in m.tri(t).iter() {
                let d = (v[0] * n[0] + v[1] * n[1] + v[2] * n[2] - mean_off).abs();
                warp = warp.max(d);
            }
        }
        if warp > o.max_warp { skipped_area += g.iter().map(|&t| area[t]).sum::<f64>(); continue }
        usable.push(g);
    }

    let mut new = MeshData { verts: m.verts.clone(), ..Default::default() };
    let mut touched = vec![false; m.num_triangles()];
    for g in &usable { for &t in g { touched[t] = true } }

    let mut overlap_total = 0.0;
    for g in &usable {
        let n = nrm[g[0]];
        let (e1, e2) = frame(n);
        let refp = m.tri(g[0])[0];
        let polys: Vec<Option<Polygon<f64>>> =
            g.iter().map(|&t| project(m.tri(t), refp, e1, e2)).collect();

        // 排序：材质优先级，其次（同材质）**法向朝种子点的优先**
        let facing: Vec<f64> = g.iter().map(|&t| {
            let d = [o.seed[0] - cen[t][0], o.seed[1] - cen[t][1], o.seed[2] - cen[t][2]];
            d[0] * nrm[t][0] + d[1] * nrm[t][1] + d[2] * nrm[t][2]
        }).collect();
        let mut order: Vec<usize> = (0..g.len()).collect();
        order.sort_by(|&i, &j| {
            let ri = rank.get(mat_name(&m.mats[g[i]])).copied().unwrap_or(99);
            let rj = rank.get(mat_name(&m.mats[g[j]])).copied().unwrap_or(99);
            ri.cmp(&rj).then(facing[j].partial_cmp(&facing[i]).unwrap_or(std::cmp::Ordering::Equal))
        });

        let mut covered: Option<geo::MultiPolygon<f64>> = None;
        for k in order {
            let t = g[k];
            let Some(poly) = polys[k].clone() else { continue };
            let pa = poly.unsigned_area();
            let diff = match &covered {
                None => geo::MultiPolygon::new(vec![poly.clone()]),
                Some(c) => {
                    let inter_area = if poly.intersects(c) {
                        poly.intersection(c).0.iter().map(|p| p.unsigned_area()).sum::<f64>()
                    } else {
                        0.0
                    };
                    // 仅边界接触 ⇒ 不裁（否则会把"贴边但不重叠"的面整块丢掉）
                    if inter_area <= 1e-9 {
                        geo::MultiPolygon::new(vec![poly.clone()])
                    } else {
                        poly.difference(c)
                    }
                }
            };
            let da: f64 = diff.0.iter().map(|p| p.unsigned_area()).sum();
            overlap_total += pa - da;
            // 累积「已覆盖集合」：真正的并集（Python 版是 `unary_union([covered, poly])`）
            covered = Some(match covered {
                None => geo::MultiPolygon::new(vec![poly.clone()]),
                Some(c) => c.union(&geo::MultiPolygon::new(vec![poly.clone()])),
            });
            if da <= 1e-9 { continue }
            // 不需要裁（相对 1e-6 + 绝对 1e-4 双容差）⇒ 原样保留，保几何保真
            if da >= pa * (1.0 - 1e-6) - 1e-9 || pa - da < 1e-4 {
                new.faces.push(m.faces[t]);
                new.mats.push(m.mats[t].clone());
                new.patches.push(m.patches[t]);
                continue;
            }
            // 重三角化：2D → 3D
            // ⚠️ 必须用**组参考点 `refp`**，不能用 `m.tri(t)[0]`：2D 坐标是
            // `(pts − refp)` 投到 (e1,e2) 上的，用别处当原点会让每个新三角整体
            // 平移 `(base − refp)`——面积守恒但**几何被挪走**（Python 版实测踩过：
            // 刀口开洞、逃逸率 6% → 15%）。
            let base = refp;
            for part in &diff.0 {
                for tri in part.earcut_triangles() {
                    let cs = tri.to_array();
                    let idx: Vec<u32> = cs.iter().map(|c| {
                        new.verts.push([
                            base[0] + c.x * e1[0] + c.y * e2[0],
                            base[1] + c.x * e1[1] + c.y * e2[1],
                            base[2] + c.x * e1[2] + c.y * e2[2],
                        ]);
                        (new.verts.len() - 1) as u32
                    }).collect();
                    new.faces.push([idx[0], idx[1], idx[2]]);
                    new.mats.push(m.mats[t].clone());
                    new.patches.push(m.patches[t]);
                }
            }
        }
    }
    for t in 0..m.num_triangles() {
        if ok[t] && !touched[t] {
            new.faces.push(m.faces[t]);
            new.mats.push(m.mats[t].clone());
            new.patches.push(m.patches[t]);
        }
    }
    // 丢掉退化三角（面积 < 1e-9 m²）。布尔运算与 earcut 都会吐出零面积碎片，
    // 它们的法向是数值噪声，进 ART 的 patch 法向半球会污染采样（Python 版同样处理）。
    // ⚠️ 判据必须用**写出精度下**的面积：OBJ 是 6 位小数，一个过滤时还有 1.5e-9 m² 的
    // 细长三角，四舍五入后可能塌成零面积（法向变 NaN 噪声）。按 raw double 判会漏。
    let round6 = |x: f64| (x * 1e6).round() / 1e6;
    let n_new = new.num_triangles();
    let (mut f2, mut m2, mut p2) = (Vec::with_capacity(n_new), Vec::with_capacity(n_new), Vec::with_capacity(n_new));
    for t in 0..n_new {
        let [a, b, c] = new.tri(t);
        let (a, b, c) = (
            [round6(a[0]), round6(a[1]), round6(a[2])],
            [round6(b[0]), round6(b[1]), round6(b[2])],
            [round6(c[0]), round6(c[1]), round6(c[2])],
        );
        let ar = 0.5 * norm(cross(
            [b[0] - a[0], b[1] - a[1], b[2] - a[2]],
            [c[0] - a[0], c[1] - a[1], c[2] - a[2]],
        ));
        if ar >= 1e-9 {
            f2.push(new.faces[t]);
            m2.push(new.mats[t].clone());
            p2.push(new.patches[t]);
        }
    }
    new.faces = f2;
    new.mats = m2;
    new.patches = p2;
    (new, skipped_area, overlap_total)
}

/// 残留共面重叠面积（同平面组内不同材质两两相交面积之和）。
fn residue(m: &MeshData, o: &CsgOpts) -> f64 {
    let (nrm, _, _, off, ok) = geometry(m);
    let cos_tol = o.angle_deg.to_radians().cos();
    let groups = plane_groups(m, &nrm, &off, &ok, 2.0, cos_tol, o.offset);
    let mut tot = 0.0;
    for g in groups {
        let mats: HashSet<&str> = g.iter().map(|&t| mat_name(&m.mats[t])).collect();
        if mats.len() < 2 { continue }
        let n = nrm[g[0]];
        let (e1, e2) = frame(n);
        let refp = m.tri(g[0])[0];
        // 每项带 bbox：bbox 不相交 ⇒ 必无交，跳过可以省掉绝大部分两两求交。
        let ps: Vec<(Polygon<f64>, [f64; 4])> = g.iter()
            .filter_map(|&t| project(m.tri(t), refp, e1, e2))
            .map(|p| {
                let k = match p.bounding_rect() {
                    Some(bb) => [bb.min().x, bb.min().y, bb.max().x, bb.max().y],
                    None => [0.0; 4],
                };
                (p, k)
            })
            .collect();
        for i in 0..ps.len() {
            for j in (i + 1)..ps.len() {
                let (a, b) = (&ps[i].1, &ps[j].1);
                if a[2] < b[0] || b[2] < a[0] || a[3] < b[1] || b[3] < a[1] { continue }
                if ps[i].0.intersects(&ps[j].0) {
                    let inter = ps[i].0.intersection(&ps[j].0);
                    tot += inter.0.iter().map(|p| p.unsigned_area()).sum::<f64>();
                }
            }
        }
    }
    tot
}

/// 入口：迭代到残留最小（重三角化会制造新的发丝重叠，所以保留最好的一遍）。
pub fn csg_dedupe(m: &MeshData, o: &CsgOpts) -> (MeshData, CsgReport) {
    let mut rank: HashMap<String, usize> = HashMap::new();
    for (i, name) in o.priority.iter().enumerate() {
        rank.insert(name.clone(), i);
    }
    let area_in: f64 = (0..m.num_triangles()).map(|t| m.area(t)).sum();
    let mut cur = m.clone();
    let mut best: Option<(f64, MeshData, usize)> = None;
    for pass in 1..=o.passes {
        let (next, _skip, _ov) = dedupe_pass(&cur, o, &rank);
        let res = residue(&next, o);
        let better = best.as_ref().map_or(true, |b| res < b.0);
        if better { best = Some((res, next.clone(), pass)) }
        cur = next;
        if res <= o.tol { break }
    }
    let (res, out, pass) = best.unwrap();
    let rep = CsgReport {
        area_in,
        area_out: (0..out.num_triangles()).map(|t| out.area(t)).sum(),
        tris_in: m.num_triangles(),
        tris_out: out.num_triangles(),
        residue: res,
        passes_used: pass,
    };
    (out, rep)
}

/// 便于 CLI 打印：逐材质面积。
pub fn areas_by_material(m: &MeshData) -> BTreeMap<String, f64> {
    let mut out: BTreeMap<String, f64> = BTreeMap::new();
    for t in 0..m.num_triangles() {
        *out.entry(mat_name(&m.mats[t]).to_string()).or_insert(0.0) += m.area(t);
    }
    out
}

// `Contains` 仅用于潜在的包含判据（保留导入以便后续一阶反射复用）
#[allow(dead_code)]
fn _uses_contains(p: &Polygon<f64>, x: f64, y: f64) -> bool { p.contains(&geo::Point::new(x, y)) }
