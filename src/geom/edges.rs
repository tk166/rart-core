//! **衍射几何层**（`PLAN18 §17` N10b）：边提取 → 楔形分类 → 遮挡判定 → 衍射点搜索。
//!
//! # 三条与 UTD 系数（`sacore::diffraction`）的接口约定
//!
//! 1. **只在影区算**：直达路径没被挡 ⇒ 不生成任何衍射路径（RAC `Models.cpp:142` 的门）。
//! 2. **楔形参数 `n`**：`n = 2 − β/π`，`β` 是**材料侧**二面角。
//!    - 凸边（盒子棱，材料 90°）⇒ `β = π − ∠(n₁,n₂)` ⇒ **`n = 1.5`**；
//!    - 凹边（房间内角，材料 270°）⇒ `β = π + ∠(n₁,n₂)` ⇒ **`n = 0.5`**；
//!    - **薄屏/边界边**（只有 1 个相邻面）⇒ **`n = 2`**（自由空间 2π）。
//! 3. **衍射点 `Q`** 取"使 `|P_s−Q| + |Q−P_r|` 最小"的那个点（Fermat 原理；沿直边是凸函数 ⇒ 三分搜索）。
//!
//! # 没做的（`§17.4` 的剪枝决定）
//!
//! 多次衍射（边→边）、曲面衍射、反射路径中间的衍射 —— 都不做。

use crate::geom::obj::MeshData;

pub type V3 = [f64; 3];

#[inline]
fn sub(a: V3, b: V3) -> V3 { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] }
#[inline]
fn add(a: V3, b: V3) -> V3 { [a[0] + b[0], a[1] + b[1], a[2] + b[2]] }
#[inline]
fn mul(a: V3, s: f64) -> V3 { [a[0] * s, a[1] * s, a[2] * s] }
#[inline]
fn dot(a: V3, b: V3) -> f64 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }
#[inline]
fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn norm(a: V3) -> f64 { dot(a, a).sqrt() }
fn unit(a: V3) -> V3 {
    let n = norm(a);
    if n < 1e-15 { [0.0, 0.0, 1.0] } else { mul(a, 1.0 / n) }
}

/// 一条**可衍射**的边。
#[derive(Debug, Clone)]
pub struct Edge {
    pub a: V3,
    pub b: V3,
    /// 单位方向（`a → b`）
    pub dir: V3,
    pub length: f64,
    /// 相邻面法向（边界边时 `n2 = n1`）
    pub n1: V3,
    pub n2: V3,
    /// UTD 的楔形参数 `n`（材料侧二面角 `β = n·π` 的补）
    pub wedge_n: f64,
    /// 二面角（弧度，**材料侧**）；边界边记为 0
    pub dihedral: f64,
    /// 凸边 = true；凹边 / 薄屏 = false
    pub convex: bool,
    /// 只有 1 个相邻面 ⇒ 薄屏（`n = 2`）
    pub boundary: bool,
    /// 相邻三角形索引（边界边时 `t2 = usize::MAX`）
    pub t1: usize,
    pub t2: usize,
    /// **junction 候选三角形**（`is_junction_at` 的 broad phase，`EVAL13 §11`）。
    ///
    /// `None` = 未构建 ⇒ 窄相位退回**全网格扫描**（结果完全相同，只是慢）。
    /// `Some(v)` = 只扫 `v`（**必为暴力结果的父集**，见 `Bvh::segment_candidates` 的保守性证明）。
    pub junction_cand: Option<Vec<u32>>,
}

/// 提取"能衍射"的边：**边界边**（薄屏边缘）与**有折角的流形边**。
///
/// `min_dihedral_deg` 以下的共面边被丢掉（共面不是楔，`n` 无定义且没意义）。
pub fn extract_edges(mesh: &MeshData, min_dihedral_deg: f64) -> Vec<Edge> {
    use std::collections::HashMap;
    // 顶点对 → 相邻三角形
    let mut map: HashMap<(u32, u32), Vec<usize>> = HashMap::new();
    for (t, f) in mesh.faces.iter().enumerate() {
        for i in 0..3 {
            let (p, q) = (f[i], f[(i + 1) % 3]);
            let key = if p < q { (p, q) } else { (q, p) };
            map.entry(key).or_default().push(t);
        }
    }
    let tri = |t: usize| mesh.tri(t);
    // ⚠️ `[踩过]` 闭合体的相邻面法向必须**统一朝外**，否则"凸/凹"判反；但不能按组件质心逐面翻法向，
    // 否则非凸闭合体（如 U 形/L 形凹槽内壁）与开放折面会被误翻。
    // 正确做法：仅对**闭合可定向 2-流形**连通体按共享边邻接一致化绕向，再以有向体积整体定外法向；
    // 开放网格（薄屏、开放折面等）保留三角原始法向。
    let comp = triangle_components(mesh);
    let ntri = mesh.num_triangles();
    let mut comp_tris: HashMap<u32, Vec<usize>> = HashMap::new();
    for (t, &cid) in comp.iter().enumerate() {
        comp_tris.entry(cid).or_default().push(t);
    }
    let edge_orient_in_tri = |t: usize, p: u32, q: u32| -> i8 {
        let f = mesh.faces[t];
        for k in 0..3 {
            let (u, v) = (f[k], f[(k + 1) % 3]);
            if u == p && v == q { return 1 }
            if u == q && v == p { return -1 }
        }
        0
    };
    let mut tri_flip = vec![false; ntri];
    for tris in comp_tris.values() {
        let mut local_edges: HashMap<(u32, u32), Vec<usize>> = HashMap::new();
        for &t in tris {
            let f = mesh.faces[t];
            for k in 0..3 {
                let (a, b) = (f[k], f[(k + 1) % 3]);
                let key = if a < b { (a, b) } else { (b, a) };
                local_edges.entry(key).or_default().push(t);
            }
        }
        let is_closed_manifold = !local_edges.is_empty()
            && local_edges.values().all(|adj| adj.len() == 2);
        if !is_closed_manifold {
            continue;
        }
        let mut adj: HashMap<usize, Vec<(usize, bool)>> = HashMap::new();
        for (&(p, q), ts) in &local_edges {
            let (ta, tb) = (ts[0], ts[1]);
            let same_orig_dir = edge_orient_in_tri(ta, p, q) == edge_orient_in_tri(tb, p, q);
            adj.entry(ta).or_default().push((tb, same_orig_dir));
            adj.entry(tb).or_default().push((ta, same_orig_dir));
        }
        let mut visited: HashMap<usize, bool> = HashMap::new();
        let mut queue = std::collections::VecDeque::new();
        let mut orientable = true;
        let start = tris[0];
        visited.insert(start, false);
        queue.push_back(start);
        while let Some(u) = queue.pop_front() {
            let fu = visited[&u];
            if let Some(nbs) = adj.get(&u) {
                for &(v, same_orig_dir) in nbs {
                    let fv = fu ^ same_orig_dir;
                    match visited.get(&v) {
                        Some(&prev) if prev != fv => { orientable = false; break; }
                        Some(_) => {}
                        None => {
                            visited.insert(v, fv);
                            queue.push_back(v);
                        }
                    }
                }
            }
            if !orientable { break; }
        }
        if !orientable || visited.len() != tris.len() {
            continue;
        }
        let anchor = tri(start)[0];
        let mut vol6 = 0.0f64;
        for &t in tris {
            let [a, b, c] = tri(t);
            let (a, b, c) = if visited[&t] { (a, c, b) } else { (a, b, c) };
            vol6 += dot(sub(a, anchor), cross(sub(b, anchor), sub(c, anchor)));
        }
        if vol6.abs() < 1e-12 {
            continue;
        }
        let invert_all = vol6 < 0.0;
        for &t in tris {
            tri_flip[t] = visited[&t] ^ invert_all;
        }
    }
    let normal = |t: usize| -> V3 {
        let [a, b, c] = tri(t);
        let n = unit(cross(sub(b, a), sub(c, a)));
        if tri_flip[t] { mul(n, -1.0) } else { n }
    };
    let centroid = |t: usize| -> V3 {
        let [a, b, c] = tri(t);
        mul(add(add(a, b), c), 1.0 / 3.0)
    };
    let cos_min = min_dihedral_deg.to_radians().cos();
    let mut out = Vec::new();
    let mut keys: Vec<_> = map.iter().collect();
    keys.sort_by_key(|(k, _)| **k); // 结果确定
    for (&(p, q), ts) in keys {
        let (va, vb) = (mesh.verts[p as usize], mesh.verts[q as usize]);
        let dir = unit(sub(vb, va));
        let len = norm(sub(vb, va));
        if len < 1e-12 || ts.len() > 2 { continue }
        if ts.len() == 1 {
            // 边界边 = 薄屏边缘
            let n1 = normal(ts[0]);
            out.push(Edge {
                a: va, b: vb, dir, length: len, n1, n2: n1,
                wedge_n: 2.0, dihedral: 0.0, convex: false, boundary: true,
                t1: ts[0], t2: usize::MAX, junction_cand: None,
            });
            continue;
        }
        let (t1, t2) = (ts[0], ts[1]);
        let (n1, n2) = (normal(t1), normal(t2));
        let c = dot(n1, n2).clamp(-1.0, 1.0);
        if c > cos_min { continue } // 共面 ⇒ 不是楔
        let angle = c.acos();
        // 凸/凹：相邻面重心是否在面 1 的平面**背后**
        let convex = dot(n1, sub(centroid(t2), va)) < 0.0;
        // 材料侧二面角：凸边 = π − angle；凹边 = π + angle
        let beta = if convex { std::f64::consts::PI - angle } else { std::f64::consts::PI + angle };
        let wedge_n = 2.0 - beta / std::f64::consts::PI;
        out.push(Edge {
            a: va, b: vb, dir, length: len, n1, n2,
            wedge_n: wedge_n.clamp(0.05, 2.0), dihedral: beta, convex, boundary: false,
            t1, t2, junction_cand: None,
        });
    }
    out
}

/// 同 [`extract_edges`]，但顺带用 BVH 预计算每条棱的 **junction 候选三角形**
/// （`EVAL13 §11`：把 `O(T)` 的窄相位扫描提到循环外）。
///
/// # `pad` 不能等于 `tol`（`[实测 2026-12-14]` 踩过）
///
/// 窄相位除了"法向距离 ≤ `tol`"，还有一条**面积松弛** `slack = tol·(|e1|+|e2|)/2`
/// （见 `face_contains`），允许点落在三角形**外侧**。所以能通过窄相位的点，
/// 到三角形的真实距离最大到 `√(tol² + slack²)`，而 `slack` 随**三角形边长**增长。
/// `[实测]` RS6 里 `tol=1e-3`、边长 2.07 m ⇒ 真实距离 **1.19e-3 > pad**，
/// 用 `pad = tol` 会**漏掉合法三角形**（判据 `tests/step0_speed_equivalence.rs` 当场抓到：
/// 暴力命中三角 1696、候选版没命中）。
///
/// ⇒ 这里按全网格最长三角边自动取 `pad = tol·(1 + max(|e1|+|e2|))`，与 `slack` 的
/// 定义同步；改 `slack` 必须同时改这里（测试会兜住）。
pub fn extract_edges_indexed(
    mesh: &MeshData, min_dihedral_deg: f64, bvh: &crate::geom::bvh::Bvh, tol: f64,
) -> Vec<Edge> {
    // 全网格最长的 (|e1|+|e2|)：`face_contains` 的 slack 上限正是它的一半乘 tol
    let mut longest = 0.0f64;
    for t in 0..mesh.num_triangles() {
        let [a, b, c] = mesh.tri(t);
        let s = norm(sub(b, a)) + norm(sub(c, a));
        if s > longest { longest = s }
    }
    let pad = tol * (1.0 + longest);
    let mut ed = extract_edges(mesh, min_dihedral_deg);
    for e in ed.iter_mut() {
        e.junction_cand = Some(bvh.segment_candidates(mesh, e.a, e.b, pad));
    }
    ed
}

/// Möller–Trumbore（与 `early.rs` 同一实现，`tmin` 用来避免自交）。
fn ray_tri(o: V3, d: V3, tri: [V3; 3], tmin: f64) -> Option<f64> {
    let e1 = sub(tri[1], tri[0]);
    let e2 = sub(tri[2], tri[0]);
    let pv = cross(d, e2);
    let det = dot(e1, pv);
    if det.abs() < 1e-12 { return None }
    let inv = 1.0 / det;
    let tv = sub(o, tri[0]);
    let u = dot(tv, pv) * inv;
    if !(-1e-9..=1.0 + 1e-9).contains(&u) { return None }
    let qv = cross(tv, e1);
    let v = dot(d, qv) * inv;
    if v < -1e-9 || u + v > 1.0 + 1e-9 { return None }
    let t = dot(e2, qv) * inv;
    if t > tmin { Some(t) } else { None }
}

/// 线段 `p → q` 是否被网格挡住（不跳过相邻三角形；调用方用 `skip` 排除）。
pub fn blocked(mesh: &MeshData, p: V3, q: V3, skip: Option<(usize, usize)>) -> bool {
    let d = sub(q, p);
    let len = norm(d);
    if len < 1e-12 { return false }
    let dn = mul(d, 1.0 / len);
    for t in 0..mesh.num_triangles() {
        if let Some((a, b)) = skip {
            if t == a || t == b { continue }
        }
        if let Some(hit) = ray_tri(p, dn, mesh.tri(t), 1e-6) {
            if hit < len - 1e-6 { return true }
        }
    }
    false
}

/// 一条衍射路径。
#[derive(Debug, Clone)]
pub struct DiffPath {
    pub edge: usize,
    /// 衍射点（边上）
    pub point: V3,
    /// 源→边距离 `s`
    pub s: f64,
    /// 边→接收距离 `r`
    pub r: f64,
    /// 总路程 `s + r`
    pub length: f64,
    /// 相对直达的额外路程 `(s+r) − |P_s−P_r|`
    pub excess: f64,
    /// 楔形参数（来自边）
    pub wedge_n: f64,
    /// 源/接收在垂直边平面内的方位角（弧度，`0..2π`，从 `t1` 起算）
    pub phi_s: f64,
    pub phi_r: f64,
    /// `sin²β₀`：入射（或绕射）方向与棱的夹角余量，`β₀ = π/2` ⇒ 1。
    ///
    /// `[口径统一]` UTD 的 `L = s·r/(s+r)·sin²β₀`；斜入射（棱不垂直于射线）
    /// 时若漏掉这一项，`L` 会偏大、`1/√L` 偏小 ⇒ 衍射被**低估**。
    /// 这里取源侧与接收侧的较大者（保守：`L` 取大 ⇒ 不虚增能量）。
    pub sin2_beta0: f64,
}

/// 在边上找 Fermat 点（`|P_s−Q| + |Q−P_r|` 最小）。沿直边该函数是凸的 ⇒ 三分搜索。
/// 三角形的**连通体**（按共享边做并查集）。
///
/// `[为什么不用 `MeshData::patches`]` patch 是按 `usemtl`/组来的，一个 patch 常常覆盖
/// **整间房的所有墙**。若拿 patch 当"物件自身"去做可见性排除，房间里的墙就不再遮挡自己的棱，
/// 会在真实场景里造出大量假路径。这里按**几何连通**划分：箱子、隔板、墙各自成一体，
/// 与场景无关、与材质无关。
pub fn triangle_components(mesh: &MeshData) -> Vec<u32> {
    use std::collections::HashMap;
    let n = mesh.num_triangles();
    let mut parent: Vec<usize> = (0..n).collect();
    fn find(p: &mut Vec<usize>, x: usize) -> usize {
        let mut r = x;
        while p[r] != r { r = p[r] }
        let mut c = x;
        while p[c] != c { let nx = p[c]; p[c] = r; c = nx }
        r
    }
    let mut by_edge: HashMap<(u32, u32), usize> = HashMap::new();
    for t in 0..n {
        let f = mesh.faces[t];
        for k in 0..3 {
            let (a, b) = (f[k], f[(k + 1) % 3]);
            let key = (a.min(b), a.max(b));
            match by_edge.get(&key) {
                Some(&t0) => {
                    let (ra, rb) = (find(&mut parent, t0), find(&mut parent, t));
                    if ra != rb { parent[rb] = ra }
                }
                None => { by_edge.insert(key, t); }
            }
        }
    }
    (0..n).map(|t| find(&mut parent, t) as u32).collect()
}

/// 连通体 `cid` 的全部三角形（用于可见性排除）。
pub fn component_tris(comp: &[u32], cid: u32) -> Vec<u32> {
    comp.iter().enumerate().filter(|(_, &c)| c == cid).map(|(i, _)| i as u32).collect()
}

/// **点 `p` 是否落在“别的面”上**（判 `junction edge` 用）。
///
/// 返回 `Some(三角形号)`：`p` 在某个三角形内部/边界上（法向距离 ≤ `tol`），
/// 且该三角形**不属于** `skip`（棱自己的两个面）。
fn point_on_other_face(
    mesh: &MeshData, p: V3, tol: f64, skip: (usize, usize), own_planes: &[(V3, f64)], own_verts: &[u32],
) -> Option<usize> {
    let n = mesh.num_triangles();
    for t in 0..n {
        if t == skip.0 || t == skip.1 { continue }
        if face_contains(mesh, t, p, tol, own_planes, own_verts) { return Some(t) }
    }
    None
}

/// 同 [`point_on_other_face`]，但只遍历 `cand`（broad phase 给出的**父集**）。
///
/// 判定体与暴力版**逐字相同**——改的只是"扫哪些三角形"，所以结果不可能变。
fn point_on_other_face_cand(
    mesh: &MeshData, p: V3, tol: f64, skip: (usize, usize), own_planes: &[(V3, f64)],
    own_verts: &[u32], cand: &[u32],
) -> Option<usize> {
    for &t32 in cand {
        let t = t32 as usize;
        if t == skip.0 || t == skip.1 { continue }
        if face_contains(mesh, t, p, tol, own_planes, own_verts) { return Some(t) }
    }
    None
}

fn shares_vertex(mesh: &MeshData, t: usize, own_verts: &[u32]) -> bool {
    let f = mesh.faces[t];
    f.iter().any(|v| own_verts.contains(v))
}

fn own_vertices(mesh: &MeshData, e: &Edge) -> Vec<u32> {
    let mut verts = Vec::with_capacity(6);
    let ntri = mesh.num_triangles();
    for &t in [e.t1, e.t2].iter() {
        if t >= ntri || (e.boundary && t != e.t1) { continue }
        for &v in &mesh.faces[t] {
            if !verts.contains(&v) { verts.push(v); }
        }
    }
    verts
}

/// 单个三角形的"点在其上"判定（`point_on_other_face` 的循环体，原样抽出）。
fn face_contains(
    mesh: &MeshData, t: usize, p: V3, tol: f64, own_planes: &[(V3, f64)], own_verts: &[u32],
) -> bool {
    if t >= mesh.num_triangles() { return false }
    let [a, b, c] = mesh.tri(t);
    let e1 = sub(b, a);
    let e2 = sub(c, a);
    let nn = cross(e1, e2);
    let nl = norm(nn);
    if nl <= 1e-12 { return false }
    let nn = mul(nn, 1.0 / nl);
    let off = dot(nn, a);
    // 仅跳过与棱相邻面共面且**共享顶点**的同面三角（如同一四边形的另一半）；
    // 独立物体上的共面表面（如箱底压在地板上，无论地板/箱底绕序如何）不共享顶点，必须判为 junction。
    if shares_vertex(mesh, t, own_verts)
        && own_planes.iter().any(|(pn, po)| {
            let dp = dot(nn, *pn);
            (dp > 1.0 - 1e-6 && (off - *po).abs() < tol * 10.0)
                || (dp < -1.0 + 1e-6 && (off + *po).abs() < tol * 10.0)
        })
    {
        return false
    }
    let d = dot(sub(p, a), nn);
    if d.abs() > tol { return false }
    let pp = sub(p, mul(nn, d));
    let a1 = norm(cross(sub(b, pp), sub(c, pp))) * 0.5;
    let a2 = norm(cross(sub(c, pp), sub(a, pp))) * 0.5;
    let a3 = norm(cross(sub(a, pp), sub(b, pp))) * 0.5;
    let area = nl * 0.5;
    let slack = tol * (norm(e1) + norm(e2)) * 0.5;
    a1 + a2 + a3 <= area + slack
}

/// 棱的两侧相邻面所在平面（用于排除"同一张面上的另一半三角"，见 `point_on_other_face` 里的注释）。
fn own_planes(mesh: &MeshData, e: &Edge) -> Vec<(V3, f64)> {
    let mut own: Vec<(V3, f64)> = Vec::new();
    let ntri = mesh.num_triangles();
    for &t in [e.t1, e.t2].iter() {
        if t >= ntri || (e.boundary && t != e.t1) { continue }
        let [a, b, c] = mesh.tri(t);
        let nn = cross(sub(b, a), sub(c, a));
        let nl = norm(nn);
        if nl <= 1e-12 { continue }
        let nn = mul(nn, 1.0 / nl);
        own.push((nn, dot(nn, a)));
    }
    own
}

fn is_junction_at(mesh: &MeshData, e: &Edge, q: V3, tol: f64) -> bool {
    let skip = if e.boundary { (e.t1, e.t1) } else { (e.t1, e.t2) };
    let own = own_planes(mesh, e);
    let verts = own_vertices(mesh, e);
    match &e.junction_cand {
        // 已预计算：只扫邻近三角形（父集，见 `Bvh::segment_candidates`）
        Some(cand) => point_on_other_face_cand(mesh, q, tol, skip, &own, &verts, cand).is_some(),
        None => point_on_other_face(mesh, q, tol, skip, &own, &verts).is_some(),
    }
}

/// 棱上的**费马点**（`|S−Q| + |R−Q|` 的唯一极小点），**闭式解**。
///
/// # 为什么原来是错的（不是"不够快"）
///
/// 旧实现是 3×80 三分搜索。`L(t)` 是**严格凸**的（`Sionna RT` 技术报告附录 C 引文 [22]），
/// 三分搜索只是在逼近它，且**在长棱 + 平坦目标上会漂移**：实测 100 m 棱上位置差 **2.66 m**
/// （目标值只差 6e-5 m），而**位置决定衍射角** ⇒ 旧实现对长棱不精确。
///
/// # 闭式解（椭圆切触 / 展开法，与 Sionna 的旋转法等价）
///
/// 把 `S`、`R` 分解成"沿棱"与"垂直棱"两部分：
/// `p = (S−a)·d`、`a⊥ = |S−a−p·d|`；`q`、`b⊥` 同理。
/// 折线长度 = `√(a⊥²+(x−p)²) + √(b⊥²+(x−q)²)`，其极小点满足**斯涅尔式等角条件**，
/// 解即 `x = (b⊥·p + a⊥·q) / (a⊥ + b⊥)`（把 `R` 展平到棱的另一侧，取直线与棱的交点）。
/// 严格凸 ⇒ 只需把 `x` clamp 到 `[0, L]`（端点比内部极小点更优时就是端点）。
///
/// 退化：`a⊥ + b⊥ < 1e-12`（源、收都落在棱的直线上）⇒ 取线段中点（此时整段等长，任取）。
fn fermat_point(e: &Edge, ps: V3, pr: V3) -> V3 {
    let d = e.dir;
    let us = sub(ps, e.a);
    let ur = sub(pr, e.a);
    let p = dot(us, d);
    let q = dot(ur, d);
    let a_perp = norm(sub(us, mul(d, p)));
    let b_perp = norm(sub(ur, mul(d, q)));
    let den = a_perp + b_perp;
    if den < 1e-12 { return add(e.a, mul(d, 0.5 * e.length)) }
    let x = ((b_perp * p + a_perp * q) / den).clamp(0.0, e.length);
    add(e.a, mul(d, x))
}

/// 搜索源→接收的一阶衍射路径（**只在影区**：直达未被挡则返回空）。
///
/// ⚠️ 这个入口每次都会**重建 BVH**——只适合一次性调用/测试。循环里请用
/// [`diffraction_paths_with`]（建一次 `Occluder`、查多次）。
pub fn diffraction_paths(
    mesh: &MeshData, edges: &[Edge], ps: V3, pr: V3, min_excess: f64,
) -> Vec<DiffPath> {
    let occ = crate::geom::bvh::Occluder::new(mesh);
    diffraction_paths_with(&occ, edges, ps, pr, min_excess)
}

/// 用**已有** BVH 的版本（`PLAN18 §20` P0-3）。
///
/// `[为什么这条要紧]` 每条边要做 3 次可见性检查（直达 + 两段），
/// 线性扫描下总代价 O(边数 × 三角形数)；BVH 把它压到 O(边数 × log N)。
pub fn diffraction_paths_with(
    occ: &crate::geom::bvh::Occluder<'_>, edges: &[Edge], ps: V3, pr: V3, min_excess: f64,
) -> Vec<DiffPath> {
    diffraction_paths_excluding(occ, edges, ps, pr, min_excess, &[])
}

/// 与 [`diffraction_paths_with`] 相同，但遮挡测试**排除** `exclude` 里的三角形。
///
/// `[用途]` "反射后再衍射"：`ps`/`pr` 可能是**镜像点**，位于反射面另一侧，
/// 直线必然穿过该面 ⇒ 必须把反射面排除，否则整条复合路径被误判为被遮挡。
pub fn diffraction_paths_excluding(
    occ: &crate::geom::bvh::Occluder<'_>, edges: &[Edge], ps: V3, pr: V3,
    min_excess: f64, exclude: &[u32],
) -> Vec<DiffPath> {
    diffraction_paths_full(occ, edges, ps, pr, min_excess, exclude, true)
}

/// 完整版：`require_shadow = false` 时**跳过"受照区不算衍射"这道门**。
///
/// ⭐ `[必须]` 用于**镜像点**。镜像点位于反射面另一侧、根本不在实体所在的空间里，
/// 用"两点连线是否被挡"判断它有没有受照没有意义。
/// `[实测]` RS5 的 1×1 镜像对（源与收各镜像一次地面，都在 z<0）连线既不过薄屏
/// 也不过地面（地面已 `exclude`）⇒ 被误判为受照区 ⇒ 整条 26.94 ms 的峰丢失。
/// `[口径]` 对镜像点，真正该判的是**真实路径**（源→反射点→边缘→反射点→收）；
/// 这一版只做"跳过门控 + 逐段遮挡"，反射点是否合法留给上层（`images_of` 的同面约束）。
pub fn diffraction_paths_full(
    occ: &crate::geom::bvh::Occluder<'_>, edges: &[Edge], ps: V3, pr: V3,
    min_excess: f64, exclude: &[u32], require_shadow: bool,
) -> Vec<DiffPath> {
    diffraction_paths_checked(occ, edges, ps, pr, min_excess, exclude, require_shadow, &|_| true)
}

/// 再带一层**逐条校验回调**（`check(q)` 返回 false 的路径被丢弃）。
///
/// `[用途]` "镜像法 + 衍射"：镜像链的每个反射点必须落在**有限面内**，
/// 而反射点只有拿到真实衍射点 `q` 之后才能算 ⇒ 校验必须发生在 core 内部。
/// 回调由上层提供（它知道镜像链与平面组），core 只负责把 `q` 递出来。
#[allow(clippy::too_many_arguments)]
pub fn diffraction_paths_checked(
    occ: &crate::geom::bvh::Occluder<'_>, edges: &[Edge], ps: V3, pr: V3,
    min_excess: f64, exclude: &[u32], require_shadow: bool,
    check: &dyn Fn(V3) -> bool,
) -> Vec<DiffPath> {
    diffraction_paths_self(occ, edges, ps, pr, min_excess, exclude, &[], require_shadow, check)
}

/// **按 patch 自动推导体自身面**的版本：每条棱的"自身面"＝与它同 patch 的所有三角形。
///
/// 用于厚体（一个物件由很多三角形组成）：调用方不必手工维护面表。
/// `[实测 RS6]` 配合 `min_excess ≥ 0.01 m` 即可拿回顶边路径（6.155 m vs 实测 17.96 ms）。
/// ⚠️ 必须同时给一个**非零** `min_excess`：否则会出现"穿墙"的假路径（excess≈0）。
#[allow(clippy::too_many_arguments)]
pub fn diffraction_paths_patch_self(
    occ: &crate::geom::bvh::Occluder<'_>, edges: &[Edge], ps: V3, pr: V3,
    min_excess: f64, exclude: &[u32], require_shadow: bool,
    check: &dyn Fn(V3) -> bool,
) -> Vec<DiffPath> {
    // 一次性计算连通体并用 O(1) 谓词按 patch + 连通体自排除，保留真实原始 `edge: i` 索引
    let mesh = occ.mesh;
    let comp = triangle_components(mesh);
    let direct = norm(sub(pr, ps));
    if require_shadow && !occ.blocked_excluding(ps, pr, None, exclude) {
        return Vec::new();
    }
    let mut ex_mask = vec![false; mesh.faces.len()];
    for &t in exclude {
        if let Some(slot) = ex_mask.get_mut(t as usize) { *slot = true; }
    }
    let mut out = Vec::new();
    for (i, e) in edges.iter().enumerate() {
        let q = fermat_point(e, ps, pr);
        let s = norm(sub(ps, q));
        let r = norm(sub(q, pr));
        if s < 1e-9 || r < 1e-9 { continue }
        let excess = s + r - direct;
        if excess < min_excess { continue }
        let skip = if e.boundary { Some((e.t1, e.t1)) } else { Some((e.t1, e.t2)) };
        if is_junction_at(mesh, e, q, 1e-3) { continue }
        if !check(q) { continue }
        let edge_pid = mesh.patches.get(e.t1).copied().unwrap_or(u32::MAX);
        let edge_cid = comp.get(e.t1).copied();
        let is_ex = |t: usize| -> bool {
            ex_mask.get(t).copied().unwrap_or(false)
                || mesh.patches.get(t).copied() == Some(edge_pid)
                || (edge_cid.is_some() && comp.get(t).copied() == edge_cid)
        };
        if occ.blocked_pred(ps, q, skip, is_ex) || occ.blocked_pred(q, pr, skip, is_ex) { continue }
        let (t1, t2) = edge_frame(mesh, e);
        let phi_s = clamp_grazing_phi(e, edge_angle(sub(ps, q), e.dir, t1, t2));
        let phi_r = clamp_grazing_phi(e, edge_angle(sub(pr, q), e.dir, t1, t2));
        let sin2_of = |from: V3| -> f64 {
            let d = sub(from, q);
            let ln = norm(d).max(1e-12);
            let c = dot(d, e.dir) / ln;
            (1.0 - c * c).clamp(0.0, 1.0)
        };
        let sin2_beta0 = sin2_of(ps).max(sin2_of(pr));
        out.push(DiffPath {
            edge: i, point: q, s, r, length: s + r, excess,
            wedge_n: e.wedge_n, phi_s, phi_r,
            sin2_beta0,
        });
    }
    out.sort_by(|a, b| a.excess.total_cmp(&b.excess));
    out
}

/// 与 [`diffraction_paths_checked`] 相同，但**逐棱可见性**额外排除 `self_faces`
/// （"这个物件自己的面不该挡住它自己的棱"）。
///
/// # 为什么必须有两个不同的排除集（`[实测 RS6]`）
///
/// 厚体（BRAS RS6：0.72 m 深、0.72 m 高的 MDF 矮墙，18 块拼成）的两条顶棱都会**自遮挡**：
///
/// | 棱 | 被谁挡 | 现象 |
/// |---|---|---|
/// | 近顶棱（朝源）| `棱→接收` 段穿过墙体 | 被丢 |
/// | 远顶棱（朝接收）| `源→棱` 段穿过墙体 | 被丢 |
///
/// ⇒ 只剩绕侧边的路径。实测首达 **17.96 ms**（= 绕远顶角 6.163 m / 343 = 17.97 ms），
/// 而一阶实现给出 **21.5 ms**（绕侧边 7.37 m）——**首达错 3.5 ms**，对衍射场景是硬失败。
///
/// ⚠️ **不能用同一个 `exclude` 兼任两件事**：把体自身排除后再算"直达是否被挡"，
/// 直达会显得畅通 ⇒ 被判成"受照区" ⇒ 整条衍射被跳过（实测就是这么翻的车）。
/// 所以：**阴影门用全网格**（`exclude`），**逐棱可见性用 `exclude ∪ self_faces`**。
///
/// ⚠️ `self_faces` 的正确取值是**同一物件（patch）的所有三角形**；给空切片即退回原行为。
#[allow(clippy::too_many_arguments)]
pub fn diffraction_paths_self(
    occ: &crate::geom::bvh::Occluder<'_>, edges: &[Edge], ps: V3, pr: V3,
    min_excess: f64, exclude: &[u32], self_faces: &[u32], require_shadow: bool,
    check: &dyn Fn(V3) -> bool,
) -> Vec<DiffPath> {
    let mesh = occ.mesh;
    let comp = triangle_components(mesh);
    let direct = norm(sub(pr, ps));
    if require_shadow && !occ.blocked_excluding(ps, pr, None, exclude) {
        return Vec::new(); // 受照区 ⇒ 不算衍射（RAC 的门；此处**只**看 `exclude`）
    }
    let mut ex_mask = vec![false; mesh.faces.len()];
    for &t in exclude.iter().chain(self_faces.iter()) {
        if let Some(slot) = ex_mask.get_mut(t as usize) { *slot = true; }
    }
    let mut out = Vec::new();
    for (i, e) in edges.iter().enumerate() {
        let q = fermat_point(e, ps, pr);
        let s = norm(sub(ps, q));
        let r = norm(sub(q, pr));
        if s < 1e-9 || r < 1e-9 { continue }
        let excess = s + r - direct;
        if excess < min_excess { continue }
        // 两段都要通（跳过这条边自己的两个面：它们与 Q 共面，必然"自交"）
        let skip = if e.boundary { Some((e.t1, e.t1)) } else { Some((e.t1, e.t2)) };
        // ⛔ **junction edge**：衍射点压在别的面上（如立在地板上的隔板底边）⇒ 没有声影边界，不计入。
        if is_junction_at(mesh, e, q, 1e-3) { continue }
        if !check(q) { continue }
        // O(1) 谓词排除：`exclude` ∪ `self_faces` ∪ 棱所属连通体（消除每边分配 Vec + O(T) 线性扫描）
        let edge_cid = comp.get(e.t1).copied();
        let is_ex = |t: usize| -> bool {
            ex_mask.get(t).copied().unwrap_or(false)
                || (edge_cid.is_some() && comp.get(t).copied() == edge_cid)
        };
        if occ.blocked_pred(ps, q, skip, is_ex) || occ.blocked_pred(q, pr, skip, is_ex) { continue }
        // 统一调用 `edge_frame`（`t2` 强制朝向面 0 外法向 `e.n1`，对顶点索引重排完全不变）。
        let (t1, t2) = edge_frame(mesh, e);
        let phi_s = clamp_grazing_phi(e, edge_angle(sub(ps, q), e.dir, t1, t2));
        let phi_r = clamp_grazing_phi(e, edge_angle(sub(pr, q), e.dir, t1, t2));
        // `sin²β₀`：与棱方向的夹角余量（两侧取较大者，避免虚增能量）
        let sin2_of = |from: V3| -> f64 {
            let d = sub(from, q);
            let ln = norm(d).max(1e-12);
            let c = dot(d, e.dir) / ln;
            (1.0 - c * c).clamp(0.0, 1.0)
        };
        let sin2_beta0 = sin2_of(ps).max(sin2_of(pr));
        out.push(DiffPath {
            edge: i, point: q, s, r, length: s + r, excess,
            wedge_n: e.wedge_n, phi_s, phi_r,
            sin2_beta0,
        });
    }
    out.sort_by(|a, b| a.excess.total_cmp(&b.excess));
    out
}

/// **junction edge 判据（两向）**：立在地板上的隔板，底边不该出衍射路径；
/// 同一块隔板**悬空**时，底边必须出——否则说明我们只是"把棱禁了"，而不是"认出了 junction"。
/// **两条通用规则的判据**（`EVAL09`）：反射点必须严格在面内；物体不得遮住自己的棱。
#[cfg(test)]
mod general_rules_tests {
    use super::*;
    use crate::geom::obj::MeshData;

    /// 立在地板上的**箱体**（4.14×0.72×0.72 那种），源/收在两侧且视线被挡。
    fn box_on_floor() -> (MeshData, [f64; 3], [f64; 3]) {
        let (x0, x1, y0, y1, z1) = (5.14f64, 5.86f64, 0.915f64, 5.055f64, 0.72f64);
        let mut m = MeshData::default();
        // 地板
        for q in [[-4.0, -4.0, 0.0], [15.0, -4.0, 0.0], [15.0, 10.0, 0.0], [-4.0, 10.0, 0.0]] {
            m.verts.push(q);
        }
        m.faces.push([0, 1, 2]); m.faces.push([0, 2, 3]);
        m.mats.push("t".into()); m.mats.push("t".into());
        m.patches.push(0); m.patches.push(0);
        // 箱体 8 顶点 12 三角
        let base = m.verts.len() as u32;
        let v = [[x0, y0, 0.0], [x1, y0, 0.0], [x1, y1, 0.0], [x0, y1, 0.0],
                 [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]];
        for q in v { m.verts.push(q) }
        let f = [[0u32, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6], [0, 5, 1], [0, 4, 5],
                 [1, 6, 2], [1, 5, 6], [2, 7, 3], [2, 6, 7], [3, 4, 0], [3, 7, 4]];
        for t in f {
            m.faces.push([t[0] + base, t[1] + base, t[2] + base]);
            m.mats.push("b".into());
            m.patches.push(1);
        }
        (m, [2.487, 2.985, 0.176], [8.512, 2.985, 0.006])
    }

    /// **规则 1**：反射点必须严格在面内（`strict_inside_group`）。
    ///
    /// 反例就是实测 bug：把接收点镜像到**薄屏自己的平面**，回推的反射点正好落在屏的顶棱上
    /// ⇒ 一条"反射段长度为 0"的退化路径与直射衍射**等幅异相**，把 18.22 ms 从 −3.9 dB 打到 −48.1 dB。
    #[test]
    fn reflection_point_must_be_strictly_interior() {
        let mut m = MeshData::default();
        // 1 m × 1 m 屏（z ∈ [0,1]），两个三角形
        for q in [[0.0, -0.5, 0.0], [0.0, 0.5, 0.0], [0.0, 0.5, 1.0], [0.0, -0.5, 1.0]] {
            m.verts.push(q);
        }
        m.faces.push([0, 1, 2]); m.faces.push([0, 2, 3]);
        m.mats.push("s".into()); m.mats.push("s".into());
        m.patches.push(0); m.patches.push(0);
        let gs = crate::geom::early::plane_groups(&m, 0.5, 1e-3);
        let g = &gs[0];
        // 屏在 (y,z) 平面：角 (-0.5,0),(0.5,0),(0.5,1),(-0.5,1)，对角缝 (-0.5,0)→(0.5,1)
        let interior = [0.0, 0.2, 0.2];     // 三角 A 内部
        let on_edge = [0.0, 0.0, 1.0];      // **顶棱**中点（组边界）
        let on_diagonal = [0.0, 0.0, 0.5];  // **对角缝**中点（组内部边，两三角共用）
        assert!(crate::geom::early::strict_inside_group(&m, g, interior, 1e-3, 1e-3),
                "面内点应通过");
        assert!(!crate::geom::early::strict_inside_group(&m, g, on_edge, 1e-3, 1e-3),
                "**棱上的点必须被拒**（这就是退化反射的来源）");
        // 对角线是**组内部**的边（两个三角共用）⇒ 不应当作边界
        assert!(crate::geom::early::strict_inside_group(&m, g, on_diagonal, 1e-3, 1e-3),
                "组内部的公共边不算边界，不应误杀");
    }

    /// **规则 2**：凸厚体阴影门必须挡住直达；深影区穿体伪单棱必须拒收，
    /// 而源/收至少一侧合法贴面或高于顶面时，合法单棱（如后顶棱）必须保留。
    #[test]
    fn object_does_not_shadow_its_own_edge_but_still_blocks() {
        let (m, src, rcv) = box_on_floor();
        let occ = crate::geom::bvh::Occluder::new(&m);
        let ed = extract_edges(&m, 20.0);
        let comp = triangle_components(&m);
        // 连通体数量：地板 1 + 箱体 1 = 2（箱体的 6 个面必须连成**一个**体）
        let n_comp = comp.iter().collect::<std::collections::BTreeSet<_>>().len();
        println!("连通体 {n_comp} 个（应 2）");
        assert_eq!(n_comp, 2, "箱体六个面应连成一个连通体");
        // 深影区（源/收均低于箱顶 z=0.72）：箱体所有单棱路径均穿体（落入材料扇区）或贴地 junction ⇒ 不得输出伪单棱
        let paths_deep = diffraction_paths_unified(&occ, &ed, src, rcv, 0.001, &[], true, &comp, &|_| true);
        let box_deep: Vec<_> = paths_deep.iter()
            .filter(|p| p.point[0] >= 5.13 && p.point[0] <= 5.87 && p.point[1] >= 0.90 && p.point[1] <= 5.07)
            .collect();
        println!("深影区统一口径路径 {} 条（箱体伪单棱 {} 条）", paths_deep.len(), box_deep.len());
        assert!(box_deep.is_empty(), "深影区厚体单棱穿体伪路径必须被拒收，实际 {} 条", box_deep.len());
        // 源位于顶面贴面高度 z=0.72（合法贴面）、收仍在箱后阴影区 z=0.006：
        // 后顶棱 x=5.86 合法且不被顶面另一半三角误挡；前顶棱 x=5.14 穿体仍须拒收。
        let src_graze = [2.487, 2.985, 0.72];
        let paths_graze = diffraction_paths_unified(&occ, &ed, src_graze, rcv, 0.001, &[], true, &comp, &|_| true);
        println!("贴顶单棱路径 {} 条", paths_graze.len());
        assert!(paths_graze.iter().any(|p| (p.point[0] - 5.86).abs() < 1e-6 && (p.point[2] - 0.72).abs() < 1e-6),
                "合法贴顶的后顶棱单棱路径必须保留");
        assert!(!paths_graze.iter().any(|p| (p.point[0] - 5.14).abs() < 1e-6 && (p.point[2] - 0.72).abs() < 1e-6),
                "穿体的前顶棱单棱路径必须拒收");
        // 阴影门仍然工作：箱子必须挡住直达
        let d = [rcv[0] - src[0], rcv[1] - src[1], rcv[2] - src[2]];
        let n = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        assert!(occ.blocked_ray(src, [d[0] / n, d[1] / n, d[2] / n], 1e-9, n - 1e-3, None),
                "箱体必须仍然挡住直达（连通体排除**不得**进阴影门）");
    }
}

#[cfg(test)]
mod junction_tests {
    use super::*;
    use crate::geom::obj::MeshData;

    fn plate(x: f64, y0: f64, y1: f64, z0: f64, z1: f64) -> MeshData {
        let mut m = MeshData::default();
        m.verts.push([x, y0, z0]);
        m.verts.push([x, y1, z0]);
        m.verts.push([x, y1, z1]);
        m.verts.push([x, y0, z1]);
        m.faces.push([0, 1, 2]);
        m.faces.push([0, 2, 3]);
        m.mats = vec!["p".into(); 2];
        m.patches = vec![0, 0];
        m
    }

    fn floor(w: f64) -> MeshData {
        let mut m = MeshData::default();
        m.verts.push([-w, -w, 0.0]);
        m.verts.push([w, -w, 0.0]);
        m.verts.push([w, w, 0.0]);
        m.verts.push([-w, w, 0.0]);
        m.faces.push([0, 1, 2]);
        m.faces.push([0, 2, 3]);
        m.mats = vec!["f".into(); 2];
        m.patches = vec![1, 1];
        m
    }

    fn merge(a: MeshData, b: MeshData) -> MeshData {
        let mut m = a;
        let off = m.verts.len() as u32;
        m.verts.extend(b.verts);
        for f in b.faces {
            m.faces.push([f[0] + off, f[1] + off, f[2] + off]);
        }
        m.mats.extend(b.mats);
        m.patches.extend(b.patches);
        m
    }

    /// 源/收都在屏的一侧、视线穿过屏 ⇒ 首达只能是绕顶棱（或屏底檐）。
    const SRC: [f64; 3] = [2.0, 0.0, 1.2];
    const RCV: [f64; 3] = [8.0, 0.0, 1.2];

    /// 隔板**立在地板上**（屏底 z=0 与地板 z=0 重合）：底边是 junction ⇒ 不得给出路径。
    #[test]
    fn screen_standing_on_floor_has_no_bottom_edge_path() {
        let m = merge(floor(40.0), plate(5.0, -1.5, 1.5, 0.0, 2.0));
        let occ = crate::geom::bvh::Occluder::new(&m);
        let ed = extract_edges(&m, 20.0);
        let paths = diffraction_paths_checked(&occ, &ed, SRC, RCV, 0.001, &[], true, &|_| true);
        // ⚠️ 只看**屏底边那一段**（x≈5、|y|≤1.5、z≈0）。
        //    地板自身的边界棱（y=±40）也落在 z=0 上，但那是**真实**的有限地板边缘，
        //    且 excess 74 m ⇒ 早已在 IR 窗口之外，与本判据无关。
        let on_floor: Vec<_> = paths.iter()
            .filter(|p| p.point[2].abs() < 1e-6
                     && (p.point[0] - 5.0).abs() < 1e-3
                     && p.point[1].abs() <= 1.5 + 1e-6)
            .collect();
        println!("路径 {}（其中落在地板面上 {} 条）", paths.len(), on_floor.len());
        for p in &paths {
            println!("   t={:7.3} ms excess={:.3} q=({:.2},{:.2},{:.2})",
                     p.length / 343.0 * 1e3, p.excess, p.point[0], p.point[1], p.point[2]);
        }
        assert!(on_floor.is_empty(),
                "屏底边（与地板重合）不该产生衍射路径，实际 {} 条", on_floor.len());
        assert!(paths.iter().any(|p| (p.point[2] - 2.0).abs() < 1e-6), "顶棱路径必须仍在");
    }

    /// 同一块屏**悬空**（底边 z=0.5）⇒ 底边必须出路径。
    /// 若这条失败，说明 `is_junction_at` 把正常棱也误杀了。
    #[test]
    fn floating_screen_keeps_bottom_edge_path() {
        let m = plate(5.0, -1.5, 1.5, 0.5, 2.0);   // 只有屏，没有地板
        let occ = crate::geom::bvh::Occluder::new(&m);
        let ed = extract_edges(&m, 20.0);
        let paths = diffraction_paths_checked(&occ, &ed, SRC, RCV, 0.001, &[], true, &|_| true);
        println!("悬空屏：{} 条路径", paths.len());
        for p in &paths {
            println!("   t={:7.3} ms excess={:.3} q=({:.2},{:.2},{:.2})",
                     p.length / 343.0 * 1e3, p.excess, p.point[0], p.point[1], p.point[2]);
        }
        assert!(paths.iter().any(|p| (p.point[2] - 0.5).abs() < 1e-6),
                "悬空屏的底边必须给出路径（否则是误杀）");
    }
}

const WEDGE_PHI_TOL: f64 = 1e-5;
const GRAZE_NUDGE_TOL: f64 = 1e-4;
const GRAZE_NUDGE_DIST: f64 = 1e-5;

/// 将非边界楔形棱的极角规范到自由扇区 `[0, wedge_n * π]`；
/// 若方向严格落入材料内部 `(wedge_n * π + tol, 2π - tol)` 则返回 `None`。
/// 薄板边界棱（`e.boundary == true`, `n = 2`）自由空间为整个 `[0, 2π]`，原样保留。
fn sanitize_wedge_phi(e: &Edge, phi: f64) -> Option<f64> {
    if e.boundary {
        return Some(phi);
    }
    let tau = 2.0 * std::f64::consts::PI;
    let max_phi = e.wedge_n * std::f64::consts::PI;
    if phi >= tau - WEDGE_PHI_TOL {
        Some(0.0)
    } else if phi <= max_phi {
        Some(phi)
    } else if phi <= max_phi + WEDGE_PHI_TOL {
        Some(max_phi)
    } else {
        None
    }
}

/// 仅对贴面数值回绕做夹紧（`2π - ε → 0`, `nπ + ε → nπ`），不拒收路径。
fn clamp_grazing_phi(e: &Edge, phi: f64) -> f64 {
    if e.boundary {
        return phi;
    }
    let tau = 2.0 * std::f64::consts::PI;
    let max_phi = e.wedge_n * std::f64::consts::PI;
    if phi >= tau - WEDGE_PHI_TOL {
        0.0
    } else if phi > max_phi && phi <= max_phi + WEDGE_PHI_TOL {
        max_phi
    } else {
        phi
    }
}

/// 若射线在非边界棱上合法贴面（`φ ≈ 0` 或 `φ ≈ nπ`），返回该贴面的外法向。
fn grazing_normal(e: &Edge, phi: f64) -> Option<V3> {
    if e.boundary {
        return None;
    }
    let max_phi = e.wedge_n * std::f64::consts::PI;
    if phi <= GRAZE_NUDGE_TOL {
        Some(e.n1)
    } else if (max_phi - phi).abs() <= GRAZE_NUDGE_TOL {
        Some(e.n2)
    } else {
        None
    }
}

/// 带合法贴面微偏的线段遮挡判定：
/// 贴面射线沿面外法向微移 `1e-5 m` 以避开共面邻接三角边界的数值伪命中，
/// 同时完整保留对非凸体突出部与其它遮挡物的真实遮挡检测。
fn segment_blocked_for_edge<F: Fn(usize) -> bool>(
    occ: &crate::geom::bvh::Occluder<'_>,
    e: &Edge,
    p: V3,
    q: V3,
    phi: f64,
    skip: Option<(usize, usize)>,
    is_ex: F,
) -> bool {
    if let Some(n_graze) = grazing_normal(e, phi) {
        let len = norm(sub(q, p));
        let eps = GRAZE_NUDGE_DIST.min(0.01 * len);
        let off = mul(n_graze, eps);
        occ.blocked_pred(add(p, off), add(q, off), skip, is_ex)
    } else {
        occ.blocked_pred(p, q, skip, is_ex)
    }
}

fn middle_segment_blocked<F: Fn(usize) -> bool>(
    occ: &crate::geom::bvh::Occluder<'_>,
    e1: &Edge,
    phi_r1: f64,
    e2: &Edge,
    phi_s2: f64,
    q1: V3,
    q2: V3,
    is_ex: F,
) -> bool {
    let n_graze = match (grazing_normal(e1, phi_r1), grazing_normal(e2, phi_s2)) {
        (Some(n1), Some(n2)) => {
            let s = add(n1, n2);
            if norm(s) > 1e-9 { Some(unit(s)) } else { Some(n1) }
        }
        (Some(n1), None) => Some(n1),
        (None, Some(n2)) => Some(n2),
        (None, None) => None,
    };
    if let Some(n_g) = n_graze {
        let len = norm(sub(q2, q1));
        let eps = GRAZE_NUDGE_DIST.min(0.01 * len);
        let off = mul(n_g, eps);
        occ.blocked_pred(add(q1, off), add(q2, off), None, is_ex)
    } else {
        occ.blocked_pred(q1, q2, None, is_ex)
    }
}

fn fermat_pair(e1: &Edge, e2: &Edge, ps: V3, pr: V3) -> (V3, V3) {
    // 平行棱闭式展开解（对薄厚体、极近平行棱无迭代慢收敛问题，且严格满足源-收互易）
    if norm(cross(e1.dir, e2.dir)) < 1e-9 {
        let d = e1.dir;
        let perp_len = |v: V3| -> f64 { norm(sub(v, mul(d, dot(v, d)))) };
        let a_perp = perp_len(sub(ps, e1.a));
        let d0_perp = perp_len(sub(e2.a, e1.a));
        let b_perp = perp_len(sub(pr, e2.a));
        let w = a_perp + d0_perp + b_perp;
        if w > 1e-12 {
            let p = dot(sub(ps, e1.a), d);
            let r = dot(sub(pr, e1.a), d);
            let t1_star = p + (r - p) * (a_perp / w);
            let t2_star = p + (r - p) * ((a_perp + d0_perp) / w);
            let s2_a = dot(sub(e2.a, e1.a), d);
            let s2_b = dot(sub(e2.b, e1.a), d);
            let (s2_lo, s2_hi) = (s2_a.min(s2_b), s2_a.max(s2_b));
            let t1 = t1_star.clamp(0.0, e1.length);
            let t2 = t2_star.clamp(s2_lo, s2_hi);
            let mut q1 = add(e1.a, mul(d, t1));
            let mut q2 = add(e2.a, mul(d, t2 - s2_a));
            if (t1 - t1_star).abs() > 1e-12 || (t2 - t2_star).abs() > 1e-12 {
                // 若某一端触发端点夹紧，用两步单棱闭式解精修另一端
                for _ in 0..8 {
                    let p1 = q1;
                    let p2 = q2;
                    q2 = fermat_point(e2, q1, pr);
                    q1 = fermat_point(e1, ps, q2);
                    if norm(sub(q1, p1)) < 1e-12 && norm(sub(q2, p2)) < 1e-12 {
                        break;
                    }
                }
            }
            return (q1, q2);
        }
    }
    // 一般非平行棱：交替闭式 Fermat 迭代（收敛至 < 1e-11 m）
    let mut q2 = fermat_point(e2, ps, pr);
    let mut q1 = fermat_point(e1, ps, q2);
    for _ in 0..64 {
        let prev1 = q1;
        let prev2 = q2;
        q2 = fermat_point(e2, q1, pr);
        q1 = fermat_point(e1, ps, q2);
        if norm(sub(q1, prev1)) < 1e-11 && norm(sub(q2, prev2)) < 1e-11 {
            break;
        }
    }
    (q1, q2)
}

fn seg_seg_dist_sq(p1: V3, q1: V3, p2: V3, q2: V3) -> f64 {
    let d1 = sub(q1, p1);
    let d2 = sub(q2, p2);
    let r = sub(p1, p2);
    let a = dot(d1, d1);
    let e = dot(d2, d2);
    let f = dot(d2, r);
    let (s, t) = if a <= 1e-18 && e <= 1e-18 {
        (0.0, 0.0)
    } else if a <= 1e-18 {
        (0.0, (f / e).clamp(0.0, 1.0))
    } else {
        let c = dot(d1, r);
        if e <= 1e-18 {
            ((-c / a).clamp(0.0, 1.0), 0.0)
        } else {
            let b = dot(d1, d2);
            let denom = a * e - b * b;
            let mut s = if denom != 0.0 {
                ((b * f - c * e) / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let tnom = b * s + f;
            let t = if tnom < 0.0 {
                s = (-c / a).clamp(0.0, 1.0);
                0.0
            } else if tnom > e {
                s = ((b - c) / a).clamp(0.0, 1.0);
                1.0
            } else {
                tnom / e
            };
            (s, t)
        }
    };
    let c1 = add(p1, mul(d1, s));
    let c2 = add(p2, mul(d2, t));
    let diff = sub(c1, c2);
    dot(diff, diff)
}

/// **统一的一阶衍射路径搜索**（物理合法性与贴面/穿体边界统一口径）。
///
/// - **阴影门**：只排除 `exclude_refl`（镜像链反射面），箱体等遮挡物仍挡住直达；
/// - **材料扇区门**：非边界楔（`!e.boundary`）要求 `φ_s, φ_r ∈ [0, nπ]`，
///   拒收穿入实体内部的伪单棱路径（交由双棱路径处理），同时保留 `φ ≈ 0 / nπ` 的合法贴面路径；
/// - **薄板边界棱**（`e.boundary == true`, `n = 2`）：保留双面自由空间 `[0, 2π]` 与既有行为；
/// - **局部坐标系**：复用 [`edge_frame`]（`t2` 对齐外法向 `e.n1`），对顶点索引与绕序重排不变。
#[allow(clippy::too_many_arguments)]
pub fn diffraction_paths_unified(
    occ: &crate::geom::bvh::Occluder<'_>, edges: &[Edge], ps: V3, pr: V3,
    min_excess: f64, exclude_refl: &[u32], require_shadow: bool, comp: &[u32],
    check: &dyn Fn(V3) -> bool,
) -> Vec<DiffPath> {
    diffraction_paths_unified_max_len(
        occ, edges, ps, pr, min_excess, f64::INFINITY, exclude_refl, require_shadow, comp, check,
    )
}

/// Same as [`diffraction_paths_unified`], with an exact upper bound `max_len` (m) on total
/// path length `s + r` (typically `duration_s * c`) so paths beyond the IR buffer are culled
/// before junction/chain/BVH checks.
#[allow(clippy::too_many_arguments)]
pub fn diffraction_paths_unified_max_len(
    occ: &crate::geom::bvh::Occluder<'_>, edges: &[Edge], ps: V3, pr: V3,
    min_excess: f64, max_len: f64, exclude_refl: &[u32], require_shadow: bool, comp: &[u32],
    check: &dyn Fn(V3) -> bool,
) -> Vec<DiffPath> {
    let mesh = occ.mesh;
    let _ = comp;
    let direct = norm(sub(pr, ps));
    if direct > max_len {
        return Vec::new();
    }
    // Only cast the direct-ray shadow check when `require_shadow` is actually needed.
    let direct_blocked = if require_shadow {
        occ.blocked_excluding(ps, pr, None, exclude_refl)
    } else {
        true
    };
    let ex_mask = if exclude_refl.len() > 24 {
        let mut mask = vec![false; mesh.faces.len()];
        for &t in exclude_refl {
            if let Some(slot) = mask.get_mut(t as usize) { *slot = true; }
        }
        Some(mask)
    } else {
        None
    };
    let is_ex = |t: usize| -> bool {
        if let Some(ref mask) = ex_mask {
            mask.get(t).copied().unwrap_or(false)
        } else {
            exclude_refl.contains(&(t as u32))
        }
    };
    let mut out = Vec::new();
    for (i, e) in edges.iter().enumerate() {
        let q = fermat_point(e, ps, pr);
        if require_shadow && !direct_blocked {
            // Reflection-shadow / back-half-space gate for thin baffles (`e.boundary == true`):
            // When `ps` and `pr` lie on opposite sides of the plate, no specular reflection can
            // exist on the plate even if the direct ray passes beside its edge (e.g. BRAS RS2
            // unblocked shadow configs). Allow edge diffraction on opposite-side boundary edges
            // while keeping same-side (lit/reflection boundary) and closed-solid edges gated.
            if !e.boundary {
                continue;
            }
            let s_side = dot(sub(ps, q), e.n1);
            let r_side = dot(sub(pr, q), e.n1);
            if s_side * r_side >= -1e-9 {
                continue;
            }
        }
        let s = norm(sub(ps, q));
        let r = norm(sub(q, pr));
        if s < 1e-9 || r < 1e-9 { continue }
        let path_len = s + r;
        if path_len > max_len { continue }
        // ⛔ **三角不等式**：任何路径的总长度不可能短于源-收直线距离。
        if path_len < direct - 1e-3 { continue }
        let excess = path_len - direct;
        if excess < min_excess { continue }
        // Run O(1) wedge-sector gate BEFORE expensive junction/chain/BVH checks (exact same result).
        let (t1, t2) = edge_frame(mesh, e);
        let raw_phi_s = edge_angle(sub(ps, q), e.dir, t1, t2);
        let raw_phi_r = edge_angle(sub(pr, q), e.dir, t1, t2);
        let Some(phi_s) = sanitize_wedge_phi(e, raw_phi_s) else { continue };
        let Some(phi_r) = sanitize_wedge_phi(e, raw_phi_r) else { continue };
        // ⛔ **反射链可行性**（含"反射点必须严格在面内"）
        if !check(q) { continue }
        if is_junction_at(mesh, e, q, 1e-3) { continue }
        let skip = if e.boundary { Some((e.t1, e.t1)) } else { Some((e.t1, e.t2)) };
        if segment_blocked_for_edge(occ, e, ps, q, phi_s, skip, is_ex)
            || segment_blocked_for_edge(occ, e, pr, q, phi_r, skip, is_ex)
        {
            continue
        }
        let sin2_of = |from: V3| -> f64 {
            let d = sub(from, q);
            let ln = norm(d).max(1e-12);
            let c = dot(d, e.dir) / ln;
            (1.0 - c * c).clamp(0.0, 1.0)
        };
        out.push(DiffPath {
            edge: i, point: q, s, r, length: path_len, excess,
            wedge_n: e.wedge_n, phi_s, phi_r,
            sin2_beta0: sin2_of(ps).max(sin2_of(pr)),
        });
    }
    out.sort_by(|a, b| a.excess.total_cmp(&b.excess));
    out
}

/// 棱的**平面内方位参考**（`t1` 沿面 0、`t2` 指向面 0 外法向 `e.n1` 所在的自由空间侧）。
///
/// `[顶点序不变性]` 旧版直接取 `t2 = cross(e.dir, t1)`，因 `extract_edges` 按顶点索引 `p < q`
/// 定 `e.dir`，顶点重排会使 `e.dir` 反向，导致 `n ≠ 2` 的凸楔自由扇区翻入材料内部。
/// 强制检查 `dot(t2, e.n1) >= 0` 后，自由空间恒为 `φ ∈ [0, nπ]`，对顶点索引重排完全不变；
/// 若相邻两面 `t1/t2` 互换，则 `φ ↦ nπ − φ`，UTD 系数仍严格不变。
pub fn edge_frame(mesh: &MeshData, e: &Edge) -> (V3, V3) {
    let mid = mul(add(e.a, e.b), 0.5);
    let cen = {
        let [p0, p1, p2] = mesh.tri(e.t1);
        mul(add(add(p0, p1), p2), 1.0 / 3.0)
    };
    let d = sub(cen, mid);
    let proj = sub(d, mul(e.dir, dot(d, e.dir)));
    let ln = norm(proj);
    let t1 = if ln > 1e-9 { mul(proj, 1.0 / ln) } else { unit(cross(e.n1, e.dir)) };
    let mut t2 = unit(cross(e.dir, t1));
    if dot(t2, e.n1) < 0.0 {
        t2 = mul(t2, -1.0);
    }
    (t1, t2)
}

/// 方向 `v` 在棱的平面内极角（`0..2π`，`φ=0` 沿 `edge_frame` 的 `t1`）。
pub fn edge_angle(v: V3, e_dir: V3, t1: V3, t2: V3) -> f64 {
    let proj = sub(v, mul(e_dir, dot(v, e_dir)));
    let a = dot(proj, t2).atan2(dot(proj, t1));
    if a < 0.0 { a + 2.0 * std::f64::consts::PI } else { a }
}

/// 双重衍射用的逐棱角度：`(φ_in, φ_out)`，**与单棱路径同一参考**。
pub fn double_angles(mesh: &MeshData, e: &Edge, from: V3, to: V3) -> (f64, f64) {
    let (t1, t2) = edge_frame(mesh, e);
    let a = edge_angle(sub(from, e_mid(e)), e.dir, t1, t2);
    let b = edge_angle(sub(to, e_mid(e)), e.dir, t1, t2);
    (clamp_grazing_phi(e, a), clamp_grazing_phi(e, b))
}

fn e_mid(e: &Edge) -> V3 { mul(add(e.a, e.b), 0.5) }

/// "从 `q` 看向 `other` 的方向是否落在该棱的某个面平面内"（级联 UTD 的退化条件）。
///
/// `[判据]` 方向**落在面平面内** ⇔ `d ⊥ n` ⇔ `|d·n| ≈ 0`（我第一版把条件写反成 `|d·n| ≈ 1`，
/// 守卫因此没生效——实测 13 对全被保留）。
pub fn degenerate_along_face(mesh: &MeshData, e: &Edge, q: V3, other: V3) -> bool {
    let d = unit(sub(other, q));
    let _ = mesh;
    for n in [e.n1, e.n2] {
        if dot(d, n).abs() < 1e-6 { return true }
    }
    false
}

/// **二次衍射（棱 → 棱）**：`源 → q1(棱 e1) → q2(棱 e2) → 收`。
///
/// # 几何与边界规则
/// - **有序棱对**：遍历全部 `i != j`（跳过自对 `(i, i)`，同时覆盖 `(i, j)` 与 `(j, i)`，满足互易性）；
/// - **合法贴面与穿体边界**：对非边界楔校验两棱四个方向均落在自由扇区 `[0, nπ]`（保留 `φ ≈ 0 / nπ`
///   的共享面合法贴面路径，如厚体前顶棱→顶面→后顶棱，同时拒收任何穿体或逆序伪路径）；
/// - **三段真实遮挡**：不盲目排除连通体，贴面段沿外法向微偏 `1e-5 m` 检查，确保非凸障碍物能正确遮挡。
#[allow(clippy::too_many_arguments)]
pub fn diffraction_paths_double(
    occ: &crate::geom::bvh::Occluder<'_>, edges: &[Edge], ps: V3, pr: V3,
    min_excess: f64, max_pair_dist: f64, exclude: &[u32], comp: &[u32],
) -> Vec<(usize, usize, V3, V3, f64)> {
    let mesh = occ.mesh;
    let _ = comp;
    if max_pair_dist <= 0.0 { return Vec::new() }
    let direct = norm(sub(pr, ps));
    let max_d2 = max_pair_dist * max_pair_dist;
    let mut ex_mask = vec![false; mesh.faces.len()];
    for &t in exclude {
        if let Some(slot) = ex_mask.get_mut(t as usize) { *slot = true; }
    }
    let is_ex = |t: usize| ex_mask.get(t).copied().unwrap_or(false);
    let frames: Vec<(V3, V3)> = edges.iter().map(|e| edge_frame(mesh, e)).collect();
    let aabbs: Vec<(V3, V3)> = edges.iter().map(|e| {
        (
            [e.a[0].min(e.b[0]), e.a[1].min(e.b[1]), e.a[2].min(e.b[2])],
            [e.a[0].max(e.b[0]), e.a[1].max(e.b[1]), e.a[2].max(e.b[2])],
        )
    }).collect();
    let mut out = Vec::new();
    let n = edges.len();
    for i in 0..n {
        let e1 = &edges[i];
        let (lo1, hi1) = aabbs[i];
        let (t1_1, t2_1) = frames[i];
        for j in 0..n {
            if i == j { continue }
            let e2 = &edges[j];
            let (lo2, hi2) = aabbs[j];
            // AABB 下界剪枝 + 精确三维线段距校验
            let mut gap2 = 0.0;
            for k in 0..3 {
                let g = (lo1[k] - hi2[k]).max(lo2[k] - hi1[k]).max(0.0);
                gap2 += g * g;
            }
            if gap2 > max_d2 { continue }
            if seg_seg_dist_sq(e1.a, e1.b, e2.a, e2.b) > max_d2 { continue }
            let (q1, q2) = fermat_pair(e1, e2, ps, pr);
            let l1 = norm(sub(q1, ps));
            let l2 = norm(sub(q2, q1));
            let l3 = norm(sub(pr, q2));
            if l1 < 1e-9 || l2 < 1e-9 || l3 < 1e-9 { continue }
            let total_len = l1 + l2 + l3;
            if total_len - direct < min_excess { continue }
            if total_len < direct - 1e-3 { continue }              // 三角不等式
            // 剔除与棱共线的退化射线（垂直棱分量近似为零，方位角无定义）
            let has_perp = |v: V3, dir: V3| -> bool {
                let p = sub(v, mul(dir, dot(v, dir)));
                norm(p) > 1e-9
            };
            if !has_perp(sub(ps, q1), e1.dir) || !has_perp(sub(q2, q1), e1.dir)
                || !has_perp(sub(q1, q2), e2.dir) || !has_perp(sub(pr, q2), e2.dir)
            {
                continue
            }
            if is_junction_at(mesh, e1, q1, 1e-3) || is_junction_at(mesh, e2, q2, 1e-3) { continue }
            // 两棱四个方向均须落在自由扇区 `[0, nπ]`（保留合法共享面贴面，拦截穿体与逆序伪路径）
            let (t1_2, t2_2) = frames[j];
            let Some(phi_s1) = sanitize_wedge_phi(e1, edge_angle(sub(ps, q1), e1.dir, t1_1, t2_1)) else { continue };
            let Some(phi_r1) = sanitize_wedge_phi(e1, edge_angle(sub(q2, q1), e1.dir, t1_1, t2_1)) else { continue };
            let Some(phi_s2) = sanitize_wedge_phi(e2, edge_angle(sub(q1, q2), e2.dir, t1_2, t2_2)) else { continue };
            let Some(phi_r2) = sanitize_wedge_phi(e2, edge_angle(sub(pr, q2), e2.dir, t1_2, t2_2)) else { continue };
            // 三段可见性（贴面段沿外法向微偏以通过共享面，同时检测非凸遮挡与其它物体）
            let skip1 = if e1.boundary { Some((e1.t1, e1.t1)) } else { Some((e1.t1, e1.t2)) };
            let skip2 = if e2.boundary { Some((e2.t1, e2.t1)) } else { Some((e2.t1, e2.t2)) };
            if segment_blocked_for_edge(occ, e1, ps, q1, phi_s1, skip1, is_ex) { continue }
            if middle_segment_blocked(occ, e1, phi_r1, e2, phi_s2, q1, q2, is_ex) { continue }
            if segment_blocked_for_edge(occ, e2, pr, q2, phi_r2, skip2, is_ex) { continue }
            out.push((i, j, q1, q2, total_len));
        }
    }
    out.sort_by(|a, b| a.4.total_cmp(&b.4));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn box_mesh(lo: V3, hi: V3) -> MeshData {
        let v = [
            [lo[0], lo[1], lo[2]], [hi[0], lo[1], lo[2]], [hi[0], hi[1], lo[2]], [lo[0], hi[1], lo[2]],
            [lo[0], lo[1], hi[2]], [hi[0], lo[1], hi[2]], [hi[0], hi[1], hi[2]], [lo[0], hi[1], hi[2]],
        ];
        let f = [[0,1,2],[0,2,3],[4,6,5],[4,7,6],[0,5,1],[0,4,5],[1,6,2],[1,5,6],[2,7,3],[2,6,7],[3,4,0],[3,7,4]];
        let mut m = MeshData::default();
        for q in v { m.verts.push(q) }
        for (i, t) in f.iter().enumerate() {
            m.faces.push(*t); m.mats.push("w".into()); m.patches.push(i as u32);
        }
        m
    }

    /// 一块立着的薄屏：在 `y = 0` 平面上、`x ≥ 0` 的半平面（两个共面三角形）。
    fn screen_mesh() -> MeshData {
        let mut m = MeshData::default();
        // 四个顶点：屏沿 +x 伸展，位于 z 方向
        m.verts.push([0.0, 0.0, -1.0]);
        m.verts.push([2.0, 0.0, -1.0]);
        m.verts.push([2.0, 0.0, 1.0]);
        m.verts.push([0.0, 0.0, 1.0]);
        m.faces.push([0, 1, 2]);
        m.faces.push([0, 2, 3]);
        m.mats.push("s".into());
        m.mats.push("s".into());
        m.patches.push(0);
        m.patches.push(0);
        m
    }

    /// **判据 1**：盒子 ⇒ 12 条凸边、`n = 1.5`；共面（对角线）边被丢掉。
    #[test]
    fn box_edges_are_convex_wedges() {
        let m = box_mesh([0.0, 0.0, 0.0], [4.0, 3.0, 2.5]);
        let e = extract_edges(&m, 1.0);
        println!("盒子：{} 条边（期望 12），全部凸 = {}", e.len(), e.iter().all(|x| x.convex));
        for x in e.iter().take(3) {
            println!("  长度 {:.3}、二面角 {:.1}°、n = {:.3}、boundary={}",
                     x.length, x.dihedral.to_degrees(), x.wedge_n, x.boundary);
        }
        assert_eq!(e.len(), 12, "盒子的可衍射边应为 12 条（对角线共面被丢）");
        assert!(e.iter().all(|x| x.convex && !x.boundary));
        assert!(e.iter().all(|x| (x.wedge_n - 1.5).abs() < 1e-9), "凸 90° 边的 n 应为 1.5");
    }

    /// **判据 2**：薄屏 ⇒ 4 条边界边、`n = 2`（自由空间 2π）。
    #[test]
    fn screen_edges_are_knife_edges() {
        let m = screen_mesh();
        let e = extract_edges(&m, 1.0);
        println!("薄屏：{} 条边（期望 4，对角线共面被丢）", e.len());
        for x in &e { println!("  长度 {:.3}、boundary={}、n = {:.3}", x.length, x.boundary, x.wedge_n) }
        assert_eq!(e.len(), 4);
        assert!(e.iter().all(|x| x.boundary && (x.wedge_n - 2.0).abs() < 1e-12));
    }

    /// **判据 3（核心）**：屏后的接收点必须得到衍射路径，且**路程 = 经边上某点**、
    /// 额外路程 ≥ 0；屏前的接收点必须**一条都没有**（影区门）。
    #[test]
    fn only_shadow_zone_produces_paths() {
        let m = screen_mesh();
        let e = extract_edges(&m, 1.0);
        let c = 343.0;
        // 源在 y<0，接收在 y>0（被屏挡：屏在 y=0、x≥0 半平面）
        // 源/接收必须在屏的 x 范围内（x∈[0,2]）才会被挡——第一版写在 x=−1，压根没被挡。
        let ps = [1.0, -2.0, 0.0];
        let pr = [1.0, 2.0, 0.0];
        println!("直达是否被挡：{}", blocked(&m, ps, pr, None));
        let paths = diffraction_paths(&m, &e, ps, pr, 0.0);
        println!("影区：{} 条路径", paths.len());
        for p in paths.iter() {
            println!("  边 {}：Q={:?}、s={:.3}、r={:.3}、额外={:.4} m ⇒ 延迟 {:.3} ms、n={:.2}",
                     p.edge, p.point.map(|v| (v * 1e3).round() / 1e3), p.s, p.r, p.excess,
                     p.length / c * 1e3, p.wedge_n);
        }
        assert!(!paths.is_empty(), "屏后应有衍射路径");
        // ⚠️ `[踩过]` 这块屏的四条边**关于这条路径对称** ⇒ 四条路径长度完全相同，
        // 排序是任意的。所以"最近的路径 Q 落在 x≈0"这个断言是错的（`paths[0]` 是 z=−1 那条边）。
        // 改成盯**解析值**：绕 x=0/z=0 边缘走 ⇒ 2·√5 = 4.4721 m。
        assert_eq!(paths.len(), 4, "薄屏 4 条边各一条路径");
        let want = 2.0 * 5f64.sqrt();
        for p in &paths {
            assert!((p.length - want).abs() < 1e-6, "路程应为 2√5={want:.4}：{:.6}", p.length);
            assert!(p.excess > 0.0, "额外路程必须为正（衍射总是更长）");
        }
        let direct = (4.0f64 * 4.0).sqrt(); // 源→接收 = 4 m
        println!("直达 {direct:.4} m ⇒ 衍射额外 {:.4} m（绕过 z=±1 或 x=0/2 的边缘）", paths[0].excess);
        assert!((paths[0].excess - (want - direct)).abs() < 1e-6);

        // 受照侧：源与接收都在 y<0 ⇒ 直达通畅 ⇒ 无衍射路径
        let pr2 = [1.0, -1.5, 0.0];
        assert!(!blocked(&m, ps, pr2, None));
        let p2 = diffraction_paths(&m, &e, ps, pr2, 0.0);
        println!("受照区：{} 条路径（应为 0）", p2.len());
        assert!(p2.is_empty(), "受照区不该产生衍射路径");
    }

    /// **判据 4**：互易性——源与接收互换，路径集合（路程、额外路程）必须一致。
    #[test]
    fn diffraction_paths_are_reciprocal() {
        let m = screen_mesh();
        let e = extract_edges(&m, 1.0);
        let (ps, pr) = ([1.0, -2.0, 0.0], [1.0, 2.0, 0.3]);
        let a = diffraction_paths(&m, &e, ps, pr, 0.0);
        let b = diffraction_paths(&m, &e, pr, ps, 0.0);
        println!("互易：{} vs {} 条", a.len(), b.len());
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b.iter()) {
            println!("  长度 {:.6} vs {:.6}（差 {:.2e}）", x.length, y.length, (x.length - y.length).abs());
            assert!((x.length - y.length).abs() < 1e-9);
            assert!((x.excess - y.excess).abs() < 1e-9);
        }
    }
}

// ── 供判据使用的"公开探针"（`tests/step0_speed_equivalence.rs`）──────────────
/// 见 [`fermat_point`]。
pub fn fermat_point_public(e: &Edge, ps: V3, pr: V3) -> V3 { fermat_point(e, ps, pr) }

/// 暴力版 junction 判定（忽略候选表）。
pub fn junction_bruteforce(e: &Edge, mesh: &MeshData, q: V3, tol: f64) -> Option<usize> {
    let skip = if e.boundary { (e.t1, e.t1) } else { (e.t1, e.t2) };
    let own = own_planes(mesh, e);
    let verts = own_vertices(mesh, e);
    point_on_other_face(mesh, q, tol, skip, &own, &verts)
}

/// 走候选表的 junction 判定。
pub fn junction_with_candidates(e: &Edge, mesh: &MeshData, q: V3, tol: f64) -> Option<usize> {
    let skip = if e.boundary { (e.t1, e.t1) } else { (e.t1, e.t2) };
    let own = own_planes(mesh, e);
    let verts = own_vertices(mesh, e);
    match &e.junction_cand {
        Some(c) => point_on_other_face_cand(mesh, q, tol, skip, &own, &verts, c),
        None => point_on_other_face(mesh, q, tol, skip, &own, &verts),
    }
}

#[cfg(all(test, feature = "render"))]
mod wedge_and_double_regression_tests {
    use super::*;
    use crate::geom::bvh::Occluder;
    use crate::render::diffraction::WedgeGeom;

    fn append_box(m: &mut MeshData, lo: V3, hi: V3, patch: u32, mat: &str) {
        let base = m.verts.len() as u32;
        let v = [
            [lo[0], lo[1], lo[2]], [hi[0], lo[1], lo[2]], [hi[0], hi[1], lo[2]], [lo[0], hi[1], lo[2]],
            [lo[0], lo[1], hi[2]], [hi[0], lo[1], hi[2]], [hi[0], hi[1], hi[2]], [lo[0], hi[1], hi[2]],
        ];
        m.verts.extend_from_slice(&v);
        let f = [
            [4u32, 5, 6], [4, 6, 7], [0, 3, 2], [0, 2, 1], [1, 2, 6], [1, 6, 5],
            [0, 4, 7], [0, 7, 3], [0, 1, 5], [0, 5, 4], [3, 7, 6], [3, 6, 2],
        ];
        for t in f {
            m.faces.push([t[0] + base, t[1] + base, t[2] + base]);
            m.mats.push(mat.into());
            m.patches.push(patch);
        }
    }

    fn rs6_box_with_floor(floor_lo: [f64; 2], floor_hi: [f64; 2]) -> MeshData {
        let mut m = MeshData::default();
        m.verts.extend_from_slice(&[
            [floor_lo[0], floor_lo[1], 0.0],
            [floor_hi[0], floor_lo[1], 0.0],
            [floor_hi[0], floor_hi[1], 0.0],
            [floor_lo[0], floor_hi[1], 0.0],
        ]);
        m.faces.push([0, 1, 2]);
        m.faces.push([0, 2, 3]);
        m.mats.push("f".into());
        m.mats.push("f".into());
        m.patches.push(0);
        m.patches.push(0);
        append_box(&mut m, [5.14, 0.915, 0.0], [5.86, 5.055, 0.72], 1, "b");
        m
    }

    fn permute_mesh(m: &MeshData, vert_perm: &[usize], reverse_faces: bool, flip_winding: bool) -> MeshData {
        let n = m.verts.len();
        assert_eq!(vert_perm.len(), n);
        let mut inv = vec![0u32; n];
        let mut verts = Vec::with_capacity(n);
        for (new_idx, &old_idx) in vert_perm.iter().enumerate() {
            verts.push(m.verts[old_idx]);
            inv[old_idx] = new_idx as u32;
        }
        let mut faces: Vec<[u32; 3]> = m.faces.iter().map(|f| {
            let mapped = [inv[f[0] as usize], inv[f[1] as usize], inv[f[2] as usize]];
            if flip_winding { [mapped[0], mapped[2], mapped[1]] } else { mapped }
        }).collect();
        let mut mats = m.mats.clone();
        let mut patches = m.patches.clone();
        if reverse_faces {
            faces.reverse();
            mats.reverse();
            patches.reverse();
        }
        MeshData { verts, faces, mats, patches }
    }

    fn utd_mag_bands(p: &DiffPath) -> [f64; 6] {
        const BANDS: [f64; 6] = [125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0];
        let g = WedgeGeom {
            n: p.wedge_n, s: p.s, r: p.r, phi_s: p.phi_s, phi_r: p.phi_r,
            sin2_beta0: p.sin2_beta0, reflection_sign: 1.0,
        };
        std::array::from_fn(|b| {
            let k = 2.0 * std::f64::consts::PI * BANDS[b] / 343.0;
            let (re, im) = g.diffracted_over_free(k);
            re.hypot(im)
        })
    }

    /// 回归 1：凸楔局部坐标系对顶点索引重排、面序反转、三角绕序翻转及非对称地板偏移完全不变（< 0.01 dB）。
    #[test]
    fn convex_wedge_vertex_and_face_permutation_invariance() {
        // 非对称大地板（质心偏离箱体很远），验证按连通体质心定向不会把箱体法向拉反
        let base = rs6_box_with_floor([-30.0, -20.0], [10.0, 12.0]);
        let n = base.verts.len();
        let perms: Vec<(Vec<usize>, bool, bool)> = vec![
            ((0..n).collect(), false, false),
            ((0..n).rev().collect(), false, false),
            ((0..n).map(|i| (i * 5 + 3) % n).collect(), true, false),
            ((0..n).rev().collect(), true, true),
        ];
        // RS6 LS3 (z=0.80 > 0.72) -> MP1 (z=0.006 < 0.72)：直达被挡，后顶棱为合法单棱路径
        let src = [2.487, 2.985, 0.80];
        let rcv = [8.512, 2.985, 0.006];

        let mut ref_bands: Option<[f64; 6]> = None;
        let mut ref_self_bands: Option<[f64; 6]> = None;
        for (perm, rev_f, flip_w) in perms {
            let m = permute_mesh(&base, &perm, rev_f, flip_w);
            let ed = extract_edges(&m, 20.0);
            let box_edges: Vec<_> = ed.iter().filter(|e| !e.boundary).collect();
            assert_eq!(box_edges.len(), 12, "重排后箱体仍应有 12 条非边界凸棱");
            for e in &box_edges {
                assert!(e.convex && (e.wedge_n - 1.5).abs() < 1e-9, "凸楔 n 必须恒为 1.5");
                let (_t1, t2) = edge_frame(&m, e);
                assert!(dot(t2, e.n1) > 1.0 - 1e-12, "edge_frame 的 t2 必须始终指向外法向 e.n1");
            }
            let occ = Occluder::new(&m);
            let comp = triangle_components(&m);
            let paths = diffraction_paths_unified(&occ, &ed, src, rcv, 0.001, &[], true, &comp, &|_| true);
            let top: Vec<_> = paths.iter()
                .filter(|p| (p.point[0] - 5.86).abs() < 1e-6 && (p.point[2] - 0.72).abs() < 1e-6)
                .collect();
            assert_eq!(top.len(), 1, "合法后顶棱应恰好出现 1 条");
            let p = top[0];
            let max_phi = p.wedge_n * std::f64::consts::PI;
            assert!(p.phi_s >= 0.0 && p.phi_s <= max_phi + 1e-9);
            assert!(p.phi_r >= 0.0 && p.phi_r <= max_phi + 1e-9);
            let bands = utd_mag_bands(p);
            if let Some(rb) = ref_bands {
                for b in 0..6 {
                    let db = 20.0 * (bands[b] / rb[b]).log10();
                    assert!(db.abs() < 0.01, "unified 重排后频带 {b} 偏差 {db:.6} dB >= 0.01 dB");
                }
            } else {
                ref_bands = Some(bands);
            }

            // legacy `diffraction_paths_self` 同样须满足顶点重排不变性
            let sp = diffraction_paths_checked(&occ, &ed, src, rcv, 0.001, &[], true, &|_| true);
            let stop = sp.iter()
                .find(|p| (p.point[0] - 5.86).abs() < 1e-6 && (p.point[2] - 0.72).abs() < 1e-6)
                .expect("checked 应包含后顶棱");
            let sb = utd_mag_bands(stop);
            if let Some(rsb) = ref_self_bands {
                for b in 0..6 {
                    let db = 20.0 * (sb[b] / rsb[b]).log10();
                    assert!(db.abs() < 0.01, "self 重排后频带 {b} 偏差 {db:.6} dB >= 0.01 dB");
                }
            } else {
                ref_self_bands = Some(sb);
            }
        }
    }

    /// 回归 2：材料内部伪单棱拦截、合法贴面保留、亚毫米穿体拒收与非凸同连通体遮挡。
    #[test]
    fn material_interior_rejected_grazing_preserved_and_nonconvex_blocked() {
        let m = rs6_box_with_floor([-4.0, -4.0], [15.0, 10.0]);
        let occ = Occluder::new(&m);
        let ed = extract_edges(&m, 20.0);
        let comp = triangle_components(&m);
        let rcv = [8.512, 2.985, 0.006];

        // (a) 深影区：零箱体单棱，所有非边界路径角度均在 [0, nπ]
        let p_deep = diffraction_paths_unified(&occ, &ed, [2.487, 2.985, 0.176], rcv, 0.001, &[], true, &comp, &|_| true);
        for p in &p_deep {
            let e = &ed[p.edge];
            if !e.boundary {
                assert!(p.phi_s <= e.wedge_n * std::f64::consts::PI + 1e-9);
                assert!(p.phi_r <= e.wedge_n * std::f64::consts::PI + 1e-9);
            }
        }
        assert!(p_deep.iter().all(|p| ed[p.edge].boundary), "深影区不得产出任何箱体单棱路径");

        // (b) 精确贴顶 (z=0.72)：后顶棱合法保留且贴面角规范为 0 或 270°（不回绕到 360°）
        let p_graze = diffraction_paths_unified(&occ, &ed, [2.487, 2.985, 0.72], rcv, 0.001, &[], true, &comp, &|_| true);
        let back_top = p_graze.iter()
            .find(|p| (p.point[0] - 5.86).abs() < 1e-6 && (p.point[2] - 0.72).abs() < 1e-6)
            .expect("精确贴顶应保留后顶棱");
        let max_phi = back_top.wedge_n * std::f64::consts::PI;
        assert!(back_top.phi_s < 1e-5 || (max_phi - back_top.phi_s).abs() < 1e-5,
                "贴顶角应规范到 0 或 nπ，实际 {:.6} rad", back_top.phi_s);
        assert!(!p_graze.iter().any(|p| (p.point[0] - 5.14).abs() < 1e-6 && (p.point[2] - 0.72).abs() < 1e-6),
                "前顶棱去向接收点穿体，必须拒收");

        // (c) 低于顶面 1 mm (z=0.719)：穿体边界必须拒收后顶棱
        let p_pen = diffraction_paths_unified(&occ, &ed, [2.487, 2.985, 0.719], rcv, 0.001, &[], true, &comp, &|_| true);
        assert!(!p_pen.iter().any(|p| (p.point[0] - 5.86).abs() < 1e-6 && (p.point[2] - 0.72).abs() < 1e-6),
                "低于顶面 1 mm 的穿体路径必须拒收");

        // (d) 非凸单连通体：在箱体前部焊接凸起女儿墙 (x∈[5.14,5.30], z∈[0.72,1.50])
        //     即使源在 z=0.80 使后顶棱局部角在 [0, 270°]，前部高墙仍须挡住后顶棱
        let mut lmesh = rs6_box_with_floor([-4.0, -4.0], [15.0, 10.0]);
        // 在顶面添加共享顶点的立墙（同连通体），直接跨立在 x=5.30 挡住 src(z=0.80)->后顶棱
        let base = lmesh.verts.len() as u32;
        lmesh.verts.extend_from_slice(&[
            [5.30, 0.915, 0.72], [5.30, 5.055, 0.72], [5.30, 5.055, 1.50], [5.30, 0.915, 1.50],
        ]);
        lmesh.faces.push([base, base + 1, base + 2]);
        lmesh.faces.push([base, base + 2, base + 3]);
        lmesh.mats.extend(["b".into(), "b".into()]);
        lmesh.patches.extend([1, 1]);
        let occ_l = Occluder::new(&lmesh);
        let ed_l = extract_edges(&lmesh, 20.0);
        let comp_l = triangle_components(&lmesh);
        let p_l = diffraction_paths_unified(&occ_l, &ed_l, [2.487, 2.985, 0.80], rcv, 0.001, &[], true, &comp_l, &|_| true);
        assert!(!p_l.iter().any(|p| (p.point[0] - 5.86).abs() < 1e-6 && (p.point[2] - 0.72).abs() < 1e-6),
                "顶面突起遮挡物必须挡住后顶棱单棱路径");
    }

    /// 回归 3：双棱顺序（禁自对、含正逆序）、共享面合法贴面、穿体拦截、顶点重排不变与互易性。
    #[test]
    fn double_diffraction_order_grazing_penetration_and_reciprocity() {
        let base = rs6_box_with_floor([-4.0, -4.0], [15.0, 10.0]);
        let src = [2.487, 2.985, 0.176];
        let rcv = [8.512, 2.985, 0.006];

        let run = |m: &MeshData, ps: V3, pr: V3| {
            let occ = Occluder::new(m);
            let ed = extract_edges(m, 20.0);
            let comp = triangle_components(m);
            let dbl = diffraction_paths_double(&occ, &ed, ps, pr, 0.001, 1.0, &[], &comp);
            (ed, dbl)
        };

        let (ed, dbl) = run(&base, src, rcv);
        println!("RS6 双棱路径 {} 条：", dbl.len());
        for &(i, j, q1, q2, l) in &dbl {
            println!("  ({i}->{j}) L={l:.4} m q1=({:.2},{:.2},{:.2}) q2=({:.2},{:.2},{:.2})",
                     q1[0], q1[1], q1[2], q2[0], q2[1], q2[2]);
        }
        assert_eq!(dbl.len(), 3, "RS6 深影区双棱应恰好给出顶面+左右两侧 3 条合法路径");
        for &(i, j, q1, q2, _) in &dbl {
            assert_ne!(i, j, "禁止自对 (i == j)");
            assert!(q1[0] < q2[0] - 0.5, "双棱必须按 src→前棱→后棱→rcv 正向顺序，实际 x: {:.2} -> {:.2}", q1[0], q2[0]);
            assert!(!ed[i].boundary && !ed[j].boundary);
            // 验证底棱贴地 junction 全部剔除
            assert!(q1[2] > 1e-3 || q2[2] > 1e-3, "贴地底棱不得出现在双棱路径中");
        }
        // 最短路径必为前顶棱→顶面→后顶棱（L ≈ 6.1746 m）
        assert!((dbl[0].2[2] - 0.72).abs() < 1e-6 && (dbl[0].3[2] - 0.72).abs() < 1e-6);
        assert!((dbl[0].4 - 6.1746).abs() < 0.01, "顶面双棱路程应 ≈6.175 m，实际 {:.4}", dbl[0].4);

        // 互易性：互换源收，长度完全一致且每条路径都能找到 (q1, q2) 精确对调的逆路径（兼容左右对称等长情形）
        let (_ed_r, dbl_rev) = run(&base, rcv, src);
        assert_eq!(dbl_rev.len(), dbl.len());
        for fwd in &dbl {
            assert!(
                dbl_rev.iter().any(|rev| {
                    (fwd.4 - rev.4).abs() < 1e-8
                        && norm(sub(fwd.2, rev.3)) < 1e-7
                        && norm(sub(fwd.3, rev.2)) < 1e-7
                }),
                "未找到与 ({}->{}) 精确对调的互易路径",
                fwd.0, fwd.1
            );
        }

        // 顶点索引反转 + 绕序翻转：双棱路径长度、驻定点与 double_angles 均不变
        let n = base.verts.len();
        let rev_mesh = permute_mesh(&base, &(0..n).rev().collect::<Vec<_>>(), true, true);
        let (ed_p, dbl_p) = run(&rev_mesh, src, rcv);
        assert_eq!(dbl_p.len(), dbl.len());
        for a in &dbl {
            let b = dbl_p.iter().find(|b| {
                (a.4 - b.4).abs() < 1e-8
                    && norm(sub(a.2, b.2)) < 1e-7
                    && norm(sub(a.3, b.3)) < 1e-7
            }).expect("重排网格后缺失对应双棱路径");
            // 验证 double_angles 经 UTD 计算不受顶点重排影响
            let (ps1_a, pr1_a) = double_angles(&base, &ed[a.0], src, a.3);
            let (ps1_b, pr1_b) = double_angles(&rev_mesh, &ed_p[b.0], src, b.3);
            let g_a = WedgeGeom { n: ed[a.0].wedge_n, s: 2.7, r: 0.72, phi_s: ps1_a, phi_r: pr1_a, sin2_beta0: 1.0, reflection_sign: 1.0 };
            let g_b = WedgeGeom { n: ed_p[b.0].wedge_n, s: 2.7, r: 0.72, phi_s: ps1_b, phi_r: pr1_b, sin2_beta0: 1.0, reflection_sign: 1.0 };
            let k = 2.0 * std::f64::consts::PI * 1000.0 / 343.0;
            let (ra, ia) = g_a.bare(k);
            let (rb, ib) = g_b.bare(k);
            let db = 20.0 * (ra.hypot(ia) / rb.hypot(ib)).log10();
            assert!(db.abs() < 0.01, "双棱顶点重排后 UTD 偏差 {db:.6} dB >= 0.01 dB");
        }

        // 顶面中央立挡板：应仅挡住顶面双棱，保留左右两侧双棱
        let mut blocked_top = rs6_box_with_floor([-4.0, -4.0], [15.0, 10.0]);
        append_box(&mut blocked_top, [5.45, 1.5, 0.72], [5.55, 4.5, 1.40], 2, "blk");
        let (_ed_b, dbl_b) = run(&blocked_top, src, rcv);
        assert!(!dbl_b.iter().any(|x| (x.2[2] - 0.72).abs() < 1e-6 && (x.3[2] - 0.72).abs() < 1e-6
                                   && (x.2[0] - 5.14).abs() < 1e-6 && (x.3[0] - 5.86).abs() < 1e-6),
                "顶面中央挡板必须阻断前顶棱→后顶棱路径");
        assert!(dbl_b.iter().any(|x| (x.2[1] - 0.915).abs() < 1e-6 && (x.3[1] - 0.915).abs() < 1e-6),
                "左侧双棱应不受顶面挡板影响");
    }

    /// 回归 4：薄板双面行为与双薄屏缝隙双棱在 unified / double 中完整保留。
    #[test]
    fn thin_plate_preserved_in_unified_and_parallel_screens_double() {
        let mut m = MeshData::default();
        m.verts.extend_from_slice(&[
            [0.0, 0.0, -1.0], [2.0, 0.0, -1.0], [2.0, 0.0, 1.0], [0.0, 0.0, 1.0],
        ]);
        m.faces.push([0, 1, 2]);
        m.faces.push([0, 2, 3]);
        m.mats = vec!["s".into(); 2];
        m.patches = vec![0, 0];
        let ps = [1.0, -2.0, 0.0];
        let pr = [1.0, 2.0, 0.0];
        let occ = Occluder::new(&m);
        let ed = extract_edges(&m, 1.0);
        let comp = triangle_components(&m);
        let p_uni = diffraction_paths_unified(&occ, &ed, ps, pr, 0.0, &[], true, &comp, &|_| true);
        let p_chk = diffraction_paths_checked(&occ, &ed, ps, pr, 0.0, &[], true, &|_| true);
        assert_eq!(p_uni.len(), 4, "薄板 4 条边界棱在 unified 中必须全部保留");
        assert_eq!(p_chk.len(), 4);
        // 翻转顶点与绕序后 UTD 幅值仍严格一致
        let m_rev = permute_mesh(&m, &[3, 2, 1, 0], true, true);
        let occ_r = Occluder::new(&m_rev);
        let ed_r = extract_edges(&m_rev, 1.0);
        let comp_r = triangle_components(&m_rev);
        let p_rev = diffraction_paths_unified(&occ_r, &ed_r, ps, pr, 0.0, &[], true, &comp_r, &|_| true);
        assert_eq!(p_rev.len(), 4);
        let b0 = utd_mag_bands(&p_uni[0]);
        let b1 = utd_mag_bands(&p_rev[0]);
        for b in 0..6 {
            let db = 20.0 * (b0[b] / b1[b]).log10();
            assert!(db.abs() < 0.01, "薄板重排后频带 {b} 偏差 {db:.6} dB");
        }

        // 两块平行薄屏（x=0 与 x=0.8，高 z∈[-1, 1]）构成双薄屏障碍，应给出合法顶棱双衍射路径
        let mut two = MeshData::default();
        two.verts.extend_from_slice(&[
            [0.0, -3.0, -1.0], [0.0, 3.0, -1.0], [0.0, 3.0, 1.0], [0.0, -3.0, 1.0],
            [0.8, -3.0, -1.0], [0.8, 3.0, -1.0], [0.8, 3.0, 1.0], [0.8, -3.0, 1.0],
        ]);
        two.faces.extend([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]]);
        two.mats = vec!["s".into(); 4];
        two.patches = vec![0, 0, 1, 1];
        let occ2 = Occluder::new(&two);
        let ed2 = extract_edges(&two, 1.0);
        let comp2 = triangle_components(&two);
        let dbl2 = diffraction_paths_double(&occ2, &ed2, [-2.0, 0.0, 0.0], [2.8, 0.0, 0.0], 0.001, 1.0, &[], &comp2);
        assert!(dbl2.iter().any(|x| (x.2[0] - 0.0).abs() < 1e-6 && (x.3[0] - 0.8).abs() < 1e-6
                                 && (x.2[2] - 1.0).abs() < 1e-6 && (x.3[2] - 1.0).abs() < 1e-6),
                "双平行薄屏顶棱应给出合法前→后双衍射路径");
    }

    /// 构造一个**非凸闭合 U 形实体**（沿 z∈[0,1] 拉伸的 8 顶点 U 形多边形，闭合 2-流形）。
    /// 内凹槽底壁位于 x=0.5, y∈[0.5,3.5]，真外法向为 (+1,0,0)；而整体质心在 x≈1.8 > 0.5，
    /// 若用组件质心逐面翻法向会把该内凹壁误翻为 (-1,0,0)！
    fn closed_u_prism() -> MeshData {
        // 逆时针 2D 轮廓（8 顶点）
        let poly: [[f64; 2]; 8] = [
            [0.0, 0.0], [4.0, 0.0], [4.0, 0.5], [0.5, 0.5],
            [0.5, 3.5], [4.0, 3.5], [4.0, 4.0], [0.0, 4.0],
        ];
        let mut m = MeshData::default();
        for &[x, y] in &poly { m.verts.push([x, y, 0.0]); } // 0..8 底面
        for &[x, y] in &poly { m.verts.push([x, y, 1.0]); } // 8..16 顶面
        let mut push_tri = |a: u32, b: u32, c: u32| {
            m.faces.push([a, b, c]);
            m.mats.push("u".into());
            m.patches.push(0);
        };
        // 顶面（z=1，+z 法向）：拆成背杆 [0,3,4,7]、下臂 [0,1,2,3]、上臂 [4,5,6,7] 三个凸四边形
        // 注意 [0,3] 和 [4,7] 为内部对角线，共享顶点，确保闭合 2-流形
        for &(a, b, c) in &[
            (0u32, 3, 4), (0, 4, 7),
            (0, 1, 2), (0, 2, 3),
            (4, 5, 6), (4, 6, 7),
        ] {
            push_tri(a + 8, b + 8, c + 8); // 顶面 (+z)
            push_tri(a, c, b);             // 底面 (-z)
        }
        // 8 个侧面
        for i in 0..8u32 {
            let j = (i + 1) % 8;
            push_tri(i, j, j + 8);
            push_tri(i, j + 8, i + 8);
        }
        m
    }

    /// 回归 5：非凸闭合 U 形体经边邻接绕向一致化 + 有向体积整体定向后，
    /// 内凹槽壁法向精确朝向空腔 (+1,0,0)、两内凹竖棱精确判为凹楔 (convex=false, n=0.5)，
    /// 且在随机翻单面绕序与重排顶点后完全不变。
    #[test]
    fn nonconvex_closed_u_solid_concave_wedges_and_mixed_winding() {
        let mut base = closed_u_prism();
        // 故意把一半三角形翻成相反绕序（模拟脏 OBJ），验证邻接一致化 + 有向体积恢复精确外法向
        for (idx, f) in base.faces.iter_mut().enumerate() {
            if idx % 2 == 1 { f.swap(1, 2); }
        }
        let n = base.verts.len();
        for (perm, rev_f, flip_w) in [
            ((0..n).collect::<Vec<_>>(), false, false),
            ((0..n).rev().collect::<Vec<_>>(), true, true),
        ] {
            let m = permute_mesh(&base, &perm, rev_f, flip_w);
            let ed = extract_edges(&m, 20.0);
            // 找内凹竖棱 (0.5, 0.5, z) 与 (0.5, 3.5, z)
            let is_vert_at = |e: &Edge, x: f64, y: f64| {
                e.dir[2].abs() > 0.99
                    && (e.a[0] - x).abs() < 1e-9
                    && (e.a[1] - y).abs() < 1e-9
            };
            let concave_lo = ed.iter().find(|e| is_vert_at(e, 0.5, 0.5)).expect("应提取到下内凹竖棱");
            let concave_hi = ed.iter().find(|e| is_vert_at(e, 0.5, 3.5)).expect("应提取到上内凹竖棱");
            for (label, ce, want_n_y) in [("下凹棱", concave_lo, 1.0f64), ("上凹棱", concave_hi, -1.0f64)] {
                assert!(!ce.boundary && !ce.convex, "{label} 必须判为凹楔 (convex=false)");
                assert!((ce.wedge_n - 0.5).abs() < 1e-9, "{label} 凹 90° 楔 n 必须为 0.5，实际 {}", ce.wedge_n);
                // 两相邻面法向必为 (+1,0,0) 与 (0, ±1, 0)（均朝向内凹空腔）
                let has_x = (ce.n1[0] - 1.0).abs() < 1e-9 || (ce.n2[0] - 1.0).abs() < 1e-9;
                let has_y = (ce.n1[1] - want_n_y).abs() < 1e-9 || (ce.n2[1] - want_n_y).abs() < 1e-9;
                assert!(has_x && has_y, "{label} 法向未朝向空腔: n1={:?} n2={:?}", ce.n1, ce.n2);
                let (t1, t2) = edge_frame(&m, ce);
                assert!(dot(t2, ce.n1) > 1.0 - 1e-12);
                // 空腔内点 (1.5, 2.0, 0.5) 必落在 [0, 90°] 自由扇区，实体内点 (0.2, 0.2, 0.5) 必被材料扇区拦截
                let q = [ce.a[0], ce.a[1], 0.5];
                let phi_in = edge_angle(sub([1.5, 2.0, 0.5], q), ce.dir, t1, t2);
                let phi_mat = edge_angle(sub([0.2, 0.2, 0.5], q), ce.dir, t1, t2);
                assert!(sanitize_wedge_phi(ce, phi_in).is_some(), "{label} 空腔点应合法，phi={:.1}°", phi_in.to_degrees());
                assert!(sanitize_wedge_phi(ce, phi_mat).is_none(), "{label} 实体内点应拒收，phi={:.1}°", phi_mat.to_degrees());
            }
            // 外凸竖棱 (0.0, 0.0, z) 仍须判为凸楔 (convex=true, n=1.5)
            let convex_outer = ed.iter().find(|e| is_vert_at(e, 0.0, 0.0)).expect("应提取到外凸竖棱");
            assert!(convex_outer.convex && (convex_outer.wedge_n - 1.5).abs() < 1e-9);
        }
    }

    /// 回归 6：开放折面（非闭合 L 形两墙）保留原始面法向，不因质心位置把内凹墙角误翻为凸楔。
    #[test]
    fn open_folded_surface_preserves_original_normals_concave_and_convex() {
        let make_open_l = |inward: bool| -> MeshData {
            // 两张垂直半墙交于 x=0, y=0, z∈[0, 2]：墙 A 沿 +x (y=0)，墙 B 沿 +y (x=0)
            let mut m = MeshData::default();
            m.verts = vec![
                [0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 0.0, 2.0], [0.0, 0.0, 2.0], // 0..4
                [0.0, 2.0, 0.0], [0.0, 2.0, 2.0],                                   // 4..6
            ];
            if inward {
                // 法向朝 (+x, +y) 房间内侧：墙 A 法向 (0,+1,0)，墙 B 法向 (+1,0,0) ⇒ 凹角 n=0.5
                m.faces = vec![[0, 3, 2], [0, 2, 1], [0, 4, 5], [0, 5, 3]];
            } else {
                // 法向朝 (-x, -y) 外侧：墙 A 法向 (0,-1,0)，墙 B 法向 (-1,0,0) ⇒ 凸角 n=1.5
                m.faces = vec![[0, 1, 2], [0, 2, 3], [0, 3, 5], [0, 5, 4]];
            }
            m.mats = vec!["w".into(); 4];
            m.patches = vec![0; 4];
            m
        };

        // 凹形开放折面（如无顶无底的 L 形内墙角）
        let m_conc = make_open_l(true);
        let n = m_conc.verts.len();
        for perm in [(0..n).collect::<Vec<_>>(), (0..n).rev().collect::<Vec<_>>()] {
            let m = permute_mesh(&m_conc, &perm, false, false);
            let ed = extract_edges(&m, 20.0);
            let fold = ed.iter().find(|e| !e.boundary).expect("应有 1 条折叠棱");
            assert!(!fold.convex, "开放凹折面必须保留原法向并判为凹楔");
            assert!((fold.wedge_n - 0.5).abs() < 1e-9, "开放凹 90° 折面 n 应为 0.5，实际 {}", fold.wedge_n);
            let has_pos_x = (fold.n1[0] - 1.0).abs() < 1e-9 || (fold.n2[0] - 1.0).abs() < 1e-9;
            let has_pos_y = (fold.n1[1] - 1.0).abs() < 1e-9 || (fold.n2[1] - 1.0).abs() < 1e-9;
            assert!(has_pos_x && has_pos_y, "开放凹折面原法向被误翻: n1={:?} n2={:?}", fold.n1, fold.n2);
        }

        // 凸形开放折面（外法向指向 (-x,-y)）
        let m_conv = make_open_l(false);
        let ed_conv = extract_edges(&m_conv, 20.0);
        let fold_conv = ed_conv.iter().find(|e| !e.boundary).expect("应有 1 条折叠棱");
        assert!(fold_conv.convex, "开放凸折面应判为凸楔");
        assert!((fold_conv.wedge_n - 1.5).abs() < 1e-9);
    }

    #[test]
    fn baffle_back_halfspace_diffracts_without_lit_flag_while_front_side_stays_quiet() {
        // 1 m x 1 m thin plate on x=0, y in [-0.5, 0.5], z in [0.52, 1.52] (RS2 1m geometry)
        let mut m = MeshData::default();
        m.verts = vec![
            [0.0, -0.5, 0.52], [0.0, 0.5, 0.52], [0.0, 0.5, 1.52], [0.0, -0.5, 1.52],
        ];
        m.faces = vec![[0, 1, 2], [0, 2, 3]];
        m.mats = vec!["mdf".into(); 2];
        m.patches = vec![0, 0];
        let occ = crate::geom::bvh::Occluder::new(&m);
        let ed = extract_edges_indexed(&m, 20.0, occ.bvh(), 1e-3);
        let comp = triangle_components(&m);
        let ok = |_: V3| true;

        // 1. Unblocked shadow behind plate (RS2 1m idx=11): src at x>0, rcv at x<0, direct ray misses plate
        let ps = [2.83, 2.83, 1.02];
        let pr_back = [-0.71, 0.71, 1.02];
        assert!(!occ.blocked_excluding(ps, pr_back, None, &[]), "direct ray should pass beside plate");
        let back_paths = diffraction_paths_unified(&occ, &ed, ps, pr_back, 0.0, &[], true, &comp, &ok);
        assert_eq!(back_paths.len(), 4, "back-half-space unblocked shadow must emit all 4 plate-edge diffraction paths");

        // 2. Lit/boundary on front side (same side x>0): require_shadow=true must stay empty (no double-count with Fresnel specular)
        let pr_front = [2.83, -2.83, 1.02];
        let front_paths = diffraction_paths_unified(&occ, &ed, ps, pr_front, 0.0, &[], true, &comp, &ok);
        assert!(front_paths.is_empty(), "same-side front reflection zone must remain gated when require_shadow=true");
    }
}
