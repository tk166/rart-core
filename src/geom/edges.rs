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
    // ⚠️ `[踩过]` 相邻面法向必须**统一朝外**，否则"凸/凹"判反（实测盒子 12 条边里有几条被判成凹）。
    // 做法：用网格质心定向（`dot(n, c_tri − centroid) > 0` ⇒ 朝外）。
    // 前提：**闭合且关于质心星形**（盒子/房间/我们所有场景都满足）；开放网格（薄屏）不走这条。
    let mc = {
        let mut acc = [0.0f64; 3];
        for v in &mesh.verts { acc = add(acc, *v) }
        mul(acc, 1.0 / mesh.verts.len().max(1) as f64)
    };
    let normal = |t: usize| -> V3 {
        let [a, b, c] = tri(t);
        let n = unit(cross(sub(b, a), sub(c, a)));
        let cen = mul(add(add(a, b), c), 1.0 / 3.0);
        if dot(n, sub(cen, mc)) < 0.0 { mul(n, -1.0) } else { n }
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
    mesh: &MeshData, p: V3, tol: f64, skip: (usize, usize), own_planes: &[(V3, f64)],
) -> Option<usize> {
    let n = mesh.num_triangles();
    for t in 0..n {
        if t == skip.0 || t == skip.1 { continue }
        if face_contains(mesh, t, p, tol, own_planes) { return Some(t) }
    }
    None
}

/// 同 [`point_on_other_face`]，但只遍历 `cand`（broad phase 给出的**父集**）。
///
/// 判定体与暴力版**逐字相同**——改的只是"扫哪些三角形"，所以结果不可能变。
fn point_on_other_face_cand(
    mesh: &MeshData, p: V3, tol: f64, skip: (usize, usize), own_planes: &[(V3, f64)],
    cand: &[u32],
) -> Option<usize> {
    for &t32 in cand {
        let t = t32 as usize;
        if t == skip.0 || t == skip.1 { continue }
        if face_contains(mesh, t, p, tol, own_planes) { return Some(t) }
    }
    None
}

/// 单个三角形的"点在其上"判定（`point_on_other_face` 的循环体，原样抽出）。
fn face_contains(mesh: &MeshData, t: usize, p: V3, tol: f64, own_planes: &[(V3, f64)]) -> bool {
    if t >= mesh.num_triangles() { return false }
    let [a, b, c] = mesh.tri(t);
    let e1 = sub(b, a);
    let e2 = sub(c, a);
    let nn = cross(e1, e2);
    let nl = norm(nn);
    if nl <= 1e-12 { return false }
    let nn = mul(nn, 1.0 / nl);
    let off = dot(nn, a);
    if own_planes.iter().any(|(pn, po)| dot(nn, *pn) > 1.0 - 1e-6 && (off - *po).abs() < tol * 10.0) {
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
    match &e.junction_cand {
        // 已预计算：只扫邻近三角形（父集，见 `Bvh::segment_candidates`）
        Some(cand) => point_on_other_face_cand(mesh, q, tol, skip, &own, cand).is_some(),
        None => point_on_other_face(mesh, q, tol, skip, &own).is_some(),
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
        let t1 = {
            let mid = mul(add(e.a, e.b), 0.5);
            let cen = {
                let [p0, p1, p2] = mesh.tri(e.t1);
                mul(add(add(p0, p1), p2), 1.0 / 3.0)
            };
            let d = sub(cen, mid);
            let proj = sub(d, mul(e.dir, dot(d, e.dir)));
            let ln = norm(proj);
            if ln > 1e-9 { mul(proj, 1.0 / ln) } else { unit(cross(e.n1, e.dir)) }
        };
        let t2 = cross(e.dir, t1);
        let ang = |v: V3| -> f64 {
            let proj = sub(v, mul(e.dir, dot(v, e.dir)));
            let a = dot(proj, t2).atan2(dot(proj, t1));
            if a < 0.0 { a + 2.0 * std::f64::consts::PI } else { a }
        };
        let sin2_of = |from: V3| -> f64 {
            let d = sub(from, q);
            let ln = norm(d).max(1e-12);
            let c = dot(d, e.dir) / ln;
            (1.0 - c * c).clamp(0.0, 1.0)
        };
        let sin2_beta0 = sin2_of(ps).max(sin2_of(pr));
        out.push(DiffPath {
            edge: i, point: q, s, r, length: s + r, excess,
            wedge_n: e.wedge_n, phi_s: ang(sub(ps, q)), phi_r: ang(sub(pr, q)),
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
        // 垂直边平面内的方位角参考 `t1` = **指向材料一侧**的几何方向。
        //
        // ⚠️ `[实测 bug 2026-12-12]` 原来用 `t1 = unit(cross(n1, dir))`——它**随三角形绕序翻转**。
        // 薄屏是双面的，物理结果必须与绕序无关；实测翻转绕序后 `|U|` 从 0.3196 变 0.2486（**2.2 dB**）。
        // 改用「棱中点 → 相邻三角形质心」在垂直于 `dir` 平面内的投影：
        // 质心与绕序无关 ⇒ 参考方向只由**几何**决定。
        let t1 = {
            let mid = mul(add(e.a, e.b), 0.5);
            let cen = {
                let [p0, p1, p2] = mesh.tri(e.t1);
                mul(add(add(p0, p1), p2), 1.0 / 3.0)
            };
            let d = sub(cen, mid);
            let proj = sub(d, mul(e.dir, dot(d, e.dir)));
            let ln = norm(proj);
            if ln > 1e-9 {
                mul(proj, 1.0 / ln)
            } else {
                unit(cross(e.n1, e.dir)) // 退化（质心落在棱上）时退回旧定义
            }
        };
        let t2 = cross(e.dir, t1);
        let ang = |v: V3| -> f64 {
            let proj = sub(v, mul(e.dir, dot(v, e.dir)));
            let a = dot(proj, t2).atan2(dot(proj, t1));
            if a < 0.0 { a + 2.0 * std::f64::consts::PI } else { a }
        };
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
            wedge_n: e.wedge_n, phi_s: ang(sub(ps, q)), phi_r: ang(sub(pr, q)),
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

    /// **规则 2**：物体不得遮住自己的棱（连通体排除），但**仍要遮住别人**。
    ///
    /// 前者若不做 ⇒ RS6 的顶棱全丢（箱体的另一半顶面三角挡住"棱→接收"）；
    /// 后者若做过头（把连通体也放进阴影门）⇒ 箱子看上去"不挡"，整条路径被当成受照区丢掉。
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
        let paths = diffraction_paths_unified(&occ, &ed, src, rcv, 0.001, &[], true, &comp, &|_| true);
        println!("统一口径路径 {} 条", paths.len());
        for p in &paths { println!("   t={:7.3} ms L={:.3} q=({:.2},{:.2},{:.2})",
                                   p.length / 343.0 * 1e3, p.length, p.point[0], p.point[1], p.point[2]); }
        assert!(paths.iter().any(|p| (p.point[2] - 0.72).abs() < 1e-6),
                "箱体顶棱必须给出路径（连通体排除生效）");
        // 阴影门仍然工作：把箱子挪走前，直达必须判"被挡"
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

/// **统一的一阶衍射路径搜索**（一场景无关的两集分离）。
///
/// # 两个排除集，各管一件事（这是本项目踩过两次的坑）
///
/// | 用途 | 排除集 | 为什么 |
/// |---|---|---|
/// | **阴影门**（"受照区不算衍射"）| `exclude_refl`（镜像链用到的反射面）| 镜像点位于反射面另一侧，不排除就整条被判"被挡" |
/// | **衍射段可见性** | `exclude_refl` ∪ **棱所属连通体** | 物体不能遮住自己的棱（箱体的另一半顶面三角会挡住"棱→接收"）|
///
/// ⛔ **绝不能把连通体也放进阴影门**：那样箱子看上去"不挡"，`require_shadow` 的判据就反过来，
/// 整条路径被当成受照区丢掉（`EVAL06 §`/`RS6` 就是这么翻的车）。
///
/// `comp` 由 [`triangle_components`] 预先算好（一次，全网格）。
#[allow(clippy::too_many_arguments)]
pub fn diffraction_paths_unified(
    occ: &crate::geom::bvh::Occluder<'_>, edges: &[Edge], ps: V3, pr: V3,
    min_excess: f64, exclude_refl: &[u32], require_shadow: bool, comp: &[u32],
    check: &dyn Fn(V3) -> bool,
) -> Vec<DiffPath> {
    let mesh = occ.mesh;
    let direct = norm(sub(pr, ps));
    if require_shadow && !occ.blocked_excluding(ps, pr, None, exclude_refl) {
        return Vec::new();
    }
    let mut out = Vec::new();
    for (i, e) in edges.iter().enumerate() {
        let q = fermat_point(e, ps, pr);
        let s = norm(sub(ps, q));
        let r = norm(sub(q, pr));
        if s < 1e-9 || r < 1e-9 { continue }
        // ⛔ **三角不等式**：任何路径的总长度不可能短于源-收直线距离。
        //    `[实测 2026-12-14]` 放进"反射链 + 衍射"后，出现 L=5.8836 m 的路径（直达 6.027 m）——
        //    物理上不可能，说明该链的展开点落在了不该落的位置（`p` 不在 `img→q` 之间这类退化）。
        //    这是一条**与场景无关**的硬不变量，用 1 mm 容差兜住数值误差。
        if s + r < direct - 1e-3 { continue }
        let excess = s + r - direct;
        if excess < min_excess { continue }
        if is_junction_at(mesh, e, q, 1e-3) { continue }
        // ⛔ **反射链可行性**（含"反射点必须严格在面内"）——漏掉这一步，退化反射会回来：
        //    "把接收点镜像到薄屏自己的平面" ⇒ 反射点 == 衍射点 ⇒ 同一条路径算两遍、异相抵消
        //    （实测 RS5：18.22 ms 从 −3.9 dB 掉到 −48 dB）。
        if !check(q) { continue }
        let skip = if e.boundary { Some((e.t1, e.t1)) } else { Some((e.t1, e.t2)) };
        let mut vis_ex: Vec<u32> = exclude_refl.to_vec();
        if e.t1 < comp.len() {
            vis_ex.extend_from_slice(&component_tris(comp, comp[e.t1]));
        } else {
            vis_ex.push(e.t1 as u32);
        }
        if occ.blocked_excluding(ps, q, skip, &vis_ex) || occ.blocked_excluding(q, pr, skip, &vis_ex) { continue }
        // 楔形方位角参考（与 `diffraction_paths_self` 同口径，见那里的注释）
        let t1 = {
            let mid = mul(add(e.a, e.b), 0.5);
            let [p0, p1, p2] = mesh.tri(e.t1);
            let cen = mul(add(add(p0, p1), p2), 1.0 / 3.0);
            let d = sub(cen, mid);
            let proj = sub(d, mul(e.dir, dot(d, e.dir)));
            let ln = norm(proj);
            if ln > 1e-9 { mul(proj, 1.0 / ln) } else { unit(cross(e.n1, e.dir)) }
        };
        let t2 = cross(e.dir, t1);
        let ang = |v: V3| -> f64 {
            let proj = sub(v, mul(e.dir, dot(v, e.dir)));
            let a = dot(proj, t2).atan2(dot(proj, t1));
            if a < 0.0 { a + 2.0 * std::f64::consts::PI } else { a }
        };
        let sin2_of = |from: V3| -> f64 {
            let d = sub(from, q);
            let ln = norm(d).max(1e-12);
            let c = dot(d, e.dir) / ln;
            (1.0 - c * c).clamp(0.0, 1.0)
        };
        out.push(DiffPath {
            edge: i, point: q, s, r, length: s + r, excess,
            wedge_n: e.wedge_n, phi_s: ang(sub(ps, q)), phi_r: ang(sub(pr, q)),
            sin2_beta0: sin2_of(ps).max(sin2_of(pr)),
        });
    }
    out.sort_by(|a, b| a.excess.total_cmp(&b.excess));
    out
}

/// 棱的**平面内方位参考**（`t1` 指向材料侧、`t2 = dir × t1`），以及把方向投影后取极角。
///
/// `[为什么必须统一]` UTD 的 `term()` 里同时用 `φ−φ'` 与 `φ+φ'`，**对整体平移不为零**
/// ⇒ 两条棱的 `φ=0` 参考必须各自取"面 0"，不能随便挑一个坐标轴。
///
/// `[口径来源]` 与 `diffraction_paths_self` 内联的那段**逐位一致**：
/// `t1` = 「棱中点 → 相邻三角形(t1)质心」在垂直于棱平面内的投影（与绕序无关）。
/// 双重衍射必须复用同一函数，否则单棱对、双棱错（`EVAL13 §4.2` 就是这个坑）。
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
    let t2 = cross(e.dir, t1);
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
    (edge_angle(sub(from, e_mid(e)), e.dir, t1, t2),
     edge_angle(sub(to, e_mid(e)), e.dir, t1, t2))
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
/// # 为什么需要（`EVAL12 §6`）
///
/// 一阶衍射只绕**一条**棱。穿过**开口**（缝隙、门洞、走廊拐角）需要绕**两条**棱：
/// 进缝一次、出缝一次。实测 BRAS RS6 的三条到达（19.09 / 19.39 / 19.68 ms = 6.55–6.75 m）
/// 用全部 1428 条棱做一阶衍射**一条都算不出来**（落在 6.30–6.90 的是 0 条），
/// 但"缝棱→缝棱"的组合**正好**给出 6.40–6.85 m。
///
/// ⇒ 这不是新物理：UTD 本来可以级联，只是此前只实现了一阶。
///
/// # 算法（标准做法：交替求 Fermat 驻定点，两轮足够）
/// ```text
/// q2 ← fermat(e2, ps, pr)          // 先忽略 e1
/// 重复 2 次： q1 ← fermat(e1, ps, q2);  q2 ← fermat(e2, q1, pr)
/// ```
///
/// # 剪枝（必须，否则 O(E²) 爆炸）
/// `max_pair_dist`：两棱的最近点距超过它就不考虑（腔体/门洞的尺度量级）。
/// 这不是拟合参数——它只影响性能与"哪些组合值得算"，`0` 表示关闭整个功能。
#[allow(clippy::too_many_arguments)]
pub fn diffraction_paths_double(
    occ: &crate::geom::bvh::Occluder<'_>, edges: &[Edge], ps: V3, pr: V3,
    min_excess: f64, max_pair_dist: f64, exclude: &[u32], comp: &[u32],
) -> Vec<(usize, usize, V3, V3, f64)> {
    let mesh = occ.mesh;
    if max_pair_dist <= 0.0 { return Vec::new() }
    let direct = norm(sub(pr, ps));
    let mut out = Vec::new();
    // 预筛：两棱 AABB 最近距离 ≤ max_pair_dist
    let n = edges.len();
    for i in 0..n {
        let e1 = &edges[i];
        let (a1, b1) = (e1.a, e1.b);
        for j in i..n {
            let e2 = &edges[j];
            // 粗距离（四对角取最小，足够做剪枝）
            let dmin = [
                norm(sub(a1, e2.a)), norm(sub(a1, e2.b)),
                norm(sub(b1, e2.a)), norm(sub(b1, e2.b)),
            ].into_iter().fold(f64::INFINITY, f64::min);
            if dmin > max_pair_dist { continue }
            // 交替求 Fermat
            let mut q2 = fermat_point(e2, ps, pr);
            let mut q1 = fermat_point(e1, ps, q2);
            for _ in 0..2 {
                q2 = fermat_point(e2, q1, pr);
                q1 = fermat_point(e1, ps, q2);
            }
            let l1 = norm(sub(q1, ps));
            let l2 = norm(sub(q2, q1));
            let l3 = norm(sub(pr, q2));
            if l1 < 1e-9 || l2 < 1e-9 || l3 < 1e-9 { continue }
            let total_len = l1 + l2 + l3;
            if total_len - direct < min_excess { continue }
            if total_len < direct - 1e-3 { continue }              // 三角不等式
            if is_junction_at(mesh, e1, q1, 1e-3) || is_junction_at(mesh, e2, q2, 1e-3) { continue }
            // ⛔ **级联 UTD 的退化条件**（`EVAL13 §7`，实测确认）：
            // 若"棱1 → 棱2"的方向**落在棱1的某个面平面内**（缝的两片共面、厚屏的两条顶棱由顶面相连，
            // 都是这种情形），则单棱 UTD 在该方向的两项**精确抵消**（`|D| ≈ 1e-17`），
            // 级联乘积恒为 0。**不是归一化问题，无法靠系数修**——需要 uniform double coefficient
            // （双 Fresnel 积分，见 IEEE TAP 1991 doi:10.1109/8.64428 / TAP 2005 doi:10.1109/tap.2004.841289）。
            // 这类对直接跳过并计数，避免"加了 725 条路径却全是零"这种假象。
            let deg1 = degenerate_along_face(mesh, e1, q1, q2);
            let deg2 = degenerate_along_face(mesh, e2, q2, q1);
            if deg1 || deg2 {
                continue
            }
            // 三段可见性（各段排除所属连通体）
            let vis = |e: &Edge| -> Vec<u32> {
                let mut v = exclude.to_vec();
                if let Some(&cid) = comp.get(e.t1) { v.extend_from_slice(&component_tris(comp, cid)) }
                v
            };
            let v1 = vis(e1);
            let v2 = vis(e2);
            if occ.blocked_excluding(ps, q1, None, &v1) { continue }
            if occ.blocked_excluding(q1, q2, None, &v2) { continue }
            if occ.blocked_excluding(pr, q2, None, &v2) { continue }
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
    point_on_other_face(mesh, q, tol, skip, &own)
}

/// 走候选表的 junction 判定。
pub fn junction_with_candidates(e: &Edge, mesh: &MeshData, q: V3, tol: f64) -> Option<usize> {
    let skip = if e.boundary { (e.t1, e.t1) } else { (e.t1, e.t2) };
    let own = own_planes(mesh, e);
    match &e.junction_cand {
        Some(c) => point_on_other_face_cand(mesh, q, tol, skip, &own, c),
        None => point_on_other_face(mesh, q, tol, skip, &own),
    }
}
