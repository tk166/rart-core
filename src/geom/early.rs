//! N3：一阶平面反射（镜像源 + 平面组包含 + 遮挡），`PLAN17 §2.2`。
//!
//! # 算法
//!
//! 对每个**平面组** `G`（法向 `n̂`、偏移 `d`、由若干共面三角形组成的区域、材质）：
//!
//! ```text
//! ① 源镜像  s′ = s − 2(n̂·s + d)·n̂
//! ② 反射点  x = 线段 (s′ → r) ∩ 平面
//! ③ 判据    x ∈ G（点在组内某个三角形里）  且  线段 (s→x) 与 (x→r) 都不被遮挡
//! ④ 特性    τ = (|s−x| + |x−r|)/c；d̂ = (r−x)/|r−x|；g = 1/√(|s−x|·|x−r|)
//! ```
//!
//! **"点在组内"用三角形并集判，不先做多边形并集**：平面组本质是一堆共面三角形，
//! 点落在其中任意一个里就是落在组内；这比 `csg` 那套 2D 布尔并集便宜，而且非凸组也天然正确。
//!
//! # 为什么"组"而不是"三角形"
//!
//! 用三角形当反射面会在拼缝处**重复计数**（一阶反射点在两个三角形的公共边上时两侧都命中），
//! 而且同一块墙上的两个三角形法向有 1e−16 级差异，会让延迟出现伪双峰。

use crate::geom::obj::MeshData;

use std::collections::{BTreeMap, HashMap};

/// 一个反射平面组。
#[derive(Debug, Clone)]
pub struct PlaneGroup {
    /// 单位法向（面积加权平均）
    pub normal: [f64; 3],
    /// 平面偏移，口径是 **`n̂·x = offset`**（面积加权平均）。
    ///
    /// ⚠️ 与 `n̂·x + d = 0` 的 `d` 差一个负号。`[踩过]` 两种口径混用会让一半墙面的
    /// 镜像源跑到墙外、反射点落到组外（实测只剩 3/6 个面出解）。
    pub offset: f64,
    /// 组内三角形（索引到 `MeshData.faces`）
    pub tris: Vec<u32>,
    pub area: f64,
    /// 面积占比最大的材质（`Mat_` 之后那截的名字）
    pub material: String,
}

/// 一条一阶反射（taps 的一条）。
#[derive(Debug, Clone)]
pub struct EarlyTap {
    /// 单程延迟（秒）：`(|s−x| + |x−r|)/c`
    pub delay: f64,
    /// 到达方向（单位矢量，从反射点指向听点）—— 给 HRTF 用
    pub direction: [f64; 3],
    /// `1/√(d1·d2)`：**面元/扩散口径**的几何扩展因子。
    ///
    /// ⚠️ **不要用它算镜面能量**：镜面反射是镜像源，到听点的距离就是 `d1+d2`，
    /// 所以振幅因子是 `1/(d1+d2)`（见 `image_gain`）。两者在 `d1=1, d2=9` 时差 **10.46 dB**。
    /// 保留这个字段是为了将来做"面元扩散反射"。
    pub spread_gain: f64,
    /// `1/(d1+d2)`：**镜像源口径**的振幅因子（`|P| = ωQ/(4π(d1+d2))·|R|`）。
    pub image_gain: f64,
    pub d1: f64,
    pub d2: f64,
    /// 反射点
    pub point: [f64; 3],
    /// 平面组下标
    pub group: usize,
    /// **入射角**（弧度，从面法向量起；0 = 正入射，π/2 = 掠入射）
    ///
    /// 必须随 tap 一起走：`α_rand` 是扩散场口径，用到镜面路径上会系统偏（见
    /// `sacore::absorption` 的实测表：掠入射处反射会强 4~10 dB）。
    pub incidence: f64,
    /// 反射面材质（`Mat_` 之后那截；按**反射点所在三角形**取，不按平面组归并）
    pub material: String,
    /// ⭐ **逐跳记录**：`(平面组, 入射角)`，按「源 → 听」顺序。
    /// 一阶时长度为 1；多阶由 [`image_sources`] 填充。逐带反射要按它连乘。
    #[doc(hidden)]
    pub path: Vec<(u32, f64)>,
    /// 阶数（`path.len()` 的便捷副本，用于剪枝与统计）
    #[doc(hidden)]
    pub order: u8,
    /// **反射点到该面边界的距离（m）**；`0` = 落在面内。
    ///
    /// 有限反射面的 **Fresnel 区修正**要用它：`v = √(2/λ(1/d₁+1/d₂))·gap`，
    /// 振幅按 `|F(v)|/√2` 衰减（`gap=0` ⇒ 0.5 ⇒ −6.02 dB）。
    /// 由使用方填充（`image_sources` 内部保持 0）。
    #[doc(hidden)]
    pub edge_gap_m: f64,
}

impl Default for EarlyTap {
    fn default() -> Self {
        Self {
            delay: 0.0, direction: [1.0, 0.0, 0.0], spread_gain: 0.0, image_gain: 0.0,
            d1: 0.0, d2: 0.0, point: [0.0; 3], group: 0, incidence: 0.0,
            material: String::new(), path: Vec::new(), order: 1, edge_gap_m: 0.0,
        }
    }
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }
fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] }
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn norm(a: [f64; 3]) -> f64 { dot(a, a).sqrt() }
fn scale(a: [f64; 3], k: f64) -> [f64; 3] { [a[0] * k, a[1] * k, a[2] * k] }

/// 把网格按**共面**分组（角度容差 `angle_deg`、偏移容差 `offset_m`）。
///
/// 与 `crate::geom::csg` 的平面分组同一个判据（对照**组代表**判偏移，避免链式漂移），
/// 但这里不做布尔并集，只留三角形列表。
pub fn plane_groups(m: &MeshData, angle_deg: f64, offset_m: f64) -> Vec<PlaneGroup> {
    let n = m.num_triangles();
    let mut nrm = vec![[0.0; 3]; n];
    let mut area = vec![0.0; n];
    let mut off = vec![0.0; n];
    let mut ok = vec![false; n];
    for t in 0..n {
        let [a, b, c] = m.tri(t);
        let cr = cross(sub(b, a), sub(c, a));
        let l = norm(cr);
        if l <= 1e-12 { continue }
        ok[t] = true;
        nrm[t] = scale(cr, 1.0 / l);
        area[t] = 0.5 * l;
        let cen = [(a[0] + b[0] + c[0]) / 3.0, (a[1] + b[1] + c[1]) / 3.0, (a[2] + b[2] + c[2]) / 3.0];
        off[t] = dot(nrm[t], cen);
    }
    let cos_tol = angle_deg.to_radians().cos();
    let mut parent: Vec<usize> = (0..n).collect();
    fn find(p: &mut Vec<usize>, x: usize) -> usize {
        let mut r = x;
        while p[r] != r { r = p[r] }
        let mut c = x;
        while p[c] != c { let nx = p[c]; p[c] = r; c = nx }
        r
    }
    for i in 0..n {
        if !ok[i] { continue }
        for j in (i + 1)..n {
            if !ok[j] { continue }
            // ⚠️ `[2026-12-14 修]` 这里原来用 `dot(..).abs() < cos_tol` ⇒ **反向平行的两面会被当成同一平面**。
            // 合并还要 `offset` 相等才成立，而 `offset = n·cen` 对反向法向会变号 ⇒
            // 两块反面平行、且**平面过原点**时（`o` 与 `−o` 相等）就会合并；合并后面积加权法向 ≈ 0，
            // 整组被丢掉。实测症状：RS2/RS3/RS4 那类**以原点为中心的薄板**（25 mm 厚）**一条反射都没有**
            // （`sim-rs` 报“一阶反射 0 条”）；把背板删掉就正常 ⇒ 不是遮挡，是分组。
            // 正确的物理：一面朝这面、一面朝那面是**两个不同的反射面**，不许合并。
            if dot(nrm[i], nrm[j]) < cos_tol { continue }
            let (ri, rj) = (find(&mut parent, i), find(&mut parent, j));
            if ri == rj { continue }
            if (off[i] - off[ri]).abs() > offset_m
                || (off[j] - off[rj]).abs() > offset_m
                || (off[ri] - off[rj]).abs() > offset_m { continue }
            parent[rj] = ri;
        }
    }
    let mut buckets: BTreeMap<usize, Vec<u32>> = BTreeMap::new();
    for t in 0..n {
        if !ok[t] { continue }
        let r = find(&mut parent, t);
        buckets.entry(r).or_default().push(t as u32);
    }
    let mut out = Vec::new();
    for (_, tris) in buckets {
        let mut nsum = [0.0; 3];
        let mut asum = 0.0;
        let mut osum = 0.0;
        let mut mat_area: BTreeMap<String, f64> = BTreeMap::new();
        for &t in &tris {
            let t = t as usize;
            nsum = [nsum[0] + nrm[t][0] * area[t], nsum[1] + nrm[t][1] * area[t], nsum[2] + nrm[t][2] * area[t]];
            asum += area[t];
            osum += off[t] * area[t];
            let base = m.mats[t].rsplit("_Mat_").next().unwrap_or(&m.mats[t]).trim().to_string();
            *mat_area.entry(base).or_insert(0.0) += area[t];
        }
        let l = norm(nsum);
        if l <= 1e-12 { continue }
        let material = mat_area.into_iter().max_by(|a, b| a.1.total_cmp(&b.1)).map(|x| x.0).unwrap_or_default();
        out.push(PlaneGroup {
            normal: scale(nsum, 1.0 / l),
            offset: osum / asum,
            tris,
            area: asum,
            material,
        });
    }
    out
}

/// Möller–Trumbore：射线与三角形求交，返回 `t`（`t > tmin`）。
fn ray_tri(o: [f64; 3], d: [f64; 3], tri: [[f64; 3]; 3], tmin: f64) -> Option<f64> {
    let e1 = sub(tri[1], tri[0]);
    let e2 = sub(tri[2], tri[0]);
    let pv = cross(d, e2);
    let det = dot(e1, pv);
    if det.abs() < 1e-12 { return None }
    let inv = 1.0 / det;
    let tv = sub(o, tri[0]);
    let u = dot(tv, pv) * inv;
    if !(0.0..=1.0).contains(&u) { return None }
    let qv = cross(tv, e1);
    let v = dot(d, qv) * inv;
    if v < 0.0 || u + v > 1.0 { return None }
    let t = dot(e2, qv) * inv;
    if t > tmin { Some(t) } else { None }
}

#[cfg(test)]
fn tri_array(m: &MeshData) -> Vec<[[f64; 3]; 3]> {
    (0..m.num_triangles()).map(|t| m.tri(t)).collect()
}

/// 最近命中：`(t, 三角形下标)`。
pub fn nearest_hit(tris: &[[[f64; 3]; 3]], o: [f64; 3], d: [f64; 3], tmax: f64) -> Option<(f64, usize)> {
    let mut best: Option<(f64, usize)> = None;
    for (i, &tri) in tris.iter().enumerate() {
        if let Some(t) = ray_tri(o, d, tri, 1e-9) {
            if t <= tmax && best.map_or(true, |b| t < b.0) { best = Some((t, i)) }
        }
    }
    best
}

/// 点是否在平面组内（含 `tol` 的贴边容差）。
pub fn point_in_group(m: &MeshData, g: &PlaneGroup, p: [f64; 3], tol: f64) -> bool {
    point_in_group_tri(m, g, p, tol).is_some()
}

/// 点落在组内哪个三角形（`None` = 不在组内）。
///
/// 为什么需要它：材质必须按**反射点所在的那个三角形**取。按平面组归并（取面积最大材质）
/// 会把混材质的墙整体带偏——CR4 的墙有 8 种材质。
pub fn point_in_group_tri(m: &MeshData, g: &PlaneGroup, p: [f64; 3], tol: f64) -> Option<u32> {
    for &ti in &g.tris {
        let tri = m.tri(ti as usize);
        // 投影到平面内判重心坐标（这里直接用 3D 三角形 + 容差）
        let e1 = sub(tri[1], tri[0]);
        let e2 = sub(tri[2], tri[0]);
        let n = cross(e1, e2);
        let nl = norm(n);
        if nl <= 1e-12 { continue }
        let n = scale(n, 1.0 / nl);
        let dist = dot(sub(p, tri[0]), n).abs();
        if dist > tol * 10.0 { continue }
        // 用面积法判内部（对退化三角形稳健）
        let a_total = nl * 0.5;
        let a1 = norm(cross(sub(tri[1], p), sub(tri[2], p))) * 0.5;
        let a2 = norm(cross(sub(tri[2], p), sub(tri[0], p))) * 0.5;
        let a3 = norm(cross(sub(tri[0], p), sub(tri[1], p))) * 0.5;
        let slack = tol * (norm(e1) + norm(e2)) * 0.5;
        if (a1 + a2 + a3) <= a_total + slack { return Some(ti) }
    }
    None
}

/// **严格内部**：点 `p` 落在平面组内，且离该组**边界**至少 `margin` 米。
///
/// # 为什么需要（`[实测 RS5，2026-12-14]`）
///
/// `point_in_group_tri` 只判"点在某个三角形内（含边界）"。用镜像链做**衍射**时，
/// 若把接收点镜像到**薄屏自己的平面**，回推的"反射点"会**正好落在屏的顶棱上**——
/// 于是出现一条"反射段长度为 0"的退化路径：路程与直射衍射完全相同、但 `φr` 从自由侧
/// 翻到材料侧，UTD 支路变号。实测后果（RS5 LS1_MP1）：
///
/// | 路径 | L | φs | φr | 18.22 ms 处幅度 |
/// |---|---|---|---|---|
/// | 直射衍射 | 6.2500 | 285.48° | 74.64° | −3.9 dB（相对峰）|
/// | + 屏平面镜像 | 6.2500 | 285.48° | **285.36°** | **−48.1 dB**（相干抵消）|
///
/// ⇒ 一通"多算了 20 条路径"的假象，本质是**同一条路径被算了两次且异相**。
/// 物理上"在反射面的边缘上做反射"没有意义 ⇒ 反射点必须落在**严格内部**。
pub fn strict_inside_group(
    m: &MeshData, g: &PlaneGroup, p: [f64; 3], tol: f64, margin: f64,
) -> bool {
    if point_in_group_tri(m, g, p, tol).is_none() { return false }
    if margin <= 0.0 { return true }
    // 组的**边界边**：只属于本组一个三角形的边
    let mut seen: Vec<(u32, u32, usize)> = Vec::new();
    for &ti in &g.tris {
        let t = m.faces[ti as usize];
        for k in 0..3 {
            let (a, b) = (t[k], t[(k + 1) % 3]);
            let key = (a.min(b), a.max(b));
            if let Some(e) = seen.iter_mut().find(|e| (e.0, e.1) == key) {
                e.2 += 1;
            } else {
                seen.push((key.0, key.1, 1));
            }
        }
    }
    let mut best = f64::INFINITY;
    for (a, b, cnt) in seen {
        if cnt != 1 { continue }
        let (pa, pb) = (m.verts[a as usize], m.verts[b as usize]);
        best = best.min(dist_point_seg(p, pa, pb));
    }
    best > margin
}

/// 点到线段距离。
fn dist_point_seg(p: [f64; 3], a: [f64; 3], b: [f64; 3]) -> f64 {
    let ab = sub(b, a);
    let l2 = dot(ab, ab);
    if l2 <= 1e-18 { return norm(sub(p, a)) }
    let t = (dot(sub(p, a), ab) / l2).clamp(0.0, 1.0);
    let q = [a[0] + ab[0] * t, a[1] + ab[1] * t, a[2] + ab[2] * t];
    norm(sub(p, q))
}

/// 平面组允许反射的法向侧策略（由闭合体拓扑与空气参考点共同决定，不假设网格绕向）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FaceSidePolicy {
    /// 仅允许 `g.normal` 正侧（`dot(n, p) - offset > 0`），拒绝负侧背向反射。
    FrontOnly,
    /// 仅允许 `g.normal` 负侧（`dot(n, p) - offset < 0`），拒绝正侧背向反射
    /// （如法向朝内的闭合实体外表面，或法向朝外的闭合房间内表面）。
    BackOnly,
    /// 双面均允许反射（如开放零厚度单层薄板、闭合房间内部的单层隔板）。
    DoubleSided,
}

impl FaceSidePolicy {
    /// 给定点到平面的带符号距离 `signed_dist = dot(g.normal, p) - g.offset`，
    /// 判断该侧是否允许反射（恰好落在平面上 `|signed_dist| <= 1e-9` 一律不允许）。
    pub fn allows_signed_dist(self, signed_dist: f64) -> bool {
        match self {
            FaceSidePolicy::FrontOnly => signed_dist > 1e-9,
            FaceSidePolicy::BackOnly => signed_dist < -1e-9,
            FaceSidePolicy::DoubleSided => signed_dist.abs() > 1e-9,
        }
    }

    /// 给定带符号距离 `signed_dist = dot(g.normal, p) - g.offset`，
    /// 判断该点是否位于被拒绝的背向侧（返回 `true` 表示必须拒绝）。
    pub fn rejects_signed_dist(self, signed_dist: f64) -> bool {
        !self.allows_signed_dist(signed_dist)
    }

    /// 该平面组是否为单面（即会拒绝其中一侧的背向反射）。
    pub fn is_one_sided(self) -> bool {
        !matches!(self, FaceSidePolicy::DoubleSided)
    }
}

/// 5 条互不共面、非轴对齐的探测射线方向，用于与绕向无关的闭合壳内外奇偶判定。
const PARITY_DIRS: [[f64; 3]; 5] = [
    [0.3713906763541037,  0.5570860145311556,  0.7427813527082074],
    [0.8017837257372732, -0.2672612419124244,  0.5345224838248488],
    [-0.2182178902359924, 0.8728715609439696, -0.4364357804719848],
    [-0.6882472016116853,-0.4588314677411235, -0.5620685479828763],
    [0.2672612419124244, -0.8017837257372732,  0.5345224838248488],
];

#[derive(Debug, Clone)]
struct MeshComp {
    tris: Vec<usize>,
    bmin: [f64; 3],
    bmax: [f64; 3],
    closed: bool,
    nonmanifold_edges: usize,
    ref_inside: Option<bool>,
}

#[derive(Debug, Clone)]
pub struct SideAnalyzer {
    ref_point: [f64; 3],
    comp_of_tri: Vec<usize>,
    group_policies: Vec<FaceSidePolicy>,
    /// 当某个平面组跨多个连通体且策略不一致时，按 `(gi, cid)` 记录细粒度策略。
    per_group_comp: HashMap<(usize, usize), FaceSidePolicy>,
}

fn quantize_pos(p: [f64; 3]) -> [i64; 3] {
    [
        (p[0] * 1e5).round() as i64,
        (p[1] * 1e5).round() as i64,
        (p[2] * 1e5).round() as i64,
    ]
}

fn in_aabb(p: [f64; 3], bmin: [f64; 3], bmax: [f64; 3]) -> bool {
    p[0] >= bmin[0] - 1e-9 && p[0] <= bmax[0] + 1e-9
        && p[1] >= bmin[1] - 1e-9 && p[1] <= bmax[1] + 1e-9
        && p[2] >= bmin[2] - 1e-9 && p[2] <= bmax[2] + 1e-9
}

/// 奇偶计数专用 Möller–Trumbore：区分“严格内部命中”与“擦边/擦顶”，完全不依赖三角形绕向。
enum ParityHit {
    Miss,
    Clean,
    Grazing,
}

fn ray_tri_parity(o: [f64; 3], d: [f64; 3], tri: [[f64; 3]; 3]) -> ParityHit {
    let e1 = sub(tri[1], tri[0]);
    let e2 = sub(tri[2], tri[0]);
    let pv = cross(d, e2);
    let det = dot(e1, pv);
    if det.abs() < 1e-12 {
        return ParityHit::Miss;
    }
    let inv = 1.0 / det;
    let tv = sub(o, tri[0]);
    let u = dot(tv, pv) * inv;
    if !(-1e-7..=1.0 + 1e-7).contains(&u) {
        return ParityHit::Miss;
    }
    let qv = cross(tv, e1);
    let v = dot(d, qv) * inv;
    if v < -1e-7 || u + v > 1.0 + 1e-7 {
        return ParityHit::Miss;
    }
    let t = dot(e2, qv) * inv;
    if t <= 0.0 {
        return ParityHit::Miss;
    }
    if t < 1e-9 || u < 1e-7 || v < 1e-7 || u + v > 1.0 - 1e-7 {
        ParityHit::Grazing
    } else {
        ParityHit::Clean
    }
}

/// 带微小边界容差的射线-三角形求交（用于估测探测偏移 `eps`）。
fn ray_tri_padded(o: [f64; 3], d: [f64; 3], tri: [[f64; 3]; 3], tmin: f64) -> Option<f64> {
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

/// 与网格绕向无关的点在闭合连通体内外判定（Jordan 奇偶定理 + 5 方向干净射线表决）。
fn point_inside_component(
    bvh: &crate::geom::bvh::Bvh,
    m: &MeshData,
    comp_of_tri: &[usize],
    comp: &MeshComp,
    cid: usize,
    q: [f64; 3],
) -> Option<bool> {
    if !in_aabb(q, comp.bmin, comp.bmax) {
        return Some(false);
    }
    let use_bvh = comp.tris.len() > 64 && !bvh.is_empty();
    let mut clean_total = 0usize;
    let mut clean_inside = 0usize;
    for &dir in &PARITY_DIRS {
        let mut cnt = 0usize;
        let mut grazing = false;
        if use_bvh {
            let hits = bvh.all_hits(m, q, dir, 0.0, f64::INFINITY);
            for (_t, ti) in hits {
                if comp_of_tri[ti] != cid { continue }
                match ray_tri_parity(q, dir, m.tri(ti)) {
                    ParityHit::Miss => {}
                    ParityHit::Clean => cnt += 1,
                    ParityHit::Grazing => { grazing = true; break }
                }
            }
        } else {
            for &ti in &comp.tris {
                match ray_tri_parity(q, dir, m.tri(ti)) {
                    ParityHit::Miss => {}
                    ParityHit::Clean => cnt += 1,
                    ParityHit::Grazing => { grazing = true; break }
                }
            }
        }
        if !grazing {
            clean_total += 1;
            if cnt % 2 == 1 {
                clean_inside += 1;
            }
        }
    }
    if clean_total == 0 {
        return None;
    }
    if clean_inside == clean_total {
        return Some(true);
    }
    if clean_inside == 0 {
        return Some(false);
    }
    // 含极少非流形边（如箱体共棱 T-junction）的闭合壳，若 ≥4/5 干净射线一致仍可稳健判定
    if comp.nonmanifold_edges > 0 && clean_total >= 4 {
        if clean_inside + 1 >= clean_total { return Some(true) }
        if clean_inside <= 1 { return Some(false) }
    }
    None
}

/// 沿 `±normal` 估测该三角形到同连通体对侧面的最近距离，确保探测点 `c ± eps·n` 不越过极薄板。
fn nearest_thickness_along_normal(
    bvh: &crate::geom::bvh::Bvh,
    m: &MeshData,
    comp_of_tri: &[usize],
    comp: &MeshComp,
    cid: usize,
    self_tri: usize,
    origin: [f64; 3],
    normal: [f64; 3],
) -> f64 {
    let use_bvh = comp.tris.len() > 64 && !bvh.is_empty();
    let mut best = f64::INFINITY;
    for sign in [1.0f64, -1.0f64] {
        let dir = scale(normal, sign);
        if use_bvh {
            let hits = bvh.all_hits(m, origin, dir, 1e-7, f64::INFINITY);
            for (t, ti) in hits {
                if ti == self_tri || comp_of_tri[ti] != cid { continue }
                let [a, b, c] = m.tri(ti);
                let cen = [(a[0] + b[0] + c[0]) / 3.0, (a[1] + b[1] + c[1]) / 3.0, (a[2] + b[2] + c[2]) / 3.0];
                if dot(sub(cen, origin), normal).abs() <= 1e-7 { continue }
                best = best.min(t);
                break;
            }
        } else {
            for &ti in &comp.tris {
                if ti == self_tri { continue }
                let tri = m.tri(ti);
                let cen = [
                    (tri[0][0] + tri[1][0] + tri[2][0]) / 3.0,
                    (tri[0][1] + tri[1][1] + tri[2][1]) / 3.0,
                    (tri[0][2] + tri[1][2] + tri[2][2]) / 3.0,
                ];
                if dot(sub(cen, origin), normal).abs() <= 1e-7 { continue }
                if let Some(t) = ray_tri_padded(origin, dir, tri, 1e-7) {
                    best = best.min(t);
                }
            }
        }
    }
    best
}

/// 判断是否存在与 `groups[gi]` 共面、法向相反且在探测点 `probe` 处重合的另一平面组
/// （显式背靠背零厚度双面片：各组只管自己法向正侧，避免同一侧重复计数）。
fn has_coincident_opposite_group(
    m: &MeshData, groups: &[PlaneGroup], gi: usize, probe: [f64; 3],
) -> bool {
    let g = &groups[gi];
    for (gj, other) in groups.iter().enumerate() {
        if gj == gi { continue }
        if dot(g.normal, other.normal) < -0.999
            && (g.offset + other.offset).abs() <= 1e-4
            && point_in_group_tri(m, other, probe, 1e-3).is_some()
        {
            return true;
        }
    }
    false
}

/// 判断两个平面组是否共面（同向共面或反向共面，均不可能连续反射）。
fn groups_coplanar(a: &PlaneGroup, b: &PlaneGroup, tol: f64) -> bool {
    let plane_tol = tol.min(1e-4).max(1e-6);
    let c = dot(a.normal, b.normal);
    (c >= 1.0 - 1e-6 && (a.offset - b.offset).abs() <= plane_tol)
        || (c <= -1.0 + 1e-6 && (a.offset + b.offset).abs() <= plane_tol)
}

impl SideAnalyzer {
    /// 复用已建好的 `Bvh`，按给定空气参考点 `ref_point`（通常为声源位置）预计算全网格侧向策略。
    /// 当房间几何与声源位置未变化时，可在多次听者漫游中直接复用。
    pub fn from_bvh(
        bvh: &crate::geom::bvh::Bvh,
        m: &MeshData,
        groups: &[PlaneGroup],
        ref_point: [f64; 3],
    ) -> Self {
        let nt = m.num_triangles();
        // 按量化 3D 顶点位置建无向边（兼容未焊接重复顶点的闭合盒子），并划分边连通体
        let mut edge_tris: HashMap<([i64; 3], [i64; 3]), Vec<usize>> = HashMap::with_capacity(nt * 2);
        for ti in 0..nt {
            let [a, b, c] = m.tri(ti);
            let q = [quantize_pos(a), quantize_pos(b), quantize_pos(c)];
            for k in 0..3 {
                let (u, v) = (q[k], q[(k + 1) % 3]);
                if u == v { continue }
                let key = if u < v { (u, v) } else { (v, u) };
                edge_tris.entry(key).or_default().push(ti);
            }
        }
        let mut parent: Vec<usize> = (0..nt).collect();
        fn find(p: &mut [usize], mut x: usize) -> usize {
            while p[x] != x {
                let gp = p[p[x]];
                p[x] = gp;
                x = gp;
            }
            x
        }
        for ts in edge_tris.values() {
            let r0 = find(&mut parent, ts[0]);
            for &t in &ts[1..] {
                let rt = find(&mut parent, t);
                if rt != r0 { parent[rt] = r0 }
            }
        }
        let mut root_to_cid: HashMap<usize, usize> = HashMap::new();
        let mut comp_of_tri = vec![0usize; nt];
        let mut comps: Vec<MeshComp> = Vec::new();
        for ti in 0..nt {
            let r = find(&mut parent, ti);
            let cid = match root_to_cid.get(&r) {
                Some(&id) => id,
                None => {
                    let id = comps.len();
                    root_to_cid.insert(r, id);
                    comps.push(MeshComp {
                        tris: Vec::new(),
                        bmin: [f64::INFINITY; 3],
                        bmax: [f64::NEG_INFINITY; 3],
                        closed: false,
                        nonmanifold_edges: 0,
                        ref_inside: None,
                    });
                    id
                }
            };
            comp_of_tri[ti] = cid;
            let comp = &mut comps[cid];
            comp.tris.push(ti);
            for p in m.tri(ti) {
                for k in 0..3 {
                    comp.bmin[k] = comp.bmin[k].min(p[k]);
                    comp.bmax[k] = comp.bmax[k].max(p[k]);
                }
            }
        }
        let mut boundary_cnt = vec![0usize; comps.len()];
        for ts in edge_tris.values() {
            let cid = comp_of_tri[ts[0]];
            if ts.len() == 1 {
                boundary_cnt[cid] += 1;
            } else if ts.len() > 2 {
                comps[cid].nonmanifold_edges += 1;
            }
        }
        for (cid, comp) in comps.iter_mut().enumerate() {
            comp.closed = boundary_cnt[cid] == 0 && comp.tris.len() >= 4;
            if comp.closed {
                comp.ref_inside = point_inside_component(bvh, m, &comp_of_tri, comp, cid, ref_point);
            }
        }

        let mut group_policies = vec![FaceSidePolicy::DoubleSided; groups.len()];
        let mut per_group_comp: HashMap<(usize, usize), FaceSidePolicy> = HashMap::new();

        for (gi, g) in groups.iter().enumerate() {
            // 为本组涉及的每个连通体选一个内切圆半径最大的代表三角形（避开狭长退化三角形）
            let mut best_tri_per_comp: BTreeMap<usize, (usize, f64)> = BTreeMap::new();
            for &ti_u32 in &g.tris {
                let ti = ti_u32 as usize;
                if ti >= nt { continue }
                let cid = comp_of_tri[ti];
                let [a, b, c] = m.tri(ti);
                let l0 = norm(sub(b, a));
                let l1 = norm(sub(c, b));
                let l2 = norm(sub(a, c));
                let perim = l0 + l1 + l2;
                let area = 0.5 * norm(cross(sub(b, a), sub(c, a)));
                if area <= 1e-12 || perim <= 1e-12 { continue }
                let inrad = area / perim;
                best_tri_per_comp
                    .entry(cid)
                    .and_modify(|e| { if inrad > e.1 { *e = (ti, inrad) } })
                    .or_insert((ti, inrad));
            }
            if best_tri_per_comp.is_empty() {
                continue;
            }
            let mut agreed: Option<FaceSidePolicy> = None;
            let mut mixed = false;
            for (cid, (rep_ti, _)) in &best_tri_per_comp {
                let cid = *cid;
                let rep_ti = *rep_ti;
                let [a, b, c] = m.tri(rep_ti);
                let cen = [
                    (a[0] + b[0] + c[0]) / 3.0,
                    (a[1] + b[1] + c[1]) / 3.0,
                    (a[2] + b[2] + c[2]) / 3.0,
                ];
                let comp = &comps[cid];
                let pol = if comp.closed {
                    if let Some(air_inside) = comp.ref_inside {
                        let d_hit = nearest_thickness_along_normal(
                            bvh, m, &comp_of_tri, comp, cid, rep_ti, cen, g.normal,
                        );
                        let eps = if d_hit.is_finite() {
                            (0.25 * d_hit).clamp(1e-8, 1e-3)
                        } else {
                            1e-4
                        };
                        let p_plus = [
                            cen[0] + eps * g.normal[0],
                            cen[1] + eps * g.normal[1],
                            cen[2] + eps * g.normal[2],
                        ];
                        let p_minus = [
                            cen[0] - eps * g.normal[0],
                            cen[1] - eps * g.normal[1],
                            cen[2] - eps * g.normal[2],
                        ];
                        let in_plus = point_inside_component(bvh, m, &comp_of_tri, comp, cid, p_plus);
                        let in_minus = point_inside_component(bvh, m, &comp_of_tri, comp, cid, p_minus);
                        match (in_plus, in_minus) {
                            (Some(ip), Some(im)) if ip != im => {
                                if ip == air_inside {
                                    FaceSidePolicy::FrontOnly
                                } else {
                                    FaceSidePolicy::BackOnly
                                }
                            }
                            _ => {
                                if has_coincident_opposite_group(m, groups, gi, cen) {
                                    FaceSidePolicy::FrontOnly
                                } else {
                                    FaceSidePolicy::DoubleSided
                                }
                            }
                        }
                    } else if has_coincident_opposite_group(m, groups, gi, cen) {
                        FaceSidePolicy::FrontOnly
                    } else {
                        FaceSidePolicy::DoubleSided
                    }
                } else if has_coincident_opposite_group(m, groups, gi, cen) {
                    FaceSidePolicy::FrontOnly
                } else {
                    FaceSidePolicy::DoubleSided
                };
                per_group_comp.insert((gi, cid), pol);
                match agreed {
                    None => agreed = Some(pol),
                    Some(prev) if prev != pol => mixed = true,
                    _ => {}
                }
            }
            group_policies[gi] = if mixed {
                FaceSidePolicy::DoubleSided
            } else {
                agreed.unwrap_or(FaceSidePolicy::DoubleSided)
            };
        }

        Self { ref_point, comp_of_tri, group_policies, per_group_comp }
    }

    fn new(
        occ: &crate::geom::bvh::Occluder<'_>,
        m: &MeshData,
        groups: &[PlaneGroup],
        ref_point: [f64; 3],
    ) -> Self {
        Self::from_bvh(&occ.bvh, m, groups, ref_point)
    }

    /// 构造该侧向分析器时使用的空气参考点（声源坐标）。
    #[inline]
    pub fn ref_point(&self) -> [f64; 3] {
        self.ref_point
    }

    fn group_policy(&self, gi: usize) -> FaceSidePolicy {
        self.group_policies.get(gi).copied().unwrap_or(FaceSidePolicy::DoubleSided)
    }

    fn policy_for_tri(&self, gi: usize, tri: u32) -> FaceSidePolicy {
        let t = tri as usize;
        if let Some(&cid) = self.comp_of_tri.get(t) {
            if let Some(&pol) = self.per_group_comp.get(&(gi, cid)) {
                return pol;
            }
        }
        self.group_policy(gi)
    }
}

/// 一次性为全部 `PlaneGroup` 判定允许反射的侧向策略（与任意网格绕向无关）。
///
/// 供 Baker（如 `omni.rs::reflective_taps` 的 Fresnel 近边补丁）在遍历平面组前调用一次，
/// 避免逐组重复建连通体拓扑：
/// - 闭合体边界平面组（有厚度薄板、箱体障碍物、闭合房间壳）→ [`FaceSidePolicy::FrontOnly`] 或
///   [`FaceSidePolicy::BackOnly`]，由空气参考点 `ref_point`（通常传 `src`）与射线奇偶判定决定；
/// - 显式零厚度背靠背重合双面片 → 各自 [`FaceSidePolicy::FrontOnly`]（防止同侧双计）；
/// - 开放零厚度单层薄板 / 闭合体内部单层隔板 → [`FaceSidePolicy::DoubleSided`]。
pub fn plane_group_side_policies(
    occ: &crate::geom::bvh::Occluder<'_>,
    m: &MeshData,
    groups: &[PlaneGroup],
    ref_point: [f64; 3],
) -> Vec<FaceSidePolicy> {
    SideAnalyzer::new(occ, m, groups, ref_point).group_policies
}

/// 判断平面组 `groups[gi]` 对 `(src, dst)` 的反射是否应被拒绝（包含异侧穿墙与单面背向反射）。
///
/// - 返回 `true`：必须拒绝（`src`/`dst` 在平面异侧、落在平面上，或位于闭合体实心背面）；
/// - 返回 `false`：位于合法反射侧（含开放零厚度双面薄板的任意同侧）。
///
/// 若在循环中遍历所有 `groups`，推荐先调一次 [`plane_group_side_policies`]，再检查
/// `ds * dr <= 0.0 || policies[gi].rejects_signed_dist(ds) || policies[gi].rejects_signed_dist(dr)`。
pub fn group_rejects_backface(
    occ: &crate::geom::bvh::Occluder<'_>,
    m: &MeshData,
    groups: &[PlaneGroup],
    gi: usize,
    src: [f64; 3],
    dst: [f64; 3],
) -> bool {
    let Some(g) = groups.get(gi) else { return true };
    let ds = dot(g.normal, src) - g.offset;
    let dr = dot(g.normal, dst) - g.offset;
    if ds * dr <= 0.0 || ds.abs() <= 1e-9 || dr.abs() <= 1e-9 {
        return true;
    }
    let policies = plane_group_side_policies(occ, m, groups, src);
    policies[gi].rejects_signed_dist(ds) || policies[gi].rejects_signed_dist(dr)
}

/// 一次一阶反射求解的全部参数。
#[derive(Debug, Clone, Copy)]
pub struct EarlyOpts {
    pub c: f64,
    /// 只保留 `τ < tau_max`（`PLAN17 §2.2` 默认 80 ms）
    pub tau_max: f64,
    /// 判定"落在组内"的位置容差（米）
    pub tol: f64,
}

impl Default for EarlyOpts {
    fn default() -> Self { Self { c: 343.0, tau_max: 0.08, tol: 1e-3 } }
}

/// 求全部有效一阶反射（镜像源法）。
pub fn first_order(
    m: &MeshData, groups: &[PlaneGroup], src: [f64; 3], dst: [f64; 3], o: &EarlyOpts,
) -> Vec<EarlyTap> {
    // ⚠️ 一次性调用才走这里（每次都会建 BVH）。循环里反复调用请用 `first_order_with`。
    let occ = crate::geom::bvh::Occluder::new(m);
    first_order_with(&occ, m, groups, src, dst, o)
}

/// 与 [`first_order`] 相同，但**复用外部建好的 BVH**。
///
/// `[为什么]` 建树是毫秒级（20 万面 39 ms），反复调用必须建一次查多次；
/// 遮挡查询从"逐三角形暴力 O(T)"换成 BVH 后，单次 ~0.04–0.08 µs。
/// 判断两条反射路径的三维反射点序列是否重合（消除同一平面内局部翻转三角形拼缝上的重复计数）。
fn same_reflection_chain(a: &[[f64; 3]], b: &[[f64; 3]]) -> bool {
    a.len() == b.len() && a.iter().zip(b.iter()).all(|(&p, &q)| norm(sub(p, q)) <= 1e-5)
}

pub fn first_order_with(
    occ: &crate::geom::bvh::Occluder<'_>,
    m: &MeshData, groups: &[PlaneGroup], src: [f64; 3], dst: [f64; 3], o: &EarlyOpts,
) -> Vec<EarlyTap> {
    let sides = SideAnalyzer::from_bvh(&occ.bvh, m, groups, src);
    first_order_cached(&occ.bvh, m, groups, &sides, src, dst, o)
}

/// 复用外部缓存的 `Bvh` 与对应声源位置的 [`SideAnalyzer`] 求全部有效一阶反射（与 [`first_order`] 逐位一致）。
///
/// 适用于听者高频漫游但房间网格与声源位置不变的场景：免去每帧重建 BVH 与全网格侧向拓扑分析。
pub fn first_order_cached(
    bvh: &crate::geom::bvh::Bvh,
    m: &MeshData,
    groups: &[PlaneGroup],
    sides: &SideAnalyzer,
    src: [f64; 3],
    dst: [f64; 3],
    o: &EarlyOpts,
) -> Vec<EarlyTap> {
    let mut out: Vec<EarlyTap> = Vec::new();
    for (gi, g) in groups.iter().enumerate() {
        let n = g.normal;
        // 平面：n·x = g.offset ⇔ n·x − offset = 0 ⇒ 带符号距离 = n·x − offset
        let s = dot(n, src) - g.offset;
        let d = -g.offset;
        // 源与听点必须在同一侧（房间里 ⇒ 同侧），否则镜像是"穿过墙"的假解
        let r = dot(n, dst) - g.offset;
        if s * r <= 0.0 || s.abs() <= 1e-9 || r.abs() <= 1e-9 { continue }
        // 绕向无关的闭合体背面剔除（开放零厚度薄板为 DoubleSided，两面均放行）
        if sides.group_policy(gi).rejects_signed_dist(s) { continue }
        let img = [src[0] - 2.0 * s * n[0], src[1] - 2.0 * s * n[1], src[2] - 2.0 * s * n[2]];
        // 反射点：线段 img → dst 的平面交点
        let denom = dot(n, sub(dst, img));
        if denom.abs() < 1e-12 { continue }
        let t = (-dot(n, img) - d) / denom;
        if !(t > 1e-9 && t < 1.0 - 1e-9) { continue }
        let x = [img[0] + t * (dst[0] - img[0]), img[1] + t * (dst[1] - img[1]), img[2] + t * (dst[2] - img[2])];
        let Some(hit_tri) = point_in_group_tri(m, g, x, o.tol) else { continue };
        if sides.policy_for_tri(gi, hit_tri).rejects_signed_dist(s) { continue }
        // 若同一墙面因混杂绕向被拆成两个共面组、且反射点恰落在公共对角拼缝上，按三维反射点去重
        if out.iter().any(|prev| norm(sub(prev.point, x)) <= 1e-5) { continue }
        // 入射角：入射线方向（从源指向反射点）与法向的夹角
        let inc_dir = scale(sub(x, src), 1.0 / norm(sub(x, src)).max(1e-12));
        let incidence = dot(inc_dir, n).abs().clamp(0.0, 1.0).acos();
        let d1 = norm(sub(x, src));
        let d2 = norm(sub(dst, x));
        let tau = (d1 + d2) / o.c;
        if tau > o.tau_max { continue }
        // 遮挡：s→x 与 x→r 都不能先撞到别的东西（BVH；`tmax = 长度 − tol` 与原语义一致）
        if bvh.any_hit(m, src, scale(sub(x, src), 1.0 / d1.max(1e-12)), 1e-9, d1 - o.tol, None) { continue }
        if bvh.any_hit(m, x, scale(sub(dst, x), 1.0 / d2.max(1e-12)), 1e-9, d2 - o.tol, None) { continue }
        // Seam guard: prevent specular reflection from leaking under a partition/wall meeting plane group `g` at `x`
        let step_a = (o.tol * 1.5).min(0.25 * d1);
        let step_b = (o.tol * 1.5).min(0.25 * d2);
        let va = scale(sub(src, x), step_a / d1.max(1e-12));
        let vb = scale(sub(dst, x), step_b / d2.max(1e-12));
        let p_in = [x[0] + va[0], x[1] + va[1], x[2] + va[2]];
        let p_out = [x[0] + vb[0], x[1] + vb[1], x[2] + vb[2]];
        let seam_d = sub(p_out, p_in);
        let seam_len = norm(seam_d);
        if seam_len >= 1e-12 {
            let seam_u = scale(seam_d, 1.0 / seam_len);
            if bvh.any_hit_ex(m, p_in, seam_u, 1e-6, seam_len - 1e-6, None, &g.tris) { continue }
        }
        let dir = scale(sub(dst, x), 1.0 / d2.max(1e-12));
        out.push(EarlyTap {
            delay: tau,
            direction: dir,
            spread_gain: 1.0 / (d1 * d2).sqrt(),
            image_gain: 1.0 / (d1 + d2),
            d1,
            d2,
            point: x,
            group: gi,
            incidence,
            material: m.mats[hit_tri as usize].rsplit("_Mat_").next()
                .unwrap_or(&m.mats[hit_tri as usize]).trim().to_string(),
            path: vec![(gi as u32, incidence)],
            order: 1,
            edge_gap_m: 0.0,
        });
    }
    out.sort_by(|a, b| a.delay.total_cmp(&b.delay));
    out
}

/// 多阶镜像源（Borish 1984）的结果与诊断。
pub struct ImageSources {
    pub taps: Vec<EarlyTap>,
    /// 探索过的候选数（= **去重后**的递归节点数）。
    ///
    /// 节点预算按它计：同一个候选在"按阶多次遍历"时只在它自己那一阶计一次，
    /// 所以未截断时这个数与修前（单趟深度优先）逐位相同，可直接对照历史日志。
    pub nodes: usize,
    /// 是否因节点预算被截断（**被截断就不是完整结果**，调用方要如实标注）
    pub truncated: bool,
}

impl ImageSources {
    /// 一阶：直接转调（保证与 [`first_order_with`] 逐位一致）。
    pub fn first_order(
        occ: &crate::geom::bvh::Occluder<'_>, m: &MeshData, groups: &[PlaneGroup],
        src: [f64; 3], dst: [f64; 3], o: &EarlyOpts,
    ) -> Self {
        Self { taps: first_order_with(occ, m, groups, src, dst, o), nodes: groups.len(), truncated: false }
    }
}

/// **多阶镜像源**：通用实现（不做任何场景特化）。
///
/// # 算法
///
/// 1. 沿反射序列做镜像链：`s_k = mirror(s_{k−1}, P_k)`；
/// 2. 从听点回推反射点：`x_{N−1} = 交(s_N, dst, P_N)`、`x_k = 交(s_{k+1}, x_{k+1}, P_{k+1})`；
/// 3. 每个反射点必须落在该平面组的**多边形内**，且每段路径**不被遮挡**；
/// 4. 总路径 `|s_N − dst|` 必须 ≤ `c·tau_max`。
///
/// # 剪枝（三条，都是物理上必要的）
///
/// - **同面不连续反射**（`A→A` 不可能：没有别的面反射回来，光就回不到 A）；
/// - `tau_max`（在叶子上用精确路径长度判）；
/// - **节点预算**：防止高阶爆炸；预算**从低阶向高阶分配**（见下），
///   一旦触顶 `truncated = true`，调用方不许当完整结果用。
///
/// 逐阶加深，每轮只验证目标阶的候选。重复走过的前缀不重复扣预算。
/// 除结果外只需保留当前链，无需缓存整层候选。
pub fn image_sources(
    occ: &crate::geom::bvh::Occluder<'_>, m: &MeshData, groups: &[PlaneGroup],
    src: [f64; 3], dst: [f64; 3], o: &EarlyOpts, max_order: u8, node_budget: usize,
) -> ImageSources {
    if max_order <= 1 { return ImageSources::first_order(occ, m, groups, src, dst, o) }
    let sides = SideAnalyzer::new(occ, m, groups, src);
    let mut out: Vec<(EarlyTap, Vec<[f64; 3]>)> = Vec::new();
    let mut nodes = 0usize;
    let mut truncated = false;

    for depth_limit in 1..=max_order {
        let mut seq: Vec<usize> = Vec::with_capacity(depth_limit as usize);
        let mut imgs: Vec<[f64; 3]> = Vec::with_capacity(depth_limit as usize + 1);
        imgs.push(src);
        enumerate_order(
            &mut seq, &mut imgs, occ, m, groups, &sides, src, dst, o, depth_limit,
            &mut out, &mut nodes, node_budget, &mut truncated,
        );
        // 预算已尽：更高的阶连一个候选都展开不了，没必要再空走一趟
        if truncated { break }
    }
    let mut taps: Vec<EarlyTap> = out.into_iter().map(|(t, _)| t).collect();
    taps.sort_by(|a, b| a.delay.total_cmp(&b.delay));
    ImageSources { taps, nodes, truncated }
}

/// 深度优先的镜像链枚举，**只输出恰为 `depth_limit` 阶**的路径（一趟一层）。
#[allow(clippy::too_many_arguments)]
fn enumerate_order(
    seq: &mut Vec<usize>, imgs: &mut Vec<[f64; 3]>,
    occ: &crate::geom::bvh::Occluder<'_>, m: &MeshData, groups: &[PlaneGroup],
    sides: &SideAnalyzer,
    src: [f64; 3], dst: [f64; 3], o: &EarlyOpts, depth_limit: u8,
    out: &mut Vec<(EarlyTap, Vec<[f64; 3]>)>, nodes: &mut usize, budget: usize, truncated: &mut bool,
) {
    // 预算已尽：这一趟再走也不会产生任何新阶的路径，直接收摊（省掉剩余浅层重走）
    if *truncated { return }
    // ⚠️ `[踩过]` 第一版写成"只在恰好 == max_order 时验证"，浅阶全被丢掉
    // （两块平行板只出 4 阶结果）。正确做法：**每一阶都验证并输出**；按阶加深后就是
    // "本趟目标阶达到就验证"，逐阶各走一趟合起来等价于逐阶都输出。
    let depth = seq.len() as u8;
    if depth > 0 && depth == depth_limit {
        if let Some((t, xs)) = validate(occ, m, groups, sides, src, dst, o, seq, imgs) {
            if !out.iter().any(|(_, prev_xs)| same_reflection_chain(prev_xs, &xs)) {
                out.push((t, xs));
            }
        }
    }
    if depth >= depth_limit { return }
    for gi in 0..groups.len() {
        if *truncated { return }
        if let Some(&last) = seq.last() {
            // 同面或共面（含反向共面）不得连续反射，阻断 G1→G2→G1 退化幽灵链
            if last == gi || groups_coplanar(&groups[last], &groups[gi], o.tol) { continue }
        }
        let g = &groups[gi];
        let p = *imgs.last().unwrap();
        let d = dot(g.normal, p) - g.offset;
        // 镜像源落在平面上会导致重合镜像与零长段
        if d.abs() <= 1e-9 { continue }
        // Borish (1984) 背面剪枝：对单面平面组，imgs[k] 与真实前跳点 x_{k-1} 必在平面同侧
        if sides.group_policy(gi).rejects_signed_dist(d) { continue }
        // 预算只对**新候选**（本趟目标阶 = `depth + 1`）扣一次：更浅的候选是低阶那几趟
        // 已经扣过的重走，重复扣会让同一份预算在几趟之间被反复消耗、截断得比修前还早。
        if depth + 1 == depth_limit {
            if *nodes >= budget { *truncated = true; return }
            *nodes += 1;
        }
        let img = [p[0] - 2.0 * d * g.normal[0], p[1] - 2.0 * d * g.normal[1], p[2] - 2.0 * d * g.normal[2]];
        seq.push(gi);
        imgs.push(img);
        enumerate_order(seq, imgs, occ, m, groups, sides, src, dst, o, depth_limit, out, nodes, budget, truncated);
        imgs.pop();
        seq.pop();
    }
}

/// 校验一条镜像序列是否对应真实可听路径，是则返回 `(tap, 反射点序列)`。
#[allow(clippy::too_many_arguments)]
fn validate(
    occ: &crate::geom::bvh::Occluder<'_>, m: &MeshData, groups: &[PlaneGroup],
    sides: &SideAnalyzer,
    src: [f64; 3], dst: [f64; 3], o: &EarlyOpts, seq: &[usize], imgs: &[[f64; 3]],
) -> Option<(EarlyTap, Vec<[f64; 3]>)> {
    let n = seq.len();
    // 总路径长度 = |s_n − dst|
    let total = norm(sub(imgs[n], dst));
    if total / o.c > o.tau_max { return None }
    // 回推反射点
    let mut xs = vec![[0.0f64; 3]; n];
    let mut hit_tris = vec![0u32; n];
    let mut prev = dst;
    for k in (0..n).rev() {
        let g = &groups[seq[k]];
        let a = imgs[k + 1];
        let denom = dot(g.normal, sub(prev, a));
        if denom.abs() < 1e-12 { return None }
        let t = (g.offset - dot(g.normal, a)) / denom;
        // 严格开区间 (0, 1)：禁止 t=0 / t=1 端点重合退化（如凸棱零长双跳或共面零长反射）
        if !(t > 1e-9 && t < 1.0 - 1e-9) { return None }
        let x = [a[0] + t * (prev[0] - a[0]), a[1] + t * (prev[1] - a[1]), a[2] + t * (prev[2] - a[2])];
        let ti = point_in_group_tri(m, g, x, o.tol)?;      // 反射点必须落在多边形内
        xs[k] = x;
        hit_tris[k] = ti;
        prev = x;
    }
    // 逐跳几何合法性：同侧性、绕向无关背面剔除、非零段长与共面/凸棱容差泄漏拦截
    let sep_tol = o.tol.max(1e-6);
    for k in 0..n {
        let g = &groups[seq[k]];
        let in_pt = if k == 0 { src } else { xs[k - 1] };
        let out_pt = if k + 1 == n { dst } else { xs[k + 1] };
        let d_in = dot(g.normal, in_pt) - g.offset;
        let d_out = dot(g.normal, out_pt) - g.offset;
        // 入射端与出射端必须在反射面的严格同一侧（排除穿面与面内共面退化）
        if d_in * d_out <= 0.0 || d_in.abs() <= 1e-9 || d_out.abs() <= 1e-9 {
            return None;
        }
        // 多阶相邻反射点必须严格分离，且各自偏离对方平面超过容差裙边（防 RS4 凸棱 tol 泄漏与共面退化）
        if k > 0 {
            if norm(sub(xs[k], xs[k - 1])) <= 2.0 * sep_tol || d_in.abs() <= sep_tol {
                return None;
            }
        }
        if k + 1 < n && d_out.abs() <= sep_tol {
            return None;
        }
        // 单面闭合体背面剔除（按命中三角形所属连通体精确判定，100% 绕向无关）
        let pol = sides.policy_for_tri(seq[k], hit_tris[k]);
        if pol.rejects_signed_dist(d_in) || pol.rejects_signed_dist(d_out) {
            return None;
        }
    }
    // 遮挡：逐段检查（不再静默跳过零长段）
    let mut chain = Vec::with_capacity(n + 2);
    chain.push(src);
    chain.extend_from_slice(&xs);
    chain.push(dst);
    for w in chain.windows(2) {
        let (a, b) = (w[0], w[1]);
        let d = norm(sub(b, a));
        if d <= 1e-9 { return None }
        if d > o.tol && occ.blocked_ray(a, scale(sub(b, a), 1.0 / d), 1e-9, d - o.tol, None) { return None }
    }
    // Seam guard: prevent specular rays from leaking through a wall/partition resting on plane group `seq[k]` at `xs[k]`
    for k in 0..n {
        let (a, x, b) = (chain[k], chain[k + 1], chain[k + 2]);
        let (da, db) = (norm(sub(a, x)), norm(sub(b, x)));
        let step_a = (o.tol * 1.5).min(0.25 * da);
        let step_b = (o.tol * 1.5).min(0.25 * db);
        let va = scale(sub(a, x), step_a / da.max(1e-12));
        let vb = scale(sub(b, x), step_b / db.max(1e-12));
        let p_in = [x[0] + va[0], x[1] + va[1], x[2] + va[2]];
        let p_out = [x[0] + vb[0], x[1] + vb[1], x[2] + vb[2]];
        if occ.blocked_excluding(p_in, p_out, None, &groups[seq[k]].tris) {
            return None;
        }
    }
    // 逐跳入射角 + 首跳反射点的材质
    let mut path = Vec::with_capacity(n);
    let mut incoming = src;
    for k in 0..n {
        let g = &groups[seq[k]];
        let v = sub(xs[k], incoming);
        let vn = norm(v).max(1e-12);
        let incidence = dot(scale(v, 1.0 / vn), g.normal).abs().clamp(0.0, 1.0).acos();
        path.push((seq[k] as u32, incidence));
        incoming = xs[k];
    }
    let hit_tri = hit_tris[0];
    let d1 = norm(sub(xs[0], src));
    let d2 = norm(sub(dst, xs[n - 1]));
    let dir = scale(sub(dst, xs[n - 1]), 1.0 / d2.max(1e-12));
    Some((EarlyTap {
        delay: total / o.c,
        direction: dir,
        spread_gain: 1.0 / (d1 * d2).sqrt().max(1e-12),
        image_gain: 1.0 / total.max(1e-12),
        d1, d2,
        point: xs[0],                      // ⚠️ 首跳反射点（发射方向用它）
        group: seq[0],
        incidence: path[0].1,
        material: m.mats[hit_tri as usize].rsplit("_Mat_").next()
            .unwrap_or(&m.mats[hit_tri as usize]).trim().to_string(),
        path,
        order: n as u8,
        edge_gap_m: 0.0,
    }, xs))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **一阶必须与旧实现逐位一致**（换 BVH 不许改行为）。
    #[test]
    fn order1_matches_first_order() {
        let m = box_mesh([0.0, 0.0, 0.0], [4.0, 3.0, 2.5]);
        let gs = plane_groups(&m, 0.5, 1e-3);
        let o = EarlyOpts::default();
        let a = first_order(&m, &gs, [1.0, 1.0, 1.0], [3.0, 2.0, 1.5], &o);
        let occ = crate::geom::bvh::Occluder::new(&m);
        let b = image_sources(&occ, &m, &gs, [1.0, 1.0, 1.0], [3.0, 2.0, 1.5], &o, 1, 10_000);
        println!("一阶 {} 条 / image_sources(order=1) {} 条", a.len(), b.taps.len());
        assert_eq!(a.len(), b.taps.len());
        for (x, y) in a.iter().zip(b.taps.iter()) {
            assert!((x.delay - y.delay).abs() < 1e-12, "延迟不一致 {} vs {}", x.delay, y.delay);
            assert_eq!(x.group, y.group);
        }
    }

    /// **两块平行板**（BRAS RS3 形状）：多阶必须给出 2/3/4 阶的到达。
    #[test]
    fn parallel_plates_multiple_orders() {
        let mut m = MeshData::default();
        // 两块 2×2 m 的板，x=0 与 x=10，z∈[0.02,2.02]、y∈[-1,1]
        for (k, x) in [0.0f64, 10.0].iter().enumerate() {
            let base = (m.verts.len()) as u32;
            for &(y, z) in &[(-1.0, 0.02), (1.0, 0.02), (1.0, 2.02), (-1.0, 2.02)] {
                m.verts.push([*x, y, z]);
            }
            m.faces.push([base, base + 1, base + 2]);
            m.faces.push([base, base + 2, base + 3]);
            for _ in 0..2 { m.mats.push(format!("Patch_{}_Mat_mdf", k + 1)); }
            for _ in 0..2 { m.patches.push(k as u32); }
        }
        let gs = plane_groups(&m, 0.5, 1e-3);
        let occ = crate::geom::bvh::Occluder::new(&m);
        let o = EarlyOpts { c: 343.0, tau_max: 0.4, tol: 1e-3 };
        let r = image_sources(&occ, &m, &gs, [3.0, 0.0, 1.02], [7.0, 0.0, 1.02], &o, 4, 200_000);
        println!("平面组 {}，阶 ≤4 得到 {} 条（nodes={}）", gs.len(), r.taps.len(), r.nodes);
        for t in &r.taps {
            println!("   阶 {}  延迟 {:7.2} ms  路径 {:.2} m", t.order, t.delay * 1e3, t.delay * o.c);
        }
        // 解析（反射路径，不含直达）：10 / 16 / 24 / 30 m ⇒ 29.15 / 46.65 / 69.97 / 87.46 ms
        // ⚠️ `image_sources` **只给反射**，直达由调用方（`simulate`）单独加。
        let has = |want: f64| r.taps.iter().any(|t| (t.delay * 1e3 - want).abs() < 1.0);
        assert!(has(29.15), "缺 1 次反射（10 m）");
        assert!(has(46.65), "缺 2 次反射（16 m）");
        assert!(has(69.97), "缺 2 次反射经远侧（24 m）—— 实测 69.84 ms 那个峰正是它");
        assert!(has(87.46), "缺 3 次反射（30 m）");
        // 阶数标注必须正确
        assert_eq!(r.taps.iter().filter(|t| t.order == 1).count(), 2, "1 次反射应有两块板各一条");
        assert!(r.taps.iter().all(|t| t.order >= 1 && t.order <= 4));
        assert!(r.taps.iter().all(|t| t.path.len() == t.order as usize), "path 长度必须等于阶数");
    }

    /// 两条 `tap` 是否指同一条路径（与列表顺序无关：同阶 + 同面组 + 同延迟 + 同首跳点）。
    fn tap_same_path(a: &EarlyTap, b: &EarlyTap) -> bool {
        a.order == b.order
            && a.group == b.group
            && a.path.len() == b.path.len()
            && (a.delay - b.delay).abs() <= 1e-12
            && a.point.iter().zip(b.point.iter()).all(|(x, y)| (x - y).abs() <= 1e-6)
    }

    /// `subset` 里每一条都必须在 `full` 里真实存在（预算不许"造"路径）。
    fn each_path_in(subset: &[EarlyTap], full: &[EarlyTap]) -> bool {
        subset.iter().all(|t| full.iter().any(|u| tap_same_path(t, u)))
    }

    /// **节点预算截断必须按阶优先：低阶（尤其一阶）永远完整，丢只丢最高阶。**
    ///
    /// `[为什么必须钉死]` 修前是单趟深度优先：预算在第一条深链上就被吃光，
    /// 6 面房间只剩"第一个可反射面组的 1..N 阶"，其余 5 个面组的**一阶**反射全部消失 ——
    /// 调用方拿到的是连"看得见的墙"都不全的列表，而截断标记只能提示、不能补算。
    #[test]
    fn budget_truncation_keeps_low_orders() {
        let m = box_mesh([0.0, 0.0, 0.0], [4.0, 3.0, 2.5]);
        let gs = plane_groups(&m, 0.5, 1e-3);
        let occ = crate::geom::bvh::Occluder::new(&m);
        let o = EarlyOpts { c: 343.0, tau_max: 0.08, tol: 1e-3 };
        let (s, d) = ([1.0, 1.0, 1.0], [3.0, 2.0, 1.5]);
        assert!(gs.len() >= 6, "盒式网格应至少 6 个平面组，实际 {}", gs.len());

        // 完整结果（预算充裕）：不许标截断，且一阶必须与 `first_order_with` 逐条对应
        let full = image_sources(&occ, &m, &gs, s, d, &o, 3, 10_000_000);
        assert!(!full.truncated, "预算充裕时不允许标截断");
        let first = first_order_with(&occ, &m, &gs, s, d, &o);
        assert!(first.len() >= 6, "房间里应有 ≥6 条一阶反射，实际 {}", first.len());
        assert_eq!(full.taps.iter().filter(|t| t.order == 1).count(), first.len(),
                   "完整结果的一阶必须等于 first_order_with");
        assert!(full.taps.iter().any(|t| t.order >= 2), "盒式场景应有多阶反射");

        // 预算 = 走完一阶所需的候选数 + 1：一阶必然完整，二阶及以后只能部分
        let budget = gs.len() + 1;
        let tight = image_sources(&occ, &m, &gs, s, d, &o, 3, budget);
        assert!(tight.truncated, "预算 {budget} 必须被如实标为截断");
        assert_eq!(tight.taps.iter().filter(|t| t.order == 1).count(), first.len(),
                   "截断时一阶仍必须完整（修前只剩 1 条）: {:?}", tight.taps);
        // 出现的阶必须是从 1 开始的连续前缀：不允许"缺二阶却有四阶"
        let mut orders: Vec<u8> = tight.taps.iter().map(|t| t.order).collect();
        orders.sort_unstable();
        orders.dedup();
        assert_eq!(orders.first().copied(), Some(1), "截断结果必须至少含一阶");
        assert_eq!(orders, (1..=*orders.last().unwrap()).collect::<Vec<u8>>(),
                   "阶必须从低到高连续，实际 {orders:?}");
        // 截断前拿到的每一条都必须是完整结果里真实存在的那一条
        assert!(each_path_in(&tight.taps, &full.taps), "截断结果里出现完整结果没有的路径");
        assert!(tight.taps.len() < full.taps.len(), "预算不足却给出了完整数量的反射");
    }

    /// **未截断时结果与"预算这件事"无关**（预算只决定截断，不改变内容），
    /// 且预算单调：加大预算绝不会让反射变少。
    #[test]
    fn generous_budget_matches_unlimited_and_is_monotone() {
        let m = box_mesh([0.0, 0.0, 0.0], [4.0, 3.0, 2.5]);
        let gs = plane_groups(&m, 0.5, 1e-3);
        let occ = crate::geom::bvh::Occluder::new(&m);
        let o = EarlyOpts { c: 343.0, tau_max: 0.08, tol: 1e-3 };
        let (s, d) = ([1.0, 1.0, 1.0], [3.0, 2.0, 1.5]);

        let unlimited = image_sources(&occ, &m, &gs, s, d, &o, 3, usize::MAX);
        let generous = image_sources(&occ, &m, &gs, s, d, &o, 3, 200_000);
        assert!(!unlimited.truncated && !generous.truncated);
        assert_eq!(unlimited.taps.len(), generous.taps.len());
        assert!(each_path_in(&generous.taps, &unlimited.taps) && each_path_in(&unlimited.taps, &generous.taps),
                "未截断时两份结果必须逐条一致");
        assert_eq!(unlimited.nodes, generous.nodes,
                   "未截断时 nodes 应是去重后的候选数，与预算大小无关");

        let mut prev = 0usize;
        for budget in [gs.len(), gs.len() + 3, gs.len() * 2, 200_000] {
            let r = image_sources(&occ, &m, &gs, s, d, &o, 3, budget);
            assert!(r.taps.len() >= prev, "预算 {budget} 反而更少: {} < {}", r.taps.len(), prev);
            assert!(each_path_in(&r.taps, &unlimited.taps), "预算 {budget} 给出了完整结果没有的路径");
            prev = r.taps.len();
        }
        assert_eq!(prev, unlimited.taps.len(), "充裕预算应给出完整条数");
    }

    /// 预算为 0 / 极小时不 panic、不假完整；`max_order == 1` 的快捷路径**完全不吃预算**
    /// （Baker 用 `image_sources(..., 1, 0)` 取一阶，签名里的 0 不是"零预算"）。
    #[test]
    fn zero_budget_reports_truncation_and_order1_ignores_budget() {
        let m = box_mesh([0.0, 0.0, 0.0], [4.0, 3.0, 2.5]);
        let gs = plane_groups(&m, 0.5, 1e-3);
        let occ = crate::geom::bvh::Occluder::new(&m);
        let o = EarlyOpts { c: 343.0, tau_max: 0.08, tol: 1e-3 };
        let (s, d) = ([1.0, 1.0, 1.0], [3.0, 2.0, 1.5]);

        for budget in [0usize, 1] {
            let r = image_sources(&occ, &m, &gs, s, d, &o, 3, budget);
            assert!(r.truncated, "budget={budget} 必须标截断");
            assert!(r.nodes <= budget, "budget={budget} 下 nodes={} 超支", r.nodes);
            assert!(r.taps.iter().all(|t| t.order >= 1 && t.order <= 3));
        }
        let z = image_sources(&occ, &m, &gs, s, d, &o, 3, 0);
        assert!(z.taps.is_empty() && z.nodes == 0, "预算 0 不应产生任何候选");

        let one = image_sources(&occ, &m, &gs, s, d, &o, 1, 0);
        assert!(!one.truncated, "一阶快捷路径不该受预算影响");
        assert_eq!(one.nodes, gs.len(), "一阶路径的 nodes 仍按平面组数报");
        assert_eq!(one.taps.len(), first_order_with(&occ, &m, &gs, s, d, &o).len());
    }

    /// 轴对齐盒子（法向朝内，与房间网格一致）。
    fn box_mesh(lo: [f64; 3], hi: [f64; 3]) -> MeshData {
        let v = [[lo[0], lo[1], lo[2]], [hi[0], lo[1], lo[2]], [hi[0], hi[1], lo[2]], [lo[0], hi[1], lo[2]],
                 [lo[0], lo[1], hi[2]], [hi[0], lo[1], hi[2]], [hi[0], hi[1], hi[2]], [lo[0], hi[1], hi[2]]];
        // 朝内法向
        let f = [[0,1,2],[0,2,3],[4,6,5],[4,7,6],[0,5,1],[0,4,5],[1,6,2],[1,5,6],[2,7,3],[2,6,7],[3,4,0],[3,7,4]];
        let mut m = MeshData::default();
        for q in v { m.verts.push(q) }
        for (i, t) in f.iter().enumerate() {
            m.faces.push(*t);
            m.mats.push(if i < 4 { "concrete".into() } else { "absorber".into() });
            m.patches.push(i as u32);
        }
        m
    }

    /// **薄板（有厚度）必须两面各自成组，且镜面反射只能来自朝向声源的那面。**
    ///
    /// `[为什么必须钉死]` 修前：以原点为中心、25 mm 厚的板（BRAS RS2/RS3/RS4 的布置）
    /// 前后两面的 `offset = n·cen` **相等**（+0.0125 与 −(−0.0125)），于是被当成同一平面合并，
    /// 合并后面积加权法向 ≈ 0 ⇒ 整组被丢 ⇒ `sim-rs` 对这块板给出 **0 条一阶反射**。
    /// 症状在真场景里是“仿真里板不存在”，而时刻判据（首达＝直达）反而全都“通过”。
    #[test]
    fn thin_plate_reflects_from_the_lit_face() {
        let (ht, hw, zc, hh) = (0.0125f64, 0.5f64, 1.02f64, 0.5f64);   // 1 m × 1 m × 25 mm，中心 z=1.02
        let (x0, x1, y0, y1, z0, z1) = (-ht, ht, -hw, hw, zc - hh, zc + hh);
        let v = [[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
                 [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]];
        let f = [[0u32, 3, 2], [0, 2, 1], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
                 [2, 3, 7], [2, 7, 6], [1, 2, 6], [1, 6, 5], [0, 4, 7], [0, 7, 3]];
        let mut m = MeshData::default();
        for q in v { m.verts.push(q) }
        for (i, t) in f.iter().enumerate() {
            m.faces.push(*t);
            m.mats.push("mdf".into());
            m.patches.push(if i < 8 { 0 } else { 1 });
        }
        let gs = plane_groups(&m, 0.5, 1e-3);
        let big: Vec<_> = gs.iter().filter(|g| g.area > 0.9).collect();
        assert_eq!(big.len(), 2, "±x 两个大面应各自成组，实际 {} 个（总组数 {}）", big.len(), gs.len());
        let o = EarlyOpts { c: 343.0, tau_max: 0.2, tol: 1e-3 };
        let taps = first_order(&m, &gs, [3.46, 2.0, 1.02], [3.46, -2.0, 1.02], &o);
        let spec = taps.iter().find(|t| t.point[0] > 0.0).expect("缺朝声源那一面的镜面反射");
        assert!(spec.point[1].abs() < 1e-6, "镜面点 y={}", spec.point[1]);
        // 解析：镜面点在**前表面** x=+0.0125 ⇒ 2·hypot(3.46−0.0125, 2) = 7.9713 m
        let want = 2.0 * ((3.46 - 0.0125f64).powi(2) + 4.0f64).sqrt();
        assert!((spec.delay * 343.0 - want).abs() < 2e-3, "路径 {:.4} m ≠ {:.4} m",
                spec.delay * 343.0, want);
    }

    /// 盒子 6 面 ⇒ 6 个平面组，面积吻合。
    #[test]
    fn box_has_six_plane_groups() {
        let m = box_mesh([0.0, 0.0, 0.0], [4.0, 3.0, 2.5]);
        let gs = plane_groups(&m, 0.5, 1e-3);
        assert_eq!(gs.len(), 6, "平面组数 {}", gs.len());
        let total: f64 = gs.iter().map(|g| g.area).sum();
        let want = 2.0 * (4.0 * 3.0 + 4.0 * 2.5 + 3.0 * 2.5);
        assert!((total - want).abs() < 1e-9, "总面积 {total} ≠ {want}");
    }

    /// 空盒子里的一阶反射：手算两个特例。
    ///
    /// ① 源 (2,1.5,1.25)（盒心）、听 (1,1.5,1.25) ⇒ 只有 x=0 与 x=4 两面可能，但
    ///    正对的那面（x=0）反射点 (0,1.5,1.25) 在组内 ⇒ 一条 tap，τ = (2+1)/c。
    /// ② 反射点必须落在组内：把听点挪到贴着 y=0 墙外侧方向的情况排除。
    #[test]
    fn centre_pair_matches_hand_calc() {
        let m = box_mesh([0.0, 0.0, 0.0], [4.0, 3.0, 2.5]);
        let gs = plane_groups(&m, 0.5, 1e-3);
        let o = EarlyOpts { c: 343.0, tau_max: 0.08, tol: 1e-3 };
        let src = [2.0, 1.5, 1.25];
        let dst = [1.0, 1.5, 1.25];
        let taps = first_order(&m, &gs, src, dst, &o);
        // 每个面都给出一个镜像解（t 在 (0,1) 内、且在组内、无遮挡）⇒ 6 条
        assert_eq!(taps.len(), 6, "taps = {}", taps.len());
        // x=0 面的那条：d1 + d2 = 2 + 1
        let t0 = taps.iter().find(|t| t.point[0] < 1e-9).expect("缺 x=0 的反射");
        assert!((t0.d1 - 2.0).abs() < 1e-9 && (t0.d2 - 1.0).abs() < 1e-9, "d1={} d2={}", t0.d1, t0.d2);
        assert!((t0.delay - 3.0 / 343.0).abs() < 1e-12);
        // 增益 = 1/√(2·1)
        assert!((t0.spread_gain - 1.0 / 2f64.sqrt()).abs() < 1e-12);
    }

    /// **N3 判据**：镜像源集合 vs 暴力射线（蒙特卡洛镜面路径）集合必须一致，
    /// 延迟差 < 1 样本（48 kHz ⇒ 20.8 µs ⇒ 7.1 mm 路程）。
    #[test]
    fn image_source_matches_bruteforce_rays() {
        let c = 343.0;
        let m = box_mesh([0.0, 0.0, 0.0], [4.0, 3.0, 2.5]);
        let gs = plane_groups(&m, 0.5, 1e-3);
        let tris = tri_array(&m);
        let o = EarlyOpts { c, tau_max: 0.08, tol: 1e-3 };
        let src = [1.1, 0.7, 0.9];
        let dst = [2.9, 2.2, 1.7];
        let taps = first_order(&m, &gs, src, dst, &o);
        let tap_groups: std::collections::BTreeSet<usize> = taps.iter().map(|t| t.group).collect();

        // 暴力：Fibonacci 球面撒射线，找"经一次镜面反射后过听点 ε 邻域"的路径
        let n_rays = 400_000usize;
        let eps = 0.02; // 2 cm 邻域
        let mut ray_groups: std::collections::BTreeSet<usize> = std::collections::BTreeSet::new();
        let mut ray_delays: Vec<(usize, f64)> = Vec::new();
        let golden = (1.0 + 5f64.sqrt()) / 2.0;
        for i in 0..n_rays {
            let z = 1.0 - (2.0 * i as f64 + 1.0) / n_rays as f64;
            let rr = (1.0 - z * z).max(0.0).sqrt();
            let phi = 2.0 * std::f64::consts::PI * i as f64 / golden;
            let d = [rr * phi.cos(), rr * phi.sin(), z];
            let Some((t1, ti)) = nearest_hit(&tris, src, d, 1e6) else { continue };
            let x = [src[0] + d[0] * t1, src[1] + d[1] * t1, src[2] + d[2] * t1];
            // 该三角形的平面组 + 法向
            let gi = gs.iter().position(|g| g.tris.contains(&(ti as u32)));
            let Some(gi) = gi else { continue };
            let n = gs[gi].normal;
            let dn = dot(d, n);
            if dn.abs() < 1e-9 { continue }
            let d2 = sub(d, scale(n, 2.0 * dn));
            // 反射线是否过听点 eps 邻域
            let to = sub(dst, x);
            let proj = dot(to, d2);
            if proj <= 0.0 { continue }
            let perp = norm(sub(to, scale(d2, proj)));
            if perp > eps { continue }
            ray_groups.insert(gi);
            ray_delays.push((gi, (t1 + proj) / c));
        }
        println!("镜像源 taps {} 条（{} 个面）；暴力射线命中 {} 个面", taps.len(), tap_groups.len(), ray_groups.len());
        assert_eq!(tap_groups, ray_groups, "命中平面集合不一致：镜像源 {:?} vs 射线 {:?}", tap_groups, ray_groups);

        // 延迟：每个面取射线法里最小延迟与该面 tap 的延迟比
        let sample = 1.0 / 48000.0;
        for &(gi, t_ray) in &ray_delays {
            let tap = taps.iter().find(|t| t.group == gi).expect("tap 缺失");
            let d = (tap.delay - t_ray).abs();
            // 蒙特卡洛的 ε 邻域允许路径长一点，容差取 1 样本 + eps 路程
            let tol = sample + eps / c;
            assert!(d < tol, "面 {} 延迟差 {:.2e} s > {:.2e}", gi, d, tol);
            println!("  面 {}：镜像 {:.6} ms · 射线(最小) {:.6} ms · 差 {:.2} µs", gi, tap.delay * 1e3, t_ray * 1e3, d * 1e6);
        }
    }

    /// 遮挡：在源与墙面之间插一块挡板，那条反射必须消失。
    #[test]
    fn occluder_removes_reflection() {
        let mut m = box_mesh([0.0, 0.0, 0.0], [4.0, 3.0, 2.5]);
        let gs0 = plane_groups(&m, 0.5, 1e-3);
        let o = EarlyOpts { c: 343.0, tau_max: 0.08, tol: 1e-3 };
        let src = [2.0, 1.5, 1.25];
        let dst = [1.0, 1.5, 1.25];
        let before = first_order(&m, &gs0, src, dst, &o).len();
        // 加一块 1×1 的挡板，垂直于 x 轴，位于源与 +x 墙之间、且挡住 (2..4) 之间的直线
        let b = 0.6;
        let base = m.verts.len() as u32;
        for p in [[3.0, 1.5 - b, 1.25 - b], [3.0, 1.5 + b, 1.25 - b], [3.0, 1.5 + b, 1.25 + b], [3.0, 1.5 - b, 1.25 + b]] {
            m.verts.push(p);
        }
        for t in [[0u32, 1, 2], [0, 2, 3]] {
            m.faces.push([base + t[0], base + t[1], base + t[2]]);
            m.mats.push("absorber".into());
            m.patches.push(99);
        }
        let gs1 = plane_groups(&m, 0.5, 1e-3);
        let after = first_order(&m, &gs1, src, dst, &o);
        println!("挡板前 {before} 条 → 后 {} 条（挡板自身也是反射面，所以净数不一定减少）", after.len());
        // ⚠️ 判据不能看总数：挡板自己会新增一条反射。只能看**被挡的那一面**
        assert!(!after.iter().any(|t| t.point[0] > 3.9), "+x 墙的反射没被挡掉");
        // 挡板面（x≈3.0）本身应当出现一条
        assert!(after.iter().any(|t| (t.point[0] - 3.0).abs() < 1e-6),
                "挡板自身没有产生一阶反射");
    }

    /// 辅助：往 `MeshData` 追加一个闭合轴对齐盒（`outward = true` 为法向朝外，`false` 为法向朝内）。
    fn push_box(m: &mut MeshData, lo: [f64; 3], hi: [f64; 3], outward: bool, mat: &str, patch: u32) {
        let base = m.verts.len() as u32;
        let v = [
            [lo[0], lo[1], lo[2]], [hi[0], lo[1], lo[2]], [hi[0], hi[1], lo[2]], [lo[0], hi[1], lo[2]],
            [lo[0], lo[1], hi[2]], [hi[0], lo[1], hi[2]], [hi[0], hi[1], hi[2]], [lo[0], hi[1], hi[2]],
        ];
        for q in v { m.verts.push(q); }
        // 标准朝外绕向
        let f = [
            [0u32, 3, 2], [0, 2, 1], // -z
            [4, 5, 6], [4, 6, 7],    // +z
            [0, 1, 5], [0, 5, 4],    // -y
            [2, 3, 7], [2, 7, 6],    // +y
            [1, 2, 6], [1, 6, 5],    // +x
            [0, 4, 7], [0, 7, 3],    // -x
        ];
        for t in f {
            let tri = if outward {
                [base + t[0], base + t[1], base + t[2]]
            } else {
                [base + t[0], base + t[2], base + t[1]]
            };
            m.faces.push(tri);
            m.mats.push(mat.into());
            m.patches.push(patch);
        }
    }

    /// 辅助：翻转网格中部分或全部三角形绕向（用于检验绕向无关性）。
    fn flip_mesh_winding(m: &MeshData, every_other: bool) -> MeshData {
        let mut out = m.clone();
        for (i, f) in out.faces.iter_mut().enumerate() {
            if !every_other || i % 2 == 0 {
                f.swap(1, 2);
            }
        }
        out
    }

    /// 辅助：构造 BRAS RS4 3×3 九块 25 mm 厚共面 MDF 反射板阵列（`x ∈ [-0.025, 0]`）。
    fn rs4_array_mesh(outward: bool) -> MeshData {
        let mut m = MeshData::default();
        let ys = [(-1.15, -0.47), (-0.34, 0.34), (0.47, 1.15)];
        let zs = [(0.185, 0.865), (0.995, 1.675), (1.805, 2.485)];
        let mut p = 0u32;
        for &(z0, z1) in &zs {
            for &(y0, y1) in &ys {
                push_box(&mut m, [-0.025, y0, z0], [0.0, y1, z1], outward, "MDF25mmA", p);
                p += 1;
            }
        }
        m
    }

    /// **RS4 共面九板多阶回归**：修前 `--order 2` 在 `onCenter LS1→MP1` 产生 16 条幽灵二阶反射，
    /// 在 `offCenter LS4→MP4` 产生 15 条幽灵二阶反射；修后在正向/反向/混合绕向下均严格零幽灵。
    #[test]
    fn rs4_coplanar_thick_plates_order2_no_ghosts_and_winding_invariant() {
        let o = EarlyOpts { c: 343.0, tau_max: 0.06, tol: 1e-3 };
        let on_src = [3.29, 1.9, 1.335];
        let on_dst = [3.29, -1.9, 1.335];
        let on_dst_perturb = [3.29, -1.9, 1.3352]; // 0.2 mm 扰动：专查凸棱 tol 裙边泄漏
        let off_src = [3.29, 1.56, 0.93];
        let off_dst = [3.29, -2.24, 0.93];

        let meshes = [
            ("outward", rs4_array_mesh(true)),
            ("inward", rs4_array_mesh(false)),
            ("mixed_winding", flip_mesh_winding(&rs4_array_mesh(true), true)),
        ];
        for (label, m) in &meshes {
            let gs = plane_groups(m, 0.5, 1e-3);
            let occ = crate::geom::bvh::Occluder::new(m);

            // onCenter LS1→MP1：2 阶与 3 阶均只应剩 1 条真实一阶正面反射（x=0）
            for ord in [2u8, 3u8] {
                let res = image_sources(&occ, m, &gs, on_src, on_dst, &o, ord, 200_000);
                assert_eq!(res.taps.len(), 1, "{label} onCenter order={ord} 出现幽灵反射: {:?}", res.taps);
                assert_eq!(res.taps[0].order, 1);
                assert!(res.taps[0].point[0].abs() < 1e-6, "{label} 反射点未落在前表面 x=0: {:?}", res.taps[0].point);
            }
            // 0.2 mm 凸棱裙边扰动：同样严格 1 条
            let res_p = image_sources(&occ, m, &gs, on_src, on_dst_perturb, &o, 2, 200_000);
            assert_eq!(res_p.taps.len(), 1, "{label} 扰动工况出现凸棱 tol 泄漏: {:?}", res_p.taps);
            assert_eq!(res_p.taps[0].order, 1);

            // offCenter LS4→MP4（镜面点落在 13 cm 板缝内）：2 阶与 3 阶均严格 0 条反射
            for ord in [2u8, 3u8] {
                let res = image_sources(&occ, m, &gs, off_src, off_dst, &o, ord, 200_000);
                assert_eq!(res.taps.len(), 0, "{label} offCenter order={ord} 出现幽灵反射: {:?}", res.taps);
            }

            // 供 Baker Fresnel 近边补丁共用的背面接口：前表面放行、背表面（x=-0.025）必须拒绝
            let policies = plane_group_side_policies(&occ, m, &gs, off_src);
            let mut front_checked = 0usize;
            let mut back_checked = 0usize;
            for (gi, g) in gs.iter().enumerate() {
                if g.normal[0].abs() > 0.99 {
                    let x_plane = g.offset / g.normal[0];
                    let rej = group_rejects_backface(&occ, m, &gs, gi, off_src, off_dst);
                    let ds = dot(g.normal, off_src) - g.offset;
                    assert_eq!(rej, policies[gi].rejects_signed_dist(ds), "{label} 批量/单组 API 结果不一致");
                    if x_plane.abs() < 1e-4 {
                        assert!(!rej, "{label} 前表面 x=0 不应被拒绝 (policy={:?})", policies[gi]);
                        front_checked += 1;
                    } else if (x_plane + 0.025).abs() < 1e-4 {
                        assert!(rej, "{label} 背表面 x=-0.025 必须被拒绝 (policy={:?})", policies[gi]);
                        back_checked += 1;
                    }
                }
            }
            assert!(front_checked >= 1 && back_checked >= 1, "{label} 未检到前后大面");
        }
    }

    /// **单面闭合体 vs 合法双面薄板 vs 重合背靠背双面片**，且对闭合体绕向翻转完全不变。
    #[test]
    fn side_policy_distinguishes_closed_box_open_thin_plate_and_coincident_sheet() {
        let o = EarlyOpts { c: 343.0, tau_max: 0.2, tol: 1e-3 };
        let src_pos = [2.0, 0.2, 1.0];
        let dst_pos = [2.0, -0.2, 1.0];
        let src_neg = [-2.0, 0.2, 1.0];
        let dst_neg = [-2.0, -0.2, 1.0];

        // 1) 闭合 25 mm 厚板：分别测法向朝外与法向朝内（如 rs2_plate_1m_box.obj）
        for outward in [true, false] {
            let mut m = MeshData::default();
            push_box(&mut m, [0.0, -0.5, 0.5], [0.025, 0.5, 1.5], outward, "mdf", 0);
            let gs = plane_groups(&m, 0.5, 1e-3);
            let occ = crate::geom::bvh::Occluder::new(&m);
            let pols = plane_group_side_policies(&occ, &m, &gs, src_pos);
            let want_pol = if outward { FaceSidePolicy::FrontOnly } else { FaceSidePolicy::BackOnly };
            for (gi, g) in gs.iter().enumerate() {
                if g.normal[0].abs() > 0.99 {
                    let x_plane = g.offset / g.normal[0];
                    assert_eq!(pols[gi], want_pol, "outward={outward} x={x_plane}");
                    let rej_pos = group_rejects_backface(&occ, &m, &gs, gi, src_pos, dst_pos);
                    let rej_neg = group_rejects_backface(&occ, &m, &gs, gi, src_neg, dst_neg);
                    if (x_plane - 0.025).abs() < 1e-4 {
                        assert!(!rej_pos && rej_neg, "outward={outward} +x 面应在 +x 侧放行、-x 侧拒绝");
                    } else {
                        assert!(rej_pos && !rej_neg, "outward={outward} -x 面应在 +x 侧拒绝、-x 侧放行");
                    }
                }
            }
        }

        // 2) 合法开放零厚度双面薄板（单层两三角）：无论绕向 +x 还是 -x，两面均须放行
        for flip in [false, true] {
            let mut m = MeshData::default();
            for p in [[0.0, -0.5, 0.5], [0.0, 0.5, 0.5], [0.0, 0.5, 1.5], [0.0, -0.5, 1.5]] {
                m.verts.push(p);
            }
            let faces = if !flip { [[0, 1, 2], [0, 2, 3]] } else { [[0, 2, 1], [0, 3, 2]] };
            for f in faces {
                m.faces.push(f);
                m.mats.push("mdf".into());
                m.patches.push(0);
            }
            let gs = plane_groups(&m, 0.5, 1e-3);
            let occ = crate::geom::bvh::Occluder::new(&m);
            let pols = plane_group_side_policies(&occ, &m, &gs, src_pos);
            assert_eq!(pols, vec![FaceSidePolicy::DoubleSided]);
            assert!(!group_rejects_backface(&occ, &m, &gs, 0, src_pos, dst_pos));
            assert!(!group_rejects_backface(&occ, &m, &gs, 0, src_neg, dst_neg));
            assert_eq!(first_order_with(&occ, &m, &gs, src_pos, dst_pos, &o).len(), 1);
            assert_eq!(first_order_with(&occ, &m, &gs, src_neg, dst_neg, &o).len(), 1);
        }

        // 3) 显式重合背靠背零厚度双面片（x=0 上正反两面各一组）：每侧只计 1 条、不双计、无共面高阶幽灵
        let mut m = MeshData::default();
        for p in [[0.0, -0.5, 0.5], [0.0, 0.5, 0.5], [0.0, 0.5, 1.5], [0.0, -0.5, 1.5]] {
            m.verts.push(p);
        }
        for f in [[0, 1, 2], [0, 2, 3], [0, 2, 1], [0, 3, 2]] {
            m.faces.push(f);
            m.mats.push("mdf".into());
            m.patches.push(0);
        }
        let gs = plane_groups(&m, 0.5, 1e-3);
        assert_eq!(gs.len(), 2, "背靠背双面片应拆为正反 2 个平面组");
        let occ = crate::geom::bvh::Occluder::new(&m);
        for (src, dst) in [(src_pos, dst_pos), (src_neg, dst_neg)] {
            let r1 = first_order_with(&occ, &m, &gs, src, dst, &o);
            let r3 = image_sources(&occ, &m, &gs, src, dst, &o, 3, 10_000);
            assert_eq!(r1.len(), 1, "背靠背零厚双面片一阶不得双计");
            assert_eq!(r3.taps.len(), 1, "背靠背零厚双面片三阶不得出现共面幽灵反射: {:?}", r3.taps);
        }
    }

    /// **同向共面多组退化链（G1→G2→G1）**：手动构造两个同向共面平面组时，3 阶不得出现零长幽灵反射。
    #[test]
    fn coplanar_groups_order3_no_degenerate_ghosts() {
        let mut m = MeshData::default();
        for p in [[0.0, -1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0, 2.0], [0.0, -1.0, 2.0]] {
            m.verts.push(p);
        }
        m.faces.push([0, 1, 2]);
        m.faces.push([0, 2, 3]);
        m.mats.extend(["mdf".into(), "mdf".into()]);
        m.patches.extend([0, 1]);
        // 故意分成两个同向共面 PlaneGroup（模拟未合并共面片）
        let gs = vec![
            PlaneGroup { normal: [1.0, 0.0, 0.0], offset: 0.0, tris: vec![0, 1], area: 4.0, material: "mdf".into() },
            PlaneGroup { normal: [1.0, 0.0, 0.0], offset: 0.0, tris: vec![0, 1], area: 4.0, material: "mdf".into() },
        ];
        let occ = crate::geom::bvh::Occluder::new(&m);
        let o = EarlyOpts { c: 343.0, tau_max: 0.2, tol: 1e-3 };
        let res = image_sources(&occ, &m, &gs, [2.0, 0.3, 1.0], [2.0, -0.3, 1.0], &o, 3, 10_000);
        assert!(res.taps.iter().all(|t| t.order == 1), "共面组出现了高阶退化幽灵反射: {:?}", res.taps);
    }

    /// **闭合房间 2 阶绕向不变性 + 非凸 L 形房间凹角外侧背面剔除**。
    #[test]
    fn closed_room_order2_winding_invariant_and_nonconvex_l_room_backface() {
        let o = EarlyOpts { c: 343.0, tau_max: 0.2, tol: 1e-3 };
        let src = [1.1, 0.7, 0.9];
        let dst = [2.9, 2.2, 1.7];

        let inward = box_mesh([0.0, 0.0, 0.0], [4.0, 3.0, 2.5]);
        let outward = flip_mesh_winding(&inward, false);
        let mixed = flip_mesh_winding(&inward, true);

        let mut ref_delays: Option<Vec<(u8, f64)>> = None;
        for (label, m) in [("inward", inward), ("outward", outward), ("mixed", mixed)] {
            let gs = plane_groups(&m, 0.5, 1e-3);
            let occ = crate::geom::bvh::Occluder::new(&m);
            let res = image_sources(&occ, &m, &gs, src, dst, &o, 2, 100_000);
            let o1 = res.taps.iter().filter(|t| t.order == 1).count();
            let o2 = res.taps.iter().filter(|t| t.order == 2).count();
            // 矩形房间一般位置解析解：1 阶 6 条，2 阶 6(对面)+12(邻面)=18 条
            assert_eq!((o1, o2), (6, 18), "{label} 鞋盒 1/2 阶条数应为 (6, 18)，实得 ({o1}, {o2})");
            let cur: Vec<(u8, f64)> = res.taps.iter().map(|t| (t.order, t.delay)).collect();
            if let Some(ref want) = ref_delays {
                for (a, b) in want.iter().zip(cur.iter()) {
                    assert_eq!(a.0, b.0, "{label} 阶数不一致");
                    assert!((a.1 - b.1).abs() < 1e-12, "{label} 延迟不一致 {} vs {}", a.1, b.1);
                }
            } else {
                ref_delays = Some(cur);
            }
        }

        // L 形非凸闭合房间：xy 轮廓 (0,0)-(4,0)-(4,2)-(2,2)-(2,4)-(0,4)，z ∈ [0, 3]
        // 凹角墙 W_x：x=2, y∈[2,4]（室内在 x<2，室外背面在 x>2）
        let build_l_room = |flip_all: bool| -> MeshData {
            let poly = [[0.0, 0.0], [4.0, 0.0], [4.0, 2.0], [2.0, 2.0], [2.0, 4.0], [0.0, 4.0]];
            let mut m = MeshData::default();
            for &[x, y] in &poly { m.verts.push([x, y, 0.0]); } // 0..6 底面
            for &[x, y] in &poly { m.verts.push([x, y, 3.0]); } // 6..12 顶面
            let mut add = |a: u32, b: u32, c: u32| {
                let tri = if flip_all { [a, c, b] } else { [a, b, c] };
                m.faces.push(tri);
                m.mats.push("wall".into());
                m.patches.push(0);
            };
            // 底面（法向 +z 朝内）：分成两块矩形 [0,4]×[0,2] 与 [0,2]×[2,4]
            add(0, 1, 2); add(0, 2, 3); add(0, 3, 5); add(3, 4, 5);
            // 顶面（法向 -z 朝内）
            add(6, 8, 7); add(6, 9, 8); add(6, 11, 9); add(9, 11, 10);
            // 6 面侧墙（法向朝内）
            for i in 0..6u32 {
                let j = (i + 1) % 6;
                add(i, j + 6, j);
                add(i, i + 6, j + 6);
            }
            m
        };
        // 源与听点均在右翼 (x > 2, y < 2)：处于凹角墙 W_x (x=2, y∈[2,4]) 的室外背面侧 (x > 2)
        let l_src = [3.0, 0.8, 1.5];
        let l_dst = [3.2, 1.4, 1.5];
        for flip in [false, true] {
            let m = build_l_room(flip);
            let gs = plane_groups(&m, 0.5, 1e-3);
            let occ = crate::geom::bvh::Occluder::new(&m);
            let wx = gs.iter().position(|g| {
                g.normal[0].abs() > 0.99 && ((g.offset / g.normal[0]) - 2.0).abs() < 1e-4
            }).expect("应找到 L 形房凹角墙 x=2");
            assert!(
                group_rejects_backface(&occ, &m, &gs, wx, l_src, l_dst),
                "flip={flip} L 形房凹角墙 x=2 的室外背面必须被拒绝"
            );
        }
    }

    /// **闭合房间（朝内）+ 室内闭合障碍物（也朝内，模拟 room1.obj）+ 室内开放薄挡板**。
    #[test]
    fn room_with_interior_inward_furniture_and_open_baffle() {
        let mut m = box_mesh([0.0, 0.0, 0.0], [6.0, 5.0, 3.0]); // 房间：法向朝内
        push_box(&mut m, [4.0, 1.5, 0.0], [5.0, 3.5, 1.5], false, "wood", 10); // 障碍物：故意也法向朝内！
        // 室内开放薄挡板 x=2.0，法向 +x，但源在 x=1.0（-x 侧）
        let base = m.verts.len() as u32;
        for p in [[2.0, 0.5, 0.5], [2.0, 1.5, 0.5], [2.0, 1.5, 1.5], [2.0, 0.5, 1.5]] {
            m.verts.push(p);
        }
        for f in [[0u32, 1, 2], [0, 2, 3]] {
            m.faces.push([base + f[0], base + f[1], base + f[2]]);
            m.mats.push("baffle".into());
            m.patches.push(20);
        }
        let gs = plane_groups(&m, 0.5, 1e-3);
        let occ = crate::geom::bvh::Occluder::new(&m);
        let src = [1.0, 1.0, 1.0];
        let dst = [1.2, 2.5, 1.0];
        let pols = plane_group_side_policies(&occ, &m, &gs, src);

        // 障碍物前表面 x=4.0（法向朝内即 +x，空气在 -x 侧 ⇒ BackOnly，必须允许 src 在 x=1.0 侧）
        let furn_front = gs.iter().position(|g| {
            g.material == "wood" && g.normal[0].abs() > 0.99 && ((g.offset / g.normal[0]) - 4.0).abs() < 1e-4
        }).expect("缺障碍物前表面 x=4");
        assert_eq!(pols[furn_front], FaceSidePolicy::BackOnly);
        assert!(!group_rejects_backface(&occ, &m, &gs, furn_front, src, dst));

        // 障碍物背表面 x=5.0（空气在 +x 侧 ⇒ 必须拒绝 src 在 x=1.0 侧）
        let furn_back = gs.iter().position(|g| {
            g.material == "wood" && g.normal[0].abs() > 0.99 && ((g.offset / g.normal[0]) - 5.0).abs() < 1e-4
        }).expect("缺障碍物背表面 x=5");
        assert_eq!(pols[furn_back], FaceSidePolicy::BackOnly);
        assert!(group_rejects_backface(&occ, &m, &gs, furn_back, src, dst));

        // 开放薄挡板 x=2.0 ⇒ DoubleSided，-x 侧允许反射
        let baffle = gs.iter().position(|g| g.material == "baffle").expect("缺薄挡板");
        assert_eq!(pols[baffle], FaceSidePolicy::DoubleSided);
        assert!(!group_rejects_backface(&occ, &m, &gs, baffle, src, dst));
    }

    /// **RS3 有厚度平行板（两块 25 mm 闭合盒）**：正/反绕向下 1–4 阶均恰好 8 条，零背面与零边角幽灵。
    #[test]
    fn rs3_thick_parallel_plates_multi_order_no_backface() {
        let o = EarlyOpts { c: 343.0, tau_max: 0.4, tol: 1e-3 };
        let src = [3.0, 0.0, 1.02];
        let dst = [7.0, 0.0, 1.02];
        for outward in [true, false] {
            let mut m = MeshData::default();
            push_box(&mut m, [-0.0125, -1.0, 0.02], [0.0125, 1.0, 2.02], outward, "mdf", 0);
            push_box(&mut m, [9.9875, -1.0, 0.02], [10.0125, 1.0, 2.02], outward, "mdf", 1);
            let gs = plane_groups(&m, 0.5, 1e-3);
            let occ = crate::geom::bvh::Occluder::new(&m);
            let res = image_sources(&occ, &m, &gs, src, dst, &o, 4, 200_000);
            assert!(!res.truncated);
            assert_eq!(res.taps.len(), 8, "outward={outward} 1–4 阶应恰好 8 条，实得 {}", res.taps.len());
            for ord in 1..=4u8 {
                assert_eq!(res.taps.iter().filter(|t| t.order == ord).count(), 2,
                           "outward={outward} 第 {ord} 阶应有 2 条");
            }
        }
    }

    /// **未焊接重复顶点闭合盒 + 亚毫米超薄闭合板（厚 0.2 mm < o.tol）**：
    /// 即使遮挡容差 `d - o.tol` 跳过前表面、且顶点未焊接，仍须绕向无关地拒掉背面、放行正面。
    #[test]
    fn unwelded_and_ultrathin_closed_plates_reject_backface_winding_invariant() {
        let o = EarlyOpts { c: 343.0, tau_max: 0.2, tol: 1e-3 };
        let src = [2.0, 0.3, 1.0];
        let dst = [2.0, -0.3, 1.0];

        // 1) 构造 0.2 mm 超薄闭合盒，并将所有三角形拆成独立未焊接顶点（polygon soup）
        for outward in [true, false] {
            let mut welded = MeshData::default();
            push_box(&mut welded, [-0.0002, -0.5, 0.5], [0.0, 0.5, 1.5], outward, "mdf", 0);
            let mut unwelded = MeshData::default();
            for ti in 0..welded.num_triangles() {
                let tri = welded.tri(ti);
                let b = unwelded.verts.len() as u32;
                unwelded.verts.extend_from_slice(&tri);
                unwelded.faces.push([b, b + 1, b + 2]);
                unwelded.mats.push(welded.mats[ti].clone());
                unwelded.patches.push(welded.patches[ti]);
            }
            let gs = plane_groups(&unwelded, 0.5, 1e-4);
            let occ = crate::geom::bvh::Occluder::new(&unwelded);
            let r1 = first_order_with(&occ, &unwelded, &gs, src, dst, &o);
            let r2 = image_sources(&occ, &unwelded, &gs, src, dst, &o, 2, 100_000);
            assert_eq!(r1.len(), 1, "outward={outward} 超薄未焊接盒一阶应恰好 1 条（背面被拒），实得 {}", r1.len());
            assert!(r1[0].point[0].abs() < 1e-6, "一阶反射应落在前表面 x=0，实得 {:?}", r1[0].point);
            assert_eq!(r2.taps.len(), 1, "outward={outward} 超薄未焊接盒二阶不得出幽灵反射，实得 {}", r2.taps.len());
        }
    }

    #[test]
    fn partition_on_floor_blocks_symmetric_seam_reflection() {
        // Floor at z=0, partition at exact midpoint x=5.4995, z in [0, 2.066].
        // Symmetric src=(2.487,2.985,1.235) and dst=(8.512,2.985,1.235) have floor reflection
        // point at (5.4995, 2.985, 0.0) -- right on the partition-floor seam.
        // The solid partition must block this floor reflection (zero leak under the wall).
        let mut m = MeshData::default();
        m.verts = vec![
            [-4.0, 0.0, 0.0], [15.0, 0.0, 0.0], [15.0, 6.0, 0.0], [-4.0, 6.0, 0.0],
            [5.4995, 0.0, 0.0], [5.4995, 6.0, 0.0], [5.4995, 6.0, 2.066], [5.4995, 0.0, 2.066],
        ];
        m.faces = vec![[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]];
        m.mats = vec!["floor".into(), "floor".into(), "wall".into(), "wall".into()];
        m.patches = vec![0, 0, 1, 1];
        let gs = plane_groups(&m, 0.5, 1e-3);
        let occ = crate::geom::bvh::Occluder::new(&m);
        let o = EarlyOpts::default();
        let src = [2.487, 2.985, 1.235];
        let dst = [8.512, 2.985, 1.235];
        let r1 = first_order_with(&occ, &m, &gs, src, dst, &o);
        let r2 = image_sources(&occ, &m, &gs, src, dst, &o, 1, 10_000);
        assert!(r1.is_empty(), "first_order must block floor reflection at partition seam, got {}", r1.len());
        assert!(r2.taps.is_empty(), "image_sources must block floor reflection at partition seam, got {}", r2.taps.len());
    }
}
