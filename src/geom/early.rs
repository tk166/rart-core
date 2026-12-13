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

use std::collections::BTreeMap;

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
        let material = mat_area.into_iter().max_by(|a, b| a.1.partial_cmp(&b.1).unwrap()).map(|x| x.0).unwrap_or_default();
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
pub fn first_order_with(
    occ: &crate::geom::bvh::Occluder<'_>,
    m: &MeshData, groups: &[PlaneGroup], src: [f64; 3], dst: [f64; 3], o: &EarlyOpts,
) -> Vec<EarlyTap> {
    let mut out = Vec::new();
    for (gi, g) in groups.iter().enumerate() {
        let n = g.normal;
        // 平面：n·x = g.offset ⇔ n·x − offset = 0 ⇒ 带符号距离 = n·x − offset
        let s = dot(n, src) - g.offset;
        let d = -g.offset;
        // 源与听点必须在同一侧（房间里 ⇒ 同侧），否则镜像是"穿过墙"的假解
        let r = dot(n, dst) - g.offset;
        if s * r <= 0.0 { continue }
        let img = [src[0] - 2.0 * s * n[0], src[1] - 2.0 * s * n[1], src[2] - 2.0 * s * n[2]];
        // 反射点：线段 img → dst 的平面交点
        let denom = dot(n, sub(dst, img));
        if denom.abs() < 1e-12 { continue }
        let t = (-dot(n, img) - d) / denom;
        if !(0.0..1.0).contains(&t) { continue }
        let x = [img[0] + t * (dst[0] - img[0]), img[1] + t * (dst[1] - img[1]), img[2] + t * (dst[2] - img[2])];
        let Some(hit_tri) = point_in_group_tri(m, g, x, o.tol) else { continue };
        // 入射角：入射线方向（从源指向反射点）与法向的夹角
        let inc_dir = scale(sub(x, src), 1.0 / norm(sub(x, src)).max(1e-12));
        let incidence = dot(inc_dir, n).abs().clamp(0.0, 1.0).acos();
        let d1 = norm(sub(x, src));
        let d2 = norm(sub(dst, x));
        let tau = (d1 + d2) / o.c;
        if tau > o.tau_max { continue }
        // 遮挡：s→x 与 x→r 都不能先撞到别的东西（BVH；`tmax = 长度 − tol` 与原语义一致）
        if occ.blocked_ray(src, scale(sub(x, src), 1.0 / d1.max(1e-12)), 1e-9, d1 - o.tol, None) { continue }
        if occ.blocked_ray(x, scale(sub(dst, x), 1.0 / d2.max(1e-12)), 1e-9, d2 - o.tol, None) { continue }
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
    out.sort_by(|a, b| a.delay.partial_cmp(&b.delay).unwrap());
    out
}

/// 多阶镜像源（Borish 1984）的结果与诊断。
pub struct ImageSources {
    pub taps: Vec<EarlyTap>,
    /// 探索过的候选数（= 递归节点数）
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
/// - **节点预算**：防止高阶爆炸；一旦触顶 `truncated = true`，调用方不许当完整结果用。
pub fn image_sources(
    occ: &crate::geom::bvh::Occluder<'_>, m: &MeshData, groups: &[PlaneGroup],
    src: [f64; 3], dst: [f64; 3], o: &EarlyOpts, max_order: u8, node_budget: usize,
) -> ImageSources {
    if max_order <= 1 { return ImageSources::first_order(occ, m, groups, src, dst, o) }
    let mut out: Vec<EarlyTap> = Vec::new();
    let mut nodes = 0usize;
    let mut truncated = false;
    let mut seq: Vec<usize> = Vec::with_capacity(max_order as usize);
    let mut imgs: Vec<[f64; 3]> = Vec::with_capacity(max_order as usize + 1);
    imgs.push(src);

    fn rec(
        seq: &mut Vec<usize>, imgs: &mut Vec<[f64; 3]>,
        occ: &crate::geom::bvh::Occluder<'_>, m: &MeshData, groups: &[PlaneGroup],
        src: [f64; 3], dst: [f64; 3], o: &EarlyOpts, max_order: u8,
        out: &mut Vec<EarlyTap>, nodes: &mut usize, budget: usize, truncated: &mut bool,
    ) {
        // ⚠️ `[踩过]` 第一版写成"只在恰好 == max_order 时验证"，浅阶全被丢掉
        // （两块平行板只出 4 阶结果）。正确做法：**每一层都验证并输出**。
        if !seq.is_empty() {
            if let Some(t) = validate(occ, m, groups, src, dst, o, seq, imgs) { out.push(t) }
        }
        if seq.len() as u8 >= max_order { return }
        for gi in 0..groups.len() {
            if seq.last() == Some(&gi) { continue }          // 同面不连续
            if *nodes >= budget { *truncated = true; return }
            *nodes += 1;
            let g = &groups[gi];
            let p = *imgs.last().unwrap();
            let d = dot(g.normal, p) - g.offset;
            let img = [p[0] - 2.0 * d * g.normal[0], p[1] - 2.0 * d * g.normal[1], p[2] - 2.0 * d * g.normal[2]];
            seq.push(gi);
            imgs.push(img);
            rec(seq, imgs, occ, m, groups, src, dst, o, max_order, out, nodes, budget, truncated);
            imgs.pop();
            seq.pop();
        }
    }
    rec(&mut seq, &mut imgs, occ, m, groups, src, dst, o, max_order, &mut out, &mut nodes, node_budget, &mut truncated);
    out.sort_by(|a, b| a.delay.partial_cmp(&b.delay).unwrap());
    ImageSources { taps: out, nodes, truncated }
}

/// 校验一条镜像序列是否对应真实可听路径，是则返回 tap。
#[allow(clippy::too_many_arguments)]
fn validate(
    occ: &crate::geom::bvh::Occluder<'_>, m: &MeshData, groups: &[PlaneGroup],
    src: [f64; 3], dst: [f64; 3], o: &EarlyOpts, seq: &[usize], imgs: &[[f64; 3]],
) -> Option<EarlyTap> {
    let n = seq.len();
    // 总路径长度 = |s_n − dst|
    let total = norm(sub(imgs[n], dst));
    if total / o.c > o.tau_max { return None }
    // 回推反射点
    let mut xs = vec![[0.0f64; 3]; n];
    let mut prev = dst;
    for k in (0..n).rev() {
        let g = &groups[seq[k]];
        let a = imgs[k + 1];
        let denom = dot(g.normal, sub(prev, a));
        if denom.abs() < 1e-12 { return None }
        let t = (g.offset - dot(g.normal, a)) / denom;
        if !(0.0..=1.0).contains(&t) { return None }
        let x = [a[0] + t * (prev[0] - a[0]), a[1] + t * (prev[1] - a[1]), a[2] + t * (prev[2] - a[2])];
        point_in_group_tri(m, g, x, o.tol)?;      // 反射点必须落在多边形内
        xs[k] = x;
        prev = x;
    }
    // 遮挡：逐段检查
    let mut chain = Vec::with_capacity(n + 2);
    chain.push(src);
    chain.extend_from_slice(&xs);
    chain.push(dst);
    for w in chain.windows(2) {
        let (a, b) = (w[0], w[1]);
        let d = norm(sub(b, a));
        if d < 1e-9 { continue }
        if occ.blocked_ray(a, scale(sub(b, a), 1.0 / d), 1e-9, d - o.tol, None) { return None }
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
    let hit_tri = point_in_group_tri(m, &groups[seq[0]], xs[0], o.tol)?;
    let d1 = norm(sub(xs[0], src));
    let d2 = norm(sub(dst, xs[n - 1]));
    let dir = scale(sub(dst, xs[n - 1]), 1.0 / d2.max(1e-12));
    Some(EarlyTap {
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
    })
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
}
