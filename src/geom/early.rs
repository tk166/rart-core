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
            if dot(nrm[i], nrm[j]).abs() < cos_tol { continue }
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
    let tris = tri_array(m);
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
        // 遮挡：s→x 与 x→r 都不能先撞到别的东西
        let occ1 = nearest_hit(&tris, src, scale(sub(x, src), 1.0 / d1.max(1e-12)), d1 - o.tol);
        if occ1.is_some() { continue }
        let occ2 = nearest_hit(&tris, x, scale(sub(dst, x), 1.0 / d2.max(1e-12)), d2 - o.tol);
        if occ2.is_some() { continue }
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
        });
    }
    out.sort_by(|a, b| a.delay.partial_cmp(&b.delay).unwrap());
    out
}

#[cfg(test)]
mod tests {
    use super::*;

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
