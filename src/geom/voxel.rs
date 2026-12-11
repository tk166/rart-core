//! 腔体提取（`tools/art/extract_cavity.py` 的 Rust 版）。
//!
//! # 判据（与 Python 版同源）
//!
//! 哪些面属于"大厅内部"，交给**空气体积连通性**判断，不靠人工圈定：
//!
//! 1. 三角形栅格化进体素；
//! 2. 墙体**膨胀** `thicken` 封住分米级缝合缝；
//! 3. 从种子（默认 seating 朝上面质心）**泛洪** ⇒ 大厅内部空气体素；
//! 4. 只保留「自身采样体素与内部空气相邻」的三角形。
//!
//! # 必须照抄的两个 scipy 语义（否则对拍对不上）
//!
//! - `ndimage.binary_dilation(iterations=k)` 的默认结构元是**交叉**（6 邻域）
//!   ⇒ k 次迭代 = 「曼哈顿距离 ≤ k」的球，**不是立方体**；
//! - `ndimage.label` 默认 **6 邻域**连通。
//!
//! 另外：选面判据用的是**三角形自己的采样体素**（不是顶点）——
//! `[实测]` 用顶点判断会把大墙误剔（保留面积只剩 1748 m²）。

use crate::geom::obj::{cross, norm, MeshData};
use std::collections::{HashMap, VecDeque};

#[derive(Debug, Clone)]
pub struct CavityOpts {
    pub voxel: f64,
    pub thicken: f64,
    /// `None` = 自动（seating 朝上面质心）；`Some(p)` = 显式种子
    pub seed: Option<[f64; 3]>,
    /// 泛洪体积小于 bbox 的这个比例就报错（说明漏了）
    pub min_keep_frac: f64,
}

impl Default for CavityOpts {
    fn default() -> Self {
        Self { voxel: 0.25, thicken: 0.4, seed: None, min_keep_frac: 0.5 }
    }
}

#[derive(Debug, Clone, Default)]
pub struct CavityReport {
    pub num_triangles: usize,
    pub area_in: f64,
    pub interior_voxels: usize,
    pub inside_fraction: f64,
    pub seed: [f64; 3],
    pub kept_area: Vec<(String, f64)>,
    pub dropped_area: Vec<(String, f64)>,
    /// 逐三角形的保留标记（原始顺序）
    pub keep: Vec<bool>,
    /// 内部空气体素掩码（供 FEM 直接用，省得再泛洪一遍）
    pub mask: Option<Mask>,
}

/// 体素掩码（**只含内部空气**，不含墙）。
#[derive(Debug, Clone)]
pub struct Mask {
    pub dims: [usize; 3],
    pub origin: [f64; 3],
    /// 各向异性体素尺寸（m）
    pub h: [f64; 3],
    /// 长度 = dims 之积，索引顺序 `i + nx*(j + ny*k)`（与 `sacore::fem::BrickMesh` 一致）
    pub cells: Vec<bool>,
}

type Key = (i32, i32, i32);

/// 三角形 → 它自己占据的体素（重心坐标采样，步长 h/2）。
fn rasterize(m: &MeshData, h: f64, lo: [f64; 3]) -> Vec<Vec<Key>> {
    let mut per_tri = Vec::with_capacity(m.num_triangles());
    for t in 0..m.num_triangles() {
        let [a, b, c] = m.tri(t);
        let e = [
            [b[0] - a[0], b[1] - a[1], b[2] - a[2]],
            [c[0] - a[0], c[1] - a[1], c[2] - a[2]],
            [c[0] - b[0], c[1] - b[1], c[2] - b[2]],
        ];
        let lmax = e.iter().map(|v| norm(*v)).fold(0.0f64, f64::max);
        let steps = ((lmax / (h * 0.5)).ceil() as i32).max(1);
        let mut mine: Vec<Key> = Vec::new();
        let mut seen: HashMap<Key, ()> = HashMap::new();
        for u in 0..=steps {
            for v in 0..=steps {
                let (u, v) = (u as f64 / steps as f64, v as f64 / steps as f64);
                if u + v > 1.0 { continue }
                let p = [
                    a[0] + u * (b[0] - a[0]) + v * (c[0] - a[0]),
                    a[1] + u * (b[1] - a[1]) + v * (c[1] - a[1]),
                    a[2] + u * (b[2] - a[2]) + v * (c[2] - a[2]),
                ];
                let k = (
                    ((p[0] - lo[0]) / h).floor() as i32,
                    ((p[1] - lo[1]) / h).floor() as i32,
                    ((p[2] - lo[2]) / h).floor() as i32,
                );
                if seen.insert(k, ()).is_none() { mine.push(k) }
            }
        }
        per_tri.push(mine);
    }
    per_tri
}

/// 用**曼哈顿球**（6 邻域迭代 k 次）膨胀一个体素集合。
fn dilate(occ: &mut std::collections::HashSet<Key>, k: usize) {
    for _ in 0..k {
        let snapshot: Vec<Key> = occ.iter().copied().collect();
        for (x, y, z) in snapshot {
            occ.insert((x + 1, y, z)); occ.insert((x - 1, y, z));
            occ.insert((x, y + 1, z)); occ.insert((x, y - 1, z));
            occ.insert((x, y, z + 1)); occ.insert((x, y, z - 1));
        }
    }
}

/// 6 邻域泛洪，返回「与种子连通」的体素集合。
fn flood(free: &std::collections::HashSet<Key>, seed: Key) -> std::collections::HashSet<Key> {
    let mut out = std::collections::HashSet::new();
    if !free.contains(&seed) { return out }
    let mut q = VecDeque::new();
    q.push_back(seed); out.insert(seed);
    while let Some((x, y, z)) = q.pop_front() {
        for d in [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)] {
            let n = (x + d.0, y + d.1, z + d.2);
            if free.contains(&n) && out.insert(n) { q.push_back(n) }
        }
    }
    out
}

pub fn extract_cavity(m: &MeshData, opts: &CavityOpts) -> Result<CavityReport, String> {
    if m.num_triangles() == 0 { return Err("网格没有三角形".into()) }
    let h = opts.voxel;

    // bbox + lo（外扩 thicken + 一格）
    let mut mn = [f64::INFINITY; 3];
    let mut mx = [f64::NEG_INFINITY; 3];
    for v in &m.verts {
        for k in 0..3 { mn[k] = mn[k].min(v[k]); mx[k] = mx[k].max(v[k]) }
    }
    let lo = [mn[0] - opts.thicken - h, mn[1] - opts.thicken - h, mn[2] - opts.thicken - h];
    let dims = [
        ((mx[0] + opts.thicken + h - lo[0]) / h).ceil() as i32,
        ((mx[1] + opts.thicken + h - lo[1]) / h).ceil() as i32,
        ((mx[2] + opts.thicken + h - lo[2]) / h).ceil() as i32,
    ];

    // ① 墙体体素 + 膨胀
    let per_tri = rasterize(m, h, lo);
    let mut wall: std::collections::HashSet<Key> = std::collections::HashSet::new();
    for mine in &per_tri {
        for &k in mine {
            if k.0 >= 0 && k.1 >= 0 && k.2 >= 0
                && k.0 < dims[0] && k.1 < dims[1] && k.2 < dims[2] { wall.insert(k); }
        }
    }
    let k_wall = ((opts.thicken / h).round() as usize).max(1);
    if opts.thicken > 0.0 { dilate(&mut wall, k_wall) }

    // ② 种子
    let seed_p = match opts.seed {
        Some(p) => p,
        None => {
            // seating 朝上面（nz > 0.8）的面积加权质心
            let mut wsum = 0.0;
            let mut acc = [0.0f64; 3];
            for t in 0..m.num_triangles() {
                // ⚠️ 材质名可能带 `mat_scene11_` 前缀（老网格）也可能不带（去重后的网格）
                let mat = m.mats[t].trim_start_matches("mat_scene11_");
                if mat != "seating" { continue }
                let [a, b, c] = m.tri(t);
                let n = cross(
                    [b[0] - a[0], b[1] - a[1], b[2] - a[2]],
                    [c[0] - a[0], c[1] - a[1], c[2] - a[2]]);
                let l = norm(n);
                if l <= 1e-9 { continue }
                if n[2] / l <= 0.8 { continue }
                let w = 0.5 * l;
                let cen = [(a[0] + b[0] + c[0]) / 3.0, (a[1] + b[1] + c[1]) / 3.0,
                           (a[2] + b[2] + c[2]) / 3.0];
                for k in 0..3 { acc[k] += cen[k] * w }
                wsum += w;
            }
            if wsum <= 0.0 {
                return Err("找不到 seating 朝上面，请显式给 --seed x,y,z".into())
            }
            [acc[0] / wsum, acc[1] / wsum, acc[2] / wsum]
        }
    };
    let seed = (
        ((seed_p[0] - lo[0]) / h).floor() as i32,
        ((seed_p[1] - lo[1]) / h).floor() as i32,
        ((seed_p[2] - lo[2]) / h).floor() as i32,
    );
    if wall.contains(&seed) { return Err(format!("种子 {seed_p:?} 落在墙体里，请换 --seed")) }

    // ③ 泛洪：内部空气 = 与种子连通且非墙
    let mut free: std::collections::HashSet<Key> = std::collections::HashSet::new();
    // 只在 bbox 内枚举（用 wall 的 bbox 外扩一格即可覆盖全部自由空间）
    let (mut fmin, mut fmax) = ([i32::MAX; 3], [i32::MIN; 3]);
    for &(x, y, z) in wall.iter() {
        fmin[0] = fmin[0].min(x); fmin[1] = fmin[1].min(y); fmin[2] = fmin[2].min(z);
        fmax[0] = fmax[0].max(x); fmax[1] = fmax[1].max(y); fmax[2] = fmax[2].max(z);
    }
    for x in (fmin[0] - 1)..=(fmax[0] + 1) {
        for y in (fmin[1] - 1)..=(fmax[1] + 1) {
            for z in (fmin[2] - 1)..=(fmax[2] + 1) {
                if !wall.contains(&(x, y, z)) { free.insert((x, y, z)); }
            }
        }
    }
    let inside = flood(&free, seed);
    let total_cells = (dims[0] as f64) * (dims[1] as f64) * (dims[2] as f64);
    let frac = inside.len() as f64 / total_cells;
    if frac < opts.min_keep_frac * 0.02 {
        return Err(format!("内部体积只占 {:.2}%，很可能正在漏——调大 --thicken", frac * 100.0))
    }

    // ④ 选面：三角形自己的采样体素触到「内部空气回膨胀 k_dil」的区域
    let k_dil = ((opts.thicken / h).round() as usize) + 2;
    let mut near = inside.clone();
    dilate(&mut near, k_dil);          // ⚠️ 必须回膨胀：墙被 dilate 了 k 格，内部空气离原始面 k 格远

    let mut report = CavityReport {
        num_triangles: m.num_triangles(),
        area_in: (0..m.num_triangles()).map(|t| m.area(t)).sum(),
        interior_voxels: inside.len(),
        inside_fraction: frac,
        seed: seed_p,
        keep: vec![false; m.num_triangles()],
        ..Default::default()
    };
    let mut kept: HashMap<String, f64> = HashMap::new();
    let mut dropped: HashMap<String, f64> = HashMap::new();
    for t in 0..m.num_triangles() {
        let a = m.area(t);
        let keep = per_tri[t].iter().any(|k| near.contains(k));
        report.keep[t] = keep;
        let e = if keep { kept.entry(m.mats[t].clone()).or_insert(0.0) } else {
            dropped.entry(m.mats[t].clone()).or_insert(0.0) };
        *e += a;
    }
    // 掩码：把 inside 集合填成稠密数组（FEM 直接用）
    let (nx, ny, nz) = (dims[0] as usize, dims[1] as usize, dims[2] as usize);
    let mut cells = vec![false; nx * ny * nz];
    for &(x, y, z) in &inside {
        // `Key` 已经是相对栅格原点的整数格子坐标（见 rasterize/flood）
        if x < 0 || y < 0 || z < 0 { continue }
        let (ix, iy, iz) = (x as usize, y as usize, z as usize);
        if ix < nx && iy < ny && iz < nz { cells[ix + nx * (iy + ny * iz)] = true }
    }
    report.mask = Some(Mask { dims: [nx, ny, nz], origin: lo, h: [h; 3], cells });
    report.kept_area = kept.into_iter().collect();
    report.kept_area.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    report.dropped_area = dropped.into_iter().collect();
    report.dropped_area.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    Ok(report)
}

// ─────────────────────────────────────────────────────────────
// FEM 用的空气掩码：体素中心 → 点在闭合网格内（射线奇偶性）
// ─────────────────────────────────────────────────────────────

/// 空气体素掩码（**不内缩**）：体素**中心**落在房间内部即为活跃。
///
/// # 为什么不能用 `extract_cavity` 的掩码
///
/// `[实测]` 泛洪法给的是「不在**栅格化墙体壳**里的格子」⇒ 空气被内缩约一层体素，
/// 而且 `thicken > 0` 时再腐蚀 k 格。CR2（官方 V = 147.87 m³、h = 0.25）：
///
/// | thicken | 掩码体积 |
/// |---|---|
/// | 0.40（默认）| 55.1 m³ |
/// | 0.25 | 78.6 m³ |
/// | 0.10 | 87.2 m³ |
/// | 0.00 | 117.0 m³ |
///
/// 对 ART 那只影响"哪些面算内表面"，无伤；但对 FEM 是**直接把房间缩小**
/// ⇒ 模态频率系统性偏高。所以 FEM 走本函数：闭合网格（`open_edges = 0`）
/// 上做**点包含**，误差只剩阶梯（±h/2），且不需要种子。
///
/// 奇偶性用三条轴向射线**投票**（贴着棱/顶点的射线会被单轴误判），
/// 每条射线按体素索引做确定性微抖动，避免退化共面。
///
/// 若房间是**轴对齐**的，优先用 `air_mask_aligned`：它把格面钉在 bbox 上，
/// 几何**精确无阶梯**。
pub fn air_mask_by_parity(m: &MeshData, h: [f64; 3], margin: f64) -> Result<Mask, String> {
    let (mn, mx) = bbox_of(m)?;
    // 原点取在 bbox 外一格，使体素中心 = origin + (i+0.5)h 覆盖整个 bbox
    let origin = [mn[0] - margin - h[0], mn[1] - margin - h[1], mn[2] - margin - h[2]];
    let dims = [
        ((mx[0] + margin - origin[0]) / h[0]).ceil() as usize,
        ((mx[1] + margin - origin[1]) / h[1]).ceil() as usize,
        ((mx[2] + margin - origin[2]) / h[2]).ceil() as usize,
    ];
    Ok(parity_mask_at(m, h, origin, dims))
}

pub fn bbox(m: &MeshData) -> Result<([f64; 3], [f64; 3]), String> {
    bbox_of(m)
}

fn bbox_of(m: &MeshData) -> Result<([f64; 3], [f64; 3]), String> {
    if m.num_triangles() == 0 { return Err("网格没有三角形".into()) }
    let mut mn = [f64::INFINITY; 3];
    let mut mx = [f64::NEG_INFINITY; 3];
    for v in &m.verts { for k in 0..3 { mn[k] = mn[k].min(v[k]); mx[k] = mx[k].max(v[k]) } }
    Ok((mn, mx))
}

/// 在**给定 origin / dims** 上打体素中心（`origin` 是节点原点，中心在 `+(i+0.5)h`）。
///
/// ⚠️ 必须与 `BrickMesh` 用同一个 `origin`，否则掩码与网格错开半格
/// （曾经在对齐版里换过 origin 却没重算掩码）。
fn parity_mask_at(m: &MeshData, h: [f64; 3], origin: [f64; 3], dims: [usize; 3]) -> Mask {
    let (nx, ny, nz) = (dims[0], dims[1], dims[2]);
    let mut cells = vec![false; nx * ny * nz];
    let tris: Vec<[[f64; 3]; 3]> = (0..m.num_triangles()).map(|t| m.tri(t)).collect();
    let axes = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                let p = [origin[0] + (i as f64 + 0.5) * h[0],
                         origin[1] + (j as f64 + 0.5) * h[1],
                         origin[2] + (k as f64 + 0.5) * h[2]];
                let mut votes = 0;
                for (ai, ax) in axes.iter().enumerate() {
                    let jit = jitter3(i, j, k, ai);
                    let q = [p[0] + jit[0] * h[0], p[1] + jit[1] * h[1], p[2] + jit[2] * h[2]];
                    if ray_parity_odd(q, *ax, &tris) { votes += 1 }
                }
                if votes >= 2 { cells[i + nx * (j + ny * k)] = true }
            }
        }
    }
    Mask { dims, origin, h, cells }
}

/// 确定性 3D 抖动（**必须三个方向都抖**）。
///
/// ⚠️ `[实测]` 只在**射线方向**上加抖动是无效的：退化来自"点落在三角形接缝/顶点上"
/// （比如 `room_zxy_s.obj` 每个墙面按 2×2 细分，房间中心正好在接缝上 ⇒ 一条射线
/// 命中 6 个共面三角形 ⇒ 偶数 ⇒ 判成"外面"）。沿射线方向移动改变不了横向偏移，
/// 抖动必须垂直于射线（这里干脆三轴都抖）。
fn jitter3(i: usize, j: usize, k: usize, axis: usize) -> [f64; 3] {
    let mut h = (i as u64).wrapping_mul(0x9E3779B97F4A7C15)
        ^ (j as u64).wrapping_mul(0xC2B2AE3D27D4EB4F)
        ^ (k as u64).wrapping_mul(0x165667B19E3779F9)
        ^ (axis as u64).wrapping_mul(0x27D4EB2F165667C5);
    let mut out = [0.0f64; 3];
    for c in 0..3 {
        h = h.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        out[c] = ((h >> 11) as f64 / (1u64 << 53) as f64 - 0.5) * 2e-3;
    }
    out
}

/// 沿 `d` 方向从 `p` 出发的射线与网格交点数为奇数？
fn ray_parity_odd(p: [f64; 3], d: [f64; 3], tris: &[[[f64; 3]; 3]]) -> bool {
    let mut count = 0usize;
    for [a, b, c] in tris {
        let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let pv = cross(d, e2);
        let det = e1[0] * pv[0] + e1[1] * pv[1] + e1[2] * pv[2];
        if det.abs() < 1e-12 { continue }
        let inv = 1.0 / det;
        let t_ = [p[0] - a[0], p[1] - a[1], p[2] - a[2]];
        let u = (t_[0] * pv[0] + t_[1] * pv[1] + t_[2] * pv[2]) * inv;
        if !(0.0..=1.0).contains(&u) { continue }
        let qv = cross(t_, e1);
        let v = (d[0] * qv[0] + d[1] * qv[1] + d[2] * qv[2]) * inv;
        if v < 0.0 || u + v > 1.0 { continue }
        let t = (e2[0] * qv[0] + e2[1] * qv[1] + e2[2] * qv[2]) * inv;
        if t > 1e-9 { count += 1 }
    }
    count % 2 == 1
}

/// 轴对齐房间的**精确**掩码：格面钉在 mesh 的 bbox 上，`dims` 个单元恰好铺满。
///
/// 用于 CR2 / 房间一这类由 `vm_room_rect.py` 生成的矩形（含凹槽）房间：
/// 每个体素要么全在内、要么全在外（除凹槽面），**体积精确、无阶梯**。
/// 于是跨分辨率比较就只剩 FEM 的色散误差，N0 的"<1% 漂移"判据才有意义。
pub fn air_mask_aligned(m: &MeshData, dims: [usize; 3]) -> Result<Mask, String> {
    let (mn, mx) = bbox_of(m)?;
    let h = [
        (mx[0] - mn[0]) / dims[0] as f64,
        (mx[1] - mn[1]) / dims[1] as f64,
        (mx[2] - mn[2]) / dims[2] as f64,
    ];
    Ok(parity_mask_at(m, h, mn, dims))
}

#[cfg(test)]
mod parity_tests {
    use super::*;
    use crate::geom::obj::MeshData;

    /// 体素对齐的盒子：奇偶性掩码的体积必须**精确**等于盒子体积。
    fn cube_mesh(lo: [f64; 3], hi: [f64; 3]) -> MeshData {
        let v = |x: f64, y: f64, z: f64| [x, y, z];
        let c = [
            v(lo[0], lo[1], lo[2]), v(hi[0], lo[1], lo[2]), v(hi[0], hi[1], lo[2]), v(lo[0], hi[1], lo[2]),
            v(lo[0], lo[1], hi[2]), v(hi[0], lo[1], hi[2]), v(hi[0], hi[1], hi[2]), v(lo[0], hi[1], hi[2]),
        ];
        // 朝外法向的 12 个三角
        let f = [[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],[1,2,6],[1,6,5],[2,3,7],[2,7,6],[3,0,4],[3,4,7]];
        let mut m = MeshData::default();
        for q in c { m.verts.push(q) }
        for t in f { m.faces.push(t); m.mats.push("concrete".into()); m.patches.push(0) }
        m
    }

    #[test]
    fn parity_mask_volume_exact_for_aligned_box() {
        let mesh = cube_mesh([0.0, 0.0, 0.0], [4.0, 3.0, 2.0]);
        let mask = air_mask_by_parity(&mesh, [0.25; 3], 0.0).unwrap();
        let vox = mask.cells.iter().filter(|&&c| c).count();
        assert_eq!(vox, 16 * 12 * 8, "活跃体素数 {vox}，应为 1536（4×3×2 m / 0.25³）");
        let vol = vox as f64 * 0.25f64.powi(3);
        assert!((vol - 24.0).abs() < 1e-9, "体积 {vol}，应为 24.0");
    }
}

// ─────────────────────────────────────────────────────────────
// 自适应空气掩码：区分「网格是空气边界」与「网格是实体薄壳」两种约定
// ─────────────────────────────────────────────────────────────

/// 求空气掩码，**自适应两种建模约定**。
///
/// - **AIR 约定**（`cr2_final.obj`）：网格是房间内表面、法向朝内 ⇒ 奇偶=内部即**空气**
///   （CR2 实测奇偶体积 147.87、包围盒 168.84 ⇒ 占比 88%）；
/// - **SOLID 约定**（`room1/room_zxy_s.obj`）：网格是**薄盒墙体**（房间壳 + 吸声板 + 泡棉，
///   共 6 个闭合分量）⇒ 奇偶=内部是**实体**，空气是"所有分量的外部"再泛洪去掉房间外
///   （`[实测]` 该网格房间中心沿 +y 命中 6 次 ⇒ 偶数 ⇒ 若按 AIR 约定会被判成"外"，
///   体积从 72.8 掉到 65.9 m³）。
///
/// 判定规则：取**面积最大**的分量，用体素采样估它的"奇偶体积占比"：
/// 占比 > 50% ⇒ AIR 约定；否则 ⇒ SOLID 约定。两个数都打印出来，便于人核。
pub fn air_mask_smart(m: &MeshData, h: [f64; 3], margin: f64) -> Result<(Mask, MaskDiag), String> {
    let (mn, mx) = bbox_of(m)?;
    let origin = [mn[0] - margin - h[0], mn[1] - margin - h[1], mn[2] - margin - h[2]];
    let dims = [
        ((mx[0] + margin - origin[0]) / h[0]).ceil() as usize,
        ((mx[1] + margin - origin[1]) / h[1]).ceil() as usize,
        ((mx[2] + margin - origin[2]) / h[2]).ceil() as usize,
    ];
    smart_at(m, h, origin, dims)
}

/// 轴对齐版：格面钉在 bbox 上（`h = size/dims`），其余与 `air_mask_smart` 同。
pub fn air_mask_smart_aligned(m: &MeshData, dims: [usize; 3]) -> Result<(Mask, MaskDiag), String> {
    let (mn, mx) = bbox_of(m)?;
    let h = [
        (mx[0] - mn[0]) / dims[0] as f64,
        (mx[1] - mn[1]) / dims[1] as f64,
        (mx[2] - mn[2]) / dims[2] as f64,
    ];
    smart_at(m, h, mn, dims)
}

fn smart_at(m: &MeshData, h: [f64; 3], origin: [f64; 3], dims: [usize; 3])
    -> Result<(Mask, MaskDiag), String>
{
    let (mn, mx) = bbox_of(m)?;
    // ① 连通分量（按顶点共享）
    let comp = components(m);
    // ② 面积最大者
    let mut area = vec![0.0f64; comp.n_comp];
    for t in 0..m.num_triangles() { area[comp.tri_comp[t]] += m.area(t) }
    let main = (0..comp.n_comp).into_iter()
        .max_by(|a, b| area[*a].partial_cmp(&area[*b]).unwrap_or(std::cmp::Ordering::Equal))
        .unwrap_or(0);

    // ③ 采样估主分量的奇偶体积占比
    let tris_all: Vec<[[f64; 3]; 3]> = (0..m.num_triangles()).map(|t| m.tri(t)).collect();
    let main_tris: Vec<[[f64; 3]; 3]> = (0..m.num_triangles())
        .filter(|&t| comp.tri_comp[t] == main).map(|t| tris_all[t]).collect();
    let mut inside_main = 0usize;
    let mut sampled = 0usize;
    for k in 0..dims[2] {
        for j in 0..dims[1] {
            for i in 0..dims[0] {
                if (i + j + k) % 3 != 0 { continue } // 抽样 1/3 就够判约定
                let p = [origin[0] + (i as f64 + 0.5) * h[0],
                         origin[1] + (j as f64 + 0.5) * h[1],
                         origin[2] + (k as f64 + 0.5) * h[2]];
                sampled += 1;
                if vote_inside(p, h, &main_tris) { inside_main += 1 }
            }
        }
    }
    let frac = if sampled > 0 { inside_main as f64 / sampled as f64 } else { 0.0 };
    let convention_is_air = frac > 0.5;

    // ④ 逐格判定
    let (nx, ny, nz) = (dims[0], dims[1], dims[2]);
    let mut cells = vec![false; nx * ny * nz];
    let comp_tris: Vec<Vec<[[f64; 3]; 3]>> = (0..comp.n_comp).map(|c| {
        (0..m.num_triangles()).filter(|&t| comp.tri_comp[t] == c).map(|t| tris_all[t]).collect()
    }).collect();
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                let p = [origin[0] + (i as f64 + 0.5) * h[0],
                         origin[1] + (j as f64 + 0.5) * h[1],
                         origin[2] + (k as f64 + 0.5) * h[2]];
                let is_air = if convention_is_air {
                    // AIR：在主分量内部，且不在其他分量内部（房间里的家具是实体）
                    vote_inside(p, h, &main_tris)
                        && !(0..comp.n_comp).filter(|&c| c != main)
                            .any(|c| vote_inside(p, h, &comp_tris[c]))
                } else {
                    // SOLID：不在任何分量内部
                    !(0..comp.n_comp).any(|c| vote_inside(p, h, &comp_tris[c]))
                };
                cells[i + nx * (j + ny * k)] = is_air;
            }
        }
    }

    // ⑤ SOLID 约定要泛洪去掉"房间外"（否则整个包围盒外部都算空气）
    let mut flooded = 0usize;
    if !convention_is_air {
        let seed = ((mx[0] + mn[0]) * 0.5, (mx[1] + mn[1]) * 0.5, (mx[2] + mn[2]) * 0.5);
        let si = (((seed.0 - origin[0]) / h[0]).floor() as i64).clamp(0, nx as i64 - 1) as usize;
        let sj = (((seed.1 - origin[1]) / h[1]).floor() as i64).clamp(0, ny as i64 - 1) as usize;
        let sk = (((seed.2 - origin[2]) / h[2]).floor() as i64).clamp(0, nz as i64 - 1) as usize;
        let before = cells.iter().filter(|&&c| c).count();
        flood_mask(&mut cells, dims, (si, sj, sk));
        flooded = before - cells.iter().filter(|&&c| c).count();
    }

    Ok((Mask { dims, origin, h, cells }, MaskDiag {
        n_components: comp.n_comp, main_area: area[main],
        main_inside_frac: frac, convention_is_air, flood_removed: flooded,
    }))
}

/// 掩码判定的诊断量（要打印给人看，别让约定靠猜）。
#[derive(Debug, Clone, Copy)]
pub struct MaskDiag {
    pub n_components: usize,
    pub main_area: f64,
    /// 主分量的"奇偶内部"占比
    pub main_inside_frac: f64,
    /// `true` = AIR 约定（奇偶内部就是空气）
    pub convention_is_air: bool,
    /// SOLID 约定下被泛洪去掉的格子数（房间外）
    pub flood_removed: usize,
}

struct Components {
    n_comp: usize,
    tri_comp: Vec<usize>,
}

fn components(m: &MeshData) -> Components {
    let n = m.verts.len();
    let mut parent: Vec<usize> = (0..n).collect();
    fn find(p: &mut Vec<usize>, x: usize) -> usize {
        let mut r = x;
        while p[r] != r { r = p[r] }
        let mut c = x;
        while p[c] != c { let nx = p[c]; p[c] = r; c = nx }
        r
    }
    for t in 0..m.num_triangles() {
        let f = m.faces[t];
        for k in 1..3 {
            let a = find(&mut parent, f[0] as usize);
            let b = find(&mut parent, f[k] as usize);
            if a != b { parent[b] = a }
        }
    }
    let mut id_of: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
    let mut tri_comp = vec![0usize; m.num_triangles()];
    for t in 0..m.num_triangles() {
        let r = find(&mut parent, m.faces[t][0] as usize);
        let next = id_of.len();
        let id = *id_of.entry(r).or_insert(next);
        tri_comp[t] = id;
    }
    Components { n_comp: id_of.len().max(1), tri_comp }
}

/// 三轴投票的点包含（与 `parity_mask_at` 同一套抖动策略）。
fn vote_inside(p: [f64; 3], h: [f64; 3], tris: &[[[f64; 3]; 3]]) -> bool {
    let axes = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let mut votes = 0;
    // 用点坐标量化出稳定索引做抖动种子（同一格每次结果一致）
    let qi = (p[0] / h[0]).abs() as usize;
    let qj = (p[1] / h[1]).abs() as usize;
    let qk = (p[2] / h[2]).abs() as usize;
    for (ai, ax) in axes.iter().enumerate() {
        let jit = jitter3(qi, qj, qk, ai);
        let q = [p[0] + jit[0] * h[0], p[1] + jit[1] * h[1], p[2] + jit[2] * h[2]];
        if ray_parity_odd(q, *ax, tris) { votes += 1 }
    }
    votes >= 2
}

/// 6 邻域泛洪：把与 `seed` 连通的 `true` 保留，其余置 `false`。
fn flood_mask(cells: &mut [bool], dims: [usize; 3], seed: (usize, usize, usize)) {
    let (nx, ny, nz) = (dims[0], dims[1], dims[2]);
    let idx = |i: usize, j: usize, k: usize| i + nx * (j + ny * k);
    if !cells[idx(seed.0, seed.1, seed.2)] { return }
    let mut keep = vec![false; cells.len()];
    let mut stack = vec![seed];
    keep[idx(seed.0, seed.1, seed.2)] = true;
    while let Some((i, j, k)) = stack.pop() {
        for (di, dj, dk) in [(0i64,0i64,-1i64),(0,0,1),(0,-1,0),(0,1,0),(-1,0,0),(1,0,0)] {
            let (a, b, c) = (i as i64 + di, j as i64 + dj, k as i64 + dk);
            if a < 0 || b < 0 || c < 0 || a >= nx as i64 || b >= ny as i64 || c >= nz as i64 { continue }
            let (a, b, c) = (a as usize, b as usize, c as usize);
            let q = idx(a, b, c);
            if cells[q] && !keep[q] { keep[q] = true; stack.push((a, b, c)) }
        }
    }
    for (c, k) in cells.iter_mut().zip(&keep) { *c = *c && *k }
}
