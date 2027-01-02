//! **网格导入前诊断（Preflight / Mesh Diagnostics）**。
//!
//! # 为什么要有它
//!
//! 导入的 OBJ / GLB 常常「看着像房间、其实是漏的」：缺一面墙、两块板叠在一起、
//! CAD 导出把 mm 当 m。烘焙一次要几十秒到几分钟，**这些错误必须在烘焙前拦下来**，
//! 并且要能**在 3D 里指出来**（漏缝画亮红、非流形画黄），而不是让用户去猜 T60 为什么不对。
//!
//! # 判据
//!
//! - **开口边 [`MeshPreflightReport::open_boundary_edges`]**：只被 1 个三角形使用的边
//!   ⇒ 光会从这里漏出去（ART 的 `escaped_rays > 0` 几乎总是这一条）；
//! - **非流形边 [`MeshPreflightReport::non_manifold_edges`]**：被 `> 2` 个三角形共用的边
//!   ⇒ 法向/朝向无定义；
//! - **退化三角形 [`MeshPreflightReport::degenerate_triangles`]**：面积 `< 1e-10 m²`
//!   （或顶点下标重复/越界）⇒ 法向 `NaN` 的源头；
//! - **[`MeshPreflightReport::is_watertight`]**：以上三者全为空且三角形数 `> 0`；
//! - **[`MeshPreflightReport::scale_warning`]**：最大跨度 `> 200 m` 或 `< 1 m`
//!   ⇒ 疑似 `mm / cm / m` 单位错配（一句话给出建议缩放因子）。
//!
//! # 复杂度
//!
//! `O(V + T)`：边分组走「按**小端顶点**分桶 + 桶内插入排序」，**不用 HashMap**
//! （`[实测]` 12 000 三角全量诊断 debug 下 ~1 ms；HashMap 版本慢 3~5 倍）。
//! 分桶结果 [`EdgeGroups`] 同时被 [`crate::geom::selection`] 的拓扑预计算复用。

use serde::{Deserialize, Serialize};

use crate::geom::obj::MeshData;

pub type V3 = [f64; 3];

/// 判定「退化三角形」的面积阈值（m²）：低于它法向已不可信。
pub const DEGENERATE_AREA_M2: f64 = 1e-10;
/// 缩放告警上界（m）：最大跨度超过它 ⇒ 疑似把 `mm`/`cm` 当成 `m`。
pub const SCALE_WARN_TOO_LARGE_M: f64 = 200.0;
/// 缩放告警下界（m）：最大跨度低于它 ⇒ 疑似把 `m` 当成 `cm`/`mm`。
pub const SCALE_WARN_TOO_SMALL_M: f64 = 1.0;

// ⚠️ 全部 `#[inline(always)]`：`cargo test` 是 **debug 构建**（opt-level 0），
//    普通 `#[inline]` 在 O0 会被忽略 ⇒ 12 000 三角的拓扑预计算会慢 3~5 倍。
//    `always` 走 LLVM 的 AlwaysInliner，O0 也生效（性能判据见 `selection` 的 12k 测试）。
#[inline(always)]
fn sub(a: V3, b: V3) -> V3 { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] }
#[inline(always)]
fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
#[inline(always)]
fn dot(a: V3, b: V3) -> f64 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }
#[inline(always)]
fn norm(a: V3) -> f64 { (dot(a, a)).sqrt() }

/// 一条无向边的规范键 `(min << 32) | max`；自环或下标越界 ⇒ `None`。
#[inline(always)]
fn edge_key(p: usize, q: usize, num_verts: usize) -> Option<u64> {
    if p == q {
        return None;
    }
    let (lo, hi) = if p < q { (p, q) } else { (q, p) };
    if hi >= num_verts {
        return None;
    }
    Some(((lo as u64) << 32) | hi as u64)
}

// ─────────────────────────────────────────────────────────────────────────────
// 共享的边分组（preflight 与 selection 共用，避免两份 HashMap 实现）
// ─────────────────────────────────────────────────────────────────────────────

/// 无哈希的边分组：**按小端顶点分桶**，桶内按大端顶点升序。
///
/// 一条无向边 `(p, q)` 规范成 `lo = min(p, q)`、`hi = max(p, q)`，放进 `lo` 的桶；
/// 桶内插入排序后，**相邻且 `hi` 相同的一串就是共用这条边的所有三角形**。
///
/// 桶长是顶点度数（流形网格 3~8），所以插入排序是 `O(1)`；整体 `O(T)` 且常数很小。
/// 顶点下标越界的边直接丢掉（同时会在 [`analyze_mesh_preflight`] 里记成退化三角形）。
#[derive(Debug, Clone, Default)]
pub(crate) struct EdgeGroups {
    /// 顶点 `v` 的桶区间 `start[v]..start[v + 1]`
    start: Vec<u32>,
    /// 边的大端顶点
    hi: Vec<u32>,
    /// 边所属三角形
    tri: Vec<u32>,
}

impl EdgeGroups {
    pub(crate) fn build(num_verts: usize, tris: &[[usize; 3]]) -> Self {
        if num_verts == 0 || tris.is_empty() {
            return Self::default();
        }
        // ── 0) 一次性规范化成「打包键」，后续两遍都只读它 ──
        // 无効边（自环 / 下标越界）记成 u64::MAX 占位，这样第 t 个三角形恒占 `3t..3t+3`，
        // 免去除法（debug 构建里 `i / 3` 是**真除法**，36 000 次就够贵了）。
        let mut keys: Vec<u64> = Vec::with_capacity(3 * tris.len());
        for f in tris {
            keys.push(edge_key(f[0], f[1], num_verts).unwrap_or(u64::MAX));
            keys.push(edge_key(f[1], f[2], num_verts).unwrap_or(u64::MAX));
            keys.push(edge_key(f[2], f[0], num_verts).unwrap_or(u64::MAX));
        }
        // ── 1) 计数（每个顶点作为小端有多少条边）──
        let mut start = vec![0u32; num_verts + 1];
        for k in &keys {
            if *k != u64::MAX {
                start[(*k >> 32) as usize + 1] += 1;
            }
        }
        for v in 0..num_verts {
            start[v + 1] += start[v];
        }
        let total = start[num_verts] as usize;
        if total == 0 {
            return Self { start, hi: Vec::new(), tri: Vec::new() };
        }
        // ── 2) 填充 ──
        let mut hi = vec![0u32; total];
        let mut tri = vec![0u32; total];
        let mut curs: Vec<u32> = start[..num_verts].to_vec();
        for (t, chunk) in keys.chunks_exact(3).enumerate() {
            for &k in chunk {
                if k == u64::MAX {
                    continue;
                }
                let lo = (k >> 32) as usize;
                let slot = curs[lo] as usize;
                hi[slot] = (k & 0xFFFF_FFFF) as u32;
                tri[slot] = t as u32;
                curs[lo] += 1;
            }
        }
        // ── 3) 桶内插入排序（桶极短：流形网格每顶点 3~8 条边）──
        for v in 0..num_verts {
            let (s, e) = (start[v] as usize, start[v + 1] as usize);
            for i in (s + 1)..e {
                let (h, t) = (hi[i], tri[i]);
                let mut j = i;
                while j > s && hi[j - 1] > h {
                    hi[j] = hi[j - 1];
                    tri[j] = tri[j - 1];
                    j -= 1;
                }
                hi[j] = h;
                tri[j] = t;
            }
        }
        Self { start, hi, tri }
    }

    /// 逐条**边**回调 `(lo, hi, 共用该边的三角形)`，`tri` 按三角形下标升序。
    ///
    /// 顺序确定（`lo` 升序、`hi` 升序）⇒ 诊断报告与拓扑对同一输入永远逐位相同。
    #[inline(always)]
    pub(crate) fn for_each_group(&self, mut f: impl FnMut(u32, u32, &[u32])) {
        let nv = self.start.len().saturating_sub(1);
        for v in 0..nv {
            let (s, e) = (self.start[v] as usize, self.start[v + 1] as usize);
            let mut i = s;
            while i < e {
                let hi = self.hi[i];
                let mut j = i + 1;
                while j < e && self.hi[j] == hi {
                    j += 1;
                }
                f(v as u32, hi, &self.tri[i..j]);
                i = j;
            }
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// 报告
// ─────────────────────────────────────────────────────────────────────────────

/// 网格导入前诊断结果（`rart-ar` 导入面板 / `rart-baker preflight --json` 共用）。
///
/// 坐标单位一律为 **m**、**Z 向上**（与 `geom` 其余模块一致）。
///
/// `#[derive(Default)]` + `#[serde(default)]` 是刻意的：JSON 侧少字段也能读（前向兼容）。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MeshPreflightReport {
    pub num_vertices: usize,
    pub num_triangles: usize,
    pub bbox_min: [f64; 3],
    pub bbox_max: [f64; 3],
    /// 三个轴向跨度（m）
    pub extents_m: [f64; 3],
    pub surface_area_m2: f64,
    /// 有向体积（m³）：闭合体向外绕序为正，开放网格无意义（仅作参考）
    pub signed_volume_m3: f64,
    /// **漏缝**：只被 1 个三角形使用的边（3D 里画亮红）
    pub open_boundary_edges: Vec<([f64; 3], [f64; 3])>,
    /// **非流形**：被 `> 2` 个三角形共用的边（3D 里画黄）
    pub non_manifold_edges: Vec<([f64; 3], [f64; 3])>,
    /// 退化三角形下标（面积 < [`DEGENERATE_AREA_M2`]、下标重复或越界）
    pub degenerate_triangles: Vec<usize>,
    /// 闭合、可定向 2-流形且无退化三角形 ⇒ 可直接烘焙
    pub is_watertight: bool,
    /// 单位疑似错配时的一句话建议（`mm / cm / m` 缩放）
    pub scale_warning: Option<String>,
}

impl MeshPreflightReport {
    /// 一行人类可读摘要（HUD / CLI 日志）。
    pub fn summary(&self) -> String {
        let mut s = format!(
            "{} 顶点 / {} 三角 / 面积 {:.3} m² / 体积 {:+.4} m³",
            self.num_vertices, self.num_triangles, self.surface_area_m2, self.signed_volume_m3
        );
        if self.is_watertight {
            s.push_str(" / 水密 ✓");
        } else {
            s.push_str(&format!(
                " / 开口 {} 条 / 非流形 {} 条 / 退化 {} 个",
                self.open_boundary_edges.len(),
                self.non_manifold_edges.len(),
                self.degenerate_triangles.len()
            ));
        }
        if let Some(w) = &self.scale_warning {
            s.push_str(" / ⚠ ");
            s.push_str(w);
        }
        s
    }

    /// 最大轴向跨度（m）；空网格返回 0。
    pub fn max_extent_m(&self) -> f64 {
        self.extents_m[0].max(self.extents_m[1]).max(self.extents_m[2])
    }
}

/// **网格导入前诊断**（`rart-ar` 导入面板、`rart-baker preflight` 的唯一实现）。
///
/// # 输入
///
/// - `verts`：顶点（m，Z 向上）；`tris`：三角形顶点下标（0 起）。
/// - 索引越界 / 顶点重复的三角形被记为**退化**，不会 panic。
///
/// # 输出
///
/// 见 [`MeshPreflightReport`]；开口边与非流形边都带**世界坐标端点**，可直接喂给 gizmos。
pub fn analyze_mesh_preflight(verts: &[[f64; 3]], tris: &[[usize; 3]]) -> MeshPreflightReport {
    let mut rep = MeshPreflightReport {
        num_vertices: verts.len(),
        num_triangles: tris.len(),
        ..MeshPreflightReport::default()
    };

    // ── bbox（同时检查 NaN/Inf：真实 CAD 导出里确实会遇到）──
    let mut bmin = [f64::INFINITY; 3];
    let mut bmax = [f64::NEG_INFINITY; 3];
    let mut non_finite = false;
    for v in verts {
        for k in 0..3 {
            let c = v[k];
            if !c.is_finite() {
                non_finite = true;
                continue;
            }
            if c < bmin[k] {
                bmin[k] = c;
            }
            if c > bmax[k] {
                bmax[k] = c;
            }
        }
    }
    if !(0..3).all(|k| bmin[k] <= bmax[k]) {
        bmin = [0.0; 3];
        bmax = [0.0; 3];
    }
    rep.bbox_min = bmin;
    rep.bbox_max = bmax;
    rep.extents_m = [bmax[0] - bmin[0], bmax[1] - bmin[1], bmax[2] - bmin[2]];

    // 体积取 bbox 中心做参考点：闭合体与参考点无关，但能大幅降低大坐标下的相消误差。
    let center = [
        0.5 * (bmin[0] + bmax[0]),
        0.5 * (bmin[1] + bmax[1]),
        0.5 * (bmin[2] + bmax[2]),
    ];

    // ── 逐三角形：面积 / 退化 / 有向体积 ──
    let mut area_sum = 0.0f64;
    let mut vol6 = 0.0f64;
    let mut degenerate = Vec::new();
    for (t, f) in tris.iter().enumerate() {
        let (a, b, c) = match (verts.get(f[0]), verts.get(f[1]), verts.get(f[2])) {
            (Some(&a), Some(&b), Some(&c)) => (a, b, c),
            _ => {
                degenerate.push(t);
                continue;
            }
        };
        let n = cross(sub(b, a), sub(c, a));
        let area = 0.5 * norm(n);
        if !(area > DEGENERATE_AREA_M2) {
            // NaN 也走这里（`!(x > eps)` 对 NaN 为真）⇒ 退化
            degenerate.push(t);
        }
        if area.is_finite() {
            area_sum += area;
        }
        vol6 += dot(sub(a, center), cross(sub(b, center), sub(c, center)));
    }
    rep.surface_area_m2 = area_sum;
    let vol = vol6 / 6.0;
    rep.signed_volume_m3 = if vol.is_finite() { vol } else { 0.0 };
    rep.degenerate_triangles = degenerate;

    // ── 边分类：开口（用 1 次）/ 非流形（> 2 次）──
    let groups = EdgeGroups::build(verts.len(), tris);
    let mut open = Vec::new();
    let mut non_manifold = Vec::new();
    groups.for_each_group(|lo, hi, ts| {
        if ts.len() == 1 {
            open.push((verts[lo as usize], verts[hi as usize]));
        } else if ts.len() > 2 {
            non_manifold.push((verts[lo as usize], verts[hi as usize]));
        }
    });
    rep.open_boundary_edges = open;
    rep.non_manifold_edges = non_manifold;

    rep.is_watertight = rep.num_triangles > 0
        && rep.open_boundary_edges.is_empty()
        && rep.non_manifold_edges.is_empty()
        && rep.degenerate_triangles.is_empty();

    rep.scale_warning = scale_warning_for(&rep, non_finite);
    rep
}

/// [`analyze_mesh_preflight`] 的 [`MeshData`] 版本（`rart-baker` 直接拿 `load_obj` 的结果调用）。
pub fn analyze_mesh_preflight_mesh(mesh: &MeshData) -> MeshPreflightReport {
    let tris: Vec<[usize; 3]> = mesh
        .faces
        .iter()
        .map(|f| [f[0] as usize, f[1] as usize, f[2] as usize])
        .collect();
    analyze_mesh_preflight(&mesh.verts, &tris)
}

/// 单位错配的一句话建议（`None` = 尺度看起来正常）。
fn scale_warning_for(rep: &MeshPreflightReport, non_finite: bool) -> Option<String> {
    if rep.num_triangles == 0 {
        return Some("网格为空（0 个三角形），请检查导入路径/单位/分组过滤".to_string());
    }
    if non_finite {
        return Some("顶点含 NaN / Inf，无法自动判断尺度；请先修复导出文件".to_string());
    }
    let max_ext = rep.max_extent_m();
    if max_ext > SCALE_WARN_TOO_LARGE_M {
        let factor = if max_ext > 20_000.0 { 0.001 } else { 0.01 };
        return Some(format!(
            "最大跨度 {max_ext:.1} m 超过常见房间尺度（> {SCALE_WARN_TOO_LARGE_M:.0} m），\
             疑似把 mm / cm 当成 m 导入；可尝试 ×{factor} 缩放"
        ));
    }
    if max_ext < SCALE_WARN_TOO_SMALL_M {
        let factor = if max_ext < 0.02 { 1000.0 } else { 100.0 };
        return Some(format!(
            "最大跨度 {max_ext:.3} m 小于常见房间尺度（< {SCALE_WARN_TOO_SMALL_M:.0} m），\
             疑似把 m 当成 cm / mm；可尝试 ×{factor:.0} 缩放"
        ));
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 轴对齐长方体（8 顶点 / 12 三角，**外向绕序**），与 `acoustic_elements` 的盒体同构。
    fn cube(sx: f64, sy: f64, sz: f64) -> (Vec<[f64; 3]>, Vec<[usize; 3]>) {
        let verts = vec![
            [0.0, 0.0, 0.0],
            [sx, 0.0, 0.0],
            [sx, sy, 0.0],
            [0.0, sy, 0.0],
            [0.0, 0.0, sz],
            [sx, 0.0, sz],
            [sx, sy, sz],
            [0.0, sy, sz],
        ];
        let tris = vec![
            [0, 3, 2], [0, 2, 1], // -z
            [4, 5, 6], [4, 6, 7], // +z
            [0, 4, 7], [0, 7, 3], // -x
            [1, 2, 6], [1, 6, 5], // +x
            [0, 1, 5], [0, 5, 4], // -y
            [3, 7, 6], [3, 6, 2], // +y
        ];
        (verts, tris)
    }

    fn close(a: f64, b: f64, tol: f64) -> bool { (a - b).abs() <= tol * (1.0 + b.abs()) }

    #[test]
    fn watertight_cube_reports_area_volume_and_no_defects() {
        let (v, t) = cube(1.0, 1.0, 1.0);
        let r = analyze_mesh_preflight(&v, &t);
        println!("{}", r.summary());
        assert_eq!(r.num_vertices, 8);
        assert_eq!(r.num_triangles, 12);
        assert!(r.is_watertight, "单位立方体必须水密");
        assert!(r.open_boundary_edges.is_empty());
        assert!(r.non_manifold_edges.is_empty());
        assert!(r.degenerate_triangles.is_empty());
        assert!(close(r.surface_area_m2, 6.0, 1e-12), "面积 {}", r.surface_area_m2);
        assert!(close(r.signed_volume_m3, 1.0, 1e-12), "体积 {}", r.signed_volume_m3);
        assert_eq!(r.bbox_min, [0.0, 0.0, 0.0]);
        assert_eq!(r.bbox_max, [1.0, 1.0, 1.0]);
        assert_eq!(r.extents_m, [1.0, 1.0, 1.0]);
        assert!(r.scale_warning.is_none(), "1 m 立方体不该有尺度告警");
    }

    #[test]
    fn inward_winding_gives_negative_signed_volume() {
        let (v, mut t) = cube(2.0, 2.0, 2.0);
        for f in t.iter_mut() {
            f.swap(1, 2);
        }
        let r = analyze_mesh_preflight(&v, &t);
        assert!(r.is_watertight, "反向绕序仍然是闭合 2-流形");
        assert!(close(r.signed_volume_m3, -8.0, 1e-12), "体积 {}", r.signed_volume_m3);
    }

    #[test]
    fn holed_cube_reports_four_open_boundary_edges() {
        let (v, t) = cube(1.0, 1.0, 1.0);
        // 去掉 +z 顶盖的两个三角形（索引 2、3）
        let t: Vec<[usize; 3]> = t
            .into_iter()
            .enumerate()
            .filter(|(i, _)| *i != 2 && *i != 3)
            .map(|(_, f)| f)
            .collect();
        assert_eq!(t.len(), 10);
        let r = analyze_mesh_preflight(&v, &t);
        println!("{}", r.summary());
        assert!(!r.is_watertight);
        assert_eq!(r.open_boundary_edges.len(), 4, "缺一个面 ⇒ 4 条开口边");
        assert!(r.non_manifold_edges.is_empty());
        // 每条开口边都必须是顶盖的四条棱之一（z = 1）
        for (a, b) in &r.open_boundary_edges {
            assert!((a[2] - 1.0).abs() < 1e-12 && (b[2] - 1.0).abs() < 1e-12, "{a:?} {b:?}");
        }
        // 面积 = 5 个面；有向体积失去顶盖贡献 ⇒ 只有 5/6
        assert!(close(r.surface_area_m2, 5.0, 1e-12), "面积 {}", r.surface_area_m2);
        assert!(close(r.signed_volume_m3, 5.0 / 6.0, 1e-12), "体积 {}", r.signed_volume_m3);
    }

    #[test]
    fn non_manifold_t_junction_edge_is_flagged() {
        // 三个三角形共用 (a, b) 这一条边 ⇒ 非流形（> 2 次）
        let a = [0.0, 0.0, 0.0];
        let b = [1.0, 0.0, 0.0];
        let verts = vec![
            a,
            b,
            [0.5, 1.0, 0.0],
            [0.5, -1.0, 0.0],
            [0.5, 0.0, 1.0],
        ];
        let tris = vec![[0, 1, 2], [1, 0, 3], [0, 1, 4]];
        let r = analyze_mesh_preflight(&verts, &tris);
        println!("{}", r.summary());
        assert!(!r.is_watertight);
        assert_eq!(r.non_manifold_edges.len(), 1, "只有 (a,b) 一条非流形边");
        let (ea, eb) = r.non_manifold_edges[0];
        assert!(close(ea[0] - eb[0], 1.0, 1e-12) || close(eb[0] - ea[0], 1.0, 1e-12));
        assert!((ea[1] - eb[1]).abs() < 1e-12 && (ea[2] - eb[2]).abs() < 1e-12);
        // 外圈三条边只被用 1 次 ⇒ 开口
        assert_eq!(r.open_boundary_edges.len(), 6);
    }

    #[test]
    fn degenerate_triangles_are_indexed_and_block_watertightness() {
        let (v, mut t) = cube(1.0, 1.0, 1.0);
        // 顶点重复的退化三角形（角标 (0,0,1)）
        t.push([0, 0, 1]);
        // 三点共线 ⇒ 面积为 0
        let base = v.len();
        let mut v2 = v.clone();
        v2.push([0.0, 0.0, 0.0]);
        v2.push([1.0, 0.0, 0.0]);
        v2.push([2.0, 0.0, 0.0]);
        t.push([base, base + 1, base + 2]);
        let r = analyze_mesh_preflight(&v2, &t);
        println!("{}", r.summary());
        assert_eq!(r.degenerate_triangles, vec![12, 13]);
        assert!(!r.is_watertight, "含退化三角形不算干净");
        // 面积不受退化三角形影响（它们贡献 0）
        assert!(close(r.surface_area_m2, 6.0, 1e-12));
    }

    #[test]
    fn out_of_range_indices_are_reported_instead_of_panicking() {
        let verts = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let tris = vec![[0, 1, 2], [0, 1, 99]];
        let r = analyze_mesh_preflight(&verts, &tris);
        assert_eq!(r.degenerate_triangles, vec![1]);
        assert!(!r.is_watertight);
    }

    #[test]
    fn scale_warnings_cover_mm_cm_and_empty_meshes() {
        // mm 当 m：500 m 立方体
        let (v, t) = cube(500.0, 500.0, 500.0);
        let r = analyze_mesh_preflight(&v, &t);
        let w = r.scale_warning.clone().expect("500 m 必须报尺度告警");
        assert!(w.contains("0.001") || w.contains("0.01"), "{w}");

        // m 当 cm：0.008 m 立方体
        let (v, t) = cube(0.008, 0.008, 0.008);
        let r = analyze_mesh_preflight(&v, &t);
        let w = r.scale_warning.clone().expect("0.008 m 必须报尺度告警");
        assert!(w.contains("1000"), "{w}");

        // 正常房间尺度：4 × 3 × 2.7 m ⇒ 无告警
        let (v, t) = cube(4.0, 3.0, 2.7);
        let r = analyze_mesh_preflight(&v, &t);
        assert!(r.scale_warning.is_none(), "{:?}", r.scale_warning);

        // 空网格
        let r = analyze_mesh_preflight(&[], &[]);
        assert_eq!(r.num_vertices, 0);
        assert_eq!(r.num_triangles, 0);
        assert!(!r.is_watertight);
        assert!(r.scale_warning.is_some());
    }

    #[test]
    fn mesh_data_entry_point_matches_raw_slices() {
        let (verts, tris) = cube(4.0, 3.0, 2.7);
        let mesh = MeshData {
            verts: verts.clone(),
            faces: tris.iter().map(|f| [f[0] as u32, f[1] as u32, f[2] as u32]).collect(),
            mats: vec!["m".to_string(); tris.len()],
            patches: vec![0; tris.len()],
        };
        assert_eq!(analyze_mesh_preflight_mesh(&mesh), analyze_mesh_preflight(&verts, &tris));
    }

    #[test]
    fn edge_groups_pair_shared_edges_once() {
        let (v, t) = cube(1.0, 1.0, 1.0);
        let g = EdgeGroups::build(v.len(), &t);
        let mut pairs = 0usize;
        let mut total_uses = 0usize;
        g.for_each_group(|lo, hi, ts| {
            assert!(lo < hi, "规范键必须 lo < hi");
            assert_eq!(ts.len(), 2, "闭合立方体每条边恰好 2 个三角形");
            assert_ne!(ts[0], ts[1]);
            pairs += 1;
            total_uses += ts.len();
        });
        assert_eq!(pairs, 18, "12 条棱 + 6 条面对角线");
        assert_eq!(total_uses, 36);
    }
}
