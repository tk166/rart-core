//! **参数化声学处理元件的几何生成**（`AbsorberBlock` / `AcousticBaffle`）。
//!
//! # 为什么在这里（core）而不是在 `rart-ar`
//!
//! 元件的**几何**（12 三角闭合盒）必须同时被三方使用：
//!
//! | 谁 | 拿来干什么 |
//! |---|---|
//! | `rart-ar` | 场景里显示、avian3d 碰撞、`rart_project.json` 导出 |
//! | `rart-baker` | `--extra-elements` 合并进烘焙网格（BVH / ART 射线） |
//! | `rart-core::geom` 自己 | 几何前处理与诊断 |
//!
//! 三方共用同一份生成器 ⇒ **不可能出现「界面上摆歪了、烘焙里却没偏」**这种幽灵 bug。
//! 这里零 GUI / 零物理引擎依赖，只输出 `Vec<[f64; 3]> + Vec<[usize; 3]>`。
//!
//! # 三条硬约束（每条都有测试兜住）
//!
//! 1. **水密**：12 三角、8 顶点、每条边恰被 2 个三角形使用 ⇒
//!    [`crate::geom::preflight::MeshPreflightReport::is_watertight`]`== true`，
//!    ART 射不出去（`escaped_rays == 0`）。闭合盒不会出现开口/非流形/退化三角形。
//! 2. **外向绕序**：有向体积**为正**，法向朝房间而不是朝墙内——
//!    否则吸声面会被算成反射面（`SideAnalyzer` 的符号直接翻）。
//! 3. **贴墙元件严格留 `2 mm` 法向间隙**（[`WALL_CLEARANCE_M`]）：
//!    与墙面共面会同时引发两件坏事——渲染 Z-fighting（一块面在墙与板之间闪），
//!    以及射线追踪在 `t ≈ 0` 处的自交/退化（能量凭空多算或少算）。
//!    带空腔的元件再把**空腔深度**（[`MAX_AIR_GAP_M`] 上限 0.30 m）叠加在这 2 mm 之上。
//!
//! # 面组与材质槽
//!
//! 12 个三角形只分三组：[`BoxFaceGroup::Front`]（朝房间，`+normal`，2 片）、
//! [`BoxFaceGroup::Back`]（贴墙，`-normal`，2 片）、[`BoxFaceGroup::Side`]（四边，8 片）。
//! 三个槽位 [`AcousticElementMesh::group_material`] 让 `AcousticBaffle` 的
//! `front_mat / back_mat / side_mat` 各自独立（正反两面常常一面吸声、一面反射）。

use serde::{Deserialize, Serialize};

use crate::geom::obj::MeshData;
use crate::geom::preflight::{analyze_mesh_preflight, MeshPreflightReport};

pub type V3 = [f64; 3];

/// 贴墙元件的法向强制间隙（m）：**2 mm**，见模块文档第 3 条。
pub const WALL_CLEARANCE_M: f64 = 0.002;
/// 空腔（air gap）允许的最大深度（m）：`0..=0.30`。
pub const MAX_AIR_GAP_M: f64 = 0.30;
/// 盒体三角形数（闭合长方体恒为 12，别改成其它值——三方的测试都按这个数写）。
pub const BOX_TRIANGLES: usize = 12;

#[inline]
fn sub(a: V3, b: V3) -> V3 { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] }
#[inline]
fn scale(a: V3, s: f64) -> V3 { [a[0] * s, a[1] * s, a[2] * s] }
#[inline]
fn add(a: V3, b: V3) -> V3 { [a[0] + b[0], a[1] + b[1], a[2] + b[2]] }
#[inline]
fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
#[inline]
fn dot(a: V3, b: V3) -> f64 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }
#[inline]
fn norm(a: V3) -> f64 { dot(a, a).sqrt() }

/// 单位化；长度为 0 / 含 NaN 时返回 `None`（调用方给出人话错误）。
fn unit(v: V3) -> Option<V3> {
    let l = norm(v);
    if l.is_finite() && l > 1e-12 {
        Some([v[0] / l, v[1] / l, v[2] / l])
    } else {
        None
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// 局部坐标系
// ─────────────────────────────────────────────────────────────────────────────

/// 元件局部坐标系：`right × up = normal`（**右手系**，外向绕序的前提）。
///
/// 传入的是「近似」正交的参考系即可：内部做 Gram–Schmidt 重新正交化，
/// 只拒绝三类**结构性**错误（NaN/Inf、`right ∥ normal`、左手系）。
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ElementFrame {
    /// 面内「宽」方向（单位向量）
    pub right: V3,
    /// 面内「高」方向（单位向量）
    pub up: V3,
    /// 元件朝向（指向**房间**，即贴着墙指向室内）
    pub normal: V3,
}

impl ElementFrame {
    /// 标准 Z 向上参考系（地面上的元件：`right = +X`、`up = +Y`、`normal = +Z`）。
    pub const Z_UP: Self = Self {
        right: [1.0, 0.0, 0.0],
        up: [0.0, 1.0, 0.0],
        normal: [0.0, 0.0, 1.0],
    };

    /// 由近似正交的三轴构造：内部重新正交化，结果为严格右手单位正交基。
    pub fn new(right: V3, up: V3, normal: V3) -> Result<Self, String> {
        for (name, v) in [("right", right), ("up", up), ("normal", normal)] {
            if !v.iter().all(|c| c.is_finite()) {
                return Err(format!("坐标系 {name} 含 NaN / Inf"));
            }
        }
        let n = unit(normal).ok_or_else(|| "normal 长度为 0，无法确定元件朝向".to_string())?;
        // 把 right 投影掉 normal 分量 ⇒ 面内方向
        let r_perp = sub(right, scale(n, dot(right, n)));
        let u = unit(r_perp).ok_or_else(|| "right 与 normal 平行，无法构成面内基".to_string())?;
        let v = cross(n, u); // 与 (u, n) 严格正交，且 u × v = n
        let up_unit = unit(up).ok_or_else(|| "up 长度为 0".to_string())?;
        let cos = dot(up_unit, v);
        if cos <= 0.0 {
            return Err("坐标系是左手系：要求 right × up 指向 normal".to_string());
        }
        if cos < 0.98 {
            return Err(format!(
                "up 与 normal 不够正交（cos = {cos:.3} < 0.98），请先正交化再传入"
            ));
        }
        Ok(Self { right: u, up: v, normal: n })
    }

    /// 只给**朝向**，自动补齐面内基（`up` 尽量贴近世界 `+Z`；朝上/朝下时退回 `+Y`）。
    ///
    /// 适合「从墙面法线一键摆元件」：墙面 `normal = ±X/±Y` ⇒ `up = +Z`；
    /// 地面 `normal = +Z` ⇒ `up = +Y`。
    pub fn from_normal(normal: V3) -> Result<Self, String> {
        let n = unit(normal).ok_or_else(|| "normal 长度为 0，无法确定元件朝向".to_string())?;
        let up_hint = if n[2].abs() > 0.9 { [0.0, 1.0, 0.0] } else { [0.0, 0.0, 1.0] };
        // right = up_hint × n ⇒ right × up_hint 指向 n
        Self::new(cross(up_hint, n), up_hint, n)
    }
}

impl Default for ElementFrame {
    fn default() -> Self { Self::Z_UP }
}

// ─────────────────────────────────────────────────────────────────────────────
// 生成结果
// ─────────────────────────────────────────────────────────────────────────────

/// 盒体三个面组（12 个三角形只分这三类）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BoxFaceGroup {
    /// 朝房间的一面（`+normal`，2 片）
    Front = 0,
    /// 贴墙的一面（`-normal`，2 片）
    Back = 1,
    /// 四条侧边（8 片）
    Side = 2,
}

impl BoxFaceGroup {
    /// 槽位下标（`0/1/2`，可直接索引 [`AcousticElementMesh::group_material`]）。
    pub fn index(self) -> usize { self as usize }

    /// 反查（越界返回 `None`）。
    pub fn from_index(i: usize) -> Option<Self> {
        match i {
            0 => Some(BoxFaceGroup::Front),
            1 => Some(BoxFaceGroup::Back),
            2 => Some(BoxFaceGroup::Side),
            _ => None,
        }
    }

    /// 人类可读名（HUD / OBJ 材质名后缀）。
    pub fn label(self) -> &'static str {
        match self {
            BoxFaceGroup::Front => "front",
            BoxFaceGroup::Back => "back",
            BoxFaceGroup::Side => "side",
        }
    }
}

/// 元件网格：可**直接**喂给渲染 / 烘焙 / 诊断，也可 [`Self::to_mesh_data`] 并进房间网格。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AcousticElementMesh {
    /// 8 个顶点（世界坐标，m）
    pub verts: Vec<V3>,
    /// 12 个三角形（下标指向 [`Self::verts`]，**外向绕序**）
    pub tris: Vec<[usize; 3]>,
    /// 逐三角形面组（与 `tris` 等长）
    pub tri_group: Vec<BoxFaceGroup>,
    /// 三个材质槽位 `[front, back, side]`（槽位语义由调用方的材质表决定）
    pub group_material: [usize; 3],
}

impl AcousticElementMesh {
    /// 三角形数（恒为 [`BOX_TRIANGLES`]）。
    pub fn num_triangles(&self) -> usize { self.tris.len() }

    /// 三角形 `t` 的面组（越界返回 `None`）。
    pub fn group_of(&self, t: usize) -> Option<BoxFaceGroup> { self.tri_group.get(t).copied() }

    /// 三角形 `t` 的材质槽位（越界返回 `None`）。
    pub fn tri_material(&self, t: usize) -> Option<usize> {
        Some(self.group_material[self.tri_group.get(t)?.index()])
    }

    /// 某个面组的全部三角形下标（升序）。
    pub fn triangles_in_group(&self, group: BoxFaceGroup) -> Vec<usize> {
        (0..self.tris.len()).filter(|&t| self.tri_group[t] == group).collect()
    }

    /// 就地跑一遍导入前诊断（**水密性判据的唯一来源**，不要在别处另写一份）。
    pub fn preflight(&self) -> MeshPreflightReport {
        analyze_mesh_preflight(&self.verts, &self.tris)
    }

    /// 追加进已有房间网格（`patch` 号与 `material_names` 槽位由调用方给）。
    ///
    /// 材质名缺失时退回 `"default"`；`patch` 用来让烘焙侧按「同一元件」做 visibility 排除。
    pub fn append_to_mesh_data(&self, dst: &mut MeshData, material_names: &[&str], patch: u32) {
        let base = dst.verts.len() as u32;
        dst.verts.extend_from_slice(&self.verts);
        for (t, tri) in self.tris.iter().enumerate() {
            dst.faces.push([
                tri[0] as u32 + base,
                tri[1] as u32 + base,
                tri[2] as u32 + base,
            ]);
            let slot = self.group_material[self.tri_group[t].index()];
            dst.mats
                .push(material_names.get(slot).copied().unwrap_or("default").to_string());
            dst.patches.push(patch);
        }
    }

    /// 单独成一个 [`MeshData`]（`write_obj` 可直接落盘）。
    pub fn to_mesh_data(&self, material_names: &[&str], patch: u32) -> MeshData {
        let mut m = MeshData::default();
        self.append_to_mesh_data(&mut m, material_names, patch);
        m
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// 闭合盒体（唯一生成器）
// ─────────────────────────────────────────────────────────────────────────────

/// 12 个三角形的固定拓扑：`(顶点三元组, 面组)`。
///
/// 局部坐标：`u = right`（宽）、`v = up`（高）、`w = normal`（厚）。
/// 每个四边形沿自己的对角线一分为二 ⇒ 18 条边各被 2 个三角形使用 ⇒ **水密**。
const BOX_TRIS: [([usize; 3], BoxFaceGroup); BOX_TRIANGLES] = [
    // 背面（w = w0，法向 -normal，贴墙侧）
    ([0, 3, 2], BoxFaceGroup::Back),
    ([0, 2, 1], BoxFaceGroup::Back),
    // 正面（w = w1，法向 +normal，朝房间）
    ([4, 5, 6], BoxFaceGroup::Front),
    ([4, 6, 7], BoxFaceGroup::Front),
    // 左侧（-u）
    ([0, 4, 7], BoxFaceGroup::Side),
    ([0, 7, 3], BoxFaceGroup::Side),
    // 右侧（+u）
    ([1, 2, 6], BoxFaceGroup::Side),
    ([1, 6, 5], BoxFaceGroup::Side),
    // 下侧（-v）
    ([0, 1, 5], BoxFaceGroup::Side),
    ([0, 5, 4], BoxFaceGroup::Side),
    // 上侧（+v）
    ([3, 7, 6], BoxFaceGroup::Side),
    ([3, 6, 2], BoxFaceGroup::Side),
];

#[inline]
fn local_to_world(p: V3, center: V3, f: ElementFrame) -> V3 {
    add(
        center,
        add(
            add(scale(f.right, p[0]), scale(f.up, p[1])),
            scale(f.normal, p[2]),
        ),
    )
}

/// 生成 `u ∈ [-half_w, half_w]`、`v ∈ [-half_h, half_h]`、`w ∈ [w0, w1]` 的闭合盒体。
fn build_box(
    half_w: f64,
    half_h: f64,
    w0: f64,
    w1: f64,
    center: V3,
    frame: ElementFrame,
    group_material: [usize; 3],
) -> Result<AcousticElementMesh, String> {
    if !center.iter().all(|c| c.is_finite()) {
        return Err("center 含 NaN / Inf".to_string());
    }
    for (name, d) in [("宽度", 2.0 * half_w), ("高度", 2.0 * half_h), ("厚度", w1 - w0)] {
        if !d.is_finite() || d <= 0.0 {
            return Err(format!("{name}必须是有限正数（当前 {d}）"));
        }
    }
    let local = [
        [-half_w, -half_h, w0],
        [half_w, -half_h, w0],
        [half_w, half_h, w0],
        [-half_w, half_h, w0],
        [-half_w, -half_h, w1],
        [half_w, -half_h, w1],
        [half_w, half_h, w1],
        [-half_w, half_h, w1],
    ];
    Ok(AcousticElementMesh {
        verts: local.iter().map(|&p| local_to_world(p, center, frame)).collect(),
        tris: BOX_TRIS.iter().map(|(t, _)| *t).collect(),
        tri_group: BOX_TRIS.iter().map(|(_, g)| *g).collect(),
        group_material,
    })
}

// ─────────────────────────────────────────────────────────────────────────────
// 贴墙吸声体
// ─────────────────────────────────────────────────────────────────────────────

/// **贴墙吸声体**（Phase 3 `AbsorberBlock`）：一块贴墙/吊顶/墙角的吸声板，可带空腔。
///
/// 沿 `normal` 的位置（相对 `center` 所在的墙面）：
///
/// ```text
/// 墙面 ──2 mm──┬── air_gap ──┬── thickness ──┐  → 室内
///             back          front
/// ```
///
/// `back_offset_m() = 2 mm + air_gap`、`front_offset_m() = back + thickness`。
/// **2 mm 是强制的**（不是可选装饰）：见模块文档第 3 条。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AbsorberBlock {
    /// 宽（面内 `right` 方向，m）
    pub width_m: f64,
    /// 高（面内 `up` 方向，m）
    pub height_m: f64,
    /// 吸声层厚度（m）
    pub thickness_m: f64,
    /// 背后空腔深度（m，`0..=0.30`）
    pub air_gap_m: f64,
    /// 元件**贴墙那一点**（墙面上的落点；生成时沿 `frame.normal` 外推 2 mm + 空腔）
    pub center: V3,
    /// 局部坐标系（`normal` 必须指向**房间**）
    pub frame: ElementFrame,
    /// 材质槽位（三个面组共用同一材质；需要前后不同请用 [`AcousticBaffle`]）
    pub material_slot: usize,
}

impl AbsorberBlock {
    /// 构造（**不校验**，校验发生在 [`Self::build_mesh`]；便于 UI 边拖边改）。
    pub fn new(
        width_m: f64,
        height_m: f64,
        thickness_m: f64,
        air_gap_m: f64,
        center: V3,
        frame: ElementFrame,
    ) -> Self {
        Self { width_m, height_m, thickness_m, air_gap_m, center, frame, material_slot: 0 }
    }

    /// 背面距墙面（m）＝ `2 mm + air_gap`。
    pub fn back_offset_m(&self) -> f64 { WALL_CLEARANCE_M + self.air_gap_m }

    /// 正面距墙面（m）＝ `2 mm + air_gap + thickness`。
    pub fn front_offset_m(&self) -> f64 { self.back_offset_m() + self.thickness_m }

    /// 生成水密盒体（`escaped_rays` 必须为 0）。
    pub fn build_mesh(&self) -> Result<AcousticElementMesh, String> {
        if !self.air_gap_m.is_finite() || !(0.0..=MAX_AIR_GAP_M).contains(&self.air_gap_m) {
            return Err(format!(
                "air_gap_m 必须在 0..={MAX_AIR_GAP_M} m 之内（当前 {}）",
                self.air_gap_m
            ));
        }
        let w0 = WALL_CLEARANCE_M + self.air_gap_m;
        let w1 = w0 + self.thickness_m;
        let m = self.material_slot;
        build_box(
            self.width_m * 0.5,
            self.height_m * 0.5,
            w0,
            w1,
            self.center,
            self.frame,
            [m, m, m],
        )
    }
}

impl Default for AbsorberBlock {
    fn default() -> Self {
        // 0.6 × 0.6 × 0.1 m 的矿物棉板，贴 z=0 地面放（Z 向上）
        Self::new(0.6, 0.6, 0.1, 0.0, [0.0, 0.0, 0.0], ElementFrame::Z_UP)
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// 独立声屏障 / 扩散板
// ─────────────────────────────────────────────────────────────────────────────

/// **独立声屏障 / 扩散板**（Phase 3 `AcousticBaffle`）：落地或吊装，**正/反/侧三面材料各自独立**。
///
/// 厚度沿 `normal` 关于 `center` 对称（`w ∈ [-t/2, +t/2]`）——它不是贴墙件，
/// 所以没有 2 mm 间隙，落点由 `center` 决定。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AcousticBaffle {
    /// 宽（面内 `right` 方向，m）
    pub width_m: f64,
    /// 高（面内 `up` 方向，m）
    pub height_m: f64,
    /// 厚度（m，沿 `normal`）
    pub thickness_m: f64,
    /// 几何中心（世界坐标，m）
    pub center: V3,
    /// 局部坐标系（`normal` 指向 `front_mat` 那一面）
    pub frame: ElementFrame,
    /// 正面（`+normal`，2 片）材质槽位
    pub front_mat: usize,
    /// 反面（`-normal`，2 片）材质槽位
    pub back_mat: usize,
    /// 四条侧边（8 片）材质槽位
    pub side_mat: usize,
}

impl AcousticBaffle {
    /// 构造（**不校验**，校验发生在 [`Self::build_mesh`]）。
    pub fn new(
        width_m: f64,
        height_m: f64,
        thickness_m: f64,
        center: V3,
        frame: ElementFrame,
    ) -> Self {
        Self { width_m, height_m, thickness_m, center, frame, front_mat: 0, back_mat: 0, side_mat: 0 }
    }

    /// 生成水密盒体，三面各带独立材质槽位。
    pub fn build_mesh(&self) -> Result<AcousticElementMesh, String> {
        let half_t = 0.5 * self.thickness_m;
        build_box(
            self.width_m * 0.5,
            self.height_m * 0.5,
            -half_t,
            half_t,
            self.center,
            self.frame,
            [self.front_mat, self.back_mat, self.side_mat],
        )
    }
}

impl Default for AcousticBaffle {
    fn default() -> Self {
        Self::new(1.2, 1.2, 0.1, [0.0, 0.0, 1.2], ElementFrame::Z_UP)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom::preflight::analyze_mesh_preflight_mesh;

    fn close(a: f64, b: f64, tol: f64) -> bool { (a - b).abs() <= tol * (1.0 + b.abs()) }

    /// 顶点沿 `n` 方向相对 `center` 的投影区间（用于验证 2 mm / 空腔偏移）。
    fn span_along(m: &AcousticElementMesh, center: V3, n: V3) -> (f64, f64) {
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for v in &m.verts {
            let d = dot(sub(*v, center), n);
            lo = lo.min(d);
            hi = hi.max(d);
        }
        (lo, hi)
    }

    /// 通用不变量：12 三角、8 顶点、水密、外向绕序（体积为正）。
    fn assert_clean_watertight_box(m: &AcousticElementMesh, expect_volume: f64) {
        assert_eq!(m.verts.len(), 8, "闭合盒体 8 顶点");
        assert_eq!(m.tris.len(), BOX_TRIANGLES);
        assert_eq!(m.tri_group.len(), BOX_TRIANGLES);
        let rep = m.preflight();
        println!("{}", rep.summary());
        assert!(rep.is_watertight, "盒体必须水密：{}", rep.summary());
        assert!(rep.open_boundary_edges.is_empty(), "不允许开口边（漏声）");
        assert!(rep.non_manifold_edges.is_empty(), "不允许非流形边");
        assert!(rep.degenerate_triangles.is_empty(), "不允许退化三角形");
        assert!(
            close(rep.signed_volume_m3, expect_volume, 1e-9),
            "外向绕序要求有向体积 > 0：期望 {expect_volume}，实际 {}",
            rep.signed_volume_m3
        );
    }

    #[test]
    fn absorber_block_is_watertight_and_keeps_two_mm_clearance() {
        let b = AbsorberBlock::new(0.6, 0.6, 0.1, 0.0, [1.0, 2.0, 3.0], ElementFrame::Z_UP);
        let m = b.build_mesh().unwrap();
        assert_clean_watertight_box(&m, 0.6 * 0.6 * 0.1);

        let rep = m.preflight();
        // 表面积 = 2 大面 + 4 侧面
        assert!(close(rep.surface_area_m2, 2.0 * 0.36 + 4.0 * 0.6 * 0.1, 1e-9),
                "面积 {}", rep.surface_area_m2);

        // 沿法向：背面在墙面 +2 mm，正面在 +2 mm + 100 mm
        let (lo, hi) = span_along(&m, b.center, b.frame.normal);
        assert!(close(lo, WALL_CLEARANCE_M, 1e-9), "背面必须距墙 2 mm，实际 {lo}");
        assert!(close(hi, WALL_CLEARANCE_M + 0.1, 1e-12), "正面偏移 {hi}");
        // 绝不与墙面共面（Z-fighting / 自交）；容差只吸收「大坐标相减」的浮点噪声
        assert!(lo >= WALL_CLEARANCE_M - 1e-12, "共面风险：偏移 {lo}");
        assert!(close(b.back_offset_m(), 0.002, 1e-15));
        assert!(close(b.front_offset_m(), 0.102, 1e-15));
    }

    #[test]
    fn absorber_air_gap_stacks_on_top_of_the_two_mm_clearance() {
        let b = AbsorberBlock::new(0.6, 0.9, 0.05, 0.05, [0.0, 0.0, 0.0], ElementFrame::Z_UP);
        let m = b.build_mesh().unwrap();
        assert_clean_watertight_box(&m, 0.6 * 0.9 * 0.05);
        let (lo, hi) = span_along(&m, b.center, b.frame.normal);
        assert!(close(lo, 0.052, 1e-12), "背面 = 2 mm + 空腔 50 mm，实际 {lo}");
        assert!(close(hi, 0.102, 1e-12), "正面偏移 {hi}");
        // 空腔永远不能把板压进墙里
        assert!(lo - b.air_gap_m >= WALL_CLEARANCE_M - 1e-15);
        assert!(close(b.front_offset_m() - b.back_offset_m(), 0.05, 1e-15));
    }

    #[test]
    fn absorber_rejects_invalid_dimensions_and_gaps() {
        for (gap, why) in [(0.31, "空腔超过 0.30 m"), (-0.01, "负空腔"), (f64::NAN, "NaN 空腔")] {
            let b = AbsorberBlock::new(0.6, 0.6, 0.1, gap, [0.0; 3], ElementFrame::Z_UP);
            assert!(b.build_mesh().is_err(), "{why} 必须被拒绝");
        }
        for (w, h, t, why) in [
            (0.0, 0.6, 0.1, "零宽"),
            (0.6, -0.6, 0.1, "负高"),
            (0.6, 0.6, 0.0, "零厚"),
            (f64::NAN, 0.6, 0.1, "NaN 宽"),
        ] {
            assert!(
                AbsorberBlock::new(w, h, t, 0.0, [0.0; 3], ElementFrame::Z_UP).build_mesh().is_err(),
                "{why} 必须被拒绝"
            );
        }
        // 中心 NaN
        assert!(AbsorberBlock::new(0.6, 0.6, 0.1, 0.0, [f64::NAN, 0.0, 0.0], ElementFrame::Z_UP)
            .build_mesh()
            .is_err());
    }

    #[test]
    fn baffle_has_three_independent_material_slots() {
        let mut b = AcousticBaffle::new(1.2, 1.0, 0.1, [0.0, 0.0, 1.5], ElementFrame::Z_UP);
        b.front_mat = 11;
        b.back_mat = 22;
        b.side_mat = 33;
        let m = b.build_mesh().unwrap();
        assert_clean_watertight_box(&m, 1.2 * 1.0 * 0.1);

        // 三组三角形数：正 2 / 背 2 / 侧 8
        assert_eq!(m.triangles_in_group(BoxFaceGroup::Front), vec![2, 3]);
        assert_eq!(m.triangles_in_group(BoxFaceGroup::Back), vec![0, 1]);
        assert_eq!(m.triangles_in_group(BoxFaceGroup::Side).len(), 8);

        // 材质槽位逐片可查
        let mut counts = std::collections::BTreeMap::new();
        for t in 0..m.num_triangles() {
            *counts.entry(m.tri_material(t).unwrap()).or_insert(0usize) += 1;
        }
        assert_eq!(counts.get(&11), Some(&2));
        assert_eq!(counts.get(&22), Some(&2));
        assert_eq!(counts.get(&33), Some(&8));

        // 正面片必须真的在 +normal 侧，背面片在 -normal 侧
        for t in m.triangles_in_group(BoxFaceGroup::Front) {
            let c = m.tris[t];
            for &i in &c {
                let d = dot(sub(m.verts[i], b.center), b.frame.normal);
                assert!(d > 0.0, "正面顶点应在 +normal 侧，实际 {d}");
            }
        }
        for t in m.triangles_in_group(BoxFaceGroup::Back) {
            for &i in &m.tris[t] {
                let d = dot(sub(m.verts[i], b.center), b.frame.normal);
                assert!(d < 0.0, "背面顶点应在 -normal 侧，实际 {d}");
            }
        }
        // 侧面片的最大偏移恰是半厚
        for t in m.triangles_in_group(BoxFaceGroup::Side) {
            for &i in &m.tris[t] {
                let d = dot(sub(m.verts[i], b.center), b.frame.normal).abs();
                assert!(d <= 0.05 + 1e-12, "侧面片不该超过半厚，实际 {d}");
            }
        }
    }

    #[test]
    fn rotated_frames_keep_winding_and_clearance() {
        // 竖直墙面（法向 -X），元件朝房间内侧
        let wall = ElementFrame::from_normal([-1.0, 0.0, 0.0]).unwrap();
        let b = AbsorberBlock::new(1.0, 0.8, 0.05, 0.03, [4.0, 1.0, 1.2], wall);
        let m = b.build_mesh().unwrap();
        assert_clean_watertight_box(&m, 1.0 * 0.8 * 0.05);
        let (lo, hi) = span_along(&m, b.center, wall.normal);
        assert!(close(lo, 0.032, 1e-12), "竖直墙上仍然是 2 mm + 空腔，实际 {lo}");
        assert!(close(hi, 0.082, 1e-12));

        // 吊顶（法向 -Z，朝下）：元件挂在天花板下方
        let ceil = ElementFrame::from_normal([0.0, 0.0, -1.0]).unwrap();
        let cloud = AbsorberBlock::new(1.2, 1.2, 0.05, 0.2, [0.0, 0.0, 2.7], ceil);
        let m = cloud.build_mesh().unwrap();
        assert_clean_watertight_box(&m, 1.2 * 1.2 * 0.05);
        let (lo, hi) = span_along(&m, cloud.center, ceil.normal);
        assert!(close(lo, 0.202, 1e-12), "吊顶云背面偏移 {lo}");
        assert!(close(hi, 0.252, 1e-12));

        // 任意倾斜坐标（近似正交，内部会重新正交化）
        let f = ElementFrame::new([1.0, 0.0, 0.1], [0.0, 1.0, 0.0], [0.05, 0.0, 1.0]).unwrap();
        // 重新正交化后仍是严格正交、右手系
        assert!(close(dot(f.right, f.up), 0.0, 1e-12));
        assert!(close(dot(f.right, f.normal), 0.0, 1e-12));
        assert!(close(dot(f.up, f.normal), 0.0, 1e-12));
        assert!(close(norm(f.right), 1.0, 1e-12));
        let m = AcousticBaffle::new(0.8, 0.6, 0.12, [2.0, 1.0, 1.0], f).build_mesh().unwrap();
        assert_clean_watertight_box(&m, 0.8 * 0.6 * 0.12);
    }

    #[test]
    fn frames_reject_structural_errors() {
        // right ∥ normal
        assert!(ElementFrame::new([0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]).is_err());
        // 左手系（up 被翻成 -Y）
        assert!(ElementFrame::new([1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]).is_err());
        // NaN
        assert!(ElementFrame::new([f64::NAN, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]).is_err());
        // 零法向
        assert!(ElementFrame::from_normal([0.0, 0.0, 0.0]).is_err());
        // 正常输入：右手系 u × v = n
        let f = ElementFrame::from_normal([0.0, 0.0, 3.0]).unwrap();
        let c = cross(f.right, f.up);
        assert!(close(c[0], f.normal[0], 1e-12));
        assert!(close(c[1], f.normal[1], 1e-12));
        assert!(close(c[2], f.normal[2], 1e-12));
    }

    #[test]
    fn elements_merge_into_a_room_mesh_and_stay_watertight() {
        let names = ["mineral_wool", "perf_panel", "felt"];
        let mut room = MeshData::default();
        // 先放一个「房间」：只用一块地板（故意不闭合，验证合并后按元件分组正确）
        room.verts
            .extend_from_slice(&[[-3.0, -3.0, 0.0], [3.0, -3.0, 0.0], [3.0, 3.0, 0.0], [-3.0, 3.0, 0.0]]);
        room.faces.extend_from_slice(&[[0, 1, 2], [0, 2, 3]]);
        room.mats.extend(["concrete".to_string(), "concrete".to_string()]);
        room.patches.extend([0u32, 0u32]);

        let panel = AbsorberBlock {
            material_slot: 0,
            ..AbsorberBlock::new(1.0, 0.8, 0.05, 0.02, [-2.0, 0.0, 0.0], ElementFrame::Z_UP)
        };
        let mut baffle = AcousticBaffle::new(1.2, 1.2, 0.1, [1.5, 0.0, 1.2], ElementFrame::Z_UP);
        baffle.front_mat = 1;
        baffle.back_mat = 1;
        baffle.side_mat = 2;
        panel.build_mesh().unwrap().append_to_mesh_data(&mut room, &names, 1);
        baffle.build_mesh().unwrap().append_to_mesh_data(&mut room, &names, 2);

        assert_eq!(room.faces.len(), 2 + 12 + 12);
        assert_eq!(room.mats.len(), room.faces.len());
        assert_eq!(room.patches[2], 1, "第一块板 patch=1");
        assert_eq!(room.mats[2], "mineral_wool");
        assert_eq!(room.patches[14], 2, "第二个元件 patch=2");
        // 面板 12 片 + 屏障 12 片，全部落在元件自己的 patch 上
        assert_eq!(room.patches.iter().filter(|&&p| p == 1).count(), 12);
        assert_eq!(room.patches.iter().filter(|&&p| p == 2).count(), 12);
        // 每个元件各是一个闭合连通体（合并后依旧水密：非流形/开口边只来自地板）
        let rep = analyze_mesh_preflight_mesh(&room);
        assert!(rep.surface_area_m2 > 0.0);
        assert!(!rep.is_watertight, "地板本身是开放的");
        // 元件的边没有任何一条被判成开口或非流形（地板顶点是 0..4，元件顶点是 4..20）
        let panel_verts: std::collections::BTreeSet<[u64; 3]> = room.verts[4..20]
            .iter()
            .map(|v| [v[0].to_bits(), v[1].to_bits(), v[2].to_bits()])
            .collect();
        for (a, b) in rep.open_boundary_edges.iter().chain(rep.non_manifold_edges.iter()) {
            let ka = [a[0].to_bits(), a[1].to_bits(), a[2].to_bits()];
            let kb = [b[0].to_bits(), b[1].to_bits(), b[2].to_bits()];
            assert!(!(panel_verts.contains(&ka) && panel_verts.contains(&kb)),
                    "元件内部不该出现开口/非流形边：{a:?} -> {b:?}");
        }
        // Obj 落盘路径可编译且三角形数一致
        let alone = baffle.build_mesh().unwrap().to_mesh_data(&names, 7);
        assert_eq!(alone.faces.len(), 12);
        assert_eq!(alone.patches, vec![7u32; 12]);
        assert_eq!(alone.mats[0], "perf_panel", "背面 2 片走 back_mat");
        assert_eq!(alone.mats[2], "perf_panel", "正面 2 片走 front_mat");
        assert_eq!(alone.mats[4], "felt", "侧面 8 片走 side_mat");
    }
}
