//! **完整 ART 积分**（CPU 参考实现）：投两束射线，产出 raves 格式的全部量。
//!
//! # 与 `integrate.rs` 的区别
//!
//! | | `integrate.rs`（旧）| **本模块** |
//! |---|---|---|
//! | 射线束 | 只投半球 | **半球 + 其镜面反射两束** |
//! | 产出 | 只有 `path_lengths` | `path_lengths` + `etendues` + `diffuse` + `specular` + 分频段 `A` |
//! | 用途 | 仅测可见性 | **可与 raves 逐元素对拍** |
//!
//! # 两条束为什么必须一起走
//!
//! raves 的注释（`compute_ART.py:104`）：镜面束是半球束关于法向的**镜像**。
//! 一条射线在半球束里命中 patch `j`、在镜面束里命中 patch `h`，
//! 这一对 `(j,h)` 说明「从 i 出发、经镜面方向到达 h 的能量」与「漫反射到 j」相关。
//!
//! # 性能
//!
//! 原来是 `O(points × 2·rays × triangles)`（CR4 的 1 万三角在 CPU 上要小时级）。
//! `[PLAN 第三轮 1]`「缓存法向、平面和方向束，在保持合法命中筛选及等距裁决的条件下
//! 引入空间加速」之后：
//!
//! - **法向**按三角形预算一次；**出发平面**按采样点算一次（`[审计 16]` 起）；
//!   **方向束**（半球 + 镜面）按三角形复用；
//! - 逐射线遍历走 `crate::geom::bvh::Bvh`（中位数分裂、近距离优先；被排除的面
//!   **不缩短**搜索区间）⇒ 对数级而不是线性；
//! - **求交与筛选逐字未改**：仍是 `ray_triangle_with`（`[审计 17]` 容差版）、
//!   仍是 `d > 1e-6`、等距仍取三角形输入序更小的那个。
//!
//! 穷举实现保留在测试里（`closest_hit_exhaustive`）逐射线对照，判**逐位相等**。

use super::kernel::RawAccum;
use super::sampler::{self, SamplerStyle};
use crate::geom::bvh::Bvh;
use crate::geom::obj::MeshData;
use crate::prep::Mesh;
use crate::Result;

/// 最近命中的 patch 与距离。
///
/// # ⚠️ 必须排除「与出发 patch **共面**」的 patch
///
/// `[实测]` raves 对鞋盒给出的 144 个 patch 对里有 **24 个不可见**
/// （120 可见），全部是**同一平面的 2 个三角形之间**（含对角线）。
///
/// 原因：raves 从表面采样点发**掠射**射线，同平面的另一块永远打不到
/// （掠射可见性≈0）。而如果只排除「出发 patch 本身」，
/// 同平面的兄弟三角形会被正常命中 ⇒ 得到 144 条路径（多 20%）。
///
/// 判据（[`is_coplanar`]）：法向 `dot > 0.999`（约 2.56°）**且**两片顶点到对方平面的
/// 距离都 < 1 mm ⇒ 共面 ⇒ 跳过。距离用**顶点差（相对坐标）**算 ⇒ 整体平移不改变结论
/// （`[审计 16]`：旧实现比较绝对平面偏移差，同一折角换个坐标原点就判不同）。
///
/// ⚠️ **判据用「出发三角形」而不是「出发 patch」**。
/// 早先的实现取 patch 的**第一个三角形**当代表法向，并整块跳过出发 patch。
/// 那在「一个 patch 就是一个平面」时等价，但大场景合并后 **一个 patch 会跨多个平面**
/// （`EVAL03_SIMULATION01` §10.3：采样与法向都取自三角形本身，patch 只是索引桶）：
///   · 整块跳过 ⇒ **漏掉**同一 patch 内其它平面上真实可见的命中；
///   · 用首三角形当代表 ⇒ 共面判据对不上号。
/// 改成三角形级之后，平面 patch 的行为与原来完全一致（整块都共面 ⇒ 全跳过），
/// 非平面 patch 也能正确处理。顺带省掉了每次调用都全表扫描找「首三角形」的开销。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SkipMode {
    /// 跳过**出发 patch 的全部三角形**（旧行为，默认）。
    /// 只适用于「一个 patch = 一个平面」的网格；也是所有既有标定结果的口径。
    PerPatch,
    /// 只跳过与出发**三角形**共面的三角形（`EVAL03` §10.3 的口径）。
    /// 合并后 patch 会跨平面，这时必须用它，否则会漏掉同一 patch 内其它平面上的真实命中。
    PerTriangle,
}

/// 共面判定的**出发平面**：参考顶点 + 单位法向 + 出发三角形三顶点。
///
/// ⚠️ 这里只存「顶点 + 法向」，判据一律用**相对坐标**（顶点差）。
///
/// `[审计 16，2027-01-01]` 旧实现比较 `n·v` 的**绝对平面偏移差**：
/// 两片地面共用一条穿过原点的棱时两个偏移都是 0，整体平移后偏移差里多出
/// 「两法向之差在平移向量上的投影」（本例每米约 30 mm），于是**同一个折角**
/// 在 shift0 被判成共面（整片命中被跳过）、shift1/2 不被判成共面。
/// 结果取决于坐标原点，不是几何性质。
#[derive(Clone, Copy)]
struct SourcePlane {
    /// 参考顶点（出发三角形——PerPatch 下为 patch 首三角形——的顶点 0）
    v0: [f32; 3],
    /// 单位法向，**与 `v0` 取自同一个三角形**
    ///
    /// （第一版把 PerPatch 的法向取自 patch 首三角形、偏移取自出发三角形，
    ///  两者不在同一平面上 ⇒ 共面判据失真，T60 白掉 4%。）
    n: [f32; 3],
    /// 出发三角形的三个顶点（反向判距离用）
    verts: [[f32; 3]; 3],
}

impl SourcePlane {
    fn of(mesh: &Mesh, tri: usize) -> Self {
        let verts = mesh.tri_vertices(tri);
        Self {
            v0: verts[0],
            n: mesh.tri_normal(tri).unwrap_or([0.0f32, 0.0, 1.0]),
            verts,
        }
    }
}

/// 法向夹角阈值：`dot > COPLANAR_DOT_MIN`（约 2.56°）才可能是共面（**原值，未改**）。
const COPLANAR_DOT_MIN: f32 = 0.999;

/// 共面判据的距离容差：两片都要在对方平面 **1 mm** 内（**原值，未改**）。
const COPLANAR_DIST_EPS: f32 = 1e-3;

/// **双向**共面判定：两个三角形都在对方平面的 [`COPLANAR_DIST_EPS`] 内。
///
/// 距离用**相对坐标**（顶点差）算 ⇒ 与世界坐标原点无关，整体平移不改变结论。
/// 双向是必要的：单向只保证「候选片躺在出发平面上」，折角处的两片各自落在
/// 对方平面的一侧之外，只有两个方向都贴近才算共面。
fn is_coplanar(sp: &SourcePlane, n: [f32; 3], verts: &[[f32; 3]; 3]) -> bool {
    let v0 = sp.v0;
    // 正向：候选片三个顶点到出发平面的距离
    let mut far = 0.0f32;
    for v in verts.iter() {
        let d = sp.n[0]*(v[0]-v0[0]) + sp.n[1]*(v[1]-v0[1]) + sp.n[2]*(v[2]-v0[2]);
        far = far.max(d.abs());
    }
    if far >= COPLANAR_DIST_EPS { return false }
    // 反向：出发片三个顶点到候选平面的距离（折角的两片只有在两侧都贴近时才算共面）
    let w0 = verts[0];
    for v in sp.verts.iter() {
        let d = n[0]*(v[0]-w0[0]) + n[1]*(v[1]-w0[1]) + n[2]*(v[2]-w0[2]);
        if d.abs() >= COPLANAR_DIST_EPS { return false }
    }
    true
}

/// **空间加速的预计算**：三角形 BVH + 每个三角形的法向，**整轮只建一次**。
///
/// `[PLAN 第三轮 1]`：缓存法向、平面和方向束。法向原来是**每个候选三角形每条射线**
/// 重算一遍（`sqrt` + 3 次除法），而 `is_coplanar` 与法向点积每次都要它。
struct Accelerator {
    /// 三角形索引 BVH（索引与 `mesh.triangles` 对齐）
    bvh: Bvh,
    /// 每个三角形的单位法向；退化三角形为 `None`（与 [`Mesh::tri_normal`] 逐位一致）
    tri_normals: Vec<Option<[f32; 3]>>,
}

impl Accelerator {
    fn build(mesh: &Mesh) -> Self {
        let nt = mesh.num_triangles();
        // `Bvh::build` 要 `MeshData`（f64）。f32 → f64 是**精确**转换 ⇒ BVH 的 AABB
        // 与 f32 三角形完全重合，剪枝只需覆盖求交容差，不额外引入坐标误差。
        let mut data = MeshData {
            verts: Vec::with_capacity(mesh.num_vertices()),
            faces: Vec::with_capacity(nt),
            mats: Vec::new(),
            patches: Vec::new(),
        };
        for v in 0..mesh.num_vertices() {
            let p = mesh.vertex(v);
            data.verts.push([f64::from(p[0]), f64::from(p[1]), f64::from(p[2])]);
        }
        for t in 0..nt {
            data.faces.push([
                mesh.triangles[3 * t],
                mesh.triangles[3 * t + 1],
                mesh.triangles[3 * t + 2],
            ]);
        }
        let mut tri_normals = Vec::with_capacity(nt);
        for t in 0..nt { tri_normals.push(mesh.tri_normal(t)) }
        Self { bvh: Bvh::build(&data), tri_normals }
    }
}

/// 最近命中（跳过出发 patch / 与出发片共面的片），走 [`Accelerator`] 的 BVH。
///
/// `sp` 是出发平面，由调用方**每个采样点算一次**（原来按射线在函数内重复算）。
///
/// ⚠️ 这里**只换遍历结构，不换判据、不换求交**：
/// 排除规则（出发三角形 / 同 patch / 共面）与 `d > 1e-6` 逐字保留，被排除的面
/// 返回 `None`，于是**不会缩短**搜索区间（`Bvh::nearest_filtered` 的契约）；
/// 等距命中按**三角形输入序**裁决（线性扫描的 `d < bd` 就是"先到者胜" = 编号小者胜）。
fn closest_hit(acc: &Accelerator, mesh: &Mesh, origin: [f32; 3], dir: [f32; 3], from_tri: usize,
               sp: &SourcePlane, skip: SkipMode) -> Option<(usize, f32)>
{
    let from_patch = mesh.patch_ids[from_tri] as usize;
    let n_from = sp.n;
    let hit = |t: usize| -> Option<f32> {
        if t == from_tri { return None }
        if skip == SkipMode::PerPatch && mesh.patch_ids[t] as usize == from_patch { return None }
        let vs = mesh.tri_vertices(t);
        // 法向取自预计算表（退化三角形没有法向 ⇒ 不做共面判定，与旧实现一致）
        if let Some(n) = acc.tri_normals[t] {
            let dot = n_from[0]*n[0] + n_from[1]*n[1] + n_from[2]*n[2];
            if dot > COPLANAR_DOT_MIN && is_coplanar(sp, n, &vs) {
                return None; // 共面 ⇒ 掠射不可见（与 raves 一致）
            }
        }
        match crate::prep::voxelize::ray_triangle_with(origin, dir, vs) {
            Some(d) if d > 1e-6 => Some(d),
            _ => None,
        }
    };
    acc.bvh
        .nearest_filtered(origin, dir, hit)
        .map(|(t, d)| (mesh.patch_ids[t] as usize, d))
}

/// 跑完整积分，产出 raves 的原始累加量。
pub fn integrate_raw(
    mesh: &Mesh, points_per_sqm: f64, rays_per_hemisphere: usize,
) -> Result<RawAccum> {
    integrate_raw_with(SamplerStyle::Raves, mesh, points_per_sqm, rays_per_hemisphere)
}

/// 指定采样策略的完整积分。
pub fn integrate_raw_with(
    style: SamplerStyle, mesh: &Mesh, points_per_sqm: f64, rays_per_hemisphere: usize,
) -> Result<RawAccum> {
    integrate_raw_skip(style, mesh, points_per_sqm, rays_per_hemisphere, SkipMode::PerPatch)
}

/// 与 `integrate_raw_with` 相同，但可指定共面跳过的粒度。
pub fn integrate_raw_skip(
    style: SamplerStyle, mesh: &Mesh, points_per_sqm: f64, rays_per_hemisphere: usize,
    skip: SkipMode,
) -> Result<RawAccum> {
    integrate_raw_opts(style, mesh, points_per_sqm, rays_per_hemisphere, skip,
                       &crate::room::art::kernel::ArtOpts::default())
}

/// 带显式选项的版本（`PLAN22_4` 的 I4：取代环境变量 `RART_DUMP_RAYS`）。
pub fn integrate_raw_opts(
    style: SamplerStyle, mesh: &Mesh, points_per_sqm: f64, rays_per_hemisphere: usize,
    skip: SkipMode, opts: &crate::room::art::kernel::ArtOpts,
) -> Result<RawAccum> {
    let np = mesh.num_patches();
    if np == 0 { return Err("没有 patch".into()) }
    let mut patch_tris: Vec<Vec<usize>> = vec![Vec::new(); np];
    for t in 0..mesh.num_triangles() {
        patch_tris[mesh.patch_ids[t] as usize].push(t);
    }

    // `[PLAN 第三轮 1]` 空间加速：BVH 与法向表**整轮只建一次**（不在采样循环里重建）。
    // 求交、筛选、等距裁决都不变 —— 见 `closest_hit` 的注释。
    let acc = Accelerator::build(mesh);

    // ⚠️ 全部按出发 patch `i` 分开（见 RawAccum 的文档）
    // `[EVAL18 §4quater，2026-12-15]` **只观测、不改变结果**的逐射线 dump：
    // `opts.dump_rays = Some(N)` ⇒ 把前 N 条命中的 (i, j, dist, cos, origin, dir, beam) 打到 stdout，
    // 用**与实现无关**的暴力求交核对 `closest_hit` 返回的距离。
    //
    // `[PLAN22_4 的 I4]` 这原本是环境变量 `RART_DUMP_RAYS`；核心库不读隐式环境变量。
    let dump_n: usize = opts.dump_rays.unwrap_or(0);
    let mut dumped = 0usize;
    if dump_n > 0 {
        println!("#RAYS i j dist cos beam ox oy oz dx dy dz");
    }
    let mut escaped: usize = 0;
    let mut raw = RawAccum {
        points_per_patch: vec![0; np],
        hits: vec![vec![0.0; np]; np],
        distances: vec![vec![0.0; np]; np],
        cosines: vec![vec![0.0; np]; np],
        specular: (0..np).map(|_| std::collections::HashMap::new()).collect(),
        escaped: 0,
        total_rays: 0,
    };

    // `[PLAN22_6 Phase 0]` 检测「非共面 patch + PerPatch」冲突：
    // 若单个 patch 内存在法向夹角 > ~2.5°（dot < 0.999）的三角形，PerPatch 会整块跳过
    // 同 patch 内其它平面上的真实命中并用首三角形法向替代共面判据。
    if skip == SkipMode::PerPatch {
        let mut non_coplanar = 0usize;
        for tris in &patch_tris {
            if tris.len() <= 1 { continue }
            let Some(n0) = mesh.tri_normal(tris[0]) else { continue };
            if tris[1..].iter().any(|&t| {
                mesh.tri_normal(t).map_or(false, |n| n0[0]*n[0] + n0[1]*n[1] + n0[2]*n[2] < 0.999)
            }) {
                non_coplanar += 1;
            }
        }
        if non_coplanar > 0 {
            eprintln!(
                "  ⚠️ 检测到 {non_coplanar}/{np} 个非共面 patch 但共面跳过为 PerPatch \
                 ⇒ 同 patch 内跨平面命中会被跳过，建议传 --skip-coplanar per-tri"
            );
        }
    }

    // 方向束缓存：`pts` 按三角形**连续分组**（上面按 `patch_tris[i]` 顺序 push）⇒ 同一个
    // 三角形的连续采样点法向**逐位相同** ⇒ 半球 / 镜面方向只算一次
    // （`[PLAN 第三轮 1]`「缓存法向、平面和方向束」）。只留最近一个（内存 O(1)）；
    // 键是**三角形索引**而不是法向位模式：两个三角形的法向只差 1 ulp 时不会被误当成
    // 同一个，于是结果与"逐点重算"**逐位相同**。
    let mut bundle: Option<(usize, Vec<([f32; 3], f32)>, Vec<[f32; 3]>)> = None;
    // 逐射线命中表在采样点之间复用，避免每个采样点 4 次分配。
    let mut hit_h: Vec<usize> = Vec::new();
    let mut dist_h: Vec<f32> = Vec::new();
    let mut hit_s: Vec<usize> = Vec::new();
    let mut dist_s: Vec<f32> = Vec::new();

    for i in 0..np {
        if patch_tris[i].is_empty() { continue }
        // 每个三角形单独采样（raves 的 sample_triangle 是按三角形的）
        // 采样点带上「来自哪个三角形」：共面判据要用它（见 closest_hit 的注释）
        let mut pts: Vec<([f32; 3], [f32; 3], usize)> = Vec::new();
        for &t in &patch_tris[i] {
            let tri = mesh.tri_vertices(t);
            let nrm = mesh.tri_normal(t).unwrap_or([0.0, 0.0, 1.0]);
            for p in sampler::sample_triangle(style, tri, nrm, points_per_sqm) {
                pts.push((p, nrm, t));
            }
        }
        raw.points_per_patch[i] = pts.len();
        // patch 的代表法向（该 patch 的第一个三角形）——PerPatch 模式用它，与旧行为一致。
        // 在这里算一次，避免原来「每次 closest_hit 都全表扫描」的 O(N) 开销。
        let rep_tri = *patch_tris[i].first().unwrap_or(&0);
        for (origin, normal, tri_src) in &pts {
            // `[审计 16]` 出发平面每个采样点只算一次（原来每条射线在 `closest_hit` 里重算）。
            // ⚠️ 法向与参考顶点**必须取自同一个三角形**：
            // PerPatch → patch 的首三角形（== 旧行为）；PerTriangle → 出发三角形本身。
            let src_tri = match skip {
                SkipMode::PerPatch => rep_tri,
                SkipMode::PerTriangle => *tri_src,
            };
            let sp = SourcePlane::of(mesh, src_tri);
            if !matches!(&bundle, Some((t, ..)) if *t == *tri_src) {
                let hemi = sampler::hemisphere(style, *normal, rays_per_hemisphere);
                let spec: Vec<[f32; 3]> = hemi.iter().map(|(d, cos)| {
                    [2.0*cos*normal[0] - d[0], 2.0*cos*normal[1] - d[1], 2.0*cos*normal[2] - d[2]]
                }).collect();
                bundle = Some((*tri_src, hemi, spec));
            }
            let (_, hemi, spec) = bundle.as_ref().expect("方向束刚写入");

            hit_h.clear(); hit_h.resize(hemi.len(), usize::MAX);
            dist_h.clear(); dist_h.resize(hemi.len(), 0.0);
            hit_s.clear(); hit_s.resize(spec.len(), usize::MAX);
            dist_s.clear(); dist_s.resize(spec.len(), 0.0);
            escaped += hemi.len() + spec.len();
            for (k, (d, _)) in hemi.iter().enumerate() {
                if let Some((p, dd)) = closest_hit(&acc, mesh, *origin, *d, *tri_src, &sp, skip) { hit_h[k] = p; dist_h[k] = dd; escaped -= 1 }
            }
            for (k, d) in spec.iter().enumerate() {
                if let Some((p, dd)) = closest_hit(&acc, mesh, *origin, *d, *tri_src, &sp, skip) { hit_s[k] = p; dist_s[k] = dd; escaped -= 1 }
            }

            // 累加：每束都「既算 main 又算 specular」（raves `:108-121`）
            //
            // ⚠️⚠️ 原来是 `for j in 0..np { for h in 0..np { for k in rays { … } } }`
            // ——**复杂度 O(np²·rays)/每采样点**，而且**对每个 (j,h) 组合都插入表项**
            // （哪怕 cnt==0）⇒ 内存随 np² 涨。
            //
            // `[实测]` CR4：np 272 → 612（×2.25）时，内存 662 MB → 3.5 GB（×5.3）、
            // 耗时 17 s → 75 s（×4.4），正是 np² 的特征。而实际命中的 (j,h) 组合
            // 最多只有 `射线数` 个 ⇒ 按射线累加即可，结果逐位相同（已验证 md5）。
            for k in 0..hemi.len() {
                let cos = hemi[k].1 as f64;
                if hit_h[k] != usize::MAX {
                    let j = hit_h[k];
                    if dumped < dump_n {
                        dumped += 1;
                        println!("{} {} {:.9} {:.9} H {:.6} {:.6} {:.6} {:.9} {:.9} {:.9}",
                                 i, j, dist_h[k], cos, origin[0], origin[1], origin[2],
                                 hemi[k].0[0], hemi[k].0[1], hemi[k].0[2]);
                    }
                    raw.hits[i][j] += 1.0;
                    raw.distances[i][j] += dist_h[k] as f64;
                    raw.cosines[i][j] += cos;
                }
                if hit_s[k] != usize::MAX {
                    let j = hit_s[k];
                    if dumped < dump_n {
                        dumped += 1;
                        println!("{} {} {:.9} {:.9} S {:.6} {:.6} {:.6} {:.9} {:.9} {:.9}",
                                 i, j, dist_s[k], cos, origin[0], origin[1], origin[2],
                                 spec[k][0], spec[k][1], spec[k][2]);
                    }
                    raw.hits[i][j] += 1.0;
                    raw.distances[i][j] += dist_s[k] as f64;
                    raw.cosines[i][j] += cos;
                }
                // cum_specular[j][h] += 2·|{k : hit_h[k]==j ∧ hit_s[k]==h}|
                if hit_h[k] != usize::MAX && hit_s[k] != usize::MAX {
                    *raw.specular[i]
                        .entry((hit_h[k] as u32, hit_s[k] as u32)).or_insert(0.0) += 2.0;
                }
            }
        }
    }
    raw.escaped = escaped;
    raw.total_rays = raw.points_per_patch.iter().sum::<usize>() * (rays_per_hemisphere * 2);
    Ok(raw)
}

/// 一行搞定的便捷入口（含分频段核）。
pub fn integrate_full(
    mesh: &Mesh, materials: &crate::bundle::Materials,
    points_per_sqm: f64, rays_per_hemisphere: usize,
    humidity: f64, temperature: f64, pressure: f64,
) -> Result<super::kernel::ArtModel> {
    integrate_full_with(SamplerStyle::Raves, mesh, materials,
                        points_per_sqm, rays_per_hemisphere, humidity, temperature, pressure)
}

/// **生产入口（`S0-C`）**：给定完整的 [`crate::phys::air::AirParams`]。
///
/// 与 [`integrate_full`] 的唯一区别是**空气吸收口径显式**：
/// 后者沿用历史默认（`fc/√2` 下边界，raves 口径），而本函数按 `air_params.band_eval`
/// 决定用 `fc` 还是 `fc/√2`。**新代码一律用这个**。
pub fn integrate_full_air(
    mesh: &Mesh, materials: &crate::bundle::Materials,
    points_per_sqm: f64, rays_per_hemisphere: usize,
    air_params: crate::phys::air::AirParams,
) -> Result<super::kernel::ArtModel> {
    integrate_full_air_opts(SamplerStyle::Raves, mesh, materials,
                            points_per_sqm, rays_per_hemisphere, air_params,
                            super::full_integrate::SkipMode::PerPatch,
                            &super::kernel::ArtOpts::default())
}

/// 同 [`integrate_full_air`]，可指定共面跳过粒度。
pub fn integrate_full_air_skip(
    style: SamplerStyle, mesh: &Mesh, materials: &crate::bundle::Materials,
    points_per_sqm: f64, rays_per_hemisphere: usize,
    air_params: crate::phys::air::AirParams, skip: SkipMode,
) -> Result<super::kernel::ArtModel> {
    integrate_full_air_opts(style, mesh, materials, points_per_sqm, rays_per_hemisphere,
                            air_params, skip, &super::kernel::ArtOpts::default())
}

/// **完整显式生产入口（`S0-C` + `I4` + `PLAN22_6`）**：
/// 采样器、空气吸收参数（[`crate::phys::air::AirParams`]）、共面跳过粒度、[`super::kernel::ArtOpts`]
/// 全部显式传入，核心库内零环境变量读取。
#[allow(clippy::too_many_arguments)]
pub fn integrate_full_air_opts(
    style: SamplerStyle, mesh: &Mesh, materials: &crate::bundle::Materials,
    points_per_sqm: f64, rays_per_hemisphere: usize,
    air_params: crate::phys::air::AirParams, skip: SkipMode,
    opts: &super::kernel::ArtOpts,
) -> Result<super::kernel::ArtModel> {
    let raw = integrate_raw_opts(style, mesh, points_per_sqm, rays_per_hemisphere, skip, opts)?;
    let mut model = super::kernel::assemble_with(
        &raw, mesh, rays_per_hemisphere, points_per_sqm, 343.2, opts)?;
    model.patch_material = super::kernel::patch_materials_from_mesh(mesh);
    super::kernel::build_band_kernels_air(&mut model, materials, air_params)?;
    Ok(model)
}

/// 指定采样策略的完整积分。
pub fn integrate_full_with(
    style: SamplerStyle, mesh: &Mesh, materials: &crate::bundle::Materials,
    points_per_sqm: f64, rays_per_hemisphere: usize,
    humidity: f64, temperature: f64, pressure: f64,
) -> Result<super::kernel::ArtModel> {
    integrate_full_at(style, mesh, materials, points_per_sqm, rays_per_hemisphere,
                      humidity, temperature, pressure, std::f64::consts::SQRT_2)
}

/// 同 `integrate_full_with`，但显式指定空气吸收的取值频率除数
/// （`√2` = 频段下边界 `fc/√2`；`1.0` = 中心 `fc`，BRAS 口径）。
#[allow(clippy::too_many_arguments)]
pub fn integrate_full_at(
    style: SamplerStyle, mesh: &Mesh, materials: &crate::bundle::Materials,
    points_per_sqm: f64, rays_per_hemisphere: usize,
    humidity: f64, temperature: f64, pressure: f64, air_at: f64,
) -> Result<super::kernel::ArtModel> {
    integrate_full_at_skip(style, mesh, materials, points_per_sqm, rays_per_hemisphere,
                           humidity, temperature, pressure, air_at, SkipMode::PerPatch)
}

/// 与 `integrate_full_at` 相同，可指定共面跳过的粒度。
#[allow(clippy::too_many_arguments)]
pub fn integrate_full_at_skip(
    style: SamplerStyle, mesh: &Mesh, materials: &crate::bundle::Materials,
    points_per_sqm: f64, rays_per_hemisphere: usize,
    humidity: f64, temperature: f64, pressure: f64, air_at: f64, skip: SkipMode,
) -> Result<super::kernel::ArtModel> {
    integrate_full_opts(style, mesh, materials, points_per_sqm, rays_per_hemisphere,
                        humidity, temperature, pressure, air_at, skip,
                        &super::kernel::ArtOpts::default())
}

/// 带显式 [`super::kernel::ArtOpts`] 的版本（`PLAN22_4` 的 I4）。
pub fn integrate_full_opts(
    style: SamplerStyle, mesh: &Mesh, materials: &crate::bundle::Materials,
    points_per_sqm: f64, rays_per_hemisphere: usize,
    humidity: f64, temperature: f64, pressure: f64, air_at: f64, skip: SkipMode,
    opts: &super::kernel::ArtOpts,
) -> Result<super::kernel::ArtModel> {
    let raw = integrate_raw_opts(style, mesh, points_per_sqm, rays_per_hemisphere, skip, opts)?;
    let mut model = super::kernel::assemble_with(
        &raw, mesh, rays_per_hemisphere, points_per_sqm, 343.2, opts)?;
    model.patch_material = super::kernel::patch_materials_from_mesh(mesh);
    super::kernel::build_band_kernels_at(&mut model, materials, humidity, temperature, pressure, air_at)?;
    Ok(model)
}

// ─────────────────────────────────────────────────────────────────────────────
// 回归测试（审计 16：近共面判定的平移不变性）
// ─────────────────────────────────────────────────────────────────────────────
#[cfg(test)]
mod tests {
    use super::*;

    fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 { a[0]*b[0] + a[1]*b[1] + a[2]*b[2] }

    fn unit_dir(from: [f32; 3], to: [f32; 3]) -> [f32; 3] {
        let d = [to[0]-from[0], to[1]-from[1], to[2]-from[2]];
        let l = (d[0]*d[0] + d[1]*d[1] + d[2]*d[2]).sqrt();
        [d[0]/l, d[1]/l, d[2]/l]
    }

    fn mean3(v: [[f32; 3]; 3]) -> [f32; 3] {
        [(v[0][0]+v[1][0]+v[2][0])/3.0,
         (v[0][1]+v[1][1]+v[2][1])/3.0,
         (v[0][2]+v[1][2]+v[2][2])/3.0]
    }

    /// **穷举参考实现**：与加速前的 `closest_hit` **逐字相同**（一字未改）。
    ///
    /// `[PLAN 第三轮 1]`「先保留穷举作为参考」+「穷举与加速路径逐射线对照」。
    /// 这里刻意**不**复用 [`Accelerator`] 的任何预计算，连法向都每次重算，
    /// 以免"参考实现"与"被测实现"共享同一个错误的缓存。
    fn closest_hit_exhaustive(
        mesh: &Mesh, origin: [f32; 3], dir: [f32; 3], from_tri: usize,
        sp: &SourcePlane, skip: SkipMode,
    ) -> Option<(usize, f32)> {
        let from_patch = mesh.patch_ids[from_tri] as usize;
        let n_from = sp.n;

        let mut best: Option<(usize, f32)> = None;
        for t in 0..mesh.num_triangles() {
            let p = mesh.patch_ids[t] as usize;
            if t == from_tri { continue }
            if skip == SkipMode::PerPatch && p == from_patch { continue }
            if let Some(n) = mesh.tri_normal(t) {
                let dot = n_from[0]*n[0] + n_from[1]*n[1] + n_from[2]*n[2];
                if dot > COPLANAR_DOT_MIN {
                    let vs = mesh.tri_vertices(t);
                    if is_coplanar(sp, n, &vs) {
                        continue; // 共面 ⇒ 掠射不可见（与 raves 一致）
                    }
                }
            }
            if let Some(d) = crate::prep::voxelize::ray_triangle_with(origin, dir, mesh.tri_vertices(t)) {
                if d > 1e-6 && best.map_or(true, |(_, bd)| d < bd) { best = Some((p, d)) }
            }
        }
        best
    }

    /// 逐位相等：patch 号 + 距离的**位模式**（不是近似相等）。
    fn bits_eq(a: Option<(usize, f32)>, b: Option<(usize, f32)>) -> bool {
        match (a, b) {
            (None, None) => true,
            (Some((pa, da)), Some((pb, db))) => pa == pb && da.to_bits() == db.to_bits(),
            _ => false,
        }
    }

    /// 从 `(三角形, patch)` 列表拼一个网格（每个三角形用**独立顶点**，避免焊接干扰）。
    fn mesh_of(tris: &[([[f32; 3]; 3], u32)]) -> Mesh {
        let mut m = Mesh::default();
        for (tri, patch) in tris {
            let base = (m.vertices.len() / 3) as u32;
            for v in tri.iter() { m.vertices.extend_from_slice(v) }
            m.triangles.extend_from_slice(&[base, base + 1, base + 2]);
            m.patch_ids.push(*patch);
            m.material_ids.push(0);
        }
        m
    }

    /// 随机三角形云：每 4 片有 1 片放在 `z = 0` 平面上（彼此**严格共面** ⇒ 触发共面跳过），
    /// 其余是随机朝向的三角形；patch 号随机分块（让 PerPatch / PerTriangle 表现不同）。
    fn clutter(n: usize, patches: usize) -> Mesh {
        let mut s = 0x9E37_79B9_7F4A_7C15u64;
        let mut rnd = || {
            s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
            (s.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut mesh = Mesh::default();
        for t in 0..n {
            let (a, b, c): ([f32; 3], [f32; 3], [f32; 3]) = if t % 4 == 0 {
                // z = 0 平面上的三角形（法向 +Z）⇒ 这一组彼此共面
                let x = (rnd() * 5.0) as f32;
                let y = (rnd() * 5.0) as f32;
                let w = 0.2 + (rnd() * 0.6) as f32;
                let h = 0.2 + (rnd() * 0.6) as f32;
                ([x, y, 0.0], [x + w, y, 0.0], [x, y + h, 0.0])
            } else {
                let p = [(rnd() * 5.0) as f32, (rnd() * 5.0) as f32, (rnd() * 5.0) as f32];
                // 非退化：重抽到两个边向量的叉积足够大为止（确定性种子 ⇒ 结果可复现）
                let mut u = [0.25f32, 0.0, 0.0];
                let mut v = [0.0f32, 0.25, 0.0];
                for _ in 0..16 {
                    let a0 = [(rnd() - 0.5) as f32, (rnd() - 0.5) as f32, (rnd() - 0.5) as f32];
                    let b0 = [(rnd() - 0.5) as f32, (rnd() - 0.5) as f32, (rnd() - 0.5) as f32];
                    let cr = [
                        a0[1]*b0[2] - a0[2]*b0[1],
                        a0[2]*b0[0] - a0[0]*b0[2],
                        a0[0]*b0[1] - a0[1]*b0[0],
                    ];
                    if cr[0]*cr[0] + cr[1]*cr[1] + cr[2]*cr[2] > 1e-3 {
                        u = a0;
                        v = b0;
                        break;
                    }
                }
                (p, [p[0]+u[0], p[1]+u[1], p[2]+u[2]], [p[0]+v[0], p[1]+v[1], p[2]+v[2]])
            };
            let base = (mesh.vertices.len() / 3) as u32;
            for q in [a, b, c] { mesh.vertices.extend_from_slice(&q) }
            mesh.triangles.extend_from_slice(&[base, base + 1, base + 2]);
            mesh.patch_ids.push((rnd() * patches.max(1) as f64) as u32);
            mesh.material_ids.push(0);
        }
        mesh
    }

    /// 2 m × 2 m 的地面，沿对角线 a–c 拆成两片（**各属一个 patch**），
    /// 顶点 c 抬高 `dz`，整体沿 +X 平移 `dx`。
    ///
    /// - `dz = 0`：两片严格共面 —— raves 口径要求**跳过**（否则平面 patch 的
    ///   兄弟三角形会被命中，路径数多 20%）。
    /// - `dz = 0.0625`（1.79°）：折角，落在 `dot > COPLANAR_DOT_MIN`（< 2.56°）
    ///   的窗口内 —— 这就是审计 16 里「沿对角线 2.43° 折角」的最小复现。
    fn folded_floor(dz: f32, dx: f32) -> Mesh {
        let a = [dx, 0.0, 0.0f32];
        let b = [dx + 2.0, 0.0, 0.0f32];
        let c = [dx + 2.0, 2.0, dz];
        let d = [dx, 2.0, 0.0f32];
        let mut vertices = Vec::new();
        let mut triangles = Vec::new();
        for t in [[a, b, c], [a, c, d]].iter() {
            let base = (vertices.len() / 3) as u32;
            for v in t.iter() { vertices.extend_from_slice(v) }
            triangles.extend_from_slice(&[base, base + 1, base + 2]);
        }
        Mesh { vertices, triangles, patch_ids: vec![0, 1], material_ids: vec![0, 0] }
    }

    /// 从 A 片质心沿法向上抬 `lift`，瞄准 B 片质心。
    fn ray_across_fold(mesh: &Mesh, lift: f32) -> ([f32; 3], [f32; 3]) {
        let n = mesh.tri_normal(0).unwrap();
        let ca = mean3(mesh.tri_vertices(0));
        let o = [ca[0] + n[0]*lift, ca[1] + n[1]*lift, ca[2] + n[2]*lift];
        (o, unit_dir(o, mean3(mesh.tri_vertices(1))))
    }

    /// **[审计 16] 折角的两片不是共面片**：整体平移 0/1/2 m 结论必须一致，
    /// 且射线确实能打到姊妹片（旧实现在 shift0 会把整片命中跳过 ⇒ None）。
    ///
    /// `[实测]` 旧判据：shift0 = `None`（错），shift1/2 = 命中 —— 同一几何换个原点就变。
    #[test]
    fn folded_sibling_hit_does_not_depend_on_the_origin() {
        for &skip in [SkipMode::PerPatch, SkipMode::PerTriangle].iter() {
            let mut dists: Vec<f32> = Vec::new();
            for &dx in [0.0f32, 1.0, 2.0].iter() {
                let mesh = folded_floor(0.0625, dx);
                let acc = Accelerator::build(&mesh);
                let (o, dir) = ray_across_fold(&mesh, 0.05);
                let n0 = mesh.tri_normal(0).unwrap();
                let n1 = mesh.tri_normal(1).unwrap();
                let sp = SourcePlane::of(&mesh, 0);
                // 判据本身：折角的两片**不是**共面片
                assert!(!is_coplanar(&sp, n1, &mesh.tri_vertices(1)),
                        "skip={skip:?} dx={dx}：1.79° 折角被判成共面");
                let hit = closest_hit(&acc, &mesh, o, dir, 0, &sp, skip);
                match hit {
                    Some((patch, d)) => {
                        assert_eq!(patch, 1, "skip={skip:?} dx={dx}：应命中姊妹片");
                        dists.push(d);
                    }
                    None => panic!("skip={skip:?} dx={dx}：折角姊妹片的命中被跳过（审计 16 的缺陷）"),
                }
                // 旧判据（绝对平面偏移差）的数值，仅作记录：它随平移变化
                let v0 = mesh.tri_vertices(0)[0];
                let v1 = mesh.tri_vertices(1)[0];
                println!("  skip={skip:?} dx={dx}: 旧偏移差 {:.6} m",
                         (dot3(n1, v1) - dot3(n0, v0)).abs());
            }
            let first = dists[0];
            for d in dists.iter() {
                assert!((d - first).abs() <= 1e-4 * first.abs(),
                        "同一几何的平移副本命中距离应一致：{first} vs {d}");
            }
        }
    }

    /// **[审计 16] 平移副本逐射线命中一致**：射线与网格一起平移（二进坐标 ⇒
    /// 平移是精确的），命中 patch 与距离必须**逐位相同**。
    #[test]
    fn translated_copy_gives_the_same_hits() {
        // 全部是二进小数 ⇒ +1/+2 精确，方向也逐位相同
        let ray_specs: [([f32; 3], [f32; 3], f32); 6] = [
            ([0.25, 0.5, 0.125], [0.5, 1.0, 0.0], 1.0),
            ([0.75, 0.25, 0.25], [0.25, 0.75, 0.0], 0.5),
            ([0.125, 0.875, 0.5], [0.875, 0.125, 0.0], 2.0),
            ([1.5, 0.5, 0.0625], [0.5, 1.5, 0.0], 1.0),
            ([0.5, 1.5, 0.375], [1.5, 0.5, 0.0], 0.25),
            ([1.75, 1.75, 0.03125], [0.25, 0.25, 0.0], 1.0),
        ];
        for &skip in [SkipMode::PerPatch, SkipMode::PerTriangle].iter() {
            let mut base: Vec<Option<(usize, f32)>> = Vec::new();
            for &dx in [0.0f32, 1.0, 2.0].iter() {
                let mesh = folded_floor(0.0625, dx);
                let acc = Accelerator::build(&mesh);
                let sp = SourcePlane::of(&mesh, 0);
                let mut row: Vec<Option<(usize, f32)>> = Vec::new();
                for &(o, aim, lift) in ray_specs.iter() {
                    let origin = [o[0] + dx, o[1], o[2] + lift];
                    let target = [aim[0] + dx, aim[1], aim[2]];
                    let dir = unit_dir(origin, target);
                    row.push(closest_hit(&acc, &mesh, origin, dir, 0, &sp, skip));
                }
                if base.is_empty() {
                    base = row;
                } else {
                    assert_eq!(row, base,
                               "skip={skip:?} dx={dx}：平移副本的逐射线命中与 shift0 不一致");
                }
            }
            // 这一组射线必须至少有一条命中，否则断言是空的
            assert!(base.iter().any(|h| h.is_some()),
                    "skip={skip:?}：样例射线的命中全是 None，测试失去意义");
        }
    }

    /// **共面兄弟仍须跳过**（raves 口径，别为了修 16 把这条弄丢）。
    #[test]
    fn flat_coplanar_sibling_is_still_skipped() {
        for &dx in [0.0f32, 1.0, 2.0].iter() {
            let mesh = folded_floor(0.0, dx);
            let acc = Accelerator::build(&mesh);
            let (o, dir) = ray_across_fold(&mesh, 0.05);
            let n1 = mesh.tri_normal(1).unwrap();
            let sp = SourcePlane::of(&mesh, 0);
            assert!(is_coplanar(&sp, n1, &mesh.tri_vertices(1)),
                    "dx={dx}：严格共面的两片应判成共面");
            for &skip in [SkipMode::PerPatch, SkipMode::PerTriangle].iter() {
                assert_eq!(closest_hit(&acc, &mesh, o, dir, 0, &sp, skip), None,
                           "dx={dx} skip={skip:?}：共面兄弟不得被命中");
            }
        }
    }

    /// 共面判据的**平移不变性**：门限两侧各一组（共面 / 折角），平移 0/1/2 m 结论不变。
    #[test]
    fn coplanar_rule_is_translation_invariant() {
        for &dx in [0.0f32, 1.0, 2.0].iter() {
            let flat = folded_floor(0.0, dx);
            let sp = SourcePlane::of(&flat, 0);
            assert!(is_coplanar(&sp, flat.tri_normal(1).unwrap(), &flat.tri_vertices(1)),
                    "dx={dx}：共面片在平移后仍须判成共面");
            let folded = folded_floor(0.0625, dx);
            let sp = SourcePlane::of(&folded, 0);
            assert!(!is_coplanar(&sp, folded.tri_normal(1).unwrap(), &folded.tri_vertices(1)),
                    "dx={dx}：折角片在平移后仍不得判成共面");
            // 门外的倾斜（dot < 0.999）本来就不进共面判据
            let steep = folded_floor(0.25, dx);
            let n0 = steep.tri_normal(0).unwrap();
            let n1 = steep.tri_normal(1).unwrap();
            assert!(dot3(n0, n1) <= COPLANAR_DOT_MIN,
                    "dx={dx}：抬高 0.25 m 的两片应落在共面判据窗口外");
        }
    }

    /// **[判据] 加速路径与穷举路径逐射线一致**（`[PLAN 第三轮 1]`）。
    ///
    /// 引入空间加速的前提是「保持合法命中筛选及等距裁决」，所以这里判**逐位相等**
    /// （patch 号 + 距离位模式），不是近似相等；两种共面跳过粒度各跑一遍。
    ///
    /// 网格里刻意混入同一平面上的共面片，并有一半射线在两片之间穿行 ⇒
    /// 共面跳过与等距裁决都真的被走到（不是空转）。
    #[test]
    fn accelerated_path_matches_exhaustive_scan() {
        for &(n, npatches) in [(1usize, 1usize), (5, 2), (50, 7), (500, 13), (2000, 31)].iter() {
            let mesh = clutter(n, npatches);
            let acc = Accelerator::build(&mesh);
            let mut s = 0x1234_5678u64;
            let mut rnd = || {
                s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
                (s.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 / (1u64 << 53) as f64
            };
            let mut hits = 0usize;
            for &skip in [SkipMode::PerPatch, SkipMode::PerTriangle].iter() {
                for i in 0..400usize {
                    // 一半射线从一片质心（抬高 2 m）射向另一片质心 ⇒ 命中率高；
                    // 另一半完全随机 ⇒ 覆盖「打不中」与掠射。
                    let (origin, dir) = if i % 2 == 0 {
                        let a = (i * 7) % n;
                        let b = (i * 13 + 5) % n;
                        let ca = mean3(mesh.tri_vertices(a));
                        let o = [ca[0], ca[1], ca[2] + 2.0];
                        (o, unit_dir(o, mean3(mesh.tri_vertices(b))))
                    } else {
                        let o = [(rnd() * 8.0) as f32 - 4.0,
                                 (rnd() * 8.0) as f32 - 4.0,
                                 (rnd() * 8.0) as f32 - 4.0];
                        let t = [(rnd() * 8.0) as f32 - 4.0,
                                 (rnd() * 8.0) as f32 - 4.0,
                                 (rnd() * 8.0) as f32 - 4.0];
                        (o, unit_dir(o, t))
                    };
                    let from = (i * 3) % n;
                    let sp = SourcePlane::of(&mesh, from);
                    let eager = closest_hit(&acc, &mesh, origin, dir, from, &sp, skip);
                    let brute = closest_hit_exhaustive(&mesh, origin, dir, from, &sp, skip);
                    assert!(bits_eq(eager, brute),
                            "n={n} npatches={npatches} skip={skip:?} 射线 #{i}：\
                             加速 {eager:?} vs 穷举 {brute:?}");
                    if brute.is_some() { hits += 1 }
                }
            }
            println!("  n={n:>5} npatches={npatches:>3}：800 条射线（两种粒度），命中 {hits}，不一致 0");
            if n == 1 {
                // ⚠️ n = 1 时唯一的三角形就是出发片，按规则**必须**被排除 ⇒ 命中必然全空。
                // 这不是空转，而是「排除出发片」这条规则的对照：两条路径都得一致地返回 `None`
                // （上面 800 条射线的 `bits_eq` 已经逐条判过 None == None）。
                assert_eq!(hits, 0, "n=1：唯一的三角形就是出发片，不该有任何命中");
            } else {
                assert!(hits > 0, "n={n}：射线全部打空，对照失去意义");
            }
        }
    }

    /// **[判据] 最近面被合法规则排除时，仍能找到更远的合法面**（`[PLAN 第三轮 1]`）。
    ///
    /// 两个场景：最近面分别被**共面规则**与**同 patch 规则**排除。
    /// 两处都先把最近面单独求交一次，确认它**确实挡在路上**（否则断言是空的）。
    #[test]
    fn farther_legal_face_is_found_when_the_nearest_is_excluded() {
        let ray_tri = crate::prep::voxelize::ray_triangle_with;

        // ── 场景 A：最近面与出发片**共面** ⇒ 共面规则跳过它，须落到更远的那片 ──
        // 出发片：z = 0 平面（法向 +Z），patch 0
        let src: [[f32; 3]; 3] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        // 最近面：同在 z = 0 平面上的兄弟（严格共面），patch 1 ⇒ 只能靠共面规则排除
        let sib: [[f32; 3]; 3] = [[2.0, -0.5, 0.0], [4.0, -0.5, 0.0], [2.0, 0.5, 0.0]];
        let o: [f32; 3] = [1.0 / 3.0, 1.0 / 3.0, 0.5]; // 出发片质心抬高 0.5 m
        let dir = unit_dir(o, mean3(sib));
        let d_sib = ray_tri(o, dir, sib).expect("射线本该打到共面兄弟（否则场景空转）");
        // 沿这条射线再走 1 m 处放更远的合法片（水平片，与出发平面相距 1 m ⇒ 不共面）
        let t_far = (-1.0 - o[2]) / dir[2];
        let p_far = [o[0] + t_far * dir[0], o[1] + t_far * dir[1], -1.0];
        assert!(t_far > d_sib, "更远的那片必须在共面兄弟之后：{t_far} vs {d_sib}");
        let far: [[f32; 3]; 3] = [
            [p_far[0] - 0.5, p_far[1] - 0.5, -1.0],
            [p_far[0] + 0.5, p_far[1] - 0.5, -1.0],
            [p_far[0], p_far[1] + 0.5, -1.0],
        ];
        let mesh_a = mesh_of(&[(src, 0), (sib, 1), (far, 2)]);
        let acc_a = Accelerator::build(&mesh_a);
        let sp_a = SourcePlane::of(&mesh_a, 0);
        assert!(is_coplanar(&sp_a, mesh_a.tri_normal(1).unwrap(), &mesh_a.tri_vertices(1)),
                "场景 A 构造错：最近面不是共面兄弟");
        for &skip in [SkipMode::PerPatch, SkipMode::PerTriangle].iter() {
            let eager = closest_hit(&acc_a, &mesh_a, o, dir, 0, &sp_a, skip);
            let brute = closest_hit_exhaustive(&mesh_a, o, dir, 0, &sp_a, skip);
            assert!(bits_eq(eager, brute), "场景 A skip={skip:?}：加速 {eager:?} vs 穷举 {brute:?}");
            let (patch, dist) = brute.expect("场景 A：共面兄弟被跳过后应命中更远的那片");
            assert_eq!(patch, 2,
                       "场景 A skip={skip:?}：应命中更远的合法片（patch 2），而不是 {patch}");
            assert!((dist - t_far).abs() <= 1e-3 * t_far.abs(),
                    "场景 A skip={skip:?}：命中距离 {dist} 应为 {t_far}");
        }

        // ── 场景 B：最近面与出发片**同 patch** ⇒ PerPatch 跳过它，PerTriangle 不跳过 ──
        let o_b: [f32; 3] = [0.25, 0.25, 0.5];
        let dir_b: [f32; 3] = [0.0, 0.0, -1.0];
        let near_b: [[f32; 3]; 3] = [[0.0, 0.0, -1.0], [1.0, 0.0, -1.0], [0.0, 1.0, -1.0]]; // patch 0
        let far_b: [[f32; 3]; 3] = [[0.0, 0.0, -2.0], [1.0, 0.0, -2.0], [0.0, 1.0, -2.0]];  // patch 1
        let mesh_b = mesh_of(&[(src, 0), (near_b, 0), (far_b, 1)]);
        let acc_b = Accelerator::build(&mesh_b);
        let sp_b = SourcePlane::of(&mesh_b, 0);
        let d_near = ray_tri(o_b, dir_b, near_b).expect("射线本该打到最近面（否则场景空转）");
        assert!((d_near - 1.5).abs() < 1e-5, "场景 B 构造错：最近面距离 {d_near} 应为 1.5");
        assert!(!is_coplanar(&sp_b, mesh_b.tri_normal(1).unwrap(), &mesh_b.tri_vertices(1)),
                "场景 B 构造错：最近面不该被判成共面（否则分不清是哪种规则排除的）");
        for &(skip, want_patch, want_d) in [
            // PerPatch：同 patch 的最近面被跳过 ⇒ 更远的合法片（patch 1，距离 2.5）
            (SkipMode::PerPatch, 1usize, 2.5f32),
            // PerTriangle：最近面在别的平面上 ⇒ 不在 PerPatch 的排除范围，它自己就是答案
            (SkipMode::PerTriangle, 0usize, 1.5f32),
        ].iter() {
            let eager = closest_hit(&acc_b, &mesh_b, o_b, dir_b, 0, &sp_b, skip);
            let brute = closest_hit_exhaustive(&mesh_b, o_b, dir_b, 0, &sp_b, skip);
            assert!(bits_eq(eager, brute), "场景 B skip={skip:?}：加速 {eager:?} vs 穷举 {brute:?}");
            let (patch, dist) = brute.expect("场景 B：应有命中");
            assert_eq!((patch, dist), (want_patch, want_d), "场景 B skip={skip:?}");
        }
    }
}
