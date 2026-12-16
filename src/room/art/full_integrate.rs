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
//! `O(points × 2·rays × triangles)`。鞋盒（12 三角、1800 点、512 射线）约数秒；
//! CR4 规模（1 万三角）在 CPU 上要小时级 ⇒ 生产要用 GPU 版（待实现）。

use super::kernel::RawAccum;
use super::sampler::{self, SamplerStyle};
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
/// 判据：法向夹角 < 1e-3 **且** 平面偏移差 < 1e-3 ⇒ 共面 ⇒ 跳过。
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

fn closest_hit(mesh: &Mesh, origin: [f32; 3], dir: [f32; 3], from_tri: usize,
               rep_tri: usize, skip: SkipMode) -> Option<(usize, f32)>
{
    let from_patch = mesh.patch_ids[from_tri] as usize;
    // ⚠️ 法向与平面偏移**必须取自同一个三角形**。
    // PerPatch：都用 patch 的首三角形（== 旧行为）；
    // PerTriangle：都用出发三角形本身。
    // （第一版把 PerPatch 的法向取自 patch 首三角形、偏移取自出发三角形，
    //  两者不在同一平面上 ⇒ 共面判据失真，T60 白掉 4%。）
    let src = match skip {
        SkipMode::PerPatch => rep_tri,
        SkipMode::PerTriangle => from_tri,
    };
    let n_from = mesh.tri_normal(src).unwrap_or([0.0f32, 0.0, 1.0]);
    let v_from = mesh.tri_vertices(src)[0];
    let d_from = n_from[0]*v_from[0] + n_from[1]*v_from[1] + n_from[2]*v_from[2];

    let mut best: Option<(usize, f32)> = None;
    for t in 0..mesh.num_triangles() {
        let p = mesh.patch_ids[t] as usize;
        if t == from_tri { continue }
        if skip == SkipMode::PerPatch && p == from_patch { continue }
        if let Some(n) = mesh.tri_normal(t) {
            let dot = n_from[0]*n[0] + n_from[1]*n[1] + n_from[2]*n[2];
            if dot > 0.999 {
                let v = mesh.tri_vertices(t)[0];
                let d = n[0]*v[0] + n[1]*v[1] + n[2]*v[2];
                if (d - d_from).abs() < 1e-3 {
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

/// 跑完整积分，产出 raves 的原始累加量。
pub fn integrate_raw(
    mesh: &Mesh, points_per_sqm: f64, rays_per_hemisphere: usize,
) -> Result<RawAccum> {
    integrate_raw_with(SamplerStyle::from_env(), mesh, points_per_sqm, rays_per_hemisphere)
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
            let hemi = sampler::hemisphere(style, *normal, rays_per_hemisphere);
            let spec: Vec<[f32; 3]> = hemi.iter().map(|(d, cos)| {
                [2.0*cos*normal[0] - d[0], 2.0*cos*normal[1] - d[1], 2.0*cos*normal[2] - d[2]]
            }).collect();

            let mut hit_h = vec![usize::MAX; hemi.len()];
            let mut dist_h = vec![0.0f32; hemi.len()];
            let mut hit_s = vec![usize::MAX; spec.len()];
            let mut dist_s = vec![0.0f32; spec.len()];
            escaped += hemi.len() + spec.len();
            for (k, (d, _)) in hemi.iter().enumerate() {
                if let Some((p, dd)) = closest_hit(mesh, *origin, *d, *tri_src, rep_tri, skip) { hit_h[k] = p; dist_h[k] = dd; escaped -= 1 }
            }
            for (k, d) in spec.iter().enumerate() {
                if let Some((p, dd)) = closest_hit(mesh, *origin, *d, *tri_src, rep_tri, skip) { hit_s[k] = p; dist_s[k] = dd; escaped -= 1 }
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
    integrate_full_with(SamplerStyle::from_env(), mesh, materials,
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
