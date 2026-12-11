//! 形状因子积分。
//!
//! # 与 raves 对齐的三个关键细节
//!
//! 1. `path_index(i, j) = i + j * num_patches`（**列优先**，`compute_ART.py:320`）
//! 2. `path_lengths` 用**命中数**平均，不是射线总数
//! 3. 不区分「正向/反向」可见性时，取**两者的交集**（`compute_ART.py:416`）
//!    —— 这条是 raves 保证 `A` 矩阵物理一致性的做法

use super::{BandKernel, IntegrateOpts, Integrator, Kernels, Scene};
use crate::prep::voxelize::{cross_stub, ray_triangle_with};
use crate::Result;
use crate::bundle::Csr;

/// ★ **默认**：复现 raves 的语义（CPU 版）。
///
/// `[待验]` 性能：CR4（5022 三角 / 1361 patch / 30 点/m²）在纯 CPU 上是小时级。
/// PLAN12 §3.2 的目标是靠 rayon + 无 GIL 拉到分钟级；更远的路线是 M4 硬件光追
/// （PLAN04 实测 1.35–1.65 G ray-bounce/s）。
pub struct PatchRayIntegrator;

impl Integrator for PatchRayIntegrator {
    fn integrate(&self, scene: &Scene, opts: &IntegrateOpts) -> Result<Kernels> {
        let num_patches = scene.mesh.num_patches();
        // ⚠️ raves 用 num_patches²（不是 num_triangles²）
        let num_paths = num_patches * num_patches;

        let mut path_length_sum = vec![0.0f64; num_paths];
        let mut path_hits = vec![0u32; num_paths];
        let mut path_etendues = vec![0.0f32; num_paths];

        // 每个 patch 的三角形
        let mut patch_tris: Vec<Vec<usize>> = vec![Vec::new(); num_patches];
        for t in 0..scene.mesh.num_triangles() {
            patch_tris[scene.mesh.patch_ids[t] as usize].push(t);
        }

        // 对每个采样点发半球射线
        for (pi, tris) in patch_tris.iter().enumerate() {
            if tris.is_empty() { continue }
            let samples = sample_patch(scene, tris, opts.points_per_square_meter);
            for (origin, normal) in &samples {
                let dirs = hemisphere_dirs(*normal, opts.rays_per_hemisphere);
                for d in &dirs {
                    if let Some((hit_patch, dist)) = closest_hit(scene, *origin, *d, Some(pi)) {
                        // raves：path_index(i, j) = i + j * num_patches
                        // 这里 i = 命中方（被看到），j = 出发方
                        let idx = hit_patch + pi * num_patches;
                        path_length_sum[idx] += dist as f64;
                        path_hits[idx] += 1;
                    }
                }
            }
        }

        // 长度 = 命中数平均
        let mut path_lengths = vec![0.0f32; num_paths];
        for i in 0..num_paths {
            if path_hits[i] > 0 {
                path_lengths[i] = (path_length_sum[i] / path_hits[i] as f64) as f32;
            }
        }

        // 可见性 = 两个方向都可见（raves 的做法，保证 A 物理一致）
        let mut visible = vec![false; num_paths];
        for j in 0..num_patches {
            for i in 0..num_patches {
                let a = path_lengths[i + j * num_patches] != 0.0;
                let b = path_lengths[j + i * num_patches] != 0.0;
                visible[i + j * num_patches] = a && b;
                if !visible[i + j * num_patches] {
                    path_lengths[i + j * num_patches] = 0.0;
                }
            }
        }

        // path_indexing：1 起，0 = 无效
        let mut path_indexing = vec![0i32; num_paths];
        let mut next = 0i32;
        for k in 0..num_paths {
            if visible[k] {
                next += 1;
                path_indexing[k] = next;
                path_etendues[k] = path_lengths[k];
            }
        }
        let num_visible = next as usize;

        // 每个频段一套核。这里只做「吸声 × 散射占比」的最小正确版本，
        // 空气吸收与 diffuse/specular 分核留到接入 GPU 后端时补。
        let mut bands = Vec::with_capacity(scene.materials.band_centers_hz.len());
        for (bi, &fc) in scene.materials.band_centers_hz.iter().enumerate() {
            let mut rows: Vec<Vec<(u32, f32)>> = vec![Vec::new(); num_visible];
            // 散射/镜面**分开存**：`kernel.rs` 的 `diffuse_sub`/`specular_sub` 是分开消费的
            let mut rows_d: Vec<Vec<(u32, f32)>> = vec![Vec::new(); num_visible];
            let mut rows_s: Vec<Vec<(u32, f32)>> = vec![Vec::new(); num_visible];
            for j in 0..num_patches {
                for i in 0..num_patches {
                    let k = i + j * num_patches;
                    let pid = path_indexing[k];
                    if pid == 0 { continue }
                    // 出发 patch 的平均 α 与 s（面积加权）
                    let (alpha, scatter) = patch_coeffs(scene, &patch_tris[j], bi);
                    let gain = (1.0 - alpha) as f32;
                    // 能量口径：吸收 α；反射 (1−α) 里 s 份散射、(1−s) 份镜面
                    let diff = gain * (scatter as f32);
                    let spec = gain * (1.0 - scatter as f32);
                    let r = (pid - 1) as usize;
                    rows[r].push((pid as u32 - 1, diff + spec));
                    rows_d[r].push((pid as u32 - 1, diff));
                    rows_s[r].push((pid as u32 - 1, spec));
                }
            }
            // ⚠️ `[踩过]` 第一版这三个字段是**同一个 CSR 的 clone** ⇒ 散射系数算完被合并掉、
            // 等于完全没用（`PLAN17 §20.2`）。`kernel.rs` 的 `diffuse_sub`/`specular_sub`
            // 本来就是分开消费的，同源会让它把镜面算两遍。
            let csr = build_csr(rows, num_visible);
            let csr_d = build_csr(rows_d, num_visible);
            let csr_s = build_csr(rows_s, num_visible);
            // 自检（在链门禁）：三通道必须满足 total = diffuse + specular，且稀疏结构一致。
            // 这条能直接抓住"算了 diff/spec 又合并回去"那类退化（§20.2）。
            let mut worst = 0.0f32;
            for r in 0..num_visible {
                let (a0, a1) = (csr.indptr[r] as usize, csr.indptr[r + 1] as usize);
                let (d0, d1) = (csr_d.indptr[r] as usize, csr_d.indptr[r + 1] as usize);
                let (s0, s1) = (csr_s.indptr[r] as usize, csr_s.indptr[r + 1] as usize);
                assert!(a1 - a0 == d1 - d0 && a1 - a0 == s1 - s0,
                        "三通道稀疏结构不一致（行 {r}）：{:?}/{:?}/{:?}", a1 - a0, d1 - d0, s1 - s0);
                for k in 0..(a1 - a0) {
                    assert!(csr.indices[a0 + k] == csr_d.indices[d0 + k]
                         && csr.indices[a0 + k] == csr_s.indices[s0 + k],
                         "三通道列索引不一致（行 {r}）");
                    let sum = csr_d.data[d0 + k] + csr_s.data[s0 + k];
                    worst = worst.max((csr.data[a0 + k] - sum).abs());
                }
            }
            assert!(worst < 1e-6, "total ≠ diffuse + specular（最大偏差 {worst:.3e}）");
            bands.push(BandKernel {
                center_hz: fc,
                diffuse: csr_d,
                specular: csr_s,
                total: csr,
            });
        }

        Ok(Kernels {
            num_paths: num_visible,
            path_lengths,
            path_etendues,
            bands,
            path_indexing,
        })
    }
}

/// 在 patch 上均匀采样（面积加权）。
fn sample_patch(scene: &Scene, tris: &[usize], density: f64) -> Vec<([f32; 3], [f32; 3])> {
    let mut out = Vec::new();
    for &t in tris {
        let area = scene.mesh.tri_area(t) as f64;
        let n = (area * density).round().max(1.0) as usize;
        let [a, b, c] = scene.mesh.tri_vertices(t);
        let normal = scene.mesh.tri_normal(t).unwrap_or([0.0, 0.0, 1.0]);
        // 黄金比例低差异序列（与 raves 的 sample_triangle 同思路）
        let phi = 0.618_033_988_749_895;
        for s in 0..n {
            let u = ((s as f64 + 0.5) / n as f64) as f32;
            let v = ((s as f64 * phi) % 1.0) as f32;
            let (u, v) = if u + v > 1.0 { (1.0 - u, 1.0 - v) } else { (u, v) };
            let p = [
                a[0] + u * (b[0] - a[0]) + v * (c[0] - a[0]),
                a[1] + u * (b[1] - a[1]) + v * (c[1] - a[1]),
                a[2] + u * (b[2] - a[2]) + v * (c[2] - a[2]),
            ];
            out.push((p, normal));
        }
    }
    out
}

/// 半球方向（余弦加权，用黄金螺旋保证低差异）。
fn hemisphere_dirs(normal: [f32; 3], count: u32) -> Vec<[f32; 3]> {
    let (t, b) = tangent_basis(normal);
    let n = count.max(1);
    let phi = 0.618_033_988_749_895;
    let mut out = Vec::with_capacity(n as usize);
    for i in 0..n {
        // 余弦加权：r = sqrt(u)
        let u = ((i as f64 + 0.5) / n as f64) as f32;
        let r = u.sqrt();
        let theta = 2.0 * std::f32::consts::PI * ((i as f64 * phi) % 1.0) as f32;
        let z = (1.0 - u).max(0.0).sqrt();
        let d = [
            t[0] * r * theta.cos() + b[0] * r * theta.sin() + normal[0] * z,
            t[1] * r * theta.cos() + b[1] * r * theta.sin() + normal[1] * z,
            t[2] * r * theta.cos() + b[2] * r * theta.sin() + normal[2] * z,
        ];
        out.push(d);
    }
    out
}

fn tangent_basis(n: [f32; 3]) -> ([f32; 3], [f32; 3]) {
    let up = if n[2].abs() < 0.9 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] };
    let t = normalize(cross_stub(up, n));
    let b = cross_stub(n, t);
    (t, b)
}

fn normalize(v: [f32; 3]) -> [f32; 3] {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if l < 1e-12 { [0.0, 0.0, 1.0] } else { [v[0] / l, v[1] / l, v[2] / l] }
}

/// 最近命中（排除出发 patch 自身与共面三角形）。
fn closest_hit(
    scene: &Scene,
    origin: [f32; 3],
    dir: [f32; 3],
    exclude_patch: Option<usize>,
) -> Option<(usize, f32)> {
    let mut best: Option<(usize, f32)> = None;
    for t in 0..scene.mesh.num_triangles() {
        if exclude_patch == Some(scene.mesh.patch_ids[t] as usize) { continue }
        if let Some(dist) = ray_triangle_with(origin, dir, scene.mesh.tri_vertices(t)) {
            if dist > 1e-6 && best.map_or(true, |(_, d)| dist < d) {
                best = Some((scene.mesh.patch_ids[t] as usize, dist));
            }
        }
    }
    best
}

/// 出发 patch 在频段 `bi` 上的面积加权 (α, s)。
fn patch_coeffs(scene: &Scene, tris: &[usize], bi: usize) -> (f64, f64) {
    let mut area = 0.0;
    let mut acc_a = 0.0;
    let mut acc_s = 0.0;
    for &t in tris {
        let a = scene.mesh.tri_area(t) as f64;
        let mid = scene.mesh.material_ids[t] as usize;
        if let Some((_, m)) = scene.materials.materials.iter().nth(mid) {
            area += a;
            acc_a += m.absorption.get(bi).copied().unwrap_or(0.0) * a;
            acc_s += m.scattering.get(bi).copied().unwrap_or(0.0) * a;
        }
    }
    if area <= 0.0 { (0.0, 0.0) } else { (acc_a / area, acc_s / area) }
}

fn build_csr(rows: Vec<Vec<(u32, f32)>>, n: usize) -> Csr {
    let mut indptr = Vec::with_capacity(n + 1);
    let mut indices = Vec::new();
    let mut data = Vec::new();
    indptr.push(0u32);
    for r in rows {
        for (c, v) in r {
            indices.push(c);
            data.push(v);
        }
        indptr.push(indices.len() as u32);
    }
    Csr { rows: n, cols: n, indptr, indices, data }
}
