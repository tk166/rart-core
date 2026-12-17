//! ★ 材质混合 —— PLAN12 §8.1 的**新 feature**（降平面数）。
//!
//! # 为什么这是最大的优化杠杆
//!
//! `[实测]` BRAS CR4 的**真的有面**的平面只有 **204 个**，1361 patch 的膨胀
//! 全来自「材质 × 平面」的组合 ⇒ **降平面数的空间在材质侧，不在几何侧**。
//!
//! # 判据（必须能证伪）
//!
//! 降 patch 数不能凭空做，必须保住 Siltanen 2008 §2.2 的两个量：
//! **体积**与**吸声面积**。混合材质本质上是把「面积加权平均 α」当作等效材质，
//! 使得 `Σ α_i S_i` 不变（一阶矩守恒）。
//!
//! ⇒ 判据：混合前后 `Σ α_i S_i` 的逐频段偏差 < 1%。

use super::Mesh;
use crate::bundle::Materials;

/// 材质混合策略。
pub trait MaterialBlender {
    /// 输入：mesh（已共面聚类）+ 材质表。
    /// 输出：新的 patch 划分与（可能新增的）等效材质。
    fn blend(&self, mesh: &mut Mesh, materials: &mut Materials) -> BlendReport;
}

#[derive(Debug, Clone, Default)]
pub struct BlendReport {
    pub patches_before: usize,
    pub patches_after: usize,
    /// 新建的等效材质名（`Equivalent_*`）
    pub created_materials: Vec<String>,
    /// 逐频段的 `Σ α S` 相对偏差（判据用）
    pub absorbed_energy_rel_error: Vec<f64>,
}

/// **现状**：保持材质边界，不混合。用来复现 REF01 的 1361 patch 基线。
pub struct KeepSeparate;

impl MaterialBlender for KeepSeparate {
    fn blend(&self, mesh: &mut Mesh, _materials: &mut Materials) -> BlendReport {
        BlendReport {
            patches_before: mesh.num_patches(),
            patches_after: mesh.num_patches(),
            ..Default::default()
        }
    }
}

/// ★ **默认**：每个平面合成 1 个等效材质（面积加权）。
///
/// 预期把 CR4 从 1361 patch 降到 ~204。
pub struct AreaWeightedMix;

impl MaterialBlender for AreaWeightedMix {
    fn blend(&self, mesh: &mut Mesh, materials: &mut Materials) -> BlendReport {
        let before = mesh.num_patches();
        let nb = materials.band_centers_hz.len();

        // 先记录原 `Σ α S`（逐频段），用于事后核对
        let mut absorbed_before = vec![0.0f64; nb];
        for t in 0..mesh.num_triangles() {
            let m = &materials.materials[&mat_name(materials, mesh.material_ids[t])];
            let a = mesh.tri_area(t) as f64;
            for b in 0..nb {
                absorbed_before[b] += m.absorption[b] * a;
            }
        }

        // 按 patch 分组算面积加权平均
        let np = before;
        let mut patch_area = vec![0.0f64; np];
        let mut patch_alpha = vec![vec![0.0f64; nb]; np];
        let mut patch_scatter = vec![vec![0.0f64; nb]; np];
        let mut patch_material = vec![u32::MAX; np];
        for t in 0..mesh.num_triangles() {
            let p = mesh.patch_ids[t] as usize;
            let a = mesh.tri_area(t) as f64;
            patch_area[p] += a;
            patch_material[p] = patch_material[p].min(mesh.material_ids[t]);
            let m = &materials.materials[&mat_name(materials, mesh.material_ids[t])];
            let sc = materials.scattering_of(m);
            for b in 0..nb {
                patch_alpha[p][b] += m.absorption[b] * a;
                patch_scatter[p][b] += sc[b] * a;
            }
        }

        // 每个 patch 生成一个等效材质（先全部写入 BTreeMap，再统一按最终字典序回查真实 material_id，
        // 避免已有材质名字典序晚于 "Equivalent_P..." 或 p>=10 时下标全部错位）
        let mut created = Vec::with_capacity(np);
        for p in 0..np {
            let area = patch_area[p].max(1e-12);
            let name = format!("Equivalent_P{p}");
            let absorption: Vec<f64> = patch_alpha[p].iter().map(|v| v / area).collect();
            let scattering: Vec<f64> = patch_scatter[p].iter().map(|v| v / area).collect();
            let keep_scatter = scattering.iter().any(|v| *v > 1e-9);
            materials.materials.insert(name.clone(), crate::bundle::Material {
                absorption,
                scattering: if keep_scatter { scattering } else { Vec::new() },
                // 聚类材质不继承透射（TL 只能由材料表显式声明）
                transmission_loss: Vec::new(),
            });
            created.push(name);
        }
        let name_to_id: std::collections::HashMap<String, u32> = materials
            .materials
            .keys()
            .enumerate()
            .map(|(i, k)| (k.clone(), i as u32))
            .collect();
        let patch_to_mat: Vec<u32> = created.iter().map(|n| name_to_id[n]).collect();

        // 重写每个三角形的材质 id
        for t in 0..mesh.num_triangles() {
            mesh.material_ids[t] = patch_to_mat[mesh.patch_ids[t] as usize];
        }

        // 核对 `Σ α S` 是否守恒
        let mut absorbed_after = vec![0.0f64; nb];
        for t in 0..mesh.num_triangles() {
            let m = &materials.materials[&mat_name(materials, mesh.material_ids[t])];
            let a = mesh.tri_area(t) as f64;
            for b in 0..nb {
                absorbed_after[b] += m.absorption[b] * a;
            }
        }
        let rel: Vec<f64> = (0..nb)
            .map(|b| if absorbed_before[b].abs() > 1e-12 {
                (absorbed_after[b] - absorbed_before[b]).abs() / absorbed_before[b]
            } else { 0.0 })
            .collect();

        let _ = patch_material;
        BlendReport {
            patches_before: before,
            patches_after: np,
            created_materials: created,
            absorbed_energy_rel_error: rel,
        }
    }
}

/// 按吸声相似度把材质聚成 `k` 类（中间档）。
pub struct ClusterMix {
    pub k: usize,
}

impl MaterialBlender for ClusterMix {
    fn blend(&self, mesh: &mut Mesh, materials: &mut Materials) -> BlendReport {
        // 简化实现：先按 AreaWeightedMix 得到每 patch 的等效材质，再把 α 曲线
        // 按「最相似的 k 类中心」归并。
        //
        // `[待验]` 聚类中心用均匀抽样的初始点，不是最优；
        // 对 REF01 的对拍够用（它只要求 patch 数落在一个量级）。
        let before = mesh.num_patches();
        let nb = materials.band_centers_hz.len();
        let np = before;

        let mut patch_area = vec![0.0f64; np];
        let mut patch_alpha = vec![vec![0.0f64; nb]; np];
        for t in 0..mesh.num_triangles() {
            let p = mesh.patch_ids[t] as usize;
            let a = mesh.tri_area(t) as f64;
            patch_area[p] += a;
            let m = &materials.materials[&mat_name(materials, mesh.material_ids[t])];
            for b in 0..nb {
                patch_alpha[p][b] += m.absorption[b] * a;
            }
        }
        for p in 0..np {
            let a = patch_area[p].max(1e-12);
            for b in 0..nb { patch_alpha[p][b] /= a; }
        }

        let k = self.k.clamp(1, np.max(1));
        // 初始中心：按首频段 α 排序后均匀取 k 个
        let mut order: Vec<usize> = (0..np).collect();
        order.sort_by(|&a, &b| patch_alpha[a][0].total_cmp(&patch_alpha[b][0]));
        let centers: Vec<Vec<f64>> = (0..k)
            .map(|i| patch_alpha[order[i * np / k.max(1)]].clone())
            .collect();

        let mut assign = vec![0usize; np];
        for p in 0..np {
            let mut best = (f64::INFINITY, 0usize);
            for (ci, c) in centers.iter().enumerate() {
                let d: f64 = (0..nb).map(|b| (patch_alpha[p][b] - c[b]).powi(2)).sum();
                if d < best.0 { best = (d, ci); }
            }
            assign[p] = best.1;
        }

        // 每类合成一个材质（同样在 BTreeMap 写入后按最终键序反查真实 material_id）
        let mut absorbed_before = vec![0.0f64; nb];
        for p in 0..np {
            for b in 0..nb { absorbed_before[b] += patch_alpha[p][b] * patch_area[p]; }
        }
        let mut created = Vec::with_capacity(k);
        for ci in 0..k {
            let mut area = 0.0f64;
            let mut acc = vec![0.0f64; nb];
            for p in 0..np {
                if assign[p] == ci {
                    area += patch_area[p];
                    for b in 0..nb { acc[b] += patch_alpha[p][b] * patch_area[p]; }
                }
            }
            let name = format!("Cluster_C{ci}");
            let absorption: Vec<f64> = acc.iter().map(|v| v / area.max(1e-12)).collect();
            materials.materials.insert(name.clone(), crate::bundle::Material {
                absorption, scattering: Vec::new(), transmission_loss: Vec::new(),
            });
            created.push(name);
        }
        let name_to_id: std::collections::HashMap<String, u32> = materials
            .materials
            .keys()
            .enumerate()
            .map(|(i, k)| (k.clone(), i as u32))
            .collect();
        let cluster_to_mat: Vec<u32> = created.iter().map(|n| name_to_id[n]).collect();
        for t in 0..mesh.num_triangles() {
            let p = mesh.patch_ids[t] as usize;
            mesh.material_ids[t] = cluster_to_mat[assign[p]];
        }
        let mut absorbed_after = vec![0.0f64; nb];
        for t in 0..mesh.num_triangles() {
            let m = &materials.materials[&mat_name(materials, mesh.material_ids[t])];
            let a = mesh.tri_area(t) as f64;
            for b in 0..nb { absorbed_after[b] += m.absorption[b] * a; }
        }
        let rel: Vec<f64> = (0..nb)
            .map(|b| if absorbed_before[b].abs() > 1e-12 {
                (absorbed_after[b] - absorbed_before[b]).abs() / absorbed_before[b]
            } else { 0.0 })
            .collect();

        BlendReport {
            patches_before: before,
            patches_after: np,
            created_materials: created,
            absorbed_energy_rel_error: rel,
        }
    }
}

/// 材质 id → 名字。`BTreeMap` 的键序即 id 序（写入时按序插入）。
fn mat_name(materials: &Materials, id: u32) -> String {
    materials
        .materials
        .keys()
        .nth(id as usize)
        .cloned()
        .unwrap_or_else(|| panic!("材质 id {id} 越界（共 {} 个）", materials.materials.len()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    #[test]
    fn blend_preserves_material_ids_when_names_sort_after_generated_prefix() {
        // 已有材质名 "plaster" / "wood" 字典序均在 "Equivalent_P*" / "Cluster_C*" 之后；
        // 旧代码假定新材质插在末尾，会导致 material_ids 全部错位！
        let mut mats = BTreeMap::new();
        mats.insert("plaster".into(), crate::bundle::Material {
            absorption: vec![0.10, 0.10],
            scattering: vec![0.10, 0.10],
            transmission_loss: vec![],
        });
        mats.insert("wood".into(), crate::bundle::Material {
            absorption: vec![0.80, 0.80],
            scattering: vec![0.20, 0.20],
            transmission_loss: vec![],
        });
        let mut materials = Materials {
            band_centers_hz: vec![500.0, 1000.0],
            materials: mats,
        };
        let mut mesh = Mesh {
            vertices: vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0],
            triangles: vec![0, 1, 2, 1, 3, 2],
            patch_ids: vec![0, 1],
            material_ids: vec![0, 1], // tri0 -> plaster(0.1), tri1 -> wood(0.8)
        };
        let rep = AreaWeightedMix.blend(&mut mesh, &mut materials);
        assert!(rep.absorbed_energy_rel_error.iter().all(|&e| e < 1e-9),
                "AreaWeightedMix 能量不守恒：{:?}", rep.absorbed_energy_rel_error);
        assert_eq!(mat_name(&materials, mesh.material_ids[0]), "Equivalent_P0");
        assert_eq!(mat_name(&materials, mesh.material_ids[1]), "Equivalent_P1");
        assert!((materials.materials["Equivalent_P0"].absorption[0] - 0.10).abs() < 1e-9);
        assert!((materials.materials["Equivalent_P1"].absorption[0] - 0.80).abs() < 1e-9);

        // 再验 ClusterMix
        let rep2 = ClusterMix { k: 2 }.blend(&mut mesh, &mut materials);
        assert!(rep2.absorbed_energy_rel_error.iter().all(|&e| e < 1e-9),
                "ClusterMix 能量不守恒：{:?}", rep2.absorbed_energy_rel_error);
    }
}
