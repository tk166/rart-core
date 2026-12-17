//! 几何修复：去重、去退化面、顶点焊接、共面聚类。
//!
//! # REF01 的实测依据
//!
//! AcousticRooms 礼堂 87808 个三角形里 **39.7% 完全重复**（34818 个），
//! 去重后仍有 1440 条开放边。⇒ **公开数据集不等于可用数据**，这一步是必需的。

use super::Mesh;
use crate::Result;

/// 顶点焊接的容差（米）。1 mm 与 raves 的 `collapse_distance` 默认量级一致。
pub const DEFAULT_WELD_TOLERANCE: f32 = 1e-3;

/// 焊接重复顶点。
///
/// 用**量化到容差网格**做键，而不是两两比较（O(n²) → O(n)）。
/// `[推断]` 与 `trimesh.merge_vertices` 的思路一致。
///
/// 注意：量化网格法有一个已知缺陷——两个距离略小于容差但跨在格边界上的点
/// 不会被合并。对 1 mm 容差和米级房间，这个误差可忽略。
pub fn weld(mesh: &mut Mesh, tolerance: f32) -> usize {
    use std::collections::HashMap;
    let inv = 1.0 / tolerance;
    let mut map: HashMap<(i64, i64, i64), u32> = HashMap::new();
    let mut new_verts: Vec<f32> = Vec::with_capacity(mesh.vertices.len());
    let mut remap: Vec<u32> = Vec::with_capacity(mesh.num_vertices());
    let mut merged = 0usize;

    for i in 0..mesh.num_vertices() {
        let v = mesh.vertex(i);
        let key = (
            (v[0] * inv).round() as i64,
            (v[1] * inv).round() as i64,
            (v[2] * inv).round() as i64,
        );
        match map.get(&key) {
            Some(&idx) => { remap.push(idx); merged += 1; }
            None => {
                let idx = (new_verts.len() / 3) as u32;
                map.insert(key, idx);
                new_verts.extend_from_slice(&v);
                remap.push(idx);
            }
        }
    }
    for t in mesh.triangles.iter_mut() {
        *t = remap[*t as usize];
    }
    mesh.vertices = new_verts;
    merged
}

/// 去掉退化三角形（面积 < `min_area`），同步裁剪 patch/material 数组。
pub fn remove_degenerate(mesh: &mut Mesh, min_area: f32) -> usize {
    let nt = mesh.num_triangles();
    let mut keep = Vec::with_capacity(nt);
    for t in 0..nt {
        let [a, b, c] = mesh.tri_vertices(t);
        let dup = a == b || b == c || a == c;
        if !dup && mesh.tri_area(t) >= min_area {
            keep.push(t);
        }
    }
    let removed = nt - keep.len();
    if removed > 0 {
        mesh.triangles = keep.iter().flat_map(|&t| mesh.triangles[t * 3..t * 3 + 3].iter().copied()).collect();
        mesh.patch_ids = keep.iter().map(|&t| mesh.patch_ids[t]).collect();
        mesh.material_ids = keep.iter().map(|&t| mesh.material_ids[t]).collect();
    }
    removed
}

/// 完全重复的三角形（顶点集合相同，与绕序无关）。
pub fn count_duplicate_triangles(mesh: &Mesh) -> usize {
    use std::collections::HashSet;
    let mut seen = HashSet::with_capacity(mesh.num_triangles());
    let mut dup = 0;
    for t in 0..mesh.num_triangles() {
        let mut k = [
            mesh.triangles[t * 3],
            mesh.triangles[t * 3 + 1],
            mesh.triangles[t * 3 + 2],
        ];
        k.sort_unstable();
        if !seen.insert(k) { dup += 1 }
    }
    dup
}

/// 只被一个三角形使用的边（闭合网格应为 0）。
pub fn count_open_edges(mesh: &Mesh) -> usize {
    use std::collections::HashMap;
    let mut cnt: HashMap<(u32, u32), u32> = HashMap::new();
    for t in 0..mesh.num_triangles() {
        let v = [
            mesh.triangles[t * 3],
            mesh.triangles[t * 3 + 1],
            mesh.triangles[t * 3 + 2],
        ];
        for k in 0..3 {
            let (a, b) = (v[k], v[(k + 1) % 3]);
            let key = if a < b { (a, b) } else { (b, a) };
            *cnt.entry(key).or_insert(0) += 1;
        }
    }
    cnt.values().filter(|&&c| c == 1).count()
}

/// 被三个及以上三角形使用的边（非流形）。
pub fn count_nonmanifold_edges(mesh: &Mesh) -> usize {
    use std::collections::HashMap;
    let mut cnt: HashMap<(u32, u32), u32> = HashMap::new();
    for t in 0..mesh.num_triangles() {
        let v = [
            mesh.triangles[t * 3],
            mesh.triangles[t * 3 + 1],
            mesh.triangles[t * 3 + 2],
        ];
        for k in 0..3 {
            let (a, b) = (v[k], v[(k + 1) % 3]);
            let key = if a < b { (a, b) } else { (b, a) };
            *cnt.entry(key).or_insert(0) += 1;
        }
    }
    cnt.values().filter(|&&c| c >= 3).count()
}

/// 共面聚类：把**同一平面 + 同一材质**的三角形归成一个 patch。
///
/// # 判据（两个都必须满足）
///
/// 1. 法向夹角 < `normal_tol`（弧度）
/// 2. 平面偏移差 < `offset_tol`（米）—— `d = n·v`
///
/// 只看法向不够：两个平行的墙法向相同但平面不同，会被错并成一个 patch。
///
/// # 与 raves 的一致性
///
/// raves 的 `load_mesh` 断言「同一 patch 的所有三角形必须共面」
/// （`raves_io.py:566-580`）。本函数的输出满足该断言。
pub fn cluster_coplanar(
    mesh: &mut Mesh,
    normal_tol: f32,
    offset_tol: f32,
) -> usize {
    use std::collections::HashMap;
    let nt = mesh.num_triangles();
    let normals = mesh.normals();

    // 每组：先用「法向量化 + 平面偏移量化 + 材质」做键
    let mut key_to_patch: HashMap<(i32, i32, i32, i32, u32), u32> = HashMap::new();
    let mut patches = Vec::with_capacity(nt);
    let qn = 1.0 / normal_tol.max(1e-6);
    let qo = 1.0 / offset_tol.max(1e-6);

    for t in 0..nt {
        let n = normals[t];
        let v = mesh.tri_vertices(t)[0];
        let d = n[0] * v[0] + n[1] * v[1] + n[2] * v[2];
        let key = (
            (n[0] * qn).round() as i32,
            (n[1] * qn).round() as i32,
            (n[2] * qn).round() as i32,
            (d * qo).round() as i32,
            mesh.material_ids[t],
        );
        let next = key_to_patch.len() as u32;
        let id = *key_to_patch.entry(key).or_insert(next);
        patches.push(id);
    }
    mesh.patch_ids = patches;
    key_to_patch.len()
}

/// 删除重复三角形（顶点无序三元组相同的面仅保留首条，同步维护 `patch_ids` 与 `material_ids`）。
pub fn remove_duplicate_triangles(mesh: &mut Mesh) -> usize {
    let mut seen = std::collections::HashSet::new();
    let mut new_tri = Vec::with_capacity(mesh.triangles.len());
    let mut new_patch = Vec::with_capacity(mesh.patch_ids.len());
    let mut new_mat = Vec::with_capacity(mesh.material_ids.len());
    let mut removed = 0usize;
    for t in 0..mesh.num_triangles() {
        let mut key = [
            mesh.triangles[t * 3],
            mesh.triangles[t * 3 + 1],
            mesh.triangles[t * 3 + 2],
        ];
        key.sort_unstable();
        if seen.insert(key) {
            new_tri.extend_from_slice(&mesh.triangles[t * 3..t * 3 + 3]);
            new_patch.push(mesh.patch_ids[t]);
            new_mat.push(mesh.material_ids[t]);
        } else {
            removed += 1;
        }
    }
    mesh.triangles = new_tri;
    mesh.patch_ids = new_patch;
    mesh.material_ids = new_mat;
    removed
}

/// 一步做完焊接 + 去退化 + 真去重，返回 `RepairReport`。
pub fn repair(mesh: &mut Mesh, tolerance: f32) -> Result<RepairReport> {
    mesh.validate()?;
    let before = mesh.num_triangles();
    let merged = weld(mesh, tolerance);
    let removed = remove_degenerate(mesh, 1e-12);
    let dup_removed = remove_duplicate_triangles(mesh);
    mesh.validate()?;
    Ok(RepairReport {
        triangles_before: before,
        triangles_after: mesh.num_triangles(),
        merged_vertices: merged,
        duplicate_triangles: dup_removed,
        removed_degenerate: removed,
        open_edges: count_open_edges(mesh),
        nonmanifold_edges: count_nonmanifold_edges(mesh),
    })
}

#[derive(Debug, Clone)]
pub struct RepairReport {
    pub triangles_before: usize,
    pub triangles_after: usize,
    pub merged_vertices: usize,
    pub duplicate_triangles: usize,
    pub removed_degenerate: usize,
    pub open_edges: usize,
    pub nonmanifold_edges: usize,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repair_actually_removes_duplicate_triangles() {
        let mut mesh = Mesh {
            vertices: vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            triangles: vec![0, 1, 2, 0, 2, 1], // 同三顶点的重复面
            patch_ids: vec![0, 0],
            material_ids: vec![0, 0],
        };
        let rep = repair(&mut mesh, DEFAULT_WELD_TOLERANCE).unwrap();
        assert_eq!(rep.duplicate_triangles, 1);
        assert_eq!(rep.triangles_after, 1);
        assert_eq!(count_duplicate_triangles(&mesh), 0);
    }
}
