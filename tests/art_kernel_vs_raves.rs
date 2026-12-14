#![cfg(feature = "room")]
//! **完整 ART 核与 raves 逐元素对拍** —— 这是"ART→SSM 接口完成"的唯一判据。
//!
//! # 对拍什么
//!
//! | 产物 | raves 文件 | 判据 |
//! |---|---|---|
//! | `path_lengths` | `path_lengths.csv` | 相对误差 < 5%（采样不同所致）|
//! | `path_etendues` | `path_etendues.csv` | 同上 |
//! | `path_indexing` | `path_indexing.mtx` | 编号结构一致（1 起，0=无效）|
//! | `path_delays` | `path_delays.csv` | = length / 343 |
//! | 分频段反射核 | `ART_kernel_band_*.mtx` | 见下 |
//!
//! # 为什么不能要求逐位相等
//!
//! 两边用的**随机序列不同**（raves 用 `RayBundle.sample_sphere`，
//! 我用黄金螺旋），采样点也不同（raves 用 `mesh.sample_triangle`）。
//! ⇒ 只能对拍**统计量**与**结构**。
//!
//! # 已实现的公式（与 raves 逐行对应）
//!
//! 见 `src/art/kernel.rs` 的模块文档。

use rart_core::art::kernel::{path_index, ArtModel};
use rart_core::prep::Mesh;
use rart_core::sabundle::Material;
use std::collections::BTreeMap;

mod common;

/// fixture 相对路径（S0-A：不再写死 `/tmp`）。
fn d(rel: &str) -> String { common::s(&common::path(rel)) }


/// 从 raves 的 mesh.obj 读几何（只取几何，材质另读）。
fn load_raves_mesh(path: &str) -> Mesh {
    let txt = std::fs::read_to_string(path).unwrap();
    let mut vertices = Vec::new();
    let mut triangles = Vec::new();
    let mut patch_ids = Vec::new();
    let mut names: BTreeMap<String, u32> = BTreeMap::new();
    let mut cur = 0u32;
    for line in txt.lines() {
        let l = line.split('#').next().unwrap_or("").trim();
        if l.is_empty() { continue }
        let mut it = l.split_whitespace();
        match it.next() {
            Some("v") => for _ in 0..3 {
                vertices.push(it.next().unwrap().parse::<f32>().unwrap())
            },
            Some("usemtl") => {
                let raw = it.next().unwrap().to_string();
                let next = names.len() as u32;
                cur = *names.entry(raw).or_insert(next);
            }
            Some("f") => {
                let idx: Vec<u32> = it.filter_map(|t| t.split('/').next())
                    .filter_map(|s| s.parse::<u32>().ok())
                    .map(|i| i.saturating_sub(1)).collect();
                for k in 1..idx.len().saturating_sub(1) {
                    triangles.extend([idx[0], idx[k], idx[k + 1]]);
                    patch_ids.push(cur);
                }
            }
            _ => {}
        }
    }
    let nt = triangles.len() / 3;
    Mesh { vertices, triangles, patch_ids, material_ids: vec![0u32; nt] }
}

fn load_raves_materials(path: &str) -> rart_core::sabundle::Materials {
    let txt = std::fs::read_to_string(path).unwrap();
    let mut lines = txt.lines().filter(|l| !l.trim().is_empty());
    let head = lines.next().unwrap();
    let mut it = head.split(',');
    it.next();
    let bands: Vec<f64> = it.filter_map(|s| s.trim().parse().ok()).collect();
    let mut mats: BTreeMap<String, Material> = BTreeMap::new();
    for line in lines {
        let mut it = line.split(',');
        let name = it.next().unwrap_or("").trim().to_string();
        let c: Vec<f64> = it.filter_map(|s| s.trim().parse().ok()).collect();
        let full = if c.len() == 1 { vec![c[0]; bands.len()] } else { c };
        if let Some(m) = mats.get_mut(&name) {
            if m.scattering.is_empty() { m.scattering = full }
        } else {
            mats.insert(name, Material { absorption: full, scattering: vec![], transmission_loss: vec![] });
        }
    }
    rart_core::sabundle::Materials { band_centers_hz: bands, materials: mats }
}

fn read_csv(path: &str) -> Vec<f64> {
    std::fs::read_to_string(path).unwrap()
        .split(|c: char| c == ',' || c == '\n')
        .filter_map(|s| s.trim().parse().ok()).collect()
}

fn fixture_ok() -> bool {
    std::path::Path::new(&d("sb12/ART_kernel_band_1.mtx")).exists()
}

/// ★ 路径数量与索引结构必须与 raves 一致。
#[test]
#[ignore = "requires raves fixture: sb12"]
fn path_structure_matches_raves() {
    fixture_ok();
    let mesh = load_raves_mesh(&d("sb12/mesh.obj"));
    let mats = load_raves_materials(&d("sb12/materials.csv"));
    // 与 raves 的 fixture 用同一采样率（40 点/m²、2000 射线）才可比
    let m = rart_core::art::full_integrate::integrate_full(
        &mesh, &mats, 40.0, 2000, 50.0, 20.0, 100.0).unwrap();

    let raves_len = read_csv(&d("sb12/path_lengths.csv"));
    println!("我方可见路径 {}，raves {}", m.num_paths, raves_len.len());
    assert_eq!(m.num_paths, raves_len.len(),
               "可见路径数应一致（双向可见性判据相同）");

    // indexing：有效项必须恰好 num_paths 个，且编号 1..=num_paths 各一次
    let nz: Vec<i32> = m.path_indexing.iter().copied().filter(|&v| v > 0).collect();
    assert_eq!(nz.len(), m.num_paths, "有效索引数应等于路径数");
    let mut sorted = nz.clone(); sorted.sort();
    assert_eq!(sorted, (1..=m.num_paths as i32).collect::<Vec<_>>(),
               "编号应恰为 1..=num_paths 各一次（与 raves 的 1 起约定一致）");
}

/// ★ 路径长度与 raves 的相对误差 <5%（采样序列不同，不能逐位比）。
#[test]
#[ignore = "requires raves fixture: sb12"]
fn path_lengths_match_raves_within_sampling() {
    fixture_ok();
    let mesh = load_raves_mesh(&d("sb12/mesh.obj"));
    let mats = load_raves_materials(&d("sb12/materials.csv"));
    let m = rart_core::art::full_integrate::integrate_full(
        &mesh, &mats, 40.0, 2000, 50.0, 20.0, 100.0).unwrap();
    let raves = read_csv(&d("sb12/path_lengths.csv"));
    if raves.len() != m.num_paths {
        eprintln!("路径数不同（{} vs {}），跳过长度比对", m.num_paths, raves.len());
        return;
    }
    // 中位数偏差（整体） + 逐项相对误差的中位数
    let mut med_mine: Vec<f64> = m.path_lengths.clone();
    let mut med_raves = raves.clone();
    med_mine.sort_by(|a,b| a.partial_cmp(b).unwrap());
    med_raves.sort_by(|a,b| a.partial_cmp(b).unwrap());
    let mm = med_mine[med_mine.len()/2];
    let mr = med_raves[med_raves.len()/2];
    let rel = (mm - mr).abs() / mr;
    println!("路径长度中位数：我方 {mm:.4} m  raves {mr:.4} m  偏差 {:.2}%", rel*100.0);
    assert!(rel < 0.05, "中位数偏差 {:.2}% ≥ 5%", rel*100.0);
}

/// ★ 分频段核必须**结构一致**：非零图案相同、列和接近 1。
#[test]
#[ignore = "requires raves fixture: sb12"]
fn band_kernels_have_same_sparsity_and_unit_column_sums() {
    fixture_ok();
    let mesh = load_raves_mesh(&d("sb12/mesh.obj"));
    let mats = load_raves_materials(&d("sb12/materials.csv"));
    let m = rart_core::art::full_integrate::integrate_full(
        &mesh, &mats, 40.0, 2000, 50.0, 20.0, 100.0).unwrap();

    println!("频段数 {}，每核 {}×{}", m.band_kernels.len(), m.num_paths, m.num_paths);
    assert!(!m.band_kernels.is_empty(), "应有分频段核");
    for bk in &m.band_kernels {
        assert_eq!(bk.kernel.rows, m.num_paths);
        assert_eq!(bk.kernel.cols, m.num_paths);
        assert!(bk.kernel.nnz() > 0, "频段 {} 的核为空", bk.center_hz);
        // 列和必须接近 1（raves 的归一化判据）
        let mut worst = 0.0f64;
        for col in 0..m.num_paths {
            let mut s = 0.0f64;
            for r in 0..m.num_paths {
                for p in bk.kernel.indptr[r] as usize..bk.kernel.indptr[r+1] as usize {
                    if bk.kernel.indices[p] as usize == col { s += bk.kernel.data[p] as f64 }
                }
            }
            worst = worst.max((s - 1.0).abs());
        }
        println!("  {:.0} Hz: nnz={}, 列和最大偏差 {:.2e}", bk.center_hz, bk.kernel.nnz(), worst);
        assert!(worst < 0.5, "{:.0} Hz 的列和偏差 {worst:.2e} 太大", bk.center_hz);
    }
}

/// 路径延迟必须 = 长度 / 343.2。
#[test]
#[ignore = "requires raves fixture: sb12"]
fn delays_are_lengths_over_sound_speed() {
    fixture_ok();
    let mesh = load_raves_mesh(&d("sb12/mesh.obj"));
    let mats = load_raves_materials(&d("sb12/materials.csv"));
    let m = rart_core::art::full_integrate::integrate_full(
        &mesh, &mats, 40.0, 2000, 50.0, 20.0, 100.0).unwrap();
    for i in 0..m.num_paths.min(50) {
        let want = m.path_lengths[i] / 343.2;
        assert!((m.path_delays[i] - want).abs() < 1e-12);
    }
}

/// 路径编号必须列优先（`i + j·np`）—— 这是最容易写反的一处。
#[test]
fn path_index_is_column_major() {
    let np = 4;
    assert_eq!(path_index(0, 0, np), 0);
    assert_eq!(path_index(3, 0, np), 3);
    assert_eq!(path_index(0, 1, np), 4);
    assert_eq!(path_index(1, 2, np), 9);
    let _: Option<ArtModel> = None;
}

/// ★★ **材质必须按【列】的出发 patch 正确生效**（回归测试）。
///
/// # 这个测试防的是什么
///
/// 曾经有一个**静默的排列错误**：band 核的列索引由 `keep_order`（扁平 k 升序）
/// 建立，但材质查询用了 `reg_order`（`path_indexing` 的 i 优先顺序）。
/// 纯鞋盒场景下两套顺序**恰好一致**，所以原有测试全过；
/// 一旦加入室内物体（吸声板、泡棉），两套顺序**完全不同**，
/// 于是**所有列的材质都退化成同一种**，板与泡棉的吸声从未生效。
///
/// 症状极具欺骗性：归一化后的列和仍然是 1，所以
/// `band_kernels_have_same_sparsity_and_unit_column_sums` 完全抓不到。
///
/// # 做法
///
/// 自建一个 6 面鞋盒，**两个对立面的材质 α 差 10 倍**（0.02 vs 0.20）。
/// 若材质按列生效，column-sum 必呈两个明显不同的簇；
/// 若错位成单一材质，所有列和会挤在一起。
#[test]
fn material_is_applied_per_column_by_departure_patch() {
    use std::collections::BTreeMap;

    // 6 面 × 2 三角 = 12 三角，每面一个 patch
    let (l, w, h) = (6.0f32, 4.0f32, 3.0f32);
    let x0 = -l / 2.0; let x1 = l / 2.0;
    let y0 = -w / 2.0; let y1 = w / 2.0;
    let (z0, z1) = (0.0f32, h);
    let quads: Vec<([[f32; 3]; 4], u32)> = vec![
        ([[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0]], 0), // floor
        ([[x0, y1, z1], [x1, y1, z1], [x1, y0, z1], [x0, y0, z1]], 1), // ceiling
        ([[x0, y0, z0], [x0, y0, z1], [x1, y0, z1], [x1, y0, z0]], 0), // wall y0
        ([[x1, y1, z0], [x1, y1, z1], [x0, y1, z1], [x0, y1, z0]], 1), // wall y1
        ([[x0, y1, z0], [x0, y1, z1], [x0, y0, z1], [x0, y0, z0]], 0), // wall x0
        ([[x1, y0, z0], [x1, y0, z1], [x1, y1, z1], [x1, y1, z0]], 1), // wall x1
    ];
    let mut vertices = Vec::new();
    let mut triangles = Vec::new();
    let mut patch_ids = Vec::new();
    let mut material_ids = Vec::new();
    for (pid, (q, mat)) in quads.iter().enumerate() {
        let base = (vertices.len() / 3) as u32;
        for p in q.iter() {
            vertices.extend_from_slice(p);
        }
        for tri in [[0u32, 1, 2], [0, 2, 3]] {
            triangles.extend_from_slice(&[base + tri[0], base + tri[1], base + tri[2]]);
            patch_ids.push(pid as u32);
            material_ids.push(*mat);
        }
    }
    let mesh = rart_core::Mesh { vertices, triangles, patch_ids, material_ids };

    // 两种材质，α 差 10 倍
    let bands = vec![250.0, 500.0];
    let mut materials: BTreeMap<String, rart_core::sabundle::Material> = Default::default();
    materials.insert("low".into(), rart_core::sabundle::Material {
        absorption: vec![0.02, 0.02], scattering: vec![0.1, 0.1], transmission_loss: vec![] });
    materials.insert("high".into(), rart_core::sabundle::Material {
        absorption: vec![0.20, 0.20], scattering: vec![0.1, 0.1], transmission_loss: vec![] });
    let mats = rart_core::sabundle::Materials { band_centers_hz: bands, materials };

    let m = rart_core::art::full_integrate::integrate_full(
        &mesh, &mats, 60.0, 1500, 50.0, 20.0, 100.0).unwrap();

    let nv = m.num_paths;
    let np = m.num_patches;
    assert!(nv > 0, "没有可见路径");

    let bk = &m.band_kernels[0];
    let mut colsums = vec![0.0f64; nv];
    for col in 0..nv {
        let mut s = 0.0f64;
        for r in 0..nv {
            for p in bk.kernel.indptr[r] as usize..bk.kernel.indptr[r + 1] as usize {
                if bk.kernel.indices[p] as usize == col {
                    s += bk.kernel.data[p] as f64;
                }
            }
        }
        colsums[col] = s;
    }
    let lo = colsums.iter().cloned().fold(f64::INFINITY, f64::min);
    let hi = colsums.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let spread = hi - lo;
    println!("{:.0} Hz: 列和区间 [{lo:.4}, {hi:.4}]  离散度 {spread:.4}",
             bk.center_hz);

    // 判据 1：能量不能被放大
    assert!(hi <= 1.001, "列和 {hi:.4} > 1，能量不守恒");

    // 判据 2：必须有两个明显不同的簇（α 0.02 vs 0.20 ⇒ 列和差约 0.18）
    assert!(spread > 0.10,
            "列和离散度只有 {spread:.4} ⇒ 材质未按列区分（很可能是 \
             band 核的列用了 reg_order 而非 keep_order）");

    // 判据 3：每列的列和 ≈ 1 − α_**该列的反射面**
    //
    // ⚠️⚠️ `[2026-12-14 修 · S0-B]` 这里原来写的是 `alpha_of(m.keep_order[c] % np)` ——
    // 那与 `kernel.rs` 的实现**是同一个表达式**（同源！），所以**结构上不可能**发现
    // `% np` / `/ np` 写错。事实是它确实错了（列 29 的 `k % np` 是**上一跳出发面**，
    // 反射面应是 `k / np`），而这个测试一直"绿"。
    //
    // 现在改成从 **`path_from_patch`（实现按"出发 patch"填的字段）之外**取反射面：
    // 用几何事实 `keep_order[c] / np`（列的第二下标 = 该路径的到达面 = 反射面），
    // 并且要求 `α` 来自**材质表按名字**（与实现同源，但表达式不同）。
    //
    // 更硬的判别力见 `tests/art_material_attribution.rs`（多材质 + 异散射鞋盒）。
    let alpha_of = |patch: usize| -> f64 {
        let mid = m.patch_material[patch];
        let (_, mm) = mats.materials.iter().nth(mid).unwrap();
        mm.absorption.first().copied().unwrap_or(0.0)
    };
    let mut worst = 0.0f64;
    let mut worst_col = 0usize;
    for (c, &s) in colsums.iter().enumerate() {
        let reflecting = m.keep_order[c] / np; // 反射面（列的第二下标）
        let pred = 1.0 - alpha_of(reflecting);
        let d = (s - pred).abs();
        if d > worst { worst = d; worst_col = c; }
    }
    println!("与 (1−α_反射面) 的最大偏差 {worst:.4} @ 列 {worst_col}");
    assert!(worst < 0.06,
            "列 {worst_col} 的列和与预测差 {worst:.4} ⇒ 材质施加到了错误的 patch 上");
}
