//! **ART 核的行列语义与材质归属**（`S0-B` / `REV-F3`，2026-12-14）。
//!
//! # 为什么需要这个测试（而不能靠注释）
//!
//! `kernel.rs:261-301` 的注释自己写着「`diffuse` 的行列方向：**已知未完全对上**……
//! 当前用 `[ij, hi]`，图案差 10 倍但值分布正确；换成 `[hi, ij]` 图案对但值摊平。
//! **两者都不完整。**」而它引用的 `NOTE_art_interface.md §8` **并不存在**。
//! 这份注释让"是否真有 bug"无法判断，于是谁也不知道该不该改。
//!
//! # 三条判据（全部与实现**不同源**）
//!
//! ## B-0 结构不变量（与材质无关，最硬）
//!
//! `path_index(i,j) = i + j·np`（列优先）。于是：
//! * `k % np = i`（**第一下标**，路径的出发面）
//! * `k / np = j`（**第二下标**，路径的到达面）
//!
//! 核元素 `A[m, n]` 的物理含义是「能量沿路径 `n` 到达某个面、在该面反射后沿路径 `m` 离开」，
//! 所以 `m` 的**出发面**必须等于 `n` 的**到达面**：
//!
//! ```text
//! keep_order[m] % np  ==  keep_order[n] / np      ← 必须恒成立
//! ```
//!
//! 这条不需要知道任何材质，只要行列语义对就成立、错就必然大面积违反。
//!
//! ## B-1 反射面系数（物理判据）
//!
//! `diffuse_sub` / `specular_sub` 的**值本身**就是「面 `i` 上的散射/镜面分布」
//! （`raw.cosines[i][j]`、`raw.specular[i][(j,h)]`，首下标 `i` 就是反射面）。
//! 所以波段核 `A[m,n]` 的材质系数**必须取自反射面 `i`**：
//!
//! ```text
//! A[m,n] = [ s_i(1−α_i)·D[m,n] + (1−s_i)(1−α_i)·S[m,n] ] · air[n]
//! i = keep_order[m] % np   （= keep_order[n] / np，由 B-0 保证）
//! ```
//!
//! ## B-2 可区分性（这个测试**必须**用多材质 + 异散射）
//!
//! 若所有面的 (α, s) 相同（例如 `bench/sb2` 的单材质鞋盒），B-1 无论用哪一面的系数
//! 都得到同一个数 ⇒ **永远测不出错**。所以本测试造 6 面鞋盒，每面的 `α` 与 `s` **都不同**，
//! 并且 `s` 的差异要大到足以让 `coeff_d` 与 `coeff_s` 的相对权重翻转。

use rart_core::art::kernel::ArtModel;
use rart_core::prep::Mesh;
use rart_core::sabundle::{Material, Materials};
use std::collections::BTreeMap;

const C: f64 = 343.2;
const BANDS: [f64; 2] = [500.0, 1000.0];

/// 6 面鞋盒，每面一个 patch，**每面的 α 与 s 都不同**。
///
/// 材质名特意按字典序与面序**错开**（`z_*` 排在最后），这样"按下标硬塞"也会被抓到。
fn shoebox() -> (Mesh, Materials) {
    let (l, w, h) = (6.0f32, 4.0f32, 3.0f32);
    let (x0, x1) = (-l / 2.0, l / 2.0);
    let (y0, y1) = (-w / 2.0, w / 2.0);
    let (z0, z1) = (0.0f32, h);

    // (4 个角, 面序 = patch 序)
    let quads: [[[f32; 3]; 4]; 6] = [
        [[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0]], // 0 地板
        [[x0, y1, z1], [x1, y1, z1], [x1, y0, z1], [x0, y0, z1]], // 1 天花
        [[x0, y0, z0], [x0, y0, z1], [x1, y0, z1], [x1, y0, z0]], // 2 墙 y0
        [[x1, y1, z0], [x1, y1, z1], [x0, y1, z1], [x0, y1, z0]], // 3 墙 y1
        [[x0, y1, z0], [x0, y1, z1], [x0, y0, z1], [x0, y0, z0]], // 4 墙 x0
        [[x1, y0, z0], [x1, y0, z1], [x1, y1, z1], [x1, y1, z0]], // 5 墙 x1
    ];

    let mut vertices = Vec::new();
    let mut triangles = Vec::new();
    let mut patch_ids = Vec::new();
    let mut material_ids = Vec::new();
    for (pid, q) in quads.iter().enumerate() {
        let base = (vertices.len() / 3) as u32;
        for p in q.iter() {
            vertices.extend_from_slice(p);
        }
        for tri in [[0u32, 1, 2], [0, 2, 3]] {
            triangles.extend_from_slice(&[base + tri[0], base + tri[1], base + tri[2]]);
            patch_ids.push(pid as u32);
            material_ids.push(pid as u32);
        }
    }

    // ⚠️ 材质名按字典序排出来后，顺序与 patch 序**完全不同**：
    //    BTreeMap 序 = m0 < m1 < ... < m5（名字带前缀数字，字典序 = 数字序）
    //    但这里刻意让名字与面序**反向**绑定 ⇒ "按下标猜"必错。
    let names = ["m0", "m1", "m2", "m3", "m4", "m5"];
    // 面 pid 用材质 names[5-pid] ⇒ 材质下标 5-pid
    for mid in material_ids.iter_mut() {
        let pid = *mid as usize;
        *mid = (5 - pid) as u32;
    }

    // 每面的 α / s 都不同，且 s 的差异让 coeff_d 与 coeff_s 的相对权重翻转
    let alpha = [0.03, 0.45, 0.10, 0.60, 0.20, 0.75];
    let scat = [0.02, 0.85, 0.15, 0.70, 0.35, 0.95];

    let mut materials: BTreeMap<String, Material> = Default::default();
    for k in 0..6usize {
        // 材质 k 绑定到面 (5-k)
        let pid = 5 - k;
        materials.insert(
            names[k].to_string(),
            Material {
                absorption: vec![alpha[pid]; BANDS.len()],
                scattering: vec![scat[pid]; BANDS.len()],
                transmission_loss: vec![],
            },
        );
    }

    let mesh = Mesh { vertices, triangles, patch_ids, material_ids };
    let mats = Materials { band_centers_hz: BANDS.to_vec(), materials };
    (mesh, mats)
}

/// 面 `p` 的 (α, s)（按测试里构造的方式反查，不依赖核的内部字段）。
fn alpha_s_of_face(mats: &Materials, p: usize, band: usize) -> (f64, f64) {
    // 面 p 用材质 names[5-p]，而 materials 是 BTreeMap（按名字升序）
    let names: Vec<&String> = mats.materials.keys().collect();
    let m = &mats.materials[names[5 - p].as_str()];
    (m.absorption[band], m.scattering[band])
}

fn build(mesh: &Mesh, mats: &Materials) -> ArtModel {
    rart_core::art::full_integrate::integrate_full(mesh, mats, 25.0, 1200, 50.0, 20.0, 101.325)
        .expect("ART 积分失败")
}

/// **B-0**：`A[m,n]` 的行出发点必须等于列的到达面。
///
/// `keep_order[m] % np`（m 的出发面）== `keep_order[n] / np`（n 的到达面）。
#[test]
fn kernel_rows_and_columns_share_the_reflecting_patch() {
    let (mesh, mats) = shoebox();
    let m = build(&mesh, &mats);
    let np = m.num_patches;
    let nv = m.num_paths;
    assert!(nv > 0, "没有可见路径");

    let kern = &m.band_kernels[0].kernel;
    let mut bad = 0usize;
    let mut checked = 0usize;
    for row in 0..nv {
        for p in kern.indptr[row] as usize..kern.indptr[row + 1] as usize {
            let col = kern.indices[p] as usize;
            let depart_of_row = m.keep_order[row] % np; // 行的出发面
            let arrive_of_col = m.keep_order[col] / np; // 列的到达面（= 反射面）
            checked += 1;
            if depart_of_row != arrive_of_col {
                bad += 1;
                if bad <= 3 {
                    println!(
                        "不一致：row {row} (keep={}, 出发面 {depart_of_row}) × col {col} (keep={}, 到达面 {arrive_of_col})",
                        m.keep_order[row], m.keep_order[col]
                    );
                }
            }
        }
    }
    println!("B-0：{checked} 个非零元素，{bad} 个违反「行出发面 == 列到达面」");
    assert_eq!(
        bad, 0,
        "{bad}/{checked} 个核元素的行列语义不自洽 ⇒ A[m,n] 不是「沿 n 到达、沿 m 离开」"
    );
}

/// **B-1**：列和必须等于反射面的 `(1−α_i)`（空气项可忽略时）。
///
/// 这条**不假设**实现用的是 `%np` 还是 `/np`：它从 `keep_order[m] % np`（几何上唯一的
/// 反射面，由 B-0 保证与列一致）取 `α`，再与实测列和比。
#[test]
fn column_sums_use_the_reflecting_patch_alpha() {
    let (mesh, mats) = shoebox();
    let m = build(&mesh, &mats);
    let np = m.num_patches;
    let nv = m.num_paths;

    for band in 0..BANDS.len() {
        let kern = &m.band_kernels[band].kernel;
        let mut colsum = vec![0.0f64; nv];
        for row in 0..nv {
            for p in kern.indptr[row] as usize..kern.indptr[row + 1] as usize {
                colsum[kern.indices[p] as usize] += kern.data[p] as f64;
            }
        }

        // 分组：按反射面
        let mut by_face: BTreeMap<usize, Vec<f64>> = Default::default();
        for c in 0..nv {
            let i = m.keep_order[c] / np; // n 的到达面 = 反射面
            by_face.entry(i).or_default().push(colsum[c]);
        }

        println!("\n频段 {:.0} Hz：按反射面分组（列和 vs 1−α）", BANDS[band]);
        let mut worst = 0.0f64;
        for (face, sums) in &by_face {
            let (a, _s) = alpha_s_of_face(&mats, *face, band);
            let want = 1.0 - a;
            let mean = sums.iter().sum::<f64>() / sums.len() as f64;
            let d = (mean - want).abs();
            worst = worst.max(d);
            println!(
                "  面 {face}: {} 列，列和均值 {mean:.4}，1−α = {want:.4}，差 {d:+.4}",
                sums.len()
            );
        }
        assert!(
            worst < 0.02,
            "频段 {:.0} Hz：列和与「1−反射面 α」最大差 {worst:.4} ⇒ 材质系数没有取自反射面",
            BANDS[band]
        );
    }
}

/// **B-2 反向保险**：若把每面材质设成**相同**，B-1 必然测不出问题。
///
/// 这条测试存在的意义是**证明 B-1 的判别力来自"多材质异散射"这个设计**，
/// 而不是来自别的巧合 —— 也是给后来者看的：别用单材质算例验证材质归属。
#[test]
fn single_material_cannot_distinguish_attribution() {
    let (mesh, mut mats) = shoebox();
    for m in mats.materials.values_mut() {
        m.absorption = vec![0.30; BANDS.len()];
        m.scattering = vec![0.50; BANDS.len()];
    }
    let m = build(&mesh, &mats);
    let np = m.num_patches;
    let nv = m.num_paths;
    let kern = &m.band_kernels[0].kernel;
    let mut colsum = vec![0.0f64; nv];
    for row in 0..nv {
        for p in kern.indptr[row] as usize..kern.indptr[row + 1] as usize {
            colsum[kern.indices[p] as usize] += kern.data[p] as f64;
        }
    }
    // 单材质下，无论用 %np 还是 /np，列和都该是 0.70（=1−0.30）
    let ok = colsum.iter().filter(|&&s| (s - 0.70).abs() < 0.02).count();
    println!(
        "单材质：{}/{} 列的列和 ≈ 0.70（这说明**单材质算例无法区分行列归属**）",
        ok, nv
    );
    let _ = np;
    assert!(ok * 10 >= nv * 9, "单材质下列和应全部 ≈ 1−α = 0.70");
}

/// **B-2**：`path_indexing` 必须与核共用**同一套压缩序**。
///
/// # 为什么这条必须独立存在
///
/// `.sabundle` 里有两套下标：
/// * **核槽位**（`path_lengths` / `band_kernels` / `Mode::left` / `Mode::right` 的下标）
///   —— 来自 `keep_idx`（扁平 `k` 升序）；
/// * **`PathTable`**（patch 对 → 槽位）—— 来自 `path_indexing`。
///
/// 两者一旦不同源，运行时就会把某对 patch 的模态权重打到另一对上。
/// `[实测]` 旧实现下 CR2 上 **15586/15587 个位置不同**，而没有任何测试发现它。
///
/// # 判据
///
/// 对每个可见的扁平 `k`：`path_indexing[k] − 1` 必须等于 `k` 在 `keep_order` 里的位置。
/// 这正是「`PathTable` 说槽位 s」↔「`left[s]` / `path_lengths[s]`」可互相索引的充要条件。
#[test]
fn path_indexing_shares_the_kernel_slot_ordering() {
    let (mesh, mats) = shoebox();
    let m = build(&mesh, &mats);
    let n2 = m.path_indexing.len();
    let np = m.num_patches;
    assert_eq!(n2, np * np, "path_indexing 长度应为 np²");

    // 可见集：path_indexing > 0 的位置
    let mut visible: Vec<usize> = (0..n2).filter(|&k| m.path_indexing[k] > 0).collect();
    visible.sort_unstable();
    assert_eq!(visible.len(), m.num_paths, "可见路径数应等于 num_paths");

    let mut bad = 0usize;
    for (pos, &k) in m.keep_order.iter().enumerate() {
        let want = (pos + 1) as i32;
        if m.path_indexing[k] != want {
            bad += 1;
            if bad <= 3 {
                println!(
                    "错位：k={k}（keep_order 第 {pos} 位，应为 {}）实际 path_indexing = {}",
                    want, m.path_indexing[k]
                );
            }
        }
    }
    println!(
        "B-2：{} 条可见路径，{bad} 条 path_indexing 与核槽位不一致",
        m.num_paths
    );
    assert_eq!(
        bad, 0,
        "{bad} 条 path_indexing 与 keep_order 不同源 ⇒ PathTable 与 left/right 全局错位"
    );

    // 同时钉住"1 起、0 = 无效"：可见的都 ≥1 且不重复
    let mut slot = vec![];
    for &k in &visible { slot.push(m.path_indexing[k]) }
    slot.sort_unstable();
    slot.dedup();
    assert_eq!(slot.len(), visible.len(), "path_indexing 的槽位应互不相同");
}
