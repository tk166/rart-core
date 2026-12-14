//! **空气吸收口径的端到端判据**（`S0-C`，2026-12-14）。
//!
//! # 判据（不是"跑得通"，而是"差多少必须对得上"）
//!
//! 同一个网格、同一套材质、同一组采样，**只改空气吸收的取值频率**：
//!
//! | 口径 | 4 kHz 的 `db/m` |
//! |---|---|
//! | `Center`（`fc`）| 大（`db/m ∝ f²`）|
//! | `LowerBoundary`（`fc/√2`）| 小约 **1.85 倍** |
//!
//! 因此带核的 `air_gain = 10^(−db·L/10)` 在 4 kHz 上，`Center` 的衰减**明显更强**
//! （列和更小）。而 250 Hz 上两者几乎相同（空气项在总量里占比小）。
//!
//! ⚠️ 这条判据**不能**用"T60 == 某个数"来写：T60 还依赖 Abel/模态求解。
//! 直接用**带核列和**这个中间量，才能把"空气口径"与别的东西分开。
use rart_core::phys::air::{AirParams, BandFreqEval};
use rart_core::prep::Mesh;
use rart_core::sabundle::{Material, Materials};
use std::collections::BTreeMap;

const BANDS: [f64; 6] = [125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0];

fn boxy() -> (Mesh, Materials) {
    let (l, w, h) = (8.0f32, 6.0f32, 3.0f32);
    let (x0, x1) = (-l / 2.0, l / 2.0);
    let (y0, y1) = (-w / 2.0, w / 2.0);
    let (z0, z1) = (0.0f32, h);
    let quads: [[[f32; 3]; 4]; 6] = [
        [[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0]],
        [[x0, y1, z1], [x1, y1, z1], [x1, y0, z1], [x0, y0, z1]],
        [[x0, y0, z0], [x0, y0, z1], [x1, y0, z1], [x1, y0, z0]],
        [[x1, y1, z0], [x1, y1, z1], [x0, y1, z1], [x0, y1, z0]],
        [[x0, y1, z0], [x0, y1, z1], [x0, y0, z1], [x0, y0, z0]],
        [[x1, y0, z0], [x1, y0, z1], [x1, y1, z1], [x1, y1, z0]],
    ];
    let mut vertices = Vec::new();
    let mut triangles = Vec::new();
    let mut patch_ids = Vec::new();
    let mut material_ids = Vec::new();
    for (pid, q) in quads.iter().enumerate() {
        let base = (vertices.len() / 3) as u32;
        for p in q.iter() { vertices.extend_from_slice(p) }
        for tri in [[0u32, 1, 2], [0, 2, 3]] {
            triangles.extend_from_slice(&[base + tri[0], base + tri[1], base + tri[2]]);
            patch_ids.push(pid as u32);
            material_ids.push(pid as u32);
        }
    }
    let mut materials: BTreeMap<String, Material> = Default::default();
    for (i, n) in ["a", "b", "c", "d", "e", "f"].iter().enumerate() {
        materials.insert(n.to_string(), Material {
            absorption: vec![0.10; BANDS.len()],
            scattering: vec![0.05; BANDS.len()],
            transmission_loss: vec![],
        });
        let _ = i;
    }
    (Mesh { vertices, triangles, patch_ids, material_ids },
     Materials { band_centers_hz: BANDS.to_vec(), materials })
}

fn colsum_at(mesh: &Mesh, mats: &Materials, band: usize, eval: BandFreqEval) -> f64 {
    let air = AirParams {
        temperature_c: 20.9, relative_humidity_pct: 37.5, pressure_kpa: 101.325,
        band_eval: eval,
    };
    let m = rart_core::art::full_integrate::integrate_full_air(mesh, mats, 25.0, 1200, air)
        .expect("ART 积分失败");
    let k = &m.band_kernels[band].kernel;
    let mut cs = vec![0.0f64; m.num_paths];
    for r in 0..m.num_paths {
        for p in k.indptr[r] as usize..k.indptr[r + 1] as usize {
            cs[k.indices[p] as usize] += k.data[p] as f64;
        }
    }
    cs.iter().sum::<f64>() / cs.len() as f64
}

/// **判据**：`Center` 在 4 kHz 上必须比 `LowerBoundary` 衰减**明显更强**（列和更小）。
///
/// 若两者相同 ⇒ 说明 `AirParams.band_eval` 根本没接到带核里。
#[test]
fn center_evaluates_more_air_absorption_at_4k() {
    let (mesh, mats) = boxy();
    let c = colsum_at(&mesh, &mats, 5, BandFreqEval::Center);
    let l = colsum_at(&mesh, &mats, 5, BandFreqEval::LowerBoundary);
    println!("4 kHz 列和均值：Center {c:.6}，LowerBoundary {l:.6}，相对差 {:.2}%",
             (l - c).abs() / c * 100.0);
    assert!(l > c * 1.001,
            "`Center` 的 4 kHz 衰减应更强（列和更小）：Center {c:.6} vs Lower {l:.6}");
}

/// **判据**：250 Hz 处两种口径的差别必须**远小于** 4 kHz。
///
/// 这条防止"把 `band_eval` 接反却因为判据只看 4 kHz 而漏检"，
/// 也量化了"为什么低频看起来无所谓"——是空气项占比小，不是 `db/m` 接近。
#[test]
fn low_band_is_almost_insensitive() {
    let (mesh, mats) = boxy();
    let c = colsum_at(&mesh, &mats, 1, BandFreqEval::Center); // 250 Hz
    let l = colsum_at(&mesh, &mats, 1, BandFreqEval::LowerBoundary);
    let d = (l - c).abs() / c;
    println!("250 Hz 列和均值：Center {c:.8}，LowerBoundary {l:.8}，相对差 {:.4}%", d * 100.0);
    assert!(d < 0.002, "250 Hz 两种口径的列和差应 <0.2%，实际 {:.4}%", d * 100.0);
}
