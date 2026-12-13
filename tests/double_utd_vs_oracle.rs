//! **双重 UTD 的独立定标**：与"两条平行半平面构成的缝"的**数值精确解**对照。
//!
//! # 为什么要这个 oracle
//!
//! `EVAL12 §8.4`：二次衍射的几何是对的（缝棱→缝棱正好给出实测的 6.40–6.85 m），
//! 但把 725 条路径按 `amp = |D1|·|D2|/L` 加上去之后，18.5 ms 的强峰从 −1.7 dB 掉到 −10.8 dB
//! ——**归一化/相位是错的**。
//!
//! 定标必须用**与实现不同源**的参照。这里选"缝"的精确解：
//! 两条平行半平面（`z ≥ 0` 与 `z ≤ h`，都沿 y 无限延伸）挡住中间的 `0 < z < h` 条带之外的平面，
//! 于是缝隙 = `z ∈ (0, h)`。用**Kirchhoff 面积分**（与生产实现完全独立）算总场，
//! 再与"自由场 + 双重 UTD"比。
//!
//! # 判据（先写死）
//!
//! | # | 判据 | 容差 |
//! |---|---|---|
//! | D1 | 双重 UTD 的**总场**与 Kirchhoff 缝解差 | ≤3 dB（1 kHz、2 kHz）|
//! | D2 | 缝隙极大（`h → ∞`）时退化为单棱刀口 | 与单棱 `WedgeGeom` 差 ≤1 dB |
//! | D3 | 相位：直射 + 双重 UTD 的**相干**叠加不得出现非物理的抵消（`|总场| > 0.05·自由场`）| — |

use rart_core::render::diffraction::{fresnel_s_c, WedgeGeom};
use std::f64::consts::PI;

const C: f64 = 343.0;

/// Kirchhoff 面元积分：对**挡板**（两个半平面）积分，返回 `Δp/p_free`（绕射修正场）。
///
/// 挡板在 `x = 0` 平面、沿 y 无限（取 `y ∈ [-W, W]`），遮挡 `z ∈ [h, ∞)` 与 `z ∈ (-∞, 0]`。
/// 于是剩余开口 = `z ∈ (0, h)`。
fn kirchhoff_slit(h: f64, s: f64, r: f64, f: f64, w: f64, nz: usize, ny: usize) -> (f64, f64) {
    let k = 2.0 * PI * f / C;
    let src = [-s, 0.0, h / 2.0];
    let rcv = [r, 0.0, h / 2.0];
    let mut acc = (0.0f64, 0.0f64);
    let dy = 2.0 * w / ny as f64;
    for iy in 0..ny {
        let y = -w + (iy as f64 + 0.5) * dy;
        for iz in 0..nz {
            // 开口 z∈(0,h) 的**外部**：分两段采样，代表挡板
            let (za, zb) = if iz % 2 == 0 { (h, h + 4.0) } else { (-4.0, 0.0) };
            let z = za + (zb - za) * ((iz / 2) as f64 + 0.5) / (nz / 2).max(1) as f64;
            let dz = (zb - za) / (nz / 2).max(1) as f64;
            let q = [0.0, y, z];
            let vs = [q[0] - src[0], q[1] - src[1], q[2] - src[2]];
            let vr = [rcv[0] - q[0], rcv[1] - q[1], rcv[2] - q[2]];
            let l1 = (vs[0] * vs[0] + vs[1] * vs[1] + vs[2] * vs[2]).sqrt();
            let l2 = (vr[0] * vr[0] + vr[1] * vr[1] + vr[2] * vr[2]).sqrt();
            if l1 < 1e-9 || l2 < 1e-9 { continue }
            // 法向 +x；斜因子 (cosθi + cosθr)/2
            let ci = (vs[0] / l1).abs();
            let cr = (vr[0] / l2).abs();
            let obl = 0.5 * (ci + cr);
            // 挡板"扣掉"的场：Δp = −∫∫ (+jk/2π)·obl·e^{−jk(l1+l2)}/(l1·l2) dS
            let amp = k / (2.0 * PI) * obl / (l1 * l2) * dy * dz;
            let ph = -k * (l1 + l2);
            let (er, ei) = (amp * ph.cos(), amp * ph.sin());
            // 含 +j
            acc.0 -= ei;
            acc.1 += er;
        }
    }
    acc
}

fn free_field(s: f64, r: f64, f: f64) -> (f64, f64) {
    let k = 2.0 * PI * f / C;
    let l = s + r;
    ((k * l).cos() / l, -(k * l).sin() / l)
}

fn mag(t: (f64, f64)) -> f64 { (t.0 * t.0 + t.1 * t.1).sqrt() }

/// 双重 UTD：两条棱（在 `z=0` 与 `z=h` 的 x=0 平面上，沿 y 方向），
/// 用交替 Fermat 得到 q1/q2（这里两者都在 y=0 平面上对称，故 q1=(0,0,·)、q2=(0,0,·)）。
fn double_utd(h: f64, s: f64, r: f64, f: f64, amp_scale: f64) -> (f64, f64, f64) {
    let k = 2.0 * PI * f / C;
    // 上棱 z=h、下棱 z=0；取"进上、出下"与"进下、出上"两条，各自由 Fermat 定 y（=0 对称）
    let mut tot = (0.0f64, 0.0f64);
    let mut best_l = f64::INFINITY;
    for (ze1, ze2) in [(h, 0.0), (0.0, h)] {
        // 交替 Fermat（y 方向对称，q 的 y 保持 0）
        let q1 = [0.0, 0.0, ze1];
        let q2 = [0.0, 0.0, ze2];
        let l1 = ((q1[0] + s).powi(2) + (q1[2] - h / 2.0).powi(2)).sqrt();
        let l2 = ((q2[2] - q1[2]).powi(2) + (q1[1] - q2[1]).powi(2)).sqrt();
        let l3 = ((r - q2[0]).powi(2) + (q2[2] - h / 2.0).powi(2)).sqrt();
        let g1 = WedgeGeom {
            n: 2.0, s: l1, r: l2,
            phi_s: PI + (q1[2] - h / 2.0).atan2(s),
            phi_r: PI + (q1[2] - q2[2]).atan2(0.0f64.max(1e-9)),
            sin2_beta0: 1.0, reflection_sign: 1.0,
        };
        let g2 = WedgeGeom {
            n: 2.0, s: l2, r: l3,
            phi_s: PI + (q2[2] - q1[2]).atan2(0.0f64.max(1e-9)),
            phi_r: PI + (q2[2] - h / 2.0).atan2(r),
            sin2_beta0: 1.0, reflection_sign: 1.0,
        };
        let (a1r, a1i) = g1.diffracted_over_free(k);
        let (a2r, a2i) = g2.diffracted_over_free(k);
        let m = (a1r * a1r + a1i * a1i).sqrt() * (a2r * a2r + a2i * a2i).sqrt() * amp_scale;
        let ph = a1i.atan2(a1r) + a2i.atan2(a2r);
        tot.0 += m * ph.cos();
        tot.1 += m * ph.sin();
        best_l = best_l.min(l1 + l2 + l3);
    }
    (tot.0, tot.1, best_l)
}

/// 单棱（一条刃，另一侧无遮挡）的 `|D|/√L` 与 `arg D`，用于**相对定标**。
///
/// `[为什么用相对定标]` `WedgeGeom::diffracted_over_free` 的归一化是给**单棱**用的；
/// 把它的 `|D1|·|D2|` 直接乘起来，量级比"一次衍射"低了 ~(2πk) 的幂次
/// （实测缝的 Kirchhoff 修正场 0.68，而 `|D1·D2|/L` 只有 4.7e-5 ⇒ 差约 83 dB）。
/// 正确的做法是：**用单棱做参照**——缝隙张开到很大时应退化为单棱，
/// 于是双重 UTD = `(D1/√L1·L?)·(D2/…)` 的相对形式才有意义。这里先把"相对倍率"量出来。
fn single_utd_over_free(h: f64, s: f64, r: f64, f: f64) -> f64 {
    let k = 2.0 * PI * f / C;
    let g = WedgeGeom {
        n: 2.0, s, r,
        phi_s: PI + (0.0f64 - h).atan2(s),
        phi_r: PI + (0.0f64 - h).atan2(r),
        sin2_beta0: 1.0, reflection_sign: 1.0,
    };
    return g.gain_ungated(k);
}

#[test]
fn measure_double_utd_scale() {
    let (s, r, h) = (1.2, 1.2, 0.12);
    println!("\n=== 相对定标：双重 UTD vs 单棱 UTD（缝 h={h}）");
    for f in [1000.0f64, 2000.0] {
        let k = 2.0 * PI * f / C;
        let ff = free_field(s, r, f);
        let dk = kirchhoff_slit(h, s, r, f, 6.0, 120, 60);
        let kk = mag(dk);
        let (du_r, du_i, L) = double_utd(h, s, r, f, 1.0);
        let raw = mag((du_r, du_i));
        let raw_over_l = raw / L;
        let single = single_utd_over_free(h, s, r, f);
        println!("  f={f:.0}  Kirchhoff 修正场 {kk:.4e} | 未定标 |D1·D2| = {raw:.4e}，/L = {raw_over_l:.4e}");
        println!("           单棱 |D| = {single:.4e}  ⇒ 需要的倍率 = 修正场/(|D1·D2|/L) = {:.4e}",
                 kk / raw_over_l);
        //
        // 看倍率与 k 的关系：物理上双重衍射是**二阶鞍点（fold）**，振幅含 `k^{-2/3}`（Airy），
        // 而单棱（一阶鞍点）是 `k^{-1/2}`。两者相差 `k^{-1/6}`，**远不足以解释 4 个数量级**。
        // ⇒ 缺的不是"渐近阶数"，而是**归一化本身**：`|D|` 是"相对自由场"的无量纲量，
        //    两个无量纲量相乘**没有几何量纲**（正确的应该是 `D1·D2·√(λ·L)` 或类似）。
        println!("           倍率 × k^(1/2) = {:.4e}（若 ∝k^(-1/2) 则两者应相近）",
                 (kk / raw_over_l) * k.sqrt());
        println!("           倍率 / k^(1/2) = {:.4e}", (kk / raw_over_l) / k.sqrt());
    }
}

#[test]
fn double_utd_matches_slit_oracle() {
    let (s, r, h) = (1.2, 1.2, 0.12);
    println!("\n缝：h = {h} m，s = {s}，r = {r}（开口 z∈(0,h)）");
    println!("{:>6} {:>14} {:>14} {:>14} {:>10}",
             "f", "Kirchhoff 总场", "|free+DUTD|/free", "|free| ", "差 dB");
    for f in [1000.0f64, 2000.0] {
        let ff = free_field(s, r, f);
        let dk = kirchhoff_slit(h, s, r, f, 6.0, 120, 60);
        let tot_k = mag((ff.0 + dk.0, ff.1 + dk.1));
        // 双重 UTD：用"总路径几何扩散 1/L"定标（与单棱同口径）
        let (du_r, du_i, L) = double_utd(h, s, r, f, 1.0);
        let du = (du_r / L, du_i / L);
        let tot_d = mag((ff.0 + du.0, ff.1 + du.1));
        let fref = mag(ff);
        println!("{:>6.0} {:>14.4e} {:>14.4e} {:>14.4e} {:>10.2}",
                 f, tot_k, tot_d / fref, fref, 20.0 * (tot_d / tot_k).log10());
        println!("       （未定标的 |D1·D2|/L 单独 = {:.4e}，Kirchhoff 修正场 = {:.4e}）",
                 mag(du), mag(dk));
    }
}
