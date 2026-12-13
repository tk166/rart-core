//! **C5 判据**：二阶衍射系数 vs `diffractroom.btm2_batch`（同理论 → 只钉实现）。
//!
//! # 期望值怎么来的（不是我自己算的）
//!
//! `btm2_batch([item], freqs, span=1.2, "cpu", ppw=34)`，item = 厚屏 12 mm 的缝：
//! `(rS=0.45, d0=0.012, rR=0.55, zs=0.19, zr=−0.09, π/2, π/2, π/2, π/2, 1)`。
//! 该库整体链路由原作者对 3D FDTD 验证到中位 0.29 dB（`README.md`）。
//!
//! # 为什么用**厚屏**
//!
//! `[实测 2026-12-14]` 参照实现在**薄屏**上不收敛（`d0 = 1 mm` 时 `ppw` 8.5→34 结果变 30 %），
//! 因为核里的 `1/d` 在对角线上奇异、而 `dz` 比 `d0` 粗。厚屏（`dz < d0`）在 `ppw = 8.5` 就收敛到 1e-6。
//! ⇒ 对拍必须用厚屏（12 mm，与 RS6 的板厚同量级）。
//!
//! # 判据
//!
//! `span = 1.2 m`、`ppw = 34`（`dz = 2.52 mm`）下，四个倍频程的相对误差 ≤1 %。
use rart_core::render::double_diffraction::DoubleGeom;
use std::f64::consts::PI;

#[test]
fn double_coefficient_matches_btm2_batch() {
    let a = 0.12;
    let d0 = 0.012;
    let g = DoubleGeom::slit(0.45, d0, 0.55, 0.25 - a / 2.0, -0.15 + a / 2.0);
    // 参照值（复数，re/im），来自 btm2_batch 的直接输出
    let want = [
        (500.0f64, -2.418973310877e-03f64, 4.092729523332e-03f64),
        (1000.0, 6.705804357071e-04, -3.193194174189e-03),
        (2000.0, -6.193516956522e-04, -1.979287324836e-03),
        (4000.0, -1.150560324896e-03, -4.363176057154e-04),
    ];
    let dz = 343.0 / (34.0 * 4000.0);
    println!("\n二阶系数：厚屏 12 mm，span=1.2 m，dz={dz:.5}");
    println!("{:>7} {:>15} {:>15} {:>10}", "f", "本实现", "参照(btm2_batch)", "相对误差");
    let mut worst = 0.0f64;
    for (f, wr, wi) in want {
        let k = 2.0 * PI * f / 343.0;
        let (re, im) = g.line_2d(k, 1.2, dz);
        let gm = (re * re + im * im).sqrt();
        let wm = (wr * wr + wi * wi).sqrt();
        let e = (gm - wm).abs() / wm;
        worst = worst.max(e);
        println!("{:>7.0} {:>15.6e} {:>15.6e} {:>10.2e}", f, gm, wm, e);
    }
    assert!(worst < 1e-2, "与参照最大相对误差 {worst:.2e}（应 < 1 %）");
}
