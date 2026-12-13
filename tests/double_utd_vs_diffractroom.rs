//! **单棱 UTD 系数的定标判据**：与开源实现 `diffractroom` 逐位对齐。
//!
//! # 参照物（不是我自己写的解析式）
//!
//! `diffractroom`（MIT，PyPI）的 `utd_D()` 是 Kouyoumjian–Pathak 楔形系数（含边界稳定化），
//! 该库的**整体**链路由原作者用 **3D FDTD 波场**在 275 个随机构型上验证到中位 **0.29 dB**
//! （留出集 0.28 dB），并与两组实测门厅数据比到 0.63 / 1.22 dB。
//!
//! # 判据
//!
//! 取 `s = r = 2L`（⇒ `l_param = s·r/(s+r)·sin²β = L`）、`n = 1.5`、`φs=1.0, φr=2.5`（避开边界），
//! 我们的 `WedgeGeom::bare()` 必须复现参照值 `2.383758e-01 / 1.959138e-01 / 1.518887e-01 / 1.123856e-01`
//! （500/1k/2k/4k），相对误差 ≤1e-4。
//!
//! ⇒ 这条钉住的是**归一化**（即 `bare = diffracted_over_free·√(s·r/(s+r))` 这个换算对不对）。
//!
//! ⚠️ `[已撤回]` 我此前用**自制**的 Kirchhoff 缝积分当 oracle，得出"双重衍射缺 1.4e4 倍率"。
//! 那个 oracle 给出 `|总场| = 2.56×|自由场|`（开口不可能放大 8 dB）⇒ **它坏了**，结论作废（`EVAL13 §2`）。
use rart_core::render::diffraction::WedgeGeom;
use std::f64::consts::PI;

#[test]
fn bare_coefficient_matches_reference_implementation() {
    let (phis, phir, l) = (1.0f64, 2.5f64, 1.0f64);
    let s = 2.0 * l;                       // ⇒ l_param = L
    let oracle = [
        (500.0f64, 2.383758e-01f64),
        (1000.0, 1.959138e-01),
        (2000.0, 1.518887e-01),
        (4000.0, 1.123856e-01),
    ];
    println!("\n单棱系数：φs={phis} φr={phir} L={l}（s=r={s}）n=1.5");
    println!("{:>7} {:>15} {:>15} {:>10}", "f", "本实现", "参照(开源)", "相对误差");
    let mut worst = 0.0f64;
    for (f, want) in oracle {
        let k = 2.0 * PI * f / 343.0;
        let g = WedgeGeom { n: 1.5, s, r: s, phi_s: phis, phi_r: phir,
                            sin2_beta0: 1.0, reflection_sign: 1.0 };
        let (re, im) = g.bare(k);
        let got = (re * re + im * im).sqrt();
        let e = (got - want).abs() / want;
        worst = worst.max(e);
        println!("{:>7.0} {:>15.6e} {:>15.6e} {:>10.2e}", f, got, want, e);
    }
    assert!(worst < 1e-4, "与开源参照最大相对误差 {worst:.2e}（应小于 1e-4）");
}
