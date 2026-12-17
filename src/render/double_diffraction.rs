//! **二阶衍射的 uniform 系数**（两条平行棱的**二重积分**，BTM/Svensson 表述）。
//!
//! # 为什么不能用级联
//!
//! 级联写法 `amp = spread · D₁ · D₂` 隐含"棱 2 收到的场是射线场"。当第二条棱**贴在第一条棱的
//! 面平面内**（缝、厚屏顶棱），UTD 在那里 `φr = π`、`d·n = 0` ⇒ 单棱系数**恒为 0**
//! （实测 `|D| ≈ 1e-17`，`EVAL13 §2`）。这不是参数问题，是级联写法的结构性失效。
//!
//! # 本模块做什么
//!
//! 对两条**平行**棱做二重积分（`diffractroom.btm2_batch` 的同一公式，`EVAL15 §2.1`）：
//!
//! ```text
//! G₂ = ν²/(16π²) · w · ∬ β₁β₂ / (m·d·l) · e^{−jk(m+d+l)} dz₁ dz₂
//! ```
//!
//! * `m, d, l`：源→棱1、棱1→棱2、棱2→收 的**展开平面距离**；
//! * `ν = π/θ_w`（1.5π 楔 ⇒ **2/3**）；
//! * `β = Σ_{a,c=±1} sin(ν(π+aθ_s+cθ_r)) / (cosh(ν·acosh(x)) − cos(ν(π+aθ_s+cθ_r)))`；
//! * 积分变量是两条棱上的位置，网格步长 `dz = c/(ppw·f_max)`，`ppw = 8.5`。
//!
//! **它天然 uniform**：驻相点在积分域内时退化为级联解；落在边界上时不发散 —— 正是级联恒零的位置。
//!
//! # 两步走（`EVAL15 §9`）
//!
//! 1. [`line_2d`]：**无限长直线**上的积分 —— 这是能和 `btm2_batch`（C5 判据）逐位对拍的部分；
//! 2. [`segment_2d`]：**有限线段**上的积分（RS6 的棱只有 2.07 m，费马点距端 0.55 mm
//!    ⇒ 不能当无限长）。没有外部参照，靠 `line_2d` 的极限（线段拉到很长）自校。
//!
//! ⚠️ 本模块**不做**影区判定/可见性/材质反射（调用方负责），只给"两条棱的相干传递函数"。

use std::f64::consts::PI;

/// 二重积分的几何与楔参数（2D 剖面：源与收都在垂直于两条棱的同一平面内）。
#[derive(Debug, Clone, Copy)]
pub struct DoubleGeom {
    /// `ν = π/θ_w`。1.5π 楔 ⇒ 2/3；薄屏（2π 楔）⇒ 1/2。
    pub nu: f64,
    /// 源到**棱 1** 的水平距离（沿传播方向）
    pub r_s: f64,
    /// 两条棱之间的水平距离（平行棱 ⇒ 就是这个间距）
    pub d0: f64,
    /// **棱 2** 到收的水平距离
    pub r_r: f64,
    /// 源相对棱 1 的横向偏移（沿棱方向）
    pub z_s: f64,
    /// 收相对棱 2 的横向偏移
    pub z_r: f64,
    /// 棱 1 处的楔面角（源侧 / 另一侧）
    pub th_s1: f64,
    pub th_a1: f64,
    /// 棱 2 处的楔面角（另一侧 / 收侧）
    pub th_b2: f64,
    pub th_r2: f64,
    /// 权重（共享面时取 1/2；再乘反射系数）
    pub weight: f64,
}

impl DoubleGeom {
    /// 零厚度薄屏的缝：屏面法向朝穿行方向，两条棱互为"贴面"。
    pub fn slit(r_s: f64, d0: f64, r_r: f64, z_s: f64, z_r: f64) -> Self {
        Self {
            nu: 2.0 / 3.0,          // 1.5π 楔
            r_s, d0, r_r, z_s, z_r,
            th_s1: PI / 2.0, th_a1: PI / 2.0,
            th_b2: PI / 2.0, th_r2: PI / 2.0,
            weight: 1.0,
        }
    }

    /// `β`（BTM 的角因子）。`x` 是展开几何的余弦（`≥1`）。
    ///
    /// `sin = 0` 的支直接取 0：那是**阴影/反射边界**（积分核的可积奇点），参照实现同样处理
    /// （`diffractroom/diffraction.py::_beta_t`）。
    fn beta(&self, th_s: f64, th_r: f64, x: f64) -> f64 {
        let ch = f64::cosh(self.nu * x.max(1.0).acosh());
        let mut b = 0.0;
        for a in [1.0f64, -1.0] {
            for c in [1.0f64, -1.0] {
                let ph = self.nu * (PI + a * th_s + c * th_r);
                let s = ph.sin();
                if s.abs() < 1e-12 { continue }
                let den = ch - ph.cos();
                if den.abs() < 1e-12 { continue }
                b += s / den;
            }
        }
        b
    }

    /// 核：`β₁β₂ / (m·d·l)`（不含相位与网格权重）。
    fn kernel(&self, d0: f64, zz1: f64, zz2: f64) -> Option<(f64, f64)> {
        let m = (self.r_s * self.r_s + (zz1 - self.z_s).powi(2)).sqrt();
        let l = (self.r_r * self.r_r + (zz2 - self.z_r).powi(2)).sqrt();
        let d = (d0 * d0 + (zz2 - zz1).powi(2)).sqrt();
        if m < 1e-12 || d < 1e-12 || l < 1e-12 { return None }
        // ⚠️ 分母是**常量水平距离** `r_s·d0` / `d0·r_r`，不是 `r_s·d` / `d0·l`。
        // `[踩过 2026-12-14]` 写成含 d 或 l 的版本，与参照差 6–24 %（随频率单调减小），
        // 因为 x 是"展开几何的余弦"，归一化必须用**未展开**的水平间距。
        let x1 = (m * d + (zz1 - self.z_s) * (zz1 - zz2)) / (self.r_s * d0);
        let x2 = (d * l + (zz2 - zz1) * (zz2 - self.z_r)) / (d0 * self.r_r);
        let b = self.beta(self.th_s1, self.th_a1, x1) * self.beta(self.th_b2, self.th_r2, x2);
        Some((b / (m * d * l), m + d + l))
    }

    /// **参照实现的口径**（用于 C5 对拍）：`(z₁,z₂)` **直角网格 + 逐轴余弦渐变**。
    ///
    /// 域 = `z₁ ∈ [z1c−span, z1c+span]`、`z₂` 同理；taper 按到 `z1c/z2c` 的距离，
    /// 外侧 20 % 余弦退（`diffractroom/diffraction.py::_edge_grid` 的 `tap`）。
    pub fn integrate_square(&self, k: f64, z1c: f64, z2c: f64, span: f64, dz: f64) -> (f64, f64) {
        let dz = dz.max(1e-12);
        let d0 = self.d0.max(1e-9);
        let n = ((2.0 * span / dz).ceil() as usize).max(2);
        let step = 2.0 * span / n as f64;
        let tap = |u: f64| -> f64 {
            let t = (u.abs() / span).min(1.0);
            if t <= 0.8 { 1.0 } else { 0.5 + 0.5 * (PI * ((t - 0.8) / 0.2).min(1.0)).cos() }
        };
        let pref = self.nu * self.nu / (16.0 * PI * PI) * self.weight;
        let (mut re, mut im) = (0.0f64, 0.0f64);
        for i in 0..=n {
            let u1 = -span + step * i as f64;
            let zz1 = z1c + u1;
            let w1 = tap(u1);
            for j in 0..=n {
                let u2 = -span + step * j as f64;
                let zz2 = z2c + u2;
                let Some((core, path)) = self.kernel(d0, zz1, zz2) else { continue };
                let amp = pref * core * w1 * tap(u2) * step * step;
                let phase = -k * path;
                re += amp * phase.cos();
                im += amp * phase.sin();
            }
        }
        (re, im)
    }

    /// **有限线段**上的二重积分（生产用）。
    ///
    /// 外层：`z₁` 在窗口 1 上按 `dz` 均匀取点；内层：`δ = z₂ − z₁` 用 **`δ = d0·sinh(s)`** 积分
    /// ⇒ `d = d0·cosh(s)`、`dδ = d0·cosh(s)·ds`，**核里的 `1/d` 被解析约掉**。
    /// `[实测]` 这一步把"`dz` 必须 ≲ `d0`"的欠收敛问题消掉（薄屏在粗网格上也稳定）。
    pub fn integrate_segment(&self, k: f64, z1: (f64, f64), z2: (f64, f64), dz: f64) -> (f64, f64) {
        let dz = dz.max(1e-9);
        let d0 = self.d0.max(1e-9);
        let n1 = (((z1.1 - z1.0) / dz).ceil() as usize).max(1);
        let step1 = (z1.1 - z1.0) / n1 as f64;
        let (gl_x, gl_w) = gauss_legendre();
        let pref = self.nu * self.nu / (16.0 * PI * PI) * self.weight;
        let (mut re, mut im) = (0.0f64, 0.0f64);
        for i in 0..=n1 {
            let zz1 = z1.0 + step1 * i as f64;
            let frac = i as f64 / n1 as f64;
            let t = (frac - 0.5).abs() * 2.0;
            let tap1 = if t <= 0.8 { 1.0 } else {
                0.5 + 0.5 * (PI * ((t - 0.8) / 0.2).min(1.0)).cos()
            };
            // δ 的可用范围：z₂ = zz1 + δ 必须落在窗口 2 内
            let (dlo, dhi) = (z2.0 - zz1, z2.1 - zz1);
            if dhi <= dlo { continue }
            // 正负两侧分别用 sinh 映射（δ = d0 sinh s）+ 复合子区间（每段含 16 点 GL，保证跨多波长绝不混叠）
            let panel_d = (4.0 * dz).max(1e-6);
            let z2_len = (z2.1 - z2.0).max(1e-12);
            for (lo, hi) in [(dlo.min(0.0), dhi.min(0.0)), (dlo.max(0.0), dhi.max(0.0))] {
                let span_d = hi - lo;
                if span_d <= 1e-15 { continue }
                let n_panels = ((span_d / panel_d).ceil() as usize).max(1);
                let asinh = |v: f64| (v / d0 + ((v / d0).powi(2) + 1.0).sqrt()).ln();
                let (slo_all, shi_all) = (asinh(lo), asinh(hi));
                let ds_panel = (shi_all - slo_all) / n_panels as f64;
                for p in 0..n_panels {
                    let slo = slo_all + ds_panel * p as f64;
                    let shi = slo + ds_panel;
                    let smid = 0.5 * (slo + shi);
                    let shalf = 0.5 * (shi - slo);
                    for (&xs, &ws) in gl_x.iter().zip(gl_w.iter()) {
                        let sv = smid + shalf * xs;
                        let delta = d0 * sv.sinh();
                        let zz2 = zz1 + delta;
                        let frac2 = ((zz2 - z2.0) / z2_len).clamp(0.0, 1.0);
                        let t2 = (frac2 - 0.5).abs() * 2.0;
                        let tap2 = if t2 <= 0.8 {
                            1.0
                        } else {
                            0.5 + 0.5 * (PI * ((t2 - 0.8) / 0.2).min(1.0)).cos()
                        };
                        let Some((core, path)) = self.kernel(d0, zz1, zz2) else { continue };
                        // core 含 1/d；乘回 d 把奇异约掉，权重是 dδ = d0·cosh(sv)·ds
                        let dd = (d0 * d0 + delta * delta).sqrt();
                        let amp = pref * core * dd * ws * shalf * step1 * tap1 * tap2;
                        let phase = -k * path;
                        re += amp * phase.cos();
                        im += amp * phase.sin();
                    }
                }
            }
        }
        (re, im)
    }

    /// **无限长直线**上的积分，与 `btm2_batch` **同口径**（方形域 + 逐轴 taper），供 C5 对拍。
    pub fn line_2d(&self, k: f64, span: f64, dz: f64) -> (f64, f64) {
        let h = self.r_s + self.d0 + self.r_r;
        let z1c = self.z_s + (self.z_r - self.z_s) * self.r_s / h;
        let z2c = self.z_s + (self.z_r - self.z_s) * (self.r_s + self.d0) / h;
        // 参照实现：网格离整数步时移半步，避免格点正落奇点（`_edge_grid`）
        let shift = if (span / dz - (span / dz).round()).abs() < 1e-6 { 0.5 * dz } else { 0.0 };
        self.integrate_square(k, z1c + shift, z2c + shift, span, dz)
    }
}

/// 16 点 Gauss–Legendre 节点与权重（`[-1,1]`）。
fn gauss_legendre() -> ([f64; 16], [f64; 16]) {
    // 标准 16 点表（对称，只存一半）
    const X: [f64; 8] = [0.0950125098376374, 0.2816035507792589, 0.4580167776572274,
                         0.6178762444026438, 0.7554044083550030, 0.8656312023878318,
                         0.9445750230732326, 0.9894009349916499];
    const W: [f64; 8] = [0.1894506104550685, 0.1826034150449236, 0.1691565193950025,
                         0.1495959888165767, 0.1246289712555339, 0.0951585116824928,
                         0.0622535239386479, 0.0271524594117541];
    let mut x = [0.0f64; 16];
    let mut w = [0.0f64; 16];
    for i in 0..8 {
        x[i] = -X[7 - i];
        w[i] = W[7 - i];
        x[8 + i] = X[i];
        w[8 + i] = W[i];
    }
    (x, w)
}

/// `ppw = 8.5`、`f_max` 定的网格步长（与参照实现同一口径）。
pub fn grid_step(f_max: f64) -> f64 {
    343.0 / (8.5 * f_max)
}

impl DoubleGeom {
    /// 从 2D 归约结果构造（`geom::parallel2d::ParallelPair2D`）。
    pub fn from_pair(p: &crate::geom::parallel2d::ParallelPair2D) -> Self {
        Self {
            nu: p.nu, r_s: p.r_s, d0: p.d0, r_r: p.r_r,
            z_s: p.z_s, z_r: p.z_r,
            th_s1: p.th_s1, th_a1: p.th_a1,
            th_b2: p.th_b2, th_r2: p.th_r2,
            weight: 1.0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// C2（贴面不塌）：缝的构型上结果**非零且有限** —— 级联式在这里恒 0。
    #[test]
    fn slit_gives_nonzero() {
        let g = DoubleGeom::slit(0.45, 1e-3, 0.55, 0.25 - 0.06, -0.15 + 0.06);
        for f in [500.0, 1000.0, 2000.0, 4000.0] {
            let k = 2.0 * PI * f / 343.0;
            let (re, im) = g.line_2d(k, 0.6, grid_step(4000.0));
            let mag = (re * re + im * im).sqrt();
            assert!(mag.is_finite(), "f={f}: 非有限");
            assert!(mag > 1e-12, "f={f}: 结果恒零（级联式的病）⇒ mag={mag:.3e}");
        }
    }

    /// C1（间距 → 0 连续）：薄屏时结果必须**收敛且平滑**。
    ///
    /// ⚠️ 这条用 `integrate_segment`（含 `δ = d0·sinh(s)` 变换），**不能用 `line_2d`**：
    /// `line_2d` 是"与参照实现同口径"的直角网格版，薄屏上本来就欠收敛
    /// （参照实现 `btm2_batch` 在 d0=1 mm 时 ppw 8.5→34 变 30 %）。
    #[test]
    fn thin_slit_is_continuous() {
        let k = 2.0 * PI * 1000.0 / 343.0;
        let mut prev: Option<f64> = None;
        for d0 in [1e-2, 5e-3, 2e-3, 1e-3, 5e-4] {
            let g = DoubleGeom::slit(0.45, d0, 0.55, 0.19, -0.09);
            let h = g.r_s + g.d0 + g.r_r;
            let z1c = g.z_s + (g.z_r - g.z_s) * g.r_s / h;
            let z2c = g.z_s + (g.z_r - g.z_s) * (g.r_s + g.d0) / h;
            let (re, im) = g.integrate_segment(k, (z1c - 0.6, z1c + 0.6),
                                                  (z2c - 0.6, z2c + 0.6), 0.005);
            let mag = (re * re + im * im).sqrt();
            if let Some(p) = prev {
                let d = (mag - p).abs() / p.max(1e-30);
                // 屏变厚会挡住更多 ⇒ |G₂| 单调下降，允许每档最多 −70 %
                assert!(d < 0.7, "d0={d0}: 与上一档差 {:.1}%（应平滑）", d * 100.0);
            }
            prev = Some(mag);
        }
    }

    /// **Phase D 物理定标钉子**：在远离阴影边界与贴面奇异区的 3D 远场渐近区，
    /// `DoubleGeom`（3D BTM 二重积分 `pref = ν²/(16π²)`）的幅值必须严格收敛到
    /// 3D 级联 UTD `|D₁|·|D₂| / √(s·d₀·r·(s+d₀+r))`（`p_free = 1/R` 口径），
    /// 证明 `DoubleGeom` 本身已是严格 3D 点源归一化（不缺 `4π` 也不缺 2D→3D 因子）。
    #[test]
    fn double_btm_matches_3d_cascaded_utd_in_asymptotic_far_field() {
        use crate::render::diffraction::WedgeGeom;

        // 两条远离影界与反射界的 90° 硬楔（n=1.5 ⇒ θ_w=4.712 rad, ν=2/3）
        let (s, d0, r) = (1.5, 1.2, 1.5);
        let (phi_s1, phi_a1) = (0.3, 4.1);
        let (phi_b2, phi_r2) = (0.3, 4.1);
        let g = DoubleGeom {
            nu: 2.0 / 3.0,
            r_s: s,
            d0,
            r_r: r,
            z_s: 0.0,
            z_r: 0.0,
            th_s1: phi_s1,
            th_a1: phi_a1,
            th_b2: phi_b2,
            th_r2: phi_r2,
            weight: 1.0,
        };
        let f = 4000.0;
        let k = 2.0 * PI * f / 343.0;
        let (re_sq, im_sq) = g.line_2d(k, 1.8, grid_step(f));
        let btm_sq = (re_sq * re_sq + im_sq * im_sq).sqrt();
        let (re, im) = g.integrate_segment(k, (-1.8, 1.8), (-1.8, 1.8), grid_step(f));
        let btm_seg = (re * re + im * im).sqrt();

        // 独立 3D 级联 UTD：D₁（源→棱1→棱2）× D₂（棱1→棱2→收）× 3D 扩散因子
        let w1 = WedgeGeom {
            n: 1.5, s, r: d0, phi_s: phi_s1, phi_r: phi_a1, sin2_beta0: 1.0, reflection_sign: 1.0,
        };
        let w2 = WedgeGeom {
            n: 1.5, s: d0, r, phi_s: phi_b2, phi_r: phi_r2, sin2_beta0: 1.0, reflection_sign: 1.0,
        };
        let d1 = { let (a, b) = w1.bare(k); (a * a + b * b).sqrt() };
        let d2 = { let (a, b) = w2.bare(k); (a * a + b * b).sqrt() };
        let spread3d = 1.0 / (s * d0 * r * (s + d0 + r)).sqrt();
        let utd_mag = d1 * d2 * spread3d;

        let ratio_sq = btm_sq / utd_mag;
        let ratio_seg = btm_seg / utd_mag;
        println!("3D 远场渐近对拍：line_2d={btm_sq:.6e} (ratio={ratio_sq:.4}), seg={btm_seg:.6e} (ratio={ratio_seg:.4}), UTD={utd_mag:.6e}");
        assert!(
            (ratio_sq - 1.0).abs() < 0.05 && (ratio_seg - 1.0).abs() < 0.05,
            "3D 远场渐近区 BTM 与 UTD 应趋于 1.0：ratio_sq={ratio_sq:.4} ratio_seg={ratio_seg:.4}"
        );
    }
}
