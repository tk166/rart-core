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
    /// 对称自适应 Gauss–Legendre / `sinh` 奇异聚类积分：
    /// 1. 预计算与积分变量无关的 `β₁/β₂` 角度三角项，并利用双曲恒等式
    ///    `acosh(x₁) = |u₁ − v|`, `acosh(x₂) = |v − u₂|` 消除内层全部 `acosh/sin/cos`；
    /// 2. 常规厚体且远离掠射奇异区时，采用 `(z₁, z₂)` 严格对称的 2D 张量 Gauss–Legendre，
    ///    兼顾 `< 1e-12 dB` 精确互易性与百倍级提速；
    /// 3. 薄缝（`d0` 极小）或近影界/掠射奇异区（`β` 呈窄洛伦兹峰）时，在 `z₁=z₂` 及
    ///    洛伦兹峰脊线处做 `sinh` 映射聚类，并对交换序取对称均值 `0.5·(I₁₂ + I₂₁)` 保证精确互易。
    pub fn integrate_segment(&self, k: f64, z1: (f64, f64), z2: (f64, f64), dz: f64) -> (f64, f64) {
        self.integrate_octaves::<1>(k, z1, z2, dz)[0]
    }

    /// 预计算 `β` 四个分支的 `(sin(ph), 2*sin²(ph/2))` 及最小近奇异角距（弧度）。
    /// 使用 `ch - cos(ph) = (ch - 1) + 2*sin²(ph/2)` 彻底消除近影界 `1 - cos(ph)` 浮点抵消。
    fn beta_terms(&self, th_s: f64, th_r: f64) -> ([(f64, f64); 4], usize, f64) {
        let mut terms = [(0.0, 0.0); 4];
        let mut count = 0usize;
        let mut min_gap = PI;
        for a in [1.0f64, -1.0] {
            for c in [1.0f64, -1.0] {
                let ph = self.nu * (PI + a * th_s + c * th_r);
                let s = ph.sin();
                if s.abs() < 1e-12 {
                    continue;
                }
                let sh = (0.5 * ph).sin();
                let one_minus_cos = 2.0 * sh * sh;
                terms[count] = (s, one_minus_cos);
                count += 1;
                let wrapped = (ph / (2.0 * PI)).fract();
                let dist_int = wrapped.abs().min((1.0 - wrapped.abs()).abs()) * (2.0 * PI);
                if dist_int < min_gap {
                    min_gap = dist_int;
                }
            }
        }
        (terms, count, min_gap)
    }

    #[inline]
    fn eval_beta_precomp(terms: &[(f64, f64); 4], count: usize, ch_minus_1: f64) -> f64 {
        let mut b = 0.0;
        for idx in 0..count {
            let (s, one_minus_cos) = terms[idx];
            let den = ch_minus_1 + one_minus_cos;
            if den > 1e-30 {
                b += s / den;
            }
        }
        b
    }

    #[inline]
    fn pow_nu(ev: f64, nu: f64) -> f64 {
        if (nu - 2.0 / 3.0).abs() < 1e-12 {
            let c = ev.cbrt();
            c * c
        } else if (nu - 0.5).abs() < 1e-12 {
            ev.sqrt()
        } else if (nu - 1.0).abs() < 1e-12 {
            ev
        } else {
            ev.powf(nu)
        }
    }

    #[inline]
    fn taper_on(z: f64, lo: f64, inv_len: f64) -> f64 {
        let frac = ((z - lo) * inv_len).clamp(0.0, 1.0);
        let t = (frac - 0.5).abs() * 2.0;
        if t <= 0.8 {
            1.0
        } else {
            0.5 + 0.5 * (PI * ((t - 0.8) / 0.2).min(1.0)).cos()
        }
    }

    /// 构造 1D 复合 16 点 Gauss–Legendre 节点 `(z, weight * taper)`，
    /// 在区间端点、taper 拐点（10%/90%）与给定关键点处精确分段，避免分段光滑函数跨节点退化。
    fn build_1d_gl_nodes(
        bounds: (f64, f64),
        panel_h: f64,
        key_pt: f64,
        grade_scale: Option<f64>,
    ) -> Vec<(f64, f64)> {
        let (a, b) = bounds;
        let len = b - a;
        if len <= 1e-15 {
            return Vec::new();
        }
        let inv_len = 1.0 / len;
        let mut breaks = vec![a, b];
        let t_lo = a + 0.1 * len;
        let t_hi = a + 0.9 * len;
        breaks.push(t_lo);
        breaks.push(t_hi);
        if key_pt > a + 1e-12 && key_pt < b - 1e-12 {
            breaks.push(key_pt);
            if let Some(sc) = grade_scale {
                // 在近奇异点两侧按几何级数细化，确保光滑解析洛伦兹峰
                let mut r = sc.max(1e-7);
                while r < panel_h * 0.5 && r < len {
                    if key_pt - r > a + 1e-12 { breaks.push(key_pt - r); }
                    if key_pt + r < b - 1e-12 { breaks.push(key_pt + r); }
                    r *= 3.0;
                }
            }
        }
        breaks.sort_by(|x, y| x.total_cmp(y));
        breaks.dedup_by(|x, y| (*x - *y).abs() < 1e-12);

        let (gl_x, gl_w) = gauss_legendre();
        let mut nodes = Vec::new();
        for win in breaks.windows(2) {
            let (s0, s1) = (win[0], win[1]);
            let span = s1 - s0;
            if span <= 1e-15 { continue; }
            let np = ((span / panel_h).ceil() as usize).max(1);
            let h = span / np as f64;
            for p in 0..np {
                let p0 = s0 + h * p as f64;
                let mid = p0 + 0.5 * h;
                let half = 0.5 * h;
                for (&gx, &gw) in gl_x.iter().zip(gl_w.iter()) {
                    let z = mid + half * gx;
                    let tap = Self::taper_on(z, a, inv_len);
                    let w = gw * half * tap;
                    if w > 0.0 {
                        nodes.push((z, w));
                    }
                }
            }
        }
        nodes
    }

    /// 外层 `z₁`（分段 GL）+ 内层 `z₂`（围绕 `z₁` 及洛伦兹峰的 `sinh` 分段 GL），支持每倍频程 `NS` 个对数等距子频点。
    #[allow(clippy::too_many_arguments)]
    fn integrate_octaves_sinh_oneway_sub<const N: usize, const NS: usize>(
        &self,
        k0_sub: &[f64; NS],
        z1: (f64, f64),
        z2: (f64, f64),
        dz: f64,
        b1_terms: &[(f64, f64); 4],
        b1_cnt: usize,
        b2_terms: &[(f64, f64); 4],
        b2_cnt: usize,
        min_gap1: f64,
        min_gap2: f64,
    ) -> [[(f64, f64); NS]; N] {
        let d0 = self.d0.max(1e-9);
        let lam_max = 8.5 * dz;
        let panel_h = (2.4 * lam_max).max(1e-4);
        let h_tot = self.r_s + d0 + self.r_r;
        let z1_star = self.z_s + (self.z_r - self.z_s) * self.r_s / h_tot;
        let peak_scale1 = if min_gap1 < 0.04 { Some((self.r_s.min(d0) * min_gap1).max(1e-6)) } else { None };
        let z1_nodes = Self::build_1d_gl_nodes(z1, panel_h.min(d0.max(0.02) * 2.0), z1_star, peak_scale1);
        let (gl_x, gl_w) = gauss_legendre();
        let pref = self.nu * self.nu / (16.0 * PI * PI) * self.weight;
        let z2_len = (z2.1 - z2.0).max(1e-12);
        let inv_z2_len = 1.0 / z2_len;
        let mut fields = [[(0.0, 0.0); NS]; N];

        let panel_d = (2.4 * lam_max).max(1e-5);
        let sc1 = (d0 * min_gap1 / self.nu.max(0.1)).clamp(1e-8, d0);
        let sc2 = (d0 * min_gap2 / self.nu.max(0.1)).clamp(1e-8, d0);

        for &(zz1, w1) in &z1_nodes {
            let dz1s = zz1 - self.z_s;
            let m = self.r_s.hypot(dz1s);
            if m < 1e-12 { continue; }
            let inv_m = 1.0 / m;
            let e_u1 = ((dz1s + m) / self.r_s).max(1e-30);
            let exp_nu_u1 = Self::pow_nu(e_u1, self.nu);

            let z2_p1 = zz1 + (d0 / self.r_s) * dz1s;
            let z2_p2 = (self.z_r * d0 + zz1 * self.r_r) / (d0 + self.r_r);
            let z2_breaks = [
                z2.0, z2.1,
                z2.0 + 0.1 * z2_len, z2.0 + 0.9 * z2_len,
                zz1, z2_p1, z2_p2,
            ];
            let mut nb = 0usize;
            let mut pts = [0.0f64; 7];
            for &v in &z2_breaks {
                if v >= z2.0 - 1e-12 && v <= z2.1 + 1e-12 {
                    pts[nb] = v.clamp(z2.0, z2.1);
                    nb += 1;
                }
            }
            let pts_slice = &mut pts[..nb];
            pts_slice.sort_by(|a, b| a.total_cmp(b));

            let eval_z2_point = |zz2: f64, jac_w: f64, fields: &mut [[(f64, f64); NS]; N]| {
                let delta = zz2 - zz1;
                let d = d0.hypot(delta);
                let dz2r = self.z_r - zz2;
                let l = self.r_r.hypot(dz2r);
                if d < 1e-12 || l < 1e-12 { return; }
                let tap2 = Self::taper_on(zz2, z2.0, inv_z2_len);
                if tap2 <= 0.0 { return; }

                let e_v = ((delta + d) / d0).max(1e-30);
                let exp_nu_v = Self::pow_nu(e_v, self.nu);
                let e_u2 = ((dz2r + l) / self.r_r).max(1e-30);
                let exp_nu_u2 = Self::pow_nu(e_u2, self.nu);

                let r1 = exp_nu_u1 / exp_nu_v;
                let ch1_m1 = (r1 - 1.0) * (r1 - 1.0) / (2.0 * r1);
                let r2 = exp_nu_v / exp_nu_u2;
                let ch2_m1 = (r2 - 1.0) * (r2 - 1.0) / (2.0 * r2);

                let b1 = Self::eval_beta_precomp(b1_terms, b1_cnt, ch1_m1);
                let b2 = Self::eval_beta_precomp(b2_terms, b2_cnt, ch2_m1);
                let amp = pref * (b1 * b2) * (inv_m / (d * l)) * jac_w * w1 * tap2;
                let path = m + d + l;
                for (sj, &k0s) in k0_sub.iter().enumerate() {
                    let (mut sin, mut cos) = (-k0s * path).sin_cos();
                    for band in fields.iter_mut() {
                        band[sj].0 += amp * cos;
                        band[sj].1 += amp * sin;
                        (sin, cos) = (2.0 * sin * cos, cos * cos - sin * sin);
                    }
                }
            };

            let mut sub_intervals: Vec<(f64, f64)> = Vec::with_capacity(nb * 2);
            for idx in 0..nb.saturating_sub(1) {
                let (lo, hi) = (pts_slice[idx], pts_slice[idx + 1]);
                if hi - lo <= 1e-15 { continue; }
                let mid = 0.5 * (lo + hi);
                sub_intervals.push((lo, mid));
                sub_intervals.push((mid, hi));
            }
            for (lo, hi) in sub_intervals {
                let span_d = hi - lo;
                if span_d <= 1e-15 { continue; }
                let mut center = zz1;
                let mut sc = d0;
                let mut best_priority = (lo - zz1).abs().min((hi - zz1).abs()) / d0;
                if min_gap1 < 0.04 {
                    let pr = (lo - z2_p1).abs().min((hi - z2_p1).abs()) / sc1;
                    if pr < best_priority {
                        best_priority = pr;
                        center = z2_p1;
                        sc = sc1;
                    }
                }
                if min_gap2 < 0.04 {
                    let pr = (lo - z2_p2).abs().min((hi - z2_p2).abs()) / sc2;
                    if pr < best_priority {
                        center = z2_p2;
                        sc = sc2;
                    }
                }
                let r_near = panel_d;
                let near_lo = (center - r_near).clamp(lo, hi);
                let near_hi = (center + r_near).clamp(lo, hi);
                for (a_lin, b_lin) in [(lo, near_lo), (near_hi, hi)] {
                    let sp = b_lin - a_lin;
                    if sp <= 1e-15 { continue; }
                    let np = ((sp / panel_d).ceil() as usize).max(1);
                    let h = sp / np as f64;
                    for p in 0..np {
                        let p0 = a_lin + h * p as f64;
                        let mid = p0 + 0.5 * h;
                        let half = 0.5 * h;
                        for (&xs, &ws) in gl_x.iter().zip(gl_w.iter()) {
                            eval_z2_point(mid + half * xs, ws * half, &mut fields);
                        }
                    }
                }
                if near_hi - near_lo > 1e-15 {
                    let slo_all = ((near_lo - center) / sc).asinh();
                    let shi_all = ((near_hi - center) / sc).asinh();
                    let n_sinh = ((shi_all - slo_all).abs() / 1.5).ceil() as usize;
                    let n_panels = n_sinh.max(1);
                    let ds_panel = (shi_all - slo_all) / n_panels as f64;
                    for p in 0..n_panels {
                        let slo = slo_all + ds_panel * p as f64;
                        let shi = slo + ds_panel;
                        let smid = 0.5 * (slo + shi);
                        let shalf = 0.5 * (shi - slo);
                        for (&xs, &ws) in gl_x.iter().zip(gl_w.iter()) {
                            let sv = smid + shalf * xs;
                            let e_sv = sv.exp();
                            let inv_e_sv = 1.0 / e_sv;
                            let sinh_sv = 0.5 * (e_sv - inv_e_sv);
                            let cosh_sv = 0.5 * (e_sv + inv_e_sv);
                            let zz2 = center + sc * sinh_sv;
                            eval_z2_point(zz2, sc * cosh_sv * ws * shalf, &mut fields);
                        }
                    }
                }
            }
        }
        fields
    }

    /// Complex fields for `N` octave bands × `NS` log-spaced sub-frequencies per octave
    /// (`k_{b,j} = k0 * 2^b * 2^((j + 0.5)/NS - 0.5)`), sharing a single frequency-independent kernel evaluation.
    pub fn integrate_octaves_subbands<const N: usize, const NS: usize>(
        &self, k0: f64, z1: (f64, f64), z2: (f64, f64), dz: f64,
    ) -> [[(f64, f64); NS]; N] {
        let k0_sub: [f64; NS] = std::array::from_fn(|j| {
            k0 * 2.0_f64.powf((j as f64 + 0.5) / NS as f64 - 0.5)
        });
        // Adjust effective dz for highest sub-frequency (up to sqrt(2) * f_max)
        let f_ratio = 2.0_f64.powf((NS as f64 - 0.5) / NS as f64 - 0.5);
        let dz = (dz / f_ratio).max(1e-9);
        let d0 = self.d0.max(1e-9);
        let (b1_terms, b1_cnt, min_gap1) = self.beta_terms(self.th_s1, self.th_a1);
        let (b2_terms, b2_cnt, min_gap2) = self.beta_terms(self.th_b2, self.th_r2);
        if b1_cnt == 0 || b2_cnt == 0 {
            return [[(0.0, 0.0); NS]; N];
        }

        // 光滑非薄缝且远离极近掠射（>= ~0.9°）时，采用严格对称的 2D 复合 16 点 GL
        // （当 min_gap < 0.05 时在驻点附近自动增加 1–2 级几何加密，兼得精度与速度）
        if d0 >= 0.04 && min_gap1 >= 0.01 && min_gap2 >= 0.01 {
            let lam_max = 8.5 * dz;
            let panel_h = (2.6 * lam_max).min(d0 * 1.5).max(1e-4);
            let h_tot = self.r_s + d0 + self.r_r;
            let z1_star = self.z_s + (self.z_r - self.z_s) * self.r_s / h_tot;
            let z2_star = self.z_s + (self.z_r - self.z_s) * (self.r_s + d0) / h_tot;
            let g1 = if min_gap1 < 0.05 { Some((d0 * min_gap1 / self.nu.max(0.1)).max(1e-4)) } else { None };
            let g2 = if min_gap2 < 0.05 { Some((d0 * min_gap2 / self.nu.max(0.1)).max(1e-4)) } else { None };
            let n1_nodes = Self::build_1d_gl_nodes(z1, panel_h, z1_star, g1);
            let n2_nodes = Self::build_1d_gl_nodes(z2, panel_h, z2_star, g2);
            let pref = self.nu * self.nu / (16.0 * PI * PI) * self.weight;

            let mut z2_pre = Vec::with_capacity(n2_nodes.len());
            for &(zz2, w2) in &n2_nodes {
                let dz2r = self.z_r - zz2;
                let l = self.r_r.hypot(dz2r);
                if l < 1e-12 { continue; }
                let e_u2 = ((dz2r + l) / self.r_r).max(1e-30);
                let exp_nu_u2 = Self::pow_nu(e_u2, self.nu);
                z2_pre.push((zz2, l, w2 / l, exp_nu_u2));
            }

            let mut fields = [[(0.0, 0.0); NS]; N];
            for &(zz1, w1) in &n1_nodes {
                let dz1s = zz1 - self.z_s;
                let m = self.r_s.hypot(dz1s);
                if m < 1e-12 { continue; }
                let w1_m = pref * (w1 / m);
                let e_u1 = ((dz1s + m) / self.r_s).max(1e-30);
                let exp_nu_u1 = Self::pow_nu(e_u1, self.nu);
                for &(zz2, l, w2_l, exp_nu_u2) in &z2_pre {
                    let delta = zz2 - zz1;
                    let d = d0.hypot(delta);
                    let e_v = ((delta + d) / d0).max(1e-30);
                    let exp_nu_v = Self::pow_nu(e_v, self.nu);

                    let r1 = exp_nu_u1 / exp_nu_v;
                    let ch1_m1 = (r1 - 1.0) * (r1 - 1.0) / (2.0 * r1);
                    let r2 = exp_nu_v / exp_nu_u2;
                    let ch2_m1 = (r2 - 1.0) * (r2 - 1.0) / (2.0 * r2);

                    let b1 = Self::eval_beta_precomp(&b1_terms, b1_cnt, ch1_m1);
                    let b2 = Self::eval_beta_precomp(&b2_terms, b2_cnt, ch2_m1);
                    let amp = w1_m * w2_l * (b1 * b2) / d;
                    let path = m + d + l;
                    for (sj, &k0s) in k0_sub.iter().enumerate() {
                        let (mut sin, mut cos) = (-k0s * path).sin_cos();
                        for band in fields.iter_mut() {
                            band[sj].0 += amp * cos;
                            band[sj].1 += amp * sin;
                            (sin, cos) = (2.0 * sin * cos, cos * cos - sin * sin);
                        }
                    }
                }
            }
            return fields;
        }

        let f12 = self.integrate_octaves_sinh_oneway_sub::<N, NS>(
            &k0_sub, z1, z2, dz, &b1_terms, b1_cnt, &b2_terms, b2_cnt, min_gap1, min_gap2,
        );
        let swapped = DoubleGeom {
            nu: self.nu,
            r_s: self.r_r,
            d0: self.d0,
            r_r: self.r_s,
            z_s: -self.z_r,
            z_r: -self.z_s,
            th_s1: self.th_r2,
            th_a1: self.th_b2,
            th_b2: self.th_a1,
            th_r2: self.th_s1,
            weight: self.weight,
        };
        let f21 = swapped.integrate_octaves_sinh_oneway_sub::<N, NS>(
            &k0_sub, (-z2.1, -z2.0), (-z1.1, -z1.0), dz,
            &b2_terms, b2_cnt, &b1_terms, b1_cnt, min_gap2, min_gap1,
        );
        std::array::from_fn(|b| std::array::from_fn(|j| {
            (0.5 * (f12[b][j].0 + f21[b][j].0), 0.5 * (f12[b][j].1 + f21[b][j].1))
        }))
    }

    /// Complex fields for k, 2k, 4k, ... on a common quadrature grid.
    /// Choose dz for the highest octave. The kernel is frequency independent.
    pub fn integrate_octaves<const N: usize>(
        &self, k: f64, z1: (f64, f64), z2: (f64, f64), dz: f64,
    ) -> [(f64, f64); N] {
        let sub = self.integrate_octaves_subbands::<N, 1>(k, z1, z2, dz);
        std::array::from_fn(|b| sub[b][0])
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

    #[test]
    fn octave_batch_matches_individual_integrals() {
        let g = DoubleGeom::slit(0.45, 0.1, 0.55, 0.19, -0.09);
        let k = 2.0 * PI * 125.0 / 343.0;
        let z = (-0.3, 0.3);
        for (i, (re, im)) in g.integrate_octaves::<6>(k, z, z, 0.01).into_iter().enumerate() {
            let (r, j) = g.integrate_segment(k * (1 << i) as f64, z, z, 0.01);
            assert!((r - re).hypot(j - im) < 1e-10);
        }
    }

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
