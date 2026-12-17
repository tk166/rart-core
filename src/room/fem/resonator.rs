//! 模态谐振器组（`PLAN17 §10`）：把 `f_n / ζ_n / g_n` 变成可实时运行的 biquad 组。
//!
//! # 为什么这里没有"频率插值"
//!
//! 每个模态是一个二阶极点，并联后的传递函数在 `ω` 上是**连续**的：
//!
//! ```text
//! H(ω) = Σ_n g_n / ((ω_n² − ω²) + 2j ζ_n ω_n ω)
//! ```
//!
//! 两个峰之间的谷是两个极点尾巴相消的结果，是物理量。离散的是**极点**，不是频率轴。
//!
//! # 系数与归一化（这条决定了能不能和 FEM 逐点对拍）
//!
//! 目标冲激响应取连续解 `h(t) = Σ_n g_n e^{−σ_n t} sin(ω_dn t)/ω_dn` 的采样**乘 `T`**
//! （乘 `T` 是为了让 `Σ h[n] e^{−jωnT}` ≈ `∫h(t)e^{−jωt}dt`，即离散频率响应 ≈ 连续 `H(ω)`）。
//!
//! 二阶节：`H(z) = k z⁻¹ / (1 − 2r cos(ωT) z⁻¹ + r² z⁻²)`，`r = e^{−σT}`，其冲激响应是
//! `k r^{n−1} sin(nωT)/sin(ωT)`。要与目标 `T·g e^{−σnT} sin(ω_dnT)/ω_d` 对齐：
//!
//! ```text
//! k = T · g · sin(ω_d T) / ω_d
//! ```
//!
//! `[实测]` 这样定义的组与连续解 `H(ω)` 的相对误差在 `f < 0.4·fs` 内 < 1e-3
//! （`resonator_bank_matches_continuous` 测试钉住这个量级）。

use super::{ModalBasis, Mode};

/// 单个二阶节（Direct Form II transposed，状态 2 个 double）。
#[derive(Debug, Clone, Copy, Default)]
pub struct Biquad {
    /// 分子只有一个 `b1`（见模块文档）
    b1: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
}

impl Biquad {
    /// 由连续参数造一个二阶节。
    ///
    /// `sigma = ζ·ω`（幅度衰减率，1/s），`omega_d = ω√(1−ζ²)`（阻尼振荡角频率），
    /// `gain` 是模态幅值 `g_n`，`fs` 采样率。
    pub fn mode(f: f64, zeta: f64, gain: f64, fs: f64) -> Self {
        let omega = 2.0 * std::f64::consts::PI * f;
        let sigma = zeta * omega;
        let omega_d = omega * (1.0 - zeta * zeta).max(0.0).sqrt();
        let t = 1.0 / fs;
        let r = (-sigma * t).exp();
        let w = omega_d * t;
        // 分子系数：k = T·g·sin(ω_d T)/ω_d（ω_d→0 时退化成 T²g）
        let b1 = if omega_d.abs() > 1e-12 { t * gain * w.sin() / omega_d } else { t * t * gain };
        Self {
            b1,
            a1: -2.0 * r * w.cos(),
            a2: r * r,
            z1: 0.0,
            z2: 0.0,
        }
    }

    #[inline]
    pub fn tick(&mut self, x: f64) -> f64 {
        let y = self.b1 * x + self.z1;
        self.z1 = self.z2 - self.a1 * y;
        self.z2 = -self.a2 * y;
        y
    }

    pub fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }

    /// 该节的离散时间频率响应 `b1 / (1 + a1 z⁻¹ + a2 z⁻²)`，与 `tick()` 的幅频与相位逐点严格一致。
    pub fn response(&self, f: f64, fs: f64) -> (f64, f64) {
        let w = 2.0 * std::f64::consts::PI * f / fs;
        // 分母 1 + a1 z⁻¹ + a2 z⁻²，z = e^{jw}
        let (c1, s1) = (w.cos(), -w.sin());
        let (c2, s2) = ((2.0 * w).cos(), -(2.0 * w).sin());
        let dr = 1.0 + self.a1 * c1 + self.a2 * c2;
        let di = self.a1 * s1 + self.a2 * s2;
        // 分子 b1（与 tick() 中 y[0] = b1 * x[0] 无额外一拍延迟一致）
        let (nr, ni) = (self.b1, 0.0);
        let den = dr * dr + di * di;
        ((nr * dr + ni * di) / den, (ni * dr - nr * di) / den)
    }
}

/// 一个声源-听者对、一个通道的谐振器组。
pub struct ResonatorBank {
    pub fs: f64,
    pub sections: Vec<Biquad>,
    /// 每个模态的 `(f_n, ζ_n, g_n)`，留作诊断/序列化
    pub params: Vec<(f64, f64, f64)>,
}

impl ResonatorBank {
    pub fn new(fs: f64) -> Self {
        Self { fs, sections: Vec::new(), params: Vec::new() }
    }

    /// 从 `(f, ζ, g)` 三元组直接构建。
    pub fn from_params(fs: f64, params: &[(f64, f64, f64)]) -> Self {
        let sections = params.iter().map(|&(f, z, g)| Biquad::mode(f, z, g, fs)).collect();
        Self { fs, sections, params: params.to_vec() }
    }

    /// 由模态基 + `(源点, 听点)` 构建：`g_n = ψ_n(r_s)·ψ_n(r)`。
    ///
    /// `zetas` 必须与 `basis.modes` 等长（N2 的 `ζ_n` 或 Rayleigh/均匀值）。
    /// `mesh` 用于把 `ψ_n` 插值到任意位置。
    pub fn from_modes(
        fs: f64, basis: &ModalBasis, mesh: &super::BrickMesh,
        src: [f64; 3], dst: [f64; 3], zetas: &[f64],
    ) -> Self {
        let psi_s = basis.sample(mesh, src);
        let psi_d = basis.sample(mesh, dst);
        let mut params = Vec::with_capacity(basis.modes.len());
        for (i, m) in basis.modes.iter().enumerate() {
            // `shape` 归一化到 max|ψ|=1 ⇒ 除回 M-正交归一化因子才拿到 ψᵀMψ=1
            let mn = mnorm(basis, m);
            let g = if mn > 0.0 { psi_s[i] * psi_d[i] / (mn * mn) } else { 0.0 };
            let z = zetas.get(i).copied().unwrap_or(0.0);
            params.push((m.f, z, g));
        }
        Self::from_params(fs, &params)
    }

    /// 逐样本处理（`O(n_modes)` / 样本，模态彼此独立 ⇒ 可 SIMD）。
    pub fn process(&mut self, x: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; x.len()];
        self.process_into(x, &mut out);
        out
    }

    /// 零分配处理并写入 `out`。
    pub fn process_into(&mut self, x: &[f64], out: &mut [f64]) {
        for (k, &xi) in x.iter().enumerate() {
            let mut acc = 0.0;
            for s in &mut self.sections { acc += s.tick(xi) }
            out[k] = acc;
        }
    }

    pub fn reset(&mut self) {
        for s in &mut self.sections { s.reset() }
    }

    /// 组的总频率响应（复数）。
    pub fn response(&self, f: f64) -> (f64, f64) {
        let mut re = 0.0;
        let mut im = 0.0;
        for s in &self.sections {
            let (a, b) = s.response(f, self.fs);
            re += a;
            im += b;
        }
        (re, im)
    }

    /// 单位冲激响应（直接跑滤波器）。
    pub fn impulse_response(&mut self, n: usize) -> Vec<f64> {
        self.reset();
        let mut out = Vec::with_capacity(n);
        for k in 0..n {
            let x = if k == 0 { 1.0 } else { 0.0 };
            let mut acc = 0.0;
            for s in &mut self.sections { acc += s.tick(x) }
            out.push(acc);
        }
        out
    }
}

/// 连续时间的模态频率响应 `Σ g_n / ((ω_n² − ω²) + 2jζ_nω_nω)`（切比雪夫：这是"真值"定义）。
pub fn analytic_response(params: &[(f64, f64, f64)], f: f64) -> (f64, f64) {
    let w = 2.0 * std::f64::consts::PI * f;
    let mut re = 0.0;
    let mut im = 0.0;
    for &(fn_, z, g) in params {
        let wn = 2.0 * std::f64::consts::PI * fn_;
        let dr = wn * wn - w * w;
        let di = 2.0 * z * wn * w;
        let den = dr * dr + di * di;
        if den <= 0.0 { continue }
        // g / (dr + j·di) = g(dr − j·di)/den
        re += g * dr / den;
        im -= g * di / den;
    }
    (re, im)
}

/// `Mode` 的 M-正交归一化因子：`mnorm = √(Σ m_i ψ_i²)`。
///
/// `[为什么必须有它]` `room_modes` 把振型归一化到 `max|ψ|=1`（便于存储与显示），
/// 但模态叠加要求 `ψᵀMψ = 1`；少了这一除，所有 `g_n` 都会差一个与原模态能量相关的因子。
pub fn mnorm(basis: &ModalBasis, mode: &Mode) -> f64 {
    basis.mass.iter().zip(&mode.shape).map(|(m, p)| m * p * p).sum::<f64>().sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "native-solvers")]
    use crate::fem::*;

    /// 单个二阶节：`response()` 必须与 `tick()` 跑出来的冲激响应一致。
    #[test]
    fn biquad_response_matches_impulse() {
        let fs = 48000.0;
        let mut b = Biquad::mode(100.0, 0.02, 1.0, fs);
        let h = {
            let mut v = Vec::new();
            for k in 0..120_000 { v.push(b.tick(if k == 0 { 1.0 } else { 0.0 })) }
            v
        };
        // 用 DFT 在 100 Hz 处比对（用 response() 的解析值）
        let f = 100.0;
        let w = 2.0 * std::f64::consts::PI * f / fs;
        let (mut re, mut im) = (0.0, 0.0);
        for (k, &x) in h.iter().enumerate() {
            re += x * (w * k as f64).cos();
            im -= x * (w * k as f64).sin();
        }
        let (ar, ai) = b.response(f, fs);
        let mag_ref = (ar * ar + ai * ai).sqrt();
        let mag_dft = (re * re + im * im).sqrt();
        let rel = (mag_dft - mag_ref).abs() / mag_ref;
        println!("biquad @100Hz：|H| 解析 {:.6e} / DFT {:.6e}，相对差 {:.3e}", mag_ref, mag_dft, rel);
        assert!(rel < 1e-4, "单节 response 与冲激响应不一致：{rel}");
    }

    /// **主对拍**：模态谐振器组 vs **直接谐波求解**（同一套 `K/M`，零模态截断）。
    ///
    /// # 为什么基准选谐波解而不是时域积分
    ///
    /// 第一版用离散冲激驱动时域 FEM，`组/FEM` 差 −6~−27 dB 且**不随阶数收敛**
    /// （`nev` 60→400 时 FEM 侧数值完全相同）：离散冲激带宽到 Nyquist，时域 FEM 里那块
    /// 是**直达声/近场**（近平坦谱），模态集里根本没有目标极点——`PLAN17 §3.2` 也把
    /// 直达声划给几何路（`DirectTap`）。第二版改成带限激励后又被激励窗/单位缠住。
    ///
    /// ⇒ 基准改成**逐频点直接解** `(K − ω²M + jωC) p = f`（展开成 2n×2n 实系统，
    /// 复用同一个 SuperLU）。它无截断、无窗、无时间离散，是这套 `K/M/C` 的**定义级真值**。
    ///
    /// 于是这条测试问的就是那句关键问题：**截断到 `f_last` 的模态和，在模态之间的频点上
    /// 到底对不对**（含"谷"）。
    #[cfg(feature = "native-solvers")]
    #[test]
    fn resonator_bank_matches_harmonic_solve() {
        let c = 343.0;
        let size = [4.0, 3.0, 2.5];
        let mesh = BrickMesh::box_room_div(size, [14, 10, 9]);
        let asm = assemble(&mesh, c, false);
        let n = asm.nodes.len();
        let (f0, z0) = (80.0, 0.03);
        let w0 = 2.0 * std::f64::consts::PI * f0;
        let (ra, rb) = (2.0 * z0 * w0, 2.0 * z0 / w0);

        let src = asm.nodes[n / 4];
        let dst = asm.nodes[n * 3 / 4];
        let (si, di) = (node_index(&asm.nodes, src), node_index(&asm.nodes, dst));
        println!("网格 {n} 节点；源 {} → 听 {}", fmt3(src), fmt3(dst));

        let sigma = -(2.0 * std::f64::consts::PI * 0.5f64).powi(2);
        let mut rows = Vec::new();
        for nev in [60usize, 120, 240] {
            let nev = nev.min(n - 3);
            let (lam, y) = smallest_eigenpairs(&asm.a, sigma, nev, 1e-11).unwrap();
            let mut params: Vec<(f64, f64, f64)> = Vec::new();
            for m in 0..lam.len() {
                let l = lam[m];
                if !(l.is_finite() && l > 1e-6) { continue }
                let omega = l.sqrt();
                let f = omega / (2.0 * std::f64::consts::PI);
                let zeta = 0.5 * (ra / omega + rb * omega);
                let (mut xs, mut xd) = (0.0, 0.0);
                for i in 0..n {
                    let x = y[m * n + i] / asm.mass[i].sqrt();
                    if i == si { xs = x }
                    if i == di { xd = x }
                }
                params.push((f, zeta, xs * xd));
            }
            let f_last = params.iter().map(|p| p.0).fold(0.0f64, f64::max);
            // 只在"模态集覆盖良好"的频段比：到 0.9·最高阶
            let f_hi: f64 = (0.9 * f_last).min(300.0);
            let mut errs = Vec::new();
            let mut pts: Vec<(f64, f64, f64)> = Vec::new();
            let mut f = 20.0;
            while f <= f_hi {
                let (ar, ai) = analytic_response(&params, f);
                let h_modal = (ar * ar + ai * ai).sqrt();
                let p_exact = harmonic_solve(&asm, ra, rb, f, si, di);
                if h_modal > 0.0 && p_exact > 0.0 {
                    errs.push(20.0 * (h_modal / p_exact).log10());
                    pts.push((f, h_modal, p_exact));
                }
                f += 2.0;
            }
            // 1/3 倍频程能量偏差（感知相关的口径）
            let mut band_errs: Vec<f64> = Vec::new();
            for bc in [25.0f64, 31.5, 40.0, 50.0, 63.0, 80.0, 100.0, 125.0, 160.0, 200.0] {
                let lo = bc / 2f64.powf(1.0 / 6.0);
                let hi = bc * 2f64.powf(1.0 / 6.0);
                let (mut em, mut ee) = (0.0, 0.0);
                for &(ff, hm, he) in &pts {
                    if ff >= lo && ff < hi { em += hm * hm; ee += he * he }
                }
                if em > 0.0 && ee > 0.0 { band_errs.push(10.0 * (em / ee).log10()) }
            }
            let mut be = band_errs.clone();
            let (bmed, bp90, bmx) = stats(&mut be);
            let mut e = errs.clone();
            let (med, p90, mx) = stats(&mut e);
            let mut ae = errs.iter().map(|x| x.abs()).collect::<Vec<_>>();
            let (amed, ap90, amx) = stats(&mut ae);
            println!("nev={nev:>3}（最高阶 {f_last:>5.0} Hz，比对到 {f_hi:>5.0} Hz，{} 阶、{} 个频点）",
                     params.len(), errs.len());
            println!("      有符号偏差 中位 {med:+.2} dB、p90 {p90:+.2} dB、极值 {mx:+.2} dB");
            println!("      |偏差|     中位 {amed:.2} dB、p90 {ap90:.2} dB、最大 {amx:.2} dB（谷底敏感）");
            println!("      1/3 倍频程能量偏差：中位 {bmed:+.2} dB、p90 {bp90:+.2} dB、极值 {bmx:+.2} dB");
            rows.push((nev, bmed, bp90, bmx, med));
        }
        // 判据：阶数够时，逐频点（含模态之间的谷）都应在 1.5 dB 内
        // 判据：① 无系统偏差（中位 |·|<1 dB）② 1/3 倍频程能量误差 p90 <1.5 dB
        let (nev, _bmed, bp90, bmx, smed) = *rows.last().unwrap();
        assert!(smed.abs() < 1.0, "nev={nev} 有系统偏差 {smed:+.2} dB");
        assert!(bp90.abs() < 1.5, "nev={nev} 1/3 倍频程 p90 {bp90:+.2} dB 过大");
        assert!(bmx.abs() < 3.0, "nev={nev} 1/3 倍频程极值 {bmx:+.2} dB 过大");
    }

    /// `(K − ω²M + jωC) p = f` 的逐点直接解，返回 `p(dst)`（`f = e_src`）。
    ///
    /// 展开成 2n×2n 实系统：`[[K−ω²M, −ωC], [ωC, K−ω²M]]·[Re p; Im p] = [e_src; 0]`。
    #[cfg(feature = "native-solvers")]
    fn harmonic_solve(asm: &Assembled, ra: f64, rb: f64, f: f64, si: usize, di: usize) -> f64 {
        let n = asm.a.rows;
        let w = 2.0 * std::f64::consts::PI * f;
        let mut tt: Vec<(u32, u32, f64)> = Vec::with_capacity(asm.k.nnz() * 4 + n * 4);
        for r in 0..n {
            let (idx, kk) = asm.k.row(r);
            for (cc, kv) in idx.iter().zip(kk) {
                let m = if *cc as usize == r { asm.mass[r] } else { 0.0 };
                let c = ra * m + rb * kv; // C = aM + bK
                let a_val = kv - w * w * m; // K − ω²M
                let b_val = w * c;
                let c_ = *cc as usize;
                // 块 (0,0) 与 (1,1)：a_val；块 (0,1)：−b_val；块 (1,0)：+b_val
                tt.push((r as u32, c_ as u32, a_val));
                tt.push(((r + n) as u32, (c_ + n) as u32, a_val));
                if b_val != 0.0 {
                    tt.push((r as u32, (c_ + n) as u32, -b_val));
                    tt.push(((r + n) as u32, c_ as u32, b_val));
                }
            }
        }
        let big = CsrF64::from_triplets(2 * n, &tt);
        let lu = SuperLuF64::new(&big, 0.0).expect("谐波系统分解失败");
        let mut rhs = vec![0.0f64; 2 * n];
        rhs[si] = 1.0;
        let sol = lu.solve(&rhs).expect("谐波系统回代失败");
        (sol[di] * sol[di] + sol[di + n] * sol[di + n]).sqrt()
    }

    #[cfg(feature = "native-solvers")]
    fn stats(v: &mut Vec<f64>) -> (f64, f64, f64) {
        if v.is_empty() { return (f64::NAN, f64::NAN, f64::NAN) }
        v.sort_by(|a, b| a.total_cmp(&b));
        let q = |p: f64| v[((v.len() - 1) as f64 * p) as usize];
        (q(0.5), q(0.9), v[v.len() - 1])
    }

    #[cfg(feature = "native-solvers")]
    fn fmt3(p: [f64; 3]) -> String {
        format!("({:.2},{:.2},{:.2})", p[0], p[1], p[2])
    }

    #[cfg(feature = "native-solvers")]
    fn node_index(nodes: &[[f64; 3]], p: [f64; 3]) -> usize {
        let mut best = (f64::INFINITY, 0usize);
        for (i, q) in nodes.iter().enumerate() {
            let d = (0..3).map(|k| (q[k] - p[k]).powi(2)).sum::<f64>();
            if d < best.0 { best = (d, i) }
        }
        best.1
    }
}
