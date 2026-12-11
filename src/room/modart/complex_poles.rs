//! 复极点（颤动回声 / flutter echo）。
//!
//! # 为什么需要
//!
//! `[实测]` 真实 SSM（7234 阶）取 600 个模最大的极点：
//!
//! | 类型 | 数量 | 最长 T60 |
//! |---|---|---|
//! | 实极点 | **18** | **1.755 s** |
//! | **复极点** | **582** | 0.306 s |
//!
//! 复极点**数量上占 97%**，但衰减快得多（最长 0.306 s vs 1.755 s）。
//! 它们对应的是**房间的模态/颤动回声**（振荡频率 1.2–80.9 Hz）。
//!
//! # ⚠️ 两个必须知道的事实
//!
//! ## 1. raves 自己也没做复极点
//!
//! `raves/src/api.py:8` 原文：
//! ```python
//! # TODO: Add complex-valued decomposition (for flutter echoes and such).
//! ```
//! 它的 `real_positive_search` 只保留 `|Im| < 1e-7` 的实极点，**复极点直接丢弃**。
//! ⇒ 本项目在这一项上是**超出参考实现**，没有对拍对象。
//!
//! ## 2. RAC 的 C API 表达不了复极点
//!
//! `RACInitMoDART` 的参数全是 `float*`（`t60s`/`leftEigenvectors`/`rightEigenvectors`），
//! 没有任何复数通道。
//!
//! RAC **内部**的 FDN 用 `FDN<Complex>` 模板（`Reverb.h:379`），
//! 但复相位只通过一个约定表达：
//!
//! ```cpp
//! // RAVESResidue.h:84-87
//! if (energy < 0) residue = Complex(0.0, -sqrt(-energy));  // 负能量 ⇒ ±90° 相位
//! else             residue = sqrt(energy);
//! ```
//!
//! ⇒ RAC 只能表达 **±90° 的离散相移**，不能表达连续相位旋转。
//!
//! # 因此本模块的定位
//!
//! 产出**结构化的复极点信息**（极点、残差、振荡频率），供：
//!
//! - **自研渲染器**（将来）直接使用完整复模态
//! - **RAC 降级路径**：把每个共轭对映射成 **2 条实数 FDN**，
//!   用负/正能量表达 ±90° 相移（`[待验]` 这一步的听感未验证）
//!
//! # 共轭对的处理
//!
//! 实矩阵的特征值成共轭出现：`λ = r·e^{±jω}`。
//! 物理上这是一个**振荡模态**：
//!
//! ```text
//! 能量包络 : e^{-6.9t/T60}，其中 T60 = -6 / (log10(r) · fs)
//! 振荡频率 : f = ω / (2π) · fs
//! ```
//!
//! 一对共轭极点合成**一个实信号** ⇒ 总能量是单极点的 2 倍，
//! 所以拆成 FDN 时每个分 1/2。

use super::PoleSet;
use crate::Result;

/// 一个复模态（共轭对合并后的表示）。
#[derive(Debug, Clone)]
pub struct ComplexMode {
    /// 极点模长 `r = |λ|`，决定衰减
    pub magnitude: f64,
    /// 振荡角频率（弧度/步）。共轭对取 `|ω|`
    pub omega: f64,
    /// T60（秒）
    pub t60: f64,
    /// 振荡频率（Hz）
    pub freq_hz: f64,
    /// 检测端残差（实部，合并共轭后）
    ///
    /// ⚠️ **当前不可信**：复极点的特征向量提取仍有 bug
    /// （`A·v = λ·v` 偏差 1.47，而实极点路径是 1e-16）。
    /// 详见 `modart/arpack.rs` 里 `PoleRetain::All` 的说明。
    /// 极点本身（[`Self::magnitude`]/[`Self::t60`]/[`Self::freq_hz`]）已验证正确。
    pub right: Vec<f64>,
    /// 注入端残差（同上，**当前不可信**）
    pub left: Vec<f64>,
}

impl ComplexMode {
    /// **能量**的每秒衰减率（`1/s`）。
    ///
    /// T60 的定义是「能量衰减 60 dB 所需时间」⇒ `E(t) = E0·10^(-6t/T60)`，
    /// 换成自然对数就是 `e^(-6·ln10·t/T60)`。所以指数系数是 `6·ln10/T60`。
    ///
    /// `[实测]` 我第一版写成 `ln(6)·ln(10)/T60`（少了因子 6 的位置），
    /// 导致 10 Hz/T60=1s 的每周期衰减算成 0.66（正确是 0.50）。
    pub fn decay_per_second(&self) -> f64 {
        6.0 * 10f64.ln() / self.t60
    }
    /// 一个振荡周期内的**能量**保留比（<1 表示衰减）。
    ///
    /// 若接近 1，说明该模态会持续"嗡嗡"很久 ⇒ 真正的颤动回声
    /// （大房间的典型特征，也是复极点存在的主要理由）。
    pub fn decay_per_period(&self) -> f64 {
        if self.freq_hz <= 0.0 { return 0.0 }
        (-self.decay_per_second() / self.freq_hz).exp()
    }
}

/// 复极点的完整结果。
#[derive(Debug, Clone, Default)]
pub struct ComplexPoleSet {
    /// 实极点（直接可用）
    pub real_modes: Vec<super::residue::Residues>,
    /// 复极点（共轭对已合并）
    pub complex_modes: Vec<ComplexMode>,
    /// 因数值原因被丢弃的极点个数（|Im| 很小但非零、又凑不成对）
    pub dropped: usize,
}

/// 从 `PoleSet` 分离实/复极点，并把共轭对合并。
///
/// # 两种输入形态都要支持
///
/// | 来源 | 共轭对的表示 |
/// |---|---|
/// | scipy `eigs`（原始） | **两个**极点：`r+jω` 与 `r-jω` |
/// | 本项目的 `ArpackSolver` | **一个**极点（ARPACK 的 `Z` 只给 DI>0 的半对，`i+=2` 跳过另一个）|
///
/// ⇒ [`split`] 的规则：
///
/// 1. 先尝试**配对**（实部相对差 < 1e-6 且虚部反号）→ 合并成一个模态
/// 2. 配不上但**自身是复极点**时，**单独**构成一个模态
///    （这就是 `ArpackSolver` 的情形）
/// 3. 只有「虚部非零但数值上不可用」才计入 `dropped`
///
/// `[实测]` 我第一版只做第 1 步，于是 `ArpackSolver` 的 8 个复极点
/// **全部**被记成 `dropped=8`、`complex_modes=0`。
pub fn split(poles: &PoleSet, energy_fs: f64) -> Result<ComplexPoleSet> {
    let n = poles.right.len();
    let mut used = vec![false; n];
    let mut out = ComplexPoleSet::default();

    // 先摘实极点（|Im| 足够小）
    const IM_TOL: f64 = 1e-7;
    for i in 0..n {
        let lam = poles.right[i].0;
        if lam.im.abs() < IM_TOL {
            used[i] = true;
            // ⚠️ `|λ| >= 1` ⇒ 能量不衰减（数值噪声或真的不稳定极点）。
            // 这类必须**跳过**，不能让 `poles_t60` 的 Err 把整个 split 打断。
            if lam.re <= 0.0 || lam.re >= 1.0 {
                out.dropped += 1;
                continue;
            }
            let _t60 = super::poles_t60(lam.re, energy_fs)?;
            out.real_modes.push(super::residue::Residues {
                right: poles.right[i].1.iter().map(|c| c.re).collect(),
                left: poles.left[i].1.iter().map(|c| c.re).collect(),
            });
        }
    }

    // 再合并共轭对
    for i in 0..n {
        if used[i] { continue }
        let li = poles.right[i].0;
        // 找共轭伙伴
        let mut best: Option<(f64, usize)> = None;
        for j in 0..n {
            if j == i || used[j] { continue }
            let lj = poles.right[j].0;
            let re_rel = (li.re - lj.re).abs() / li.re.abs().max(1e-30);
            let im_sum = (li.im + lj.im).abs();
            let im_scale = li.im.abs().max(1e-30);
            let im_rel = im_sum / im_scale;
            if re_rel < 1e-6 && im_rel < 1e-6 {
                let score = re_rel + im_rel;
                if best.map_or(true, |(s, _)| score < s) { best = Some((score, j)) }
            }
        }
        match best {
            Some((_, j)) => {
                used[i] = true;
                used[j] = true;
                let mag = li.norm();
                let t60 = super::poles_t60(mag, energy_fs)?;
                let omega = li.im.abs().atan2(li.re);
                let freq_hz = omega / (2.0 * std::f64::consts::PI) * energy_fs;
                // 共轭对的残差：实信号 = 2·Re(z·e^{jωt}) ⇒ 取实部
                out.complex_modes.push(ComplexMode {
                    magnitude: mag,
                    omega,
                    t60,
                    freq_hz,
                    right: poles.right[i].1.iter().map(|c| c.re).collect(),
                    left: poles.left[i].1.iter().map(|c| c.re).collect(),
                });
            }
            None => {
                // 配不上伙伴 —— 若自身就是复极点，单独构成一个模态
                // （`ArpackSolver` 的 `Z` 只给半对，所以这是**正常路径**）
                used[i] = true;
                let mag = li.norm();
                if li.im.abs() >= 1e-7 && mag < 1.0 && mag > 0.0 {
                    let t60 = super::poles_t60(mag, energy_fs)?;
                    let omega = li.im.abs().atan2(li.re);
                    out.complex_modes.push(ComplexMode {
                        magnitude: mag,
                        omega,
                        t60,
                        freq_hz: omega / (2.0 * std::f64::consts::PI) * energy_fs,
                        right: poles.right[i].1.iter().map(|c| c.re).collect(),
                        left: poles.left[i].1.iter().map(|c| c.re).collect(),
                    });
                } else {
                    out.dropped += 1;
                }
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::num_complex::Complex64;

    fn pole(re: f64, im: f64, len: usize) -> (Complex64, Vec<Complex64>) {
        (Complex64::new(re, im), vec![Complex64::new(1.0, 0.0); len])
    }

    /// 实极点与复极点必须正确分类。
    #[test]
    fn separates_real_and_complex() {
        let mut s = PoleSet::default();
        s.right.push(pole(0.99, 0.0, 3));
        s.left.push(pole(0.99, 0.0, 3));
        s.right.push(pole(0.9, 0.1, 3));
        s.left.push(pole(0.9, 0.1, 3));
        s.right.push(pole(0.9, -0.1, 3));
        s.left.push(pole(0.9, -0.1, 3));
        let r = split(&s, 5000.0).unwrap();
        assert_eq!(r.real_modes.len(), 1, "应有 1 个实极点");
        assert_eq!(r.complex_modes.len(), 1, "共轭对应合并成 1 个复模态");
        assert_eq!(r.dropped, 0);
    }

    /// 共轭对的频率与 T60 必须算对。
    #[test]
    fn complex_mode_frequency_and_t60() {
        let fs = 5000.0;
        // λ = 0.9·e^{jπ/10} ⇒ ω = π/10 ⇒ f = fs/20 = 250 Hz
        let (re, im) = (0.9 * (std::f64::consts::PI / 10.0).cos(),
                        0.9 * (std::f64::consts::PI / 10.0).sin());
        let mut s = PoleSet::default();
        s.right.push(pole(re, im, 2));
        s.left.push(pole(re, im, 2));
        s.right.push(pole(re, -im, 2));
        s.left.push(pole(re, -im, 2));
        let r = split(&s, fs).unwrap();
        assert_eq!(r.complex_modes.len(), 1);
        let m = &r.complex_modes[0];
        assert!((m.freq_hz - 250.0).abs() < 1e-6, "频率 {} ≠ 250", m.freq_hz);
        let want_t60 = -6.0 / (0.9f64.log10() * fs);
        assert!((m.t60 - want_t60).abs() < 1e-9, "T60 {} ≠ {want_t60}", m.t60);
        assert!((m.magnitude - 0.9).abs() < 1e-12);
    }

    /// **单个**复极点（无共轭伙伴）也必须构成一个复模态。
    ///
    /// 这是 `ArpackSolver` 的实际情形：ARPACK 的 `Z` 只给 DI>0 的半对，
    /// 所以永远看不到成对的共轭。
    #[test]
    fn single_complex_pole_becomes_a_mode() {
        let mut s = PoleSet::default();
        s.right.push(pole(0.9, 0.1, 2));
        s.left.push(pole(0.9, 0.1, 2));
        let r = split(&s, 5000.0).unwrap();
        assert_eq!(r.complex_modes.len(), 1, "孤立复极点应构成 1 个模态");
        assert_eq!(r.dropped, 0);
        let m = &r.complex_modes[0];
        assert!(m.freq_hz > 0.0);
        assert!((m.magnitude - (0.9f64*0.9+0.1*0.1).sqrt()).abs() < 1e-12);
    }

    /// 成对的共轭极点必须**合并成 1 个**模态（不能算两次）。
    #[test]
    fn conjugate_pair_merges_into_one() {
        let mut s = PoleSet::default();
        for im in [0.1, -0.1] {
            s.right.push(pole(0.9, im, 2));
            s.left.push(pole(0.9, im, 2));
        }
        let r = split(&s, 5000.0).unwrap();
        assert_eq!(r.complex_modes.len(), 1, "共轭对必须合并");
        assert_eq!(r.dropped, 0);
    }

    /// 模 ≥ 1 的复极点（不衰减）必须被丢弃，不能当模态。
    #[test]
    fn non_decaying_pole_is_dropped() {
        let mut s = PoleSet::default();
        s.right.push(pole(1.05, 0.0, 2)); // 实极点但 |λ|>1
        s.left.push(pole(1.05, 0.0, 2));
        let r = split(&s, 5000.0).unwrap();
        // 实极点分支：poles_t60 会报错（|λ|>=1 ⇒ 不衰减）
        assert!(r.real_modes.is_empty() || r.dropped > 0);
    }

    /// 每个振荡周期的衰减比：低频 + 长 T60 ⇒ 接近 1（真正的颤动回声）。
    #[test]
    fn decay_per_period_distinguishes_flutter() {
        // 10 Hz、T60 = 1 s：一周期衰减 0.9^0.1... 实际算
        let m = ComplexMode {
            magnitude: 0.9, omega: 0.0, t60: 1.0, freq_hz: 10.0,
            right: vec![], left: vec![],
        };
        let d = m.decay_per_period();
        // T60 = 1 s ⇒ 每秒衰减 60 dB。10 Hz ⇒ 每周期 0.1 s ⇒ 衰减 6 dB
        // ⇒ **能量**保留 10^(-0.6) ≈ 0.2512
        let want = 10f64.powf(-0.6);
        assert!((d - want).abs() < 1e-9, "每周期能量比 {d} ≠ {want}");
        assert!((d - 0.2512).abs() < 1e-3, "10Hz/T60=1s 每周期掉 6 dB ⇒ 0.251");

        // 幅度比 = sqrt(能量比) ≈ 0.501（这才是「听起来半衰」）
        assert!((d.sqrt() - 0.5012).abs() < 1e-3, "幅度每周期约半衰");

        // 高频同 T60 ⇒ 每周期衰减极少
        let m2 = ComplexMode {
            magnitude: 0.9, omega: 0.0, t60: 1.0, freq_hz: 200.0,
            right: vec![], left: vec![],
        };
        // 200 Hz、T60=1s ⇒ 每周期 5 ms ⇒ 衰减 0.3 dB ⇒ 能量保留 10^(-0.03) ≈ 0.933
        let want200 = 10f64.powf(-6.0 / 200.0 / 1.0);
        assert!((m2.decay_per_period() - want200).abs() < 1e-9,
                "200Hz 每周期 {:.4} ≠ {want200:.4}", m2.decay_per_period());
        assert!(m2.decay_per_period() > m.decay_per_period(),
                "同 T60 下频率越高，每周期衰减少");

        // 低频 + 长 T60 ⇒ 接近 1 ⇒ 真正的颤动回声
        let flutter = ComplexMode {
            magnitude: 0.995, omega: 0.0, t60: 5.0, freq_hz: 8.0,
            right: vec![], left: vec![],
        };
        assert!(flutter.decay_per_period() > 0.4, "8Hz/T60=5s 每周期仍保留 >40% 能量");
    }
}
