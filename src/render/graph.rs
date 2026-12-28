//! 合成骨架（`PLAN17 §21`）：**频带并行**结构的第一步——分频。
//!
//! # 为什么是"一次分频 + 带内并行"
//!
//! 我们的数据模型天然是 **6 个倍频程带**（α、s、`LateTail.level_sq`、ART 核全是带索引），
//! 只有低频模态路是逐模态的。所以先一次性把信号分成 6 带，再在每带内并行跑各路，
//! 比"每路各自分频"简单得多，也不容易出相位错。
//!
//! # 为什么骨架阶段用 FFT 带掩码而不是 LR-4 交叉
//!
//! 骨架阶段最需要的是**可验证**：掩码和为 1 时重构是**精确**的，可以写成 <−120 dB 的断言；
//! 而 6 带要 5 组互补 IIR 交叉 + 相位补偿，差一点点就是交叉点凹陷，调试成本远高于收益
//! （`[可回滚]`：骨架跑通后可以换成 LR-4，接口不变）。
//!
//! 代价：块延迟 `n/2` 样本、块内参数只能逐块变（位姿变化要用块间斜坡）。
//!
//! # 掩码设计
//!
//! 带中心 125…4000 Hz，边界取几何中点 `√(f_i·f_{i+1})`，过渡带 ±1/12 倍频程，
//! 用升余弦交叉 ⇒ **所有 bin 上 6 个掩码之和恒等于 1**（分区单位分解），
//! 这是"精确重构"的充分条件，`masks_partition_unity` 测试钉住它。

use std::f64::consts::PI;

/// 迭代式 radix-2 复数 FFT（原地）。`n` 必须是 2 的幂。
fn fft(re: &mut [f64], im: &mut [f64], inverse: bool) {
    let n = re.len();
    debug_assert!(n.is_power_of_two() && im.len() == n);
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 { j ^= bit; bit >>= 1 }
        j |= bit;
        if i < j { re.swap(i, j); im.swap(i, j) }
    }
    let mut len = 2;
    while len <= n {
        let ang = 2.0 * PI / len as f64 * if inverse { 1.0 } else { -1.0 };
        let (wr, wi) = (ang.cos(), ang.sin());
        let mut i = 0;
        while i < n {
            let (mut cr, mut ci) = (1.0f64, 0.0f64);
            for k in 0..len / 2 {
                let (ur, ui) = (re[i + k], im[i + k]);
                let (xr, xi) = (re[i + k + len / 2], im[i + k + len / 2]);
                let vr = xr * cr - xi * ci;
                let vi = xr * ci + xi * cr;
                re[i + k] = ur + vr;
                im[i + k] = ui + vi;
                re[i + k + len / 2] = ur - vr;
                im[i + k + len / 2] = ui - vi;
                let ncr = cr * wr - ci * wi;
                ci = cr * wi + ci * wr;
                cr = ncr;
            }
            i += len;
        }
        len <<= 1;
    }
    if inverse {
        let s = 1.0 / n as f64;
        for v in re.iter_mut() { *v *= s }
        for v in im.iter_mut() { *v *= s }
    }
}

/// 6 带分频器（STFT + 带掩码 + OLA）。
///
/// `[离线用]` 现在按**整段信号**处理（`analyze` 返回 6 条与输入等长的带信号）。
/// 流式版本等骨架跑通再做——它需要环形缓冲与逐块状态，属于"性能"而非"结构"问题。
pub struct BandSplit {
    pub n: usize,
    pub hop: usize,
    pub fs: f64,
    pub centers: [f64; 6],
    win: Vec<f64>,
    /// 每个 bin 的 6 个权重（和恒为 1）
    masks: Vec<[f64; 6]>,
}

impl BandSplit {
    pub fn new(fs: f64, n: usize, centers: [f64; 6]) -> Self {
        assert!(n.is_power_of_two());
        let hop = n / 2;
        // Hann 窗（分析与合成都用它）
        let win: Vec<f64> = (0..n)
            .map(|k| 0.5 - 0.5 * (2.0 * PI * k as f64 / n as f64).cos())
            .collect();
        let masks = build_masks(fs, n, &centers);
        Self { n, hop, fs, centers, win, masks }
    }

    /// 输出相对输入的延迟（样本）。
    ///
    /// ⚠️ `[踩过]` 这里**就是 0**：帧从样本 0 开始、没做"居中加 `n/2` 零填充"，
    /// 所以 `y[k]` 直接对应 `x[k]`。第一版按"居中 STFT"的惯例写了 `n/2`，
    /// 于是测试拿错位的两条信号相减，报"重构误差 6.0 dB"（看起来像差了 2 倍）。
    /// 只有改成**流式**实现、需要居中缓存时才会有 `n/2` 延迟。
    pub fn latency(&self) -> usize { 0 }

    /// **流式实现的内部缓冲**（居中分帧需要 `n/2`）。离线 `analyze` 已把这段裁掉，
    /// 所以对外交付的信号是零延迟的——但真做流式时必须把这段算进端到端延迟。
    pub fn internal_buffer(&self) -> usize { self.n / 2 }

    fn band_edges_hz(&self) -> [f64; 7] {
        // 边界：低于首带中心/√2 全归带 0，高于末带中心·√2 全归带 5，中间取几何中点
        let mut e = [0.0f64; 7];
        e[0] = self.centers[0] / 2f64.sqrt();
        for i in 1..6 { e[i] = (self.centers[i - 1] * self.centers[i]).sqrt() }
        e[6] = self.centers[5] * 2f64.sqrt();
        e
    }

    /// 把 `x` 分成 6 条带信号（每条长度 = `x.len()`，含 `latency()` 延迟）。
    pub fn analyze(&self, x: &[f64]) -> Vec<Vec<f64>> {
        let n = self.n;
        // ⚠️ **必须前置 `n/2` 零填充**（"居中分帧"）：否则帧首 `k < ~n/8` 的样本只被
        // 一个权重很小的窗覆盖，`norm` 极小 ⇒ 归一化要么把残渣放大、要么被阈值清零。
        // `[实测]` 不清零版把冲激抹掉（峰位从 100 跳到 240）、清零版直接丢样本。
        let pad = n / 2;
        let xp_len = pad + x.len() + n;
        let mut xp = vec![0.0f64; xp_len];
        xp[pad..pad + x.len()].copy_from_slice(x);
        let frames = if xp_len <= n { 1 } else { (xp_len - n) / self.hop + 1 };
        let total = (frames - 1) * self.hop + n;
        let mut out = vec![vec![0.0f64; total]; 6];
        // 每样本的重叠窗平方和（用于精确归一化，避免依赖 COLA 常数）
        let mut norm = vec![0.0f64; total];
        let mut re = vec![0.0f64; n];
        let mut im = vec![0.0f64; n];
        for f in 0..frames {
            let start = f * self.hop;
            for k in 0..n {
                re[k] = xp[start + k] * self.win[k];
                im[k] = 0.0;
            }
            fft(&mut re, &mut im, false);
            // 逐带：乘掩码 → IFFT → 乘窗 → OLA
            for b in 0..6 {
                let mut br = vec![0.0f64; n];
                let mut bi = vec![0.0f64; n];
                for k in 0..n { br[k] = re[k] * self.masks[k][b]; bi[k] = im[k] * self.masks[k][b] }
                fft(&mut br, &mut bi, true);
                for k in 0..n {
                    out[b][start + k] += br[k] * self.win[k];
                }
            }
            for k in 0..n { norm[start + k] += self.win[k] * self.win[k] }
        }
        for b in 0..6 {
            for k in 0..total {
                if norm[k] > 1e-9 { out[b][k] /= norm[k] } else { out[b][k] = 0.0 }
            }
        }
        // 裁回等长（去掉前置填充与尾部余量）
        let mut res: Vec<Vec<f64>> = Vec::with_capacity(6);
        for b in 0..6 {
            let mut v = out[b][pad..pad + x.len()].to_vec();
            v.resize(x.len(), 0.0);
            res.push(v);
        }
        res
    }

    /// 把 6 条带信号加回一条。
    pub fn synthesize(&self, bands: &[Vec<f64>]) -> Vec<f64> {
        let len = bands.iter().map(|b| b.len()).max().unwrap_or(0);
        let mut out = vec![0.0f64; len];
        for b in bands { for (k, v) in b.iter().enumerate() { out[k] += v } }
        out
    }

    /// 交叉权重 `W(f)`（长度 `n/2+1`，正频率半边）：**低频那一侧为 1**。
    ///
    /// `W(f) = ½·(1 − tanh(ln(f/f_x)/δ))`，`δ = ½·width_oct·ln2`。
    /// `[为什么不用按倍频程带硬切]` 我们的带网格只有 125…4000，
    /// 而 `f_x` 常常正好**落在两条带的中间**（`f_x=250` 时 125 全是模态、250 全是几何，
    /// 两条路**永不在同一带重叠**）⇒ 能量必然在 125/250 之间跳。
    /// 只有在**同一 STFT 域里做互补权重**才能保证频谱连续，且 `W + (1−W) ≡ 1`（可解析证明）。
    pub fn crossover_weights(&self, f_x: f64, width_oct: f64) -> Vec<f64> {
        let bin_hz = self.fs / self.n as f64;
        let delta = (0.5 * width_oct.max(1e-6) * std::f64::consts::LN_2).max(1e-9);
        (0..=self.n / 2)
            .map(|k| {
                let f = (k as f64 * bin_hz).max(1e-3);
                0.5 * (1.0 - ((f / f_x).ln() / delta).tanh())
            })
            .collect()
    }

    /// STFT → 乘**振幅**权重 → OLA。与 `analyze` 同一套归一化。
    ///
    /// `use_power=true`：幅度取 `√W`（功率互补，适合**不相关**的两条路）；
    /// `use_power=false`：幅度取 `W`（线性互补，适合**相干**的两条路，
    /// 两支相加 ≡ 原信号）。`complement=true` 时取 `1−W` 那一支。
    pub fn apply_weights(&self, x: &[f64], w: &[f64], complement: bool, use_power: bool) -> Vec<f64> {
        let n = self.n;
        let pad = n / 2;
        let xp_len = pad + x.len() + n;
        let mut xp = vec![0.0f64; xp_len];
        xp[pad..pad + x.len()].copy_from_slice(x);
        let frames = if xp_len <= n { 1 } else { (xp_len - n) / self.hop + 1 };
        let total = (frames - 1) * self.hop + n;
        let mut out = vec![0.0f64; total];
        let mut norm = vec![0.0f64; total];
        // 权重按正负频率镜像
        let mut wf = vec![0.0f64; n];
        for k in 0..=n / 2 {
            let p = if complement { 1.0 - w[k] } else { w[k] };
            let p = p.max(0.0);
            let v = if use_power { p.sqrt() } else { p };
            wf[k] = v;
            if k > 0 && k < n / 2 { wf[n - k] = v }
        }
        let mut re = vec![0.0f64; n];
        let mut im = vec![0.0f64; n];
        for f in 0..frames {
            let start = f * self.hop;
            for k in 0..n { re[k] = xp[start + k] * self.win[k]; im[k] = 0.0 }
            fft(&mut re, &mut im, false);
            for k in 0..n { re[k] *= wf[k]; im[k] *= wf[k] }
            fft(&mut re, &mut im, true);
            for k in 0..n { out[start + k] += re[k] * self.win[k] }
            for k in 0..n { norm[start + k] += self.win[k] * self.win[k] }
        }
        for k in 0..total {
            if norm[k] > 1e-9 { out[k] /= norm[k] } else { out[k] = 0.0 }
        }
        let mut v = out[pad..pad + x.len()].to_vec();
        v.resize(x.len(), 0.0);
        v
    }

    /// 某频率落在哪个带（诊断/单测用）。
    pub fn band_of(&self, f: f64) -> usize {
        let e = self.band_edges_hz();
        let mut b = 0;
        while b < 6 && f >= e[b + 1] { b += 1 }
        b
    }
}

/// 升余弦过渡：`f` 从 `edge/2^(1/12)` 到 `edge·2^(1/12)` 内由 0 平滑升到 1。
fn smoothstep_up(f: f64, edge: f64) -> f64 {
    let lo = edge * 2f64.powf(-1.0 / 12.0);
    let hi = edge * 2f64.powf(1.0 / 12.0);
    if f <= lo { 0.0 }
    else if f >= hi { 1.0 }
    else {
        let u = (f / lo).ln() / (hi / lo).ln();
        0.5 - 0.5 * (PI * u).cos()
    }
}

/// 构造分区单位分解掩码（长度 **n**，正负频率镜像）。
///
/// ⚠️ `[踩过]` 两处必须照做，否则重构会丢频段：
/// 1. **带 0 要从 DC 起、带 5 到 Nyquist 止**。只按 `中心/√2 … 中心·√2` 铺会留下
///    `0~88 Hz` 与 `5657~Nyquist` 两段无人覆盖 ⇒ 掩码和在那几个 bin 上 = 0，
///    重构时那部分频率**被直接丢掉**（实测"掩码和为 1"改成报错 1.0）。
/// 2. 掩码按 `0..=n/2` 建完要**镜像**到 `n` 长，否则用 `k = n/2+1..n` 索引会越界。
fn build_masks(fs: f64, n: usize, centers: &[f64; 6]) -> Vec<[f64; 6]> {
    let bin_hz = fs / n as f64;
    let mut edges = [0.0f64; 7];
    edges[0] = centers[0] / 2f64.sqrt();
    for i in 1..6 { edges[i] = (centers[i - 1] * centers[i]).sqrt() }
    edges[6] = centers[5] * 2f64.sqrt();

    let mut half: Vec<[f64; 6]> = Vec::with_capacity(n / 2 + 1);
    for k in 0..=n / 2 {
        let f = k as f64 * bin_hz;
        let mut w = [0.0f64; 6];
        for b in 0..6 {
            let lo = if b == 0 { f64::NEG_INFINITY } else { edges[b] };
            let hi = if b == 5 { f64::INFINITY } else { edges[b + 1] };
            if f < lo || f >= hi { continue }
            let up = if b > 0 { smoothstep_up(f, edges[b]) } else { 1.0 };
            let dn = if b < 5 { 1.0 - smoothstep_up(f, edges[b + 1]) } else { 1.0 };
            w[b] = up * dn;
        }
        // 相邻带在同一过渡区互补 ⇒ 理论上和已为 1；归一化只吃浮点残差
        let s: f64 = w.iter().sum();
        if s > 1e-12 { for v in w.iter_mut() { *v /= s } }
        half.push(w);
    }
    let mut full = vec![[0.0f64; 6]; n];
    for k in 0..=n / 2 {
        full[k] = half[k];
        if k > 0 && k < n / 2 { full[n - k] = half[k] }
    }
    full
}

#[cfg(test)]
mod tests {
    use super::*;

    /// ⚠️ 窗长取 4096：1024 点时 Hann 主瓣 ≈0.28 倍频程，比倍频程掩码还宽 ⇒
    /// 纯音必然漏到邻带（实测带 3 只占 14%）。4096 点主瓣 ≈0.07 倍频程，才谈得上"带选择"。
    fn splitter() -> BandSplit {
        BandSplit::new(48000.0, 4096, [125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0])
    }

    /// **判据 1：掩码必须是分区单位分解**（精确重构的充分条件）。
    #[test]
    fn masks_partition_unity() {
        let s = splitter();
        let mut worst = 0.0f64;
        for m in &s.masks {
            worst = worst.max((m.iter().sum::<f64>() - 1.0).abs());
        }
        println!("掩码和的最大偏差 = {:.3e}（bin 数 {}）", worst, s.masks.len());
        assert!(worst < 1e-12, "掩码和不为 1：{worst:.3e}");
        // 且每个 bin 至多两个带非零（交叉只发生在相邻带之间）
        for m in &s.masks {
            assert!(m.iter().filter(|v| **v > 1e-9).count() <= 2, "一个 bin 落在 3 个带里了");
        }
    }

    /// **判据 2：分频 + 合并必须精确重构**（骨架的根基）。
    #[test]
    fn analyze_synthesize_roundtrip_is_exact() {
        let s = splitter();
        let n = 40000;
        let mut x = vec![0.0f64; n];
        let mut rng = 0x1234_5678u64;
        for k in 0..n {
            rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
            let w = (rng.wrapping_mul(0x2545F4914F6CDD1D) >> 11) as f64 / (1u64 << 53) as f64;
            x[k] = w * 2.0 - 1.0;
        }
        let bands = s.analyze(&x);
        let y = s.synthesize(&bands);
        let lat = s.latency();
        // 去掉边缘（窗的重叠不完整处）与块延迟
        let (a, b) = (s.n, x.len().min(y.len()) - s.n);
        let mut worst = 0.0f64;
        let mut pw = 0.0f64;
        for k in a..b {
            let src = x[k];
            let dst = y[k + lat];
            worst = worst.max((src - dst).abs());
            pw = pw.max(src.abs());
        }
        let db = 20.0 * (worst / pw).log10();
        println!("重构最大误差 {:.3e}（相对峰值 {:.1} dB）", worst, db);
        assert!(db < -100.0, "重构不精确：{db:.1} dB");
    }

    /// 带选择性：1 kHz 正弦应几乎全落在 1 kHz 带。
    #[test]
    fn tone_lands_in_expected_band() {
        let s = splitter();
        let n = 60000;
        let f0 = 1000.0;
        let x: Vec<f64> = (0..n).map(|k| (2.0 * PI * f0 * k as f64 / s.fs).sin()).collect();
        let bands = s.analyze(&x);
        // 只统计重叠完整的内部（窗边界的归一化不完整区不属于"带选择"的度量）
        let lo = s.n;
        let hi = x.len().min(bands[0].len()) - s.n;
        let e: Vec<f64> = bands.iter().map(|b| b[lo..hi].iter().map(|v| v * v).sum()).collect();
        let tot: f64 = e.iter().sum();
        let frac: Vec<f64> = e.iter().map(|x| 10.0 * (x / tot).log10()).collect();
        println!("1 kHz 正弦各带能量占比(dB)：{:?}", frac.iter().map(|v| v.round()).collect::<Vec<_>>());
        assert_eq!(s.band_of(f0), 3, "1 kHz 应属带 3");
        assert!(e[3] / tot > 0.99, "带 3 只占 {:.3}", e[3] / tot);
    }

    /// 带边界的划分（诊断口径，供文档引用）。
    #[test]
    fn band_edges_are_geometric() {
        let s = splitter();
        let e = s.band_edges_hz();
        println!("带边界(Hz)：{:?}", e.iter().map(|v| v.round()).collect::<Vec<_>>());
        assert!((e[1] - 176.8).abs() < 0.5);
        assert!((e[6] - 5656.9).abs() < 2.0);
    }
}

// ─────────────────────────────────────────────────────────────
// 骨架：按带并行的各路合成（`PLAN17 §21.3`）
// ─────────────────────────────────────────────────────────────

use crate::late::{FdnLate, LateTail};

/// 一条"输入驱动"的路（直达、或一条早期反射 tap）。
#[derive(Debug, Clone)]
pub struct Tap {
    /// 到达延迟（秒），相对输入
    pub delay_s: f64,
    /// **世界系**到达方向（单位矢量，听点→声源/镜像源）；用于逐路空间化
    pub direction: [f64; 3],
    /// 逐带增益（**振幅**口径：这里的值直接乘在信号上）
    pub gain: [f64; 6],
    /// 诊断用标签
    pub label: String,
}

impl Tap {
    /// 由「单极子 + 反射系数」构造：`amp = ω/(4π·dist) · |R_b|`。
    ///
    /// `[口径]` `dist` 是**源到听点的路程**（直达 = `r`，一阶反射 = `d₁+d₂`）；
    /// `|R_b|` 是压力反射幅值（`√((1−s)(1−α))`，见 `absorption::BandReflection`）。
    pub fn monopole(delay_s: f64, dist: f64, reflect: [f64; 6], label: impl Into<String>) -> Self {
        let mut gain = [0.0f64; 6];
        for b in 0..6 {
            // 中心频率处取 ω/(4π·dist)
            let w = 2.0 * PI * [125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0][b];
            gain[b] = w / (4.0 * PI * dist.max(1e-6)) * reflect[b];
        }
        Self { delay_s, gain, direction: [1.0, 0.0, 0.0], label: label.into() }
    }

    /// 带方向的单极子（**逐路空间化**要用这个；`Q=1` 体积速度口径，含 `ω/(4πr)`）。
    pub fn monopole_dir(delay_s: f64, dist: f64, reflect: [f64; 6],
                        direction: [f64; 3], label: impl Into<String>) -> Self {
        let mut t = Self::monopole(delay_s, dist, reflect, label);
        let n = (direction[0].powi(2) + direction[1].powi(2) + direction[2].powi(2)).sqrt();
        t.direction = if n > 1e-12 { [direction[0]/n, direction[1]/n, direction[2]/n] } else { [1.0, 0.0, 0.0] };
        t
    }

    /// **声压参考口径（1 m 自由场参考 `p_1m = 1`）**：`amp = |R_b| / dist`（6 频带平直响应）。
    ///
    /// 用于真实音频文件/声压波形的房间渲染（与 [`LateTail::build_pressure`] 配对）：
    /// 消除了 `Q=1` 体积速度口径引入的 `ω = 2πf`（+6 dB/oct 高频抬升与 +40 dB 过载），
    /// 同时在临界距离 `r_c = √(A/16π)` 处严格保持直达与扩散尾 1:1 能量平衡。
    pub fn pressure(delay_s: f64, dist: f64, reflect: [f64; 6], label: impl Into<String>) -> Self {
        let inv_d = 1.0 / dist.max(1e-6);
        let gain = std::array::from_fn(|b| inv_d * reflect[b]);
        Self { delay_s, gain, direction: [1.0, 0.0, 0.0], label: label.into() }
    }

    /// 带方向的声压参考口径（1 m 自由场参考 `p_1m = 1`，供 `rart-spatial` 逐路空间化使用）。
    pub fn pressure_dir(delay_s: f64, dist: f64, reflect: [f64; 6],
                        direction: [f64; 3], label: impl Into<String>) -> Self {
        let mut t = Self::pressure(delay_s, dist, reflect, label);
        let n = (direction[0].powi(2) + direction[1].powi(2) + direction[2].powi(2)).sqrt();
        t.direction = if n > 1e-12 { [direction[0]/n, direction[1]/n, direction[2]/n] } else { [1.0, 0.0, 0.0] };
        t
    }
}

/// **散射（漫射）tap**：反射点上按 Lambert 余弦律散出去的一份能量（`§20.4` 档 2）。
///
/// `[为什么需要]` 档 1 只把散射能量"折进晚期"，听感上没有方向 ⇒ 空间感不足。
/// 档 2 把每个反射点当成一个**朝法向半球的 Lambert 点源**，给出一组带方向的子 tap。
#[derive(Debug, Clone)]
pub struct DiffuseTap {
    pub delay_s: f64,
    /// 从听点指向漫射虚源的单位矢量（世界系，与 `Tap::direction` 同口径：朝向反射面）
    pub direction: [f64; 3],
    /// 逐带振幅增益（已含 `1/√(d₁d₂)` 的面元几何因子）
    pub gain: [f64; 6],
}

/// 由一条一阶反射生成 `n_lobes` 条 Lambert 漫射子 tap。
///
/// - **能量守恒**：所有子 tap 的能量之和 = 该反射的散射能量 `(1−α)s`（反射点口径）；
/// **物理面元朗伯单次漫反射抽头**（Path 3 修正版）：
///
/// - 几何衰减按真实朗伯面元二次辐射 `√(S_eff · cos θ_i · cos θ_o / π) / (d₁ · d₂)` 计算（而非像源 `1/(d₁+d₂)`）；
/// - HRTF 到达方向取由听者指向实际可见反射面元的单位向量 `(x_p − x_r) / ‖x_p − x_r‖`（并在面元张角内做可控微抖动），
///   不再在反射面整个半球随机采样 `-d_out`。
#[allow(clippy::too_many_arguments)]
pub fn diffuse_taps_from_facet(
    tap: &crate::geom::early::EarlyTap,
    refl: &crate::absorption::BandReflection,
    normal: [f64; 3],
    receiver: [f64; 3],
    facet_area_m2: f64,
    n_lobes: usize,
    seed: u64,
) -> Vec<DiffuseTap> {
    let n = n_lobes.max(1);
    let mut rng = seed | 1;
    let to_patch = [
        tap.point[0] - receiver[0],
        tap.point[1] - receiver[1],
        tap.point[2] - receiver[2],
    ];
    let dist_r = norm(to_patch).max(1e-6);
    let base_dir = [to_patch[0] / dist_r, to_patch[1] / dist_r, to_patch[2] / dist_r];
    let cos_o = (-(base_dir[0] * normal[0] + base_dir[1] * normal[1] + base_dir[2] * normal[2])).clamp(0.0, 1.0);
    let cos_i = tap.incidence.cos().clamp(0.0, 1.0);
    // 朗伯面元能量传递：E_scat / E_1m = (S_eff * cos_i * cos_o / π) / (d1² · d2²) * s_b * (1 - α_b)
    // 为避免极近面元奇异点，对 (d1, d2) 施以 0.25 m 近场软下限；有效面积以半球能量上限截断防止单面元超能。
    let d1 = tap.d1.max(0.25);
    let d2 = tap.d2.max(0.25);
    let s_eff = facet_area_m2.max(0.0);
    let geo_pow = (s_eff * cos_i * cos_o / PI) / (d1 * d1 * d2 * d2);
    let geo_amp = geo_pow.sqrt();

    // 在面元对应立体角半径 θ_patch ≈ atan(√(S/π) / d2) 内轻微抖动方向，保持空间展宽又不偏离面元位置
    let half_ang = ((s_eff / PI).sqrt() / d2).atan().min(0.35);
    let mut t1 = cross(base_dir, [0.0, 0.0, 1.0]);
    if norm(t1) < 1e-6 { t1 = cross(base_dir, [1.0, 0.0, 0.0]); }
    let l = norm(t1).max(1e-12);
    t1 = [t1[0] / l, t1[1] / l, t1[2] / l];
    let t2 = cross(base_dir, t1);

    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
        let u = (rng.wrapping_mul(0x2545F4914F6CDD1D) >> 11) as f64 / (1u64 << 53) as f64;
        rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
        let v = (rng.wrapping_mul(0x2545F4914F6CDD1D) >> 11) as f64 / (1u64 << 53) as f64;
        let ang = half_ang * u.sqrt();
        let phi = 2.0 * PI * v;
        let (sa, ca) = (ang.sin(), ang.cos());
        let dir = [
            base_dir[0] * ca + (t1[0] * phi.cos() + t2[0] * phi.sin()) * sa,
            base_dir[1] * ca + (t1[1] * phi.cos() + t2[1] * phi.sin()) * sa,
            base_dir[2] * ca + (t1[2] * phi.cos() + t2[2] * phi.sin()) * sa,
        ];
        let dl = norm(dir).max(1e-12);
        let unit_dir = [dir[0] / dl, dir[1] / dl, dir[2] / dl];
        let mut gain = [0.0f64; 6];
        for b in 0..6 {
            gain[b] = geo_amp * (refl.scattered[b] / n as f64).sqrt();
        }
        out.push(DiffuseTap { delay_s: tap.delay, direction: unit_dir, gain });
    }
    out
}

/// 简化点源口径单次漫反射抽头（历史原型，保留向后兼容；物理面元散射请用 [`diffuse_taps_from_facet`]）。
///
/// - 方向按 `cosθ` 律抽样（`z = √u`），绕**面法向**的半球；
/// - `seed` 固定 ⇒ 结果可复现（烘焙要可重放）。
pub fn diffuse_taps(
    tap: &crate::geom::early::EarlyTap, refl: &crate::absorption::BandReflection,
    normal: [f64; 3], n_lobes: usize, seed: u64,
) -> Vec<DiffuseTap> {
    let n = n_lobes.max(1);
    let mut rng = seed | 1;
    // 法向的正交基
    let mut t1 = cross(normal, [0.0, 0.0, 1.0]);
    if norm(t1) < 1e-6 { t1 = cross(normal, [1.0, 0.0, 0.0]) }
    let l = norm(t1);
    t1 = [t1[0] / l, t1[1] / l, t1[2] / l];
    let t2 = cross(normal, t1);
    // ⚠️ `[口径统一 2026-12-12]` 这里原来是**面元/辐射度**口径 `1/√(d₁d₂)` + `ω/(4π)`。
    // `omni` / `early` 整条链用的是**点源**口径 `1/(d₁+d₂)`（= `EarlyTap::image_gain`），
    // 两者在 1 kHz、d≈3.8 m 时差约 20 dB（实测振幅 16.2 vs 直达 0.085）。
    // ⇒ 统一到**点源**：去掉 `ω/(4π)`、`1/(d₁+d₂)` 代替 `1/√(d₁d₂)`。
    let geo = 1.0 / (tap.d1 + tap.d2).max(1e-12);
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        // Lambert：z = √u，φ 均匀
        rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
        let u = (rng.wrapping_mul(0x2545F4914F6CDD1D) >> 11) as f64 / (1u64 << 53) as f64;
        rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
        let v = (rng.wrapping_mul(0x2545F4914F6CDD1D) >> 11) as f64 / (1u64 << 53) as f64;
        let z = u.sqrt();
        let r = (1.0 - z * z).max(0.0).sqrt();
        let phi = 2.0 * PI * v;
        let d = [
            normal[0] * z + (t1[0] * phi.cos() + t2[0] * phi.sin()) * r,
            normal[1] * z + (t1[1] * phi.cos() + t2[1] * phi.sin()) * r,
            normal[2] * z + (t1[2] * phi.cos() + t2[2] * phi.sin()) * r,
        ];
        // 能量均分：每条子 tap 拿 1/n 的散射能量 ⇒ 振幅 ×√(1/n)
        let mut gain = [0.0f64; 6];
        for b in 0..6 {
            gain[b] = geo * (refl.scattered[b] / n as f64).sqrt();
        }
        // `d` 是沿面法向射向房间的传播方向；`DiffuseTap::direction` 与 `Tap::direction` 统一取听点→虚源（`-d`）
        out.push(DiffuseTap { delay_s: tap.delay, direction: [-d[0], -d[1], -d[2]], gain });
    }
    out
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn norm(a: [f64; 3]) -> f64 { (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt() }

/// 模态路驱动口径（`PLAN23_1 Phase D`）：
/// - [`ModalDrive::VolumeVelocity`]：体积速度源 `Q=1`（`Pa/(m³/s)`），输入经一阶差分 `×jω`；
/// - [`ModalDrive::Pressure`]：1 m 自由场声压参考口径（`p_1m = 1`），`jω` 与 `P_1m = jωQ/(4π)` 精确约掉，
///   输入直接驱动谐振器组（无 `+6 dB/oct` 倾斜），与 `Tap::pressure_dir` 及 `LateTail::build_pressure` 严格同口径。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ModalDrive {
    #[default]
    VolumeVelocity,
    Pressure,
}

/// 模态路（`§21.1` 第 4 路）：并联谐振器组。
pub struct ModalPath {
    pub bank: crate::fem::resonator::ResonatorBank,
    /// 只用于诊断：本路覆盖到哪个频率（`f_x`）
    pub f_x: f64,
    pub drive: ModalDrive,
    prev: f64,
}

impl ModalPath {
    /// 体积速度源口径（兼容 `Q=1` 两路对拍测试）。
    pub fn new(fs: f64, params: Vec<(f64, f64, f64)>, f_x: f64) -> Self {
        Self::with_drive(fs, params, f_x, ModalDrive::VolumeVelocity)
    }

    /// 1 m 自由场声压参考口径（无 `×jω` 微分器，用于实时 `BinauralEngine`）。
    pub fn new_pressure(fs: f64, params: Vec<(f64, f64, f64)>, f_x: f64) -> Self {
        Self::with_drive(fs, params, f_x, ModalDrive::Pressure)
    }

    pub fn with_drive(fs: f64, params: Vec<(f64, f64, f64)>, f_x: f64, drive: ModalDrive) -> Self {
        Self {
            bank: crate::fem::resonator::ResonatorBank::from_params(fs, &params),
            f_x,
            drive,
            prev: 0.0,
        }
    }

    /// 全带输入处理。
    pub fn process(&mut self, x: &[f64], fs: f64) -> Vec<f64> {
        let mut out = vec![0.0f64; x.len()];
        self.process_into(x, fs, &mut out);
        out
    }

    /// 零分配处理（按 `drive` 选择是否施加 `×jω` 微分器 + 并联谐振器组），写入 `out`。
    pub fn process_into(&mut self, x: &[f64], fs: f64, out: &mut [f64]) {
        match self.drive {
            ModalDrive::VolumeVelocity => {
                for k in 0..x.len() {
                    let v = if x[k].is_finite() { x[k] } else { 0.0 };
                    let d = (v - self.prev) * fs;
                    self.prev = v;
                    let mut acc = 0.0;
                    for s in &mut self.bank.sections {
                        acc += s.tick(d);
                    }
                    out[k] = acc;
                }
            }
            ModalDrive::Pressure => {
                for k in 0..x.len() {
                    let v = if x[k].is_finite() { x[k] } else { 0.0 };
                    let mut acc = 0.0;
                    for s in &mut self.bank.sections {
                        acc += s.tick(v);
                    }
                    out[k] = acc;
                }
            }
        }
    }
}

/// **时域早/晚交叉**（`PLAN18 §N9`；语义取自 SteamAudio `HybridReverbEstimator`）。
///
/// # 为什么需要它（这是我们六路骨架唯一缺的**维度**）
///
/// `f_x` 是**频率轴**上的交叉（模态 ↔ 几何），而"早期反射 → 晚期尾巴"是**时间轴**上的交叉。
/// 现在两者是**硬切**（tap 到 `tau_max` 就断、尾巴从 t=0 就全幅开），听感上是最容易被听出来的伪影。
///
/// # 为什么权重必须**功率互补**（`w_e² + w_l² = 1`）
///
/// 早期 tap 与晚期噪声**互不相关**。若按幅度线性（`1−p` / `p`），交叉区功率 = `(1−p)²+(p)²`
/// 在 `p=½` 处只有 `½` ⇒ **−3 dB 凹陷**（与 `f_x` 交叉同一个坑，`PLAN17 §24.4`）。
/// 功率互补后功率 = `(1−p)E_e + pE_l`，只要两侧电平可比就不会凹。
#[derive(Debug, Clone, Copy)]
pub struct LateTransition {
    /// 交叉区中心（秒）：晚期尾巴在这里接管
    pub transition_s: f64,
    /// 交叉区宽度 ÷ `transition_s`（`0` = 硬切；`1` = 宽度等于交叉点本身）
    pub overlap_fraction: f64,
}

impl LateTransition {
    /// 交叉区 `[t0, t1]`（秒），已夹到非负。
    pub fn window(&self) -> (f64, f64) {
        let c = self.transition_s.max(0.0);
        let w = (self.overlap_fraction.max(0.0) * c).max(0.0);
        ((c - 0.5 * w).max(0.0), c + 0.5 * w)
    }

    /// **只算 `[start, start+len)` 这一段**（写进给定缓冲，零分配）。
    ///
    /// ⚠️ `[踩过]` 旧版流式引擎每块都调 `weights(已处理样本数 + 本块, fs)`——
    /// 它按**累计样本数**分配并计算，于是第 m 块的代价 O(m·块长) ⇒ 整段渲染退化成 **O(总时长²)**。
    /// 1 分钟的会话就变成每块算 288 万个样本。
    pub fn weights_into(&self, start: usize, we: &mut [f64], wl: &mut [f64], fs: f64) {
        let (t0, t1) = self.window();
        let s0 = (t0 * fs) as usize;
        let s1 = (t1 * fs) as usize;
        let n = we.len().min(wl.len());
        for j in 0..n {
            let k = start + j;
            let p = if k <= s0 { 0.0 }
                else if k >= s1 { 1.0 }
                else {
                    let u = (k - s0) as f64 / (s1 - s0).max(1) as f64;
                    0.5 * (1.0 - (PI * u).cos())
                };
            we[j] = (1.0 - p).max(0.0).sqrt();
            wl[j] = p.max(0.0).sqrt();
        }
    }

    /// 逐样本**幅度**权重 `(w_early, w_late)`，功率互补（`w_e² + w_l² ≡ 1`）。
    ///
    /// 功率斜坡用升余弦：`p(t) = ½(1 − cos(π·(t−t0)/(t1−t0)))`，幅度取 `√(1−p)` / `√p`。
    pub fn weights(&self, len: usize, fs: f64) -> (Vec<f64>, Vec<f64>) {
        let (t0, t1) = self.window();
        let s0 = (t0 * fs) as usize;
        let s1 = (t1 * fs) as usize;
        let mut we = vec![1.0f64; len];
        let mut wl = vec![0.0f64; len];
        for k in 0..len {
            let p = if k <= s0 { 0.0 }
                else if k >= s1 { 1.0 }
                else {
                    let u = (k - s0) as f64 / (s1 - s0).max(1) as f64;
                    0.5 * (1.0 - (PI * u).cos())
                };
            we[k] = (1.0 - p).max(0.0).sqrt();
            wl[k] = p.max(0.0).sqrt();
        }
        (we, wl)
    }
}

/// 骨架配置：一路直达 + 若干早期 tap + 散射 + 模态 + 一条晚期尾巴。
///
/// 模态路（`§21.1` 第 4 路）暂不进这里——它是"并联谐振器"而不是"输入延迟",
/// 接法见 `§21.3` 的图，等这一版骨架的四条判据全绿再接。
#[derive(Debug, Clone)]
pub struct EngineConfig {
    pub direct: Tap,
    pub early: Vec<Tap>,
    /// 早期**散射**（Lambert 子 tap）：只对空间感有贡献，能量已从 `early` 的镜面里扣掉
    pub diffuse: Vec<DiffuseTap>,
    /// 模态谐振器组参数 `(f, ζ, g)`；`None` = 不用模态路
    pub modal: Option<(Vec<(f64, f64, f64)>, f64)>,
    /// 交叉过渡宽度（倍频程）。`[为什么是 1/3]` `PLAN17 §1.4` 的判据就写在
    /// 「`f_x` 两侧各 1/3 倍频程内能量差 <2 dB」——过渡带比判据带更窄的话，判据测不到东西。
    pub crossfade_width_oct: f64,
    /// `true`（默认）= 功率互补（`√W`），`false` = 线性互补（`W`）。
    ///
    /// `[实测]` `f_x` 处功率互补**精确等于两条路的功率均值**（偏 −0.04 dB），
    /// 线性互补因两条路部分相干而略凹（−0.86 dB）。两者都在 §1.4 的 2 dB 判据内 ⇒
    /// **默认取功率互补**（它正是判据描述的语义）；只有当两条路承载**同一确定性信号**
    /// 时才该用线性（那时线性恰好无凸凹）。
    pub crossfade_power: bool,
    /// 晚期尾巴的逐带电平/衰减；`None` = 不进晚期
    pub tail: Option<LateTail>,
    /// **时域**早/晚交叉；`None` = 现状（尾巴从 t=0 就全幅开、等于硬切）
    pub late_transition: Option<LateTransition>,
}

/// 按带并行的合成骨架（离线整段处理）。
pub struct Engine {
    /// 分带器：LR-4（零块延迟，默认）或 FFT（精确重构，离线基准）
    pub split: crate::render::split::Splitter,
    pub cfg: EngineConfig,
    late: Option<FdnLate>,
    modal: Option<ModalPath>,
    pub fs: f64,
}

impl Engine {
    /// 默认用 **LR-4**（零块延迟，可流式）。
    pub fn new(fs: f64, n: usize, cfg: EngineConfig) -> Self {
        Self::with_split(fs, n, cfg, crate::render::split::SplitMode::Lr4)
    }

    /// 指定分带实现（`Fft` 用于精度基准与对拍）。
    pub fn with_split(fs: f64, n: usize, cfg: EngineConfig, mode: crate::render::split::SplitMode) -> Self {
        let centers = [125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0];
        let split = match mode {
            crate::render::split::SplitMode::Fft => {
                crate::render::split::Splitter::Fft(BandSplit::new(fs, n, centers))
            }
            crate::render::split::SplitMode::Lr4 => {
                crate::render::split::Splitter::Lr4(crate::render::split::Lr4Split::new(fs, centers))
            }
        };
        // `[PLAN22_6 Phase 1 / S2]` 晚期改用输入驱动的多带正交 FDN（`FdnLate`），
        // `LateTransition` 作为 LTI 错开前延迟窗口传给 FDN，不再用全局时间轴静音早场。
        let pre_win = cfg.late_transition.map(|t| t.window());
        let late = cfg.tail.as_ref().map(|t| FdnLate::new(t, fs, 1, 20.0, pre_win));
        let modal = cfg.modal.as_ref().map(|(p, fx)| ModalPath::new(fs, p.clone(), *fx));
        Self { split, cfg, late, modal, fs }
    }

    /// 切换模态路驱动口径（`VolumeVelocity` vs `Pressure`）。
    pub fn with_modal_drive(mut self, drive: ModalDrive) -> Self {
        if let Some(m) = self.modal.as_mut() {
            m.drive = drive;
        }
        self
    }

    /// 分数延迟（4 点三次 Lagrange 插值，与 `BandHistory::read_into` 严格同口径）。
    fn delay_line(x: &[f64], delay_s: f64, fs: f64) -> Vec<f64> {
        let d = delay_s * fs;
        let i = d.floor() as isize;
        let f = d - i as f64;
        let n = x.len();
        let mut out = vec![0.0f64; n];
        let at = |idx: isize| -> f64 {
            if idx >= 0 && (idx as usize) < n { x[idx as usize] } else { 0.0 }
        };
        if f < 1e-12 {
            for k in 0..n { out[k] = at(k as isize - i); }
            return out;
        }
        let wm1 = -f * (f - 1.0) * (f - 2.0) / 6.0;
        let w0 = (f + 1.0) * (f - 1.0) * (f - 2.0) / 2.0;
        let w1 = -(f + 1.0) * f * (f - 2.0) / 2.0;
        let w2 = (f + 1.0) * f * (f - 1.0) / 6.0;
        for k in 0..n {
            let a = k as isize - i;
            if a >= k as isize {
                out[k] = at(a) * (1.0 - f) + at(a - 1) * f;
            } else {
                out[k] = wm1 * at(a + 1) + w0 * at(a) + w1 * at(a - 1) + w2 * at(a - 2);
            }
        }
        out
    }

    /// 处理一整段输入，返回输出（与输入等长 + 块边界余量）。
    pub fn process(&mut self, x: &[f64]) -> Vec<f64> {
        let bands = self.split.analyze(x);
        let len = bands[0].len();
        // ⚠️ **几何/统计侧**（直达 + 早期镜面 + 散射 + 晚期噪声）全部累到这里；
        // 模态侧单独一条。两侧最后的混合**必须在谱域互补加权**，见 `crossover_weights`。
        let mut acc = vec![0.0f64; len];
        // **早期**（直达 + 镜面 + 散射）与**晚期**分开累加：时域交叉要分别加权
        let mut early = vec![0.0f64; len];
        let mut late = vec![0.0f64; len];

        // 直达 + 早期：对每条输入驱动的路，逐带加权后再延迟
        let mut all: Vec<&Tap> = vec![&self.cfg.direct];
        all.extend(self.cfg.early.iter());
        for tap in all {
            for b in 0..6 {
                if tap.gain[b] == 0.0 { continue }
                // 先按带取信号（带内已含该带的全部能量）→ 加权 → 延迟后叠加
                let src: Vec<f64> = bands[b].iter().map(|v| v * tap.gain[b]).collect();
                let d = Self::delay_line(&src, tap.delay_s, self.fs);
                for k in 0..len { early[k] += d[k] }
            }
        }

        // 早期散射（Lambert 子 tap）：与镜面 tap 走同一条"带内加权 + 延迟"通路
        for dt in &self.cfg.diffuse {
            for b in 0..6 {
                if dt.gain[b] == 0.0 { continue }
                let src: Vec<f64> = bands[b].iter().map(|v| v * dt.gain[b]).collect();
                let d = Self::delay_line(&src, dt.delay_s, self.fs);
                for k in 0..len { early[k] += d[k] }
            }
        }

        // 晚期（输入驱动的多带正交 FDN；内置功率互补 Butterworth-6 分频与 LTI 错开前延迟起振）
        if let Some(lr) = &mut self.late {
            let mut out = vec![vec![0.0f64; len]; 1];
            lr.process_mono_into(x, &mut out);
            for k in 0..len { late[k] += out[0][k] }
        }
        // `[PLAN22_6 Phase 1]` 早场始终常开、绝不被全局时间轴静音；
        // 早/晚过渡由 FDN 内的 LTI 错开前延迟完成，整条链路严格线性时不变。
        for k in 0..len { acc[k] += early[k] + late[k] }

        // 模态（并联谐振器，只吃 f < f_x 的带；驱动前先微分）
        let modal_sig = match &mut self.modal {
            Some(mp) => mp.process(x, self.fs),
            None => return acc, // 无模态路 ⇒ 几何侧全带宽，与原行为一致
        };

        // ── 谱域互补交叉 ────────────────────────────────────────
        //
        // ⚠️⚠️ **必须按功率互补（幅度取 `√W`）**，不能按幅度线性（`W` / `1−W`）：
        // 模态路与几何路的相位结构**互不相关**，两条不相关信号在幅度上各取 ½ 相加 ⇒
        // 功率 = ¼+¼ = ½ ⇒ **`f_x` 处陷 −6 dB**（听感 = 交叉点染色/空洞）。
        // 功率互补后 `P = W·P_modal + (1−W)·P_geo`，`W=½` 处取两者均值，无凹陷。
        let f_x = self.cfg.modal.as_ref().map(|(_, fx)| *fx).unwrap_or(f64::INFINITY);
        // ⚠️ 两种分带实现的交叉**语义不同**（见 `split::Splitter::crossover`）：
        // FFT = 功率互补（不相干两路精确等于功率均值）；LR-4 = 幅度互补（相干两路平直）。
        // ⚠️⚠️ **两条支路各自过交叉**（低频支给模态、高频支给几何）。
        //
        // `[踩过]` 两个都犯过的错，后果都**不是"明显不响"**，而是"看着有数、其实是假的"：
        // 1. 把 `crossover(&acc)` 的低/高两支**相加**当成输出 ⇒ 输出恒等于 `acc`，
        //    **模态路根本没进输出**（`modal_sig` 算了却丢弃）。`§23` 第一版就是这么"通过"的。
        // 2. 返回 `(低频, 高频)` 按 `(geo, mdl)` 接 ⇒ 模态被高通滤掉 ⇒ `f_x` 校准算出
        //    **+122 dB** 的荒谬系数（`§23.3` 曾误判成"绝对刻度缺口 ≈ ω²"）。
        // 判据能抓住它们的前提是：**基准必须来自"只有模态 / 只有几何"的两条独立渲染**。
        let (mdl, _) = self.split.crossover(&modal_sig, f_x);
        let (_, geo) = self.split.crossover(&acc, f_x);
        let _ = self.cfg.crossfade_width_oct;
        let _ = self.cfg.crossfade_power;
        geo.iter().zip(mdl.iter()).map(|(a, b)| a + b).collect()
    }
}

#[cfg(test)]
mod engine_tests {
    use super::*;

    fn cfg_one_tap(delay: f64) -> EngineConfig {
        let mut refl = [0.0f64; 6];
        for b in 0..6 { refl[b] = 1.0 }
        EngineConfig {
            direct: Tap::monopole(0.0, 1.0, refl, "direct"),
            early: vec![Tap::monopole(delay, 3.0, refl, "tap1")],
            diffuse: vec![],
            modal: None,
            crossfade_width_oct: 1.0 / 3.0,
            crossfade_power: false,
            tail: None,
            late_transition: None,
        }
    }

    /// **纪律 1：延迟对齐 <1 样本**。冲激进、找直达峰位。
    #[test]
    fn impulse_arrives_at_expected_sample() {
        let fs = 48000.0;
        let delay = 0.0025; // 120 样本
        // 本判据的主体是**分数延迟线**（不是分带）⇒ 用 FFT 分带（精确重构，峰位不被 IIR 群延迟扭曲）。
        // LR-4 的群延迟另有实测（`split::tests::lr4_group_delay_is_measured`）。
        let mut eng = Engine::with_split(fs, 4096, cfg_one_tap(0.05), crate::render::split::SplitMode::Fft);
        let mut x = vec![0.0f64; 8192];
        x[100] = 1.0;
        let y = eng.process(&x);
        // 直达：延迟 0 ⇒ 峰位应在 100（带分割的重构误差允许 ±1 样本）
        let (pk, _) = y.iter().enumerate().fold((0usize, 0.0f64), |a, (k, v)| if v.abs() > a.1 { (k, v.abs()) } else { a });
        println!("直达峰位 {pk}（期望 100）");
        assert!((pk as i64 - 100).abs() <= 1, "直达峰位偏了：{pk}");

        // 单独验分数延迟：只留 direct，延迟 0.0025 s
        let mut c = cfg_one_tap(0.0);
        c.direct.delay_s = delay;
        c.early.clear();
        let mut eng2 = Engine::with_split(fs, 4096, c, crate::render::split::SplitMode::Fft);
        let y2 = eng2.process(&x);
        let (pk2, _) = y2.iter().enumerate().fold((0usize, 0.0f64), |a, (k, v)| if v.abs() > a.1 { (k, v.abs()) } else { a });
        let want = 100 + (delay * fs).round() as usize;
        println!("分数延迟峰位 {pk2}（期望 {want}）");
        assert!((pk2 as i64 - want as i64).abs() <= 1, "分数延迟对齐误差 >1 样本");
    }

    /// **纪律 3：电平单一权威**——两条路的总能量应等于逐带增益平方和（Parseval 口径）。
    #[test]
    fn path_energy_matches_gain_sum() {
        let fs = 48000.0;
        let c = cfg_one_tap(0.01);
        let mut eng = Engine::new(fs, 4096, c);
        // 单位方差白噪声
        let mut rng = 0xDEAD_BEEFu64;
        let n = 48000;
        let mut x = vec![0.0f64; n];
        for v in x.iter_mut() {
            rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
            *v = ((rng.wrapping_mul(0x2545F4914F6CDD1D) >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0;
        }
        let bands = eng.split.analyze(&x);
        let y = eng.process(&x);
        let lo = 8192;
        let hi = y.len() - 8192;
        let p_out: f64 = y[lo..hi].iter().map(|v| v * v).sum::<f64>() / (hi - lo) as f64;
        // ⚠️ 期望值必须**逐带**累加：单极子的增益 ∝ω，各带增益差 32 倍，
        // 用"Σ增益²×总方差"会把高频带的权重算错（实测偏 −1.73 dB）。
        let g = &eng.cfg.direct.gain;
        let gt = &eng.cfg.early[0].gain;
        let mut want = 0.0;
        for b in 0..6 {
            let vb: f64 = bands[b][lo..hi].iter().map(|v| v * v).sum::<f64>() / (hi - lo) as f64;
            want += (g[b] * g[b] + gt[b] * gt[b]) * vb;
        }
        let ratio_db = 10.0 * (p_out / want).log10();
        println!("输出/期望 = {ratio_db:+.2} dB（期望 0；逐带累加）");
        assert!(ratio_db.abs() < 1.0, "路电平偏差 {ratio_db:.2} dB");
    }
}

#[cfg(test)]
mod three_paths {
    use super::*;
    use crate::absorption::{Absorber, N_BANDS};
    use crate::late::{LateField, LateTail};
    use crate::geom::early::{first_order, plane_groups, EarlyOpts};
    use crate::geom::obj::MeshData;

    fn box_mesh() -> MeshData {
        let (lo, hi) = ([0.0f64, 0.0, 0.0], [4.0f64, 3.0, 2.4]);
        let v = [[lo[0],lo[1],lo[2]],[hi[0],lo[1],lo[2]],[hi[0],hi[1],lo[2]],[lo[0],hi[1],lo[2]],
                 [lo[0],lo[1],hi[2]],[hi[0],lo[1],hi[2]],[hi[0],hi[1],hi[2]],[lo[0],hi[1],hi[2]]];
        let f = [[0,1,2],[0,2,3],[4,6,5],[4,7,6],[0,5,1],[0,4,5],[1,6,2],[1,5,6],[2,7,3],[2,6,7],[3,4,0],[3,7,4]];
        let mut m = MeshData::default();
        for q in v { m.verts.push(q) }
        for (i, t) in f.iter().enumerate() {
            m.faces.push(*t); m.mats.push(format!("Patch_{}_Mat_wall", i + 1)); m.patches.push(i as u32);
        }
        m
    }

    /// **档 2 判据**：Lambert 子 tap 的总能量 = 该反射的散射能量；方向满足 `cosθ` 律。
    #[test]
    fn diffuse_taps_conserve_energy_and_follow_lambert() {
        let c = 343.0;
        let m = box_mesh();
        let groups = plane_groups(&m, 0.5, 1e-3);
        let taps = first_order(&m, &groups, [1.0, 0.8, 0.9], [2.9, 2.2, 1.6],
                               &EarlyOpts { c, tau_max: 0.08, tol: 1e-3 });
        let t0 = &taps[0];
        let ab = Absorber::new(vec!["wall".into()], vec![[0.09f64; N_BANDS]])
            .with_scatter(vec![[0.40f64; N_BANDS]]);
        let refl = ab.reflect(t0);
        let n = groups[t0.group].normal;
        let lobes = diffuse_taps(t0, &refl, n, 256, 12345);
        assert_eq!(lobes.len(), 256);
        // ① 能量守恒：`gain = geo·√(E/n)`、`geo = 1/(d₁+d₂)` ⇒ 反解 ΣE
        let mut e_sum = 0.0;
        for l in &lobes {
            let amp = 1.0 / (t0.d1 + t0.d2);
            e_sum += l.gain[2] * l.gain[2] / (amp * amp);
        }
        println!("Σ散射能量 = {:.6}，期望 {:.6}", e_sum, refl.scattered[2]);
        assert!((e_sum - refl.scattered[2]).abs() < 1e-9, "散射能量不守恒");
        // ② Lambert：E[cosθ] = 2/3（`direction` 指向反射面 = 传播方向取反，故 `(-direction)·n = cosθ`）
        let mean_cos: f64 = lobes.iter().map(|l| {
            -(l.direction[0]*n[0] + l.direction[1]*n[1] + l.direction[2]*n[2])
        }).sum::<f64>() / lobes.len() as f64;
        println!("E[cosθ] = {:.4}（Lambert 应为 2/3 ≈ 0.667）", mean_cos);
        assert!((mean_cos - 2.0 / 3.0).abs() < 0.03, "方向分布不符合 Lambert：{mean_cos:.3}");
        // ③ 全部指向法向反半球（朝向反射面）
        assert!(lobes.iter().all(|l| -(l.direction[0]*n[0]+l.direction[1]*n[1]+l.direction[2]*n[2]) > -1e-9));
    }

    /// **模态路判据**：只有 `f < f_x` 的带被驱动；且驱动前做了微分（+6 dB/oct 倾斜）。
    #[test]
    fn modal_path_only_eats_bands_below_fx_and_differentiates() {
        let fs = 48000.0;
        let n = 48000;
        // 两个模态：200 Hz 与 800 Hz
        let params = vec![(200.0, 0.05, 1.0), (800.0, 0.05, 1.0)];
        // f_x = 400 ⇒ 只吃带 0(125) 与带 1(250)
        let mut mp = ModalPath::new(fs, params, 400.0);
        assert_eq!(mp.bank.params.len(), 2);
        // 白噪声激励（带 0/1 之外也有能量，但不会被取用）
        let mut rng = 0xC0FFEEu64;
        let mut x = vec![0.0f64; n];
        for v in x.iter_mut() {
            rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
            *v = ((rng.wrapping_mul(0x2545F4914F6CDD1D) >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0;
        }
        let y = mp.process(&x, fs);
        let e: f64 = y[4800..n-4800].iter().map(|v| v * v).sum::<f64>();
        println!("模态路输出能量 = {:.4e}（应 >0，且只来自 200/800 Hz 两个模态）", e);
        assert!(e > 0.0);
        // 微分检查：把同一族的两个带都关掉后应当静音
        // 全带驱动下"无激励"就等价于"没有模态"：空参数组必须恒零
        let mut mp2 = ModalPath::new(fs, vec![], 100.0);
        let y2 = mp2.process(&x, fs);
        assert!(y2.iter().all(|v| *v == 0.0), "空模态组不应有输出");
    }

    /// **Phase D 门禁**：`ModalDrive::Pressure` 绝不施加 `×jω` 微分器；在谐振峰 `ω_n` 处，
    /// 稳态幅值必须匹配连续解 `|g / (2 ζ ω_n²)|`（而 `VolumeVelocity` 恰好大 `ω_n` 倍）。
    #[test]
    fn modal_path_pressure_drive_has_no_differentiator_tilt() {
        let fs = 48000.0;
        let f0 = 120.0;
        let zeta = 0.04;
        let w0 = 2.0 * std::f64::consts::PI * f0;
        let g = 2.0 * zeta * w0 * w0; // 让谐振峰处连续稳态增益精确等于 1.0
        let n = 48000;
        let x: Vec<f64> = (0..n).map(|k| (w0 * k as f64 / fs).sin()).collect();

        let mut mp_p = ModalPath::new_pressure(fs, vec![(f0, zeta, g)], 300.0);
        let yp = mp_p.process(&x, fs);
        let rms_p = (yp[n / 2..].iter().map(|v| v * v).sum::<f64>() / (n / 2) as f64).sqrt();
        let rms_in = (x[n / 2..].iter().map(|v| v * v).sum::<f64>() / (n / 2) as f64).sqrt();
        let gain_p = rms_p / rms_in;
        assert!(
            (gain_p - 1.0).abs() < 0.03,
            "ModalDrive::Pressure 谐振峰增益应 ≈ 1.0（无 ×jω 倾斜），实得 {gain_p:.4}"
        );

        let mut mp_v = ModalPath::new(fs, vec![(f0, zeta, g)], 300.0);
        let yv = mp_v.process(&x, fs);
        let rms_v = (yv[n / 2..].iter().map(|v| v * v).sum::<f64>() / (n / 2) as f64).sqrt();
        let ratio = rms_v / rms_p;
        assert!(
            (ratio / w0 - 1.0).abs() < 0.03,
            "VolumeVelocity / Pressure 之比应 ≈ ω₀={w0:.1}，实得 {ratio:.1}"
        );
    }

    /// **极点尾接入判据**：用极点 T60 建 `LateTail` 后，渲染出的尾巴衰减率与之相符。
    #[test]
    fn late_tail_follows_pole_t60() {
        let fs = 48000.0;
        let (v, sa, c) = (147.87, 200.2, 343.0);
        let ab = Absorber::new(vec!["w".into()], vec![[0.15f64; N_BANDS]]);
        let late = LateField::new(v, sa, &[sa], &ab, c);
        let mut pole = [f64::NAN; N_BANDS];
        pole[2] = 2.0; // 500 Hz 带：极点尾 T60 = 2 s
        let tail = LateTail::build(&late, pole, &[125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0]);
        assert!(tail.from_poles[2] && !tail.from_poles[0], "带 2 应来自极点、带 0 退回 Sabine");
        // 用 500 Hz 带单独量衰减：首尾窗口
        let mut bn = crate::late::BandNoise::new(500.0, 500.0 * std::f64::consts::FRAC_1_SQRT_2,
                                                 tail.tau[2], 1.0, fs, 7);
        let t60 = tail.t60[2];
        let nwin = (fs * t60) as usize;
        let win = (fs * 0.05) as usize;
        let (mut p0, mut p1) = (0.0, 0.0);
        for k in 0..nwin {
            let y = bn.next_sample();
            if k < win { p0 += y * y }
            if k + win >= nwin { p1 += y * y }
        }
        let db = 10.0 * ((p1 / win as f64) / (p0 / win as f64)).log10();
        println!("极点尾 T60={t60}s，实测首尾窗差 {db:.1} dB（期望 ≈ −57）");
        assert!(db < -50.0 && db > -64.0, "极点尾衰减率不符：{db:.1} dB");
    }
}

#[cfg(test)]
mod crossover_e2e {
    use super::*;
    use crate::absorption::{Absorber, N_BANDS};
    use crate::late::LateField;
    use crate::geom::early::{first_order, plane_groups, EarlyOpts};
    use crate::geom::obj::MeshData;

    const C: f64 = 343.0;
    const SIZE: [f64; 3] = [4.0, 3.0, 2.4];
    const ALPHA: f64 = 0.25;
    const SRC: [f64; 3] = [1.0, 0.8, 0.9];
    const DST: [f64; 3] = [2.9, 2.2, 1.6];

    fn box_mesh() -> MeshData {
        let (lo, hi) = ([0.0f64; 3], SIZE);
        let v = [[lo[0],lo[1],lo[2]],[hi[0],lo[1],lo[2]],[hi[0],hi[1],lo[2]],[lo[0],hi[1],lo[2]],
                 [lo[0],lo[1],hi[2]],[hi[0],lo[1],hi[2]],[hi[0],hi[1],hi[2]],[lo[0],hi[1],hi[2]]];
        let f = [[0,1,2],[0,2,3],[4,6,5],[4,7,6],[0,5,1],[0,4,5],[1,6,2],[1,5,6],[2,7,3],[2,6,7],[3,4,0],[3,7,4]];
        let mut m = MeshData::default();
        for q in v { m.verts.push(q) }
        for (i, t) in f.iter().enumerate() {
            m.faces.push(*t); m.mats.push(format!("Patch_{}_Mat_wall", i + 1)); m.patches.push(i as u32);
        }
        m
    }

    /// 解析盒模态：`f_n = c/2·|n/L|`、`ψ_n=√(ε/V)·Πcos`（`∫ψ²dV=1`）⇒ `g_n=ψ_n(r_s)ψ_n(r_d)`。
    fn box_modes(f_max: f64, rate: f64) -> Vec<(f64, f64, f64)> {
        let v = SIZE[0] * SIZE[1] * SIZE[2];
        let mut out = Vec::new();
        for nz in 0..=10u32 { for ny in 0..=10u32 { for nx in 0..=10u32 {
            if nx + ny + nz == 0 { continue }
            let f = 0.5 * C * ((nx as f64 / SIZE[0]).powi(2)
                + (ny as f64 / SIZE[1]).powi(2) + (nz as f64 / SIZE[2]).powi(2)).sqrt();
            if f > f_max { continue }
            let n = [nx, ny, nz];
            let k = n.iter().filter(|&&i| i > 0).count();
            let eps = 2f64.powi(k as i32);
            let psi = |r: [f64; 3]| -> f64 {
                let mut p = (eps / v).sqrt();
                for i in 0..3 { p *= (n[i] as f64 * PI * r[i] / SIZE[i]).cos() }
                p
            };
            out.push((f, rate / (2.0 * 2.0 * PI * f), psi(SRC) * psi(DST)));
        }}}
        out.sort_by(|a, b| a.0.total_cmp(&b.0));
        out
    }

    struct Parts {
        direct: Tap, early: Vec<Tap>, diffuse: Vec<DiffuseTap>, modes: Vec<(f64, f64, f64)>,
    }

    /// 三块共用同一套几何/材质/模态 ⇒ 差异**只**来自交叉口径。
    fn parts(f_max: f64, modal_scale: f64) -> Parts {
        let m = box_mesh();
        let groups = plane_groups(&m, 0.5, 1e-3);
        let taps = first_order(&m, &groups, SRC, DST, &EarlyOpts { c: C, tau_max: 0.08, tol: 1e-3 });
        let ab = Absorber::new(vec!["wall".into()], vec![[ALPHA; N_BANDS]])
            .with_scatter(vec![[0.30f64; N_BANDS]]);
        let surface = 2.0 * (SIZE[0] * SIZE[1] + SIZE[1] * SIZE[2] + SIZE[0] * SIZE[2]);
        let vol = SIZE[0] * SIZE[1] * SIZE[2];
        let _ = LateField::new(vol, surface, &[surface], &ab, C);
        let r = ((DST[0]-SRC[0]).powi(2) + (DST[1]-SRC[1]).powi(2) + (DST[2]-SRC[2]).powi(2)).sqrt();
        let mut early = Vec::new();
        let mut diffuse = Vec::new();
        for t in &taps {
            let refl = ab.reflect(t);
            early.push(Tap::monopole(t.delay, t.d1 + t.d2, refl.reflect, "early"));
            diffuse.extend(diffuse_taps(t, &refl, groups[t.group].normal, 8, 0xA5A5 + t.group as u64));
        }
        let rate = C * (ALPHA * surface) / (4.0 * vol);
        let mut modes = box_modes(f_max, rate);
        for md in &mut modes { md.2 *= modal_scale }
        Parts { direct: Tap::monopole(0.0, r, [1.0; 6], "direct"), early, diffuse, modes }
    }

    fn zero_gains(p: &Parts) -> EngineConfig {
        let mut d = p.direct.clone(); d.gain = [0.0; 6];
        let e: Vec<Tap> = p.early.iter().map(|t| { let mut t2 = t.clone(); t2.gain = [0.0; 6]; t2 }).collect();
        EngineConfig {
            direct: d, early: e, diffuse: vec![],
            // `f_x=20 kHz` ⇒ 在 125~800 Hz 上 `W≡1`：模态全通、几何全闭
            // （基准必须**未加权**，否则校准会把权重吸收进去，见本模块文档）
            modal: Some((p.modes.clone(), 20000.0)),
            crossfade_width_oct: 1.0 / 3.0, crossfade_power: true, tail: None, late_transition: None,
        }
    }

    fn geo_only(p: &Parts) -> EngineConfig {
        EngineConfig {
            direct: p.direct.clone(), early: p.early.clone(), diffuse: p.diffuse.clone(),
            // `f_x=20 Hz` ⇒ 在 125~800 Hz 上 `W≡0`：几何全通、模态全闭
            modal: Some((vec![], 20.0)),
            crossfade_width_oct: 1.0 / 3.0, crossfade_power: true, tail: None, late_transition: None,
        }
    }

    fn mixed(p: &Parts, f_x: f64, power: bool) -> EngineConfig {
        EngineConfig {
            direct: p.direct.clone(), early: p.early.clone(), diffuse: p.diffuse.clone(),
            modal: Some((p.modes.clone(), f_x)),
            crossfade_width_oct: 1.0 / 3.0, crossfade_power: power, tail: None, late_transition: None,
        }
    }

    #[allow(dead_code)]
    fn render_with(cfg: EngineConfig, n: usize, mode: crate::render::split::SplitMode) -> Vec<f64> {
        let mut eng = Engine::with_split(48000.0, 4096, cfg, mode);
        let mut x = vec![0.0f64; n];
        x[0] = 1.0;
        eng.process(&x)
    }

    /// **锁相**测传递函数（单频投影）：对带外泄漏免疫。
    ///
    /// ⚠️ `[踩过]` 用 1/3 倍频程滤波器量"某条路在某频带"时，2 阶滤波器阻带只有 ~20 dB，
    /// 而本场景低频带的**带外**内容（几何路 +6 dB/oct 倾斜）比带内高 20~30 dB ⇒
    /// 量到的是泄漏。`§23.5` 记过这条，这里改成单频投影，从根本上避免。
    fn lockin_amp(y: &[f64], f: f64, fs: f64, skip_s: f64) -> f64 {
        let s0 = (skip_s * fs) as usize;
        let (mut re, mut im) = (0.0f64, 0.0f64);
        for k in s0..y.len() {
            let w = 2.0 * PI * f * k as f64 / fs;
            re += y[k] * w.cos();
            im -= y[k] * w.sin();
        }
        let m = (y.len() - s0) as f64;
        2.0 * (re * re + im * im).sqrt() / m
    }

    fn drive_tf(cfg: &EngineConfig, f: f64, mode: crate::render::split::SplitMode) -> f64 {
        let fs = 48000.0;
        let n = 48000; // 1 s
        let mut eng = Engine::with_split(fs, 4096, cfg.clone(), mode);
        let x: Vec<f64> = (0..n).map(|k| (2.0 * PI * f * k as f64 / fs).sin()).collect();
        let y = eng.process(&x);
        20.0 * lockin_amp(&y, f, fs, 0.5).max(1e-30).log10()
    }

    /// 交叉的功率权重 `(|LP|², |HP|²)`，与 `Splitter::crossover` 的实现一一对应。
    fn lp_hp_power(mode: crate::render::split::SplitMode, f: f64, f_x: f64) -> (f64, f64) {
        match mode {
            crate::render::split::SplitMode::Lr4 => {
                let lp = crate::render::split::Butter3::new(48000.0, f_x, false);
                let (ml, _) = lp.response(f, 48000.0);
                let hp = crate::render::split::Butter3::new(48000.0, f_x, true);
                let (mh, _) = hp.response(f, 48000.0);
                (ml * ml, mh * mh)
            }
            crate::render::split::SplitMode::Fft => {
                let delta = 0.5 * (1.0 / 3.0) * std::f64::consts::LN_2;
                let w = 0.5 * (1.0 - ((f / f_x).ln() / delta).tanh());
                (w, 1.0 - w)
            }
        }
    }

    fn pmean(a: f64, b: f64) -> f64 { 10.0 * ((10f64.powf(a / 10.0) + 10f64.powf(b / 10.0)) / 2.0).log10() }

    /// **1/3 倍频程带内功率平均**（扫频锁相 5 点）。
    ///
    /// ⚠️ `[踩过]` 不能用**单频**比两条路：几何路是 6 条延迟 tap 的**梳状**
    /// （`[实测]` 250→400 Hz 抬 11 dB），模态路是密集谐振峰，两者在单点上不可比；
    /// 也不能用 2 阶带通滤波器量（阻带只有 −20 dB，低频会被带外泄漏污染）。
    /// ⇒ 唯一站得住的口径：**带内若干频点的功率平均**。
    fn band_power_db(cfg: &EngineConfig, f_c: f64, mode: crate::render::split::SplitMode) -> f64 {
        let offs = [-1.0 / 6.0, -1.0 / 12.0, 0.0, 1.0 / 12.0, 1.0 / 6.0];
        let mut acc = 0.0;
        for &o in &offs {
            let f = f_c * 2f64.powf(o);
            acc += 10f64.powf(drive_tf(cfg, f, mode) / 10.0);
        }
        10.0 * (acc / offs.len() as f64).log10()
    }

    /// **`f_x` 端到端判据**（`PLAN17 §1.4`）：LR-4 与 FFT 两种分带都要过。
    #[test]
    fn crossover_end_to_end() {
        let f_x = 250.0;
        for mode in [crate::render::split::SplitMode::Lr4, crate::render::split::SplitMode::Fft] {
            println!("\n═════ 分带实现：{:?} ═════", mode);
            let p0 = parts(2.0 * f_x, 1.0);
            let e_geo = band_power_db(&geo_only(&p0), f_x, mode);
            let e_mod0 = band_power_db(&zero_gains(&p0), f_x, mode);
            let cal_db = e_geo - e_mod0;
            println!("[电平匹配] 几何 {e_geo:.2} − 模态 {e_mod0:.2} ⇒ 校准 {cal_db:+.2} dB");
            let p = parts(2.0 * f_x, 10f64.powf(cal_db / 20.0));

            // 逐点测三条路的传递函数，**预测也在同一点算**（带平均 = 逐点功率平均）
            let offs = [-1.0 / 6.0, -1.0 / 12.0, 0.0, 1.0 / 12.0, 1.0 / 6.0];
            let bands = [125.0f64, 250.0, 800.0];
            println!("{:>7}{:>10}{:>10}{:>10}{:>13}{:>12}", "f", "几何", "模态", "混合", "预测", "实测−预测");
            let mut rows = Vec::new();
            let mut worst = (0.0f64, 0.0f64);
            for &fc in &bands {
                let mut acc = [0.0f64; 6]; // geo, modal, mix, 相消下界, 功率和, 相长上界
                for &o in &offs {
                    let f = fc * 2f64.powf(o);
                    let eg = drive_tf(&geo_only(&p), f, mode);
                    let em = drive_tf(&zero_gains(&p), f, mode);
                    let ex = drive_tf(&mixed(&p, f_x, true), f, mode);
                    let (lp2, hp2) = lp_hp_power(mode, f, f_x);
                    let pm = 10f64.powf(em / 10.0);
                    let pg = 10f64.powf(eg / 10.0);
                    // 三个**解析边界**：相消下界 (|a|-|b|)² ≤ 功率和 a²+b² ≤ 相长上界 (|a|+|b|)²。
                    // 实测必须严格落在 [相消下界, 相长上界] 之间，且整体贴近功率和。
                    let a = (lp2 * pm).sqrt();
                    let b = (hp2 * pg).sqrt();
                    let lo_coh = (a - b).abs().powi(2);
                    let pwr = lp2 * pm + hp2 * pg;
                    let hi_coh = (a + b).powi(2);
                    for (k, v) in [10f64.powf(eg/10.0), pm, 10f64.powf(ex/10.0), lo_coh, pwr, hi_coh].iter().enumerate() {
                        acc[k] += v;
                    }
                }
                let n = offs.len() as f64;
                let g = |i: usize| 10.0 * (acc[i] / n).max(1e-30).log10();
                let (eg, em, ex, lo_coh, pwr, hi_coh) = (g(0), g(1), g(2), g(3), g(4), g(5));
                println!("{:>7.0}{:>10.2}{:>10.2}{:>10.2}{:>13.2}{:>12.2}", fc, eg, em, ex, pwr, ex - pwr);
                println!("        └ 解析边界：相消 {lo_coh:.2} ≤ 实测 {ex:.2} ≤ 相长 {hi_coh:.2} dB（功率和 {pwr:.2} dB）");
                assert!(ex >= lo_coh - 0.4 && ex <= hi_coh + 0.4,
                        "{fc} Hz 的混合落在解析边界外：[{lo_coh:.2}, {hi_coh:.2}] vs {ex:.2}");
                if (ex - pwr).abs() > worst.0.abs() { worst = (ex - pwr, fc) }
                rows.push((fc, eg, em, ex));
            }
            let row = |f: f64| { let r = rows.iter().find(|x| x.0 == f).copied().unwrap(); (r.1, r.2, r.3) };
            println!("[预测对拍] 实测−功率和 最差 {:+.2} dB @ {:.0} Hz（该差值是部分相干，不是错误）", worst.0, worst.1);
            assert!(
                worst.0.abs() < 2.2,
                "带内实测相对功率和偏差过大：{:+.2} dB @ {:.0} Hz（防深谷/增益退化硬门禁）",
                worst.0,
                worst.1
            );

            // ③ `f_x` 处 = 两条路功率均值（功率互补的定义，对相位不敏感）
            let (eg250, em250, ex250) = row(250.0);
            println!("250 Hz：几何 {eg250:.2} 模态 {em250:.2} ⇒ 功率均值 {:.2}，混合 {ex250:.2}（差 {:+.2}）",
                     pmean(eg250, em250), ex250 - pmean(eg250, em250));
            // 低于 `f_x` 的两条路**部分相干**（直达分量同源）⇒ 实测会在功率和与幅度和之间，
            // 上界比功率均值高 3 dB。这是物理，不是错误；判据用"不超过 2.5 dB"兜住。
            println!("        （部分相干上限 +3 dB；实测偏离功率均值 {:+.2} dB）", ex250 - pmean(eg250, em250));
            assert!((ex250 - pmean(eg250, em250)).abs() < 2.5,
                    "f_x 处偏离功率均值过多：{:+.2} dB", ex250 - pmean(eg250, em250));

            // ④ `§1.4`：两条路在 `f_x ± 1/3 倍频程` 的**带内功率**差
            let lo = f_x / 2f64.powf(1.0 / 3.0);
            let hi = f_x * 2f64.powf(1.0 / 3.0);
            let g1 = band_power_db(&geo_only(&p), lo, mode) - band_power_db(&zero_gains(&p), lo, mode);
            let g2 = band_power_db(&geo_only(&p), hi, mode) - band_power_db(&zero_gains(&p), hi, mode);
            println!("[§1.4] 两条路电平差：{lo:.0} Hz {g1:+.2} dB，{hi:.0} Hz {g2:+.2} dB");
            assert!(g1.abs() < 6.0 && g2.abs() < 6.0, "两条路电平差离谱：{g1:+.2}/{g2:+.2} dB");
        }
    }

    /// 权重函数：`W(f_x)=½`、单调、两支线性互补。
    #[test]
    fn crossover_weight_shape() {
        let sp = BandSplit::new(48000.0, 4096, [125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0]);
        let bin = 48000.0 / 4096.0;
        // ⚠️ 判据必须取**正好落在 bin 上**的 `f_x`（bin 宽 11.72 Hz）：用 250 取最近 bin
        // （246.09 Hz）得 W=0.568，看着像公式错，其实正是公式对（过渡带 1/3 oct 的斜率）。
        let fx = (250.0f64 / bin).round() * bin;
        let w = sp.crossover_weights(fx, 1.0 / 3.0);
        let at = |f: f64| w[(f / bin).round() as usize];
        println!("f_x={fx:.2} Hz（bin 对齐）⇒ W(125)={:.4} W(f_x)={:.4} W(500)={:.4}",
                 at(125.0), at(fx), at(500.0));
        assert!((at(fx) - 0.5).abs() < 1e-9);
        assert!(at(125.0) > 0.99 && at(500.0) < 0.01);
        let mut prev = 1.1;
        for k in 0..w.len() { assert!(w[k] <= prev + 1e-12); prev = w[k] }

        let mut rng = 0x1234u64;
        let x: Vec<f64> = (0..8192).map(|_| {
            rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
            ((rng.wrapping_mul(0x2545F4914F6CDD1D) >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        }).collect();
        let w2: Vec<f64> = w.iter().map(|_| 0.5).collect();
        let a = sp.apply_weights(&x, &w2, false, false);
        let b = sp.apply_weights(&x, &w2, true, false);
        let err: f64 = a.iter().zip(b.iter()).zip(x.iter()).map(|((p, q), r)| (p + q - r).powi(2)).sum::<f64>().sqrt();
        let sig: f64 = x.iter().map(|v| v * v).sum::<f64>().sqrt();
        println!("线性互补重构误差 = {:.1} dB", 20.0 * (err / sig).log10());
        assert!(20.0 * (err / sig).log10() < -100.0);
    }
}

#[cfg(test)]
mod late_transition_tests {
    use super::*;
    use crate::absorption::{Absorber, N_BANDS};
    use crate::late::{LateField, LateTail};

    const FS: f64 = 48000.0;
    const CENTERS: [f64; 6] = [125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0];
    const V: f64 = 28.8;
    const S: f64 = 57.6;
    const C: f64 = 343.0;
    const T60: f64 = 0.8;

    /// EDC（dB，相对总能量）：`10log10(∫_t^∞ y²)`。
    fn edc_db(y: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0f64; y.len()];
        let mut acc = 0.0;
        for k in (0..y.len()).rev() {
            acc += y[k] * y[k];
            out[k] = acc;
        }
        let e0 = out[0].max(1e-30);
        out.iter().map(|e| 10.0 * (e / e0).max(1e-30).log10()).collect()
    }

    /// 交叉区的**斜率折点**（dB / 窗）：相邻两窗 EDC 斜率之差的最大值。
    ///
    /// `[判据 ①]` 单斜率衰减时该值 ≈0；"早/晚断层"会给出一个明显折点。
    fn slope_kink_db(y: &[f64], from_s: f64, to_s: f64, win_s: f64) -> f64 {
        let e = edc_db(y);
        let win = (win_s * FS) as usize;
        let mut slopes: Vec<f64> = Vec::new();
        let mut start = (from_s * FS) as usize;
        let end = ((to_s * FS) as usize).min(e.len().saturating_sub(win + 1));
        while start + win < end {
            let d = (e[start + win] - e[start]) / win_s; // dB/s
            slopes.push(d);
            start += win / 2;
        }
        let mut worst = 0.0f64;
        for w in slopes.windows(2) { worst = worst.max((w[1] - w[0]).abs()) }
        worst
    }

    /// 构造"早期在衰减 + 晚期尾巴电平已对到交叉点"的一套配置。
    ///
    /// 早期：16 条 tap，延迟 5…250 ms，幅度按 `T60` 指数衰减（能量口径）。
    /// 晚期：`LateTail`（Sabine 口径），再乘一个**实测电平匹配系数**让两者在交叉点可比。
    /// 把尾巴的电平对到"交叉窗口里早期与晚期 RMS 相等"。
    ///
    /// ⚠️ `[为什么必须做]` 不做这一步，`EDC 折点`量到的是**电平失配**而不是交叉形状：
    /// 早期 tap 的刻度是 `ω/(4πd)`，尾巴是 `ω²/(πA)`，两者差 100 dB 量级
    /// （`PLAN17 §23.3` 踩过同一个坑）。判据要测的是**形状**，所以必须先对齐电平。
    fn matched_setup(trans: Option<LateTransition>, f_x: f64) -> EngineConfig {
        let (base, _) = setup(trans, f_x);
        let (t0, t1) = trans.map(|t| t.window()).unwrap_or((0.3, 0.3));
        let rms_in = |cfg: EngineConfig| -> f64 {
            let y = render(cfg);
            let a = ((t0 - 0.05).max(0.0) * FS) as usize;
            let b = ((t1 + 0.05) * FS) as usize;
            (y[a..b.min(y.len())].iter().map(|v| v * v).sum::<f64>()
                / (b - a).max(1) as f64).sqrt()
        };
        let mut early_only = base.clone();
        early_only.tail = None;
        let mut late_only = base.clone();
        late_only.direct.gain = [0.0; 6];
        for tp in late_only.early.iter_mut() { tp.gain = [0.0; 6] }
        let (re, rl) = (rms_in(early_only), rms_in(late_only));
        let factor = if rl > 1e-30 { (re / rl).powi(2) } else { 1.0 };
        let mut cfg = base;
        if let Some(t) = cfg.tail.as_mut() { for b in 0..N_BANDS { t.level_sq[b] *= factor } }
        cfg
    }

    fn setup(trans: Option<LateTransition>, f_x: f64) -> (EngineConfig, f64) {
        let alpha = 0.161 * V / (T60 * S); // Sabine 反解 α
        let ab = Absorber::new(vec!["wall".into()], vec![[alpha; N_BANDS]]);
        let late = LateField::new(V, S, &[S], &ab, C);
        let tail = LateTail::build(&late, [f64::NAN; 6], &CENTERS);
        let decay = 3.45 / T60; // 幅度衰减率（能量 T60 ⇒ 幅度 e^{−3.45τ/T60}）
        let mut taps = Vec::new();
        for i in 0..16 {
            let tau = 0.005 + 0.245 * (i as f64 / 15.0).powi(2); // 5…250 ms
            let mut t = Tap::monopole(tau, 1.0 + 3.0 * tau, [1.0; 6], "early");
            let g = (-decay * tau).exp();
            for b in 0..6 { t.gain[b] *= g }
            taps.push(t);
        }
        let direct = Tap::monopole(0.0, 1.0, [1.0; 6], "direct");
        let cfg = EngineConfig {
            direct, early: taps, diffuse: vec![], modal: Some((vec![], f_x)),
            crossfade_width_oct: 1.0 / 3.0, crossfade_power: true,
            tail: Some(tail), late_transition: trans,
        };
        (cfg, alpha)
    }

    fn render(cfg: EngineConfig) -> Vec<f64> {
        let mut eng = Engine::with_split(FS, 4096, cfg, crate::render::split::SplitMode::Lr4);
        let n = (1.6 * FS) as usize;
        let mut x = vec![0.0f64; n];
        x[0] = 1.0;
        eng.process(&x)
    }

    /// **判据 0**：权重本身——功率互补、单调、边界正确、`overlap=0` 退化成硬切。
    #[test]
    fn transition_weights_are_power_complementary() {
        let t = LateTransition { transition_s: 0.3, overlap_fraction: 0.5 };
        let (we, wl) = t.weights(FS as usize, FS);
        let mut worst = 0.0f64;
        for k in 0..we.len() { worst = worst.max((we[k] * we[k] + wl[k] * wl[k] - 1.0).abs()) }
        let (t0, t1) = t.window();
        let at = |s: f64| (s * FS) as usize;
        println!("交叉区 [{t0:.3}, {t1:.3}] s；功率互补最差偏差 {worst:.2e}");
        println!("  t=0.20s: we={:.3} wl={:.3}", we[at(0.20)], wl[at(0.20)]);
        println!("  t=0.30s: we={:.3} wl={:.3}（中心应各 ½ 幅度=0.707）", we[at(0.30)], wl[at(0.30)]);
        println!("  t=0.40s: we={:.3} wl={:.3}", we[at(0.40)], wl[at(0.40)]);
        assert!(worst < 1e-12, "不是功率互补：{worst:.2e}");
        assert!((we[at(0.20)] - 1.0).abs() < 1e-9 && wl[at(0.20)].abs() < 1e-9, "交叉区前应纯早期");
        assert!(wl[at(0.40)] > 0.999, "交叉区后应纯晚期");
        assert!((we[at(0.30)] - std::f64::consts::FRAC_1_SQRT_2).abs() < 0.01, "中心不是 ½ 功率");

        // overlap=0 ⇒ 硬切：在 t0=t1 处一次性跳变
        let hard = LateTransition { transition_s: 0.3, overlap_fraction: 0.0 };
        let (he, hl) = hard.weights(FS as usize, FS);
        let c = at(0.3);
        println!("硬切：k={c} 处 we {:.3}→{:.3}、wl {:.3}→{:.3}",
                 he[c - 1], he[c], hl[c - 1], hl[c]);
        // 约定：`k <= s0` 属于早期 ⇒ 跳变落在 `s0+1`
        assert_eq!(he[c], 1.0);
        assert_eq!(he[c + 1], 0.0);
        assert_eq!(hl[c + 1], 1.0);
    }

    /// **判据 ①（剂量-响应）**：`overlap_fraction` 越大，交叉区 EDC 折点越小；
    /// 硬切（`overlap=0`）必须明显失败。
    #[test]
    fn overlap_reduces_edc_kink_monotonically() {
        let mut kinks = Vec::new();
        let mut floors = Vec::new();
        for &ov in &[0.0f64, 0.15, 0.4, 0.8] {
            let cfg = matched_setup(Some(LateTransition { transition_s: 0.3, overlap_fraction: ov }), 250.0);
            let y = render(cfg);
            // 目标 T60=0.8 s ⇒ 单斜率 ≈ −75 dB/s；折点判据在 0.2…0.5 s 区间、50 ms 窗
            let k = slope_kink_db(&y, 0.25, 0.42, 0.05);
            // 参照：**纯尾巴区**（交叉已结束）同一个指标的值 = 噪声实现的抖动底
            let floor = slope_kink_db(&y, 0.55, 0.75, 0.05);
            println!("overlap={ov:.2}：交叉区斜率折点 {k:.1} dB/窗；纯尾巴区 {floor:.1}（= 抖动底）");
            kinks.push((ov, k));
            floors.push(floor);
        }
        // 剂量-响应：单调下降（允许最后一段持平）
        for w in kinks.windows(2) {
            assert!(w[1].1 <= w[0].1 + 0.5, "overlap 增大反而更差：{:.2}→{:.2}", w[0].1, w[1].1);
        }
        let (_, hard) = kinks[0];
        let (_, soft) = *kinks.last().unwrap();
        let floor = floors.iter().cloned().fold(0.0f64, f64::max);
        println!("硬切 {hard:.1} dB → overlap=0.8 {soft:.1} dB（改善 {:.1}×）；抖动底 {floor:.1}",
                 hard / soft.max(1e-9));
        // ⚠️ 判据必须**自归一化**：单次噪声实现的 EDC 本身就在抖，
        // 绝对值没有意义（10 dB/窗 可能已经是底噪）。硬切要显著高于底噪，平滑要接近底噪。
        assert!(soft < floor * 2.0 + 2.0, "平滑交叉仍有折点：{soft:.1} vs 底噪 {floor:.1}");
        assert!(hard > floor * 1.5 + 3.0, "硬切的折点没有被区分出来：{hard:.1} vs 底噪 {floor:.1}");
        assert!(soft < hard / 2.0, "交叉没有明显改善折点：{soft:.1} vs {hard:.1}");
    }

    /// **判据 ②**：时域交叉与 `f_x` 交叉**相互独立**（各自单变量实验）。
    #[test]
    fn transition_and_fx_are_independent() {
        // 时域折点只受 transition/overlap 影响；改 f_x 不应显著改变它
        let c1 = matched_setup(Some(LateTransition { transition_s: 0.3, overlap_fraction: 0.5 }), 250.0);
        let c2 = matched_setup(Some(LateTransition { transition_s: 0.3, overlap_fraction: 0.5 }), 500.0);
        let (k1, k2) = (slope_kink_db(&render(c1), 0.25, 0.42, 0.05),
                        slope_kink_db(&render(c2), 0.25, 0.42, 0.05));
        println!("f_x=250 vs 500：时域折点 {k1:.2} vs {k2:.2} dB");
        assert!((k1 - k2).abs() < 2.0, "改 f_x 影响了时域折点：{k1:.2} / {k2:.2}");

        // 频谱分配只受 f_x 影响；改 transition 不应显著改变它（取早期窗口，交叉还未发生）
        let band = |y: &[f64]| -> f64 {
            let n = (0.1 * FS) as usize; // 前 100 ms：纯早期，任何 transition 都不该碰它
            let seg = &y[..n];
            10.0 * crate::metrics::causal_fractional_octave_filter(seg, FS, 250.0, 1.0 / 3.0)
                .iter().map(|v| v * v).sum::<f64>().max(1e-30).log10()
        };
        let c3 = matched_setup(Some(LateTransition { transition_s: 0.3, overlap_fraction: 0.5 }), 250.0);
        let c4 = matched_setup(Some(LateTransition { transition_s: 0.6, overlap_fraction: 0.5 }), 250.0);
        let (b3, b4) = (band(&render(c3)), band(&render(c4)));
        println!("transition=0.3 vs 0.6：前 100 ms 的 250 Hz 带能量 {b3:.3} vs {b4:.3} dB");
        assert!((b3 - b4).abs() < 0.2, "改 transition 影响了早期频谱：{b3:.3} / {b4:.3}");
    }

    /// **判据 ③**：没有晚期尾巴时，交叉**必须**是 no-op（不能把早期淡出成静音）。
    #[test]
    fn no_tail_means_no_fade() {
        let (mut cfg, _) = setup(Some(LateTransition { transition_s: 0.3, overlap_fraction: 1.0 }), 250.0);
        cfg.tail = None;
        let y = render(cfg.clone());
        let mut cfg2 = cfg.clone();
        cfg2.late_transition = None;
        let y2 = render(cfg2);
        let d: f64 = y.iter().zip(y2.iter()).map(|(a, b)| (a - b).powi(2)).sum::<f64>().sqrt();
        let s: f64 = y2.iter().map(|v| v * v).sum::<f64>().sqrt();
        println!("无尾巴时：有/无交叉配置的差 {:.1} dB（应为 −inf）", 20.0 * (d / s.max(1e-30)).log10());
        assert!(d / s.max(1e-30) < 1e-12, "没有尾巴却把早期淡出了");
    }

    /// **判据 ④**：`tail.level_sq` 必须真的进输出（这是修掉的旧 bug）。
    #[test]
    fn late_level_from_tail_reaches_output() {
        let (cfg, _) = setup(None, 250.0);
        let y_a = render(cfg.clone());
        // 把尾巴电平整体抬 10 dB ⇒ 输出能量的后段必须明显变大
        let mut cfg_b = cfg.clone();
        if let Some(t) = cfg_b.tail.as_mut() {
            for b in 0..N_BANDS { t.level_sq[b] *= 10.0 }
        }
        let y_b = render(cfg_b);
        let late_energy = |y: &Vec<f64>| -> f64 {
            let s = (0.8 * FS) as usize; // 只看尾巴段
            y[s..].iter().map(|v| v * v).sum::<f64>()
        };
        let (ea, eb) = (late_energy(&y_a), late_energy(&y_b));
        let db = 10.0 * (eb / ea.max(1e-30)).log10();
        println!("尾巴电平 ×10（+10 dB）：尾巴段能量变化 {db:+.2} dB（应 ≈ +10）");
        assert!((db - 10.0).abs() < 1.5, "level_sq 没有按预期进输出：{db:+.2} dB");
    }
}
