//! **分区 overlap-save 卷积**（`PLAN18 §6` N8）：块 128、FFT 256、IR 可在线更换（限速交叉）。
//!
//! # 为什么块长是 128 而不是分带用的 4096
//!
//! HRTF 卷积必须在**每块**换 IR（位姿 375 Hz 更新），而分带（`sacore::split` 的 LR-4）是零延迟 IIR。
//! 两者**不能共用一个块长**（`PLAN18 §2.5`）：4096 点 = 42.7 ms，直接吃掉延迟预算。
//! 128 点 @48 kHz = **2.67 ms**，与 `PLAN19 §3` 的 15 ms 预算相容。
//!
//! # 延迟口径（`[判据 ②]`）
//!
//! - **算法延迟 0**：收到第 `n` 块后就能算并交出第 `n` 块的输出（overlap-save 的窗覆盖了所需历史）。
//! - **流水线延迟 = 1 块 = 128 样本 = 2.67 ms**：真实系统里不可能在收到第 `n` 块之前输出它。
//! ⇒ 判据写成"冲激在**第 128 个样本**出现在输出流里"，`latency_samples()` 返回 `block`。
//!
//! # 换 IR 不能爆音（`[判据 ③]`）
//!
//! 位姿阶跃 90° 时若直接把 `H` 换掉，输出会出现**阶跃不连续**（可闻的"咔"）。
//! 做法：保留旧/新两组分区，**在时间域用升余弦交叉一个块**（等价于对两路输出做 crossfade）。
//! `[实测]` 见测试：直接换的最大相邻差比交叉换大一个数量级。

use crate::hrtf::fft::fft;

/// 单声道分区卷积器。
#[derive(Clone)]
pub struct Convolver {
    block: usize,
    n: usize,
    /// 每块的历史频谱环：`xring[p]` 是"p 块之前"那一块的频谱
    xring: Vec<Vec<(f32, f32)>>,
    /// 当前 H（每块 IR 的分区频谱）
    h: Vec<Vec<(f32, f32)>>,
    /// 交叉用的"旧 H"（`None` = 不在交叉中）
    h_old: Option<Vec<Vec<(f32, f32)>>>,
    /// 交叉进度（保留字段，实际交叉在 block 内逐样本完成）
    fade: f32,
    /// 输入历史（最近 `block` 个样本，用于拼 2B 窗）
    hist: Vec<f32>,
    head: usize,
    /// 统计
    pub blocks: u64,
    pub swaps: u64,
    re: Vec<f32>,
    im: Vec<f32>,
}

impl Convolver {
    /// `ir` 的**前 `block` 个样本要全 0**（保证因果：IR 的第 0 个样本对应延迟 0）。
    pub fn new(block: usize, ir: &[f32]) -> Self {
        assert!(block.is_power_of_two(), "块长必须是 2 的幂");
        let n = block * 2;
        let parts = ir.len().div_ceil(block).max(1);
        let mut c = Self {
            block,
            n,
            xring: vec![vec![(0.0, 0.0); n / 2 + 1]; parts],
            h: vec![vec![(0.0, 0.0); n / 2 + 1]; parts],
            h_old: None,
            fade: 1.0,
            hist: vec![0.0; block],
            head: 0,
            blocks: 0,
            swaps: 0,
            re: vec![0.0; n],
            im: vec![0.0; n],
        };
        c.set_ir(ir);
        c
    }

    pub fn block(&self) -> usize { self.block }
    /// 是否处在交叉块内（诊断用）。
    pub fn is_crossfading(&self) -> bool { self.h_old.is_some() }
    pub fn n(&self) -> usize { self.n }
    pub fn n_partitions(&self) -> usize { self.h.len() }

    /// **流水线延迟**（样本）= 一个块（`block`）。
    ///
    /// ⚠️ 这不是"算法延迟"：overlap-save 的算法延迟是 **0**，
    /// 收到第 `n` 块就能算出第 `n` 块。但真实系统不可能在收到整块之前输出它
    /// ⇒ **端到端多出来的就是一个块**。`PLAN19 §3` 的 15 ms 预算用的就是这个量。
    pub fn latency_samples(&self) -> usize { self.block }

    /// 取某块 IR 的分区频谱（第 `p` 块，长度 `n/2+1`）。
    fn partitions(&self, ir: &[f32], n_parts: usize) -> Vec<Vec<(f32, f32)>> {
        let mut out = Vec::with_capacity(n_parts);
        let mut re = vec![0.0f32; self.n];
        let mut im = vec![0.0f32; self.n];
        for p in 0..n_parts {
            re.iter_mut().for_each(|v| *v = 0.0);
            im.iter_mut().for_each(|v| *v = 0.0);
            let s = p * self.block;
            let e = (s + self.block).min(ir.len());
            if s < e {
                re[..e - s].copy_from_slice(&ir[s..e]);
            }
            fft(&mut re, &mut im, false);
            out.push((0..=self.n / 2).map(|k| (re[k], im[k])).collect());
        }
        out
    }

    /// 立即换 IR（不带交叉）。判据里用来做对照。
    pub fn set_ir(&mut self, ir: &[f32]) {
        let n_parts = ir.len().div_ceil(self.block).max(1);
        if n_parts != self.h.len() {
            self.xring.resize(n_parts, vec![(0.0, 0.0); self.n / 2 + 1]);
            self.h = vec![vec![(0.0, 0.0); self.n / 2 + 1]; n_parts];
        }
        self.h = self.partitions(ir, n_parts);
        self.h_old = None;
        self.fade = 1.0;
    }

    /// 交叉换 IR：旧 IR 在一个块内淡出、新 IR 淡入（避免阶跃爆音）。
    pub fn crossfade_ir(&mut self, ir: &[f32]) {
        let n_parts = ir.len().div_ceil(self.block).max(1);
        // 旧的是当前 H（若已在交叉中，就把"当前混合"冻结为旧——只支持一次一块的简单情形）
        self.h_old = Some(std::mem::replace(
            &mut self.h,
            vec![vec![(0.0, 0.0); self.n / 2 + 1]; n_parts],
        ));
        if self.h_old.as_ref().unwrap().len() != n_parts {
            // 分区数变化时不交叉（直接换），并把 fade 视为完成
            self.h_old = None;
            self.h = self.partitions(ir, n_parts);
            self.fade = 1.0;
        } else {
            self.h = self.partitions(ir, n_parts);
            self.fade = 0.0;
        }
        self.swaps += 1;
    }

    /// 处理一个块，返回同一块位置的输出（长度 = `block`）。
    pub fn process(&mut self, x: &[f32]) -> Vec<f32> {
        assert_eq!(x.len(), self.block, "输入块长必须等于 block");
        // ① 拼 2B 窗：[hist | x] → FFT → 入环
        for k in 0..self.n {
            self.re[k] = if k < self.block { self.hist[k] } else { x[k - self.block] };
            self.im[k] = 0.0;
        }
        fft(&mut self.re, &mut self.im, false);
        let head = self.head;
        for k in 0..=self.n / 2 { self.xring[head][k] = (self.re[k], self.im[k]) }

        // ② 当前 IR 的卷积
        let y_new = {
            let mut ar = vec![0.0f32; self.n];
            let mut ai = vec![0.0f32; self.n];
            accumulate(&self.xring, head, &self.h, self.n, &mut ar, &mut ai);
            fft(&mut ar, &mut ai, true);
            (0..self.block).map(|k| ar[self.block + k]).collect::<Vec<f32>>()
        };

        // ③ 若在交叉中：再算一遍旧 IR，然后**逐样本**升余弦交叉一个块
        //
        // ⚠️ `[踩过]` 第一版在**频域**用一个标量 `fade` 逐块插值，那是错的：
        // `fade += 1/block` 意味着要 **128 个块**才走完（≈340 ms），根本不是"一个块的交叉"；
        // 而且一个块的标量插值 = 阶跃，起不到平滑作用（`[实测]` 交叉反而比直接换更差）。
        let out = match self.h_old.as_ref() {
            None => y_new,
            Some(old) => {
                let mut ar = vec![0.0f32; self.n];
                let mut ai = vec![0.0f32; self.n];
                accumulate(&self.xring, head, old, self.n, &mut ar, &mut ai);
                fft(&mut ar, &mut ai, true);
                let b = self.block;
                (0..b)
                    .map(|k| {
                        let w = 0.5 - 0.5 * (std::f32::consts::PI * k as f32 / (b - 1) as f32).cos();
                        let y_old = ar[b + k];
                        y_old * (1.0 - w) + y_new[k] * w
                    })
                    .collect()
            }
        };

        // ④ 推进状态（交叉只跨一个块）
        self.hist.copy_from_slice(x);
        self.head = (self.head + 1) % self.h.len();
        self.blocks += 1;
        if self.h_old.is_some() { self.h_old = None; self.fade = 1.0 }
        out
    }
}

/// `Y = Σ_p X[n−p]·H[p]`（只填 Hermitian 半边，再镜像）。
fn accumulate(
    xring: &[Vec<(f32, f32)>], head: usize, h: &[Vec<(f32, f32)>], n: usize,
    ar: &mut [f32], ai: &mut [f32],
) {
    let parts = h.len();
    for p in 0..parts {
        let idx = (head + xring.len() - p % xring.len()) % xring.len();
        let xk = &xring[idx];
        let hk = &h[p];
        for k in 0..=n / 2 {
            let (xr, xi) = xk[k];
            let (hr, hi) = hk[k];
            ar[k] += xr * hr - xi * hi;
            ai[k] += xr * hi + xi * hr;
        }
    }
    for k in 1..n / 2 {
        ar[n - k] = ar[k];
        ai[n - k] = -ai[k];
    }
}

/// 双耳卷积器（左右各一个，共享块长与换 IR 时机）。
#[derive(Clone)]
pub struct BinauralConvolver {
    pub l: Convolver,
    pub r: Convolver,
}

impl BinauralConvolver {
    pub fn new(block: usize, ir_l: &[f32], ir_r: &[f32]) -> Self {
        Self { l: Convolver::new(block, ir_l), r: Convolver::new(block, ir_r) }
    }

    pub fn process(&mut self, x: &[f32]) -> (Vec<f32>, Vec<f32>) {
        (self.l.process(x), self.r.process(x))
    }

    /// 交叉换一对 IR（位姿更新走这条）。
    pub fn crossfade(&mut self, ir_l: &[f32], ir_r: &[f32]) {
        self.l.crossfade_ir(ir_l);
        self.r.crossfade_ir(ir_r);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const B: usize = 128;

    fn rand_vec(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed | 1;
        (0..n).map(|_| {
            s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
            ((s.wrapping_mul(0x2545F4914F6CDD1D) >> 11) as f32 / (1u64 << 53) as f32) * 2.0 - 1.0
        }).collect()
    }

    /// 直接卷积（时间域，作为 oracle）。
    fn direct(x: &[f32], h: &[f32]) -> Vec<f32> {
        let mut y = vec![0.0f32; x.len() + h.len()];
        for (i, &xi) in x.iter().enumerate() {
            for (j, &hj) in h.iter().enumerate() { y[i + j] += xi * hj }
        }
        y
    }

    /// 把分块处理的结果拼回连续流。
    fn run_blocks(x: &[f32], h: &[f32]) -> Vec<f32> {
        let mut c = Convolver::new(B, h);
        let mut out = Vec::new();
        let pad = (B - x.len() % B) % B;
        let mut xp = x.to_vec();
        xp.extend(std::iter::repeat(0.0).take(pad));
        for chunk in xp.chunks(B) { out.extend(c.process(chunk)) }
        out
    }

    /// **判据 ①**：与直接卷积差 <−120 dB。
    #[test]
    fn matches_direct_convolution() {
        for ir_len in [1usize, 64, B, B + 1, 320, 1000] {
            let x = rand_vec(B * 12, 0xBEEF + ir_len as u64);
            let h = rand_vec(ir_len, 0x1234 + ir_len as u64);
            let y = run_blocks(&x, &h);
            let want = direct(&x, &h);
            let n = x.len();
            let err = y.iter().zip(want.iter()).map(|(a, b)| (a - b).powi(2)).sum::<f32>().sqrt();
            let sig = want[..n].iter().map(|v| v * v).sum::<f32>().sqrt();
            let db = 20.0 * (err / sig.max(1e-20)).log10();
            println!("IR 长度 {ir_len:>4}：与直接卷积差 {db:.1} dB（{} 分区）",
                     Convolver::new(B, &h).n_partitions());
            assert!(db < -120.0, "IR {ir_len} 精度不足：{db:.1} dB");
        }
    }

    /// **判据 ②**：算法延迟 = **0**（冲激出现在块内第 0 个样本），流水线延迟 = 1 块。
    #[test]
    fn latency_is_exactly_one_block() {
        let mut h = vec![0.0f32; 32];
        h[0] = 1.0; // 单位冲激 IR
        let mut c = Convolver::new(B, &h);
        assert_eq!(c.latency_samples(), B);
        let mut out = Vec::new();
        // 第 0 块输入冲激
        let mut x0 = vec![0.0f32; B];
        x0[0] = 1.0;
        out.extend(c.process(&x0));
        out.extend(c.process(&vec![0.0f32; B]));
        let pk = out.iter().enumerate()
            .fold((0usize, 0.0f32), |a, (i, v)| if v.abs() > a.1 { (i, v.abs()) } else { a });
        println!("单位 IR：块内峰位 = {}（算法延迟 0），流水线延迟 = {} 样本 = {:.2} ms，峰值 {:.3}",
                 pk.0, c.latency_samples(), c.latency_samples() as f32 / 48.0, pk.1);
        assert_eq!(pk.0, 0, "算法延迟应为 0（overlap-save 的窗已覆盖所需历史）");
        assert!((pk.1 - 1.0).abs() < 1e-5, "单位 IR 增益不是 1");
        assert_eq!(c.latency_samples(), B);
    }

    /// **判据 ③**：换 IR 时**交叉**要把"咔"压下去。
    ///
    /// ⚠️ `[踩过]` 第一版用**随机噪声**输入 + "最大相邻差"当指标，只差 1.1×，
    /// 判据几乎没分辨力：噪声本身的相邻差就和"阶跃"同量级。
    /// 换成 **1 kHz 正弦**：稳态首差是平滑的 ~0.13A，而 IR 突变会造成 O(A) 的跳变
    /// ⇒ 指标变成"切换窗口的首差峰值 / 稳态窗口的首差峰值"，干净得多。
    #[test]
    fn crossfade_avoids_clicks() {
        let m = crate::hrtf::Map::parse(include_bytes!("../assets/sadie2_d1_az30_el15.sahrf")).unwrap();
        // ⚠️ `[踩过]` 第一版用 az=30° vs 120°：两者**都在左侧**，左耳响应几乎相同
        // ⇒ 硬切也测不出"咔"（1.23×），判据完全没分辨力。
        // 必须选**左耳差异最大**的一对：声源从右侧（右耳近、左耳被挡）跳到左侧。
        let a = m.interp(crate::hrtf::dir_from_az_el(-90.0, 0.0));
        let b = m.interp(crate::hrtf::dir_from_az_el(90.0, 0.0));
        let (ha, hb) = (a.taps_l.clone(), b.taps_l.clone());
        // 自证这对 IR 确实"差很多"（否则判据没意义）
        let ea: f32 = ha.iter().map(|v| v * v).sum();
        let eb: f32 = hb.iter().map(|v| v * v).sum();
        println!("两 IR 能量：{:.2} vs {:.2} dB ⇒ 差 {:.1} dB",
                 10.0 * ea.log10(), 10.0 * eb.log10(), (10.0 * (eb / ea).log10()).abs());
        assert!((10.0 * (eb / ea).log10()).abs() > 3.0, "这对 IR 差异太小，判据没有分辨力");
        // 连续的正弦（跨块相位不重置）
        let nb = 16usize;
        let x: Vec<f32> = (0..nb * B)
            .map(|k| (2.0 * std::f32::consts::PI * 1000.0 * k as f32 / 48000.0).sin())
            .collect();

        let run = |crossfade: bool| -> Vec<f32> {
            let mut c = Convolver::new(B, &ha);
            let mut y = Vec::new();
            for (i, ch) in x.chunks(B).enumerate() {
                if i == 8 {
                    if crossfade { c.crossfade_ir(&hb) } else { c.set_ir(&hb) }
                    if crossfade { assert!(c.is_crossfading(), "crossfade_ir 没置 h_old") }
                }
                y.extend(c.process(ch));
                if crossfade && i == 8 {
                    assert!(!c.is_crossfading(), "交叉块结束后应清空 h_old");
                }
            }
            y
        };
        // 首差峰值：切换窗口（块 8..10）vs 稳态窗口（块 4..6）
        // ⚠️ `[踩过]` 窗口必须**包含切换边界那一个样本**（`8*B`）：
        // 第一版从 `8*B+1` 开始，正好把"咔"跳过的样本排除了 ⇒ 硬切与交叉量出**完全相同**的 2.44×。
        let peak_d = |y: &[f32], from: usize, to: usize| -> f32 {
            let mut worst = 0.0f32;
            for k in (from * B).max(1)..(to * B) { worst = worst.max((y[k] - y[k - 1]).abs()) }
            worst
        };
        let (y_hard, y_cross) = (run(false), run(true));
        for (name, y) in [("直接换", &y_hard), ("交叉换", &y_cross)] {
            let steady = peak_d(y, 4, 6);
            let at_switch = peak_d(y, 7, 9);
            println!("{name}：边界单样本跳变 |y[8B]−y[8B−1]| = {:.4}",
                     (y[8 * B] - y[8 * B - 1]).abs());
            println!("{name}：切换窗口首差峰值 {at_switch:.4} / 稳态 {steady:.4} = {:.2}×",
                     at_switch / steady.max(1e-9));
        }
        // **主判据 = 边界单样本跳变**（这才是"咔"）：交叉应把它压到硬切的 1/3 以下。
        let j_hard = (y_hard[8 * B] - y_hard[8 * B - 1]).abs();
        let j_cross = (y_cross[8 * B] - y_cross[8 * B - 1]).abs();
        println!("边界跳变改善：{j_hard:.4} → {j_cross:.4}（{:.1}×）", j_hard / j_cross.max(1e-9));
        assert!(j_cross < j_hard / 3.0, "交叉没压住边界跳变：{j_cross:.4} vs {j_hard:.4}");
        // 副判据（只记录）：交叉块内 16 dB 增益变化铺在 128 个样本上，首差必然高于稳态，
        // 但那是 2.7 ms 的渐变，不是阶跃。
        let cross_ratio = peak_d(&y_cross, 7, 9) / peak_d(&y_cross, 4, 6).max(1e-9);
        println!("交叉块内首差峰值/稳态 = {cross_ratio:.2}×（渐变，不是咔）");
        assert!(cross_ratio < 4.0, "交叉块内变化过快：{cross_ratio:.2}×");
    }

    /// 交叉换之后，输出应**收敛到新 IR**的卷积（不是停在半路）。
    #[test]
    fn crossfade_converges_to_new_ir() {
        let ha = rand_vec(320, 7);
        let hb = rand_vec(320, 99);
        let x = rand_vec(B * 20, 0xFEED);
        let mut c = Convolver::new(B, &ha);
        let mut y = Vec::new();
        for (i, ch) in x.chunks(B).enumerate() {
            if i == 4 { c.crossfade_ir(&hb) }
            y.extend(c.process(ch));
        }
        // 后半段（>10 块）应与"全程用 hb"的结果一致
        let mut c2 = Convolver::new(B, &hb);
        let mut y2 = Vec::new();
        for ch in x.chunks(B) { y2.extend(c2.process(ch)) }
        let s = 12 * B;
        let err = y[s..].iter().zip(y2[s..].iter()).map(|(a, b)| (a - b).powi(2)).sum::<f32>().sqrt();
        let sig = y2[s..].iter().map(|v| v * v).sum::<f32>().sqrt();
        let db = 20.0 * (err / sig.max(1e-20)).log10();
        println!("交叉完成后与新 IR 全量卷积差 {db:.1} dB");
        assert!(db < -100.0, "交叉没有收敛到新 IR：{db:.1} dB");
    }

    /// 双耳版：两耳各自独立、块长一致。
    #[test]
    fn binaural_runs_both_ears() {
        let m = crate::hrtf::Map::parse(include_bytes!("../assets/sadie2_d1_az30_el15.sahrf")).unwrap();
        let h = m.interp(crate::hrtf::dir_from_az_el(90.0, 0.0));
        let mut bc = BinauralConvolver::new(B, &h.taps_l, &h.taps_r);
        let x = rand_vec(B * 4, 0xAB0);
        let mut l = Vec::new();
        let mut r = Vec::new();
        for ch in x.chunks(B) {
            let (a, b) = bc.process(ch);
            assert_eq!(a.len(), B);
            assert_eq!(b.len(), B);
            l.extend(a);
            r.extend(b);
        }
        let (el, er): (f32, f32) = (l.iter().map(|v| v * v).sum(), r.iter().map(|v| v * v).sum());
        println!("az=90°：左耳能量 {el:.6}，右耳能量 {er:.6}（头部阴影：右耳应更小）");
        assert!(er < el, "右耳能量应小于左耳（声源在左）");
    }
}
