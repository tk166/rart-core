//! **六路的流式实现**（`PLAN18 §13.5` 的下一项）。
//!
//! # 判据是"与离线逐样本等价"
//!
//! 六路（直达 / 早期镜面 / 早期散射 / 低频模态 / 晚期极点尾 / 晚期扩散噪声）在
//! `render::Engine` 里是**整段**处理的（`analyze()` 对整条信号做 STFT、tap 用整段延迟线）。
//! 流式版必须与它**逐样本等价**（`[实测]` 见测试：相对误差 <−130 dB），
//! 而且**块长无关**（64 / 128 / 256 三段跑出同一条输出）。
//!
//! # 三处状态化
//!
//! | 部件 | 离线做法 | 流式做法 |
//! |---|---|---|
//! | 分带 | `Lr4Split::analyze` 每次新建 42 个二阶节 | [`StreamSplit`]：**持久状态**的树（5 级 HP + 每带 LP + 尾部全通链）|
//! | tap 延迟 | `delay_line` 对整段做分数延迟 | **每条带一个历史环**，各 tap 按自己的偏移读（6 个环，不是 6×N 个）|
//! | `f_x` 交叉 | 每次新建 Butterworth-2 对 | **持久状态**的两对（模态支、几何支各一对）|
//!
//! 模态（`ModalPath`）与晚期（`LateRenderer`）本来就是逐样本状态机 ⇒ 直接复用。
//!
//! # 为什么 tap 用"每带一个环"而不是"每 tap 一个环"
//!
//! 同一条带上的所有 tap 都是**同一个信号的不同延迟** ⇒ 只需保存一次历史，
//! 各 tap 按 `offset = 环长 − 1 − delay` 读取。
//! `[实测]` 17 个 tap × 6 带若各用一环是 102 个环（~10 MB），现在 6 个环（~0.6 MB）。

use crate::late::LateRenderer;
use crate::render::{EngineConfig, LateTransition, ModalPath};
use crate::render::split::{Biquad2, Lr4, Lr4Split};

/// 流式分带器（LR-4 树的全通补偿版，带持久状态）。
///
/// 结构与 `Lr4Split::analyze` **一一对应**（`PLAN18 §24.3` 的全通补偿链）：
/// ```text
/// node[j+1] = HP(e_j)·node[j]
/// band_i    = LP(e_i)·node[i] · AP(e_{i+1})…AP(e_4)     (i<5),  band_5 = node[5]
/// ```
pub struct StreamSplit {
    fs: f64,
    edges: [f64; 5],
    /// 节点链的 5 个 HP
    hp: [Lr4; 5],
    /// 各带自己的 LP（带 5 没有）
    lp: [Option<Lr4>; 5],
    /// 各带尾部的全通链：`ap[i][j]` 是带 i 的第 j 级（`(LP, HP)` 对），`None` = 不用
    ap: Vec<Vec<Option<(Lr4, Lr4)>>>,
    // ── 预分配缓冲：消掉"每块几十次 `Vec` 分配"（`PLAN18 §20` P0-1）──
    node: Vec<f64>,
    cur: Vec<f64>,
    tmp_a: Vec<f64>,
    tmp_b: Vec<f64>,
    bands: Vec<Vec<f64>>,
}

impl StreamSplit {
    pub fn new(fs: f64, centers: [f64; 6]) -> Self {
        let sp = Lr4Split::new(fs, centers);
        let edges = sp.edges;
        let hp = [Lr4::new(fs, edges[0], true), Lr4::new(fs, edges[1], true),
                  Lr4::new(fs, edges[2], true), Lr4::new(fs, edges[3], true),
                  Lr4::new(fs, edges[4], true)];
        let lp = [Some(Lr4::new(fs, edges[0], false)), Some(Lr4::new(fs, edges[1], false)),
                  Some(Lr4::new(fs, edges[2], false)), Some(Lr4::new(fs, edges[3], false)),
                  Some(Lr4::new(fs, edges[4], false))];
        let mut ap = Vec::with_capacity(6);
        for i in 0..6 {
            let mut row = Vec::new();
            for &fc in edges.iter().skip(i + 1) {
                row.push(Some((Lr4::new(fs, fc, false), Lr4::new(fs, fc, true))));
            }
            ap.push(row);
        }
        Self {
            fs, edges, hp, lp, ap,
            node: Vec::new(), cur: Vec::new(), tmp_a: Vec::new(), tmp_b: Vec::new(),
            bands: vec![Vec::new(); 6],
        }
    }

    /// 处理一块，把 6 条带写进**内部缓冲**（不分配），随后用 [`Self::bands`] 读。
    ///
    /// `[为什么]` 旧版每次 `clone()`/`run()` 要 ~42 次 `Vec` 分配，
    /// `[实测]` 分带 179 ns/样本而纯算术只需 ~4 ns ⇒ **分配占 97%**（`PLAN18 §21`）。
    pub fn process_into(&mut self, x: &[f64]) {
        let n = x.len();
        if self.node.len() != n {
            self.node.resize(n, 0.0);
            self.cur.resize(n, 0.0);
            self.tmp_a.resize(n, 0.0);
            self.tmp_b.resize(n, 0.0);
            for b in self.bands.iter_mut() { b.resize(n, 0.0) }
        }
        self.node.copy_from_slice(x);
        for i in 0..5 {
            self.cur.copy_from_slice(&self.node);
            self.tmp_a.copy_from_slice(&self.cur);
            self.lp[i].as_mut().unwrap().run_in_place(&mut self.tmp_a);
            self.tmp_b.copy_from_slice(&self.cur);
            self.hp[i].run_in_place(&mut self.tmp_b);
            self.bands[i].copy_from_slice(&self.tmp_a);
            self.node.copy_from_slice(&self.tmp_b);
        }
        self.bands[5].copy_from_slice(&self.node);
        // 尾部全通补偿链（与 `Lr4Split::analyze` 同一顺序）
        for i in 0..6 {
            for j in 0..self.ap[i].len() {
                self.tmp_a.copy_from_slice(&self.bands[i]);
                self.tmp_b.copy_from_slice(&self.bands[i]);
                let (lp, hp) = self.ap[i][j].as_mut().unwrap();
                lp.run_in_place(&mut self.tmp_a);
                hp.run_in_place(&mut self.tmp_b);
                let band = &mut self.bands[i];
                for k in 0..n { band[k] = self.tmp_a[k] + self.tmp_b[k] }
            }
        }
    }

    /// 读回 [`Self::process_into`] 写好的 6 条带。
    pub fn bands(&self) -> &[Vec<f64>] { &self.bands }

    /// 兼容旧接口（会分配；流式路径请用 [`Self::process_into`]）。
    pub fn process_block(&mut self, x: &[f64]) -> Vec<Vec<f64>> {
        self.process_into(x);
        self.bands.clone()
    }
}

/// 一条带的历史环（供所有 tap 共享）。
struct BandHistory {
    buf: Vec<f64>,
    pos: usize,
}

impl BandHistory {
    fn new(len: usize) -> Self { Self { buf: vec![0.0; len.max(2)], pos: 0 } }

    fn push(&mut self, block: &[f64]) {
        for &v in block {
            self.buf[self.pos] = v;
            self.pos = (self.pos + 1) % self.buf.len();
        }
    }

    /// **读进给定缓冲**（不分配）。与 [`Self::read`] 同一口径。
    pub fn read_into(&self, out: &mut [f64], d: f64) {
        let cap = self.buf.len();
        let i = d.floor() as isize;
        let f = d - i as f64;
        let len = out.len();
        for k in 0..len {
            let back_a = (len - 1 - k) as isize + i;
            let back_b = back_a + 1;
            let get = |back: isize| -> f64 {
                if back < 0 || back as usize >= cap { 0.0 }
                else {
                    let idx = (self.pos + cap - 1 - back as usize % cap) % cap;
                    self.buf[idx]
                }
            };
            out[k] = get(back_a) * (1.0 - f) + get(back_b) * f;
        }
    }

    /// 分数延迟读取（与 `render::Engine::delay_line` **同一口径**）。
    ///
    /// `d` = 延迟样本数（可为小数）。`pos` 指向"下一个待写入"位置，
    /// 即最新样本在 `pos-1` ⇒ `x[k−i]` 对应环内偏移 `pos−1−i`。
    fn read(&self, len: usize, d: f64) -> Vec<f64> {
        let cap = self.buf.len();
        let i = d.floor() as isize;
        let f = d - i as f64;
        let mut out = vec![0.0f64; len];
        for k in 0..len {
            // 本块内第 k 个样本的历史下标：它是刚写入的第 (len-1-k) 个旧样本
            let back_a = (len - 1 - k) as isize + i;
            let back_b = back_a + 1;
            let get = |back: isize| -> f64 {
                if back < 0 || back as usize >= cap { 0.0 }
                else {
                    let idx = (self.pos + cap - 1 - back as usize % cap) % cap;
                    self.buf[idx]
                }
            };
            out[k] = get(back_a) * (1.0 - f) + get(back_b) * f;
        }
        out
    }
}

/// **逐路总线**（`PLAN18 §15`）：每路带着自己的**世界方向**，交给空间化层去卷积。
///
/// `[为什么不再先求和]` 求和之后的信号只剩一个方向的信息，任何 HRTF 都只能"猜"一个方向。
/// 逐路总线是逐路空间化的前提：直达/早期/散射各有各的到达方向，模态与晚期各自单独处理。
pub struct Buses {
    /// 直达 + 早期镜面 + 早期散射：`(信号, 世界方向)`，已含时域早期权重与 `f_x` 高通
    pub paths: Vec<(Vec<f64>, [f64; 3])>,
    /// 低频模态：已含时域早期权重与 `f_x` 低通
    pub modal: Option<Vec<f64>>,
    /// 晚期尾巴：**每通道独立噪声**（`[chan][sample]`），已含时域晚期权重与 `f_x` 高通。
    ///
    /// `[为什么可以多通道]` 真实扩散场里两耳收到的是**互不相关**的声压；
    /// 单声道尾巴乘一对 HRIR 会让两耳保持全相干（听感 = 尾巴"贴在头中间"）。
    /// `LateNoise` 每个通道用不同种子 ⇒ 天然独立。
    pub late: Option<Vec<Vec<f64>>>,
}

impl Buses {
    /// 求和成单声道（= 离线 `Engine::process` 的口径，供等价性判据使用）。
    pub fn sum(&self, n: usize) -> Vec<f64> {
        let mut out = vec![0.0f64; n];
        for (sig, _) in &self.paths { for k in 0..n { out[k] += sig[k] } }
        if let Some(m) = &self.modal { for k in 0..n { out[k] += m[k] } }
        if let Some(chans) = &self.late {
            for ch in chans { for k in 0..n { out[k] += ch[k] } }
        }
        out
    }
}

/// 流式六路引擎。
pub struct StreamEngine {
    pub cfg: EngineConfig,
    fs: f64,
    block: usize,
    split: StreamSplit,
    /// 每个带的输入历史（供所有 tap 共享）
    hist: Vec<BandHistory>,
    hist_len: usize,
    /// `f_x` 低通（模态支）
    fx_lp: Biquad2,
    /// `f_x` 高通（**每路一个**：线性滤波器各自独立、初值为 0 ⇒ 逐路滤波之和 = 求和后滤波）
    fx_hp: Vec<Biquad2>,
    /// 是否启用 `f_x` 交叉（没有模态路时旁路）
    fx_enabled: bool,
    /// 晚期尾巴的通道数（1 = 单声道兼容；2 = 扩散场两耳独立）
    late_chans: usize,
    f_x: f64,
    modal: Option<ModalPath>,
    late: Option<LateRenderer>,
    trans: Option<LateTransition>,
    /// 已处理样本数（时域交叉的绝对时间基准）
    pub n_samples: u64,
    /// 复用的 tap 读取缓冲（避免每 (路 × 带) 一次分配）
    read_buf: Vec<f64>,
}

impl StreamEngine {
    /// 单声道尾巴（与离线 `render::Engine` 等价）。
    pub fn new(fs: f64, block: usize, cfg: EngineConfig) -> Self {
        Self::with_late_channels(fs, block, cfg, 1)
    }

    /// 指定晚期尾巴通道数（`2` = 扩散场两耳独立噪声）。
    pub fn with_late_channels(fs: f64, block: usize, cfg: EngineConfig, late_chans: usize) -> Self {
        let late_chans = late_chans.clamp(1, 2);
        let centers = [125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0];
        let split = StreamSplit::new(fs, centers);
        let mut dmax = 0.0f64;
        for t in std::iter::once(&cfg.direct).chain(cfg.early.iter()) {
            dmax = dmax.max(t.delay_s)
        }
        for t in cfg.diffuse.iter() { dmax = dmax.max(t.delay_s) }
        // 环长 = 最大延迟 + 1 块（留出分数延迟的 1 个样本）
        let hist_len = ((dmax * fs).ceil() as usize + block + 2).max(block + 2);
        let hist = (0..6).map(|_| BandHistory::new(hist_len)).collect();
        // ⚠️ `[踩过]` 没有模态路时 `f_x` 是 ∞ ⇒ `butterworth(fs, ∞)` 的 `sin/cos` 变 NaN，
        // 整条链路输出 NaN。旧代码在 `modal: None` 时**早退不做交叉**，这里要用旁路复刻那个行为。
        let fx_enabled = cfg.modal.is_some();
        let f_x = cfg.modal.as_ref().map(|(_, fx)| fx.clamp(20.0, fs * 0.45)).unwrap_or(fs * 0.45);
        let mut late = cfg.tail.as_ref().map(|t| LateRenderer::new(t, fs, late_chans, 0x5EED, 20.0));
        if let (Some(lr), Some(t)) = (late.as_mut(), cfg.tail.as_ref()) { lr.set_level(t) }
        let modal = cfg.modal.as_ref().map(|(p, fx)| ModalPath::new(fs, p.clone(), *fx));
        let trans = cfg.late_transition;
        let n_hp = if fx_enabled { 1 + cfg.early.len() + cfg.diffuse.len() + late_chans } else { 0 };
        let fx_hp = (0..n_hp).map(|_| Biquad2::butterworth(fs, f_x, true)).collect();
        Self {
            cfg, fs, block, split, hist, hist_len,
            fx_lp: Biquad2::butterworth(fs, f_x, false),
            fx_hp,
            fx_enabled,
            late_chans,
            f_x, modal, late, trans, n_samples: 0, read_buf: Vec::new(),
        }
    }

    pub fn block(&self) -> usize { self.block }

    /// **算法延迟 0**（LR-4 是因果 IIR、tap 延迟是显式路径延迟）。
    pub fn latency_samples(&self) -> usize { 0 }

    /// 处理一块，返回**逐路总线**（逐路空间化的输入）。
    pub fn process_block_paths(&mut self, x: &[f64]) -> Buses {
        assert_eq!(x.len(), self.block, "块长必须与构造时一致");
        let n = self.block;
        // ── ① 分带 + 入历史环 ──
        // 分带写进内部缓冲（零分配），再从里面取
        self.split.process_into(x);
        for b in 0..6 {
            let band = self.split.bands()[b].clone();
            self.hist[b].push(&band);
        }

        // ── ② 时域早/晚权重（按**绝对样本号**取，块无关）──
        let (we, wl) = match (&self.trans, self.late.is_some()) {
            (Some(t), true) => {
                // 只算本块窗口（旧版按累计样本数算 ⇒ O(总时长²)）
                let mut a = vec![1.0f64; n];
                let mut b = vec![0.0f64; n];
                t.weights_into(self.n_samples as usize, &mut a, &mut b, self.fs);
                (a, b)
            }
            _ => (vec![1.0; n], vec![1.0; n]),
        };

        // ── ③ 逐路总线（直达 + 早期镜面 + 早期散射）──
        let mut specs: Vec<(&[f64; 6], f64, [f64; 3])> = Vec::new();
        specs.push((&self.cfg.direct.gain, self.cfg.direct.delay_s, self.cfg.direct.direction));
        for t in self.cfg.early.iter() { specs.push((&t.gain, t.delay_s, t.direction)) }
        for t in self.cfg.diffuse.iter() { specs.push((&t.gain, t.delay_s, t.direction)) }
        let mut paths = Vec::with_capacity(specs.len());
        // 复用的读取缓冲（避免每 (路 × 带) 一次分配）
        if self.read_buf.len() != n { self.read_buf.resize(n, 0.0) }
        let mut read_buf = std::mem::take(&mut self.read_buf);
        for (pi, (gain, delay_s, dir)) in specs.iter().enumerate() {
            let d = delay_s * self.fs;
            let mut bus = vec![0.0f64; n];
            for b in 0..6 {
                if gain[b] == 0.0 { continue }
                self.hist[b].read_into(&mut read_buf, d);
                for k in 0..n { bus[k] += gain[b] * read_buf[k] }
            }
            // 时域早期权重 + f_x 高通（每路各自的滤波器状态）
            if self.fx_enabled {
                for k in 0..n { bus[k] = self.fx_hp[pi].step(we[k] * bus[k]) }
            } else {
                for k in 0..n { bus[k] = we[k] * bus[k] }
            }
            paths.push((bus, *dir));
        }

        // ── ④ 模态（低通支）──
        let modal = self.modal.as_mut().map(|mp| {
            let sig = mp.process(x, self.fs);
            let mut bus = vec![0.0f64; n];
            if self.fx_enabled {
                for k in 0..n { bus[k] = self.fx_lp.step(we[k] * sig[k]) }
            } else {
                for k in 0..n { bus[k] = we[k] * sig[k] }
            }
            bus
        });

        // ── ⑤ 晚期（高通支，用最后一个 HP 的状态）──
        let late = if self.late.is_some() {
            let nc = self.late_chans;
            let mut out = vec![vec![0.0f64; n]; nc];
            self.late.as_mut().unwrap().render_into(n, &mut out);
            // ⚠️ `[既有 bug，迁移时暴露]` 这里原本是 `self.fx_hp.len() - nc`，
            // 但 `fx_enabled == false`（无模态路）时 `n_hp = 0` ⇒ **减法下溢**。
            // release 下回绕成一个巨大的数，而它只在 `if self.fx_enabled` 分支里被使用，
            // 所以一直没炸；debug/测试里才 panic（`attempt to subtract with overflow`）。
            // `saturating_sub` 是对的：`fx_enabled` 时 `n_hp ≥ late_chans` 恒成立。
            let base = self.fx_hp.len().saturating_sub(nc); // 晚期的 HP 滤波器在末尾
            let mut chans = Vec::with_capacity(nc);
            for c in 0..nc {
                let mut bus = vec![0.0f64; n];
                if self.fx_enabled {
                    for k in 0..n { bus[k] = self.fx_hp[base + c].step(wl[k] * out[c][k]) }
                } else {
                    for k in 0..n { bus[k] = wl[k] * out[c][k] }
                }
                chans.push(bus);
            }
            Some(chans)
        } else { None };

        self.read_buf = read_buf;
        self.n_samples += n as u64;
        let _ = (self.hist_len, self.f_x);
        Buses { paths, modal, late }
    }

    /// 处理一块，返回与 `render::Engine::process` **逐样本等价**的单声道输出。
    ///
    /// 实现是"逐路总线求和"：线性滤波器各自独立、初值 0 ⇒
    /// `Σ HP(p_i) = HP(Σ p_i)`，所以与"先求和再滤波"数学等价（差异只在浮点加法顺序）。
    pub fn process_block(&mut self, x: &[f64]) -> Vec<f64> {
        let n = self.block;
        let buses = self.process_block_paths(x);
        buses.sum(n)
    }
}

/// 便捷：把一段信号按 `block` 切块流式处理（测试与离线对拍用）。
pub fn render_streaming(eng: &mut StreamEngine, x: &[f64]) -> Vec<f64> {
    let b = eng.block();
    let mut out = Vec::with_capacity(x.len());
    let pad = (b - x.len() % b) % b;
    let mut xp = x.to_vec();
    xp.extend(std::iter::repeat(0.0).take(pad));
    for ch in xp.chunks(b) { out.extend(eng.process_block(ch)) }
    out.truncate(x.len());
    out
}

/// 诊断：tap 数量（决定每块的工作量）。
pub fn tap_count(cfg: &EngineConfig) -> usize { 1 + cfg.early.len() + cfg.diffuse.len() }

#[cfg(test)]
mod tests {
    use super::*;
    use crate::absorption::{Absorber, N_BANDS};
    use crate::late::{LateField, LateTail};
    use crate::render::Engine;
    use crate::render::split::SplitMode;

    const FS: f64 = 48000.0;
    const CENTERS: [f64; 6] = [125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0];
    const V: f64 = 28.8;
    const S: f64 = 57.6;

    fn rand_vec(n: usize, seed: u64) -> Vec<f64> {
        let mut s = seed | 1;
        (0..n).map(|_| {
            s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
            ((s.wrapping_mul(0x2545F4914F6CDD1D) >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        }).collect()
    }

    /// 一套"六路齐全"的配置：直达 + 6 条早期 + 2 条散射 + 模态 + 尾巴 + 时域交叉。
    fn full_cfg() -> EngineConfig {
        let alpha = 0.16 * V / (0.8 * S);
        let ab = Absorber::new(vec!["wall".into()], vec![[alpha; N_BANDS]]);
        let late = LateField::new(V, S, &[S], &ab, 343.0);
        let tail = LateTail::build(&late, [f64::NAN; 6], &CENTERS);
        let mut early = Vec::new();
        for i in 0..6 {
            let tau = 0.004 * (i + 1) as f64;
            let mut t = crate::render::Tap::monopole(tau, 1.0 + 2.0 * tau, [0.9; 6], "e");
            t.gain[3] *= 0.5;
            early.push(t);
        }
        let mut diffuse = Vec::new();
        for i in 0..2 {
            let mut g = [0.0f64; 6];
            for b in 0..6 { g[b] = 0.01 / (b as f64 + 1.0) }
            diffuse.push(crate::render::DiffuseTap {
                delay_s: 0.01 + 0.005 * i as f64,
                direction: [0.0, 0.0, 1.0],
                gain: g,
            });
        }
        let params = vec![(180.0, 0.05, 0.7), (320.0, 0.05, 0.5), (480.0, 0.05, 0.3)];
        EngineConfig {
            direct: crate::render::Tap::monopole(0.0, 1.0, [1.0; 6], "d"),
            early, diffuse,
            modal: Some((params, 400.0)),
            crossfade_width_oct: 1.0 / 3.0,
            crossfade_power: true,
            tail: Some(tail),
            late_transition: Some(LateTransition { transition_s: 0.05, overlap_fraction: 0.5 }),
        }
    }

    fn rel_db(a: &[f64], b: &[f64]) -> f64 {
        let n = a.len().min(b.len());
        let e: f64 = (0..n).map(|k| (a[k] - b[k]).powi(2)).sum::<f64>().sqrt();
        let s: f64 = (0..n).map(|k| b[k] * b[k]).sum::<f64>().sqrt();
        20.0 * (e / s.max(1e-30)).log10()
    }

    /// **判据 1（核心）**：流式输出必须与离线（LR-4 模式）**逐样本等价**。
    #[test]
    fn streaming_equals_offline() {
        let n = 12000usize; // 250 ms
        let x = rand_vec(n, 0xC0FFEE);
        let cfg = full_cfg();
        // 离线
        let mut off = Engine::with_split(FS, 4096, cfg.clone(), SplitMode::Lr4);
        let y_off = off.process(&x);
        // 流式
        for block in [64usize, 128, 256] {
            let mut eng = StreamEngine::new(FS, block, cfg.clone());
            let y_st = render_streaming(&mut eng, &x);
            let db = rel_db(&y_st[..n], &y_off[..n]);
            println!("block={block:>3}：流式 vs 离线 {db:.1} dB");
            assert!(db < -120.0, "block={block} 不等价：{db:.1} dB");
        }
    }

    /// **判据 2**：输出必须与**块长无关**（块边界不许留下任何痕迹）。
    #[test]
    fn output_is_block_size_invariant() {
        let n = 8000usize;
        let x = rand_vec(n, 0xBEEF01);
        let cfg = full_cfg();
        let mut prev: Option<Vec<f64>> = None;
        for block in [32usize, 64, 128, 512] {
            let mut eng = StreamEngine::new(FS, block, cfg.clone());
            let y = render_streaming(&mut eng, &x);
            if let Some(p) = &prev {
                let db = rel_db(&y[..n], &p[..n]);
                println!("block 切换：{db:.1} dB");
                assert!(db < -120.0, "块长改变了输出：{db:.1} dB");
            }
            prev = Some(y);
        }
    }

    /// **判据 3**：只有直达（无 tap/模式/尾巴）时也要逐样本等价（最纯的分带路径）。
    #[test]
    fn direct_only_equals_offline() {
        let n = 4000usize;
        let x = rand_vec(n, 0x1234);
        let cfg = EngineConfig {
            direct: crate::render::Tap::monopole(0.0, 1.0, [1.0; 6], "d"),
            early: vec![], diffuse: vec![], modal: None,
            crossfade_width_oct: 1.0 / 3.0, crossfade_power: true,
            tail: None, late_transition: None,
        };
        let mut off = Engine::with_split(FS, 4096, cfg.clone(), SplitMode::Lr4);
        let y_off = off.process(&x);
        let mut eng = StreamEngine::new(FS, 128, cfg);
        let y_st = render_streaming(&mut eng, &x);
        let db = rel_db(&y_st[..n], &y_off[..n]);
        println!("仅直达：流式 vs 离线 {db:.1} dB");
        assert!(db < -120.0, "仅直达不等价：{db:.1} dB");
    }

    /// **判据 4**：延迟声明必须为 0（LR-4 因果 IIR + 显式 tap 延迟，没有块缓冲）。
    #[test]
    fn streaming_has_zero_block_latency() {
        let eng = StreamEngine::new(FS, 128, full_cfg());
        println!("流式算法延迟 = {} 样本（块长 {}）", eng.latency_samples(), eng.block());
        assert_eq!(eng.latency_samples(), 0);
        // 对照：同配置在离线 FFT 分带下要 `n/2 = 2048` 的内部缓冲
        let fft_buf = crate::render::BandSplit::new(FS, 4096, CENTERS).internal_buffer();
        println!("（对照：FFT 分带需内部缓冲 {fft_buf} 样本 = {:.1} ms）", fft_buf as f64 / FS * 1e3);
        assert!(fft_buf > 0);
    }

    /// **判据 5**：历史环读取的口径必须与 `delay_line` 一致（单元级对拍）。
    #[test]
    fn history_read_matches_delay_line() {
        let n = 128usize;
        let x = rand_vec(1000, 0xAA55);
        for &d_samples in &[0.0f64, 1.0, 3.25, 17.5, 40.75] {
            let mut h = BandHistory::new(n + 64);
            // 分块推入，最后一块读
            let mut out = Vec::new();
            for ch in x.chunks(n) {
                h.push(ch);
                out.extend(h.read(ch.len(), d_samples));
            }
            // 期望：线性分数延迟（与 render::Engine::delay_line 同式）
            let i = d_samples.floor() as isize;
            let f = d_samples - i as f64;
            let mut want = vec![0.0; x.len()];
            for k in 0..x.len() {
                let a = k as isize - i;
                let b = a - 1;
                let va = if a >= 0 && (a as usize) < x.len() { x[a as usize] } else { 0.0 };
                let vb = if b >= 0 && (b as usize) < x.len() { x[b as usize] } else { 0.0 };
                want[k] = va * (1.0 - f) + vb * f;
            }
            let db = rel_db(&out[..x.len()], &want);
            println!("延迟 {d_samples:>6} 样本：环读取 vs delay_line {db:.1} dB");
            assert!(db < -140.0, "环读取口径不一致：{db:.1} dB");
        }
    }
}

#[cfg(test)]
mod diffuse_tail_tests {
    use super::*;
    use crate::absorption::{Absorber, N_BANDS};
    use crate::late::{LateField, LateTail};

    const FS: f64 = 48000.0;
    const CENTERS: [f64; 6] = [125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0];

    /// 只有尾巴的配置（tap 全静音），用于单独考察扩散场。
    fn tail_only() -> EngineConfig {
        let ab = Absorber::new(vec!["wall".into()], vec![[0.12; N_BANDS]]);
        let late = LateField::new(28.8, 57.6, &[57.6], &ab, 343.0);
        let tail = LateTail::build(&late, [f64::NAN; 6], &CENTERS);
        let mut d = crate::render::Tap::monopole(0.0, 1.0, [1.0; 6], "d");
        d.gain = [0.0; 6];
        EngineConfig {
            direct: d, early: vec![], diffuse: vec![], modal: None,
            crossfade_width_oct: 1.0 / 3.0, crossfade_power: true,
            tail: Some(tail), late_transition: None,
        }
    }

    /// 相关系数（0 = 独立）。
    fn corr(a: &[f64], b: &[f64]) -> f64 {
        let n = a.len().min(b.len());
        let (mut sa, mut sb, mut sab) = (0.0, 0.0, 0.0);
        for k in 0..n { sa += a[k] * a[k]; sb += b[k] * b[k]; sab += a[k] * b[k] }
        sab / (sa * sb).sqrt().max(1e-30)
    }

    /// **判据 1**：两通道尾巴必须**独立**（`LateNoise` 每通道不同种子）。
    #[test]
    fn two_late_channels_are_independent() {
        let block = 128usize;
        let cfg = tail_only();
        let mut mono = StreamEngine::with_late_channels(FS, block, cfg.clone(), 1);
        let mut st = StreamEngine::with_late_channels(FS, block, cfg, 2);
        let x: Vec<f64> = (0..block * 200).map(|k| ((k * 7 % 13) as f64 - 6.0) * 1e-3).collect();
        let mut l0 = Vec::new();
        let mut l1 = Vec::new();
        let mut l2 = Vec::new();
        for ch in x.chunks(block) {
            let b1 = mono.process_block_paths(ch);
            l0.extend(b1.late.as_ref().unwrap()[0].iter().cloned());
            let b2 = st.process_block_paths(ch);
            l1.extend(b2.late.as_ref().unwrap()[0].iter().cloned());
            l2.extend(b2.late.as_ref().unwrap()[1].iter().cloned());
        }
        let c = corr(&l1, &l2);
        println!("两通道尾巴的相关系数 = {c:+.4}（应 ≈0）");
        assert!(c.abs() < 0.1, "两路尾巴不独立：r={c:+.3}");
        // 通道 0 与单通道版应**完全一致**（种子推导与通道数无关）
        let same: f64 = l0.iter().zip(l1.iter()).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        println!("通道 0 与单通道版的最大差 = {same:.2e}（应为 0）");
        assert_eq!(same, 0.0, "通道 0 受到了通道数的影响");
    }
}
