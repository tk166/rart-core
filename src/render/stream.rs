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

use crate::late::FdnLate;
use crate::render::{EngineConfig, LateTransition, ModalDrive, ModalPath};
use crate::render::split::{Butter3, Lr4, Lr4Split};

/// 流式分带器（LR-4 树的全通补偿版，带持久状态）。
///
/// 结构与 `Lr4Split::analyze` **一一对应**（`PLAN18 §24.3` 的全通补偿链）：
/// ```text
/// node[j+1] = HP(e_j)·node[j]
/// band_i    = LP(e_i)·node[i] · AP(e_{i+1})…AP(e_4)     (i<5),  band_5 = node[5]
/// ```
pub struct StreamSplit {
    #[allow(dead_code)]
    fs: f64,
    #[allow(dead_code)]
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

    /// 预分配到块长 `n`，保证第 0 块调用 [`Self::process_into`] 时零堆分配。
    pub fn reserve_block(&mut self, n: usize) {
        if self.node.len() != n {
            self.node.resize(n, 0.0);
            self.cur.resize(n, 0.0);
            self.tmp_a.resize(n, 0.0);
            self.tmp_b.resize(n, 0.0);
            for b in self.bands.iter_mut() { b.resize(n, 0.0) }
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

    /// 零分配复制另一台同采样率分带器的内部 IIR 滤波状态（供热切换预热新引擎，消除冷启动瞬态）。
    pub fn copy_state_from(&mut self, other: &StreamSplit) {
        if (self.fs - other.fs).abs() > 0.5 || self.ap.len() != other.ap.len() {
            return;
        }
        self.hp = other.hp;
        self.lp = other.lp;
        for (dst_row, src_row) in self.ap.iter_mut().zip(other.ap.iter()) {
            let m = dst_row.len().min(src_row.len());
            dst_row[..m].copy_from_slice(&src_row[..m]);
        }
    }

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

    /// 零分配拷贝源历史环中最近的 `min(self.cap, src.cap)` 个样本，保持严格时间序
    /// （供漫游热切换时预热新早期反射延迟环，避免新引擎第 0 块读到全零）。
    fn copy_recent_from(&mut self, src: &BandHistory) {
        let dst_cap = self.buf.len();
        let src_cap = src.buf.len();
        if dst_cap == 0 || src_cap == 0 {
            return;
        }
        self.buf.fill(0.0);
        let n = dst_cap.min(src_cap);
        for back in 0..n {
            let src_idx = (src.pos + src_cap - 1 - back) % src_cap;
            let dst_idx = n - 1 - back;
            self.buf[dst_idx] = src.buf[src_idx];
        }
        self.pos = n % dst_cap;
    }

    /// 按需扩容历史环并完整保留最近的时间序样本（仅在更远新反射延迟超出当前环长时触发）。
    fn ensure_len(&mut self, min_len: usize) {
        if min_len <= self.buf.len() {
            return;
        }
        let mut next = BandHistory::new(min_len);
        next.copy_recent_from(self);
        *self = next;
    }

    /// **读进给定缓冲**（不分配；4 点三次 Lagrange 分数延迟，消除 2 点线性插值在高频的 -3..-16 dB 滚降）。
    pub fn read_into(&self, out: &mut [f64], d: f64) {
        let cap = self.buf.len();
        let i = d.floor() as isize;
        let f = d - i as f64;
        let len = out.len();
        let get = |back: isize| -> f64 {
            if back < 0 || back as usize >= cap {
                0.0
            } else {
                let idx = (self.pos + cap - 1 - (back as usize) % cap) % cap;
                self.buf[idx]
            }
        };
        if f < 1e-12 {
            for k in 0..len {
                let back = (len - 1 - k) as isize + i;
                out[k] = get(back);
            }
            return;
        }
        if i <= 0 {
            // 延迟不足 1 样本时，4 点居中核的 y[-1] 为未来样本；退回严格因果 2 点线性以保持块长无关
            for k in 0..len {
                let back_a = (len - 1 - k) as isize + i;
                out[k] = get(back_a) * (1.0 - f) + get(back_a + 1) * f;
            }
            return;
        }
        // 4 点居中 Lagrange 权重：插值节点 [-1, 0, +1, +2]（对应 x[k-i+1..k-i-2]，全因果）
        let wm1 = -f * (f - 1.0) * (f - 2.0) / 6.0;
        let w0 = (f + 1.0) * (f - 1.0) * (f - 2.0) / 2.0;
        let w1 = -(f + 1.0) * f * (f - 2.0) / 2.0;
        let w2 = (f + 1.0) * f * (f - 1.0) / 6.0;
        for k in 0..len {
            let back_a = (len - 1 - k) as isize + i;
            out[k] = wm1 * get(back_a - 1)
                + w0 * get(back_a)
                + w1 * get(back_a + 1)
                + w2 * get(back_a + 2);
        }
    }

    /// **逐样本平滑变延迟读取**（供漫游期间直达声 Haas 延迟连续滑移，消除块边界步进导致的滋滋破音）。
    ///
    /// 当 `|d_end - d_start| <= 1e-9`（静止态）时直接退化为常量延迟 [`Self::read_into`]，零额外开销；
    /// 移动态时在块内逐样本线性插值 `d_k = d_start → d_end`，保证块内与跨块边界严格 $C^0$ 连续。
    pub fn read_ramp_into(&self, out: &mut [f64], d_start: f64, d_end: f64) {
        if (d_end - d_start).abs() <= 1e-9 {
            self.read_into(out, d_end);
            return;
        }
        let cap = self.buf.len();
        let len = out.len();
        if len == 0 {
            return;
        }
        let inv_len = 1.0 / len as f64;
        let delta = d_end - d_start;
        let get = |back: isize| -> f64 {
            if back < 0 || back as usize >= cap {
                0.0
            } else {
                let idx = (self.pos + cap - 1 - (back as usize) % cap) % cap;
                self.buf[idx]
            }
        };
        for k in 0..len {
            let d = (d_start + delta * ((k + 1) as f64 * inv_len)).max(0.0);
            let i = d.floor() as isize;
            let f = d - i as f64;
            let back_a = (len - 1 - k) as isize + i;
            if f < 1e-12 {
                out[k] = get(back_a);
            } else if i <= 0 {
                out[k] = get(back_a) * (1.0 - f) + get(back_a + 1) * f;
            } else {
                let wm1 = -f * (f - 1.0) * (f - 2.0) / 6.0;
                let w0 = (f + 1.0) * (f - 1.0) * (f - 2.0) / 2.0;
                let w1 = -(f + 1.0) * f * (f - 2.0) / 2.0;
                let w2 = (f + 1.0) * f * (f - 1.0) / 6.0;
                out[k] = wm1 * get(back_a - 1)
                    + w0 * get(back_a)
                    + w1 * get(back_a + 1)
                    + w2 * get(back_a + 2);
            }
        }
    }

    #[cfg(test)]
    fn read(&self, len: usize, d: f64) -> Vec<f64> {
        let mut out = vec![0.0f64; len];
        self.read_into(&mut out, d);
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
    /// `f_x` 3 阶 Butterworth 低通（模态支，功率互补 + 90° 正交全通）
    fx_lp: Butter3,
    /// `f_x` 3 阶 Butterworth 高通（**每路一个**：线性滤波器各自独立、初值为 0 ⇒ 逐路滤波之和 = 求和后滤波）
    fx_hp: Vec<Butter3>,
    /// 是否启用 `f_x` 交叉（没有模态路时旁路）
    fx_enabled: bool,
    /// 晚期尾巴的通道数（1 = 单声道兼容；2 = 扩散场两耳独立）
    late_chans: usize,
    f_x: f64,
    modal: Option<ModalPath>,
    late: Option<FdnLate>,
    trans: Option<LateTransition>,
    /// 已处理样本数（诊断计数；不再用于静音早场！）
    pub n_samples: u64,
    // ── 直达声逐样本平滑增益与相对延迟状态（供多声源漫游连续更新，稳态与 `cfg.direct` 逐位一致）──
    direct_gain_cur: [f64; 6],
    direct_gain_target: [f64; 6],
    direct_gain_alpha: f64,
    direct_delay_cur: f64,
    direct_delay_target: f64,
    /// 当前有效 `out_paths` 条数与 `prev_out_early` 有效条数（复用预分配缓冲，稳态换早反零堆分配）
    active_out_paths: usize,
    active_prev_early: usize,
    // ── 预分配热路径缓冲（`PLAN22_6 Phase 1` 零堆分配）──
    /// 非有限值（NaN/Inf）清洗后的输入块缓冲
    in_clean: Vec<f64>,
    /// 复用的 tap 读取缓冲
    read_buf: Vec<f64>,
    /// 模态临时缓冲
    modal_tmp: Vec<f64>,
    /// 预分配逐路总线输出：`(信号, 世界方向)`
    out_paths: Vec<(Vec<f64>, [f64; 3])>,
    /// 原位早期反射无缝交叉淡化状态（仅在调用 [`Self::swap_early_taps_crossfade`] 时启用）
    prev_early: Vec<crate::render::Tap>,
    prev_out_early: Vec<Vec<f64>>,
    early_fade_pos: usize,
    early_fade_len: usize,
    /// 预分配模态总线输出
    out_modal: Option<Vec<f64>>,
    /// 预分配晚期总线输出（`[chan][sample]`）
    out_late: Option<Vec<Vec<f64>>>,
}

impl StreamEngine {
    /// 单声道尾巴（与离线 `render::Engine` 等价）。
    pub fn new(fs: f64, block: usize, cfg: EngineConfig) -> Self {
        Self::with_late_channels(fs, block, cfg, 1)
    }

    /// 指定晚期尾巴通道数（`2` = 扩散场两耳正交独立输出）。
    pub fn with_late_channels(fs: f64, block: usize, cfg: EngineConfig, late_chans: usize) -> Self {
        let late_chans = late_chans.clamp(1, 2);
        let centers = crate::room::absorption::OCTAVE_CENTERS_HZ;
        let mut split = StreamSplit::new(fs, centers);
        // 预先将内部缓冲设到 `block` 大小，确保第 0 块零分配
        split.reserve_block(block);
        let mut dmax = 0.0f64;
        for t in std::iter::once(&cfg.direct).chain(cfg.early.iter()) {
            dmax = dmax.max(t.delay_s)
        }
        for t in cfg.diffuse.iter() { dmax = dmax.max(t.delay_s) }
        // 环长 = 最大延迟 + 1 块（留出 4 点 Lagrange 延迟余量）
        let hist_len = ((dmax * fs).ceil() as usize + block + 4).max(block + 4);
        let hist = (0..6).map(|_| BandHistory::new(hist_len)).collect();
        let fx_enabled = cfg.modal.is_some();
        let f_x = cfg.modal.as_ref().map(|(_, fx)| fx.clamp(20.0, fs * 0.45)).unwrap_or(fs * 0.45);
        let pre_win = cfg.late_transition.map(|t| t.window());
        let late = cfg.tail.as_ref().map(|t| FdnLate::new(t, fs, late_chans, 20.0, pre_win));
        let modal = cfg.modal.as_ref().map(|(p, fx)| ModalPath::new(fs, p.clone(), *fx));
        let trans = cfg.late_transition;
        let n_hp = if fx_enabled { 1 + cfg.early.len() + cfg.diffuse.len() + late_chans } else { 0 };
        let fx_hp = (0..n_hp).map(|_| Butter3::new(fs, f_x, true)).collect();

        // 预分配全部总线缓冲
        let n_paths = 1 + cfg.early.len() + cfg.diffuse.len();
        let mut out_paths = Vec::with_capacity(n_paths);
        out_paths.push((vec![0.0f64; block], cfg.direct.direction));
        for t in &cfg.early { out_paths.push((vec![0.0f64; block], t.direction)); }
        for t in &cfg.diffuse { out_paths.push((vec![0.0f64; block], t.direction)); }
        let out_modal = if modal.is_some() { Some(vec![0.0f64; block]) } else { None };
        let out_late = if late.is_some() { Some(vec![vec![0.0f64; block]; late_chans]) } else { None };

        let direct_gain = cfg.direct.gain;
        let direct_gain_alpha = 1.0 - (-1.0 / (0.012 * fs).max(1.0)).exp();
        let direct_delay_smp = (cfg.direct.delay_s * fs).max(0.0);

        Self {
            cfg, fs, block, split, hist, hist_len,
            fx_lp: Butter3::new(fs, f_x, false),
            fx_hp,
            fx_enabled,
            late_chans,
            f_x, modal, late, trans, n_samples: 0,
            direct_gain_cur: direct_gain,
            direct_gain_target: direct_gain,
            direct_gain_alpha,
            direct_delay_cur: direct_delay_smp,
            direct_delay_target: direct_delay_smp,
            active_out_paths: n_paths,
            active_prev_early: 0,
            in_clean: vec![0.0f64; block],
            read_buf: vec![0.0f64; block],
            modal_tmp: vec![0.0f64; block],
            out_paths,
            prev_early: Vec::new(),
            prev_out_early: Vec::new(),
            early_fade_pos: 0,
            early_fade_len: 0,
            out_modal,
            out_late,
        }
    }

    /// 指定模态路驱动口径（`VolumeVelocity` vs `Pressure`）。
    pub fn with_modal_drive(mut self, drive: ModalDrive) -> Self {
        if let Some(m) = self.modal.as_mut() {
            m.drive = drive;
        }
        self
    }

    pub fn block(&self) -> usize { self.block }

    /// **算法延迟 0**（LR-4 是因果 IIR、tap 延迟是显式路径延迟）。
    pub fn latency_samples(&self) -> usize { 0 }

    /// 在线更新直达声 6 频带目标增益（逐样本指数平滑，零堆分配，供连续漫游直驱）。
    #[inline]
    pub fn set_direct_gain(&mut self, gain: [f64; 6]) {
        self.direct_gain_target = gain;
        self.cfg.direct.gain = gain;
    }

    /// 在线更新直达声相对延迟（秒，供多声源漫游保持真实 Haas 到达时间差；逐块斜坡平滑防拉普勒咔哒）。
    #[inline]
    pub fn set_direct_delay_s(&mut self, delay_s: f64) {
        let d_s = delay_s.max(0.0);
        self.cfg.direct.delay_s = d_s;
        let d_smp = d_s * self.fs;
        let max_safe = self.hist_len.saturating_sub(self.block + 4) as f64;
        self.direct_delay_target = d_smp.min(max_safe.max(0.0));
    }

    /// 零分配从旧引擎预热 6 带分频器状态、早期反射历史环及可选直达声状态。
    pub fn warm_state_from(&mut self, prev: &StreamEngine, carry_direct_state: bool) {
        self.split.copy_state_from(&prev.split);
        let nb = self.hist.len().min(prev.hist.len());
        for b in 0..nb {
            self.hist[b].copy_recent_from(&prev.hist[b]);
        }
        if carry_direct_state {
            self.direct_gain_cur = prev.direct_gain_cur;
            self.direct_delay_cur = prev.direct_delay_cur;
            if self.fx_enabled
                && prev.fx_enabled
                && !self.fx_hp.is_empty()
                && !prev.fx_hp.is_empty()
            {
                self.fx_hp[0] = prev.fx_hp[0];
            }
        }
    }

    /// 零分配读回上次 [`Self::process_block_into`] 写好的逐路总线。
    pub fn out_paths(&self) -> &[(Vec<f64>, [f64; 3])] { &self.out_paths[..self.active_out_paths] }
    pub fn out_modal(&self) -> Option<&[f64]> { self.out_modal.as_deref() }
    pub fn out_late(&self) -> Option<&[Vec<f64>]> { self.out_late.as_deref() }
    /// 是否正处于原位早期反射交叉淡化期间。
    #[inline]
    pub fn is_early_fading(&self) -> bool { self.early_fade_pos < self.early_fade_len }
    /// 读回正在淡出的上一组早期反射总线（仅在淡化期间非空）。
    #[inline]
    pub fn prev_out_early(&self) -> &[Vec<f64>] { &self.prev_out_early[..self.active_prev_early] }

    /// 预热早反缓冲池容量（在构造期调用一次，后续 `swap_early_taps_crossfade` 稳态严格零堆分配）。
    pub fn reserve_early_pool(&mut self, max_early: usize, min_hist_s: f64) {
        let needed = ((min_hist_s * self.fs).ceil() as usize + self.block + 4).max(self.block + 4);
        if needed > self.hist_len {
            for h in &mut self.hist {
                h.ensure_len(needed);
            }
            self.hist_len = needed;
        }
        let target_paths = 1 + max_early;
        while self.out_paths.len() < target_paths {
            self.out_paths.push((vec![0.0f64; self.block], [1.0, 0.0, 0.0]));
        }
        while self.prev_out_early.len() < max_early {
            self.prev_out_early.push(vec![0.0f64; self.block]);
        }
        self.prev_early.reserve(max_early);
        self.cfg.early.reserve(max_early);
    }

    /// 原位热替换早期反射 tap 列表并启动等功率交叉淡化（复用预分配缓冲池，稳态严格零堆分配）。
    pub fn swap_early_taps_crossfade(&mut self, new_early: Vec<crate::render::Tap>, fade_len: usize) {
        let mut dmax = 0.20f64;
        for t in &new_early {
            dmax = dmax.max(t.delay_s);
        }
        let needed = ((dmax * self.fs).ceil() as usize + self.block + 4).max(self.block + 4);
        if needed > self.hist_len {
            for h in &mut self.hist {
                h.ensure_len(needed);
            }
            self.hist_len = needed;
        }

        // 复用 prev_early 与 cfg.early 槽位，避免丢弃底层 Vec<f64> 总线缓冲
        self.prev_early.clear();
        self.prev_early.extend(self.cfg.early.drain(..));
        self.cfg.early.extend(new_early);
        self.active_prev_early = self.prev_early.len();
        while self.prev_out_early.len() < self.active_prev_early {
            self.prev_out_early.push(vec![0.0f64; self.block]);
        }

        let n_paths = 1 + self.cfg.early.len() + self.cfg.diffuse.len();
        while self.out_paths.len() < n_paths {
            self.out_paths.push((vec![0.0f64; self.block], [1.0, 0.0, 0.0]));
        }
        let mut idx = 1usize;
        for t in &self.cfg.early {
            self.out_paths[idx].1 = t.direction;
            idx += 1;
        }
        for t in &self.cfg.diffuse {
            self.out_paths[idx].1 = t.direction;
            idx += 1;
        }
        self.active_out_paths = n_paths;
        if self.fx_enabled {
            let need_hp = n_paths + self.late_chans;
            if self.fx_hp.len() < need_hp {
                self.fx_hp.resize_with(need_hp, || Butter3::new(self.fs, self.f_x, true));
            }
        }
        self.early_fade_pos = 0;
        self.early_fade_len = fade_len.max(self.block);
    }

    /// **零堆分配**处理一块，结果写进内部预分配总线（通过 `out_paths()` / `out_modal()` / `out_late()` 读取）。
    ///
    /// `[PLAN22_6 Phase 1 / S2]`
    /// 1. 彻底移除按 `n_samples` 静音早场的全局计时器逻辑 ⇒ 严格线性时不变（LTI）；
    /// 2. 晚期改为由 `StreamSplit` 6 带信号实时驱动的 `FdnLate`；
    /// 3. 全程零 `Vec` 分配、零 `clone()`。
    pub fn process_block_into(&mut self, x: &[f64]) {
        assert_eq!(x.len(), self.block, "块长必须与构造时一致");
        let n = self.block;

        for k in 0..n {
            let v = x[k];
            self.in_clean[k] = if v.is_finite() { v } else { 0.0 };
        }

        // ── ① 分带 + 入历史环（零分配、零 clone）──
        self.split.process_into(&self.in_clean);
        {
            let bands = self.split.bands();
            for b in 0..6 {
                self.hist[b].push(&bands[b]);
            }
        }

        // ── ② 逐路总线（直达 + 早期镜面 + 早期散射；常开不被全局时间静音）──
        let n_early = self.cfg.early.len();
        let active_paths = self.active_out_paths.min(self.out_paths.len());
        for pi in 0..active_paths {
            if pi == 0 {
                // 直达相对延迟逐样本平滑追踪（限速 ≤ 0.015 样本/样本，块内逐样本斜坡防块边界滋滋破音）
                let d_start = self.direct_delay_cur;
                let diff = self.direct_delay_target - d_start;
                let max_step = 0.015 * n as f64;
                let d_end = if diff.abs() <= max_step {
                    self.direct_delay_cur = self.direct_delay_target;
                    self.direct_delay_target
                } else {
                    self.direct_delay_cur = d_start + diff.signum() * max_step;
                    self.direct_delay_cur
                };
                let bus = &mut self.out_paths[0].0;
                bus.fill(0.0);
                let alpha = self.direct_gain_alpha;
                for b in 0..6 {
                    let cur = self.direct_gain_cur[b];
                    let tgt = self.direct_gain_target[b];
                    if cur == 0.0 && tgt == 0.0 {
                        continue;
                    }
                    self.hist[b].read_ramp_into(&mut self.read_buf, d_start, d_end);
                    if (cur - tgt).abs() <= 1e-12 {
                        self.direct_gain_cur[b] = tgt;
                        for k in 0..n {
                            bus[k] += tgt * self.read_buf[k];
                        }
                    } else {
                        let mut g = cur;
                        for k in 0..n {
                            g += alpha * (tgt - g);
                            bus[k] += g * self.read_buf[k];
                        }
                        self.direct_gain_cur[b] = if (g - tgt).abs() <= 1e-12 { tgt } else { g };
                    }
                }
                if self.fx_enabled {
                    let hp = &mut self.fx_hp[0];
                    for k in 0..n {
                        bus[k] = hp.step(bus[k]);
                    }
                }
                continue;
            }
            let (gain, delay_s) = if pi <= n_early {
                let t = &self.cfg.early[pi - 1];
                (&t.gain, t.delay_s)
            } else {
                let t = &self.cfg.diffuse[pi - 1 - n_early];
                (&t.gain, t.delay_s)
            };
            let d = delay_s * self.fs;
            let bus = &mut self.out_paths[pi].0;
            bus.fill(0.0);
            for b in 0..6 {
                if gain[b] == 0.0 { continue }
                self.hist[b].read_into(&mut self.read_buf, d);
                let g = gain[b];
                for k in 0..n { bus[k] += g * self.read_buf[k] }
            }
            if self.fx_enabled {
                let hp = &mut self.fx_hp[pi];
                for k in 0..n { bus[k] = hp.step(bus[k]) }
            }
        }

        // ── ②-b 原位早期反射交叉淡化（仅在 WASM/快速漫游热换早反时激活，平时零开销）──
        if self.early_fade_pos < self.early_fade_len {
            let fade_pos = self.early_fade_pos;
            let fade_len = self.early_fade_len as f64;
            let n_new = n_early.min(active_paths.saturating_sub(1));
            for pi in 1..=n_new {
                let bus = &mut self.out_paths[pi].0;
                for k in 0..n {
                    let u = ((fade_pos + k) as f64 / fade_len).clamp(0.0, 1.0);
                    bus[k] *= (u * std::f64::consts::FRAC_PI_2).sin();
                }
            }
            let n_prev = self.active_prev_early.min(self.prev_early.len()).min(self.prev_out_early.len());
            for i in 0..n_prev {
                let d = self.prev_early[i].delay_s * self.fs;
                let gain = self.prev_early[i].gain;
                let bus = &mut self.prev_out_early[i];
                bus.fill(0.0);
                for b in 0..6 {
                    if gain[b] == 0.0 {
                        continue;
                    }
                    self.hist[b].read_into(&mut self.read_buf, d);
                    let g = gain[b];
                    for k in 0..n {
                        bus[k] += g * self.read_buf[k];
                    }
                }
                for k in 0..n {
                    let u = ((fade_pos + k) as f64 / fade_len).clamp(0.0, 1.0);
                    bus[k] *= (u * std::f64::consts::FRAC_PI_2).cos();
                }
            }
            self.early_fade_pos += n;
        } else if self.active_prev_early > 0 {
            self.prev_early.clear();
            self.active_prev_early = 0;
        }

        // ── ③ 模态（低通支）──
        if let (Some(mp), Some(bus)) = (self.modal.as_mut(), self.out_modal.as_mut()) {
            mp.process_into(&self.in_clean, self.fs, &mut self.modal_tmp);
            if self.fx_enabled {
                for k in 0..n { bus[k] = self.fx_lp.step(self.modal_tmp[k]) }
            } else {
                bus.copy_from_slice(&self.modal_tmp);
            }
        }

        // ── ④ 晚期（输入驱动多带正交 FDN + f_x 高通）──
        if let (Some(lr), Some(out)) = (self.late.as_mut(), self.out_late.as_mut()) {
            lr.process_mono_into(&self.in_clean, out);
            if self.fx_enabled {
                let nc = self.late_chans;
                let base = self.fx_hp.len().saturating_sub(nc);
                for c in 0..nc {
                    let hp = &mut self.fx_hp[base + c];
                    for k in 0..n { out[c][k] = hp.step(out[c][k]) }
                }
            }
        }

        self.n_samples += n as u64;
        let _ = (self.hist_len, self.f_x, &self.trans);
    }

    /// 处理一块，返回**逐路总线**（兼容旧接口；实时热路径请用 [`Self::process_block_into`]）。
    pub fn process_block_paths(&mut self, x: &[f64]) -> Buses {
        self.process_block_into(x);
        Buses {
            paths: self.out_paths.clone(),
            modal: self.out_modal.clone(),
            late: self.out_late.clone(),
        }
    }

    /// 处理一块，返回与 `render::Engine::process` **逐样本等价**的单声道输出。
    pub fn process_block(&mut self, x: &[f64]) -> Vec<f64> {
        self.process_block_into(x);
        let n = self.block;
        let mut out = vec![0.0f64; n];
        for (sig, _) in &self.out_paths { for k in 0..n { out[k] += sig[k] } }
        if let Some(m) = &self.out_modal { for k in 0..n { out[k] += m[k] } }
        if let Some(chans) = &self.out_late {
            for ch in chans { for k in 0..n { out[k] += ch[k] } }
        }
        out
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
            // 期望：4 点三次 Lagrange 分数延迟（与 render::Engine::delay_line 严格同式）
            let i = d_samples.floor() as isize;
            let f = d_samples - i as f64;
            let mut want = vec![0.0; x.len()];
            let at = |idx: isize| -> f64 {
                if idx >= 0 && (idx as usize) < x.len() { x[idx as usize] } else { 0.0 }
            };
            if f < 1e-12 {
                for k in 0..x.len() { want[k] = at(k as isize - i); }
            } else if i <= 0 {
                for k in 0..x.len() {
                    let a = k as isize - i;
                    want[k] = at(a) * (1.0 - f) + at(a - 1) * f;
                }
            } else {
                let wm1 = -f * (f - 1.0) * (f - 2.0) / 6.0;
                let w0 = (f + 1.0) * (f - 1.0) * (f - 2.0) / 2.0;
                let w1 = -(f + 1.0) * f * (f - 2.0) / 2.0;
                let w2 = (f + 1.0) * f * (f - 1.0) / 6.0;
                for k in 0..x.len() {
                    let a = k as isize - i;
                    want[k] = wm1 * at(a + 1) + w0 * at(a) + w1 * at(a - 1) + w2 * at(a - 2);
                }
            }
            let db = rel_db(&out[..x.len()], &want);
            println!("延迟 {d_samples:>6} 样本：环读取 vs delay_line {db:.1} dB");
            assert!(db < -140.0, "环读取口径不一致：{db:.1} dB");
        }
        // 高频保真门禁：在最坏半样本偏移 5.5 处，4 点 Lagrange 在 0.25·fs (12 kHz) 解析滚降为 -1.07 dB
        // （远优于 2 点线性的 -3.01 dB），在 8 kHz (fs/6) 滚降 < 0.25 dB。
        let n_sin = 2048usize;
        for (omega, max_loss_db) in [
            (std::f64::consts::PI / 3.0, 0.25f64), // 8 kHz @ 48k
            (std::f64::consts::PI / 2.0, 1.15f64), // 12 kHz @ 48k
        ] {
            let sine: Vec<f64> = (0..n_sin).map(|k| (omega * k as f64).sin()).collect();
            let mut h = BandHistory::new(n_sin + 32);
            h.push(&sine);
            let y = h.read(n_sin, 5.5);
            let rms_in: f64 = (sine[128..n_sin - 128].iter().map(|v| v * v).sum::<f64>()).sqrt();
            let rms_out: f64 = (y[128..n_sin - 128].iter().map(|v| v * v).sum::<f64>()).sqrt();
            let loss_db = 20.0 * (rms_out / rms_in).log10();
            assert!(
                loss_db.abs() < max_loss_db,
                "4 点 Lagrange 在 ω={omega:.3} rad/samp 滚降过大：{loss_db:+.2} dB (上限 {max_loss_db})"
            );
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

    /// 回归门禁：WASD 漫游期间连续更新 `set_direct_delay_s`（含跨过 0/1 样本边界）不得在块边界产生滋滋破音跳变。
    #[test]
    fn direct_delay_slew_has_no_block_boundary_crackle() {
        let block = 128usize;
        let d = crate::render::Tap::pressure_dir(0.0, 1.0, [1.0; 6], [1.0, 0.0, 0.0], "d");
        let cfg = EngineConfig {
            direct: d, early: vec![], diffuse: vec![], modal: None,
            crossfade_width_oct: 1.0 / 3.0, crossfade_power: true,
            tail: None, late_transition: None,
        };
        let mut eng = StreamEngine::with_late_channels(FS, block, cfg, 1);
        eng.reserve_early_pool(8, 0.05);

        let freq = 1000.0;
        let w = 2.0 * std::f64::consts::PI * freq / FS;
        let n_blocks = 80;
        let mut out = Vec::with_capacity(n_blocks * block);
        for bi in 0..n_blocks {
            // 模拟 WASD 来回走动：延迟从 0 滑到 ~40 样本再折返回 0
            let t_walk = if bi < 40 { bi as f64 } else { (80 - bi) as f64 };
            let target_delay_s = (t_walk * 1.2) / FS;
            eng.set_direct_delay_s(target_delay_s);
            let x: Vec<f64> = (0..block)
                .map(|k| ((bi * block + k) as f64 * w).sin())
                .collect();
            eng.process_block_into(&x);
            out.extend_from_slice(&eng.out_paths()[0].0);
        }

        // 跳过前 4 块分频器建立期，检查全部样本（尤其块边界）的一阶差分跳变
        let start = 4 * block;
        let mut max_jump = 0.0f64;
        let mut max_boundary_jump = 0.0f64;
        for k in (start + 1)..out.len() {
            let j = (out[k] - out[k - 1]).abs();
            max_jump = max_jump.max(j);
            if k % block == 0 {
                max_boundary_jump = max_boundary_jump.max(j);
            }
        }
        // 1 kHz 单位正弦波理论最大相邻样差 = 2π·1000/48000 ≈ 0.131（含 1.5% 多普勒约 ≤ 0.145）
        // 旧版块边界阶跃会产生 > 0.35 的明显滋滋尖刺！
        println!("direct_delay_slew: max_jump={max_jump:.4}, max_boundary_jump={max_boundary_jump:.4}");
        assert!(
            max_boundary_jump < 0.16,
            "块边界出现破音阶跃: max_boundary_jump={max_boundary_jump:.4} (理论平滑正弦斜率 ~0.131)"
        );
        assert!(
            max_jump < 0.16,
            "样本间出现破音跳变: max_jump={max_jump:.4}"
        );
    }
}
