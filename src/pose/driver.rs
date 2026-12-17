//! **驱动层**：字节流 → 带时间戳的样本/事件流。
//!
//! 这是 `hw/doc/D18 §4.6` 里点名"缺失"的那一层，也是 `PLAN19 R4`（时间戳对齐 <1 ms）的落点。
//!
//! # 职责边界
//!
//! | 做 | 不做 |
//! |---|---|
//! | 解帧（[`crate::pose::frame::Deframer`]）| 打开串口（在 `bin/sa_linkdump.rs`，零依赖走 `stty`）|
//! | 时间轴（[`crate::pose::linkclock`]）| 融合/滤波（那是 `fusion.rs` 的事）|
//! | **把事件与样本分流** | 决定事件的业务含义 |
//!
//! # 为什么事件必须分流（不是"顺手过滤一下"）
//!
//! 采样帧（`ver=3`）与事件帧（`ver=2`）共用**同一条序号序列**。如果事件帧被当成
//! 一个姿态样本喂给融合：
//!
//! - 事件帧里**没有陀螺/加计数据**（`body` 是事件码），读出来的"姿态量"是垃圾；
//! - 更糟的是它会插进 `dt` 序列，让积分多算一个错误的步长。
//!
//! 所以 [`Link::on_bytes`] 把两者**物理分开**返回，融合层根本拿不到事件。

#[cfg(test)]
use crate::pose::frame::crc16;
use crate::pose::frame::{Deframer, Event, Frame, Header, Msg, RxStats};
use crate::pose::linkclock::{DtStats, LinkClock};

/// 驱动层的运行统计（"观测面必须自带见证"——见 `FACT.md` 的观测纪律）。
#[derive(Debug, Clone, Default)]
pub struct LinkStats {
    /// 收到的字节数。
    pub bytes_in: u64,
    /// 解出的采样帧数。
    pub samples: u64,
    /// 解出的事件帧数。
    pub events: u64,
    /// 解出的接收板 `0x5A` 状态帧数。
    pub rx_stats_frames: u64,
    /// 最近一帧接收板状态（`0x5A/0x01`）。
    pub last_rx_stats: Option<RxStats>,
    /// 序号跳变次数（丢帧的直接证据）。
    pub seq_gaps: u64,
    /// 估计丢掉的帧数（按序号差累加）。
    pub frames_missing: u64,
    /// `dt` 异常次数（丢帧或时间戳倒退）。
    pub dt_anomalies: u64,
    /// 器件帧头不符合期望的帧数（`flags::DEV_HDR_ODD`）。
    pub dev_hdr_odd: u64,
    /// 违反 datasheet「accel LSB 恒 0」的帧数（**nibble 分配错的结构判据**）。
    pub accel_lsb_bad: u64,
    /// 物理量离谱的帧数（`Frame::sanity` 失败）。
    pub insane: u64,
    /// 重锚按键累计次数（`evt::BUTTON`）。
    pub button_presses: u64,
    /// **尖峰计数**：某轴相邻样本的跳变超过 `spike_k × σ_robust` 的次数（需显式开启诊断模式）。
    pub spikes: [u64; 6], // ax,ay,az,gx,gy,gz
    /// 最近一次看到的 `IMU_FAULT` 事件（若有）。
    pub imu_fault: bool,
    /// 解帧器累计坏魔数字节与坏 CRC 帧数。
    pub bad_magic: u64,
    pub bad_crc: u64,
}

/// 尖峰检测器的配置与状态（滑动 MAD 估计 σ，O(N) 快速选择算法，`PLAN24 §11.2 P0-3`）。
#[derive(Debug, Clone)]
pub struct SpikeDetector {
    /// 判定阈值（倍 σ）。默认 8（高斯下约 1e-15 的尾部概率）。
    pub k: f64,
    /// 滑动窗口长度（样本数）。默认 512 @1615 Hz ≈ 0.32 s。
    pub win: usize,
    prev: Option<[f64; 6]>,
    diffs: Vec<[f64; 6]>,
    scratch: Vec<f64>,
    dev_scratch: Vec<f64>,
    pos: usize,
    len: usize,
    /// 每通道的稳健 σ（1.4826×MAD）
    pub sigma: [f64; 6],
    counts: [u64; 6],
}

impl Default for SpikeDetector {
    fn default() -> Self {
        Self::new(8.0, 512)
    }
}

impl SpikeDetector {
    pub fn new(k: f64, win: usize) -> Self {
        let w = win.max(8);
        Self {
            k,
            win: w,
            prev: None,
            diffs: Vec::with_capacity(w),
            scratch: vec![0.0; w],
            dev_scratch: vec![0.0; w],
            pos: 0,
            len: 0,
            sigma: [0.0; 6],
            counts: [0; 6],
        }
    }

    /// 喂一帧（ax,ay,az,gx,gy,gz）。返回本步是否判为尖峰（任一通道）。
    pub fn on_sample(&mut self, v: [f64; 6]) -> bool {
        let Some(prev) = self.prev else {
            self.prev = Some(v);
            return false;
        };
        let mut d = [0.0f64; 6];
        for i in 0..6 {
            d[i] = v[i] - prev[i];
        }
        self.prev = Some(v);

        if self.diffs.len() < self.win {
            self.diffs.push(d);
        } else {
            self.diffs[self.pos] = d;
        }
        self.pos = (self.pos + 1) % self.win;
        if self.len < self.win {
            self.len += 1;
        }
        if self.len < 16 {
            return false;
        }

        let n = self.diffs.len().min(self.win);
        if self.scratch.len() < n {
            self.scratch.resize(n, 0.0);
            self.dev_scratch.resize(n, 0.0);
        }
        let cmp = |a: &f64, b: &f64| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal);
        let mut hit = false;
        for ch in 0..6 {
            for (i, row) in self.diffs.iter().take(n).enumerate() {
                self.scratch[i] = row[ch];
            }
            let (_, med_ref, _) = self.scratch[..n].select_nth_unstable_by(n / 2, cmp);
            let med = *med_ref;
            for i in 0..n {
                self.dev_scratch[i] = (self.scratch[i] - med).abs();
            }
            let (_, mad_ref, _) = self.dev_scratch[..n].select_nth_unstable_by(n / 2, cmp);
            let sigma = 1.4826 * (*mad_ref);
            self.sigma[ch] = sigma;
            if sigma > 1e-12 && (d[ch] - med).abs() > self.k * sigma {
                self.counts[ch] += 1;
                hit = true;
            }
        }
        hit
    }

    pub fn counts(&self) -> [u64; 6] {
        self.counts
    }
}

/// 一个**带时间戳的采样**。`head_us` 是权威采样时刻。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TimedSample {
    /// 头端时间戳**展开后**（µs，u64 不回绕）。
    pub head_us: u64,
    /// 本帧相对上一帧的间隔（µs）。首帧为 0。
    pub dt_us: u32,
    /// 该采样时刻换算到主机时钟（ns）。`None` = 偏移还没锁定。
    pub host_ns: Option<u64>,
    /// 序号。
    pub seq: u8,
    /// 器件原始帧（**权威数据**）。
    pub frame: Frame,
}

/// 一次 `on_bytes` 之后的下发内容。
#[derive(Debug, Default)]
pub struct Output {
    pub samples: Vec<TimedSample>,
    pub events: Vec<Event>,
    pub rx_stats: Vec<RxStats>,
    pub rx_texts: Vec<String>,
}

/// 驱动层主体：喂字节 + 主机到达时刻，拿回带时间戳的样本与遥测。
#[derive(Debug)]
pub struct Link {
    deframer: Deframer,
    clock: LinkClock,
    dt: DtStats,
    pub stats: LinkStats,
    last_seq: Option<u8>,
    /// 是否启用 1615 Hz 实时尖峰统计（默认关以避免抢占音频线程 CPU，`PLAN24 §11.2 P0-3`）。
    pub enable_spike_detector: bool,
    /// 尖峰检测器（只计数，不剔除）。
    pub spike_det: SpikeDetector,
}

impl Default for Link {
    fn default() -> Self {
        Self::new()
    }
}

impl Link {
    pub fn new() -> Self {
        Self {
            deframer: Deframer::default(),
            clock: LinkClock::new(),
            dt: DtStats::new(),
            stats: LinkStats::default(),
            last_seq: None,
            enable_spike_detector: false,
            spike_det: SpikeDetector::default(),
        }
    }

    /// 构造带可选尖峰检测器的 `Link`（离线诊断/长跑分析用）。
    pub fn with_spike_detector(enable: bool) -> Self {
        let mut l = Self::new();
        l.enable_spike_detector = enable;
        l
    }

    /// 喂入一批刚从串口读到的字节，`host_ns` = **读到这批字节的时刻**。
    pub fn on_bytes(&mut self, data: &[u8], host_ns: u64) -> Output {
        self.stats.bytes_in += data.len() as u64;
        let msgs = self.deframer.feed(data);
        let mut out = Output::default();

        for m in msgs {
            match m {
                Msg::RxStats(rx) => {
                    self.stats.rx_stats_frames += 1;
                    self.stats.last_rx_stats = Some(rx);
                    out.rx_stats.push(rx);
                }
                Msg::RxText(t) => {
                    out.rx_texts.push(t);
                }
                Msg::RxRaw(_) => {}
                Msg::Event(e) => {
                    self.stats.events += 1;
                    self.track_seq(e.header.seq);
                    if e.code() == crate::pose::frame::evt::BOOT {
                        self.clock.notify_boot(e.header.t_us);
                    }
                    if e.code() == crate::pose::frame::evt::BUTTON {
                        self.stats.button_presses += 1;
                    }
                    if e.code() == crate::pose::frame::evt::IMU_FAULT {
                        self.stats.imu_fault = true;
                    }
                    out.events.push(e);
                }
                Msg::Sample(f) => {
                    self.stats.samples += 1;
                    self.track_seq(f.header.seq);

                    if f.header.flags & crate::pose::frame::flags::DEV_HDR_ODD != 0 || !f.dev.header_ok()
                    {
                        self.stats.dev_hdr_odd += 1;
                    }
                    if !f.dev.accel_lsb_ok() {
                        self.stats.accel_lsb_bad += 1;
                    }
                    if !f.sanity() {
                        self.stats.insane += 1;
                    }

                    if self.enable_spike_detector {
                        let a = f.dev.accel_g();
                        let g = f.dev.gyro_dps();
                        self.spike_det.on_sample([a[0], a[1], a[2], g[0], g[1], g[2]]);
                    }

                    let head_us = self.clock.on_frame(f.header.t_us, host_ns);
                    let dt = self.dt.on_sample(head_us).unwrap_or(0);
                    let host = if self.clock.is_locked() {
                        self.clock.sample_time_host_ns(head_us)
                    } else {
                        None
                    };

                    out.samples.push(TimedSample {
                        head_us,
                        dt_us: dt.min(u32::MAX as u64) as u32,
                        host_ns: host,
                        seq: f.header.seq,
                        frame: f,
                    });
                }
            }
        }
        self.stats.spikes = self.spike_det.counts();
        self.stats.seq_gaps = self.deframer.seq_gaps;
        self.stats.dt_anomalies = self.dt.anomalies;
        self.stats.bad_magic = self.deframer.bad_magic;
        self.stats.bad_crc = self.deframer.bad_crc;
        out
    }

    fn track_seq(&mut self, seq: u8) {
        if let Some(prev) = self.last_seq {
            let d = seq.wrapping_sub(prev);
            if d != 1 {
                self.stats.frames_missing += if d == 0 { 0 } else { (d as u64).saturating_sub(1) };
            }
        }
        self.last_seq = Some(seq);
    }

    /// 名义采样率（由**头端** `dt` 中位数反推，Hz）。
    pub fn nominal_hz(&self) -> f64 {
        self.dt.nominal_hz()
    }

    /// 头端 → 主机的偏移估计（ns）。
    pub fn offset_ns(&self) -> Option<i64> {
        self.clock.offset_ns()
    }

    /// 主机侧时序抖动（ns）——**不是**采样抖动。
    pub fn host_jitter_ns(&self) -> f64 {
        self.clock.host_jitter_ns()
    }

    pub fn dt(&self) -> &DtStats {
        &self.dt
    }

    pub fn clock(&self) -> &LinkClock {
        &self.clock
    }

    /// 距上次收到帧多久（ms）。
    pub fn idle_ms(&self, now_ns: u64) -> Option<f64> {
        self.clock.idle_ms(now_ns)
    }

    /// 一行人类可读的状态摘要。
    pub fn summary(&self) -> String {
        let s = &self.stats;
        format!(
            "样本={} 事件={} 丢帧={} dt异常={} 键={} | {} | 主机抖动≈{:.0}µs 偏移={}",
            s.samples,
            s.events,
            s.frames_missing,
            s.dt_anomalies,
            s.button_presses,
            self.dt,
            self.clock.host_jitter_ns() / 1000.0,
            self.clock.offset_ns().map(|o| format!("{:.3}ms", o as f64 / 1e6)).unwrap_or_else(|| "未锁定".into()),
        ) + &format!(
            " | 尖峰 a={:?} g={:?}",
            &s.spikes[0..3],
            &s.spikes[3..6]
        )
    }
}

/// 用固定内容造一个采样帧（测试/回环用）。
pub fn make_sample(seq: u8, t_us: u32, accel20: [i32; 3], gyro20: [i32; 3], dev_tmst: u16) -> Frame {
    let mut raw = [0u8; 20];
    raw[0] = 0x78; // accel+gyro+tmst+20bit
    for i in 0..3 {
        let hi = (accel20[i] >> 4) as i16;
        raw[1 + 2 * i..3 + 2 * i].copy_from_slice(&hi.to_le_bytes());
        // 低 4 bit：accel 在高半字节（bit 7:4）；bit 0 恒 0（datasheet）
        raw[17 + i] = (((accel20[i] & 0x0E) as u8) << 4) & 0xF0;
    }
    for i in 0..3 {
        let hi = (gyro20[i] >> 4) as i16;
        raw[7 + 2 * i..9 + 2 * i].copy_from_slice(&hi.to_le_bytes());
        raw[17 + i] |= (gyro20[i] & 0x0F) as u8;
    }
    raw[13..15].copy_from_slice(&(-900i16).to_le_bytes()); // 17.97 °C
    raw[15..17].copy_from_slice(&dev_tmst.to_le_bytes());
    Frame {
        header: Header { seq, t_us, ver: crate::pose::frame::VER_RAW, flags: 0 },
        dev_fmt: 20,
        dev: crate::pose::frame::DeviceFrame::from_bytes(&raw).unwrap(),
    }
}

/// 造一个事件帧。
pub fn make_event(seq: u8, t_us: u32, code: u8, payload: &[u8]) -> Event {
    let mut body = [0u8; 12];
    body[0] = code;
    let n = payload.len().min(11);
    body[1..1 + n].copy_from_slice(&payload[..n]);
    Event { header: Header { seq, t_us, ver: crate::pose::frame::VER_EVENT, flags: 0 }, body }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pose::frame::evt;

    const STEP: u64 = 619; // 头端实测 619.39 µs/帧（1600 Hz 档位实际跑 1614.5 Hz）

    fn feed_n(link: &mut Link, n: u64, start_seq: u8, host_base_ns: u64) -> Vec<TimedSample> {
        let mut all = Vec::new();
        for i in 0..n {
            let f = make_sample(
                start_seq.wrapping_add(i as u8),
                ((i * STEP) % (u32::MAX as u64)) as u32,
                [0, 0, 16_384],
                [0, 0, 0],
                (i % 1000) as u16,
            );
            let out = link.on_bytes(&f.encode(), host_base_ns + i * STEP * 1000);
            all.extend(out.samples);
        }
        all
    }

    #[test]
    fn sample_time_comes_from_head_clock_not_arrival() {
        let mut link = Link::new();
        // 故意让主机到达时刻**剧烈抖动**（±800 µs，实测 p99 量级）
        let mut seed = 999u64;
        let mut last_head = None;
        let mut dts = Vec::new();
        for i in 0..400u64 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let jitter_ns = ((seed >> 33) % 1_600_000) as u64;
            let f = make_sample(i as u8, ((i * STEP) % u32::MAX as u64) as u32, [0, 0, 16_384], [0, 0, 0], 0);
            let out = link.on_bytes(&f.encode(), 1_000_000_000 + i * STEP * 1000 + jitter_ns);
            let s = out.samples[0];
            if let Some(p) = last_head {
                dts.push(s.head_us - p);
            }
            last_head = Some(s.head_us);
        }
        // 采样间隔必须恒定 = STEP，与主机抖动无关
        assert!(dts.iter().all(|&d| d == STEP), "头的 dt 必须是 {STEP} µs，实得 {:?}", &dts[..5.min(dts.len())]);
    }

    #[test]
    fn nominal_rate_is_derived_from_head_dt() {
        let mut link = Link::new();
        feed_n(&mut link, 100, 0, 0);
        let hz = link.nominal_hz();
        assert!((hz - 1e6 / STEP as f64).abs() < 1.0, "名义采样率应 ≈{:.1} Hz，实得 {hz}", 1e6 / STEP as f64);
    }

    #[test]
    fn events_are_separated_from_samples() {
        let mut link = Link::new();
        let s = make_sample(0, 0, [0, 0, 16_384], [0, 0, 0], 0);
        let e = make_event(1, STEP as u32, evt::BUTTON, &3u16.to_le_bytes());
        let s2 = make_sample(2, (2 * STEP) as u32, [0, 0, 16_384], [0, 0, 0], 0);

        let mut buf = Vec::new();
        buf.extend_from_slice(&s.encode());
        buf.extend_from_slice(&e.encode());
        buf.extend_from_slice(&s2.encode());
        let out = link.on_bytes(&buf, 0);

        assert_eq!(out.samples.len(), 2, "只有采样帧进 samples");
        assert_eq!(out.events.len(), 1, "事件帧必须分流");
        assert_eq!(link.stats.button_presses, 1);
        assert_eq!(out.events[0].button_count(), Some(3));
    }

    #[test]
    fn imu_fault_event_is_flagged() {
        let mut link = Link::new();
        let e = make_event(0, 0, evt::IMU_FAULT, &[1, 0]);
        let _ = link.on_bytes(&e.encode(), 0);
        assert!(link.stats.imu_fault);
        assert_eq!(link.stats.samples, 0);
    }

    #[test]
    fn seq_gap_counts_missing_frames() {
        let mut link = Link::new();
        for (i, seq) in [0u8, 1, 2, 6, 7].iter().enumerate() {
            let f = make_sample(*seq, (i as u64 * STEP) as u32, [0, 0, 16_384], [0, 0, 0], 0);
            let _ = link.on_bytes(&f.encode(), i as u64 * STEP * 1000);
        }
        assert_eq!(link.stats.seq_gaps, 1);
        assert_eq!(link.stats.frames_missing, 3, "2→6 之间缺 3 帧");
    }

    #[test]
    fn garbage_and_truncation_do_not_break_stream() {
        let mut link = Link::new();
        let mut buf = vec![0x00, 0xFF, 0x12];
        for i in 0..5u8 {
            let f = make_sample(i, (i as u64 * STEP) as u32, [0, 0, 16_384], [0, 0, 0], 0);
            buf.extend_from_slice(&f.encode());
        }
        let out = link.on_bytes(&buf, 0);
        assert_eq!(out.samples.len(), 5, "有前导垃圾仍应解出全部帧");
    }

    #[test]
    fn structural_checks_are_counted() {
        let mut link = Link::new();
        // 正常帧
        let ok = make_sample(0, 0, [0, 0, 16_384], [0, 0, 0], 0);
        let _ = link.on_bytes(&ok.encode(), 0);
        assert_eq!(link.stats.accel_lsb_bad, 0);
        assert_eq!(link.stats.dev_hdr_odd, 0);

        // 破坏 accel 的 LSB bit0（物理上不可能）⇒ 结构判据必须抓到
        let mut raw = *ok.dev.bytes();
        raw[17 + 2] |= 0x10;
        let bad_frame = Frame {
            header: Header { seq: 1, t_us: STEP as u32, ver: 3, flags: 0 },
            dev_fmt: 20,
            dev: crate::pose::frame::DeviceFrame::from_bytes(&raw).unwrap(),
        };
        let _ = link.on_bytes(&bad_frame.encode(), STEP * 1000);
        assert_eq!(link.stats.accel_lsb_bad, 1, "accel LSB 违反结构判据必须被计数");
    }

    #[test]
    fn offset_locks_and_maps_to_host_clock() {
        let mut link = Link::new();
        let base = 5_000_000_000u64; // 主机 5 s 时开始
        feed_n(&mut link, 100, 0, base);
        assert!(link.clock().is_locked(), "喂够帧后偏移应锁定");
        let off = link.offset_ns().unwrap();
        // 我们构造的 host = base + i*STEP*1000，head = i*STEP
        // ⇒ offset = host - head*1000 = base
        assert!((off - base as i64).abs() < 1_000_000, "偏移应≈{base}，实得 {off}");
    }

    #[test]
    fn idle_detects_no_data() {
        let mut link = Link::new();
        assert!(link.idle_ms(0).is_none());
        feed_n(&mut link, 3, 0, 1_000_000);
        let idle = link.idle_ms(1_100_000_000).unwrap();
        assert!(idle > 1000.0, "应报出 ~1100 ms 的空闲，实得 {idle}");
    }

    #[test]
    fn summary_mentions_witnesses() {
        let mut link = Link::new();
        feed_n(&mut link, 50, 0, 0);
        let s = link.summary();
        assert!(s.contains("样本=50"), "{s}");
        assert!(s.contains("丢帧="), "{s}");
        assert!(s.contains("Hz"), "{s}");
    }

    /// **判据（尖峰检测器）**：干净流不报尖峰；注入单点尖峰必须被抓到。
    ///
    /// ⚠️ 这是**检测**，不是剔除：数据仍进融合。理由见 `LinkStats::spikes` 的注释
    /// （实测 4846 样本里 >8σ 的尖峰 0 个 ⇒ 先观察，不先滤波）。
    #[test]
    fn spike_detector_catches_injected_outlier() {
        let mut d = SpikeDetector::new(8.0, 128);
        // 喂 200 帧干净的高斯噪声（用确定性的 LCG，避免依赖 rand）
        let mut seed = 12345u64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((seed >> 33) as f64 / (1u64 << 31) as f64 - 0.5) * 0.002
        };
        for _ in 0..200 {
            d.on_sample([next(), next(), 1.0 + next(), next() * 50.0, next() * 50.0, next() * 50.0]);
        }
        assert_eq!(d.counts(), [0; 6], "干净噪声不该报尖峰");

        // 注入一个 100 倍的大跳变（模拟单点尖峰）
        for _ in 0..40 {
            d.on_sample([100.0, 0.0, 1.0, 0.0, 0.0, 0.0]); // ax 跳 100 g
            d.on_sample([0.0, 0.0, 1.0, 0.0, 0.0, 0.0]);
        }
        let c = d.counts();
        assert!(c[0] >= 20, "ax 的 100 g 跳变应被抓到（实得 {}）", c[0]);
        println!("注入 40 次尖峰，ax 检出 {} 次，σ_ax={:.5}", c[0], d.sigma[0]);
    }

    /// P0-2：`0x5A` 接收板状态帧（载荷内刻意包含 0xA5 字节）混流时不污染 `bad_magic` / `bad_crc`。
    #[test]
    fn rx_5a_stats_interleaved_with_interior_a5_is_clean() {
        let mut link = Link::new();
        let rx = RxStats {
            seq: 7,
            frames: 0x00A5_30A5, // 载荷里故意包含多个 0xA5 与 0x30 (ver=3)
            crc_bad: 0,
            resync: 0x0000_A5A5,
            fe: 0,
            be: 0,
            rx_rate_hz: 1615,
            status: 1,
            rx_bytes: 123_456,
            uart_ovf: 0,
            ring_ovf: 0,
            boot_count: 1,
            reset_cause: 0,
            telem_drop: 0,
            fwd_drop: 0x0000_1234,
        };
        let mut wire = Vec::new();
        wire.extend_from_slice(&make_sample(0, 1_000, [0, 0, 16_384], [0, 0, 0], 0).encode());
        wire.extend_from_slice(&rx.encode_frame());
        wire.extend_from_slice(&make_sample(1, 1_620, [0, 0, 16_384], [0, 0, 0], 625).encode());

        let out = link.on_bytes(&wire, 10_000_000);
        assert_eq!(out.samples.len(), 2);
        assert_eq!(out.rx_stats.len(), 1);
        assert_eq!(out.rx_stats[0], rx);
        assert_eq!(link.stats.bad_magic, 0, "0x5A 帧不应计入 bad_magic");
        assert_eq!(link.stats.bad_crc, 0, "0x5A 载荷内的 0xA5 不应触发假 bad_crc");
        assert_eq!(link.stats.seq_gaps, 0);
        assert_eq!(link.stats.last_rx_stats, Some(rx));
    }

    /// P0-1：首帧抖动 / 休眠大跳变 / 传感器重启后，`LinkClock` 自动重锚而不永久锁死。
    #[test]
    fn link_clock_reanchors_after_step_and_sensor_reboot() {
        let mut link = Link::new();
        // 模拟首帧恰逢 +20 ms USB 暂停（离群初始化），随后 30 帧正常到达
        let mut wire = Vec::new();
        for i in 0u32..40 {
            let t_us = 10_000_000 + i * 620;
            let host_ns = if i == 0 {
                100_000_000_000u64 + 20_000_000 // +20 ms 毛刺
            } else {
                100_000_000_000u64 + (i as u64) * 620_000
            };
            wire.clear();
            wire.extend_from_slice(&make_sample(i as u8, t_us, [0, 0, 16_384], [0, 0, 0], (i * 625) as u16).encode());
            link.on_bytes(&wire, host_ns);
        }
        assert!(link.clock().reanchor_count >= 1, "首帧 +20 ms 毛刺后应触发自动重锚");
        let off = link.offset_ns().expect("重锚后应有有效 offset");
        let expect = 100_000_000_000i64 - 10_000_000_000i64;
        assert!((off - expect).abs() < 2_000_000, "重锚 offset 偏离期望：{off} vs {expect}");

        // 模拟传感器突然重启：t_us 从 10.025 s 归零到 5000 µs，而 host_ns 仅过 50 ms
        let before_head = link.clock().sample_time_us().unwrap();
        let reboot_host_ns = 100_000_000_000u64 + 40 * 620_000 + 50_000_000;
        let f = make_sample(0, 5_000, [0, 0, 16_384], [0, 0, 0], 0);
        let out = link.on_bytes(&f.encode(), reboot_host_ns);
        assert_eq!(out.samples.len(), 1);
        let after_head = out.samples[0].head_us;
        assert!(after_head > before_head, "重启后展开时间轴必须保持单调递增");
        assert!(
            after_head - before_head < 1_000_000,
            "重启不应被误判为 4294 s 的 u32 回绕（实得跳变 {} µs）",
            after_head - before_head
        );
        assert_eq!(link.clock().reboot_count, 1);
    }

    /// P1-2：`ModeSelector::tick(now_ms)` 在无新样本到达时正确触发 `Frozen(Stale)`。
    #[test]
    fn mode_selector_tick_freezes_when_stream_stops() {
        use crate::pose::math::Quat;
        use crate::pose::mode::{DegradeReason, ModeSelector, ModeSelectorConfig, TrackMode};
        let mut ms = ModeSelector::new(ModeSelectorConfig { freshness_timeout_ms: 50.0, ..Default::default() });
        let q1 = Quat::from_ypr_deg(25.0, 0.0, 0.0);
        let _ = ms.update(10.0, q1, [0.0; 3], 0);
        let out = ms.update(11.0, q1, [0.0; 3], 0);
        assert_eq!(out.mode, TrackMode::Tracking);

        // 40 ms 内仍保持 Tracking
        let t1 = ms.tick(50.0);
        assert_eq!(t1.mode, TrackMode::Tracking);
        // 超过 50 ms 无新样本 ⇒ 自动冻结，且保持最后有效姿态 q1
        let t2 = ms.tick(80.0);
        assert_eq!(t2.mode, TrackMode::Frozen);
        assert_eq!(t2.reason, Some(DegradeReason::Stale));
        assert!(t2.q.angle_to(q1) < 1e-6);
        assert_eq!(t2.degrade_count, 1);
    }

    #[test]
    fn crc_in_encoder_is_the_shared_one() {
        // 防止 encode 里换成一个"看起来对"的 CRC
        let f = make_sample(0, 0, [0, 0, 16_384], [0, 0, 0], 0);
        let b = f.encode();
        let got = u16::from_le_bytes([b[28], b[29]]);
        assert_eq!(got, crc16(&b[..28]));
        assert_eq!(crc16(b"123456789"), 0x29B1);
    }
}
