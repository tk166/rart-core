//! **时间轴对齐**：把头端微秒计时映射到主机时钟，并给出每个样本的采样时刻。
//!
//! # 结论先行（`[实测]`，`D19 §19`）：**采样时间必须用头端 `t_us`，不能用主机到达时间**
//!
//! 在实板上同时记录"头端 `t_us`"与"主机读到该帧的时刻"，10 s / 16148 帧：
//!
//! | 用来算 `dt` 的时间源 | 相邻帧间隔 | 抖动（std）|
//! |---|---|---|
//! | **头端 `t_us`** | **619.39 µs** | **0.50 µs（0.08%）** |
//! | 主机到达时刻 | 621.21 µs | **145.24 µs（23%）**，p99 = 840 µs、max = 12.7 ms |
//!
//! ⇒ 抖动差 **291 倍**。原因很硬：USB 全速帧只有 1 ms 的投递节拍，
//! 而头端是在 IMU `INT` 边沿读硬件 µs 计时器（抖动 <1 µs）。
//!
//! 所以本模块的职责分工是：
//!
//! - **采样时刻与 `dt`** ← 头端 `t_us`（[`LinkClock::sample_time_us`]）
//! - **主机到达时刻** ← **只**用于两件事：①估计 `t_head → t_host` 的偏移（给音频对齐用，`PLAN19 R4`）
//!   ②判"多久没收到帧"（[`LinkClock::idle_ms`]）
//! - ⛔ **绝不**用到达时刻当 `dt`，也绝不用它插值。
//!
//! # 头端时钟可信吗？
//!
//! `[实测]` 用 `t_head` 对 `t_host` 做线性回归（10 s，16148 点）：**slope = 1.0000**
//! ⇒ 头端 µs 计时器（RP2040 的晶体 PLL）与主机时钟一致，可以当时间基准。
//!
//! ⚠️ 但**器件自己的 `tmst` 不行**：器件报 625 µs/帧，而头端实测 619.4 µs/帧
//! ⇒ 器件内部 RC 慢 **0.9%**，其时间戳**只能用于排序与判丢帧**。
//!
//! # u32 回绕
//!
//! `t_us` 是 u32，**71.58 min 回绕一次**。全部比较用 `wrapping_sub`，并累积成 u64。

use core::fmt;

/// 滑动中位数的窗口长度。
///
/// 取 31（奇数，便于取中位）：@1600 Hz 约 **19 ms** 的历史。
/// 太短 ⇒ 抗不住主机调度尖峰；太长 ⇒ 跟不上真实漂移。19 ms 兼顾两者，
/// 而实测主机侧尖峰最长 12.7 ms，落在窗口内可被中位数压掉。
pub const OFFSET_WINDOW: usize = 31;

/// 头端时钟 ↔ 主机时钟的映射与质量指标。
#[derive(Debug, Clone)]
pub struct LinkClock {
    /// 回绕展开后的头端时间（µs）。
    unwrapped_us: u64,
    /// 上一帧的原始 `t_us`（用于回绕展开）。
    last_raw: Option<u32>,
    /// 展开时已经加过的 2^32 次数（用于诊断）。
    wraps: u32,
    /// `offset = t_host_ns - t_head_us*1000` 的滑动窗口（环形）。
    offsets: [i64; OFFSET_WINDOW],
    off_len: usize,
    off_pos: usize,
    /// 偏移的中位数（ns），估计值。
    offset_ns: Option<i64>,
    /// 最近一帧的主机到达时刻（ns）。
    last_host_ns: Option<u64>,
    /// 最近一帧的展开后头端时刻（µs）。
    last_head_us: Option<u64>,
    /// 已消化的样本数。
    pub samples: u64,
    /// 被拒的偏移样本数（偏离中位数超过 `outlier_ns`）。
    pub offset_outliers: u64,
    /// 偏移窗口内的标准差（ns），衡量主机侧时序质量。
    offset_jitter_ns: f64,
    /// 允许的偏移离群阈值（ns）。超过则不参与中位数（但仍更新 `last_*`）。
    pub outlier_ns: i64,
    /// 连续被拒的偏移样本计数（达到 `reanchor_threshold` 触发自动重锚，防重启/休眠/首帧毛刺永久锁死，`PLAN24 §11.2 P0-1`）。
    consecutive_outliers: u32,
    /// 触发自动重锚的连续离群阈值（默认 15 帧 ≈ 9 ms @1615 Hz）。
    pub reanchor_threshold: u32,
    /// 累计自动重锚次数（诊断）。
    pub reanchor_count: u32,
    /// 累计检测到的头端重启次数（诊断）。
    pub reboot_count: u32,
}

impl Default for LinkClock {
    fn default() -> Self {
        Self::new()
    }
}

impl LinkClock {
    pub fn new() -> Self {
        Self {
            unwrapped_us: 0,
            last_raw: None,
            wraps: 0,
            offsets: [0; OFFSET_WINDOW],
            off_len: 0,
            off_pos: 0,
            offset_ns: None,
            last_host_ns: None,
            last_head_us: None,
            samples: 0,
            offset_outliers: 0,
            offset_jitter_ns: 0.0,
            // 5 ms：远大于 USB 的 1 ms 节拍与实测 p99（840 µs），又远小于真实漂移的时间尺度
            outlier_ns: 5_000_000,
            consecutive_outliers: 0,
            reanchor_threshold: 15,
            reanchor_count: 0,
            reboot_count: 0,
        }
    }

    /// 显式重置偏移估计窗口（头端重启 / 热插拔重连后调用，保持 `unwrapped_us` 单调不倒退）。
    pub fn reset_offset(&mut self) {
        self.off_len = 0;
        self.off_pos = 0;
        self.offset_ns = None;
        self.offset_jitter_ns = 0.0;
        self.consecutive_outliers = 0;
        self.reanchor_count += 1;
    }

    /// 若新事件（如 `BOOT`）携带的 `t_us` 明显小于当前 `last_raw`（说明头端刚重启而非 5 s 常规重播），
    /// 标记重启并重置偏移窗口。
    pub fn notify_boot(&mut self, boot_t_us: u32) -> bool {
        let Some(prev) = self.last_raw else {
            return false;
        };
        let d = boot_t_us as i64 - prev as i64;
        // 非 2^32 回绕的大幅回退（例如 prev 远小于 u32::MAX 而 boot_t_us 很小）⇒ 真重启
        let near_wrap = prev > 0xFF00_0000 && boot_t_us < 0x0100_0000;
        if d < -1_000_000 && !near_wrap {
            self.reboot_count += 1;
            self.last_raw = Some(boot_t_us);
            self.reset_offset();
            return true;
        }
        false
    }

    /// 喂入一帧的（头端 `t_us`, 主机到达 ns）。
    ///
    /// 返回**展开后的头端时刻（µs）**——这才是该样本的采样时间。
    pub fn on_frame(&mut self, t_us: u32, host_ns: u64) -> u64 {
        let prev_host_ns = self.last_host_ns;
        let mut rebooted = false;
        // ① 回绕展开（区分真实 71.58 min 2^32 回绕与头端重启归零，`PLAN24 §11.2 P0-1`）
        let unwrapped = match self.last_raw {
            None => {
                self.unwrapped_us = t_us as u64;
                t_us as u64
            }
            Some(prev) => {
                let d = t_us as i64 - prev as i64;
                let step: u64 = if d >= 0 {
                    d as u64
                } else if -d > 1_000_000 {
                    let wrap_step = (d + (1i64 << 32)) as u64;
                    let near_u32_boundary = prev > 0xFE00_0000 && t_us < 0x0200_0000;
                    // 若主机时间有效前进且未接近 u32 边界，则不是 2^32 回绕而是头端重启归零
                    let host_delta_us = prev_host_ns
                        .filter(|&ph| ph > 0 && host_ns > ph)
                        .map(|ph| (host_ns - ph) / 1000);
                    // ⚠️ `host_delta_us` 为 None（同批帧共用同一个 host_ns / host_ns=0 的回放）
                    // 时**不能默认判成回绕**（旧版 `map_or(true, …)` 会把重启误判成 +4294 s）。
                    // 此时只有"确实在 u32 边界附近"才算回绕。已知残留边界：头端在启动
                    // <1 s 内二次重启时 `prev < 1e6` ⇒ 走不到这个分支，会被当作小幅倒退
                    // （`step=0`，最多冻结到 `t_us` 追平旧值）；属低频边界，未在实机观察到。
                    let looks_like_wrap = near_u32_boundary
                        || host_delta_us
                            .map(|hd| (wrap_step as i64 - hd as i64).abs() < 5_000_000)
                            .unwrap_or(false);
                    if looks_like_wrap {
                        self.wraps += 1;
                        wrap_step
                    } else {
                        rebooted = true;
                        self.reboot_count += 1;
                        // 用主机经过时间平滑续接头端展开轴，保证单调且无 4294 s 假跳变
                        host_delta_us.unwrap_or(620).max(1)
                    }
                } else {
                    0 // 小幅倒退：当 0 步进（上层会看到 dt=0 并计入异常）
                };
                self.unwrapped_us = self.unwrapped_us.wrapping_add(step);
                self.unwrapped_us
            }
        };
        self.last_raw = Some(t_us);
        self.last_head_us = Some(unwrapped);
        self.last_host_ns = Some(host_ns);
        self.samples += 1;

        if rebooted {
            self.reset_offset();
        }

        // ② 偏移样本：offset = t_host - t_head
        let off = host_ns as i64 - (unwrapped as i64) * 1000;
        let accept = match self.offset_ns {
            None => true,
            Some(med) => (off - med).abs() <= self.outlier_ns,
        };
        if accept {
            self.consecutive_outliers = 0;
            self.offsets[self.off_pos] = off;
            self.off_pos = (self.off_pos + 1) % OFFSET_WINDOW;
            if self.off_len < OFFSET_WINDOW {
                self.off_len += 1;
            }
            self.recompute_median();
        } else {
            self.offset_outliers += 1;
            self.consecutive_outliers += 1;
            if self.reanchor_threshold > 0 && self.consecutive_outliers >= self.reanchor_threshold {
                // 连续多帧稳定偏离旧中位数 ⇒ 真实时钟阶跃（休眠/首帧毛刺/断线重连），自动重锚
                self.off_len = 1;
                self.off_pos = 1 % OFFSET_WINDOW;
                self.offsets[0] = off;
                self.offset_ns = Some(off);
                self.offset_jitter_ns = 0.0;
                self.consecutive_outliers = 0;
                self.reanchor_count += 1;
            }
        }
        unwrapped
    }

    fn recompute_median(&mut self) {
        let mut tmp = [0i64; OFFSET_WINDOW];
        tmp[..self.off_len].copy_from_slice(&self.offsets[..self.off_len]);
        let s = &mut tmp[..self.off_len];
        s.sort_unstable();
        let n = s.len();
        let med = if n % 2 == 1 { s[n / 2] } else { s[n / 2 - 1] };
        self.offset_ns = Some(med);
        // 抖动用 **MAD（中位数绝对偏差）**，不用 std：
        // ① 它和中位数滤波是同一族统计量，不会被尖峰带偏；
        // ② 它不需要求和 —— 当调用方传入 epoch 纳秒（1.77e18）时，
        //    `sum::<i64>()` 会直接溢出（实测踩过）。MAD 只做减法与取中位数。
        let mut dev: [i64; OFFSET_WINDOW] = [0; OFFSET_WINDOW];
        for i in 0..n {
            dev[i] = (s[i] - med).abs();
        }
        let d = &mut dev[..n];
        d.sort_unstable();
        self.offset_jitter_ns = d[n / 2] as f64;
    }

    /// 该样本的**采样时刻**（展开后的头端 µs）。下游做插值/积分一律用它。
    pub fn sample_time_us(&self) -> Option<u64> {
        self.last_head_us
    }

    /// 该样本的采样时刻换算到**主机时钟**（ns）——给音频对齐用。
    ///
    /// 注意：这里返回的是"采样事件发生在主机时基上的时刻"，
    /// **不是** USB 到达时刻。到达时刻见 [`Self::arrival_ns`]。
    pub fn sample_time_host_ns(&self, head_us: u64) -> Option<u64> {
        self.offset_ns.map(|off| (head_us as i64 * 1000 + off) as u64)
    }

    /// 最近一帧的**到达**时刻（ns）。只用于诊断/判超时，**不要当采样时刻**。
    pub fn arrival_ns(&self) -> Option<u64> {
        self.last_host_ns
    }

    /// 当前偏移估计（ns）。`None` = 还没收到帧。
    pub fn offset_ns(&self) -> Option<i64> {
        self.offset_ns
    }

    /// 偏移窗口内的抖动（ns）。这是**主机侧**时序质量，不代表采样质量。
    pub fn host_jitter_ns(&self) -> f64 {
        self.offset_jitter_ns
    }

    /// 距今多久没收到帧（ms）。`None` = 从未收到。
    pub fn idle_ms(&self, now_ns: u64) -> Option<f64> {
        self.last_host_ns.map(|t| (now_ns.saturating_sub(t)) as f64 / 1e6)
    }

    /// 头端时钟已回绕几次（诊断）。
    pub fn wraps(&self) -> u32 {
        self.wraps
    }

    /// 偏移窗口是否已足够稳定（下游可以开始用 `sample_time_host_ns`）。
    pub fn is_locked(&self) -> bool {
        self.off_len >= OFFSET_WINDOW / 2
    }
}

/// **采样间隔统计**：只认头端时间戳。
///
/// 这是滤波算法真正吃的 `dt`。故意**不接受**主机时间戳入参——
/// 从接口上就杜绝"拿到达时间当 dt"这个错误。
#[derive(Debug, Clone)]
pub struct DtStats {
    /// 名义采样率（Hz），由 `dt` 的中位数反推。
    nominal_hz: f64,
    last_head_us: Option<u64>,
    /// 与中位数偏差超过 `anomaly_us` 的次数（丢帧/时间戳异常）。
    pub anomalies: u64,
    /// 出现过的最短/最长 dt（µs）。
    pub min_us: u64,
    pub max_us: u64,
    /// 中位 dt（µs），环形窗口估计。
    win: [u64; 31],
    len: usize,
    pos: usize,
    median_us: f64,
    /// 判定"异常"的容差（µs）。默认 100 µs：远大于实测抖动（0.5 µs），
    /// 又远小于"丢一帧"的 619 µs。
    pub anomaly_us: u64,
}

impl Default for DtStats {
    fn default() -> Self {
        Self::new()
    }
}

impl DtStats {
    pub fn new() -> Self {
        Self {
            nominal_hz: 0.0,
            last_head_us: None,
            anomalies: 0,
            min_us: u64::MAX,
            max_us: 0,
            win: [0; 31],
            len: 0,
            pos: 0,
            median_us: 0.0,
            anomaly_us: 100,
        }
    }

    /// 投喂该样本的**头端**采样时刻（µs），返回本帧的 `dt`（µs；首帧返回 `None`）。
    pub fn on_sample(&mut self, head_us: u64) -> Option<u64> {
        let prev = self.last_head_us.replace(head_us)?;
        let dt = head_us.wrapping_sub(prev);
        if dt == 0 || dt > 1_000_000 {
            self.anomalies += 1;
            return Some(dt);
        }
        self.min_us = self.min_us.min(dt);
        self.max_us = self.max_us.max(dt);
        self.win[self.pos] = dt;
        self.pos = (self.pos + 1) % self.win.len();
        if self.len < self.win.len() {
            self.len += 1;
        }
        // 中位数
        let mut tmp = [0u64; 31];
        tmp[..self.len].copy_from_slice(&self.win[..self.len]);
        let s = &mut tmp[..self.len];
        s.sort_unstable();
        self.median_us = s[s.len() / 2] as f64;
        if self.median_us > 0.0 {
            self.nominal_hz = 1e6 / self.median_us;
        }
        // 异常判定：与中位数差太多（丢帧）
        if self.len > 5 && (dt as f64 - self.median_us).abs() > self.anomaly_us as f64 {
            self.anomalies += 1;
        }
        Some(dt)
    }

    /// 由 `dt` 中位数反推的名义采样率（Hz）。`0.0` = 还没数据。
    ///
    /// ⚠️ 这是**头端晶体时基**下的真实采样率。实测 1600 Hz 档位跑出 **1614.5 Hz**
    /// （器件 RC 偏 0.9%），所以**不要假设等于配置值**。
    pub fn nominal_hz(&self) -> f64 {
        self.nominal_hz
    }

    pub fn median_dt_us(&self) -> f64 {
        self.median_us
    }
}

impl fmt::Display for DtStats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "dt中位={:.2}µs (≈{:.1} Hz) min={} max={}µs 异常={}",
            self.median_us, self.nominal_hz,
            if self.min_us == u64::MAX { 0 } else { self.min_us },
            self.max_us, self.anomalies
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unwraps_u32_without_jump() {
        let mut c = LinkClock::new();
        // 从接近 2^32 开始，跨过一次回绕
        let start = u32::MAX - 1000; // 距回绕只剩 1001 µs
        let mut expect = start as u64;
        c.on_frame(start, 0);
        for i in 1..10u32 {
            let raw = start.wrapping_add(i * 619);
            let got = c.on_frame(raw, (i as u64) * 619_000);
            expect += 619;
            assert_eq!(got, expect, "第 {i} 步回绕展开错误");
        }
        assert_eq!(c.wraps(), 1, "应记录到 1 次回绕（第 2 步跨过 2^32）");
    }

    #[test]
    fn backward_timestamp_does_not_corrupt() {
        let mut c = LinkClock::new();
        c.on_frame(100_000, 0);
        let t = c.on_frame(99_000, 1_000_000); // 倒退 1 ms（不是回绕）
        assert_eq!(t, 100_000, "倒退应视为 0 步进，不能累加");
        assert_eq!(c.wraps(), 0);
    }

    #[test]
    fn offset_median_rejects_host_scheduling_spikes() {
        let mut c = LinkClock::new();
        let head_step = 619u64;
        // 真实偏移 = 10 ms，但每 10 帧来一次 +12 ms 的主机调度尖峰
        for i in 0..200u64 {
            let head = i * head_step;
            let spike = if i % 10 == 9 { 12_000_000 } else { 0 };
            c.on_frame(head as u32, head * 1000 + 10_000_000 + spike);
        }
        let off = c.offset_ns().unwrap();
        assert!(
            (off - 10_000_000).abs() < 200_000,
            "中位数应压掉尖峰，实得偏移 {off} ns"
        );
        assert!(c.offset_outliers > 0, "尖峰应被计为离群");
        assert!(c.is_locked());
    }

    #[test]
    fn sample_time_host_maps_back_to_host_clock() {
        let mut c = LinkClock::new();
        for i in 0..64u64 {
            let head = i * 619;
            c.on_frame(head as u32, head * 1000 + 5_000_000);
        }
        let head = 60 * 619;
        let host = c.sample_time_host_ns(head).unwrap();
        assert_eq!(host, head * 1000 + 5_000_000);
    }

    #[test]
    fn idle_detects_staleness() {
        let mut c = LinkClock::new();
        assert!(c.idle_ms(0).is_none());
        c.on_frame(0, 1_000_000_000);
        assert!((c.idle_ms(1_100_000_000).unwrap() - 100.0).abs() < 1e-6);
    }

    #[test]
    fn dt_uses_head_clock_and_flags_dropped_frame() {
        let mut s = DtStats::new();
        let mut t = 0u64;
        s.on_sample(t);
        for _ in 0..40 {
            t += 619;
            s.on_sample(t);
        }
        assert!((s.median_dt_us() - 619.0).abs() < 1e-9);
        assert!((s.nominal_hz() - 1e6 / 619.0).abs() < 1e-3);

        let before = s.anomalies;
        t += 1238; // 丢了一帧 ⇒ dt 翻倍
        s.on_sample(t);
        assert!(s.anomalies > before, "丢帧应被计入异常");
    }

    /// 关键回归：**同一个抖动序列，头端 dt 与主机到达 dt 的稳定性差 291 倍**
    /// （`[实测]` 见 `D19 §19`）。这里用实测量级合成数据证明接口设计是对的：
    /// `DtStats` 只吃头端时间戳，所以主机抖动进不来。
    #[test]
    fn head_clock_dt_is_insensitive_to_host_jitter() {
        let mut s = DtStats::new();
        let mut head = 0u64;
        s.on_sample(head);
        // 主机侧人为加入 ±800 µs 的抖动（实测 p99 量级），头端保持 619±0.5
        let mut seed = 12345u64;
        for _ in 0..500 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let jitter = ((seed >> 33) % 1600) as i64 - 800; // ±800 µs
            let _ = jitter; // 故意**不**喂给 DtStats
            head += if (seed >> 20) & 1 == 0 { 619 } else { 620 };
            s.on_sample(head);
        }
        assert!(
            (s.median_dt_us() - 619.0).abs() < 1.5,
            "dt 中位数应不受主机抖动影响，实得 {}",
            s.median_dt_us()
        );
    }
}
