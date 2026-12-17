//! **运行时接线**（`PLAN18 §N12`）：位姿队列 → 固定插入缓冲 + 插值 → HRTF 阈值更新 → 双耳卷积。
//!
//! # 这一层要解决的三个具体问题
//!
//! 1. **抖动**：头端 1 kHz 出数，但到主机的**到达时刻**会抖（USB 帧、调度）。
//!    若"收到就用最新一帧"，位姿序列会带锯齿 ⇒ HRTF 每块跳一次 ⇒ 声像抖。
//!    ⇒ `PoseQueue` + **固定插入缓冲**：查询 `now − buffer` 时刻的姿态，在相邻两帧之间 **slerp**。
//!    代价是位姿"变老" `buffer`（默认 3 ms），换来的是序列连续。这正是 `PLAN19 §7` 的纪律：
//!    **不要"收到就渲染"**。
//! 2. **IR 更新太勤**：每块都换 IR 既费 CPU，又会让卷积器一直在交叉。
//!    ⇒ 只有姿态变化超过 `ir_update_deg`（默认 2°）才换 IR，并用 `sahrf` 的**交叉**接上。
//!    90°/s 转动 ⇒ 45 次/秒更新（375 块/秒里的 12%）。
//! 3. **迟到的姿态**：`slew` 限幅（默认 800 °/s）拦住偶发错字节造成的"瞬间转头"。
//!
//! # 延迟口径（**必须和 `PLAN19 §3` 的预算对齐**）
//!
//! ```text
//! 头端采样+USB       1.0–2.5 ms      （saheadpose / D02）
//! 位姿插入缓冲       3.0 ms          （本模块 pose_buffer_us）
//! 分带（LR-4）       0              （PLAN17 §24：零块延迟）
//! HRTF 卷积流水线    1 块 = 2.67 ms   （crate::hrtf::Convolver，算法延迟 0）
//! 主机输出缓冲       2–5 ms
//! ─────────────────────────────────
//! 合计              ≈ 9–13 ms        （PLAN19 判据 ≤15 ms）
//! ```
//!
//! ⇒ **位姿延迟 ≠ 音频延迟**：音频延迟靠"少缓冲"压，位姿靠"固定插入缓冲"抗抖，
//! 两者相加才是 motion-to-sound。本模块把这两项**分开上报**，不许混成一个数。

use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;

use crate::pose::math::Quat;
use crate::hrtf::conv::BinauralConvolver;
use crate::hrtf::{dir_from_az_el, Map};

/// 带时间戳的姿态。
#[derive(Debug, Clone, Copy)]
pub struct PoseStamp {
    pub t_us: u64,
    pub q: Quat,
}

/// 位姿队列（时间单调递增，允许少量乱序；`VecDeque` O(1) 头删 + 二分查找，消除满容 `memmove`）。
#[derive(Debug, Clone)]
pub struct PoseQueue {
    buf: std::collections::VecDeque<PoseStamp>,
    cap: usize,
}

impl PoseQueue {
    pub fn new(cap: usize) -> Self {
        let cap = cap.max(4);
        Self { buf: std::collections::VecDeque::with_capacity(cap), cap }
    }

    /// 入队（保持按时间排序；乱序帧二分插入正确位置，重复时间戳丢弃）。
    ///
    /// **零堆分配保证**：满容时 O(1) `pop_front` 淘汰最旧帧再写入，绝不触发扩容或整段 `memmove`。
    pub fn push(&mut self, t_us: u64, q: Quat) {
        if self.buf.back().map(|s| s.t_us == t_us).unwrap_or(false) { return }
        if self.buf.len() >= self.cap {
            // 满容且新帧比队头还旧 ⇒ 直接丢弃，避免覆盖较新帧
            if self.buf.front().map(|s| t_us <= s.t_us).unwrap_or(false) { return }
            self.buf.pop_front();
        }
        if self.buf.back().map(|s| t_us > s.t_us).unwrap_or(true) {
            self.buf.push_back(PoseStamp { t_us, q });
        } else {
            // 乱序（少见）：O(log N) 二分定位插入，重复时间戳丢弃
            let pos = self.buf.partition_point(|s| s.t_us < t_us);
            if self.buf.get(pos).map(|s| s.t_us == t_us).unwrap_or(false) {
                return;
            }
            self.buf.insert(pos, PoseStamp { t_us, q });
        }
    }

    pub fn newest(&self) -> Option<PoseStamp> { self.buf.back().copied() }
    pub fn len(&self) -> usize { self.buf.len() }
    /// 清空队列（用于时钟重锚或外部时间戳倒退归零时恢复，不释放底层容量）。
    pub fn clear(&mut self) { self.buf.clear(); }
    /// O(1) 丢掉最旧一帧。
    pub fn drop_oldest(&mut self) { self.buf.pop_front(); }
    pub fn is_empty(&self) -> bool { self.buf.is_empty() }

    /// `t_us` 时刻的姿态：O(log N) 二分查找 + **slerp**；超出范围则**夹到端点**。
    ///
    /// 夹端点是刻意的：不能"没有更早的帧就返回 None"（那会让声像突然冻住）。
    pub fn pose_at(&self, t_us: u64) -> Option<Quat> {
        let first = self.buf.front()?;
        if t_us <= first.t_us { return Some(first.q) }
        if let Some(last) = self.buf.back() {
            if t_us >= last.t_us { return Some(last.q) }
        }
        let hi = self.buf.partition_point(|s| s.t_us < t_us);
        let (a, b) = (self.buf[hi - 1], self.buf[hi]);
        if b.t_us == a.t_us { return Some(b.q) }
        let t = (t_us - a.t_us) as f64 / (b.t_us - a.t_us) as f64;
        Some(a.q.slerp(b.q, t))
    }

    /// 队列跨度（µs）——用于诊断"插入缓冲是否够"。
    pub fn span_us(&self) -> u64 {
        match (self.buf.front(), self.buf.back()) {
            (Some(a), Some(b)) => b.t_us.saturating_sub(a.t_us),
            _ => 0,
        }
    }
}

// ─────────────────────────────────────────────────────────────
// 无锁 SPSC 位姿环形通道（PLAN21 §4.1 #2 / PLAN22_6 Phase 4）
// ─────────────────────────────────────────────────────────────

/// 128 字节缓存行对齐包装（消除 Apple Silicon 128 B 缓存行上的生产者/消费者伪共享）。
#[repr(align(128))]
struct CachePadded<T>(T);

struct PoseRingInner {
    slots: Box<[UnsafeCell<PoseStamp>]>,
    mask: usize,
    /// 消费者独占写（Release），生产者读（Acquire）。
    head: CachePadded<AtomicUsize>,
    /// 生产者独占写（Release），消费者读（Acquire）。
    tail: CachePadded<AtomicUsize>,
    dropped: CachePadded<AtomicU64>,
}

// 安全性：单生产者（PoseProducer）仅写 `tail` 与 `slots[tail & mask]`，
// 单消费者（PoseConsumer）仅读 `slots[head & mask]` 与写 `head`，
// 通过 Acquire/Release 建立严格的 happens-before 关系。
unsafe impl Sync for PoseRingInner {}

/// 无锁单生产者端（运行在 IMU / 回放 / UI 线程；禁止 `Clone` 以静态保证 SPSC）。
pub struct PoseProducer {
    inner: Arc<PoseRingInner>,
}

/// 无锁单消费者端（运行在音频回调线程；无锁、零分配、禁止 `Clone`）。
pub struct PoseConsumer {
    inner: Arc<PoseRingInner>,
}

/// 创建容量为 2 的幂（向上取整，至少 16，上限防溢出）的无锁 SPSC 位姿通道。
pub fn pose_channel(min_capacity: usize) -> (PoseProducer, PoseConsumer) {
    let cap = min_capacity
        .max(16)
        .checked_next_power_of_two()
        .unwrap_or(1usize << 20);
    let default_stamp = PoseStamp { t_us: 0, q: Quat::IDENTITY };
    let slots: Vec<UnsafeCell<PoseStamp>> = (0..cap)
        .map(|_| UnsafeCell::new(default_stamp))
        .collect();
    let inner = Arc::new(PoseRingInner {
        slots: slots.into_boxed_slice(),
        mask: cap - 1,
        head: CachePadded(AtomicUsize::new(0)),
        tail: CachePadded(AtomicUsize::new(0)),
        dropped: CachePadded(AtomicU64::new(0)),
    });
    (PoseProducer { inner: Arc::clone(&inner) }, PoseConsumer { inner })
}

impl PoseProducer {
    /// 非阻塞入队（零分配、无锁）。满时返回 `false` 并累加 `dropped_count`。
    pub fn try_push(&mut self, stamp: PoseStamp) -> bool {
        let tail = self.inner.tail.0.load(Ordering::Relaxed);
        let head = self.inner.head.0.load(Ordering::Acquire);
        let cap = self.inner.mask + 1;
        if tail.wrapping_sub(head) >= cap {
            self.inner.dropped.0.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        let idx = tail & self.inner.mask;
        // SAFETY: `tail - head < cap`，该槽位当前归生产者独占。
        unsafe { *self.inner.slots[idx].get() = stamp; }
        self.inner.tail.0.store(tail.wrapping_add(1), Ordering::Release);
        true
    }

    /// 通道满导致的丢帧计数。
    pub fn dropped_count(&self) -> u64 {
        self.inner.dropped.0.load(Ordering::Relaxed)
    }

    /// 通道环形容量。
    pub fn capacity(&self) -> usize {
        self.inner.mask + 1
    }
}

impl PoseConsumer {
    /// 非阻塞出队（零分配、无锁）。
    pub fn try_pop(&mut self) -> Option<PoseStamp> {
        let head = self.inner.head.0.load(Ordering::Relaxed);
        let tail = self.inner.tail.0.load(Ordering::Acquire);
        if head == tail {
            return None;
        }
        let idx = head & self.inner.mask;
        // SAFETY: `head != tail` 且经过 Acquire 同步，该槽位已完成生产者写入。
        let stamp = unsafe { *self.inner.slots[idx].get() };
        self.inner.head.0.store(head.wrapping_add(1), Ordering::Release);
        Some(stamp)
    }

    /// 一次性把当前已到达的所有位姿帧排空到音频线程私有的 `PoseQueue` 中（零分配、无锁）。
    pub fn drain_into(&mut self, queue: &mut PoseQueue) -> usize {
        let mut count = 0usize;
        while let Some(s) = self.try_pop() {
            queue.push(s.t_us, s.q);
            while queue.span_us() > 4_000_000 && queue.len() > 2 {
                queue.drop_oldest();
            }
            count += 1;
        }
        count
    }

    /// 通道满导致的丢帧计数。
    pub fn dropped_count(&self) -> u64 {
        self.inner.dropped.0.load(Ordering::Relaxed)
    }
}

/// 零分配实时位姿跟踪器（固定插入缓冲 + slerp 插值 + slew 限幅）。
///
/// 供音频回调线程独占使用：每块先 `consumer.drain_into(&mut tracker.queue)`，
/// 再调 `tracker.sample_at(now_us)` 获取平滑后的当前头部位姿。
#[derive(Debug, Clone)]
pub struct PoseTracker {
    pub queue: PoseQueue,
    pub pose_buffer_us: u64,
    pub max_turn_dps: f64,
    pose_smoothed: Option<Quat>,
    last_pose_t_us: Option<u64>,
    fallback: Quat,
}

impl PoseTracker {
    pub fn new(cap: usize, pose_buffer_us: u64, max_turn_dps: f64, fallback: Quat) -> Self {
        Self {
            queue: PoseQueue::new(cap),
            pose_buffer_us,
            max_turn_dps,
            pose_smoothed: None,
            last_pose_t_us: None,
            fallback,
        }
    }

    /// 采样 `now_us` 时刻对应的目标位姿（实际查询 `now_us - pose_buffer_us` 并施加 slew 限幅）。
    ///
    /// 若队列尚无任何帧，返回构造时指定的 `fallback` 姿态。全程零堆分配。
    pub fn sample_at(&mut self, now_us: u64) -> Quat {
        let target = now_us.saturating_sub(self.pose_buffer_us);
        let Some(q_raw) = self.queue.pose_at(target) else {
            return self.fallback;
        };
        let q = match (self.pose_smoothed, self.last_pose_t_us) {
            (Some(prev), Some(t_prev)) => {
                let dt = target.saturating_sub(t_prev) as f64 * 1e-6;
                let max_step = self.max_turn_dps * dt;
                let ang = prev.angle_to(q_raw);
                if ang > max_step {
                    let t = if ang > 1e-9 { max_step / ang } else { 1.0 };
                    prev.slerp(q_raw, t)
                } else {
                    q_raw
                }
            }
            _ => q_raw,
        };
        self.pose_smoothed = Some(q);
        self.last_pose_t_us = Some(target);
        q
    }

    /// 时钟重锚/时间戳倒退时清空队列并复位 `last_pose_t_us`，但保留 `pose_smoothed` 防止声像跳变（零分配）。
    pub fn reset_timebase(&mut self) {
        self.queue.clear();
        self.last_pose_t_us = None;
    }

    /// 最近一次输出的有效姿态（尚未收到帧时为 `fallback`）。
    pub fn current(&self) -> Quat {
        self.pose_smoothed.unwrap_or(self.fallback)
    }
}

/// 运行时配置。
#[derive(Debug, Clone, Copy)]
pub struct RendererConfig {
    pub fs: f64,
    /// HRTF 卷积块长（样本；必须 2 的幂）
    pub block: usize,
    /// **位姿插入缓冲**（µs）：查询 `now − pose_buffer_us` 的姿态
    pub pose_buffer_us: u64,
    /// 姿态变化超过该角度才换 IR（度）
    pub ir_update_deg: f64,
    /// 姿态变化率上限（度/秒）：拦偶发错字节
    pub max_turn_dps: f64,
    /// 声源在世界系的方向（默认正前）
    pub source_world: [f32; 3],
}

impl Default for RendererConfig {
    fn default() -> Self {
        Self {
            fs: 48000.0,
            block: 128,
            pose_buffer_us: 3000,
            ir_update_deg: 2.0,
            max_turn_dps: 800.0,
            source_world: [1.0, 0.0, 0.0],
        }
    }
}

/// 运行时渲染器：位姿 → 方向 → HRIR（阈值更新 + 交叉）→ 双耳卷积。
pub struct Renderer {
    pub cfg: RendererConfig,
    map: Map,
    pub queue: PoseQueue,
    conv: BinauralConvolver,
    /// 平滑后的姿态（slew 限幅后）
    pose_smoothed: Option<Quat>,
    /// 上次换 IR 时的姿态
    pose_of_ir: Option<Quat>,
    last_pose_t_us: Option<u64>,
    /// 最近一次用到的姿态（诊断/测试）
    pub last_pose: Option<Quat>,
    /// 最近一次声源在头体系的方向
    pub last_dir: [f32; 3],
    pub ir_updates: u64,
    pub blocks: u64,
}

impl Renderer {
    pub fn new(map: &Map, cfg: RendererConfig) -> Self {
        assert!(cfg.block.is_power_of_two(), "块长必须是 2 的幂");
        // 初始 IR：正前方（避免第一块没 IR）
        let q0 = Quat::IDENTITY;
        let d0 = q0.rotate_inv([cfg.source_world[0] as f64, cfg.source_world[1] as f64, cfg.source_world[2] as f64]);
        let h = map.interp([d0[0] as f32, d0[1] as f32, d0[2] as f32]);
        let il = crate::hrtf::apply_delay(&h.taps_l, h.delay_l);
        let ir = crate::hrtf::apply_delay(&h.taps_r, h.delay_r);
        Self {
            cfg,
            map: map.clone(),
            queue: PoseQueue::new(4096),
            conv: BinauralConvolver::new(cfg.block, &il, &ir),
            pose_smoothed: None,
            pose_of_ir: Some(q0),
            last_pose_t_us: None,
            last_pose: None,
            last_dir: [d0[0] as f32, d0[1] as f32, d0[2] as f32],
            ir_updates: 0,
            blocks: 0,
        }
    }

    /// **卷积流水线延迟**（样本）：一个块。位姿延迟另见 [`Self::pose_delay_us`]。
    pub fn latency_samples(&self) -> usize { self.conv.l.latency_samples() }

    /// 位姿"变老"的量（µs）= 插入缓冲。
    pub fn pose_delay_us(&self) -> u64 { self.cfg.pose_buffer_us }

    /// 位姿入队。`t_us` 是头端时间戳（已换算到主时钟）。
    pub fn push_pose(&mut self, t_us: u64, q: Quat) {
        self.queue.push(t_us, q);
        // 队列太长时只留最近 4 s（1 kHz 也不会爆）
        while self.queue.span_us() > 4_000_000 && self.queue.len() > 2 { self.queue.drop_oldest() }
    }

    /// 处理一块。`now_us` = 本块**第一个样本**的采集时刻。
    pub fn process(&mut self, x: &[f32], now_us: u64) -> (Vec<f32>, Vec<f32>) {
        let target = now_us.saturating_sub(self.cfg.pose_buffer_us);
        if let Some(q_raw) = self.queue.pose_at(target) {
            // ── slew 限幅 ──
            let q = match (self.pose_smoothed, self.last_pose_t_us) {
                (Some(prev), Some(t_prev)) => {
                    let dt = (target.saturating_sub(t_prev)) as f64 * 1e-6;
                    let max_step = self.cfg.max_turn_dps * dt;
                    let ang = prev.angle_to(q_raw);
                    if ang > max_step {
                        let t = if ang > 1e-9 { max_step / ang } else { 1.0 };
                        prev.slerp(q_raw, t)
                    } else { q_raw }
                }
                _ => q_raw,
            };
            self.pose_smoothed = Some(q);
            self.last_pose_t_us = Some(target);
            self.last_pose = Some(q);

            // ── 方向 + 阈值更新 ──
            let sw = [self.cfg.source_world[0] as f64, self.cfg.source_world[1] as f64, self.cfg.source_world[2] as f64];
            let db = q.rotate_inv(sw);
            self.last_dir = [db[0] as f32, db[1] as f32, db[2] as f32];
            let need = match self.pose_of_ir {
                None => true,
                Some(p) => p.angle_to(q) >= self.cfg.ir_update_deg,
            };
            if need {
                let h = self.map.interp([db[0] as f32, db[1] as f32, db[2] as f32]);
                let il = crate::hrtf::apply_delay(&h.taps_l, h.delay_l);
                let ir = crate::hrtf::apply_delay(&h.taps_r, h.delay_r);
                self.conv.crossfade(&il, &ir);
                self.pose_of_ir = Some(q);
                self.ir_updates += 1;
            }
        }
        self.blocks += 1;
        self.conv.process(x)
    }

    /// 诊断：当前 IR 对应的方向。
    pub fn ir_dir(&self) -> [f32; 3] { self.last_dir }

    /// ⚠️ **六路房间引擎的串接不在本 crate**：`sacore` 的 build.rs 会链接
    /// `libarpack_bundle.dylib`（ARPACK 求解器），跨 crate 的测试二进制拿不到它的 rpath
    /// ⇒ 把 sacore 变成这里的依赖会让 `cargo test` 直接 SIGABRT。
    /// 链路测试放在 `crates/sacore/tests/room_plus_hrtf.rs`（属主是 sacore，rpath 正常）。
    /// 生产侧集成时按同样顺序接：`StreamEngine`（单声道六路，0 延迟）→ 本 crate 的卷积（1 块）。

    /// 便捷构造：从 `.sahrf` 字节加载。
    pub fn from_bytes(bytes: &[u8], cfg: RendererConfig) -> Result<Self, crate::hrtf::Error> {
        let map = Map::parse(bytes)?;
        Ok(Self::new(&map, cfg))
    }
}

/// 只把声源方向（度）转成头体系方向——测试与外部调用用。
pub fn dir_of_source(q: Quat, az_deg: f32, el_deg: f32) -> [f32; 3] {
    let world = dir_from_az_el(az_deg, el_deg);
    let d = q.rotate_inv([world[0] as f64, world[1] as f64, world[2] as f64]);
    [d[0] as f32, d[1] as f32, d[2] as f32]
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::pose::math::Quat;

    const FIXTURE: &[u8] = include_bytes!("../assets/sadie2_d1_az30_el15.sahrf");
    const FS: f64 = 48000.0;

    fn map() -> Map { Map::parse(FIXTURE).unwrap() }

    /// 一条 90°/s 的 yaw 斜坡（真实姿态）。
    fn ramp_yaw(t_s: f64) -> Quat { Quat::from_ypr_deg(90.0 * t_s, 0.0, 0.0) }

    /// **判据 1**：队列插值必须精确还原斜坡，越界要夹端点（不能"冻住"或返回 None）。
    #[test]
    fn queue_interpolates_and_clamps() {
        let mut q = PoseQueue::new(4096);
        for k in 0..1000u64 { q.push(k * 1000, ramp_yaw(k as f64 * 1e-3)) }
        let mut worst = 0.0f64;
        for k in 0..999 { // 在相邻两帧中点查询
            let t = k * 1000 + 500;
            let got = q.pose_at(t).unwrap().to_ypr_deg().0;
            let want = ramp_yaw(t as f64 * 1e-6).to_ypr_deg().0;
            worst = worst.max((got - want).abs());
        }
        println!("插值最大偏差 {worst:.2e}°（slerp 在斜坡上应精确）");
        assert!(worst < 1e-6, "插值不准：{worst:.2e}");
        // 越界夹端点
        assert!(q.pose_at(0).is_some());
        assert!(q.pose_at(10_000_000).is_some());
        println!("越界查询：早端 {:?}、晚端 {:?}", q.pose_at(0).is_some(), q.pose_at(10_000_000).is_some());
    }

    /// **判据 2（核心）**：固定插入缓冲 + 插值要显著压住"到达抖动"造成的锯齿。
    ///
    /// # 两个必须做对的建模点（都踩过）
    ///
    /// 1. 必须**流式**入队：先推完再查，"最新"自然恒定 ⇒ 基线锯齿为 0，判据会反向"证明"缓冲有害。
    /// 2. 队列的时间戳必须是**头端采样时刻**（`hw/doc/D02 §6.2` 的要求），
    ///    到达抖动只影响"何时可见"。第一版把**到达时刻**当时间戳 ⇒ 数据本身带抖，
    ///    插值救不回来（实测只改善 1.3×）。这也顺带说明了**为什么固件必须打采样时间戳**。
    #[test]
    fn pose_buffer_suppresses_jitter() {
        let mut s = 0x5EEDu64;
        let mut rnd = || {
            s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
            ((s.wrapping_mul(0x2545F4914F6CDD1D) >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        };
        let n = 4000u64;
        let (rate, buffer_us) = (300.0f64, 3000u64);
        let mut q = PoseQueue::new(8192);       // 按**采样时刻**入队
        let mut received: Vec<(u64, Quat)> = Vec::new(); // (到达时刻, 姿态)
        let mut naive = Vec::new();
        let mut smoothed = Vec::new();
        for k in 0..n {
            let t_true = k * 1000;
            let jitter = (rnd() * 1000.0) as i64;
            let t_arr = (t_true as i64 + jitter).max(0) as u64;
            let pose = Quat::from_ypr_deg(rate * t_true as f64 * 1e-6, 0.0, 0.0);
            q.push(t_true, pose);
            received.push((t_arr, pose));
            let t_render = t_true;

            // 基线：渲染时刻"已到达的最新一帧"（它的**采样时刻**随到达抖动而变）
            if let Some((_, qq)) = received.iter().filter(|(ta, _)| *ta <= t_render).last() {
                naive.push(qq.to_ypr_deg().0);
            }
            // 本模块：固定插入缓冲 + 插值（按采样时刻）
            if let Some(qq) = q.pose_at(t_render.saturating_sub(buffer_us)) {
                smoothed.push(qq.to_ypr_deg().0);
            }
        }
        // 解缠（yaw 在 ±180 环绕；300°/s × 4 s = 1200°）
        let unwrap = |v: &[f64]| -> Vec<f64> {
            let mut out = Vec::with_capacity(v.len());
            let mut acc = v.first().copied().unwrap_or(0.0);
            out.push(acc);
            for w in v.windows(2) {
                let mut d = w[1] - w[0];
                while d > 180.0 { d -= 360.0 }
                while d < -180.0 { d += 360.0 }
                acc += d;
                out.push(acc);
            }
            out
        };
        let jag = |v: &[f64]| -> f64 {
            let v = unwrap(v);
            let d: Vec<f64> = v.windows(3).map(|w| w[2] - 2.0 * w[1] + w[0]).collect();
            let m = d.iter().sum::<f64>() / d.len() as f64;
            (d.iter().map(|x| (x - m).powi(2)).sum::<f64>() / d.len() as f64).sqrt()
        };
        let (jn, js) = (jag(&naive), jag(&smoothed));
        println!("300°/s + ±1 ms 到达抖动：yaw 二阶差分 std 无缓冲 {jn:.5}° vs 3 ms 缓冲 {js:.5}°（改善 {:.1}×）",
                 jn / js.max(1e-12));
        assert!(js < jn / 3.0, "插值缓冲没压住抖动：{js:.5} vs {jn:.5}");
        println!("（代价：位姿平均变老 ≈{buffer_us} µs）");
    }

    /// **判据 3**：IR 只在姿态变化超过阈值时才更新（CPU 上界）。
    #[test]
    fn ir_updates_only_on_threshold() {
        let m = map();
        let cfg = RendererConfig { ir_update_deg: 2.0, ..Default::default() };
        // 慢转：每块 0.5° ⇒ 1 s 内约 0.5*375/2 = 94 次更新；再对照"每块都换"的 375 次
        let mut r = Renderer::new(&m, cfg);
        let block = cfg.block;
        let mut t = 0u64;
        let block_us = (block as f64 / FS * 1e6) as u64;
        let mut k = 0usize;
        while k < 375 {
            r.push_pose(t, Quat::from_ypr_deg(0.5 * k as f64, 0.0, 0.0));
            r.process(&vec![0.0f32; block], t);
            t += block_us;
            k += 1;
        }
        println!("慢转 0.5°/块（1 s）：IR 更新 {} 次（每块都换应为 375 次）", r.ir_updates);
        assert!(r.ir_updates > 50 && r.ir_updates < 150, "阈值更新次数异常：{}", r.ir_updates);

        // 快转：120°/s ⇒ 每块 0.32°? 不，block=2.67ms ⇒ 0.32°/块 ⇒ 6.4 块/2° ⇒ 约 59 次/s
        let mut r2 = Renderer::new(&m, RendererConfig { ir_update_deg: 2.0, ..Default::default() });
        let mut k = 0usize;
        let mut t = 0u64;
        while k < 375 {
            let t_s = (k * block) as f64 / FS;
            r2.push_pose(t, Quat::from_ypr_deg(120.0 * t_s, 0.0, 0.0));
            r2.process(&vec![0.0f32; block], t);
            t += block_us;
            k += 1;
        }
        println!("快转 120°/s：IR 更新 {} 次（≈120/2=60 次/s）", r2.ir_updates);
        assert!(r2.ir_updates > 40 && r2.ir_updates < 90, "快转更新次数异常：{}", r2.ir_updates);
    }

    /// **判据 4**：延迟口径——冲激在输出流的第 `block` 个样本出现（流水线 1 块）。
    #[test]
    fn latency_is_accounted_and_measurable() {
        let m = map();
        let cfg = RendererConfig::default();
        let mut r = Renderer::new(&m, cfg);
        assert_eq!(r.latency_samples(), cfg.block);
        assert_eq!(r.pose_delay_us(), cfg.pose_buffer_us);
        let block = cfg.block;
        // 单位脉冲进第 0 块
        let mut x = vec![0.0f32; block];
        x[0] = 1.0;
        r.push_pose(0, Quat::IDENTITY);
        let (l0, _) = r.process(&x, 0);
        let (l1, _) = r.process(&vec![0.0f32; block], (block as f64 / FS * 1e6) as u64);
        let mut out = l0;
        out.extend(l1);
        // HRIR 自身有 ~95 样本的对齐基准 ⇒ 峰位 = block + 该耳的延迟
        let pk = out.iter().enumerate().fold((0usize, 0.0f32), |a, (i, v)| if v.abs() > a.1 { (i, v.abs()) } else { a });
        let budget_ms = (r.latency_samples() as f64 / FS * 1e3) + r.pose_delay_us() as f64 * 1e-3;
        println!("冲激峰位 {} 样本；卷积流水线 {} 样本（{:.2} ms）+ 位姿缓冲 {:.1} ms ⇒ 合计 {:.1} ms",
                 pk.0, r.latency_samples(), r.latency_samples() as f64 / FS * 1e3,
                 r.pose_delay_us() as f64 * 1e-3, budget_ms);
        // ⚠️ `[踩过]` 不能拿"第一个非零样本"当流水线延迟：
        // overlap-save 的**算法延迟是 0**，所以输出流第 0 个样本就有内容；
        // 波形峰位 = **HRIR 自身的对齐基准**（`§10.2` 的 TARGET=95）+ 该耳 delay。
        // 流水线延迟是**调度**性质（1 块），必须单独上报、单独断言。
        let hrir_delay_ms = pk.0 as f64 / FS * 1e3;
        let total_ms = budget_ms + hrir_delay_ms;
        println!("   波形峰位 = HRIR 对齐延迟 {:.2} ms（可烘焙侧调小 `align_target`）；\
                  含它则合计 {:.1} ms", hrir_delay_ms, total_ms);
        assert_eq!(r.latency_samples(), block, "流水线延迟必须正好一个块");
        assert!(hrir_delay_ms > 1.0 && hrir_delay_ms < 3.0, "HRIR 对齐延迟异常：{hrir_delay_ms:.2} ms");
        assert!(total_ms < 15.0, "延迟预算超 PLAN19 判据：{total_ms:.1} ms");
    }

    /// **判据 5**：转头 180° 后，左右耳能量关系必须翻转（头部阴影）。
    #[test]
    fn head_shadow_flips_with_yaw() {
        let m = map();
        let cfg = RendererConfig { ir_update_deg: 0.5, source_world: [1.0, 0.0, 0.0], ..Default::default() };
        let block = cfg.block;
        let mut r = Renderer::new(&m, cfg);
        let n = ((0.5 * FS) as usize / block) * block; // 必须是块长整数倍
        let x: Vec<f32> = (0..n).map(|k| (2.0 * std::f32::consts::PI * 1000.0 * k as f32 / FS as f32).sin()).collect();

        let render_at = |yaw: f64| -> (f64, f64) {
            let mut r2 = Renderer::new(&m, RendererConfig { ir_update_deg: 0.5, ..Default::default() });
            let mut t = 0u64;
            let mut el = 0.0f64;
            let mut er = 0.0f64;
            for ch in x.chunks(block) {
                r2.push_pose(t, Quat::from_ypr_deg(yaw, 0.0, 0.0));
                let (l, rr) = r2.process(ch, t);
                el += l.iter().map(|v| (v * v) as f64).sum::<f64>();
                er += rr.iter().map(|v| (v * v) as f64).sum::<f64>();
                t += (block as f64 / FS * 1e6) as u64;
            }
            (el, er)
        };
        let (l_pos, r_pos) = render_at(90.0);   // 头向左转 90° ⇒ 声源在头的**右侧**
        let (l_neg, r_neg) = render_at(-90.0);  // 头向右转 ⇒ 声源在左侧
        println!("yaw=+90°：左 {:.1} dB / 右 {:.1} dB", 10.0 * l_pos.log10(), 10.0 * r_pos.log10());
        println!("yaw=−90°：左 {:.1} dB / 右 {:.1} dB", 10.0 * l_neg.log10(), 10.0 * r_neg.log10());
        assert!(r_pos > l_pos, "yaw=+90° 时右耳应更强（声源在右）");
        assert!(l_neg > r_neg, "yaw=−90° 时左耳应更强");
        let _ = (&mut r, &m);
    }

    /// **判据 6**：slew 限幅要拦住"瞬间转头"（偶发错字节），且不干扰正常转动。
    #[test]
    fn slew_limits_absurd_pose_steps() {
        let m = map();
        // ⚠️ 必须把插入缓冲设 0：否则 `pose_at(now − 3 ms)` 会落在最新帧之前，
        // 被夹到最旧帧 ⇒ 根本没测到"阶跃"（第一版就是这样，yaw 打印 0.00）。
        let cfg = RendererConfig { max_turn_dps: 800.0, pose_buffer_us: 0, ..Default::default() };
        let mut r = Renderer::new(&m, cfg);
        let block = cfg.block;
        let block_us = (block as f64 / FS * 1e6) as u64;
        // 正常帧
        r.push_pose(0, Quat::IDENTITY);
        r.process(&vec![0.0f32; block], 0);
        // 一个 90° 的"错字节"帧（1 帧 = 2.67 ms；800°/s ⇒ 最多 2.1°）
        r.push_pose(block_us, Quat::from_ypr_deg(90.0, 0.0, 0.0));
        r.process(&vec![0.0f32; block], block_us);
        let yaw = r.last_pose.unwrap().to_ypr_deg().0;
        println!("90° 错字节帧后，平滑姿态 yaw = {yaw:.2}°（限速 800 °/s × 2.67 ms ⇒ ≤2.1°）");
        assert!(yaw > 1.0 && yaw <= 2.2, "slew 限幅异常：{yaw:.2}°");
    }
}


#[cfg(test)]
mod queue_cost {
    use super::*;

    /// `[实测]` 满队列 push（含 `Vec::remove(0)` 的 memmove）到底有多贵。
    ///
    /// 目的：判断"O(n) 淘汰"是否值得改成环形数组。传感器 200~1000 Hz，
    /// 若单次 push < 1 µs，则占一个核的 < 0.1% ⇒ **不值得**为它引入 `UnsafeCell`。
    #[test]
    fn push_cost_at_sensor_rates() {
        let q0 = Quat::IDENTITY;
        for cap in [16usize, 64, 256, 1024] {
            let mut q = PoseQueue::new(cap);
            for i in 0..cap { q.push(i as u64 * 5000, q0) }
            let n = 200_000;
            let t0 = std::time::Instant::now();
            for i in 0..n {
                q.push((cap as u64 + i as u64) * 5000, q0);
            }
            let per = t0.elapsed().as_secs_f64() / n as f64;
            // 满队列稳态：每秒 1000 帧时的占用
            println!("cap {cap:>5}：{:.3} µs/次 ⇒ 1000 Hz 时占一个核 {:.4}%",
                     per * 1e6, per * 1000.0 * 100.0);
        }
    }

    #[test]
    fn spsc_channel_transfers_poses_across_threads() {
        let (mut tx, mut rx) = pose_channel(64);
        assert_eq!(tx.capacity(), 64);

        // 先测满载溢出计数
        for i in 0..70u64 {
            let ok = tx.try_push(PoseStamp { t_us: i, q: Quat::IDENTITY });
            if i < 64 { assert!(ok); } else { assert!(!ok); }
        }
        assert_eq!(tx.dropped_count(), 6);
        assert_eq!(rx.dropped_count(), 6);
        let mut q = PoseQueue::new(128);
        assert_eq!(rx.drain_into(&mut q), 64);
        assert_eq!(q.len(), 64);

        // 跨线程并发 20_000 帧严格保序校验
        let n = 20_000u64;
        let producer = std::thread::spawn(move || {
            for i in 1..=n {
                let s = PoseStamp {
                    t_us: i * 1000,
                    q: Quat::from_ypr_deg((i % 360) as f64, 0.0, 0.0),
                };
                while !tx.try_push(s) {
                    std::hint::spin_loop();
                }
            }
        });
        let mut received = 0u64;
        let mut last_t = 0u64;
        while received < n {
            if let Some(s) = rx.try_pop() {
                assert_eq!(s.t_us, last_t + 1000, "SPSC 乱序或丢帧");
                last_t = s.t_us;
                received += 1;
            } else {
                std::hint::spin_loop();
            }
        }
        producer.join().unwrap();
        assert_eq!(received, n);
    }

    #[test]
    fn pose_tracker_interpolates_and_slew_limits() {
        let mut tracker = PoseTracker::new(128, 3000, 800.0, Quat::IDENTITY);
        // 尚无帧时返回 fallback
        assert!(tracker.sample_at(10_000).angle_to(Quat::IDENTITY) < 1e-9);

        tracker.queue.push(0, Quat::IDENTITY);
        tracker.queue.push(10_000, Quat::from_ypr_deg(1.0, 0.0, 0.0));
        // now=8_000, buffer=3_000 => target=5_000 => 0.5°
        let mid = tracker.sample_at(8_000).to_ypr_deg().0;
        assert!((mid - 0.5).abs() < 1e-4, "expected 0.5°, got {mid}");

        // 瞬时 90° 阶跃应被 slew 限幅（dt = 3 ms, 800°/s => max +2.4°）
        tracker.queue.push(13_000, Quat::from_ypr_deg(90.0, 0.0, 0.0));
        let limited = tracker.sample_at(11_000).to_ypr_deg().0;
        assert!(limited > 0.5 && limited <= 3.1, "slew 限幅异常: {limited}");
    }
}
