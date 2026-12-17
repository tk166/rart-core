//! **模式选择器 / 降级链**：决定当前给渲染侧的是「跟踪姿态」还是「冻结姿态」。
//!
//! 参考实现：AOSP `libheadtracking/ModeSelector.cpp`（Apache-2.0）。
//!
//! # 为什么不是照抄 AOSP 的三模式
//!
//! AOSP 有 **SCREEN_RELATIVE / WORLD_RELATIVE / STATIC** 三档，但它的前提是
//! **屏幕侧还有一路 IMU**（`screenToHead` 由两个 IMU 的相对位姿算出）。
//! 我们只有耳机侧一颗 6 轴 ⇒ 那一路**不存在**，照抄会写出一堆永远走不到的分支。
//!
//! 而且 `PLAN19 §7` 的接口契约里**没有 mode 字段**：
//!
//! ```text
//! 输入（主机侧）：pose = { q, t_host_us, quality }
//! ```
//!
//! ⇒ 「世界锁定 / 头锁定」在**渲染侧**区分（同一个 pose，换反变换公式），
//! **不是** tracker 的职责。tracker 该负责的是：
//!
//! > **当跟踪不可信时，把 pose 冻结在最后一个可信值上**（而不是继续外推）。
//!
//! 这正是 AOSP 降级链 `WORLD_RELATIVE → STATIC` 那一步——我们保留这一条，
//! 去掉需要屏幕 IMU 的那两步。
//!
//! # 降级判据（AOSP 的 `freshnessTimeout`）
//!
//! | 条件 | 结果 |
//! |---|---|
//! | `pose` 新鲜 且 融合未降级 | **TRACKING**（正常跟头）|
//! | 超时 / 融合降级 / 显式冻结 | **FROZEN**（保持最后可信 pose，不外推）|
//! | 从未有过可信 pose | **STATIC**（恒等姿态，等价于"不做空间化"）|
//!
//! ⚠️ **FROZEN 与 STATIC 必须分开**：前者保留音场方向（用户不会听到跳变），
//! 后者会突然"回到正前方"——只有在一次可信 pose 都没拿到时才允许 STATIC。

use crate::pose::anchor::quality;
use crate::pose::math::{Quat, Vec3};

/// 对外输出的跟踪状态。
///
/// ⚠️ 这只是 **tracker 侧**的状态，与渲染侧的"世界锁定/头锁定"是正交的两件事。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrackMode {
    /// 一次可信 pose 都没有（上电瞬间）。消费方应输出恒等姿态。
    Static,
    /// 正常跟踪。
    Tracking,
    /// 冻结在最后的可信 pose（跟踪不可信，但**不外推、不跳变**）。
    Frozen,
}

impl TrackMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Static => "STATIC",
            Self::Tracking => "TRACKING",
            Self::Frozen => "FROZEN",
        }
    }
}

/// 降级原因（用于日志/诊断；消费方可忽略）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DegradeReason {
    /// 从未有过可信 pose
    NoPoseYet,
    /// 距上次可信 pose 超过 `freshness_timeout_ms`
    Stale,
    /// 融合层报 `YAW_DEGRADED`（仅陀螺，或从未锚定）
    FusionDegraded,
    /// 显式冻结（例如用户在看视频、或不想要自动回中）
    ExplicitFreeze,
}

impl DegradeReason {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::NoPoseYet => "no pose yet",
            Self::Stale => "stale",
            Self::FusionDegraded => "fusion degraded",
            Self::ExplicitFreeze => "explicit freeze",
        }
    }
}

/// 参数。默认值来自 AOSP 与我们的实测。
#[derive(Debug, Clone, Copy)]
pub struct ModeSelectorConfig {
    /// 判定"新鲜"的超时（毫秒）。AOSP：`kFreshnessTimeout = 120 ms`。
    ///
    /// AOSP 的推导：BLE 最大连接间隔 50 ms，HT 传感器事件间隔视采样率/调度而定
    /// ⇒ `2 × 50 + 20 = 120 ms` 合理。
    ///
    /// ⚠️ **我们不照抄这个数字**：我们是 3 Mbaud 有线 + USB CDC，`D19 §19` 实测
    /// 主机侧到达抖动 p99 = 840 µs、最长 12.7 ms。用 120 ms 会让"真的断了"
    /// 迟迟不报。默认取 **50 ms**（≈ 4 倍实测最长抖动，仍远大于 1 ms USB 帧）。
    pub freshness_timeout_ms: f64,
    /// `YAW_DEGRADED` 时是否冻结**姿态**。
    ///
    /// ⚠️ **默认 false**，这不是随便定的（`[实测]` 抓包抓出来的）：
    ///
    /// `PLAN19 §7` 的契约原文是「若 quality 标记融合降级 ⇒ **平移**冻结在最后有效值」——
    /// **只冻结平移，不冻结姿态**。第一版我把它误读成"冻结一切"，默认设了 `true`，
    /// 结果在真实抓包上：开机 6 s 窗口未填满 ⇒ `YAW_DEGRADED` 恒成立 ⇒ **永远 STATIC**
    /// （`TRACKING` 占比 0.0%），而且形成死锁（要 pose 才能锚定，没锚定就不采信 pose）。
    ///
    /// 正确语义：融合降级时**姿态继续跟踪**（yaw 会漂，但比"冻结 6 s"好得多），
    /// 只把**平移**冻在最后有效值（见 [`ModeOut::p`]，降级时它不会更新）。
    pub freeze_pose_on_yaw_degraded: bool,
    /// `YAW_DEGRADED` 时是否冻结**平移**。默认 **true**（这是契约明确要求的）。
    pub freeze_translation_on_degraded: bool,
    /// 冻结后至少要过多久才允许恢复跟踪（毫秒）。
    ///
    /// 防止"抖一下 → 冻结 → 立刻恢复"造成的音场抖动。
    /// 默认 0（恢复由 pose 新鲜度自然决定；调大可用于抗抖动场景）。
    pub min_frozen_ms: f64,
}

impl Default for ModeSelectorConfig {
    fn default() -> Self {
        Self {
            freshness_timeout_ms: 50.0,
            freeze_pose_on_yaw_degraded: false, // 见字段注释：契约只要求冻结平移
            freeze_translation_on_degraded: true,
            min_frozen_ms: 0.0,
        }
    }
}

/// 一次 `update` 的结果。
#[derive(Debug, Clone, Copy)]
pub struct ModeOut {
    /// 应当交给渲染侧的**头→世界**姿态。
    pub q: Quat,
    /// 应当交给渲染侧的平移（米，会话相对）。
    pub p: Vec3,
    /// 实际输出所用的时间戳（毫秒，与输入同一时基）。
    ///
    /// 冻结时它是**最后可信 pose 的时刻**，不是当前时刻——这样渲染侧按
    /// "t_host + 固定延迟"排队时会自然重复最后一帧，而不是插值到未来。
    pub t_ms: f64,
    pub mode: TrackMode,
    /// 本步发生降级时的原因（正常时为 `None`）。
    pub reason: Option<DegradeReason>,
    /// 累计降级次数（诊断）。
    pub degrade_count: u32,
    /// 累计恢复次数（诊断）。
    pub recover_count: u32,
}

/// 模式选择器（AOSP `ModeSelector` 的降级链，去掉需要屏幕 IMU 的部分）。
#[derive(Debug, Clone)]
pub struct ModeSelector {
    pub cfg: ModeSelectorConfig,
    /// 显式冻结开关（对应 `HEAD_LOCKED` / "不要自动跟踪"的产品需求）
    pub explicit_freeze: bool,
    mode: TrackMode,
    /// 最后一次**可信**的 pose
    last: Option<(f64, Quat, Vec3)>,
    /// 最后一次**有效平移**（降级时可单独冻结它，姿态仍在跟）
    last_trans: Vec3,
    /// 进入 FROZEN 的时刻（用于 `min_frozen_ms`）
    frozen_since: Option<f64>,
    /// 上一次**看到** pose 的时刻（与"最后可信时刻" `last` 区分开）
    last_seen: Option<f64>,
    degrade_count: u32,
    recover_count: u32,
    /// 最近一次降级原因
    last_reason: Option<DegradeReason>,
}

impl Default for ModeSelector {
    fn default() -> Self {
        Self::new(ModeSelectorConfig::default())
    }
}

impl ModeSelector {
    pub fn new(cfg: ModeSelectorConfig) -> Self {
        Self {
            cfg,
            explicit_freeze: false,
            mode: TrackMode::Static,
            last: None,
            last_trans: [0.0, 0.0, 0.0],
            frozen_since: None,
            last_seen: None,
            degrade_count: 0,
            recover_count: 0,
            last_reason: None,
        }
    }

    pub fn mode(&self) -> TrackMode {
        self.mode
    }

    /// 显式冻结/解冻（产品层的"头锁定"或"停止跟踪"开关）。
    pub fn set_explicit_freeze(&mut self, on: bool) {
        self.explicit_freeze = on;
    }

    /// 强制重新开始（清掉历史；例如重连后）。
    pub fn reset(&mut self) {
        self.mode = TrackMode::Static;
        self.last = None;
        self.last_trans = [0.0, 0.0, 0.0];
        self.frozen_since = None;
        self.last_seen = None;
        self.last_reason = Some(DegradeReason::NoPoseYet);
    }

    /// 一步。
    ///
    /// * `t_ms`：当前时刻（毫秒，与 `quality` 同一时基）
    /// * `q` / `p`：融合层给出的姿态与平移
    /// * `quality`：`anchor::quality` 的位组合
    pub fn update(&mut self, t_ms: f64, q: Quat, p: Vec3, q_flags: u8) -> ModeOut {
        let yaw_degraded = (q_flags & quality::YAW_DEGRADED) != 0;
        // 姿态能不能跟：只有"显式要求冻结姿态"时，降级才影响姿态
        let pose_ok = !(self.cfg.freeze_pose_on_yaw_degraded && yaw_degraded);
        // 平移能不能跟：契约要求降级时冻结平移
        let trans_ok = !(self.cfg.freeze_translation_on_degraded && yaw_degraded);

        // ── 判断本步能不能"采信"这次 pose ──
        //
        // 关键：`t_ms` 由调用方每帧都推进，但**姿态是不是可信**取决于：
        //  ① 有没有显式冻结；
        //  ② 融合是否降级；
        //  ③ 距上次采信有没有超时（AOSP `freshnessTimeout`）。
        //
        // ⚠️ 注意"超时"的判据不能拿 `t_ms - t_last` 比（那样每次都在比，
        //    而 `t_last` 是我们自己刚更新的）⇒ 必须比 `t_ms - t_last_seen`，
        //    即"距上一次**看到**pose 的时间"。这里用 `last_seen` 单独记。
        let gap_ms = self.last_seen.map(|t| t_ms - t);
        self.last_seen = Some(t_ms);

        let stale = match gap_ms {
            Some(g) => g > self.cfg.freshness_timeout_ms,
            None => false, // 第一次调用不判超时
        };

        let (can_track, reason) = if self.explicit_freeze {
            (false, Some(DegradeReason::ExplicitFreeze))
        } else if stale {
            (false, Some(DegradeReason::Stale))
        } else if !pose_ok {
            (false, Some(DegradeReason::FusionDegraded))
        } else {
            (true, None)
        };

        // ⚠️ 首帧即使 `can_track = true` 也只能给 `STATIC`：
        //    那时还没有任何"可信 pose"作为基准，直接宣布 TRACKING 会让消费方
        //    以为"跟踪已建立"，但它其实不知道这是第一帧还是恢复后的第一帧。
        //    `[踩过]` 第一版把 `can_track` 直接映射成 TRACKING，`first_call_is_static` 当场抓到。
        let want = if self.last.is_none() {
            TrackMode::Static
        } else if can_track {
            TrackMode::Tracking
        } else {
            TrackMode::Frozen
        };

        // `min_frozen_ms`：刚冻结不许立刻恢复
        let want = if want == TrackMode::Tracking {
            match self.frozen_since {
                Some(t0) if (t_ms - t0) < self.cfg.min_frozen_ms => TrackMode::Frozen,
                _ => TrackMode::Tracking,
            }
        } else {
            want
        };

        // ── 模式迁移记账 ──
        if want != self.mode {
            // ⚠️ 计数语义要精确（踩过）：只有 `Tracking → 其他` 才叫"降级"，
            //    只有 `Frozen → Tracking` 才叫"恢复"。
            //    `Static → Tracking` 是**首次建立跟踪**，既不是降级也不是恢复，
            //    否则 `recover_count` 会把"上电第一次"算成一次恢复。
            match (self.mode, want) {
                (TrackMode::Tracking, _) => self.degrade_count += 1,
                (TrackMode::Frozen, TrackMode::Tracking) => self.recover_count += 1,
                _ => {}
            }
            self.mode = want;
            self.frozen_since = if want == TrackMode::Frozen { Some(t_ms) } else { None };
            self.last_reason = reason;
        } else if reason.is_some() {
            self.last_reason = reason;
        }

        // ⚠️ **先把这次可信 pose 记下来，再决定怎么输出**。
        //    `[踩过]` 第一版只在 `Tracking` 分支里更新 `last`，于是：
        //    首帧给 STATIC ⇒ `last` 没被填 ⇒ 下一帧仍判"没历史" ⇒ 永远 STATIC（自锁）。
        //    正确顺序：`can_track` 时**无条件**记为"最后可信"，输出形态由 `mode` 决定。
        if can_track {
            self.last = Some((t_ms, q, p));
            if trans_ok {
                self.last_trans = p;
            }
        }

        // ── 产出 ──
        match self.mode {
            TrackMode::Tracking => {
                ModeOut {
                    q,
                    // ⭐ 契约（`PLAN19 §7`）：融合降级时**平移**冻结在最后有效值。
                    p: if trans_ok { p } else { self.last_trans },
                    t_ms,
                    mode: TrackMode::Tracking,
                    reason: if !trans_ok { Some(DegradeReason::FusionDegraded) } else { None },
                    degrade_count: self.degrade_count,
                    recover_count: self.recover_count,
                }
            }
            TrackMode::Frozen => {
                let (t_last, q_last, _p_last) = self.last.expect("Frozen 要求有历史");
                ModeOut {
                    q: q_last,
                    // 冻结态同样返回冻结后的有效平移 `last_trans`，避免降级期间未冻结的 p 泄漏
                    p: self.last_trans,
                    // ⚠️ 用**最后可信时刻**，不是当前时刻：渲染侧按时戳排队时
                    // 会自然重复最后一帧，而不是把它当成"刚采到的"。
                    t_ms: t_last,
                    mode: TrackMode::Frozen,
                    reason: self.last_reason,
                    degrade_count: self.degrade_count,
                    recover_count: self.recover_count,
                }
            }
            TrackMode::Static => ModeOut {
                q: Quat::IDENTITY,
                p: [0.0, 0.0, 0.0],
                t_ms,
                mode: TrackMode::Static,
                reason: Some(self.last_reason.unwrap_or(DegradeReason::NoPoseYet)),
                degrade_count: self.degrade_count,
                recover_count: self.recover_count,
            },
        }
    }

    /// 无新样本到达时的周期性超时检查（`PLAN24 §11.2 P1-2`）。
    ///
    /// 拔线/串口静默时 `update()` 不会被调用；调用方应在读超时或定时器回调中调用 `tick(now_ms)`，
    /// 使 `Tracking` 在超过 `freshness_timeout_ms` 后及时平滑切入 `Frozen(Stale)`。
    pub fn tick(&mut self, now_ms: f64) -> ModeOut {
        let stale = self
            .last_seen
            .map(|t| (now_ms - t) > self.cfg.freshness_timeout_ms)
            .unwrap_or(false);
        if self.explicit_freeze {
            if self.mode == TrackMode::Tracking {
                self.degrade_count += 1;
                self.mode = TrackMode::Frozen;
                self.frozen_since = Some(now_ms);
            }
            self.last_reason = Some(DegradeReason::ExplicitFreeze);
        } else if stale && self.last.is_some() {
            if self.mode == TrackMode::Tracking {
                self.degrade_count += 1;
                self.mode = TrackMode::Frozen;
                self.frozen_since = Some(now_ms);
            }
            self.last_reason = Some(DegradeReason::Stale);
        }
        match self.mode {
            TrackMode::Tracking | TrackMode::Frozen => {
                if let Some((t_last, q_last, p_last)) = self.last {
                    ModeOut {
                        q: q_last,
                        p: if self.mode == TrackMode::Frozen { self.last_trans } else { p_last },
                        t_ms: t_last,
                        mode: self.mode,
                        reason: if self.mode == TrackMode::Frozen { self.last_reason } else { None },
                        degrade_count: self.degrade_count,
                        recover_count: self.recover_count,
                    }
                } else {
                    ModeOut {
                        q: Quat::IDENTITY,
                        p: [0.0, 0.0, 0.0],
                        t_ms: now_ms,
                        mode: TrackMode::Static,
                        reason: Some(DegradeReason::NoPoseYet),
                        degrade_count: self.degrade_count,
                        recover_count: self.recover_count,
                    }
                }
            }
            TrackMode::Static => ModeOut {
                q: Quat::IDENTITY,
                p: [0.0, 0.0, 0.0],
                t_ms: now_ms,
                mode: TrackMode::Static,
                reason: Some(self.last_reason.unwrap_or(DegradeReason::NoPoseYet)),
                degrade_count: self.degrade_count,
                recover_count: self.recover_count,
            },
        }
    }

    /// 距上次看到 pose 多久（毫秒）。`None` = 从未。
    pub fn idle_ms(&self, now_ms: f64) -> Option<f64> {
        self.last_seen.map(|t| now_ms - t)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DT_MS: f64 = 0.619; // 1600 Hz 档位的实际周期（619 µs）

    fn cfg() -> ModeSelectorConfig {
        ModeSelectorConfig::default()
    }

    /// **判据 1**：第一次调用只能是 `STATIC`（没有历史，不该假装在跟踪）。
    #[test]
    fn first_call_is_static() {
        let mut m = ModeSelector::new(cfg());
        let out = m.update(0.0, Quat::from_ypr_deg(10.0, 0.0, 0.0), [0.0; 3], quality::ANCHORED);
        assert_eq!(out.mode, TrackMode::Static);
        assert_eq!(out.q, Quat::IDENTITY, "STATIC 必须给恒等姿态");
        assert_eq!(out.reason, Some(DegradeReason::NoPoseYet));
    }

    /// **判据 2**：正常流式（`ANCHORED`、按时到达）应一直是 `TRACKING`。
    #[test]
    fn steady_stream_tracks() {
        let mut m = ModeSelector::new(cfg());
        let mut t = 0.0;
        let mut modes = Vec::new();
        for _ in 0..100 {
            let out = m.update(t, Quat::from_ypr_deg(t, 0.0, 0.0), [0.0; 3], quality::ANCHORED);
            modes.push(out.mode);
            t += DT_MS;
        }
        // 第一次因为"没有历史"是 STATIC，之后应全 TRACKING
        assert_eq!(modes[0], TrackMode::Static);
        assert!(modes[1..].iter().all(|&x| x == TrackMode::Tracking), "稳态应全程 TRACKING");
        assert_eq!(m.degrade_count, 0);
    }

    /// **判据 3**：超过 `freshness_timeout_ms` 没来 pose ⇒ `FROZEN`，且**保持最后姿态与时刻**。
    #[test]
    fn stale_freezes_and_holds_last_pose() {
        let mut m = ModeSelector::new(ModeSelectorConfig { freshness_timeout_ms: 50.0, ..cfg() });
        let mut t = 0.0;
        // 先跑 10 帧建立历史
        let mut last_q = Quat::IDENTITY;
        let mut last_t = 0.0;
        for i in 0..10 {
            last_q = Quat::from_ypr_deg(t * 0.1, 0.0, 0.0);
            let out = m.update(t, last_q, [0.0; 3], quality::ANCHORED);
            // 首帧按设计是 STATIC（还没有"最后可信 pose"），第 2 帧起才是 TRACKING
            assert_eq!(out.mode, if i == 0 { TrackMode::Static } else { TrackMode::Tracking });
            last_t = t;
            t += DT_MS;
        }
        // 停顿 100 ms 再来（> 50 ms）
        t += 100.0;
        let out = m.update(t, Quat::from_ypr_deg(999.0, 0.0, 0.0), [0.0; 3], quality::ANCHORED);
        assert_eq!(out.mode, TrackMode::Frozen, "超时后应冻结");
        assert_eq!(out.reason, Some(DegradeReason::Stale));
        assert!((out.q.w - last_q.w).abs() < 1e-12, "冻结必须保持最后可信姿态");
        assert!((out.t_ms - last_t).abs() < 1e-9, "冻结时时间戳应是最后可信时刻（不是当前）");
        assert_eq!(out.degrade_count, 1);
    }

    /// **判据 4**：冻结后 pose 恢复新鲜 ⇒ 自动回到 `TRACKING`。
    #[test]
    fn recovers_after_fresh_pose() {
        let mut m = ModeSelector::new(ModeSelectorConfig { freshness_timeout_ms: 50.0, ..cfg() });
        let mut t = 0.0;
        for _ in 0..5 {
            m.update(t, Quat::from_ypr_deg(1.0, 0.0, 0.0), [0.0; 3], quality::ANCHORED);
            t += DT_MS;
        }
        assert_eq!(m.mode(), TrackMode::Tracking);
        t += 100.0; // 超时
        assert_eq!(m.update(t, Quat::IDENTITY, [0.0; 3], quality::ANCHORED).mode, TrackMode::Frozen);
        t += DT_MS; // 再一帧，间隔小了
        let out = m.update(t, Quat::from_ypr_deg(5.0, 0.0, 0.0), [0.0; 3], quality::ANCHORED);
        assert_eq!(out.mode, TrackMode::Tracking, "新鲜 pose 应恢复跟踪");
        assert_eq!(m.recover_count, 1);
    }

    /// **判据 5**：默认情况下 `YAW_DEGRADED` **不冻结姿态**，只冻结平移（契约要求）。
    #[test]
    fn yaw_degraded_keeps_tracking_but_freezes_translation() {
        let mut m = ModeSelector::new(cfg());
        let mut t = 0.0;
        for _ in 0..5 {
            m.update(t, Quat::from_ypr_deg(1.0, 0.0, 0.0), [0.0; 3], quality::ANCHORED);
            t += DT_MS;
        }
        let moving = [0.1, 0.0, 0.0];
        let out = m.update(t, Quat::from_ypr_deg(5.0, 0.0, 0.0), moving, quality::YAW_DEGRADED);
        assert_eq!(out.mode, TrackMode::Tracking, "默认姿态应继续跟踪（契约只冻结平移）");
        assert_eq!(out.p, [0.0, 0.0, 0.0], "平移必须冻结在最后有效值");
        assert!((out.q.to_ypr_deg().0 - 5.0).abs() < 1e-6, "姿态应跟上新的 5°");
    }

    /// **判据 5b**：显式把 `freeze_pose_on_yaw_degraded` 打开才冻结姿态。
    #[test]
    fn yaw_degraded_can_freeze_pose_if_asked() {
        let mut m = ModeSelector::new(ModeSelectorConfig {
            freeze_pose_on_yaw_degraded: true,
            ..cfg()
        });
        let mut t = 0.0;
        for _ in 0..5 {
            m.update(t, Quat::from_ypr_deg(1.0, 0.0, 0.0), [0.0; 3], quality::ANCHORED);
            t += DT_MS;
        }
        let out = m.update(t, Quat::from_ypr_deg(5.0, 0.0, 0.0), [0.0; 3], quality::YAW_DEGRADED);
        assert_eq!(out.mode, TrackMode::Frozen);
        assert_eq!(out.reason, Some(DegradeReason::FusionDegraded));
    }

    /// **判据 6**：连平移都不冻结时（诊断/离线分析用）完全按原样输出。
    #[test]
    fn translation_freeze_can_be_disabled() {
        let mut m = ModeSelector::new(ModeSelectorConfig {
            freeze_translation_on_degraded: false,
            ..cfg()
        });
        let mut t = 0.0;
        for _ in 0..10 {
            let out = m.update(t, Quat::from_ypr_deg(1.0, 0.0, 0.0), [0.3, 0.0, 0.0], quality::YAW_DEGRADED);
            if t > 0.0 {
                assert_eq!(out.mode, TrackMode::Tracking);
                assert_eq!(out.p, [0.3, 0.0, 0.0], "关闭平移冻结时应原样输出");
            }
            t += DT_MS;
        }
    }

    /// **判据 7**：显式冻结 ⇒ 一直 `FROZEN`（对应产品层"不要跟踪/头锁定"）。
    #[test]
    fn explicit_freeze_holds() {
        let mut m = ModeSelector::new(cfg());
        let mut t = 0.0;
        for _ in 0..5 {
            m.update(t, Quat::from_ypr_deg(1.0, 0.0, 0.0), [0.0; 3], quality::ANCHORED);
            t += DT_MS;
        }
        m.set_explicit_freeze(true);
        for _ in 0..20 {
            let out = m.update(t, Quat::from_ypr_deg(999.0, 0.0, 0.0), [0.0; 3], quality::ANCHORED);
            assert_eq!(out.mode, TrackMode::Frozen);
            assert_eq!(out.reason, Some(DegradeReason::ExplicitFreeze));
            t += DT_MS;
        }
        // 解冻后应恢复
        m.set_explicit_freeze(false);
        let out = m.update(t, Quat::from_ypr_deg(2.0, 0.0, 0.0), [0.0; 3], quality::ANCHORED);
        assert_eq!(out.mode, TrackMode::Tracking);
    }

    /// **判据 8**：`min_frozen_ms` 防止"抖一下 → 冻结 → 立刻恢复"。
    #[test]
    fn min_frozen_holds_before_recovering() {
        let mut m = ModeSelector::new(ModeSelectorConfig {
            freshness_timeout_ms: 50.0,
            min_frozen_ms: 200.0,
            ..cfg()
        });
        let mut t = 0.0;
        for _ in 0..5 {
            m.update(t, Quat::from_ypr_deg(1.0, 0.0, 0.0), [0.0; 3], quality::ANCHORED);
            t += DT_MS;
        }
        t += 100.0;
        let o = m.update(t, Quat::IDENTITY, [0.0; 3], quality::ANCHORED);
        assert_eq!(o.mode, TrackMode::Frozen);
        let t_frozen = t;
        // 之后 100 ms 内的新鲜 pose 仍应冻结
        for _ in 0..100 {
            t += DT_MS;
            let out = m.update(t, Quat::from_ypr_deg(3.0, 0.0, 0.0), [0.0; 3], quality::ANCHORED);
            if t - t_frozen < 200.0 {
                assert_eq!(out.mode, TrackMode::Frozen, "min_frozen_ms 内不许恢复");
            }
        }
        // 超过 200 ms 后应恢复
        while t - t_frozen < 210.0 {
            // ⚠️ 必须**持续喂帧**，否则 `freshness_timeout_ms = 50` 会判超时，
        //    一直冻结——那不是 `min_frozen_ms` 的错，是测试漏了维持流。
            m.update(t, Quat::from_ypr_deg(3.0, 0.0, 0.0), [0.0; 3], quality::ANCHORED);
            t += DT_MS;
        }
        let out = m.update(t, Quat::from_ypr_deg(3.0, 0.0, 0.0), [0.0; 3], quality::ANCHORED);
        assert_eq!(out.mode, TrackMode::Tracking, "min_frozen 过了且流连续，应恢复");
    }

    /// **判据 9**：`reset()` 后回到 `STATIC`（重连场景）。
    #[test]
    fn reset_returns_to_static() {
        let mut m = ModeSelector::new(cfg());
        let mut t = 0.0;
        for _ in 0..10 {
            m.update(t, Quat::from_ypr_deg(1.0, 0.0, 0.0), [0.0; 3], quality::ANCHORED);
            t += DT_MS;
        }
        assert_eq!(m.mode(), TrackMode::Tracking);
        m.reset();
        assert_eq!(m.mode(), TrackMode::Static);
        let out = m.update(t, Quat::IDENTITY, [0.0; 3], quality::ANCHORED);
        assert_eq!(out.mode, TrackMode::Static);
    }

    /// **判据 10**：`idle_ms` 反映"距上次看到 pose"，与是否冻结无关。
    #[test]
    fn idle_reports_gap() {
        let mut m = ModeSelector::new(cfg());
        assert!(m.idle_ms(0.0).is_none());
        m.update(100.0, Quat::IDENTITY, [0.0; 3], quality::ANCHORED);
        assert!((m.idle_ms(150.0).unwrap() - 50.0).abs() < 1e-9);
    }

    /// **判据 11**：`FROZEN` 与 `STATIC` 的语义**必须不同**。
    ///
    /// 这条是防止实现退化成"反正都输出旧值"：STATIC 给恒等（声场回正前方），
    /// FROZEN 给最后姿态（声场保持不动）。
    #[test]
    fn frozen_differs_from_static() {
        let mut m = ModeSelector::new(ModeSelectorConfig { freshness_timeout_ms: 10.0, ..cfg() });
        let mut t = 0.0;
        let q = Quat::from_ypr_deg(40.0, 0.0, 0.0);
        for _ in 0..5 {
            m.update(t, q, [0.0; 3], quality::ANCHORED);
            t += DT_MS;
        }
        t += 100.0;
        let frozen = m.update(t, q, [0.0; 3], quality::ANCHORED);
        assert_eq!(frozen.mode, TrackMode::Frozen);
        // 冻结保持 40°，而 STATIC 会给 0°
        assert!((frozen.q.to_ypr_deg().0 - 40.0).abs() < 1e-6);
        let mut fresh = ModeSelector::new(cfg());
        let stat = fresh.update(0.0, q, [0.0; 3], quality::ANCHORED);
        assert_eq!(stat.mode, TrackMode::Static);
        assert!(stat.q.to_ypr_deg().0.abs() < 1e-9);
    }
}
