//! **yaw 重锚 v2**：AOSP 的几何静止判据 + VQF 的双保险 + SlimeVR 的漂移回归。
//!
//! 调研出处：`studio/doc/EVAL20_头追算法调研_yaw自动回中_20261215.md`。
//! 三个来源各自解决一件事，**不混着用**：
//!
//! | 来源 | 拿走什么 | 为什么 |
//! |---|---|---|
//! | **AOSP `libheadtracking`**（Apache-2.0）| ①**几何式静止判据**（窗口内姿态相似）②**bias 瞬时归零** + ③**输出端限速** | 几何判据**不依赖零偏估计** ⇒ 不会"零偏大就永远判不了静止"（那是我们 v1 的坑） |
//! | **VQF**（`vqf-c`，MIT）| 静止判据的**双保险**：`‖ω−ω_ref‖ < th` **且** `|ω_i| < biasClip` | 单看偏差会放过"大但恒定的角速度"（匀速转台）；补绝对上限才挡得住 |
//! | **SlimeVR**（MIT）| **历次重锚的漂移量做回归**，用于预判漂移速率 | 我们的 v1 只跟"当前零偏"（一阶瞬时），捕不到**缓慢变化**的零偏（温漂）|
//!
//! # 与 v1 的行为差异（都是有意为之）
//!
//! | 项 | v1 | v2 |
//! |---|---|---|
//! | 静止判据 | `\|ω\|<3 dps && \|\|a\|−1\|<0.15 g` **瞬时**，且**先减零偏** | 窗口 `6 s` 内所有姿态都在当前姿态 `10.5°`/`0.1 m` 内；**完全不看零偏** |
//! | 重锚 | 零偏按 `0.5 dps/s` **慢慢减**（归 10.5° 要 ~6 s）| 零偏**瞬时归零**，平滑交给输出端 `45.8 °/s` 限速（10.5° → 0.23 s）|
//! | 用户复位 | 固定 `180 dps` slew | 同一条输出限速（可调），默认沿用 AOSP 的 45.8 °/s |
//!
//! # 一个必须写清的边界
//!
//! 「静止」在本方案里是**唯一**的 yaw 参考。有线耳机 + 室内静止场景下这够用（用户拍板），
//! 但它无法处理"边走边听"——那需要第二路 IMU（Apple 的 `mutual quiescence`，我们做不到）。

use crate::pose::math::{norm, Quat, Vec3};

/// 重锚参数。**每一个都暴露出来**：默认值来自 AOSP / VQF 的实测成熟值，
/// 但产品需要调的时候不该改代码。
#[derive(Debug, Clone, Copy)]
pub struct AnchorConfig {
    // ── ① 静止判据（AOSP 几何式）────────────────────────────
    /// 判静止的时间窗口（秒）。AOSP：`kAutoRecenterWindowDuration = 6 s`。
    ///
    /// 窗口越长越"迟钝"但越稳；太短会把"缓慢转头"误当静止。
    pub still_window_s: f64,
    /// 窗口内允许的最大旋转（度）。AOSP：`10.5°`。
    pub still_rot_deg: f64,
    /// 窗口内允许的最大位移（米）。AOSP：`0.1 m`。
    ///
    /// 我们没有平移输入时可传 `f64::INFINITY` 关掉这一维。
    pub still_trans_m: f64,
    /// 姿态比较的降采样间隔（秒）。逐帧比太贵（1600 Hz × 6 s = 9600 个）。
    /// 默认 0.05 s ⇒ 6 s 窗口里约 120 个点，每次只算一个点。
    pub still_eval_dt_s: f64,

    // ── ② VQF 双保险 ────────────────────────────────────
    /// 角速度**每个分量**的绝对上限（dps）。VQF `biasClip = 2.0 °/s` 的用途之一：
    /// "不把大但恒定的角速度当静止"。
    pub still_abs_gyro_dps: f64,
    /// 角速度相对**低通参考**的偏差上限（dps）。VQF `restThGyr = 2.0 °/s`。
    pub still_dev_gyro_dps: f64,
    /// 加速度相对低通参考的偏差上限（m/s²）。VQF `restThAcc = 0.5 m/s²`。
    ///
    /// 注意我们的 `accel` 以 g 为单位 ⇒ 内部会乘 9.80665 换算后再比。
    pub still_dev_accel_mps2: f64,
    /// 静止检测所用参考低通的时间常数（秒）。VQF `restFilterTau = 0.5 s`。
    pub still_ref_tau_s: f64,

    // ── ③ 回中（AOSP：瞬时归零 + 输出限速）──────────────────
    /// 重锚时零偏是否**瞬时归零**（true = AOSP 做法）。
    ///
    /// ⚠️ **不能只靠归零**：AOSP 能用"瞬时归零"是因为它的姿态是 HAL 给的**绝对参考**；
    /// 我们只有单 IMU，零偏归零后会**重新按真零偏累积**，直到下次重锚。
    /// 所以归零必须与下面的**静止期持续估计**配合使用（`[实测]` 见 `verify.rs` 的端到端判据）。
    ///
    /// false 时退化为纯 v1 行为，仅用于 A/B 对照。
    pub bias_snap_on_anchor: bool,
    /// 静止期零偏**持续估计**的时间常数（秒）。0 = 关闭（只做归零）。
    ///
    /// 这与 VQF 的"静止时把低通陀螺读数当零偏"等价（一阶版本）。
    /// 典型 1–3 s：太快会把残余晃动当零偏，太慢跟不上温漂。
    pub bias_tau_s: f64,
    /// 零偏估计的最大变化率（dps/s）。防止一次误判把零偏带飞。
    pub bias_max_rate_dps_per_s: f64,
    /// **输出**端 yaw 的最大变化率（dps）。AOSP：`0.8 rad/s = 45.8 °/s`。
    ///
    /// ⚠️ 这是"回中跳变"能多快被消化掉——**听感由此决定**，不是零偏限速决定的。
    pub output_rate_dps: f64,
    /// 回中的**死区**（度）：累计误差小于它就不回中。
    ///
    /// 避免"每 6 s 归零一次、每次都动 0.1°"造成的持续微抖。
    /// 默认 0.5°（低于 `PLAN19 R1` 的精度预算，用户察觉不到）。
    pub recentre_deadband_deg: f64,

    // ── ④ SlimeVR 漂移回归 ──────────────────────────────
    /// 保留多少次重锚的漂移样本。SlimeVR 的 `maxResets` 同义。
    pub drift_history: usize,
    /// 回归外推的前瞻时长（秒）。0 = 不外推，只用历史平均。
    ///
    /// SlimeVR 的 `driftPrediction`；我们默认 0（**先观察到温漂再说**，不凭空调大）。
    pub drift_predict_s: f64,
    /// **两次重锚之间的最小间隔**（秒）。SlimeVR 的 `DRIFT_COOLDOWN_MS = 50 s`。
    ///
    /// ⚠️ 这个参数有两个作用，必须分开理解（踩过）：
    /// ① **门控重锚本身**：太频繁的回中会让声场反复跳；
    /// ② 采样漂移历史（SlimeVR 的 `driftQuats`）。
    ///
    /// 默认 50 s 是 SlimeVR 的全身动捕值；**头追场景 50 s 太长**（一次会话可能要回中几十次）。
    /// 改成 **10 s**：足够避开"每 6 s 抖一下"，又能在 1 min 内积累 ~6 个历史样本。
    pub drift_cooldown_s: f64,

    // ── ⑤ 用户复位 ──────────────────────────────────────
    /// 用户手动复位的 slew 速率（dps）。走同一条输出限速时为 `None`（用 `output_rate_dps`）。
    pub manual_rate_dps: Option<f64>,
}

impl Default for AnchorConfig {
    fn default() -> Self {
        Self {
            // AOSP SpatializerPoseController.cpp
            still_window_s: 6.0,
            still_rot_deg: 10.5,
            still_trans_m: 0.1,
            still_eval_dt_s: 0.05,
            // VQF vqf-c/src/vqf.c
            still_abs_gyro_dps: 2.0,
            still_dev_gyro_dps: 2.0,
            still_dev_accel_mps2: 0.5,
            still_ref_tau_s: 0.5,
            // AOSP：瞬时归零 + 45.8 °/s 输出限速
            bias_snap_on_anchor: true,
            bias_tau_s: 2.0,
            bias_max_rate_dps_per_s: 0.5,
            output_rate_dps: 45.8,
            recentre_deadband_deg: 0.5,
            // SlimeVR
            drift_history: 8,
            drift_predict_s: 0.0,
            drift_cooldown_s: 10.0,
            manual_rate_dps: None,
        }
    }
}

/// `quality` 位（`PLAN19 §7` 接口契约）。
pub mod quality {
    /// 已完成至少一次重锚
    pub const ANCHORED: u8 = 1 << 0;
    /// 当前判为静止
    pub const STILL: u8 = 1 << 1;
    /// 正在把 yaw 偏移 slewing 到目标
    pub const RECENTRING: u8 = 1 << 2;
    /// 融合降级（从未锚定，或长时间未锚定）
    pub const YAW_DEGRADED: u8 = 1 << 3;
    /// 冻结（命令层面禁用了自动回中；消费者应"保持最后有效 yaw"）
    pub const FROZEN: u8 = 1 << 4;
}

/// 一次重锚的记录（SlimeVR 的 `driftQuats`/`driftTimes` 的对应物）。
#[derive(Debug, Clone, Copy)]
pub struct AnchorEvent {
    /// 距开始的秒数
    pub t_s: f64,
    /// 本次归零掉的 yaw 偏移（度）。正 = 之前朝向"偏了这么多"
    pub drift_deg: f64,
    /// 当时的温度（°C），若调用方提供。SlimeVR 没用温度，这是我们加的（`PLAN19 R9`）。
    pub temp_c: Option<f64>,
}

/// 一步的输出。
#[derive(Debug, Clone, Copy)]
pub struct AnchorOut {
    /// 要从陀螺 z 里减掉的零偏估计（dps）
    pub yaw_bias_dps: f64,
    /// 要加到姿态上的 yaw 偏移（度）——已含输出限速的进度
    pub yaw_offset_deg: f64,
    /// 静止累计时长（秒，仅窗口填满后才非零）
    pub still_s: f64,
    pub quality: u8,
    /// 本步是否发生了重锚（零偏归零 + 偏移补偿）
    pub anchored: bool,
    /// 本步偏移实际移动了多少（度），给上层做"声场转动速度"审计
    pub offset_step_deg: f64,
    /// ⭐ **本步需要锁定的 pose yaw 参考值**（度）。`Some` = 上层应当调用
    /// `fusion.set_yaw_to(v)` 把当前朝向钉到 `v`。
    ///
    /// ⚠️ 这一项存在的原因（踩过的语义错配）：
    /// `anchor.yaw_offset_deg` 是**相对 anchor 自己零点**的偏移，而
    /// `Fusion::yaw_offset_deg` 是**绝对**偏移（`pose = q.yaw_offset(A)`）。
    /// 直接 `A := anchor.yaw_offset_deg` 会把"历史漂移"和"校正量"一起抹掉。
    ///
    /// 正确关系：要让重锚后 `pose_yaw` 等于**上一稳态的参考** `R`，
    /// 就需要 `A := R − q_yaw`，而 `q_yaw` 只有上层知道。
    /// 所以 anchor 只负责"什么时候该锁、锁到哪个值"，换算交给上层。
    pub lock_yaw_ref_deg: Option<f64>,
}

/// 将任意角度（度）包裹到最短弧 `(-180°, +180°]`，防止跨 `±180°` 回中时兜 358° 大圈。
#[inline]
pub fn wrap180(deg: f64) -> f64 {
    let mut d = (deg + 180.0).rem_euclid(360.0) - 180.0;
    if d == -180.0 && deg > 0.0 {
        d = 180.0;
    }
    d
}

/// 环形缓冲（定长，无分配；`drift_history` 可调到很大也只要一次分配）。
#[derive(Debug, Clone)]
struct Ring<T: Copy, const N: usize> {
    buf: [Option<T>; N],
    len: usize,
    pos: usize,
}

impl<T: Copy, const N: usize> Ring<T, N> {
    const fn new() -> Self {
        Self { buf: [None; N], len: 0, pos: 0 }
    }
    fn push(&mut self, v: T) {
        if N == 0 {
            return;
        }
        self.buf[self.pos] = Some(v);
        self.pos = (self.pos + 1) % N;
        if self.len < N {
            self.len += 1;
        }
    }
    /// 按时间先后顺序（最旧 → 最新）遍历，避免满容回绕后物理下标导致 `dt < 0`（REV-P0-3）。
    fn iter(&self) -> impl Iterator<Item = &T> {
        let start = if self.len < N { 0 } else { self.pos };
        (0..self.len).filter_map(move |k| self.buf[(start + k) % N].as_ref())
    }
    fn clear(&mut self) {
        self.buf = [None; N];
        self.len = 0;
        self.pos = 0;
    }
    fn latest(&self) -> Option<&T> {
        if self.len == 0 {
            return None;
        }
        let i = (self.pos + N - 1) % N;
        self.buf[i].as_ref()
    }
}

/// 姿态窗口里的一项（静止判据用）。
#[derive(Debug, Clone, Copy)]
struct WindowEntry {
    t_s: f64,
    q: Quat,
    p: [f64; 3],
}

/// 静止检测器：AOSP 几何判据 + VQF 双保险。
#[derive(Debug, Clone)]
pub struct StillnessDetector {
    cfg: AnchorConfig,
    /// 最近若干帧姿态（时间升序；用定长环避免分配）
    win: Ring<WindowEntry, 512>,
    /// 低通参考：角速度与加速度（VQF `restFilterTau`）
    gyro_ref: [f64; 3],
    accel_ref: [f64; 3],
    have_ref: bool,
    last_eval_t: f64,
    /// 上一次评估得到的静止结论
    pub still: bool,
    /// 上一次评估里"超出容差的最大旋转"（度），诊断用
    pub worst_rot_deg: f64,
    /// 上一次评估里"超出容差的最大位移"（米），诊断用
    pub worst_trans_m: f64,
    /// 因 VQF 绝对上限被拒的次数
    pub vqf_rejects: u64,
}

impl StillnessDetector {
    pub fn new(cfg: AnchorConfig) -> Self {
        Self {
            cfg,
            win: Ring::new(),
            gyro_ref: [0.0; 3],
            accel_ref: [0.0; 3],
            have_ref: false,
            last_eval_t: f64::NEG_INFINITY,
            still: false,
            worst_rot_deg: 0.0,
            worst_trans_m: 0.0,
            vqf_rejects: 0,
        }
    }

    pub fn reset(&mut self) {
        self.win.clear();
        self.have_ref = false;
        self.gyro_ref = [0.0; 3];
        self.accel_ref = [0.0; 3];
        self.last_eval_t = f64::NEG_INFINITY;
        self.still = false;
    }

    /// 喂入一帧。`q` = 当前姿态（世界←体），`p` = 平移（米，可全 0），
    /// `t_s` = 采样时刻（秒，单调）。
    pub fn update(
        &mut self,
        t_s: f64,
        q: Quat,
        p: [f64; 3],
        gyro_dps: Vec3,
        accel_g: Vec3,
        dt_s: f64,
    ) -> bool {
        let dt = dt_s.max(1e-6);

        // ── VQF 式低通参考（一阶，τ = restFilterTau）──
        let k = (dt / self.cfg.still_ref_tau_s).min(1.0);
        if !self.have_ref {
            self.gyro_ref = [gyro_dps[0], gyro_dps[1], gyro_dps[2]];
            self.accel_ref = [accel_g[0], accel_g[1], accel_g[2]];
            self.have_ref = true;
        } else {
            for i in 0..3 {
                self.gyro_ref[i] += (gyro_dps[i] - self.gyro_ref[i]) * k;
                self.accel_ref[i] += (accel_g[i] - self.accel_ref[i]) * k;
            }
        }

        // ── 记录姿态（按 still_eval_dt_s 降采样）──
        let should_record = !self.win.iter().any(|e| e.t_s >= t_s - self.cfg.still_eval_dt_s);
        if should_record {
            self.win.push(WindowEntry { t_s, q, p });
        }

        // ── 评估（同样按 still_eval_dt_s 限频）──
        if t_s - self.last_eval_t < self.cfg.still_eval_dt_s {
            return self.still;
        }
        self.last_eval_t = t_s;

        // ── ① AOSP 几何判据：窗口内所有姿态都要"接近当前" ──
        let Some(cur) = self.win.latest().copied() else {
            self.still = false;
            return false;
        };
        let horizon = t_s - self.cfg.still_window_s;
        let mut geometric_still = true;
        let mut worst_rot = 0.0f64;
        let mut worst_trans = 0.0f64;
        for e in self.win.iter() {
            if e.t_s < horizon {
                continue;
            }
            let rot = quat_angle_deg(e.q, cur.q);
            let trans = {
                let d = [e.p[0] - cur.p[0], e.p[1] - cur.p[1], e.p[2] - cur.p[2]];
                // AOSP 用 L1 范数（省算力，且 L1 ≥ L2 ⇒ 偏保守）
                d[0].abs() + d[1].abs() + d[2].abs()
            };
            worst_rot = worst_rot.max(rot);
            worst_trans = worst_trans.max(trans);
            if rot > self.cfg.still_rot_deg || trans > self.cfg.still_trans_m {
                geometric_still = false;
                // AOSP 的做法：一旦发现越界就记 suppression 到"该样本 + 窗口"，
                // 这里等价于"窗口没填满/有越界 ⇒ 不静止"，语义一致。
                break;
            }
        }
        self.worst_rot_deg = worst_rot;
        self.worst_trans_m = worst_trans;

        // 窗口必须**基本填满**才算静止（否则上电瞬间就"静止"了）
        let span = cur.t_s - self.win.iter().map(|e| e.t_s).fold(f64::INFINITY, f64::min);
        let window_full = span >= self.cfg.still_window_s * 0.9;

        // ── ② VQF 双保险：绝对上限 + 相对偏差 ──
        let abs_ok = (0..3).all(|i| gyro_dps[i].abs() < self.cfg.still_abs_gyro_dps);
        let dev_g: Vec3 = [gyro_dps[0] - self.gyro_ref[0], gyro_dps[1] - self.gyro_ref[1],
                           gyro_dps[2] - self.gyro_ref[2]];
        let dev_ok = norm(dev_g) < self.cfg.still_dev_gyro_dps;
        const G: f64 = 9.806_65;
        let dev_a: Vec3 = [(accel_g[0] - self.accel_ref[0]) * G,
                           (accel_g[1] - self.accel_ref[1]) * G,
                           (accel_g[2] - self.accel_ref[2]) * G];
        let dev_a_ok = norm(dev_a) < self.cfg.still_dev_accel_mps2;
        // ⚠️ 补一条**绝对**判据（VQF 只写了相对偏差，那是假设参考不动）：
        // 若扰动本身是低频的（例如有人缓慢推桌子、0.5 Hz 晃动），`accel_ref` 会**跟着它走**，
        // 于是 `‖a − a_ref‖` 一直很小，静态判据被绕过。实测：±0.3 g @1.3 Hz 就能骗过纯相对判据。
        // 静止时比力模长必须 ≈1 g，这条与参考无关，挡得住低频扰动。
        let a_norm_g = norm(accel_g);
        let abs_a_ok = (a_norm_g - 1.0).abs() < 0.15; // ±0.15 g ≈ PLAN20 的静止阈值
        let vqf_ok = abs_ok && dev_ok && dev_a_ok && abs_a_ok;
        if !vqf_ok {
            self.vqf_rejects += 1;
        }

        self.still = geometric_still && window_full && vqf_ok;
        self.still
    }
}

/// 两个四元数之间的夹角（度，恒 ≥0）。
fn quat_angle_deg(a: Quat, b: Quat) -> f64 {
    // |dot| 避免 q / −q 表示同一姿态的问题
    let d = (a.w * b.w + a.x * b.x + a.y * b.y + a.z * b.z).abs().min(1.0);
    2.0 * d.acos().to_degrees()
}

/// yaw 重锚器 v2。
#[derive(Debug, Clone)]
pub struct YawAnchor {
    pub cfg: AnchorConfig,
    /// 陀螺 z 的零偏估计（dps）
    pub yaw_bias_dps: f64,
    /// 要加到姿态上的 yaw 偏移（度）
    pub yaw_offset_deg: f64,
    /// 正在 slewing 的目标偏移
    target_offset_deg: f64,
    /// 本次手动回中尚未消耗完的相对偏航步进（度，经 `wrap180` 包裹，走单通道平滑限速，
    /// 完成后归零且绝不被 10 s 后的自动静止分支撤销，REV-P0-3）。
    manual_slew_remaining_deg: f64,
    /// 重锚历史（SlimeVR 的 driftQuats）
    events: Ring<AnchorEvent, 16>,
    /// 历次重锚时刻（用于 cooldown；与 events 同步）
    last_anchor_t: Option<f64>,
    /// 自动回中是否被命令禁用
    pub auto_enabled: bool,
    /// 是否已完成至少一次重锚
    anchored_once: bool,
    /// 时间基准
    t0_s: Option<f64>,
    /// 上一次重锚时锁定的 pose yaw 参考（度）。`None` = 还没锁过。
    locked_yaw_ref_deg: Option<f64>,
    pub det: StillnessDetector,
    pub anchor_events: u64,
    pub offsets_applied: u64,
    /// 静止期零偏更新的步数（诊断）
    pub bias_updates: u64,
}

impl YawAnchor {
    pub fn new(cfg: AnchorConfig) -> Self {
        Self {
            cfg,
            yaw_bias_dps: 0.0,
            yaw_offset_deg: 0.0,
            target_offset_deg: 0.0,
            manual_slew_remaining_deg: 0.0,
            events: Ring::new(),
            last_anchor_t: None,
            auto_enabled: true,
            anchored_once: false,
            t0_s: None,
            locked_yaw_ref_deg: None,
            det: StillnessDetector::new(cfg),
            anchor_events: 0,
            offsets_applied: 0,
            bias_updates: 0,
        }
    }

    /// 显式重锚（用户按键 / 主机命令）。**立即**记一次事件，偏移由输出限速跟上。
    pub fn request_anchor(&mut self, t_s: f64, temp_c: Option<f64>) {
        let drift = -self.yaw_offset_deg; // 把当前偏移归零
        self.record_event(t_s, drift, temp_c);
        self.target_offset_deg = 0.0;
        self.yaw_bias_dps = 0.0;
        self.anchored_once = true;
        self.anchor_events += 1;
    }

    /// 用户复位：把**当前**朝向平滑旋转至 `target_deg`（经 `wrap180` 走最短弧 + 限速，
    /// 同步更新 `locked_yaw_ref_deg` 且保留已收敛零偏，绝不在 10 s 后被静止分支撤销，REV-P0-3）。
    pub fn request_recentre(&mut self, current_yaw_deg: f64, target_deg: f64, t_s: f64,
                            temp_c: Option<f64>) {
        let delta = wrap180(target_deg - current_yaw_deg);
        self.manual_slew_remaining_deg = wrap180(self.manual_slew_remaining_deg + delta);
        self.locked_yaw_ref_deg = Some(target_deg);
        self.anchored_once = true;
        self.record_event(t_s, delta, temp_c);
    }

    pub fn recentring(&self) -> bool {
        self.manual_slew_remaining_deg.abs() > 1e-9
            || (self.target_offset_deg - self.yaw_offset_deg).abs() > 1e-9
    }

    fn record_event(&mut self, t_s: f64, drift_deg: f64, temp_c: Option<f64>) {
        // ⚠️ 用 `Option` 而不是 `f64::NEG_INFINITY` 做哨兵：后者在 `t_s - NEG_INF = +INF`
        // 时看起来正常，但在"测试从 t=0 开始"时容易和 `cooldown=0` 一起产生歧义。
        if let Some(prev) = self.last_anchor_t {
            if t_s - prev < self.cfg.drift_cooldown_s {
                return; // cooldown 内不采样本（SlimeVR DRIFT_COOLDOWN_MS）
            }
        }
        self.last_anchor_t = Some(t_s);
        self.events.push(AnchorEvent { t_s, drift_deg, temp_c });
    }

    /// 历史上**平均每单位时间**漂移多少（度/秒，带符号）。
    ///
    /// 用相邻事件的 `Δdrift/Δt` 的加权平均（越近越重），这是 SlimeVR `driftPrediction`
    /// 的简化版：它用线性回归，我们用加权平均 + 可选外推。
    pub fn drift_rate_dps(&self) -> f64 {
        let ev: Vec<_> = self.events.iter().copied().collect();
        debug_assert!(!ev.is_empty() || self.anchor_events == 0, "历史为空但有过重锚");
        if ev.len() < 2 {
            return 0.0;
        }
        let mut num = 0.0;
        let mut den = 0.0;
        for w in ev.windows(2) {
            let (a, b) = (w[0], w[1]);
            let dt = b.t_s - a.t_s;
            if dt <= 0.0 {
                continue;
            }
            let rate = (b.drift_deg - a.drift_deg) / dt;
            let weight = 1.0 + (b.t_s - ev[0].t_s); // 越晚权重越大
            num += rate * weight;
            den += weight;
        }
        if den <= 0.0 { 0.0 } else { num / den }
    }

    /// 一步。`t_s` 为采样时刻（秒，单调递增）；`dt_s` 步长。
    /// 一步。
    ///
    /// `pose_yaw_deg` = **当前对外输出的 yaw**（已含偏移）。它有两个用途：
    /// ① 重锚时记下"上一稳态的参考值"；② 计算需要锁定的新参考。
    #[allow(clippy::too_many_arguments)]
    pub fn update(
        &mut self,
        t_s: f64,
        gyro_dps: Vec3,
        accel_g: Vec3,
        q: Quat,
        p: [f64; 3],
        dt_s: f64,
        temp_c: Option<f64>,
        pose_yaw_deg: f64,
    ) -> AnchorOut {
        let dt = dt_s.max(1e-6);
        let t = if self.t0_s.is_none() { self.t0_s = Some(t_s); 0.0 } else { t_s - self.t0_s.unwrap() };

        // ── ① 静止判据（几何 + VQF 双保险）──
        let still = self.det.update(t, q, p, gyro_dps, accel_g, dt);

        // ── ② 自动重锚（AOSP：静止 ⇒ bias 瞬时归零 + 偏移回中）──
        let mut anchored = false;
        let want_anchor = self.auto_enabled && still;
        let mut lock_yaw_ref_deg: Option<f64> = None;
        let cooldown_ok = match self.last_anchor_t {
            None => true,
            Some(prev) => t - prev >= self.cfg.drift_cooldown_s,
        };
        if want_anchor && cooldown_ok {
            // 死区：已经基本归零就不动，避免每 6 s 抖一下
            if self.yaw_offset_deg.abs() > self.cfg.recentre_deadband_deg {
                self.record_event(t, -self.yaw_offset_deg, temp_c);
                // 锁定到"上一次稳态参考"（首次则锁到当前值，即原地不动）
                let refv = self.locked_yaw_ref_deg.unwrap_or(pose_yaw_deg);
                lock_yaw_ref_deg = Some(refv);
                self.locked_yaw_ref_deg = Some(refv);
                self.target_offset_deg = 0.0;
                if self.cfg.bias_snap_on_anchor {
                    self.yaw_bias_dps = 0.0;
                }
                self.anchored_once = true;
                self.anchor_events += 1;
                anchored = true;
            } else if !self.anchored_once {
                // 第一次静止：即使偏差在死区内也要标记"已锚定"，并记下参考
                if self.cfg.bias_snap_on_anchor {
                    self.yaw_bias_dps = 0.0;
                }
                self.locked_yaw_ref_deg = Some(pose_yaw_deg);
                self.anchored_once = true;
                self.anchor_events += 1;
                anchored = true;
            }
        } else if still && self.auto_enabled && !self.anchored_once {
            // 静止但 cooldown 未过：首次也要把零偏归零并记参考，
            // 否则"上电后一直不锚定"会让 quality 永远停在 YAW_DEGRADED。
            // ⚠️ 必须同时检查 `auto_enabled`：FROZEN 模式（HEAD_LOCKED）下
            // **不允许任何自动动作**，包括"首次锚定"。
            if self.cfg.bias_snap_on_anchor {
                self.yaw_bias_dps = 0.0;
            }
            self.locked_yaw_ref_deg = Some(pose_yaw_deg);
            self.anchored_once = true;
            self.anchor_events += 1;
            anchored = true;
        }

        // ── ②b 静止期**持续估计零偏**（VQF 式；与 AOSP 的瞬时归零并存）──
        //
        // 为什么两者都要：
        //  · 只归零：姿态里已积的漂移被清掉，但零偏没被估出来 ⇒ 立刻重新累积。
        //    `[实测]` 在"转 45° 后静止 17 s"的合成轨迹里，只归零会让 p95 从 1.5° 恶化到 5.8°。
        //  · 只估零偏（v1）：归零很慢（0.5 dps/s 要 6 s），且限速持续影响后续输出。
        //  · 两者并存：归零负责"清历史"，估计负责"防未来"。
        if still && self.cfg.bias_tau_s > 0.0 {
            let target = gyro_dps[2];
            let k = (dt / self.cfg.bias_tau_s).min(1.0);
            let mut delta = (target - self.yaw_bias_dps) * k;
            let cap = self.cfg.bias_max_rate_dps_per_s * dt;
            delta = delta.clamp(-cap, cap);
            if delta.abs() > 1e-12 {
                self.yaw_bias_dps += delta;
                self.bias_updates += 1;
            }
        }

        // ── ③ 输出端限速（单通道平滑步进，REV-P0-3）──
        let rate = self.cfg.manual_rate_dps.unwrap_or(self.cfg.output_rate_dps);
        let max_step = rate * dt;
        let mut step = 0.0;
        if self.manual_slew_remaining_deg.abs() > 1e-9 {
            let rem = self.manual_slew_remaining_deg;
            if rem.abs() <= max_step {
                step = rem;
                self.manual_slew_remaining_deg = 0.0;
            } else {
                step = max_step.copysign(rem);
                self.manual_slew_remaining_deg -= step;
            }
        } else {
            let d = self.target_offset_deg - self.yaw_offset_deg;
            if d.abs() <= max_step {
                if d != 0.0 {
                    step = d;
                    self.yaw_offset_deg = self.target_offset_deg;
                }
            } else {
                step = max_step.copysign(d);
                self.yaw_offset_deg += step;
            }
        }
        if step != 0.0 {
            self.offsets_applied += 1;
        }

        // ── ④ quality ──
        let mut qf = 0u8;
        if self.anchored_once { qf |= quality::ANCHORED } else { qf |= quality::YAW_DEGRADED }
        if still { qf |= quality::STILL }
        if self.recentring() { qf |= quality::RECENTRING }
        if !self.auto_enabled { qf |= quality::FROZEN }

        AnchorOut {
            yaw_bias_dps: self.yaw_bias_dps,
            yaw_offset_deg: self.yaw_offset_deg,
            still_s: if still { self.cfg.still_window_s } else { 0.0 },
            quality: qf,
            anchored,
            offset_step_deg: step,
            lock_yaw_ref_deg,
        }
    }

    /// 重锚历史（诊断/温漂回归用）。
    pub fn history(&self) -> Vec<AnchorEvent> {
        self.events.iter().copied().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    const FS: f64 = 1000.0;
    const DT: f64 = 1.0 / FS;

    fn q_yaw(deg: f64) -> Quat {
        Quat::from_axis_angle([0.0, 0.0, 1.0], deg.to_radians())
    }
    /// 水平静止时的比力（g 单位）：重力朝上
    const A_UP: Vec3 = [0.0, 0.0, 1.0];

    /// **判据 1（v2 的核心）**：判静止**完全不读零偏估计** ⇒ 零偏估歪也不死锁。
    ///
    /// ⚠️ 注意这里测什么、不测什么（第一版我写错了预期）：
    /// - **测**：`StillnessDetector` 只看几何（姿态窗口）+ 原始传感器，**不消费 `yaw_bias_dps`**；
    /// - **不测**："零偏 2 dps 时姿态会真的漂"——那是物理事实，几何判据**应当**判"在动"
    ///   （v1 的坑是"因为要先减零偏、而零偏估歪 ⇒ 死锁"，v2 没有这个依赖）。
    ///
    /// 所以这里让姿态保持恒定（等价于"融合已经补偿掉零偏"），原始陀螺仍带 2 dps 零偏：
    /// 只要几何没动、且 VQF 的绝对上限没被突破（2 dps 恰好在边界上，用 1.9 更稳），就该判静止。
    #[test]
    fn stillness_does_not_depend_on_bias_estimate() {
        let mut a = YawAnchor::new(AnchorConfig::default());
        let bias = 1.9; // < biasClip(2.0)，模拟"零偏在合理范围内、融合已补偿"
        // 先把零偏估成一个**完全错误**的值，证明判静止不依赖它
        a.yaw_bias_dps = 50.0;
        let mut t = 0.0;
        let mut still_at = None;
        while t < 20.0 {
            let out = a.update(t, [0.0, 0.0, bias], A_UP, q_yaw(0.0), [0.0; 3], DT, None, 0.0);
            if out.quality & quality::STILL != 0 && still_at.is_none() {
                still_at = Some(t);
            }
            t += DT;
        }
        let at = still_at.expect("零偏估计错成 50 dps 也应能判出静止（几何判据不看它）");
        assert!(at < 8.0, "静止判定应在窗口填满后尽快给出，实测 {at:.2}s");
        println!("零偏估计故意错设 50 dps、真实 {bias} dps ⇒ {at:.2} s 判出静止（不依赖零偏）");
    }

    /// **判据 2**：窗口内有 >10.5° 的转动 ⇒ 不静止（AOSP 的判据）。
    #[test]
    fn window_rotation_blocks_stillness() {
        let mut a = YawAnchor::new(AnchorConfig::default());
        let mut t = 0.0;
        // 缓慢转 20°（超过 10.5° 容差）——瞬时角速度很小，v1 会误判为静止
        let total_deg = 20.0;
        let dur = 10.0;
        let rate = total_deg / dur;
        while t < dur {
            let deg = rate * t;
            let out = a.update(t, [0.0, 0.0, rate], A_UP, q_yaw(deg), [0.0; 3], DT, None, deg);
            assert!(
                out.quality & quality::STILL == 0,
                "缓慢转 {total_deg}° 不该被判静止（t={t:.2}）"
            );
            t += DT;
        }
        println!("缓慢转 {total_deg}°/{dur}s（瞬时 {rate:.1} dps）⇒ 正确判为「在动」");
    }

    /// **判据 3**：`< 10.5°` 的缓慢漂移仍算静止（AOSP 的容差要真的给足）。
    #[test]
    fn small_drift_still_counts_as_still() {
        let mut a = YawAnchor::new(AnchorConfig::default());
        let mut t = 0.0;
        let dur = 20.0;
        let rate = 8.0 / dur; // 共 8°，在 10.5° 容差内
        let mut ever_still = false;
        while t < dur {
            let out = a.update(t, [0.0, 0.0, rate], A_UP, q_yaw(rate * t), [0.0; 3], DT, None, rate*t);
            if out.quality & quality::STILL != 0 {
                ever_still = true;
            }
            t += DT;
        }
        assert!(ever_still, "8° 的缓漂应在 10.5° 容差内被判静止");
    }

    /// **判据 4（VQF 双保险）**：匀速大角速度（转台）不得判静止。
    ///
    /// 这条是 v1 与"只看偏差"都会漏的：偏差判据会放过"恒定的大角速度"。
    #[test]
    fn constant_large_rate_is_not_still() {
        let cfg = AnchorConfig { still_window_s: 2.0, ..Default::default() };
        let mut a = YawAnchor::new(cfg);
        let mut t = 0.0;
        // 3 dps 匀速转（> biasClip 2 dps）——姿态在动，几何判据也会挡住，
        // 但为了单独验 VQF 那条，这里让姿态**几乎不动**（模拟"接口给了一个错的姿态"）
        while t < 10.0 {
            let out = a.update(t, [0.0, 0.0, 3.0], A_UP, q_yaw(0.0), [0.0; 3], DT, None, 0.0);
            assert!(
                out.quality & quality::STILL == 0,
                "3 dps 匀速（> biasClip 2 dps）不得判静止，t={t:.2}"
            );
            t += DT;
        }
        assert!(a.det.vqf_rejects > 0, "应记录到 VQF 上限拒绝");
        println!("3 dps 匀速：VQF 绝对上限拒绝 {} 次", a.det.vqf_rejects);
    }

    /// **判据 5（AOSP 输出限速）**：重锚的阶跃必须被限速，且速度 = `output_rate_dps`。
    #[test]
    fn anchor_step_is_rate_limited_at_output() {
        let mut cfg = AnchorConfig::default();
        cfg.still_window_s = 1.0;
        cfg.drift_cooldown_s = 0.0;
        cfg.recentre_deadband_deg = 0.0;
        let mut a = YawAnchor::new(cfg);
        // 人为把偏移推到 10°，然后触发重锚
        a.yaw_offset_deg = 10.0;
        a.target_offset_deg = 10.0;
        let mut t = 0.0;
        while t < 5.0 && !a.recentring() {
            a.update(t, [0.0; 3], A_UP, q_yaw(0.0), [0.0; 3], DT, None, 0.0);
            t += DT;
        }
        assert!(a.recentring(), "静止 1 s 后应触发回中");
        // 限速：单步不得超过 rate*dt
        let mut max_step: f64 = 0.0;
        let mut steps = 0;
        while a.recentring() && steps < 100_000 {
            let out = a.update(t, [0.0; 3], A_UP, q_yaw(0.0), [0.0; 3], DT, None, 0.0);
            max_step = max_step.max(out.offset_step_deg.abs());
            t += DT;
            steps += 1;
        }
        let want = AnchorConfig::default().output_rate_dps * DT;
        assert!(max_step <= want + 1e-9, "单步 {max_step:.4}° 超过限速 {want:.4}°");
        let dur = steps as f64 * DT;
        // 10° / 45.8 dps ≈ 0.218 s
        assert!((dur - 10.0 / 45.8).abs() < 0.05, "10° 回中应约 {:.3}s，实测 {dur:.3}s", 10.0 / 45.8);
        println!("10° 回中：{dur:.3} s，单步最大 {max_step:.4}°（限速 {want:.4}°）");
    }

    /// **判据 6（死区）**：小于死区的偏移不触发回中（避免每 6 s 微抖）。
    #[test]
    fn deadband_prevents_micro_recentering() {
        let mut cfg = AnchorConfig::default();
        cfg.still_window_s = 1.0;
        cfg.drift_cooldown_s = 0.0;
        let mut a = YawAnchor::new(cfg);
        a.yaw_offset_deg = 0.2; // < 0.5° 死区
        a.target_offset_deg = 0.2;
        a.anchored_once = true;
        let mut t = 0.0;
        let mut steps = 0;
        while t < 8.0 {
            let out = a.update(t, [0.0; 3], A_UP, q_yaw(0.0), [0.0; 3], DT, None, 0.0);
            if out.offset_step_deg != 0.0 {
                steps += 1;
            }
            t += DT;
        }
        assert_eq!(steps, 0, "0.2° < 0.5° 死区，不应产生任何偏移动作");
    }

    /// **判据 7（SlimeVR 漂移回归）**：历史漂移方向一致时应给出同号漂移率。
    #[test]
    fn drift_rate_reflects_history() {
        let mut a = YawAnchor::new(AnchorConfig { drift_cooldown_s: 0.0, ..Default::default() });
        // 每 10 s 采一次样本，每次漂 +1°
        // 每 10 s 漂 +1° ⇒ 速率 0.1 °/s
        for i in 0..6 {
            a.record_event(i as f64 * 10.0, i as f64, Some(25.0));
        }
        let r = a.drift_rate_dps();
        assert!(r > 0.05 && r < 0.15, "漂移率应 ≈0.1 °/s，实得 {r:.4}");
        println!("历史漂移率 = {r:.4} dps（真值 0.1）");
    }

    /// **判据 8**：温漂历史能被读出来（供上层做温度回归）。
    #[test]
    fn history_records_temperature() {
        let mut a = YawAnchor::new(AnchorConfig { drift_cooldown_s: 0.0, ..Default::default() });
        for i in 0..4 {
            a.record_event(i as f64 * 60.0, 0.5, Some(20.0 + i as f64));
        }
        let h = a.history();
        assert_eq!(h.len(), 4);
        assert_eq!(h[0].temp_c, Some(20.0));
        assert_eq!(h[3].temp_c, Some(23.0));
    }

    /// **判据 9**：`auto_enabled = false` 时必须完全不回中（供 `HEAD_LOCKED` 模式用）。
    #[test]
    fn auto_disabled_freezes_offsets() {
        let mut cfg = AnchorConfig::default();
        cfg.still_window_s = 1.0;
        cfg.drift_cooldown_s = 0.0;
        let mut a = YawAnchor::new(cfg);
        a.auto_enabled = false;
        a.yaw_offset_deg = 10.0;
        a.target_offset_deg = 10.0;
        let mut t = 0.0;
        while t < 10.0 {
            let out = a.update(t, [0.0; 3], A_UP, q_yaw(0.0), [0.0; 3], DT, None, 0.0);
            assert!(!out.anchored, "禁用时不许重锚");
            assert!(out.quality & quality::FROZEN != 0);
            t += DT;
        }
        assert!((a.yaw_offset_deg - 10.0).abs() < 1e-9);
    }

    /// **判据 10**：所有默认参数都能被改（接口契约——产品要能调）。
    #[test]
    fn every_param_is_overridable() {
        let cfg = AnchorConfig {
            still_window_s: 2.0,
            still_rot_deg: 5.0,
            still_trans_m: 0.05,
            still_eval_dt_s: 0.1,
            still_abs_gyro_dps: 1.0,
            still_dev_gyro_dps: 1.5,
            still_dev_accel_mps2: 0.3,
            still_ref_tau_s: 0.3,
            bias_snap_on_anchor: false,
            bias_tau_s: 1.5,
            bias_max_rate_dps_per_s: 0.3,
            output_rate_dps: 20.0,
            recentre_deadband_deg: 1.0,
            drift_history: 4,
            drift_predict_s: 5.0,
            drift_cooldown_s: 10.0,
            manual_rate_dps: Some(180.0),
        };
        let a = YawAnchor::new(cfg);
        assert_eq!(a.cfg.still_window_s, 2.0);
        assert_eq!(a.cfg.output_rate_dps, 20.0);
        assert_eq!(a.cfg.bias_tau_s, 1.5);
        assert_eq!(a.cfg.manual_rate_dps, Some(180.0));
        // 用改过的参数跑一步不应崩
        let mut a = a;
        let out = a.update(0.0, [0.0; 3], A_UP, q_yaw(0.0), [0.0; 3], DT, None, 0.0);
        assert!(out.quality & quality::YAW_DEGRADED != 0);
    }

    /// **判据 11**：静止判据不应被"加速度在动"污染（VQF 的 `restThAcc`）。
    #[test]
    fn accel_disturbance_blocks_stillness() {
        let mut cfg = AnchorConfig::default();
        cfg.still_window_s = 1.0;
        let mut a = YawAnchor::new(cfg);
        let mut t = 0.0;
        while t < 10.0 {
            // 姿态不动，但加速度剧烈变化（有人碰桌子）。
            // ⚠️ 注意：只有 x 轴 ±0.3 g 时，|a| = sqrt(0.09+1) ≈ 1.044 g ⇒ 只偏 0.044 g，
            //    在 0.15 g 的绝对容差内。真实"碰桌子"会让竖直分量也跳（重力投影变化），
            //    所以这里同时扰动 z：|a| 在 1∓0.4 之间摆 ⇒ 绝对判据必须挡住。
            let g = (t * 8.0 * PI).sin() as f64 * 0.4;
            let az = 1.0 - g.abs() * 0.5;
            let out = a.update(t, [0.0; 3], [g, 0.0, az], q_yaw(0.0), [0.0; 3], DT, None, 0.0);
            assert!(
                out.quality & quality::STILL == 0,
                "加速度模长摆到 {:.2} g（绝对判据容差 ±0.15 g）时不该判静止，t={t:.2}",
                1.0 - g.abs() * 0.5 + g * 0.0
            );
            t += DT;
        }
    }

    /// **判据 12（REV-P0-3）**：手动回中跨 `±180°` 必须走最短弧，且完成后静止 20 s 绝不撤销也不清零偏。
    #[test]
    fn manual_recenter_takes_shortest_arc_and_never_reverts_after_stillness() {
        let mut a = YawAnchor::new(AnchorConfig {
            still_window_s: 1.0,
            drift_cooldown_s: 2.0,
            ..Default::default()
        });
        a.yaw_bias_dps = 0.35;

        // 1) 从 +170° 回中到 -175°（最短弧应为 +15°，绝非 -345°）
        a.request_recentre(170.0, -175.0, 0.0, None);
        let mut total_step = 0.0;
        let mut t = 0.0;
        while t < 2.0 {
            let out = a.update(t, [0.0; 3], A_UP, q_yaw(0.0), [0.0; 3], DT, None, -175.0);
            total_step += out.offset_step_deg;
            t += DT;
        }
        assert!(
            (total_step - 15.0).abs() < 1e-4,
            "跨 ±180° 应走 +15° 最短弧，实得 {total_step:.4}°"
        );

        // 2) 从 +40° 回中到 0°，随后静止 20 s（跨越 cooldown 与 6 s 静止窗）绝不撤销、不丢零偏
        a.request_recentre(40.0, 0.0, t, None);
        let mut step_sum = 0.0;
        let t_end = t + 20.0;
        while t < t_end {
            let cur_yaw = 40.0 + step_sum;
            let out = a.update(t, [0.0; 3], A_UP, q_yaw(cur_yaw), [0.0; 3], DT, None, cur_yaw);
            step_sum += out.offset_step_deg;
            assert!(
                out.lock_yaw_ref_deg.is_none(),
                "手动回中后静止不应触发反向 lock_yaw_ref_deg 撤销（t={t:.2}s）"
            );
            t += DT;
        }
        assert!((step_sum + 40.0).abs() < 1e-4, "静止 20 s 后总步进仍应保持 -40°，实得 {step_sum:.4}°");
    }

    /// **判据 13（REV-P0-3）**：`Ring::iter()` 满 16 条回绕后仍严格按时间正序，`drift_rate_dps()` 不出现负 dt。
    #[test]
    fn ring_wraparound_preserves_chronological_drift_rate() {
        let mut a = YawAnchor::new(AnchorConfig {
            drift_cooldown_s: 0.0,
            ..Default::default()
        });
        for i in 0..25 {
            a.record_event(i as f64 * 10.0, i as f64 * 2.0, Some(25.0));
        }
        let h = a.history();
        assert_eq!(h.len(), 16);
        for w in h.windows(2) {
            assert!(w[1].t_s > w[0].t_s, "历史必须严格时间递增：{:?}", h);
        }
        let r = a.drift_rate_dps();
        assert!((r - 0.2).abs() < 1e-4, "满容回绕后漂移率应精确为 0.2 dps，实得 {r:.4}");
    }
}
