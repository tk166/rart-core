//! **yaw 重锚**（`PLAN19 §5` 方案 A+B）：静止检测 + 限速零偏修正 + 用户复位的限速 slew。
//!
//! # 三条硬约束（都写成了判据）
//!
//! 1. **静止才许改**：头部在动时任何"零偏估计"都会把**真实转头**当零偏吃掉
//!    ⇒ 必须 `|ω| < 阈值` 且 `| ‖a‖ − g | < 阈值` 且**持续** `hold` 秒。
//! 2. **改动必须限速**：一次改 5° 会在声像上"跳一下"；限速后变成缓慢漂移，听不出来。
//! 3. **用户复位也必须限速 slew**（不是一步跳过去）：90° 复位按 180 °/s 走完 0.5 s。
//!
//! # 它**不**做什么
//!
//! 不估算绝对 yaw（没有磁力计就没有绝对参考），不做"静止假设之外的朝向先验"。
//! 输出只有一个慢变的 `yaw_bias_dps` 和一个慢变的 `yaw_offset_deg`，让上游从陀螺里减掉/加到姿态上。

use crate::pose::math::{norm, Vec3};

/// 重锚参数。
#[derive(Debug, Clone, Copy)]
pub struct AnchorConfig {
    /// 判"静止"的角速度阈值（dps，三轴范数）
    pub still_gyro_dps: f64,
    /// 判"静止"的比力偏差阈值（`| |a|/G − 1 |`）
    pub still_accel_tol: f64,
    /// 需要连续静止多久才允许更新（秒）
    pub still_hold_s: f64,
    /// 零偏跟踪时间常数（秒）
    pub bias_tau_s: f64,
    /// 零偏**允许的变化率**上限（dps/s）——这是"不许跳"的量化约束
    pub max_bias_rate_dps_per_s: f64,
    /// 用户复位的 slew 速率（dps）
    pub recentre_rate_dps: f64,
}

impl Default for AnchorConfig {
    fn default() -> Self {
        Self {
            still_gyro_dps: 3.0,
            still_accel_tol: 0.15,
            still_hold_s: 0.5,
            bias_tau_s: 2.0,
            max_bias_rate_dps_per_s: 0.5,
            recentre_rate_dps: 180.0,
        }
    }
}

/// `quality` 位（与 `PLAN19 §7` 的接口契约一致）。
pub mod quality {
    /// 已完成至少一次静止重锚
    pub const ANCHORED: u8 = 1 << 0;
    /// 当前判为静止
    pub const STILL: u8 = 1 << 1;
    /// 正在做用户复位 slew
    pub const RECENTRING: u8 = 1 << 2;
    /// 融合降级（例如长时间没有静止窗口 ⇒ yaw 可能漂了）
    pub const YAW_DEGRADED: u8 = 1 << 3;
}

/// 一步输出。
#[derive(Debug, Clone, Copy)]
pub struct AnchorOut {
    /// 要从陀螺 z 里减掉的零偏估计（dps）
    pub yaw_bias_dps: f64,
    /// 要加到姿态上的 yaw 偏移（度）——已含用户复位的 slew 进度
    pub yaw_offset_deg: f64,
    pub still_s: f64,
    pub quality: u8,
    /// 本步是否更新了零偏
    pub bias_updated: bool,
}

/// 重锚器。
#[derive(Debug, Clone)]
pub struct YawAnchor {
    pub cfg: AnchorConfig,
    pub yaw_bias_dps: f64,
    pub yaw_offset_deg: f64,
    still_s: f64,
    anchored_once: bool,
    /// 用户复位的目标偏移
    recentre_target: Option<f64>,
    pub bias_updates: u64,
    pub recentre_steps: u64,
}

impl YawAnchor {
    pub fn new(cfg: AnchorConfig) -> Self {
        Self {
            cfg, yaw_bias_dps: 0.0, yaw_offset_deg: 0.0, still_s: 0.0,
            anchored_once: false, recentre_target: None, bias_updates: 0, recentre_steps: 0,
        }
    }

    /// 请求把当前朝向复位到 `target_deg`（**限速 slew**，不是一步跳）。
    ///
    /// `current_yaw_deg` 是当前**已含偏移**的朝向；内部记下目标偏移后逐步逼近。
    pub fn request_recentre(&mut self, current_yaw_deg: f64, target_deg: f64) {
        self.recentre_target = Some(self.yaw_offset_deg + (target_deg - current_yaw_deg));
    }

    pub fn recentring(&self) -> bool { self.recentre_target.is_some() }

    /// 一步。`gyro_dps`/`accel_g` 是头体系原始量；`dt_s` 为步长。
    pub fn update(&mut self, gyro_dps: Vec3, accel_g: Vec3, dt_s: f64) -> AnchorOut {
        let dt = dt_s.max(1e-6);
        // ── ① 静止检测 ──
        let a_norm = norm(accel_g);
        let w_norm = norm(gyro_dps);
        // ⚠️ 角速度要**先减掉已估出的零偏**再判静止：
        // 否则一个大于阈值的零偏会让它永远判不了静止（自己把自己锁死）。
        let rate = [gyro_dps[0], gyro_dps[1], gyro_dps[2] - self.yaw_bias_dps];
        let w_ok = norm(rate) < self.cfg.still_gyro_dps;
        // `accel_g` 是 g 单位（±4 g 量程）⇒ 静止时模长 ≈ 1
        let a_ok = a_norm > 1e-6 && (a_norm - 1.0).abs() < self.cfg.still_accel_tol;
        let is_still = w_ok && a_ok;
        let _ = w_norm;
        if is_still { self.still_s += dt } else { self.still_s = 0.0 }

        // ── ② 零偏更新（只在静止够久时） ──
        let mut updated = false;
        if self.still_s >= self.cfg.still_hold_s {
            let target = gyro_dps[2];
            let k = (dt / self.cfg.bias_tau_s).min(1.0);
            let mut delta = (target - self.yaw_bias_dps) * k;
            let cap = self.cfg.max_bias_rate_dps_per_s * dt;
            delta = delta.clamp(-cap, cap);
            if delta.abs() > 1e-12 {
                self.yaw_bias_dps += delta;
                self.bias_updates += 1;
                updated = true;
            }
            self.anchored_once = true;
        }

        // ── ③ 用户复位：限速 slew ──
        if let Some(target) = self.recentre_target {
            let max_step = self.cfg.recentre_rate_dps * dt;
            let d = target - self.yaw_offset_deg;
            if d.abs() <= max_step {
                self.yaw_offset_deg = target;
                self.recentre_target = None;
            } else {
                self.yaw_offset_deg += max_step.copysign(d);
            }
            self.recentre_steps += 1;
        }

        // ── ④ quality ──
        let mut q = 0u8;
        if self.anchored_once { q |= quality::ANCHORED } else { q |= quality::YAW_DEGRADED }
        if is_still { q |= quality::STILL }
        if self.recentre_target.is_some() { q |= quality::RECENTRING }

        AnchorOut {
            yaw_bias_dps: self.yaw_bias_dps,
            yaw_offset_deg: self.yaw_offset_deg,
            still_s: self.still_s,
            quality: q,
            bias_updated: updated,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FS: f64 = 1000.0;
    const DT: f64 = 1.0 / FS;

    /// **判据 1**：有静止窗口时，常值零偏必须被估出来（且**只**在静止时更新）。
    #[test]
    fn estimates_constant_bias_during_stillness() {
        let mut a = YawAnchor::new(AnchorConfig::default());
        let bias = 0.30f64;
        // 60 s：每 10 s 里 8 s 动（50 dps 摆动）+ 2 s 静
        let mut t: f64 = 0.0;
        while t < 60.0 {
            let phase = (t % 10.0) < 8.0;
            let gz = if phase { bias + 50.0 * (t * 3.0).sin() } else { bias };
            a.update([0.0, 0.0, gz], [0.0, 0.0, 1.0], DT);
            t += DT;
        }
        println!("估出零偏 {:.4} dps（真值 {bias}），更新 {} 次", a.yaw_bias_dps, a.bias_updates);
        assert!((a.yaw_bias_dps - bias).abs() < 0.02, "零偏估计偏差过大：{:.4}", a.yaw_bias_dps);
        assert!(a.bias_updates > 100, "静止窗口里应有大量更新");
    }

    /// **判据 2**：持续运动时**绝不**更新（防止把真实转头当零偏吃掉）。
    #[test]
    fn never_fires_during_continuous_motion() {
        let mut a = YawAnchor::new(AnchorConfig::default());
        let mut t: f64 = 0.0;
        let mut max_bias = 0.0f64;
        while t < 30.0 {
            let gz = 40.0 * (t * 2.0 * std::f64::consts::PI * 0.5).sin();
            let out = a.update([0.0, 0.0, gz], [0.0, 0.0, 1.0], DT);
            max_bias = max_bias.max(out.yaw_bias_dps.abs());
            assert!(!out.bias_updated || out.yaw_bias_dps.abs() < 1e-9, "持续运动时更新了零偏");
            t += DT;
        }
        println!("持续 40 dps 摆动 30 s ⇒ |零偏| 最大 {max_bias:.6} dps");
        assert!(max_bias < 1e-6, "运动时零偏被污染：{max_bias:.4}");
    }

    /// **判据 3**：用户复位必须**限速 slew**（不许一步跳 90°）。
    #[test]
    fn recentre_is_rate_limited() {
        let mut a = YawAnchor::new(AnchorConfig::default());
        a.request_recentre(0.0, 90.0);
        let mut max_step = 0.0f64;
        let mut prev = a.yaw_offset_deg;
        let mut steps = 0;
        while a.recentring() && steps < 10_000 {
            a.update([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], DT);
            max_step = max_step.max((a.yaw_offset_deg - prev).abs());
            prev = a.yaw_offset_deg;
            steps += 1;
        }
        let dur = steps as f64 * DT;
        println!("90° 复位：{steps} 步（{dur:.3} s），单步最大 {max_step:.3}°");
        assert!((a.yaw_offset_deg - 90.0).abs() < 1e-9, "没走到目标");
        assert!(max_step <= 180.0 * DT + 1e-9, "单步超过限速：{max_step}");
        assert!((dur - 0.5).abs() < 0.05, "90°/180dps 应约 0.5 s，实测 {dur:.3}");
    }

    /// **判据 4**：quality 位要能区分"从未锚定"与"已锚定"。
    #[test]
    fn quality_flags_lifecycle() {
        let mut a = YawAnchor::new(AnchorConfig::default());
        let o1 = a.update([0.0, 0.0, 0.1], [0.0, 0.0, 1.0], DT);
        assert!(o1.quality & quality::YAW_DEGRADED != 0, "初始应标记降级");
        assert!(o1.quality & quality::STILL != 0, "静止应被识别");
        // 跑够 hold 时间
        for _ in 0..1000 { a.update([0.0, 0.0, 0.1], [0.0, 0.0, 1.0], DT); }
        let o2 = a.update([0.0, 0.0, 0.1], [0.0, 0.0, 1.0], DT);
        assert!(o2.quality & quality::ANCHORED != 0);
        assert!(o2.quality & quality::YAW_DEGRADED == 0);
        println!("quality: 初始 {:08b} → 锚定后 {:08b}", o1.quality, o2.quality);
    }
}
