//! 姿态融合：**互补滤波**（陀螺积分 + 加速度计的重力倾斜修正）。
//!
//! # 为什么只修 roll/pitch，不碰 yaw
//!
//! 加速度计能观测的是**重力方向**（2 个自由度）⇒ 可修正 roll/pitch。
//! yaw 绕重力轴，加速度计对它**完全没有信息**（`PLAN19 §5`）。
//! 所以本模块**不估 yaw 零偏**（那是 [`crate::pose::anchor::YawAnchor`] 的职责），
//! 也不假装能消掉 yaw 漂移 —— 这是 6 轴传感器的物理边界。
//!
//! # 稳态误差是**可算的**（这也是判据）
//!
//! 倾斜修正的等效时间常数 `τ` 与该轴陀螺零偏 `b` 的稳态角误差：
//! `θ_ss = b·τ`。`[实测]` `b=1 °/s`、`τ=0.5 s` ⇒ 稳态 roll 误差 **0.50°**。
//! ⇒ 想看更小的稳态误差就调小 `τ`，代价是加速度计噪声更容易漏进来。

use crate::pose::math::{cross, dot, norm, scale, Quat, Vec3};

/// 融合参数。
#[derive(Debug, Clone, Copy)]
pub struct FusionConfig {
    /// 倾斜修正时间常数（秒）。稳态角误差 ≈ 零偏 × τ。
    pub accel_tilt_tau_s: f64,
    /// 单步 dt 上限（秒）：超过就夹住，避免丢帧/热插拔造成的爆炸。
    pub max_dt_s: f64,
    /// 判定"加速度可信"的阈值：`| |a|/G − 1 |` 超过它就不做倾斜修正（人在加速时）。
    pub accel_trust_tol: f64,
}

impl Default for FusionConfig {
    fn default() -> Self {
        Self { accel_tilt_tau_s: 0.5, max_dt_s: 0.05, accel_trust_tol: 0.10 }
    }
}

/// 一步输出。
#[derive(Debug, Clone, Copy)]
pub struct FusionStep {
    pub q: Quat,
    pub dt_s: f64,
    /// 该步是否用了加速度计做倾斜修正
    pub accel_used: bool,
}

/// 融合器。
#[derive(Debug, Clone)]
pub struct Fusion {
    pub q: Quat,
    pub cfg: FusionConfig,
    /// 绕世界 Z 的展示偏移（重锚/用户复位用，不参与积分）
    pub yaw_offset_deg: f64,
    last_t_us: Option<u64>,
    pub steps: u64,
    pub accel_rejected: u64,
}

impl Fusion {
    pub fn new(cfg: FusionConfig) -> Self {
        Self { q: Quat::IDENTITY, cfg, yaw_offset_deg: 0.0, last_t_us: None, steps: 0, accel_rejected: 0 }
    }

    /// 带 yaw 偏移的对外姿态。
    pub fn pose(&self) -> Quat { self.q.yaw_offset(self.yaw_offset_deg) }

    pub fn yaw_deg(&self) -> f64 { self.pose().to_ypr_deg().0 }

    /// 一步：`gyro_dps` 与 `accel_g` 都是**头体系**原始量（`accel_g` 是比力，静止时约 (0,0,1)）。
    pub fn step(&mut self, gyro_dps: Vec3, accel_g: Vec3, t_us: Option<u64>) -> FusionStep {
        let dt = match (t_us, self.last_t_us) {
            (Some(t), Some(p)) => {
                let d = (t.wrapping_sub(p) as f64) * 1e-6;
                d.clamp(1e-4, self.cfg.max_dt_s)
            }
            _ => 1e-3,
        };
        if let Some(t) = t_us { self.last_t_us = Some(t) }

        // ① 陀螺积分（体坐标系）
        let w = [gyro_dps[0].to_radians(), gyro_dps[1].to_radians(), gyro_dps[2].to_radians()];
        self.q = self.q.integrate_body_rate(w, dt);

        // ② 倾斜修正（只动 roll/pitch）
        let a_norm = norm(accel_g);
        let mut used = false;
        // ⚠️ `[踩过]` `accel_g` 是**以 g 为单位**的（`D02 §6.1` 的 ±4 g 量程），
        // 不能拿 `a_norm / G` 去比（那会得到 1/9.8，永远判成"不可信"）。
        if a_norm > 1e-6 && (a_norm - 1.0).abs() < self.cfg.accel_trust_tol {
            let up_meas = scale(accel_g, 1.0 / a_norm);
            let up_pred = self.q.rotate_inv([0.0, 0.0, 1.0]);
            let axis = cross(up_pred, up_meas); // 体坐标系
            let s = norm(axis);
            let c = dot(up_pred, up_meas).clamp(-1.0, 1.0);
            if s > 1e-12 {
                let angle = s.atan2(c);
                // 增益：k = dt/τ（一阶低通），但单步不许超过角误差本身
                let k = (dt / self.cfg.accel_tilt_tau_s).min(1.0);
                let axis_world = self.q.rotate(scale(axis, 1.0 / s));
                // ⚠️ `[踩过]` 这里必须 **取负**：`cross(up_pred, up_meas)` 给的是
                // "把 up_pred 转到 up_meas"的方向，而我们是在**左乘世界旋转**去修 `q`，
                // 两者方向相反。符号写反的表现不是"修不动"，而是**每步把误差翻倍**
                // （`[实测]` 1 °/s 零偏跑 60 s 变成 179.8°，看起来像"完全没有修正"）。
                let corr = Quat::from_axis_angle(axis_world, -angle * k);
                self.q = corr.mul(self.q).normalize();
                used = true;
            } else {
                used = true; // 已在重力方向上，无需修正也算"用了"
            }
        } else {
            self.accel_rejected += 1;
        }

        self.steps += 1;
        FusionStep { q: self.q, dt_s: dt, accel_used: used }
    }

    /// 用户复位：把"当前朝向"定义为 `target_deg`（直接改偏移，调用方负责限速 slew）。
    pub fn set_yaw_to(&mut self, target_deg: f64) {
        let (yaw, _, _) = self.q.to_ypr_deg();
        self.yaw_offset_deg = target_deg - yaw;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FS: f64 = 1000.0;

    fn run_bias_test(bias_dps: f64, tau_s: f64, secs: f64) -> f64 {
        let mut f = Fusion::new(FusionConfig { accel_tilt_tau_s: tau_s, ..Default::default() });
        let accel = [0.0, 0.0, 1.0]; // 静止：比力 = +1 g 朝上
        let mut t = 0u64;
        for _ in 0..(secs * FS) as usize {
            t += (1e6 / FS) as u64;
            f.step([bias_dps, 0.0, 0.0], accel, Some(t));
        }
        let (_, pitch, roll) = f.q.to_ypr_deg();
        pitch.abs().max(roll.abs())
    }

    /// **判据**：稳态 roll 误差 ≈ 零偏 × τ（这是可算的，不是"差不多"）。
    #[test]
    fn steady_state_error_equals_bias_times_tau() {
        for &(b, tau) in &[(1.0f64, 0.5f64), (1.0, 0.2), (2.0, 0.5)] {
            let got = run_bias_test(b, tau, 60.0);
            let want = b * tau;
            println!("bias {b} °/s, τ {tau} s ⇒ 稳态误差 {got:.3}°（理论 {want:.3}°）");
            assert!((got - want).abs() < 0.15 * want.max(0.1), "稳态误差不符：{got:.3} vs {want:.3}");
        }
    }

    /// 判据：无零偏、静止 60 s ⇒ 不应有可测漂移。
    #[test]
    fn no_drift_without_bias() {
        let mut f = Fusion::new(FusionConfig::default());
        let mut t = 0u64;
        for _ in 0..(60.0 * FS) as usize {
            t += (1e6 / FS) as u64;
            f.step([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], Some(t));
        }
        let err = f.q.angle_to(Quat::IDENTITY);
        println!("静止 60 s 后角度误差 {err:.5}°");
        assert!(err < 0.05, "无零偏却漂了 {err:.3}°");
    }

    /// **边界**：yaw 零偏**不可观测** ⇒ 会线性漂移。这不是 bug，要在这里钉死。
    #[test]
    fn yaw_bias_is_unobservable_by_design() {
        let mut f = Fusion::new(FusionConfig::default());
        let mut t = 0u64;
        for _ in 0..(10.0 * FS) as usize {
            t += (1e6 / FS) as u64;
            f.step([0.0, 0.0, 0.5], [0.0, 0.0, 1.0], Some(t));
        }
        let yaw = f.yaw_deg();
        println!("yaw 零偏 0.5 °/s 积 10 s ⇒ {yaw:.2}°（期望 ≈5°）");
        assert!((yaw - 5.0).abs() < 0.05, "yaw 漂移与预期不符：{yaw:.3}");
    }

    /// 判据：时间戳断档（100 ms）不许炸。
    #[test]
    fn dt_gap_is_clamped() {
        let mut f = Fusion::new(FusionConfig { max_dt_s: 0.05, ..Default::default() });
        f.step([100.0, 0.0, 0.0], [0.0, 0.0, 1.0], Some(1_000_000));
        let s = f.step([100.0, 0.0, 0.0], [0.0, 0.0, 1.0], Some(1_100_000));
        println!("100 ms 断档被夹到 dt={:.3} s", s.dt_s);
        assert!(s.dt_s <= 0.0501);
        assert!(f.q.angle_to(Quat::IDENTITY) < 10.0, "断档后姿态飞了");
    }

    /// 判据：人在加速（比力偏离 1 g）时不采信加速度计。
    #[test]
    fn accel_rejected_under_linear_acceleration() {
        let mut f = Fusion::new(FusionConfig::default());
        for _ in 0..100 {
            f.step([0.0, 0.0, 0.0], [0.5, 0.0, 1.0], None); // 合成 1.118 g
        }
        println!("线性加速下采信次数 0 / 拒绝 {} 次", f.accel_rejected);
        assert!(f.accel_rejected >= 100, "不该采信偏离重力的比力");
    }
}
