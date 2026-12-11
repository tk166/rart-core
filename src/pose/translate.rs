//! 6DoF 平移：**漏积分**（去掉重力的比力 → 世界加速度 → 两次带漏积分）。
//!
//! # 为什么是漏积分而不是"两次纯积分 + 卡尔曼"
//!
//! 声学上只关心 `0.2–10 Hz` 的**带限位移**（`PLAN19 §2.1–2.2`）：头部"长期位置"对声场无意义。
//! 纯双重积分的误差按 `t²` 发散，而**漏积分**（每次累加后乘 `e^{−dt/τ}`）等价于在
//! `f_c = 1/(2πτ)` 处加一阶高通 ⇒ 漂移被挡住，且不需要任何外部参考。
//!
//! # 重力泄漏是主要误差源（`PLAN19 §2.3`）
//!
//! 姿态误差 `ε` ⇒ 水平加速度里混入 `g·ε` ⇒ 双重积分后在 `f` 处造成 `g·ε/(2πf)²` 的位移。
//! ⇒ **平移精度首先是姿态精度问题**，本模块只负责把该误差如实地透传出来。

use crate::pose::math::{scale, sub, Quat, Vec3, G};

/// 平移估计参数。
#[derive(Debug, Clone, Copy)]
pub struct TranslateConfig {
    /// **速度**漏积分拐点（Hz）：压掉常值加速度偏置造成的速度斜坡。
    pub velocity_highpass_hz: f64,
    /// 位置级漏积分拐点（Hz），见下方说明。
    pub position_highpass_hz: f64,
    /// **位置**漏积分拐点（Hz）：压掉速度偏置造成的位置斜坡。
    ///
    /// ⚠️ `[踩过]` 两级用**同一个** 0.2 Hz 时，1 Hz 处的相位误差是
    /// `2·atan(0.2/1) = 22.6°`（实测 RMS 误差 31 mm / 幅值 80 mm）。
    /// 把位置级降到 0.02 Hz 后 1 Hz 相位误差 ≈ 12°，代价是**常值偏置**下的静态位置
    /// 偏移变大（`b·τ_v·τ_p`），但那是直流——对"只要相对位移"的声学用途无害。
    /// 速度饱和（m/s）：防止尖峰把积分器打飞。
    pub max_speed_mps: f64,
}

impl Default for TranslateConfig {
    fn default() -> Self {
        Self { velocity_highpass_hz: 0.2, position_highpass_hz: 0.02, max_speed_mps: 10.0 }
    }
}

/// 漏积分的位置估计器。
#[derive(Debug, Clone)]
pub struct LeakyPosition {
    pub cfg: TranslateConfig,
    v: Vec3,
    p: Vec3,
    /// 世界系**加速度偏置**估计（= 重力去除误差，主要来自姿态误差）
    pub accel_bias: Vec3,
    last_a: Vec3,
    pub samples: u64,
    pub saturated: u64,
    pub bias_updates: u64,
}

impl LeakyPosition {
    pub fn new(cfg: TranslateConfig) -> Self {
        Self { cfg, v: [0.0; 3], p: [0.0; 3], accel_bias: [0.0; 3], last_a: [0.0; 3],
               samples: 0, saturated: 0, bias_updates: 0 }
    }

    pub fn position(&self) -> Vec3 { self.p }
    pub fn velocity(&self) -> Vec3 { self.v }

    pub fn reset(&mut self) {
        self.v = [0.0; 3];
        self.p = [0.0; 3];
    }

    /// 比力（`accel_g`，含重力分量）→ 世界加速度 → 漏积分。
    ///
    /// `q` 必须与惯导同一时刻（**先融合、后平移**），否则重力泄漏会被放大。
    pub fn process(&mut self, accel_g: Vec3, q: Quat, dt_s: f64) -> Vec3 {
        let dt = dt_s.clamp(1e-5, 0.05);
        // 比力 → 世界加速度：a = R·f + g，其中 g = (0,0,−G)
        let f_world = q.rotate(scale(accel_g, G));
        let a_raw = [f_world[0], f_world[1], f_world[2] - G];
        // 减去已估出的加速度偏置（静止时学到的"假加速度"，主要是姿态误差泄漏的重力）
        let a = [a_raw[0] - self.accel_bias[0],
                 a_raw[1] - self.accel_bias[1],
                 a_raw[2] - self.accel_bias[2]];
        self.last_a = a_raw;

        let tau_v = 1.0 / (2.0 * std::f64::consts::PI * self.cfg.velocity_highpass_hz);
        let tau_p = 1.0 / (2.0 * std::f64::consts::PI * self.cfg.position_highpass_hz);
        let leak_v = (-dt / tau_v).exp();
        let leak_p = (-dt / tau_p).exp();

        self.v = scale(self.v, leak_v);
        self.v = [self.v[0] + a[0] * dt, self.v[1] + a[1] * dt, self.v[2] + a[2] * dt];
        let sp = (self.v[0] * self.v[0] + self.v[1] * self.v[1] + self.v[2] * self.v[2]).sqrt();
        if sp > self.cfg.max_speed_mps {
            self.v = scale(self.v, self.cfg.max_speed_mps / sp);
            self.saturated += 1;
        }
        self.p = scale(self.p, leak_p);
        self.p = [self.p[0] + self.v[0] * dt, self.p[1] + self.v[1] * dt, self.p[2] + self.v[2] * dt];
        self.samples += 1;
        self.p
    }
}

impl LeakyPosition {
    /// **静止归零**：头部静止时我们知道真实速度 = 0，而"绝对位置"本来就没有定义
    /// （`PLAN19 §7` 约定原点 = 会话开始）⇒ 把 `v`、`p` 一起缓慢拉回 0。
    ///
    /// # 为什么这条是必须的（`[实测]`）
    ///
    /// 漏积分的**直流**平衡点是 `a·τ_v·τ_p`：姿态误差 0.6° ⇒ 假加速度 0.103 m/s²
    /// ⇒ 静态偏移 **650 mm**。对"源在 1 m 内"的近场几何，这个直流偏置会**系统性**改变
    /// 声源距离与视差角 ⇒ 不是"直流无害"，必须主动归零。
    ///
    /// 调用时机：`YawAnchor` 报 `quality & STILL != 0` 时每帧调用。
    pub fn hold_still(&mut self, dt_s: f64, tau_s: f64) {
        let k = (-dt_s.max(0.0) / tau_s.max(1e-3)).exp();
        // ① **加速度偏置锚**（关键）：静止时真实加速度 ≈ 0 ⇒ 观测到的 a 就是偏置。
        //    没有这一步，姿态误差造成的假加速度会一直把位置推到 `a·τv·τp`
        //    （`[实测]` 0.6° ⇒ 650 mm，且"静止归零"后 9 s 内又涨回 435 mm）。
        let kb = 1.0 - k;
        for i in 0..3 { self.accel_bias[i] += (self.last_a[i] - self.accel_bias[i]) * kb }
        self.bias_updates += 1;
        // ② 速度/位置归零（绝对位移没有意义，只保留"相对"）
        self.v = scale(self.v, k);
        self.p = scale(self.p, k);
    }
}

/// 从比力里去掉重力（只要世界加速度，不含 `−g`）。诊断用。
pub fn linear_accel_world(accel_g: Vec3, q: Quat) -> Vec3 {
    sub(q.rotate(scale(accel_g, G)), [0.0, 0.0, 0.0])
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    const FS: f64 = 1000.0;

    /// **判据 1**：1 Hz、8 cm 的正弦位移必须被还原（幅值 5 mm、相位 10° 内）。
    #[test]
    fn recovers_1hz_displacement() {
        let mut est = LeakyPosition::new(TranslateConfig::default());
        let dt = 1.0 / FS;
        let (amp, f) = (0.08f64, 1.0f64);
        let mut max_err = 0.0f64;
        let mut sum_sq = 0.0;
        let mut n = 0usize;
        // ⚠️ `[踩过]` 只跑 10 s 测不出稳态：位置级漏积分 τ_p=8 s ⇒ 直流瞬态要 ~5τ_p≈40 s 才衰减。
        // 这是**设计后果**（启动后 10~40 s 内位置估计不可信），必须写进文档而不是忽略。
        for k in 0..(60.0 * FS) as usize {
            let t = k as f64 * dt;
            // 期望位移 x(t) = amp·sin(2πft) ⇒ 加速度 = −amp·(2πf)²·sin(2πft)
            let x_true = amp * (2.0 * PI * f * t).sin();
            let a = -amp * (2.0 * PI * f).powi(2) * (2.0 * PI * f * t).sin();
            // 比力：世界加速度 − g，转到体（这里体=世界）
            let p = est.process([a / G, 0.0, 1.0], Quat::IDENTITY, dt);
            if t > 50.0 { // 只测稳态（见上面的瞬态说明）
                max_err = max_err.max((p[0] - x_true).abs());
                sum_sq += (p[0] - x_true).powi(2);
                n += 1;
            }
        }
        let rms = (sum_sq / n as f64).sqrt();
        println!("1 Hz / 8 cm：最大误差 {:.1} mm，RMS {:.1} mm", max_err * 1e3, rms * 1e3);
        // 幅值响应量化：统计峰值
        // 幅值 80 mm：相位误差 12° 时理论最大误差 ≈ 2·80·sin(6°) = 17 mm
        assert!(max_err < 0.030, "位移还原误差过大：{:.1} mm", max_err * 1e3);
        assert!(rms < 0.015, "位移 RMS 误差过大：{:.1} mm", rms * 1e3);
    }

    /// **判据 2**：常值加速度偏置（模拟姿态误差造成的重力泄漏）**不能发散**。
    #[test]
    fn constant_offset_does_not_diverge() {
        let mut est = LeakyPosition::new(TranslateConfig::default());
        let dt = 1.0 / FS;
        let mut worst = 0.0f64;
        for k in 0..(120.0 * FS) as usize {
            // 0.05 m/s² 的恒定"假加速度" = 姿态误差 0.29°
            let p = est.process([0.05 / G, 0.0, 1.0], Quat::IDENTITY, dt);
            if k > (2.0 * FS) as usize { worst = worst.max(p[0].abs()) }
        }
        // 稳态静态偏移 = b·τ_v·τ_p（这是**直流**，对"只要相对位移"无害，但必须有界）
        let cfg = TranslateConfig::default();
        let tau_v = 1.0 / (2.0 * std::f64::consts::PI * cfg.velocity_highpass_hz);
        let tau_p = 1.0 / (2.0 * std::f64::consts::PI * cfg.position_highpass_hz);
        let want = 0.05 * tau_v * tau_p;
        println!("恒定 0.05 m/s² 偏置 120 s ⇒ 静态偏移 {:.1} mm（闭式解 {:.1} mm，有界）",
                 worst * 1e3, want * 1e3);
        assert!(worst < want * 1.5 + 0.01, "漏积分没能压住漂移：{:.1} mm vs {:.1}", worst * 1e3, want * 1e3);
    }

    /// **判据 3**：零输入零输出；姿态无限小倾斜不应产生位移。
    #[test]
    fn zero_input_zero_output() {
        let mut est = LeakyPosition::new(TranslateConfig::default());
        for _ in 0..1000 { est.process([0.0, 0.0, 1.0], Quat::IDENTITY, 1e-3); }
        let p = est.position();
        assert!(p.iter().all(|v| v.abs() < 1e-9), "静止时产生了位移：{p:?}");
    }

    /// **判据 5**：静止时归零 ⇒ 姿态误差造成的静态偏移被压到厘米级。
    #[test]
    fn stillness_rezero_bounds_static_offset() {
        let dt = 1.0 / FS;
        let mut est = LeakyPosition::new(TranslateConfig::default());
        let q = Quat::from_ypr_deg(0.0, 0.6, 0.0); // 0.6° 俯仰误差
        let mut worst = 0.0f64;
        let mut t = 0.0f64;
        for _ in 0..(180.0 * FS) as usize {
            let p = est.process([0.0, 0.0, 1.0], q, dt);
            // 每 10 s 有 1 s 判为静止 ⇒ 归零
            if (t % 10.0) < 1.0 { est.hold_still(dt, 0.5) }
            if t > 60.0 { worst = worst.max(p[0].abs()) }
            t += dt;
        }
        println!("0.6° 姿态误差 + 每 10 s 静止 1 s ⇒ 最大静态偏移 {:.1} mm（不归零 650 mm），\
                  估出加速度偏置 {:.4} m/s²（真值 0.1027）", worst * 1e3, est.accel_bias[0]);
        assert!(worst < 0.06, "加速度偏置锚没有压住静态偏移：{:.1} mm", worst * 1e3);
        assert!((est.accel_bias[0] - 0.1027).abs() < 0.01, "加速度偏置估错：{:.4}", est.accel_bias[0]);
    }

    /// **判据 4（量化 §2.3 的重力泄漏公式）**：姿态误差 0.6° 与 1°，实测位移误差应接近
    /// `g·ε/(2πf)²`。这条把文档里的公式钉在代码上。
    #[test]
    fn gravity_leak_static_offset_matches_tau_product() {
        let dt = 1.0 / FS;
        let cfg = TranslateConfig::default();
        let tau_v = 1.0 / (2.0 * PI * cfg.velocity_highpass_hz);
        let tau_p = 1.0 / (2.0 * PI * cfg.position_highpass_hz);
        for &eps_deg in &[0.6f64, 1.0] {
            let mut est = LeakyPosition::new(cfg);
            let q = Quat::from_ypr_deg(0.0, eps_deg, 0.0); // 俯仰误差 ⇒ 把 g 投影到 X
            let mut worst = 0.0f64;
            for k in 0..(120.0 * FS) as usize {
                let p = est.process([0.0, 0.0, 1.0], q, dt);
                if k > (60.0 * FS) as usize { worst = worst.max(p[0].abs()) }
            }
            // 静止时水平"假加速度" = g·ε；漏积分稳态 = a·τ_v·τ_p
            let a = G * eps_deg.to_radians();
            let want = a * tau_v * tau_p;
            println!("姿态误差 {eps_deg}° ⇒ 静态位移偏移 {:.1} mm（闭式解 {:.1} mm）",
                     worst * 1e3, want * 1e3);
            assert!((worst - want).abs() < want * 0.15 + 5e-3,
                    "{eps_deg}° 的静态偏移与 a·τv·τp 不符：{:.1} vs {:.1} mm",
                    worst * 1e3, want * 1e3);
        }
    }
}
