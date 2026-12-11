//! 最小四元数/向量数学（只写用到的，不引依赖）。
//!
//! 约定（与 `hw/doc/D02 §4.1` 一致）：**头体系 X 前、Y 左、Z 上**；世界系 Z 向上（重力 −Z）。
//! 四元数 `q` 表示 **头→世界** 的旋转（`v_world = q * v_body * q⁻¹`）。

use std::f64::consts::PI;

pub type Vec3 = [f64; 3];

#[inline]
pub fn add(a: Vec3, b: Vec3) -> Vec3 { [a[0] + b[0], a[1] + b[1], a[2] + b[2]] }
#[inline]
pub fn sub(a: Vec3, b: Vec3) -> Vec3 { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] }
#[inline]
pub fn scale(a: Vec3, s: f64) -> Vec3 { [a[0] * s, a[1] * s, a[2] * s] }
#[inline]
pub fn dot(a: Vec3, b: Vec3) -> f64 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }
#[inline]
pub fn norm(a: Vec3) -> f64 { dot(a, a).sqrt() }
#[inline]
pub fn cross(a: Vec3, b: Vec3) -> Vec3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

/// 单位四元数（`w` 在前）。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Quat {
    pub w: f64,
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl Default for Quat {
    fn default() -> Self { Self::IDENTITY }
}

impl Quat {
    pub const IDENTITY: Quat = Quat { w: 1.0, x: 0.0, y: 0.0, z: 0.0 };

    pub fn new(w: f64, x: f64, y: f64, z: f64) -> Self { Self { w, x, y, z } }

    pub fn normalize(self) -> Self {
        let n = (self.w * self.w + self.x * self.x + self.y * self.y + self.z * self.z).sqrt();
        if n < 1e-12 { return Self::IDENTITY }
        Self::new(self.w / n, self.x / n, self.y / n, self.z / n)
    }

    pub fn conj(self) -> Self { Self::new(self.w, -self.x, -self.y, -self.z) }

    pub fn mul(self, o: Self) -> Self {
        Self::new(
            self.w * o.w - self.x * o.x - self.y * o.y - self.z * o.z,
            self.w * o.x + self.x * o.w + self.y * o.z - self.z * o.y,
            self.w * o.y - self.x * o.z + self.y * o.w + self.z * o.x,
            self.w * o.z + self.x * o.y - self.y * o.x + self.z * o.w,
        )
    }

    /// 轴角（`axis` 不要求归一化；`angle_rad` 右手定则）。
    pub fn from_axis_angle(axis: Vec3, angle_rad: f64) -> Self {
        let n = norm(axis);
        if n < 1e-12 { return Self::IDENTITY }
        let (s, c) = (angle_rad * 0.5).sin_cos();
        Self::new(c, axis[0] / n * s, axis[1] / n * s, axis[2] / n * s)
    }

    /// 体坐标系角速度（rad/s）积分一步：`q ← q · exp(ω dt / 2)`。
    pub fn integrate_body_rate(self, omega_rad_s: Vec3, dt: f64) -> Self {
        let w = norm(omega_rad_s);
        if w < 1e-12 { return self }
        // ⚠️ `[踩过]` 第一版把"转角 `angle`"和"dt 的模 `n`"混用了：
        // `dq` 用了 `sin(dt/2)` 而不是 `sin(angle/2)` ⇒ 转速越快错得越多（30 °/s 积 3 s 差 88°）。
        let angle = w * dt;
        let axis = scale(omega_rad_s, 1.0 / w);
        let (s, c) = ((angle * 0.5).sin(), (angle * 0.5).cos());
        let dq = Self::new(c, axis[0] * s, axis[1] * s, axis[2] * s);
        self.mul(dq).normalize()
    }

    /// `v_world = q · v_body · q⁻¹`。
    pub fn rotate(self, v: Vec3) -> Vec3 {
        let qv = Self::new(0.0, v[0], v[1], v[2]);
        let r = self.mul(qv).mul(self.conj());
        [r.x, r.y, r.z]
    }

    /// 逆旋转（世界 → 体）。
    pub fn rotate_inv(self, v: Vec3) -> Vec3 { self.conj().rotate(v) }

    /// 欧拉角 `(yaw, pitch, roll)`，单位**度**，Z-Y-X 顺序（yaw 绕世界 Z）。
    pub fn to_ypr_deg(self) -> (f64, f64, f64) {
        let q = self.normalize();
        // roll (X), pitch (Y), yaw (Z)
        let sinr = 2.0 * (q.w * q.x + q.y * q.z);
        let cosr = 1.0 - 2.0 * (q.x * q.x + q.y * q.y);
        let roll = sinr.atan2(cosr);
        let sinp = 2.0 * (q.w * q.y - q.z * q.x);
        let pitch = if sinp.abs() >= 1.0 { (PI / 2.0).copysign(sinp) } else { sinp.asin() };
        let siny = 2.0 * (q.w * q.z + q.x * q.y);
        let cosy = 1.0 - 2.0 * (q.y * q.y + q.z * q.z);
        let yaw = siny.atan2(cosy);
        (yaw.to_degrees(), pitch.to_degrees(), roll.to_degrees())
    }

    /// 由 `(yaw, pitch, roll)`（度）构造，`q = Rz(yaw)·Ry(pitch)·Rx(roll)`。
    pub fn from_ypr_deg(yaw: f64, pitch: f64, roll: f64) -> Self {
        let (y, p, r) = (yaw.to_radians() * 0.5, pitch.to_radians() * 0.5, roll.to_radians() * 0.5);
        let (sy, cy) = y.sin_cos();
        let (sp, cp) = p.sin_cos();
        let (sr, cr) = r.sin_cos();
        Self::new(
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        )
    }

    /// 绕**世界 Z** 转 `deg` 度（用于 yaw 偏移/重锚）。
    pub fn yaw_offset(self, deg: f64) -> Self {
        Quat::from_axis_angle([0.0, 0.0, 1.0], deg.to_radians()).mul(self).normalize()
    }

    /// 球面线性插值（`t=0` ⇒ self，`t=1` ⇒ other）。走最短弧（点积为负时先取反）。
    ///
    /// `[为什么不能线性插值四元数]` 线性插值后归一化（nlerp）在**角速度**上不均匀，
    /// 大角度时（>30°）会明显"先快后慢"；位姿插值要的是**匀速**，所以用 slerp。
    pub fn slerp(self, other: Self, t: f64) -> Self {
        let a = self.normalize();
        let mut b = other.normalize();
        let mut dot = a.w * b.w + a.x * b.x + a.y * b.y + a.z * b.z;
        if dot < 0.0 {
            b = Self::new(-b.w, -b.x, -b.y, -b.z);
            dot = -dot;
        }
        // 夹角极小 ⇒ 退化成线性（避免 acos 的数值问题）
        if dot > 0.9995 {
            return Self::new(
                a.w + (b.w - a.w) * t,
                a.x + (b.x - a.x) * t,
                a.y + (b.y - a.y) * t,
                a.z + (b.z - a.z) * t,
            ).normalize();
        }
        let theta = dot.clamp(-1.0, 1.0).acos();
        let (s0, s1) = ((1.0 - t) * theta, t * theta);
        let (s0, s1) = (s0.sin() / theta.sin(), s1.sin() / theta.sin());
        Self::new(
            a.w * s0 + b.w * s1,
            a.x * s0 + b.x * s1,
            a.y * s0 + b.y * s1,
            a.z * s0 + b.z * s1,
        ).normalize()
    }

    /// 两个姿态之间的**角度差**（度，标量，`[0,180]`）。
    pub fn angle_to(self, o: Self) -> f64 {
        let d = self.normalize().mul(o.normalize().conj());
        let w = d.w.abs().min(1.0);
        (2.0 * w.acos()).to_degrees()
    }
}

/// 重力（m/s²），世界系向下。
pub const G: f64 = 9.80665;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ypr_roundtrip() {
        for &(y, p, r) in &[(0.0, 0.0, 0.0), (90.0, 0.0, 0.0), (-35.0, 12.0, -7.5), (179.0, 3.0, 2.0)] {
            let q = Quat::from_ypr_deg(y, p, r);
            let (y2, p2, r2) = q.to_ypr_deg();
            println!("({y}, {p}, {r}) ⇒ ({y2:.4}, {p2:.4}, {r2:.4})");
            assert!((y - y2).abs() < 1e-9 && (p - p2).abs() < 1e-9 && (r - r2).abs() < 1e-9);
        }
    }

    #[test]
    fn integration_matches_analytic_rotation() {
        // 绕体 X 轴 30 °/s 积 3 s ⇒ 90°
        let mut q = Quat::IDENTITY;
        let w = [30.0f64.to_radians(), 0.0, 0.0];
        let dt = 1.0 / 1000.0;
        for _ in 0..3000 { q = q.integrate_body_rate(w, dt) }
        let expect = Quat::from_axis_angle([1.0, 0.0, 0.0], PI / 2.0);
        let err = q.angle_to(expect);
        println!("积分 3 s 后与解析 90° 差 {err:.6}°");
        assert!(err < 1e-6, "积分误差 {err}°");
    }

    #[test]
    fn rotate_matches_matrix_convention() {
        // 绕 Z 转 +90°：体 X（前）应指向世界 +Y（左）
        let q = Quat::from_axis_angle([0.0, 0.0, 1.0], PI / 2.0);
        let v = q.rotate([1.0, 0.0, 0.0]);
        println!("体 X ⇒ 世界 {:?}", v);
        assert!((v[0]).abs() < 1e-12 && (v[1] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn slerp_is_uniform_and_hits_endpoints() {
        let a = Quat::IDENTITY;
        let b = Quat::from_ypr_deg(90.0, 0.0, 0.0);
        // 端点
        assert!(a.slerp(b, 0.0).angle_to(a) < 1e-9);
        assert!(a.slerp(b, 1.0).angle_to(b) < 1e-9);
        // 匀速：t=k/8 处的角度应线性
        let mut prev = 0.0;
        for k in 0..=8 {
            let t = k as f64 / 8.0;
            let ang = a.slerp(b, t).to_ypr_deg().0;
            if k > 0 {
                let step = ang - prev;
                assert!((step - 90.0 / 8.0).abs() < 1e-6, "slerp 不匀速：步长 {step:.4}");
            }
            prev = ang;
        }
        // 走最短弧：179° 与 −179° 之间只差 2°
        let q1 = Quat::from_ypr_deg(179.0, 0.0, 0.0);
        let q2 = Quat::from_ypr_deg(-179.0, 0.0, 0.0);
        let mid = q1.slerp(q2, 0.5).to_ypr_deg().0;
        println!("179° → −179° 的中点 = {mid:.2}°（应 ≈180）");
        assert!((mid.abs() - 180.0).abs() < 0.5);
    }

    #[test]
    fn yaw_offset_is_pure_world_z() {
        let q = Quat::from_ypr_deg(10.0, 5.0, -3.0);
        let r = q.yaw_offset(20.0);
        let (y0, p0, rr0) = q.to_ypr_deg();
        let (y1, p1, rr1) = r.to_ypr_deg();
        println!("yaw {y0:.3}→{y1:.3}, pitch {p0:.3}→{p1:.3}, roll {rr0:.3}→{rr1:.3}");
        assert!((y1 - (y0 + 20.0)).abs() < 1e-9);
        assert!((p1 - p0).abs() < 1e-9 && (rr1 - rr0).abs() < 1e-9, "yaw 偏移污染了 pitch/roll");
    }
}
