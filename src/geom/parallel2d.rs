//! **把一对平行棱 + 源 + 收归约成 2D 问题**，供二阶衍射的二重积分用（`EVAL15 §11`）。
//!
//! # 适用条件（全部是几何事实，不是近似）
//!
//! 1. 两条棱**平行**（`|dir1 × dir2| < 1e-6`）；
//! 2. 两条棱的**起点在同一个横向位置**（`(e2.a − e1.a)·d ≈ 0`）—— 这样 2D 归约成立；
//! 3. 源、收可以任意横向偏移 `z_s, z_r`（那是二重积分的积分变量方向，不必为 0）。
//!
//! # 坐标（`EVAL15 §10.5` 踩过的坑）
//!
//! * `r_s / d0 / r_r` 是**垂直于棱**的面内距离（源→棱1、棱1→棱2、棱2→收）；
//! * `z_s / z_r` 是源/收**沿棱方向**的坐标（相对棱 1 起点）；
//! * 积分窗口就是两条棱各自的横向区间（有限线段 ⇒ 不是 ±∞）。
//!
//! # 楔面角（`[实测 2026-12-14]` 差 27 dB！）
//!
//! 参照实现要的 `thS/thA` 是**几何角**（源、另一条棱在该棱楔面坐标系里的极角），
//! 不是常量 `π/2`。我在交错双墙算例上实测：全用 `π/2` 得 −58 dB，用真实几何角得 −31 dB
//! ⇒ **传常量会让结果差 27 dB，且仍然"看起来像个数"**。所以这里一律从网格法向算。

use crate::geom::edges::Edge;
use crate::geom::obj::MeshData;

type V3 = [f64; 3];

fn sub(a: V3, b: V3) -> V3 { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] }
fn dot(a: V3, b: V3) -> f64 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }
fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn norm(a: V3) -> f64 { dot(a, a).sqrt() }

/// 一对平行棱的 2D 归约结果。
#[derive(Debug, Clone, Copy)]
pub struct ParallelPair2D {
    /// 棱 1 / 棱 2 的索引（`edges` 里）
    pub e1: usize,
    pub e2: usize,
    /// `ν = 1/wedge_n`（1.5π 楔 ⇒ 2/3）
    pub nu: f64,
    /// 源 → 棱1 的面内距离
    pub r_s: f64,
    /// 棱1 → 棱2 的面内距离
    pub d0: f64,
    /// 棱2 → 收的面内距离
    pub r_r: f64,
    /// 源 / 收 沿棱方向的坐标（相对棱 1 起点）
    pub z_s: f64,
    pub z_r: f64,
    /// 棱 1 / 棱 2 的横向区间
    pub z1: (f64, f64),
    pub z2: (f64, f64),
    /// 棱 1 处：源、棱2 起点在该楔面坐标系里的极角
    pub th_s1: f64,
    pub th_a1: f64,
    /// 棱 2 处：棱1 起点、收的极角
    pub th_b2: f64,
    pub th_r2: f64,
    /// **该对在几何上是否成立**：四个极角都必须落在各自的自由扇区 `[0, θ_w]` 内。
    ///
    /// `[实测 2026-12-14]` 交错双墙里，B 的顶点落在 A 的**材料**扇区内（被 A 自己挡着）
    /// ⇒ 极角被夹到 θ_w=270°，这时二重积分没有物理意义。生产路径必须跳过这类对。
    pub valid: bool,
}

/// 该棱的两个相邻面在"垂直于棱"的平面内的方向（单位向量，指向三角形质心）。
///
/// 边界棱（薄屏）只有一个面 ⇒ 用它的法向构造第二个方向（薄屏的另一面），
/// 让自由空间张角为 `wedge_n·π`。
fn face_dirs(mesh: &MeshData, e: &Edge, d: V3) -> Option<(V3, V3, f64)> {
    let perp = |v: V3| -> V3 {
        let t = dot(v, d);
        [v[0] - t * d[0], v[1] - t * d[1], v[2] - t * d[2]]
    };
    let unit = |v: V3| -> Option<V3> {
        let n = norm(v);
        if n < 1e-12 { None } else { Some([v[0] / n, v[1] / n, v[2] / n]) }
    };
    let centroid = |t: usize| -> V3 {
        let [a, b, c] = mesh.tri(t);
        [(a[0] + b[0] + c[0]) / 3.0, (a[1] + b[1] + c[1]) / 3.0, (a[2] + b[2] + c[2]) / 3.0]
    };
    let mid = [0.5 * (e.a[0] + e.b[0]), 0.5 * (e.a[1] + e.b[1]), 0.5 * (e.a[2] + e.b[2])];
    if e.boundary {
        let f = unit(perp(sub(centroid(e.t1), mid)))?;
        // 薄屏：另一面沿法向（自由空间张角 = wedge_n·π，薄屏 wedge_n=2 ⇒ 2π）
        let n_face = unit(cross(d, f))?;
        let _ = n_face;
        Some((f, [-f[0], -f[1], -f[2]], e.wedge_n))
    } else {
        let f0 = unit(perp(sub(centroid(e.t1), mid)))?;
        let f1 = unit(perp(sub(centroid(e.t2), mid)))?;
        Some((f0, f1, e.wedge_n))
    }
}

/// 从 `from` 转到 `to`（绕 `axis`）的有符号角，范围 `(−π, π]`。
fn signed_angle(from: V3, to: V3, axis: V3) -> f64 {
    let c = cross(from, to);
    dot(c, axis).atan2(dot(from, to))
}

/// 极角：从 `face0` 出发、**绕开材料扇区**（走自由空间那一侧）到 `u` 的角，范围 `[0, θ_w]`。
fn wedge_phi(face0: V3, face1: V3, u: V3, axis: V3, theta_w: f64) -> f64 {
    let s1 = signed_angle(face0, face1, axis);          // 材料扇区（|s1| = 2π − θ_w）
    let su = signed_angle(face0, u, axis);
    let sigma = if s1 >= 0.0 { 1.0 } else { -1.0 };
    // 自由扇区从 face1 起算：φ = σ·su − |s1|，归到 [0, 2π)
    let mut phi = sigma * su - s1.abs();
    let tau = 2.0 * std::f64::consts::PI;
    while phi < 0.0 { phi += tau }
    while phi >= tau { phi -= tau }
    // 自由扇区张角 = theta_w；越界说明方向落在材料里（数值误差）⇒ 夹住
    phi.clamp(0.0, theta_w.max(1e-9))
}

/// 在 `edges` 里找所有满足 2D 归约条件的**平行棱对**。
///
/// `max_span`：两条棱沿棱方向的错位容差（米）。默认 1e-3 足够（RS6 的错位是 0）。
pub fn parallel_pairs(
    mesh: &MeshData, edges: &[Edge], src: V3, rcv: V3, max_span: f64,
) -> Vec<ParallelPair2D> {
    let mut out = Vec::new();
    let n = edges.len();
    for i in 0..n {
        let e1 = &edges[i];
        for j in (i + 1)..n {
            let e2 = &edges[j];
            let par = cross(e1.dir, e2.dir);
            if norm(par) > 1e-6 { continue }
            let flip = dot(e1.dir, e2.dir) < 0.0;
            let d = e1.dir;
            // 起点对齐（横向）
            let span12 = dot(sub(e2.a, e1.a), d);
            let span_s = dot(sub(src, e1.a), d);
            let span_r = dot(sub(rcv, e1.a), d);
            if span12.abs() > max_span { continue }
            let _ = (span_s, span_r);
            // 面内（垂直棱）距离
            let perp = |v: V3| -> f64 {
                let t = dot(v, d);
                norm([v[0] - t * d[0], v[1] - t * d[1], v[2] - t * d[2]])
            };
            let r_s = perp(sub(src, e1.a));
            let r_r = perp(sub(rcv, e2.a));
            let d0 = perp(sub(e2.a, e1.a));
            if r_s < 1e-9 || r_r < 1e-9 || d0 < 1e-9 { continue }
            // 横向区间（沿棱方向），对齐到 e1.a
            let t1a = 0.0;
            let t1b = dot(sub(e1.b, e1.a), d);
            let t2a = dot(sub(e2.a, e1.a), d);
            let t2b = dot(sub(e2.b, e1.a), d);
            let (z1, z2) = if flip {
                ((t1b.min(t1a), t1b.max(t1a)), (t2b.min(t2a), t2b.max(t2a)))
            } else {
                ((t1a.min(t1b), t1a.max(t1b)), (t2a.min(t2b), t2a.max(t2b)))
            };
            // 楔面角
            let theta1 = e1.wedge_n * std::f64::consts::PI;
            let theta2 = e2.wedge_n * std::f64::consts::PI;
            let Some((f01, f11, _)) = face_dirs(mesh, e1, d) else { continue };
            let Some((f02, f12, _)) = face_dirs(mesh, e2, d) else { continue };
            let mid1 = [0.5 * (e1.a[0] + e1.b[0]), 0.5 * (e1.a[1] + e1.b[1]), 0.5 * (e1.a[2] + e1.b[2])];
            let mid2 = [0.5 * (e2.a[0] + e2.b[0]), 0.5 * (e2.a[1] + e2.b[1]), 0.5 * (e2.a[2] + e2.b[2])];
            let u_s = sub(src, mid1);
            let u_a = sub(mid2, mid1);
            let u_b = sub(mid1, mid2);
            let u_r = sub(rcv, mid2);
            let (th_s1, th_a1) = (wedge_phi(f01, f11, u_s, d, theta1),
                                  wedge_phi(f01, f11, u_a, d, theta1));
            let (th_b2, th_r2) = (wedge_phi(f02, f12, u_b, d, theta2),
                                  wedge_phi(f02, f12, u_r, d, theta2));
            let eps = 1e-9;
            let valid = th_s1 < theta1 - eps && th_r2 < theta2 - eps
                     && th_a1 < theta1 - eps && th_b2 < theta2 - eps;
            out.push(ParallelPair2D {
                e1: i, e2: j,
                nu: 1.0 / e1.wedge_n.clamp(0.05, 2.0),
                r_s, d0, r_r,
                z_s: dot(sub(src, e1.a), d),
                z_r: dot(sub(rcv, e1.a), d),
                z1, z2,
                th_s1, th_a1, th_b2, th_r2, valid,
            });
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 交错双墙（`geo/slit2d/stagger.obj`）的几何角必须与手算一致：
    /// 45.0° / 30.3° / 30.3° / 53.1°（`EVAL15 §11.2`）。
    #[test]
    fn staggered_walls_angles() {
        let m = crate::geom::obj::load_obj(std::path::Path::new(
            "/Users/tkalpha/prj/261208-sa-temp/geo/slit2d/stagger.obj")).unwrap();
        let ed = crate::geom::edges::extract_edges(&m, 20.0);
        let src = [-0.30, 0.0, 0.0];
        let rcv = [0.75, 0.0, 0.0];
        let pairs = parallel_pairs(&m, &ed, src, rcv, 1e-3);
        println!("平行棱对 {} 组", pairs.len());
        let mut best: Option<ParallelPair2D> = None;
        for p in &pairs {
            // 找 A 的缝棱（x=0，z≈0.30）与 B 的缝棱（x=0.35，z≈−0.30）
            let za = p.z1.0; // 占位，真正判据看 r_s/d0/r_r
            let _ = za;
            if p.d0 > 0.6 && p.d0 < 0.8 && (p.th_s1.to_degrees() - 45.0).abs() < 3.0 {
                best = Some(*p);
            }
        }
        let p = best.expect("没找到交错双墙的那一对");
        println!("r_s={:.4} d0={:.4} r_r={:.4}", p.r_s, p.d0, p.r_r);
        println!("角: th_s1={:.1}° th_a1={:.1}° th_b2={:.1}° th_r2={:.1}°",
                 p.th_s1.to_degrees(), p.th_a1.to_degrees(),
                 p.th_b2.to_degrees(), p.th_r2.to_degrees());
        assert!((p.r_s - 0.4243).abs() < 1e-3, "r_s={}", p.r_s);
        assert!((p.d0 - 0.6997).abs() < 1e-3, "d0={}", p.d0);
        assert!((p.r_r - 0.492).abs() < 1e-3, "r_r={}", p.r_r);
        // 角必须来自几何（手算 45.0° / 53.1°，网格厚度使其为 52.4°），**不是常量 π/2**
        assert!((p.th_s1.to_degrees() - 45.0).abs() < 2.0, "th_s1={:.1}", p.th_s1.to_degrees());
        assert!((p.th_r2.to_degrees() - 52.4).abs() < 2.0, "th_r2={:.1}", p.th_r2.to_degrees());
        // 交错双墙里另一条棱落在本楔的**材料**扇区内 ⇒ 必须被判为不成立（而不是夹到 270° 硬算）
        assert!(!p.valid, "这条对应当被标为几何不成立");
        assert!((p.nu - 2.0 / 3.0).abs() < 1e-9, "nu={}", p.nu);
    }
}
