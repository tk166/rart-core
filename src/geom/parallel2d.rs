//! **把一对平行棱 + 源 + 收归约成 2D 问题**，供二阶衍射的二重积分用（`EVAL15 §11`）。
//!
//! # 适用条件（全部是几何事实，不是近似）
//!
//! 1. 两条棱**平行**（`|dir1 × dir2| < 1e-6`）；
//! 2. 两条棱的**同向对齐后起点在同一横向位置**—— 这样 2D 归约成立；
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

/// 从 `from` 转到 `to`（绕 `axis`）的有符号角，范围 `(−π, π]`。
fn signed_angle(from: V3, to: V3, axis: V3) -> f64 {
    let c = cross(from, to);
    dot(c, axis).atan2(dot(from, to))
}

/// 一个楔面在 2D 截面里的局部坐标架。
#[derive(Debug, Clone, Copy)]
pub struct FaceFrame {
    /// **外法向**（指向自由空间）
    pub n: V3,
    /// 面在截面内的**走向**（从棱出发、沿该面向外延伸的方向，垂直于棱）
    pub s: V3,
}

/// 该棱两个相邻面的坐标架。
///
/// # 为什么不能用"质心方向"当走向（`[踩过 2026-12-14]`）
///
/// 第一版用 `perp(centroid − mid)` 当走向。它有两个病：
/// ① 薄盒角上质心几乎与棱中点重合，数值不可靠；
/// ② 它丢掉了"哪一侧是材料"的信息 —— 实测交错双墙 184 对**全部**被判不成立，
///    角度大量出现 `270° = θ_w`，即自由扇区被取成了错的那一边。
///
/// 正确做法：外法向 `n` 与棱方向 `d` 必垂直 ⇒ 截面内走向 `s = ±(n × d)`；
/// **符号**由"棱中点 → 三角形质心"决定（质心很远，只是用来定符号，不需要精确）。
fn face_frames(mesh: &MeshData, e: &Edge, d: V3) -> Option<(FaceFrame, FaceFrame)> {
    let mid = [0.5 * (e.a[0] + e.b[0]), 0.5 * (e.a[1] + e.b[1]), 0.5 * (e.a[2] + e.b[2])];
    let tri_c = |t: usize| -> V3 {
        let [a, b, c] = mesh.tri(t);
        [(a[0] + b[0] + c[0]) / 3.0, (a[1] + b[1] + c[1]) / 3.0, (a[2] + b[2] + c[2]) / 3.0]
    };
    let perp = |v: V3| -> V3 {
        let t = dot(v, d);
        [v[0] - t * d[0], v[1] - t * d[1], v[2] - t * d[2]]
    };
    let frame_of = |t: usize| -> Option<FaceFrame> {
        // Reuse the same oriented normal as the single-edge calculation.
        // Dotting a face normal with its own in-plane centroid is roundoff.
        let n = if t == e.t1 { e.n1 } else { e.n2 };
        let toward = perp(sub(tri_c(t), mid));
        let mut sv = cross(n, d);
        let sl = norm(sv);
        if sl <= 1e-12 { return None }
        sv = [sv[0] / sl, sv[1] / sl, sv[2] / sl];
        if dot(sv, toward) < 0.0 { sv = [-sv[0], -sv[1], -sv[2]]; }   // 走向指向该面自身延伸的方向
        Some(FaceFrame { n, s: sv })
    };
    if e.boundary {
        let f = frame_of(e.t1)?;
        // 零厚度薄屏：同一平面、法向相反（自由空间张角 2π、材料张角 0）
        Some((f, FaceFrame { n: [-f.n[0], -f.n[1], -f.n[2]], s: f.s }))
    } else {
        Some((frame_of(e.t1)?, frame_of(e.t2)?))
    }
}

// ⚠️ `[2026-12-14 审计]` 这里原来有一个 `in_material(f0, f1, u)`：两个面的外法向都背离 `u` 才算材料。
// 它在 v3 角度约定下**没有调用点**（删掉了，编译器从 v3 起就在报 "never used"）。
// 现在"是否落在材料扇区"完全由 `PhiRef::phi` 的返回值配合 `θ_w` 判定（见 `valid`）。
// ⚠️ 但注意：对**零厚度屏**（`θ_w = 2π`）该判据**恒真**，所以它不能证明角度算对了
// —— 那要靠 `staggered_walls_angles`（θ_w = 1.5π）与 FDTD 对拍。

/// 2D 极角参考：从面 0 的走向起算，**朝离开材料的那个方向**增加。
#[derive(Debug, Clone, Copy)]
pub struct PhiRef {
    pub t0: V3,
    pub axis: V3,
    /// `+1` / `−1`：θ 增加时绕 `axis` 的正/反向
    pub sense: f64,
}

impl PhiRef {
    /// 由面 0 的**走向**与**外法向**确定 `θ` 参考。
    ///
    /// # 约定
    ///
    /// * `φ = 0` 在面 0 的走向 `s0` 上（该面从棱出发向外延伸的方向）；
    /// * `φ` 朝**自由空间**增加（自由空间在面 0 的外法向 `n0` 一侧）；
    /// * 自由扇区 `[0, θ_w]`，材料扇区张角 `2π − θ_w`。
    ///
    /// # 为什么用 `n0` 而不是"绕棱方向的叉积符号"
    ///
    /// `[踩过 2026-12-14]` 棱方向 `d` 与 `−d` 都合法（取决于 OBJ 顶点顺序），靠
    /// `signed_angle(s0, s1, d)` 的符号判方向时换一个文件就整片翻转（实测 184 对全错）。
    /// 面 0 的外法向是**几何事实**（朝自由空间），不依赖绕序组合 ⇒ 用它定方向。
    ///
    /// # 另一个有用的性质
    ///
    /// BTM 的 `β = Σ_{a,c=±1} sin(ν(π+aθ_s+cθ_r)) / (cosh−cos)` 四个项构成的集合在
    /// `θ → −θ` 下不变 ⇒ **对 θ 的符号不敏感**。所以这里只要保证 `φ` 落在
    /// `[0, θ_w]` 且从**正确的那个面**起算即可。
    pub fn from_face0(f0: &FaceFrame, axis: V3) -> Self {
        let eps = 1e-4f64;
        let (k, v) = (axis, f0.s);
        let kxv = cross(k, v);
        let kdv = dot(k, v);
        let rot = [
            v[0] * eps.cos() + kxv[0] * eps.sin() + k[0] * kdv * (1.0 - eps.cos()),
            v[1] * eps.cos() + kxv[1] * eps.sin() + k[1] * kdv * (1.0 - eps.cos()),
            v[2] * eps.cos() + kxv[2] * eps.sin() + k[2] * kdv * (1.0 - eps.cos()),
        ];
        // 朝自由空间（外法向一侧）增加
        let sense = if dot(rot, f0.n) > 0.0 { 1.0 } else { -1.0 };
        Self { t0: v, axis, sense }
    }

    pub fn phi(&self, u: V3) -> f64 {
        let tau = 2.0 * std::f64::consts::PI;
        let mut a = self.sense * signed_angle(self.t0, u, self.axis);
        while a < 0.0 { a += tau }
        while a >= tau { a -= tau }
        if tau - a < 1e-12 { 0.0 } else { a }
    }
}

/// 在 `edges` 里找所有满足 2D 归约条件的**平行棱对**。
///
/// `max_span`：两条棱沿棱方向的错位容差（米）。默认 1e-3 足够（RS6 的错位是 0）。
pub fn parallel_pairs(
    mesh: &MeshData, edges: &[Edge], src: V3, rcv: V3, max_span: f64,
) -> Vec<ParallelPair2D> {
    pairs_impl(mesh, edges, src, rcv, max_span, false)
}

/// The two propagation orders generally have different visibility and angles.
pub fn directed_parallel_pairs(
    mesh: &MeshData, edges: &[Edge], src: V3, rcv: V3, max_span: f64,
) -> Vec<ParallelPair2D> {
    pairs_impl(mesh, edges, src, rcv, max_span, true)
}

fn pairs_impl(
    mesh: &MeshData, edges: &[Edge], src: V3, rcv: V3, max_span: f64, directed: bool,
) -> Vec<ParallelPair2D> {
    let mut out = Vec::new();
    let n = edges.len();
    for i in 0..n {
        let e1 = &edges[i];
        for j in (if directed { 0 } else { i + 1 })..n {
            if i == j { continue }
            let e2 = &edges[j];
            let par = cross(e1.dir, e2.dir);
            if norm(par) > 1e-6 { continue }
            let flip = dot(e1.dir, e2.dir) < 0.0;
            let d = e1.dir;
            // 面内（垂直棱）距离
            let perp = |v: V3| -> f64 {
                let t = dot(v, d);
                norm([v[0] - t * d[0], v[1] - t * d[1], v[2] - t * d[2]])
            };
            let r_s = perp(sub(src, e1.a));
            let r_r = perp(sub(rcv, e2.a));
            let d0 = perp(sub(e2.a, e1.a));
            if r_s < 1e-9 || r_r < 1e-9 || d0 < 1e-9 { continue }
            // 横向区间（沿棱方向），对齐到 e1.a；支持错位但轴向重叠（或间隙 <= max_span）的平行棱对
            let t1a = 0.0f64;
            let t1b = dot(sub(e1.b, e1.a), d);
            let t2a = dot(sub(e2.a, e1.a), d);
            let t2b = dot(sub(e2.b, e1.a), d);
            let z1 = (t1a.min(t1b), t1a.max(t1b));
            let z2 = (t2a.min(t2b), t2a.max(t2b));
            let axial_gap = (z1.0 - z2.1).max(z2.0 - z1.1).max(0.0);
            if axial_gap > max_span { continue }
            let _ = flip;
            // ── 楔面角（`EVAL15 §12`）
            let Some((f1a, _f1b)) = face_frames(mesh, e1, d) else { continue };
            let Some((f2a, _f2b)) = face_frames(mesh, e2, d) else { continue };
            let mid1 = [0.5 * (e1.a[0] + e1.b[0]), 0.5 * (e1.a[1] + e1.b[1]), 0.5 * (e1.a[2] + e1.b[2])];
            let mid2 = [0.5 * (e2.a[0] + e2.b[0]), 0.5 * (e2.a[1] + e2.b[1]), 0.5 * (e2.a[2] + e2.b[2])];
            let theta1 = e1.wedge_n * std::f64::consts::PI;
            let theta2 = e2.wedge_n * std::f64::consts::PI;
            let u_s = sub(src, mid1);
            let u_a = sub(mid2, mid1);
            let u_b = sub(mid1, mid2);
            let u_r = sub(rcv, mid2);
            // 面 0 统一取相邻面 `t1`；θ 增加方向由"哪一侧不在材料里"实测确定
            let ref1 = PhiRef::from_face0(&f1a, d);
            let ref2 = PhiRef::from_face0(&f2a, d);
            let (th_s1, th_a1) = (ref1.phi(u_s), ref1.phi(u_a));
            let (th_b2, th_r2) = (ref2.phi(u_b), ref2.phi(u_r));
            let eps = 1e-6;
            // 必要条件：四个角都落在自由扇区 [0, θ_w] 内
            let valid = th_s1 <= theta1 + eps && th_a1 <= theta1 + eps
                     && th_b2 <= theta2 + eps && th_r2 <= theta2 + eps;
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

    #[test]
    fn directed_orders_survive_reversing_endpoints() {
        let mut mesh = MeshData::default();
        mesh.verts = vec![[0.,0.,0.], [1.,0.,0.], [1.,1.,0.], [0.,1.,0.]];
        mesh.faces = vec![[0,1,2], [0,2,3]];
        mesh.mats = vec!["plate".into(); 2];
        mesh.patches = vec![0, 0];
        let mut edges = crate::geom::edges::extract_edges(&mesh, 20.0);
        let run = |es: &[Edge]| directed_parallel_pairs(&mesh, es, [0.,0.,2.], [1.,1.,2.], 1e-3);
        let before = run(&edges);
        assert_eq!(before.len(), 4);
        for e in edges.iter_mut().take(2) {
            std::mem::swap(&mut e.a, &mut e.b);
            e.dir = e.dir.map(|v| -v);
        }
        let after = run(&edges);
        assert_eq!(before.len(), after.len());
        for (a, b) in before.iter().zip(after) {
            assert_eq!((a.e1, a.e2, a.valid), (b.e1, b.e2, b.valid));
            assert!((a.th_s1 - b.th_s1).abs() < 1e-10);
            assert!((a.th_r2 - b.th_r2).abs() < 1e-10);
        }
    }

    /// **交错双墙**（`geo/slit2d/stagger.obj`，板厚 10 mm）：
    /// 几何量必须与手算一致；且在**局部楔模型**下 A 缝→B 缝 这条对**确实**不成立
    /// —— 因为薄壁的直线段 `A→B` 会穿过 A 自己的材料（`EVAL15 §12.1` 的说明）。
    /// ⇒ 这个算例钉住的是"距离与角度是几何算出来的"，不是"这一对能用"。
    #[test]
    #[ignore = "需要外部数据集 geo/slit2d/stagger.obj（设置 RART_DATA_DIR）"]
    fn staggered_walls_angles() {
        let m = crate::geom::obj::load_obj(&crate::data_path!("geo/slit2d/stagger.obj")).unwrap();
        let ed = crate::geom::edges::extract_edges(&m, 20.0);
        let src = [-0.30, 0.0, 0.0];
        let rcv = [0.75, 0.0, 0.0];
        let pairs = parallel_pairs(&m, &ed, src, rcv, 1e-3);
        println!("平行棱对 {} 组", pairs.len());
        let mut best: Option<ParallelPair2D> = None;
        for p in &pairs {
            // 只用**纯几何量**选那一对（A 缝 z=0.30 → B 缝 z=−0.30）：
            // 距离与角度约定无关，所以这条选择条件本身是可靠的。
            if (p.r_s - 0.4243).abs() < 1e-3
                && (p.d0 - 0.6997).abs() < 1e-3
                && (p.r_r - 0.4920).abs() < 1e-3 {
                best = Some(*p);
            }
        }
        let p = best.expect("没找到交错双墙的那一对");
        println!("r_s={:.4} d0={:.4} r_r={:.4}", p.r_s, p.d0, p.r_r);
        println!("角: th_s1={:.1}° th_a1={:.1}° th_b2={:.1}° th_r2={:.1}°",
                 p.th_s1.to_degrees(), p.th_a1.to_degrees(),
                 p.th_b2.to_degrees(), p.th_r2.to_degrees());
        // 距离是纯几何量，与角度约定无关 ⇒ 这条最稳
        assert!((p.r_s - 0.4243).abs() < 1e-3, "r_s={}", p.r_s);
        assert!((p.d0 - 0.6997).abs() < 1e-3, "d0={}", p.d0);
        assert!((p.r_r - 0.492).abs() < 1e-3, "r_r={}", p.r_r);
        assert!((p.nu - 2.0 / 3.0).abs() < 1e-9, "nu={}", p.nu);
        // 局部楔模型下这条厚壁对**不成立**（薄壁的直线段 A→B 会穿过 A 自己的材料），
        // 必须被如实标出，而不是夹到扇区边界硬算。
        assert!(!p.valid, "厚壁的交错缝对应当被标为几何不成立");
        // 不成立的对允许角越界（越界本身就是"不成立"的判据）⇒ 只要求数值有限
        for (nm, v) in [("th_s1", p.th_s1), ("th_a1", p.th_a1),
                        ("th_b2", p.th_b2), ("th_r2", p.th_r2)] {
            assert!(v.is_finite(), "{} 必须是有限值", nm);
        }
        assert!((p.nu - 2.0 / 3.0).abs() < 1e-9, "nu={}", p.nu);
    }

    /// **零厚度双屏**（`geo/slit2d/sheets.obj`）才是二重积分的可用域：
    /// 所有平行棱对都必须 `valid`（薄壁时直线段不会被自己的材料挡住），
    /// 且四个角都落在自由扇区 `[0, θ_w]` 内（薄屏 `θ_w = 2π`）。
    #[test]
    #[ignore = "需要外部数据集 geo/slit2d/sheets.obj（设置 RART_DATA_DIR）"]
    fn zero_thickness_sheets_are_valid() {
        let m = crate::geom::obj::load_obj(&crate::data_path!("geo/slit2d/sheets.obj")).unwrap();
        let ed = crate::geom::edges::extract_edges(&m, 20.0);
        let pairs = parallel_pairs(&m, &ed, [-0.30, 0.0, 0.0], [0.75, 0.0, 0.0], 1e-3);
        assert!(!pairs.is_empty(), "没找到任何平行棱对");
        let n_valid = pairs.iter().filter(|p| p.valid).count();
        println!("零厚度双屏：{} 对，valid {} 对", pairs.len(), n_valid);
        assert_eq!(n_valid, pairs.len(), "零厚度屏不该有被自遮挡的平行棱对");
        let tw = 2.0 * std::f64::consts::PI;
        for p in &pairs {
            for v in [p.th_s1, p.th_a1, p.th_b2, p.th_r2] {
                assert!(v >= 0.0 && v <= tw + 1e-6, "角越界 {:.1}°", v.to_degrees());
            }
        }
    }
}
