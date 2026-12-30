//! 采样器：**两种可配置的射线/表面采样策略**。
//!
//! # 为什么要有两种
//!
//! `[实测]` 自研 ART 与 raves 的核值差 **3%**，被近临界性放大成 8–49% 的 T60 差。
//! 那 3% 来自**采样序列不同**：我用余弦加权黄金螺旋，raves 用
//! `RayBundle.sample_sphere` 的 Fibonacci 球。
//!
//! ⇒ 提供两种实现，默认用 [`SamplerStyle::Raves`]（可与参考实现对拍），
//! 保留 [`SamplerStyle::GoldenSpiral`] 作为对照（它按**余弦加权**取样，
//! 理论上方差更小）。
//!
//! # ⚠️ 关键差异（逐行对照 `raves/src/utils/raytracing.py`）
//!
//! | 项 | raves（`sample_sphere`）| 我原来的 |
//! |---|---|---|
//! | 球面分布 | **均匀**（Fibonacci 球，`z = 1−2(i+0.5)/n_z`）| 余弦加权（`z = √(1−u)`）|
//! | 只取半球 | 先生成 **2n** 个点，再筛 `z ≥ 0` | 直接生成 n 个 |
//! | `phi` | `2π·((i/golden) % 1)`，`i` 用的是**未筛前**的下标 | `2π·((i·φ) % 1)` |
//! | 旋转到法向 | **Rodrigues 公式**（含反向的特例）| Gram-Schmidt 切向基 |
//! | 表面采样 | **旋转 3π/8 的 2D 格点** + 三角形内判定 | 黄金比例三角内插值 |
//!
//! ⚠️ **`phi` 用的是筛前的 `i`** —— 筛掉 z<0 后，`i` 序列**不连续**
//! （0,1,…,n−1 保留，因为 Fibonacci 球的前一半正好 z≥0）。
//! 所以实际是 `i = 0..n-1`，`phi` 却按 `i/golden` 算 —— 与"重新编号"不同！

/// 射线/表面采样策略。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SamplerStyle {
    /// **复刻 raves**（Fibonacci 球 + 3π/8 旋转格点）。
    ///
    /// 默认值：与参考实现逐项对拍时用它。
    #[default]
    Raves,
    /// 余弦加权黄金螺旋 + 黄金比例三角插值（方差更小，但与 raves 不同源）。
    GoldenSpiral,
    /// Interior area samples with the reference hemisphere directions.
    Interior,
}

impl SamplerStyle {
    /// 从字符串解析；未知值返回 `None`（**不猜**）。
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "interior" => Some(Self::Interior),
            "raves" => Some(Self::Raves),
            "golden" | "goldenspiral" => Some(Self::GoldenSpiral),
            _ => None,
        }
    }
    pub fn name(self) -> &'static str {
        match self { Self::Raves => "raves", Self::GoldenSpiral => "golden", Self::Interior => "interior" }
    }
}

/// ⚠️ 与 raves 的 `EPS_PARALLEL` / `EPS_EDGE` 同值（`raytracing.py:9,11`）。
const EPS_PARALLEL: f32 = 1e-5;
const EPS_EDGE: f32 = 1e-5;

/// Golden ratio（`scipy.constants.golden = 1.618033988749895`）。
const GOLDEN: f64 = 1.618_033_988_749_895;

// ─────────────────────────────────────────────────────────────
// 半球方向
// ─────────────────────────────────────────────────────────────

/// 生成半球方向，返回 `(方向, 与法向的余弦)`。
pub fn hemisphere(style: SamplerStyle, normal: [f32; 3], count: usize) -> Vec<([f32; 3], f32)> {
    match style {
        SamplerStyle::Raves | SamplerStyle::Interior => hemisphere_raves(normal, count),
        SamplerStyle::GoldenSpiral => hemisphere_golden(normal, count),
    }
}

/// **复刻 raves 的 `RayBundle.sample_sphere(hemisphere_only=True, north_pole=normal)`**。
///
/// ```python
/// n_z = 2 * n                      # 先生成 2n
/// i = arange(n_z)
/// z = 1 - 2*(i+0.5)/n_z
/// r = sqrt(max(0, 1 - z²))
/// phi = 2π * ((i/golden) % 1)
/// # 筛 z >= 0
/// directions = column_stack((r*cos(phi), r*sin(phi), z))
/// directions = directions @ R.T     # Rodrigues，+Z → normal
/// ```
fn hemisphere_raves(normal: [f32; 3], count: usize) -> Vec<([f32; 3], f32)> {
    let n = count.max(1);
    let nz = 2 * n; // 先生成 2n 个
    let mut dirs: Vec<[f32; 3]> = Vec::with_capacity(n);
    for i in 0..nz {
        let z = 1.0 - 2.0 * (i as f64 + 0.5) / nz as f64;
        if z < 0.0 { continue } // 只留 +Z 半球
        let r = (1.0 - z * z).max(0.0).sqrt();
        let phi = 2.0 * std::f64::consts::PI * ((i as f64 / GOLDEN) % 1.0);
        dirs.push([(r * phi.cos()) as f32, (r * phi.sin()) as f32, z as f32]);
    }
    // 旋转：+Z → normal（Rodrigues，含两个特例）
    rotate_to(dirs, normal)
}

/// 均匀立体角黄金螺旋半球采样（`PLAN23_1 C-P0-7`：修正旧版余弦采样再乘 cos 的双重余弦加权）。
///
/// 与 `hemisphere_raves` 一样按均匀立体角 `z = 1 - (i + 0.5)/n` 抽样（`pdf = 1/(2π)`），
/// 使下游对返回的 `cos θ` 求和并乘 `2π/N` 时精确积分 `∫ cos θ dΩ = π`（`E[cos θ] = 0.5`）。
fn hemisphere_golden(mut normal: [f32; 3], count: usize) -> Vec<([f32; 3], f32)> {
    let ln = (normal[0]*normal[0]+normal[1]*normal[1]+normal[2]*normal[2]).sqrt();
    if ln > 1e-12 { for c in normal.iter_mut() { *c /= ln } }
    let up = if normal[2].abs() < 0.9 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] };
    let t0 = cross(up, normal);
    let l0 = (t0[0]*t0[0]+t0[1]*t0[1]+t0[2]*t0[2]).sqrt().max(1e-12);
    let t = [t0[0]/l0, t0[1]/l0, t0[2]/l0];
    let b = cross(normal, t);
    let n = count.max(1);
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let z = (1.0 - (i as f64 + 0.5) / n as f64) as f32;
        let r = (1.0 - z * z).max(0.0).sqrt();
        let ang = 2.0 * std::f32::consts::PI * ((i as f64 * (1.0 / GOLDEN)) % 1.0) as f32;
        let d = [t[0]*r*ang.cos() + b[0]*r*ang.sin() + normal[0]*z,
                 t[1]*r*ang.cos() + b[1]*r*ang.sin() + normal[1]*z,
                 t[2]*r*ang.cos() + b[2]*r*ang.sin() + normal[2]*z];
        let ld = (d[0]*d[0]+d[1]*d[1]+d[2]*d[2]).sqrt().max(1e-12);
        let dn = [d[0]/ld, d[1]/ld, d[2]/ld];
        out.push((dn, dn[0]*normal[0] + dn[1]*normal[1] + dn[2]*normal[2]));
    }
    out
}

/// 把 [+Z 上的单位方向] 按 Rodrigues 公式旋转到 `north_pole`，并算出与北向的余弦。
///
/// 逐行对照 `raytracing.py:413-437`（含「已对齐」与「反向」两个特例）。
fn rotate_to(dirs: Vec<[f32; 3]>, north_pole: [f32; 3]) -> Vec<([f32; 3], f32)> {
    let np_len = (north_pole[0]*north_pole[0]+north_pole[1]*north_pole[1]
                  +north_pole[2]*north_pole[2]).sqrt();
    let n = if np_len > 1e-12 {
        [north_pole[0]/np_len, north_pole[1]/np_len, north_pole[2]/np_len]
    } else { [0.0, 0.0, 1.0] };
    let pos_z = [0.0f32, 0.0, 1.0];

    // 特例 1：已对齐 +Z
    if (n[0]-pos_z[0]).abs() < EPS_PARALLEL && (n[1]-pos_z[1]).abs() < EPS_PARALLEL
        && (n[2]-pos_z[2]).abs() < EPS_PARALLEL
    {
        return dirs.into_iter().map(|d| (d, d[2])).collect();
    }
    // 特例 2：反向 −Z ⇒ 沿 z 翻转
    //
    // ⚠️ `[实测]` 这里不能写 `(d, d[2])` —— `d[2]` 是**旧**值（翻转前）。
    // 必须翻转后重新算 `dir·normal`（此时 normal = [0,0,-1]，余弦 = −dz）。
    if (n[0]+pos_z[0]).abs() < EPS_PARALLEL && (n[1]+pos_z[1]).abs() < EPS_PARALLEL
        && (n[2]+pos_z[2]).abs() < EPS_PARALLEL
    {
        return dirs.into_iter().map(|mut d| {
            d[2] = -d[2];
            let cos = d[0]*n[0] + d[1]*n[1] + d[2]*n[2];
            (d, cos)
        }).collect();
    }
    // 一般情形：Rodrigues
    let c = pos_z[0]*n[0] + pos_z[1]*n[1] + pos_z[2]*n[2];
    let axis = cross(pos_z, n);
    let s = (axis[0]*axis[0]+axis[1]*axis[1]+axis[2]*axis[2]).sqrt();
    let (ax, ay, az) = (axis[0]/s, axis[1]/s, axis[2]/s);
    // K = [[0,-az,ay],[az,0,-ax],[-ay,ax,0]]
    let k = [[0.0f32, -az, ay], [az, 0.0, -ax], [-ay, ax, 0.0]];
    let k2 = mat_mul(k, k);
    // R = I + K·s + K²·(1−c)
    let mut r = [[0.0f32; 3]; 3];
    for i in 0..3 { for j in 0..3 {
        r[i][j] = (if i == j { 1.0 } else { 0.0 }) + k[i][j]*s + k2[i][j]*(1.0-c);
    }}
    dirs.into_iter()
        .map(|d| {
            let dd = [r[0][0]*d[0]+r[0][1]*d[1]+r[0][2]*d[2],
                      r[1][0]*d[0]+r[1][1]*d[1]+r[1][2]*d[2],
                      r[2][0]*d[0]+r[2][1]*d[1]+r[2][2]*d[2]];
            let cos = dd[0]*n[0] + dd[1]*n[1] + dd[2]*n[2];
            (dd, cos)
        })
        .collect()
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]
}
fn mat_mul(a: [[f32; 3]; 3], b: [[f32; 3]; 3]) -> [[f32; 3]; 3] {
    let mut o = [[0.0f32; 3]; 3];
    for i in 0..3 { for j in 0..3 {
        o[i][j] = (0..3).map(|k| a[i][k]*b[k][j]).sum();
    }}
    o
}

// ─────────────────────────────────────────────────────────────
// 表面采样
// ─────────────────────────────────────────────────────────────

/// 在一个三角形上采样，返回 3D 点。
pub fn sample_triangle(
    style: SamplerStyle,
    tri: [[f32; 3]; 3],
    normal: [f32; 3],
    points_per_sqm: f64,
) -> Vec<[f32; 3]> {
    match style {
        SamplerStyle::Raves => sample_triangle_raves(tri, normal, points_per_sqm),
        SamplerStyle::GoldenSpiral => sample_triangle_golden(tri, points_per_sqm, false),
        SamplerStyle::Interior => sample_triangle_golden(tri, points_per_sqm, true),
    }
}

/// **复刻 raves 的 `TriangleMesh.sample_triangle`**（`raytracing.py:121-201`）。
///
/// 步骤：
/// 1. `tangent1 = edge_1/|edge_1|`，绕法向**旋转 3π/8**
/// 2. `tangent2 = tangent1 × normal`
/// 3. 2D 格点（间距 `√(1/density)`），范围 `±max(|e1|,|e2|)`
/// 4. 三角形内判定（含 `EPS_EDGE` 容差）
/// 5. 无点落入时用**质心**
fn sample_triangle_raves(tri: [[f32; 3]; 3], normal: [f32; 3], density: f64) -> Vec<[f32; 3]> {
    let [v1, v2, v3] = tri;
    let e1 = [v2[0]-v1[0], v2[1]-v1[1], v2[2]-v1[2]];
    let e2 = [v3[0]-v1[0], v3[1]-v1[1], v3[2]-v1[2]];
    let e1_len = (e1[0]*e1[0]+e1[1]*e1[1]+e1[2]*e1[2]).sqrt();
    let e2_len = (e2[0]*e2[0]+e2[1]*e2[1]+e2[2]*e2[2]).sqrt();
    if e1_len < 1e-12 { return vec![v1] }
    let grid_extent = e1_len.max(e2_len);

    // tangent1 = e1/|e1|，绕 normal 旋转 3π/8
    let t1 = [e1[0]/e1_len, e1[1]/e1_len, e1[2]/e1_len];
    let theta = 3.0 * std::f32::consts::PI / 8.0;
    let (ct, st) = (theta.cos(), theta.sin());
    let ax = cross(normal, t1);
    let dn = normal[0]*t1[0] + normal[1]*t1[1] + normal[2]*t1[2];
    let tangent1 = [t1[0]*ct + ax[0]*st + normal[0]*dn*(1.0-ct),
                    t1[1]*ct + ax[1]*st + normal[1]*dn*(1.0-ct),
                    t1[2]*ct + ax[2]*st + normal[2]*dn*(1.0-ct)];
    let tangent2 = cross(tangent1, normal);

    // 2D 格点
    let spacing = (1.0 / density).sqrt() as f32;
    let n_side = (2.0 * grid_extent / spacing).ceil() as i32 + 2;
    // 三角形两条边在 (tangent1, tangent2) 坐标系里的坐标
    let dot = |a: [f32;3], b: [f32;3]| a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
    let e1_2d = [dot(tangent1, e1), dot(tangent2, e1)];
    let e2_2d = [dot(tangent1, e2), dot(tangent2, e2)];

    let mut pts: Vec<[f32; 3]> = Vec::new();
    for iy in -n_side..=n_side {
        for ix in -n_side..=n_side {
            let p = [ix as f32 * spacing, iy as f32 * spacing];
            // 2D cross 是标量：a0*b1 − a1*b0
            let c2 = |a: [f32;2], b: [f32;2]| a[0]*b[1] - a[1]*b[0];
            let s1 = c2([p[0]-e1_2d[0], p[1]-e1_2d[1]], [-e1_2d[0], -e1_2d[1]]);
            let s2 = c2([p[0]-e2_2d[0], p[1]-e2_2d[1]],
                        [e1_2d[0]-e2_2d[0], e1_2d[1]-e2_2d[1]]);
            let s3 = c2(p, e2_2d);
            let non_neg = s1 >= -EPS_EDGE && s2 >= -EPS_EDGE && s3 >= -EPS_EDGE;
            let non_pos = s1 <= EPS_EDGE && s2 <= EPS_EDGE && s3 <= EPS_EDGE;
            if non_neg || non_pos {
                pts.push([v1[0] + p[0]*tangent1[0] + p[1]*tangent2[0],
                          v1[1] + p[0]*tangent1[1] + p[1]*tangent2[1],
                          v1[2] + p[0]*tangent1[2] + p[1]*tangent2[2]]);
            }
        }
    }
    if pts.is_empty() {
        // 无点落入 ⇒ 质心
        pts.push([(v1[0]+v2[0]+v3[0])/3.0, (v1[1]+v2[1]+v3[1])/3.0, (v1[2]+v2[2]+v3[2])/3.0]);
    }
    pts
}

/// 黄金比例三角插值（我原来的实现）。
fn sample_triangle_golden(tri: [[f32; 3]; 3], density: f64, interior: bool) -> Vec<[f32; 3]> {
    let [a, b, c] = tri;
    let u_ = [b[0]-a[0], b[1]-a[1], b[2]-a[2]];
    let v_ = [c[0]-a[0], c[1]-a[1], c[2]-a[2]];
    let n = [
        u_[1]*v_[2]-u_[2]*v_[1], u_[2]*v_[0]-u_[0]*v_[2], u_[0]*v_[1]-u_[1]*v_[0],
    ];
    let area = 0.5 * (n[0]*n[0]+n[1]*n[1]+n[2]*n[2]).sqrt() as f64;
    let cnt = (area * density).round().max(1.0) as usize;
    let mut out = Vec::with_capacity(cnt);
    for s in 0..cnt {
        let u = (s as f64 + 0.5) / cnt as f64;
        let v = (s as f64 * (1.0 / GOLDEN)) % 1.0;
        // The reference lattice includes a vertex on every triangle. At room
        // corners this can launch rays through a neighbouring boundary at t=0.
        let (u, v) = if interior {
            if cnt == 1 {
                (1.0/3.0, 1.0/3.0)
            } else {
                let r = u.sqrt();
                let t = (v + 0.5).fract();
                (r * (1.0 - t), r * t)
            }
        } else if u + v > 1.0 { (1.0 - u, 1.0 - v) } else { (u, v) };
        let (u, v) = (u as f32, v as f32);
        out.push([a[0] + u*(b[0]-a[0]) + v*(c[0]-a[0]),
                  a[1] + u*(b[1]-a[1]) + v*(c[1]-a[1]),
                  a[2] + u*(b[2]-a[2]) + v*(c[2]-a[2])]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// raves 的 Fibonacci 半球：点数必须正好等于请求数，且全部 z≥0。
    #[test]
    fn raves_hemisphere_returns_exact_count() {
        for n in [1usize, 7, 64, 1000] {
            let d = hemisphere(SamplerStyle::Raves, [0.0, 0.0, 1.0], n);
            assert_eq!(d.len(), n, "n={n} 应返回 {n} 个方向");
        }
    }

    /// 法向 +Z 时，余弦必须等于 dz（无旋转）。
    #[test]
    fn raves_hemisphere_plus_z() {
        let d = hemisphere(SamplerStyle::Raves, [0.0, 0.0, 1.0], 32);
        for (dir, cos) in &d {
            assert!((dir[2] - *cos).abs() < 1e-6, "cos 应等于 dz");
            assert!(*cos >= -1e-6, "半球方向 dz 应 ≥0，实际 {cos}");
        }
    }

    /// 任意法向：余弦必须 = dir·normal，且 ≥0（半球）。
    #[test]
    fn raves_hemisphere_any_normal() {
        let normals = [[1.0f32,0.,0.], [0.,1.,0.], [0.,0.,-1.],
                       [0.577,0.577,0.577]];
        for nrm in normals {
            let d = hemisphere(SamplerStyle::Raves, nrm, 64);
            let ln = (nrm[0]*nrm[0]+nrm[1]*nrm[1]+nrm[2]*nrm[2]).sqrt();
            let u = [nrm[0]/ln, nrm[1]/ln, nrm[2]/ln];
            for (dir, cos) in &d {
                let dot = dir[0]*u[0]+dir[1]*u[1]+dir[2]*u[2];
                assert!((dot - cos).abs() < 1e-5, "cos 应等于 dir·normal（{cos} vs {dot}）");
                assert!(*cos >= -1e-5, "半球内余弦应 ≥0，实际 {cos}");
            }
        }
    }

    /// 两种采样器的方向**不能相同**（否则就不是两种策略了）。
    #[test]
    fn two_styles_differ() {
        let a = hemisphere(SamplerStyle::Raves, [0.0, 0.0, 1.0], 16);
        let b = hemisphere(SamplerStyle::GoldenSpiral, [0.0, 0.0, 1.0], 16);
        let same = a.iter().zip(&b).all(|(x, y)|
            (x.0[0]-y.0[0]).abs() < 1e-9 && (x.0[2]-y.0[2]).abs() < 1e-9);
        assert!(!same, "两种采样器不应给出相同方向");
    }

    /// `C-P0-7` 回归：两种半球采样器均应按均匀立体角抽样，`E[cos θ] = 0.5`（而非余弦双重加权的 2/3）。
    #[test]
    fn golden_hemisphere_mean_cosine_is_half() {
        for style in [SamplerStyle::Raves, SamplerStyle::GoldenSpiral] {
            let d = hemisphere(style, [0.0, 0.0, 1.0], 2048);
            let mean_cos: f64 = d.iter().map(|(_, c)| *c as f64).sum::<f64>() / d.len() as f64;
            assert!(
                (mean_cos - 0.5).abs() < 1e-3,
                "{style:?} 半球平均 cos 应为 0.5，实际 {mean_cos:.6}"
            );
        }
    }

    /// 三角采样：raves 风格的点必须都在三角形内（重心坐标 ≥ -ε）。
    #[test]
    fn raves_triangle_samples_are_inside() {
        let tri = [[0.0f32,0.,0.], [1.0,0.,0.], [0.0,1.,0.]];
        let nrm = [0.0f32, 0.0, 1.0];
        let pts = sample_triangle(SamplerStyle::Raves, tri, nrm, 100.0);
        assert!(!pts.is_empty());
        for p in &pts {
            let (x, y) = (p[0], p[1]);
            assert!(x >= -1e-4 && y >= -1e-4 && x + y <= 1.0 + 1e-4,
                    "点 ({x},{y}) 在三角形外");
            assert!(p[2].abs() < 1e-6, "点在 z=0 平面上");
        }
        println!("raves 三角采样：{} 个点", pts.len());
    }

    /// 极端密度下仍至少返回 1 个点（质心兜底）。
    #[test]
    fn raves_triangle_always_returns_something() {
        let tri = [[0.0f32,0.,0.], [0.001,0.,0.], [0.0,0.001,0.]]; // 极小三角
        let pts = sample_triangle(SamplerStyle::Raves, tri, [0.0,0.0,1.0], 0.001);
        assert!(!pts.is_empty(), "极小三角形也该返回质心");
    }

    #[test]
    fn interior_avoids_edges_and_preserves_directions() {
        let style = SamplerStyle::parse("interior").unwrap();
        let normal = [0., 0., 1.];
        assert_eq!(hemisphere(style, normal, 48), hemisphere(SamplerStyle::Raves, normal, 48));
        for density in [0.1, 200.] {
            let pts = sample_triangle(style, [[0.;3], [1.,0.,0.], [0.,1.,0.]], normal, density);
            assert_eq!(pts.len(), if density < 1. { 1 } else { 100 });
            assert!(pts.iter().all(|&[x,y,z]| x > 0. && y > 0. && x+y < 1. && z == 0.));
        }
    }
}
