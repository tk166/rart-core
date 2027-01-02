//! 体素化：内外判定 + 矩形合并。
//!
//! # REF01 的结论（实测）
//!
//! | 方法 | 5 类形状的体积/面积误差 | 与分辨率的关系 |
//! |---|---|---|
//! | **parity-count + 多方向投票**（Nooruddin & Turk 2003）| **+0.0%** | **无关** |
//! | 手工泛洪加厚（`voxelize_room.py`）| 15.6%–44% | 强相关 |
//!
//! ⇒ 默认实现是 [`ParityVote`]，泛洪法降级为对照实现。
//!
//! # 为什么 parity 投票与分辨率无关
//!
//! 单方向 parity 在「射线恰好穿过边/顶点」时会翻转错。
//! 从 3 个（或更多）方向各投一次，取**多数**，偶然翻转被投票吃掉。
//!
//! # 共享边与顶点（审计 17，2027-01-01）
//!
//! 严格重心边界（`u∈[0,1] ∧ v≥0 ∧ u+v≤1`）在**共享边/顶点**上有数值风险：
//! 相邻两个三角形各自带自己的舍入误差，可能**同时拒绝**同一条边上的一次命中
//! ⇒ parity 的交点数少 1（奇偶翻转）、ART 的近命中被漏掉。
//! `[实测]` 随机 3D 三角形对、射线瞄准共享边时，严格边界有 **15.9%** 的射线两侧全拒。
//!
//! 处理分两层，但**不靠一律放大容差**：
//! 1. 命中判定改用**重心坐标的浮点误差界**（[`ray_triangle_robust`]）：只容忍
//!    「落在边界上、符号已不可分辨」的超出量；误差界本身过大（掠射/病态）时
//!    退回严格判定，不把明显打偏的射线算成命中。
//! 2. parity 的**交点计数按距离去重**（[`count_crossings`]）：同一表面点被相邻
//!    多个三角形同时接受时只算一次。
//!
//! [`ray_triangle`] 保持原有严格语义**不动**（公开 API，非 ART 调用者不受影响）。

use super::{Grid, Mesh};

/// 内外判定策略。
pub trait InsideTest {
    fn classify(&self, mesh: &Mesh, grid: &Grid) -> crate::Result<Vec<bool>>;
}

/// ★ **默认**：parity-count + 多方向投票。
pub struct ParityVote {
    /// 投票方向数（3 = +x/+y/+z；6 = 再加三个负方向）
    pub dirs: usize,
}

impl Default for ParityVote {
    fn default() -> Self { Self { dirs: 3 } }
}

impl InsideTest for ParityVote {
    fn classify(&self, mesh: &Mesh, grid: &Grid) -> crate::Result<Vec<bool>> {
        let dirs: [[f32; 3]; 6] = [
            [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0], [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0], [0.0, 0.0, -1.0],
        ];
        let n = self.dirs.clamp(1, 6);
        let mut votes = vec![0i32; grid.len()];

        for &d in dirs.iter().take(n) {
            let inside = parity_along(mesh, grid, d);
            for (i, v) in inside.iter().enumerate() {
                votes[i] += if *v { 1 } else { -1 };
            }
        }
        Ok(votes.iter().map(|&v| v > 0).collect())
    }
}

/// 沿单一方向做 parity 计数。
///
/// 对每个格心发一条射线，统计与网格的交点数；奇数 = 内部。
///
/// `[推断]` 复杂度 O(格数 × 三角形数)。对 CR4（5022 三角 / ~1e6 格）是 5e9 次
/// 三角形测试，太慢 ⇒ 生产实现必须加空间索引（BVH）。
/// 这一版先正确、后快（PLAN12 §7 的 M2 之后再优化）。
fn parity_along(mesh: &Mesh, grid: &Grid, dir: [f32; 3]) -> Vec<bool> {
    let mut out = vec![false; grid.len()];
    // 复用同一个缓冲，避免每条射线分配一次 Vec
    let mut hits: Vec<f32> = Vec::with_capacity(16);
    for k in 0..grid.dims[2] {
        for j in 0..grid.dims[1] {
            for i in 0..grid.dims[0] {
                let p = grid.center(i, j, k);
                let crossings = count_crossings(mesh, p, dir, &mut hits);
                out[grid.index(i, j, k)] = crossings % 2 == 1;
            }
        }
    }
    out
}

/// 单条射线的**去重**交点数（parity 用）。
///
/// 为什么必须去重：容差版求交（[`ray_triangle_robust`]）会让**共享边/顶点**上的
/// 同一次命中被相邻的多个三角形同时接受（一次真实穿越被数成 2、3…），奇偶翻转。
/// 这里按交点距离合并：`1e-6·max(1,|t|)`（`t`=10 m 处约 10 µm）远小于任何真实壁厚，
/// 只合并在数值上属于「同一个表面点」的接受。
///
/// ⚠️ 剩余限制：射线**相切**地擦过顶点时，几何上不穿越，去重后仍计 1 次。
/// 这类情形无解（交点本身退化），由 [`ParityVote`] 的多方向投票吸收。
fn count_crossings(mesh: &Mesh, origin: [f32; 3], dir: [f32; 3], hits: &mut Vec<f32>) -> usize {
    hits.clear();
    for t in 0..mesh.num_triangles() {
        if let Some(hit) = ray_triangle_robust(origin, dir, mesh.tri_vertices(t)) {
            if hit > 0.0 { hits.push(hit) }
        }
    }
    hits.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mut n = 0usize;
    let mut last = f32::NEG_INFINITY;
    for &t in hits.iter() {
        let tol = 1e-6 * t.abs().max(1.0);
        if t - last > tol {
            n += 1;
            last = t;
        }
    }
    n
}

/// Möller–Trumbore 求交（双向）。返回参数 `t`，`None` 表示不相交。
///
/// 用双向（不裁剪 `t`）的原因：parity 只关心**交点个数**，
/// 而射线方向是格心指向外，`t > 0` 与 `t < 0` 的区分由调用方做。
///
/// ⚠️ 这是**严格**边界版（`u∈[0,1] ∧ v≥0 ∧ u+v≤1`），保留原语义不动：
/// 它仍会被相邻三角形同时拒绝而漏掉共享边上的命中，新代码用 [`ray_triangle_robust`]。
pub fn ray_triangle(origin: [f32; 3], dir: [f32; 3], tri: [[f32; 3]; 3]) -> Option<f32> {
    const EPS: f32 = 1e-8;
    let [a, b, c] = tri;
    let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let h = cross(dir, e2);
    let det = dot(e1, h);
    if det.abs() < EPS { return None; }
    let inv = 1.0 / det;
    let s = [origin[0] - a[0], origin[1] - a[1], origin[2] - a[2]];
    let u = dot(s, h) * inv;
    if !(0.0..=1.0).contains(&u) { return None; }
    let q = cross(s, e1);
    let v = dot(dir, q) * inv;
    if v < 0.0 || u + v > 1.0 { return None; }
    Some(dot(e2, q) * inv)
}

/// 重心坐标误差界的放大系数（审计 17）。
///
/// 边界判定用**浮点误差界**而不是写死的 eps：同一个表面点，相邻三角形各自算出的
/// 重心坐标各带自己的舍入误差，严格边界会让两侧同时拒绝。
/// `k=8` 对 `ε·|s||h|/|det|` 的量级留出余量（`[实测]` 见 [`ray_triangle_robust`]）。
const BARY_ERR_K: f32 = 8.0;

/// 采信的误差界上限（重心坐标，无量纲）。
///
/// 误差界与 `1/|det|` 同阶：掠射（`det→0`）时它会大到没有意义。此时**不采信**，
/// 退回严格判定 —— 即只容忍「边界上不可分辨」的舍入，不把明显打偏的掠射算成命中。
const BARY_ERR_CAP: f32 = 1e-3;

/// **容差版** Möller–Trumbore（双向，`t` 语义与 [`ray_triangle`] 完全一致）。
///
/// 与 [`ray_triangle`] 的唯一区别：`u<0` / `u>1` / `v<0` / `u+v>1` 这四个「在外面」的
/// 判定，只有**超出量大于该量的浮点误差界**时才真的拒绝。判据写成平方形式（不新增
/// `sqrt`/除法）：`u = su/det`，于是
/// `u < -tol ⟺ u<0 ∧ su² > k²ε²|s|²|h|²`（`tol = kε|s||h|/|det|`）。
///
/// `[实测]` 随机 3D 三角形对（共享一条边）+ 瞄准该边的射线：严格边界
/// **15.9%/13.5%/17.9%**（边/顶点）的射线两侧全拒，本函数 **0%**；
/// 对「重心偏移 ≥1% 的明显打偏」误接受 **<0.01%**（`k=8`、`cap=1e-3`）。
pub fn ray_triangle_robust(origin: [f32; 3], dir: [f32; 3], tri: [[f32; 3]; 3]) -> Option<f32> {
    const EPS_DET: f32 = 1e-8;
    let [a, b, c] = tri;
    let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
    let h = cross(dir, e2);
    let det = dot(e1, h);
    if det.abs() < EPS_DET { return None; }
    let inv = 1.0 / det;
    let s = [origin[0] - a[0], origin[1] - a[1], origin[2] - a[2]];
    // u = su/det、v = dv/det；两者的误差界都与 |det| 成反比
    let su = dot(s, h);
    let u = su * inv;
    let q = cross(s, e1);
    let dv = dot(dir, q);
    let v = dv * inv;
    // 输入含 NaN（坏网格）时 `det.abs() < EPS` 拦不住，这里显式拒绝
    if !(u.is_finite() && v.is_finite()) { return None; }
    let k2 = BARY_ERR_K * BARY_ERR_K * f32::EPSILON * f32::EPSILON;
    let cap2 = BARY_ERR_CAP * BARY_ERR_CAP;
    let det2 = det * det;
    // (tol·|det|)²：u 轴与 v 轴各自的误差界平方
    let thr_u = k2 * dot(s, s) * dot(h, h);
    let thr_v = k2 * dot(dir, dir) * dot(q, q);
    // 只有误差界本身小于 cap 才采信（否则退回严格判定）
    let trusted_u = thr_u <= cap2 * det2;
    let trusted_v = thr_v <= cap2 * det2;
    if u < 0.0 && (!trusted_u || su * su > thr_u) { return None; }
    if u > 1.0 {
        let excess = su - det;
        if !trusted_u || excess * excess > thr_u { return None; }
    }
    if v < 0.0 && (!trusted_v || dv * dv > thr_v) { return None; }
    if u + v > 1.0 {
        // 第三重心坐标 1-u-v 的误差界是两者之和；平方形式留 √2 余量
        let excess = su + dv - det;
        let thr_w = 2.0 * (thr_u + thr_v);
        if !trusted_u || !trusted_v || excess * excess > thr_w { return None; }
    }
    Some(dot(e2, q) * inv)
}

#[inline]
pub fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

#[inline]
pub fn dot(a: [f32; 3], b: [f32; 3]) -> f32 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }

/// 供其他模块使用的别名（避免命名冲突时反复改导入）。
pub use cross as cross_stub;
pub use dot as dot_stub;

/// Möller–Trumbore，**只返回正向命中**（`t > 0`）。
///
/// 与 [`ray_triangle`] 的区别：那个是双向的（parity 计数用），
/// 这个是射线投射用（必须只算前方）。
///
/// `[审计 17]` 现在走容差版 [`ray_triangle_robust`]：**共享边/顶点上的命中不再被相邻
/// 三角形同时拒绝而漏掉**（最近命中不遗漏）。可见性语义（只接受 `t>0`）不变。
pub fn ray_triangle_with(origin: [f32; 3], dir: [f32; 3], tri: [[f32; 3]; 3]) -> Option<f32> {
    match ray_triangle_robust(origin, dir, tri) {
        Some(t) if t > 0.0 => Some(t),
        _ => None,
    }
}

/// 二维布尔格的矩形。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rect { pub x0: usize, pub y0: usize, pub x1: usize, pub y1: usize }

/// 把一层二维布尔格拆成不重叠矩形。
pub trait RectMerger {
    fn merge(&self, layer: &BoolGrid2D) -> Vec<Rect>;
}

/// 二维布尔格（按层）。
#[derive(Debug, Clone)]
pub struct BoolGrid2D { pub w: usize, pub h: usize, pub cells: Vec<bool> }

impl BoolGrid2D {
    pub fn get(&self, x: usize, y: usize) -> bool { self.cells[y * self.w + x] }
    pub fn count_true(&self) -> usize { self.cells.iter().filter(|&&b| b).count() }
}

/// ★ **默认**：贪心按行扩展再向下合并（REF01 的实现，实测 325× 压缩）。
pub struct GreedyRows;

impl RectMerger for GreedyRows {
    fn merge(&self, layer: &BoolGrid2D) -> Vec<Rect> {
        let mut used = vec![false; layer.w * layer.h];
        let mut out = Vec::new();
        for y in 0..layer.h {
            let mut x = 0;
            while x < layer.w {
                if !layer.get(x, y) || used[y * layer.w + x] { x += 1; continue }
                // 先向右扩
                let x0 = x;
                let mut x1 = x;
                while x1 + 1 < layer.w && layer.get(x1 + 1, y) && !used[y * layer.w + x1 + 1] {
                    x1 += 1;
                }
                // 再向下扩（整行都要可用）
                let mut y1 = y;
                'grow: while y1 + 1 < layer.h {
                    for xx in x0..=x1 {
                        if !layer.get(xx, y1 + 1) || used[(y1 + 1) * layer.w + xx] {
                            break 'grow;
                        }
                    }
                    y1 += 1;
                }
                for yy in y..=y1 {
                    for xx in x0..=x1 { used[yy * layer.w + xx] = true; }
                }
                out.push(Rect { x0, y0: y, x1, y1 });
                x = x1 + 1;
            }
        }
        out
    }
}

/// 对照：每格一个矩形（不合并）。
pub struct NoMerge;

impl RectMerger for NoMerge {
    fn merge(&self, layer: &BoolGrid2D) -> Vec<Rect> {
        let mut out = Vec::new();
        for y in 0..layer.h {
            for x in 0..layer.w {
                if layer.get(x, y) {
                    out.push(Rect { x0: x, y0: y, x1: x, y1: y });
                }
            }
        }
        out
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// 回归测试（审计 17：共享边/顶点）
// ─────────────────────────────────────────────────────────────────────────────
#[cfg(test)]
mod tests {
    use super::*;

    /// 由三角形列表造最小网格（每片一个 patch，材质全 0）。
    fn mesh_of(tris: &[[[f32; 3]; 3]], patches: &[u32]) -> Mesh {
        let mut vertices = Vec::new();
        let mut triangles = Vec::new();
        for t in tris {
            let base = (vertices.len() / 3) as u32;
            for v in t.iter() { vertices.extend_from_slice(v) }
            triangles.extend_from_slice(&[base, base + 1, base + 2]);
        }
        Mesh {
            vertices, triangles,
            patch_ids: patches.to_vec(),
            material_ids: vec![0u32; tris.len()],
        }
    }

    /// 确定性 LCG（测试不依赖外部随机源，也不引入 rand 依赖）。
    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13; self.0 ^= self.0 >> 7; self.0 ^= self.0 << 17; self.0
        }
        fn unit(&mut self) -> f32 { (self.next() >> 40) as f32 / (1u32 << 24) as f32 }
        fn range(&mut self, lo: f32, hi: f32) -> f32 { lo + (hi - lo) * self.unit() }
        fn vec3(&mut self, lo: f32, hi: f32) -> [f32; 3] {
            [self.range(lo, hi), self.range(lo, hi), self.range(lo, hi)]
        }
    }

    /// 严格口径的「命中」（= 本次改动前的 `ray_triangle_with`）。
    fn strict_hit(o: [f32; 3], d: [f32; 3], tri: [[f32; 3]; 3]) -> bool {
        ray_triangle(o, d, tri).map_or(false, |t| t > 0.0)
    }
    /// 容差口径的「命中」（= 现在的 `ray_triangle_with`）。
    fn robust_hit(o: [f32; 3], d: [f32; 3], tri: [[f32; 3]; 3]) -> bool {
        ray_triangle_with(o, d, tri).is_some()
    }
    fn unit_dir(from: [f32; 3], to: [f32; 3]) -> Option<[f32; 3]> {
        let d = [to[0] - from[0], to[1] - from[1], to[2] - from[2]];
        let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        if l > 1e-3 { Some([d[0] / l, d[1] / l, d[2] / l]) } else { None }
    }

    /// 边长 `side`、中心在原点的立方体（12 个三角形，面沿对角线剖分）。
    fn cube(side: f32) -> Vec<[[f32; 3]; 3]> {
        let h = side / 2.0;
        let c = [
            [-h, -h, -h], [h, -h, -h], [h, h, -h], [-h, h, -h],
            [-h, -h, h], [h, -h, h], [h, h, h], [-h, h, h],
        ];
        let quads = [
            [c[0], c[1], c[2], c[3]], [c[4], c[5], c[6], c[7]],
            [c[0], c[1], c[5], c[4]], [c[1], c[2], c[6], c[5]],
            [c[2], c[3], c[7], c[6]], [c[3], c[0], c[4], c[7]],
        ];
        let mut tris = Vec::new();
        for q in quads.iter() {
            tris.push([q[0], q[1], q[2]]);
            tris.push([q[0], q[2], q[3]]);
        }
        tris
    }

    /// **[审计 17] 共享边**：射线瞄准两三角形的公共边时，最近命中不得遗漏。
    ///
    /// 旧口径（严格重心边界）会让两侧同时拒绝：`[实测]` 20 000 条里约 16% 漏掉，
    /// 那不是「擦过」，而是一次真实命中被丢 ⇒ ART 记成逃逸。
    #[test]
    fn shared_edge_hits_are_not_missed() {
        let mut rng = Lcg(0x5eed_2027_0101_0001);
        let (mut n, mut strict_miss, mut robust_miss) = (0usize, 0usize, 0usize);
        for _ in 0..20_000 {
            let p0 = rng.vec3(-3.0, 3.0);
            let p1 = rng.vec3(-3.0, 3.0);
            let t1 = [p0, p1, rng.vec3(-3.0, 3.0)];
            let t2 = [p0, rng.vec3(-3.0, 3.0), p1]; // 与 t1 共用 p0–p1
            let tp = rng.range(0.05, 0.95);
            let m = [
                p0[0] + (p1[0] - p0[0]) * tp,
                p0[1] + (p1[1] - p0[1]) * tp,
                p0[2] + (p1[2] - p0[2]) * tp,
            ];
            let o = rng.vec3(-6.0, 6.0);
            let Some(dir) = unit_dir(o, m) else { continue };
            n += 1;
            if !strict_hit(o, dir, t1) && !strict_hit(o, dir, t2) { strict_miss += 1 }
            if !robust_hit(o, dir, t1) && !robust_hit(o, dir, t2) { robust_miss += 1 }
        }
        println!("瞄准共享边 {n} 条：严格边界全拒 {strict_miss}，容差版 {robust_miss}");
        assert!(strict_miss * 10 > n,
                "样例要能触发旧口径的漏命中（实测约 16%），实际 {strict_miss}/{n}");
        assert_eq!(robust_miss, 0, "共享边上的最近命中不得遗漏：{robust_miss}/{n}");
    }

    /// **[审计 17] 共享顶点**：射线瞄准立方体顶点时，最近命中不得遗漏。
    #[test]
    fn vertex_hits_are_not_missed() {
        // 非二进坐标 ⇒ 顶点处的重心坐标一定带舍入误差
        let side = 2.9987f32;
        let tris = cube(side);
        let h = side / 2.0;
        let corners = [
            [-h, -h, -h], [h, -h, -h], [h, h, -h], [-h, h, -h],
            [-h, -h, h], [h, -h, h], [h, h, h], [-h, h, h],
        ];
        let mut rng = Lcg(0xabcd_1234_5678_9f01);
        let (mut n, mut strict_miss, mut robust_miss) = (0usize, 0usize, 0usize);
        for _ in 0..4_000 {
            let corner = corners[(rng.range(0.0, 8.0) as usize).min(7)];
            let o = rng.vec3(-6.0, 6.0);
            let Some(dir) = unit_dir(o, corner) else { continue };
            n += 1;
            if !tris.iter().any(|t| strict_hit(o, dir, *t)) { strict_miss += 1 }
            if !tris.iter().any(|t| robust_hit(o, dir, *t)) { robust_miss += 1 }
        }
        println!("瞄准立方体顶点 {n} 条：严格边界漏 {strict_miss}，容差版 {robust_miss}");
        assert!(strict_miss > 0, "样例要能触发旧口径的顶点漏命中（实测 6%–18%）");
        assert_eq!(robust_miss, 0, "顶点上的最近命中不得遗漏：{robust_miss}/{n}");
    }

    /// **[审计 17] 奇偶计数去重**：同一次穿越被共享边两侧同时接受时只算一次。
    ///
    /// 不去重 ⇒ 一次穿越数成 2，parity 把体内判成体外（或反之）。
    #[test]
    fn parity_counts_shared_edge_once() {
        let a = [0.0f32, 0.0, 0.0];
        let b = [2.9987f32, 0.0, 0.0];
        let c = [2.9987f32, 1.7137, 0.0];
        let d = [0.0f32, 1.7137, 0.0];
        let mesh = mesh_of(&[[a, b, c], [a, c, d]], &[0, 1]);
        let mut buf: Vec<f32> = Vec::new();
        let mut strict_wrong = 0usize;
        for k in 1..8 {
            let tp = k as f32 / 8.0;
            let target = [
                a[0] + (c[0] - a[0]) * tp,
                a[1] + (c[1] - a[1]) * tp,
                a[2] + (c[2] - a[2]) * tp,
            ];
            // 从斜下方瞄准对角线上的一点 ⇒ 两个三角形各接受同一个交点
            let o = [target[0] + 0.0131, target[1] - 0.0077, target[2] - 3.0];
            let dir = unit_dir(o, target).unwrap();
            let accepted = (0..mesh.num_triangles())
                .filter(|&t| robust_hit(o, dir, mesh.tri_vertices(t)))
                .count();
            assert_eq!(accepted, 2, "tp={tp}：共享边应被两侧同时接受（去重才有意义）");
            assert_eq!(count_crossings(&mesh, o, dir, &mut buf), 1,
                       "tp={tp}：同一次穿越只能算 1 次");
            let strict_accepted = (0..mesh.num_triangles())
                .filter(|&t| strict_hit(o, dir, mesh.tri_vertices(t)))
                .count();
            if strict_accepted != 1 { strict_wrong += 1 }
        }
        assert!(strict_wrong > 0,
                "样例要能触发旧口径的奇偶错数（实测 2/7 处数成 0）");
    }

    /// 容差 + 去重**不得改变正常房间的内外判定**（实心立方体 8³ 格心）。
    #[test]
    fn parity_classifies_solid_cube() {
        let tris = cube(1.0);
        let mesh = mesh_of(&tris, &vec![0u32; tris.len()]);
        let grid = Grid { lo: [-1.0; 3], hi: [1.0; 3], dims: [8, 8, 8] };
        let inside = ParityVote::default().classify(&mesh, &grid).unwrap();
        let (mut wrong, mut n_in) = (0usize, 0usize);
        for k in 0..grid.dims[2] {
            for j in 0..grid.dims[1] {
                for i in 0..grid.dims[0] {
                    let c = grid.center(i, j, k);
                    let want = c[0].abs() < 0.5 && c[1].abs() < 0.5 && c[2].abs() < 0.5;
                    if want { n_in += 1 }
                    if inside[grid.index(i, j, k)] != want { wrong += 1 }
                }
            }
        }
        println!("实心立方体：体内格心 {n_in}/{}，错判 {wrong}", grid.len());
        assert_eq!(n_in, 64, "栅格摆位变了，样例前提失效");
        assert_eq!(wrong, 0, "parity 去重把正常房间判错了 {wrong} 个格心");
    }
}
