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
    for k in 0..grid.dims[2] {
        for j in 0..grid.dims[1] {
            for i in 0..grid.dims[0] {
                let p = grid.center(i, j, k);
                let mut crossings = 0usize;
                for t in 0..mesh.num_triangles() {
                    if let Some(hit) = ray_triangle(p, dir, mesh.tri_vertices(t)) {
                        if hit > 0.0 { crossings += 1 }
                    }
                }
                out[grid.index(i, j, k)] = crossings % 2 == 1;
            }
        }
    }
    out
}

/// Möller–Trumbore 求交（双向）。返回参数 `t`，`None` 表示不相交。
///
/// 用双向（不裁剪 `t`）的原因：parity 只关心**交点个数**，
/// 而射线方向是格心指向外，`t > 0` 与 `t < 0` 的区分由调用方做。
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
pub fn ray_triangle_with(origin: [f32; 3], dir: [f32; 3], tri: [[f32; 3]; 3]) -> Option<f32> {
    match ray_triangle(origin, dir, tri) {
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
