//! **BVH 遮挡加速**（`PLAN18 §20` P0-3）。
//!
//! # 为什么要它
//!
//! `blocked()` 原来是线性扫描全部三角形：`[实测]` **4 ns/三角形** ⇒ 10 万面的房间
//! 单条射线 **0.4 ms**；而一阶衍射要为每条边做 2 次可见性检查。
//!
//! # 判据（`[实测]` 见测试）
//!
//! 1. **与暴力扫描逐位一致**——更快但错的加速结构毫无价值；
//! 2. 加速比随三角形数增长（对数级 vs 线性）。
//!
//! # 结构
//!
//! 中位数分割（按质心最长轴），叶子上限 4 个三角形。只用**保守 AABB**，不做 SAH
//! （我们的场景是房间级、三角形数万级，中位数已经够；SAH 是 2 倍以内的优化）。

use crate::geom::obj::MeshData;

pub type V3 = [f64; 3];

/// 节点 AABB 的入点参数（只用于决定遍历顺序，返回 `INFINITY` 表示不进）。
fn slab_dist(n: &Node, o: V3, inv: V3) -> f64 {
    let mut t0 = f64::NEG_INFINITY;
    for k in 0..3 {
        let a = (n.bmin[k] - o[k]) * inv[k];
        let b = (n.bmax[k] - o[k]) * inv[k];
        t0 = t0.max(a.min(b));
    }
    t0
}

#[derive(Debug, Clone)]
struct Node {
    bmin: V3,
    bmax: V3,
    /// 叶子：`count > 0` 时是 `tris[start..start+count]`
    start: u32,
    count: u32,
    /// 内部节点：左右子索引
    left: u32,
    right: u32,
}


/// 线段 `a + t·d`（`t ∈ [0,1]`）是否与（各轴外扩 `pad` 的）AABB 相交。
///
/// 标准 slab 法；`d` 的某分量为 0 时退化成区间包含判断（不能求倒数）。
fn seg_aabb(a: V3, d: V3, bmin: V3, bmax: V3, pad: f64) -> bool {
    let mut t0 = 0.0f64;
    let mut t1 = 1.0f64;
    for k in 0..3 {
        let lo = bmin[k] - pad;
        let hi = bmax[k] + pad;
        if d[k].abs() < 1e-18 {
            // 平行于该轴：起点必须已在范围内
            if a[k] < lo || a[k] > hi { return false }
        } else {
            let inv = 1.0 / d[k];
            let mut ta = (lo - a[k]) * inv;
            let mut tb = (hi - a[k]) * inv;
            if ta > tb { std::mem::swap(&mut ta, &mut tb) }
            t0 = t0.max(ta);
            t1 = t1.min(tb);
            if t0 > t1 { return false }
        }
    }
    true
}

/// 三角形索引 BVH。
#[derive(Debug, Clone, Default)]
pub struct Bvh {
    nodes: Vec<Node>,
    tris: Vec<u32>,
}

impl Bvh {
    pub fn is_empty(&self) -> bool { self.nodes.is_empty() }

    /// Traverse in near-first order while keeping the caller's exact intersection
    /// and exclusion rules. Rejected faces never shorten the search interval.
    /// Equal-distance hits are resolved by input order, as in a linear scan.
    #[cfg(feature = "room")]
    pub(crate) fn nearest_filtered(
        &self, origin: [f32; 3], direction: [f32; 3],
        mut hit: impl FnMut(usize) -> Option<f32>,
    ) -> Option<(usize, f32)> {
        if self.nodes.is_empty() { return None; }
        let o = origin.map(f64::from);
        let inv = direction.map(|x| 1.0 / f64::from(x));
        let entry = |id: u32| -> f64 {
            let node = &self.nodes[id as usize];
            let mut near = 0.0_f64;
            let mut far = f64::INFINITY;
            for k in 0..3 {
                let (lo, hi) = (node.bmin[k], node.bmax[k]);
                // A triangle test permits up to two slightly negative barycentric
                // weights. Also allow f32 rounding on translated meshes.
                let pad = (hi - lo) * 0.0021
                    + 16.0 * f64::from(f32::EPSILON) * (1.0 + lo.abs().max(hi.abs()).max(o[k].abs()));
                if direction[k] == 0.0 {
                    if o[k] < lo - pad || o[k] > hi + pad { return f64::INFINITY; }
                } else {
                    let a = (lo - pad - o[k]) * inv[k];
                    let b = (hi + pad - o[k]) * inv[k];
                    near = near.max(a.min(b));
                    far = far.min(a.max(b));
                    if near > far { return f64::INFINITY; }
                }
            }
            near
        };
        // Median splits on u32 face counts bound depth to 32. No per-ray allocation.
        let mut stack = [(0_u32, 0.0_f64); 34];
        let mut len = 1;
        let mut best = (usize::MAX, f32::INFINITY);
        while len != 0 {
            len -= 1;
            let (id, near) = stack[len];
            if near > f64::from(best.1) { continue; }
            let node = &self.nodes[id as usize];
            if node.count != 0 {
                for &face in &self.tris[node.start as usize..(node.start + node.count) as usize] {
                    let i = face as usize;
                    if let Some(t) = hit(i) {
                        if t.is_finite() && (t < best.1 || (t == best.1 && i < best.0)) {
                            best = (i, t);
                        }
                    }
                }
            } else {
                let mut a = (node.left, entry(node.left));
                let mut b = (node.right, entry(node.right));
                if a.1 < b.1 { std::mem::swap(&mut a, &mut b); }
                for item in [a, b] {
                    if item.1.is_finite() && item.1 <= f64::from(best.1) {
                        stack[len] = item;
                        len += 1;
                    }
                }
            }
        }
        (best.0 != usize::MAX).then_some(best)
    }
    pub fn node_count(&self) -> usize { self.nodes.len() }

    /// 由网格构建（三角形索引与 `mesh.faces` 对齐）。
    pub fn build(mesh: &MeshData) -> Self {
        let n = mesh.num_triangles();
        let mut tris: Vec<u32> = (0..n as u32).collect();
        // 每个三角形的质心与包围盒
        let mut cen: Vec<V3> = Vec::with_capacity(n);
        let mut bb: Vec<(V3, V3)> = Vec::with_capacity(n);
        for t in 0..n {
            let [a, b, c] = mesh.tri(t);
            cen.push([
                (a[0] + b[0] + c[0]) / 3.0,
                (a[1] + b[1] + c[1]) / 3.0,
                (a[2] + b[2] + c[2]) / 3.0,
            ]);
            bb.push((
                [a[0].min(b[0]).min(c[0]), a[1].min(b[1]).min(c[1]), a[2].min(b[2]).min(c[2])],
                [a[0].max(b[0]).max(c[0]), a[1].max(b[1]).max(c[1]), a[2].max(b[2]).max(c[2])],
            ));
        }
        let mut bvh = Bvh { nodes: Vec::new(), tris: Vec::new() };
        if n == 0 { return bvh }
        bvh.nodes.reserve(2 * n);
        bvh.build_rec(&mut tris, &cen, &bb, 0, n);
        bvh.tris = tris;
        bvh
    }

    fn build_rec(&mut self, tris: &mut Vec<u32>, cen: &[V3], bb: &[(V3, V3)], start: usize, count: usize) -> u32 {
        // 该区间所有三角形并集的 AABB
        let mut bmin = [f64::INFINITY; 3];
        let mut bmax = [f64::NEG_INFINITY; 3];
        for &t in &tris[start..start + count] {
            let (lo, hi) = bb[t as usize];
            for k in 0..3 {
                bmin[k] = bmin[k].min(lo[k]);
                bmax[k] = bmax[k].max(hi[k]);
            }
        }
        let id = self.nodes.len() as u32;
        self.nodes.push(Node { bmin, bmax, start: start as u32, count: count as u32, left: 0, right: 0 });
        if count <= 4 { return id }
        // 按最长轴的中位数分割
        let ext = [bmax[0] - bmin[0], bmax[1] - bmin[1], bmax[2] - bmin[2]];
        let axis = if ext[0] >= ext[1] && ext[0] >= ext[2] { 0 }
                   else if ext[1] >= ext[2] { 1 } else { 2 };
        let mut idx: Vec<u32> = tris[start..start + count].to_vec();
        idx.sort_by(|a, b| cen[*a as usize][axis].total_cmp(&cen[*b as usize][axis]));
        tris[start..start + count].copy_from_slice(&idx);
        let half = count / 2;
        let l = self.build_rec(tris, cen, bb, start, half);
        let r = self.build_rec(tris, cen, bb, start + half, count - half);
        self.nodes[id as usize].left = l;
        self.nodes[id as usize].right = r;
        self.nodes[id as usize].count = 0; // 变内部节点
        id
    }

    /// **线段邻近查询**（保守 broad phase）：返回所有"与线段 `a`–`b` 的距离可能 ≤ `pad`"的三角形。
    ///
    /// # 为什么需要（`EVAL13 §11`）
    ///
    /// `is_junction_at` 原来对**每个查询点**遍历全网格（`O(T)`，实测 **4.7 µs/次**）。
    /// 但衍射点 `q` **一定落在这条棱的线段上** ⇒ 能命中它的三角形必与线段邻近。
    /// 把"哪些三角形邻近这条棱"提到循环外算一次，窄相位代码完全不变。
    ///
    /// # 保守性（这是唯一正确的判据）
    ///
    /// 若某三角形能通过窄相位（`|d(q, 面)| ≤ pad` 且投影落在三角形内），则 `q` 到该三角形的距离 ≤ `pad`，
    /// 于是 `q` ∈ (三角形 AABB ⊕ pad)，而 `q` 又在**线段上** ⇒ 线段必与 (三角形 AABB ⊕ pad) 相交。
    /// 节点 AABB ⊇ 叶子三角形 AABB ⇒ 用节点 AABB 剪枝不会漏。
    /// ⇒ **返回集合一定是暴力扫描的父集**（`tests/` 里有逐三角形的父集判据）。
    pub fn segment_candidates(&self, mesh: &MeshData, a: V3, b: V3, pad: f64) -> Vec<u32> {
        let mut out = Vec::new();
        if self.nodes.is_empty() { return out }
        let d = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        // 退化线段（长度为 0）⇒ 按点处理，仍需能命中
        let mut stack = vec![0u32];
        let tri_bb = |t: usize| -> (V3, V3) {
            let [p, q, r] = mesh.tri(t);
            (
                [p[0].min(q[0]).min(r[0]), p[1].min(q[1]).min(r[1]), p[2].min(q[2]).min(r[2])],
                [p[0].max(q[0]).max(r[0]), p[1].max(q[1]).max(r[1]), p[2].max(q[2]).max(r[2])],
            )
        };
        while let Some(nid) = stack.pop() {
            let n = &self.nodes[nid as usize];
            if !seg_aabb(a, d, n.bmin, n.bmax, pad) { continue }
            if n.count > 0 {
                for &t in &self.tris[n.start as usize..(n.start + n.count) as usize] {
                    let (lo, hi) = tri_bb(t as usize);
                    if seg_aabb(a, d, lo, hi, pad) { out.push(t) }
                }
            } else {
                stack.push(n.left);
                stack.push(n.right);
            }
        }
        out.sort_unstable();
        out
    }

    /// 与 [`Self::any_hit`] 相同，但额外**排除** `exclude` 里列出的三角形。
    ///
    /// `[为什么需要]` 用**镜像法**算"反射后再衍射"时，镜像点在反射面另一侧，
    /// 镜像点→边缘的直线**必然穿过那个反射面** ⇒ 不排除就会被判"被遮挡"，
    /// 整条复合路径被丢掉（EVAL01 §18.8 踩过）。`exclude` 就是"这些面是反射面，
    /// 不是遮挡物"。
    pub fn any_hit_ex(
        &self, mesh: &MeshData, o: V3, d: V3, tmin: f64, tmax: f64,
        skip: Option<(usize, usize)>, exclude: &[u32],
    ) -> bool {
        if exclude.is_empty() {
            return self.any_hit(mesh, o, d, tmin, tmax, skip);
        }
        self.any_hit_pred(mesh, o, d, tmin, tmax, skip, |t| exclude.contains(&(t as u32)))
    }

    /// 按 O(1) 谓词 `is_excluded(tri_idx)` 排除三角形的 BVH 命中查询（避免对整连通体做线性 `contains`）。
    pub fn any_hit_pred<F: Fn(usize) -> bool>(
        &self, mesh: &MeshData, o: V3, d: V3, tmin: f64, tmax: f64,
        skip: Option<(usize, usize)>, is_excluded: F,
    ) -> bool {
        if self.nodes.is_empty() { return false }
        let inv = [1.0 / d[0], 1.0 / d[1], 1.0 / d[2]];
        let mut stack: Vec<u32> = Vec::with_capacity(64);
        stack.push(0);
        while let Some(ni) = stack.pop() {
            let nd = &self.nodes[ni as usize];
            if !slab(nd.bmin, nd.bmax, o, inv, tmin, tmax) { continue }
            if nd.count > 0 {
                for i in 0..nd.count {
                    let t = self.tris[(nd.start + i) as usize] as usize;
                    if let Some((a, b)) = skip { if t == a || t == b { continue } }
                    if is_excluded(t) { continue }
                    if let Some(hit) = ray_tri(o, d, mesh.tri(t), tmin) {
                        if hit <= tmax { return true }
                    }
                }
            } else {
                stack.push(nd.left);
                stack.push(nd.right);
            }
        }
        false
    }

    /// **最近交点**：返回 `(t, 三角索引)`，`t` 在 `(tmin, tmax]` 内；没有则 `None`。
    ///
    /// 与 `any_hit` 的区别：需要**距离与面号**（射线追踪要按面取材质、按路径长度计时）。
    /// 遍历时用已找到的 `t` 收缩 `tmax`（标准 BVH 早停剪枝）。
    pub fn nearest_hit(&self, mesh: &MeshData, o: V3, d: V3, tmin: f64, tmax: f64) -> Option<(f64, usize)> {
        if self.nodes.is_empty() { return None }
        let inv = [1.0 / d[0], 1.0 / d[1], 1.0 / d[2]];
        let mut best_t = tmax;
        let mut best: Option<usize> = None;
        let mut stack: Vec<u32> = Vec::with_capacity(64);
        stack.push(0);
        while let Some(ni) = stack.pop() {
            let nd = &self.nodes[ni as usize];
            if !slab(nd.bmin, nd.bmax, o, inv, tmin, best_t) { continue }
            if nd.count > 0 {
                for i in 0..nd.count {
                    let t = self.tris[(nd.start + i) as usize] as usize;
                    if let Some(hit) = ray_tri(o, d, mesh.tri(t), tmin) {
                        if hit <= best_t {
                            best_t = hit;
                            best = Some(t);
                        }
                    }
                }
            } else {
                // 先压较远的子节点，后处理近的（贪心，配合 tmax 收缩）
                let (l, r) = (nd.left, nd.right);
                let dl = slab_dist(&self.nodes[l as usize], o, inv);
                let dr = slab_dist(&self.nodes[r as usize], o, inv);
                if dl <= dr { stack.push(r); stack.push(l) } else { stack.push(l); stack.push(r) }
            }
        }
        best.map(|t| (best_t, t))
    }

    /// **全部交点**：`(t, 三角索引)` 列表（按 t 升序）。
    ///
    /// `[用途]` 透射：一条直线穿过一块板会与**两个面**相交（进面 + 出面）。
    /// 只知道"最近交点"不够——必须知道"穿过了哪些面"，才能按**连通体**去重
    /// （一块板只施加一次透射损失，见 `crate::room::transmission`）。
    ///
    /// 与 `nearest_hit` 的区别：不做 `tmax` 收缩（否则后面的交点会被剪掉）。
    pub fn all_hits(&self, mesh: &MeshData, o: V3, d: V3, tmin: f64, tmax: f64) -> Vec<(f64, usize)> {
        let mut out = Vec::new();
        if self.nodes.is_empty() { return out }
        let inv = [1.0 / d[0], 1.0 / d[1], 1.0 / d[2]];
        let mut stack: Vec<u32> = Vec::with_capacity(64);
        stack.push(0);
        while let Some(ni) = stack.pop() {
            let nd = &self.nodes[ni as usize];
            if !slab(nd.bmin, nd.bmax, o, inv, tmin, tmax) { continue }
            if nd.count > 0 {
                for i in 0..nd.count {
                    let t = self.tris[(nd.start + i) as usize] as usize;
                    if let Some(hit) = ray_tri(o, d, mesh.tri(t), tmin) {
                        if hit <= tmax { out.push((hit, t)) }
                    }
                }
            } else {
                stack.push(nd.left);
                stack.push(nd.right);
            }
        }
        out.sort_by(|a, b| a.0.total_cmp(&b.0));
        out
    }

    /// 射线是否**命中**区间 `(tmin, tmax]` 内的任何三角形。
    ///
    /// `skip` 里给的两个三角形索引会被跳过（用于"该边自己的面"）。
    pub fn any_hit(&self, mesh: &MeshData, o: V3, d: V3, tmin: f64, tmax: f64, skip: Option<(usize, usize)>) -> bool {
        if self.nodes.is_empty() { return false }
        let inv = [1.0 / d[0], 1.0 / d[1], 1.0 / d[2]];
        let mut stack: Vec<u32> = Vec::with_capacity(64);
        stack.push(0);
        while let Some(ni) = stack.pop() {
            let nd = &self.nodes[ni as usize];
            if !slab(nd.bmin, nd.bmax, o, inv, tmin, tmax) { continue }
            if nd.count > 0 {
                for i in 0..nd.count {
                    let t = self.tris[(nd.start + i) as usize] as usize;
                    if let Some((a, b)) = skip {
                        if t == a || t == b { continue }
                    }
                    if let Some(hit) = ray_tri(o, d, mesh.tri(t), tmin) {
                        if hit <= tmax { return true }
                    }
                }
            } else {
                stack.push(nd.left);
                stack.push(nd.right);
            }
        }
        false
    }
}

/// 射线与 AABB 的 slab 测试（`inv` 是方向分量的倒数，预先算好）。
fn slab(bmin: V3, bmax: V3, o: V3, inv: V3, tmin: f64, tmax: f64) -> bool {
    let mut t0 = tmin;
    let mut t1 = tmax;
    for k in 0..3 {
        let mut a = (bmin[k] - o[k]) * inv[k];
        let mut b = (bmax[k] - o[k]) * inv[k];
        if a > b { std::mem::swap(&mut a, &mut b) }
        // NaN（方向分量为 0 且原点在边界上）当作"可能相交"，保守处理
        if !a.is_nan() { t0 = t0.max(a) }
        if !b.is_nan() { t1 = t1.min(b) }
        if t0 > t1 { return false }
    }
    true
}

/// Möller–Trumbore（与 `edges.rs`/`early.rs` 同一实现）。
fn ray_tri(o: V3, d: V3, tri: [V3; 3], tmin: f64) -> Option<f64> {
    let sub = |a: V3, b: V3| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let cross = |a: V3, b: V3| {
        [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
    };
    let dot = |a: V3, b: V3| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let e1 = sub(tri[1], tri[0]);
    let e2 = sub(tri[2], tri[0]);
    let pv = cross(d, e2);
    let det = dot(e1, pv);
    if det.abs() < 1e-12 { return None }
    let inv = 1.0 / det;
    let tv = sub(o, tri[0]);
    let u = dot(tv, pv) * inv;
    if !(-1e-9..=1.0 + 1e-9).contains(&u) { return None }
    let qv = cross(tv, e1);
    let v = dot(d, qv) * inv;
    if v < -1e-9 || u + v > 1.0 + 1e-9 { return None }
    let t = dot(e2, qv) * inv;
    if t > tmin { Some(t) } else { None }
}

/// 带 BVH 的遮挡器：**建一次、查多次**。
///
/// `[用法]` 别在循环里 `Occluder::new(mesh)`——BVH 的价值就在于复用。
pub struct Occluder<'a> {
    pub mesh: &'a MeshData,
    pub bvh: Bvh,
}

impl<'a> Occluder<'a> {
    pub fn new(mesh: &'a MeshData) -> Self { Self { mesh, bvh: Bvh::build(mesh) } }
    /// 底层 BVH（给 `extract_edges_indexed` 预计算 junction 候选用，`EVAL13 §11`）。
    pub fn bvh(&self) -> &Bvh { &self.bvh }

    /// 线段 `p → q` 是否被挡（`skip` 用于排除相邻面）。
    /// 沿方向 `d`（单位向量）在 `(tmin, tmax)` 内是否有交点。
    ///
    /// 与 [`Self::blocked`] 的区别：这里显式给 `tmax`，用来**逐位复刻**
    /// `early::first_order` 原来的 `nearest_hit(..., d1 − tol)` 语义（换 BVH 时不许改行为）。
    /// 线段 `p → p+d·tmax` 与网格的**全部交点**（透射用）。
    pub fn all_hits(&self, p: V3, q: V3) -> Vec<(f64, usize)> {
        let d = [q[0] - p[0], q[1] - p[1], q[2] - p[2]];
        let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        if l < 1e-12 { return Vec::new() }
        let u = [d[0] / l, d[1] / l, d[2] / l];
        self.bvh.all_hits(self.mesh, p, u, 1e-6, l - 1e-6)
    }

    pub fn blocked_ray(&self, p: V3, d: V3, tmin: f64, tmax: f64, skip: Option<(usize, usize)>) -> bool {
        self.bvh.any_hit(self.mesh, p, d, tmin, tmax, skip)
    }

    /// 线段 `p → q` 是否被挡，**排除** `exclude` 里的三角形（反射面不作遮挡物）。
    pub fn blocked_excluding(&self, p: V3, q: V3, skip: Option<(usize, usize)>, exclude: &[u32]) -> bool {
        let d = [q[0] - p[0], q[1] - p[1], q[2] - p[2]];
        let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        if len < 1e-12 { return false }
        let dn = [d[0] / len, d[1] / len, d[2] / len];
        self.bvh.any_hit_ex(self.mesh, p, dn, 1e-6, len - 1e-6, skip, exclude)
    }

    /// 线段 `p → q` 是否被挡，按 O(1) 谓词排除三角形（供连通体/patch 自排除使用）。
    pub fn blocked_pred<F: Fn(usize) -> bool>(
        &self, p: V3, q: V3, skip: Option<(usize, usize)>, is_excluded: F,
    ) -> bool {
        let d = [q[0] - p[0], q[1] - p[1], q[2] - p[2]];
        let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        if len < 1e-12 { return false }
        let dn = [d[0] / len, d[1] / len, d[2] / len];
        self.bvh.any_hit_pred(self.mesh, p, dn, 1e-6, len - 1e-6, skip, is_excluded)
    }

    pub fn blocked(&self, p: V3, q: V3, skip: Option<(usize, usize)>) -> bool {
        let d = [q[0] - p[0], q[1] - p[1], q[2] - p[2]];
        let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        if len < 1e-12 { return false }
        let dn = [d[0] / len, d[1] / len, d[2] / len];
        self.bvh.any_hit(self.mesh, p, dn, 1e-6, len - 1e-6, skip)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 造一个 `n` 块三角形"乱墙"（位置确定但排布不规则，保证树不是退化链）。
    fn wall(n: usize) -> MeshData {
        let mut m = MeshData::default();
        let mut s = 12345u64;
        let mut rnd = || {
            s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
            (s.wrapping_mul(0x2545F4914F6CDD1D) >> 11) as f64 / (1u64 << 53) as f64
        };
        for _ in 0..n {
            let b = m.verts.len() as u32;
            let (x, y, z) = (rnd() * 8.0 - 4.0, rnd() * 8.0 - 4.0, rnd() * 4.0 - 2.0);
            m.verts.push([x, y, z]);
            m.verts.push([x + 0.3, y, z]);
            m.verts.push([x, y + 0.3, z + 0.1]);
            m.faces.push([b, b + 1, b + 2]);
            m.mats.push("s".into());
            m.patches.push(0);
        }
        m
    }

    /// 暴力扫描（oracle）。
    fn brute(mesh: &MeshData, p: V3, q: V3, skip: Option<(usize, usize)>) -> bool {
        let d = [q[0] - p[0], q[1] - p[1], q[2] - p[2]];
        let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        if len < 1e-12 { return false }
        let dn = [d[0] / len, d[1] / len, d[2] / len];
        for t in 0..mesh.num_triangles() {
            if let Some((a, b)) = skip { if t == a || t == b { continue } }
            if let Some(hit) = ray_tri(p, dn, mesh.tri(t), 1e-6) {
                if hit <= len - 1e-6 { return true }
            }
        }
        false
    }

    /// **判据 1（核心）**：BVH 与暴力扫描必须**逐条射线一致**。
    #[test]
    fn bvh_matches_brute_force() {
        for n_tri in [1usize, 5, 50, 500, 2000] {
            let m = wall(n_tri);
            let occ = Occluder::new(&m);
            let mut s = 999u64;
            let mut rnd = || {
                s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
                (s.wrapping_mul(0x2545F4914F6CDD1D) >> 11) as f64 / (1u64 << 53) as f64
            };
            let mut hits = 0;
            let mut mism = 0;
            for i in 0..400 {
                // ⚠️ `[踩过]` 全用随机射线时，`n=1` 那块小三角形几乎打不中（命中 0），
                // "空转守卫"当场报错——判据没有分辨力。所以**一半射线故意穿过三角形质心**。
                let (p, q) = if i % 2 == 0 {
                    let t = (rnd() * n_tri as f64) as usize % n_tri.max(1);
                    let c = {
                        let [a, b, cc] = m.tri(t.min(m.num_triangles() - 1));
                        [(a[0] + b[0] + cc[0]) / 3.0, (a[1] + b[1] + cc[1]) / 3.0, (a[2] + b[2] + cc[2]) / 3.0]
                    };
                    ([c[0], c[1], c[2] + 3.0], [c[0], c[1], c[2] - 3.0])
                } else {
                    ([rnd() * 12.0 - 6.0, rnd() * 12.0 - 6.0, rnd() * 12.0 - 6.0],
                     [rnd() * 12.0 - 6.0, rnd() * 12.0 - 6.0, rnd() * 12.0 - 6.0])
                };
                let a = occ.blocked(p, q, None);
                let b = brute(&m, p, q, None);
                if a != b { mism += 1 }
                if b { hits += 1 }
            }
            println!("{:>5} 三角形（{} 节点）：400 条射线，命中 {hits}，**不一致 {mism}**",
                     n_tri, occ.bvh.node_count());
            assert_eq!(mism, 0, "{n_tri} 三角形下有 {mism} 条射线与暴力扫描不一致");
            assert!(hits > 0, "测试没有命中任何三角形，判据空转");
        }
    }

    /// **判据 2**：`skip` 语义必须与暴力扫描一致。
    #[test]
    fn bvh_respects_skip() {
        let m = wall(300);
        let occ = Occluder::new(&m);
        let mut s = 7u64;
        let mut rnd = || {
            s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
            (s.wrapping_mul(0x2545F4914F6CDD1D) >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut diff = 0;
        for _ in 0..200 {
            let p = [rnd() * 12.0 - 6.0, rnd() * 12.0 - 6.0, rnd() * 12.0 - 6.0];
            let q = [rnd() * 12.0 - 6.0, rnd() * 12.0 - 6.0, rnd() * 12.0 - 6.0];
            let skip = Some((3usize, 7usize));
            if occ.blocked(p, q, skip) != brute(&m, p, q, skip) { diff += 1 }
        }
        println!("带 skip 的 200 条射线：不一致 {diff}");
        assert_eq!(diff, 0);
    }
}
