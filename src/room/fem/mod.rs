//! 低频模态 FEM（PLAN17 N1）：体素 → 六面体网格 → 装配 → 广义特征值。
//!
//! # 为什么是六面体（hex8）而不是四面体
//!
//! 腔体本来就只有**体素掩码**（`crate::geom::voxel`）。把每个体素当成一个 hex8 单元，
//! 顶点落在体素角点上 ⇒ 相邻单元**天然共享整面**、无需四面体剖分、也不会出现
//! "表面不水密"的问题。代价是壁面成**阶梯状**（体素分辨率决定几何误差）——
//! 这正是 `PLAN17 §4` 的 N0 判据（三种体素下频率漂移 <1%）要量的东西。
//!
//! # 方程与离散
//!
//! 声压形式（`PLAN17 §2.1`）：
//!
//! ```text
//! K p + M ∂²p/∂t² = 0,   K = ∫ ∇N·∇N dV,   M = (1/c²) ∫ N N dV
//! 刚性壁 = 自然边界条件（∂p/∂n = 0），**不需要**加约束。
//! ```
//!
//! **集中质量**（lumped）：三线性基下 `∫N_i dV = V_e/8`（精确），故
//! `m_i = Σ_e V_e / (8 c²)`。这带来两个好处：
//!
//! 1. `M` 是对角阵 ⇒ 广义问题可化成**标准对称**问题（见下），于是能复用
//!    现有的对称 ARPACK（`dsaupd`/`dseupd`）+ SuperLU——ARPACK 的广义接口
//!    （`dseupd` 没有 B 矩阵参数）根本不需要碰；
//! 2. 集中质量不会出现一致质量矩阵那种"负质量"与高频虚假模态。
//!
//! 将 `x = M^{-1/2} y`、`S = diag(1/√m_i)` 代入得
//!
//! ```text
//! (S K S) y = ω² y      ← 实对称、正定（钉住一个节点消掉常数零模态）
//! ```
//!
//! # 求解器
//!
//! `dsaupd`（对称、`BMAT='I'`、`MODE=3` shift-invert），`σ < 0` 取在**最低物理模态之下**
//! （因为 `A` 半正定、`λ ≥ 0`，取 `σ<0` 保证 `A − σI` 正定、且 `1/(λ−σ)` 全为正，
//! `WHICH='LM'` 就等于"最小的几个 λ"）。

pub mod damping;
pub mod resonator;

#[cfg(feature = "native-solvers")]
use std::os::raw::{c_char, c_double, c_int, c_long, c_void};

// 共用 `modart::arpack::ARPACK_LOCK`（唯一全局互斥锁，PLAN23_1 C-P0-2）。

// ─────────────────────────────────────────────────────────────
// 网格
// ─────────────────────────────────────────────────────────────

/// 六面体（brick）网格：节点落在体素角点上。
///
/// 节点编号为**稠密网格**顺序（`i + (nx+1)*(j + (ny+1)*k)`），只在最终装配时
/// 压缩成"被至少一个活跃体素用到"的节点。这样 `active` 里任意形状（含多个
/// 不连通空腔）都能用。
#[derive(Debug, Clone)]
pub struct BrickMesh {
    pub dims: [usize; 3],
    pub origin: [f64; 3],
    /// **各向异性**体素尺寸（m）。各向同性时三项相等。
    ///
    /// 为什么要允许各向异性：轴对齐房间（CR2 / 房间一）只要让**墙落在格面上**，
    /// 几何就是精确的（无阶梯）。立方体素几乎不可能同时整除 8.4 / 6.7 / 3.0
    /// （`[实测]` CR2 用 h=0.25 时体积 152.44 vs 官方 147.87，+3.1%，跨分辨率
    /// 频率漂移 1.45% —— 那是几何误差不是色散误差）。
    pub h: [f64; 3],
    /// 每个体素是否活跃（长度 = nx·ny·nz）
    pub active: Vec<bool>,
}

impl BrickMesh {
    pub fn from_mask(dims: [usize; 3], origin: [f64; 3], h: [f64; 3], active: Vec<bool>) -> Self {
        assert_eq!(active.len(), dims[0] * dims[1] * dims[2], "体素掩码长度与 dims 不符");
        Self { dims, origin, h, active }
    }

    /// 解析矩形盒子：**按整数分割**构造，保证 `size` 被精确铺满（`h = size/n`）。
    ///
    /// ⚠️ 别用 `box_room(size, h)` 做解析对拍：`round(5.0/0.15) = 33` ⇒ 实际盒子变成
    /// 4.95 m，量出来的"误差"是**几何变了**，不是离散误差（实测这一项能把 0.1%
    /// 的误差吹到 1.3%）。
    pub fn box_room_div(size: [f64; 3], dims: [usize; 3]) -> Self {
        let h = [size[0] / dims[0] as f64, size[1] / dims[1] as f64, size[2] / dims[2] as f64];
        Self { dims, origin: [0.0; 3], h, active: vec![true; dims[0]*dims[1]*dims[2]] }
    }

    /// 解析矩形盒子（用于与解析解对拍）：`dims` 个单元刚好铺满 `size`。
    pub fn box_room(size: [f64; 3], h: f64) -> Self {
        let dims = [
            (size[0] / h).round() as usize,
            (size[1] / h).round() as usize,
            (size[2] / h).round() as usize,
        ];
        let n = dims[0] * dims[1] * dims[2];
        Self { dims, origin: [0.0; 3], h: [h; 3], active: vec![true; n] }
    }

    /// 各向同性步长（各向异性时给最大值，仅用于打印/判据）
    pub fn h_iso(&self) -> f64 { self.h[0].max(self.h[1]).max(self.h[2]) }

    pub fn n_voxels(&self) -> usize { self.dims[0] * self.dims[1] * self.dims[2] }

    pub fn volume(&self) -> f64 {
        self.active.iter().filter(|&&a| a).count() as f64 * self.h[0] * self.h[1] * self.h[2]
    }

    fn dense_node(&self, i: usize, j: usize, k: usize) -> usize {
        i + (self.dims[0] + 1) * (j + (self.dims[1] + 1) * k)
    }

    fn dense_node_count(&self) -> usize {
        (self.dims[0] + 1) * (self.dims[1] + 1) * (self.dims[2] + 1)
    }

    pub fn node_pos(&self, dense: usize) -> [f64; 3] {
        let nx1 = self.dims[0] + 1;
        let ny1 = self.dims[1] + 1;
        let i = dense % nx1;
        let j = (dense / nx1) % ny1;
        let k = dense / (nx1 * ny1);
        [
            self.origin[0] + i as f64 * self.h[0],
            self.origin[1] + j as f64 * self.h[1],
            self.origin[2] + k as f64 * self.h[2],
        ]
    }

    /// 稠密节点 → 压缩节点编号（未被用到的节点为 `usize::MAX`）。
    pub fn compress_nodes(&self) -> (Vec<usize>, Vec<[f64; 3]>) {
        let n_dense = self.dense_node_count();
        let mut map = vec![usize::MAX; n_dense];
        let mut pos: Vec<[f64; 3]> = Vec::new();
        for k in 0..self.dims[2] {
            for j in 0..self.dims[1] {
                for i in 0..self.dims[0] {
                    if !self.voxel(i, j, k) { continue }
                    for (di, dj, dk) in HEX_CORNERS {
                        let d = self.dense_node(i + di, j + dj, k + dk);
                        if map[d] == usize::MAX {
                            map[d] = pos.len();
                            pos.push(self.node_pos(d));
                        }
                    }
                }
            }
        }
        (map, pos)
    }

    pub fn voxel(&self, i: usize, j: usize, k: usize) -> bool {
        if i >= self.dims[0] || j >= self.dims[1] || k >= self.dims[2] { return false }
        self.active[i + self.dims[0] * (j + self.dims[1] * k)]
    }

    /// 活跃体素的 8 个稠密节点编号（顺序见 `HEX_CORNERS`）。
    pub fn hex(&self, i: usize, j: usize, k: usize) -> [usize; 8] {
        let mut out = [0usize; 8];
        for (c, &(di, dj, dk)) in HEX_CORNERS.iter().enumerate() {
            out[c] = self.dense_node(i + di, j + dj, k + dk);
        }
        out
    }
}

/// hex8 角点顺序（教科书顺序：先 k=0 面逆时针，再 k=1 面同向）。
///
/// 1 4 5 8 是 `n×h` 方向宽度（`y`），2 3 6 7 是 `n+1,h-1`（与 trilinear 基一致）。
pub const HEX_CORNERS: [(usize, usize, usize); 8] = [
    (0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
    (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1),
];

// ─────────────────────────────────────────────────────────────
// 稀疏矩阵（f64）
// ─────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Default)]
pub struct CsrF64 {
    pub rows: usize,
    pub cols: usize,
    pub indptr: Vec<u32>,
    pub indices: Vec<u32>,
    pub data: Vec<f64>,
}

impl CsrF64 {
    pub fn nnz(&self) -> usize { self.data.len() }

    pub fn row(&self, r: usize) -> (&[u32], &[f64]) {
        let a = self.indptr[r] as usize;
        let b = self.indptr[r + 1] as usize;
        (&self.indices[a..b], &self.data[a..b])
    }

    pub fn spmv(&self, x: &[f64]) -> Vec<f64> {
        let mut y = vec![0.0; self.rows];
        for r in 0..self.rows {
            let (idx, val) = self.row(r);
            let mut s = 0.0;
            for (c, v) in idx.iter().zip(val) { s += v * x[*c as usize] }
            y[r] = s;
        }
        y
    }

    /// 从三元组（允许重复）装配 CSR，行内按列升序。
    pub fn from_triplets(n: usize, triplets: &[(u32, u32, f64)]) -> Self {
        let mut indptr = vec![0u32; n + 1];
        for &(r, _, _) in triplets { indptr[r as usize + 1] += 1 }
        for r in 0..n { indptr[r + 1] += indptr[r] }
        let nnz = indptr[n] as usize;
        let mut pos = indptr.clone();
        let mut indices = vec![0u32; nnz];
        let mut data = vec![0.0f64; nnz];
        for &(r, c, v) in triplets {
            let p = pos[r as usize] as usize;
            indices[p] = c;
            data[p] = v;
            pos[r as usize] += 1;
        }
        // 行内排序 + 合并重复列
        let mut out = CsrF64 { rows: n, cols: n, indptr: vec![0; n + 1], indices: vec![], data: vec![] };
        for r in 0..n {
            let (a, b) = (indptr[r] as usize, indptr[r + 1] as usize);
            let mut pairs: Vec<(u32, f64)> = (a..b).map(|p| (indices[p], data[p])).collect();
            pairs.sort_by_key(|&(c, _)| c);
            let mut last: Option<u32> = None;
            for (c, v) in pairs {
                if Some(c) == last {
                    *out.data.last_mut().unwrap() += v;
                } else {
                    out.indices.push(c);
                    out.data.push(v);
                    last = Some(c);
                }
            }
            out.indptr[r + 1] = out.indices.len() as u32;
        }
        out
    }
}

// ─────────────────────────────────────────────────────────────
// 装配
// ─────────────────────────────────────────────────────────────

/// 装配结果。
pub struct Assembled {
    /// `A = S K S`（对称正定；`pin=false` 时含常数零模态）
    pub a: CsrF64,
    /// 未缩放的刚度矩阵（色散反演要用它的 stencil）
    pub k: CsrF64,
    /// 集中质量，长度 = 节点数
    pub mass: Vec<f64>,
    /// 节点坐标（压缩后）
    pub nodes: Vec<[f64; 3]>,
    /// 被钉住的节点（压缩编号）与它的稠密编号用途：见 `pin_center_node`
    pub pinned: Option<usize>,
    /// 壁面面积（按体素界面累计）
    pub wall_area: f64,
    /// 壁面**格面**清单（4 角节点 + 面积 + 材质），供 N2 的 `ζ_n`
    pub wall_faces: Vec<damping::WallFace>,
    /// 活跃体素 → 8 个**压缩后**节点编号（`ζ_n` 的一致体积积分要用）
    pub hexes: Vec<[u32; 8]>,
    /// 网格步长（`hex8_mass` 要用）
    pub h: [f64; 3],
}

/// hex8 在一维方向上的形函数导数（ξ 取 Gauss 点 ±1/√3）。
const GP: f64 = 0.577_350_269_189_625_8; // 1/√3

/// 三线性 hex8 的局部刚度矩阵（单元尺寸 `h` 立方）。
///
/// 用 2×2×2 Gauss（对仿射六面体的 `∇N·∇N` 精确）。返回 8×8 行主序。
pub fn hex8_stiffness(h: [f64; 3]) -> [[f64; 8]; 8] {
    // 参考单元上形函数：N_c = (1/8)(1+ξ_c ξ)(1+η_c η)(1+ζ_c ζ)
    let sign = |c: usize| -> [f64; 3] {
        let (i, j, k) = HEX_CORNERS[c];
        [if i == 0 { -1.0 } else { 1.0 }, if j == 0 { -1.0 } else { 1.0 }, if k == 0 { -1.0 } else { 1.0 }]
    };
    let mut ke = [[0.0f64; 8]; 8];
    // 物理坐标到参考坐标的雅可比是 diag(hx/2, hy/2, hz/2)
    let scale = [2.0 / h[0], 2.0 / h[1], 2.0 / h[2]];
    for &gz in &[-GP, GP] {
        for &gy in &[-GP, GP] {
            for &gx in &[-GP, GP] {
                // dN/dξ, dN/dη, dN/dζ
                let mut dn = [[0.0f64; 3]; 8];
                for c in 0..8 {
                    let s = sign(c);
                    dn[c][0] = 0.125 * s[0] * (1.0 + s[1] * gy) * (1.0 + s[2] * gz);
                    dn[c][1] = 0.125 * s[1] * (1.0 + s[0] * gx) * (1.0 + s[2] * gz);
                    dn[c][2] = 0.125 * s[2] * (1.0 + s[0] * gx) * (1.0 + s[1] * gy);
                }
                // det(J) = (hx/2)(hy/2)(hz/2)
                let w = h[0] * 0.5 * h[1] * 0.5 * h[2] * 0.5;
                for i in 0..8 {
                    for j in 0..8 {
                        let mut s = 0.0;
                        for d in 0..3 { s += dn[i][d] * dn[j][d] * scale[d] * scale[d] }
                        ke[i][j] += s * w;
                    }
                }
            }
        }
    }
    ke
}

/// hex8 的**一致质量**单元矩阵 `∫N_a N_b dV`（2×2×2 Gauss，对被积函数精确）。
///
/// `[为什么需要]` 集中质量在**边界节点**上只有内部节点的一半质量 ⇒ 同样模态能量下
/// 边界振幅偏大 √2 ⇒ 壁面 `⟨|ψ|²⟩` 偏大一倍 ⇒ `ζ_n` 虚高（实测 T60 偏短 2.8×）。
/// 算 `ζ_n` 时分子（壁面）与分母（体积）必须用**同一套积分**，这个假象才会抵消。
pub fn hex8_mass(h: [f64; 3]) -> [[f64; 8]; 8] {
    let sign = |c: usize| -> [f64; 3] {
        let (i, j, k) = HEX_CORNERS[c];
        [if i == 0 { -1.0 } else { 1.0 }, if j == 0 { -1.0 } else { 1.0 }, if k == 0 { -1.0 } else { 1.0 }]
    };
    let mut me = [[0.0f64; 8]; 8];
    let w = h[0] * 0.5 * h[1] * 0.5 * h[2] * 0.5;
    for &gz in &[-GP, GP] { for &gy in &[-GP, GP] { for &gx in &[-GP, GP] {
        let mut n = [0.0f64; 8];
        for c in 0..8 {
            let s = sign(c);
            n[c] = 0.125 * (1.0 + s[0] * gx) * (1.0 + s[1] * gy) * (1.0 + s[2] * gz);
        }
        for a in 0..8 { for b in 0..8 { me[a][b] += n[a] * n[b] * w } }
    }}}
    me
}

/// 装配 `K`、集中质量 `M`，并做 `A = S K S`（不查材质）。
pub fn assemble(mesh: &BrickMesh, c: f64, pin: bool) -> Assembled {
    assemble_typed(mesh, c, pin, None)
}

/// 同上，并给壁面格面**标注材质**（`mat_of(面中心) -> 材质编号`，N2 的 `ζ_n` 要用）。
///
/// `pin` 仅为兼容保留：`room_modes` 一律传 `false`（钉节点会制造伪模态，见 `room_modes` 注释）。
pub fn assemble_typed(
    mesh: &BrickMesh, c: f64, pin: bool,
    mat_of: Option<&dyn Fn([f64; 3]) -> u16>,
) -> Assembled {
    let (map, nodes) = mesh.compress_nodes();
    let n = nodes.len();
    let ke = hex8_stiffness(mesh.h);
    let vol = mesh.h[0] * mesh.h[1] * mesh.h[2];

    let mut mass = vec![0.0f64; n];
    let mut kt: Vec<(u32, u32, f64)> = Vec::with_capacity(n * 27);
    let mut wall_area = 0.0;
    let mut wall_faces: Vec<damping::WallFace> = Vec::new();
    let mut hexes: Vec<[u32; 8]> = Vec::new();

    for k in 0..mesh.dims[2] {
        for j in 0..mesh.dims[1] {
            for i in 0..mesh.dims[0] {
                if !mesh.voxel(i, j, k) { continue }
                let dense = mesh.hex(i, j, k);
                let nodes8: Vec<usize> = dense.iter().map(|&d| map[d]).collect();
                hexes.push([0, 1, 2, 3, 4, 5, 6, 7].map(|q| nodes8[q] as u32));
                for a in 0..8 {
                    // 集中质量：∫N_a dV = V_e/8（三线性、立方单元精确）
                    mass[nodes8[a]] += vol / (8.0 * c * c);
                    for b in 0..8 {
                        let v = ke[a][b];
                        if v != 0.0 { kt.push((nodes8[a] as u32, nodes8[b] as u32, v)) }
                    }
                }
                // 壁面：朝向非活跃体素（或网格外）的 6 个界面
                for (corner, axis) in damping::HEX_FACES {
                    // 由面的 4 个角点判断它在哪一侧：对角节点的偏移决定轴向符号
                    let sign = {
                        let (di, dj, dk) = HEX_CORNERS[corner[0]];
                        match axis { 0 => di, 1 => dj, _ => dk }
                    };
                    let step: [i64; 3] = match axis {
                        0 => [if sign == 0 { -1 } else { 1 }, 0, 0],
                        1 => [0, if sign == 0 { -1 } else { 1 }, 0],
                        _ => [0, 0, if sign == 0 { -1 } else { 1 }],
                    };
                    let (ni, nj, nk) = (i as i64 + step[0], j as i64 + step[1], k as i64 + step[2]);
                    let outside = ni < 0 || nj < 0 || nk < 0
                        || ni >= mesh.dims[0] as i64 || nj >= mesh.dims[1] as i64
                        || nk >= mesh.dims[2] as i64;
                    if !outside && mesh.voxel(ni as usize, nj as usize, nk as usize) { continue }
                    let area = face_area(&mesh.h, axis);
                    wall_area += area;
                    let nodes4: [u32; 4] = [0, 1, 2, 3].map(|q| nodes8[corner[q]] as u32);
                    let mut cen = [0.0f64; 3];
                    for q in 0..4 {
                        let ps = nodes[nodes4[q] as usize];
                        for d in 0..3 { cen[d] += ps[d] * 0.25 }
                    }
                    let mat = mat_of.map_or(0u16, |f| f(cen));
                    wall_faces.push(damping::WallFace { nodes: nodes4, area, mat });
                }
            }
        }
    }

    let k_csr2 = CsrF64::from_triplets(n, &kt);

    // 钉住节点（消掉常数零模态；对非零模态的影响 ∝ 1/N，可忽略）
    let pinned = if pin { Some(pick_center_node(&nodes)) } else { None };

    // A = S K S，S = diag(1/√m)
    let s: Vec<f64> = mass.iter().map(|&m| 1.0 / m.sqrt()).collect();
    let mut at: Vec<(u32, u32, f64)> = Vec::with_capacity(k_csr2.nnz());
    for r in 0..n {
        let (idx, val) = k_csr2.row(r);
        for (c, v) in idx.iter().zip(val) {
            at.push((r as u32, *c, v * s[r] * s[*c as usize]));
        }
    }
    let mut a = CsrF64::from_triplets(n, &at);

    if let Some(p) = pinned {
        // 单位行 + 单位列（保持对称），右端为 0 ⇒ 该未知量恒为 0
        a = pin_node(&a, p);
    }

    Assembled { a, k: k_csr2, mass, nodes, pinned, wall_area, wall_faces, hexes, h: mesh.h }
}

/// 垂直于轴 `axis` 的格面面积。
fn face_area(h: &[f64; 3], axis: usize) -> f64 {
    match axis { 0 => h[1] * h[2], 1 => h[0] * h[2], _ => h[0] * h[1] }
}

/// 选最靠近网格包围盒中心的节点作为钉住点。
fn pick_center_node(nodes: &[[f64; 3]]) -> usize {
    let n = nodes.len() as f64;
    let mut c = [0.0f64; 3];
    for p in nodes { for d in 0..3 { c[d] += p[d] / n } }
    let mut best = (f64::INFINITY, 0usize);
    for (i, p) in nodes.iter().enumerate() {
        let d = (0..3).map(|k| (p[k] - c[k]).powi(2)).sum::<f64>();
        if d < best.0 { best = (d, i) }
    }
    best.1
}

/// 把一个节点钉住：该行改成单位行，该列清空。
fn pin_node(a: &CsrF64, p: usize) -> CsrF64 {
    let n = a.rows;
    let mut tt: Vec<(u32, u32, f64)> = Vec::new();
    for r in 0..n {
        let (idx, val) = a.row(r);
        if r == p {
            tt.push((p as u32, p as u32, 1.0));
            continue;
        }
        for (c, v) in idx.iter().zip(val) {
            if *c as usize == p { continue }
            tt.push((r as u32, *c, *v));
        }
    }
    CsrF64::from_triplets(n, &tt)
}

// ─────────────────────────────────────────────────────────────
// SuperLU（f64 入口）
// ─────────────────────────────────────────────────────────────

#[cfg(feature = "native-solvers")]
mod superlu_ffi {
    use super::*;
    extern "C" {
        pub fn sa_superlu_create(n: c_long, nnz: c_long,
                                 colptr: *const c_long, rowind: *const c_long,
                                 data: *const c_double, info: *mut c_int) -> *mut c_void;
        pub fn sa_superlu_solve(h: *mut c_void, n: c_long,
                                b: *const c_double, x: *mut c_double) -> c_int;
        pub fn sa_superlu_destroy(h: *mut c_void);
    }
}

/// `A − σI` 的稀疏 LU（f64）。与 `modart::SparseLuSuper` 同一份 C shim，
/// 只是不吃 f32 的 `Csr`（FEM 需要 f64：特征值判据是 0.5%）。
#[cfg(feature = "native-solvers")]
pub struct SuperLuF64 {
    handle: *mut c_void,
    n: usize,
}

#[cfg(feature = "native-solvers")]
unsafe impl Send for SuperLuF64 {}

#[cfg(feature = "native-solvers")]
impl SuperLuF64 {
    pub fn new(a: &CsrF64, sigma: f64) -> Result<Self, String> {
        let n = a.rows;
        // The shifted CSC may need one extra diagonal entry per column.
        // Validate before allocating or narrowing indices to Windows C long.
        if n == 0 || n != a.cols || n >= c_int::MAX as usize
            || a.nnz() > (c_long::MAX as usize).saturating_sub(n)
            || a.indptr.len() != n + 1 || a.indptr[0] != 0
            || a.indptr[n] as usize != a.nnz() || a.indices.len() != a.nnz()
            || a.indptr.windows(2).any(|p| p[0] > p[1])
            || a.indices.iter().any(|&col| col as usize >= n)
        {
            return Err("FEM CSR dimensions or indices invalid for native solver".into());
        }
        let (colptr, rowind, data) = to_csc_shifted(a, sigma);
        let mut info: c_int = 0;
        let h = unsafe {
            superlu_ffi::sa_superlu_create(
                n as c_long, rowind.len() as c_long,
                colptr.as_ptr(), rowind.as_ptr(), data.as_ptr(), &mut info,
            )
        };
        if h.is_null() { return Err(format!("sa_superlu_create 返回空句柄（info={info}）")) }
        if info != 0 {
            unsafe { superlu_ffi::sa_superlu_destroy(h) };
            return Err(format!("SuperLU 分解失败：info={info}"));
        }
        Ok(Self { handle: h, n })
    }

    pub fn solve(&self, b: &[f64]) -> Result<Vec<f64>, String> {
        if b.len() != self.n {
            return Err(format!("SuperLuF64::solve 输入长度 {} ≠ 矩阵阶数 {}", b.len(), self.n));
        }
        if b.iter().any(|v| !v.is_finite()) {
            return Err("SuperLuF64::solve 输入包含 NaN/Inf".into());
        }
        let mut x = vec![0.0f64; self.n];
        let rc = unsafe {
            superlu_ffi::sa_superlu_solve(self.handle, self.n as c_long, b.as_ptr(), x.as_mut_ptr())
        };
        if rc != 0 { return Err(format!("sa_superlu_solve 返回 {rc}")) }
        Ok(x)
    }
}

#[cfg(feature = "native-solvers")]
impl Drop for SuperLuF64 {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { superlu_ffi::sa_superlu_destroy(self.handle) };
            self.handle = std::ptr::null_mut();
        }
    }
}

/// CSR → CSC 并扣 σ（缺失对角补 `−σ`）。
#[cfg(feature = "native-solvers")]
fn to_csc_shifted(a: &CsrF64, sigma: f64) -> (Vec<c_long>, Vec<c_long>, Vec<f64>) {
    let n = a.rows;
    let mut col_count = vec![0i64; n];
    let mut has_diag = vec![false; n];
    for r in 0..n {
        let (idx, _) = a.row(r);
        for &c in idx {
            let c = c as usize;
            col_count[c] += 1;
            if c == r { has_diag[r] = true }
        }
    }
    for c in 0..n { if !has_diag[c] { col_count[c] += 1 } }
    let mut starts = vec![0 as c_long; n + 1];
    for c in 0..n { starts[c + 1] = starts[c] + col_count[c] as c_long }
    let nnz = *starts.last().unwrap() as usize;
    let mut rowind = vec![0 as c_long; nnz];
    let mut data = vec![0.0f64; nnz];
    let mut cursor: Vec<c_long> = starts[..n].to_vec();
    for c in 0..n {
        if !has_diag[c] {
            let p = cursor[c] as usize;
            rowind[p] = c as c_long;
            data[p] = -sigma;
            cursor[c] += 1;
        }
    }
    for r in 0..n {
        let (idx, val) = a.row(r);
        for (c, v) in idx.iter().zip(val) {
            let c = *c as usize;
            let p = cursor[c] as usize;
            rowind[p] = r as c_long;
            data[p] = v - if c == r { sigma } else { 0.0 };
            cursor[c] += 1;
        }
    }
    (starts, rowind, data)
}

// ─────────────────────────────────────────────────────────────
// 对称 ARPACK（shift-invert）
// ─────────────────────────────────────────────────────────────

#[cfg(feature = "native-solvers")]
#[allow(non_snake_case)]
mod arpack_ffi {
    use super::*;
    extern "C" {
        pub fn dsaupd_(
            ido: *mut c_int, bmat: *const c_char, n: *const c_int, which: *const c_char,
            nev: *const c_int, tol: *const f64, resid: *mut f64, ncv: *const c_int,
            v: *mut f64, ldv: *const c_int, iparam: *mut c_int, ipntr: *mut c_int,
            workd: *mut f64, workl: *mut f64, lworkl: *const c_int, info: *mut c_int,
            bmat_len: usize, which_len: usize,
        );
        /// ARPACK 3.9 的对称提取子程序签名（末尾附 gfortran 隐式字符长度 `(howmny_len=1, bmat_len=1, which_len=2)`）。
        pub fn dseupd_(
            rvec: *const c_int, howmny: *const c_char, select: *mut c_int,
            d: *mut f64, z: *mut f64, ldz: *const c_int, sigmar: *const f64,
            bmat: *const c_char, n: *const c_int, which: *const c_char,
            nev: *const c_int, tol: *const f64, resid: *mut f64, ncv: *const c_int,
            v: *mut f64, ldv: *const c_int, iparam: *mut c_int, ipntr: *mut c_int,
            workd: *mut f64, workl: *mut f64, lworkl: *const c_int, info: *mut c_int,
            howmny_len: usize, bmat_len: usize, which_len: usize,
        );
    }
}

/// 求 `A` 的最小 `nev` 个特征值（实对称、`A` 半正定）+ 特征向量。
///
/// 用 shift-invert：`σ` 应取在**最低物理模态之下**（本例传负值），
/// 于是 `A − σI` 正定、`1/(λ−σ)` 全正，`WHICH='LM'` 即"最小的 λ"。
#[cfg(feature = "native-solvers")]
pub fn smallest_eigenpairs(
    a: &CsrF64, sigma: f64, nev: usize, tol: f64,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    let n = a.rows;
    if nev == 0 || nev >= n { return Err(format!("nev={nev} 非法（n={n}）")) }
    let ncv = (3 * nev + 1).min(n).max(nev + 1);
    if ncv > n { return Err("ncv > n".into()) }

    let lu = SuperLuF64::new(a, sigma)?;

    let mut ido: c_int = 0;
    let mut info: c_int = 0;
    let bmat = b'I' as c_char;
    let which = [b'L' as c_char, b'M' as c_char]; // ARPACK 按 2 字符读，不需要 NUL
    let nn = n as c_int;
    let nev_i = nev as c_int;
    let ncv_i = ncv as c_int;
    // ⚠️ dseupd 要求 LDZ ≥ N（RVEC=1 时 Z 是 n×nev）；传 ncv 会让 BLAS 拿到
    // 非法的 leading dimension（实测：`cblas_dger parameter 10 invalid` 直接 abort）。
    let ldz = nn;
    let lworkl: c_int = (3 * ncv * ncv + 6 * ncv) as c_int;
    let mut iparam = vec![0 as c_int; 11];
    let mut ipntr = vec![0 as c_int; 14];
    let mut workd = vec![0.0f64; 3 * n + 10];
    let mut workl = vec![0.0f64; lworkl as usize];
    let mut resid = vec![1.0f64; n];
    let mut v = vec![0.0f64; n * ncv];
    let mut select = vec![0 as c_int; ncv];

    // iparam(1)=ishift, (3)=iter, (4)=nbx, (7)=mode, (11)=nev
    iparam[0] = 1;
    iparam[2] = 1000;
    iparam[3] = 1;
    iparam[6] = 3; // MODE=3：shift-invert
    let mut iters = 0;

    let _guard = crate::room::modart::arpack::ARPACK_LOCK.lock().map_err(|_| "ARPACK 锁中毒")?;
    while iters < 4000 {
        iters += 1;
        unsafe {
            arpack_ffi::dsaupd_(
                &mut ido, &bmat, &nn, which.as_ptr(), &nev_i, &tol, resid.as_mut_ptr(), &ncv_i,
                v.as_mut_ptr(), &nn, iparam.as_mut_ptr(), ipntr.as_mut_ptr(),
                workd.as_mut_ptr(), workl.as_mut_ptr(), &lworkl, &mut info,
                1, 2,
            )
        };
        if ido == -1 || ido == 1 {
            // y = OP * x，OP = (A − σI)^{-1}（BMAT='I'）
            let start = (ipntr[0] - 1) as usize;
            let out_start = (ipntr[1] - 1) as usize;
            let x = &workd[start..start + n];
            let y = lu.solve(x)?;
            workd[out_start..out_start + n].copy_from_slice(&y);
        } else if ido == 2 {
            // BMAT='I' 时 y = B x = x（正常不会走到，保险）
            let start = (ipntr[0] - 1) as usize;
            let out_start = (ipntr[1] - 1) as usize;
            let tmp = workd[start..start + n].to_vec();
            workd[out_start..out_start + n].copy_from_slice(&tmp);
        } else {
            break
        }
        if info != 0 && info != 1 {
            return Err(format!("dsaupd 返回 info={info}"));
        }
    }
    if info < 0 { return Err(format!("dsaupd 失败 info={info}")) }
    let nev_found = iparam[4] as c_int; // nconv
    if nev_found == 0 { return Err("ARPACK 未收敛出任何特征对（加迭代次数或放大 ncv）".into()) }
    let nev_use = nev_found.min(nev_i);

    let mut d = vec![0.0f64; ncv];
    let rvec = 1 as c_int;
    let howmny = b'A' as c_char;
    let sigmar = sigma;
    let mut z = vec![0.0f64; n * ncv];
    iparam[6] = 3;
    info = 0;
    unsafe {
        arpack_ffi::dseupd_(
            &rvec, &howmny, select.as_mut_ptr(), d.as_mut_ptr(), z.as_mut_ptr(), &ldz,
            &sigmar, &bmat, &nn, which.as_ptr(), &nev_i, &tol, resid.as_mut_ptr(), &ncv_i,
            v.as_mut_ptr(), &nn, iparam.as_mut_ptr(), ipntr.as_mut_ptr(),
            workd.as_mut_ptr(), workl.as_mut_ptr(), &lworkl, &mut info,
            1, 1, 2,
        )
    };
    if info != 0 { return Err(format!("dseupd 返回 info={info}")) }

    // 特征值是**原问题**的 λ = σ + 1/θ（ARPACK 已按 shift-invert 反算回 λ）
    let mut lam: Vec<f64> = d[..nev_use as usize].to_vec();
    // 升序 + 对应向量
    let mut order: Vec<usize> = (0..lam.len()).collect();
    order.sort_by(|&i, &j| lam[i].partial_cmp(&lam[j]).unwrap_or(std::cmp::Ordering::Equal));
    let lam_sorted: Vec<f64> = order.iter().map(|&i| lam[i]).collect();
    let mut vecs = Vec::with_capacity(nev_use as usize * n);
    for &i in &order {
        vecs.extend_from_slice(&z[i * n..(i + 1) * n]);
    }
    lam.clear();
    Ok((lam_sorted, vecs))
}

// ─────────────────────────────────────────────────────────────
// 高层：房间模态
// ─────────────────────────────────────────────────────────────

#[derive(Debug, Clone)]
pub struct Mode {
    /// 频率（Hz）：**色散反演后**（若启用），否则等于 `f_raw`
    pub f: f64,
    /// 离散特征值直接给出的频率（Hz）
    pub f_raw: f64,
    /// 振型（归一化到 max|ψ| = 1）
    pub shape: Vec<f64>,
}

#[derive(Debug, Clone)]
pub struct ModalBasis {
    pub modes: Vec<Mode>,
    pub nodes: Vec<[f64; 3]>,
    /// 集中质量（= M 对角，供 N2 算 ζ_n 与 N5 算归一化）
    pub mass: Vec<f64>,
    pub pinned: Option<usize>,
    pub wall_area: f64,
    /// 被 DC 判据丢掉的模态数（刚性壁应为 1，多于此说明有多个连通腔）
    pub dc_dropped: usize,
    /// 壁面格面（供 `damping::ModalBasis::damping` 算 `ζ_n`）
    pub wall_faces: Vec<damping::WallFace>,
    /// 体素 → 节点（一致积分）
    pub hexes: Vec<[u32; 8]>,
    /// 网格步长
    pub h: [f64; 3],
}

/// 求 `f < f_max` 的全部模态。
///
/// # 为什么**不**钉节点（重要）
///
/// 纯 Neumann 问题（刚性壁）的 `K` 有**常数零模态**。第一版为了消掉它，把
/// 一个节点（取质心附近）钉成 `p=0`——这是错的：`K·1 = 0` 意味着
/// `1 − e_p` 恰好是钉住后矩阵的**真特征向量**，其
///
/// ```text
/// λ = e_pᵀKe_p / (M_total − m_p)
/// ```
///
/// `[实测]` 5×4×3 m、h=0.25 时 λ = 1154.87 ⇒ **f = 5.41 Hz** 的伪模态，
/// 比真实第一阶（34.3 Hz）还低，直接把模态配对整体错位一位。
///
/// 正确做法：**保留零模态**（`σ < 0` 时 `A − σI` 依然正定，分解没问题），
/// 求完再按「与常数场的余弦 > 0.99」把 DC 模态识别掉——这个判据与 σ 无关，
/// 也不会误杀任何真实模态（真实模态对常数场积分为 ~0）。
#[cfg(feature = "native-solvers")]
pub fn room_modes(
    mesh: &BrickMesh, c: f64, f_max: f64, count_estimate: usize, tol: f64,
) -> Result<ModalBasis, String> {
    room_modes_opt(mesh, c, f_max, count_estimate, tol, true)
}

/// 同上，可关闭色散反演（`correct_dispersion = false` 时 `f == f_raw`）。
#[cfg(feature = "native-solvers")]
pub fn room_modes_opt(
    mesh: &BrickMesh, c: f64, f_max: f64, count_estimate: usize, tol: f64,
    correct_dispersion: bool,
) -> Result<ModalBasis, String> {
    room_modes_full(mesh, c, f_max, count_estimate, tol, None, correct_dispersion)
}

/// 同上，并给壁面**标注材质**（`ζ_n` 需要）。
#[cfg(feature = "native-solvers")]
pub fn room_modes_with_materials(
    mesh: &BrickMesh, c: f64, f_max: f64, count_estimate: usize, tol: f64,
    mat_of: Option<&dyn Fn([f64; 3]) -> u16>,
) -> Result<ModalBasis, String> {
    room_modes_full(mesh, c, f_max, count_estimate, tol, mat_of, true)
}

/// 全参数版本（内部实现）。
#[cfg(feature = "native-solvers")]
pub fn room_modes_full(
    mesh: &BrickMesh, c: f64, f_max: f64, count_estimate: usize, tol: f64,
    mat_of: Option<&dyn Fn([f64; 3]) -> u16>, correct_dispersion: bool,
) -> Result<ModalBasis, String> {
    let asm = assemble_typed(mesh, c, false, mat_of);
    let disp = if correct_dispersion { DispersionMap::from_assembled(mesh, &asm) } else { None };
    // σ 取在最低物理模态之下（负值 ⇒ A−σI 正定）
    let sigma = -(2.0 * std::f64::consts::PI * 0.5).powi(2);
    let nev = count_estimate.clamp(1, asm.a.rows.saturating_sub(2));
    let (lam, vecs) = smallest_eigenpairs(&asm.a, sigma, nev, tol)?;
    let n = asm.nodes.len();
    if vecs.len() < nev * n { return Err("特征向量长度不足".into()) }

    let mut modes = Vec::new();
    let mut dc_dropped = 0;
    for m in 0..lam.len() {
        let l = lam[m];
        if !(l.is_finite() && l > 1e-6) { continue }
        let f_raw = l.sqrt() / (2.0 * std::f64::consts::PI);
        let f = match &disp { Some(d) => d.correct_frequency(f_raw, c), None => f_raw };
        if f_raw > f_max * 1.5 { continue }
        // 换回物理解 x = S y（S = 1/√m）
        let mut shape = vecs[m * n..(m + 1) * n].to_vec();
        for i in 0..n { shape[i] /= asm.mass[i].sqrt() }
        // DC 判据：|Σx| / √(N · Σx²) > 0.99 ⇒ 常数场（零模态）
        let s1: f64 = shape.iter().sum();
        let s2: f64 = shape.iter().map(|x| x * x).sum();
        let cos_dc = if s2 > 0.0 { s1.abs() / (n as f64 * s2).sqrt() } else { 0.0 };
        if cos_dc > 0.99 { dc_dropped += 1; continue }
        let mx = shape.iter().fold(0.0f64, |a, b| a.max(b.abs()));
        if mx > 0.0 { for s in shape.iter_mut() { *s /= mx } }
        modes.push(Mode { f, f_raw, shape });
    }
    modes.sort_by(|a, b| a.f.partial_cmp(&b.f).unwrap_or(std::cmp::Ordering::Equal));
    Ok(ModalBasis {
        modes, nodes: asm.nodes.clone(), mass: asm.mass,
        pinned: None, wall_area: asm.wall_area, dc_dropped,
        wall_faces: asm.wall_faces, hexes: asm.hexes, h: asm.h,
    })
}

/// 解析矩形刚性壁房间的模态频率（`f = (c/2)√((nx/Lx)²+(ny/Ly)²+(nz/Lz)²)`），
/// 升序、已去掉 `(0,0,0)`。
pub fn analytic_modes(size: [f64; 3], c: f64, nmax: usize) -> Vec<f64> {
    let mut v = Vec::new();
    for nz in 0..=12 {
        for ny in 0..=12 {
            for nx in 0..=12 {
                if nx + ny + nz == 0 { continue }
                let f = 0.5 * c * ((nx as f64 / size[0]).powi(2)
                    + (ny as f64 / size[1]).powi(2)
                    + (nz as f64 / size[2]).powi(2)).sqrt();
                v.push(f);
            }
        }
    }
    v.sort_by(|a, b| a.total_cmp(&b));
    v.truncate(nmax);
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hex8_stiffness_row_sums_to_zero() {
        // 常值场（刚体平移）必须零能量：每行和为 0
        let ke = hex8_stiffness([0.25; 3]);
        for r in 0..8 {
            let s: f64 = ke[r].iter().sum();
            assert!(s.abs() < 1e-12, "行 {r} 和 = {s}（应为 0）");
        }
    }

    #[test]
    fn hex8_stiffness_symmetric_and_psd() {
        let ke = hex8_stiffness([0.3; 3]);
        for i in 0..8 {
            for j in 0..8 {
                assert!((ke[i][j] - ke[j][i]).abs() < 1e-14);
            }
        }
        // 对线性场（= 节点坐标本身）应给出已知的 ∫|∇p|²dV：
        // 取 p = x ⇒ ∫|∇p|²dV = V_e = h³
        let h = 0.3;
        let x: Vec<f64> = HEX_CORNERS.iter().map(|&(i, _, _)| i as f64 * h).collect();
        let mut e = 0.0;
        for i in 0..8 { for j in 0..8 { e += x[i] * ke[i][j] * x[j] } }
        assert!((e - h.powi(3)).abs() < 1e-12, "∫|∇x|²dV = {e}，应为 {}", h.powi(3));
        // 各向异性：∫|∇x|²dV 仍等于体积 hy·hz·hx
        let ke2 = hex8_stiffness([0.2, 0.4, 0.5]);
        let x2: Vec<f64> = HEX_CORNERS.iter().map(|&(i, _, _)| i as f64 * 0.2).collect();
        let mut e2 = 0.0;
        for i in 0..8 { for j in 0..8 { e2 += x2[i] * ke2[i][j] * x2[j] } }
        assert!((e2 - 0.2 * 0.4 * 0.5).abs() < 1e-12, "各向异性 ∫|∇x|²dV = {e2}");
    }

    /// 一致质量矩阵的行和必须等于 `∫N_a dV = V_e/8`（否则 `ζ_n` 的分母会错）。
    #[test]
    fn hex8_consistent_mass_row_sums() {
        let h = [0.2, 0.3, 0.4];
        let me = hex8_mass(h);
        let v8 = h[0] * h[1] * h[2] / 8.0;
        for a in 0..8 {
            let row: f64 = me[a].iter().sum();
            assert!((row - v8).abs() < 1e-12, "行 {a} 和 {row} ≠ V_e/8 = {v8}");
        }
        for a in 0..8 { for b in 0..8 {
            assert!((me[a][b] - me[b][a]).abs() < 1e-14);
        }}
    }

    #[test]
    fn analytic_box_first_modes() {
        let f = analytic_modes([5.0, 4.0, 3.0], 343.0, 3);
        // 手算：(1,0,0) → 34.3 Hz；(0,1,0) → 42.875；(1,1,0) → 54.9
        assert!((f[0] - 34.3).abs() < 1e-9);
        assert!((f[1] - 42.875).abs() < 1e-9);
    }
}


// ─────────────────────────────────────────────────────────────
// 色散反演（集中质量 hex8 的系统性频率偏差）
// ─────────────────────────────────────────────────────────────

/// 均匀网格上 hex8 + 集中质量的**离散色散关系**，用于把离散特征值反演回真实频率。
///
/// # 为什么要它
///
/// `[实测]` 集中质量 hex8 的频率**系统性偏低**，误差 ∝ (kh)²：
/// 5×4×3 m 盒子前 20 阶，h=0.25 → 最差 1.63%，h=0.125 → 0.41%（比值 ≈4 ⇒ 二阶收敛）。
/// 想靠细化把 250 Hz 处的误差压到 0.5%，需要 h≈0.06 m ⇒ 74 m³ 房间约 38 万节点，
/// SuperLU 的 3D 分解填充量做不到。
///
/// 但这一项误差**不是随机的**：均匀网格上离散算子的符号（symbol）有解析式，
/// 可以由 `K` 在**完整内部节点**的 stencil 直接算出来（不拟合任何解析解）：
///
/// ```text
/// λ_h(k) = Σ_j K_ij · e^{i k·(x_j−x_i)} / m_i        k 以 rad/体素 为单位
/// ```
///
/// 反演：给定离散 λ_h，解 `⟨λ_h(κ·d)⟩_d = λ_h` 得 κ，真实频率 ≈ `c·κ/(2πh)`。
/// 立方晶格上误差在一阶近似下各向同性，角度平均后的残差远小于原始偏差
/// （`[实测]` h=0.25：1.63% → 0.47%；h=0.125：0.41% → 0.12%）。
///
/// ⚠️ 相位是 `k·δ`（`k` 已含 `h`），**不是** `2π·k·δ`。多一个 2π 会让反演后的误差
/// 变成 84%（曾踩过），而"只断言误差变小"的测试抓不住这种错误。
pub struct DispersionMap {
    /// 网格步长（m，各向异性）
    pub h: [f64; 3],
    /// 中心节点的集中质量
    pub m: f64,
    /// `(K_ij, 以体素为单位的邻接偏移)`
    pub stencil: Vec<(f64, [i32; 3])>,
}

impl DispersionMap {
    /// 从已装配的 `K` 里取一个**完整内部节点**的 stencil。
    ///
    /// "完整" = 26 个邻都在（面/棱/角）。边界节点被截断，符号会失配。
    pub fn from_assembled(mesh: &BrickMesh, asm: &Assembled) -> Option<Self> {
        let (map, nodes) = mesh.compress_nodes();
        let mut center = None;
        'outer: for k in 1..mesh.dims[2].saturating_sub(1) {
            for j in 1..mesh.dims[1].saturating_sub(1) {
                for i in 1..mesh.dims[0].saturating_sub(1) {
                    let mut full = true;
                    for dk in -1..=1i64 { for dj in -1..=1i64 { for di in -1..=1i64 {
                        if di == 0 && dj == 0 && dk == 0 { continue }
                        let (a, b, c) = (i as i64 + di, j as i64 + dj, k as i64 + dk);
                        if !mesh.voxel(a as usize, b as usize, c as usize) { full = false }
                    }}}
                    if full { center = Some((i, j, k)); break 'outer }
                }
            }
        }
        let (ci, cj, ck) = center?;
        let nidx = map[mesh.dense_node(ci, cj, ck)];
        let cpos = nodes[nidx];
        let (idx, val) = asm.k.row(nidx);
        let mut stencil = Vec::with_capacity(idx.len());
        for (c, v) in idx.iter().zip(val) {
            let p = nodes[*c as usize];
            stencil.push((*v, [
                ((p[0] - cpos[0]) / mesh.h[0]).round() as i32,
                ((p[1] - cpos[1]) / mesh.h[1]).round() as i32,
                ((p[2] - cpos[2]) / mesh.h[2]).round() as i32,
            ]));
        }
        Some(Self { h: mesh.h, m: asm.mass[nidx], stencil })
    }

    /// 离散算子作用在平面波 `e^{ik·x}` 上的"特征值"（= ω²）。`k` 单位 **rad/体素**。
    pub fn lambda_h(&self, k: [f64; 3]) -> f64 {
        let mut acc = 0.0;
        for (w, off) in &self.stencil {
            let phase = k[0] * off[0] as f64 + k[1] * off[1] as f64 + k[2] * off[2] as f64;
            acc += w * phase.cos();
        }
        acc / self.m
    }

    fn lambda_avg(&self, kappa: f64, dirs: &[[f64; 3]]) -> f64 {
        let mut s = 0.0;
        for d in dirs { s += self.lambda_h([kappa * d[0], kappa * d[1], kappa * d[2]]) }
        s / dirs.len() as f64
    }

    /// 把离散频率（Hz）反演成真实频率（Hz）。超出单调区间就原样返回，不硬猜。
    pub fn correct_frequency(&self, f_h: f64, c: f64) -> f64 {
        let lambda = (2.0 * std::f64::consts::PI * f_h).powi(2);
        let dirs = fibonacci_dirs(64);
        let mut lo = 1e-9f64;
        let mut hi = std::f64::consts::PI; // Nyquist（rad/体素）
        if self.lambda_avg(hi, &dirs) <= lambda { return f_h }
        if self.lambda_avg(lo, &dirs) >= lambda { return f_h }
        for _ in 0..80 {
            let mid = 0.5 * (lo + hi);
            if self.lambda_avg(mid, &dirs) < lambda { lo = mid } else { hi = mid }
        }
        let kappa = 0.5 * (lo + hi); // rad/体素
        // κ 是 rad/体素，各向异性时用**平均**步长换算成物理波数（残差计入角平均）
        let h_mean = (self.h[0] * self.h[1] * self.h[2]).cbrt();
        kappa * c / (h_mean * 2.0 * std::f64::consts::PI)
    }
}

/// Fibonacci 球面上的准均匀方向（确定性，不用 RNG）。
fn fibonacci_dirs(n: usize) -> Vec<[f64; 3]> {
    use std::f64::consts::TAU;
    let mut out = Vec::with_capacity(n);
    let golden = (1.0 + 5.0f64.sqrt()) / 2.0;
    for i in 0..n {
        let z = 1.0 - (2.0 * i as f64 + 1.0) / n as f64;
        let r = (1.0 - z * z).max(0.0).sqrt();
        let phi = TAU * i as f64 / golden;
        out.push([r * phi.cos(), r * phi.sin(), z]);
    }
    out
}

#[cfg(all(test, feature = "native-solvers"))]
mod box_bench {
    use super::*;

    fn worst_error(basis: &ModalBasis, exact: &[f64], n: usize) -> (f64, usize) {
        let (mut w, mut wi) = (0.0f64, 0usize);
        for i in 0..n.min(basis.modes.len()) {
            let e = (basis.modes[i].f - exact[i]).abs() / exact[i];
            if e > w { w = e; wi = i }
        }
        (w, wi)
    }

    /// **N1 判据**：解析矩形房间前 20 阶误差 < 0.5%（h = 0.25 m）。
    ///
    /// `[口径]` 盒子 5×4×3 m、c = 343 m/s、`h = 5/20 = 0.25`（**整数分割**，阶梯壁恰好
    /// 就是真几何）。所以这条量的是纯**离散误差**。
    ///
    /// 同时是一个**负对照**：关掉色散反演时误差必须 > 1%，否则说明反演其实没生效
    /// （曾经因为 `phase` 里多了个 `2π`，反演后反而 84%——这种 bug 靠"只看误差变小"
    /// 是抓不住的，必须两边都断言）。
    #[test]
    fn box_room_20_modes_within_half_percent() {
        let (size, c) = ([5.0, 4.0, 3.0], 343.0);
        let mesh = BrickMesh::box_room_div(size, [20, 16, 12]);
        assert!((mesh.h_iso() - 0.25).abs() < 1e-12);
        let exact = analytic_modes(size, c, 20);
        let fmax = exact[19] * 1.35;

        let raw = room_modes_opt(&mesh, c, fmax, 90, 1e-10, false).unwrap();
        let (w_raw, _) = worst_error(&raw, &exact, 20);
        let cor = room_modes(&mesh, c, fmax, 90, 1e-10).unwrap();
        let (w_cor, wi) = worst_error(&cor, &exact, 20);
        println!("h=0.25：反演前最差 {:.3}%，反演后 {:.3}%（第 {} 阶，{} 阶可用，{} 节点）",
                 w_raw * 100.0, w_cor * 100.0, wi + 1, cor.modes.len(), cor.nodes.len());

        assert!(raw.modes.len() >= 20 && cor.modes.len() >= 20, "可用模态不足 20 阶");
        assert!(w_cor < 0.005, "反演后最差 {:.3}% ≥ 0.5%（第 {} 阶）", w_cor * 100.0, wi + 1);
        assert!(w_raw > 0.01, "反演前居然只有 {:.3}% ⇒ 反演可能没生效（负对照失败）", w_raw * 100.0);
    }

    /// 二阶收敛：h 减半，离散误差应降到约 1/4。
    ///
    /// 这条是"误差是 O((kh)²)"的直接证据，也是判断"要不要继续细化"的依据
    /// （想要 <0.5% 而不做反演，需要 h ≈ c/(18 f_x)，网格量级差 2.5³ ≈ 16 倍）。
    #[test]
    fn box_room_second_order_convergence() {
        let (size, c) = ([5.0, 4.0, 3.0], 343.0);
        let exact = analytic_modes(size, c, 20);
        let fmax = exact[19] * 1.35;
        let mut errs = Vec::new();
        for dims in [[20usize, 16, 12], [40, 32, 24]] {
            let mesh = BrickMesh::box_room_div(size, dims);
            let b = room_modes_opt(&mesh, c, fmax, 90, 1e-10, false).unwrap();
            errs.push(worst_error(&b, &exact, 20).0);
        }
        let ratio = errs[0] / errs[1];
        println!("离散误差 {:.4}% → {:.4}%，比值 {:.2}（二阶应 ≈4）",
                 errs[0] * 100.0, errs[1] * 100.0, ratio);
        assert!(ratio > 2.5 && ratio < 6.5, "收敛比值 {ratio:.2} 不像二阶");
    }
}
