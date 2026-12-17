//! 几何：读入、修复、共面聚类、体素化、材质混合。
//!
//! # REF01 踩过的三个坑（本模块必须防住）
//!
//! 1. **法向必须朝内**。朝外时 T60 从 282 s 掉到 0.085 s（差 3300 倍）。
//!    ⇒ [`Mesh::check_normals_inward`] 用「指向质心投票」判定。
//! 2. **公开数据集不等于可用数据**。AcousticRooms 礼堂 39.7% 三角形完全重复。
//!    ⇒ [`repair::weld`] 在入口就做去重。
//! 3. **代价随 patch 数走，不随三角形数走**。材质细分使 CR4 从 207 → 1361 patch，
//!    求解从分钟级变成 4.5 小时。⇒ [`blend`] 的默认实现必须能降 patch 数。

pub mod blend;
pub mod repair;
pub mod voxelize;

use crate::Result;

/// 三角网格。
#[derive(Debug, Clone, Default)]
pub struct Mesh {
    /// 顶点，长度 = 3 × num_vertices
    pub vertices: Vec<f32>,
    /// 三角形顶点索引，长度 = 3 × num_triangles
    pub triangles: Vec<u32>,
    /// 每个三角形所属 patch（0 起，连续）
    pub patch_ids: Vec<u32>,
    /// 每个三角形使用的材质在材质表里的下标
    pub material_ids: Vec<u32>,
}

impl Mesh {
    pub fn num_vertices(&self) -> usize { self.vertices.len() / 3 }
    pub fn num_triangles(&self) -> usize { self.triangles.len() / 3 }
    pub fn num_patches(&self) -> usize {
        self.patch_ids.iter().copied().max().map_or(0, |m| m as usize + 1)
    }

    pub fn vertex(&self, i: usize) -> [f32; 3] {
        [self.vertices[i * 3], self.vertices[i * 3 + 1], self.vertices[i * 3 + 2]]
    }

    pub fn tri_vertices(&self, t: usize) -> [[f32; 3]; 3] {
        [
            self.vertex(self.triangles[t * 3] as usize),
            self.vertex(self.triangles[t * 3 + 1] as usize),
            self.vertex(self.triangles[t * 3 + 2] as usize),
        ]
    }

    /// 三角形面积（叉积模的一半）。
    pub fn tri_area(&self, t: usize) -> f32 {
        let [a, b, c] = self.tri_vertices(t);
        let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let n = [
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
        ];
        0.5 * (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt()
    }

    /// 单位法向（`n = (B-A) × (C-A)` 归一化）。退化三角形返回 `None`。
    pub fn tri_normal(&self, t: usize) -> Option<[f32; 3]> {
        let [a, b, c] = self.tri_vertices(t);
        let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let n = [
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
        ];
        let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        if len < 1e-12 { None } else { Some([n[0] / len, n[1] / len, n[2] / len]) }
    }

    /// 全部三角形的法向。
    pub fn normals(&self) -> Vec<[f32; 3]> {
        (0..self.num_triangles())
            .map(|t| self.tri_normal(t).unwrap_or([0.0, 0.0, 0.0]))
            .collect()
    }

    /// 轴对齐包围盒。
    pub fn bounds(&self) -> ([f32; 3], [f32; 3]) {
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        for i in 0..self.num_vertices() {
            let v = self.vertex(i);
            for k in 0..3 {
                lo[k] = lo[k].min(v[k]);
                hi[k] = hi[k].max(v[k]);
            }
        }
        (lo, hi)
    }

    /// 质心。
    pub fn centroid(&self) -> [f32; 3] {
        let (lo, hi) = self.bounds();
        [(lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0, (lo[2] + hi[2]) / 2.0]
    }

    /// 表面积总和。
    /// **体积**（散度定理：`V = 1/6 Σ v₀·(v₁×v₂)`）。
    ///
    /// 取**绝对值**：法向朝内时（房间的正确约定）有符号体积是负的。
    /// ⚠️ `[缺口 2026-12-11]` 这个函数以前不存在，`sabake bake` 直接把 `volume_m3` 写成 `0.0`
    /// ⇒ 产物没有体积，下游一切"逐带 T60 / Sabine/Eyring 对拍 / 保密级 SPL"都只能算 0，
    /// **而且不报错**（0 是合法数字）。这类"沉默的缺字段"比崩溃危险。
    pub fn volume(&self) -> f64 {
        let v = |i: usize| -> [f64; 3] {
            let o = i * 3;
            [self.vertices[o] as f64, self.vertices[o + 1] as f64, self.vertices[o + 2] as f64]
        };
        let mut six_v = 0.0f64;
        for t in self.triangles.chunks_exact(3) {
            let (a, b, c) = (v(t[0] as usize), v(t[1] as usize), v(t[2] as usize));
            let cr = [b[1] * c[2] - b[2] * c[1], b[2] * c[0] - b[0] * c[2], b[0] * c[1] - b[1] * c[0]];
            six_v += a[0] * cr[0] + a[1] * cr[1] + a[2] * cr[2];
        }
        (six_v / 6.0).abs()
    }

    pub fn surface_area(&self) -> f64 {
        (0..self.num_triangles()).map(|t| self.tri_area(t) as f64).sum()
    }

    /// **法向是否朝内**（指向质心投票）。
    ///
    /// # 为什么用投票而不是逐个检查
    ///
    /// 凹房间（包厢、柱廊）的某些面法向指向质心是**错的**，但**多数面**是对的。
    /// REF01 的做法：统计「法向·(质心-面心) > 0」的比例，>50% 即认为整体朝内。
    ///
    /// # 为什么这件事必须查
    ///
    /// ART 的可见性是**单向**的（`A` 矩阵非对称）。法向反了等于每个面都背对房间，
    /// `[实测]` T60 从 282 s 掉到 0.085 s，**且不会报任何错**。
    /// 逐连通分量检查法向是否朝向房间空气腔（`PLAN24_2 REV-P1-5`）。
    ///
    /// ⚠️ 为什么需要第二个版本：`check_normals_inward` 用**整个 mesh 的质心**，
    /// 一旦房间非凸（L 形、舞台槽）或包含**室内实心障碍物**（悬吊吸声板盒、柱子、声障墙），
    /// 障碍物的法向理应**朝向外部空气腔**（相对自身质心朝外），全局质心或朴素逐分量质心都会误报。
    ///
    /// # 拓扑判据（闭合分量有符号体积 + 射线奇偶嵌套深度 + 开放薄片免判）
    /// 1. 按共享顶点划分连通分量，逐分量统计开放边数 `open_edges` 与有符号体积 `signed_vol`；
    /// 2. **闭合分量**（`open_edges == 0 && non_degen >= 4 && |signed_vol| > 1e-9`）：
    ///    - 从该分量最大面积三角形质心沿其自身内侧微移 `eps` 取探针点，向其余所有闭合分量
    ///      投射 3 条确定性无理方向射线，按交点数奇偶多数投票求嵌套深度；
    ///    - **偶数深度**（外腔壳，如主房间）：法向必须朝内 ⇒ 期望 `signed_vol < 0`；
    ///    - **奇数深度**（腔内实心障碍物，如悬吊面板盒/立柱）：法向必须朝向外侧空气腔 ⇒ 期望 `signed_vol > 0`；
    /// 3. **开放分量**（`open_edges > 0`）：
    ///    - 若网格中存在至少一个闭合腔壳，则开放分量视为室内薄片/零厚屏风，**免判**（不计入朝外错报）；
    ///    - 若整个网格无任何闭合分量（如未封口的单壳房间），退回分量质心点积投票以拦截整壳翻转。
    pub fn check_normals_inward_per_component(&self) -> InwardReport {
        use std::collections::HashMap;

        // 对顶点坐标按 0.1 mm 量化求空间等价编号（只读、不修改 self），
        // 避免逐面/逐 patch 复制顶点的未焊接三角汤（如 OBJ/preflight 测试）把闭合壳拆碎成单三角分量。
        let nv = self.num_vertices();
        let mut key_to_canon: HashMap<(i64, i64, i64), u32> = HashMap::with_capacity(nv);
        let mut canon_v: Vec<u32> = Vec::with_capacity(nv);
        for i in 0..nv {
            let k = (
                (self.vertices[i * 3] as f64 * 1e4).round() as i64,
                (self.vertices[i * 3 + 1] as f64 * 1e4).round() as i64,
                (self.vertices[i * 3 + 2] as f64 * 1e4).round() as i64,
            );
            let next_id = key_to_canon.len() as u32;
            let cid = *key_to_canon.entry(k).or_insert(next_id);
            canon_v.push(cid);
        }
        let n_canon = key_to_canon.len();
        let mut parent: Vec<usize> = (0..n_canon).collect();
        fn find_root(p: &mut [usize], mut x: usize) -> usize {
            while p[x] != x {
                p[x] = p[p[x]];
                x = p[x];
            }
            x
        }
        let nt = self.num_triangles();
        for t in 0..nt {
            let a = canon_v[self.triangles[t * 3] as usize] as usize;
            let b = canon_v[self.triangles[t * 3 + 1] as usize] as usize;
            let c = canon_v[self.triangles[t * 3 + 2] as usize] as usize;
            let (ra, rb) = (find_root(&mut parent, a), find_root(&mut parent, b));
            if ra != rb {
                parent[ra] = rb;
            }
            let (rb2, rc) = (find_root(&mut parent, b), find_root(&mut parent, c));
            if rb2 != rc {
                parent[rb2] = rc;
            }
        }
        let mut comp_map: HashMap<usize, Vec<usize>> = HashMap::new();
        for t in 0..nt {
            let a = canon_v[self.triangles[t * 3] as usize] as usize;
            let lbl = find_root(&mut parent, a);
            comp_map.entry(lbl).or_default().push(t);
        }
        let mut comp_keys: Vec<usize> = comp_map.keys().copied().collect();
        comp_keys.sort_unstable();

        struct CompInfo {
            tris: Vec<usize>,
            non_degen: usize,
            signed_vol: f64,
            is_closed: bool,
            probe: [f64; 3],
        }

        let mut comps: Vec<CompInfo> = Vec::with_capacity(comp_keys.len());
        let mut total_degenerate = 0usize;

        for key in comp_keys {
            let tris = comp_map.remove(&key).unwrap_or_default();
            let mut edges: HashMap<(u32, u32), u32> = HashMap::with_capacity(tris.len() * 3);
            let mut six_v = 0.0f64;
            let mut non_degen = 0usize;
            let mut degenerate = 0usize;
            let mut best_area2 = -1.0f64;
            let mut best_c = [0.0f64; 3];
            let mut best_n = [0.0f64; 3];
            let mut lo = [f64::INFINITY; 3];
            let mut hi = [f64::NEG_INFINITY; 3];

            for &t in &tris {
                let i0 = canon_v[self.triangles[t * 3] as usize];
                let i1 = canon_v[self.triangles[t * 3 + 1] as usize];
                let i2 = canon_v[self.triangles[t * 3 + 2] as usize];
                for (u, v) in [(i0, i1), (i1, i2), (i2, i0)] {
                    if u == v {
                        continue;
                    }
                    let e = if u < v { (u, v) } else { (v, u) };
                    *edges.entry(e).or_insert(0) += 1;
                }
                let [a, b, c] = self.tri_vertices(t);
                let af = [a[0] as f64, a[1] as f64, a[2] as f64];
                let bf = [b[0] as f64, b[1] as f64, b[2] as f64];
                let cf = [c[0] as f64, c[1] as f64, c[2] as f64];
                for p in [af, bf, cf] {
                    for k in 0..3 {
                        lo[k] = lo[k].min(p[k]);
                        hi[k] = hi[k].max(p[k]);
                    }
                }
                let ab = [bf[0] - af[0], bf[1] - af[1], bf[2] - af[2]];
                let ac = [cf[0] - af[0], cf[1] - af[1], cf[2] - af[2]];
                let cr = [
                    ab[1] * ac[2] - ab[2] * ac[1],
                    ab[2] * ac[0] - ab[0] * ac[2],
                    ab[0] * ac[1] - ab[1] * ac[0],
                ];
                let area2 = (cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]).sqrt();
                if area2 < 1e-12 {
                    degenerate += 1;
                } else {
                    non_degen += 1;
                    if area2 > best_area2 {
                        best_area2 = area2;
                        best_c = [
                            (af[0] + bf[0] + cf[0]) / 3.0,
                            (af[1] + bf[1] + cf[1]) / 3.0,
                            (af[2] + bf[2] + cf[2]) / 3.0,
                        ];
                        best_n = [cr[0] / area2, cr[1] / area2, cr[2] / area2];
                    }
                }
                let bx = bf[1] * cf[2] - bf[2] * cf[1];
                let by = bf[2] * cf[0] - bf[0] * cf[2];
                let bz = bf[0] * cf[1] - bf[1] * cf[0];
                six_v += af[0] * bx + af[1] * by + af[2] * bz;
            }

            let open_edges = edges.values().filter(|&&cnt| cnt == 1).count();
            let signed_vol = six_v / 6.0;
            let is_closed = open_edges == 0 && non_degen >= 4 && signed_vol.abs() > 1e-9;

            // 将探针点沿该闭合壳自身内侧微移 eps，避免落在与其他壳体共面/贴合的边界上
            let diag = ((hi[0] - lo[0]).powi(2) + (hi[1] - lo[1]).powi(2) + (hi[2] - lo[2]).powi(2))
                .sqrt()
                .clamp(1e-4, 1.0);
            let eps = 1e-4 * diag;
            let in_sign = if signed_vol > 0.0 { -1.0 } else { 1.0 };
            let probe = [
                best_c[0] + in_sign * eps * best_n[0],
                best_c[1] + in_sign * eps * best_n[1],
                best_c[2] + in_sign * eps * best_n[2],
            ];

            total_degenerate += degenerate;
            comps.push(CompInfo { tris, non_degen, signed_vol, is_closed, probe });
        }

        let has_closed = comps.iter().any(|c| c.is_closed);
        // 3 条确定性无理方向射线（多数奇偶投票，彻底规避轴对齐边界擦边）
        const RAY_DIRS: [[f64; 3]; 3] = [
            [0.3713906763541037, 0.7427813527082074, 0.5570860145311556],
            [-0.6180339887498949, 0.4472135954999579, 0.6465554909356142],
            [0.2873478855663454, -0.8620436566990362, 0.4175049642049704],
        ];

        let ray_hits_tri = |orig: [f64; 3], dir: [f64; 3], t: usize| -> bool {
            let [a, b, c] = self.tri_vertices(t);
            let v0 = [a[0] as f64, a[1] as f64, a[2] as f64];
            let v1 = [b[0] as f64, b[1] as f64, b[2] as f64];
            let v2 = [c[0] as f64, c[1] as f64, c[2] as f64];
            let e1 = [v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]];
            let e2 = [v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]];
            let p = [
                dir[1] * e2[2] - dir[2] * e2[1],
                dir[2] * e2[0] - dir[0] * e2[2],
                dir[0] * e2[1] - dir[1] * e2[0],
            ];
            let det = e1[0] * p[0] + e1[1] * p[1] + e1[2] * p[2];
            if det.abs() < 1e-12 {
                return false;
            }
            let inv = 1.0 / det;
            let tv = [orig[0] - v0[0], orig[1] - v0[1], orig[2] - v0[2]];
            let u = (tv[0] * p[0] + tv[1] * p[1] + tv[2] * p[2]) * inv;
            if !(0.0..=1.0).contains(&u) {
                return false;
            }
            let q = [
                tv[1] * e1[2] - tv[2] * e1[1],
                tv[2] * e1[0] - tv[0] * e1[2],
                tv[0] * e1[1] - tv[1] * e1[0],
            ];
            let v = (dir[0] * q[0] + dir[1] * q[1] + dir[2] * q[2]) * inv;
            if v < 0.0 || u + v > 1.0 {
                return false;
            }
            let dist = (e2[0] * q[0] + e2[1] * q[1] + e2[2] * q[2]) * inv;
            dist > 1e-7
        };

        let mut inward = 0usize;
        let mut outward = 0usize;

        for (ci, comp) in comps.iter().enumerate() {
            if comp.non_degen == 0 {
                continue;
            }
            if comp.is_closed {
                let mut odd_votes = 0usize;
                for &dir in &RAY_DIRS {
                    let mut hits = 0usize;
                    for (cj, other) in comps.iter().enumerate() {
                        if cj == ci || !other.is_closed {
                            continue;
                        }
                        for &t in &other.tris {
                            if ray_hits_tri(comp.probe, dir, t) {
                                hits += 1;
                            }
                        }
                    }
                    if hits % 2 == 1 {
                        odd_votes += 1;
                    }
                }
                let is_interior_solid = odd_votes >= 2;
                let ok = if is_interior_solid {
                    comp.signed_vol > 0.0
                } else {
                    comp.signed_vol < 0.0
                };
                if ok {
                    inward += comp.non_degen;
                } else {
                    outward += comp.non_degen;
                }
            } else if has_closed {
                // 存在闭合外腔壳时，开放薄片（单面吸声板/屏风）免判，避免误报朝外
                inward += comp.non_degen;
            } else {
                // 全网无闭合壳（未封口单壳房间）：退回全局质心点积投票（避免单三角分量 d=0 误判）
                let gc = self.centroid();
                for &t in &comp.tris {
                    if let Some(n) = self.tri_normal(t) {
                        let [a, b, c] = self.tri_vertices(t);
                        let d = [
                            gc[0] as f64 - ((a[0] + b[0] + c[0]) / 3.0) as f64,
                            gc[1] as f64 - ((a[1] + b[1] + c[1]) / 3.0) as f64,
                            gc[2] as f64 - ((a[2] + b[2] + c[2]) / 3.0) as f64,
                        ];
                        let dot = (n[0] as f64) * d[0] + (n[1] as f64) * d[1] + (n[2] as f64) * d[2];
                        if dot > 0.0 {
                            inward += 1;
                        } else {
                            outward += 1;
                        }
                    }
                }
            }
        }

        InwardReport { inward, outward, degenerate: total_degenerate }
    }

    /// 按共享顶点求连通分量标签（每个三角一个）。
    pub fn component_labels(&self) -> Vec<usize> {
        let nv = self.num_vertices();
        let mut parent: Vec<usize> = (0..nv).collect();
        fn find(p: &mut Vec<usize>, mut x: usize) -> usize {
            while p[x] != x { p[x] = p[p[x]]; x = p[x]; }
            x
        }
        for t in 0..self.num_triangles() {
            let a = self.triangles[t * 3] as usize;
            let b = self.triangles[t * 3 + 1] as usize;
            let c = self.triangles[t * 3 + 2] as usize;
            let (ra, rb) = (find(&mut parent, a as usize), find(&mut parent, b as usize));
            if ra != rb { parent[ra] = rb; }
            let (rb2, rc) = (find(&mut parent, b as usize), find(&mut parent, c as usize));
            if rb2 != rc { parent[rb2] = rc; }
        }
        (0..self.num_triangles())
            .map(|t| {
                let a = self.triangles[t * 3] as usize;
                find(&mut parent, a)
            })
            .collect()
    }

    pub fn check_normals_inward(&self) -> InwardReport {
        let c = self.centroid();
        let mut inward = 0usize;
        let mut outward = 0usize;
        let mut degenerate = 0usize;
        for t in 0..self.num_triangles() {
            match self.tri_normal(t) {
                None => degenerate += 1,
                Some(n) => {
                    let [a, b, cc] = self.tri_vertices(t);
                    let center = [
                        (a[0] + b[0] + cc[0]) / 3.0,
                        (a[1] + b[1] + cc[1]) / 3.0,
                        (a[2] + b[2] + cc[2]) / 3.0,
                    ];
                    let d = [c[0] - center[0], c[1] - center[1], c[2] - center[2]];
                    let dot = n[0] * d[0] + n[1] * d[1] + n[2] * d[2];
                    if dot > 0.0 { inward += 1 } else { outward += 1 }
                }
            }
        }
        InwardReport { inward, outward, degenerate }
    }

    /// 把三角形索引整体翻转（用于修正法向朝外）。
    pub fn flip_normals(&mut self) {
        for t in 0..self.num_triangles() {
            self.triangles.swap(t * 3 + 1, t * 3 + 2);
        }
    }

    /// 转成 `sabundle` 的几何表示。
    pub fn to_bundle_geometry(&self) -> crate::bundle::Geometry {
        let n = self.normals();
        crate::bundle::Geometry {
            vertices: self.vertices.clone(),
            triangles: self.triangles.clone(),
            normals: n.iter().flat_map(|v| v.iter().copied()).collect(),
            patch_ids: self.patch_ids.clone(),
            material_ids: self.material_ids.clone(),
        }
    }

    pub fn validate(&self) -> Result<()> {
        let nt = self.num_triangles();
        if self.vertices.len() % 3 != 0 {
            return Err(format!("vertices 长度 {} 不是 3 的倍数", self.vertices.len()));
        }
        if self.triangles.len() % 3 != 0 {
            return Err(format!("triangles 长度 {} 不是 3 的倍数", self.triangles.len()));
        }
        if self.patch_ids.len() != nt {
            return Err(format!("patch_ids 长度 {} ≠ num_triangles {nt}", self.patch_ids.len()));
        }
        if self.material_ids.len() != nt {
            return Err(format!("material_ids 长度 {} ≠ num_triangles {nt}", self.material_ids.len()));
        }
        let nv = self.num_vertices() as u32;
        for (i, &v) in self.triangles.iter().enumerate() {
            if v >= nv {
                return Err(format!("triangles[{i}] = {v} 越界（num_vertices = {nv}）"));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InwardReport {
    pub inward: usize,
    pub outward: usize,
    pub degenerate: usize,
}

impl InwardReport {
    /// 多数三角形法向朝内。
    pub fn is_inward(&self) -> bool {
        self.inward > self.outward
    }
    pub fn total(&self) -> usize { self.inward + self.outward + self.degenerate }
}

/// 体素栅格。
#[derive(Debug, Clone)]
pub struct Grid {
    pub lo: [f32; 3],
    pub hi: [f32; 3],
    /// 每轴单元数
    pub dims: [usize; 3],
}

impl Grid {
    /// 按目标边长生成覆盖整个包围盒的栅格。
    pub fn from_mesh(mesh: &Mesh, cell: f32) -> Self {
        let (lo, hi) = mesh.bounds();
        // 外扩半格，保证边界顶点落在格内
        let lo = [lo[0] - cell * 0.5, lo[1] - cell * 0.5, lo[2] - cell * 0.5];
        let hi = [hi[0] + cell * 0.5, hi[1] + cell * 0.5, hi[2] + cell * 0.5];
        let dims = [
            (((hi[0] - lo[0]) / cell).ceil() as usize).max(1),
            (((hi[1] - lo[1]) / cell).ceil() as usize).max(1),
            (((hi[2] - lo[2]) / cell).ceil() as usize).max(1),
        ];
        Self { lo, hi, dims }
    }

    pub fn cell_size(&self) -> [f32; 3] {
        [
            (self.hi[0] - self.lo[0]) / self.dims[0] as f32,
            (self.hi[1] - self.lo[1]) / self.dims[1] as f32,
            (self.hi[2] - self.lo[2]) / self.dims[2] as f32,
        ]
    }

    pub fn len(&self) -> usize { self.dims[0] * self.dims[1] * self.dims[2] }
    pub fn is_empty(&self) -> bool { self.len() == 0 }

    pub fn index(&self, i: usize, j: usize, k: usize) -> usize {
        (k * self.dims[1] + j) * self.dims[0] + i
    }

    /// 单元中心坐标。
    pub fn center(&self, i: usize, j: usize, k: usize) -> [f32; 3] {
        let cs = self.cell_size();
        [
            self.lo[0] + (i as f32 + 0.5) * cs[0],
            self.lo[1] + (j as f32 + 0.5) * cs[1],
            self.lo[2] + (k as f32 + 0.5) * cs[2],
        ]
    }
}

impl Mesh {
    /// 读取普通 OBJ（`usemtl` 按出现序编号为 `patch_id`，`material_ids` 置 0）。
    ///
    /// 复用 [`crate::geom::obj::load_obj_raw`]，消除跨仓重复 OBJ 解析器（`PLAN22_6 Phase 3 / S1-C`）。
    pub fn from_obj(path: &std::path::Path) -> Result<Self> {
        let raw = crate::geom::obj::load_obj_raw(path)?;
        let mut mesh = Self::default();
        mesh.vertices.reserve(raw.verts.len() * 3);
        for v in &raw.verts {
            mesh.vertices.extend([v[0] as f32, v[1] as f32, v[2] as f32]);
        }
        let mut patch_names: std::collections::HashMap<String, u32> = Default::default();
        mesh.triangles.reserve(raw.faces.len() * 3);
        mesh.patch_ids.reserve(raw.faces.len());
        mesh.material_ids.reserve(raw.faces.len());
        for (f, mtl) in raw.faces.iter().zip(&raw.raw_mtls) {
            let next = patch_names.len() as u32;
            let pid = *patch_names.entry(mtl.clone()).or_insert(next);
            mesh.triangles.extend(*f);
            mesh.patch_ids.push(pid);
            mesh.material_ids.push(0);
        }
        mesh.validate()?;
        Ok(mesh)
    }

    /// 读取 raves 命名约定 OBJ（`usemtl Patch_<N>_Mat_<name>`）。
    ///
    /// - `materials = Some(mats)`：按 `mats.materials`（CSV BTreeMap 键序）绑定 `material_ids`，缺材质直接报错；
    /// - `materials = None`：按本 OBJ 出现过的材质名字典序定序（仅用于不查 α/s 的 preflight 体检）。
    pub fn from_raves_obj(
        path: &std::path::Path,
        materials: Option<&crate::bundle::Materials>,
    ) -> Result<Self> {
        let raw = crate::geom::obj::load_obj_raw(path)?;
        let mut mesh = Self::default();
        mesh.vertices.reserve(raw.verts.len() * 3);
        for v in &raw.verts {
            mesh.vertices.extend([v[0] as f32, v[1] as f32, v[2] as f32]);
        }
        let mut patch_names: std::collections::BTreeMap<String, u32> = Default::default();
        let mut mat_names: std::collections::BTreeMap<String, u32> = Default::default();
        mesh.triangles.reserve(raw.faces.len() * 3);
        mesh.patch_ids.reserve(raw.faces.len());
        mesh.material_ids.reserve(raw.faces.len());
        for (f, raw_mtl) in raw.faces.iter().zip(&raw.raw_mtls) {
            let mat = raw_mtl.split("_Mat_").nth(1).unwrap_or("default").to_string();
            let next_m = mat_names.len() as u32;
            let mid = *mat_names.entry(mat).or_insert(next_m);
            let next_p = patch_names.len() as u32;
            let pid = *patch_names.entry(raw_mtl.clone()).or_insert(next_p);
            mesh.triangles.extend(*f);
            mesh.patch_ids.push(pid);
            mesh.material_ids.push(mid);
        }
        let names_in_occ: Vec<String> = (0..mat_names.len())
            .map(|i| {
                mat_names
                    .iter()
                    .find(|(_, &v)| v == i as u32)
                    .map(|(k, _)| k.clone())
                    .unwrap_or_default()
            })
            .collect();
        match materials {
            Some(mats) => {
                let remap = crate::room::art::kernel::material_ids_in_csv_order(&names_in_occ, mats)
                    .map_err(|e| format!("材质映射失败（{}）：{e}", path.display()))?;
                for mid in mesh.material_ids.iter_mut() {
                    *mid = remap[*mid as usize];
                }
            }
            None => {
                let mut sorted: Vec<&String> = mat_names.keys().collect();
                sorted.sort();
                let rank: std::collections::BTreeMap<&String, u32> =
                    sorted.iter().enumerate().map(|(i, n)| (*n, i as u32)).collect();
                for mid in mesh.material_ids.iter_mut() {
                    *mid = rank[&names_in_occ[*mid as usize]];
                }
            }
        }
        mesh.validate()?;
        Ok(mesh)
    }
}

#[cfg(test)]
mod tests {
    use super::Mesh;

    fn append_box(mesh: &mut Mesh, lo: [f32; 3], hi: [f32; 3], outward: bool) {
        let base = mesh.num_vertices() as u32;
        let [x0, y0, z0] = lo;
        let [x1, y1, z1] = hi;
        mesh.vertices.extend_from_slice(&[
            x0, y0, z0, x1, y0, z0, x1, y1, z0, x0, y1, z0,
            x0, y0, z1, x1, y0, z1, x1, y1, z1, x0, y1, z1,
        ]);
        // 标准外向绕序（signed_vol > 0）
        let tris: [[u32; 3]; 12] = [
            [0, 2, 1], [0, 3, 2], // z0 (-z)
            [4, 5, 6], [4, 6, 7], // z1 (+z)
            [0, 1, 5], [0, 5, 4], // y0 (-y)
            [3, 7, 6], [3, 6, 2], // y1 (+y)
            [0, 4, 7], [0, 7, 3], // x0 (-x)
            [1, 2, 6], [1, 6, 5], // x1 (+x)
        ];
        for [a, b, c] in tris {
            if outward {
                mesh.triangles.extend_from_slice(&[base + a, base + b, base + c]);
            } else {
                mesh.triangles.extend_from_slice(&[base + a, base + c, base + b]);
            }
            mesh.patch_ids.push(0);
            mesh.material_ids.push(0);
        }
    }

    #[test]
    fn per_component_normals_handles_cavity_interior_obstacles_and_thin_sheets() {
        // 1) 标准朝内鞋盒
        let mut room = Mesh::default();
        append_box(&mut room, [0.0, 0.0, 0.0], [6.0, 5.0, 3.0], false);
        let rep = room.check_normals_inward_per_component();
        assert_eq!(rep.inward, 12);
        assert_eq!(rep.outward, 0);
        assert!(rep.is_inward());

        // 2) 整壳朝外鞋盒必须被拦截
        let mut flipped = room.clone();
        flipped.flip_normals();
        let rep_f = flipped.check_normals_inward_per_component();
        assert_eq!(rep_f.inward, 0);
        assert_eq!(rep_f.outward, 12);
        assert!(!rep_f.is_inward());

        // 3) 朝内房间 + 内部朝向空气腔的实心悬吊吸声板盒（外向绕序）⇒ 0 误报
        let mut with_obstacle = room.clone();
        append_box(&mut with_obstacle, [2.0, 2.0, 2.5], [4.0, 3.0, 2.6], true);
        let rep_obs = with_obstacle.check_normals_inward_per_component();
        assert_eq!(rep_obs.inward, 24);
        assert_eq!(rep_obs.outward, 0);
        assert!(rep_obs.is_inward());

        // 4) 若室内实心障碍物法向反了（朝向障碍物内部），应被检出 12 个 outward
        let mut bad_obs = room.clone();
        append_box(&mut bad_obs, [2.0, 2.0, 2.5], [4.0, 3.0, 2.6], false);
        let rep_bad = bad_obs.check_normals_inward_per_component();
        assert_eq!(rep_bad.inward, 12);
        assert_eq!(rep_bad.outward, 12);

        // 5) 朝内房间 + 室内开放薄片（2 个三角形，4 条开放边）⇒ 免判，0 outward
        let mut with_sheet = room.clone();
        let b = with_sheet.num_vertices() as u32;
        with_sheet.vertices.extend_from_slice(&[
            1.0, 1.0, 1.5, 2.0, 1.0, 1.5, 2.0, 2.0, 1.5, 1.0, 2.0, 1.5,
        ]);
        with_sheet.triangles.extend_from_slice(&[b, b + 1, b + 2, b, b + 2, b + 3]);
        with_sheet.patch_ids.extend_from_slice(&[0, 0]);
        with_sheet.material_ids.extend_from_slice(&[0, 0]);
        let rep_sh = with_sheet.check_normals_inward_per_component();
        assert_eq!(rep_sh.outward, 0);
        assert!(rep_sh.is_inward());

        // 6) 未封口且法向翻转的房间（无任何闭合壳）仍被质心回退判据拦截
        let mut open_flipped = flipped;
        open_flipped.triangles.truncate(10 * 3);
        open_flipped.patch_ids.truncate(10);
        open_flipped.material_ids.truncate(10);
        let rep_of = open_flipped.check_normals_inward_per_component();
        assert!(!rep_of.is_inward());

        // 7) 未焊接三角汤鞋盒（每个三角形复制独立顶点）：空间等价焊合后仍识别为闭合朝内壳
        let mut soup = Mesh::default();
        for t in 0..room.num_triangles() {
            let [a, b, c] = room.tri_vertices(t);
            let base = soup.num_vertices() as u32;
            soup.vertices.extend_from_slice(&a);
            soup.vertices.extend_from_slice(&b);
            soup.vertices.extend_from_slice(&c);
            soup.triangles.extend_from_slice(&[base, base + 1, base + 2]);
            soup.patch_ids.push(t as u32);
            soup.material_ids.push(0);
        }
        let rep_soup = soup.check_normals_inward_per_component();
        assert_eq!(rep_soup.inward, 12);
        assert_eq!(rep_soup.outward, 0);
        assert!(rep_soup.is_inward());
    }
}
