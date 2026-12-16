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
    /// 按**连通分量**分别判定法向（房间内部有独立物体时必须用这个）。
    ///
    /// ⚠️ 为什么需要第二个版本：`check_normals_inward` 用**整个 mesh 的质心**，
    /// 它假设"只有一个凸腔"。一旦场景里有室内独立物体（吸声板、家具），
    /// 这些物体的面法向指向**它们自己的盒心**，就会被误判成"朝外"。
    ///
    /// `[实测]` 混入 3 块吸声板 + 2 个泡棉柱后，总账报「朝外 18」，
    /// 而按分量逐个判定是 **0 个异常** —— 错的是检查器，不是几何。
    pub fn check_normals_inward_per_component(&self) -> InwardReport {
        let labels = self.component_labels();
        let mut inward = 0usize;
        let mut outward = 0usize;
        let mut degenerate = 0usize;
        // 每个分量的质心
        let mut csum: std::collections::BTreeMap<usize, ([f64; 3], usize)> = Default::default();
        for (t, lbl) in labels.iter().enumerate() {
            let [a, b, cc] = self.tri_vertices(t);
            let e = csum.entry(*lbl).or_insert(([0.0; 3], 0));
            for k in 0..3 {
                e.0[k] += (a[k] + b[k] + cc[k]) as f64 / 3.0;
            }
            e.1 += 1;
        }
        for (t, lbl) in labels.iter().enumerate() {
            match self.tri_normal(t) {
                None => degenerate += 1,
                Some(n) => {
                    let [a, b, cc] = self.tri_vertices(t);
                    let (cs, cnt) = csum[lbl];
                    let center = [
                        ((a[0] + b[0] + cc[0]) / 3.0) as f64,
                        ((a[1] + b[1] + cc[1]) / 3.0) as f64,
                        ((a[2] + b[2] + cc[2]) / 3.0) as f64,
                    ];
                    let d = [cs[0] / cnt as f64 - center[0],
                             cs[1] / cnt as f64 - center[1],
                             cs[2] / cnt as f64 - center[2]];
                    let dot = (n[0] as f64) * d[0] + (n[1] as f64) * d[1] + (n[2] as f64) * d[2];
                    if dot > 0.0 { inward += 1 } else { outward += 1 }
                }
            }
        }
        InwardReport { inward, outward, degenerate }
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
