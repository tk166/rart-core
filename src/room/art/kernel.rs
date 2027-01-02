//! ART 反射核的**完整构造**（与 raves 逐元素对拍）。
//!
//! # raves 的六步（`compute_ART.py:60-501`）
//!
//! 每个 patch `i` 发**两条射线束**：
//! ① `hemisphere`：`i` 的法向半球
//! ② `specular`：①关于法向的**镜面反射**
//!
//! 两条束一起走，才能把「镜面反射能量去了哪」和「漫反射能量去了哪」分开。
//!
//! | 量 | 公式 | 出处 |
//! |---|---|---|
//! | `path_lengths[i,j]` | `Σdist[j] / Σhits[j]` | `:388` |
//! | `path_etendues[i,j]` | `π·area[i]·Σcos[j] / (rays·points)` | `:391` |
//! | `diffuse[i,j → h,i]` | `Σcos[j] / (rays·points)` | `:405` |
//! | `specular[i,j → h,i]` | `cum_specular[j,h] / Σhits[h]` | `:406` |
//! | 列归一化 | 每列 ÷ 列和（应全为 1）| `:462-467` |
//! | 分频段 `A` | `(s(1−α))·D + ((1−s)(1−α))·S`，再乘空气吸收 | `:910-938` |
//!
//! # 关键陷阱
//!
//! 1. **`cum_specular` 里有因子 2**（`:119`）：`2·count(hemi_hits[j] ∧ spec_hits[h])`。
//!    注释说明它等价于「两个方向各算一次」。
//! 2. **diffuse 不需要那个 2**（`:404` 注释）：每条射线本就既算 main 又算 specular。
//! 3. **`path_index(i,j) = i + j·num_patches`**（列优先！`compute_ART.py:320`）。
//! 4. **归一化是「每列除以列和」**，不是行。
//! 5. **先移除不可见路径再归一化**（`:445-450` 的顺序）。
//! 6. **空气吸收用频段下边界** `fc/√2`。

use crate::prep::Mesh;
use crate::Result;
use crate::bundle::Materials;

/// 一次积分的原始累加量（对应 raves 的 `cum_*`）。
///
/// # ⚠️ 全部是**按出发 patch `i` 分开**的
///
/// `[实测]` 我第一版把这些做成「全体累加」（`hits[j]` 不区分 i），
/// 结果**所有 144 个 patch 对都被判为可见**，而 raves 只有 120 个。
///
/// 真因：raves 的 `integrate_patch` 对每个 `i` **单独**返回一份
/// `cum_*`（`compute_ART.py:376` 的 `enumerate(patch_contributions)`），
/// 所以「从 i 出发、打到 j 的命中数」是 `hits[i][j]`。
/// 同平面的 i↔j 之间掠射命中为 0 ⇒ `path_lengths` 为 0 ⇒ 判为不可见。
///
/// 用全局累加会把这些 0 抹成非零 ⇒ 多出 24 条假路径（144 vs 120）。
#[derive(Debug, Clone, Default)]
pub struct RawAccum {
    /// 每个 patch 的采样点数
    pub points_per_patch: Vec<usize>,
    /// `hits[i][j]`：从 i 出发打到 j 的射线数（两束合计）
    pub hits: Vec<Vec<f64>>,
    /// `distances[i][j]`：这些射线的距离和
    pub distances: Vec<Vec<f64>>,
    /// `cosines[i][j]`：这些射线的出发余弦和
    pub cosines: Vec<Vec<f64>>,
    /// `specular[i]`：`(j, h) → 计数`（已含因子 2）。
    ///
    /// `[实测]` 原来是 `np×np×np` 稠密立方：CR4 的 np=612 ⇒ **1.83 GB**（np=2000 ⇒ 64 GB）。
    /// 而实际非零只有「路径数 × 镜面束配对」，是 O(路径数) 量级 ⇒ 必须稀疏。
    pub specular: Vec<std::collections::HashMap<(u32, u32), f64>>,
    /// 射出后**没有打到任何面**的射线数（两束合计）。诊断用：
    /// 该值大 ⇒ 几何有开口（能量漏出腔体）。`[实测]` 这是判断「网格是否闭合」的直接指标。
    pub escaped: usize,
    /// 发射的射线总数（两束合计），用于算逃逸比例。
    pub total_rays: usize,
}

/// 行主序稀疏子核（`num_paths × num_paths`）。
///
/// # 为什么不用稠密 `Vec<f64>`
///
/// `[实测]` 原来 `diffuse_sub` / `specular_sub` 是 `nv²` 稠密数组：CR4 去重后
/// nv = 8 729 ⇒ **每个 609 MB，两个 1.2 GB**；把采样提到 0.35 点/m²（nv ≈ 25k）
/// 就是 5 GB/个 ⇒ 进程被 SIGKILL。
/// 而真正的非零只有「出射路径 × 该出发 patch 的可见出射」≈ **路径数的 14 倍**，
/// 稀疏存下来只有几十 MB。
#[derive(Debug, Clone, Default)]
pub struct SparseKernel {
    pub n: usize,
    /// `rows[i]` = 第 i 行的 `(列号, 值)`，按列号升序
    pub rows: Vec<Vec<(u32, f64)>>,
}

impl SparseKernel {
    pub fn new(n: usize) -> Self { Self { n, rows: vec![Vec::new(); n] } }
    pub fn nnz(&self) -> usize { self.rows.iter().map(|r| r.len()).sum() }
    /// 列和（归一化用；顺带给出 `max|Σ−1|` 诊断）
    pub fn column_sums(&self) -> Vec<f64> {
        let mut c = vec![0.0f64; self.n];
        for r in &self.rows { for &(j, v) in r { c[j as usize] += v } }
        c
    }
    /// 按列和归一化（与稠密版逐位一致的除法顺序：先算列和再整体除）
    pub fn normalize_columns(&mut self) -> f64 {
        let cs = self.column_sums();
        for r in self.rows.iter_mut() {
            for (j, v) in r.iter_mut() {
                let s = cs[*j as usize];
                if s.abs() > 1e-12 { *v /= s }
            }
        }
        cs.iter().map(|s| (s - 1.0).abs()).fold(0.0f64, f64::max)
    }
    /// 列和为零的列用**另一份子核的同一列**填充（列随机矩阵不允许全零列）。
    ///
    /// # 为什么必须补
    ///
    /// 镜面子核 `S` 来自 (j,h) **联合直方图**：只有当同一采样点上「漫射束命中 j、
    /// 镜面束命中 h」同时出现才非零。射线一少，很多列整列都是 0。
    /// 而 kernel 合成是 `A = cd·D + cs·S`，全零列 ⇒ 该路径每转移一次只保留 `cd`，
    /// 出发面散射低（`s` 小 ⇒ `cd = s(1−α)` 小）时就只剩 **0.042**，能量凭空消失 96%。
    ///
    /// `[实测]` CR4 上空列比例 = kernel 列和 < 0.3 的比例，且随采样单调下降：
    /// 0.15/20 → **35.8%**、0.35/32 → 27.5%、0.60/48 → 22.9%、1.2/64 → **19.1%**。
    /// 这就是时域衰减比实测快 2.3 倍的主因（每次反射实测掉 1.73 dB，而 α 表只该掉 0.46 dB）。
    ///
    /// 物理上的替代：没有镜面统计时按漫反射处理（`S[:,n] := D[:,n]`），
    /// 保持「一次反射最多损失 α」这条不该被破坏的性质。
    pub fn fill_empty_columns_from(&mut self, other: &SparseKernel) -> usize {
        let n = self.n;
        let mut sums = vec![0.0f64; n];
        for r in &self.rows { for &(j, v) in r { sums[j as usize] += v } }
        let empty: Vec<usize> = (0..n).filter(|&j| sums[j].abs() < 1e-12).collect();
        if empty.is_empty() { return 0 }
        let is_empty: Vec<bool> = {
            let mut m = vec![false; n];
            for &j in &empty { m[j] = true }
            m
        };
        // ⚠️ `[PLAN22_6 Phase 0 修]` 先移除空列在各行里可能残留的显式 `(j, 0.0)` 项。
        // 旧实现直接 `push((j, v))` + `sort_unstable_by_key`，导致行内出现重复列号
        // `[(j, 0.0), (j, v)]` ⇒ `SparseKernel::get()` 的 `binary_search_by_key` 命中
        // `(j, 0.0)` 返回 0，整列丢失 `(1-s)(1-α)` 的镜面能量（CR4 P5 上 815 列掉到 0.046，
        // 直接制造了 `U-5` 10× 散射异常与 `U-6` −14% 偏差）。
        for r in self.rows.iter_mut() {
            r.retain(|&(c, _)| !is_empty[c as usize]);
        }
        // 反向索引：other 的每一列由哪些 (row, val) 组成
        let mut col_rows: Vec<Vec<(u32, f64)>> = vec![Vec::new(); n];
        for (r, row) in other.rows.iter().enumerate() {
            for &(c, v) in row { col_rows[c as usize].push((r as u32, v)) }
        }
        for &j in &empty {
            for &(r, v) in &col_rows[j] {
                if v != 0.0 { self.rows[r as usize].push((j as u32, v)) }
            }
        }
        for r in self.rows.iter_mut() { r.sort_unstable_by_key(|e| e.0) }
        debug_assert!(self.validate_strictly_sorted().is_ok(), "fill_empty_columns_from 后出现重复或乱序列号");
        empty.len()
    }

    /// **用"平均列"填充空列**（`[B-8 实验，2026-12-15]`）。
    ///
    /// # 为什么需要
    ///
    /// `fill_empty_columns_from` 只给 **specular** 补空列（拿 diffuse 的同列填），
    /// 而 **diffuse 自己的空列没人管**。并集口径下这些列 100 % 是空的：
    ///
    /// | 口径 | 全零列占比 |
    /// |---|---|
    /// | 交集（现默认）| 0 % |
    /// | 并集 pillar @1.0 点/m² | **15.4 %** |
    /// | 并集 pillar @0.02 | 36.3 % |
    /// | 并集 CR4 @1.2 | **38.1 %** |
    ///
    /// 全零列 = 该路径是**能量黑洞**（进去的能量 100 % 消失）⇒ T 偏短
    /// （CR4 并集的 T/Eyring = 0.58–0.63，而按 MFP 应给 0.86）。
    ///
    /// # 填法
    ///
    /// 取**所有非空列的平均**作为该列的值。物理含义：这条路径的转移方向未知
    /// （只被单向采到），就按"该场景典型的方向分布"补 —— 保能量（列和不变），
    /// 且不引入方向偏置。比"填 0"（黑洞）与"填均一"（各方向等权）都更接近真实。
    ///
    /// ⚠️ 这是**近似**，不是严格解。严格解要定向补射（从 j 朝 i 的方向重采样）。
    pub fn fill_empty_columns_with_mean(&mut self) -> usize {
        let n = self.n;
        if n == 0 { return 0 }
        let mut sums = vec![0.0f64; n];
        for r in &self.rows { for &(j, v) in r { sums[j as usize] += v } }
        let empty: Vec<usize> = (0..n).filter(|&j| sums[j].abs() < 1e-12).collect();
        if empty.is_empty() { return 0 }
        let nonempty = n - empty.len();
        if nonempty == 0 { return 0 }
        // 平均列：把所有非空列的 (row, val) 累加后除以非空列数
        let acc: Vec<(u32, f64)> = {
            // 反向索引：其它核不可用（这里要 self 自己的非空列）
            let mut col_rows: Vec<Vec<(u32, f64)>> = vec![Vec::new(); n];
            for (r, row) in self.rows.iter().enumerate() {
                for &(c, v) in row { col_rows[c as usize].push((r as u32, v)) }
            }
            let mut tmp: std::collections::BTreeMap<u32, f64> = Default::default();
            for j in 0..n {
                if empty.binary_search(&j).is_ok() { continue }
                for &(r, v) in &col_rows[j] { *tmp.entry(r).or_insert(0.0) += v / nonempty as f64 }
            }
            tmp.into_iter().collect()
        };
        let mut is_empty = vec![false; n];
        for &j in &empty { is_empty[j] = true }
        // 同 `fill_empty_columns_from`：先清掉空列残留的显式 `(j, 0.0)`，禁止产生重复列号
        for r in self.rows.iter_mut() {
            r.retain(|&(c, _)| !is_empty[c as usize]);
        }
        for &j in &empty {
            for &(r, v) in &acc {
                if v != 0.0 { self.rows[r as usize].push((j as u32, v)) }
            }
        }
        for r in self.rows.iter_mut() { r.sort_unstable_by_key(|e| e.0) }
        debug_assert!(self.validate_strictly_sorted().is_ok(), "fill_empty_columns_with_mean 后出现重复或乱序列号");
        empty.len()
    }

    /// 校验每一行的列号**严格递增**（既有序又无重复键）。
    ///
    /// `[PLAN22_6 Phase 0]` `SparseKernel::get()` 依赖 `binary_search_by_key`；
    /// 一旦行内出现重复键（例如 `(j, 0.0)` 与 `(j, v)` 并存），二分可能命中 `0.0`
    /// 造成静默能量黑洞。此不变量必须在 `assemble_with` 末尾强制校验。
    pub fn validate_strictly_sorted(&self) -> Result<()> {
        for (ri, row) in self.rows.iter().enumerate() {
            for w in row.windows(2) {
                if w[0].0 >= w[1].0 {
                    return Err(format!(
                        "SparseKernel 第 {ri} 行存在重复或乱序列号：{} vs {}",
                        w[0].0, w[1].0
                    ));
                }
            }
        }
        Ok(())
    }

    pub fn get(&self, i: usize, j: usize) -> f64 {
        self.rows[i].binary_search_by_key(&(j as u32), |e| e.0)
            .map(|k| self.rows[i][k].1).unwrap_or(0.0)
    }
}

/// **可见性口径**（`assemble` 用）。
///
/// ⚠️ `[2026-12-15，`PLAN22_4` 的 I4]` 这原本是环境变量 `RART_VISIBILITY`。
/// 核心库不该读隐式物理环境变量（`S1-C` 原则）：同一份输入必须给出同一份产物，
/// 与环境无关。现在它是显式字段，由 CLI 层负责映射。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Visibility {
    /// 双向都被采到才算可见（**raves 原样**；与 raves 对拍时必须用它）
    #[default]
    Intersect,
    /// 任一向被采到即算可见，缺向按**互易性**用单向值填补。
    ///
    /// `[实测]` CR4 上砍掉的 84 % 命中对里有大量真实路径（几何可见性互易）；
    /// 但它会让路径数 ×4.2 并冒出 30 %+ 空列 ⇒ **不是默认值**。
    Union,
}

impl Visibility {
    /// 从 CLI 字符串解析；未知值返回 `None`（**不猜**）。
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "intersect" | "and" => Some(Self::Intersect),
            "union" | "or" => Some(Self::Union),
            _ => None,
        }
    }
    pub fn name(self) -> &'static str {
        match self { Self::Intersect => "intersect", Self::Union => "union" }
    }
}

/// **ART 的显式选项**（取代此前三个隐式环境变量）。
///
/// | 字段 | 原环境变量 | 作用 |
/// |---|---|---|
/// | `visibility` | `RART_VISIBILITY` | 可见性口径（见 [`Visibility`]）|
/// | `fill_empty_diffuse` | `RART_FILL_EMPTY_DIFFUSE` | 用"平均列"填 diffuse 的空列（保能量）|
/// | `dump_rays` | `RART_DUMP_RAYS` | 把前 N 条命中打到 stdout（**只观测，不改结果**）|
///
/// ⚠️ `default()` 必须与"不设环境变量"的旧行为**逐位一致**：
/// `Intersect` + `fill_empty_diffuse: false` + `dump_rays: None`。
#[derive(Debug, Clone, Copy, Default)]
pub struct ArtOpts {
    pub visibility: Visibility,
    pub fill_empty_diffuse: bool,
    /// `Some(n)` ⇒ dump 前 n 条命中（诊断用；**不影响产物**）
    pub dump_rays: Option<usize>,
}

/// 完整 ART 模型（对应 raves 的 `ART_kernel_*` + `path_*` 文件）。
#[derive(Debug, Clone, Default)]
pub struct ArtModel {
    pub num_patches: usize,
    /// 逃逸射线数（诊断：几何开口的直接指标）
    pub raw_escaped: usize,
    /// 发射的射线总数
    pub raw_total_rays: usize,
    /// Number of empty columns filled during assembly, before band weighting.
    pub diffuse_columns_filled: usize,
    pub specular_columns_filled: usize,
    /// 可见路径数（= 非零 `path_lengths` 的个数）
    pub num_paths: usize,
    /// 每条路径的长度（米）
    pub path_lengths: Vec<f64>,
    /// 每条路径的 etendue（`π·A·G`）
    pub path_etendues: Vec<f64>,
    /// 每条路径的延迟（秒）
    pub path_delays: Vec<f64>,
    /// `patch × patch` → 路径编号（**1 起，0 = 无效**，与 raves 一致）
    pub path_indexing: Vec<i32>,
    /// 每个频段的完整反射核（`num_paths × num_paths`，CSR）
    pub band_kernels: Vec<BandKernel>,
    /// 归一化后的漫反射子核（稀疏，构图用）
    pub diffuse_sub: SparseKernel,
    /// 归一化后的镜面反射子核（稀疏）
    pub specular_sub: SparseKernel,
    /// 每条路径的「出发 patch」（`path_indexing` 反查）
    pub path_from_patch: Vec<usize>,
    /// 每个 patch 用的材质下标（`Materials.materials` 的键序）
    pub patch_material: Vec<usize>,
    // ⚠️ 原来这里还有 `raw_diffuse`/`raw_specular`（n²×n² 稠密，标称"诊断用"）。
    // 它们名义上 lazy calloc，但每次写都落在 1.1 TB 虚拟地址空间的不同页上
    // ⇒ 采样一加密就真占内存（实测 SIGKILL）。诊断请用下面的 `raw_stats`。
    /// **诊断用**：原始 `diffuse`/`specular` 的非零统计（不算矩阵）
    pub raw_stats: (usize, usize),
    /// **诊断用**：可见性掩码（n²）
    pub raw_visible: Vec<bool>,
    /// 诊断：列和的偏差（应接近 1）
    pub column_sum_max_dev: f64,
    /// `[EVAL18 §4quinquies]` etendue 加权平均自由程，**双向可见取交集**口径（raves 原样）
    pub mfp_intersect: f64,
    /// 同上，**并集**口径（互易性；缺向用单向值填）
    pub mfp_union: f64,
    /// **压缩顺序**（扁平 k 升序）—— 压缩核的行列都用它
    pub keep_order: Vec<usize>,
    /// `path_indexing` 编号顺序（i 优先）—— raves 用它做「出射路径号」
    pub reg_order: Vec<usize>,
}

#[derive(Debug, Clone, Default)]
pub struct BandKernel {
    pub center_hz: f64,
    pub kernel: crate::bundle::Csr,
}

/// 路径编号：`i + j·num_patches`（**列优先**，`compute_ART.py:320`）。
#[inline]
pub fn path_index(i: usize, j: usize, num_patches: usize) -> usize {
    i + j * num_patches
}

/// 从原始累加量构造 `path_lengths` / `etendues` / `diffuse` / `specular`。
///
/// 这个函数**不投射线**，只做 raves 的算术 —— 所以它既能配 CPU 实现，
/// 也能配 GPU 实现（只要 GPU 给出同样的 `RawAccum`）。
pub fn assemble(
    raw: &RawAccum, mesh: &Mesh, rays_per_hemisphere: usize, points_per_sqm: f64,
    sound_speed: f64,
) -> Result<ArtModel> {
    // 默认口径 = 与旧行为（未设任何环境变量）**逐位一致**
    assemble_with(raw, mesh, rays_per_hemisphere, points_per_sqm, sound_speed,
                  &ArtOpts::default())
}

impl ArtOpts {
    /// 见 [`assemble`]；这里只是把方法挂到 opts 上方便调用。
    pub fn assemble(
        &self, raw: &RawAccum, mesh: &Mesh, rays_per_hemisphere: usize,
        points_per_sqm: f64, sound_speed: f64,
    ) -> Result<ArtModel> {
        assemble_with(raw, mesh, rays_per_hemisphere, points_per_sqm, sound_speed, self)
    }
}

/// 带显式选项的版本（真正实现）。
pub fn assemble_with(
    raw: &RawAccum, mesh: &Mesh, rays_per_hemisphere: usize, points_per_sqm: f64,
    sound_speed: f64, opts: &ArtOpts,
) -> Result<ArtModel> {
    let np = raw.points_per_patch.len();
    if raw.hits.len() != np || raw.distances.len() != np || raw.cosines.len() != np {
        return Err(format!(
            "RawAccum 第一维不一致：points {} hits {} dist {} cos {}",
            np, raw.hits.len(), raw.distances.len(), raw.cosines.len()
        ));
    }
    for i in 0..np {
        if raw.hits[i].len() != np || raw.distances[i].len() != np || raw.cosines[i].len() != np {
            return Err(format!("RawAccum[{i}] 第二维不是 {np}"));
        }
        let _ = &raw.specular[i];     // 稀疏表，无需形状校验
    }
    let n_total: usize = raw.points_per_patch.iter().sum();
    let _ = points_per_sqm;

    // patch 面积
    let mut area = vec![0.0f64; np];
    for t in 0..mesh.num_triangles() {
        area[mesh.patch_ids[t] as usize] += mesh.tri_area(t) as f64;
    }

    // ── path_lengths / etendues / 两个核 ──
    let n2 = np * np;
    let mut path_lengths = vec![0.0f64; n2];
    let mut path_etendues = vec![0.0f64; n2];
    // ⚠️ 不再分配 `n2 × n2` 稠密矩阵（CR4：n2=374 544 ⇒ n2² = 1.4e11 项）。
    // 改成先收集 (ij, hi, 值) 的原始三元组，等可见性定下来再映射成稀疏核。
    // 非零个数 ≈ 路径数 × 平均可见出射数，实测 CR4 约 12 万条。

    // ⚠️ 只遍历**非零**目标（原来对每个 (i,j) 都扫满 np 个 h，是 O(np³)：
    // CR4 的 np=612 ⇒ 612×612×612 = 2.3 亿次空转，实测占掉固定开销 40 s 的大部分，
    // 且每次都要查一次 `hits`/`specular`）。改成先列出每行的非零项，**顺序仍是
    // j / h 升序**，所以输出与旧实现逐位一致（已用 md5 对拍过）。
    let mut nz_of_row: Vec<Vec<usize>> = vec![Vec::new(); np];
    for i in 0..np {
        for j in 0..np {
            if raw.hits[i][j] != 0.0 { nz_of_row[i].push(j) }
        }
    }
    let mut triples: Vec<(usize, usize, f64, f64)> = Vec::new();
    for i in 0..np {
        if n_total == 0 { break }
        // ⚠️ 用**本 i 的**采样点数做分母（raves `:391` 的 `num_points`）
        let pts_i = raw.points_per_patch[i].max(1) as f64;
        for &j in &nz_of_row[i] {
            let ij = path_index(i, j, np);
            path_lengths[ij] = raw.distances[i][j] / raw.hits[i][j];
            // etendue = π·A_i·Σcos_(i,j) / (rays·points_i)
            path_etendues[ij] = std::f64::consts::PI * area[i] * raw.cosines[i][j]
                                 / (rays_per_hemisphere as f64 * pts_i);
            for &h in &nz_of_row[i] {
                let hi = path_index(h, i, np);
                // diffuse：不需要因子 2（每条射线既算 main 又算 specular）
                //
                // ✅ `[2026-12-15 清理，`PLAN22_4` 的 I4]` 这里原来留着一大段
                // 「diffuse 的行列方向：已知未完全对上（见 NOTE_art_interface §8）」
                // 的**过时**注释，声称"`[ij,hi]` 与 `[hi,ij]` 两者都不完整、
                // 端到端 T60 因此差 35%"。
                //
                // 那个结论**已被 `S0-B` 解决**（`PLAN22_3 §1` 的 B-1/B-2）：
                //   * 真因是 `% np` 取错了反射面（`kernel.rs:543`，应是 `/ np`）；
                //   * 以及 `path_indexing` 与压缩核用了**两套排列**。
                // 现在的排布是 `[ij, hi]`（`ij` = 出发对、`hi` = 到达对），
                // 与 `keep_idx`（扁平 `k = i + j·np` 升序）**同一套压缩序**，
                // 相关 0.999981、|偏差|中位 0.00228（多材质异散射测试见
                // `tests/art_material_attribution.rs`）。
                // ⛔ 不要再按那段旧注释去"换排列"——换了才会退回到 10 % 共同非零。
                // 存成 (ij, hi, D 值, S 值)；可见性确定后再过滤/映射
                triples.push((
                    ij, hi,
                    raw.cosines[i][j] / (rays_per_hemisphere as f64 * pts_i),
                    // specular：cum_specular 已含因子 2
                    raw.specular[i].get(&(j as u32, h as u32)).copied().unwrap_or(0.0)
                        / raw.hits[i][h],
                ));
            }
        }
    }

    // ── 可见性筛选 + 长度/etendue 双向合并（raves `:411-441` 原本是 `a && b` + 平均）──
    //
    // ⚠️⚠️ `[2026-12-15，EVAL18 §4quinquies]` **`a && b` 不是几何判据，是采样噪声过滤器**：
    // 几何可见性**互易**（i 看得见 j ⇔ j 看得见 i），所以"只有一个方向被采到"纯粹是采样不足
    // （小 patch 立体角小、掠射角度易被共面跳过），把它当成"不可见"会丢掉真实路径。
    //
    // `[实测 CR4]` 48 311 个有命中的对里只有 7 754 个双向都被采到 ⇒ 砍掉 **84 %**，且
    // MFP 从 **5.294 m** 抬到 **6.127 m**（+16 %），再经双向平均抬到 **6.473 m**（+22 %）；
    // 而该网格的真实 MFP（独立 MC 余弦加权弦长）= **5.689 m**、`4V_mesh/S` = **5.694 m**。
    // ⇒ 这就是 CR4 上 T 偏长（uniform-α 下 T/Eyring = 1.263）的**主因**。
    //
    // `RART_VISIBILITY=union` 改为并集，并对缺向用单向值填补（互易性）。
    // **默认仍是 `intersect`**（与 raves 对拍时口径必须一致），但两种口径的 MFP 都会打印出来。
    let use_union = opts.visibility == Visibility::Union;
    let mut visible = vec![false; n2];
    for j in 0..np { for i in 0..np {
        let a = path_lengths[path_index(i, j, np)] != 0.0;
        let b = path_lengths[path_index(j, i, np)] != 0.0;
        visible[path_index(i, j, np)] = if use_union { a || b } else { a && b };
    }}
    let mut mean_len = vec![0.0f64; n2];
    let mut mean_et = vec![0.0f64; n2];
    for j in 0..np { for i in 0..np {
        let k = path_index(i, j, np);
        let kr = path_index(j, i, np);
        let (la, lb) = (path_lengths[k], path_lengths[kr]);
        let (ea, eb) = (path_etendues[k], path_etendues[kr]);
        if la != 0.0 && lb != 0.0 {
            mean_len[k] = (la + lb) / 2.0;
            mean_et[k] = (ea + eb) / 2.0;
        } else if la != 0.0 {
            // 互易性：几何上 i↔j 是同一条路径，缺的那一向用这一向的值
            mean_len[k] = la; mean_et[k] = ea;
        } else {
            mean_len[k] = lb; mean_et[k] = eb;
        }
    }}
    // 诊断：两种可见性口径下的 etendue 加权平均自由程（只在并集口径下才有意义地不同）
    let mfp_of = |vis: &[bool], len: &[f64], et: &[f64]| -> f64 {
        let (mut n, mut d) = (0.0f64, 0.0f64);
        for k in 0..n2 { if vis[k] && et[k] > 0.0 { n += et[k] * len[k]; d += et[k] } }
        if d > 0.0 { n / d } else { f64::NAN }
    };

    // ── 抽出有效路径、压缩成 num_paths × num_paths ──
    //
    // ⚠️⚠️⚠️ **这里有两套【不同】的索引顺序，绝不能共用一个 `keep_idx`**
    //
    // | 用途 | raves 的做法 | 顺序 |
    // |---|---|---|
    // | **压缩核**（矩阵行列）| `kernel[vis][:, vis]`（布尔掩码作用于**扁平**数组）| **扁平 k 升序** |
    // | **`path_indexing` 编号** | `for i: for j:` | **i 优先** |
    //
    // raves 里 `path_lengths` / `diffuse_kernel` 都是 `num_paths` 的**扁平**数组，
    // 而 `k = path_index(i,j) = i + j·np`；布尔掩码 `arr[mask]` 走的是
    // **`k = 0,1,2,…` 升序**，即 **j 优先**。
    // 但 `path_indexing` 那一段是手写的 `for i: for j:`（i 优先）。
    //
    // `[实测]`（穷举 8 种组合后唯一命中的一种）：
    // 压缩用扁平 k 升序 + 布局 `kernel[行=k, 列=k]` ⇒
    // 与 raves 的 diffuse **共同非零 1200/1200、相关 0.999981、|偏差|中位 0.00228**。
    //
    // 而共用 i 优先顺序时：共同非零只剩 **120/1200（10%）**，相关 0.58 ——
    // 尽管 nnz 和均值完全相同（1200、1.0e-1）。这就是 T60 差 35% 的真因。
    //
    // ⇒ **`keep_idx` 管压缩（扁平 k 升序）**，**`reg_order` 管编号（i 优先）**。
    let mut keep_idx: Vec<usize> = Vec::new();
    let mut map = vec![usize::MAX; n2];
    for k in 0..n2 {
        if visible[k] {
            map[k] = keep_idx.len();
            keep_idx.push(k);
        }
    }
    let nv = keep_idx.len();

    // ⚠️⚠️ `[2026-12-14 修 · `S0-B` / `REV-F3-B`]` **`path_indexing` 必须与核共用同一套压缩序**
    //
    // 核（`band_kernels` / `diffuse_sub` / `specular_sub` / `path_lengths` / `path_delays`）
    // 全部按 `keep_idx`（**扁平 `k = i + j·np` 升序**）排布；而从核算出的
    // `Mode::left` / `Mode::right` 的下标也等于这套顺序。
    //
    // 旧实现让 `path_indexing` 另用一套 **i 优先**（`for i { for j }`）的编号。
    // `[实测]` 在 CR2（194 patch）上两套顺序 **15586/15587 个位置不同** ⇒
    // `.sabundle` 的 `PathTable` 与特征向量**全局错位**，运行时会把某对 patch
    // 的模态权重打到另一对上。
    //
    // ⚠️ 关于 raves：`NOTE_art_interface §7.6 #7` 记着"raves 用 `path_indexing.data`
    // （i 优先）去索引 flat 压缩矩阵的列"。**那句话本身就是 raves 的内部不一致**，
    // 我们**不照抄**——产物必须自洽（`PathTable` 是给运行时用的，不是给 raves 看的）。
    // `reg_order` 字段保留，但**只作诊断**（raves 的 i 优先遍历顺序），不参与编号。
    let mut reg_order: Vec<usize> = Vec::new();
    for i in 0..np {
        for j in 0..np {
            let k = path_index(i, j, np);
            if visible[k] { reg_order.push(k) }
        }
    }
    debug_assert_eq!(reg_order.len(), nv);

    let mut path_indexing = vec![0i32; n2];
    for k in 0..n2 {
        if map[k] != usize::MAX {
            // 1 起（0 = 无效），与 `PathTable` / raves 的 index 约定一致
            path_indexing[k] = (map[k] + 1) as i32;
        }
    }
    let pl: Vec<f64> = keep_idx.iter().map(|&k| mean_len[k]).collect();
    let pe: Vec<f64> = keep_idx.iter().map(|&k| mean_et[k]).collect();
    let pd: Vec<f64> = pl.iter().map(|&l| l / sound_speed).collect();

    // 压缩核（同时做**列归一化**，raves `:462-467`）
    //
    // ⚠️ 稀疏组装（原来这里是 `nv × nv` 稠密）：CR4 nv=8 729 ⇒ 每个 609 MB。
    // 语义与稠密版完全一致：只保留**两端路径都可见**的 (ij, hi)，再按列归一化。
    let mut d_sub = SparseKernel::new(nv);
    let mut s_sub = SparseKernel::new(nv);
    for &(ij, hi, vd, vs) in &triples {
        let (mi, mj) = (map[ij], map[hi]);
        if mi == usize::MAX || mj == usize::MAX { continue }
        // 仅存非零项：避免 `(mj, 0.0)` 污染稀疏结构或在补空列后与 `(mj, v)` 形成重复键
        if vd != 0.0 { d_sub.rows[mi].push((mj as u32, vd)); }
        if vs != 0.0 { s_sub.rows[mi].push((mj as u32, vs)); }
    }
    // 行内按列号排序（band kernel 组装与 mtx 输出都假定升序）
    for k in [&mut d_sub, &mut s_sub] {
        for r in k.rows.iter_mut() { r.sort_unstable_by_key(|e| e.0) }
    }
    // ⚠️ 顺序很重要：先补空列，再归一化。全零列归一化会被跳过（`s.abs() > 1e-12`
    // 那道保护），补完才有意义。
    // `[B-8]` diffuse 的空列（并集口径下 15–38 %）用"平均列"补，保能量。
    // 默认关闭；`RART_FILL_EMPTY_DIFFUSE=1` 开启。
    let d_filled = if opts.fill_empty_diffuse {
        d_sub.fill_empty_columns_with_mean()
    } else { 0 };
    if d_filled > 0 {
        println!("  ⚠️ diffuse 有 {d_filled} 列整列为零（能量黑洞）⇒ 已用平均列填充");
    }
    let s_filled = s_sub.fill_empty_columns_from(&d_sub);
    let col_sum_dev = d_sub.normalize_columns().max(s_sub.normalize_columns());
    d_sub.validate_strictly_sorted()?;
    s_sub.validate_strictly_sorted()?;
    if s_filled > 0 {
        println!("  ⚠️ 镜面子核有 {s_filled} 列整列为零（镜面联合直方图欠采样）⇒ 已用漫射同列填充");
    }
    let raw_stats = (d_sub.nnz(), s_sub.nnz());


    Ok(ArtModel {
        num_patches: np,
        raw_escaped: raw.escaped,
        raw_total_rays: raw.total_rays,
        diffuse_columns_filled: d_filled,
        specular_columns_filled: s_filled,
        num_paths: nv,
        path_lengths: pl,
        path_etendues: pe,
        path_delays: pd,
        path_indexing,
        band_kernels: Vec::new(), // 由 build_band_kernels 填
        diffuse_sub: d_sub,
        specular_sub: s_sub,
        // 出发 patch = path_index 的 `j`（`k = i + j·np` ⇒ `j = k / np`）
        // ⚠️⚠️ `k = path_index(i, j) = i + j·np`，所以：
        //   **`k % np = i`（出发 patch）**
        //   **`k / np = j`（接收 patch）**
        //
        // raves 的材质权重是按**出射**（列）施加的
        // （`reflection_kernel[:, all_outgoing_paths_from_i]`，
        //  `compute_ART.py:920`）⇒ 必须用 `i`，即 **`k % np`**。
        //
        // `[实测]` 我原来写 `k / np`（= j，接收 patch）⇒ 材质系数按**错误的一侧**
        // 施加 ⇒ 逐列反解 raves 的 band 核时，"D 系数/S 系数"精确吻合
        // （残差 1e-17）但**列归属错**，表现为少数行整体差 **1.5~2.0 倍**
        // （那是两个 patch 的 s 相差 2 倍时），端到端 T60 差 35%。
        path_from_patch: keep_idx.iter().map(|&k| k % np).collect(),
        keep_order: keep_idx.clone(),
        reg_order,
        patch_material: vec![], // 由调用方填
        raw_stats,
        raw_visible: visible,
        column_sum_max_dev: col_sum_dev,
        mfp_intersect: mfp_of(&{ let mut v = vec![false; n2];
            for j in 0..np { for i in 0..np {
                let a = path_lengths[path_index(i, j, np)] != 0.0;
                let b = path_lengths[path_index(j, i, np)] != 0.0;
                v[path_index(i, j, np)] = a && b; } } v }, &mean_len, &mean_et),
        mfp_union: mfp_of(&{ let mut v = vec![false; n2];
            for j in 0..np { for i in 0..np {
                let a = path_lengths[path_index(i, j, np)] != 0.0;
                let b = path_lengths[path_index(j, i, np)] != 0.0;
                v[path_index(i, j, np)] = a || b; } } v }, &mean_len, &mean_et),
    })
}

/// 逐频段合成完整反射核（raves `:904-945`）。
///
/// # 公式
///
/// ```text
/// coeff_d = s_i·(1−α_i)      // 漫反射
/// coeff_s = (1−s_i)·(1−α_i)  // 镜面
/// A[m, n] = coeff_d(m)·D[m,n] + coeff_s(m)·S[m,n]
/// A[:, n] *= air_gain(path_n)     // 空气吸收按**列**缩放
/// ```
///
/// 其中 `m` 是路径 `(i,j)`、`i` 是**出发 patch**（能量从这里离开）。
/// `air_at`：空气吸收的取值频率 = `fc / air_at`。
///
/// | `air_at` | 取值频率 | 谁用 |
/// |---|---|---|
/// | `√2` | 频段**下边界** `fc/√2` | raves（`air_absorption_tools.py:139`）|
/// | `1.0` | **中心** `fc` | **BRAS 拟合 `fitted_estimates` 时用的** |
///
/// `[实测]` 用 BRAS 的 α 做 Eyring，`air_at=1.0` 让六个频段**全部落在 0.5% 内**
/// （`air_at=√2` 时 4 kHz 偏 +18%）。物理上 `1.0` 也更合理：倍频程内
/// 空气吸收 ∝ f²，能量加权平均频率 ≈ 1.08·fc，远高于下边界。
pub fn build_band_kernels(
    model: &mut ArtModel, materials: &Materials,
    humidity: f64, temperature: f64, pressure: f64,
) -> Result<()> {
    // `S0-C`：默认改为中心频率（原来是 `√2` = 下边界，4 kHz 偏 +16.3 %）
    let p = crate::phys::air::AirParams {
        temperature_c: temperature, relative_humidity_pct: humidity,
        pressure_kpa: pressure, band_eval: crate::phys::air::BandFreqEval::Center,
    };
    build_band_kernels_air(model, materials, p)
}

/// 同 `build_band_kernels`，但显式指定空气吸收的取值频率除数（见上表）。
pub fn build_band_kernels_at(
    model: &mut ArtModel, materials: &Materials,
    humidity: f64, temperature: f64, pressure: f64, air_at: f64,
) -> Result<()> {
    // 兼容入口：`air_at = √2` ⇒ 下边界（raves 口径），`1.0` ⇒ 中心。
    // ⚠️ `S0-C` 起**生产路径**应改用 [`build_band_kernels_air`]，默认中心频率。
    let band_eval = if (air_at - 1.0).abs() < 1e-12 {
        crate::phys::air::BandFreqEval::Center
    } else {
        crate::phys::air::BandFreqEval::LowerBoundary
    };
    let p = crate::phys::air::AirParams {
        temperature_c: temperature, relative_humidity_pct: humidity,
        pressure_kpa: pressure, band_eval,
    };
    build_band_kernels_air(model, materials, p)
}

/// **生产入口**（`S0-C`）：空气吸收由 [`crate::phys::air::AirParams`] 单一决定。
pub fn build_band_kernels_air(
    model: &mut ArtModel, materials: &Materials,
    air_params: crate::phys::air::AirParams,
) -> Result<()> {
    let nv = model.num_paths;
    if nv == 0 { return Err("没有可见路径".into()) }
    let nb = materials.band_centers_hz.len();
    if nb == 0 { return Err("材质表没有频段".into()) }

    // 路径 → 出发 patch 在 Materials 里的材质名（按 mesh 的 material_ids）
    // ⚠️ `assemble` 只给了 patch 号；patch→材质需要 mesh。这里用「每个 patch 的第一个三角形」。
    // 调用方已在 `ArtModel::path_from_patch` 里给出 patch 号，
    // 材质下标由 `patch_material` 提供（见 `assemble` 的调用方）。
    if model.patch_material.len() != model.num_patches {
        return Err(format!(
            "patch_material 长度 {} ≠ num_patches {}",
            model.patch_material.len(), model.num_patches
        ));
    }

    let mut out = Vec::with_capacity(nb);
    for bi in 0..nb {
        // 预取每个 patch 在该频段的 (α, s)
        let mut alpha = vec![0.0f64; model.num_patches];
        let mut scat = vec![0.0f64; model.num_patches];
        for p in 0..model.num_patches {
            let mid = model.patch_material[p];
            let (_, m) = materials.materials.iter().nth(mid)
                .ok_or_else(|| format!("材质下标 {mid} 越界"))?;
            alpha[p] = m.absorption.get(bi).copied().unwrap_or(0.0);
            scat[p] = materials.scattering_of(m).get(bi).copied().unwrap_or(0.0);
        }

        // 空气吸收：口径由 `AirParams.band_eval` 决定。
        //
        // ⚠️ `[S0-C]` 默认 **Center**（`fc`）——BRAS 的 `fitted_estimates` 就是按中心拟合的；
        // 用 `fc/√2`（raves 口径）在 4 kHz 上会让 T20 偏 **+16.3 %**。
        let fc = materials.band_centers_hz[bi];
        let db = air_params.db_per_m_at_band(fc);
        let mut air = vec![0.0f64; nv];
        for n in 0..nv {
            // 能量增益 = 10^(-dB·L / 10)
            air[n] = 10f64.powf(-db * model.path_lengths[n] / 10.0);
        }

        // 组装 CSR（行 = m，列 = n）
        //
        // ⚠️⚠️ **材质权重按【列】施加**（raves `compute_ART.py:920`
        // `reflection_kernel[:, all_outgoing_paths_from_i]`）——
        // 列 n 的出发 patch 由 `path_from_patch[n]` 给出。
        // 我原来按**行**加权，方向错了。
        let mut indptr = vec![0u32; nv + 1];
        let mut indices = Vec::new();
        let mut data = Vec::new();
        for m in 0..nv {
            // 只遍历两行稀疏结构的并集（原来扫满 nv 列，nv² = 7 600 万次）
            let mut cand: Vec<u32> = model.diffuse_sub.rows[m].iter().map(|e| e.0)
                .chain(model.specular_sub.rows[m].iter().map(|e| e.0)).collect();
            cand.sort_unstable();
            cand.dedup();
            for n in cand {
                // 列 n 对应到达路径 `hi = h + i·np`（反射发生在 patch `i = keep_order[n] / np`）
                //
                // ⚠️⚠️⚠️ **这里曾经用错过两套顺序，代价很大**：
                //
                // 矩阵的列索引是由 `keep_order`（**扁平 k 升序**）建立的
                // （见上面压缩核那段：`d_sub[ni*nv + nj] = diffuse[oi*n2 + oj]`，
                //  `oi/oj` 都来自 `keep_idx`）。所以列的出发 patch 必须用
                // **同一套** `keep_order[n]`。
                //
                // 我一度改成 `reg_order[n]`（`path_indexing` 的 **i 优先**顺序），
                // 理由是"raves 用 `path_indexing.data` 索引列"。那是**误读**：
                // raves 里 `path_indexing` 和 `diffuse_kernel` 的列都来自
                // 同一个布尔掩码 `kernel[vis][:,vis]`，本来就是**同一套**顺序。
                //
                // `[实测]` 两套顺序的后果（29 patch 场景）：
                //   - 纯鞋盒时两者**恰好一致**（i 优先与扁平 k 升序在 24 patch 下同序），
                //     所以之前的测试全过、看不出问题；
                //   - 加入室内物体（29 patch）后**完全不同**：前 30 列的出发 patch
                //     无一相符（`keep` 给 4,5,6…；`reg` 给 0,1,1…）。
                //   - 症状：**所有列的列和都等于 `1−α_concrete`**（0.9315），
                //     板（α=0.41）与泡棉（α=0.20）的材质**从未被用上**。
                //
                // ⇒ 必须用 `keep_order`。这也是为什么 T60 之前一直偏长（吸声不足）。
                let i = model.keep_order[n as usize] / model.num_patches;
                let cd = scat[i] * (1.0 - alpha[i]);
                let cs = (1.0 - scat[i]) * (1.0 - alpha[i]);
                let d = model.diffuse_sub.get(m, n as usize);
                let sp = model.specular_sub.get(m, n as usize);
                let v = (cd * d + cs * sp) * air[n as usize];
                if v != 0.0 {
                    indices.push(n);
                    data.push(v as f32);
                }
            }
            indptr[m + 1] = indices.len() as u32;
        }
        let csr = crate::bundle::Csr { rows: nv, cols: nv, indptr, indices, data };
        csr.validate()?;
        out.push(BandKernel { center_hz: fc, kernel: csr });
    }
    model.band_kernels = out;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 路径编号必须列优先：`path_index(i,j) = i + j·np`。
    #[test]
    fn path_index_is_column_major() {
        assert_eq!(path_index(0, 0, 3), 0);
        assert_eq!(path_index(1, 0, 3), 1);
        assert_eq!(path_index(0, 1, 3), 3);
        assert_eq!(path_index(2, 2, 3), 8);
    }

    /// **判据（`PLAN22_6 Phase 0`）**：`SparseKernel` 补空列时绝不许留下重复列号。
    ///
    /// 复现 `U-5 / U-6` 根因：行内先有显式 `(j, 0.0)`，补空列再写入 `(j, v)`；
    /// 必须做到严格有序无重复，且 `get(r, c)` 与遍历全行累加逐位一致。
    #[test]
    fn sparse_kernel_fill_has_no_duplicate_keys() {
        let mut d = SparseKernel::new(4);
        let mut s = SparseKernel::new(4);
        for r in 0..4 {
            for c in 0..4 {
                d.rows[r].push((c as u32, (r + c + 1) as f64));
                // 列 1、3 是空列，但预先塞入显式 0.0（模拟旧 assemble_with 行为）
                let sv = if c == 1 || c == 3 { 0.0 } else { (r + 1) as f64 };
                s.rows[r].push((c as u32, sv));
            }
        }
        let filled = s.fill_empty_columns_from(&d);
        assert_eq!(filled, 2, "列 1 与列 3 应被识别为空列");
        s.validate_strictly_sorted().expect("fill_empty_columns_from 后不许有重复键");
        s.normalize_columns();

        // 逐元素校验：get(r, c) 必须与直接扫描该行该列的和一致
        for r in 0..4 {
            for c in 0..4 {
                let scan: f64 = s.rows[r].iter().filter(|e| e.0 == c as u32).map(|e| e.1).sum();
                let got = s.get(r, c);
                assert!((got - scan).abs() < 1e-15, "row {r} col {c}: get={got} ≠ scan={scan}");
                assert!(got > 0.0, "补齐并归一化后 ({r},{c}) 不应为 0");
            }
        }

        // 同样验证 fill_empty_columns_with_mean
        let mut dm = SparseKernel::new(3);
        for r in 0..3 {
            dm.rows[r].push((0, 1.0));
            dm.rows[r].push((1, 0.0)); // 显式零项
            dm.rows[r].push((2, 2.0));
        }
        let f2 = dm.fill_empty_columns_with_mean();
        assert_eq!(f2, 1);
        dm.validate_strictly_sorted().expect("fill_empty_columns_with_mean 后不许有重复键");
        for r in 0..3 {
            assert!(dm.get(r, 1) > 0.0, "均列填充后 ({r},1) 不应被 (1,0.0) 遮蔽");
        }
    }

    /// 构造一个 24 patch（每面 2×2 切分）的闭合鞋盒，朝内法向，两种低散射材质。
    fn subdivided_box_mesh() -> Mesh {
        let mut vertices = Vec::new();
        let mut triangles = Vec::new();
        let mut patch_ids = Vec::new();
        let mut material_ids = Vec::new();
        let mut add_quad = |p0: [f32; 3], p1: [f32; 3], p2: [f32; 3], p3: [f32; 3], pid: u32, mid: u32| {
            let base = (vertices.len() / 3) as u32;
            for p in [p0, p1, p2, p3] { vertices.extend_from_slice(&p); }
            triangles.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
            patch_ids.push(pid); patch_ids.push(pid);
            material_ids.push(mid); material_ids.push(mid);
        };
        let (lx, ly, lz) = (8.0f32, 6.0f32, 4.0f32);
        let mut pid = 0u32;
        for u in 0..2 {
            for v in 0..2 {
                let (u0, u1) = (u as f32 * 0.5, (u + 1) as f32 * 0.5);
                let (v0, v1) = (v as f32 * 0.5, (v + 1) as f32 * 0.5);
                // z=0 (+z 内法向)
                add_quad([u0*lx, v0*ly, 0.0], [u1*lx, v0*ly, 0.0], [u1*lx, v1*ly, 0.0], [u0*lx, v1*ly, 0.0], pid, 0); pid += 1;
                // z=lz (-z 内法向)
                add_quad([u0*lx, v0*ly, lz], [u0*lx, v1*ly, lz], [u1*lx, v1*ly, lz], [u1*lx, v0*ly, lz], pid, 1); pid += 1;
                // y=0 (+y 内法向)
                add_quad([u0*lx, 0.0, v0*lz], [u0*lx, 0.0, v1*lz], [u1*lx, 0.0, v1*lz], [u1*lx, 0.0, v0*lz], pid, 0); pid += 1;
                // y=ly (-y 内法向)
                add_quad([u0*lx, ly, v0*lz], [u1*lx, ly, v0*lz], [u1*lx, ly, v1*lz], [u0*lx, ly, v1*lz], pid, 1); pid += 1;
                // x=0 (+x 内法向)
                add_quad([0.0, u0*ly, v0*lz], [0.0, u1*ly, v0*lz], [0.0, u1*ly, v1*lz], [0.0, u0*ly, v1*lz], pid, 0); pid += 1;
                // x=lx (-x 内法向)
                add_quad([lx, u0*ly, v0*lz], [lx, u0*ly, v1*lz], [lx, u1*ly, v1*lz], [lx, u1*ly, v0*lz], pid, 1); pid += 1;
            }
        }
        Mesh { vertices, triangles, patch_ids, material_ids }
    }

    /// **端到端能量守恒守卫（`PLAN22_6 Phase 0`）**：
    /// 在低射线密度（故意触发镜面空列补齐）+ 低散射（`s=0.05`）下，
    /// 逐频段反射核 `A` 的**每一列列和**必须精确等于 `(1 - α_i) · air[n]`（误差 `< 1e-4`）。
    ///
    /// 只要 `SparseKernel` 出现重复键，低散射补齐列就会崩到 `0.05·(1-α)`，本测试立刻红灯。
    #[test]
    fn band_kernel_column_sums_match_absorption_and_air() {
        use crate::bundle::{Material, Materials};
        use crate::phys::air::{AirParams, BandFreqEval};
        use crate::room::art::full_integrate::{integrate_full_air_opts, SkipMode};
        use crate::room::art::sampler::SamplerStyle;

        let mesh = subdivided_box_mesh();
        let mut map = std::collections::BTreeMap::new();
        map.insert("a_concrete".to_string(), Material {
            absorption: vec![0.08, 0.07, 0.07, 0.06, 0.05, 0.05],
            scattering: vec![0.05, 0.05, 0.05, 0.05, 0.06, 0.08],
            transmission_loss: vec![],
        });
        map.insert("b_panel".to_string(), Material {
            absorption: vec![0.15, 0.20, 0.25, 0.22, 0.18, 0.16],
            scattering: vec![0.05, 0.10, 0.15, 0.20, 0.25, 0.30],
            transmission_loss: vec![],
        });
        let mats = Materials {
            band_centers_hz: vec![125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0],
            materials: map,
        };
        let air = AirParams {
            temperature_c: 20.9,
            relative_humidity_pct: 37.5,
            pressure_kpa: 101.325,
            band_eval: BandFreqEval::Center,
        };
        // 低采样刻意制造大量镜面空列
        let model = integrate_full_air_opts(
            SamplerStyle::Raves, &mesh, &mats, 0.25, 8, air,
            SkipMode::PerPatch, &ArtOpts::default(),
        ).expect("ART 积分失败");
        assert!(model.num_paths > 50, "路径数过少: {}", model.num_paths);
        model.diffuse_sub.validate_strictly_sorted().expect("diffuse_sub 应无重复键");
        model.specular_sub.validate_strictly_sorted().expect("specular_sub 应无重复键");

        let mat_list: Vec<&Material> = mats.materials.values().collect();
        for (bi, bk) in model.band_kernels.iter().enumerate() {
            let db = air.db_per_m_at_band(bk.center_hz);
            let mut col_sums = vec![0.0f64; model.num_paths];
            for r in 0..bk.kernel.rows {
                let s = bk.kernel.indptr[r] as usize;
                let e = bk.kernel.indptr[r + 1] as usize;
                for k in s..e {
                    col_sums[bk.kernel.indices[k] as usize] += bk.kernel.data[k] as f64;
                }
            }
            for n in 0..model.num_paths {
                let reflect_patch = model.keep_order[n] / model.num_patches;
                let mid = model.patch_material[reflect_patch];
                let a = mat_list[mid].absorption[bi];
                let air_g = 10f64.powf(-db * model.path_lengths[n] / 10.0);
                let want = (1.0 - a) * air_g;
                let err = (col_sums[n] - want).abs();
                assert!(
                    err < 1e-4,
                    "band {} ({} Hz) col {n}: 列和 {:.6} ≠ 理论 {:.6}（差 {:.2e}）",
                    bi, bk.center_hz, col_sums[n], want, err
                );
            }
        }
    }
}

/// 把「本地点 id → 材质名」重映射成 **`materials.csv` 的键序下标**。
///
/// # 为什么必须有这个函数（`S0-B` / `REV-F4`，2026-12-14）
///
/// ART 积分在 [`build_band_kernels_at`] 里用
/// `materials.materials.iter().nth(mid)` 取材质 —— 那是 **`BTreeMap`（字典序）的全表序**。
/// 而 baker 的两个 OBJ 解析器（`cmd_art`、`load_raves_obj`）却按
/// **"该 OBJ 里出现过的材质名"排序**赋下标。
///
/// 两者只有在「CSV 恰好只含 OBJ 用到的材质」时才一致。一旦用的是公共材质库
/// （例如标准建材 8 种、房间只用 3 种），**所有 patch 的 α/s 都会静默错配**，
/// 而没有任何报错。
///
/// # 判据（调用方必须用）
///
/// OBJ 里出现、但 `materials.csv` 里没有的材质名 ⇒ **必须报错退出**，
/// 不能"默认为 0 吸收"（那会让房间变成全刚性面而判据照样出数）。
pub fn material_ids_in_csv_order(
    local_names: &[String], materials: &Materials,
) -> crate::Result<Vec<u32>> {
    let csv_rank: std::collections::BTreeMap<&str, u32> = materials
        .materials
        .keys()
        .enumerate()
        .map(|(i, n)| (n.as_str(), i as u32))
        .collect();
    let mut out = Vec::with_capacity(local_names.len());
    let mut missing: Vec<&str> = Vec::new();
    for n in local_names {
        match csv_rank.get(n.as_str()) {
            Some(&r) => out.push(r),
            None => { missing.push(n.as_str()); out.push(0) }
        }
    }
    if !missing.is_empty() {
        let have: Vec<&str> = csv_rank.keys().copied().collect();
        return Err(format!(
            "OBJ 里有 {} 个材质在 materials.csv 中不存在：{:?}\n\
             materials.csv 现有：{:?}\n\
             ⇒ 若放行，这些面会按 α=0（全反射）静默计算",
            missing.len(), missing, have
        ));
    }
    Ok(out)
}

/// 从 mesh 提取「每个 patch 的材质下标」（取该 patch 第一个三角形的材质）。
pub fn patch_materials_from_mesh(mesh: &Mesh) -> Vec<usize> {
    let np = mesh.num_patches();
    let mut out = vec![usize::MAX; np];
    for t in 0..mesh.num_triangles() {
        let p = mesh.patch_ids[t] as usize;
        if out[p] == usize::MAX { out[p] = mesh.material_ids[t] as usize }
    }
    // 没有三角形的 patch 给 0（不应发生）
    for v in out.iter_mut() { if *v == usize::MAX { *v = 0 } }
    out
}
