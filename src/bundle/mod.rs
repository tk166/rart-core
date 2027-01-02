//! `.sabundle` —— 空间音频烘焙产物格式。
//!
//! # 为什么需要一个自定义格式
//!
//! 烘焙（离线，`sabake`）和运行时（`sarac` + 实时渲染）之间必须有一个**明确的契约**。
//! 用 raves 的目录格式当契约有三个问题：① 只有 CSV/MTX，读放大 ② 没有版本号
//! ③ 无法表达「材质数 ≠ 5 个倍频程」。
//!
//! # 目录布局（PLAN12 §8.2）
//!
//! ```text
//! foo.sabundle/
//!   manifest.json     # 版本、时间、工具版本、各文件校验和
//!   patches.bin       # 顶点/法向/三角形/patch 归属/材质 id（小端 f32/u32，mmap 友好）
//!   materials.json    # 材质表，**频段数任意**
//!   kernels.bin       # A 矩阵（CSR）+ 传播延迟
//!   poles.json        # 极点 λ_m、T60、左右特征向量
//!   topology.json     # 开放边、面积/体积核对等诊断量
//! ```
//!
//! # 版本策略
//!
//! `manifest.version` 是 `major.minor`。**major 不一致直接拒绝加载**；
//! minor 不一致只警告（读方能忽略未知的 optional 字段）。
//!
//! # 为什么 `patches.bin` 用二进制
//!
//! `[推断]` 大场景（CR4：5022 三角形）用 JSON 存几何约 1.5 MB 文本，
//! 解析要几十毫秒；二进制是 5022×3×3×4 B ≈ 180 KB，可直接 mmap。
//! 而 `materials.json` / `poles.json` 是**人要看**的，保持 JSON。

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// 当前写入器支持的格式版本（v1.1：向后兼容全部 v1.0 产物，新增可选元数据字段与严格校验）。
pub const FORMAT_VERSION: Version = Version { major: 1, minor: 1 };

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Version {
    pub major: u32,
    pub minor: u32,
}

impl std::fmt::Display for Version {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}.{}", self.major, self.minor)
    }
}

// ─────────────────────────────────────────────────────────────
// manifest.json
// ─────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Manifest {
    pub version: Version,
    /// ISO 8601 时间戳（写入时由 `sabake` 填）
    pub created_at: String,
    /// 生成工具与版本，例如 `sabake 0.1.0`
    pub generator: String,
    /// 各文件的大小与校验和（相对 bundle 根目录）
    pub files: BTreeMap<String, FileEntry>,
    /// 这份产物是怎么算出来的（可复现性）
    #[serde(default)]
    pub recipe: Recipe,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FileEntry {
    pub bytes: u64,
    /// FNV-1a 64 位十六进制。**不引入外部哈希依赖**，够用于检测损坏。
    pub fnv1a64: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Recipe {
    /// 房间体积 / 表面积（由几何算出）
    pub volume_m3: Option<f64>,
    pub surface_m2: Option<f64>,
    /// patch 数、三角形数、可见路径数
    pub num_patches: Option<usize>,
    pub num_triangles: Option<usize>,
    pub num_paths: Option<usize>,
    /// ART 积分的采样参数（决定精度，必须记下来）
    pub points_per_square_meter: Option<f64>,
    pub rays_per_hemisphere: Option<u32>,
    /// 频段中心频率（Hz）
    #[serde(default)]
    pub band_centers_hz: Vec<f64>,
    // ── v1.1 可选契约扩展（全部 #[serde(default)]，老 v1.0 产物无痛兼容）──
    /// 声学口径（如 `"iso"` / `"raves"`）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub convention: Option<String>,
    /// 空气吸收参数：温度（°C）、相对湿度（%）、频带取值口径（`"center"` / `"lower"`）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub air_temperature_c: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub air_humidity_pct: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub air_band_eval: Option<String>,
    /// ART 采样器与共面跳过模式
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sampler: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub skip_mode: Option<String>,
    // Effective solver parameters and fallback counts. Legacy packages omit these.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fs: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub short_delay: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nev: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub visibility: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fill_empty_diffuse: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diffuse_columns_filled: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub specular_columns_filled: Option<usize>,
    /// `patches.bin` 内容指纹（FNV-1a64），用于跨流程绑定几何版本
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub geom_hash: Option<String>,
    /// 可选参考 HRTF 标识（文件名或数据集名）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hrtf_ref: Option<String>,
}

// ─────────────────────────────────────────────────────────────
// materials.json
// ─────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Materials {
    /// **任意**频段中心频率（这是相对 raves 的关键放宽：不再限于 5 个倍频程）
    pub band_centers_hz: Vec<f64>,
    /// 材质名 → 系数
    pub materials: BTreeMap<String, Material>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Material {
    /// 吸声系数 α，长度必须 = `band_centers_hz.len()`
    pub absorption: Vec<f64>,
    /// 散射系数 s，长度同上。缺省视为 0（纯镜面），与 raves 的语义一致
    #[serde(default)]
    pub scattering: Vec<f64>,
    /// **逐带透射损失 TL（dB，正数）**。缺省**空** ⇒ 该材质**永不产生透射路径**。
    ///
    /// ⛔ `[设计红线，见 EVAL10 §2]` 透射必须由材料表**显式声明**，不许"有厚度就自动透"：
    /// BRAS CR3 有 2/10 个配置的直线穿过的是**房间自己的墙**（`plaster`），
    /// 那正确响应是绕射；若自动透射就等于让声音穿墙，房间类结果会变差。
    #[serde(default)]
    pub transmission_loss: Vec<f64>,
}

impl Materials {
    /// 检查每个材质的系数长度与频段数一致。
    ///
    /// raves 对这件事只在 CSV 解析时查（`raves_io.py:766`），
    /// 但它是**静默错位**的源头：α 少一个频段会让后面全部错位。
    pub fn validate(&self) -> Result<(), String> {
        if self.band_centers_hz.is_empty() {
            return Err("band_centers_hz 不能为空".into());
        }
        for (i, &fc) in self.band_centers_hz.iter().enumerate() {
            if !fc.is_finite() || fc <= 0.0 {
                return Err(format!("band_centers_hz[{i}] = {fc} 非法（必须有限且 > 0）"));
            }
        }
        let n = self.band_centers_hz.len();
        for (name, m) in &self.materials {
            if m.absorption.len() != n {
                return Err(format!(
                    "材质 {name} 的 absorption 长度 {} ≠ 频段数 {n}", m.absorption.len()
                ));
            }
            for (i, &a) in m.absorption.iter().enumerate() {
                if !a.is_finite() || !(0.0..=1.0).contains(&a) {
                    return Err(format!("材质 {name}.absorption[{i}] = {a} 超出 [0,1]"));
                }
            }
            // scattering 允许缺省（空 = 全 0），但非空时必须等长且在 [0,1]
            if !m.scattering.is_empty() {
                if m.scattering.len() != n {
                    return Err(format!(
                        "材质 {name} 的 scattering 长度 {} ≠ 频段数 {n}", m.scattering.len()
                    ));
                }
                for (i, &s) in m.scattering.iter().enumerate() {
                    if !s.is_finite() || !(0.0..=1.0).contains(&s) {
                        return Err(format!("材质 {name}.scattering[{i}] = {s} 超出 [0,1]"));
                    }
                }
            }
            // transmission_loss 允许缺省（空 = 不透射），非空时必须等长且有限非负
            if !m.transmission_loss.is_empty() {
                if m.transmission_loss.len() != n {
                    return Err(format!(
                        "材质 {name} 的 transmission_loss 长度 {} ≠ 频段数 {n}",
                        m.transmission_loss.len()
                    ));
                }
                for (i, &tl) in m.transmission_loss.iter().enumerate() {
                    if !tl.is_finite() || tl < 0.0 {
                        return Err(format!(
                            "材质 {name}.transmission_loss[{i}] = {tl} 非法（必须有限且 ≥ 0）"
                        ));
                    }
                }
            }
        }
        Ok(())
    }

    /// 取某材质的散射系数；缺省返回全 0。
    pub fn scattering_of<'a>(&'a self, m: &'a Material) -> std::borrow::Cow<'a, [f64]> {
        if m.scattering.is_empty() {
            std::borrow::Cow::Owned(vec![0.0; self.band_centers_hz.len()])
        } else {
            std::borrow::Cow::Borrowed(&m.scattering)
        }
    }

    /// 唯一 raves / BRAS `materials.csv` 解析器（`PLAN22_6 Phase 3 / S1-C`）：
    ///
    /// - 首行：`Frequencies,125,250,...[,transmission_loss]`；
    /// - 每个材质依次给出吸声 `α` 行、散射 `s` 行，以及可选的第三行透射损失 `TL`（dB）；
    /// - 若 `require_scatter == true`，缺少散射行将报错；否则按 `validate()` 约定视为空（全 0）。
    pub fn from_raves_csv_str(txt: &str, require_scatter: bool) -> Result<Self, String> {
        let mut lines = txt.lines().filter(|l| !l.trim().is_empty());
        let head = lines.next().ok_or("materials.csv 为空")?;
        let mut it = head.split(',');
        let key = it.next().unwrap_or("").trim();
        if key != "Frequencies" {
            return Err(format!("materials.csv 第一行必须以 Frequencies 开头，实际 {key:?}"));
        }
        let mut bands = Vec::new();
        for tok in it {
            let s = tok.trim();
            if s.is_empty() || s == "transmission_loss" {
                continue;
            }
            let v: f64 = s
                .parse()
                .map_err(|_| format!("materials.csv 首行含非法频率 {s:?}"))?;
            if !v.is_finite() || v <= 0.0 {
                return Err(format!("materials.csv 首行频率 {v} 必须有限且 > 0"));
            }
            bands.push(v);
        }
        if bands.is_empty() {
            return Err("materials.csv 首行缺少频段中心频率".into());
        }
        let tl_col: Option<usize> = head
            .split(',')
            .map(str::trim)
            .position(|s| s == "transmission_loss");

        let mut materials: BTreeMap<String, Material> = BTreeMap::new();
        let mut expect_s: std::collections::HashSet<String> = Default::default();
        let mut expect_t: std::collections::HashSet<String> = Default::default();

        for (line_no, line) in lines.enumerate() {
            let cols: Vec<&str> = line.split(',').collect();
            let name = cols.first().map(|s| s.trim()).unwrap_or("").to_string();
            let mut coeffs = Vec::new();
            for (i, raw) in cols.iter().enumerate().skip(1) {
                if Some(i) == tl_col {
                    continue;
                }
                let s = raw.trim();
                if s.is_empty() {
                    continue;
                }
                let v: f64 = s.parse().map_err(|_| {
                    format!(
                        "materials.csv 第 {} 行（材质 {name}）含无法解析的数值 {s:?}",
                        line_no + 2
                    )
                })?;
                if !v.is_finite() {
                    return Err(format!(
                        "materials.csv 第 {} 行（材质 {name}）含非有限值 {s:?}",
                        line_no + 2
                    ));
                }
                coeffs.push(v);
            }
            let full = if coeffs.len() == 1 {
                vec![coeffs[0]; bands.len()]
            } else if coeffs.len() == bands.len() {
                coeffs
            } else {
                return Err(format!(
                    "材质 {name} 的系数个数 {} 既不等于 1 也不等于频段数 {}",
                    coeffs.len(),
                    bands.len()
                ));
            };
            if !materials.contains_key(&name) {
                expect_s.insert(name.clone());
                if tl_col.is_some() {
                    expect_t.insert(name.clone());
                }
                materials.insert(
                    name,
                    Material {
                        absorption: full,
                        scattering: Vec::new(),
                        transmission_loss: Vec::new(),
                    },
                );
            } else if expect_s.remove(&name) {
                if let Some(m) = materials.get_mut(&name) {
                    m.scattering = full;
                }
            } else if expect_t.remove(&name) {
                if let Some(m) = materials.get_mut(&name) {
                    m.transmission_loss = full;
                }
            } else {
                return Err(format!("材质 {name} 出现超过允许行数（应各一次 α、s 及可选 TL）"));
            }
        }
        if require_scatter && !expect_s.is_empty() {
            return Err(format!("这些材质只有 α 没有 s：{expect_s:?}"));
        }
        let m = Self { band_centers_hz: bands, materials };
        m.validate()?;
        Ok(m)
    }

    /// 从磁盘读取 `materials.csv`（允许可选 `transmission_loss` 列）。
    pub fn from_raves_csv(path: &Path) -> Result<Self, String> {
        let txt = std::fs::read_to_string(path)
            .map_err(|e| format!("读 {} 失败: {e}", path.display()))?;
        Self::from_raves_csv_str(&txt, false)
    }

    /// 严格模式读取 `materials.csv`（要求每个材质均显式给出 α 与 s 两行）。
    pub fn from_raves_csv_strict(path: &Path) -> Result<Self, String> {
        let txt = std::fs::read_to_string(path)
            .map_err(|e| format!("读 {} 失败: {e}", path.display()))?;
        Self::from_raves_csv_str(&txt, true)
    }
}

// ─────────────────────────────────────────────────────────────
// patches.bin
// ─────────────────────────────────────────────────────────────

/// 几何的二进制布局（**小端**）。
///
/// ```text
/// 偏移  长度             内容
/// 0     4                magic = "SAGE"
/// 4     u32              num_triangles
/// 8     u32              num_patches
/// 12    u32              num_vertices
/// 16    u32              flags（bit0: 有法向）
/// 20    12*num_vertices   顶点 xyz（f32×3）
/// ...   32*num_triangles  三角形：v0,v1,v2 (u32×3) + 法向 (f32×3) + patch_id (u32) + material_id (u32)
///                        = 8 个 32 位字段 = **32 字节**
/// ```
///
/// 为什么把法向和 patch_id 放进三角形而不是单独数组：
/// 它们是**逐三角形**的量，放一起读一次就够，缓存友好。
pub const GEOM_MAGIC: &[u8; 4] = b"SAGE";
pub const GEOM_HEADER_BYTES: usize = 20;
pub const GEOM_TRI_BYTES: usize = 32;

#[derive(Debug, Clone, Default)]
pub struct Geometry {
    /// 顶点坐标，长度 = 3 × num_vertices
    pub vertices: Vec<f32>,
    /// 每个三角形的顶点索引，长度 = 3 × num_triangles
    pub triangles: Vec<u32>,
    /// 每个三角形的单位法向，长度 = 3 × num_triangles
    pub normals: Vec<f32>,
    /// 每个三角形属于哪个 patch
    pub patch_ids: Vec<u32>,
    /// 每个三角形用的材质在 `Materials.materials` 里的下标
    pub material_ids: Vec<u32>,
}

impl Geometry {
    pub fn num_vertices(&self) -> usize { self.vertices.len() / 3 }
    pub fn num_triangles(&self) -> usize { self.triangles.len() / 3 }

    pub fn num_patches(&self) -> usize {
        self.patch_ids.iter().copied().max().map_or(0, |m| m as usize + 1)
    }

    /// 规范几何指纹（与 `Bundle::write` 的 `manifest.recipe.geom_hash` / `patches.bin`
    /// 校验和同源：对 `self.to_bytes()` 计算 16 位小写十六进制 FNV-1a-64）。
    pub fn geom_hash(&self) -> String {
        fnv1a64_hex(&self.to_bytes())
    }

    /// 检查长度自洽。**不检查几何是否闭合**（那是 `sacore` 的事）。
    pub fn validate(&self) -> Result<(), String> {
        let nt = self.num_triangles();
        if self.vertices.len() % 3 != 0 {
            return Err(format!("vertices 长度 {} 不是 3 的倍数", self.vertices.len()));
        }
        if self.triangles.len() % 3 != 0 {
            return Err(format!("triangles 长度 {} 不是 3 的倍数", self.triangles.len()));
        }
        if self.normals.len() != nt * 3 {
            return Err(format!("normals 长度 {} ≠ 3×num_triangles {}", self.normals.len(), nt * 3));
        }
        if self.patch_ids.len() != nt {
            return Err(format!("patch_ids 长度 {} ≠ num_triangles {}", self.patch_ids.len(), nt));
        }
        if self.material_ids.len() != nt {
            return Err(format!("material_ids 长度 {} ≠ num_triangles {}", self.material_ids.len(), nt));
        }
        let nv = self.num_vertices() as u32;
        for (i, &v) in self.triangles.iter().enumerate() {
            if v >= nv {
                return Err(format!("triangles[{i}] = {v} 越界（num_vertices = {nv}）"));
            }
        }
        Ok(())
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(
            GEOM_HEADER_BYTES + self.vertices.len() * 4 + self.num_triangles() * GEOM_TRI_BYTES,
        );
        out.extend_from_slice(GEOM_MAGIC);
        out.extend_from_slice(&(self.num_triangles() as u32).to_le_bytes());
        out.extend_from_slice(&(self.num_patches() as u32).to_le_bytes());
        out.extend_from_slice(&(self.num_vertices() as u32).to_le_bytes());
        out.extend_from_slice(&1u32.to_le_bytes()); // flags: 有法向
        for v in &self.vertices { out.extend_from_slice(&v.to_le_bytes()); }
        for i in 0..self.num_triangles() {
            for k in 0..3 {
                out.extend_from_slice(&self.triangles[i * 3 + k].to_le_bytes());
            }
            for k in 0..3 {
                out.extend_from_slice(&self.normals[i * 3 + k].to_le_bytes());
            }
            out.extend_from_slice(&self.patch_ids[i].to_le_bytes());
            out.extend_from_slice(&self.material_ids[i].to_le_bytes());
        }
        out
    }

    pub fn from_bytes(b: &[u8]) -> Result<Self, String> {
        if b.len() < GEOM_HEADER_BYTES {
            return Err(format!("数据太短：{} < {GEOM_HEADER_BYTES}", b.len()));
        }
        if &b[0..4] != GEOM_MAGIC {
            return Err(format!("magic 不匹配：{:?} ≠ {:?}", &b[0..4], GEOM_MAGIC));
        }
        let rd_u32 = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
        let nt = rd_u32(4) as usize;
        let nv = rd_u32(12) as usize;
        let need = GEOM_HEADER_BYTES + nv * 12 + nt * GEOM_TRI_BYTES;
        if b.len() < need {
            return Err(format!("数据长度 {} < 期望 {need}（nt={nt} nv={nv}）", b.len()));
        }
        let mut g = Self::default();
        let mut o = GEOM_HEADER_BYTES;
        g.vertices = (0..nv * 3)
            .map(|_| { let v = f32::from_le_bytes(b[o..o + 4].try_into().unwrap()); o += 4; v })
            .collect();
        for _ in 0..nt {
            for _ in 0..3 { g.triangles.push(rd_u32(o)); o += 4; }
            for _ in 0..3 { g.normals.push(f32::from_le_bytes(b[o..o + 4].try_into().unwrap())); o += 4; }
            g.patch_ids.push(rd_u32(o)); o += 4;
            g.material_ids.push(rd_u32(o)); o += 4;
        }
        g.validate()?;
        Ok(g)
    }
}

// ─────────────────────────────────────────────────────────────
// poles.json
// ─────────────────────────────────────────────────────────────

/// MoD-ART 的模态分解产物。
///
/// # 与 RAC 的对接（`RACInitMoDART`）
///
/// | 本结构 | RAC 参数 | 说明 |
/// |---|---|---|
/// | `modes[i].band` | `frequencyIndexing` | **1 起**，与 raves 一致 |
/// | `modes[i].t60` | `t60s` | 秒；≤ EPS 的模态会被 RAC 丢弃 |
/// | `modes[i].left` | `leftEigenvectors` | 注入端（raves 的 `W_hat`）|
/// | `modes[i].right` | `rightEigenvectors` | 检测端（raves 的 `V_hat`）|
/// | `path_indexing` | `indexing` | `num_triangles²`，0 起，`-1`=无路径 |
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct Poles {
    /// 模态，每个含 T60 与左右特征向量（长度都 = `num_visible_paths`）
    pub modes: Vec<Mode>,
    /// 每个频段的极点个数（诊断用）
    #[serde(default)]
    pub modes_per_band: BTreeMap<u32, usize>,
    /// **逐带汇总**（`S1-B`，2026-12-14）：把该带的多个极点汇总成一个 T20/T30/EDT。
    ///
    /// # 为什么必须写进产物
    ///
    /// `report` / `rart-spatial` 只读 `.sabundle`，而 **EDC 需要 SSM + 整数延迟 + etendues**
    /// —— 这三样产物里都没有。⇒ 没有本字段时，"生产口径 = EDC"只能在
    /// `Convention` 的类型层面成立，实际只能降级成最慢极点（`PLAN22_3 §7` 的阻塞 **B-1**）。
    ///
    /// # 口径是字段的一部分
    ///
    /// 每条都带 `method`（`edc` / `slowest-pole` …）。`serde(default)` ⇒ 旧产物读出空表，
    /// 下游必须据此**显式降级并标注**，不许假装有 EDC。
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub band_summary: Vec<BandSummary>,
    /// ★ **路径表**：把「patch 对 → 路径编号」与「模态向量的槽位」分开。
    ///
    /// 缺省（旧产物）表示「路径编号 = 槽位，无无效对」。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub paths: Option<PathTable>,
}

/// 路径表。**这是修 `-1` 问题的关键结构**。
///
/// # 为什么需要单独一张表
///
/// `[实测]` 只要 `indexing` 里出现**一个** `-1`，RAC 的输出就是**恒为零**
/// （不是衰减，是一轮都出不来）。而「同平面相邻三角形」这类对在 raves 里
/// 恰好是无效的（掠射可见性≈0），且是 RAC 射线**必然大量命中**的。
///
/// ⇒ 不能把它们映射成 `-1`（输出零），也不该硬塞给某条真实路径
/// （把同平面耦合混进别的传播模式）。
/// 正确做法：给它们**独立的槽位**，并在 [`PathTable`] 里显式记录。
///
/// # 两个编号空间
///
/// | 空间 | 长度 | 谁用 |
/// |---|---|---|
/// | **slot** | `num_slots` = `min_over_modes(len(left))` | 模态特征向量的下标 |
/// | **pair index** | `num_nodes²` | `indexing` 的值 |
///
/// `pairs[p]` 给出第 `p` 对 patch 的**槽位**；`None` 表示这对不参与传播
/// （此时 `indexing[p]` 写 `-1`，RAC 会跳过）。**不变量**：
/// 若 `pairs` 存在，则它必须与 `indexing` 完全一致（[`PathTable::check`] 会验）。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PathTable {
    /// patch 对 → 槽位。长度 = `num_nodes²`
    pub pairs: Vec<Option<u32>>,
    /// 槽位总数（= 模态向量的长度）
    pub num_slots: usize,
    /// 有效（参与传播）的 patch 对数
    pub num_valid_pairs: usize,
    /// 给「同平面相邻三角形」这类无效对分配的槽位数
    #[serde(default)]
    pub planar_slots: usize,
}

impl PathTable {
    /// 与 `indexing` 交叉校验：两边必须描述同一个映射。
    pub fn check(&self, indexing: &[i32], num_nodes: usize) -> Result<(), String> {
        if self.pairs.len() != num_nodes * num_nodes {
            return Err(format!(
                "paths.pairs 长度 {} ≠ numNodes² = {}",
                self.pairs.len(), num_nodes * num_nodes
            ));
        }
        if indexing.len() != self.pairs.len() {
            return Err(format!(
                "indexing 长度 {} ≠ paths.pairs 长度 {}", indexing.len(), self.pairs.len()
            ));
        }
        for (i, (slot, idx)) in self.pairs.iter().zip(indexing).enumerate() {
            let expected = slot.map(|s| s as i32).unwrap_or(-1);
            if expected != *idx {
                return Err(format!(
                    "第 {i} 对不一致：paths.pairs 说 {expected}，indexing 说 {idx}"
                ));
            }
        }
        let used = self.pairs.iter().flatten().count();
        if used != self.num_valid_pairs {
            return Err(format!(
                "num_valid_pairs 声明 {} ≠ 实际有效 {}", self.num_valid_pairs, used
            ));
        }
        Ok(())
    }

    /// 由 `indexing` 直接推出路径表（槽位 = indexing 的值）。
    pub fn from_indexing(indexing: &[i32], num_slots: usize) -> Self {
        let pairs: Vec<Option<u32>> = indexing
            .iter()
            .map(|&v| if v < 0 { None } else { Some(v as u32) })
            .collect();
        let num_valid_pairs = pairs.iter().flatten().count();
        Self { pairs, num_slots, num_valid_pairs, planar_slots: 0 }
    }
}

/// **逐带一个数**，且**必须带口径标签**（`S1-B`）。
///
/// ⚠️ 不许出现"没有 `method` 的 T60"——那是过去"同一份产物三个数"的根源。
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct BandSummary {
    /// 频段中心（Hz）
    pub band_hz: f64,
    /// 汇总方法：`edc` / `slowest-pole` / `harmonic-mean`
    pub method: String,
    /// 该带用的极点个数
    #[serde(default)]
    pub count: usize,
    /// T30（秒，已按 60 dB 外推）。None = 不可测
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub t30_s: Option<f64>,
    /// T20（−5…−25 dB）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub t20_s: Option<f64>,
    /// EDT（0…−10 dB）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub edt_s: Option<f64>,
    /// T30 拟合残差（dB RMS）。判"是不是单指数"用
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fit_rms_db: Option<f64>,
    /// 记录是否不够（`H6` 的闸 ①）。`true` ⇒ 上面三个 `t*_s` 都应是 `None`
    #[serde(default)]
    pub record_short: bool,
    /// 记录**末端**的原始能量相对峰值（dB）；闸 ① 的观测量
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tail_db: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Mode {
    /// 频段编号，**1 起**（与 raves 的 `band_idx` 一致；RAC 直接当数组下标用）
    pub band: u32,
    /// T60（秒）
    pub t60: f64,
    /// 注入端特征向量（raves 的 `W_hat`），长度 = `num_paths`
    pub left: Vec<f64>,
    /// 检测端特征向量（raves 的 `V_hat`），长度 = `num_paths`
    pub right: Vec<f64>,
}

impl Poles {
    /// 检查所有模态的特征向量等长且非空。
    ///
    /// `num_paths` 是**槽位总数**（模态向量的长度）。
    pub fn validate(&self, num_paths: usize) -> Result<(), String> {
        if self.modes.is_empty() {
            return Err("modes 为空".into());
        }
        for (i, m) in self.modes.iter().enumerate() {
            if m.band == 0 {
                return Err(format!("modes[{i}].band = 0，raves/RAC 的频段编号是 1 起"));
            }
            if m.left.len() != num_paths {
                return Err(format!("modes[{i}].left 长度 {} ≠ num_paths {num_paths}", m.left.len()));
            }
            if m.right.len() != num_paths {
                return Err(format!("modes[{i}].right 长度 {} ≠ num_paths {num_paths}", m.right.len()));
            }
        }
        Ok(())
    }
}

// ─────────────────────────────────────────────────────────────
// kernels.bin（CSR）
// ─────────────────────────────────────────────────────────────

/// 稀疏矩阵的 CSR 表示（`A` 矩阵 / 传播延迟）。
///
/// 与 RAC 无关 —— RAC 只吃 `poles`。这一项是给 **CPU/GPU 自研渲染器**和
/// 对拍 raves 用的（PLAN12 §8.2 的兼容出口）。
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Csr {
    pub rows: usize,
    pub cols: usize,
    /// 行指针，长度 = `rows + 1`
    pub indptr: Vec<u32>,
    pub indices: Vec<u32>,
    pub data: Vec<f32>,
}

impl Csr {
    pub fn nnz(&self) -> usize { self.data.len() }

    pub fn validate(&self) -> Result<(), String> {
        if self.indptr.len() != self.rows + 1 {
            return Err(format!("indptr 长度 {} ≠ rows+1 = {}", self.indptr.len(), self.rows + 1));
        }
        if self.indices.len() != self.data.len() {
            return Err(format!(
                "indices 长度 {} ≠ data 长度 {}", self.indices.len(), self.data.len()
            ));
        }
        if self.indptr.last().copied().unwrap_or(0) as usize != self.nnz() {
            return Err(format!(
                "indptr 末项 {} ≠ nnz {}", self.indptr.last().copied().unwrap_or(0), self.nnz()
            ));
        }
        for &c in &self.indices {
            if c as usize >= self.cols {
                return Err(format!("列索引 {c} 越界（cols = {}）", self.cols));
            }
        }
        Ok(())
    }
}

// ─────────────────────────────────────────────────────────────
// topology.json
// ─────────────────────────────────────────────────────────────

/// 几何诊断量。**不是为了渲染，是为了在烘焙阶段就抓住退化的模型**
/// （REF01 反复踩过：法向朝外、开放边、体积偏差）。
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Topology {
    /// 只被一个三角形使用的边（闭合网格应为 0）
    pub open_edges: usize,
    /// 被三个及以上三角形使用的边（非流形）
    pub nonmanifold_edges: usize,
    /// 退化三角形（面积 ≈ 0）个数
    pub degenerate_triangles: usize,
    /// 表面积（m²）与体积（m³）
    pub surface_m2: f64,
    pub volume_m3: f64,
    /// 法向是否全部朝内（用「指向质心」投票判定，与 REF01 的做法一致）
    pub normals_inward: bool,
    /// 面积加权平均吸声（逐频段）
    #[serde(default)]
    pub mean_absorption: Vec<f64>,
}

// ─────────────────────────────────────────────────────────────
// fem_modes.bin（可选独立低频 FEM 声压本征模态段，PLAN23_1 Phase D）
// ─────────────────────────────────────────────────────────────

/// 独立 FEM 声压驻波模态网格的二进制魔数（小端）。
///
/// 与 MoD-ART 能量包络极点（`poles.json`）**物理范畴严格隔离**：
/// - `poles.json` 描述倍频程声能量衰减包络；
/// - `fem_modes.bin` 描述 Schroeder 频率以下的声压本征驻波 `(f_n, ζ_n, M_n, ψ_n(x))`。
pub const FEM_MODES_MAGIC: &[u8; 8] = b"SAMODAL2";

#[derive(Debug, Clone)]
pub struct FemModes {
    /// 3D 规则采样网格维度 `[nx, ny, nz]`
    pub dims: [u32; 3],
    /// 网格原点（世界坐标，米）
    pub origin: [f64; 3],
    /// 网格步长（米，> 0）
    pub spacing: f64,
    /// 各阶声压本征频率（Hz，已色散反演），长度 = `n_modes`
    pub freq_hz: Vec<f64>,
    /// 各阶模态阻尼比 `ζ_n ∈ [0, 1)`，长度 = `n_modes`
    pub zeta: Vec<f64>,
    /// 各阶模态广义质量 `M_n = ψᵀ M ψ = (1/c²) ∫ ψ_n² dV`（单位 `s²·m`，> 0），长度 = `n_modes`
    pub mass_norm: Vec<f64>,
    /// 网格振型值 `psi[m * n_points + idx]`（行主序，`idx = i + nx * (j + ny * k)`）
    pub psi: Vec<f32>,
}

impl FemModes {
    pub fn n_modes(&self) -> usize {
        self.freq_hz.len()
    }

    pub fn n_points(&self) -> usize {
        (self.dims[0] as usize)
            .saturating_mul(self.dims[1] as usize)
            .saturating_mul(self.dims[2] as usize)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.dims.iter().any(|&d| d == 0) {
            return Err(format!("fem_modes dims 含 0: {:?}", self.dims));
        }
        if !self.spacing.is_finite() || self.spacing <= 0.0 {
            return Err(format!("fem_modes spacing 非法: {}", self.spacing));
        }
        if self.origin.iter().any(|v| !v.is_finite()) {
            return Err(format!("fem_modes origin 含非有限值: {:?}", self.origin));
        }
        let nm = self.freq_hz.len();
        if self.zeta.len() != nm || self.mass_norm.len() != nm {
            return Err(format!(
                "fem_modes 长度不一致: freq={} zeta={} mass_norm={}",
                nm,
                self.zeta.len(),
                self.mass_norm.len()
            ));
        }
        let np = (self.dims[0] as usize)
            .checked_mul(self.dims[1] as usize)
            .and_then(|v| v.checked_mul(self.dims[2] as usize))
            .ok_or_else(|| "fem_modes dims 乘积溢出".to_string())?;
        let expect_psi = nm
            .checked_mul(np)
            .ok_or_else(|| "fem_modes n_modes * n_points 溢出".to_string())?;
        if self.psi.len() != expect_psi {
            return Err(format!(
                "fem_modes psi 长度 {} ≠ n_modes({}) * n_points({}) = {}",
                self.psi.len(),
                nm,
                np,
                expect_psi
            ));
        }
        for i in 0..nm {
            if !self.freq_hz[i].is_finite() || self.freq_hz[i] <= 0.0 {
                return Err(format!("fem_modes[{i}] freq_hz={} 必须有限且 > 0", self.freq_hz[i]));
            }
            if !self.zeta[i].is_finite() || self.zeta[i] < 0.0 || self.zeta[i] >= 1.0 {
                return Err(format!("fem_modes[{i}] zeta={} 必须落在 [0, 1)", self.zeta[i]));
            }
            if !self.mass_norm[i].is_finite() || self.mass_norm[i] <= 0.0 {
                return Err(format!("fem_modes[{i}] mass_norm={} 必须有限且 > 0", self.mass_norm[i]));
            }
        }
        Ok(())
    }

    pub fn to_bytes(&self) -> Result<Vec<u8>, String> {
        self.validate()?;
        let nm = self.n_modes();
        let np = self.n_points();
        let cap = 8 + 4 + 4 + 12 + 24 + 8 + nm * 24 + self.psi.len() * 4;
        let mut out = Vec::with_capacity(cap);
        out.extend_from_slice(FEM_MODES_MAGIC);
        out.extend_from_slice(&(nm as u32).to_le_bytes());
        out.extend_from_slice(&(np as u32).to_le_bytes());
        for d in self.dims {
            out.extend_from_slice(&d.to_le_bytes());
        }
        for o in self.origin {
            out.extend_from_slice(&o.to_le_bytes());
        }
        out.extend_from_slice(&self.spacing.to_le_bytes());
        for &f in &self.freq_hz {
            out.extend_from_slice(&f.to_le_bytes());
        }
        for &z in &self.zeta {
            out.extend_from_slice(&z.to_le_bytes());
        }
        for &m in &self.mass_norm {
            out.extend_from_slice(&m.to_le_bytes());
        }
        for &v in &self.psi {
            out.extend_from_slice(&v.to_le_bytes());
        }
        Ok(out)
    }

    pub fn from_bytes(b: &[u8]) -> Result<Self, String> {
        const HDR: usize = 8 + 4 + 4 + 12 + 24 + 8;
        if b.len() < HDR {
            return Err(format!("fem_modes.bin 太短: {} < {HDR}", b.len()));
        }
        if &b[0..8] != FEM_MODES_MAGIC {
            return Err(format!("fem_modes.bin magic 不匹配: {:?}", &b[0..8]));
        }
        let rd_u32 = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
        let rd_f64 = |o: usize| f64::from_le_bytes(b[o..o + 8].try_into().unwrap());
        let rd_f32 = |o: usize| f32::from_le_bytes(b[o..o + 4].try_into().unwrap());

        let nm = rd_u32(8) as usize;
        let np_hdr = rd_u32(12) as usize;
        let dims = [rd_u32(16), rd_u32(20), rd_u32(24)];
        let origin = [rd_f64(28), rd_f64(36), rd_f64(44)];
        let spacing = rd_f64(52);
        let np = (dims[0] as usize)
            .checked_mul(dims[1] as usize)
            .and_then(|v| v.checked_mul(dims[2] as usize))
            .ok_or_else(|| "fem_modes.bin dims 溢出".to_string())?;
        if np != np_hdr {
            return Err(format!("fem_modes.bin n_points={np_hdr} 与 dims {:?} 不符", dims));
        }
        let psi_len = nm
            .checked_mul(np)
            .ok_or_else(|| "fem_modes.bin psi 长度溢出".to_string())?;
        let need = HDR
            .checked_add(nm.checked_mul(24).ok_or("fem_modes.bin 长度溢出")?)
            .and_then(|v| v.checked_add(psi_len.checked_mul(4)?))
            .ok_or("fem_modes.bin 总字节数溢出")?;
        if b.len() != need {
            return Err(format!("fem_modes.bin 长度 {} ≠ 期望 {need}", b.len()));
        }

        let mut o = HDR;
        let mut freq_hz = Vec::with_capacity(nm);
        for _ in 0..nm {
            freq_hz.push(rd_f64(o));
            o += 8;
        }
        let mut zeta = Vec::with_capacity(nm);
        for _ in 0..nm {
            zeta.push(rd_f64(o));
            o += 8;
        }
        let mut mass_norm = Vec::with_capacity(nm);
        for _ in 0..nm {
            mass_norm.push(rd_f64(o));
            o += 8;
        }
        let mut psi = Vec::with_capacity(psi_len);
        for _ in 0..psi_len {
            psi.push(rd_f32(o));
            o += 4;
        }
        let fm = Self { dims, origin, spacing, freq_hz, zeta, mass_norm, psi };
        fm.validate()?;
        Ok(fm)
    }

    /// 在任意世界坐标 `p` 处做三线性插值求各阶振型值 `ψ_m(p)`（越界自动夹到网格边界）。
    pub fn sample_at(&self, p: [f64; 3]) -> Vec<f64> {
        let nm = self.n_modes();
        let nx = self.dims[0] as usize;
        let ny = self.dims[1] as usize;
        let nz = self.dims[2] as usize;
        let np = nx * ny * nz;
        if nm == 0 || np == 0 {
            return Vec::new();
        }
        let gx = ((p[0] - self.origin[0]) / self.spacing).clamp(0.0, (nx - 1) as f64);
        let gy = ((p[1] - self.origin[1]) / self.spacing).clamp(0.0, (ny - 1) as f64);
        let gz = ((p[2] - self.origin[2]) / self.spacing).clamp(0.0, (nz - 1) as f64);
        let ix = (gx.floor() as usize).min(nx.saturating_sub(2));
        let iy = (gy.floor() as usize).min(ny.saturating_sub(2));
        let iz = (gz.floor() as usize).min(nz.saturating_sub(2));
        let tx = if nx > 1 { gx - ix as f64 } else { 0.0 };
        let ty = if ny > 1 { gy - iy as f64 } else { 0.0 };
        let tz = if nz > 1 { gz - iz as f64 } else { 0.0 };
        let ix1 = (ix + 1).min(nx - 1);
        let iy1 = (iy + 1).min(ny - 1);
        let iz1 = (iz + 1).min(nz - 1);

        let idx = |i: usize, j: usize, k: usize| i + nx * (j + ny * k);
        let corners = [
            (idx(ix, iy, iz), (1.0 - tx) * (1.0 - ty) * (1.0 - tz)),
            (idx(ix1, iy, iz), tx * (1.0 - ty) * (1.0 - tz)),
            (idx(ix, iy1, iz), (1.0 - tx) * ty * (1.0 - tz)),
            (idx(ix1, iy1, iz), tx * ty * (1.0 - tz)),
            (idx(ix, iy, iz1), (1.0 - tx) * (1.0 - ty) * tz),
            (idx(ix1, iy, iz1), tx * (1.0 - ty) * tz),
            (idx(ix, iy1, iz1), (1.0 - tx) * ty * tz),
            (idx(ix1, iy1, iz1), tx * ty * tz),
        ];

        let mut out = Vec::with_capacity(nm);
        for m in 0..nm {
            let base = m * np;
            let mut v = 0.0f64;
            for &(ci, w) in &corners {
                v += w * self.psi[base + ci] as f64;
            }
            out.push(v);
        }
        out
    }

    /// 1 m 自由场声压参考口径（`p_1m = 1`，与 `Tap::pressure_dir` 严格同口径）：
    /// `g_m = 4π · ψ_m(src) · ψ_m(dst) / M_m`（其中 `jω` 精确约掉，配合 `ModalDrive::Pressure`）。
    pub fn eval_pressure_params(
        &self,
        src: [f64; 3],
        dst: [f64; 3],
        max_hz: f64,
    ) -> Vec<(f64, f64, f64)> {
        let ps = self.sample_at(src);
        let pd = self.sample_at(dst);
        let four_pi = 4.0 * std::f64::consts::PI;
        let mut out = Vec::new();
        for m in 0..self.n_modes() {
            let f = self.freq_hz[m];
            if f <= max_hz && self.mass_norm[m] > 0.0 {
                let g = four_pi * ps[m] * pd[m] / self.mass_norm[m];
                out.push((f, self.zeta[m], g));
            }
        }
        out
    }

    /// 体积速度源口径（`Q = 1`，配合 `ModalDrive::VolumeVelocity` 的 `×jω` 微分器）：
    /// `g_m = ψ_m(src) · ψ_m(dst) / M_m`。
    pub fn eval_volume_velocity_params(
        &self,
        src: [f64; 3],
        dst: [f64; 3],
        max_hz: f64,
    ) -> Vec<(f64, f64, f64)> {
        let ps = self.sample_at(src);
        let pd = self.sample_at(dst);
        let mut out = Vec::new();
        for m in 0..self.n_modes() {
            let f = self.freq_hz[m];
            if f <= max_hz && self.mass_norm[m] > 0.0 {
                let g = ps[m] * pd[m] / self.mass_norm[m];
                out.push((f, self.zeta[m], g));
            }
        }
        out
    }
}

// ─────────────────────────────────────────────────────────────
// Bundle 读写
// ─────────────────────────────────────────────────────────────

#[derive(Debug, Clone)]
pub struct Bundle {
    pub manifest: Manifest,
    pub geometry: Geometry,
    pub materials: Materials,
    pub poles: Poles,
    /// `None` 表示没写 kernels.bin（例如只验证模态分解）
    pub kernels: Option<Csr>,
    /// 可选独立低频 FEM 声压本征模态段（`fem_modes.bin`，与 MoD-ART `poles` 严格分离）
    pub fem_modes: Option<FemModes>,
    pub topology: Topology,
}

impl Bundle {
    pub const MANIFEST: &'static str = "manifest.json";
    pub const PATCHES: &'static str = "patches.bin";
    pub const MATERIALS: &'static str = "materials.json";
    pub const POLES: &'static str = "poles.json";
    pub const KERNELS: &'static str = "kernels.bin";
    pub const FEM_MODES: &'static str = "fem_modes.bin";
    pub const TOPOLOGY: &'static str = "topology.json";

    /// 写出到目录。
    ///
    /// 会**重算** `manifest.files` 里的校验和，不让调用方手工填。
    pub fn write(&self, dir: impl AsRef<Path>) -> Result<(), String> {
        let dir: PathBuf = dir.as_ref().to_path_buf();
        std::fs::create_dir_all(&dir).map_err(|e| format!("创建 {} 失败: {e}", dir.display()))?;

        let mut m = self.manifest.clone();
        m.version = FORMAT_VERSION;
        m.files.clear();

        let mut put = |name: &str, bytes: &[u8]| -> Result<(), String> {
            let p = dir.join(name);
            std::fs::write(&p, bytes).map_err(|e| format!("写 {} 失败: {e}", p.display()))?;
            m.files.insert(
                name.to_string(),
                FileEntry { bytes: bytes.len() as u64, fnv1a64: fnv1a64_hex(bytes) },
            );
            Ok(())
        };

        let patches_bytes = self.geometry.to_bytes();
        if m.recipe.geom_hash.is_none() {
            m.recipe.geom_hash = Some(fnv1a64_hex(&patches_bytes));
        }
        let mat_bytes = serde_json::to_vec_pretty(&self.materials)
            .map_err(|e| format!("序列化 materials 失败: {e}"))?;
        let pole_bytes = serde_json::to_vec_pretty(&self.poles)
            .map_err(|e| format!("序列化 poles 失败: {e}"))?;
        let topo_bytes = serde_json::to_vec_pretty(&self.topology)
            .map_err(|e| format!("序列化 topology 失败: {e}"))?;

        put(Self::PATCHES, &patches_bytes)?;
        put(Self::MATERIALS, &mat_bytes)?;
        put(Self::POLES, &pole_bytes)?;
        put(Self::TOPOLOGY, &topo_bytes)?;
        if let Some(k) = &self.kernels {
            // H5-2：写紧凑 JSON（兼容既有 pretty JSON 读端，大幅减少大矩阵空白膨胀）
            let kb = serde_json::to_vec(k)
                .map_err(|e| format!("序列化 kernels 失败: {e}"))?;
            put(Self::KERNELS, &kb)?;
        }
        if let Some(fm) = &self.fem_modes {
            let fb = fm.to_bytes()?;
            put(Self::FEM_MODES, &fb)?;
        }
        // manifest 最后写：此时 files 已齐
        let mj = serde_json::to_vec_pretty(&m)
            .map_err(|e| format!("序列化 manifest 失败: {e}"))?;
        std::fs::write(dir.join(Self::MANIFEST), &mj)
            .map_err(|e| format!("写 manifest 失败: {e}"))?;
        Ok(())
    }

    /// 从目录读入，并校验版本、文件完整性、字节数、校验和及数据结构自洽性。
    pub fn read(dir: impl AsRef<Path>) -> Result<Self, String> {
        let dir = dir.as_ref().to_path_buf();
        Self::read_with_loader(|name| {
            std::fs::read(dir.join(name)).map_err(|err| format!("读 {name} 失败: {err}"))
        })
    }

    /// 从内存文件映射（`文件名 -> 字节数组`）加载并校验 `.sabundle`（供浏览器 WASM `fetch` 或嵌入式资产使用，零 `std::fs` 依赖）。
    pub fn from_memory_files(files: &BTreeMap<String, Vec<u8>>) -> Result<Self, String> {
        Self::read_with_loader(|name| {
            files
                .get(name)
                .cloned()
                .ok_or_else(|| format!("内存产物缺少必需文件 {name}"))
        })
    }

    /// 通用字节加载器（文件盘读取与 WASM 内存读取共享同一套完整性与 FNV-1a64 校验链）。
    pub fn read_with_loader(mut loader: impl FnMut(&str) -> Result<Vec<u8>, String>) -> Result<Self, String> {
        let mj = loader(Self::MANIFEST)
            .map_err(|e| format!("读 manifest 失败: {e}"))?;
        let manifest: Manifest =
            serde_json::from_slice(&mj).map_err(|e| format!("解析 manifest 失败: {e}"))?;

        // 版本：major 必须一致；minor 兼容（v1.0 / v1.1 互通）
        if manifest.version.major != FORMAT_VERSION.major {
            return Err(format!(
                "格式 major 版本不兼容：产物 {} ≠ 本程序 {}",
                manifest.version, FORMAT_VERSION
            ));
        }

        let mut read = |name: &str| -> Result<Vec<u8>, String> {
            let e = manifest.files.get(name).ok_or_else(|| {
                format!("manifest.files 缺少必需文件 {name} 的完整性记录")
            })?;
            let b = loader(name)?;
            if b.len() as u64 != e.bytes {
                return Err(format!(
                    "{name} 字节数不符（产物 {} B ≠ 实际 {} B）—— 文件已损坏",
                    e.bytes,
                    b.len()
                ));
            }
            let got = fnv1a64_hex(&b);
            if got != e.fnv1a64 {
                return Err(format!(
                    "{name} 校验和不符（产物 {} ≠ 实际 {got}）—— 文件已损坏",
                    e.fnv1a64
                ));
            }
            Ok(b)
        };

        let geometry = Geometry::from_bytes(&read(Self::PATCHES)?)?;
        let materials: Materials = serde_json::from_slice(&read(Self::MATERIALS)?)
            .map_err(|e| format!("解析 materials 失败: {e}"))?;
        let poles: Poles = serde_json::from_slice(&read(Self::POLES)?)
            .map_err(|e| format!("解析 poles 失败: {e}"))?;
        let topology: Topology = serde_json::from_slice(&read(Self::TOPOLOGY)?)
            .map_err(|e| format!("解析 topology 失败: {e}"))?;
        // H5-2：严禁 `.unwrap_or_default()` 吞掉 `kernels.bin` 的校验和与 I/O 错误
        let kernels = if manifest.files.contains_key(Self::KERNELS) {
            let kb = read(Self::KERNELS)?;
            let k: Csr = serde_json::from_slice(&kb)
                .map_err(|e| format!("解析 kernels 失败: {e}"))?;
            k.validate()?;
            Some(k)
        } else {
            None
        };

        materials.validate()?;
        geometry.validate()?;
        if !poles.modes.is_empty() {
            let np = poles.modes[0].left.len();
            poles.validate(np)?;
        }
        // 路径表与几何必须自洽（这对不上的话运行时索引会越界）
        if let Some(t) = &poles.paths {
            let n = geometry.num_patches();
            t.check(&t.pairs.iter().map(|s| s.map(|v| v as i32).unwrap_or(-1)).collect::<Vec<_>>(), n)?;
            let np = poles.modes.first().map_or(0, |m| m.left.len());
            if t.num_slots != np {
                return Err(format!(
                    "poles.paths.num_slots {} ≠ 模态向量长度 {np}",
                    t.num_slots
                ));
            }
        }

        let fem_modes = if manifest.files.contains_key(Self::FEM_MODES) {
            let fb = read(Self::FEM_MODES)?;
            Some(FemModes::from_bytes(&fb)?)
        } else {
            None
        };

        Ok(Self { manifest, geometry, materials, poles, kernels, fem_modes, topology })
    }
}

// ─────────────────────────────────────────────────────────────
// FNV-1a 64
// ─────────────────────────────────────────────────────────────

/// FNV-1a 64 位哈希。
///
/// 选它的理由：**零依赖**、实现 10 行、足够检测文件损坏。
/// 不用它做安全用途（不是密码学哈希）。
pub fn fnv1a64(data: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in data {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

pub fn fnv1a64_hex(data: &[u8]) -> String {
    format!("{:016x}", fnv1a64(data))
}

// ─────────────────────────────────────────────────────────────
// 与 RAC 的桥接
// ─────────────────────────────────────────────────────────────

/// RAC 的 `RACInitMoDART` 需要的一维布局。
///
/// 这个结构**故意不依赖 `sarac`**：`sabundle` 是纯数据 crate，
/// 不该被 FFI 绑定的存在与否绑死。`sarac::fixture` 负责最后一段搬运。
#[derive(Debug, Clone)]
pub struct RacModartLayout {
    pub num_fdns: usize,
    /// RAC 侧 `indexing` 是 `num_triangles²`
    pub num_nodes: usize,
    pub num_paths: usize,
    pub frequency_indexing: Vec<i32>,
    pub t60s: Vec<f32>,
    pub left_eigenvectors: Vec<f32>,
    pub right_eigenvectors: Vec<f32>,
    pub indexing: Vec<i32>,
}

impl Poles {
    /// 转成 RAC 的一维布局。
    ///
    /// # 两种调用方式
    ///
    /// | 情况 | 用哪个 |
    /// |---|---|
    /// | 产物里有 `paths`（推荐）| [`Self::to_rac_layout_from_table`] |
    /// | 只有 `path_indexing`（对拍 raves 用）| 本函数 |
    ///
    /// 本函数接受 `num_nodes × num_nodes` 的**行优先**矩阵，值 0 起，`-1` = 不参与传播。
    ///
    /// ⚠️ `[实测]` 只要里面出现**一个** `-1`，RAC 的输出就会**恒为零**。
    /// 所以正常路径上不该产生 `-1`；需要「跳过」的语义请用
    /// [`Self::to_rac_layout_from_table`] 显式表达。
    /// # 参数
    ///
    /// `num_nodes` 是 **patch 数**（不是三角形数）：RAC 的 `path_indexing` 是 patch×patch。
    /// ⚠️ 旧签名叫 `num_triangles`，是个**会静默算错**的误名（已改）。
    pub fn to_rac_layout(
        &self,
        path_indexing: &[i32],
        num_nodes: usize,
    ) -> Result<RacModartLayout, String> {
        let np = self.modes.first().map_or(0, |m| m.left.len());
        self.validate(np)?;
        if path_indexing.len() != num_nodes * num_nodes {
            return Err(format!(
                "path_indexing 长度 {} ≠ num_nodes²(patch 数)= {}",
                path_indexing.len(),
                num_nodes * num_nodes
            ));
        }
        let mut layout = RacModartLayout {
            num_fdns: self.modes.len(),
            num_nodes,
            num_paths: np,
            frequency_indexing: Vec::with_capacity(self.modes.len()),
            t60s: Vec::with_capacity(self.modes.len()),
            left_eigenvectors: Vec::with_capacity(self.modes.len() * np),
            right_eigenvectors: Vec::with_capacity(self.modes.len() * np),
            indexing: path_indexing.to_vec(),
        };
        for m in &self.modes {
            layout.frequency_indexing.push(m.band as i32);
            layout.t60s.push(m.t60 as f32);
            layout.left_eigenvectors.extend(m.left.iter().map(|v| *v as f32));
            layout.right_eigenvectors.extend(m.right.iter().map(|v| *v as f32));
        }
        Ok(layout)
    }

    /// 从产物自带的路径表生成 RAC 布局（**推荐**）。
    ///
    /// 与 [`Self::to_rac_layout`] 的区别：不信任外部传进来的矩阵，
    /// 而是用产物里的 [`PathTable`]，并**强制**它与 `num_paths` 自洽。
    /// # 为什么不再要调用方传节点数
    ///
    /// ⚠️ `[踩过·三处同源 bug]` 旧签名要传 `num_nodes`，而调用方全都传成了**三角形数**
    /// （`sarac` 的 `render_t60` 与 `lib.rs::load_rac_layout` 都是），
    /// 于是 `pairs`(patch²) 被拿去和 `triangles²` 比 ⇒ 真实房间必报错。
    /// ⇒ 节点数**从 `pairs.len()` 反推**（`num_nodes² = pairs.len()`），彻底堵掉这个口子。
    pub fn to_rac_layout_from_table(
        &self,
        table: &PathTable,
    ) -> Result<RacModartLayout, String> {
        let np = self.modes.first().map_or(0, |m| m.left.len());
        self.validate(np)?;
        if table.num_slots != np {
            return Err(format!(
                "路径表的 num_slots {} ≠ 模态向量长度 {}（两处不一致会让槽位错配）",
                table.num_slots, np
            ));
        }
        let indexing: Vec<i32> = table
            .pairs
            .iter()
            .map(|s| s.map(|v| v as i32).unwrap_or(-1))
            .collect();
        let n2 = table.pairs.len();
        let num_nodes = (n2 as f64).sqrt().round() as usize;
        if num_nodes.checked_mul(num_nodes) != Some(n2) {
            return Err(format!("路径表长度 {n2} 不是完全平方数 ⇒ 不是 patch×patch 表"));
        }
        table.check(&indexing, num_nodes)?;
        self.to_rac_layout(&indexing, num_nodes)
    }
}

#[cfg(test)]
mod csv_tests {
    use super::*;

    #[test]
    fn from_raves_csv_parses_standard_and_tl() {
        let csv = "\
Frequencies,125,250,500,1000,2000,4000,transmission_loss
wall,0.1,0.2,0.3,0.4,0.5,0.6,
wall,0.05,
wall,20,25,30,35,40,45,
";
        let m = Materials::from_raves_csv_str(csv, true).unwrap();
        assert_eq!(m.band_centers_hz, vec![125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0]);
        let w = &m.materials["wall"];
        assert_eq!(w.absorption, vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6]);
        assert_eq!(w.scattering, vec![0.05; 6]);
        assert_eq!(w.transmission_loss, vec![20.0, 25.0, 30.0, 35.0, 40.0, 45.0]);
    }

    #[test]
    fn from_raves_csv_strict_rejects_missing_scatter() {
        let csv = "Frequencies,125,250\nwall,0.1,0.2\n";
        assert!(Materials::from_raves_csv_str(csv, true).is_err());
        assert!(Materials::from_raves_csv_str(csv, false).is_ok());
    }

    #[test]
    fn from_raves_csv_rejects_corrupted_numbers_and_out_of_range() {
        let bad_num = "Frequencies,125,250\nwall,0.1,oops\nwall,0.1,0.2\n";
        assert!(Materials::from_raves_csv_str(bad_num, true).is_err());
        let bad_range = "Frequencies,125,250\nwall,1.5,0.2\nwall,0.1,0.2\n";
        assert!(Materials::from_raves_csv_str(bad_range, true).is_err());
    }

    #[test]
    fn bundle_v1_0_backward_compat_and_h5_2_corrupted_kernels_rejected() {
        let dir = std::env::temp_dir().join(format!("rart_bundle_v11_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut mats = BTreeMap::new();
        mats.insert("w".into(), Material {
            absorption: vec![0.2; 6],
            scattering: vec![0.1; 6],
            transmission_loss: vec![],
        });
        let b = Bundle {
            manifest: Manifest {
                version: FORMAT_VERSION,
                created_at: "0".into(),
                generator: "test".into(),
                files: BTreeMap::new(),
                recipe: Recipe::default(),
            },
            geometry: Geometry {
                vertices: vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                triangles: vec![0, 1, 2],
                normals: vec![0.0, 0.0, 1.0],
                patch_ids: vec![0],
                material_ids: vec![0],
            },
            materials: Materials {
                band_centers_hz: vec![125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0],
                materials: mats,
            },
            poles: Poles {
                modes: vec![Mode { band: 1, t60: 1.0, left: vec![1.0], right: vec![1.0] }],
                modes_per_band: BTreeMap::from([(1, 1)]),
                band_summary: Vec::new(),
                paths: None,
            },
            kernels: Some(Csr {
                rows: 1,
                cols: 1,
                indptr: vec![0, 1],
                indices: vec![0],
                data: vec![0.5],
            }),
            fem_modes: None,
            topology: Topology::default(),
        };
        b.write(&dir).expect("write v1.1 bundle");

        // 1. v1.1 正常往返 + geom_hash 已自动填充
        let back = Bundle::read(&dir).expect("read v1.1 bundle");
        assert_eq!(back.manifest.version, Version { major: 1, minor: 1 });
        assert!(back.manifest.recipe.geom_hash.is_some());
        assert!(back.kernels.is_some());

        // 2. 模拟老 v1.0 manifest（无 v1.1 新字段）必须无痛读回
        let mf_path = dir.join(Bundle::MANIFEST);
        let mut v: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&mf_path).unwrap()).unwrap();
        v["version"]["minor"] = serde_json::json!(0);
        if let Some(rec) = v["recipe"].as_object_mut() {
            rec.remove("geom_hash");
            rec.remove("convention");
        }
        std::fs::write(&mf_path, serde_json::to_vec_pretty(&v).unwrap()).unwrap();
        let back_v10 = Bundle::read(&dir).expect("read legacy v1.0 bundle");
        assert_eq!(back_v10.manifest.version, Version { major: 1, minor: 0 });

        // 3. H5-2：篡改 kernels.bin 必须直接报校验和/字节数错，不得静默吞掉
        let kp = dir.join(Bundle::KERNELS);
        let mut kb = std::fs::read(&kp).unwrap();
        kb[0] ^= 0xFF;
        std::fs::write(&kp, &kb).unwrap();
        let err = Bundle::read(&dir).expect_err("corrupted kernels.bin must fail");
        assert!(
            err.contains("校验和不符"),
            "期望明确的校验和错误，实得：{err}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
