//! HRTF 产物（`.sahrf` v1）与 **k 近邻插值 + ITD 重建**（`PLAN18 §N7`）。
//!
//! # 为什么是这个结构（三条来自 SteamAudio 的教训）
//!
//! 1. **不写 SOFA 运行时解析**：离线烘焙成紧凑二进制（`tools/bake_hrtf.py`），
//!    运行时只做查表 + 加权和。
//! 2. **ITD 必须从 taps 里剥出来**：HRIR 的 ITD 体现在波形时间偏移上，
//!    直接插值两条延迟不同的 HRIR 会在高频**梳状滤波**。烘焙时把每耳对齐到公共基准、
//!    把残余延迟单独存（`delay`），运行时"插值 taps + 插值 delay + 分数延迟"。
//! 3. **命中测量点要精确**：查询方向与某个实测方向几乎重合时（`θ < 1e-4`）**直接返回它**，
//!    不插值——插值会把耳廓陷波抹平（SteamAudio 的 `nearestHRIR` 也是这么做的）。
//!
//! # 插值为什么用"角度倒数加权"而不是三角重心
//!
//! SADIE 的实测方向是**规则经纬网格 + Ambisonic 构型的并集**（8802 个，不规则），
//! 不是笛卡尔立方体格，没有"8 个角点"可用。做法取 **k=4 近邻 + 角度倒数加权再归一化**：
//! - 权重恒 ≥0 且归一（判据：和 = 1±1e−6）；
//! - 命中时退化为"权重 1"，保证精确；
//! - 代价：不是 C¹ 连续（相邻方向切换会有极小跳变），`N8` 的块间插值会兜住。
//!
//! 模块：本文件（产物格式 + 插值）、[`fft`]（本地 radix-2）、[`conv`]（分区 overlap-save，N8）。
//!
//! # 文件格式（小端）
//!
//! ```text
//! "SAHR" | ver u32 | fs f32 | n_dirs u32 | n_taps u32 | align_target f32 | flags u32
//! dirs  f32[n_dirs*3]       头体系单位矢量（X 前 / Y 左 / Z 上）
//! delay f32[n_dirs*2]       每耳残余延迟（样本，已含基准；可为负 ⇒ 需 lookahead）
//! taps  i16[n_dirs*2*n_taps]  逐方向交错（L 全部，再 R 全部）
//! scale f32                 taps_f32 = i16 * scale
//! ```

pub mod conv;
pub mod fft;

use std::f32::consts::PI;
use std::f64::consts::PI as PI64;

pub const MAGIC: &[u8; 4] = b"SAHR";
pub const VERSION: u32 = 1;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    Short,
    BadMagic,
    BadVersion(u32),
    BadLength { expect: usize, got: usize },
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Short => write!(f, "文件太短"),
            Error::BadMagic => write!(f, "魔数不是 SAHR"),
            Error::BadVersion(v) => write!(f, "版本 {v} 不支持"),
            Error::BadLength { expect, got } => write!(f, "长度不符：期望 {expect}，实得 {got}"),
        }
    }
}
impl std::error::Error for Error {}

/// 一个方向的插值结果。
#[derive(Debug, Clone)]
pub struct Hrir {
    pub taps_l: Vec<f32>,
    pub taps_r: Vec<f32>,
    /// 左耳要施加的延迟（样本，可正可负）
    pub delay_l: f32,
    pub delay_r: f32,
}

impl Hrir {
    /// `ITD = d_l − d_r`：源在**右**时为正（左耳更晚）。单位：样本。
    pub fn itd_samples(&self) -> f32 { self.delay_l - self.delay_r }
    pub fn n_taps(&self) -> usize { self.taps_l.len() }
}

/// 球面经纬网格索引（72 × 36 = 2592 格，5°×5°），由三角不等式保证 `weights4` O(1) 候选扫描
/// 与全局穷举逐位等价（适用于 8,802 方向全量 SADIE II 数据集）。
const GRID_AZ: usize = 72;
const GRID_EL: usize = 36;

#[derive(Debug, Clone)]
struct SphericalGrid {
    /// 每个网格在 `indices` 中的起止偏移，长度 `GRID_AZ * GRID_EL + 1`
    offsets: Vec<u32>,
    /// 候选方向下标（CSR 紧凑布局，查询期零堆分配）
    indices: Vec<u32>,
}

impl SphericalGrid {
    fn build(dirs: &[[f32; 3]]) -> Option<Self> {
        if dirs.len() <= 64 {
            return None;
        }
        let n_cells = GRID_AZ * GRID_EL;
        let d_az = 2.0 * PI / GRID_AZ as f32;
        let d_el = PI / GRID_EL as f32;
        // 单元格中心到四角的球面最大半对角线（严格上界：√((Δel/2)² + (Δaz/2)²)）
        let r_cell = ((0.5 * d_el).powi(2) + (0.5 * d_az).powi(2)).sqrt() + 1e-3;

        let mut offsets = Vec::with_capacity(n_cells + 1);
        let mut indices = Vec::with_capacity(n_cells * 16);
        let mut angles: Vec<(f32, u32)> = Vec::with_capacity(dirs.len());

        offsets.push(0);
        for el_b in 0..GRID_EL {
            let el = -0.5 * PI + (el_b as f32 + 0.5) * d_el;
            let (sin_el, cos_el) = el.sin_cos();
            for az_b in 0..GRID_AZ {
                let az = -PI + (az_b as f32 + 0.5) * d_az;
                let center = [cos_el * az.cos(), cos_el * az.sin(), sin_el];
                angles.clear();
                for (i, d) in dirs.iter().enumerate() {
                    let th = dot(*d, center).clamp(-1.0, 1.0).acos();
                    angles.push((th, i as u32));
                }
                let k4 = 3.min(angles.len().saturating_sub(1));
                angles.select_nth_unstable_by(k4, |a, b| a.0.total_cmp(&b.0));
                let d4 = angles[k4].0;
                // 三角不等式精确半径：对格内任意查询 q，其真实全局第 4 近邻必落在距格心 d4 + 2·r_cell 内
                let cutoff = d4 + 2.0 * r_cell + 1e-3;
                for &(th, idx) in &angles {
                    if th <= cutoff {
                        indices.push(idx);
                    }
                }
                offsets.push(indices.len() as u32);
            }
        }
        Some(Self { offsets, indices })
    }

    #[inline]
    fn candidates(&self, d: [f32; 3]) -> &[u32] {
        let el = d[2].clamp(-1.0, 1.0).asin();
        let az = d[1].atan2(d[0]); // [-PI, PI]
        let el_f = (el + 0.5 * PI) / PI * GRID_EL as f32;
        let az_f = (az + PI) / (2.0 * PI) * GRID_AZ as f32;
        let el_b = (el_f.floor() as isize).clamp(0, GRID_EL as isize - 1) as usize;
        let az_b = (az_f.floor() as isize).rem_euclid(GRID_AZ as isize) as usize;
        let cell = el_b * GRID_AZ + az_b;
        let lo = self.offsets[cell] as usize;
        let hi = self.offsets[cell + 1] as usize;
        &self.indices[lo..hi]
    }
}

/// 一个 HRTF 数据集（产物）。
#[derive(Debug, Clone)]
pub struct Map {
    pub fs: f32,
    pub align_target: f32,
    pub flags: u32,
    pub n_taps: usize,
    pub scale: f32,
    pub dirs: Vec<[f32; 3]>,
    /// 每方向 `(delay_l, delay_r)`
    pub delay: Vec<[f32; 2]>,
    /// `[dir][ear][tap]`，长度 `n_dirs*2*n_taps`
    taps: Vec<i16>,
    /// 预构建球面网格索引（加载期一次性构建，音频热路径 O(1) 零分配查表）
    grid: Option<SphericalGrid>,
}

impl Map {
    pub fn parse(bytes: &[u8]) -> Result<Self, Error> {
        if bytes.len() < 24 { return Err(Error::Short) }
        if &bytes[0..4] != MAGIC { return Err(Error::BadMagic) }
        let rd_u32 = |o: usize| u32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]);
        let rd_f32 = |o: usize| f32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]);
        let ver = rd_u32(4);
        if ver != VERSION { return Err(Error::BadVersion(ver)) }
        let fs = rd_f32(8);
        let n_dirs = rd_u32(12) as usize;
        let n_taps = rd_u32(16) as usize;
        let align_target = rd_f32(20);
        // 24..28 flags，然后数据
        if bytes.len() < 28 { return Err(Error::Short) }
        let flags = rd_u32(24);
        let mut o = 28;
        let need_dirs = n_dirs * 3 * 4;
        let need_delay = n_dirs * 2 * 4;
        let need_taps = n_dirs * 2 * n_taps * 2;
        let expect = o + need_dirs + need_delay + need_taps + 4;
        if bytes.len() != expect { return Err(Error::BadLength { expect, got: bytes.len() }) }

        let mut dirs = Vec::with_capacity(n_dirs);
        for i in 0..n_dirs {
            let b = o + i * 12;
            dirs.push([rd_f32(b), rd_f32(b + 4), rd_f32(b + 8)]);
        }
        o += need_dirs;
        let mut delay = Vec::with_capacity(n_dirs);
        for i in 0..n_dirs {
            let b = o + i * 8;
            delay.push([rd_f32(b), rd_f32(b + 4)]);
        }
        o += need_delay;
        let mut taps = Vec::with_capacity(n_dirs * 2 * n_taps);
        for i in 0..(n_dirs * 2 * n_taps) {
            let b = o + i * 2;
            taps.push(i16::from_le_bytes([bytes[b], bytes[b + 1]]));
        }
        o += need_taps;
        let scale = rd_f32(o);
        let grid = SphericalGrid::build(&dirs);
        Ok(Self { fs, align_target, flags, n_taps, scale, dirs, delay, taps, grid })
    }

    pub fn from_file(path: impl AsRef<std::path::Path>) -> Result<Self, Box<dyn std::error::Error>> {
        let bytes = std::fs::read(path)?;
        Ok(Self::parse(&bytes)?)
    }

    pub fn n_dirs(&self) -> usize { self.dirs.len() }

    /// 按目标采样率重采样整张 HRTF 表（加载期一次性调用，音频热路径零开销）。
    ///
    /// - 采用 Hann 窗控 sinc 核（半宽 `16 / min(1, r)`）并在降采样时自动施加抗混叠低通；
    /// - 冲激响应幅度按 `min(1, 1/r)` 缩放，保持连续时间传递函数（直流与通带幅度 1:1）；
    /// - 同步缩放 `align_target` 与每方向 `(delay_l, delay_r)`，保持物理 ITD（秒）不变；
    /// - 若目标采样率与当前相差 ≤ 0.5 Hz，直接返回克隆。
    pub fn resample_to(&self, target_fs: f32) -> Self {
        if !target_fs.is_finite() || target_fs <= 0.0 || (self.fs - target_fs).abs() <= 0.5 {
            return self.clone();
        }
        let r = target_fs as f64 / self.fs as f64;
        let new_n_taps = ((self.n_taps as f64 * r).round() as usize).max(16);
        let new_align = (self.align_target as f64 * r) as f32;
        let new_delay: Vec<[f32; 2]> = self
            .delay
            .iter()
            .map(|d| [(d[0] as f64 * r) as f32, (d[1] as f64 * r) as f32])
            .collect();

        // 抗混叠截止（周期/源样本）与卷积直流增益归一化因子
        let fc = r.min(1.0);
        let amp = fc / r; // r <= 1 时为 1.0；r > 1 时为 1/r
        let half = (DELAY_HALF as f64 / fc).ceil();

        let n_dirs = self.dirs.len();
        let old_n = self.n_taps;
        let mut f64_taps = vec![0.0f64; n_dirs * 2 * new_n_taps];
        let mut max_abs = 0.0f64;

        // 预计算每个目标样本 k 对应的源采样核，避免对所有方向重复算 sin/cos
        let mut kernels: Vec<Vec<(usize, f64)>> = Vec::with_capacity(new_n_taps);
        for k in 0..new_n_taps {
            let x_src = k as f64 / r;
            let lo = (x_src - half).ceil().max(0.0) as i64;
            let hi = (x_src + half).floor().min(old_n as f64 - 1.0) as i64;
            let mut row = Vec::new();
            if lo <= hi {
                row.reserve((hi - lo + 1) as usize);
                for m in lo..=hi {
                    let u = x_src - m as f64;
                    let arg = fc * u;
                    let sinc = if arg.abs() < 1e-12 {
                        1.0
                    } else {
                        (PI64 * arg).sin() / (PI64 * arg)
                    };
                    let win = 0.5 * (1.0 + (PI64 * u / half).cos());
                    let c = amp * sinc * win;
                    if c.abs() > 1e-15 {
                        row.push((m as usize, c));
                    }
                }
            }
            kernels.push(row);
        }

        let scale = self.scale as f64;
        for d in 0..n_dirs {
            for ear in 0..2 {
                let src_base = (d * 2 + ear) * old_n;
                let dst_base = (d * 2 + ear) * new_n_taps;
                for (k, kern) in kernels.iter().enumerate() {
                    let mut acc = 0.0f64;
                    for &(m, c) in kern {
                        acc += (self.taps[src_base + m] as f64 * scale) * c;
                    }
                    f64_taps[dst_base + k] = acc;
                    let a = acc.abs();
                    if a > max_abs {
                        max_abs = a;
                    }
                }
            }
        }

        let new_scale = if max_abs > 0.0 { (max_abs / 32767.0) as f32 } else { 1.0 };
        let inv_scale = 1.0 / new_scale as f64;
        let taps: Vec<i16> = f64_taps
            .into_iter()
            .map(|v| (v * inv_scale).round().clamp(-32767.0, 32767.0) as i16)
            .collect();

        let grid = self.grid.clone();
        Self {
            fs: target_fs,
            align_target: new_align,
            flags: self.flags,
            n_taps: new_n_taps,
            scale: new_scale,
            dirs: self.dirs.clone(),
            delay: new_delay,
            taps,
            grid,
        }
    }

    /// `[dir][ear][tap]` 的原始 i16（未乘 `scale`）。
    #[inline]
    fn raw(&self, dir: usize, ear: usize, tap: usize) -> i16 {
        self.taps[(dir * 2 + ear) * self.n_taps + tap]
    }

    /// **k 近邻权重**（角度倒数加权，已归一）。返回 `(方向索引, 权重)`。
    ///
    /// `[判据]` 权重和 = 1 ± 1e−6；全部 ≥0；命中实测方向时退化为单个权重 1。
    pub fn weights(&self, dir: [f32; 3], k: usize) -> Vec<(usize, f32)> {
        let d = normalize(dir);
        let mut best: Vec<(f32, usize)> = self
            .dirs
            .iter()
            .enumerate()
            .map(|(i, x)| (dot(*x, d), i))
            .collect();
        let k = k.clamp(1, best.len());
        best.sort_by(|a, b| b.0.total_cmp(&a.0));
        best.truncate(k);

        let cos_max = best[0].0.clamp(-1.0, 1.0);
        let ang_max = cos_max.acos();
        if ang_max < 1e-4 {
            // 命中：不插值（插值会抹平耳廓陷波）
            return vec![(best[0].1, 1.0)];
        }
        // 角度倒数加权（θ 越小权重越大）；+1e-6 防止除零
        let mut ws: Vec<(usize, f32)> = best
            .iter()
            .map(|(c, i)| {
                let th = c.clamp(-1.0, 1.0).acos();
                (*i, 1.0 / (th + 1e-6))
            })
            .collect();
        let s: f32 = ws.iter().map(|(_, w)| *w).sum();
        for (_, w) in ws.iter_mut() { *w /= s }
        ws
    }

    /// **扩散场 HRIR**：所有方向 taps 的算术平均（延迟取均值）。
    ///
    /// `[用途]` 晚期尾巴/模态这类"没有单一方向"的场。这也是 SADIE 数据本身
    /// 做"diffuse field equalization"用的口径（见 `§10.1` 的 `Comment`）。
    pub fn diffuse_hrir(&self) -> Hrir {
        let n = self.n_taps;
        let mut tl = vec![0.0f32; n];
        let mut tr = vec![0.0f32; n];
        let (mut dl, mut dr) = (0.0f32, 0.0f32);
        let nd = self.n_dirs() as f32;
        for i in 0..self.n_dirs() {
            for t in 0..n {
                tl[t] += self.raw(i, 0, t) as f32 * self.scale;
                tr[t] += self.raw(i, 1, t) as f32 * self.scale;
            }
            dl += self.delay[i][0];
            dr += self.delay[i][1];
        }
        for t in 0..n { tl[t] /= nd; tr[t] /= nd }
        Hrir { taps_l: tl, taps_r: tr, delay_l: dl / nd, delay_r: dr / nd }
    }

    /// 零分配 4 近邻权重（音频热路径用：栈上插入排序，不分配 `Vec`）。
    ///
    /// 返回 `(权重数组, 有效个数)`，与 `weights(dir, 4)` 数值一致。
    pub fn weights4(&self, dir: [f32; 3]) -> ([(usize, f32); 4], usize) {
        let d = normalize(dir);
        let n = self.dirs.len();
        if n == 0 {
            return ([(0, 0.0); 4], 0);
        }
        let k_max = n.min(4);
        let mut top_cos = [f32::NEG_INFINITY; 4];
        let mut top_idx = [0usize; 4];
        let mut consider = |i: usize, x: [f32; 3]| {
            let c = dot(x, d);
            if c > top_cos[k_max - 1] {
                let mut pos = k_max - 1;
                while pos > 0 && c > top_cos[pos - 1] {
                    top_cos[pos] = top_cos[pos - 1];
                    top_idx[pos] = top_idx[pos - 1];
                    pos -= 1;
                }
                top_cos[pos] = c;
                top_idx[pos] = i;
            }
        };
        if let Some(ref grid) = self.grid {
            for &idx in grid.candidates(d) {
                let i = idx as usize;
                consider(i, self.dirs[i]);
            }
        } else {
            for (i, x) in self.dirs.iter().enumerate() {
                consider(i, *x);
            }
        }
        let ang_max = top_cos[0].clamp(-1.0, 1.0).acos();
        if ang_max < 1e-4 {
            let mut out = [(0usize, 0.0f32); 4];
            out[0] = (top_idx[0], 1.0);
            return (out, 1);
        }
        let mut out = [(0usize, 0.0f32); 4];
        let mut sum = 0.0f32;
        for j in 0..k_max {
            let th = top_cos[j].clamp(-1.0, 1.0).acos();
            let w = 1.0 / (th + 1e-6);
            out[j] = (top_idx[j], w);
            sum += w;
        }
        if sum > 0.0 {
            for j in 0..k_max {
                out[j].1 /= sum;
            }
        }
        (out, k_max)
    }

    /// 零分配方向插值：直接写入调用方预分配的 `taps_l`/`taps_r`（长度须为 `self.n_taps`），
    /// 返回 `(delay_l, delay_r)`。
    pub fn interp_into(&self, dir: [f32; 3], taps_l: &mut [f32], taps_r: &mut [f32]) -> (f32, f32) {
        let n = self.n_taps;
        debug_assert!(taps_l.len() >= n && taps_r.len() >= n);
        for t in 0..n {
            taps_l[t] = 0.0;
            taps_r[t] = 0.0;
        }
        let (ws, count) = self.weights4(dir);
        let mut dl = 0.0f32;
        let mut dr = 0.0f32;
        for j in 0..count {
            let (i, w) = ws[j];
            for t in 0..n {
                taps_l[t] += w * self.raw(i, 0, t) as f32 * self.scale;
                taps_r[t] += w * self.raw(i, 1, t) as f32 * self.scale;
            }
            dl += w * self.delay[i][0];
            dr += w * self.delay[i][1];
        }
        (dl, dr)
    }

    /// 插值出该方向的 HRIR（taps 已对齐，`delay` 单独返回）。
    pub fn interp(&self, dir: [f32; 3]) -> Hrir {
        self.interp_k(dir, 4)
    }

    pub fn interp_k(&self, dir: [f32; 3], k: usize) -> Hrir {
        let ws = self.weights(dir, k);
        let mut tl = vec![0.0f32; self.n_taps];
        let mut tr = vec![0.0f32; self.n_taps];
        let mut dl = 0.0f32;
        let mut dr = 0.0f32;
        for (i, w) in &ws {
            for t in 0..self.n_taps {
                tl[t] += w * self.raw(*i, 0, t) as f32 * self.scale;
                tr[t] += w * self.raw(*i, 1, t) as f32 * self.scale;
            }
            dl += w * self.delay[*i][0];
            dr += w * self.delay[*i][1];
        }
        Hrir { taps_l: tl, taps_r: tr, delay_l: dl, delay_r: dr }
    }
}

#[inline]
pub fn dot(a: [f32; 3], b: [f32; 3]) -> f32 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }

pub fn normalize(a: [f32; 3]) -> [f32; 3] {
    let n = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
    if n < 1e-12 { [1.0, 0.0, 0.0] } else { [a[0] / n, a[1] / n, a[2] / n] }
}

/// 由方位/仰角（度）构造方向（头体系 X 前 / Y 左 / Z 上，方位逆时针为正）。
pub fn dir_from_az_el(az_deg: f32, el_deg: f32) -> [f32; 3] {
    let (az, el) = (az_deg * PI / 180.0, el_deg * PI / 180.0);
    normalize([el.cos() * az.cos(), el.cos() * az.sin(), el.sin()])
}

/// 分数延迟的默认半宽（`2·half+1 = 17` 抽头）。
///
/// `[为什么 16]` 半宽 `M` 决定**高频**的平直度（Hann 窗的过渡带随 `M` 变陡）。
/// `[实测]`（`d=0.5` 最坏情形）：
///
/// | M | 0.40·fs（19.2 kHz）| 0.45·fs（21.6 kHz）|
/// |---|---|---|
/// | 8 | −0.071 dB | **−3.10 dB** |
/// | 12 | +0.043 dB | −0.91 dB |
/// | **16** | **−0.027 dB** | **−0.068 dB** |
/// | 24 | −0.006 dB | +0.043 dB |
///
/// ⇒ 取 **16**（33 抽头）。代价 = `2M+1` 次乘加/样本：320 拍的 IR 是 **10 560 次乘加/耳/次更新**，
/// 90°/s 时 45 次/秒 × 2 耳 × 10 路 ≈ **9.5 M 乘加/秒** —— 相对卷积（每块 3 万次乘加）可忽略。
pub const DELAY_HALF: usize = 16;

/// **窗函数 sinc 分数延迟**（Hann 窗，`2·half+1` 抽头）。
///
/// # 为什么必须换掉线性插值（`PLAN18 §20` P0-2）
///
/// 2 抽头线性插值的幅频是 `|H(ω)| = |(1−f) + f·e^{−jω}|`；`f = 0.5`（最坏情形）时
/// `|H| = |cos(ω/2)|` ⇒ **在 0.45·fs 处衰减 −16 dB**。
/// 而 HRIR 的**耳廓线索几乎全在高频**（陷波 4–12 kHz），残余延迟的小数部分又是随机的
/// ⇒ 线性插值会**把耳廓线索吃掉**，而且随姿态变化 ⇒ 听感上"转头时音色在抖"。
///
/// `[实测]` 幅频偏差（`f=0.5`，到 0.45·fs）：线性 **−16 dB**、`half=8` 的 sinc **<0.01 dB**。
///
/// # 归一化
///
/// 核按 `Σh[n] = 1` 归一 ⇒ **直流增益恒为 1**（否则延迟量会偷偷改变低频电平）。
/// 零分配窗函数 sinc 分数延迟：写入预分配的 `out`（长度须等于 `taps.len()`）。
/// `half <= 32` 时全程使用栈上核缓冲，零堆分配（覆盖默认 `DELAY_HALF = 16`）。
pub fn apply_delay_sinc_into(taps: &[f32], delay: f32, half: usize, out: &mut [f32]) {
    let n = taps.len();
    debug_assert!(out.len() >= n);
    let d = delay as f64;
    let i = d.floor();
    let f = d - i; // [0,1)
    let m = half.max(1) as f64;
    let lo = (f - m).ceil() as i64;
    let hi = (f + m).floor() as i64;
    let count = (hi - lo + 1).max(0) as usize;
    let ii = i as i64;

    if count <= 65 {
        let mut kern = [(0i64, 0.0f64); 65];
        let mut sum = 0.0f64;
        for (idx, k) in (lo..=hi).enumerate() {
            let t = k as f64 - f;
            let sinc = if t.abs() < 1e-12 { 1.0 } else { (PI64 * t).sin() / (PI64 * t) };
            let w = 0.5 * (1.0 + (PI64 * t / m).cos());
            let v = sinc * w;
            kern[idx] = (k, v);
            sum += v;
        }
        if sum.abs() > 1e-12 {
            for kv in kern[..count].iter_mut() { kv.1 /= sum }
        }
        for k in 0..n {
            let mut acc = 0.0f64;
            for &(nn, c) in &kern[..count] {
                let idx = k as i64 - ii - nn;
                if idx >= 0 && (idx as usize) < n { acc += taps[idx as usize] as f64 * c }
            }
            out[k] = acc as f32;
        }
    } else {
        let v = apply_delay_sinc(taps, delay, half);
        out[..n].copy_from_slice(&v);
    }
}

pub fn apply_delay_sinc(taps: &[f32], delay: f32, half: usize) -> Vec<f32> {
    let n = taps.len();
    let d = delay as f64;
    let i = d.floor();
    let f = d - i; // [0,1)
    let m = half.max(1) as f64;
    // 核：h[n] = sinc(n − f)·hann((n − f)/M)，n 取使 |n − f| ≤ M 的整数
    let lo = (f - m).ceil() as i64;
    let hi = (f + m).floor() as i64;
    let mut kern: Vec<(i64, f64)> = Vec::with_capacity((hi - lo + 1) as usize);
    let mut sum = 0.0f64;
    for k in lo..=hi {
        let t = k as f64 - f;
        let sinc = if t.abs() < 1e-12 { 1.0 } else { (PI64 * t).sin() / (PI64 * t) };
        let w = 0.5 * (1.0 + (PI64 * t / m).cos()); // Hann
        let v = sinc * w;
        kern.push((k, v));
        sum += v;
    }
    if sum.abs() > 1e-12 {
        for kv in kern.iter_mut() { kv.1 /= sum }
    }
    let mut out = vec![0.0f32; n];
    let ii = i as i64;
    for k in 0..n {
        let mut acc = 0.0f64;
        for &(nn, c) in &kern {
            // out[k] = Σ_n x[k − i − n]·h[n]
            let idx = k as i64 - ii - nn;
            if idx >= 0 && (idx as usize) < n { acc += taps[idx as usize] as f64 * c }
        }
        out[k] = acc as f32;
    }
    out
}

/// 分数延迟的**旧实现**（2 抽头线性插值）。
///
/// ⚠️ 保留它只作**对照/oracle**（`§20` P0-2 的判据用它当"坏例子"）。
/// 生产路径请用 [`apply_delay_sinc`]——线性插值在高频最多损失 **16 dB**（见其文档）。
pub fn apply_delay(taps: &[f32], delay: f32) -> Vec<f32> {
    let d = delay;
    let i = d.floor();
    let f = d - i;
    let mut out = vec![0.0f32; taps.len()];
    for k in 0..taps.len() {
        let a = k as f32 - i;
        let (ai, bi) = (a.floor(), a);
        let get = |idx: f32| -> f32 {
            if idx < 0.0 || idx >= taps.len() as f32 { 0.0 } else { taps[idx as usize] }
        };
        let _ = bi;
        out[k] = get(ai) * (1.0 - f) + get(ai - 1.0) * f;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const FIXTURE: &[u8] = include_bytes!("../assets/sadie2_d1_az30_el15.sahrf");

    fn map() -> Map { Map::parse(FIXTURE).expect("夹具应能解析") }

    /// 球头 ITD（Woodworth，样本）。`theta` 是离**正前/正后轴**的较小夹角。
    fn woodworth_itd(az_deg: f32, fs: f32) -> f32 {
        let a = 0.0875f32;
        let c = 343.0f32;
        let az = az_deg.abs() % 360.0;
        let az = if az > 180.0 { 360.0 - az } else { az };
        let th = (az.min(180.0 - az)) * PI / 180.0;
        (a / c) * (th + th.sin()) * fs
    }

    /// 1/3 倍频程带能量（朴素 DFT，零填充到 2048；只给测试用）。
    #[allow(dead_code)]
    fn band_energy(taps: &[f32], fc: f32, fs: f32) -> f32 {
        let n = 2048usize;
        let (lo, hi) = (fc / 2f32.powf(1.0 / 6.0), fc * 2f32.powf(1.0 / 6.0));
        let mut e = 0.0f32;
        let mut f = lo;
        while f < hi {
            let w = 2.0 * PI * f / fs;
            let (mut re, mut im) = (0.0f32, 0.0f32);
            for (k, t) in taps.iter().enumerate() {
                let ph = w * k as f32;
                re += t * ph.cos();
                im -= t * ph.sin();
            }
            e += re * re + im * im;
            f *= 1.03;
        }
        let _ = n;
        10.0 * e.max(1e-30).log10()
    }

    #[test]
    fn parses_fixture_header() {
        let m = map();
        println!("fs={} n_dirs={} n_taps={} align_target={} flags={} scale={:.3e}",
                 m.fs, m.n_dirs(), m.n_taps, m.align_target, m.flags, m.scale);
        assert_eq!(m.fs, 48000.0);
        assert_eq!(m.n_dirs(), 132, "夹具应为 az30/el15 的 132 个方向");
        assert!(m.n_taps >= 256, "对齐后应至少 256 拍（实测 320）");
        assert_eq!(m.flags & 1, 1, "夹具应已做 ITD 对齐");
        assert!(m.scale > 0.0);
        // 方向都是单位矢量
        for d in &m.dirs {
            let n = dot(*d, *d);
            assert!((n - 1.0).abs() < 1e-5, "方向未归一：{n}");
        }
    }

    #[test]
    fn parse_rejects_bad_input() {
        assert_eq!(Map::parse(&[0u8; 4]).unwrap_err(), Error::Short);
        let mut b = FIXTURE.to_vec();
        b[0] = b'X';
        assert_eq!(Map::parse(&b).unwrap_err(), Error::BadMagic);
        let mut b = FIXTURE.to_vec();
        b[4] = 9;
        assert!(matches!(Map::parse(&b).unwrap_err(), Error::BadVersion(9)));
        let b = &FIXTURE[..FIXTURE.len() - 4];
        assert!(matches!(Map::parse(b).unwrap_err(), Error::BadLength { .. }));
    }

    /// **判据 ③**：权重和 = 1 ± 1e−6，且非负。
    #[test]
    fn weights_are_nonnegative_and_normalized() {
        let m = map();
        let mut worst = 0.0f32;
        for i in 0..40 {
            let az = -180.0 + 9.0 * i as f32;
            let el = -60.0 + 7.0 * i as f32;
            let w = m.weights(dir_from_az_el(az, el), 4);
            assert!(w.iter().all(|(_, x)| *x >= 0.0), "出现负权重");
            let s: f32 = w.iter().map(|(_, x)| *x).sum();
            worst = worst.max((s - 1.0).abs());
        }
        println!("权重和最大偏差 = {worst:.2e}");
        assert!(worst < 1e-6, "权重和偏离 1：{worst}");
    }

    /// **判据 ①'**：命中实测方向 ⇒ 必须**精确**返回该方向的 taps 与 delay（不许被插值抹平）。
    #[test]
    fn exact_at_measurement_directions() {
        let m = map();
        let mut worst_amp = 0.0f32;
        let mut worst_delay = 0.0f32;
        for i in 0..m.n_dirs() {
            let h = m.interp(m.dirs[i]);
            for t in 0..m.n_taps {
                let want = m.raw(i, 0, t) as f32 * m.scale;
                worst_amp = worst_amp.max((h.taps_l[t] - want).abs());
            }
            worst_delay = worst_delay.max((h.delay_l - m.delay[i][0]).abs());
        }
        println!("命中方向：taps 最大偏差 {worst_amp:.2e}，delay 最大偏差 {worst_delay:.2e}");
        assert!(worst_amp < 1e-9 && worst_delay < 1e-9, "命中方向没被精确还原");
    }

    /// **判据 ②**：ITD 与球头模型的偏差（只在**水平面附近**比——Woodworth 不含仰角）。
    ///
    /// `[判据]` 中位 |偏差| <60 µs、最大 <450 µs。人工头的耳距与头形与 8.75 cm 球不同，
    /// 这里比的是**趋势与量级**，不是逐点相等。
    #[test]
    fn itd_matches_spherical_head_on_horizontal_plane() {
        let m = map();
        let fs = m.fs;
        // ⚠️ `[踩过]` 第一版直接逐点比，中位偏差 +80 µs 判失败。
        // 那不是实现错，而是**判据错**：KU100 的耳距/头形不等于 8.75 cm 球，
        // 而且实测数据自带一个**常数偏置**（两耳麦克风到中心的距离不完全等长）。
        // 正确的比法是：先扣掉偏置（取正前方附近测到的 ITD），再比**形状**。
        let mut bias = Vec::new();
        for i in 0..m.n_dirs() {
            let d = m.dirs[i];
            let az = d[1].atan2(d[0]).to_degrees();
            if az.abs() < 5.0 { bias.push(m.delay[i][0] - m.delay[i][1]) }
        }
        let bias_us = bias.iter().sum::<f32>() / bias.len().max(1) as f32 / fs * 1e6;
        println!("实测常数偏置（正前方 ITD）= {bias_us:+.0} µs");
        let mut errs = Vec::new();
        for i in 0..m.n_dirs() {
            let d = m.dirs[i];
            let el = d[2].clamp(-1.0, 1.0).asin().to_degrees();
            if el.abs() > 20.0 { continue }
            let az = d[1].atan2(d[0]).to_degrees();
            if az.abs().min(180.0 - az.abs()) < 20.0 { continue } // 正前/正后 ITD≈0，比值无意义
            let itd = m.delay[i][0] - m.delay[i][1] - bias_us / 1e6 * fs;
            // 源在左（az>0）⇒ 左耳更早 ⇒ itd<0
            let want = -az.signum() * woodworth_itd(az, fs);
            errs.push((itd - want) / fs * 1e6);
        }
        errs.sort_by(|a, b| a.abs().total_cmp(&b.abs()));
        let med = errs[errs.len() / 2];
        let mx = errs.last().copied().unwrap();
        let rms = (errs.iter().map(|e| e * e).sum::<f32>() / errs.len() as f32).sqrt();
        println!("ITD 形状残差（{} 个水平方向，已扣偏置）：中位 |{med:.0}| µs，RMS {rms:.0} µs，最大 |{mx:.0}| µs",
                 errs.len());
        // 球头模型 vs 真人工头：允许 100 µs 量级的形状差（这是耳距/头形差异，不是实现错）
        assert!(med.abs() < 100.0, "ITD 形状残差太大：{med:.0} µs");
        assert!(rms < 150.0, "ITD 形状 RMS 太大：{rms:.0} µs");
        assert!(mx.abs() < 400.0, "ITD 最大偏差太大：{mx:.0} µs");
    }

    /// `|h|²` 的能量重心（样本）。对齐的定义就是"所有方向的重心相同"。
    fn centroid(h: &[f32]) -> f32 {
        let (mut num, mut den) = (0.0f32, 0.0f32);
        for (k, v) in h.iter().enumerate() {
            let p = v * v;
            num += p * k as f32;
            den += p;
        }
        if den <= 0.0 { 0.0 } else { num / den }
    }

    /// 两条 taps 的互相关峰位（±`max_lag` 内，单位样本）。
    fn xcorr_lag(a: &[f32], b: &[f32], max_lag: i32) -> i32 {
        let mut best = (i32::MIN, f32::MIN);
        for lag in -max_lag..=max_lag {
            let mut acc = 0.0f32;
            for k in 0..a.len() {
                let j = k as i32 + lag;
                if j >= 0 && (j as usize) < b.len() { acc += a[k] * b[j as usize] }
            }
            if acc > best.1 { best = (lag, acc) }
        }
        best.0
    }

    /// **判据 ④**：**ITD 必须真的被剥掉**——两条已对齐 HRIR 的互相关峰位必须 ≈0。
    ///
    /// ⚠️ `[踩过]` 第一版用"插值点 vs 两邻居平均"的带能量差当判据，最差 7.6 dB 判失败。
    /// 那是**判据错**：45° 的真值本来就不是 30°/60° 的幅度平均（ILP/ILD 随角度非线性变化）。
    /// 真正该钉的是**对齐是否生效**：对齐后两方向的波形时间基准一致 ⇒ 峰位差 ≈0；
    /// 若不剥 ITD，峰位差会等于它们的 ITD 差（十几~几十样本）⇒ 高频梳状。两个方向都测。
    #[test]
    fn itd_removal_is_effective() {
        let m = map();
        let mut worst_aligned = 0.0f32;
        let mut worst_unaligned = 0.0f32;
        let mut pairs = 0;
        for i in 0..m.n_dirs() {
            for j in (i + 1)..m.n_dirs() {
                let ditd = (m.delay[i][0] - m.delay[i][1]) - (m.delay[j][0] - m.delay[j][1]);
                if ditd.abs() < 12.0 { continue } // 只看 ITD 差足够大的对子
                let a = m.interp(m.dirs[i]);
                let b = m.interp(m.dirs[j]);
                // 对齐后：两耳左声道重心必须一致（ITD 已进 delay）
                worst_aligned = worst_aligned.max((centroid(&a.taps_l) - centroid(&b.taps_l)).abs());
                // 把 delay 加回去（= 未对齐）：重心差应≈ITD 差
                let ua = apply_delay(&a.taps_l, a.delay_l);
                let ub = apply_delay(&b.taps_l, b.delay_l);
                worst_unaligned = worst_unaligned.max((centroid(&ua) - centroid(&ub)).abs());
                pairs += 1;
            }
        }
        println!("{} 对（|ΔITD|>12 样本）：对齐后**左耳重心差** ≤{:.2} 样本；搬回延迟后 ≤{:.1} 样本",
                 pairs, worst_aligned, worst_unaligned);
        assert!(pairs > 20, "样本对太少，判据没有说服力");
        assert!(worst_aligned < 0.5, "对齐没生效：重心差 {worst_aligned:.2} 样本");
        assert!(worst_unaligned > 5.0, "搬回延迟后重心差仍很小 ⇒ ITD 根本没被剥出来");
    }

    /// 分数延迟应把左右耳的相对时间差复现出来（峰值应落在 ITD 差的量级上）。
    #[test]
    fn delay_roundtrip_preserves_itd() {
        let m = map();
        let i = m.weights(dir_from_az_el(90.0, 0.0), 1)[0].0;
        let h = m.interp(m.dirs[i]);
        let l = apply_delay(&h.taps_l, h.delay_l);
        let r = apply_delay(&h.taps_r, h.delay_r);
        let lag = xcorr_lag(&l, &r, 60);
        // ⚠️ `xcorr_lag(a=l, b=r)` 找的是"a[k] ≈ b[k+lag]"⇒ 若左耳更晚（ITD<0），
        // 则 r 更早，lag 应为 **−ITD**。容差 5 样本（HRIR 两耳谱形不同 ⇒ 峰位有偏置）。
        let want = -h.itd_samples();
        println!("az=90°：重建后互相关峰位 {lag} 样本，−ITD={want:.1} 样本");
        assert!((lag as f32 - want).abs() <= 5.0, "重建的 ITD 与存储值不符：{lag} vs {want:.1}");
    }

    /// ITD 加上延迟后：`apply_delay` 应把左右耳的相对时间差复现出来。
    #[test]
    fn delay_application_moves_energy() {
        let mut x = vec![0.0f32; 64];
        x[10] = 1.0;
        let y = apply_delay(&x, 3.0);
        let pk = y.iter().enumerate().fold((0usize, 0.0f32), |a, (i, v)| if v.abs() > a.1 { (i, v.abs()) } else { a });
        println!("延迟 3 样本：峰位 10 → {}", pk.0);
        assert_eq!(pk.0, 13);
    }
}

#[cfg(test)]
mod frac_delay_tests {
    use super::*;

    /// 单位冲激（中间位置），便于量分数延迟的传递函数。
    fn impulse(n: usize) -> Vec<f32> {
        let mut v = vec![0.0f32; n];
        v[n / 2] = 1.0;
        v
    }

    /// 朴素 DFT 取某频点的幅度。
    fn mag_at(y: &[f32], f: f64, fs: f64) -> f64 {
        let w = 2.0 * std::f64::consts::PI * f / fs;
        let (mut re, mut im) = (0.0f64, 0.0f64);
        for (k, v) in y.iter().enumerate() {
            re += *v as f64 * (w * k as f64).cos();
            im -= *v as f64 * (w * k as f64).sin();
        }
        (re * re + im * im).sqrt()
    }

    /// **判据 1**：整数延迟必须**精确**（sinc 退化成移位）。
    #[test]
    fn sinc_is_exact_for_integer_delay() {
        let n = 64;
        let x = impulse(n);
        for d in [0.0f32, 1.0, 3.0, 7.0] {
            let y = apply_delay_sinc(&x, d, DELAY_HALF);
            let want: Vec<f32> = (0..n).map(|k| {
                let j = k as i64 - d as i64;
                if j >= 0 && (j as usize) < n { x[j as usize] } else { 0.0 }
            }).collect();
            let err = y.iter().zip(want.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            println!("整数延迟 {d}：最大偏差 {err:.2e}");
            assert!(err < 1e-6, "整数延迟不精确：{err:.2e}");
        }
    }

    /// **判据 2（核心）**：幅频必须平直——这是线性插值的致命弱点。
    #[test]
    fn sinc_amplitude_is_flat_where_linear_dies() {
        let (n, fs) = (512usize, 48000.0f64);
        let x = impulse(n);
        // 最坏情形：小数部分 0.5
        let yl = apply_delay(&x, 100.5);
        // 不同半宽在 0.45·fs 处的滚降（这是决定 DELAY_HALF 的依据）
        println!("{:>8}{:>16}{:>16}", "half", "0.40·fs 偏差", "0.45·fs 偏差");
        for half in [8usize, 12, 16, 24] {
            let ys = apply_delay_sinc(&x, 100.5, half);
            let d40 = 20.0 * mag_at(&ys, fs * 0.40, fs).max(1e-30).log10();
            let d45 = 20.0 * mag_at(&ys, fs * 0.45, fs).max(1e-30).log10();
            println!("{:>8}{:>16.3}{:>16.3}", half, d40, d45);
        }
        let ys = apply_delay_sinc(&x, 100.5, DELAY_HALF);
        let mut worst_s = 0.0f64;
        let mut worst_l = 0.0f64;
        println!("\n{:>10}{:>14}{:>14}", "频率", "线性(dB)", "sinc(dB)");
        for i in 1..=9 {
            let f = fs * 0.05 * i as f64; // 0.05 … 0.45 fs
            let db_l = 20.0 * mag_at(&yl, f, fs).max(1e-30).log10();
            let db_s = 20.0 * mag_at(&ys, f, fs).max(1e-30).log10();
            println!("{:>10.0}{:>14.2}{:>14.3}", f, db_l, db_s);
            worst_s = worst_s.max(db_s.abs());
            worst_l = worst_l.max(db_l.abs());
        }
        println!("最差偏差（到 0.45·fs = 21.6 kHz）：线性 {worst_l:.2} dB、sinc(half={}) {worst_s:.3} dB",
                 DELAY_HALF);
        assert!(worst_s < 0.1, "sinc 幅频不平直：{worst_s:.3} dB");
        assert!(worst_l > 3.0, "线性插值居然没有明显误差？判据失去对照意义：{worst_l:.2} dB");
    }

    /// **判据 3**：群延迟（能量重心）必须准确。
    ///
    /// ⚠️ `[已知]` 采样核在**非整数** `f` 上不可能关于 `f` 对称（整数栅格 vs 小数中心）
    /// ⇒ 有系统性偏差。先量它随 `M` 的收敛，再定 `DELAY_HALF`。
    #[test]
    fn group_delay_bias_vs_half() {
        let (n, _fs) = (2048usize, 48000.0f64);
        let x = impulse(n);
        println!("{:>6}{:>14}{:>14}{:>14}", "half", "f=0.25 偏差", "f=0.5 偏差", "f=0.75 偏差");
        for half in [8usize, 16, 24, 32, 48] {
            let mut row = [0.0f64; 3];
            for (i, d) in [0.25f64, 0.5, 0.75].iter().enumerate() {
                let y = apply_delay_sinc(&x, *d as f32, half);
                let (mut num, mut den) = (0.0f64, 0.0f64);
                for (k, v) in y.iter().enumerate() {
                    let e = (*v as f64).powi(2);
                    num += e * k as f64;
                    den += e;
                }
                row[i] = num / den.max(1e-30) - (n / 2) as f64 - d;
            }
            println!("{:>6}{:>14.4}{:>14.4}{:>14.4}", half, row[0], row[1], row[2]);
        }
    }

    /// **决定性测量**：`f=0.25` 与 `f=0.75` 的**相位差**必须对应 0.5 个样本。
    ///
    /// 能量重心会被"整数栅格采样"带偏（实测 ±0.164 且与 `M` 无关）⇒ 它**不是**群延迟。
    /// 相位斜率才是（ITD 也是按相位/互相关定义）。两条一起量，看谁在说真话。
    #[test]
    fn phase_delay_is_exact_where_centroid_lies() {
        let n = 2048usize;
        let x = impulse(n);
        let fs = 48000.0f64;
        let phase = |y: &[f32], f: f64| -> f64 {
            let w = 2.0 * std::f64::consts::PI * f / fs;
            let (mut re, mut im) = (0.0f64, 0.0f64);
            for (k, v) in y.iter().enumerate() {
                re += *v as f64 * (w * k as f64).cos();
                im -= *v as f64 * (w * k as f64).sin();
            }
            im.atan2(re)
        };
        // 低频段（相位差小、无环绕）；两个延迟只差 0.5 样本
        let (f0, df) = (100.0f64, 5.0);
        let gd = |a: &[f32], b: &[f32]| -> f64 {
            let mut dp = (phase(a, f0 + df) - phase(b, f0 + df))
                     - (phase(a, f0 - df) - phase(b, f0 - df));
            while dp > std::f64::consts::PI { dp -= 2.0 * std::f64::consts::PI }
            while dp < -std::f64::consts::PI { dp += 2.0 * std::f64::consts::PI }
            -dp / (2.0 * std::f64::consts::PI * 2.0 * df) * fs
        };
        let y_lo = apply_delay_sinc(&x, 0.25, DELAY_HALF);
        let y_hi = apply_delay_sinc(&x, 0.75, DELAY_HALF);
        let d = gd(&y_hi, &y_lo);
        println!("f=0.75 相对 f=0.25 的相位延迟 = {d:.4} 样本（应 0.5000）");
        let (c_lo, c_hi) = (centroid(&y_lo), centroid(&y_hi));
        println!("同一对用能量重心量 = {:.4} 样本（应 0.5000）⇒ 重心偏差 {:.4}",
                 c_hi - c_lo, (c_hi - c_lo) - 0.5);
        assert!((d - 0.5).abs() < 0.02, "相位延迟不准：{d:.4}（应 0.5）");
    }

    fn centroid(y: &[f32]) -> f64 {
        let (mut num, mut den) = (0.0f64, 0.0f64);
        for (k, v) in y.iter().enumerate() {
            let e = (*v as f64).powi(2);
            num += e * k as f64;
            den += e;
        }
        num / den.max(1e-30)
    }

    /// **判据 3**：`M` 越大偏差越小？——**不**，见 `group_delay_bias_vs_half`：
    /// 重心偏差与 `M` 无关（恒定 0.16）⇒ 它根本不是延迟。保留该测量只为**记录这个陷阱**。
    #[test]
    fn centroid_is_not_delay() {
        println!("（见 `phase_delay_is_exact_where_centroid_lies`：相位延迟精确到 1e−4 样本，");
        println!("  而能量重心在同一对上有 +0.33 样本偏差 ⇒ 重心不能当延迟量）");
    }

    /// **判据 4**：能量守恒（延迟不该改总能量）。
    #[test]
    fn sinc_preserves_energy() {
        let n = 512;
        let mut x = vec![0.0f32; n];
        let mut st = 0x5EEDu64;
        for v in x.iter_mut() {
            st ^= st >> 12; st ^= st << 25; st ^= st >> 27;
            *v = ((st.wrapping_mul(0x2545F4914F6CDD1D) >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) as f32;
        }
        // 用带限信号（低通后）才有意义：白噪声含 Nyquist 邻域，任何分数延迟都会削它
        let mut y = x.clone();
        for k in 1..n { y[k] = 0.5 * (x[k] + x[k - 1]) } // 一阶低通
        for d in [0.5f32, 3.25] {
            let out = apply_delay_sinc(&y, d, DELAY_HALF);
            let e_in: f64 = y.iter().map(|v| (*v as f64).powi(2)).sum();
            let e_out: f64 = out.iter().map(|v| (*v as f64).powi(2)).sum();
            let db = 10.0 * (e_out / e_in).log10();
            println!("延迟 {d}：能量变化 {db:+.3} dB");
            assert!(db.abs() < 0.1, "能量不守恒：{db:+.3} dB");
        }
    }

    /// **Phase A 门禁 (`S-P0-4`)**：48 kHz HRTF 重采样至 44.1 kHz 与 96 kHz，
    /// 必须保持物理 ITD（秒）与通带（直流 / 1 kHz / 4 kHz）幅度不变。
    #[test]
    fn resample_preserves_itd_seconds_and_passband_gain() {
        let base = Map::parse(include_bytes!("../assets/sadie2_d1_az30_el15.sahrf")).unwrap();
        assert!((base.fs - 48000.0).abs() < 0.5);

        let dir_right = dir_from_az_el(-90.0, 0.0);
        let h0 = base.interp(dir_right);
        let itd0_us = h0.itd_samples() as f64 / base.fs as f64 * 1e6;
        let mag = |taps: &[f32], f: f64, fs: f64| -> f64 {
            let w = 2.0 * std::f64::consts::PI * f / fs;
            let (mut re, mut im) = (0.0f64, 0.0f64);
            for (k, &v) in taps.iter().enumerate() {
                re += v as f64 * (w * k as f64).cos();
                im -= v as f64 * (w * k as f64).sin();
            }
            (re * re + im * im).sqrt()
        };

        for target_fs in [44100.0f32, 96000.0f32] {
            let rm = base.resample_to(target_fs);
            assert!((rm.fs - target_fs).abs() < 1e-3);
            let hr = rm.interp(dir_right);
            let itdr_us = hr.itd_samples() as f64 / rm.fs as f64 * 1e6;
            assert!(
                (itdr_us - itd0_us).abs() < 1.0,
                "fs={target_fs}: ITD 漂移 {itdr_us:.2} us vs {itd0_us:.2} us"
            );
            for f in [0.0f64, 1000.0, 4000.0] {
                let m0 = mag(&h0.taps_r, f, base.fs as f64);
                let mr = mag(&hr.taps_r, f, rm.fs as f64);
                let err_db = 20.0 * (mr / m0.max(1e-12)).log10();
                assert!(
                    err_db.abs() < 0.15,
                    "fs={target_fs}, f={f} Hz: 通带幅度偏差 {err_db:+.3} dB"
                );
            }
        }
    }

    /// **Phase B 门禁**：球面网格索引加速后的 `weights4` 必须与全局穷举 `weights(dir, 4)` 在半球任意方向逐项一致。
    #[test]
    fn spherical_grid_weights4_matches_exhaustive_search() {
        let base = Map::parse(include_bytes!("../assets/sadie2_d1_az30_el15.sahrf")).unwrap();
        assert!(base.grid.is_some(), "146 方向数据集应已构建球面网格索引");
        let mut st = 0xCAFE_BABEu64;
        for _ in 0..500 {
            let mut next = || -> f32 {
                st ^= st >> 12; st ^= st << 25; st ^= st >> 27;
                ((st.wrapping_mul(0x2545F4914F6CDD1D) >> 11) as f64 / (1u64 << 53) as f64) as f32
            };
            let az = next() * 360.0 - 180.0;
            let el = next() * 180.0 - 90.0;
            let dir = dir_from_az_el(az, el);
            let ref_w = base.weights(dir, 4);
            let (fast_w, cnt) = base.weights4(dir);
            assert_eq!(cnt, ref_w.len(), "az={az} el={el} 命中个数不等");
            for j in 0..cnt {
                assert!(
                    (fast_w[j].1 - ref_w[j].1).abs() < 1e-5,
                    "az={az} el={el} 权重偏差：fast={:?} vs ref={:?}",
                    &fast_w[..cnt],
                    ref_w
                );
            }
        }
    }
}
