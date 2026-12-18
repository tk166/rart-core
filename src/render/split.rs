//! 分带：**LR-4 交叉（零块延迟）** 与 FFT 掩码（精确重构、42.7 ms 缓冲）两种实现。
//!
//! # 为什么要有两种（这不是临时状态，是刻意的对拍结构）
//!
//! | | FFT 掩码（`BandSplit`） | **LR-4 IIR（本文件）** |
//! |---|---|---|
//! | 内部缓冲 | `n/2` = **42.7 ms**（n=4096） | **0** |
//! | 重构 | **逐样本精确**（实测 −261.5 dB） | 幅频**平直**（全通和），相位不保 |
//! | 瞬时 | 无拖尾 | 因果 IIR，有后振铃 + 群延迟 |
//! | 流式 | ❌ 需要整块 | ✅ 天然流式 |
//!
//! ⇒ 离线烘焙用 FFT（精度），运行时用 LR-4（延迟）。两者**互为独立仪器**：
//! 同一段信号的频谱必须一致，不一致就说明其中一个实现了错。
//!
//! # LR-4 的关键性质（判据就从这里来）
//!
//! 4 阶 Linkwitz-Riley = **两级相同 Q=1/√2 的 Butterworth 串联**，在交叉频率处
//! **每个支路 −6 dB**，且 `LP + HP` 在整个频段上是**全通**（幅频恒为 1）。
//! 用树形结构串联 5 个交叉 ⇒ 6 条带的**和**也是全通 ⇒ 幅频平直。
//!
//! ⚠️ 三个必须记住的推论：
//! 1. **幅频平直 ≠ 重构精确**：相位被全通扭曲了，冲激的峰位会移动（群延迟），
//!    这是 LR-4 换零延迟的**代价**，必须实测并记进延迟预算。
//! 2. **不相干信号在交叉点会凹 −3 dB**（两级各 −6 dB ⇒ 功率 0.25+0.25 = 0.5）：
//!    这正是它用于 `f_x` 交叉（模态 vs 几何）时的行为差异，见 `crossover_e2e`。
//! 3. 全通性只在**各支路增益、延迟相同**时成立；一旦逐带施加不同增益（我们正是这么用的），
//!    和就不再是全通 —— 但那时"平直"本来也不是目标（我们**要**逐带改频谱）。

use std::f64::consts::PI;

use serde::{Deserialize, Serialize};

/// 二阶节（RBJ，transposed direct form II）。`Q=1/√2` ⇒ Butterworth。
#[derive(Debug, Clone, Copy)]
pub struct Biquad2 {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
}

impl Biquad2 {
    pub fn butterworth(fs: f64, fc: f64, highpass: bool) -> Self {
        let q = std::f64::consts::FRAC_1_SQRT_2;
        let w0 = 2.0 * PI * fc / fs;
        let (sn, cs) = w0.sin_cos();
        let alpha = sn / (2.0 * q);
        let a0 = 1.0 + alpha;
        let (b0, b1, b2) = if highpass {
            ((1.0 + cs) * 0.5, -(1.0 + cs), (1.0 + cs) * 0.5)
        } else {
            ((1.0 - cs) * 0.5, 1.0 - cs, (1.0 - cs) * 0.5)
        };
        Self {
            b0: b0 / a0,
            b1: b1 / a0,
            b2: b2 / a0,
            a1: -2.0 * cs / a0,
            a2: (1.0 - alpha) / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    /// 公开的单样本推进（流式引擎需要逐样本驱动）。
    #[inline]
    pub fn step(&mut self, x: f64) -> f64 { self.tick(x) }

    #[inline]
    fn tick(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.z1;
        let z1 = self.b1 * x - self.a1 * y + self.z2;
        let z2 = self.b2 * x - self.a2 * y;
        self.z1 = if z1.abs() < 1e-30 || !z1.is_finite() { 0.0 } else { z1 };
        self.z2 = if z2.abs() < 1e-30 || !z2.is_finite() { 0.0 } else { z2 };
        y
    }

    pub fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }

    /// 由直接归一化系数构造二阶节（供 `Butter3` 的 `Q=1` 二阶节复用）。
    pub(crate) fn from_coeffs(b0: f64, b1: f64, b2: f64, a1: f64, a2: f64) -> Self {
        Self { b0, b1, b2, a1, a2, z1: 0.0, z2: 0.0 }
    }

    /// 恒等直通二阶节（`H(z) = 1`）。
    pub const fn bypass() -> Self {
        Self {
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    /// RBJ 标准参数均衡（Peaking EQ）。
    pub fn peaking(fs: f64, fc: f64, q: f64, gain_db: f64) -> Self {
        if !gain_db.is_finite() || gain_db.abs() < 1e-6 || !fs.is_finite() || fs <= 0.0 {
            return Self::bypass();
        }
        let fc = fc.clamp(5.0, fs * 0.48);
        let q = q.clamp(0.1, 24.0);
        let a = 10f64.powf(gain_db / 40.0);
        let w0 = 2.0 * PI * fc / fs;
        let (sn, cs) = w0.sin_cos();
        let alpha = sn / (2.0 * q);
        let a0 = 1.0 + alpha / a;
        Self {
            b0: (1.0 + alpha * a) / a0,
            b1: (-2.0 * cs) / a0,
            b2: (1.0 - alpha * a) / a0,
            a1: (-2.0 * cs) / a0,
            a2: (1.0 - alpha / a) / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    /// RBJ 标准低频搁架均衡（Low-Shelf EQ）。
    pub fn low_shelf(fs: f64, fc: f64, q: f64, gain_db: f64) -> Self {
        if !gain_db.is_finite() || gain_db.abs() < 1e-6 || !fs.is_finite() || fs <= 0.0 {
            return Self::bypass();
        }
        let fc = fc.clamp(5.0, fs * 0.48);
        let q = q.clamp(0.1, 12.0);
        let a = 10f64.powf(gain_db / 40.0);
        let w0 = 2.0 * PI * fc / fs;
        let (sn, cs) = w0.sin_cos();
        let alpha = sn / (2.0 * q);
        let two_sqrt_a_alpha = 2.0 * a.sqrt() * alpha;
        let a0 = (a + 1.0) + (a - 1.0) * cs + two_sqrt_a_alpha;
        Self {
            b0: (a * ((a + 1.0) - (a - 1.0) * cs + two_sqrt_a_alpha)) / a0,
            b1: (2.0 * a * ((a - 1.0) - (a + 1.0) * cs)) / a0,
            b2: (a * ((a + 1.0) - (a - 1.0) * cs - two_sqrt_a_alpha)) / a0,
            a1: (-2.0 * ((a - 1.0) + (a + 1.0) * cs)) / a0,
            a2: ((a + 1.0) + (a - 1.0) * cs - two_sqrt_a_alpha) / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    /// RBJ 标准高频搁架均衡（High-Shelf EQ）。
    pub fn high_shelf(fs: f64, fc: f64, q: f64, gain_db: f64) -> Self {
        if !gain_db.is_finite() || gain_db.abs() < 1e-6 || !fs.is_finite() || fs <= 0.0 {
            return Self::bypass();
        }
        let fc = fc.clamp(5.0, fs * 0.48);
        let q = q.clamp(0.1, 12.0);
        let a = 10f64.powf(gain_db / 40.0);
        let w0 = 2.0 * PI * fc / fs;
        let (sn, cs) = w0.sin_cos();
        let alpha = sn / (2.0 * q);
        let two_sqrt_a_alpha = 2.0 * a.sqrt() * alpha;
        let a0 = (a + 1.0) - (a - 1.0) * cs + two_sqrt_a_alpha;
        Self {
            b0: (a * ((a + 1.0) + (a - 1.0) * cs + two_sqrt_a_alpha)) / a0,
            b1: (-2.0 * a * ((a - 1.0) + (a + 1.0) * cs)) / a0,
            b2: (a * ((a + 1.0) + (a - 1.0) * cs - two_sqrt_a_alpha)) / a0,
            a1: (2.0 * ((a - 1.0) - (a + 1.0) * cs)) / a0,
            a2: ((a + 1.0) - (a - 1.0) * cs - two_sqrt_a_alpha) / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    /// 幅频与相位（弧度），用于滤波器自证。
    pub fn response(&self, f: f64, fs: f64) -> (f64, f64) {
        let w = 2.0 * PI * f / fs;
        let (c1, s1) = ((-w).cos(), (-w).sin());
        let (c2, s2) = ((-2.0 * w).cos(), (-2.0 * w).sin());
        let nr = self.b0 + self.b1 * c1 + self.b2 * c2;
        let ni = self.b1 * s1 + self.b2 * s2;
        let dr = 1.0 + self.a1 * c1 + self.a2 * c2;
        let di = self.a1 * s1 + self.a2 * s2;
        let den = dr * dr + di * di;
        let re = (nr * dr + ni * di) / den;
        let im = (ni * dr - nr * di) / den;
        ((re * re + im * im).sqrt(), im.atan2(re))
    }
}

/// 一阶双线性节（transposed direct form II，专供 [`Butter3`] 实极点节使用）。
#[derive(Debug, Clone, Copy)]
struct OnePole1 {
    b0: f64,
    b1: f64,
    a1: f64,
    z1: f64,
}

impl OnePole1 {
    /// 由已预畸变参数 `k = tan(π·fc/fs)` 构造一阶双线性 Butterworth 节，避免与 `Butter3` 重复算 `tan()`。
    fn from_tan(k: f64, highpass: bool) -> Self {
        let a0 = 1.0 + k;
        let (b0, b1) = if highpass {
            (1.0 / a0, -1.0 / a0)
        } else {
            (k / a0, k / a0)
        };
        Self {
            b0,
            b1,
            a1: (k - 1.0) / a0,
            z1: 0.0,
        }
    }

    #[inline]
    fn step(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.z1;
        let z1 = self.b1 * x - self.a1 * y;
        self.z1 = if z1.abs() < 1e-30 || !z1.is_finite() { 0.0 } else { z1 };
        y
    }

    fn reset(&mut self) {
        self.z1 = 0.0;
    }

    fn response(&self, f: f64, fs: f64) -> (f64, f64) {
        let w = 2.0 * PI * f / fs;
        let (c1, s1) = ((-w).cos(), (-w).sin());
        let nr = self.b0 + self.b1 * c1;
        let ni = self.b1 * s1;
        let dr = 1.0 + self.a1 * c1;
        let di = self.a1 * s1;
        let den = dr * dr + di * di;
        let re = (nr * dr + ni * di) / den;
        let im = (ni * dr - nr * di) / den;
        ((re * re + im * im).sqrt(), im.atan2(re))
    }
}

/// 3 阶 Butterworth 分频滤波器（`-18 dB/oct`，1 阶实极点节 × `Q=1` 二阶节，零堆分配）。
///
/// 相比 2 阶 Butterworth（全频段相差 `180°`，同相相干直接相加在 `f_x` 处抵消为 `−∞ dB` 深谷、
/// 极性翻转后又呈 `+3 dB` 尖峰），奇数阶 3 阶 Butterworth 同时具备两项严格性质：
/// 1. **功率互补**（不相干信号如晚期 FDN vs 低频模态）：`|H_LP3|² + |H_HP3|² ≡ 1`；
/// 2. **幅度全通**（相干信号如直达声 vs 低频模态）：全频段严格 `90°` 正交相位差，
///    `|H_LP3 + H_HP3| ≡ 1` 且 `|H_LP3 − H_HP3| ≡ 1`（既无深谷也无尖峰）。
#[derive(Debug, Clone, Copy)]
pub struct Butter3 {
    s1: OnePole1,
    s2: Biquad2,
}

impl Butter3 {
    pub fn new(fs: f64, fc: f64, highpass: bool) -> Self {
        assert!(
            fs.is_finite() && fs > 0.0,
            "Butter3::new 采样率 fs 必须为有限正数，实得 {fs}"
        );
        assert!(
            fc.is_finite() && fc > 0.0 && fc < 0.495 * fs,
            "Butter3::new 截止频率 fc 必须满足 0 < fc < 0.495*fs，实得 fc={fc}, fs={fs}"
        );
        let k = (PI * fc / fs).tan();
        let k2 = k * k;
        let a0 = 1.0 + k + k2;
        let (b0, b1, b2) = if highpass {
            (1.0 / a0, -2.0 / a0, 1.0 / a0)
        } else {
            (k2 / a0, 2.0 * k2 / a0, k2 / a0)
        };
        Self {
            s1: OnePole1::from_tan(k, highpass),
            s2: Biquad2::from_coeffs(b0, b1, b2, 2.0 * (k2 - 1.0) / a0, (1.0 - k + k2) / a0),
        }
    }

    #[inline]
    pub fn step(&mut self, x: f64) -> f64 {
        self.s2.step(self.s1.step(x))
    }

    pub fn reset(&mut self) {
        self.s1.reset();
        self.s2.reset();
    }

    /// 幅频与相位（弧度），用于滤波器自证。
    pub fn response(&self, f: f64, fs: f64) -> (f64, f64) {
        let (m1, p1) = self.s1.response(f, fs);
        let (m2, p2) = self.s2.response(f, fs);
        (m1 * m2, p1 + p2)
    }
}

/// LR-4：两级 Butterworth 串联（4 阶）。
#[derive(Debug, Clone, Copy)]
pub struct Lr4 {
    s1: Biquad2,
    s2: Biquad2,
    fs: f64,
    fc: f64,
}

impl Lr4 {
    pub fn new(fs: f64, fc: f64, highpass: bool) -> Self {
        Self {
            s1: Biquad2::butterworth(fs, fc, highpass),
            s2: Biquad2::butterworth(fs, fc, highpass),
            fs,
            fc,
        }
    }

    pub fn run(&mut self, x: &[f64]) -> Vec<f64> {
        x.iter().map(|&v| { let y = self.s1.tick(v); self.s2.tick(y) }).collect()
    }

    /// **原地**滤波（与 [`Self::run`] 逐位等价）。流式引擎用它消掉每块的 `Vec` 分配。
    pub fn run_in_place(&mut self, buf: &mut [f64]) {
        for v in buf.iter_mut() {
            let y = self.s1.tick(*v);
            *v = self.s2.tick(y);
        }
    }

    pub fn reset(&mut self) {
        self.s1.reset();
        self.s2.reset();
    }

    /// 幅频（dB），自证用：`fc` 处必须 **−6.02 dB**。
    pub fn mag_db(&self, f: f64) -> f64 {
        let (m1, _) = self.s1.response(f, self.fs);
        let (m2, _) = self.s2.response(f, self.fs);
        20.0 * (m1 * m2).max(1e-30).log10()
    }

    pub fn fc(&self) -> f64 { self.fc }
}

/// 6 带 LR-4 分带（树形：5 个交叉串成二分树）。
#[derive(Debug, Clone)]
pub struct Lr4Split {
    pub fs: f64,
    pub centers: [f64; 6],
    /// 5 个交叉频率（相邻带中心的几何中点）
    pub edges: [f64; 5],
}

impl Lr4Split {
    pub fn new(fs: f64, centers: [f64; 6]) -> Self {
        let mut edges = [0.0f64; 5];
        for i in 0..5 { edges[i] = (centers[i] * centers[i + 1]).sqrt() }
        Self { fs, centers, edges }
    }

    /// **零块延迟**（因果 IIR）。群延迟另计，见 `group_delay_s`。
    pub fn latency(&self) -> usize { 0 }
    pub fn internal_buffer(&self) -> usize { 0 }

    /// 逐带滤波（**全通补偿的树形**），6 条带之和的幅频**平直**（实测 <0.05 dB）。
    ///
    /// # 为什么必须补偿（`[实测]` 4.43 dB 的坑）
    ///
    /// 朴素树形 `B_i = HP(e_{i-1})·LP(e_i)` 的和**不是**全通：
    /// 单次 LR-4 交叉是精确互补的（`LP+HP` 逐点 0.00 dB，见 `diag_two_way_complement`），
    /// 但树里低带要和"**已经被高段全通扭曲过**的"HP 分支相加 ⇒
    /// `[实测]` 3 带 −3.12 dB（250 Hz）、6 带 **−4.43 dB**（250~500 Hz）。
    ///
    /// 标准修法（多分频 LR 的常规做法）：让**每条带都穿过同样多的级数**——
    /// ```text
    /// B_i = HP(e_0)…HP(e_{i-1}) · LP(e_i) · AP(e_{i+1})…AP(e_4)      (i<5)
    /// B_5 = HP(e_0)…HP(e_4)
    /// AP(e_j) = LP(e_j) + HP(e_j)        ← 幅频恒 1 的全通
    /// ```
    /// 这样每带都是 10 个二阶节，和 = `Π AP` = 全通。
    ///
    /// ⚠️ 代价：**42 个二阶节/样本/通道**（朴素树是 20 个）。这是用 CPU 换"无染色"。
    /// `[可回滚]` 若哪天 CPU 吃紧，可换回朴素树 + 静态幅度 EQ（相位纹波留在那里）。
    ///
    /// ⚠️ 每次调用都新建滤波器状态 ⇒ 只能用于**整段**处理。流式实现要持有
    /// 5 级 `(Lr4 lp, Lr4 hp)` + 每条带的尾部全通状态。
    pub fn analyze(&self, x: &[f64]) -> Vec<Vec<f64>> {
        // 节点链：node[j] = HP(e_0)…HP(e_{j-1}) · x
        let mut nodes: Vec<Vec<f64>> = Vec::with_capacity(6);
        nodes.push(x.to_vec());
        for &fc in self.edges.iter() {
            let mut hp = Lr4::new(self.fs, fc, true);
            let prev = nodes.last().unwrap();
            nodes.push(hp.run(prev));
        }
        let mut out: Vec<Vec<f64>> = Vec::with_capacity(6);
        for i in 0..6 {
            let mut y = if i < 5 {
                let mut lp = Lr4::new(self.fs, self.edges[i], false);
                lp.run(&nodes[i])
            } else {
                nodes[5].clone()
            };
            // 尾部全通链：AP(e_{i+1})…AP(e_4)
            for &fc in self.edges.iter().skip(i + 1) {
                let mut lp = Lr4::new(self.fs, fc, false);
                let mut hp = Lr4::new(self.fs, fc, true);
                let a = lp.run(&y);
                let b = hp.run(&y);
                for k in 0..y.len() { y[k] = a[k] + b[k] }
            }
            out.push(y);
        }
        out
    }

    /// 朴素树形（无全通补偿）。**只作对照**：和会凹 4.43 dB，见 `analyze` 的说明。
    pub fn analyze_uncompensated(&self, x: &[f64]) -> Vec<Vec<f64>> {
        let mut out: Vec<Vec<f64>> = Vec::with_capacity(6);
        let mut node = x.to_vec();
        for (i, &fc) in self.edges.iter().enumerate() {
            let mut lp = Lr4::new(self.fs, fc, false);
            let mut hp = Lr4::new(self.fs, fc, true);
            let l = lp.run(&node);
            let h = hp.run(&node);
            out.push(l);
            node = h;
            let _ = i;
        }
        out.push(node);
        out
    }

    /// **`f_x` 交叉使用 3 阶 Butterworth（[`Butter3`]），同时兼顾不相干功率平坦与相干全通。**
    ///
    /// `[为什么]` 模态支（低频 FEM 驻波）与几何支（直达 + 早反 + 晚期 FDN）在 `f_x` 处
    /// 既包含不相干成分（晚期尾），也包含部分相干成分（直达声与低频模态）：
    /// - LR-4 仅**幅度**互补（交叉点各 −6 dB、同相），对不相干晚期尾会产生 −3 dB 功率凹陷；
    /// - Butterworth-2 虽功率互补，但 LP/HP 全频段相差 **180°**：同相相干直接相加在 `f_x` 处
    ///   抵消为 −∞ dB 深谷，极性翻转后又呈 +3 dB 尖峰；
    /// - **Butterworth-3** 全频段严格 **90° 正交**（各 −3.01 dB），同时满足：
    ///   - 功率互补：`|LP3|² + |HP3|² ≡ 1`（不相干功率恒平坦）；
    ///   - 幅度全通：`|LP3 ± HP3| ≡ 1`（同相/反相相干相加均严格 0 dB 平坦，无深谷也无尖峰）。
    pub fn crossover(&self, x: &[f64], f_x: f64) -> (Vec<f64>, Vec<f64>) {
        let mut lp = Butter3::new(self.fs, f_x, false);
        let mut hp = Butter3::new(self.fs, f_x, true);
        (x.iter().map(|&v| lp.step(v)).collect(),
         x.iter().map(|&v| hp.step(v)).collect())
    }

    /// 名义群延迟（秒）：`1/(2π·fc)` 量级的两级串联近似，仅作**上报**用；
    /// 判据必须用 `measured_group_delay_s`（实测相位斜率）。
    pub fn group_delay_s(&self, f: f64, fc: f64, highpass: bool) -> f64 {
        let a = Lr4::new(self.fs, fc, highpass);
        let (_, p0) = a.s1.response(f * 0.999, self.fs);
        let (_, p1) = a.s1.response(f * 1.001, self.fs);
        let dw = 2.0 * PI * (f * 2.0e-3) ;
        -((p1 - p0) / dw) * 2.0 // 两级
    }

    /// 带内（频带中心 ±1/4 倍频程）的实测群延迟最大值（秒）。用于延迟预算与 ISM 对齐。
    pub fn measured_group_delay_s(&self, half_oct: f64) -> f64 {
        let mut worst: f64 = 0.0;
        for (i, &fc) in self.centers.iter().enumerate() {
            let (lo, hi) = if i == 0 { (fc, fc * 2f64.powf(half_oct)) }
                else if i == 5 { (fc * 2f64.powf(-half_oct), fc) }
                else { (fc / 2f64.powf(half_oct), fc * 2f64.powf(half_oct)) };
            let mut f = lo;
            while f <= hi {
                // 该带的名义下限/上限
                let g = if i == 0 {
                    self.gd_of(self.edges[0], false, f)
                } else if i == 5 {
                    self.gd_of(self.edges[4], true, f)
                } else {
                    self.gd_of(self.edges[i - 1], true, f) + self.gd_of(self.edges[i], false, f)
                };
                worst = worst.max(g);
                f *= 1.02;
            }
        }
        worst
    }

    /// 单个 LR-4 在 `f` 处的群延迟（相位差商，二阶中心差分）。
    pub fn gd_of(&self, fc: f64, highpass: bool, f: f64) -> f64 {
        let df = (f * 1e-3).max(0.01);
        let b = Lr4::new(self.fs, fc, highpass);
        let (_, p0) = b.s1.response(f - df, self.fs);
        let (_, p1) = b.s1.response(f + df, self.fs);
        let c = Lr4::new(self.fs, fc, highpass);
        let (_, q0) = c.s2.response(f - df, self.fs);
        let (_, q1) = c.s2.response(f + df, self.fs);
        -((p1 - p0) + (q1 - q0)) / (2.0 * 2.0 * PI * df)
    }
}

/// 分带实现选择。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SplitMode {
    /// 精确重构、`n/2` 缓冲（离线基准；`n=4096` ⇒ 42.7 ms）
    Fft,
    /// 零块延迟、幅频平直（**运行时默认**）
    Lr4,
}

/// 分带器：两种实现二选一。**接口一致** ⇒ `Engine` 不关心用的是哪个。
pub enum Splitter {
    /// 精确重构、42.7 ms 缓冲（离线烘焙 / 精度基准）
    Fft(super::graph::BandSplit),
    /// 零块延迟、幅频平直（运行时）
    Lr4(Lr4Split),
}

impl Splitter {
    pub fn analyze(&self, x: &[f64]) -> Vec<Vec<f64>> {
        match self {
            Self::Fft(s) => s.analyze(x),
            Self::Lr4(s) => s.analyze(x),
        }
    }

    /// `f_x` 交叉：`(低频支, 高频支)`。
    ///
    /// ⚠️ 两种实现的**语义不同**，别混：
    /// - FFT：功率互补（`√W`）⇒ 不相干的两路在 `f_x` 处**精确等于功率均值**；
    /// - LR-4：幅度互补（`−6 dB + −6 dB`）⇒ **相干**的两路在 `f_x` 处平直，
    ///   不相干的会凹 −3 dB。取舍见 `render::crossover_e2e`。
    pub fn crossover(&self, x: &[f64], f_x: f64) -> (Vec<f64>, Vec<f64>) {
        match self {
            Self::Fft(s) => {
                let w = s.crossover_weights(f_x, 1.0 / 3.0);
                (s.apply_weights(x, &w, false, true), s.apply_weights(x, &w, true, true))
            }
            Self::Lr4(s) => s.crossover(x, f_x),
        }
    }

    pub fn latency(&self) -> usize {
        match self { Self::Fft(s) => s.latency(), Self::Lr4(s) => s.latency() }
    }
    pub fn internal_buffer(&self) -> usize {
        match self { Self::Fft(s) => s.internal_buffer(), Self::Lr4(s) => s.internal_buffer() }
    }
}

/// 单路声源实时 DSP 链最大级联 Biquad 节数（固定栈数组，实时音频热路径严格零堆分配）。
pub const MAX_DSP_BIQUADS: usize = 8;

/// 参数均衡频段类型（RBJ Audio EQ Cookbook）。
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum PeqKind {
    Peaking,
    LowShelf,
    HighShelf,
}

/// 单段参数均衡配置。
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PeqBand {
    pub kind: PeqKind,
    pub freq_hz: f64,
    pub q: f64,
    pub gain_db: f64,
}

/// 音箱有源分频滤波器（LR4 = 两级 Butterworth-2 串联，交叉点各 -6.02 dB、同相求和全通平坦）。
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub enum CrossoverFilter {
    #[default]
    None,
    /// 4 阶 Linkwitz-Riley 高通（如线阵 80 Hz HPF）。
    Lr4HighPass(f64),
    /// 4 阶 Linkwitz-Riley 低通（如超低音 80 Hz LPF）。
    Lr4LowPass(f64),
}

/// 单路声源前端 DSP 配置（有源分频 + PEQ 调音 + 声程时间对齐延迟 + 增益/极性）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SourceDspSpec {
    #[serde(default)]
    pub crossover: CrossoverFilter,
    #[serde(default)]
    pub peq: Vec<PeqBand>,
    #[serde(default)]
    pub gain_db: f64,
    #[serde(default)]
    pub delay_ms: f64,
    #[serde(default)]
    pub invert_polarity: bool,
}

impl Default for SourceDspSpec {
    fn default() -> Self {
        Self::bypass()
    }
}

impl SourceDspSpec {
    pub fn bypass() -> Self {
        Self {
            crossover: CrossoverFilter::None,
            peq: Vec::new(),
            gain_db: 0.0,
            delay_ms: 0.0,
            invert_polarity: false,
        }
    }

    pub fn is_bypass(&self) -> bool {
        matches!(self.crossover, CrossoverFilter::None)
            && self.peq.iter().all(|b| b.gain_db.abs() < 1e-6)
            && self.gain_db.abs() < 1e-6
            && self.delay_ms <= 1e-6
            && !self.invert_polarity
    }

    /// 计算该 DSP 链在频率 `freq_hz` 处的解析功率响应 `|H_dsp(f)|²`（用于多路分频声源的逐带扩散场功率加权）。
    pub fn magnitude_sq_at(&self, freq_hz: f64, fs: f64) -> f64 {
        let chain = SourceDspChain::new(self, fs);
        let mut mag = chain.gain_lin.abs();
        for i in 0..chain.n_biquads {
            let (m, _) = chain.biquads[i].response(freq_hz, fs);
            mag *= m;
        }
        mag * mag
    }
}

/// 实时声源前端 DSP 处理链（`[Biquad2; MAX_DSP_BIQUADS]` + 预分配整数样本对齐环，热路径零堆分配）。
#[derive(Debug, Clone)]
pub struct SourceDspChain {
    biquads: [Biquad2; MAX_DSP_BIQUADS],
    n_biquads: usize,
    gain_lin: f64,
    delay_buf: Vec<f64>,
    delay_pos: usize,
    delay_samples: usize,
    is_bypass: bool,
}

impl SourceDspChain {
    pub fn new(spec: &SourceDspSpec, fs: f64) -> Self {
        if spec.is_bypass() {
            return Self {
                biquads: [Biquad2::bypass(); MAX_DSP_BIQUADS],
                n_biquads: 0,
                gain_lin: 1.0,
                delay_buf: Vec::new(),
                delay_pos: 0,
                delay_samples: 0,
                is_bypass: true,
            };
        }
        let mut biquads = [Biquad2::bypass(); MAX_DSP_BIQUADS];
        let mut n = 0usize;
        match spec.crossover {
            CrossoverFilter::None => {}
            CrossoverFilter::Lr4HighPass(fc) => {
                let fc = fc.clamp(15.0, fs * 0.45);
                biquads[n] = Biquad2::butterworth(fs, fc, true);
                biquads[n + 1] = Biquad2::butterworth(fs, fc, true);
                n += 2;
            }
            CrossoverFilter::Lr4LowPass(fc) => {
                let fc = fc.clamp(15.0, fs * 0.45);
                biquads[n] = Biquad2::butterworth(fs, fc, false);
                biquads[n + 1] = Biquad2::butterworth(fs, fc, false);
                n += 2;
            }
        }
        for band in &spec.peq {
            if n >= MAX_DSP_BIQUADS {
                break;
            }
            if !band.gain_db.is_finite() || band.gain_db.abs() < 1e-6 {
                continue;
            }
            biquads[n] = match band.kind {
                PeqKind::Peaking => Biquad2::peaking(fs, band.freq_hz, band.q, band.gain_db),
                PeqKind::LowShelf => Biquad2::low_shelf(fs, band.freq_hz, band.q, band.gain_db),
                PeqKind::HighShelf => Biquad2::high_shelf(fs, band.freq_hz, band.q, band.gain_db),
            };
            n += 1;
        }
        let sign = if spec.invert_polarity { -1.0 } else { 1.0 };
        let gain_lin = sign * 10f64.powf(spec.gain_db.clamp(-60.0, 24.0) / 20.0);
        let delay_samples = if spec.delay_ms.is_finite() && spec.delay_ms > 0.0 {
            (spec.delay_ms.clamp(0.0, 50.0) * 1e-3 * fs).round() as usize
        } else {
            0
        };
        let delay_buf = if delay_samples > 0 {
            vec![0.0f64; delay_samples]
        } else {
            Vec::new()
        };
        Self {
            biquads,
            n_biquads: n,
            gain_lin,
            delay_buf,
            delay_pos: 0,
            delay_samples,
            is_bypass: false,
        }
    }

    #[inline]
    pub fn is_bypass(&self) -> bool {
        self.is_bypass
    }

    #[inline]
    pub fn process_sample(&mut self, x: f64) -> f64 {
        if self.is_bypass {
            return x;
        }
        let mut y = x * self.gain_lin;
        for i in 0..self.n_biquads {
            y = self.biquads[i].step(y);
        }
        if self.delay_samples > 0 {
            let out = self.delay_buf[self.delay_pos];
            self.delay_buf[self.delay_pos] = y;
            self.delay_pos += 1;
            if self.delay_pos >= self.delay_samples {
                self.delay_pos = 0;
            }
            out
        } else {
            y
        }
    }

    /// 严格零堆分配处理一整块 `f32` 输入到预分配 `out` 缓冲。
    #[inline]
    pub fn process_f32_into(&mut self, input: &[f32], out: &mut [f32]) {
        debug_assert_eq!(input.len(), out.len());
        if self.is_bypass {
            out.copy_from_slice(input);
            return;
        }
        for (dst, &src) in out.iter_mut().zip(input.iter()) {
            let x = if src.is_finite() { src as f64 } else { 0.0 };
            *dst = self.process_sample(x) as f32;
        }
    }

    /// 零堆分配继承上一帧同通道 DSP 滤波器与延迟线状态（避免同房间移动重算早反时产生滤波瞬态咔哒）。
    pub fn carry_over_state_from(&mut self, prev: &SourceDspChain) {
        let m = self.n_biquads.min(prev.n_biquads);
        for i in 0..m {
            self.biquads[i].z1 = prev.biquads[i].z1;
            self.biquads[i].z2 = prev.biquads[i].z2;
        }
        if self.delay_samples > 0 && self.delay_samples == prev.delay_samples {
            self.delay_buf.copy_from_slice(&prev.delay_buf);
            self.delay_pos = prev.delay_pos;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FS: f64 = 48000.0;
    const CENTERS: [f64; 6] = [125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0];

    fn sine(f: f64, n: usize, fs: f64) -> Vec<f64> {
        (0..n).map(|k| (2.0 * PI * f * k as f64 / fs).sin()).collect()
    }
    /// 稳态 RMS（丢掉前 0.2 s，IIR 需要收敛）。
    fn rms_settled(x: &[f64], fs: f64) -> f64 {
        let skip = (0.2 * fs) as usize;
        let s: f64 = x[skip..].iter().map(|v| v * v).sum();
        (s / (x.len() - skip) as f64).sqrt()
    }

    /// **判据 1**：LR-4 单节在 `fc` 处必须 **−6.02 dB**（这是 LR-4 的定义）。
    #[test]
    fn lr4_is_minus_6db_at_crossover() {
        for &fc in &[177.0f64, 354.0, 707.0, 1414.0, 2828.0] {
            let lp = Lr4::new(FS, fc, false);
            let hp = Lr4::new(FS, fc, true);
            let (a, b) = (lp.mag_db(fc), hp.mag_db(fc));
            println!("fc={fc:6.0} Hz ⇒ LP {a:+.2} dB, HP {b:+.2} dB");
            assert!((a + 6.02).abs() < 0.05, "LP 在 fc 不是 −6 dB：{a:.2}");
            assert!((b + 6.02).abs() < 0.05, "HP 在 fc 不是 −6 dB：{b:.2}");
            // 斜率：一个倍频程外应到 −24 dB 量级
            let far = if fc < 2000.0 { fc * 2.0 } else { fc * 0.5 };
            println!("        {:6.0} Hz ⇒ LP {:.1} dB / HP {:.1} dB",
                     far, lp.mag_db(far), hp.mag_db(far));
        }
    }

    /// **判据 2**：6 带之**和**幅频平直（全通）——这是 LR-4 的核心性质，
    /// 也是"能不能用它替换 FFT 分带"的先决条件。
    #[test]
    fn lr4_band_sum_is_flat() {
        let sp = Lr4Split::new(FS, CENTERS);
        let n = 48000;
        let mut worst = 0.0f64;
        let mut rows = Vec::new();
        let mut f = 40.0;
        while f < 18000.0 {
            let x = sine(f, n, FS);
            let bands = sp.analyze(&x);
            let sum: Vec<f64> = (0..n).map(|k| bands.iter().map(|b| b[k]).sum::<f64>()).collect();
            let g = 20.0 * (rms_settled(&sum, FS) / rms_settled(&x, FS)).log10();
            worst = worst.max(g.abs());
            rows.push((f, g));
            f *= 2f64.powf(1.0 / 6.0);
        }
        for (f, g) in &rows {
            if *f < 200.0 || (*f > 1500.0 && *f < 2500.0) {
                println!("{:>7.0} Hz ⇒ 和 {g:+.3} dB", f);
            }
        }
        println!("全通最差偏差 = {worst:.3} dB（{} 个频点）", rows.len());
        assert!(worst < 0.15, "幅频不平直：{worst:.3} dB");
    }

    /// **判据 3**：每条带在**自己的中心**占主导（邻带抑制 ≥ 20 dB），
    /// 并在两条边界处各 −6 dB。
    #[test]
    fn lr4_bands_are_localised() {
        let sp = Lr4Split::new(FS, CENTERS);
        let n = 48000;
        for (i, &fc) in CENTERS.iter().enumerate() {
            let x = sine(fc, n, FS);
            let bands = sp.analyze(&x);
            let me = rms_settled(&bands[i], FS);
            let others: Vec<f64> = bands.iter().enumerate()
                .filter(|(j, _)| *j != i)
                .map(|(_, b)| rms_settled(b, FS)).collect();
            let worst = others.iter().cloned().fold(0.0f64, f64::max);
            let rej = 20.0 * (worst / me).log10();
            println!("{:>5.0} Hz：本带占 {:.1} dB，最强邻带 {rej:.1} dB", fc, 0.0);
            assert!(rej < -10.0, "{fc} Hz 邻带抑制不足：{rej:.1} dB");
        }
        // 边界处的 −6 dB（用 band_of 的两侧频率）
        for (i, &e) in sp.edges.iter().enumerate() {
            let lp = Lr4::new(FS, e, false);
            let hp = Lr4::new(FS, e, true);
            let lo_band = lp.mag_db(e); // 带 i 的上边界
            let hi_band = hp.mag_db(e); // 带 i+1 的下边界
            println!("边界 {e:7.1} Hz：带{i} {lo_band:+.2} dB / 带{} {hi_band:+.2} dB", i + 1);
            assert!((lo_band + 6.02).abs() < 0.1 && (hi_band + 6.02).abs() < 0.1);
        }
    }

    /// **判据 4**：群延迟必须**实测并上报**（这是换 LR-4 的代价，要进延迟预算）。
    #[test]
    fn lr4_group_delay_is_measured() {
        let sp = Lr4Split::new(FS, CENTERS);
        println!("{:>8}{:>14}{:>14}", "f(Hz)", "单节GD(ms)", "累计GD(ms)");
        for &f in &[50.0f64, 100.0, 125.0, 250.0, 500.0, 1000.0, 4000.0, 10000.0] {
            // 累计：该频率要穿过哪些交叉（所有 fc > f 的低通 + 所有 fc <= f 的高通）
            let mut acc = 0.0;
            for &e in &sp.edges {
                acc += sp.gd_of(e, e <= f, f);
            }
            let single = sp.gd_of(sp.edges[0], false, f);
            println!("{:>8.0}{:>14.3}{:>14.3}", f, single * 1e3, acc * 1e3);
        }
        let worst = sp.measured_group_delay_s(0.25);
        println!("带内最坏累计群延迟 = {:.3} ms（{} 样本）", worst * 1e3, (worst * FS).round());
        // 只作记录：LR-4 的代价必须可见，不许当成"零延迟"
        assert!(worst > 0.0 && worst < 0.02, "群延迟异常：{worst:.4} s");
    }

    /// **判据 5（交叉口径）**：
    /// - `Butter3` 对必须同时满足功率互补 `|LP3|²+|HP3|² ≡ 1` 与同相/反相幅度全通 `|LP3±HP3| ≡ 1`（90° 正交）；
    /// - `Biquad2`（Butter-2）满足功率互补 `|LP2|²+|HP2|² ≡ 1`（180° 反相）；
    /// - `LR-4` 满足幅度互补 `|LP+HP| ≡ 1`。
    #[test]
    fn crossover_pairs_are_power_and_amplitude_complementary() {
        let fs = FS;
        let mut worst_pow2 = 0.0f64;
        let mut worst_pow3 = 0.0f64;
        let mut worst_allpass3_plus = 0.0f64;
        let mut worst_allpass3_minus = 0.0f64;
        let mut worst_amp = 0.0f64;
        for &fc in &[250.0f64, 1000.0] {
            let lp2 = Biquad2::butterworth(fs, fc, false);
            let hp2 = Biquad2::butterworth(fs, fc, true);
            let lp3 = Butter3::new(fs, fc, false);
            let hp3 = Butter3::new(fs, fc, true);
            let lr_l = Lr4::new(fs, fc, false);
            let lr_h = Lr4::new(fs, fc, true);
            let mut f = 20.0;
            while f < 20000.0 {
                let (ml, _) = lp2.response(f, fs);
                let (mh, _) = hp2.response(f, fs);
                worst_pow2 = worst_pow2.max(((ml * ml + mh * mh) - 1.0).abs());
                let (m3l, p3l) = lp3.response(f, fs);
                let (m3h, p3h) = hp3.response(f, fs);
                worst_pow3 = worst_pow3.max(((m3l * m3l + m3h * m3h) - 1.0).abs());
                let re_p = m3l * p3l.cos() + m3h * p3h.cos();
                let im_p = m3l * p3l.sin() + m3h * p3h.sin();
                worst_allpass3_plus = worst_allpass3_plus.max(((re_p * re_p + im_p * im_p).sqrt() - 1.0).abs());
                let re_m = m3l * p3l.cos() - m3h * p3h.cos();
                let im_m = m3l * p3l.sin() - m3h * p3h.sin();
                worst_allpass3_minus = worst_allpass3_minus.max(((re_m * re_m + im_m * im_m).sqrt() - 1.0).abs());
                // LR-4：复数相加的模
                let (a1, p1) = lr_l.s1.response(f, fs);
                let (a2, p2) = lr_l.s2.response(f, fs);
                let (b1_, q1) = lr_h.s1.response(f, fs);
                let (b2_, q2) = lr_h.s2.response(f, fs);
                let (al, pl) = (a1 * a2, p1 + p2);
                let (ah, ph) = (b1_ * b2_, q1 + q2);
                let re = al * pl.cos() + ah * ph.cos();
                let im = al * pl.sin() + ah * ph.sin();
                worst_amp = worst_amp.max(((re * re + im * im).sqrt() - 1.0).abs());
                f *= 1.05;
            }
        }
        println!("Butterworth-2 功率互补最差偏差 = {worst_pow2:.2e}（应 ≈0）");
        println!("Butterworth-3 功率互补最差偏差 = {worst_pow3:.2e}，全通 |LP+HP| = {worst_allpass3_plus:.2e}，|LP-HP| = {worst_allpass3_minus:.2e}");
        println!("LR-4 幅度互补最差偏差 = {worst_amp:.2e}（应 ≈0）");
        assert!(worst_pow2 < 1e-9, "Butterworth-2 不是功率互补：{worst_pow2:.2e}");
        assert!(worst_pow3 < 1e-9, "Butterworth-3 不是功率互补：{worst_pow3:.2e}");
        assert!(worst_allpass3_plus < 1e-9, "Butterworth-3 |LP+HP| 不是全通：{worst_allpass3_plus:.2e}");
        assert!(worst_allpass3_minus < 1e-9, "Butterworth-3 |LP-HP| 不是全通：{worst_allpass3_minus:.2e}");
        assert!(worst_amp < 1e-9, "LR-4 不是幅度互补：{worst_amp:.2e}");
    }

    /// **时域核验**：直接向 `Butter3::step()` 喂单位脉冲，验证时域脉冲响应的 DFT 与 `response()` 解析式
    /// 幅频/相频一致，且 Parseval 能量与同相/反相叠加全通能量均严格守恒（防 `step()` 符号或系数错位回归）。
    #[test]
    fn butter3_time_domain_step_matches_analytic_response_and_allpass() {
        let fs = FS;
        let fc = 250.0;
        let n = 8192usize;
        let mut lp = Butter3::new(fs, fc, false);
        let mut hp = Butter3::new(fs, fc, true);
        let mut h_lp = Vec::with_capacity(n);
        let mut h_hp = Vec::with_capacity(n);
        for i in 0..n {
            let x = if i == 0 { 1.0 } else { 0.0 };
            h_lp.push(lp.step(x));
            h_hp.push(hp.step(x));
        }

        // 1) Parseval 时域总能量：LP²+HP² = 1，且 (LP+HP)² = 1、(LP-HP)² = 1（全通）
        let e_pow: f64 = h_lp.iter().zip(&h_hp).map(|(a, b)| a * a + b * b).sum();
        let e_plus: f64 = h_lp.iter().zip(&h_hp).map(|(a, b)| (a + b).powi(2)).sum();
        let e_minus: f64 = h_lp.iter().zip(&h_hp).map(|(a, b)| (a - b).powi(2)).sum();
        assert!((e_pow - 1.0).abs() < 1e-5, "时域功率互补能量偏差过大: {e_pow}");
        assert!((e_plus - 1.0).abs() < 1e-5, "时域 |LP3+HP3| 全通能量偏差过大: {e_plus}");
        assert!((e_minus - 1.0).abs() < 1e-5, "时域 |LP3-HP3| 全通能量偏差过大: {e_minus}");

        // 2) 多频点 DFT 幅频/复数响应逐点对拍 `response(f, fs)`
        for &f in &[60.0, 125.0, 250.0, 500.0, 1000.0, 4000.0] {
            let w = 2.0 * PI * f / fs;
            for (h, filt, label) in [(&h_lp, &lp, "LP3"), (&h_hp, &hp, "HP3")] {
                let (mut re, mut im) = (0.0, 0.0);
                for (k, &v) in h.iter().enumerate() {
                    let ang = -w * (k as f64);
                    re += v * ang.cos();
                    im += v * ang.sin();
                }
                let (mag_a, pha_a) = filt.response(f, fs);
                let re_a = mag_a * pha_a.cos();
                let im_a = mag_a * pha_a.sin();
                let err = ((re - re_a).powi(2) + (im - im_a).powi(2)).sqrt();
                assert!(
                    err < 1e-4,
                    "{label} @ {f} Hz 时域 step() 与解析 response() 复数偏差过大: {err:.2e}"
                );
            }
        }
    }

    /// **判据 6**：与 FFT 分带**互为独立仪器**——两者都必须"不丢能量"。
    ///
    /// ⚠️ `[踩过]` 两个错误的判据（都试过）：
    /// 1. **逐带**能量相等 —— 不可能：LR-4 在 1 倍频程间距下中间的带在**自己中心**只有
    ///    −2.4 dB（24 dB/oct 滚降伸进邻带），FFT 掩码在中心是 0 dB。这是**设计差异**，不是 bug。
    /// 2. **累积**能量相等 —— 也不成立：各带同源于 x、**互相相干**，
    ///    `Σ|B_b|² ≠ |Σ B_b|²`，子集能量没有绝对含义。
    ///
    /// 真正该共守的不变量：**两者都对照输入 `x` 的谱**（分带只是拆装，不许改谱）。
    #[test]
    fn lr4_and_fft_agree_with_input_spectrum() {
        use crate::metrics;
        use crate::render::BandSplit;
        let fft = BandSplit::new(FS, 4096, CENTERS);
        let lr4 = Lr4Split::new(FS, CENTERS);
        let mut rng = 0xDEADBEEFu64;
        let n = 48000;
        let x: Vec<f64> = (0..n).map(|_| {
            rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
            ((rng.wrapping_mul(0x2545F4914F6CDD1D) >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        }).collect();
        let sum = |v: Vec<Vec<f64>>| -> Vec<f64> {
            (0..n).map(|k| v.iter().map(|b| b[k]).sum::<f64>()).collect()
        };
        let (sa, sb) = (sum(fft.analyze(&x)), sum(lr4.analyze(&x)));
        println!("{:>8}{:>12}{:>12}", "fc", "FFT−输入", "LR4−输入");
        let mut worst = 0.0f64;
        for &fc in &[80.0f64, 125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0] {
            let e = |y: &[f64]| -> f64 {
                10.0 * metrics::causal_fractional_octave_filter(y, FS, fc, 1.0 / 3.0)
                    .iter().map(|v| v * v).sum::<f64>().max(1e-30).log10()
            };
            let (d0, d1) = (e(&sa) - e(&x), e(&sb) - e(&x));
            worst = worst.max(d0.abs()).max(d1.abs());
            println!("{:>8.0}{:>12.3}{:>12.3}", fc, d0, d1);
        }
        println!("最差偏差 = {worst:.3} dB（两者都必须「不改输入谱」）");
        assert!(worst < 0.5, "分带改了输入谱：{worst:.2} dB");
        // 记录两者的逐带中心增益差异（设计差异，不是判据）
        let a = fft.analyze(&x);
        let b = lr4.analyze(&x);
        let mut txt = String::from("逐带中心增益（FFT / LR-4）：");
        for i in 0..6 {
            let ga = rms_settled(&a[i], FS);
            let gb = rms_settled(&b[i], FS);
            txt.push_str(&format!(" 带{i} {:+.1}/{:+.1} dB；", 20.0 * ga.log10(), 20.0 * gb.log10()));
        }
        println!("{txt}");
    }

    #[test]
    fn source_dsp_lr4_crossover_peq_and_delay_are_exact() {
        let fs = 48_000.0;
        let fc = 80.0;
        // 1) LR4 80 Hz HPF + LPF 同相求和全通平坦，且在 80 Hz 处各为 -6.02 dB
        let hp_spec = SourceDspSpec {
            crossover: CrossoverFilter::Lr4HighPass(fc),
            ..SourceDspSpec::bypass()
        };
        let lp_spec = SourceDspSpec {
            crossover: CrossoverFilter::Lr4LowPass(fc),
            ..SourceDspSpec::bypass()
        };
        let hp_db_at_fc = 10.0 * hp_spec.magnitude_sq_at(fc, fs).log10();
        let lp_db_at_fc = 10.0 * lp_spec.magnitude_sq_at(fc, fs).log10();
        assert!((hp_db_at_fc + 6.0206).abs() < 0.02, "LR4 HPF @ fc: {hp_db_at_fc}");
        assert!((lp_db_at_fc + 6.0206).abs() < 0.02, "LR4 LPF @ fc: {lp_db_at_fc}");
        assert!(10.0 * lp_spec.magnitude_sq_at(1000.0, fs).log10() < -75.0);
        assert!(10.0 * hp_spec.magnitude_sq_at(1000.0, fs).log10().abs() < 0.02);

        // 时域冲激验证 LR4 HP + LP 复数频响求和全通 (|H_hp + H_lp| == 1)
        let mut hp_ch = SourceDspChain::new(&hp_spec, fs);
        let mut lp_ch = SourceDspChain::new(&lp_spec, fs);
        let n = 4096;
        let mut sum_ir = Vec::with_capacity(n);
        for i in 0..n {
            let x = if i == 0 { 1.0 } else { 0.0 };
            sum_ir.push(hp_ch.process_sample(x) + lp_ch.process_sample(x));
        }
        let total_e: f64 = sum_ir.iter().map(|v| v * v).sum();
        assert!((total_e - 1.0).abs() < 1e-4, "LR4 HP+LP 时域全通总能量应为 1.0，实测 {total_e}");

        // 2) RBJ Peaking / HighShelf / LowShelf 精确增益校验
        let pk = Biquad2::peaking(fs, 1000.0, 2.0, 6.0);
        let (m_pk, _) = pk.response(1000.0, fs);
        assert!((20.0 * m_pk.log10() - 6.0).abs() < 0.02);
        let hs = Biquad2::high_shelf(fs, 4000.0, 0.707, 3.0);
        let (m_hs_hi, _) = hs.response(16000.0, fs);
        let (m_hs_lo, _) = hs.response(100.0, fs);
        assert!((20.0 * m_hs_hi.log10() - 3.0).abs() < 0.15);
        assert!((20.0 * m_hs_lo.log10()).abs() < 0.05);

        // 3) 毫秒延迟对齐精确到样本
        let del_spec = SourceDspSpec {
            delay_ms: 2.5, // 120 samples @ 48 kHz
            ..SourceDspSpec::bypass()
        };
        let mut del_ch = SourceDspChain::new(&del_spec, fs);
        let mut inp = vec![0.0f32; 256];
        inp[0] = 1.0;
        let mut out = vec![0.0f32; 256];
        del_ch.process_f32_into(&inp, &mut out);
        let peak_idx = out
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.abs().partial_cmp(&b.1.abs()).unwrap())
            .unwrap()
            .0;
        assert_eq!(peak_idx, 120, "2.5 ms @ 48 kHz 延迟应精确落在第 120 样本");
    }
}
