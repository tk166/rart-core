//! MoD-ART 模态分解：从反射核 `A` 求极点与特征向量。
//!
//! # 数学（PLAN05 §2.4）
//!
//! TD-ART 是 LTI 系统：`E(z) = C(z)[I − A·T_a(z)]⁻¹B(z) + D(z)`。
//! 对状态转移矩阵求特征分解，只需保留少数主导极点即可表达晚期混响：
//!
//! ```text
//! E(z) = Σ_m R_m / (1 − λ_m·z⁻¹)
//! T60(λ_m) = (−6·ln10) / (f_e·ln|λ_m|)
//! ```
//!
//! # 需要**左右两套**特征向量（这是最容易漏的一条）
//!
//! `[实测]` raves 的 `decomposition.py:314,359`：
//! ```python
//! right_vals, right_vecs = eigs(ssm,    k=k, sigma=1.)   # 右
//! left_vals,  left_vecs  = eigs(ssm.T,  k=k, sigma=1.)   # 左（转置）
//! ```
//! MoD-ART 的残差需要 `w_m`（左）与 `v_m`（右）**成对**使用，
//! 只有一侧无法算残差。⇒ [`PoleSolver`] 必须返回成对结果。
//!
//! # 与 RAC 的对应
//!
//! | 本模块 | RAC (`RACInitMoDART`) | raves |
//! |---|---|---|
//! | `Mode::left` | `leftEigenvectors` | `W_hat`（注入端）|
//! | `Mode::right` | `rightEigenvectors` | `V_hat`（检测端）|
//! | `Mode::t60` | `t60s` | `eig_to_T60(λ)` |
//! | `Mode::band` | `frequencyIndexing` | `band_idx`（**1 起**）|
//!
//! ⚠️ raves 对 `V_hat` 额外做了三件事（`compute_MoDART.py:288-296`）：
//! ① `V_hat = kernel @ V`（检测端要先应用散射）② `÷ path_etendues`（功率→辐射度）
//! ③ `× 4π`（把「和为 1」的探测器换成「和为 4π」的立体角）。
//! 少任何一步，RAC 拿到的都是**量纲不对**的残差。

#[cfg(feature = "native-solvers")]
pub mod arpack;
#[cfg(feature = "native-solvers")]
pub mod dense;
#[cfg(feature = "native-solvers")]
pub mod poles;
pub mod complex_poles;
#[cfg(feature = "native-solvers")]
pub mod eigenvector;
pub mod residue;
#[cfg(feature = "native-solvers")]
pub mod sparselu;
pub mod edc;
pub mod estimator;
pub mod ssm;

use crate::Result;

/// 模态分解的结果，与 `crate::bundle::Poles` 一一对应。
pub type ModeSet = crate::bundle::Poles;

/// 极点搜索策略。
pub trait PoleSolver {
    /// 求 `ssm` 的主导极点，`k` 是期望的模态数。
    ///
    /// **必须同时返回左、右特征向量**（见模块文档）。
    fn solve(&self, ssm: &crate::bundle::Csr, k: usize, sigma: f64) -> Result<PoleSet>;
}

#[derive(Debug, Clone, Default)]
pub struct PoleSet {
    /// `(λ, v)`，按 `|λ|` 降序（= T60 降序）
    pub right: Vec<(num_complex::Complex64, Vec<num_complex::Complex64>)>,
    /// `(λ, w)`，顺序与 `right` 一一对应
    pub left: Vec<(num_complex::Complex64, Vec<num_complex::Complex64>)>,
}

impl PoleSet {
    /// 极点的 T60（秒）。
    ///
    /// ```text
    /// T60 = (−6·ln10) / (f_e · ln|λ|)
    /// ```
    /// `f_e` 是**能量采样率**（raves 默认 5000 Hz，`echogram_sample_rate`），
    /// **不是**音频采样率。
    pub fn t60(&self, i: usize, energy_fs: f64) -> f64 {
        let lambda = self.right[i].0;
        let mag = lambda.norm();
        if mag <= 0.0 || mag >= 1.0 { f64::INFINITY }
        else { -6.0 * 10f64.ln() / (energy_fs * mag.ln()) }
    }
}

/// 极点的实部与虚部。用独立类型避免为 `Complex64` 引入外部依赖到 `sabundle`。
pub mod num_complex {
    /// 最小复数实现（与 `num_complex::Complex64` 布局兼容）。
    #[derive(Debug, Clone, Copy, PartialEq, Default)]
    pub struct Complex64 { pub re: f64, pub im: f64 }

    impl Complex64 {
        pub fn new(re: f64, im: f64) -> Self { Self { re, im } }
        pub fn norm(self) -> f64 { (self.re * self.re + self.im * self.im).sqrt() }
    }

    impl std::ops::Add for Complex64 {
        type Output = Self;
        fn add(self, o: Self) -> Self { Self::new(self.re + o.re, self.im + o.im) }
    }
    impl std::ops::Mul for Complex64 {
        type Output = Self;
        fn mul(self, o: Self) -> Self {
            Self::new(self.re * o.re - self.im * o.im, self.re * o.im + self.im * o.re)
        }
    }
    impl std::ops::Sub for Complex64 {
        type Output = Self;
        fn sub(self, o: Self) -> Self { Self::new(self.re - o.re, self.im - o.im) }
    }
    impl std::ops::Mul<f64> for Complex64 {
        type Output = Self;
        fn mul(self, s: f64) -> Self { Self::new(self.re * s, self.im * s) }
    }
    impl std::ops::AddAssign for Complex64 {
        fn add_assign(&mut self, o: Self) { self.re += o.re; self.im += o.im }
    }
}

/// `λ → T60`（秒），与 raves 的 `eig_to_T60` 逐位一致。
///
/// `T60 = -6 / (log10|λ| · fs)`；`|λ| ≥ 1` ⇒ `inf`。
pub fn poles_t60(lambda_real: f64, energy_fs: f64) -> crate::Result<f64> {
    let a = lambda_real.abs();
    if a >= 1.0 {
        return Err(format!(
            "极点 λ={lambda_real} ≥ 1 ⇒ 能量不衰减（T60 = ∞）。\
             检查 ART 的吸声系数是否 > 0"
        ));
    }
    if a == 0.0 {
        return Ok(0.0);
    }
    Ok(-6.0 / (a.log10() * energy_fs))
}

/// 将一对右/左特征向量 `(v, w)` 按双正交标定 `wᵀ v = sample_rate` 归一化（支持实/复特征向量，`PLAN23_1 C-P0-6`）。
#[cfg(feature = "native-solvers")]
pub(crate) fn biorthogonal_scale(
    v: &mut [num_complex::Complex64],
    w: &mut [num_complex::Complex64],
    sample_rate: f64,
) {
    if !(sample_rate > 0.0) || !sample_rate.is_finite() {
        return;
    }
    // 非共轭双正交内积 wᵀv（因左特征向量满足 Aᵀw = λw）
    let mut dot = num_complex::Complex64::new(0.0, 0.0);
    for (a, b) in v.iter().zip(w.iter()) {
        dot = dot + (*a * *b);
    }
    let cal = dot * num_complex::Complex64::new(1.0 / sample_rate, 0.0);
    let mag = cal.norm();
    if mag <= 1e-30 {
        return;
    }
    if cal.im.abs() <= 1e-12 * cal.re.abs() {
        // 实数特征对：保持实部纯净，按 sign 拆到 v，sqrt(|cal|) 均分两侧
        let sr = cal.re.abs().sqrt();
        let sign = if cal.re < 0.0 { -1.0 } else { 1.0 };
        let inv_v = 1.0 / (sign * sr);
        let inv_w = 1.0 / sr;
        for x in v.iter_mut() {
            x.re *= inv_v;
            x.im *= inv_v;
        }
        for x in w.iter_mut() {
            x.re *= inv_w;
            x.im *= inv_w;
        }
    } else {
        // 复数特征对：取主平方根 s = √cal，两侧同除以 s 使 (w/s)ᵀ(v/s) = sample_rate
        let r = mag.sqrt();
        let half_ang = 0.5 * cal.im.atan2(cal.re);
        let s = num_complex::Complex64::new(r * half_ang.cos(), r * half_ang.sin());
        let denom = s.re * s.re + s.im * s.im;
        let inv_s = num_complex::Complex64::new(s.re / denom, -s.im / denom);
        for x in v.iter_mut() {
            *x = *x * inv_s;
        }
        for x in w.iter_mut() {
            *x = *x * inv_s;
        }
    }
}

#[cfg(feature = "native-solvers")]
impl PoleSet {
    /// 用反迭代精修全部特征向量，并按 `sample_rate` 重新执行 `wᵀv = sample_rate` 双正交标定（`PLAN23_1 C-P0-6`）。
    pub fn refine_eigenvectors_calibrated(
        &mut self,
        a: &crate::bundle::Csr,
        iterations: usize,
        sample_rate: f64,
    ) -> crate::Result<()> {
        for i in 0..self.right.len() {
            let lam = self.right[i].0;
            let v = eigenvector::inverse_iteration(a, lam, iterations, 0x5A17 + i as u64)?;
            self.right[i].1 = v;
        }
        // 左特征向量 = 对 Aᵀ 做反迭代
        let at = {
            let (m, n) = (a.rows, a.cols);
            let mut counts = vec![0u32; n];
            for &c in &a.indices { counts[c as usize] += 1 }
            let mut indptr = vec![0u32; n + 1];
            for k in 0..n { indptr[k + 1] = indptr[k] + counts[k] }
            let mut cursor: Vec<u32> = indptr[..n].to_vec();
            let mut indices = vec![0u32; a.nnz()];
            let mut data = vec![0.0f32; a.nnz()];
            for r in 0..m {
                for p in a.indptr[r] as usize..a.indptr[r + 1] as usize {
                    let c = a.indices[p] as usize;
                    let pos = cursor[c] as usize;
                    indices[pos] = r as u32;
                    data[pos] = a.data[p];
                    cursor[c] += 1;
                }
            }
            crate::bundle::Csr { rows: n, cols: m, indptr, indices, data }
        };
        for i in 0..self.left.len() {
            let lam = self.left[i].0;
            let w = eigenvector::inverse_iteration(&at, lam, iterations, 0xBEEF + i as u64)?;
            self.left[i].1 = w;
        }
        let n_pairs = self.right.len().min(self.left.len());
        for i in 0..n_pairs {
            biorthogonal_scale(&mut self.right[i].1, &mut self.left[i].1, sample_rate);
        }
        Ok(())
    }

    /// 用**反迭代**重新计算所有特征向量，并保持原有 `wᵀv` 标定尺度（若原无标定则按 1.0 双正交）。
    pub fn refine_eigenvectors(&mut self, a: &crate::bundle::Csr, iterations: usize) -> crate::Result<()> {
        let prev_scales: Vec<f64> = self.right.iter().zip(&self.left)
            .map(|((_, v), (_, w))| {
                let mut dot = num_complex::Complex64::new(0.0, 0.0);
                for (a, b) in v.iter().zip(w.iter()) { dot = dot + (*a * *b); }
                let m = dot.norm();
                if m > 1e-12 { m } else { 1.0 }
            })
            .collect();
        self.refine_eigenvectors_calibrated(a, iterations, 1.0)?;
        for (i, &target) in prev_scales.iter().enumerate() {
            if (target - 1.0).abs() > 1e-12 && i < self.right.len() && i < self.left.len() {
                biorthogonal_scale(&mut self.right[i].1, &mut self.left[i].1, target);
            }
        }
        Ok(())
    }
}
