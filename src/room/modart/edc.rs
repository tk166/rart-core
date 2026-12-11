//! 时域递推 → 能量衰减曲线（EDC）→ ISO 3382 的 T20 / T30。
//!
//! # 为什么需要这条路线（`EVAL03_SIMULATION01` §19.3 / §20）
//!
//! `T60` 的定义是**能量衰减的斜率**，不是「矩阵的最大特征值」。
//! 我们此前用 kernel 的 **Perron 根**（λ₁）报 T60：
//!
//! ```text
//! T60 = −6 / (log₁₀ λ₁ × 平均弹跳间隔)
//! ```
//!
//! λ₁ 是谱里的**极值**，对转移矩阵的稀疏结构极度敏感：
//! 采样不足时转移图近可约，谱里冒出「孤立慢模态」，λ₁ 只认它。
//! `[实测]` CR4 上加密采样后 2 kHz 从 2.68 s 掉到 2.09 s（= Eyring 2.093），
//! 而 500 Hz 在 1.2 点/m² 时反而从 2.068 跳回 2.338 —— **非单调**，正是极值统计量的特征。
//!
//! EDC 是**体统计量**：把全谱、全时段的能量加起来，孤立慢模态若只占 0.5% 能量，
//! 就只贡献 0.5% 权重动不了斜率；而它足以换掉 λ₁。
//! 而且 EDC 正是实测 T20/T30 的口径（Schroeder 反向积分），对拍时没有口径差。
//!
//! # 实现
//!
//! 不需要任何特征值：直接推进延迟线状态向量
//!
//! ```text
//! x_{t+1} = SSM · x_t                     每次 O(nnz)
//! E(t)    = Σ_i x_t[各线最后样本] · w_i     （w_i = 注入权重）
//! ```
//!
//! 累计能量做 Schroeder 反向积分得有 `EDC(t) = Σ_{τ≥t} E(τ)`，
//! 再在 −5…−35 dB（T30）或 −5…−25 dB（T20）窗口内做最小二乘直线拟合。

use crate::modart::ssm::StateSpace;

/// EDC 拟合结果。
#[derive(Debug, Clone, Default)]
pub struct EdcResult {
    /// 逐样本能量 `E(t)`（未做反向积分）
    pub energy: Vec<f64>,
    /// 拟合出的 T20（−5…−25 dB），秒；窗口内样本不足时为 `None`
    pub t20: Option<f64>,
    /// 拟合出的 T30（−5…−35 dB），秒
    pub t30: Option<f64>,
    /// T30 拟合的残差（dB 的 RMS），用来判「是不是单指数」
    pub t30_rms_db: f64,
    /// T30 实际用到的样本数
    pub t30_samples: usize,
}

/// 递推参数。
#[derive(Debug, Clone, Copy)]
pub struct Recursion {
    /// 采样率（Hz）。延迟线按这个率量化，所以它同时决定时间分辨率与 `Σm` 的规模。
    pub fs: f64,
    /// 递推多少个样本（`fs × 时长`）
    pub steps: usize,
    /// 能量低于峰值的这个比例就提前停止（默认 1e-7，-70 dB）
    pub floor: f64,
}

impl Default for Recursion {
    fn default() -> Self {
        Self { fs: 2000.0, steps: 8000, floor: 1e-7 }
    }
}

/// 在延迟线的**最后样本块**上做注入/检测（与 raves 的 `V`/`W` 切片同一位置）。
///
/// `weights_i` 一般是路径 etendue（能量按立体角加权），也可给等权。
fn last_sample_slice(ssm: &StateSpace) -> std::ops::Range<usize> {
    let n = ssm.delays.len();
    let m = ssm.size;
    (m - 2 * n)..(m - n)
}

/// 递推结果 + 一个**定量桥梁**统计量。
#[derive(Debug, Clone, Default)]
pub struct Decay {
    /// 逐样本检测能量 `E(t)`
    pub energy: Vec<f64>,
    /// **有效反射次数/秒**：能量加权后，每秒有多少能量穿过 kernel 块
    /// （即"每秒发生多少次真正的反射"）。用来与 `c/(4V/S)` 对照：
    /// 两者相等 ⇒ 吸声计账正确；远大于 ⇒ 能量在网络里多绕了圈（§20.3）。
    pub passes_per_s: f64,
}

/// 时域递推：返回逐样本能量 `E(t)`。
pub fn energy_decay(ssm: &StateSpace, weights: &[f64], rec: Recursion) -> Vec<f64> {
    energy_decay2(ssm, weights, rec).energy
}

/// 同 `energy_decay`，但同时统计「每秒穿过 kernel 块的次数」。
pub fn energy_decay2(ssm: &StateSpace, weights: &[f64], rec: Recursion) -> Decay {
    let slice = last_sample_slice(ssm);
    let m = ssm.size;
    let mut x = vec![0.0f64; m];
    let mut e = Vec::with_capacity(rec.steps);

    // 注入：把单位能量按权重摊在「各线最后样本」上（= 刚传播完、即将反射）
    let wsum: f64 = weights.iter().sum();
    if wsum <= 0.0 { return Decay::default() }
    for (k, &w) in weights.iter().enumerate() {
        x[slice.start + k] = w / wsum;
    }

    let peak_floor = rec.floor;
    let mut peak = 0.0f64;
    let mut y = vec![0.0f64; m];
    // kernel 块：行 = 首样本块（[M−N, M)），其能量 = 每个样本「穿过一次 kernel」的量
    let first_block = (m - ssm.delays.len())..m;
    let mut pass_sum = 0.0f64;      // ∫ 穿过 kernel 的能量 dt
    let mut total_sum = 0.0f64;     // ∫ 存留能量 dt
    let mut steps_done = 0usize;
    for _ in 0..rec.steps {
        // y = SSM · x
        y.iter_mut().for_each(|v| *v = 0.0);
        for r in 0..m {
            let s = ssm.ssm.indptr[r] as usize;
            let t = ssm.ssm.indptr[r + 1] as usize;
            let mut acc = 0.0f64;
            for k in s..t {
                acc += ssm.ssm.data[k] as f64 * x[ssm.ssm.indices[k] as usize];
            }
            y[r] = acc;
        }
        std::mem::swap(&mut x, &mut y);

        let energy: f64 = (slice.start..slice.end).map(|k| x[k] * weights[k - slice.start]).sum();
        peak = peak.max(energy);
        e.push(energy);
        steps_done += 1;
        // ⚠️ 归一化必须用**全状态总能量**：
        // 第一版取「最后样本块」，而 `x_{t+1}[首块] = kernel·x_t[最后块]`，
        // 两块只差一步、数值几乎相同 ⇒ 比值恒 1.0，读数退化成 `fs`。
        pass_sum += (first_block.start..first_block.end).map(|k| x[k]).sum::<f64>();
        total_sum += x.iter().sum::<f64>();
        if peak > 0.0 && energy < peak * peak_floor {
            break;
        }
    }
    let passes_per_s = if total_sum > 0.0 {
        pass_sum / total_sum * rec.fs
    } else { 0.0 };
    let _ = steps_done;
    Decay { energy: e, passes_per_s }
}

/// Schroeder 反向积分 + ISO 3382 直线拟合。
///
/// `window` = `(low_db, high_db)`，两个都是**相对峰值 EDC** 的负 dB，例如 T30 = `(-35.0, -5.0)`。
pub fn fit_edc(energy: &[f64], fs: f64) -> EdcResult {
    let mut out = EdcResult { energy: energy.to_vec(), ..Default::default() };
    if energy.len() < 8 { return out }
    // Schroeder：从尾部向前累加
    let mut edc = vec![0.0f64; energy.len()];
    let mut acc = 0.0;
    for k in (0..energy.len()).rev() {
        acc += energy[k];
        edc[k] = acc;
    }
    let e0 = edc[0];
    if e0 <= 0.0 { return out }

    let fit = |lo_db: f64, hi_db: f64| -> (Option<f64>, f64, usize) {
        let hi = e0 * 10f64.powf(hi_db / 10.0);
        let lo = e0 * 10f64.powf(lo_db / 10.0);
        // 索引区间：EDC 单调不增
        let mut idx: Vec<usize> = Vec::new();
        for k in 0..edc.len() {
            if edc[k] <= hi && edc[k] >= lo { idx.push(k) }
        }
        let n = idx.len();
        if n < 10 { return (None, f64::NAN, n) }
        // 最小二乘：dB vs t
        let mut sx = 0.0; let mut sy = 0.0; let mut sxx = 0.0; let mut sxy = 0.0;
        for &k in &idx {
            let t = k as f64 / fs;
            let db = 10.0 * (edc[k] / e0).log10();
            sx += t; sy += db; sxx += t * t; sxy += t * db;
        }
        let nf = n as f64;
        let den = nf * sxx - sx * sx;
        if den.abs() < 1e-18 { return (None, f64::NAN, n) }
        let slope = (nf * sxy - sx * sy) / den;
        let icept = (sy - slope * sx) / nf;
        if slope >= 0.0 { return (None, f64::NAN, n) }   // 不衰减 ⇒ 无意义
        let t60 = -60.0 / slope;
        let mut sse = 0.0;
        for &k in &idx {
            let t = k as f64 / fs;
            let db = 10.0 * (edc[k] / e0).log10();
            let r = db - (icept + slope * t);
            sse += r * r;
        }
        (Some(t60), (sse / nf).sqrt(), n)
    };

    let (t20, _, n20) = fit(-25.0, -5.0);
    let (t30, rms30, n30) = fit(-35.0, -5.0);
    out.t20 = t20;
    out.t30 = t30;
    out.t30_rms_db = rms30;
    out.t30_samples = n30;
    let _ = n20;
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 纯指数衰减 `E(t) = e^{−t/τ}` 必须拟合回解析 T60。
    #[test]
    fn exponential_decay_recovers_t60() {
        let fs = 1000.0;
        let t60_true = 1.5;
        // 每样本能量倍数：dB 是 10·log10(E)，所以 −60 dB/(t60·fs) 对应
        // 指数 10^(−6/(t60·fs))（⚠️ 第一版漏了 /10，把 dB 直接当指数 ⇒ 差 ×10）
        let decay = 10f64.powf(-60.0 / (t60_true * fs) / 10.0);
        let mut e = Vec::new();
        let mut v = 1.0;
        for _ in 0..6000 {
            e.push(v);
            v *= decay;
        }
        let r = fit_edc(&e, fs);
        let t30 = r.t30.expect("应当拟合出 T30");
        assert!((t30 - t60_true).abs() / t60_true < 0.01,
                "T30 {t30:.4} 与解析 {t60_true} 差超过 1%");
        assert!(r.t30_rms_db < 0.01, "单指数残差应当接近 0，实际 {}", r.t30_rms_db);
    }

    /// 双指数（早期快、后期慢）应给出**落在两者之间**的 T30，且残差明显不为 0。
    #[test]
    fn double_slope_is_flagged_by_residual() {
        let fs = 1000.0;
        let mut e = Vec::new();
        for k in 0..6000 {
            let t = k as f64 / fs;
            e.push(0.7 * 10f64.powf(-6.0 * t / 0.8) + 0.3 * 10f64.powf(-6.0 * t / 3.0));
        }
        let r = fit_edc(&e, fs);
        let t30 = r.t30.unwrap();
        assert!(t30 > 0.8 && t30 < 3.0, "T30 {t30:.3} 应落在两个分量的 T60 之间");
        // 残差的判据是「比单指数显著大」，不是某个绝对阈值：
        // −5…−35 dB 窗口已经基本落在慢分量上，弯曲是轻微的（实测 0.04 dB，
        // 而单指数那条测试 <0.01 dB）⇒ 用它区分"是不是单指数"是可行的。
        assert!(r.t30_rms_db > 0.02, "双指数应留下可辨残差，实际 {}", r.t30_rms_db);
    }
}
