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
    /// **记录余量不足**（`t(−35 dB)` 交点落在记录末端的后 10 % 内）⇒ `t20`/`t30` 已置 `None`。
    ///
    /// 这是"不可测"，**不是**"T60=NaN 表示没衰减"。
    pub record_short: bool,
    /// 记录**末端**的原始能量相对峰值（dB）。闸 ① 的观测量：
    /// 若它 > 门限（如 −35 dB），说明衰减还没走完 ⇒ 记录不够。
    pub tail_db: f64,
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
    /// **早停需要连续多少个样本都低于阈值**（`H6`，2026-12-14）。
    ///
    /// `[为什么必须连续]` 原来是**单样本**判据 `energy < peak·floor`。
    /// 延迟线的早期波前之间有间隙（某一步恰无路径到达 ⇒ `energy == 0`），
    /// 单样本判据会在那里**误触发提前终止**，把剩余的衰减整段截掉。
    pub floor_hold: usize,
    /// **记录余量闸**：拟合区间的下门限交点位置必须 ≤ 该比例 × 记录长度。
    ///
    /// `[为什么]` 与 `metrics.rs:70-85` 同一道理：记录不够时，"只取落在区间内的样本"
    /// 会**照样拟合**，给出"看着合理的偏短值"而不是 NaN。
    /// `[实测]` SRIRACHA 125 Hz 用 0.5 s 记录量出 0.90 s（论文 1.33 s，偏 −32 %），
    /// 藏了两轮。取 0.9（留 10 % 尾巴）。
    pub min_record_ratio: f64,
}

impl Default for Recursion {
    fn default() -> Self {
        Self { fs: 2000.0, steps: 8000, floor: 1e-7, floor_hold: 16, min_record_ratio: 0.9 }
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
    // `[H6]` 连续计数：只有连续 `floor_hold` 个样本都低于阈值才停（防止波前间隙误触发）
    let mut below = 0usize;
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
            below += 1;
            if below >= rec.floor_hold.max(1) { break }
        } else {
            below = 0;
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
    // 兼容入口：用默认闸（0.9 余量）。**生产路径应走 `fit_edc_checked`**，
    // 把 `Recursion.min_record_ratio` 显式传进来。
    fit_edc_checked(energy, fs, Recursion::default().min_record_ratio)
}

/// **生产入口（`H6` / `S0-C`）**：带**记录余量闸**的 EDC 拟合。
///
/// `min_record_ratio = 0.9` ⇒ 若 `t(−35 dB)` 交点落在记录末端的后 10 % 内，
/// 返回 `NaN`（`t20`/`t30` 都是 `None`），并把原因写进 `EdcResult.record_short`。
///
/// # 为什么这道闸不可省
///
/// 没有它时，`−5…−35 dB` 窗口会**照样**在截断后的曲线上回归，得到"看着合理"的偏短值。
/// `[实测]` sb2（`fs=5000`、`steps=8000` ⇒ 记录 1.6 s）上 T60≈1.7 s ⇒ 记录不够；
/// 此时 `t30` 必须是 `None`，而不是某个 1.2 s 之类的假值。
pub fn fit_edc_checked(energy: &[f64], fs: f64, min_record_ratio: f64) -> EdcResult {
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

    // ── 记录余量闸（`H6`）：**双闸**，两道都要过 ──
    //
    // # 闸 ①（原始能量）：记录末端是否已经衰减到该窗口需要的水平
    //
    // ⚠️⚠️ `[实测 2026-12-14 的关键发现]` 只用"EDC 上 `t(下门限) ≤ 0.9·len`"**不够**：
    // **截断会在末尾造悬崖**（`EDC[k] = Σ_{j≥k} e_j`，`n−k` 一小时内 EDC 骤降），
    // 于是 EDC **提前**掉到 −25/−35 dB ⇒ 交点位置偏小 ⇒ 闸**放行**，
    // 然后基于被悬崖污染的曲线拟合出**偏短的假值**。
    //
    // `[实测]` 纯指数 `T60=1.7 s`、记录 `0.7 s`：`t(−25 dB)` 的交点在 **0.615 s**
    // （`0.9·0.7 = 0.63` ⇒ 判"够"），而真实 `t(−25)` 是 `0.708 s`。
    // 单闸放行后拟合出 **1.499 s**（偏 −12 %）。
    //
    // ⇒ 加闸 ①：**用原始能量末尾窗口最大能量**（而非单样本 `energy[last]`）判断衰减是否充分，
    //    避免末样本恰逢波前空隙 `0.0` 时被误算成 -300 dB 而绕过 H6 闸。
    let e_peak = energy.iter().cloned().fold(0.0f64, f64::max);
    let tail_win = 16usize.min(energy.len());
    let tail_e = energy[energy.len() - tail_win..]
        .iter()
        .copied()
        .fold(0.0f64, f64::max);
    let tail_ratio = if e_peak > 0.0 { tail_e / e_peak } else { 1.0 };
    let tail_db = 10.0 * tail_ratio.max(1e-30).log10();
    let tail20_ok = tail_db <= -25.0;
    let tail30_ok = tail_db <= -35.0;

    // # 闸 ②（EDC 交点）：剩余 10 % 余量
    let t_len = energy.len() as f64 / fs;
    let t_at = |target_db: f64| -> Option<f64> {
        let thr = e0 * 10f64.powf(target_db / 10.0);
        for (k, &v) in edc.iter().enumerate() {
            if v <= thr { return Some(k as f64 / fs) }
        }
        None
    };
    let (t20_lo, t30_lo) = (t_at(-25.0), t_at(-35.0));
    let cross20_ok = match t20_lo { Some(t) => t <= min_record_ratio * t_len, None => false };
    let cross30_ok = match t30_lo { Some(t) => t <= min_record_ratio * t_len, None => false };

    let short20 = !(tail20_ok && cross20_ok);
    let short30 = !(tail30_ok && cross30_ok);
    out.record_short = short30;
    out.tail_db = tail_db;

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
    // ⚠️ 闸在这里生效：记录不够就不给数（而不是给偏短的值）
    out.t20 = if short20 { None } else { t20 };
    out.t30 = if short30 { None } else { t30 };
    out.t30_rms_db = if short30 { f64::NAN } else { rms30 };
    out.t30_samples = if short30 { 0 } else { n30 };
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

#[cfg(test)]
mod gate_tests {
    use super::*;

    /// 造一段**纯指数**衰减，截断到指定记录长度。
    fn expo(t60: f64, fs: f64, len_s: f64) -> Vec<f64> {
        let decay = 10f64.powf(-60.0 / (t60 * fs) / 10.0);
        let n = (len_s * fs) as usize;
        let mut v = 1.0f64;
        (0..n).map(|_| { let x = v; v *= decay; x }).collect()
    }

    /// **判据（`H6`）**：记录**够**时，必须给出正确 T60。
    #[test]
    fn long_enough_record_gives_t60() {
        let fs = 2000.0;
        let t60 = 1.2;
        let e = expo(t60, fs, 4.0); // 4 s 记录，T60 1.2 s ⇒ 充裕
        let r = fit_edc_checked(&e, fs, 0.9);
        assert!(!r.record_short, "记录 4 s 对 T60=1.2 s 应当够");
        let t30 = r.t30.expect("应当给出 T30");
        assert!((t30 - t60).abs() / t60 < 0.02, "T30 {t30:.4} 偏离解析 {t60}");
    }

    /// **判据（`H6` 核心）**：记录**不够**时必须返回 `None`，**不许**给偏短的假值。
    ///
    /// `[实测复现]` sb2（`fs=5000`、`steps=8000` ⇒ 1.6 s）上 T60≈1.7 s，
    /// 旧实现会给一个"看着合理"的偏短值，现在必须是 `record_short=true` + `t30=None`。
    #[test]
    fn short_record_returns_none_not_biased_value() {
        let fs = 2000.0;
        let t60 = 1.7;
        // 纯指数下：t(−25 dB) = (25/60)·T60 = 0.71 s；t(−35 dB) = (35/60)·T60 = 0.99 s
        // 闸要求 t(下门限) ≤ 0.9·记录长度。
        //
        // ⚠️ `[踩过]` 我第一版断言"记录不足时 t20 也必须 None"——**那是错的**：
        // T20 只需要到 −25 dB（0.71 s），记录 1.0 s 是**够**的 ⇒ `t20 = Some(1.675)` 正确。
        // **每个窗口有自己的闸**，不能拿 T30 的结论去要求 T20。
        // 纯指数 `T60=1.7` 需要的记录长度（含 10 % 余量）：
        //   T20（到 −25 dB）：`0.417·1.7 = 0.708` ⇒ 需 **0.79 s**
        //   T30（到 −35 dB）：`0.583·1.7 = 0.992` ⇒ 需 **1.10 s**
        // ⚠️ `[踩过]` 我第一版把 1.0 s 写成"t30 够"——**错**：0.992·1.1 = 1.09 > 1.0。
        // 闸判"不足"是对的。
        for (len_s, want_t20, want_t30) in [
            (0.5f64, false, false), // 两个都不够
            (0.7, false, false),    // 0.7 < 0.79 ⇒ t20 仍不够
            (0.9, true, false),     // 0.9 ≥ 0.79 ⇒ t20 够；< 1.10 ⇒ t30 不够
            (1.2, true, true),      // 1.2 ≥ 1.10 ⇒ t30 够
        ] {
            let e = expo(t60, fs, len_s);
            let r = fit_edc_checked(&e, fs, 0.9);
            println!(
                "记录 {len_s:.1} s（T60 {t60}）：record_short={} t20={:?} t30={:?}",
                r.record_short, r.t20, r.t30
            );
            assert_eq!(r.t20.is_some(), want_t20,
                       "记录 {len_s} s：t20 应{}有值，实际 {:?}",
                       if want_t20 { "" } else { "不" }, r.t20);
            assert_eq!(r.t30.is_some(), want_t30,
                       "记录 {len_s} s：t30 应{}有值，实际 {:?}",
                       if want_t30 { "" } else { "不" }, r.t30);
            assert_eq!(r.record_short, !want_t30, "record_short 应跟随 T30 的闸");
        }
    }

    /// **判据**：闸不能误杀——刚好够长的记录必须仍然给出值。
    ///
    /// `t(−35 dB)` 对纯指数 `T60` 恰好是 `0.583·T60`；取 `T60=1.2, 记录=1.2 s` ⇒ 比值 0.583
    /// 远小于 0.9 ⇒ 必须通过。这条防止"把闸调到谁都过不了"。
    #[test]
    fn gate_does_not_over_reject() {
        let fs = 2000.0;
        for t60 in [0.5f64, 1.0, 1.2] {
            let len_s = 0.9 * t60 / 0.583; // 恰好留 10 % 余量的记录长度
            let e = expo(t60, fs, len_s);
            let r = fit_edc_checked(&e, fs, 0.9);
            println!("T60 {t60}, 记录 {len_s:.2} s ⇒ record_short={}", r.record_short);
            assert!(!r.record_short, "T60={t60} 的记录刚好够，不该判不足");
            assert!(r.t30.is_some(), "T60={t60} 应当能拟合");
        }
    }

    /// **判据（连续早停）**：能量在某一步出现**单点凹陷**（波前间隙）时，
    /// 不许因为那一步 `energy == 0` 就整个停掉。
    ///
    /// 用真实 `StateSpace` 不好构造，这里直接测"早停逻辑"的可观察后果：
    /// 喂一段**中间有 1 个零**的能量序列，`floor_hold` 足够大时不应提前截断。
    #[test]
    fn floor_hold_prevents_early_stop_on_zero_gap() {
        // 构造：前 3000 步正常衰减，第 1500 步为 0（波前间隙），之后继续衰减
        let fs = 2000.0;
        let t60 = 3.0;
        let decay = 10f64.powf(-60.0 / (t60 * fs) / 10.0);
        let mut e: Vec<f64> = Vec::new();
        let mut v = 1.0f64;
        for k in 0..6000 {
            if k == 1500 { e.push(0.0); continue }
            e.push(v);
            v *= decay;
        }
        // 单样本判据（floor_hold=1）会在 k=1500 停；连续判据不会
        let mut energy = e.clone();
        let r1 = super::fit_edc_checked(&energy, fs, 0.9);
        assert!(r1.t30.is_some(), "单点凹陷不该让整段失效（这里测的是拟合，不是早停）");
        // 直接验证 floor_hold 语义：模拟早停
        let rec = Recursion { fs, steps: 6000, floor: 1e-7, floor_hold: 16, min_record_ratio: 0.9 };
        let mut peak = 0.0f64;
        let mut below = 0usize;
        let mut stopped_at = None;
        for (k, &x) in energy.iter().enumerate() {
            peak = peak.max(x);
            if peak > 0.0 && x < peak * rec.floor {
                below += 1;
                if below >= rec.floor_hold.max(1) { stopped_at = Some(k); break }
            } else { below = 0 }
        }
        println!("floor_hold=16 时早停于 {:?}（单点凹陷在 1500）", stopped_at);
        assert!(stopped_at.is_none() || stopped_at.unwrap() > 3000,
                "floor_hold 应让单点凹陷不触发早停，实际停在 {:?}", stopped_at);
        energy.clear();
    }

    /// **Phase B 门禁**：记录末端出现单样本波前空隙（`energy[last] == 0.0`）时，
    /// 末尾窗口最大能量仍必须检出记录不足，绝不可被单样本零值绕过 H6 闸 ①。
    #[test]
    fn tail_single_sample_zero_gap_cannot_bypass_h6_gate() {
        let fs = 2000.0;
        let t60 = 1.7;
        let mut e = expo(t60, fs, 0.5); // 仅 0.5 s（远短于 1.10 s），末端约 -17.6 dB
        *e.last_mut().unwrap() = 0.0;   // 末样本设为 0 模拟波前空隙
        let r = fit_edc_checked(&e, fs, 0.9);
        assert!(r.record_short, "末样本为 0 绕过了 H6 记录余量闸！tail_db={}", r.tail_db);
        assert!(r.t30.is_none(), "短记录不得返回 t30");
        assert!(r.tail_db > -25.0, "末尾窗口应反映真实能量（约 -17.6 dB），实得 {}", r.tail_db);
    }
}
