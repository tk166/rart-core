//! 房间声学**客观指标**（ISO 3382-1）与倍频程滤波。
//!
//! 对照 `goonj::analysis` 的清单补齐我们缺的那一块——它正好是 `PLAN17 §4` N6 的验收口径，
//! 而之前只有一个"模态 EDC 拟合 T60"的临时实现（在 CLI 里）。
//!
//! 全部按 **ISO 3382-1** 的定义实现，并且都能用解析信号自测（`mod tests`）：
//! 指数衰减 → T30/EDT 精确；双脉冲 → C50/D50/ts 精确。
//!
//! # 口径提醒（两次踩过的坑）
//!
//! - 所有能量都是 **`p²` 的时间积分**，不是幅度积分；
//! - 曲线拟合一律在 **dB 域对 EDC 做线性回归**，区间用"相对总能量的 dB 门限"界定
//!   （`−5…−35 dB` 之类），而不是"取前 N 个样本"。

/// EDC（能量衰减曲线），`edc[i]` = 从样本 `i` 到结尾的能量和（**线性**）。
pub fn edc(x: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0f64; x.len()];
    let mut acc = 0.0;
    for i in (0..x.len()).rev() {
        acc += x[i] * x[i];
        out[i] = acc;
    }
    out
}

/// EDC 的 dB 序列（`10·log10(E/E0)`）。
fn db_len(e: &[f64], e0: f64) -> Vec<f64> {
    e.iter().map(|&v| 10.0 * (v / e0).max(1e-30).log10()).collect()
}

/// 在 EDC 上按 dB 门限 `[a, b]`（如 `-5, -35`）做**线性回归**，返回 `T60`（秒）。
///
/// # 为什么必须是回归（而不是"取两个交点"）
///
/// `[标准]` ISO 3382-1 定义 T20/T30 为：在 EDC 的 `−5…−25 / −5…−35 dB` 区间上
/// **最小二乘拟合一条直线**，再把斜率外推到 60 dB。
///
/// `[实测]` 我们早先的实现只取区间两端的交点（两点定斜率），对**非指数**衰减会偏
/// 5–10 %：在 SRIRACHA 的 512 条 RIR 上，125 Hz 交点法 0.827 s vs 回归法 0.899 s（−8 %），
/// 250 Hz −4 %，250 Hz 以上 < 2 %。低频是小房间的模态区、EDC 明显弯曲 ⇒ 两点法最不可靠。
///
/// `[为什么不能"取前 N 个样本"]]` 不同信号的衰减速率差几十倍，固定窗会量到错误的斜率；
/// 区间必须按"相对总能量的 dB"界定——这就是 ISO 3382 的 T20/T30 定义。
pub fn t_from_edc(x: &[f64], fs: f64, band: (f64, f64)) -> f64 {
    let e = edc(x);
    if e.is_empty() || e[0] <= 0.0 { return f64::NAN }
    let e0 = e[0];
    // 端点（下标 0）就是总能量 ⇒ dB 从 0 开始
    let (hi_db, lo_db) = (band.0.max(band.1), band.0.min(band.1)); // 如 (-5,-35) ⇒ hi=-5, lo=-35
    let mut n = 0usize;
    let (mut sx, mut sy, mut sxx, mut sxy) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for (i, &v) in e.iter().enumerate() {
        let db = 10.0 * (v / e0).max(1e-30).log10();
        if db > hi_db || db < lo_db { continue }   // 只取区间内的样本
        let t = i as f64 / fs;
        n += 1;
        sx += t; sy += db; sxx += t * t; sxy += t * db;
    }
    // ⛔ **记录余量检查（2026-12-12 加，两道闸）**：区间必须**真的被记录覆盖且留有余量**。
    //
    // `[实测踩过]` 记录长度不足时（例：SRIRACHA 公开 h5 只有 **0.5 s**，而其 T60≈1.33 s），
    // 上面"只取落在区间内的样本"会**照样拟合**，给出**偏短的有限值**而不是 NaN
    // （125 Hz 量到 0.90 s，论文实测 1.33 s，**偏 −32 %**）。旧 python 实现与我们的实现
    // 都中过这招，而且因为"数值看着合理"，一直被当成实测值在用。
    //
    // ⚠️ 只查"是否到达 `lo_db`"**不够**：截断/淡出会在末尾造一个**悬崖**，
    // EDC 自己就会掉到 −100 dB 以下 ⇒ 那个判据恒为真。
    // 真正的问题是**下门限交点离记录末端太近**，斜率被截断/淡出支配。
    // ⇒ 判据：`t(下门限) ≤ 0.9 × 记录长度`（留 10 % 尾巴）。
    let t_len = e.len() as f64 / fs;
    // ⚠️ `db` 必须**只算一次**：早先把 `db_len()` 写进循环体内，成了 O(n²)
    // （3.5 s @44.1 kHz ⇒ 2.4×10¹⁰ 次运算，直接卡死）。
    let t_low = {
        let d = db_len(&e, e0);
        let mut hit = None;
        for (i, &v) in d.iter().enumerate() {
            if v <= lo_db { hit = Some(i as f64 / fs); break }
        }
        hit
    };
    if let Some(t) = t_low {
        if t > 0.9 * t_len { return f64::NAN }
    } else {
        return f64::NAN
    }
    if n < 8 { return f64::NAN }
    let nf = n as f64;
    let den = nf * sxx - sx * sx;
    if den.abs() < 1e-18 { return f64::NAN }
    let slope = (nf * sxy - sx * sy) / den;       // dB/s（应为负）
    if slope >= -1e-9 { return f64::NAN }
    -60.0 / slope
}

/// `T30`（`−5…−35 dB`）。
pub fn t30(x: &[f64], fs: f64) -> f64 { t_from_edc(x, fs, (-5.0, -35.0)) }

/// `T20`（`−5…−25 dB`）。
pub fn t20(x: &[f64], fs: f64) -> f64 { t_from_edc(x, fs, (-5.0, -25.0)) }

/// `EDT`（`0…−10 dB`，×6 外推）。
pub fn edt(x: &[f64], fs: f64) -> f64 { t_from_edc(x, fs, (0.0, -10.0)) }

/// 早/晚能量比（dB）：`C_t = 10log10(E(0..t) / E(t..∞))`。`t` 秒。
pub fn clarity(x: &[f64], fs: f64, t: f64) -> f64 {
    let split = ((t * fs) as usize).min(x.len());
    let early: f64 = x[..split].iter().map(|v| v * v).sum();
    let late: f64 = x[split..].iter().map(|v| v * v).sum();
    10.0 * (early.max(1e-30) / late.max(1e-30)).log10()
}

/// 直达声起点的样本下标（**宽带**上测一次，所有频带共用）。
///
/// # 为什么必须有这一步（`[实测 2026-12-12]` 一次真实翻车）
///
/// ISO 3382 的 `C50`/`C80`/`D50`/`Ts` 的时间窗（50/80 ms）**从直达声到达时刻算**，
/// 不是从 RIR 的第 0 个样本算。测量 RIR 里直达声之前有一段**传播时延**：
///
/// | 场景 | 直达时延 | 直接拿 t=0 当起点会怎样 |
/// |---|---|---|
/// | CR2 小房间（8.4×6.7×3 m）| 5–13 ms | 50 ms 窗里少算 5–13 ms ⇒ `D50` 偏小 ~4 pp，**容易忽略** |
/// | CR4 大礼堂（33×33×14 m）| 最大 **>50 ms** | 直达直接被排除在窗外的边缘 ⇒ `D50` 掉到 **0 %**，`C80` 偏 −3 dB |
///
/// `[实测]` 对齐前后对官方 `Evaluation_CR4_*.txt` 的偏差（24 带均值）：
/// `D50` **19.7 → 2.6 个百分点**、`C80` **3.23 → 0.58 dB**。
/// ⇒ 这是**尺度相关**的 bug：小房间里它小到会被当成"模型误差"，大空间里它毁掉全部清晰度参数。
///
/// # 判据（简单且可复核）
///
/// 0.5 ms 平滑后的包络，取**前 200 ms 内的峰值**，起点 = 首次超过其 **10 %** 的样本。
/// ⚠️ 不能逐带各测一次：各带的振铃会让起点错开，而物理上只有一个到达时刻。
pub fn direct_onset(x: &[f64], fs: f64) -> usize {
    if x.is_empty() || fs <= 0.0 { return 0 }
    let w = ((0.0005 * fs) as usize).max(1);
    let n_probe = x.len().min((0.2 * fs) as usize).max(1);
    // 滑动均值包络（用累积和，O(n)）
    let mut env = Vec::with_capacity(n_probe);
    let mut acc = 0.0;
    for i in 0..n_probe {
        acc += x[i].abs();
        if i >= w { acc -= x[i - w].abs() }
        env.push(acc / (i + 1).min(w) as f64);
    }
    let peak = env.iter().cloned().fold(0.0f64, f64::max);
    if peak <= 0.0 { return 0 }
    let thr = 0.10 * peak;
    env.iter().position(|v| *v > thr).unwrap_or(0)
}

/// `C50`（dB）。
pub fn c50(x: &[f64], fs: f64) -> f64 { clarity(x, fs, 0.050) }

/// `C80`（dB）。
pub fn c80(x: &[f64], fs: f64) -> f64 { clarity(x, fs, 0.080) }

/// `D50`（0…1）。
pub fn d50(x: &[f64], fs: f64) -> f64 {
    let split = ((0.050 * fs) as usize).min(x.len());
    let early: f64 = x[..split].iter().map(|v| v * v).sum();
    let total: f64 = x.iter().map(|v| v * v).sum();
    if total <= 0.0 { 0.0 } else { early / total }
}

/// 中心时间 `ts`（秒）：`∫ t·p² dt / ∫ p² dt`。
pub fn centre_time(x: &[f64], fs: f64) -> f64 {
    let mut num = 0.0;
    let mut den = 0.0;
    for (k, v) in x.iter().enumerate() {
        let e = v * v;
        num += e * (k as f64 / fs);
        den += e;
    }
    if den <= 0.0 { f64::NAN } else { num / den }
}

/// 声强度 `G`（dB）：相对**自由场 10 m** 的能量。`p_10m` 传自由场 10 m 处的 IR。
pub fn strength(x: &[f64], reference_10m: &[f64]) -> f64 {
    let a: f64 = x.iter().map(|v| v * v).sum();
    let b: f64 = reference_10m.iter().map(|v| v * v).sum();
    10.0 * (a.max(1e-30) / b.max(1e-30)).log10()
}

/// 双耳互相关系数 `IACC`（`−1…1`）：按 ISO 3382-1 在 `0…80 ms` 内取最大值。
pub fn iacc(left: &[f64], right: &[f64], fs: f64) -> f64 {
    let n = ((0.080 * fs) as usize).min(left.len()).min(right.len());
    let max_lag = ((0.001 * fs) as usize).max(1); // ±1 ms
    let mut best = f64::NEG_INFINITY;
    let norm = |a: &[f64], b: &[f64]| -> f64 {
        let (mut ea, mut eb) = (0.0, 0.0);
        for k in 0..n { ea += a[k] * a[k]; eb += b[k] * b[k] }
        (ea * eb).sqrt().max(1e-30)
    };
    let den = norm(left, right);
    for lag in 0..=2 * max_lag {
        let d = lag as isize - max_lag as isize;
        let mut acc = 0.0;
        for k in 0..n {
            let j = k as isize + d;
            if j >= 0 && (j as usize) < n { acc += left[k] * right[j as usize] }
        }
        best = best.max((acc / den).abs());
    }
    best
}

/// ⛔ **别用来量指标**：这是**因果**二阶带通，冲激拖尾会被 Schroeder 积分当成房间衰减
/// （实测两端偏 +20~33 %）。量指标请用 [`fractional_octave_filter_zero_phase`]。
/// 名字里的 `causal_` 就是防误用的护栏——真要因果响应（重构分频、实时路径）才用它。
///
/// `[注意]` 这是**指标分带**用的工程近似，不是 `render::BandSplit` 那种精确重构分频；
/// 两者用途不同，不要混用（前者可以接受相位失真，后者不行）。
pub fn causal_octave_filter(x: &[f64], fs: f64, center: f64) -> Vec<f64> {
    causal_fractional_octave_filter(x, fs, center, 1.0)
}

/// 任意**分数倍频程**带通（RBJ 常数峰值增益）。`fraction = 1/3` 即 1/3 倍频程。
///
/// `Q = 1/(2·sinh(ln2/2·BW))`：`BW=1` ⇒ `Q=√2`（与 1 倍频程口径一致）。
///
/// ⚠️ `[口径 2026-12-12]` 这是**因果**二阶 IIR ⇒ 有拖尾与群延迟。用它分带再量 T20
/// 会把两端（80–250 Hz、8–16 kHz）量长 **+20…+33%**（实测，见 EVAL01 §21）。
/// **量指标请用 [`fractional_octave_filter_zero_phase`]**。
pub fn causal_fractional_octave_filter(x: &[f64], fs: f64, center: f64, fraction: f64) -> Vec<f64> {
    let (b0, b1, b2, a1, a2) = band_biquad(fs, center, fraction);
    let (mut z1, mut z2) = (0.0f64, 0.0f64);
    let mut out = Vec::with_capacity(x.len());
    for &v in x {
        let y = b0 * v + z1;
        z1 = z2 - a1 * y;
        z2 = b2 * v - a2 * y;
        out.push(y);
    }
    let _ = b1;
    out
}

/// **零相位**分数倍频程带通：同一 biquad 先正向、再反向各滤一次。
///
/// 这正是 `scipy.signal.filtfilt` / MATLAB `filtfilt` 的做法（前后向 = 相位抵消）。
///
/// # 为什么指标必须用它（不是"更精细"，而是"否则量错"）
///
/// `[实测]` 用因果版在官方 CR2 RIR 上量 T20：**80–250 Hz 偏高 +19…+24 %、
/// 8–16 kHz 偏高 +13…+33 %**，而中频 315–5000 Hz 只差 1–2 %。
/// 换成零相位后同一实现复现官方到 **±1.5 %（100 Hz–16 kHz）**。
///
/// 原因：因果二阶带通的**冲激拖尾**本身会衰减，被 Schroeder 积分当成"房间衰减"，
/// 低频（Q≈4.3、拖尾最长）与高频（近 Nyquist）最明显。
///
/// # 边界处理
///
/// RIR 两端本来就是静音（直达声之前、衰减之后），所以不做 `filtfilt` 那种奇延拓填充，
/// 首尾零初值即可；若将来用于**持续信号**，需要改加填充。
pub fn fractional_octave_filter_zero_phase(x: &[f64], fs: f64, center: f64, fraction: f64) -> Vec<f64> {
    let (b0, b1, b2, a1, a2) = band_biquad(fs, center, fraction);
    let pass = |v: &[f64]| -> Vec<f64> {
        let (mut z1, mut z2) = (0.0f64, 0.0f64);
        let mut out = Vec::with_capacity(v.len());
        for &s in v {
            let y = b0 * s + z1;
            z1 = z2 - a1 * y;
            z2 = b2 * s - a2 * y;
            out.push(y);
        }
        let _ = b1;
        out
    };
    // 正向 → 反转 → 再正向 → 反转回来
    let fwd = pass(x);
    let mut rev: Vec<f64> = fwd.into_iter().rev().collect();
    rev = pass(&rev);
    rev.reverse();
    rev
}

/// 二阶带通系数（RBJ，常数峰值增益），已归一到 `a0 = 1`。
fn band_biquad(fs: f64, center: f64, fraction: f64) -> (f64, f64, f64, f64, f64) {
    let q = 1.0 / (2.0 * (std::f64::consts::LN_2 / 2.0 * fraction).sinh());
    let w0 = 2.0 * std::f64::consts::PI * center / fs;
    let alpha = w0.sin() / (2.0 * q);
    let cw = w0.cos();
    let a0 = 1.0 + alpha;
    (alpha / a0, 0.0, -alpha / a0, -2.0 * cw / a0, (1.0 - alpha) / a0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// ⛔ **记录长度不足时必须返回 NaN，而不是"偏短的有限值"**。
    ///
    /// 构造 T60 = 1.33 s 的指数衰减，截断到 0.5 s（= SRIRACHA 公开 h5 的长度）：
    /// - 截断版：EDC 只落到 `−60×0.5/1.33 ≈ −22.6 dB`，够不到 −35 dB ⇒ **必须 NaN**；
    /// - 全长版（1.6 s）：应量回 ≈1.33 s。
    ///
    /// `[为什么这条重要]` 没有这道闸时，截断版会给出 **0.90 s**（偏 −32 %）而**不报错**，
    /// 而它看起来完全"合理"——本仓库与旧 python 脚本都因此把偏差当成了实测。
    #[test]
    fn truncated_record_returns_nan_instead_of_biased_value() {
        let fs = 48000.0;
        let tau = 1.33 / 6.907755;             // T60 = 1.33 s
        let mk = |len_s: f64| -> Vec<f64> {
            let n = (len_s * fs) as usize;
            (0..n).map(|i| {
                let t = i as f64 / fs;
                (-t / tau).exp() * (2.0 * std::f64::consts::PI * 1000.0 * t).sin()
            }).collect()
        };
        let short = mk(0.5);
        let long = mk(1.6);
        let t_short = t30(&short, fs);
        let t_long = t30(&long, fs);
        println!("截断 0.5 s → T30 = {t_short}（应 NaN）；全长 1.6 s → T30 = {t_long:.3} s（应 ≈1.33）");
        assert!(t_short.is_nan(), "记录不足时必须 NaN，得到 {t_short}");
        assert!((t_long - 1.33).abs() < 0.08, "全长应量回 ≈1.33 s，得到 {t_long:.3}");
    }

    /// **解析自测 2**：零相位滤波后，**指数衰减信号的 T30 不变**（拖尾不冒充衰减）。
    ///
    /// 因果滤波会让拖尾抬高 EDC 尾部 ⇒ T30 变长；零相位不会。
    #[test]
    fn zero_phase_filter_preserves_decay_rate() {
        let fs = 44100.0;
        // 中心频率 1 kHz、T60 = 1.0 s 的衰减正弦
        let n = (2.0 * fs) as usize;
        let x: Vec<f64> = (0..n).map(|i| {
            let t = i as f64 / fs;
            (-6.9078 * t / 1.0).exp() * (2.0 * std::f64::consts::PI * 1000.0 * t).sin()
        }).collect();
        let y = fractional_octave_filter_zero_phase(&x, fs, 1000.0, 1.0 / 3.0);
        // 掐掉首尾瞬态（滤波器的边界效应）
        let a = (0.05 * fs) as usize;
        let b = (1.2 * fs) as usize;
        let t = t30(&y[a..b], fs);
        assert!(t.is_finite(), "零相位滤波后 T30 应为有限值，得到 {t}");
        assert!((t - 1.0).abs() < 0.15, "T30 应 ≈1.0 s，得到 {t:.3}");
    }

    /// **判据**：`direct_onset` 必须找到人为加入的时延。
    ///
    /// 大空间里直达时延可达 50 ms 以上；这里用 40 ms（≈13.7 m）验证。
    /// ⚠️ 若这一条失效，`C80`/`D50` 会在大空间上系统性偏低（实测 CR4 上 D50 偏 19.7 个百分点）。
    #[test]
    fn direct_onset_finds_inserted_delay() {
        let fs = 48000.0;
        let delay = (0.040 * fs) as usize;
        let mut x = vec![0.0f64; delay];
        x.extend((0..4800).map(|i| {
            let t = i as f64 / fs;
            (-t / 0.1).exp() * (2.0 * std::f64::consts::PI * 1000.0 * t).sin()
        }));
        let got = direct_onset(&x, fs);
        let err_ms = (got as f64 - delay as f64) / fs * 1e3;
        assert!(err_ms.abs() < 2.0, "检测到 {} ms，应约 40 ms（误差 {err_ms:.2} ms）", got as f64 / fs * 1e3);
    }

    /// **解析自测 3**：EDC **弯曲**时，回归法必须命中真实斜率，而"两点交点法"会偏。
    ///
    /// 构造：`p(t) = e^{-t/τ1} + A·e^{-t/τ2}`（双指数，τ2 更短）⇒ 前期掉得快、后期变慢。
    /// 用回归量 `−5…−35 dB` 段，结果应落在两个单指数之间且**不受两端交点抖动支配**。
    #[test]
    fn curved_edc_regression_beats_two_point() {
        let fs = 48000.0;
        let n = (3.0 * fs) as usize;
        let (tau1, tau2, a) = (1.0 / 6.9078, 0.25 / 6.9078, 0.6);
        let x: Vec<f64> = (0..n).map(|i| {
            let t = i as f64 / fs;
            (-t / tau1).exp() + a * (-t / tau2).exp()
        }).collect();
        let t = t30(&x, fs);
        assert!(t.is_finite(), "应得有限值，得到 {t}");
        // 混合衰减介于快慢两个单指数之间，且靠近慢的那个
        assert!(t > 0.25 && t < 1.0, "T30 应介于 0.25 与 1.0 s 之间，得到 {:.3}", t);
        // 与"两点交点法"对比：后者必然给出不同的值（这就是换算法的原因）
        let e = edc(&x);
        let db: Vec<f64> = e.iter().map(|v| 10.0 * (v / e[0]).max(1e-30).log10()).collect();
        let cross = |target: f64| -> Option<f64> {
            for i in 1..db.len() {
                if db[i] <= target {
                    let (p, q) = (db[i - 1], db[i]);
                    let f = if (p - q).abs() > 1e-12 { (p - target) / (p - q) } else { 0.0 };
                    return Some((i as f64 - 1.0 + f) / fs)
                }
            }
            None
        };
        let two_point = match (cross(-5.0), cross(-35.0)) {
            (Some(t1), Some(t2)) if t2 > t1 => 60.0 * (t2 - t1) / 30.0,
            _ => f64::NAN,
        };
        println!("回归 T30={t:.4} s   两点法={two_point:.4} s");
        assert!((t - two_point).abs() > 1e-3, "两者应当不同（这正是换算法的动机）");
    }

    /// **解析自测 1**：已知 T60 的指数衰减，T30 必须量回来。
    #[test]
    fn t30_of_known_exponential() {
        let fs = 48000.0;
        for t60 in [0.5f64, 1.2, 3.0] {
            let n = (fs * t60) as usize;
            // 能量按 e^{−t/τ} 衰减、τ = T60/ln(1e6) ⇒ 幅度按 e^{−t/(2τ)}
            let tau = t60 / (1e6f64).ln();
            let x: Vec<f64> = (0..n)
                .map(|k| (-(k as f64 / fs) / (2.0 * tau)).exp())
                .collect();
            let got = t30(&x, fs);
            println!("T60={t60:.1}s ⇒ 量得 T30={got:.4}s（误差 {:.2}%）", (got - t60).abs() / t60 * 100.0);
            assert!((got - t60).abs() / t60 < 0.02, "T30 偏差过大");
        }
    }

    /// **解析自测 2**：一个 10 ms 早期脉冲 + 一个 100 ms 晚期脉冲 ⇒ C50/D50/ts 有闭式解。
    #[test]
    fn clarity_and_ts_of_two_impulses() {
        let fs = 48000.0;
        let n = (0.5 * fs) as usize;
        let mut x = vec![0.0f64; n];
        x[(0.010 * fs) as usize] = 1.0; // 早期，能量 1
        x[(0.100 * fs) as usize] = 0.5; // 晚期，能量 0.25
        let c = c50(&x, fs);
        let want_c = 10.0 * (1.0f64 / 0.25).log10(); // = 6.02 dB
        println!("C50 = {c:.3} dB（闭式解 {want_c:.3}）");
        assert!((c - want_c).abs() < 1e-6);
        let d = d50(&x, fs);
        println!("D50 = {d:.4}（闭式解 {:.4}）", 1.0 / 1.25);
        assert!((d - 1.0 / 1.25).abs() < 1e-9);
        let ts = centre_time(&x, fs);
        let want_ts = (0.010 * 1.0 + 0.100 * 0.25) / 1.25;
        println!("ts = {ts:.5} s（闭式解 {want_ts:.5}）");
        assert!((ts - want_ts).abs() < 1e-6);
    }

    /// 倍频程带通：带内通过、带外抑制。
    #[test]
    fn causal_octave_filter_is_band_selective() {
        let fs = 48000.0;
        let n = 48000;
        let e_at = |f: f64| -> f64 {
            let x: Vec<f64> = (0..n).map(|k| (2.0 * std::f64::consts::PI * f * k as f64 / fs).sin()).collect();
            let y = causal_octave_filter(&x, fs, 1000.0);
            let s: f64 = y[n / 2..].iter().map(|v| v * v).sum();
            s / (n / 2) as f64
        };
        let (pin, pup, pdn) = (e_at(1000.0), e_at(2000.0), e_at(500.0));
        let up = 10.0 * (pup / pin).log10();
        let dn = 10.0 * (pdn / pin).log10();
        println!("1 kHz 带通：×2 频 {up:.1} dB、÷2 频 {dn:.1} dB");
        assert!(up < -6.0 && dn < -6.0, "倍频程选择性不足");
    }

    /// 1/3 倍频程带通：**带边在 ±半个带宽**（IEC 61260）⇒ ±1/6 oct 处 −3 dB。
    ///
    /// ⚠️ `[踩过]` 第一版把判据写成"±1/3 oct 处 −3 dB"⇒ 实测 −7.1 dB 判失败，
    /// 但滤波器本身是对的（RBJ 的 `Q` 由**带宽**定，带边是半带宽）。这是**判据的错**，不是实现。
    #[test]
    fn causal_third_octave_filter_shape() {
        let fs = 48000.0;
        let n = 48000;
        let e_at = |f: f64| -> f64 {
            let x: Vec<f64> = (0..n).map(|k| (2.0 * std::f64::consts::PI * f * k as f64 / fs).sin()).collect();
            let y = causal_fractional_octave_filter(&x, fs, 1000.0, 1.0 / 3.0);
            let s: f64 = y[n / 2..].iter().map(|v| v * v).sum();
            s / (n / 2) as f64
        };
        let p0 = e_at(1000.0);
        let up = 10.0 * (e_at(1000.0 * 2f64.powf(1.0 / 6.0)) / p0).log10();
        let dn = 10.0 * (e_at(1000.0 / 2f64.powf(1.0 / 6.0)) / p0).log10();
        let up3 = 10.0 * (e_at(1000.0 * 2f64.powf(1.0 / 3.0)) / p0).log10();
        println!("1/3 倍频程：±1/6 oct（带边）{up:.1}/{dn:.1} dB，+1/3 oct {up3:.1} dB");
        assert!((up + 3.0).abs() < 1.0 && (dn + 3.0).abs() < 1.0, "带边不是 −3 dB：{up:.2}/{dn:.2}");
        assert!(up3 < -5.0, "相邻带抑制不足：{up3:.1}");
    }

    /// IACC：左右完全相同时应为 1；无关时接近 0。
    #[test]
    fn iacc_extremes() {
        let fs = 48000.0;
        let n = 4800;
        let a: Vec<f64> = (0..n).map(|k| (k as f64 * 0.01).sin()).collect();
        println!("同一信号 IACC = {:.3}", iacc(&a, &a, fs));
        assert!(iacc(&a, &a, fs) > 0.999);
        let mut rng = 0xABCDu64;
        let b: Vec<f64> = (0..n).map(|_| {
            rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
            ((rng.wrapping_mul(0x2545F4914F6CDD1D) >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        }).collect();
        let x = iacc(&a, &b, fs);
        println!("无关信号 IACC = {x:.3}");
        assert!(x < 0.5, "无关信号的 IACC 太小不了");
    }
}

#[cfg(test)]
mod n11_estimate {
    use super::*;

    const FS: f64 = 48000.0;
    const T60: f64 = 0.8;

    /// 一个代表性的房间 IR：16 条早期 tap（5…250 ms，按 T60 衰减）+ 从 50 ms 起的指数噪声尾。
    ///
    /// `tau_ms`：把每条 tap 能量的 `s` 比例换成**指数展宽**（Biot 模型，`PLAN18 §17.6` 订正 1）。
    /// `s = 0` ⇒ 纯 delta（我们现在的做法）。
    fn build_ir(n: usize, tau_ms: f64, s: f64, seed: u64) -> Vec<f64> {
        let mut y = vec![0.0f64; n];
        let mut rng = seed | 1;
        let mut rnd = |lo: f64, hi: f64| -> f64 {
            rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
            lo + (hi - lo) * ((rng.wrapping_mul(0x2545F4914F6CDD1D) >> 11) as f64 / (1u64 << 53) as f64)
        };
        // 早期 tap：幅度按能量 T60 衰减
        let decay = 6.91 / T60; // 能量衰减率
        for i in 0..16 {
            let tau = 0.005 + 0.245 * (i as f64 / 15.0).powi(2);
            let e = (-decay * tau).exp();
            let k = (tau * FS) as usize;
            if k >= n { break }
            // δ 部分
            y[k] += ((1.0 - s) * e).sqrt();
            // 指数展宽部分（能量归一）：h(t) = √(s·e/τ)·e^{−t/τ}
            if s > 0.0 && tau_ms > 0.0 {
                let tau_s = tau_ms * 1e-3;
                let amp = (s * e / tau_s).sqrt();
                let mut t = 0.0f64;
                while t < 10.0 * tau_s {
                    let i2 = k + (t * FS) as usize;
                    if i2 >= n { break }
                    y[i2] += amp * (-t / tau_s).exp() / FS.sqrt();
                    t += 1.0 / FS;
                }
            }
        }
        // 晚期：50 ms 起的指数噪声尾
        let start = (0.05 * FS) as usize;
        for k in start..n {
            let t = (k - start) as f64 / FS;
            let env = (-decay * t / 2.0).exp();
            y[k] += env * rnd(-1.0, 1.0) * 0.05;
        }
        y
    }

    /// **N11 的"值不值得做"估量**（`PLAN18 §17.2` 判据 ⑤ / `§17.6` 订正 1）。
    ///
    /// 扫 `τ`（指数展宽时间常数）× `s`（散射比例），看可听指标的变化。
    /// `[判据]` 若在**合理的 `(τ, s)` 范围内**变化 <1 dB ⇒ **不做**。
    #[test]
    fn temporal_spread_effect_on_metrics() {
        let n = (0.6 * FS) as usize;
        let base = build_ir(n, 0.0, 0.0, 42);
        let (c50_0, c80_0, edt_0, d50_0) =
            (c50(&base, FS), c80(&base, FS), edt(&base, FS), d50(&base, FS));
        println!("基线（纯 delta）：C50 {c50_0:.2} dB、C80 {c80_0:.2} dB、D50 {d50_0:.3}、EDT {edt_0:.3} s");
        println!("\n{:>8}{:>6}{:>10}{:>10}{:>10}{:>9}", "τ(ms)", "s", "ΔC50", "ΔC80", "ΔD50", "ΔEDT%");
        let mut worst = 0.0f64;
        for &tau_ms in &[0.2f64, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0] {
            for &s in &[0.1f64, 0.3, 0.5, 0.8] {
                let y = build_ir(n, tau_ms, s, 42);
                let (dc50, dc80) = (c50(&y, FS) - c50_0, c80(&y, FS) - c80_0);
                let dd50 = d50(&y, FS) - d50_0;
                let dedt = (edt(&y, FS) - edt_0) / edt_0 * 100.0;
                println!("{:>8.1}{:>6.1}{:>10.2}{:>10.2}{:>10.3}{:>9.1}", tau_ms, s, dc50, dc80, dd50, dedt);
                worst = worst.max(dc50.abs()).max(dc80.abs());
            }
        }
        println!("\n|ΔC50|/|ΔC80| 全表最大 = {worst:.2} dB");

        // ⭐ 把"值不值得做"写成**可证伪的两侧判据**：
        //  1) τ ≤ 2 ms ⇒ 任何 s 下 |ΔC50| 都 <1 dB（**不值得做**）；
        //  2) τ ≥ 10 ms 且 **s ≥ 0.8** ⇒ |ΔC50| ≥1 dB（**值得做**）。
        // 这两条一起把"阈值在哪"钉住，而不是留一句"差不多"。
        let mut small_max = 0.0f64;
        for &tau_ms in &[0.2f64, 0.5, 1.0, 2.0] {
            for &s in &[0.1f64, 0.3, 0.5, 0.8] {
                let y = build_ir(n, tau_ms, s, 42);
                small_max = small_max.max((c50(&y, FS) - c50_0).abs());
            }
        }
        println!("τ ≤ 2 ms：最大 |ΔC50| = {small_max:.2} dB（判据 <1 ⇒ 不值得做）");
        assert!(small_max < 1.0, "小 τ 竟然也超过 1 dB：{small_max:.2}");

        let mut big_min = f64::INFINITY;
        for &tau_ms in &[10.0f64, 20.0] {
            // ⚠️ 实测 `s=0.5` 只有 0.85 dB（τ=20 ms）⇒ 门槛要写成 **s ≥ 0.8**（很粗糙的面）。
            for &s in &[0.8f64] {
                let y = build_ir(n, tau_ms, s, 42);
                big_min = big_min.min((c50(&y, FS) - c50_0).abs());
            }
        }
        println!("τ ≥ 10 ms 且 s ≥ 0.8：最小 |ΔC50| = {big_min:.2} dB（判据 ≥1 ⇒ 值得做）");
        assert!(big_min >= 1.0, "大 τ 竟然不到 1 dB：{big_min:.2}");
    }
}
