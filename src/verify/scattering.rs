//! 散射的四指标指纹。
//!
//! # 为什么 T60 不够
//!
//! `[实测]` REF01：散射系数从 0 拉到 0.9，**T60 最大只变 3.18%**。
//! 也就是说 T60 对散射几乎不敏感，用它验证散射一定会给出虚假的"通过"。
//!
//! ⇒ 改用回波图（echogram）的**四指标指纹**：
//!
//! | 指标 | 物理含义 | 对散射的敏感度 |
//! |---|---|---|
//! | 早期能量占比 | 直达 + 早期反射占比 | 高（散射把能量推向后）|
//! | 晚期能量占比 | 混响尾占比 | 高 |
//! | 时间重心 | `Σ t·E(t) / Σ E(t)` | 中 |
//! | 时间展布 | 标准差 | 高 |

/// 回波图指纹。
#[derive(Debug, Clone, Default)]
pub struct Fingerprint {
    /// 早期（< `split_s`）能量占比
    pub early_ratio: f64,
    /// 晚期（≥ `split_s`）能量占比
    pub late_ratio: f64,
    /// 时间重心（秒）
    pub centroid_s: f64,
    /// 时间展布（秒，标准差）
    pub spread_s: f64,
}

/// 早期/晚期的分界（秒）。ISO 3382 的惯例是 80 ms。
pub const DEFAULT_SPLIT_S: f64 = 0.080;

/// 从能量包络算四指标。
///
/// `envelope[i]` 是第 `i` 个采样的能量，`fs` 是包络的采样率（**不是音频率**）。
pub fn fingerprint(envelope: &[f64], fs: f64, split_s: f64) -> Fingerprint {
    let total: f64 = envelope.iter().sum();
    if total <= 0.0 {
        return Fingerprint::default();
    }
    let split_idx = ((split_s * fs) as usize).min(envelope.len());
    let early: f64 = envelope[..split_idx].iter().sum();
    let late: f64 = envelope[split_idx..].iter().sum();

    let mut centroid = 0.0;
    let mut second = 0.0;
    for (i, &e) in envelope.iter().enumerate() {
        let t = i as f64 / fs;
        centroid += t * e;
        second += t * t * e;
    }
    centroid /= total;
    let var = (second / total - centroid * centroid).max(0.0);

    Fingerprint {
        early_ratio: early / total,
        late_ratio: late / total,
        centroid_s: centroid,
        spread_s: var.sqrt(),
    }
}

/// 指纹之间的相对差异（用于对拍：同一房间、不同散射，差异必须**显著**）。
pub fn relative_diff(a: &Fingerprint, b: &Fingerprint) -> FingerprintDiff {
    let rel = |x: f64, y: f64| if y.abs() > 1e-12 { (x - y) / y } else { 0.0 };
    FingerprintDiff {
        early_ratio: rel(a.early_ratio, b.early_ratio),
        late_ratio: rel(a.late_ratio, b.late_ratio),
        centroid_s: rel(a.centroid_s, b.centroid_s),
        spread_s: rel(a.spread_s, b.spread_s),
    }
}

#[derive(Debug, Clone)]
pub struct FingerprintDiff {
    pub early_ratio: f64,
    pub late_ratio: f64,
    pub centroid_s: f64,
    pub spread_s: f64,
}

impl FingerprintDiff {
    /// 任一指标的变化超过阈值 ⇒ 认为散射**确实改变**了回波图。
    ///
    /// `[实测]` REF01 的判据：散射 0 → 0.9 时，至少一项应变化 >5%。
    /// 若全部 <5%，说明散射没有进入模型（参数被忽略）。
    pub fn any_significant(&self, threshold: f64) -> bool {
        [self.early_ratio, self.late_ratio, self.centroid_s, self.spread_s]
            .iter().any(|d| d.abs() > threshold)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 能量全在前面 ⇒ 早期占比 1。
    #[test]
    fn all_energy_early() {
        let mut e = vec![0.0; 1000];
        e[0] = 1.0;
        let f = fingerprint(&e, 1000.0, 0.08);
        assert!((f.early_ratio - 1.0).abs() < 1e-9);
        assert!(f.late_ratio.abs() < 1e-9);
    }

    /// 指数衰减的展布必须 > 0，且重心在中间附近。
    #[test]
    fn exponential_decay_has_spread() {
        let fs = 1000.0;
        let e: Vec<f64> = (0..2000).map(|i| (-(i as f64) / 200.0).exp()).collect();
        let f = fingerprint(&e, fs, 0.08);
        assert!(f.spread_s > 0.0);
        assert!(f.centroid_s > 0.05 && f.centroid_s < 1.0);
        assert!((f.early_ratio + f.late_ratio - 1.0).abs() < 1e-9);
    }

    /// 空包络不应 panic。
    #[test]
    fn empty_is_safe() {
        let f = fingerprint(&[], 1000.0, 0.08);
        assert_eq!(f.early_ratio, 0.0);
    }
}
