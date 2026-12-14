//! 从状态空间特征向量提取 RAVES 残差（raves 的 `V_hat` / `W_hat`）。
//!
//! # 为什么需要这一步
//!
//! 极点的**特征向量**是状态空间（`M = Σmᵢ` 阶）上的长度 `M` 向量，
//! 而 RAC 的 `RACInitMoDART` 要的是**每条路径一个分量**（长度 `N`）。
//! 中间要做五件事，每一步都是 raves 实测确认的（`compute_MoDART.py:266-296`）：
//!
//! | # | 操作 | 为什么 |
//! |---|---|---|
//! | 1 | 取切片 `[M−2N, M−N)` | 只有这一段是「每条延迟线的**最后样本**」|
//! | 2 | `V_hat = kernel · V` | 检测端要先应用反射（散射）|
//! | 3 | 统一符号 | 让向量多数分量为正（否则相位翻转）|
//! | 4 | `V_hat /= path_etendues` | 功率 → 辐射度（路径 etendue = `G·L`）|
//! | 5 | `× 4π` | 探测器从「和为 1」换算到「和为 4π」的立体角 |
//!
//! 少任何一步，RAC 拿到的都是**量纲不对**的残差 —— 声音会出，但能量量级错。
//!
//! # ⚠️ 第 4 步依赖 `path_etendues`
//!
//! raves 用 `compute_ART` 算出的 `path_etendues.csv`。
//! 我们自己算 ART 时 `Kernels::path_etendues` 目前是 0（见 `art/integrate.rs`），
//! ⇒ [`ResidueOpts::etendues`] 必须由调用方提供，否则返回 `Err`。

use super::num_complex::Complex64;
use super::PoleSet;
use crate::Result;
use crate::bundle::Csr;

/// 残差提取参数。
pub struct ResidueOpts<'a> {
    /// 反射核（`ART_kernel_band_*.mtx`），`N × N`
    pub kernel: &'a Csr,
    /// 每条路径的 etendue（`G·L`），长度 `N`。**必须全部 > 0**
    pub etendues: &'a [f32],
    /// ART 的体路径数 `N`
    pub num_paths: usize,
}

/// 一个模态的 RAVES 残差。
#[derive(Debug, Clone)]
pub struct Residues {
    /// 检测端（raves 的 `V_hat`）→ RAC 的 `rightEigenvectors`
    pub right: Vec<f64>,
    /// 注入端（raves 的 `W_hat`）→ RAC 的 `leftEigenvectors`
    pub left: Vec<f64>,
}

/// 从一组极点提取残差。
///
/// `state_size` 是状态空间阶数 `M`（= `Σ mᵢ`）。
pub fn extract(set: &PoleSet, opts: &ResidueOpts, state_size: usize) -> Result<Vec<Residues>> {
    let n = opts.num_paths;
    if opts.etendues.len() != n {
        return Err(format!("etendues 长度 {} ≠ num_paths {n}", opts.etendues.len()));
    }
    if let Some((i, _)) = opts.etendues.iter().enumerate().find(|(_, &e)| e <= 0.0) {
        return Err(format!(
            "etendues[{i}] ≤ 0：第 4 步「功率→辐射度」要除以它，不能是 0。\n\
             若用自研 ART 积分，需先填 `Kernels::path_etendues`"
        ));
    }
    if state_size < 2 * n {
        return Err(format!("状态空间阶数 {state_size} < 2N = {}，无法切片", 2 * n));
    }

    // ① 切片：只有 [M-2N, M-N) 是「每条延迟线的最后样本」
    let (lo, hi) = (state_size - 2 * n, state_size - n);
    let mut out = Vec::with_capacity(set.right.len());
    for i in 0..set.right.len() {
        let vr = &set.right[i].1;
        let wl = &set.left[i].1;
        if vr.len() != state_size || wl.len() != state_size {
            return Err(format!(
                "第 {i} 个模态的向量长度 ({}, {}) ≠ 状态空间阶数 {state_size}",
                vr.len(), wl.len()
            ));
        }
        let v_slice: Vec<f64> = vr[lo..hi].iter().map(|c| c.re).collect();
        let w_slice: Vec<f64> = wl[lo..hi].iter().map(|c| c.re).collect();

        // ② V_hat = kernel · V
        let mut v_hat = vec![0.0f64; n];
        for r in 0..n {
            let mut acc = 0.0f64;
            for p in opts.kernel.indptr[r] as usize..opts.kernel.indptr[r + 1] as usize {
                acc += opts.kernel.data[p] as f64 * v_slice[opts.kernel.indices[p] as usize];
            }
            v_hat[r] = acc;
        }
        let mut w_hat = w_slice;

        // ③ 统一符号（用 V_hat 的均值符号）
        let mean = v_hat.iter().sum::<f64>() / n as f64;
        if mean < 0.0 {
            for x in v_hat.iter_mut() { *x = -*x }
            for x in w_hat.iter_mut() { *x = -*x }
        }

        // ④ 功率 → 辐射度
        for r in 0..n {
            v_hat[r] /= opts.etendues[r] as f64;
        }

        // ⑤ 立体角归一（和为 4π 而非 1）
        let four_pi = 4.0 * std::f64::consts::PI;
        for x in v_hat.iter_mut() { *x *= four_pi }
        for x in w_hat.iter_mut() { *x *= four_pi }

        out.push(Residues { right: v_hat, left: w_hat });
    }
    Ok(out)
}

/// 把残差与 T60 组装成 `crate::bundle::Poles`（可直接喂 RAC）。
pub fn to_poles(
    set: &PoleSet,
    res: &[Residues],
    bands: &[u32],
    energy_fs: f64,
) -> Result<crate::bundle::Poles> {
    if bands.len() != set.right.len() || res.len() != set.right.len() {
        return Err(format!(
            "长度不一致：模态 {} / 残差 {} / 频段 {}",
            set.right.len(), res.len(), bands.len()
        ));
    }
    let mut modes = Vec::with_capacity(set.right.len());
    for i in 0..set.right.len() {
        let lam: Complex64 = set.right[i].0;
        let t60 = super::poles_t60(lam.re, energy_fs)?;
        modes.push(crate::bundle::Mode {
            band: bands[i],
            t60,
            left: res[i].left.clone(),
            right: res[i].right.clone(),
        });
    }
    modes.sort_by(|a, b| b.t60.total_cmp(&a.t60));
    let mut per_band: std::collections::BTreeMap<u32, usize> = Default::default();
    for m in &modes { *per_band.entry(m.band).or_insert(0) += 1 }
    Ok(crate::bundle::Poles { modes, modes_per_band: per_band,
                                band_summary: Vec::new(), paths: None })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kernel(n: usize) -> Csr {
        let mut indptr = vec![0u32];
        let mut indices = Vec::new();
        let mut data = Vec::new();
        for i in 0..n {
            for j in 0..n {
                if i == j || (i + 1) % n == j {
                    indices.push(j as u32);
                    data.push(0.5f32);
                }
            }
            indptr.push(indices.len() as u32);
        }
        Csr { rows: n, cols: n, indptr, indices, data }
    }

    /// 状态空间阶数不足时必须报错（切片会越界）。
    #[test]
    fn too_small_state_is_rejected() {
        let mut set = PoleSet::default();
        set.right.push((Complex64::new(0.9, 0.0), vec![Complex64::default(); 5]));
        set.left.push((Complex64::new(0.9, 0.0), vec![Complex64::default(); 5]));
        let k = kernel(3);
        let e = vec![1.0f32; 3];
        let o = ResidueOpts { kernel: &k, etendues: &e, num_paths: 3 };
        let err = extract(&set, &o, 5).unwrap_err();
        assert!(err.contains("2N"), "{err}");
    }

    /// etendue 为 0 必须报错（第 4 步要除它）。
    #[test]
    fn zero_etendue_is_rejected() {
        let mut set = PoleSet::default();
        set.right.push((Complex64::new(0.9, 0.0), vec![Complex64::default(); 12]));
        set.left.push((Complex64::new(0.9, 0.0), vec![Complex64::default(); 12]));
        let k = kernel(3);
        let e = vec![1.0f32, 0.0, 1.0];
        let o = ResidueOpts { kernel: &k, etendues: &e, num_paths: 3 };
        let err = extract(&set, &o, 12).unwrap_err();
        assert!(err.contains("etendues[1]"), "{err}");
    }

    /// 切片必须取 `[M-2N, M-N)`，不是 `[0, N)`。
    ///
    /// 用「只有中间段非零」的向量验证，避免切片位置写错还"看起来对"。
    #[test]
    fn slice_is_taken_from_the_right_place() {
        let n = 2;
        let m = 10; // M = 10 ≥ 2N = 4
        // 只在 [M-2N, M-N) = [6,8) 上放 1.0，其余为 0
        let mut v = vec![Complex64::default(); m];
        v[6] = Complex64::new(1.0, 0.0);
        v[7] = Complex64::new(2.0, 0.0);
        let mut set = PoleSet::default();
        set.right.push((Complex64::new(0.9, 0.0), v.clone()));
        set.left.push((Complex64::new(0.9, 0.0), v));
        // 单位核 ⇒ V_hat = V
        let k = {
            let mut indptr = vec![0u32];
            let mut indices = Vec::new();
            let mut data = Vec::new();
            for i in 0..n { indices.push(i as u32); data.push(1.0f32); indptr.push(indices.len() as u32) }
            Csr { rows: n, cols: n, indptr, indices, data }
        };
        let e = vec![1.0f32; n];
        let o = ResidueOpts { kernel: &k, etendues: &e, num_paths: n };
        let r = extract(&set, &o, m).unwrap();
        let four_pi = 4.0 * std::f64::consts::PI;
        assert!((r[0].left[0] - 1.0 * four_pi).abs() < 1e-9, "left[0]={}", r[0].left[0]);
        assert!((r[0].left[1] - 2.0 * four_pi).abs() < 1e-9);
        assert!((r[0].right[0] - 1.0 * four_pi).abs() < 1e-9);
    }

    /// 第 4 步必须真的除以 etendue。
    #[test]
    fn etendue_division_is_applied() {
        let n = 1;
        let m = 4;
        let mut v = vec![Complex64::default(); m];
        v[m - 2] = Complex64::new(3.0, 0.0);
        let mut set = PoleSet::default();
        set.right.push((Complex64::new(0.9, 0.0), v.clone()));
        set.left.push((Complex64::new(0.9, 0.0), v));
        let mut indptr = vec![0u32];
        let mut indices = Vec::new();
        let mut data = Vec::new();
        for i in 0..n { indices.push(i as u32); data.push(1.0f32); indptr.push(indices.len() as u32) }
        let k = Csr { rows: n, cols: n, indptr, indices, data };
        let e = vec![2.0f32];
        let o = ResidueOpts { kernel: &k, etendues: &e, num_paths: n };
        let r = extract(&set, &o, m).unwrap();
        let want = 3.0 / 2.0 * 4.0 * std::f64::consts::PI;
        assert!((r[0].right[0] - want).abs() < 1e-9, "右={} 期望={want}", r[0].right[0]);
    }

    /// 符号统一：整体为负时全部翻正。
    #[test]
    fn sign_is_normalized_to_positive_mean() {
        let n = 1;
        let m = 4;
        let mut v = vec![Complex64::default(); m];
        v[m - 2] = Complex64::new(-5.0, 0.0);
        let mut set = PoleSet::default();
        set.right.push((Complex64::new(0.9, 0.0), v.clone()));
        set.left.push((Complex64::new(0.9, 0.0), v));
        let mut indptr = vec![0u32];
        let mut indices = Vec::new();
        let mut data = Vec::new();
        for i in 0..n { indices.push(i as u32); data.push(1.0f32); indptr.push(indices.len() as u32) }
        let k = Csr { rows: n, cols: n, indptr, indices, data };
        let e = vec![1.0f32];
        let o = ResidueOpts { kernel: &k, etendues: &e, num_paths: n };
        let r = extract(&set, &o, m).unwrap();
        assert!(r[0].right[0] > 0.0, "符号未统一：{}", r[0].right[0]);
        assert!(r[0].left[0] > 0.0);
    }
}
