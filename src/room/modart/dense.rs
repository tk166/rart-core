//! 稠密特征分解（LAPACK `dgeev_`，链接系统 Accelerate）。
//!
//! # 用途
//!
//! 1. **小问题的生产求解器**（`N ≤ ~500`）
//! 2. **`ArpackSolver` 的对照真值** —— 两者算同一个矩阵，极点必须一致
//!    （`[实测]` 见 `tests/poles_agree.rs`）
//!
//! # 为什么用 `dgeev_` 而不是 `dsyev_`
//!
//! 状态转移矩阵 `A` **不是对称的**（ART 的可见性是单向的，REF01 §0.2 结论 3 的
//! 那个坑：法向反了等于每个面都背对房间）。对称求解器会给出错误结果。
//!
//! # `dgeev_` 的调用契约（LAPACK 3.x）
//!
//! ```text
//! dgeev(jobvl, jobvr, n, a, lda, wr, wi, vl, ldvl, vr, ldvr, work, lwork, info)
//! ```
//!
//! - `a` 是 **列优先**，会被覆盖
//! - 特征值以 `(wr[i], wi[i])` 成对返回；共轭对 `wi[i+1] = -wi[i]`，此时
//!   `vr[:,i]` 与 `vr[:,i+1]` 一起编码复向量的实部/虚部
//! - `jobvl` 必须传 `'V'`（我们要左特征向量），这是 MoD-ART 的必需项
//! - `lwork = -1` 时是 workspace 查询

use super::num_complex::Complex64;
use super::{PoleSet, PoleSolver};
use crate::Result;
use crate::bundle::Csr;

extern "C" {
    fn dgeev_(
        jobvl: *const u8,
        jobvr: *const u8,
        n: *const i32,
        a: *mut f64,
        lda: *const i32,
        wr: *mut f64,
        wi: *mut f64,
        vl: *mut f64,
        ldvl: *const i32,
        vr: *mut f64,
        ldvr: *const i32,
        work: *mut f64,
        lwork: *const i32,
        info: *mut i32,
        jobvl_len: usize,
        jobvr_len: usize,
    );
}

/// 稠密求解器。
///
/// `max_n` 是安全上限：`dgeev` 是 O(n³) 且要 n² 个 f64（每侧两个矩阵 ⇒ 4n²），
/// 1000 阶就要 32 MB 且几秒。超过就应改用 ARPACK。
pub struct DenseSolver {
    pub max_n: usize,
    /// 分解用的能量采样率（只影响特征向量标定，与 raves 的 `echogram_sample_rate` 对齐）
    pub sample_rate: f64,
}

impl Default for DenseSolver {
    fn default() -> Self { Self { max_n: 1000, sample_rate: 5000.0 } }
}

impl PoleSolver for DenseSolver {
    fn solve(&self, ssm: &Csr, k: usize, _sigma: f64) -> Result<PoleSet> {
        ssm.validate()?;
        let n = ssm.rows;
        if n == 0 || ssm.cols != n {
            return Err(format!("需要方阵，实际 {}×{}", ssm.rows, ssm.cols));
        }
        if n > self.max_n {
            return Err(format!(
                "DenseSolver 上限 {} 阶，实际 {n}；请用 ArpackSolver",
                self.max_n
            ));
        }
        if k == 0 {
            return Err("k 必须 > 0".into());
        }

        // CSR → 列优先稠密
        let mut a = vec![0.0f64; n * n];
        for r in 0..n {
            for p in ssm.indptr[r] as usize..ssm.indptr[r + 1] as usize {
                let c = ssm.indices[p] as usize;
                a[c * n + r] = ssm.data[p] as f64; // 列优先：A[c][r]
            }
        }

        let mut wr = vec![0.0f64; n];
        let mut wi = vec![0.0f64; n];
        let mut vl = vec![0.0f64; n * n];
        let mut vr = vec![0.0f64; n * n];
        let (ni, lda, ldv) = (n as i32, n as i32, n as i32);
        let job = b'V';

        // workspace 查询
        let mut info = 0i32;
        let mut wkopt = 0.0f64;
        let lwork_q = -1i32;
        unsafe {
            dgeev_(&job, &job, &ni, a.as_mut_ptr(), &lda,
                   wr.as_mut_ptr(), wi.as_mut_ptr(),
                   vl.as_mut_ptr(), &ldv, vr.as_mut_ptr(), &ldv,
                   &mut wkopt, &lwork_q, &mut info, 1, 1);
        }
        if info != 0 {
            return Err(format!("dgeev workspace 查询失败，info = {info}"));
        }
        let lwork = (wkopt as i32).max(1);
        let mut work = vec![0.0f64; lwork as usize];

        // ⚠️ dgeev 会覆盖 a，所以上面的 a 只能用于这一次调用
        unsafe {
            dgeev_(&job, &job, &ni, a.as_mut_ptr(), &lda,
                   wr.as_mut_ptr(), wi.as_mut_ptr(),
                   vl.as_mut_ptr(), &ldv, vr.as_mut_ptr(), &ldv,
                   work.as_mut_ptr(), &lwork, &mut info, 1, 1);
        }
        if info < 0 {
            return Err(format!("dgeev 参数 {} 非法", -info));
        }
        if info > 0 {
            return Err(format!(
                "dgeev 未收敛：{info} 个特征值没算出来（QR 迭代失败）"
            ));
        }

        // 组装：只保留**正实数**极点（与 ArpackSolver 默认 PoleRetain::RealPositive 口径一致）
        let mut pairs: Vec<(f64, Vec<Complex64>, Vec<Complex64>)> = Vec::new();
        let mut i = 0usize;
        while i < n {
            if wi[i].abs() < 1e-7 {
                // 正实极点
                let lam = wr[i];
                if lam > 0.0 {
                    let v: Vec<Complex64> = (0..n)
                        .map(|r| Complex64::new(vr[i * n + r], 0.0)).collect();
                    let w: Vec<Complex64> = (0..n)
                        .map(|r| Complex64::new(vl[i * n + r], 0.0)).collect();
                    pairs.push((lam, v, w));
                }
                i += 1;
            } else {
                // 共轭对：跳过（要复极点的话得另外表达，RAC 当前不支持）
                i += 2;
            }
        }

        // 按 |λ| 降序（= T60 降序），按调用方请求的 k 截断
        pairs.sort_by(|a, b| b.0.abs().total_cmp(&a.0.abs()));
        pairs.truncate(k);

        let mut set = PoleSet::default();
        for (lam, mut v, mut w) in pairs {
            // 标定：与 raves 的 `decomposition.py:443-459` 逐式一致（三步）。
            // ① cal = wᵀv   ② cal /= sample_rate   ③ 按 sqrt 拆分到两侧
            // ⚠️ 漏掉 ② 会让残差量级差约 fs 倍（实测 5000×）⇒ RAC 输出为零。
            let dot: f64 = w.iter().zip(&v).map(|(a, b)| a.re * b.re).sum();
            let cal = dot / self.sample_rate;
            if cal.abs() > 1e-30 {
                let sr = cal.abs().sqrt();
                let sign = if cal < 0.0 { -1.0 } else { 1.0 };
                for x in v.iter_mut() { x.re /= sign * sr }
                for x in w.iter_mut() { x.re /= sr }
            }
            set.right.push((Complex64::new(lam, 0.0), v));
            set.left.push((Complex64::new(lam, 0.0), w));
        }
        if set.right.is_empty() {
            return Err("没有任何实极点（矩阵的特征值全为复共轭对）".into());
        }
        Ok(set)
    }
}
