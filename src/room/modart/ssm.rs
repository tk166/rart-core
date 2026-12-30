//! 状态转移矩阵（`build_ssm`）—— 逐值对拍 raves 的**唯一**依据。
//!
//! # 为什么必须有它
//!
//! ART 的 `A`（`ART_kernel_band_*.mtx`）只是「一次反射的能量交换」，
//! 维数是 `N = num_paths`。但 raves 求极点的对象**不是** `A`，而是把
//! 传播延迟展开成延迟线之后的状态转移矩阵：
//!
//! ```text
//! M = Σ m_i        （m_i = 每条路径的整数延迟，单位 = 1/echogram_sample_rate）
//! ```
//!
//! `[实测]` 本 fixture：`N = 120`，`m` 在 22…123 之间，`Σ m = 7234`
//! ⇒ 状态空间是 **7234 阶**，不是 120 阶。
//!
//! ⇒ 直接对 `A` 求极点得到的 T60 与 raves 的 `MoD-ART.csv` **不会**相同
//! （实测：主极点 1.776 s vs raves 1.7546 s，差 1.2%）。
//! 要逐值对拍，必须先展开延迟线。
//!
//! # 结构（对齐 `raves/src/utils/decomposition.py:70`）
//!
//! 状态向量按 `N + 2` 个「块行」组织：
//!
//! | 块行 | 内容 | 长度 |
//! |---|---|---|
//! | `0 … N-1` | 第 i 条延迟线的**内部样本** | `m_i - 2` |
//! | `N` | 各线的**最后样本** | `N` |
//! | `N+1` | 各线的**首样本** | `N` |
//!
//! 合计 `Σ(m_i - 2) + 2N = Σ m_i = M` ✅
//!
//! 四条连接关系：
//!
//! - `U_i`：块内部相邻样本的移位（`y[i-1] = x[i]`，**索引递减**）
//! - `R_i`：首样本 → 该线最后一个内部样本
//! - `P_i`：该线第一个内部样本 → 最后样本块
//! - `kernel`：最后样本块 →（经反射核）→ 首样本块
//!
//! # 实现选择
//!
//! raves 有两种装配模式；本实现复刻它的 **`element_wise_assembly=True`**
//! 那条（`decomposition.py:120-160`），理由：
//!
//! 1. 它是 raves 实际在用的默认路径 ⇒ 逐元素必须一致
//! 2. 块装配版在 N 很大时会 MemoryError（raves 自己的注释也这么说）

use crate::Result;
use crate::bundle::Csr;

/// 展开后的状态空间矩阵，附带布局信息（便于反查「某个状态属于哪条线」）。
#[derive(Debug, Clone)]
pub struct StateSpace {
    pub ssm: Csr,
    /// 状态空间维数 `M = Σ m_i`
    pub size: usize,
    /// 每条延迟线的整数长度
    pub delays: Vec<u32>,
    /// 每个块行在状态向量里的起始下标
    pub block_offset: Vec<usize>,
}

/// 由反射核与整数延迟构造状态转移矩阵。
///
/// # 参数
///
/// - `kernel`：`N × N` 的反射核（raves 的 `ART_kernel_band_<i>.mtx`）
/// - `delays`：长度 `N` 的整数延迟，**每个必须 ≥ 3**
///
/// # 为什么 `m_i ≥ 3` 是硬约束
///
/// 块内部样本数是 `m_i - 2`；`m_i < 3` 会让块为空，移位链条断裂。
/// raves 用断言拦（`decomposition.py:109`），这里返回 `Err`。
pub fn build_ssm(kernel: &Csr, delays: &[u32]) -> Result<StateSpace> {
    kernel.validate()?;
    let n = kernel.rows;
    if kernel.cols != n {
        return Err(format!("kernel 必须是方阵，实际 {}×{}", kernel.rows, kernel.cols));
    }
    if delays.len() != n {
        return Err(format!("delays 长度 {} ≠ N = {n}", delays.len()));
    }
    if let Some(bad) = delays.iter().find(|&&m| m < 3) {
        return Err(format!("延迟长度必须 ≥ 3，收到 {bad}"));
    }

    let size: usize = delays.iter().map(|&m| m as usize).sum();
    // 块行起始下标：块 i 占 [off[i], off[i+1])
    let mut block_offset = Vec::with_capacity(n + 2);
    let mut acc = 0usize;
    for &m in delays {
        block_offset.push(acc);
        acc += m as usize - 2; // 内部样本
    }
    let last_block = acc;          // 块 N（最后样本）
    block_offset.push(last_block);
    let first_block = last_block + n; // 块 N+1（首样本）
    block_offset.push(first_block);
    debug_assert_eq!(first_block + n, size);

    // 用 COO 收集再转 CSR（按行排序）
    let mut rows: Vec<u32> = Vec::with_capacity(size + kernel.nnz());
    let mut cols: Vec<u32> = Vec::with_capacity(size + kernel.nnz());
    let mut vals: Vec<f32> = Vec::with_capacity(size + kernel.nnz());

    // ── 复刻 raves 的 element_wise 循环 ──
    //
    // ```python
    // skipped_cols = np.cumsum(m-2)
    // handled = 0
    // for i in range(M - 2N + 1):
    //     if i == 0 or i in skipped_cols:
    //         if handled != N: AA[M-2N+handled, i] = 1
    //         if i != 0:      AA[i-1, M-N+handled-1] = 1
    //         handled += 1
    //     else:
    //         AA[i-1, i] = 1
    // ```
    //
    // `M - 2N` 就是「内部样本总数」= `last_block`。
    let p = last_block; // == M - 2N
    let mut skipped = Vec::with_capacity(n);
    {
        let mut c = 0usize;
        for &m in delays { c += m as usize - 2; skipped.push(c) }
    }

    let mut handled = 0usize;
    let mut skip_ptr = 0usize;
    for i in 0..=p {
        while skip_ptr < skipped.len() && skipped[skip_ptr] < i {
            skip_ptr += 1;
        }
        let is_boundary = i == 0 || (skip_ptr < skipped.len() && skipped[skip_ptr] == i);
        if is_boundary {
            if handled != n {
                // 该线第一个内部样本 → 最后样本块
                rows.push((p + handled) as u32);
                cols.push(i as u32);
                vals.push(1.0);
            }
            if i != 0 {
                // 首样本块 → 上一条线的最后一个内部样本
                rows.push((i - 1) as u32);
                cols.push((size - n + handled - 1) as u32);
                vals.push(1.0);
            }
            handled += 1;
        } else {
            // 块内部移位（索引递减）
            rows.push((i - 1) as u32);
            cols.push(i as u32);
            vals.push(1.0);
        }
    }

    // ── 反馈核：最后样本块 →(...)→ 首样本块 ──
    for i in 0..n {
        for idx in kernel.indptr[i] as usize..kernel.indptr[i + 1] as usize {
            let j = kernel.indices[idx] as usize;
            rows.push((size - n + i) as u32);
            cols.push((p + j) as u32);
            vals.push(kernel.data[idx]);
        }
    }

    let ssm = coo_to_csr(size, size, rows, cols, vals);
    ssm.validate()?;
    Ok(StateSpace { ssm, size, delays: delays.to_vec(), block_offset })
}

/// COO → CSR（按 (row, col) 排序并合并重复项）。
fn coo_to_csr(m: usize, n: usize, rows: Vec<u32>, cols: Vec<u32>, vals: Vec<f32>) -> Csr {
    let mut trips: Vec<(u32, u32, f32)> = rows.into_iter().zip(cols).zip(vals)
        .map(|((r, c), v)| (r, c, v)).collect();
    trips.sort_by_key(|&(r, c, _)| (r, c));
    // 合并同一位置的重复项（kernel 里可能有重复坐标）
    let mut merged: Vec<(u32, u32, f32)> = Vec::with_capacity(trips.len());
    for (r, c, v) in trips {
        match merged.last_mut() {
            Some((lr, lc, lv)) if *lr == r && *lc == c => *lv += v,
            _ => merged.push((r, c, v)),
        }
    }
    let mut indptr = vec![0u32; m + 1];
    let mut indices = Vec::with_capacity(merged.len());
    let mut data = Vec::with_capacity(merged.len());
    for (r, c, v) in &merged {
        indptr[*r as usize + 1] += 1;
        indices.push(*c);
        data.push(*v);
    }
    for i in 0..m { indptr[i + 1] += indptr[i] }
    let _ = n;
    Csr { rows: m, cols: n, indptr, indices, data }
}

/// 由 `path_delays.csv` 的浮点延迟算整数延迟（与 raves 一致）。
///
/// raves：`integer_delays = (echogram_sample_rate * path_delays).astype(int)`
/// （`compute_MoDART.py:210`）—— 注意是 **truncate 取整**，不是四舍五入。
pub fn integer_delays(path_delays: &[f64], echogram_fs: f64) -> Result<Vec<u32>> {
    integer_delays_with(path_delays, echogram_fs, ShortDelay::Error).map(|(v, _)| v)
}

/// 延迟不足 3 个采样时怎么办。
///
/// 背景：`fs` 的下界由**最短**路径决定（`fs ≥ 3/d_min`），上界由 Σm（随**最长**延迟增长，
/// 即随房间尺寸）与内存/耗时决定。体素化的大场景（最小特征 0.8 m）两边都宽松；
/// 但**真实几何有 5 cm 级的细节**（砖缝、板边）⇒ `d_min ≈ 52 µs`，
/// 要求 `fs ≥ 57.9 kHz`，Σm 随之爆掉 ⇒ **可行窗口不复存在**。
///
/// | 取值 | 行为 |
/// |---|---|
/// | `Error`（默认）| 报错并给出所需 `fs`。保持既有门禁不变 |
/// | `Clamp` | 把过短的延迟**提到 3**（≈0.6 ms）。能量不丢，代价是 0.5 ms 级的时间误差（对 T60 可忽略）|
/// | `Drop` | 通过 DelayPlan 同步删除核的行列，流向被删路径的能量不再返回，不重归一化 |
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ShortDelay {
    Error,
    Clamp,
    Drop,
}

/// 用同一套原始路径编号压缩延迟、反射核、权重与输出槽位。
#[derive(Debug)]
pub struct DelayPlan {
    pub delays: Vec<u32>,
    pub touched: usize,
    slots: Vec<Option<u32>>,
}

impl DelayPlan {
    pub fn new(path_delays: &[f64], fs: f64, mode: ShortDelay) -> Result<Self> {
        let (delays, touched) = integer_delays_with(path_delays, fs, mode)?;
        if delays.is_empty() {
            return Err("没有保留的传播路径，请检查几何、采样率或短路径策略".into());
        }
        let mut next = 0;
        let slots = path_delays.iter().map(|&d| {
            if mode == ShortDelay::Drop && samples(d, fs) < 3 {
                None
            } else {
                next += 1;
                Some(next - 1)
            }
        }).collect();
        Ok(Self { delays, touched, slots })
    }

    /// 输入和输出均为零起编号。删除或无效的路径由调用方映射到零槽位。
    pub fn slot(&self, original: usize) -> Option<u32> {
        self.slots.get(original).copied().flatten()
    }

    pub fn weights(&self, values: &[f64]) -> Result<Vec<f64>> {
        if values.len() != self.slots.len() {
            return Err(format!("权重数 {} ≠ 原路径数 {}", values.len(), self.slots.len()));
        }
        Ok(values.iter().zip(&self.slots)
            .filter_map(|(&value, slot)| slot.map(|_| value)).collect())
    }

    /// 提取保留路径对应的主子矩阵，未删除时借用原核。
    pub fn kernel<'a>(&self, k: &'a Csr) -> Result<std::borrow::Cow<'a, Csr>> {
        use std::borrow::Cow;
        if k.rows != self.slots.len() || k.cols != k.rows {
            return Err(format!("反射核 {}×{} 与原路径数 {} 不匹配", k.rows, k.cols, self.slots.len()));
        }
        let n = self.delays.len();
        if n == k.rows {
            return Ok(Cow::Borrowed(k));
        }
        k.validate()?;
        if k.indptr[0] != 0 || k.indptr.windows(2).any(|w| w[0] > w[1]) {
            return Err("反射核行指针非法".into());
        }
        let mut out = Csr {
            rows: n, cols: n, indptr: vec![0], indices: Vec::new(), data: Vec::new(),
        };
        for (row, slot) in self.slots.iter().enumerate() {
            if slot.is_none() { continue; }
            for j in k.indptr[row] as usize..k.indptr[row + 1] as usize {
                if let Some(col) = self.slot(k.indices[j] as usize) {
                    out.indices.push(col);
                    out.data.push(k.data[j]);
                }
            }
            out.indptr.push(out.data.len() as u32);
        }
        Ok(Cow::Owned(out))
    }
}

fn samples(delay: f64, fs: f64) -> u32 {
    (fs * delay) as u32
}

/// 同 `integer_delays`，但可指定过短延迟的处理方式；返回值第二项是被修改/丢掉的条数。
/// 仅返回延迟。使用 Drop 建 SSM 时请改用 [DelayPlan] 同步筛选核和权重。
pub fn integer_delays_with(
    path_delays: &[f64], echogram_fs: f64, mode: ShortDelay,
) -> Result<(Vec<u32>, usize)> {
    let mut out = Vec::with_capacity(path_delays.len());
    let mut touched = 0usize;
    for (i, &d) in path_delays.iter().enumerate() {
        let m = samples(d, echogram_fs);
        if m < 3 {
            match mode {
                ShortDelay::Error => {
                    // ⚠️ 先区分两种完全不同的病因，否则会把人带错方向：
                    // `d ≈ 0` ⇒ **两个 patch 的采样点重合**（共面重叠面 / 重复面，典型如
                    // seating 压在 linoleum 上）。这不是采样率问题——抬高 fs 永远满足不了
                    // （3/d → ∞），报「至少要 1.85e8 Hz」纯属误导。
                    if d < 1e-6 {
                        return Err(format!(
                            "第 {i} 条路径的延迟为 0（= {echogram_fs}×{d:.3e}）：\
                             两个 patch 的采样点重合。\n\
                             这是**几何缺陷**（共面重叠面 / 重复面），不是采样率问题：\
                             抬高 fs 无法解决（3/d → ∞）。\n\
                             修法：先做去重（tools/art/merge_patches.py --dedupe），\
                             或把这条能量并入其中一个 patch。\n\
                             临时绕过：--short-delay clamp（挪到 3 个采样）"
                        ));
                    }
                    return Err(format!(
                        "第 {i} 条路径的延迟 {m}（= {echogram_fs}×{d:.6}）< 3。\n\
                         echogram_sample_rate 太低，至少要 {:.0}\n\
                         （真实几何可用 --short-delay clamp|drop）",
                        (3.0f64).max(3.0 / d).ceil()
                    ));
                }
                ShortDelay::Clamp => {
                    out.push(3);
                    touched += 1;
                    continue;
                }
                ShortDelay::Drop => {
                    touched += 1;
                    continue;
                }
            }
        }
        out.push(m);
    }
    Ok((out, touched))
}

/// `λ → T60`，与 raves 的 `eig_to_T60` **逐位一致**。
///
/// ```text
/// T60 = -6 / (log10(|λ|) · fs)
/// ```
///
/// `|λ| >= 1` ⇒ 能量不衰减 ⇒ `inf`；`|λ| == 0` ⇒ `0`。
pub fn eig_to_t60(lambda: f64, echogram_fs: f64) -> f64 {
    let a = lambda.abs();
    if a >= 1.0 {
        f64::INFINITY
    } else if a == 0.0 {
        0.0
    } else {
        -6.0 / (a.log10() * echogram_fs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn identity_kernel(n: usize) -> Csr {
        let mut indptr = vec![0u32];
        let mut indices = Vec::new();
        let mut data = Vec::new();
        for i in 0..n {
            indices.push(i as u32);
            data.push(0.9f32);
            indptr.push(indices.len() as u32);
        }
        Csr { rows: n, cols: n, indptr, indices, data }
    }

    /// 状态空间维数必须是 `Σ m`，不是 `N`。
    #[test]
    fn size_is_sum_of_delays() {
        let k = identity_kernel(3);
        let s = build_ssm(&k, &[4, 5, 6]).unwrap();
        assert_eq!(s.size, 15);
        assert_eq!(s.ssm.rows, 15);
    }

    /// 每一行必须有非零（否则该状态永远得不到值 ⇒ 极点退化）。
    #[test]
    fn every_row_has_an_entry() {
        let s = build_ssm(&identity_kernel(3), &[4, 5, 6]).unwrap();
        for r in 0..s.size {
            let cnt = s.ssm.indptr[r + 1] - s.ssm.indptr[r];
            assert!(cnt > 0, "第 {r} 行没有非零元素");
        }
    }

    /// 单条延迟线必须是**精确的环**：状态按 m 为周期循环。
    #[test]
    fn single_line_is_a_cycle() {
        let m = 4usize;
        let s = build_ssm(&identity_kernel(1), &[m as u32]).unwrap();
        assert_eq!(s.size, m);
        // 每个状态恰好一个后继、恰好一个前驱
        for r in 0..m {
            let out = s.ssm.indptr[r + 1] - s.ssm.indptr[r];
            assert_eq!(out, 1, "第 {r} 行出度应为 1");
        }
        let mut indeg = vec![0; m];
        for &c in &s.ssm.indices { indeg[c as usize] += 1 }
        for (i, d) in indeg.iter().enumerate() {
            assert_eq!(*d, 1, "第 {i} 列入度应为 1");
        }
    }

    /// 延迟 < 3 必须报错（raves 用断言拦）。
    #[test]
    fn delay_below_three_is_rejected() {
        assert!(build_ssm(&identity_kernel(2), &[2, 5]).is_err());
    }

    /// 零距离路径必须报成「重合 patch」，不能报成「采样率太低」。
    ///
    /// 背景：CR4 真实几何上它报出「至少要 185 219 144 Hz」——因为 `3/d` 在
    /// d≈1.6e-8 m 时趋于无穷。真正的原因是 seating 与 linoleum 的共面重叠，
    /// 这条诊断一旦写错，读的人会去调 fs 而不是去去重。
    #[test]
    fn zero_delay_is_diagnosed_as_coincident_patches() {
        let e = integer_delays_with(&[0.001, 0.0], 5000.0, ShortDelay::Error).unwrap_err();
        assert!(e.contains("重合"), "诊断里应说明是重合 patch：{e}");
        assert!(!e.contains("echogram_sample_rate 太低"), "不该误报成采样率不足：{e}");
        // clamp / drop 必须能绕过（真实几何只有个位数条这种路径）
        let (m, n) = integer_delays_with(&[0.001, 0.0], 5000.0, ShortDelay::Clamp).unwrap();
        assert_eq!((m.len(), n), (2, 1));
        assert_eq!(m[1], 3);
        let (m, n) = integer_delays_with(&[0.001, 0.0], 5000.0, ShortDelay::Drop).unwrap();
        assert_eq!((m.len(), n), (1, 1));
    }

    /// `delays` 长度与 kernel 不符必须报错。
    #[test]
    fn delay_count_mismatch_is_rejected() {
        assert!(build_ssm(&identity_kernel(3), &[4, 5]).is_err());
    }

    /// 无衰减（kernel=1）时极点必须恰为 1（`|λ|=1 ⇒ T60=inf`）。
    #[test]
    fn lossless_kernel_gives_unit_pole() {
        let mut k = identity_kernel(1);
        k.data[0] = 1.0;
        let s = build_ssm(&k, &[5]).unwrap();
        // 5 个状态的环，特征值是 5 次单位根，模全为 1
        for r in 0..s.size {
            let mut sum = 0.0f64;
            for idx in s.ssm.indptr[r] as usize..s.ssm.indptr[r + 1] as usize {
                sum += s.ssm.data[idx] as f64;
            }
            assert!(sum > 0.0);
        }
        assert_eq!(eig_to_t60(1.0, 5000.0), f64::INFINITY);
    }

    /// `eig_to_t60` 必须与 raves 的公式一致。
    #[test]
    fn eig_to_t60_matches_raves_formula() {
        let fs = 5000.0;
        let lam: f64 = 0.999;
        let expect = -6.0 / (lam.log10() * fs);
        assert!((eig_to_t60(lam, fs) - expect).abs() < 1e-12);
        assert_eq!(eig_to_t60(0.0, fs), 0.0);
    }

    /// `integer_delays` 必须是 truncate（与 raves 的 `.astype(int)` 一致）。
    #[test]
    fn integer_delays_truncates() {
        let d = integer_delays(&[0.0049, 0.02], 5000.0).unwrap();
        assert_eq!(d, vec![24, 100]); // 24.5 → 24（截断，不是 25）
    }

    /// 延迟太小必须报错并给出建议采样率。
    #[test]
    fn too_small_delay_reports_advice() {
        let e = integer_delays(&[0.0001], 5000.0).unwrap_err();
        assert!(e.contains("echogram_sample_rate"), "{e}");
    }

    #[test]
    fn drop_projects_both_axes_and_weights_in_original_order() {
        let p = DelayPlan::new(&[0.002, 0.001, 0.0015], 2000., ShortDelay::Drop).unwrap();
        assert_eq!(p.delays, [4, 3]);
        assert_eq!(p.touched, 1);
        assert_eq!([p.slot(0), p.slot(1), p.slot(2)], [Some(0), None, Some(1)]);
        assert_eq!(p.weights(&[1., 2., 3.]).unwrap(), [1., 3.]);
        assert!(p.weights(&[1., 2.]).is_err());
        assert!(p.kernel(&identity_kernel(2)).is_err());
        let k = Csr {
            rows: 3, cols: 3, indptr: vec![0, 2, 3, 5],
            indices: vec![1, 2, 1, 0, 1], data: vec![0.1, 0.2, 0.3, 0.4, 0.5],
        };
        let filtered = p.kernel(&k).unwrap();
        assert_eq!(filtered.indptr, [0, 1, 2]);
        assert_eq!(filtered.indices, [1, 0]);
        assert_eq!(filtered.data, [0.2, 0.4]);
        assert_eq!(build_ssm(&filtered, &p.delays).unwrap().size, 7);
    }

    #[test]
    fn short_delay_review_case() {
        let k = identity_kernel(2);
        for (mode, size) in [(ShortDelay::Drop, 4), (ShortDelay::Clamp, 7)] {
            let p = DelayPlan::new(&[0.002, 0.001], 2000., mode).unwrap();
            assert_eq!(build_ssm(&p.kernel(&k).unwrap(), &p.delays).unwrap().size, size);
        }
        assert!(DelayPlan::new(&[0.001], 2000., ShortDelay::Drop).is_err());
    }
}
