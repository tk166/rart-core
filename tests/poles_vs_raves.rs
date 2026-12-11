#![cfg(feature = "room")]
//! 用**真实的 raves ART kernel** 验证极点求解，并与 raves 自己算出的 T60 对比。
//!
//! # 这个测试的意义
//!
//! `poles_agree.rs` 只证明 ARPACK 与 LAPACK 在**合成矩阵**上一致。
//! 这里用的是 raves 真跑出来的 `ART_kernel_band_*.mtx`（真实房间、真实材质、
//! 真实形状因子积分），所以能抓到「合成矩阵测不出」的问题：
//! 矩阵的稀疏结构、量级、非对称性都是真的。
//!
//! # 为什么用 `DenseSolver` 而不是直接对 `MoD-ART.csv`
//!
//! raves 的 `MoD-ART.csv` 里的 T60 来自**含延迟的状态空间矩阵**
//! （`build_ssm` 把 `path_delays` 展开成延迟线），阶数是
//! `num_paths × max_delay_samples`，而不是 `num_paths`。
//! ⇒ 直接对 ART kernel 求极点**不会**得到相同的 T60。
//!
//! 所以本测试验证的是「**ART kernel 的极点求解正确**」，
//! 端到端与 raves 的 T60 对拍需要完整的 `build_ssm`（见下方 `[待验]`）。

use rart_core::modart::arpack::ArpackSolver;
use rart_core::modart::dense::DenseSolver;
use rart_core::modart::PoleSolver;
use rart_core::sabundle::Csr;

/// 读 Matrix Market 稀疏矩阵（只支持 `%%MatrixMarket matrix coordinate real general`）。
fn read_mtx(path: &str) -> Result<(Csr, usize), String> {
    let txt = std::fs::read_to_string(path).map_err(|e| format!("读 {path} 失败: {e}"))?;
    let mut lines = txt.lines().filter(|l| !l.trim().is_empty() && !l.starts_with('%'));
    let dims = lines.next().ok_or("缺维度行")?;
    let d: Vec<usize> = dims.split_whitespace().filter_map(|s| s.parse().ok()).collect();
    if d.len() < 2 { return Err("维度行不完整".into()) }
    let (rows, cols) = (d[0], d[1]);

    let mut triplets: Vec<(usize, usize, f64)> = Vec::new();
    for line in lines {
        let v: Vec<f64> = line.split_whitespace().filter_map(|s| s.parse().ok()).collect();
        if v.len() < 3 { continue }
        triplets.push(((v[0] as usize) - 1, (v[1] as usize) - 1, v[2]));
    }
    // CSR
    triplets.sort_by_key(|&(r, c, _)| (r, c));
    // 先按行分组，再一次性建 indptr（避免「最后一行之后没补齐」的经典错误）
    let mut counts = vec![0u32; rows];
    for &(r, _, _) in &triplets { counts[r] += 1 }
    let mut indptr = Vec::with_capacity(rows + 1);
    indptr.push(0u32);
    for c in counts { let last = *indptr.last().unwrap(); indptr.push(last + c) }
    let mut indices = Vec::with_capacity(triplets.len());
    let mut data = Vec::with_capacity(triplets.len());
    for (_, c, val) in &triplets {
        indices.push(*c as u32);
        data.push(*val as f32);
    }
    let nnz = indices.len();
    debug_assert_eq!(indptr[rows] as usize, nnz);
    // ⚠️ 补齐行指针时必须全部填 nnz（空行也要有正确的末端）
    while indptr.len() < rows + 1 { indptr.push(nnz as u32) }
    Ok((Csr { rows, cols, indptr, indices, data }, nnz))
}

const FIXTURE: &str = "/tmp/sa_fixture/sb12";

fn fixture_exists() -> bool {
    std::path::Path::new(&format!("{FIXTURE}/ART_kernel_band_1.mtx")).exists()
}

/// ARPACK 与 Dense 必须在**真实 ART kernel** 上给出同一批极点。
///
/// 这是「求解器接对了」的核心判据：真实矩阵的稀疏结构、量级、非对称性都在。
#[test]
fn arpack_and_dense_agree_on_real_art_kernel() {
    if !fixture_exists() {
        eprintln!("跳过：需要 {FIXTURE}/ART_kernel_band_1.mtx（先跑 tools/raves_fixture）");
        return;
    }
    let (ssm, nnz) = read_mtx(&format!("{FIXTURE}/ART_kernel_band_1.mtx")).unwrap();
    println!("真实 ART kernel：{}×{}，nnz = {}", ssm.rows, ssm.cols, nnz);
    assert!(ssm.rows > 10, "fixture 应该有多于 10 个 patch");

    let k = 6;
    let d = DenseSolver::default().solve(&ssm, ssm.rows - 1, 1.0).unwrap();
    let a = ArpackSolver::default().solve(&ssm, k, 1.0).unwrap();

    // ⚠️ 两边都要用同一个判据：只比**正实**极点（raves 的口径）
    let mut dv: Vec<f64> = d.right.iter().map(|(l, _)| l.re).filter(|v| *v > 0.0).collect();
    let mut av: Vec<f64> = a.right.iter().map(|(l, _)| l.re).filter(|v| *v > 0.0).collect();
    dv.sort_by(|x, y| y.abs().partial_cmp(&x.abs()).unwrap());
    av.sort_by(|x, y| y.abs().partial_cmp(&x.abs()).unwrap());
    dv.truncate(k);

    println!("DENSE 前 {k} 个 |λ|: {dv:?}");
    println!("ARPACK 前 {k} 个 |λ|: {av:?}");
    // ⚠️ ARPACK 可能多给几个（`iparam[4]` 的收敛计数会把重叠极点也算上），
    // 所以判据是「至少 k 个，且前 k 个一致」，不是「恰好 k 个」。
    assert!(av.len() >= k, "ARPACK 只给出 {} 个极点（要 ≥ {k}）", av.len());
    for (i, (x, y)) in av.iter().take(k).zip(&dv).enumerate() {
        assert!((x - y).abs() < 1e-4,
                "第 {i} 个极点不一致：ARPACK {x} vs DENSE {y}");
    }
}

/// 真实的 ART kernel 必须**非对称**（REF01 的可见性单向性）。
#[test]
fn real_art_kernel_is_nonsymmetric() {
    if !fixture_exists() { return }
    let (ssm, _) = read_mtx(&format!("{FIXTURE}/ART_kernel_band_1.mtx")).unwrap();
    let n = ssm.rows;
    let mut dense = vec![0.0f64; n * n];
    for r in 0..n {
        for p in ssm.indptr[r] as usize..ssm.indptr[r + 1] as usize {
            dense[r * n + ssm.indices[p] as usize] = ssm.data[p] as f64;
        }
    }
    let mut max_asym = 0.0f64;
    for i in 0..n {
        for j in 0..n {
            max_asym = max_asym.max((dense[i * n + j] - dense[j * n + i]).abs());
        }
    }
    println!("最大不对称度 = {max_asym:.4}");
    assert!(max_asym > 1e-6,
            "ART kernel 应对非对称（可见性单向）；若对称说明法向或可见性有问题");
}
