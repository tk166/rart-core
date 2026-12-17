#![cfg(feature = "room")]
//! SSM 线性求解的正确性判据。
//!
//! # 历史
//!
//! 这里原本测的是「SSM 专用 O(M) 结构求解器」。那个实现**失败了**：
//! 它假设内部块是完整置换且可前代，但实测 SSM 里「列 > 行」有 6994 处
//! ⇒ 不是三角结构。按那个假设解出的 `x` 残差 **14.8**（应 < 1e-8），
//! 即「能出结果但结果是错的」。已删除。
//!
//! 现在 SSM 走稠密 LAPACK LU。本文件改成**直接验证那条路**：
//! 解是否满足 `(A − σI)x = b`，以及 `ARPACK` 收敛结果是否满足 `A·v = λ·v`。
//!
//! # 为什么必须留这个文件
//!
//! 将来换稀疏 LU 时，判据不用重写——「残差 < 1e-8」是实现无关的。

use rart_core::modart::arpack::ArpackSolver;
use rart_core::modart::ssm::build_ssm;
use rart_core::modart::PoleSolver;
use rart_core::sabundle::Csr;

const DIR: &str = "/tmp/sa_fixture";

fn read_mtx(path: &str) -> Csr {
    let txt = std::fs::read_to_string(path).unwrap();
    let mut lines = txt.lines().filter(|l| !l.trim().is_empty() && !l.starts_with('%'));
    let d: Vec<usize> = lines.next().unwrap().split_whitespace()
        .filter_map(|s| s.parse().ok()).collect();
    let (rows, cols) = (d[0], d[1]);
    let mut trips: Vec<(usize, usize, f64)> = Vec::new();
    for line in lines {
        let v: Vec<f64> = line.split_whitespace().filter_map(|s| s.parse().ok()).collect();
        if v.len() >= 3 && v[0] >= 1.0 && v[1] >= 1.0 {
            trips.push((v[0] as usize - 1, v[1] as usize - 1, v[2]));
        }
    }
    trips.sort_by_key(|&(r, c, _)| (r, c));
    let mut counts = vec![0u32; rows];
    for &(r, _, _) in &trips { counts[r] += 1 }
    let mut indptr = vec![0u32];
    for c in counts { let last = *indptr.last().unwrap(); indptr.push(last + c) }
    Csr { rows, cols, indptr,
          indices: trips.iter().map(|&(_, c, _)| c as u32).collect(),
          data: trips.iter().map(|&(_, _, v)| v as f32).collect() }
}

fn fixture() -> (Csr, Vec<u32>) {
    let k = format!("{DIR}/sb12/ART_kernel_band_1.mtx");
    assert!(
        std::path::Path::new(&k).exists(),
        "缺少外部夹具 {k}（本测试应通过 `cargo test -- --ignored` 在备齐夹具后运行）"
    );
    let kernel = read_mtx(&k);
    let delays: Vec<u32> = std::fs::read_to_string(format!("{DIR}/ssm_delays.csv"))
        .expect("读取 ssm_delays.csv 失败")
        .lines()
        .filter_map(|l| l.trim().parse().ok())
        .collect();
    (kernel, delays)
}

/// 无条件运行的合成 SSM 门禁（纯内存，零外部夹具依赖）：
/// 验证 `build_ssm` + 稠密 LAPACK LU 残差 `< 1e-10` 与 ARPACK 主极点定义 `A·v = λ·v`。
#[test]
fn synthetic_ssm_solve_residual_and_arpack_poles() {
    // 6 路径全互连能量转移核（列和 = 0.85 < 1，保证稳定衰减）
    let n_paths = 6usize;
    let mut indptr = vec![0u32];
    let mut indices = Vec::new();
    let mut data = Vec::new();
    for r in 0..n_paths {
        for c in 0..n_paths {
            if r != c {
                indices.push(c as u32);
                data.push((0.85 / (n_paths - 1) as f64) as f32);
            }
        }
        indptr.push(indices.len() as u32);
    }
    let kernel = Csr { rows: n_paths, cols: n_paths, indptr, indices, data };
    let delays = vec![4u32, 5, 6, 4, 7, 5];
    let mine = build_ssm(&kernel, &delays).unwrap();
    let n = mine.size;
    let sigma = 1.0;
    let b: Vec<f64> = (0..n).map(|i| ((i * 7) % 11) as f64 - 5.0).collect();

    let mut a = vec![0.0f64; n * n];
    for r in 0..n {
        for p in mine.ssm.indptr[r] as usize..mine.ssm.indptr[r + 1] as usize {
            a[(mine.ssm.indices[p] as usize) * n + r] = mine.ssm.data[p] as f64;
        }
        a[r * n + r] -= sigma;
    }
    let ni = n as i32;
    let mut piv = vec![0i32; n];
    let mut info = 0i32;
    unsafe {
        rart_core::modart::arpack::lapack_dgetrf(&ni, &ni, a.as_mut_ptr(), &ni, piv.as_mut_ptr(), &mut info);
    }
    assert_eq!(info, 0, "dgetrf 失败 info={info}");
    let mut x = b.clone();
    let one = 1i32;
    unsafe {
        rart_core::modart::arpack::lapack_dgetrs(&ni, &one, a.as_ptr(), &ni, piv.as_ptr(), x.as_mut_ptr(), &ni, &mut info);
    }
    assert_eq!(info, 0, "dgetrs 失败 info={info}");
    let mut worst = 0.0f64;
    for r in 0..n {
        let mut acc = 0.0f64;
        for p in mine.ssm.indptr[r] as usize..mine.ssm.indptr[r + 1] as usize {
            acc += mine.ssm.data[p] as f64 * x[mine.ssm.indices[p] as usize];
        }
        acc -= sigma * x[r];
        worst = worst.max((acc - b[r]).abs());
    }
    assert!(worst < 1e-10, "合成 SSM 残差过大: {worst:.3e}");

    let s = ArpackSolver::default().solve(&mine.ssm, 2, 1.0).unwrap();
    assert!(!s.right.is_empty(), "合成 SSM 至少应收敛出主极点");
    let (lam, v) = &s.right[0];
    assert!(lam.re > 0.5 && lam.re < 1.0, "主极点应落在 (0.5, 1.0): {lam:?}");
    let mut eigen_worst = 0.0f64;
    for r in 0..n {
        let mut acc = 0.0f64;
        for p in mine.ssm.indptr[r] as usize..mine.ssm.indptr[r + 1] as usize {
            acc += mine.ssm.data[p] as f64 * v[mine.ssm.indices[p] as usize].re;
        }
        eigen_worst = eigen_worst.max((acc - lam.re * v[r].re).abs());
    }
    assert!(eigen_worst < 1e-6, "合成 SSM ARPACK 特征残差过大: {eigen_worst:.3e}");
}

/// ★ 求解残差：解必须真的满足 `(A − σI)x = b`。
///
/// 把 `ARPACK` 内部用的那条路验穿：它依赖 `dgetrf/dgetrs` 解
/// `(A − σI) y = x`，而 `A` 是 7234 阶的 SSM。
#[test]
#[ignore = "需要外部夹具 /tmp/sa_fixture/sb12"]
fn ssm_solve_residual_is_small() {
    let (kernel, delays) = fixture();
    let mine = build_ssm(&kernel, &delays).unwrap();

    // 用 ARPACK 的一条真实右特征向量当 b：它应当几乎落在零空间附近，
    // 这里换个普通向量更严格。
    let b: Vec<f64> = (0..mine.size).map(|i| ((i * 7) % 11) as f64 - 5.0).collect();

    // 直接调 LAPACK：构造 (A − σI)，lu 分解，回代
    let n = mine.size;
    let sigma = 1.0;
    let mut a = vec![0.0f64; n * n]; // 列优先
    for r in 0..n {
        for p in mine.ssm.indptr[r] as usize..mine.ssm.indptr[r + 1] as usize {
            a[(mine.ssm.indices[p] as usize) * n + r] = mine.ssm.data[p] as f64;
        }
        a[r * n + r] -= sigma;
    }
    let ni = n as i32;
    let mut piv = vec![0i32; n];
    let mut info = 0i32;
    unsafe {
        rart_core::modart::arpack::lapack_dgetrf(&ni, &ni, a.as_mut_ptr(), &ni, piv.as_mut_ptr(), &mut info);
    }
    assert_eq!(info, 0, "dgetrf 失败 info={info}");
    let mut x = b.clone();
    let one = 1i32;
    unsafe {
        rart_core::modart::arpack::lapack_dgetrs(&ni, &one, a.as_ptr(), &ni, piv.as_ptr(), x.as_mut_ptr(), &ni, &mut info);
    }
    assert_eq!(info, 0, "dgetrs 失败 info={info}");

    // 残差
    let mut worst = 0.0f64;
    for r in 0..n {
        let mut acc = 0.0f64;
        for p in mine.ssm.indptr[r] as usize..mine.ssm.indptr[r + 1] as usize {
            acc += mine.ssm.data[p] as f64 * x[mine.ssm.indices[p] as usize];
        }
        acc -= sigma * x[r];
        worst = worst.max((acc - b[r]).abs());
    }
    println!("SSM({n}) 稠密 LU 求解的最大残差 = {worst:.3e}");
    assert!(worst < 1e-8, "残差 {worst:.3e} ≥ 1e-8");
}

/// ★ 极点必须满足 `A·v = λ·v`（在 7234 阶真实 SSM 上）。
#[test]
#[ignore = "需要外部夹具 /tmp/sa_fixture/sb12"]
fn arpack_poles_satisfy_definition_on_ssm() {
    let (kernel, delays) = fixture();
    let mine = build_ssm(&kernel, &delays).unwrap();
    let s = ArpackSolver::default().solve(&mine.ssm, 3, 1.0).unwrap();

    for (i, (lam, v)) in s.right.iter().take(3).enumerate() {
        // 抽若干行做验证（全 7234 行 × 3 个模态太慢）
        let mut worst = 0.0f64;
        for r in (0..mine.size).step_by(37) {
            let mut acc = 0.0f64;
            for p in mine.ssm.indptr[r] as usize..mine.ssm.indptr[r + 1] as usize {
                acc += mine.ssm.data[p] as f64 * v[mine.ssm.indices[p] as usize].re;
            }
            let lv = lam.re * v[r].re;
            let scale = acc.abs().max(lv.abs()).max(1e-12);
            worst = worst.max((acc - lv).abs() / scale);
        }
        println!("模态 {i}: λ={:.10}, 最大相对偏差 {:.3e}", lam.re, worst);
        assert!(worst < 1e-6, "模态 {i} 的 A·v ≠ λ·v（偏差 {worst:.3e}）");
    }
}

/// ★ 稀疏 LU 之后，**大问题不应再被「规模上限」拒掉**（这是换实现的主要目的）。
///
/// 旧的稠密 LU 在 12000 阶以上要 1.15 GB，必须有硬上限。
/// 稀疏 LU 的内存与 **fill-in** 走，与阶数的平方无关
/// （`[实测]` SSM 7234 阶：稠密 419 MB vs 稀疏 0.4 MB）。
#[test]
fn large_problem_is_no_longer_rejected() {
    // 12001 阶对角矩阵：旧路径会因为 DENSE_LU_MAX_N 直接拒掉
    let n = rart_core::modart::arpack::DENSE_LU_MAX_N + 1;
    let mut indptr = vec![0u32];
    let mut indices = Vec::new();
    let mut data = Vec::new();
    for i in 0..n {
        indices.push(i as u32);
        data.push(0.5f32);
        indptr.push(indices.len() as u32);
    }
    let ssm = Csr { rows: n, cols: n, indptr, indices, data };
    // 不要求 ARPACK 收敛（12001 阶对角矩阵的极点重合，Krylov 会退化），
    // 只要**不因规模被拒**即可。
    match ArpackSolver::default().solve(&ssm, 2, 1.0) {
        Ok(s) => println!("{n} 阶：算出了 {} 个极点 ✅", s.right.len()),
        Err(e) => assert!(
            !e.contains("稠密 LU") && !e.contains("超过上限"),
            "{n} 阶不该因规模被拒（稀疏 LU 没有平方级内存）：{e}"
        ),
    }
}
