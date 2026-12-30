#![cfg(feature = "room")]
//! 稀疏 LU（Apple Sparse）的正确性。
//!
//! # 判据（实现无关）
//!
//! 解必须满足 `(A − σI) x = b`，残差 < 1e-8。
//! 这条判据在 §17 换稠密 LU 时也用过 —— 换实现不用重写。

use rart_core::modart::sparselu::SparseLu;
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

/// 小矩阵上解 `(A−σI)x = b` 的残差。
fn residual(a: &Csr, sigma: f64, b: &[f64], x: &[f64]) -> f64 {
    let n = a.rows;
    let mut worst = 0.0f64;
    for r in 0..n {
        let mut acc = 0.0f64;
        for p in a.indptr[r] as usize..a.indptr[r + 1] as usize {
            acc += a.data[p] as f64 * x[a.indices[p] as usize];
        }
        acc -= sigma * x[r];
        worst = worst.max((acc - b[r]).abs());
    }
    worst
}

fn identity_kernel(n: usize, diag: f32) -> Csr {
    let mut indptr = vec![0u32];
    let mut indices = Vec::new();
    let mut data = Vec::new();
    for i in 0..n {
        indices.push(i as u32);
        data.push(diag);
        indptr.push(indices.len() as u32);
    }
    Csr { rows: n, cols: n, indptr, indices, data }
}

/// ★ 小矩阵：解必须满足方程。
#[test]
fn solves_small_system() {
    let n = 5;
    // 三对角，对角占优
    let mut indptr = vec![0u32];
    let mut indices = Vec::new();
    let mut data = Vec::new();
    for i in 0..n {
        if i > 0 { indices.push((i - 1) as u32); data.push(-1.0f32) }
        indices.push(i as u32); data.push(4.0f32);
        if i + 1 < n { indices.push((i + 1) as u32); data.push(-1.0f32) }
        indptr.push(indices.len() as u32);
    }
    let a = Csr { rows: n, cols: n, indptr, indices, data };
    let sigma = 1.0;
    let lu = SparseLu::new(&a, sigma).unwrap();
    let b: Vec<f64> = (0..n).map(|i| (i as f64) + 1.0).collect();
    let x = lu.solve(&b).unwrap();
    let r = residual(&a, sigma, &b, &x);
    println!("n={n} 残差 {r:.3e}");
    assert!(r < 1e-10, "残差 {r:.3e} ≥ 1e-10");
}

/// ★ 真实 SSM（7234 阶）：残差必须小。
#[test]
#[ignore = "需要外部夹具 /tmp/sa_fixture/sb12"]
fn solves_real_ssm() {
    let k = format!("{DIR}/sb12/ART_kernel_band_1.mtx");
    assert!(std::path::Path::new(&k).exists(), "缺少外部夹具 {k}");
    let kernel = read_mtx(&k);
    let delays: Vec<u32> = std::fs::read_to_string(format!("{DIR}/ssm_delays.csv")).unwrap()
        .lines().filter_map(|l| l.trim().parse().ok()).collect();
    let ss = rart_core::modart::ssm::build_ssm(&kernel, &delays).unwrap();
    let sigma = 1.0;

    let t0 = std::time::Instant::now();
    let lu = SparseLu::new(&ss.ssm, sigma).unwrap();
    let t_fac = t0.elapsed();

    let b: Vec<f64> = (0..ss.size).map(|i| ((i * 7) % 11) as f64 - 5.0).collect();
    let t1 = std::time::Instant::now();
    let x = lu.solve(&b).unwrap();
    let t_solve = t1.elapsed();

    let r = residual(&ss.ssm, sigma, &b, &x);
    println!("SSM {} 阶：分解 {:?}，求解 {:?}，残差 {r:.3e}", ss.size, t_fac, t_solve);
    assert!(r < 1e-8, "残差 {r:.3e} ≥ 1e-8");
    // 比稠密 LU（419 MB / 21 ms）应显著更快
    assert!(t_solve.as_secs_f64() < 0.01,
            "求解耗时 {:?}，稀疏 LU 应 < 10 ms（稠密是 21 ms）", t_solve);
}

/// 对角矩阵：解应精确等于 `b/(d−σ)`。
#[test]
fn diagonal_system_is_exact() {
    let n = 4;
    let a = identity_kernel(n, 0.5);
    let sigma = 0.1;
    let lu = SparseLu::new(&a, sigma).unwrap();
    let b = vec![1.0, 2.0, 3.0, 4.0];
    let x = lu.solve(&b).unwrap();
    for i in 0..n {
        let want = b[i] / (0.5 - sigma);
        assert!((x[i] - want).abs() < 1e-12, "x[{i}] = {} ≠ {want}", x[i]);
    }
}

/// 右端长度不对必须报错。
#[test]
fn wrong_rhs_length_is_rejected() {
    let lu = SparseLu::new(&identity_kernel(3, 1.0), 0.5).unwrap();
    assert!(lu.solve(&[1.0, 2.0]).is_err());
}

/// 非方阵必须报错。
#[test]
fn non_square_is_rejected() {
    let a = Csr { rows: 2, cols: 3, indptr: vec![0, 1, 2], indices: vec![0, 1], data: vec![1.0, 1.0] };
    assert!(SparseLu::new(&a, 0.0).is_err());
}

// ─────────────────────────────────────────────────────────────
// 版本生命周期（Apple Sparse LU 从 macOS 15.5 起才有）
// ─────────────────────────────────────────────────────────────

/// `SparseFactorizationLU` 的可用性判据必须与 SDK 标注一致（**macOS ≥ 15.5**）。
///
/// # 版本证据（三方面交叉验证）
///
/// | 证据 | macOS 15 / 15.4 SDK | macOS 26 SDK |
/// |---|---|---|
/// | `Solve.h` 的枚举项 | **不存在** | `API_AVAILABLE(macos(15.5))` |
/// | `libSparse.tbd` 导出 `_SparseFactorLU_Double` | ❌ 0 | ✅ 1 |
/// | `SolveImplementationTyped.h` 的函数声明 | 不存在 | 带 `macos(15.5)` |
///
/// ⚠️ 注意是 **15.5** 而不是 15.0 —— `SparseFactorizationLDLT`/`Cholesky`
/// 从 10.13 就有，只有 LU 这一族是新加的。
#[test]
fn lu_availability_matches_macos_15_5() {
    let v = rart_core::modart::sparselu::os_version();
    let ok = rart_core::modart::sparselu::lu_supported();
    println!("本机 macOS {v}，LU 支持 = {ok}");
    // 判据只能在本机验证一半（没有别的系统），但至少确认门禁与实测一致：
    // 本机 = 26.5.2 ⇒ 应支持；且若真的不支持，SparseLu::new 必须提前报错而不是崩溃。
    if ok {
        // 支持时，真实建一个分解必须成功
        let lu = SparseLu::new(&identity_kernel(3, 1.0), 0.5).unwrap();
        assert_eq!(lu.size(), 3);
    } else {
        match SparseLu::new(&identity_kernel(3, 1.0), 0.5) {
            Ok(_) => panic!("不支持的系统不该建成分解"),
            Err(e) => assert!(e.contains("15.5"), "错误信息应指明需要 15.5：{e}"),
        }
    }
}

/// 不支持 LU 的系统上，`new()` 必须**自动降到 QR**（而不是报错或崩溃）。
///
/// 这是「三档降级」的核心行为：
/// `LU(15.5+)` → `QR(10.13+)` → 稠密 LAPACK（调用方自选）。
#[test]
#[ignore = "仅在不支持 Apple Sparse LU 的旧版 macOS (<15.5) 上验证降级分支"]
fn unsupported_lu_falls_back_to_qr() {
    assert!(!rart_core::modart::sparselu::lu_supported(), "本机支持 LU，无法触发无 LU 降级分支");
    let lu = SparseLu::new(&identity_kernel(3, 1.0), 0.5)
        .expect("没有 LU 时应自动降到 QR，而不是失败");
    assert_eq!(lu.factorization(), Factorization::Qr);
    // 且结果正确
    let b = vec![1.0, 2.0, 3.0];
    let x = lu.solve(&b).unwrap();
    let want = 1.0 / (1.0 - 0.5);
    for (i, v) in x.iter().enumerate() {
        assert!((v - b[i] * want).abs() < 1e-10, "x[{i}]={v}");
    }
}

// ─────────────────────────────────────────────────────────────
// 三档降级：LU(15.5+) → QR(10.13+) → 稠密 LAPACK
// ─────────────────────────────────────────────────────────────

use rart_core::modart::sparselu::Factorization;

/// 无条件运行的纯内存门禁：非对称三对角稀疏矩阵上 LU 与 QR 必须给出一致的高精度解。
#[test]
fn synthetic_nonsymmetric_factorizations_match_backend_capabilities() {
    let n = 64usize;
    let mut indptr = vec![0u32];
    let mut indices = Vec::new();
    let mut data = Vec::new();
    for i in 0..n {
        if i > 0 { indices.push((i - 1) as u32); data.push(-0.4f32); }
        indices.push(i as u32); data.push(3.5f32);
        if i + 1 < n { indices.push((i + 1) as u32); data.push(-1.2f32); }
        indptr.push(indices.len() as u32);
    }
    let a = Csr { rows: n, cols: n, indptr, indices, data };
    let sigma = 1.0;
    let b: Vec<f64> = (0..n).map(|i| ((i * 5) % 13) as f64 - 6.0).collect();

    if !cfg!(target_os = "macos") {
        assert!(!Factorization::Qr.available());
        assert!(SparseLu::new_with(&a, sigma, Some(Factorization::Qr)).is_err());
        let lu = SparseLu::new(&a, sigma).unwrap();
        assert_eq!(lu.factorization(), Factorization::Lu);
        assert!(residual(&a, sigma, &b, &lu.solve(&b).unwrap()) < 1e-10);
        return;
    }
    let qr = SparseLu::new_with(&a, sigma, Some(Factorization::Qr)).unwrap();
    let x_qr = qr.solve(&b).unwrap();
    assert!(residual(&a, sigma, &b, &x_qr) < 1e-10);
    if rart_core::modart::sparselu::lu_supported() {
        let lu = SparseLu::new_with(&a, sigma, Some(Factorization::Lu)).unwrap();
        let x_lu = lu.solve(&b).unwrap();
        assert!(residual(&a, sigma, &b, &x_lu) < 1e-10);
        for (p, q) in x_lu.iter().zip(&x_qr) {
            assert!((p - q).abs() < 1e-9, "LU vs QR 不一致: {p} vs {q}");
        }
    }
}

/// ★ **QR 降级档必须与 LU 给出相同的解**。
///
/// 这是「降级不降正确性」的判据。两者都是非对称可用的分解，
/// 差异只在性能（QR 分解快、求解慢）。
///
/// ⚠️ 不能用 LDLT/Cholesky 做降级档：它们只支持**对称**矩阵，
/// 而 SSM 是非对称的（ART 可见性单向）。
#[test]
#[ignore = "需要外部夹具 /tmp/sa_fixture/sb12"]
#[cfg(target_os = "macos")]
fn qr_fallback_matches_lu() {
    let k = format!("{DIR}/sb12/ART_kernel_band_1.mtx");
    assert!(std::path::Path::new(&k).exists(), "缺少外部夹具 {k}");
    let kernel = read_mtx(&k);
    let delays: Vec<u32> = std::fs::read_to_string(format!("{DIR}/ssm_delays.csv")).unwrap()
        .lines().filter_map(|l| l.trim().parse().ok()).collect();
    let ss = rart_core::modart::ssm::build_ssm(&kernel, &delays).unwrap();
    let sigma = 1.0;
    let b: Vec<f64> = (0..ss.size).map(|i| ((i * 7) % 11) as f64 - 5.0).collect();

    let lu = SparseLu::new_with(&ss.ssm, sigma, Some(Factorization::Lu)).unwrap();
    let qr = SparseLu::new_with(&ss.ssm, sigma, Some(Factorization::Qr)).unwrap();
    assert_eq!(lu.factorization(), Factorization::Lu);
    assert_eq!(qr.factorization(), Factorization::Qr);

    let x_lu = lu.solve(&b).unwrap();
    let x_qr = qr.solve(&b).unwrap();

    // ① 各自都满足方程
    let r_lu = residual(&ss.ssm, sigma, &b, &x_lu);
    let r_qr = residual(&ss.ssm, sigma, &b, &x_qr);
    println!("残差：LU {r_lu:.3e}  QR {r_qr:.3e}");
    assert!(r_lu < 1e-8, "LU 残差 {r_lu:.3e}");
    assert!(r_qr < 1e-8, "QR 残差 {r_qr:.3e}");

    // ② 两者解一致（相对）
    let mut worst = 0.0f64;
    for (a, c) in x_lu.iter().zip(&x_qr) {
        let d = (a - c).abs() / a.abs().max(1e-12);
        worst = worst.max(d);
    }
    println!("LU vs QR 解的最大相对差 {worst:.3e}");
    assert!(worst < 1e-6, "LU 与 QR 的解不一致（最大相对差 {worst:.3e}）");
}

/// 自动挑选：`None` 应在支持 LU 的系统上选 LU。
#[test]
fn auto_selects_lu_when_available() {
    let lu = SparseLu::new(&identity_kernel(3, 1.0), 0.5).unwrap();
    let expect = if rart_core::modart::sparselu::lu_supported() {
        Factorization::Lu
    } else {
        Factorization::Qr
    };
    assert_eq!(lu.factorization(), expect);
}

/// 指定一个本机不可用的分解必须报错（而不是静默换一个）。
#[test]
#[ignore = "仅在不支持 Apple Sparse LU 的旧版 macOS (<15.5) 上验证不可用分解报错"]
fn requesting_unavailable_factor_errors() {
    assert!(!rart_core::modart::sparselu::lu_supported(), "本机 LU 可用，无法触发不可用分支");
    let want = Factorization::Lu;
    match SparseLu::new_with(&identity_kernel(3, 1.0), 0.5, Some(want)) {
        Ok(_) => panic!("不该成功"),
        Err(e) => assert!(e.contains(want.name()), "错误应指明是哪个分解：{e}"),
    }
}
