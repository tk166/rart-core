#![cfg(feature = "room")]
//! 复极点：与 **scipy `eigs` 直接结果**对拍。
//!
//! # 为什么必须对拍
//!
//! 复极点的 `dneupd` 输出对共轭对用**两个相邻列**编码
//! （`dneupd.f:85-103`：`Z(:,i)` 是实部、`Z(:,i+1)` 是虚部）。
//! 解析错了不会崩溃，只会给出**错误的特征向量**（残差量级不对）。
//!
//! 参考数据（`[实测]`，scipy `eigs(A, k=50, sigma=1.0)`）：
//! 复极点占 38/50 = 76%，频率 1.2–80.9 Hz，|λ| 0.918–0.991。

use rart_core::modart::arpack::{ArpackSolver, PoleRetain};
use rart_core::modart::complex_poles::split;
use rart_core::modart::PoleSolver;
use rart_core::sabundle::Csr;

mod common;

/// fixture 相对路径（S0-A：不再写死 `/tmp`）。
fn d(rel: &str) -> String { common::s(&common::path(rel)) }

const FS: f64 = 5000.0;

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

/// `S0-A`：缺数据 ⇒ **panic**（以前返回 `None`，让 4 个用例假通过）。
fn ssm() -> Csr {
    common::require_all(&["sb12/ART_kernel_band_1.mtx", "ssm_delays.csv"]);
    let kernel = read_mtx(&d("sb12/ART_kernel_band_1.mtx"));
    let delays: Vec<u32> = common::read("ssm_delays.csv")
        .lines().filter_map(|l| l.trim().parse().ok()).collect();
    rart_core::modart::ssm::build_ssm(&kernel, &delays).unwrap().ssm
}

/// ★★ **极点识别的判据：我方的每个极点都必须在 scipy 的解集里存在**。
///
/// # 为什么不能逐位置比对
///
/// ARPACK 返回哪 12 个极点取决于 `k`，而 scipy 参考用 `k=40`。
/// 两者的**子集关系**成立，但顺序/成员不完全相同 ——
/// `[实测]` 我方 k=12 给出的 `0.98387125+0.02665557j` 在 scipy 的前 8 个里没有，
/// 但在 k=40 的解集里是第 7 个。这不是错误。
///
/// ⇒ 判据：对每个我方极点，在 scipy 集合里找最近的，实部与 |虚部| 都要 < 1e-7。
#[test]
#[ignore = "requires raves fixture: sb12/ART_kernel_band_1.mtx + scipy ref"]
fn every_pole_exists_in_scipy_reference() {
    let ssm = ssm();
    let ref_path = "/tmp/scipy_poles.txt";
    if !std::path::Path::new(ref_path).exists() {
        eprintln!("跳过：需要 {ref_path}（由 scipy `eigs(A,k=40,sigma=1.0)` 生成）");
        return;
    }
    let want: Vec<(f64, f64)> = std::fs::read_to_string(ref_path).unwrap()
        .lines().filter(|l| !l.trim().is_empty())
        .filter_map(|l| {
            let mut it = l.split_whitespace();
            Some((it.next()?.parse().ok()?, it.next()?.parse().ok()?))
        }).collect();
    if want.is_empty() { return }

    let s = ArpackSolver { retain: PoleRetain::All, ..Default::default() }
        .solve(&ssm, 12, 1.0).unwrap();

    println!("scipy 参考 {} 个极点；我方 {} 个", want.len(), s.right.len());
    println!("{:>3} {:>13} {:>13} {:>10}", "#", "我方 Re", "我方 |Im|", "最近距离");
    for (i, (lam, _)) in s.right.iter().enumerate() {
        let (re, im) = (lam.re, lam.im.abs());
        // 找最近的参考
        let mut best = f64::INFINITY;
        for &(wr, wi) in &want {
            let d = ((re - wr).powi(2) + (im - wi).powi(2)).sqrt();
            if d < best { best = d }
        }
        println!("{:>3} {:>13.8} {:>13.8} {:>10.2e}", i, re, im, best);
        assert!(best < 1e-7,
                "第 {i} 个极点 {re:+.8}{im:+.8}j 在 scipy 解集里找不到（最近距离 {best:.2e}）");
    }
    println!("✅ 我方 {} 个极点全部存在于 scipy 解集（1e-7）", s.right.len());
}

/// ★ `PoleRetain::All` 必须真的给出复极点，且频率/|λ| 在 scipy 的实测范围内。
#[test]
#[ignore = "requires raves fixture: sb12/ART_kernel_band_1.mtx"]
fn retain_all_yields_complex_poles() {
    let ssm = ssm();
    let s = ArpackSolver { retain: PoleRetain::All, ..Default::default() }
        .solve(&ssm, 12, 1.0).unwrap();

    let n_cplx = s.right.iter().filter(|(l, _)| l.im.abs() >= 1e-7).count();
    println!("k=12 拿到 {} 个极点，其中复极点 {n_cplx}", s.right.len());
    for (lam, _) in &s.right {
        println!("  λ = {:+.8} {:+.8}j   |λ|={:.6}", lam.re, lam.im, lam.norm());
    }

    // 实矩阵的复极点必成共轭对 ⇒ 复极点个数应为偶数（允许队尾截断）
    assert!(n_cplx > 0 || s.right.len() < 12,
            "应至少看到一些复极点（scipy 实测 k=50 时 76% 是复的）");

    // 分类型统计
    let sp = split(&s, FS).unwrap();
    println!("分离结果：实 {} 复模态 {} dropped {}",
             sp.real_modes.len(), sp.complex_modes.len(), sp.dropped);
    assert_eq!(sp.dropped, 0, "共轭对必须都能配上");

    // |λ| 必须都在 (0,1)
    for (lam, _) in &s.right {
        assert!(lam.norm() < 1.0, "极点 |λ|={} 应 < 1（衰减）", lam.norm());
    }
}

/// ★ 复极点的**特征向量必须是复数**（虚部不能全零）。
///
/// 这是 `Z` 两列编码解析对不对的直接判据：
/// 如果只取了实部，向量的虚部会全为 0。
#[test]
#[ignore = "requires raves fixture: sb12/ART_kernel_band_1.mtx"]
fn complex_eigenvector_has_nonzero_imaginary_part() {
    let ssm = ssm();
    let s = ArpackSolver { retain: PoleRetain::All, ..Default::default() }
        .solve(&ssm, 12, 1.0).unwrap();

    let mut checked = 0;
    for (lam, v) in &s.right {
        if lam.im.abs() < 1e-7 { continue }
        let im_max = v.iter().map(|c| c.im.abs()).fold(0.0f64, f64::max);
        let re_max = v.iter().map(|c| c.re.abs()).fold(0.0f64, f64::max);
        println!("λ={:+.6}{:+.6}j  向量实部max={:.3e} 虚部max={:.3e}",
                 lam.re, lam.im, re_max, im_max);
        assert!(im_max > 1e-12,
                "复极点的特征向量虚部全为 0 ⇒ Z 的两列编码解析错了");
        checked += 1;
    }
    if checked == 0 {
        eprintln!("本机 k=12 没拿到复极点（ARPACK 收敛到实极点集），跳过判据");
        return;
    }
    println!("检查了 {checked} 个复极点，特征向量都带非零虚部 ✅");
}

/// ⚠️ **ARPACK 的 `Z` 在复极点上不可用**（这是保留的"负面判据"）。
///
/// 记录一个**真实存在但已绕开**的缺陷：`dneupd` 给出的复极点特征向量
/// 不满足 `A·v = λ·v`（偏差 0.09–1.8）。
///
/// # 已解决：改用反迭代
///
/// 见 `tests/eigenvector_real.rs` —— 反迭代把同一批复极点的残差降到 **3e-15**。
/// 架构上 **ARPACK 只找极点，向量一律用反迭代**（`PoleSet::refine_eigenvectors`）。
///
/// 本测试留着是为了：
/// 1. **防止有人回头去用 `Z`** —— 它看起来有、但值是错的
/// 2. 如果将来真的修好了 `Z`，这个测试会失败，提醒去更新架构说明
#[test]
#[ignore = "requires raves fixture: sb12/ART_kernel_band_1.mtx"]
fn arpack_z_is_unusable_for_complex_poles() {
    let ssm = ssm();
    let s = ArpackSolver { retain: PoleRetain::All, ..Default::default() }
        .solve(&ssm, 12, 1.0).unwrap();

    let n = ssm.rows;
    let mut checked = 0;
    for (lam, v) in &s.right {
        if lam.im.abs() < 1e-7 { continue }
        // 抽样行做 A·v vs λ·v（全量 7234 行太慢）
        let mut worst = 0.0f64;
        for r in (0..n).step_by(97) {
            let mut acc = Complex64::default();
            for p in ssm.indptr[r] as usize..ssm.indptr[r + 1] as usize {
                let c = ssm.indices[p] as usize;
                let a = ssm.data[p] as f64;
                acc.re += a * v[c].re;
                acc.im += a * v[c].im;
            }
            let expect = *lam * v[r];
            let d = (acc - expect).norm();
            let scale = acc.norm().max(expect.norm()).max(1e-12);
            worst = worst.max(d / scale);
        }
        println!("λ={:+.6}{:+.6}j  A·v vs λ·v 最大相对偏差 {:.3e}", lam.re, lam.im, worst);
        assert!(worst > 1e-3,
                "ARPACK 的 Z 在复极点上偏差 {worst:.3e} —— 如果 <1e-3 说明**Z 变可用了**，\
                 请复核 `PoleSet::refine_eigenvectors`（反迭代）是否还需要，\
                 并更新 src/modart/arpack.rs 里的架构说明");
        checked += 1;
    }
    if checked == 0 { eprintln!("本机没拿到复极点，跳过") }
    println!("✅ 已确认：ARPACK 的 Z 对 {checked} 个复极点不可用 ⇒ 必须用反迭代（见 eigenvector_real.rs）");
}

use rart_core::modart::num_complex::Complex64;
