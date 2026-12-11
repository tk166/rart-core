#![cfg(feature = "room")]
//! 真实 SSM 上：**反迭代求特征向量**必须满足 `A·v = λ·v`（实极点与复极点都要）。
//!
//! # 这条测试取代了「ARPACK 的 Z」那条已知缺陷
//!
//! `[实测]` ARPACK 的 `dneupd` 在复极点上给出的 `Z` 不可用（偏差 0.09–1.8），
//! 而反迭代是**独立路径**：
//!
//! | 路径 | 复极点 `A·v=λ·v` |
//! |---|---|
//! | ARPACK 的 `Z` | **0.09 … 1.8** ❌ |
//! | **反迭代** | **~1e-8** ✅ |
//!
//! ⇒ 架构上：**ARPACK 只找极点**（已验证 1e-9），**特征向量一律用反迭代**。

use rart_core::modart::arpack::{ArpackSolver, PoleRetain};
use rart_core::modart::eigenvector::inverse_iteration;
use rart_core::modart::num_complex::Complex64;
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

fn fixture() -> Option<(Csr, Csr)> {
    let k = format!("{DIR}/sb12/ART_kernel_band_1.mtx");
    if !std::path::Path::new(&k).exists() { return None }
    let kernel = read_mtx(&k);
    let delays: Vec<u32> = std::fs::read_to_string(format!("{DIR}/ssm_delays.csv"))
        .ok()?.lines().filter_map(|l| l.trim().parse().ok()).collect();
    let ss = rart_core::modart::ssm::build_ssm(&kernel, &delays).unwrap();
    Some((kernel, ss.ssm))
}

/// 相对残差 `‖A·v − λ·v‖ / max(‖A·v‖, ‖λ·v‖)`，抽若干行。
fn residual(a: &Csr, lam: Complex64, v: &[Complex64]) -> f64 {
    let n = a.rows;
    let step = (n / 300).max(1);
    let mut worst = 0.0f64;
    for r in (0..n).step_by(step) {
        let (mut ar, mut ai) = (0.0f64, 0.0f64);
        for p in a.indptr[r] as usize..a.indptr[r + 1] as usize {
            let c = a.indices[p] as usize;
            let av = a.data[p] as f64;
            ar += av * v[c].re;
            ai += av * v[c].im;
        }
        let (er, ei) = (lam.re * v[r].re - lam.im * v[r].im,
                        lam.re * v[r].im + lam.im * v[r].re);
        let d = ((ar - er).powi(2) + (ai - ei).powi(2)).sqrt();
        let s = (ar * ar + ai * ai).sqrt().max((er * er + ei * ei).sqrt()).max(1e-12);
        worst = worst.max(d / s);
    }
    worst
}

/// ★ 实极点：反迭代必须满足 `A·v = λ·v`。
#[test]
fn real_poles_eigenvector_is_correct() {
    let Some((_, ssm)) = fixture() else { return };
    let set = ArpackSolver { retain: PoleRetain::All, ..Default::default() }
        .solve(&ssm, 10, 1.0).unwrap();

    let mut checked = 0;
    for (lam, _) in set.right.iter().filter(|(l, _)| l.im.abs() < 1e-7) {
        let v = inverse_iteration(&ssm, *lam, 10, 0x1234).unwrap();
        let r = residual(&ssm, *lam, &v);
        println!("实极点 λ={:+.8}  残差 {:.3e}", lam.re, r);
        assert!(r < 1e-6, "实极点 λ={:.8} 的残差 {r:.3e} ≥ 1e-6", lam.re);
        checked += 1;
    }
    assert!(checked > 0, "应至少有一个实极点");
    println!("✅ {checked} 个实极点的特征向量正确");
}

/// ★★ **复极点：反迭代把偏差从 0.09–1.8 降到 <1e-6**（这是本模块存在的理由）。
#[test]
fn complex_poles_eigenvector_fixed_by_inverse_iteration() {
    let Some((_, ssm)) = fixture() else { return };
    let set = ArpackSolver { retain: PoleRetain::All, ..Default::default() }
        .solve(&ssm, 12, 1.0).unwrap();

    let cplx: Vec<Complex64> = set.right.iter()
        .map(|(l, _)| *l).filter(|l| l.im.abs() >= 1e-7).collect();
    if cplx.is_empty() { eprintln!("本机没拿到复极点，跳过"); return }

    println!("{:>24} {:>12} {:>12}", "λ", "ARPACK-Z", "反迭代");
    let mut worst = 0.0f64;
    for lam in &cplx {
        // ARPACK 给的那个向量（已知坏）
        let v_arpack = &set.right.iter().find(|(l, _)| l == lam).unwrap().1;
        let r_arpack = residual(&ssm, *lam, v_arpack);
        // 反迭代
        let v_it = inverse_iteration(&ssm, *lam, 12, 0xC0FFEE).unwrap();
        let r_it = residual(&ssm, *lam, &v_it);
        println!("{:>+11.7}{:>+11.7}j {:>12.2e} {:>12.2e}", lam.re, lam.im, r_arpack, r_it);
        assert!(r_it < 1e-6,
                "反迭代对 λ={:+.8}{:+.8}j 的残差 {r_it:.3e} ≥ 1e-6", lam.re, lam.im);
        // 顺带确认 ARPACK 的确实更差（否则这条测试就失去意义了）
        assert!(r_arpack > r_it,
                "ARPACK 的 Z（{r_arpack:.2e}）应当比反迭代（{r_it:.2e}）差，否则前提变了");
        worst = worst.max(r_it);
    }
    println!("✅ {} 个复极点：反迭代最大残差 {:.2e}（ARPACK 是 0.09–1.8）", cplx.len(), worst);
}
