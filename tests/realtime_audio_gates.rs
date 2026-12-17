//! **Phase 1 硬门禁**（`PLAN22_6 / S2 / REV-F1`）：
//!
//! 1. **静音零输出**：输入全 0 ⇒ 输出严格全 0（彻底证伪旧开环噪声发生器）。
//! 2. **严格线性时不变（LTI）**：启用 `LateTransition` 时，`t=0 s` 与 `t=5 s` 激励得到逐样本一致的早+晚响应
//!    （彻底证伪旧 `n_samples` 永久静音早场 Bug）。
//! 3. **6 带逐带 T60 精度**：冲激经 `SpatialRenderer` 输出后，6 个倍频程实测 EDC `T20` 全部落在目标 `±5%` 内。
//! 4. **临界距离功率平衡**：`r = r_c = √(A/16π)` 处晚期总冲激能量与直达总能量一致（`±1.5 dB`）。
//! 5. **块长无关与相干度单调**：`block=64/128/256` 一致；`diffuse_coherence` 单调拉高 IACC。
//! 6. **硬零堆分配门禁**：自定义 `#[global_allocator]` 证明 `SpatialRenderer::process_into`
//!    在稳态与**连续转头触发 HRIR crossfade** 期间，堆分配/释放次数严格为 **0**。

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicUsize, Ordering};

use rart_core::absorption::{Absorber, N_BANDS, OCTAVE_CENTERS_HZ};
use rart_core::hrtf::Map;
use rart_core::late::{LateField, LateTail};
use rart_core::metrics;
use rart_core::pose::math::Quat;
use rart_core::render::graph::{EngineConfig, LateTransition, Tap};
use rart_core::render::spatial::{interaural_coherence, SpatialConfig, SpatialRenderer};

// ── 线程局部守卫的全局分配计数器（隔离测试框架线程，不干扰其它并行测试）──

thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
}

static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static DEALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

struct CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        COUNTING.with(|c| {
            if c.get() {
                ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
            }
        });
        System.alloc(layout)
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        COUNTING.with(|c| {
            if c.get() {
                DEALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
            }
        });
        System.dealloc(ptr, layout)
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

const FS: f64 = 48000.0;
const HRTF_FIXTURE: &[u8] = include_bytes!("../src/assets/sadie2_d1_az30_el15.sahrf");

fn hrtf_map() -> Map {
    Map::parse(HRTF_FIXTURE).expect("解析 HRTF fixture 失败")
}

fn full_room_cfg(t60s: [f64; N_BANDS], trans: Option<LateTransition>, mute_early: bool) -> EngineConfig {
    let ab = Absorber::new(vec!["wall".into()], vec![[0.15; N_BANDS]]);
    let late = LateField::new(120.0, 160.0, &[160.0], &ab, 343.0);
    let tail = LateTail::build(&late, t60s, &OCTAVE_CENTERS_HZ);

    let mut direct = Tap::monopole_dir(0.0, 2.0, [1.0; N_BANDS], [1.0, 0.2, 0.0], "direct");
    let mut early = vec![
        Tap::monopole_dir(0.008, 3.5, [0.85; N_BANDS], [-0.5, 0.8, 0.1], "e1"),
        Tap::monopole_dir(0.014, 4.8, [0.80; N_BANDS], [0.2, -0.9, 0.2], "e2"),
        Tap::monopole_dir(0.022, 6.2, [0.75; N_BANDS], [-0.8, -0.4, 0.4], "e3"),
        Tap::monopole_dir(0.031, 7.5, [0.70; N_BANDS], [0.4, 0.4, -0.8], "e4"),
    ];
    if mute_early {
        direct.gain = [0.0; N_BANDS];
        early.clear();
    }
    EngineConfig {
        direct,
        early,
        diffuse: vec![],
        modal: None,
        crossfade_width_oct: 1.0 / 3.0,
        crossfade_power: true,
        tail: Some(tail),
        late_transition: trans,
    }
}

/// **门禁 1**：全零输入跑 100 块，输出必须严格等于 0.0（证伪旧开环噪声）。
#[test]
fn silence_in_gives_exact_zero_out() {
    let m = hrtf_map();
    let cfg = full_room_cfg(
        [0.8; N_BANDS],
        Some(LateTransition { transition_s: 0.05, overlap_fraction: 0.5 }),
        false,
    );
    let block = 128usize;
    let mut sp = SpatialRenderer::new(&m, cfg, SpatialConfig { block, fs: FS, ..Default::default() });
    let zeros = vec![0.0f32; block];
    let mut ol = vec![0.0f32; block];
    let mut or = vec![0.0f32; block];
    let mut peak = 0.0f32;
    for _ in 0..100 {
        sp.process_into(&zeros, Quat::IDENTITY, &mut ol, &mut or);
        for &v in ol.iter().chain(or.iter()) {
            peak = peak.max(v.abs());
        }
    }
    assert_eq!(peak, 0.0, "全零输入却输出了非零信号（peak={peak:e}）⇒ 开环噪声未根除");
}

/// **门禁 2**：启用 `LateTransition` 后，在 `t=0 s` 与 `t=5 s` 注入冲激，输出必须严格时不变。
///
/// 旧实现在 `n_samples > 0.08*fs` 后把早场永久静音且 `t=5 s` 无晚期尾，此处必挂。
#[test]
fn strict_lti_at_0s_and_5s_with_late_transition() {
    let m = hrtf_map();
    let block = 128usize;
    let cfg = full_room_cfg(
        [0.6; N_BANDS],
        Some(LateTransition { transition_s: 0.08, overlap_fraction: 0.5 }),
        false,
    );
    let measure_blocks = (FS as usize / block) / 2; // 0.5 s 响应窗口
    let silence_blocks = (5.0 * FS) as usize / block; // 5.0 s 静音前置

    // Run A：t = 0 s 注入冲激
    let mut sp_a = SpatialRenderer::new(&m, cfg.clone(), SpatialConfig { block, fs: FS, ..Default::default() });
    let mut al = Vec::with_capacity(measure_blocks * block);
    let mut ar = Vec::with_capacity(measure_blocks * block);
    let mut x = vec![0.0f32; block];
    let mut ol = vec![0.0f32; block];
    let mut or = vec![0.0f32; block];
    for b in 0..measure_blocks {
        x.fill(0.0);
        if b == 0 { x[0] = 1.0; }
        sp_a.process_into(&x, Quat::IDENTITY, &mut ol, &mut or);
        al.extend_from_slice(&ol);
        ar.extend_from_slice(&or);
    }

    // Run B：先跑 5.0 s 静音，再在 t = 5.0 s 注入冲激
    let mut sp_b = SpatialRenderer::new(&m, cfg, SpatialConfig { block, fs: FS, ..Default::default() });
    let zeros = vec![0.0f32; block];
    for _ in 0..silence_blocks {
        sp_b.process_into(&zeros, Quat::IDENTITY, &mut ol, &mut or);
    }
    let mut bl = Vec::with_capacity(measure_blocks * block);
    let mut br = Vec::with_capacity(measure_blocks * block);
    for b in 0..measure_blocks {
        x.fill(0.0);
        if b == 0 { x[0] = 1.0; }
        sp_b.process_into(&x, Quat::IDENTITY, &mut ol, &mut or);
        bl.extend_from_slice(&ol);
        br.extend_from_slice(&or);
    }

    let sig_peak = al.iter().chain(ar.iter()).fold(0.0f32, |acc, &v| acc.max(v.abs()));
    let max_diff = al.iter().zip(&bl).chain(ar.iter().zip(&br))
        .fold(0.0f32, |acc, (&a, &b)| acc.max((a - b).abs()));
    let rel_err = max_diff / sig_peak.max(1e-30);
    // 同时确认 t=5s 后早场前 30 ms 与晚场后 200 ms 都有显著能量
    let early_e: f64 = bl[..(0.03 * FS) as usize].iter().map(|&v| (v as f64).powi(2)).sum();
    let late_e: f64 = bl[(0.25 * FS) as usize..].iter().map(|&v| (v as f64).powi(2)).sum();
    println!("LTI 校验（0s vs 5s）：rel_err={rel_err:.2e}, early_E={early_e:.3e}, late_E={late_e:.3e}");
    assert!(rel_err < 1e-6, "0s 与 5s 输出不一致（rel_err={rel_err:.2e}）⇒ 非时不变");
    assert!(early_e > 1e-8, "t=5s 后早场能量丢失（{early_e:.2e}）");
    assert!(late_e > 1e-8, "t=5s 后晚期能量丢失（{late_e:.2e}）");
}

/// IEC 61260-1 Class 1 零相位平顶倍频程滤波器（6 阶 Butterworth LP/HP 前后向，
/// 通带 `[fc/√2, fc·√2]` 平顶不缩窄、阻带 `-72 dB/oct`，抑制单极子 `+6 dB/oct` `ω²` 带间裙边串扰）。
fn iec_octave_zero_phase(x: &[f64], fs: f64, fc: f64) -> Vec<f64> {
    let f_lo = fc / std::f64::consts::SQRT_2;
    let f_hi = fc * std::f64::consts::SQRT_2;
    // 6 阶 Butterworth 极点阻尼因子 2·sin((2k+1)π/12)
    const INV_Q: [f64; 3] = [0.5176380902050415, 1.4142135623730951, 1.9318516525781366];
    let run_biquad = |sig: &[f64], cutoff: f64, inv_q: f64, hp: bool| -> Vec<f64> {
        let k = (std::f64::consts::PI * cutoff.clamp(1.0, fs * 0.49) / fs).tan();
        let k2 = k * k;
        let norm = 1.0 / (1.0 + k * inv_q + k2);
        let (b0, b1, b2) = if hp { (norm, -2.0 * norm, norm) } else { (k2 * norm, 2.0 * k2 * norm, k2 * norm) };
        let a1 = 2.0 * (k2 - 1.0) * norm;
        let a2 = (1.0 - k * inv_q + k2) * norm;
        let pass = |v: &[f64]| -> Vec<f64> {
            let (mut z1, mut z2) = (0.0f64, 0.0f64);
            let mut out = Vec::with_capacity(v.len());
            for &s in v {
                let y = b0 * s + z1;
                z1 = b1 * s - a1 * y + z2;
                z2 = b2 * s - a2 * y;
                out.push(y);
            }
            out
        };
        let mut rev = pass(sig);
        rev.reverse();
        let mut out = pass(&rev);
        out.reverse();
        out
    };
    let mut y = x.to_vec();
    for &iq in &INV_Q {
        y = run_biquad(&y, f_lo, iq, true);
        y = run_biquad(&y, f_hi, iq, false);
    }
    y
}

/// **门禁 3**：6 个倍频程设定不同目标 T60，经 `SpatialRenderer` 冲激响应测得 EDC `T20` 均落在 `±5%` 内。
#[test]
fn per_band_t60_matches_target_within_5_percent() {
    let m = hrtf_map();
    let block = 128usize;
    let target_t60 = [1.20, 1.00, 0.80, 0.65, 0.50, 0.40];
    let cfg = full_room_cfg(target_t60, None, true);
    let mut sp = SpatialRenderer::new(&m, cfg, SpatialConfig { block, fs: FS, ..Default::default() });

    let n_blocks = (3.0 * FS) as usize / block;
    let mut x = vec![0.0f32; block];
    let mut ol = vec![0.0f32; block];
    let mut or = vec![0.0f32; block];
    let mut ir_l = Vec::with_capacity(n_blocks * block);
    let mut ir_r = Vec::with_capacity(n_blocks * block);
    for b in 0..n_blocks {
        x.fill(0.0);
        if b == 0 { x[0] = 1.0; }
        sp.process_into(&x, Quat::IDENTITY, &mut ol, &mut or);
        ir_l.extend(ol.iter().map(|&v| v as f64));
        ir_r.extend(or.iter().map(|&v| v as f64));
    }

    // 双耳能量平均 EDC（L² + R²，减少单实现随机波动，不改变物理衰减率）
    let t20_binaural = |l: &[f64], r: &[f64]| -> f64 {
        let env: Vec<f64> = l.iter().zip(r).map(|(a, b)| (a * a + b * b).sqrt()).collect();
        metrics::t20(&env, FS)
    };

    let mut failures = Vec::new();
    for (bi, &fc) in OCTAVE_CENTERS_HZ.iter().enumerate() {
        let bl = iec_octave_zero_phase(&ir_l, FS, fc);
        let br = iec_octave_zero_phase(&ir_r, FS, fc);
        let tl = metrics::t20(&bl, FS);
        let tr = metrics::t20(&br, FS);
        let tb = t20_binaural(&bl, &br);
        let want = target_t60[bi];
        println!("带 {bi} ({fc:4.0} Hz): 目标={want:.3}s, L={tl:.3}s ({:+.1}%), R={tr:.3}s ({:+.1}%), 双耳={tb:.3}s ({:+.1}%)",
                 (tl / want - 1.0) * 100.0, (tr / want - 1.0) * 100.0, (tb / want - 1.0) * 100.0);
        let rel = (tb - want).abs() / want;
        if !tb.is_finite() || rel >= 0.05 {
            failures.push(format!("{fc} Hz: got {tb:.3}s vs {want:.3}s ({:+.1}%)", (tb / want - 1.0) * 100.0));
        }
    }
    assert!(failures.is_empty(), "以下频带 T20 偏离超过 5%: {}", failures.join("; "));
}

/// **门禁 4**：临界距离 `r_c = √(A/16π)` 处，晚期 FDN 总冲激能量与直达总能量一致（`±1.5 dB`）。
#[test]
fn critical_distance_power_balance() {
    use rart_core::render::stream::StreamEngine;

    let alpha = 0.20f64;
    let s = 150.0f64;
    let v = 120.0f64;
    let a = alpha * s; // 30 m²
    let r_c = (a / (16.0 * std::f64::consts::PI)).sqrt();

    let ab = Absorber::new(vec!["wall".into()], vec![[alpha; N_BANDS]]);
    let late = LateField::new(v, s, &[s], &ab, 343.0);
    let tail = LateTail::build(&late, [0.6; N_BANDS], &OCTAVE_CENTERS_HZ);

    let cfg_dir = EngineConfig {
        direct: Tap::monopole_dir(0.0, r_c, [1.0; N_BANDS], [1.0, 0.0, 0.0], "d"),
        early: vec![], diffuse: vec![], modal: None,
        crossfade_width_oct: 1.0 / 3.0, crossfade_power: true,
        tail: None, late_transition: None,
    };
    let mut cfg_late = cfg_dir.clone();
    cfg_late.direct.gain = [0.0; N_BANDS];
    cfg_late.tail = Some(tail);

    let block = 128usize;
    let n_blocks = (2.0 * FS) as usize / block;
    let run_energy = |cfg: EngineConfig| -> f64 {
        let mut eng = StreamEngine::new(FS, block, cfg);
        let mut x = vec![0.0f64; block];
        let mut e = 0.0f64;
        for b in 0..n_blocks {
            x.fill(0.0);
            if b == 0 { x[0] = 1.0; }
            eng.process_block_into(&x);
            for (sig, _) in eng.out_paths() {
                e += sig.iter().map(|v| v * v).sum::<f64>();
            }
            if let Some(chans) = eng.out_late() {
                e += chans[0].iter().map(|v| v * v).sum::<f64>();
            }
        }
        e
    };
    let e_dir = run_energy(cfg_dir);
    let e_late = run_energy(cfg_late);
    let gap_db = 10.0 * (e_late / e_dir.max(1e-30)).log10();
    println!("临界距离 r_c={r_c:.3}m: E_dir={e_dir:.4e}, E_late={e_late:.4e}, 差={gap_db:+.2} dB");
    assert!(gap_db.abs() < 1.5, "临界距离处直达与晚期能量偏差 {gap_db:+.2} dB ≥ 1.5 dB");
}

/// **门禁 5**：块长无关（64 / 128 / 256）+ 扩散场相干度旋钮单调。
#[test]
fn block_size_invariance_and_coherence_monotonicity() {
    let m = hrtf_map();
    let cfg = full_room_cfg(
        [0.6; N_BANDS],
        Some(LateTransition { transition_s: 0.04, overlap_fraction: 0.5 }),
        false,
    );
    let n_total = 256 * 24;
    let mut st = 0x1234_5678u64;
    let x: Vec<f32> = (0..n_total).map(|_| {
        st ^= st >> 12; st ^= st << 25; st ^= st >> 27;
        ((st.wrapping_mul(0x2545F4914F6CDD1D) >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) as f32
    }).collect();
    let q = Quat::from_ypr_deg(30.0, 0.0, 0.0);

    let run = |block: usize| -> Vec<f32> {
        let mut sp = SpatialRenderer::new(&m, cfg.clone(), SpatialConfig { block, fs: FS, ..Default::default() });
        let mut ol = vec![0.0f32; block];
        let mut or = vec![0.0f32; block];
        let mut out = Vec::with_capacity(n_total);
        for ch in x.chunks_exact(block) {
            sp.process_into(ch, q, &mut ol, &mut or);
            out.extend_from_slice(&ol);
        }
        out
    };
    let y64 = run(64);
    let y128 = run(128);
    let y256 = run(256);
    let peak = y128.iter().fold(0.0f32, |a, &v| a.max(v.abs())).max(1e-30);
    let d64 = y64.iter().zip(&y128).fold(0.0f32, |a, (&u, &v)| a.max((u - v).abs())) / peak;
    let d256 = y256.iter().zip(&y128).fold(0.0f32, |a, (&u, &v)| a.max((u - v).abs())) / peak;
    println!("块长无关：64 vs 128 rel={d64:.2e}, 256 vs 128 rel={d256:.2e}");
    assert!(d64 < 1e-3 && d256 < 1e-3, "块长改变了输出：d64={d64:.2e}, d256={d256:.2e}");

    // 相干度旋钮单调上升（纯晚期）
    let cfg_late = full_room_cfg([0.8; N_BANDS], None, true);
    let mut prev = -1.0f64;
    for &c in &[0.0f64, 0.3, 0.8] {
        let block = 128usize;
        let mut sp = SpatialRenderer::new(
            &m,
            cfg_late.clone(),
            SpatialConfig { block, fs: FS, diffuse_coherence: c, ..Default::default() },
        );
        let mut ol = vec![0.0f32; block];
        let mut or = vec![0.0f32; block];
        let (mut l, mut r) = (Vec::with_capacity(n_total), Vec::with_capacity(n_total));
        for ch in x.chunks_exact(block) {
            sp.process_into(ch, Quat::IDENTITY, &mut ol, &mut or);
            l.extend_from_slice(&ol);
            r.extend_from_slice(&or);
        }
        let coh = interaural_coherence(&l, &r);
        println!("diffuse_coherence={c:.1} ⇒ IACC={coh:.3}");
        assert!(coh > prev, "IACC 未单调上升：{prev:.3} → {coh:.3}");
        prev = coh;
    }
}

/// **门禁 6（硬零分配）**：稳态 + 连续转头触发 HRIR crossfade 期间，堆分配/释放严格为 **0**。
#[test]
fn zero_heap_allocations_steady_state_and_head_turn_crossfade() {
    let m = hrtf_map();
    let block = 128usize;
    let cfg = full_room_cfg(
        [0.8; N_BANDS],
        Some(LateTransition { transition_s: 0.05, overlap_fraction: 0.5 }),
        false,
    );
    let mut sp = SpatialRenderer::new(
        &m,
        cfg,
        SpatialConfig { block, fs: FS, ir_update_deg: 2.0, diffuse_coherence: 0.3, ..Default::default() },
    );
    let x: Vec<f32> = (0..block).map(|k| (k as f32 * 0.07).sin() * 0.25).collect();
    let mut ol = vec![0.0f32; block];
    let mut or = vec![0.0f32; block];

    // 预热 4 块
    for _ in 0..4 {
        sp.process_into(&x, Quat::IDENTITY, &mut ol, &mut or);
    }
    let updates_before = sp.ir_updates;

    // 开启当前线程的硬分配计数：连续 200 块，每块转头 3°（> ir_update_deg=2°），每块触发全部路径 crossfade！
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    DEALLOC_COUNT.store(0, Ordering::SeqCst);
    COUNTING.with(|c| c.set(true));

    let t0 = std::time::Instant::now();
    let n_blocks = 200usize;
    for b in 0..n_blocks {
        let yaw = (b as f64) * 3.0;
        let q = Quat::from_ypr_deg(yaw, 0.0, 0.0);
        sp.process_into(&x, q, &mut ol, &mut or);
    }
    let elapsed = t0.elapsed();

    COUNTING.with(|c| c.set(false));
    let allocs = ALLOC_COUNT.load(Ordering::SeqCst);
    let deallocs = DEALLOC_COUNT.load(Ordering::SeqCst);
    let updates_during = sp.ir_updates - updates_before;
    let us_per_block = elapsed.as_secs_f64() * 1e6 / n_blocks as f64;
    println!(
        "硬零分配门禁（{n_blocks} 块，触发 {updates_during} 次 HRIR crossfade）：\
         allocs={allocs}, deallocs={deallocs}, 平均 {:.1} µs/块（预算 2667 µs）",
        us_per_block
    );
    assert!(updates_during >= 100, "测试期间未真正触发足够多的 HRIR crossfade（仅 {updates_during} 次）");
    assert_eq!(allocs, 0, "热路径（含 HRIR crossfade）发生了 {allocs} 次堆分配！");
    assert_eq!(deallocs, 0, "热路径（含 HRIR crossfade）发生了 {deallocs} 次堆释放！");
    assert!(ol.iter().chain(or.iter()).all(|v| v.is_finite()), "输出含 NaN/Inf");
}

/// **Phase A 门禁 7 (`S-P0-5`)**：启用 `LateTransition: Some(...)` 时，6 带逐带 FDN 输出总能量
/// 必须与无过渡基准及目标 `level_sq` 保持校准（`< 1.0 dB`），即使在短 T60 / 低频长延迟线场景也不得飙升或坍缩。
#[test]
fn fdn_late_transition_energy_calibrated_all_bands() {
    use rart_core::render::late::FdnLate;

    // 涵盖短 T60（0.3s 低频、高衰减）与长 T60（1.5s），测试 6 个倍频程各自独立能量
    let t60s = [0.30, 0.45, 0.65, 0.90, 1.20, 0.50];
    let target_e = [0.04, 0.06, 0.08, 0.10, 0.09, 0.05];
    let win = Some((0.0375, 0.0625)); // 与 CR4 典型 LateTransition 一致
    let block = 128usize;
    let n_blocks = (3.5 * FS) as usize / block;

    for b in 0..N_BANDS {
        let mut level_sq = [0.0f64; N_BANDS];
        level_sq[b] = target_e[b];
        let tail = LateTail {
            t60: t60s,
            tau: std::array::from_fn(|i| t60s[i] / (1e6f64).ln()),
            level_sq,
            from_poles: [true; N_BANDS],
        };
        let mut fdn_ref = FdnLate::new(&tail, FS, 1, 20.0, None);
        let mut fdn_pre = FdnLate::new(&tail, FS, 1, 20.0, win);

        let mut band_in = vec![vec![0.0f64; block]; N_BANDS];
        let mut out_ref = vec![vec![0.0f64; block]; 1];
        let mut out_pre = vec![vec![0.0f64; block]; 1];
        let (mut e_ref, mut e_pre) = (0.0f64, 0.0f64);
        for blk in 0..n_blocks {
            band_in[b].fill(0.0);
            if blk == 0 {
                band_in[b][0] = 1.0;
            }
            fdn_ref.process_bands_into(&band_in, block, &mut out_ref);
            fdn_pre.process_bands_into(&band_in, block, &mut out_pre);
            e_ref += out_ref[0].iter().map(|v| v * v).sum::<f64>();
            e_pre += out_pre[0].iter().map(|v| v * v).sum::<f64>();
        }
        let err_ref_db = 10.0 * (e_ref / target_e[b]).log10();
        let err_pre_db = 10.0 * (e_pre / target_e[b]).log10();
        let gap_db = 10.0 * (e_pre / e_ref.max(1e-30)).log10();
        println!(
            "带 {b} ({:4.0} Hz, T60={:.2}s): target={:.4}, ref={:.4} ({:+.2} dB), pre={:.4} ({:+.2} dB), pre/ref={:+.2} dB",
            OCTAVE_CENTERS_HZ[b], t60s[b], target_e[b], e_ref, err_ref_db, e_pre, err_pre_db, gap_db
        );
        assert!(
            err_pre_db.abs() < 1.0,
            "带 {b} 启用 LateTransition 后能量偏离目标 {err_pre_db:+.2} dB ≥ 1.0 dB"
        );
        assert!(
            gap_db.abs() < 1.0,
            "带 {b} 启用 LateTransition 相对无过渡基准偏离 {gap_db:+.2} dB ≥ 1.0 dB"
        );
    }
}

/// **Phase A 门禁 8 (`S-P0-7`)**：向实时渲染管线注入 `NaN` / `±Inf` 后，
/// 当块与后续块输出必须全部有限，且正常信号能够无污染恢复。
#[test]
fn nan_injection_recovers_to_finite() {
    let m = hrtf_map();
    let block = 128usize;
    let cfg = full_room_cfg(
        [0.8; N_BANDS],
        Some(LateTransition { transition_s: 0.04, overlap_fraction: 0.5 }),
        false,
    );
    let mut sp = SpatialRenderer::new(
        &m,
        cfg,
        SpatialConfig { block, fs: FS, ir_update_deg: 2.0, diffuse_coherence: 0.3, ..Default::default() },
    );
    let mut ol = vec![0.0f32; block];
    let mut or = vec![0.0f32; block];

    let mut bad = vec![0.0f32; block];
    bad[0] = f32::NAN;
    bad[1] = f32::INFINITY;
    bad[2] = f32::NEG_INFINITY;
    bad[3] = 0.5;
    sp.process_into(&bad, Quat::IDENTITY, &mut ol, &mut or);
    assert!(
        ol.iter().chain(or.iter()).all(|v| v.is_finite()),
        "注入 NaN/Inf 的当块输出出现非有限值"
    );

    // 后续持续输入正弦信号，必须全有限且输出非零
    let sine: Vec<f32> = (0..block).map(|k| (k as f32 * 0.1).sin() * 0.2).collect();
    let mut peak = 0.0f32;
    for _ in 0..16 {
        sp.process_into(&sine, Quat::IDENTITY, &mut ol, &mut or);
        assert!(
            ol.iter().chain(or.iter()).all(|v| v.is_finite()),
            "注入 NaN 后的恢复块出现非有限值"
        );
        for &v in ol.iter().chain(or.iter()) {
            peak = peak.max(v.abs());
        }
    }
    assert!(peak > 1e-4, "NaN 注入后引擎锁死为静音 (peak={peak})");
}
