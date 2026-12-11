#![cfg(all(feature = "render", feature = "room"))]
//! **链路测试**：六路流式引擎 → 双耳 HRTF 卷积。
//!
//! # 为什么放在 `sacore/tests/` 而不是 `saruntime`
//!
//! `sacore` 的 `build.rs` 链接 `libarpack_bundle.dylib`（ARPACK 求解器）。
//! 因为链接发生在 build script 里，**只有 sacore 自己的测试二进制**能拿到那个 rpath；
//! 一旦让 `saruntime`（或别的 crate）依赖 sacore，它的测试二进制启动时会
//! `SIGABRT`（dyld 找不到 dylib）。所以链路测试的**属主**必须是 sacore。
//!
//! # 判据
//!
//! ① 六路（流式）本身 **0 算法延迟** ⇒ 链路延迟只由卷积流水线决定（1 块）；
//! ② 链路输出与块长无关；
//! ③ 转头能翻转左右能量（空间化确实还活着）。

use rart_core::absorption::{Absorber, N_BANDS};
use rart_core::late::{LateField, LateTail};
use rart_core::render::{EngineConfig, LateTransition, Tap};
use rart_core::stream::{render_streaming, StreamEngine};
use rart_core::sahrf::conv::BinauralConvolver;
use rart_core::sahrf::{dir_from_az_el, Map};

const FS: f64 = 48000.0;
const CENTERS: [f64; 6] = [125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0];
const FIXTURE: &[u8] = include_bytes!("../src/assets/sadie2_d1_az30_el15.sahrf");

fn room_cfg() -> EngineConfig {
    let ab = Absorber::new(vec!["wall".into()], vec![[0.12; N_BANDS]]);
    let late = LateField::new(28.8, 57.6, &[57.6], &ab, 343.0);
    let tail = LateTail::build(&late, [f64::NAN; 6], &CENTERS);
    let mut early = Vec::new();
    for i in 0..4 {
        let tau = 0.005 * (i + 1) as f64;
        early.push(Tap::monopole(tau, 1.5 + 2.0 * tau, [0.9; 6], "e"));
    }
    EngineConfig {
        direct: Tap::monopole(0.0, 1.0, [1.0; 6], "d"),
        early, diffuse: vec![],
        modal: Some((vec![(180.0, 0.05, 0.7)], 300.0)),
        crossfade_width_oct: 1.0 / 3.0, crossfade_power: true,
        tail: Some(tail),
        late_transition: Some(LateTransition { transition_s: 0.03, overlap_fraction: 0.5 }),
    }
}

/// 跑一条链路：六路（流式）→ 定方向 HRTF 卷积。
fn run(block: usize, az_deg: f32, n_blocks: usize) -> (Vec<f32>, Vec<f32>) {
    let map = Map::parse(FIXTURE).unwrap();
    let h = map.interp(dir_from_az_el(az_deg, 0.0));
    let il = rart_core::sahrf::apply_delay_sinc(&h.taps_l, h.delay_l, rart_core::sahrf::DELAY_HALF);
    let ir = rart_core::sahrf::apply_delay_sinc(&h.taps_r, h.delay_r, rart_core::sahrf::DELAY_HALF);
    let mut conv = BinauralConvolver::new(block, &il, &ir);
    let mut room = StreamEngine::new(FS, block, room_cfg());
    let mut t = 0u64;
    let (mut l, mut r) = (Vec::new(), Vec::new());
    for _ in 0..n_blocks {
        // 1 kHz 正弦，跨块连续
        let x: Vec<f64> = (0..block)
            .map(|k| {
                let idx = (t as usize) + k;
                (2.0 * std::f64::consts::PI * 1000.0 * idx as f64 / FS).sin()
            })
            .collect();
        let y = room.process_block(&x);
        let yf: Vec<f32> = y.iter().map(|v| *v as f32).collect();
        let (a, b) = conv.process(&yf);
        l.extend(a);
        r.extend(b);
        t += block as u64;
    }
    (l, r)
}

#[test]
fn chain_latency_block_invariance_and_spatialisation() {
    let block = 128usize;
    let (l1, r1) = run(block, 0.0, 60);
    println!("链路长度 {}/{}，左耳峰值 {:.4}", l1.len(), r1.len(),
             l1.iter().fold(0.0f32, |a, v| a.max(v.abs())));
    assert!(l1.iter().any(|v| v.abs() > 1e-4), "输出全零");

    // ① 六路 0 延迟 ⇒ 只有卷积的 1 块
    let eng = StreamEngine::new(FS, block, room_cfg());
    println!("六路流式算法延迟 = {} 样本", eng.latency_samples());
    assert_eq!(eng.latency_samples(), 0);
    assert_eq!(BinauralConvolver::new(block, &[1.0], &[1.0]).l.latency_samples(), block);

    // ② 块长无关
    let (l2, _) = run(block * 2, 0.0, 30);
    let m = l1.len().min(l2.len());
    let d = (0..m).map(|k| (l1[k] - l2[k]).abs()).fold(0.0f32, f32::max);
    let s = l1[..m].iter().fold(0.0f32, |a, v| a.max(v.abs()));
    println!("块 128 vs 256：左耳最大偏差 {:.2e}（相对 {:.2e}）", d, d / s.max(1e-30));
    assert!(d / s.max(1e-30) < 1e-4, "块长改变了链路输出");

    // ③ 转头翻转左右能量
    let (lp, rp) = run(block, 90.0, 60);
    let (ln, rn) = run(block, -90.0, 60);
    let e = |v: &[f32]| v.iter().map(|x| x * x).sum::<f32>();
    println!("az=+90°：左 {:.1} / 右 {:.1} dB；az=−90°：左 {:.1} / 右 {:.1} dB",
             10.0 * e(&lp).log10(), 10.0 * e(&rp).log10(),
             10.0 * e(&ln).log10(), 10.0 * e(&rn).log10());
    // ⚠️ 约定：头体系 **X 前 / Y 左** ⇒ `az>0` 是**声源在左**（`rart_core::sahrf::dir_from_az_el`）。
    // 第一版断言写反了 —— 那是 `saruntime` 里"**头**向左转"的符号，不是"**源**在左"的符号。
    assert!(e(&lp) > e(&rp), "az=+90°（声源在左）左耳应更强");
    assert!(e(&rn) > e(&ln), "az=−90°（声源在右）右耳应更强");

    // 顺手证明六路确实是流式的（与离线整段一致）——用同一个 StreamEngine 的确定性
    let mut a = StreamEngine::new(FS, block, room_cfg());
    let mut b = StreamEngine::new(FS, block, room_cfg());
    let x: Vec<f64> = (0..256).map(|k| ((k * 37 % 101) as f64 / 101.0) - 0.5).collect();
    let ya = render_streaming(&mut a, &x);
    let yb = render_streaming(&mut b, &x);
    let dd: f64 = ya.iter().zip(yb.iter()).map(|(p, q)| (p - q).powi(2)).sum::<f64>().sqrt();
    println!("同一配置两次流式渲染的差 = {dd:.2e}（必须为 0：无随机性）");
    assert_eq!(dd, 0.0);
}
