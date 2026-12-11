#![cfg(all(feature = "render", feature = "room"))]
//! **性能基准**（`PLAN18 §21`）：把关键模块的实时因子（RTF）量出来，跟"能不能实时"这条硬线比。
//!
//! ```text
//! cargo test --release --test bench -- --ignored --nocapture
//! ```
//!
//! # 为什么用 RTF 而不是"ns/样本"
//!
//! `RTF = 处理 1 秒音频花掉的时间 / 1 秒`。**RTF < 1 才叫能实时**，
//! 而预算要按最坏情形算：48 kHz、块 128（**2.67 ms 一块**）。
//!
//! # 跟"对标竞品"怎么比（诚实说明）
//!
//! SteamAudio 的核心是 ISPC + Embree 多线程、RAC 是 C++ 单线程块处理，两者都**跑不起来**在
//! 本机直接对比（一个要 ispc/Embree，一个要 LGPL dylib + 完整场景）。所以本基准只报**绝对成本**
//! 与**预算余量**，再在文档里与它们的公开设计口径对照（`§21`）。
//! 不写"我们比 X 快 N 倍"这种没法证的结论。

use std::time::Instant;

use rart_core::absorption::{Absorber, N_BANDS};
use rart_core::late::{LateField, LateTail};
use rart_core::render::{LateTransition, Tap};
use rart_core::split::Lr4Split;
use rart_core::stream::StreamEngine;
use rart_core::saheadpose::math::Quat;
use rart_core::sahrf::conv::{BinauralConvolver, Convolver};
use rart_core::sahrf::Map;

const FS: f64 = 48000.0;
const BLOCK: usize = 128;
const CENTERS: [f64; 6] = [125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0];
const FIXTURE: &[u8] = include_bytes!("../src/assets/sadie2_d1_az30_el15.sahrf");

/// 1 秒音频对应的"实时预算"（ns）。
const BUDGET_NS: f64 = 1e9;
/// 一块（`BLOCK` 样本）的预算（ns）。
fn block_budget_ns() -> f64 { BUDGET_NS * BLOCK as f64 / FS }

/// 计时：预热 + 取多次的**中位数**（抖动大的机器上也稳）。
fn bench<F: FnMut()>(iters: usize, mut f: F) -> f64 {
    for _ in 0..(iters / 4).max(1) { f() }
    let mut ts = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t = Instant::now();
        f();
        ts.push(t.elapsed().as_nanos() as f64);
    }
    ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
    ts[ts.len() / 2]
}

fn report(name: &str, per_block_ns: f64, samples_per_call: usize) {
    let ns_per_sample = per_block_ns / samples_per_call as f64;
    let rtf = ns_per_sample * FS / BUDGET_NS;
    let margin = block_budget_ns() / per_block_ns;
    println!("{:38} {:>10.1} µs/块 {:>9.1} ns/样本  RTF {:>6.3}  余量 {:>6.1}×",
             name, per_block_ns / 1e3, ns_per_sample, rtf, margin);
}

fn rand_block(n: usize, seed: u64) -> Vec<f64> {
    let mut s = seed | 1;
    (0..n).map(|_| {
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        ((s.wrapping_mul(0x2545F4914F6CDD1D) >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }).collect()
}

fn room_cfg(n_early: usize) -> rart_core::render::EngineConfig {
    let ab = Absorber::new(vec!["wall".into()], vec![[0.12; N_BANDS]]);
    let late = LateField::new(28.8, 57.6, &[57.6], &ab, 343.0);
    let tail = LateTail::build(&late, [f64::NAN; 6], &CENTERS);
    let mut early = Vec::new();
    for i in 0..n_early {
        let tau = 0.004 * (i + 1) as f64;
        let az = (i as f64) * 0.7;
        early.push(Tap::monopole_dir(tau, 1.5 + 2.0 * tau, [0.9; 6],
                                     [az.cos(), az.sin(), 0.2], "e"));
    }
    rart_core::render::EngineConfig {
        direct: Tap::monopole_dir(0.0, 1.0, [1.0; 6], [1.0, 0.0, 0.0], "d"),
        early, diffuse: vec![], modal: Some((vec![(180.0, 0.05, 0.7), (320.0, 0.05, 0.5)], 400.0)),
        crossfade_width_oct: 1.0 / 3.0, crossfade_power: true,
        tail: Some(tail),
        late_transition: Some(LateTransition { transition_s: 0.03, overlap_fraction: 0.5 }),
    }
}

/// **模块级 RTF**：分带 / 卷积 / 六路 / 逐路空间化。
#[test]
#[ignore = "性能基准：cargo test --release --test bench -- --ignored --nocapture"]
fn rtf_of_key_modules() {
    println!("\n=== 关键模块 RTF（48 kHz，块 {BLOCK}）===");
    println!("{:38} {:>14} {:>16} {:>10} {:>9}", "模块", "每块耗时", "每样本", "RTF", "余量");

    // ① 六带分带（42 个二阶节）
    let sp = Lr4Split::new(FS, CENTERS);
    let x = rand_block(BLOCK, 7);
    let t = bench(2000, || { let _ = sp.analyze(&x); });
    report("Lr4Split::analyze（六带全通补偿）", t, BLOCK);

    // ①b 流式分带（process_into：零分配）
    let mut ss = rart_core::stream::StreamSplit::new(FS, CENTERS);
    let t = bench(2000, || { ss.process_into(&x); });
    report("StreamSplit::process_into（零分配）", t, BLOCK);

    // ② 双耳卷积（320 拍，3 分区）
    let m = Map::parse(FIXTURE).unwrap();
    let h = m.interp([1.0, 0.0, 0.0]);
    let il = rart_core::sahrf::apply_delay_sinc(&h.taps_l, h.delay_l, rart_core::sahrf::DELAY_HALF);
    let ir = rart_core::sahrf::apply_delay_sinc(&h.taps_r, h.delay_r, rart_core::sahrf::DELAY_HALF);
    let mut conv = BinauralConvolver::new(BLOCK, &il, &ir);
    let xf: Vec<f32> = x.iter().map(|v| *v as f32).collect();
    let t = bench(3000, || { let _ = conv.process(&xf); });
    report("BinauralConvolver（320 拍×2 耳）", t, BLOCK);

    // ③ 单耳卷积（用于成本拆分）
    let mut c1 = Convolver::new(BLOCK, &il);
    let t = bench(3000, || { let _ = c1.process(&xf); });
    report("Convolver（单耳 320 拍）", t, BLOCK);

    // ④ 六路流式（直达 + 8 早期 + 模态 + 尾巴 + 时域交叉）
    let mut eng = StreamEngine::with_late_channels(FS, BLOCK, room_cfg(8), 2);
    let t = bench(500, || { let _ = eng.process_block(&x); });
    report("StreamEngine（10 路 + 2ch 尾巴）", t, BLOCK);

    // ⑤ 逐路空间化（每路一个 HRTF 卷积 + 扩散场尾巴）
    let mut sr = rart_core::spatial::SpatialRenderer::new(
        &m, room_cfg(8), rart_core::spatial::SpatialConfig { block: BLOCK, ..Default::default() });
    let q = Quat::IDENTITY;
    let t = bench(300, || { let _ = sr.process(&xf, q); });
    report("SpatialRenderer（逐路 HRTF + 扩散场）", t, BLOCK);
    println!("   （其中 {} 条路各 1 个双耳卷积 ⇒ 卷积器总数 = 路数 + 2）", sr.n_paths());

    // ⑥ 遮挡判定（O(三角形数) —— 量化"要不要上 BVH"）
    use rart_core::sageo::edges::{blocked, extract_edges};
    use rart_core::sageo::obj::MeshData;
    for n_tri in [12usize, 200, 2000] {
        let mut mesh = MeshData::default();
        // 造 n_tri 块随机薄片屏
        for i in 0..n_tri {
            let b = mesh.verts.len() as u32;
            let z = -2.0 + 0.001 * i as f64;
            for v in [[0.0, 0.0, z], [1.0, 0.0, z], [1.0, 1.0, z]] { mesh.verts.push(v) }
            mesh.faces.push([b, b + 1, b + 2]);
            mesh.mats.push("s".into());
            mesh.patches.push(0);
        }
        // ⚠️ `[踩过]` 射线要**故意打空**：第一版让射线穿过三角形中心 ⇒ `blocked` 命中第一块
        // 就返回 ⇒ 量到 0.0 µs（看着像"免费"）。这里走 x=−50 的路径，扫完整张网格。
        let t = bench(200, || { let _ = blocked(&mesh, [-50.0, 0.5, -3.0], [-50.0, 0.5, 3.0], None); });
        println!("{:38} {:>10.1} µs/次（{} 三角形）", "blocked() 全网格扫描", t / 1e3, n_tri);
        let _ = extract_edges(&mesh, 1.0);
    }
    // ⑦ BVH vs 暴力扫描（`PLAN18 §20` P0-3）
    use rart_core::sageo::bvh::{Bvh, Occluder};
    println!("\n=== 遮挡判定：暴力 vs BVH ===");
    println!("{:>10}{:>11}{:>11}{:>11}{:>11}{:>9}", "三角形", "建树", "暴力(命中)", "BVH(命中)", "加速", "节点数");
    for n_tri in [200usize, 2000, 20000, 200000] {
        // 造一张"墙面细分"网格：三角形小、排布规整（最不利于 BVH 的退化情形也能量）
        let mut mesh = rart_core::sageo::obj::MeshData::default();
        let side = (n_tri / 2).max(1);
        let cols = (side as f64).sqrt().ceil() as usize;
        let mut made = 0usize;
        'outer: for i in 0..cols {
            for j in 0..cols {
                for quad in 0..2 {
                    let b = mesh.verts.len() as u32;
                    let (x0, y0) = (i as f64 * 0.02, j as f64 * 0.02);
                    let (x1, y1) = (x0 + 0.02, y0 + 0.02);
                    let z = 0.0;
                    if quad == 0 {
                        for v in [[x0, y0, z], [x1, y0, z], [x1, y1, z]] { mesh.verts.push(v) }
                    } else {
                        for v in [[x0, y0, z], [x1, y1, z], [x0, y1, z]] { mesh.verts.push(v) }
                    }
                    mesh.faces.push([b, b + 1, b + 2]);
                    mesh.mats.push("w".into());
                    mesh.patches.push(0);
                    made += 1;
                    if made >= n_tri { break 'outer }
                }
            }
        }
        let mesh = &mesh;
        let t_build = bench(5, || { let _ = Bvh::build(mesh); });
        let occ = Occluder::new(mesh);
        // 射线故意打空（穿过网格外的空域，逼它走完整棵树）
        // ⚠️ `[踩过]` 必须量**命中**的射线：量"打空"会量到根节点 AABB 拒绝（O(1)），
        // 把加速比虚高上千倍（第一版在 x=y=−9 处打空，得 19 000×，毫无意义）。
        // 命中射线才会走完整棵树到叶子 —— 那才是真实工作负载的上界。
        let hit = {
            let [a, b, c] = mesh.tri(mesh.num_triangles() / 2);
            [(a[0] + b[0] + c[0]) / 3.0, (a[1] + b[1] + c[1]) / 3.0, 0.0]
        };
        let p = [hit[0], hit[1], -3.0];
        let q = [hit[0], hit[1], 3.0];
        let t_brute = bench(200, || { let _ = rart_core::sageo::edges::blocked(mesh, p, q, None); });
        let t_bvh = bench(2000, || { let _ = occ.blocked(p, q, None); });
        println!("{:>10}{:>10.1}µs{:>10.1}µs{:>10.2}µs{:>10.0}×{:>9}",
                 mesh.num_triangles(), t_build / 1e3, t_brute / 1e3, t_bvh / 1e3,
                 t_brute / t_bvh.max(1e-9), occ.bvh.node_count());
    }

    println!();
}
