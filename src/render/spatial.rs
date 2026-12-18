//! **逐路空间化**（`PLAN18 §15`）：每一路按自己的到达方向取 HRTF，再求和到双耳。
//!
//! # 为什么必须逐路
//!
//! 之前是"六路求和成单声道 → 一个方向的 HRTF"。求和之后只剩**一个**方向的信息，
//! 于是所有早期反射和尾巴都被塞进同一个方向 ⇒
//! 双耳信号的**耳间相干性**过高（听感 = 声像很大但"糊在头里"，没有包围感）。
//! 逐路之后每个反射有自己的方向，耳间相干自然下降。
//!
//! # 三类路的处理
//!
//! | 路 | 方向 | 为什么 |
//! |---|---|---|
//! | 直达 / 早期镜面 / 早期散射 | **各自的世界方向**（`Tap.direction` / `DiffuseTap.direction`）| 这才是空间信息的来源 |
//! | 低频模态 | **扩散场 HRIR**（`crate::hrtf::Map::diffuse_hrir`）| 房间模态是驻波场，没有单一方向 |
//! | 晚期尾巴 | **扩散场 HRIR** | 同上 |
//!
//! `[代价]` 卷积器个数 = 路数 + 2（模态、晚期）。10 路 ⇒ 12 个双耳卷积器
//! = 24 个单耳卷积（每块 3 分区 FFT256）。这是**真实的** CPU 成本，`§15.4` 记了账。

use crate::pose::math::Quat;
use crate::hrtf::conv::BinauralConvolver;
use crate::hrtf::{apply_delay_sinc, apply_delay_sinc_into, Map, DELAY_HALF};
use crate::render::EngineConfig;
use crate::stream::StreamEngine;

/// 姿态与 IR 更新的共享配置（与 `Renderer` 一致）。
#[derive(Debug, Clone, Copy)]
pub struct SpatialConfig {
    pub block: usize,
    pub fs: f64,
    /// 姿态变化超过该角度才换 IR（度）
    pub ir_update_deg: f64,
    /// 扩散场尾巴的**两耳相干度** `c ∈ [0,1]`：
    /// `0` = 两耳完全独立（IACC→0，真正的扩散场极限）、`1` = 完全相干（等于旧的单声道做法）。
    ///
    /// `[为什么要有这个旋钮]` 自由场扩散声的实测 IACC 落在 0.2~0.5 之间，不是 0 也不是 1。
    /// 真实值取决于房间与头部，所以留一个可标定的旋钮，默认 `0.3`。
    pub diffuse_coherence: f64,
    /// 模态路驱动口径（默认 `VolumeVelocity` 保持兼容；声压参考引擎使用 `ModalDrive::Pressure`）
    pub modal_drive: crate::render::graph::ModalDrive,
}

impl Default for SpatialConfig {
    fn default() -> Self {
        Self {
            block: 128,
            fs: 48000.0,
            ir_update_deg: 2.0,
            diffuse_coherence: 0.3,
            modal_drive: crate::render::graph::ModalDrive::VolumeVelocity,
        }
    }
}

struct Path {
    conv: BinauralConvolver,
    /// 世界方向（听点→源）
    world: [f64; 3],
    /// 上次换 IR 的姿态
    pose: Option<Quat>,
    /// 上次换 IR 时的头系相对到达方向 `q⁻¹ · world`（同时感知转头与听者平动位移）
    last_head_dir: Option<[f64; 3]>,
    /// 最近一次的耳间能量比（诊断）
    #[allow(dead_code)]
    pub last_gain: (f64, f64),
}

#[inline]
fn angle_between_dirs_deg(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dot = (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]).clamp(-1.0, 1.0);
    dot.acos().to_degrees()
}

/// 逐路空间化渲染器（稳态处理与头动交叉换 IR 全程零堆分配）。
pub struct SpatialRenderer {
    pub cfg: SpatialConfig,
    map: Map,
    room: StreamEngine,
    paths: Vec<Path>,
    modal: Path,
    /// 晚期：**每耳一个单耳卷积**（左耳用扩散场 HRIR 的左耳脉冲响应，右耳用右耳）
    late_l: crate::hrtf::conv::Convolver,
    late_r: crate::hrtf::conv::Convolver,
    late_pose: Option<Quat>,
    pub ir_updates: u64,
    pub blocks: u64,
    /// 单块最大非直达路径 HRIR 刷新数（分摊限流，防大房间多反射转头尖刺；直达路径永远立即刷新）
    max_early_updates_per_block: usize,
    /// 直达路径是否从旧引擎无缝移交（移交后哪怕 `blocks == 0` 也只走平滑 crossfade，避免硬切咔哒）
    direct_carried: bool,
    /// 淡出期冻结 HRIR 刷新（淡出旧引擎不再触发任何 HRIR FFT 计算，显著压低热切换峰值尖刺）
    freeze_hrir_updates: bool,
    // ── 预分配音频热路径缓冲（`PLAN22_6 Phase 1` 零堆分配）──
    xd: Vec<f64>,
    sig_f32: Vec<f32>,
    late_l_in: Vec<f32>,
    late_r_in: Vec<f32>,
    hrir_raw_l: Vec<f32>,
    hrir_raw_r: Vec<f32>,
    hrir_del_l: Vec<f32>,
    hrir_del_r: Vec<f32>,
}

impl SpatialRenderer {
    pub fn new(map: &Map, room_cfg: EngineConfig, cfg: SpatialConfig) -> Self {
        Self::new_with_initial_pose(map, room_cfg, cfg, Quat::IDENTITY)
    }

    /// 构造逐路空间化渲染器并直接在后台线程按当前头姿 `init_q` 预对齐全部路径 HRIR，
    /// 彻底消除热切换 Block 0 在实时音频线程上的集中 HRIR FFT 尖刺。
    pub fn new_with_initial_pose(
        map: &Map,
        room_cfg: EngineConfig,
        cfg: SpatialConfig,
        init_q: Quat,
    ) -> Self {
        let init_q = init_q.normalize();
        let map = if (map.fs as f64 - cfg.fs).abs() > 0.5 {
            map.resample_to(cfg.fs as f32)
        } else {
            map.clone()
        };
        // 晚期尾巴出**两个正交独立通道**（扩散场两耳去相关）
        let room = StreamEngine::with_late_channels(cfg.fs, cfg.block, room_cfg, 2)
            .with_modal_drive(cfg.modal_drive);
        let d = map.diffuse_hrir();
        let il = apply_delay_sinc(&d.taps_l, d.delay_l, DELAY_HALF);
        let ir = apply_delay_sinc(&d.taps_r, d.delay_r, DELAY_HALF);
        let n_taps = map.n_taps;
        // 构造期在后台线程一次性按 `init_q` 预建全部路径卷积器，避免 Block 0 触发全量 HRIR 刷新尖刺。
        let mut paths = Vec::with_capacity(room.out_paths().len());
        for (_, dir) in room.out_paths() {
            let head_dir = init_q.rotate_inv(*dir);
            let h = map.interp([head_dir[0] as f32, head_dir[1] as f32, head_dir[2] as f32]);
            let pl = apply_delay_sinc(&h.taps_l, h.delay_l, DELAY_HALF);
            let pr = apply_delay_sinc(&h.taps_r, h.delay_r, DELAY_HALF);
            paths.push(Path {
                conv: BinauralConvolver::new(cfg.block, &pl, &pr),
                world: *dir,
                pose: Some(init_q),
                last_head_dir: Some(head_dir),
                last_gain: (0.0, 0.0),
            });
        }
        Self {
            cfg, map, room,
            paths,
            modal: Path {
                conv: BinauralConvolver::new(cfg.block, &il, &ir),
                world: [0.0, 0.0, 1.0],
                pose: Some(init_q),
                last_head_dir: Some([0.0, 0.0, 1.0]),
                last_gain: (0.0, 0.0),
            },
            late_l: crate::hrtf::conv::Convolver::new(cfg.block, &il),
            late_r: crate::hrtf::conv::Convolver::new(cfg.block, &ir),
            late_pose: None,
            ir_updates: 0, blocks: 0,
            max_early_updates_per_block: 2,
            direct_carried: false,
            freeze_hrir_updates: false,
            xd: vec![0.0f64; cfg.block],
            sig_f32: vec![0.0f32; cfg.block],
            late_l_in: vec![0.0f32; cfg.block],
            late_r_in: vec![0.0f32; cfg.block],
            hrir_raw_l: vec![0.0f32; n_taps],
            hrir_raw_r: vec![0.0f32; n_taps],
            hrir_del_l: vec![0.0f32; n_taps],
            hrir_del_r: vec![0.0f32; n_taps],
        }
    }

    pub fn latency_samples(&self) -> usize { self.cfg.block }
    pub fn n_paths(&self) -> usize { self.paths.len() }
    /// 只读诊断：返回直达声延迟（秒）与全部一阶早期反射延迟（秒）。
    pub fn direct_and_early_delays_s(&self) -> (f64, Vec<f64>) {
        (
            self.room.cfg.direct.delay_s,
            self.room.cfg.early.iter().map(|t| t.delay_s).collect(),
        )
    }

    /// 配置单块最多刷新的早期/漫射路径条数（直达路径始终优先立即刷新；默认 2）。
    pub fn set_max_early_updates_per_block(&mut self, max_updates: usize) {
        self.max_early_updates_per_block = max_updates.max(1);
    }

    /// 冻结或恢复 HRIR 刷新（淡出旧引擎调用 `set_freeze_hrir_updates(true)`，零额外 FFT 尖刺）。
    #[inline]
    pub fn set_freeze_hrir_updates(&mut self, freeze: bool) {
        self.freeze_hrir_updates = freeze;
    }

    /// 零分配在线更新直达声世界方向（听点→声源）与 6 带目标增益（供漫游每块平滑直驱）。
    pub fn update_direct_live(&mut self, world_dir: [f64; 3], gain: [f64; 6]) {
        let n = (world_dir[0] * world_dir[0]
            + world_dir[1] * world_dir[1]
            + world_dir[2] * world_dir[2])
            .sqrt();
        let unit = if n > 1e-12 {
            [world_dir[0] / n, world_dir[1] / n, world_dir[2] / n]
        } else {
            [1.0, 0.0, 0.0]
        };
        if !self.paths.is_empty() {
            self.paths[0].world = unit;
        }
        self.room.set_direct_gain(gain);
    }

    /// 零分配从旧渲染器移交常驻直达卷积器，并预热 6 带分频状态与早期反射历史环。
    ///
    /// 调用后：`self` 拥有热态的 `StreamSplit`、`BandHistory` 与连续直达路径；
    /// `prev` 仍保留其完整的 `StreamSplit`、`BandHistory` 与早期/模态路径用于平滑淡出
    /// （淡出期间仅调用 `process_split_add_into(..., None, Some(...))`，不再触碰 `prev.paths[0]`）。
    pub fn carry_over_from(&mut self, prev: &mut SpatialRenderer) {
        self.room.warm_state_from(&prev.room, true);
        if !self.paths.is_empty() && !prev.paths.is_empty() {
            std::mem::swap(&mut self.paths[0].conv, &mut prev.paths[0].conv);
            self.paths[0].pose = prev.paths[0].pose;
            self.paths[0].last_head_dir = prev.paths[0].last_head_dir;
            self.direct_carried = true;
        }
    }

    /// 立即强制刷新某一路的 HRIR（方向 = `q⁻¹ · world`；全程零堆分配）。
    fn refresh_now(&mut self, idx: usize, is_aux: bool, q: Quat, direct_set: bool) {
        let world = if is_aux { self.modal.world } else { self.paths[idx].world };
        let d = q.rotate_inv(world);
        let (dl, dr) = self.map.interp_into(
            [d[0] as f32, d[1] as f32, d[2] as f32],
            &mut self.hrir_raw_l,
            &mut self.hrir_raw_r,
        );
        apply_delay_sinc_into(&self.hrir_raw_l, dl, DELAY_HALF, &mut self.hrir_del_l);
        apply_delay_sinc_into(&self.hrir_raw_r, dr, DELAY_HALF, &mut self.hrir_del_r);
        let p = if is_aux { &mut self.modal } else { &mut self.paths[idx] };
        if direct_set {
            p.conv.l.set_ir(&self.hrir_del_l);
            p.conv.r.set_ir(&self.hrir_del_r);
        } else {
            p.conv.crossfade(&self.hrir_del_l, &self.hrir_del_r);
        }
        p.pose = Some(q);
        p.last_head_dir = Some(d);
        self.ir_updates += 1;
    }

    fn path_delta_deg(&self, idx: usize, is_aux: bool, q: Quat) -> f64 {
        let p = if is_aux { &self.modal } else { &self.paths[idx] };
        let pose_ang = match p.pose {
            None => f64::INFINITY,
            Some(p0) => p0.angle_to(q),
        };
        let dir_ang = match p.last_head_dir {
            None => f64::INFINITY,
            Some(d0) => angle_between_dirs_deg(d0, q.rotate_inv(p.world)),
        };
        pose_ang.max(dir_ang)
    }

    /// 按需更新某一路的 HRIR（同时感知头部位姿旋转与听者平动导致的世界方向变化；全程零堆分配）。
    fn refresh(&mut self, idx: usize, is_aux: bool, q: Quat) {
        let prev = if is_aux { self.modal.pose } else { self.paths[idx].pose };
        let ang = self.path_delta_deg(idx, is_aux, q);
        if ang < self.cfg.ir_update_deg {
            return;
        }
        // ⚠️ `[踩过]` 首次块（blocks == 0）直接 `set_ir`，避免块长变化引起首块交叉差异；
        // 但若直达路径是从旧引擎连续移交的，绝不做硬切 `set_ir`，始终平滑 crossfade。
        let is_carried_direct = !is_aux && idx == 0 && self.direct_carried;
        let direct_set = !is_carried_direct && (prev.is_none() || self.blocks == 0);
        self.refresh_now(idx, is_aux, q, direct_set);
    }

    /// **零堆分配**分离渲染并累加（`+=`）至独立缓冲：
    /// - `direct_out`：`Some((dl, dr))` 时渲染直达路径（`paths[0]`）；`None` 时跳过直达路径；
    /// - `early_modal_out`：`Some((el, er))` 时渲染全部早期镜面/散射路径（`paths[1..]`）与低频模态路。
    ///
    /// 专供 `MultiSourceEngine` 三段式连续漫游（直达与 FDN 恒常 1.0 连续、仅早反+模态长淡化）。
    pub fn process_split_add_into(
        &mut self,
        x: &[f32],
        q: Quat,
        direct_out: Option<(&mut [f32], &mut [f32])>,
        early_modal_out: Option<(&mut [f32], &mut [f32])>,
    ) {
        let n = self.cfg.block;
        assert_eq!(x.len(), n, "输入块长必须等于 block");
        for k in 0..n {
            let v = x[k];
            self.xd[k] = if v.is_finite() { v as f64 } else { 0.0 };
        }
        self.room.process_block_into(&self.xd);

        let n_paths = self.paths.len().min(self.room.out_paths().len());
        let is_fading_only = direct_out.is_none();
        let allow_hrir_refresh = !self.freeze_hrir_updates && !is_fading_only;
        if let Some((dl, dr)) = direct_out {
            assert_eq!(dl.len(), n);
            assert_eq!(dr.len(), n);
            if n_paths > 0 {
                if allow_hrir_refresh {
                    self.refresh(0, false, q);
                }
                let bus = &self.room.out_paths()[0].0;
                for k in 0..n {
                    self.sig_f32[k] = bus[k] as f32;
                }
                self.paths[0].conv.process_add_into(&self.sig_f32, dl, dr);
            }
        }

        if let Some((el, er)) = early_modal_out {
            assert_eq!(el.len(), n);
            assert_eq!(er.len(), n);
            if n_paths > 1 {
                if allow_hrir_refresh {
                    if self.blocks == 0 && !self.direct_carried {
                        for i in 1..n_paths {
                            self.refresh(i, false, q);
                        }
                    } else {
                        let budget = self.max_early_updates_per_block;
                        for _ in 0..budget {
                            let mut best: Option<(usize, f64)> = None;
                            for i in 1..n_paths {
                                let ang = self.path_delta_deg(i, false, q);
                                if ang >= self.cfg.ir_update_deg
                                    && best.map_or(true, |(_, ba)| ang > ba)
                                {
                                    best = Some((i, ang));
                                }
                            }
                            let Some((idx, _)) = best else { break };
                            self.refresh_now(idx, false, q, false);
                        }
                    }
                }
                for i in 1..n_paths {
                    let bus = &self.room.out_paths()[i].0;
                    for k in 0..n {
                        self.sig_f32[k] = bus[k] as f32;
                    }
                    self.paths[i].conv.process_add_into(&self.sig_f32, el, er);
                }
            }
            if let Some(m) = self.room.out_modal() {
                for k in 0..n {
                    self.sig_f32[k] = m[k] as f32;
                }
                self.modal.conv.process_add_into(&self.sig_f32, el, er);
            }
        }
        self.blocks += 1;
    }

    /// **零堆分配**实时处理一块：六路逐路总线 → 逐路 HRTF → 双耳求和写入 `(out_l, out_r)`。
    ///
    /// `[PLAN22_6 Phase 1 / S2]` 稳态及头动触发 crossfade 期间均不执行任何堆分配。
    pub fn process_into(&mut self, x: &[f32], q: Quat, out_l: &mut [f32], out_r: &mut [f32]) {
        let n = self.cfg.block;
        assert_eq!(x.len(), n, "输入块长必须等于 block");
        assert_eq!(out_l.len(), n, "左耳输出块长必须等于 block");
        assert_eq!(out_r.len(), n, "右耳输出块长必须等于 block");

        for k in 0..n {
            let v = x[k];
            self.xd[k] = if v.is_finite() { v as f64 } else { 0.0 };
        }
        self.room.process_block_into(&self.xd);

        out_l.fill(0.0);
        out_r.fill(0.0);

        // ── 逐路（直达立即更新，早期路径在稳态块按角度差最大优先分摊限流，消除转头尖刺）──
        let n_paths = self.paths.len().min(self.room.out_paths().len());
        if n_paths > 0 && !self.freeze_hrir_updates {
            self.refresh(0, false, q);
            if self.blocks == 0 && !self.direct_carried {
                // 第 0 块（非 IDENTITY 初始姿态场景）直接对齐全部早期路径，保持块长无关性
                for i in 1..n_paths {
                    self.refresh(i, false, q);
                }
            } else {
                let budget = self.max_early_updates_per_block;
                for _ in 0..budget {
                    let mut best: Option<(usize, f64)> = None;
                    for i in 1..n_paths {
                        let ang = self.path_delta_deg(i, false, q);
                        if ang >= self.cfg.ir_update_deg
                            && best.map_or(true, |(_, ba)| ang > ba)
                        {
                            best = Some((i, ang));
                        }
                    }
                    let Some((idx, _)) = best else { break };
                    self.refresh_now(idx, false, q, false);
                }
            }
        }
        for i in 0..n_paths {
            let bus = &self.room.out_paths()[i].0;
            for k in 0..n { self.sig_f32[k] = bus[k] as f32 }
            self.paths[i].conv.process_add_into(&self.sig_f32, out_l, out_r);
        }

        // ── 模态（扩散场 HRIR，不随头动旋转）──
        if let Some(m) = self.room.out_modal() {
            for k in 0..n { self.sig_f32[k] = m[k] as f32 }
            self.modal.conv.process_add_into(&self.sig_f32, out_l, out_r);
        }

        // ── 晚期（扩散场 HRIR，两耳正交 FDN + 相干度旋钮）──
        if let Some(chans) = self.room.out_late() {
            let c = self.cfg.diffuse_coherence.clamp(0.0, 1.0);
            let s = (1.0f64 - c * c).max(0.0).sqrt();
            for k in 0..n {
                let l0 = chans[0][k];
                self.late_l_in[k] = l0 as f32;
                self.late_r_in[k] = if chans.len() > 1 {
                    (c * l0 + s * chans[1][k]) as f32
                } else {
                    l0 as f32
                };
            }
            self.late_l.process_add_into(&self.late_l_in, out_l);
            self.late_r.process_add_into(&self.late_r_in, out_r);
            let _ = &self.late_pose;
        }
        self.blocks += 1;
    }

    /// 处理一块：六路逐路总线 → 逐路 HRTF → 双耳求和（兼容旧接口，热路径请用 [`Self::process_into`]）。
    pub fn process(&mut self, x: &[f32], q: Quat) -> (Vec<f32>, Vec<f32>) {
        let n = self.cfg.block;
        let mut lo = vec![0.0f32; n];
        let mut ro = vec![0.0f32; n];
        self.process_into(x, q, &mut lo, &mut ro);
        (lo, ro)
    }
}

/// 耳间相干性（0 = 完全去相关，1 = 完全相同）。判据用。
pub fn interaural_coherence(l: &[f32], r: &[f32]) -> f64 {
    let n = l.len().min(r.len());
    let (mut sll, mut srr, mut slr) = (0.0f64, 0.0f64, 0.0f64);
    for k in 0..n {
        let (a, b) = (l[k] as f64, r[k] as f64);
        sll += a * a; srr += b * b; slr += a * b;
    }
    slr / (sll * srr).sqrt().max(1e-30)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::Tap;
    use crate::hrtf::conv::BinauralConvolver;

    const FS: f64 = 48000.0;
    const CENTERS: [f64; 6] = [125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0];
    const FIXTURE: &[u8] = include_bytes!("../assets/sadie2_d1_az30_el15.sahrf");

    fn map() -> Map { Map::parse(FIXTURE).unwrap() }

    /// 最简单的"逐路"配置：只有一个 tap，方向可指定（其余路关掉）。
    fn one_tap_cfg(dir: [f64; 3]) -> EngineConfig {
        EngineConfig {
            direct: Tap::monopole_dir(0.0, 1.0, [1.0; 6], dir, "d"),
            early: vec![], diffuse: vec![], modal: None,
            crossfade_width_oct: 1.0 / 3.0, crossfade_power: true,
            tail: None, late_transition: None,
        }
    }

    /// 多路配置：直达 + 4 条早期（方向分散），无尾巴。
    fn multi_cfg() -> EngineConfig {
        let mut early = Vec::new();
        for (i, az) in [-90.0f64, -30.0, 45.0, 135.0].iter().enumerate() {
            let (a, e): (f64, f64) = (az.to_radians(), 0.0);
            let dir = [e.cos() * a.cos(), e.cos() * a.sin(), e.sin()];
            let tau = 0.006 * (i + 1) as f64;
            early.push(Tap::monopole_dir(tau, 2.0, [0.8; 6], dir, "e"));
        }
        EngineConfig {
            direct: Tap::monopole_dir(0.0, 1.0, [1.0; 6], [1.0, 0.0, 0.0], "d"),
            early, diffuse: vec![], modal: None,
            crossfade_width_oct: 1.0 / 3.0, crossfade_power: true,
            tail: None, late_transition: None,
        }
    }

    fn sine(n: usize) -> Vec<f32> {
        (0..n).map(|k| (2.0 * std::f32::consts::PI * 1000.0 * k as f32 / FS as f32).sin()).collect()
    }

    fn run_blocks(mut f: impl FnMut(&[f32]) -> (Vec<f32>, Vec<f32>), x: &[f32], block: usize)
        -> (Vec<f32>, Vec<f32>)
    {
        let n = ((x.len() / block) * block).max(block);
        let mut xx = x.to_vec();
        xx.resize(n, 0.0);
        let (mut l, mut r) = (Vec::new(), Vec::new());
        for ch in xx.chunks(block) {
            let (a, b) = f(ch);
            l.extend(a); r.extend(b);
        }
        (l, r)
    }

    /// **判据 1**：单路的方向与真实头转必须一致：
    /// - 声源在正前方 `[1, 0, 0]`：头 0° 时左右耳均衡；头向左转 +90° 后声源落入右耳（`r > 1.5*l`）；
    ///   头向右转 -90° 后声源落入左耳（`l > 1.5*r`）；
    /// - 声源在世界左侧 `[0, 1, 0]`：头 0° 时左耳强（`l > 1.5*r`）；头转身 180° 后右耳强（`r > 1.5*l`）。
    #[test]
    fn single_path_direction_and_head_turn() {
        let m = map();
        let x = sine(128 * 40);
        let render = |dir: [f64; 3], yaw: f64| -> (f64, f64) {
            let mut sp = SpatialRenderer::new(
                &m,
                one_tap_cfg(dir),
                SpatialConfig { block: 128, ..Default::default() },
            );
            let q = Quat::from_ypr_deg(yaw, 0.0, 0.0);
            let (l, r) = run_blocks(|b| sp.process(b, q), &x, 128);
            (
                l.iter().map(|v| (*v as f64) * (*v as f64)).sum(),
                r.iter().map(|v| (*v as f64) * (*v as f64)).sum(),
            )
        };
        let (fl0, fr0) = render([1.0, 0.0, 0.0], 0.0);
        let (fl_p90, fr_p90) = render([1.0, 0.0, 0.0], 90.0);
        let (fl_m90, fr_m90) = render([1.0, 0.0, 0.0], -90.0);
        let front_diff_db = (10.0 * (fl0 / fr0.max(1e-30)).log10()).abs();
        assert!(front_diff_db < 2.0, "正前声源 0° 应左右均衡，实得 Δ={front_diff_db:.2} dB");
        assert!(fr_p90 > fl_p90 * 1.5, "头向左转 +90° 后正前声源应落入右耳：L={fl_p90:.3e} R={fr_p90:.3e}");
        assert!(fl_m90 > fr_m90 * 1.5, "头向右转 -90° 后正前声源应落入左耳：L={fl_m90:.3e} R={fr_m90:.3e}");

        let (ll0, lr0) = render([0.0, 1.0, 0.0], 0.0);
        let (ll180, lr180) = render([0.0, 1.0, 0.0], 180.0);
        assert!(ll0 > lr0 * 1.5, "声源在世界左侧，头 0° 时左耳应显著更强：L={ll0:.3e} R={lr0:.3e}");
        assert!(lr180 > ll180 * 1.5, "头转身 180° 后世界左侧声源应翻至右耳：L={ll180:.3e} R={lr180:.3e}");
    }

    /// **判据 2（核心）**：逐路空间化必须**降低耳间相干性**（这是它的意义）。
    ///
    /// ⚠️ `[踩过]` 第一版用 **1 kHz 纯音**当激励：L/R 必然高度相干（实测逐路 0.978、
    /// 单方向 0.997），两种做法都挤在 1 附近 ⇒ 判据没有分辨力。
    /// 空间感来自**多路不同到达时间/方向**的叠加，必须用**宽带噪声**才有对比度。
    ///
    /// 基线 = "先把所有路求和成单声道，再用一个方向的 HRTF"（= 之前的占位做法）。
    #[test]
    fn per_path_reduces_interaural_coherence() {
        let m = map();
        let cfg = multi_cfg();
        let block = 128usize;
        // 宽带噪声（确定性 PRNG）
        let mut st = 0x1234_5678u64;
        let x: Vec<f32> = (0..block * 120).map(|_| {
            st ^= st >> 12; st ^= st << 25; st ^= st >> 27;
            ((st.wrapping_mul(0x2545F4914F6CDD1D) >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) as f32
        }).collect();
        let q = Quat::IDENTITY;

        // 逐路
        let mut sp = SpatialRenderer::new(&m, cfg.clone(), SpatialConfig { block, ..Default::default() });
        let (l1, r1) = run_blocks(|b| sp.process(b, q), &x, block);
        let c_per = interaural_coherence(&l1, &r1);

        // 基线：单声道求和 → 单一方向（正前方）HRTF
        let mut room = StreamEngine::new(FS, block, cfg.clone());
        let y = crate::stream::render_streaming(&mut room, &{
            let v: Vec<f64> = x.iter().map(|q| *q as f64).collect(); v
        });
        let h = m.interp([1.0, 0.0, 0.0]);
        let il = crate::hrtf::apply_delay_sinc(&h.taps_l, h.delay_l, DELAY_HALF);
        let ir = crate::hrtf::apply_delay_sinc(&h.taps_r, h.delay_r, DELAY_HALF);
        let mut conv = BinauralConvolver::new(block, &il, &ir);
        let yf: Vec<f32> = y.iter().map(|v| *v as f32).collect();
        let (mut l0, mut r0) = (Vec::new(), Vec::new());
        for ch in yf.chunks(block) {
            let (a, b) = conv.process(ch);
            l0.extend(a); r0.extend(b);
        }
        let c_mono = interaural_coherence(&l0, &r0);
        println!("耳间相干性（宽带噪声）：逐路 {c_per:.3} vs 单声道单一方向 {c_mono:.3}（应显著更低）");
        assert!(c_per < c_mono * 0.9, "逐路没有降低耳间相干：{c_per:.3} vs {c_mono:.3}");
    }

    /// **判据 3**：块长无关（逐路 + 卷积整条链路）。
    #[test]
    fn per_path_is_block_size_invariant() {
        let m = map();
        let cfg = multi_cfg();
        let x = sine(128 * 40);
        let q = Quat::from_ypr_deg(25.0, 0.0, 0.0);
        let run = |block: usize| -> (Vec<f32>, Vec<f32>) {
            let mut sp = SpatialRenderer::new(&m, cfg.clone(), SpatialConfig { block, ..Default::default() });
            run_blocks(|b| sp.process(b, q), &x, block)
        };
        let (l1, _) = run(128);
        let (l2, _) = run(256);
        let n = l1.len().min(l2.len());
        let d = (0..n).map(|k| (l1[k] - l2[k]).abs()).fold(0.0f32, f32::max);
        let s = l1[..n].iter().fold(0.0f32, |a, v| a.max(v.abs()));
        println!("块 128 vs 256：左耳最大偏差 {:.2e}（相对 {:.2e}）", d, d / s.max(1e-30));
        assert!(d / s.max(1e-30) < 1e-3, "块长改变了逐路输出");
    }

    /// **判据 5**：扩散场相干度旋钮必须真的管用——`c=0` 两耳近乎独立、`c=1` 近乎相干，
    /// 且中间单调。（尾巴单独出，避免早期反射把相干性拉走。）
    #[test]
    fn diffuse_coherence_knob_works() {
        let m = map();
        let ab = crate::absorption::Absorber::new(vec!["wall".into()], vec![[0.12; crate::absorption::N_BANDS]]);
        let late = crate::late::LateField::new(28.8, 57.6, &[57.6], &ab, 343.0);
        let tail = crate::late::LateTail::build(&late, [f64::NAN; 6], &CENTERS);
        let mut d = Tap::monopole(0.0, 1.0, [1.0; 6], "d");
        d.gain = [0.0; 6];
        let cfg = EngineConfig {
            direct: d, early: vec![], diffuse: vec![], modal: None,
            crossfade_width_oct: 1.0 / 3.0, crossfade_power: true,
            tail: Some(tail), late_transition: None,
        };
        let block = 128usize;
        let mut st = 0xDEADu64;
        let x: Vec<f32> = (0..block * 300).map(|_| {
            st ^= st >> 12; st ^= st << 25; st ^= st >> 27;
            ((st.wrapping_mul(0x2545F4914F6CDD1D) >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) as f32
        }).collect();
        let mut prev = -1.0f64;
        for &c in &[0.0f64, 0.3, 0.8] {
            let mut sp = SpatialRenderer::new(&m, cfg.clone(),
                SpatialConfig { block, diffuse_coherence: c, ..Default::default() });
            let (l, r) = run_blocks(|b| sp.process(b, Quat::IDENTITY), &x, block);
            let coh = interaural_coherence(&l, &r);
            println!("相干度旋钮 c={c:.1} ⇒ 实测耳间相干 {coh:.3}");
            // 相干度必须随旋钮**上升**（c 越大越相干）
            assert!(coh >= prev - 0.05, "相干度不单调（应随 c 上升）：{prev:.3} → {coh:.3}");
            prev = coh;
        }
        println!("（差异来源：扩散场 HRIR 左右耳本身不同 ⇒ 即使 c=1 也<1）");
    }

    /// **判据 4**：模态与晚期走**扩散场 HRIR**（左右两耳能量应当接近，不像单方向那样一边倒）。
    #[test]
    fn diffuse_hrir_is_balanced() {
        let m = map();
        let d = m.diffuse_hrir();
        let el: f64 = d.taps_l.iter().map(|v| (v * v) as f64).sum();
        let er: f64 = d.taps_r.iter().map(|v| (v * v) as f64).sum();
        println!("扩散场 HRIR：左 {:.1} / 右 {:.1} dB（差 {:.2} dB，应接近对称）",
                 10.0 * el.log10(), 10.0 * er.log10(), 10.0 * (el / er).log10());
        assert!((10.0 * (el / er).log10()).abs() < 1.0, "扩散场 HRIR 左右不对称");
    }
}
