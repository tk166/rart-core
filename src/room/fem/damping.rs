//! N2：模态阻尼 `ζ_n`、振型采样、`modal.bin` 数据契约。
//!
//! # `ζ_n` 的公式与它的自洽性检验
//!
//! 壁面吸收在一个模态上的作用（`PLAN17 §2.1` ③）：
//!
//! ```text
//! ζ_n = (c / (16π f_n)) · (Σ_walls α_i(E) A_i ⟨|ψ_n|²⟩_i) / (∫|ψ_n|² dV)
//! ```
//!
//! - `⟨|ψ_n|²⟩_i` 是**该壁面上的均值**，用双线性形函数在面上精确积分
//!   （`∫N_a N_b dA = A/36 · w`，`w = 4` 对角、`2` 共边、`1` 对角）；
//! - `∫|ψ_n|²dV = c² Σ_i m_i ψ_i²`（因为集中质量 `m_i = V_i/c²`）。
//!
//! `[自洽性]` 若 `|ψ_n|²` 在房间内均匀，则分子/分母 = `Σα_iA_i / V`，于是
//!
//! ```text
//! 2ζ_n ω_n = c·ΣαA/(4V)   ⇒   T60 = ln(1e6)/(2ζ_nω_n) = 24ln10·V/(c·ΣαA) = 55.26 V/(c·ΣαA)
//! ```
//!
//! 正好是 **Sabine**。所以 `16π` 与 `2ζω` 这一对系数不是拍的：它们让公式在扩散极限下
//! 退化成 Sabine。
//!
//! ⚠️ `[踩过]` 一开始写成「ζ = c/(8πf)·…」配「T60 = ln(1e6)/(ζω)」，两个因子 2 互相抵消，
//! 于是 **Sabine 自洽测试是空转通过的**，而 ℤ 与 T60 都各错一倍。现在的回归测试同时钉住
//! 这两处：`2ζω` 必须等于 `cΣαA/(4V)`。

use super::*;

/// 一个壁面格面：4 个角节点 + 面积 + 材质编号。
#[derive(Debug, Clone, Copy)]
pub struct WallFace {
    /// 压缩后的节点编号（逆时针）
    pub nodes: [u32; 4],
    pub area: f64,
    /// 材质编号（由调用方给的查表闭包决定；`0` 表示"未匹配到"）
    pub mat: u16,
}

/// hex8 的 6 个面（角点顺序见 `HEX_CORNERS`）：`(face 局部索引, 轴向)`
pub const HEX_FACES: [([usize; 4], usize); 6] = [
    ([0, 3, 7, 4], 0), // −x
    ([1, 5, 6, 2], 0), // +x
    ([0, 4, 5, 1], 1), // −y
    ([3, 2, 6, 7], 1), // +y
    ([0, 1, 2, 3], 2), // −z
    ([4, 7, 6, 5], 2), // +z
];

impl ModalBasis {
    /// 在任意点用三线性插值取所有模态的振型值。
    ///
    /// 落在非活跃体素（阶梯拐角 / 房间外）时回退到**最近的活跃体素**中心，
    /// 再取该体素的 8 节点插值——保证运行时不会因为点贴墙就返回 `None`。
    pub fn sample(&self, mesh: &BrickMesh, p: [f64; 3]) -> Vec<f64> {
        let (map, _) = mesh.compress_nodes();
        self.sample_with_map(mesh, &map, p)
    }

    /// 复用已预计算好的 `mesh.compress_nodes()` 映射表插值模态振型（避免批量导出重复压缩数万次）。
    pub fn sample_with_map(&self, mesh: &BrickMesh, map: &[usize], p: [f64; 3]) -> Vec<f64> {
        let n_modes = self.modes.len();
        let rel = [
            (p[0] - mesh.origin[0]) / mesh.h[0],
            (p[1] - mesh.origin[1]) / mesh.h[1],
            (p[2] - mesh.origin[2]) / mesh.h[2],
        ];
        let mut idx = [
            rel[0].floor() as i64,
            rel[1].floor() as i64,
            rel[2].floor() as i64,
        ];
        let mut frac = [
            rel[0] - idx[0] as f64,
            rel[1] - idx[1] as f64,
            rel[2] - idx[2] as f64,
        ];
        let active = |i: i64, j: i64, k: i64| -> bool {
            i >= 0 && j >= 0 && k >= 0
                && (i as usize) < mesh.dims[0]
                && (j as usize) < mesh.dims[1]
                && (k as usize) < mesh.dims[2]
                && mesh.voxel(i as usize, j as usize, k as usize)
        };
        if !active(idx[0], idx[1], idx[2]) {
            let mut best: Option<(f64, [i64; 3])> = None;
            for dk in -2..=2i64 { for dj in -2..=2i64 { for di in -2..=2i64 {
                let (i, j, k) = (idx[0] + di, idx[1] + dj, idx[2] + dk);
                if !active(i, j, k) { continue }
                let d = (di * di + dj * dj + dk * dk) as f64;
                if best.map_or(true, |b| d < b.0) { best = Some((d, [i, j, k])) }
            }}}
            match best {
                Some((_, q)) => { idx = q; frac = [0.5, 0.5, 0.5]; }
                None => return vec![0.0; n_modes],
            }
        }
        let (i, j, k) = (idx[0] as usize, idx[1] as usize, idx[2] as usize);
        let dense = mesh.hex(i, j, k);
        let mut out = vec![0.0; n_modes];
        // 三线性权重（与 HEX_CORNERS 的顺序一致）
        for (c, &(di, dj, dk)) in HEX_CORNERS.iter().enumerate() {
            let w = (if di == 0 { 1.0 - frac[0] } else { frac[0] })
                * (if dj == 0 { 1.0 - frac[1] } else { frac[1] })
                * (if dk == 0 { 1.0 - frac[2] } else { frac[2] });
            if w == 0.0 { continue }
            let n = map[dense[c]];
            for (m, mode) in self.modes.iter().enumerate() {
                out[m] += w * mode.shape[n];
            }
        }
        out
    }
}

/// **Sabine 等效**阻尼：把壁面 `⟨|ψ|²⟩` 换成体积平均（即忽略刚性壁的壁面能量集中）。
///
/// `[为什么需要这条口径]` `[实测]` 刚性壁模态在壁面上的 `⟨|ψ|²⟩/⟨|ψ|²⟩_vol ≈ 2.9`
/// （CR2 与 room1 一致）⇒ 模态 `ζ_n` 比 Sabine 大 2.9×、T60 短 2.9×。
/// 但实测 T30 落在两者之间（room1：模态 0.32 s、Sabine 1.15 s、实测 0.906 s、ART 0.91 s）。
/// 物理上差的是**壁面阻抗**（真实壁不是刚性 ⇒ 壁面压力不是波腹值）：
/// 精确做法是在 FEM 里用 Robin 边界 `−∂p/∂n = (1/Z)∂p/∂t`（要非 Hermitian 广义特征值），
/// 这里先给出两条可对照的口径，把差距如实记账。
pub fn sabine_damping(
    c: f64, volume: f64, faces: &[WallFace],
    alpha: &dyn Fn(u16, usize) -> f64, band_of: &dyn Fn(f64) -> usize,
    freqs: &[f64],
) -> Vec<ModeDamping> {
    freqs.iter().map(|&f| {
        let band = band_of(f);
        let sum: f64 = faces.iter().map(|w| alpha(w.mat, band) * w.area).sum();
        let zeta = if f > 0.0 && volume > 0.0 { c * sum / (16.0 * std::f64::consts::PI * f * volume) } else { 0.0 };
        let t60 = if zeta > 1e-12 { (1e6f64).ln() / (2.0 * zeta * 2.0 * std::f64::consts::PI * f) } else { f64::INFINITY };
        ModeDamping { zeta, t60 }
    }).collect()
}

/// 双线性四边形的 `∫N_a N_b dA / A` 权重。
fn quad_w(a: usize, b: usize) -> f64 {
    if a == b { 4.0 / 36.0 }
    else if (a + 1) % 4 == b || (b + 1) % 4 == a { 2.0 / 36.0 }
    else { 1.0 / 36.0 }
}

/// 单个模态的阻尼比与由其反算的 T60。
#[derive(Debug, Clone, Copy)]
pub struct ModeDamping {
    pub zeta: f64,
    /// `T60 = ln(1e6)/(ζ·ω_n)`
    pub t60: f64,
}

impl ModalBasis {
    /// 按壁面材质 × 频段吸声算每阶模态的 `ζ_n` 与 `T60_n`。
    ///
    /// - `alpha(mat, band) -> f64`：材质 `mat` 在第 `band` 个倍频程的 α；
    /// - `band_of(f) -> usize`：模态频率 → 频段索引（由调用方定义频段表）。
    pub fn damping(
        &self, c: f64, faces: &[WallFace],
        alpha: &dyn Fn(u16, usize) -> f64,
        band_of: &dyn Fn(f64) -> usize,
    ) -> Vec<ModeDamping> {
        self.damping_consistent(c, faces, &self.hexes, self.h, alpha, band_of)
    }

    /// 与 `damping` 相同，但分母用**一致质量**积分（`hexes` + `hex8_mass`）。
    ///
    /// 分子（壁面 `∫N_aN_b dA`）本来就是一致的；分母若用集中质量
    /// （`Σ m_i ψ_i²`）就会与分子的边界放大不对称，`ζ_n` 系统性虚高。
    pub fn damping_consistent(
        &self, c: f64, faces: &[WallFace], hexes: &[[u32; 8]], h: [f64; 3],
        alpha: &dyn Fn(u16, usize) -> f64,
        band_of: &dyn Fn(f64) -> usize,
    ) -> Vec<ModeDamping> {
        let me = hex8_mass(h);
        let _vol_e = h[0] * h[1] * h[2];
        let two_pi = 2.0 * std::f64::consts::PI;
        self.modes.iter().map(|mode| {
            let band = band_of(mode.f);
            // 分子：Σ α A ⟨|ψ|²⟩_face
            let mut num = 0.0;
            for f in faces {
                let psi: Vec<f64> = f.nodes.iter().map(|&n| mode.shape[n as usize]).collect();
                let mut ms = 0.0;
                for a in 0..4 { for b in 0..4 { ms += psi[a] * psi[b] * quad_w(a, b) } }
                num += alpha(f.mat, band) * f.area * ms;
            }
            // 分母：∫|ψ|²dV。有一致质量就用它（与分子同一套积分），否则退回集中质量。
            let den: f64 = if hexes.is_empty() {
                self.mass.iter().zip(&mode.shape).map(|(m, p)| m * p * p).sum::<f64>() * c * c
            } else {
                let mut s = 0.0;
                for hex in hexes {
                    let psi: Vec<f64> = hex.iter().map(|&n| mode.shape[n as usize]).collect();
                    let mut acc = 0.0;
                    for a in 0..8 { for b in 0..8 { acc += psi[a] * psi[b] * me[a][b] } }
                    s += acc;
                }
                s // `me` 已是完整积分 ∫N_aN_b dV（不要再乘单元体积）
            };
            // 16π（不是 8π）：α 是**能量**吸收系数，而 2ζω 才是能量衰减率。
            let zeta = if den > 0.0 && mode.f > 0.0 {
                c / (16.0 * std::f64::consts::PI * mode.f) * num / den
            } else { 0.0 };
            if std::env::var("SA_DAMP_DEBUG").is_ok() && (mode.f - self.modes[0].f).abs() < 1e-9 {
                eprintln!("[debug] f={:.2} num={:.6e} den={:.6e} hexes={} zeta={:.6e}",
                          mode.f, num, den, hexes.len(), zeta);
            }
            let omega = two_pi * mode.f;
            // 能量衰减 e^{-2ζωt} ⇒ T60 = ln(1e6)/(2ζω)
            let t60 = if zeta > 1e-12 { (1e6f64).ln() / (2.0 * zeta * omega) } else { f64::INFINITY };
            ModeDamping { zeta, t60 }
        }).collect()
    }
}

/// `modal.bin`（离线产物 → 运行时）的写盘。
///
/// # 格式（小端，`v1`）
///
/// ```text
/// magic   : [u8; 8]  = b"SAMODAL1"
/// n_modes : u32
/// n_points: u32
/// dims    : [u32; 3]      ← 采样网格格数（**节点式**，点 = origin + i·spacing）
/// origin  : [f64; 3]
/// spacing : f64
/// f_n     : [f64; n_modes]        Hz（已做色散反演）
/// zeta_n  : [f64; n_modes]
/// psi     : [f32; n_modes*n_points]  行主序（模态优先），max|ψ| = 1
/// ```
///
/// 点顺序 `i + nx*(j + ny*k)`。`f32` 存振型：`max|ψ|=1` 时 24 位尾数远超听感分辨率，
/// 而体积只有 `f64` 的一半（CR2 319 阶 × 3 万个点 ≈ 38 MB → 19 MB）。
/// 将 FEM 模态基与阻尼结果打包为 `.sabundle` 独立的 [`crate::bundle::FemModes`] 段。
pub fn to_bundle_fem_modes(
    mesh: &BrickMesh,
    basis: &ModalBasis,
    damps: &[ModeDamping],
    spacing: f64,
) -> crate::bundle::FemModes {
    let dims = [
        ((mesh.dims[0] as f64) * mesh.h[0] / spacing).ceil() as usize + 1,
        ((mesh.dims[1] as f64) * mesh.h[1] / spacing).ceil() as usize + 1,
        ((mesh.dims[2] as f64) * mesh.h[2] / spacing).ceil() as usize + 1,
    ];
    let n_points = dims[0] * dims[1] * dims[2];
    let n_modes = basis.modes.len();
    let origin = mesh.origin;
    let (node_map, _) = mesh.compress_nodes();
    let mut psi = vec![0.0f32; n_modes * n_points];
    for k in 0..dims[2] {
        for j in 0..dims[1] {
            for i in 0..dims[0] {
                let p = [
                    origin[0] + i as f64 * spacing,
                    origin[1] + j as f64 * spacing,
                    origin[2] + k as f64 * spacing,
                ];
                let v = basis.sample_with_map(mesh, &node_map, p);
                let idx = i + dims[0] * (j + dims[1] * k);
                for m in 0..n_modes {
                    psi[m * n_points + idx] = v[m] as f32;
                }
            }
        }
    }
    let freq_hz: Vec<f64> = basis.modes.iter().map(|m| m.f).collect();
    let zeta: Vec<f64> = (0..n_modes)
        .map(|i| damps.get(i).map(|d| d.zeta).unwrap_or(0.01))
        .collect();
    let mass_norm: Vec<f64> = basis
        .modes
        .iter()
        .map(|m| {
            let mn = super::resonator::mnorm(basis, m);
            (mn * mn).max(1e-30)
        })
        .collect();
    crate::bundle::FemModes {
        dims: [dims[0] as u32, dims[1] as u32, dims[2] as u32],
        origin,
        spacing,
        freq_hz,
        zeta,
        mass_norm,
        psi,
    }
}

pub fn write_modal_bin(
    path: &std::path::Path, mesh: &BrickMesh, basis: &ModalBasis,
    damps: &[ModeDamping], spacing: f64,
) -> std::io::Result<()> {
    use std::io::Write;
    let dims = [
        ((mesh.dims[0] as f64) * mesh.h[0] / spacing).ceil() as usize + 1,
        ((mesh.dims[1] as f64) * mesh.h[1] / spacing).ceil() as usize + 1,
        ((mesh.dims[2] as f64) * mesh.h[2] / spacing).ceil() as usize + 1,
    ];
    let n_points = dims[0] * dims[1] * dims[2];
    let n_modes = basis.modes.len();
    let origin = mesh.origin;
    // 一次性压缩节点映射表，避免在 3 万点循环内重复调用 compress_nodes()
    let (node_map, _) = mesh.compress_nodes();
    // 先算 psi（模态 × 点）
    let mut psi = vec![0.0f32; n_modes * n_points];
    for k in 0..dims[2] {
        for j in 0..dims[1] {
            for i in 0..dims[0] {
                let p = [
                    origin[0] + i as f64 * spacing,
                    origin[1] + j as f64 * spacing,
                    origin[2] + k as f64 * spacing,
                ];
                let v = basis.sample_with_map(mesh, &node_map, p);
                let idx = i + dims[0] * (j + dims[1] * k);
                for m in 0..n_modes { psi[m * n_points + idx] = v[m] as f32 }
            }
        }
    }
    let mut out = std::io::BufWriter::new(std::fs::File::create(path)?);
    out.write_all(b"SAMODAL1")?;
    out.write_all(&(n_modes as u32).to_le_bytes())?;
    out.write_all(&(n_points as u32).to_le_bytes())?;
    for d in dims { out.write_all(&(d as u32).to_le_bytes())? }
    for o in origin { out.write_all(&o.to_le_bytes())? }
    out.write_all(&spacing.to_le_bytes())?;
    for m in &basis.modes { out.write_all(&m.f.to_le_bytes())? }
    for d in damps { out.write_all(&d.zeta.to_le_bytes())? }
    for v in &psi { out.write_all(&v.to_le_bytes())? }
    out.flush()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 扩散极限自洽性：均匀 `|ψ|²` 时 `ζ_n` 必须退化成 Sabine。
    #[test]
    fn zeta_reduces_to_sabine_for_uniform_mode() {
        let c = 343.0;
        let (size, v) = ([5.0f64, 4.0, 3.0], 60.0f64);
        let mesh = BrickMesh::box_room_div(size, [10, 8, 6]);
        let asm = assemble(&mesh, c, false);
        let area_total = asm.wall_area;
        assert!((area_total - 94.0).abs() < 1e-6, "壁面总面积 {area_total}，应为 94");
        assert_eq!(asm.wall_faces.len(), 2 * (10 * 8 + 10 * 6 + 8 * 6));
        let basis = ModalBasis {
            modes: vec![Mode { f: 100.0, f_raw: 100.0, shape: vec![1.0; asm.nodes.len()] }],
            nodes: asm.nodes.clone(), mass: asm.mass.clone(),
            pinned: None, wall_area: area_total, dc_dropped: 0,
            wall_faces: asm.wall_faces.clone(), hexes: asm.hexes.clone(), h: asm.h,
        };
        let a = 0.2;
        let d = basis.damping_consistent(c, &asm.wall_faces, &[], [0.0; 3], &|_, _| a, &|_| 0);
        // ① 直接钉住能量衰减率：均匀模态时 2ζω 必须 = cΣαA/(4V)
        let rate_want = c * a * area_total / (4.0 * v);
        let rate_got = 2.0 * d[0].zeta * 2.0 * std::f64::consts::PI * 100.0;
        assert!((rate_got - rate_want).abs() / rate_want < 1e-9,
                "2ζω = {rate_got} 应 = cΣαA/(4V) = {rate_want}");
        // ② 再由它得 Sabine
        let sabine = 55.26 * v / (c * a * area_total);
        let rel = (d[0].t60 - sabine).abs() / sabine;
        println!("均匀 ψ：T60 = {:.4} s，Sabine = {:.4} s，相对差 {:.2}%",
                 d[0].t60, sabine, rel * 100.0);
        assert!(rel < 0.01, "与 Sabine 差 {:.2}%（应 <1%）", rel * 100.0);
    }

    #[test]
    fn modal_bin_roundtrip_header() {
        let mesh = BrickMesh::box_room_div([5.0, 4.0, 3.0], [10, 8, 6]);
        let asm = assemble(&mesh, 343.0, false);
        let basis = ModalBasis {
            modes: vec![Mode { f: 34.3, f_raw: 34.3, shape: vec![0.5; asm.nodes.len()] }],
            nodes: asm.nodes.clone(), mass: asm.mass.clone(),
            pinned: None, wall_area: 94.0, dc_dropped: 0,
            wall_faces: asm.wall_faces.clone(), hexes: asm.hexes.clone(), h: asm.h,
        };
        let d = vec![ModeDamping { zeta: 0.01, t60: 6.6 }];
        let path = std::env::temp_dir().join("sa_modal_test.bin");
        write_modal_bin(&path, &mesh, &basis, &d, 0.5).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        assert_eq!(&bytes[0..8], b"SAMODAL1");
        let n_modes = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        let n_points = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        // 5×4×3 m、spacing 0.5 ⇒ 11×9×7 = 693 点
        assert_eq!(n_modes, 1);
        assert_eq!(n_points, 11 * 9 * 7);
        // 头 = magic8 + n_modes4 + n_points4 + dims12 + origin24 + spacing8 = 60
        //      + f_n 8 + zeta 8 = 76；其后是 psi
        assert_eq!(bytes.len(), 76 + n_modes * n_points * 4);
    }
}
