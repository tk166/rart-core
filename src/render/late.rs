//! 晚期场（扩散/统计尾）与**两条路的能量核对**（补 `PLAN17 §13.3` 的缺口）。
//!
//! # 源标定：先把"1 单位源"钉死，否则能量差里混的全是标定误差
//!
//! 我们的 FEM/模态路用的是**体积速度源** `Q`（`m³/s`），不是牛顿力：
//! 压力形式的 FEM 里 `M p̈ + C ṗ + K p = q(t)`，`q` 就是注入的体积速度
//! （因为弱形式右边是 `∫ q δ(r−r₀) N dV`）。所以模态路给出的 `H(ω)` 单位是 **Pa / (m³/s)**。
//!
//! 单极子（`Q = 1`、`ρ = 1 kg/m³`）的**相量幅值**：
//!
//! ```text
//! 直达    |P| = ωQ/(4πr)
//! 镜像    |P| = ωQ/(4π(d₁+d₂)) · |R_b|
//! 扩散尾  |P|² = ω²Q²/(πA)          A = Σ α_b·S_b（等效吸声面积）
//! ```
//!
//! `[为什么是 πA 而不是 2πA]` 用"临界距离"反推最稳：扩散/直达 = 1 时
//! `r_c = √(A/16π) = 0.141√A`，这是房间声学的标准结果。常数写错就是 3 dB 的系统差
//! （`critical_distance_matches_standard_result` 这条测试专门钉它）。
//!
//! # 晚期场的衰减
//!
//! Sabine：`T60_b = 24·ln10·V/(c·A_b) = 55.26 V/(c A_b)`。
//! 扩散尾的**能量**按 `e^{−t/τ_b}` 衰减、`τ_b = T60_b/6.9078`。
//! 渲染时它就是一条带 `T60_b` 的指数尾（噪声/ART 极点二选一），
//! 但**电平**必须由上面的 `|P|²=ω²/(πA)` 标定，不能拍。

use crate::geom::early::EarlyTap;

use crate::absorption::{Absorber, N_BANDS};

#[allow(deprecated)]
pub use crate::room::late_summary::{
    band_t60_summary, critical_distance, diffuse_pressure_sq, direct_pressure_sq, eyring_t60,
    image_pressure_sq, lambda_mag_from_t60, mode_residue_sq, pole_band_level,
    pole_bands_from_bundle, pole_mode_energy, pole_t60_bands, sabine_t60, BandT60,
};

/// 逐带晚期场参数。
#[derive(Debug, Clone, Copy)]
pub struct LateField {
    /// 等效吸声面积 `A_b = Σ α_b S`（哑面总面积 = 房间总表面积）
    pub absorption_area: [f64; N_BANDS],
    /// Sabine `T60_b`
    pub t60: [f64; N_BANDS],
    /// 平均吸声系数（Eyring 用得到）
    pub mean_alpha: [f64; N_BANDS],
    pub surface: f64,
    pub volume: f64,
}

impl LateField {
    /// 由「逐材质面积 + 逐材质 6 带 α_rand」建晚期场。
    ///
    /// `areas[mat]` 是该材质的总面积（`m²`）；`alpha` 是 `Absorber` 里的表。
    pub fn new(volume: f64, surface: f64, areas: &[f64], ab: &Absorber, c: f64) -> Self {
        let mut absorption_area = [0.0f64; N_BANDS];
        for b in 0..N_BANDS {
            let mut a = 0.0;
            for (m, row) in ab.alpha.iter().enumerate() {
                a += row[b] * areas.get(m).copied().unwrap_or(0.0);
            }
            absorption_area[b] = a;
        }
        let mean_alpha = absorption_area.map(|a| if surface > 0.0 { a / surface } else { 0.0 });
        let t60 = absorption_area.map(|a| sabine_t60(volume, a, c));
        Self { absorption_area, t60, mean_alpha, surface, volume }
    }

    /// 含空气吸收（`4mV`）与温度相关声速的晚期场（Phase B：避免高频 Sabine/扩散面积偏低）。
    pub fn with_air(
        volume: f64,
        surface: f64,
        areas: &[f64],
        ab: &Absorber,
        air: crate::room::phys::air::AirParams,
    ) -> Self {
        let c = (331.3 + 0.606 * air.temperature_c).max(200.0);
        let mut absorption_area = [0.0f64; N_BANDS];
        let mut mean_alpha = [0.0f64; N_BANDS];
        for b in 0..N_BANDS {
            let mut a_wall = 0.0;
            for (m, row) in ab.alpha.iter().enumerate() {
                a_wall += row[b] * areas.get(m).copied().unwrap_or(0.0);
            }
            mean_alpha[b] = if surface > 0.0 { a_wall / surface } else { 0.0 };
            let m_air = air.m_per_m_at_band(crate::room::absorption::OCTAVE_CENTERS_HZ[b]);
            absorption_area[b] = a_wall + 4.0 * m_air * volume.max(0.0);
        }
        let t60 = absorption_area.map(|a| sabine_t60(volume, a, c));
        Self { absorption_area, t60, mean_alpha, surface, volume }
    }

    /// 默认用 Sabine（与 `PLAN17` 的其余部分同口径）。
    pub fn t60_band(&self, b: usize) -> f64 { self.t60[b] }
}

/// **运行时可直接用的晚期场参数**：逐带电平 + 衰减时间。
///
/// # 电平与形状来自不同的权威（这是刻意的）
///
/// `[实测]` 仓库里**没有任何 bundle 带 `kernels.bin`**（`patches/poles/materials/topology`
/// 之外什么也没有），也没有"源/听点 → patch"的驱动与拾取向量 ⇒ **极点尾的绝对电平在现有
/// 产物里反推不出来**（只有 `t60` 与路径空间的特征向量）。
///
/// 于是分工写死：
///
/// | 量 | 权威 | 依据 |
/// |---|---|---|
/// | **电平** `|P|²` | 功率平衡（扩散公式 `ω²/(πA)`）| `§15` 已把这条与模态路核到 0.84 dB |
/// | **衰减** `T60_b` | **极点尾**（该带最慢极点），缺失时退回 Sabine | `§16` 与 Sabine 核到 ±4%（≤1 kHz）|
/// | 空间去相关 | 未做 | `§16.4` |
///
/// 这与主流混合引擎的做法一致：房间总混响能量由功率平衡定，极点/几何只决定
/// "怎么衰减、怎么分布"。要反过来（从极点反推绝对电平）就必须先把 `b2/c2` 落进 bundle。
#[derive(Debug, Clone, Copy)]
pub struct LateTail {
    /// 逐带 `|P|²`（相量幅值²，`Q=1`、`ρ=1`）
    pub level_sq: [f64; N_BANDS],
    /// 逐带衰减时间（秒）：优先用极点尾，缺失时用 Sabine
    pub t60: [f64; N_BANDS],
    /// 逐带能量衰减时间常数 `τ = T60/ln(1e6)`
    pub tau: [f64; N_BANDS],
    /// 该带的 T60 是否来自极点（`false` = 退回 Sabine）
    pub from_poles: [bool; N_BANDS],
}

impl LateTail {
    /// 由「扩散场的等效吸声面积」+「极点尾的逐带 T60」组装。
    ///
    /// `pole_t60[b] = NaN` 表示该带没有极点 ⇒ 退回 Sabine。
    /// ⚠️ `bands` 是**逐带中心频率**，不能只给一个：`|P|² ∝ ω²`，各带的 ω 差 32 倍
    /// （125 → 4000 Hz），用一个中心频率会让高频带电平差 ~30 dB。
    pub fn build(late: &LateField, pole_t60: [f64; N_BANDS], bands: &[f64; N_BANDS]) -> Self {
        let mut level_sq = [0.0f64; N_BANDS];
        let mut t60 = [0.0f64; N_BANDS];
        let mut tau = [0.0f64; N_BANDS];
        let mut from_poles = [false; N_BANDS];
        for b in 0..N_BANDS {
            let w = 2.0 * std::f64::consts::PI * bands[b];
            // 物理房间常数 R_b = A_b / (1 - ᾱ_b)：仅计入 ≥1 阶反射弥散场能量，消声室 ᾱ=1 时严格归零
            let refl_factor = (1.0 - late.mean_alpha[b]).clamp(0.0, 1.0);
            level_sq[b] = diffuse_pressure_sq(w, late.absorption_area[b]) * refl_factor;
            let use_pole = pole_t60[b].is_finite() && pole_t60[b] > 0.0;
            from_poles[b] = use_pole;
            t60[b] = if use_pole { pole_t60[b] } else { late.t60[b] };
            tau[b] = if t60[b].is_finite() && t60[b] > 0.0 { t60[b] / (1e6f64).ln() } else { f64::INFINITY };
        }
        Self { level_sq, t60, tau, from_poles }
    }

    /// **声压参考口径（1 m 自由场参考 `p_1m = 1`）**的晚期场组装：
    /// `|H_late(b)|² = 16π(1 − ᾱ_b) / A_b = 16π / R_b`（房间常数 `R_b = A_b / (1 − ᾱ_b)`，与 `Tap::pressure_dir` 配对）。
    ///
    /// - 消除 `ω = 2πf` 对音乐/语音干声造成的 +6 dB/oct 倾斜与 +40 dB 过载；
    /// - 纳入 `(1 − ᾱ_b)` 因子：在全吸声消声室（`ᾱ_b = 1`）晚期混响严格归零，在中高吸声房间消除 +2…+3 dB 高估；
    /// - 在临界距离 `r_c = √(R_b / 16π)` 处严格满足 `|H_direct|² = 1/r_c² = 16π/R_b = |H_late|²`。
    pub fn build_pressure(late: &LateField, pole_t60: [f64; N_BANDS]) -> Self {
        let mut level_sq = [0.0f64; N_BANDS];
        let mut t60 = [0.0f64; N_BANDS];
        let mut tau = [0.0f64; N_BANDS];
        let mut from_poles = [false; N_BANDS];
        for b in 0..N_BANDS {
            let a = late.absorption_area[b];
            let refl_factor = (1.0 - late.mean_alpha[b]).clamp(0.0, 1.0);
            level_sq[b] = if a > 1e-12 {
                16.0 * std::f64::consts::PI * refl_factor / a
            } else {
                0.0
            };
            let use_pole = pole_t60[b].is_finite() && pole_t60[b] > 0.0;
            from_poles[b] = use_pole;
            t60[b] = if use_pole { pole_t60[b] } else { late.t60[b] };
            tau[b] = if t60[b].is_finite() && t60[b] > 0.0 { t60[b] / (1e6f64).ln() } else { f64::INFINITY };
        }
        Self { level_sq, t60, tau, from_poles }
    }

    /// 某带某时刻的瞬时功率（`e^{−t/τ}`）。
    pub fn level_at(&self, band: usize, t: f64) -> f64 {
        if !self.tau[band].is_finite() { return 0.0 }
        self.level_sq[band] * (-t / self.tau[band]).exp()
    }
}

/// 一阶反射在某带上的能量拆分：`(镜面能量 Σ, 散射能量 Σ)`（均为 `|P|²` 口径）。
/// ⚠️ 口径：这是**反射点上的能量比**（不含距离扩展），所以 `spec + scat` 必须守恒。
///
/// `[踩过]` 第一版把镜面按 `1/(d₁+d₂)²`、散射按 `1/(d₁d₂)` 各自展开到听点再相加，
/// 结果 `s` 从 0 扫到 0.42 时"总量"涨了 38% —— 两个几何因子本来就不同
/// （镜面=镜像源、散射=面元漫射），拿它们相加去验守恒是错的。
pub fn early_split(
    taps: &[EarlyTap], ab: &Absorber, band: usize, _f: f64,
) -> (f64, f64) {
    let (mut spec, mut scat) = (0.0, 0.0);
    for t in taps {
        let r = ab.reflect(t);
        spec += r.specular[band] * r.specular[band]; // 镜面能量（反射点口径）
        scat += r.scattered[band];                   // 散射能量（反射点口径）
    }
    (spec, scat)
}

/// **档 1 的能量记账**：晚期场的电平要扣掉"我们已经用早期 tap 明确渲染出去的那部分镜面能量"。
///
/// 扩散公式 `ω²/(πA)` 给的是**全部**混响能量（它把每一阶反射都算成扩散的）；
/// 一旦我们把一阶镜面单独做成 tap，这部分就被**算了两遍**。所以：
///
/// ```text
/// level_late(band) = max(0, diffuse_level(band) − Σ_taps |P_specular|²)
/// ```
///
/// 返回 `(扣减后的电平, 被扣掉的比例)`。比例接近 1 说明几何反射把扩散能量吃光了（应报警——
/// 通常意味着 A 太小或房间太空）。
pub fn conserve_first_order(
    diffuse_level: [f64; N_BANDS], early_specular_sq: [f64; N_BANDS],
) -> ([f64; N_BANDS], [f64; N_BANDS]) {
    let mut out = [0.0f64; N_BANDS];
    let mut frac = [0.0f64; N_BANDS];
    for b in 0..N_BANDS {
        let d = diffuse_level[b];
        let cut = early_specular_sq[b];
        out[b] = (d - cut).max(0.0);
        frac[b] = if d > 0.0 { (cut / d).min(1.0) } else { 0.0 };
    }
    (out, frac)
}

/// 两条路在同一条 1/3 倍频程里的能量（`|P|²` 的带内平均，相量口径）。
#[derive(Debug, Clone, Copy, Default)]
pub struct BandEnergy {
    pub direct: f64,
    pub early: f64,
    pub late: f64,
}

impl BandEnergy {
    pub fn total(&self) -> f64 { self.direct + self.early + self.late }
    pub fn to_db(&self) -> f64 { 10.0 * self.total().max(1e-30).log10() }
}

/// 几何路在某个频带上的能量：直达 + 一阶反射 + 扩散尾。
///
/// `taps` 里每条已带 `incidence`/`material`，逐带 `|R_b|` 由 `Absorber::reflect` 给；
/// `band` 是 0..6 的倍频程下标，`f` 取该带的中心频率。
pub fn geometric_band_energy(
    taps: &[EarlyTap], ab: &Absorber, late: &LateField,
    src: [f64; 3], dst: [f64; 3], band: usize, f: f64,
) -> BandEnergy {
    let w = 2.0 * std::f64::consts::PI * f;
    let r = ((src[0] - dst[0]).powi(2) + (src[1] - dst[1]).powi(2) + (src[2] - dst[2]).powi(2)).sqrt();
    let direct = direct_pressure_sq(w, r);
    let mut early = 0.0;
    for t in taps {
        let refl = ab.reflect(t).reflect[band];
        early += image_pressure_sq(w, t.d1, t.d2, refl);
    }
    let late = diffuse_pressure_sq(w, late.absorption_area[band]);
    BandEnergy { direct, early, late }
}

/// 两条路的能量差（dB）。`PLAN17 §4` N4 的判据是 **|Δ| < 2 dB**。
pub fn energy_gap_db(modal_sq: f64, geometric_sq: f64) -> f64 {
    10.0 * (modal_sq.max(1e-30) / geometric_sq.max(1e-30)).log10()
}

#[cfg(test)]
#[allow(deprecated)]
mod tests {
    use super::*;

    /// **标定钉子**：临界距离必须是标准值 `0.141√A`。
    ///
    /// 常数写错（πA vs 2πA）就是 3 dB，这条测试专门抓它。
    #[test]
    fn critical_distance_matches_standard_result() {
        for a in [1.0f64, 10.0, 25.0, 100.0] {
            let rc = critical_distance(a);
            let want = (a / (16.0 * std::f64::consts::PI)).sqrt();
            println!("A={a:>6.1} m² ⇒ r_c = {rc:.3} m（标准 0.141√A = {:.3}）", 0.1414 * a.sqrt());
            assert!((rc - want).abs() < 1e-12);
            // 在该距离上直达与扩散必须相等
            let w = 2.0 * std::f64::consts::PI * 250.0;
            let d = direct_pressure_sq(w, rc);
            let l = diffuse_pressure_sq(w, a);
            assert!((d / l - 1.0).abs() < 1e-12, "r_c 处直达 {d:.3e} ≠ 扩散 {l:.3e}");
        }
    }

    /// Sabine 与 Eyring 在低吸声时应当一致。
    #[test]
    fn sabine_and_eyring_agree_for_low_alpha() {
        let (v, s, c) = (74.0, 127.8, 343.0);
        let a = 0.05;
        let sab = sabine_t60(v, a * s, c);
        let eyr = eyring_t60(v, s, a, c);
        println!("ᾱ=0.05：Sabine {sab:.4} s，Eyring {eyr:.4} s");
        assert!((sab - eyr).abs() / sab < 0.03, "低吸声时两者应相差 <3%");
    }

    /// 镜像源的振幅因子必须是 `1/(d₁+d₂)`，与 `1/√(d₁d₂)` 在 d₁≠d₂ 时不是一回事。
    #[test]
    fn image_gain_is_path_sum_not_geometric_mean() {
        let w = 2.0 * std::f64::consts::PI * 100.0;
        let (d1, d2) = (1.0, 9.0);
        let p = image_pressure_sq(w, d1, d2, 1.0).sqrt();
        let want = w / (4.0 * std::f64::consts::PI * (d1 + d2));
        assert!((p / want - 1.0).abs() < 1e-12);
        let spread = 1.0 / (d1 * d2).sqrt();
        println!("d1=1 d2=9：镜像幅值 {p:.4e}，1/√(d1d2) 口径 {:.4e}（差 {:.2} dB）",
                 spread * w / (4.0 * std::f64::consts::PI),
                 20.0 * ((spread) / (1.0 / (d1 + d2))).log10());
    }

    /// 声压参考口径（1 m 自由场 `p_1m = 1`）：直达 6 带平直，且在房间常数临界距离
    /// `r_c = √(R/16π) = √(A/(16π(1−ᾱ)))` 处直达能量 `1/r_c²` 与晚期扩散能量 `16π(1−ᾱ)/A` 严格 1:1 相等。
    #[test]
    fn pressure_reference_is_flat_and_matches_critical_distance() {
        let ab = Absorber::new(vec!["wall".into()], vec![[0.2; N_BANDS]]);
        let lf = LateField::new(1000.0, 600.0, &[600.0], &ab, 343.0);
        let tail = LateTail::build_pressure(&lf, [f64::NAN; N_BANDS]);
        let r_const = lf.absorption_area[0] / (1.0 - lf.mean_alpha[0]);
        let rc = critical_distance(r_const);
        let direct = crate::render::Tap::pressure_dir(0.0, rc, [1.0; N_BANDS], [1.0, 0.0, 0.0], "d");
        for b in 0..N_BANDS {
            let direct_sq = direct.gain[b] * direct.gain[b];
            assert!((direct_sq / tail.level_sq[b] - 1.0).abs() < 1e-12,
                    "band {b}: direct²={direct_sq} vs diffuse²={}", tail.level_sq[b]);
            assert!((direct.gain[b] - direct.gain[0]).abs() < 1e-12,
                    "band {b} 不平直: {} vs {}", direct.gain[b], direct.gain[0]);
        }
    }
}

#[cfg(all(test, feature = "native-solvers"))]
mod two_path {
    use super::*;
    use crate::absorption::Absorber;
    use crate::fem::*;
    use crate::geom::early::{first_order, plane_groups, EarlyOpts};
    use crate::geom::obj::MeshData;

    fn box_mesh(lo: [f64; 3], hi: [f64; 3], mat: &str) -> MeshData {
        let v = [[lo[0], lo[1], lo[2]], [hi[0], lo[1], lo[2]], [hi[0], hi[1], lo[2]], [lo[0], hi[1], lo[2]],
                 [lo[0], lo[1], hi[2]], [hi[0], lo[1], hi[2]], [hi[0], hi[1], hi[2]], [lo[0], hi[1], hi[2]]];
        let f = [[0,1,2],[0,2,3],[4,6,5],[4,7,6],[0,5,1],[0,4,5],[1,6,2],[1,5,6],[2,7,3],[2,6,7],[3,4,0],[3,7,4]];
        let mut m = MeshData::default();
        for q in v { m.verts.push(q) }
        for (i, t) in f.iter().enumerate() {
            m.faces.push(*t);
            m.mats.push(format!("Patch_{}_Mat_{}", i + 1, mat));
            m.patches.push(i as u32);
        }
        m
    }

    /// **N4 判据（能量核对）**：模态路 vs 几何路（直达 + 一阶 + 扩散尾），同一套
    /// 几何 / 材质 / 源标定，在 1/3 倍频程内比。
    ///
    /// `[为什么取 8 个听点的空间平均]` 单个听点的模态场是"干涉结果"（一阶统计量），
    /// 而扩散尾代表的是**空间平均**；不平均的话差的是驻波位置，不是模型对错。
    #[test]
    fn modal_vs_geometric_band_energy() {
        let c = 343.0;
        let (lo, hi) = ([0.0, 0.0, 0.0], [4.0, 3.0, 2.4]);
        let size = [4.0, 3.0, 2.4];
        let volume = size[0] * size[1] * size[2];
        let surface = 2.0 * (size[0]*size[1] + size[0]*size[2] + size[1]*size[2]);
        let mesh_obj = box_mesh(lo, hi, "wall");
        let alpha = [0.25f64; N_BANDS];
        let ab = Absorber::new(vec!["wall".into()], vec![alpha]);
        let late = LateField::new(volume, surface, &[surface], &ab, c);
        let f_s = 2000.0 * (late.t60[0] / volume).sqrt();
        println!("房间 {:.1} m³、S {:.1} m²、α_rand 全带 {:.2} ⇒ T60 {:.2} s、f_s {:.0} Hz",
                 volume, surface, alpha[0], late.t60[0], f_s);

        // —— 几何路 ——
        let groups = plane_groups(&mesh_obj, 0.5, 1e-3);
        let src = [1.0, 0.8, 0.9];
        let opts = EarlyOpts { c, tau_max: 0.08, tol: 1e-3 };
        let recv: Vec<[f64; 3]> = (0..8).map(|i| {
            let s = i as f64 + 0.5;
            [0.6 + 0.35 * s, 0.5 + 0.28 * s, 0.5 + 0.17 * s]
        }).collect();

        // —— 模态路 ——
        let dims = [14usize, 10, 8];
        let mesh = BrickMesh::box_room_div(size, dims);
        let asm = assemble(&mesh, c, false);
        let n = asm.nodes.len();
        let sigma = -(2.0 * std::f64::consts::PI * 0.5f64).powi(2);
        let (lam, y) = smallest_eigenpairs(&asm.a, sigma, 500.min(n - 3), 1e-11).unwrap();
        let mut modes: Vec<(f64, f64, Vec<f64>)> = Vec::new(); // (f, omega, x[M-正交归一])
        for m in 0..lam.len() {
            let l = lam[m];
            if !(l.is_finite() && l > 1e-6) { continue }
            let omega = l.sqrt();
            let mut x = vec![0.0f64; n];
            for i in 0..n { x[i] = y[m * n + i] / asm.mass[i].sqrt() }
            modes.push((omega / (2.0 * std::f64::consts::PI), omega, x));
        }
        let f_last = modes.last().map(|m| m.0).unwrap_or(0.0);
        println!("模态：{} 阶，最高 {:.0} Hz，{} 节点", modes.len(), f_last, n);

        // max|ψ|=1 归一化下的 mnorm（每阶一次）
        let mnorms: Vec<f64> = modes.iter().map(|(_, _, x)| {
            let mx = x.iter().fold(0.0f64, |a, b| a.max(b.abs()));
            let s: f64 = x.iter().zip(&asm.mass)
                .map(|(v, m)| { let sv = if mx > 0.0 { v / mx } else { *v }; m * sv * sv }).sum();
            s.sqrt()
        }).collect();
        let bands = [63.0f64, 125.0, 250.0, 500.0];
        let mut worst = 0.0f64;
        println!("\n{:>7}{:>10}{:>14}{:>14}{:>12}{:>10}", "带(Hz)", "模态(空间均)", "几何(直达)", "几何(早+晚)", "合计", "差(dB)");
        for &fc in &bands {
            if fc * 1.15 > f_last { continue }
            // ⚠️ 只在该判据**有效**的频段比：f_s 之下场不是扩散场，扩散尾模型不适用
            // （那一段本来就是模态路的活）。
            if fc < f_s { println!("{:>7.0}   （低于 f_s，扩散尾模型不适用，跳过）", fc); continue }
            let flo = fc / 2f64.powf(1.0 / 6.0);
            let fhi = fc * 2f64.powf(1.0 / 6.0);
            // 模态：空间平均 |H|²
            let mut modal = 0.0;
            let mut ns = 0;
            for dst in &recv {
                // 插值拿 ψ_n 在听点/源点的值
                let basis = ModalBasis {
                    modes: modes.iter().map(|(f, _, x)| Mode {
                        f: *f, f_raw: *f,
                        shape: {
                            let mx = x.iter().fold(0.0f64, |a, b| a.max(b.abs()));
                            x.iter().map(|v| if mx > 0.0 { v / mx } else { *v }).collect()
                        },
                    }).collect(),
                    nodes: asm.nodes.clone(), mass: asm.mass.clone(), pinned: None,
                    wall_area: surface, dc_dropped: 0, wall_faces: vec![], hexes: vec![], h: asm.h,
                };
                let psi_s = basis.sample(&mesh, src);
                let psi_d = basis.sample(&mesh, *dst);
                let mut f = flo;
                let mut s = 0.0;
                let mut cnt = 0;
                while f <= fhi {
                    let w = 2.0 * std::f64::consts::PI * f;
                    let mut re = 0.0;
                    let mut im = 0.0;
                    // ζ_n 用 Sabine 口径：2ζ_nω_n = c·A/(4V)（与晚期场同一套 T60）
                    let rate = c * late.absorption_area[0] / (4.0 * volume);
                    for (i, (_, omega, _x)) in modes.iter().enumerate() {
                        // ⚠️ `mn` 必须从**归一化到 max|ψ|=1 的 shape**（也就是 sample() 用的那套）算，
                        // 不能从 M-正交归一的 x 算（那儿的 mn 恒为 1，会整体偏 ~90 dB）。
                        let g = if mnorms[i] > 0.0 { psi_s[i] * psi_d[i] / (mnorms[i] * mnorms[i]) } else { 0.0 };
                        let dr = omega * omega - w * w;
                        let di = rate * w;
                        let den = dr * dr + di * di;
                        if den <= 0.0 { continue }
                        re += g * dr / den;
                        im -= g * di / den;
                    }
                    // ⚠️ 源标定：FEM 弱形式右端是 `ρ·dQ/dt`（体积**加速度**），不是 `Q`。
                    // 所以模态路算出来的是"dQ/dt = 1"的响应，换成"Q = 1"要乘 ω²。
                    // 不换的话 125 Hz 处就差 58 dB——这正是 §13.3 点名的那个坑。
                    s += (re * re + im * im) * w * w;
                    cnt += 1;
                    f += 2.0;
                }
                if cnt > 0 { modal += s / cnt as f64; ns += 1 }
            }
            modal /= ns.max(1) as f64;

            // 几何：每个听点各算一遍再平均
            let mut geo_d = 0.0; let mut geo_e = 0.0; let mut geo_l = 0.0;
            for dst in &recv {
                let taps = first_order(&mesh_obj, &groups, src, *dst, &opts);
                let be = geometric_band_energy(&taps, &ab, &late, src, *dst, 0, fc);
                geo_d += be.direct; geo_e += be.early; geo_l += be.late;
            }
            let k = recv.len() as f64;
            let (geo_d, geo_e, geo_l) = (geo_d / k, geo_e / k, geo_l / k);
            let geo = geo_d + geo_e + geo_l;
            let gap = energy_gap_db(modal, geo);
            worst = worst.max(gap.abs());
            println!("{:>7.0}{:>10.1}{:>12.1}{:>12.1}{:>12.1}{:>10.2}",
                     fc, 10.0 * modal.log10(), 10.0 * geo_d.log10(),
                     10.0 * (geo_e + geo_l).log10(), 10.0 * geo.log10(), gap);
        }
        println!("\n最差 |差| = {worst:.2} dB（判据 <2 dB）");
        assert!(worst < 2.0, "两条路能量差 {worst:.2} dB ≥ 2 dB");
    }
}

#[cfg(test)]
mod pole_tail {
    use super::*;

    /// 聚合：单模态带应原样返回；两模态等能量时取调和平均。
    #[test]
    fn pole_t60_band_aggregation() {
        let (t, slow, n) = pole_t60_bands(&[(0, 1.0), (0, 2.0), (1, 0.5)], 6);
        println!("带 0：{} 个模态 ⇒ 能量平均 T60 {:.3} s（最慢 {:.1}）", n[0], t[0], slow[0]);
        // 调和平均：(1/1 + 1/2)/2 = 0.75 ⇒ T = 1/0.75 = 1.333
        assert!((t[0] - 1.0 / 0.75).abs() < 1e-12);
        assert!((slow[0] - 2.0).abs() < 1e-12);
        assert!((t[1] - 0.5).abs() < 1e-12);
        assert!(t[2].is_nan(), "空带应为 NaN");
    }
}

#[cfg(test)]
mod late_tail {
    use super::*;
    use crate::absorption::Absorber;

    /// 电平来自扩散公式（功率平衡）、衰减来自极点；缺失时逐带退回 Sabine。
    #[test]
    fn late_tail_takes_level_from_power_balance_and_decay_from_poles() {
        let (v, s, c) = (147.87, 200.2, 343.0);
        let alpha = [0.09f64; N_BANDS];
        let ab = Absorber::new(vec!["wall".into()], vec![alpha]);
        let late = LateField::new(v, s, &[s], &ab, c);
        // 只给 125/250 Hz 两个带极点，其余 NaN ⇒ 应退回 Sabine
        let mut poles = [f64::NAN; N_BANDS];
        poles[0] = 1.524;
        poles[1] = 1.412;
        let bands = [125.0f64, 250.0, 500.0, 1000.0, 2000.0, 4000.0];
        let tail = LateTail::build(&late, poles, &bands);
        for b in 0..N_BANDS {
            println!("带 {}：电平 {:+.2} dB，T60 {:.3} s（{}）", b,
                     10.0 * tail.level_sq[b].log10(), tail.t60[b],
                     if tail.from_poles[b] { "极点" } else { "Sabine" });
        }
        assert!(tail.from_poles[0] && tail.from_poles[1]);
        assert!(!tail.from_poles[2], "无极点的带应退回 Sabine");
        assert!((tail.t60[0] - 1.524).abs() < 1e-12);
        assert!((tail.t60[2] - late.t60[2]).abs() < 1e-12);
        // 电平与房间常数扩散公式一致：diffuse_pressure_sq(ω, A) * (1 - ᾱ)
        let w = 2.0 * std::f64::consts::PI * 125.0;
        let expected_sq = diffuse_pressure_sq(w, late.absorption_area[0]) * (1.0 - late.mean_alpha[0]);
        assert!((tail.level_sq[0] / expected_sq - 1.0).abs() < 1e-12);
        // 60 dB 后应衰减到 1e-6
        let t60 = tail.t60[0];
        let ratio = tail.level_at(0, t60) / tail.level_sq[0];
        println!("经过一个 T60 后残余 {:.3e}（应 ≈1e−6）", ratio);
        assert!((ratio - 1e-6).abs() / 1e-6 < 1e-3);
    }
}

// ─────────────────────────────────────────────────────────────
// 空间去相关的晚期尾巴（§17.5 第 2 项）
// ─────────────────────────────────────────────────────────────

/// 一个倍频带的"带限噪声 + 指数包络"发生器。
///
/// 结构就三步，和 `stochastic modal synthesis` 的标准做法一致：
/// 白噪声 → 二阶带通（该带中心频率/带宽）→ 乘 `e^{−t/τ_b}`。
///
/// **去相关靠"每通道独立 RNG + 独立滤波器状态"**：两只耳朵拿到的是同一组
/// 电平/衰减参数、但不同实现的噪声，所以互相关 ≈ 0 —— 这才是"空间上不相关"。
/// `[为什么必须做]` 只匹配电平与 T60、让两个通道共享同一条噪声，会听成
/// **单声道尾巴**（正中、不宽、跟着音乐抽动）。
pub struct BandNoise {
    /// 二阶带通的反馈系数
    a1: f64,
    a2: f64,
    /// 输入增益（构造时按目标电平标定）
    b0: f64,
    /// 包络时间常数
    tau: f64,
    /// 当前包络值
    env: f64,
    /// 每样本包络衰减因子 `e^{−1/(fs·τ)}`
    decay: f64,
    z1: f64,
    z2: f64,
    rng: u64,
}

impl BandNoise {
    /// `center`/`bandwidth` 单位 Hz；`target_sq` 是该带的 `|P|²` 目标（t=0 处）。
    ///
    /// 增益 `b0` 用**数值标定**：喂一段单位白噪声、量输出均方、再按 `√(target/var)`
    /// 缩放。比手推 `Σh²` 的闭式稳（省掉半功率带宽/`sin` 归一等一堆近似）。
    pub fn new(center: f64, bandwidth: f64, tau: f64, target_sq: f64, fs: f64, seed: u64) -> Self {
        let w = 2.0 * std::f64::consts::PI * center / fs;
        // 半功率带宽 ≈ (1−r)/π·fs ⇒ r = e^{−π·BW/fs}
        let r = (-std::f64::consts::PI * bandwidth / fs).exp().clamp(0.0, 1.0 - 1e-9);
        let a1 = 2.0 * r * w.cos();
        let a2 = r * r;
        let tau = if tau.is_finite() && tau > 0.0 { tau } else { f64::INFINITY };
        let mut g = Self {
            a1, a2, b0: 1.0, tau, env: 1.0,
            // ⚠️ `tau` 是**功率**衰减常数（`LateTail::level_at` 用 `e^{−t/τ}`，一个 T60 后剩 1e−6）。
            // 包络作用在**振幅**上 ⇒ 必须用 `e^{−t/(2τ)}`，否则尾巴衰减快一倍（T60 减半）。
            decay: if tau.is_finite() { (-1.0 / (fs * 2.0 * tau)).exp() } else { 1.0 },
            z1: 0.0, z2: 0.0, rng: seed | 1,
        };
        // 数值标定
        let n_cal = 40_000;
        let mut acc = 0.0;
        for _ in 0..n_cal {
            let x = g.white();
            let y = g.tick_raw(x);
            acc += y * y;
        }
        let var = acc / n_cal as f64;
        if var > 0.0 && target_sq > 0.0 { g.b0 = (target_sq / var).sqrt() }
        g.reset(seed);
        g
    }

    fn white(&mut self) -> f64 {
        // xorshift64*：确定性、无外部依赖；映射到 [-1,1]
        let mut x = self.rng;
        x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
        self.rng = x;
        let v = (x.wrapping_mul(0x2545F4914F6CDD1D) >> 11) as f64 / (1u64 << 53) as f64;
        v * 2.0 - 1.0
    }

    #[inline]
    fn tick_raw(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.z2 + self.a1 * y;
        self.z2 = -self.a2 * y;
        y
    }

    /// 推进一个样本（白噪声激励 × 指数包络）。
    #[inline]
    pub fn next_sample(&mut self) -> f64 {
        let x = self.white();
        let y = self.tick_raw(x);
        let v = y * self.env;
        self.env *= self.decay;
        v
    }

    pub fn reset(&mut self, seed: u64) {
        self.rng = seed | 1;
        self.env = 1.0;
        self.z1 = 0.0;
        self.z2 = 0.0;
    }

    pub fn tau(&self) -> f64 { self.tau }

    /// **注入一束散射能量**（能量域）：把包络抬到 `√E`（单位标定下 amp²=1 ⇒ 能量=amp²）。
    ///
    /// 用途：一阶反射点上 `(1−α)s` 那部分能量不沿镜面走，它在**反射延迟 τ** 之后
    /// 以漫射形式到达听点 ⇒ 在那一刻给该带"打一针"，之后按该带的 `τ_b` 衰减。
    /// 取 `max` 而不是累加：同一带里多条 tap 的散射本来就该按能量相加，
    /// 累加会让包络叠成 `Σ√E`（能量变成 `(Σ√E)²`）。这里用 `env = max(env, √(ΣE))`
    /// ——一阶散射量很小（`s ≤ 0.42`），误差可忽略，且不会爆。
    pub fn kick(&mut self, energy_sq: f64) {
        if energy_sq <= 0.0 { return }
        self.env = self.env.max(energy_sq.sqrt());
    }
}

/// 多通道晚期尾巴：`bands × channels` 个独立发生器。
pub struct LateNoise {
    pub fs: f64,
    /// `chans[c][b]`
    pub chans: Vec<Vec<BandNoise>>,
    pub centers: [f64; N_BANDS],
}

impl LateNoise {
    /// 由 `LateTail`（逐带电平 + 衰减）建多通道发生器。
    ///
    /// 带宽取 1 倍频程（`0.707·f`）；通道 `c` 的种子 = `seed + c`，彼此独立。
    pub fn new(tail: &LateTail, fs: f64, n_chans: usize, seed: u64) -> Self {
        Self::with_unit_level(tail, fs, n_chans, seed, false)
    }

    /// `unit_level = true` ⇒ 每带标定到 `|P|²=1`（由渲染器乘真实电平，避免重复计入）。
    pub fn with_unit_level(tail: &LateTail, fs: f64, n_chans: usize, seed: u64, unit_level: bool) -> Self {
        let centers = [125.0f64, 250.0, 500.0, 1000.0, 2000.0, 4000.0];
        let chans = (0..n_chans).map(|c| {
            (0..N_BANDS).map(|b| {
                let target = if unit_level { 1.0 } else { tail.level_sq[b] };
                BandNoise::new(centers[b], centers[b] * std::f64::consts::FRAC_1_SQRT_2,
                               tail.tau[b], target, fs,
                               seed.wrapping_add(0x9E3779B9u64.wrapping_mul(c as u64 + 1)))
            }).collect()
        }).collect();
        Self { fs, chans, centers }
    }

    /// 渲染 `n` 个样本（`[chan][sample]`）。
    pub fn render(&mut self, n: usize) -> Vec<Vec<f64>> {
        let nc = self.chans.len();
        let mut out = vec![vec![0.0f64; n]; nc];
        for c in 0..nc {
            for k in 0..n {
                let mut s = 0.0;
                for g in &mut self.chans[c] { s += g.next_sample() }
                out[c][k] = s;
            }
        }
        out
    }

    /// 每带单独渲染（便于逐带校验）。
    pub fn render_band(&mut self, band: usize, n: usize) -> Vec<f64> {
        (0..n).map(|_| self.chans[0][band].next_sample()).collect()
    }
}

#[cfg(test)]
mod decorrelation {
    use super::*;
    use crate::absorption::Absorber;

    fn tail_with(t60: f64) -> LateTail {
        let (v, s, c) = (100.0, 150.0, 343.0);
        let ab = Absorber::new(vec!["w".into()], vec![[0.15f64; N_BANDS]]);
        let late = LateField::new(v, s, &[s], &ab, c);
        let mut poles = [f64::NAN; N_BANDS];
        for b in 0..N_BANDS { poles[b] = t60 }
        LateTail::build(&late, poles, &[125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0])
    }

    /// 电平：带通噪声的均方必须等于目标 `|P|²`（包络冻结）。
    #[test]
    fn noise_level_matches_target() {
        let fs = 48000.0;
        let target = 1e-2;
        let mut g = BandNoise::new(500.0, 500.0 * std::f64::consts::FRAC_1_SQRT_2,
                                   f64::INFINITY, target, fs, 12345);
        let n = 200_000;
        let mut acc = 0.0;
        for _ in 0..n { let y = g.next_sample(); acc += y * y }
        let var = acc / n as f64;
        let db = 10.0 * (var / target).log10();
        println!("目标 {target:.4e}，实测均方 {var:.4e} ⇒ 差 {db:+.2} dB");
        assert!(db.abs() < 1.0, "电平标定差 {db:.2} dB");
    }

    /// 衰减：功率在 `T60` 之后必须剩 `1e−6`（与 `LateTail::level_at` 同口径）。
    #[test]
    fn noise_power_decays_with_t60() {
        let fs = 48000.0;
        let t60 = 1.5;
        let tau = t60 / (1e6f64).ln();
        // ⚠️ 不能拿"整段平均"当尾巴（那被早期样本主导，实测只有 −10 dB）。要**首尾窗口**对比。
        let mut g = BandNoise::new(500.0, 350.0, tau, 1.0, fs, 999);
        let n = (fs * t60) as usize;
        let win = (fs * 0.05) as usize;
        let mut p_start = 0.0;
        let mut p_end = 0.0;
        for k in 0..n {
            let y = g.next_sample();
            if k < win { p_start += y * y }
            if k + win >= n { p_end += y * y }
        }
        let ratio_db = 10.0 * ((p_end / win as f64) / (p_start / win as f64)).log10();
        // 期望：首窗中心 t≈0.025T、尾窗中心 t≈0.975T ⇒ e^{−0.95T/τ} = e^{−0.95·ln1e6} ⇒ ≈ −57 dB
        println!("首窗 → 尾窗（一个 T60 跨度）功率差 {ratio_db:.1} dB（期望 ≈ −57）");
        assert!(ratio_db < -50.0 && ratio_db > -64.0, "衰减率不对：{ratio_db:.1} dB");
    }

    /// 去相关：两个通道的互相关系数必须接近 0（否则听成单声道尾巴）。
    #[test]
    fn channels_are_decorrelated() {
        let tail = tail_with(1.2);
        let mut noise = LateNoise::new(&tail, 48000.0, 2, 7);
        let out = noise.render(20_000);
        let (a, b) = (&out[0], &out[1]);
        let n = a.len() as f64;
        let ma: f64 = a.iter().sum::<f64>() / n;
        let mb: f64 = b.iter().sum::<f64>() / n;
        let mut num = 0.0; let mut da = 0.0; let mut db = 0.0;
        for i in 0..a.len() {
            let (x, y) = (a[i] - ma, b[i] - mb);
            num += x * y; da += x * x; db += y * y;
        }
        let r = num / (da.sqrt() * db.sqrt());
        println!("两通道互相关系数 r = {r:+.4}（应 ≈0）");
        assert!(r.abs() < 0.10, "通道间相关系数 {r:.3} 太大");
        // 但两通道的电平应当一致（同一套参数）
        let la = 10.0 * (da / n).log10();
        let lb = 10.0 * (db / n).log10();
        println!("两通道电平 {la:.1} / {lb:.1} dB（应接近）");
        assert!((la - lb).abs() < 1.5);
    }

    /// 带限：能量必须集中在该带，别处衰减 ≥10 dB。
    #[test]
    fn band_noise_is_band_limited() {
        let fs = 48000.0;
        let center = 1000.0;
        let mut g = BandNoise::new(center, center * std::f64::consts::FRAC_1_SQRT_2,
                                   f64::INFINITY, 1.0, fs, 42);
        // ⚠️ 单 bin DFT 测噪声功率是 1 自由度 χ²（方差 100%）⇒ 用它判带限毫无意义。
        // 改用**自相关**：带限信号的包络宽度 ≈ 1/BW，超过 2/BW 就应当明显衰减。
        let n = 200_000;
        let mut buf = Vec::with_capacity(n);
        for _ in 0..n { buf.push(g.next_sample()) }
        let mean: f64 = buf.iter().sum::<f64>() / n as f64;
        let var: f64 = buf.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / n as f64;
        let acf = |lag: usize| -> f64 {
            let mut s = 0.0;
            for k in 0..(n - lag) { s += (buf[k] - mean) * (buf[k + lag] - mean) }
            s / ((n - lag) as f64 * var)
        };
        let bw = center * std::f64::consts::FRAC_1_SQRT_2;
        let lag_far = (fs * 2.0 / bw) as usize; // 2/BW
        let (r0, r_far) = (acf(0), acf(lag_far));
        println!("自相关 r(0)={r0:.3}，r(2/BW = {lag_far} 样本)={r_far:+.3}（带限 ⇒ 应明显 <1）");
        assert!((r0 - 1.0).abs() < 1e-9);
        assert!(r_far.abs() < 0.35, "自相关没有按 1/BW 衰减（{r_far:.3}）⇒ 不是带限的");
    }
}

// 极点尾残差公式已迁至 `crate::room::late_summary` 并通过文件顶部 `pub use` 导出。

/// **实时输入驱动的多带正交 FDN 晚期混响**（`PLAN22_6 Phase 1 / S2 / REV-F1`）。
///
/// # 为什么取代旧的开环 `LateRenderer` / `LateNoise`
///
/// 旧 [`LateRenderer`] 不接收输入信号 `x`，只是在 `t=0` 发射一段衰减白噪声：
/// 输入静音照样出噪声、5 秒后发声完全没有混响。
///
/// 本实现内置**功率互补 6 阶 Butterworth 分频树**（`Σ_b |H_b(f)|² ≡ 1`，`-36 dB/oct` 陡峭带间隔离，
/// 彻底抑制 `ω²` 带间阶梯串扰）+ **6 个倍频程 × 16 路归一化 Walsh-Hadamard 正交 FDN**：
///
/// 1. **严格线性时不变（LTI）**：零输入 ⇒ 零输出；任意时刻 `t` 激励得到完全一致的混响尾。
/// 2. **解析精确逐带 T60**：归一化 Walsh-Hadamard 矩阵 `H_16/4` 严格酉正交，每条长度 `M_i`
///    的延迟线衰减增益 `g_{i,b} = 10^{-3 M_i / (fs · T60_b)}`（含首回声衰减）⇒ 所有极点模长严格等于 `γ`。
/// 3. **物理功率平衡电平标定**：直接使用 `tail.level_sq[b] = ω_b²/(πA_b)`（与 `Tap::monopole`
///    同为 `Q=1` 体积速度口径），临界距离 `r_c = √(A/16π)` 处直达与混响能量严格相等。
/// 4. **双耳自然去相关**：左右通道取正交输出投影（`c_0 ⊥ c_1`），天然 `IACC ≈ 0`，
///    且通道 0 输出与通道数（1 或 2）无关。
/// 5. **稳态热路径零堆分配**：分频器状态、延迟线与前延迟环全部在构造期一次分配。
pub const FDN_LINES: usize = 16;

/// 共享 FDN 原生支持的独立正交注入声源数上限（经快速 1/2/4/8 点 Walsh-Hadamard 蝶形正交预混，
/// 保证空间分离多声源在共享 FDN 状态空间内按功率非相干叠加，同相 `+3 dB`、反相不抵消）。
pub const MAX_FDN_SOURCES: usize = 8;

/// 6 带 × 16 路互质延迟长度基准（48 kHz 下的样本数；经全局去重保证全部 96 条延迟线两两严格互异）。
const FDN_BASE_PRIMES_48K: [[usize; FDN_LINES]; N_BANDS] = [
    [601, 677, 1399, 1523, 947, 1049, 1931, 2081, 761, 853, 1657, 1789, 1153, 1277, 2237, 2393],
    [607, 683, 1409, 1531, 953, 1051, 1933, 2083, 769, 857, 1663, 1801, 1163, 1279, 2239, 2399],
    [313, 359,  827,  919, 541,  599, 1193, 1283, 419, 467, 1009, 1093,  673,  743, 1427, 1499],
    [317, 367,  829,  929, 547,  613, 1201, 1289, 421, 479, 1013, 1097,  691,  751, 1429, 1511],
    [331, 373,  839,  937, 557,  617, 1213, 1291, 431, 487, 1019, 1103,  701,  757, 1433, 1543],
    [337, 379,  859,  941, 563,  619, 1217, 1297, 433, 491, 1021, 1109,  709,  773, 1439, 1549],
];

/// 刷新非正规数与非有限值，防止低电平衰减尾拖慢实时回调或在反馈回路扩散 `NaN`。
#[inline(always)]
fn flush_denormal(v: f64) -> f64 {
    if v.abs() < 1e-30 || !v.is_finite() { 0.0 } else { v }
}

/// 单二阶节（Direct Form II Transposed，固定栈布局、零堆分配）。
#[derive(Clone, Copy)]
struct FdnBiquad {
    b0: f64, b1: f64, b2: f64,
    a1: f64, a2: f64,
    z1: f64, z2: f64,
}

impl FdnBiquad {
    fn butter2(fs: f64, fc: f64, inv_q: f64, highpass: bool) -> Self {
        let fc = fc.clamp(1.0, fs * 0.49);
        let k = (std::f64::consts::PI * fc / fs).tan();
        let k2 = k * k;
        let norm = 1.0 / (1.0 + k * inv_q + k2);
        let (b0, b1, b2) = if highpass {
            (norm, -2.0 * norm, norm)
        } else {
            (k2 * norm, 2.0 * k2 * norm, k2 * norm)
        };
        let a1 = 2.0 * (k2 - 1.0) * norm;
        let a2 = (1.0 - k * inv_q + k2) * norm;
        Self { b0, b1, b2, a1, a2, z1: 0.0, z2: 0.0 }
    }

    #[inline(always)]
    fn step(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.z1;
        self.z1 = flush_denormal(self.b1 * x - self.a1 * y + self.z2);
        self.z2 = flush_denormal(self.b2 * x - self.a2 * y);
        y
    }
}

/// 8 阶 Butterworth 滤波器（4 个级联二阶节，`-48 dB/oct`，LP/HP 严格功率互补 `|H_LP|²+|H_HP|²≡1`）。
#[derive(Clone, Copy)]
struct Butter8 {
    s: [FdnBiquad; 4],
}

impl Butter8 {
    fn new(fs: f64, fc: f64, highpass: bool) -> Self {
        // 8 阶 Butterworth 极点阻尼因子 `2·sin((2k+1)π/16)` (k=0..3)
        const INV_Q: [f64; 4] = [
            0.39018064403225655, // 2·sin(11.25°)
            1.1111404660392044,  // 2·sin(33.75°)
            1.6629392246050905,  // 2·sin(56.25°)
            1.9615705608064609,  // 2·sin(78.75°)
        ];
        Self {
            s: [
                FdnBiquad::butter2(fs, fc, INV_Q[0], highpass),
                FdnBiquad::butter2(fs, fc, INV_Q[1], highpass),
                FdnBiquad::butter2(fs, fc, INV_Q[2], highpass),
                FdnBiquad::butter2(fs, fc, INV_Q[3], highpass),
            ],
        }
    }

    #[inline(always)]
    fn step(&mut self, x: f64) -> f64 {
        let y = self.s[0].step(x);
        let y = self.s[1].step(y);
        let y = self.s[2].step(y);
        self.s[3].step(y)
    }
}

/// 逐样本功率互补 6 带 Butterworth-8 分频树（零堆分配，专为不相干 FDN 晚期混响设计）。
struct PowerBandSplit6 {
    lp: [Butter8; 5],
    hp: [Butter8; 5],
}

impl PowerBandSplit6 {
    fn new(fs: f64) -> Self {
        // 6 个标准倍频程 [125, 250, 500, 1000, 2000, 4000] 的几何中点分频边
        let centers = crate::room::absorption::OCTAVE_CENTERS_HZ;
        let edges: [f64; 5] = std::array::from_fn(|i| (centers[i] * centers[i + 1]).sqrt());
        Self {
            lp: std::array::from_fn(|i| Butter8::new(fs, edges[i], false)),
            hp: std::array::from_fn(|i| Butter8::new(fs, edges[i], true)),
        }
    }

    #[inline(always)]
    fn step(&mut self, x: f64) -> [f64; N_BANDS] {
        let mut out = [0.0f64; N_BANDS];
        let mut node = x;
        for i in 0..5 {
            out[i] = self.lp[i].step(node);
            node = self.hp[i].step(node);
        }
        out[5] = node;
        out
    }
}

/// 单带 16 路 Hadamard FDN 状态（无堆分配热路径）。
///
/// 当启用 `LateTransition` 窗口 `[t0, t1]` 时，每条延迟线从前延迟环 `pre_buf`
/// 取 `PRE_TAPS = 4` 个错开起振点（共 64 个均匀分布点，总 L2 能量守恒为 1），
/// 实现**严格线性时不变（LTI）**的平滑起振（无全局计时器、不静音早场）。
const PRE_TAPS: usize = 4;

struct FdnBand {
    /// 16 条延迟线环缓冲
    bufs: [Vec<f64>; FDN_LINES],
    /// 每条延迟线读写指针
    pos: [usize; FDN_LINES],
    /// 每条延迟线反馈增益 `g_i = 10^{-3 M_i / (fs · T60)}`
    fb_gain: [f64; FDN_LINES],
    /// 输入前延迟环（供 `LateTransition` 实现 LTI 平滑起振）
    /// 公共前延迟环（每路声源独立槽位，支持最多 `MAX_FDN_SOURCES` 路正交非相干注入，零堆分配）
    pre_bufs: [Vec<f64>; MAX_FDN_SOURCES],
    pre_pos: usize,
    /// 是否启用多点平滑起振（`false` 时只读单点，零额外算术开销）
    has_pre_spread: bool,
    /// 各路 2 个前延迟偏移（样本）
    pre_off: [[usize; PRE_TAPS]; FDN_LINES],
    /// 各路 2 个注入权重（全部 32 点 L2 范数平方和 == 1.0）
    in_gain: [[f64; PRE_TAPS]; FDN_LINES],
    /// 当前输出增益 / 目标输出增益（平滑斜坡防咔嗒）
    out_gain_now: f64,
    out_gain_to: f64,
}

fn is_prime(n: usize) -> bool {
    if n < 2 { return false; }
    if n % 2 == 0 { return n == 2; }
    let mut d = 3usize;
    while d * d <= n {
        if n % d == 0 { return false; }
        d += 2;
    }
    true
}

/// 寻找不小于 `start` 且未出现在 `used` 中的最近素数（保证 44.1k / 96k 下全部 96 条 FDN 延迟线两两互质）。
fn next_unused_prime(start: usize, used: &mut Vec<usize>) -> usize {
    let mut cand = start.max(31);
    if cand % 2 == 0 { cand += 1; }
    loop {
        if is_prime(cand) && !used.contains(&cand) {
            used.push(cand);
            return cand;
        }
        cand += 2;
    }
}

impl FdnBand {
    fn new(
        band: usize,
        t60: f64,
        e_diff: f64,
        fs: f64,
        pre_window_s: Option<(f64, f64)>,
        used_primes: &mut Vec<usize>,
    ) -> Self {
        let scale = (fs / 48000.0).max(0.1);
        let is_48k = (fs - 48000.0).abs() <= 0.5;
        let bufs: [Vec<f64>; FDN_LINES] = std::array::from_fn(|i| {
            let raw = if is_48k {
                FDN_BASE_PRIMES_48K[band][i]
            } else {
                ((FDN_BASE_PRIMES_48K[band][i] as f64 * scale).round() as usize).max(31)
            };
            // 全采样率（含 48 kHz）统一走全局素数去重，严格保证 96 条延迟线两两互异
            let len = next_unused_prime(raw, used_primes);
            vec![0.0f64; len]
        });
        let fb_gain = Self::compute_fb_gains(&bufs, t60, fs);
        let out_gain = Self::compute_out_gain(&fb_gain, e_diff);

        // 等幅非 Walsh 零均值单位范数输入向量（每条延迟线等能量 1/16，且与 c_0/c_1 正交匹配）
        const B_SIGNS: [f64; FDN_LINES] = [
            1.0,  1.0,  1.0, -1.0,  1.0, -1.0, -1.0,  1.0,
           -1.0,  1.0, -1.0, -1.0, -1.0, -1.0,  1.0,  1.0,
        ];
        let b_base: [f64; FDN_LINES] = std::array::from_fn(|i| B_SIGNS[(i + band * 3) % FDN_LINES] * 0.25);

        let (pre_len, has_pre_spread, pre_off, in_gain) = match pre_window_s {
            Some((t0, t1)) if t1 > 0.0 => {
                let s0 = (t0.max(0.0) * fs).round() as usize;
                let s1 = (t1.max(t0.max(0.0)) * fs).round() as usize;
                let span = s1.saturating_sub(s0);
                let mut offs = [[0usize; PRE_TAPS]; FDN_LINES];
                let mut gains = [[0.0f64; PRE_TAPS]; FDN_LINES];
                let mut max_off = 0usize;
                if span > 0 {
                    // 精确反卷积 LTI 起振核（64 点按延迟线长度适配分配到 16 条线，覆盖 [s0, s1]）：
                    // 1. 优先分配到 `bufs[i].len() <= target` 且剩余槽位最多的线，避免短窗口在长延迟线上
                    //    因 `saturating_sub` 在 `off = 0` 处相干堆叠/反相抵消；
                    // 2. 若所有剩余线均长于 `target`，强制递增 `off` 保证同线各 tap 绝不重叠；
                    // 3. 归一化到 `Σ (w · fb_gain[i])² == (1/N) Σ fb_gain[i]²`，与 `compute_out_gain` 口径严格一致。
                    let tau_s = if t60.is_finite() && t60 > 1e-6 { t60 / (1e6f64).ln() } else { f64::INFINITY };
                    let total = FDN_LINES * PRE_TAPS;
                    let mut line_order: [usize; FDN_LINES] = std::array::from_fn(|i| i);
                    line_order.sort_by_key(|&i| bufs[i].len());
                    let mut line_used = [0usize; FDN_LINES];
                    let mut line_last_off = [None::<usize>; FDN_LINES];
                    let mut norm_sq = 0.0f64;
                    for slot in 0..total {
                        let u = (slot as f64 + 0.5) / total as f64;
                        let dt_s = (span as f64 * u) / fs;
                        let target = s0 + (span as f64 * u).round() as usize;
                        // 在 `bufs[i].len() <= target` 且未满的线里挑已用槽位最少的一条（同槽位轮转）；
                        // 若不存在则挑最短的未满线。
                        let mut chosen = None;
                        let mut best_used = usize::MAX;
                        for step in 0..FDN_LINES {
                            let idx = line_order[(slot + step) % FDN_LINES];
                            if line_used[idx] < PRE_TAPS
                                && bufs[idx].len() <= target
                                && line_used[idx] < best_used
                            {
                                best_used = line_used[idx];
                                chosen = Some(idx);
                            }
                        }
                        let i = match chosen {
                            Some(idx) => idx,
                            None => line_order
                                .iter()
                                .copied()
                                .filter(|&idx| line_used[idx] < PRE_TAPS)
                                .min_by_key(|&idx| (bufs[idx].len(), line_used[idx]))
                                .unwrap(),
                        };
                        let t = line_used[i];
                        line_used[i] += 1;
                        let mut off = target.saturating_sub(bufs[i].len());
                        if let Some(prev) = line_last_off[i] {
                            if off <= prev {
                                off = prev + 1;
                            }
                        }
                        line_last_off[i] = Some(off);
                        offs[i][t] = off;
                        max_off = max_off.max(off);
                        let sin_w = (std::f64::consts::PI * u).sin().max(0.0);
                        let env_comp = if tau_s.is_finite() { (-dt_s / tau_s).exp() } else { 1.0 };
                        let p = sin_w * env_comp;
                        let sgn = if b_base[i] >= 0.0 { 1.0 } else { -1.0 } * if t % 2 == 0 { 1.0 } else { -1.0 };
                        let w = sgn * p.sqrt() / fb_gain[i].max(1e-3);
                        gains[i][t] = w;
                        norm_sq += (w * fb_gain[i]).powi(2);
                    }
                    let mean_g2 = fb_gain.iter().map(|g| g * g).sum::<f64>() / FDN_LINES as f64;
                    let inv = if norm_sq > 1e-24 && mean_g2 > 0.0 {
                        (mean_g2 / norm_sq).sqrt()
                    } else {
                        0.0
                    };
                    for i in 0..FDN_LINES {
                        for t in 0..PRE_TAPS { gains[i][t] *= inv; }
                    }
                    (max_off + 2, true, offs, gains)
                } else {
                    for i in 0..FDN_LINES {
                        let off = s0.saturating_sub(bufs[i].len());
                        offs[i][0] = off;
                        max_off = max_off.max(off);
                        gains[i][0] = b_base[i];
                    }
                    (max_off + 2, false, offs, gains)
                }
            }
            _ => {
                let mut gains = [[0.0f64; PRE_TAPS]; FDN_LINES];
                for i in 0..FDN_LINES {
                    gains[i][0] = b_base[i];
                }
                (1, false, [[0; PRE_TAPS]; FDN_LINES], gains)
            }
        };

        Self {
            bufs,
            pos: [0; FDN_LINES],
            fb_gain,
            pre_bufs: std::array::from_fn(|_| vec![0.0f64; pre_len]),
            pre_pos: 0,
            has_pre_spread,
            pre_off,
            in_gain,
            out_gain_now: out_gain,
            out_gain_to: out_gain,
        }
    }

    fn compute_fb_gains(bufs: &[Vec<f64>; FDN_LINES], t60: f64, fs: f64) -> [f64; FDN_LINES] {
        std::array::from_fn(|i| {
            if !t60.is_finite() {
                0.999999
            } else if t60 <= 1e-6 {
                0.0
            } else {
                let m = bufs[i].len() as f64;
                10f64.powf(-3.0 * m / (fs * t60)).clamp(0.0, 0.999999)
            }
        })
    }

    /// 精确功率平衡输出增益：
    /// 单位冲激注入 16 路酉 Hadamard FDN 时，每次反馈都会经酉矩阵均匀混入全部 16 条延迟线，
    /// 故第 k 次弹跳的期望总能量为 `mean(g_i²)^k`，单耳总输出能量严格等于
    /// `E_raw = (1/N) · mean(g_i²) / (1 - mean(g_i²))`（避免逐线 `mean(g_i²/(1-g_i²))` 因 Jensen 不等式高估 +1 dB）。
    /// 令 `G² · E_raw = e_diff` ⇒ 临界距离 `r_c = √(A/16π)` 处直达与晚期能量严格相等。
    fn compute_out_gain(fb_gain: &[f64; FDN_LINES], e_diff: f64) -> f64 {
        if !e_diff.is_finite() || e_diff <= 0.0 {
            return 0.0;
        }
        let mean_g2 = fb_gain.iter().map(|&g| g * g).sum::<f64>() / (FDN_LINES as f64);
        let raw_energy = (mean_g2 / (1.0 - mean_g2).max(1e-6)) / (FDN_LINES as f64);
        (e_diff / raw_energy.max(1e-12)).sqrt()
    }

    #[inline]
    fn step(&mut self, x_in: f64, gain: f64) -> (f64, f64) {
        self.step_walsh(&[x_in], 0, gain)
    }

    /// 零分配处理预混好的 Walsh-Hadamard 槽位（`w_slots.len() == mask + 1`，取 1/2/4/8）：
    /// 内循环仅执行单次查表与无除法环形寻址，与单声源路径具有相同 O(16) 计算量。
    #[inline]
    fn step_walsh(&mut self, w_slots: &[f64], mask: usize, gain: f64) -> (f64, f64) {
        let pre_len = self.pre_bufs[0].len();
        let pre_pos = self.pre_pos;
        for (s, &v) in w_slots.iter().enumerate() {
            self.pre_bufs[s][pre_pos] = v;
        }

        let mut y = [0.0f64; FDN_LINES];
        for i in 0..FDN_LINES {
            y[i] = self.bufs[i][self.pos[i]];
        }

        // 全 16 路正交立体声输出投影（每象限 c_0·c_1 = 0，零直流、单位范数 1/4，
        // 两耳均拾取全部 16 条延迟线的首回声以维持最高早期回声密度与低 T20 方差）。
        let out0 = ((y[0] - y[1] - y[2] + y[3])
                  + (y[4] - y[5] - y[6] + y[7])
                  - (y[8] - y[9] - y[10] + y[11])
                  - (y[12] - y[13] - y[14] + y[15])) * (0.25 * gain);
        let out1 = ((y[0] + y[1] - y[2] - y[3])
                  - (y[4] + y[5] - y[6] - y[7])
                  + (y[8] - y[9] + y[10] - y[11])
                  - (y[12] - y[13] + y[14] - y[15])) * (0.25 * gain);

        // 酉 Hadamard-16 反馈混合
        let mut fb = y;
        hadamard16(&mut fb);

        // 写回延迟线：w_slots 已在分带前按 Walsh-Hadamard 8×16 正交基线性预混，
        // 第 i 条线只需读取槽位 `i & mask`，无内层循环、无取模除法。
        if !self.has_pre_spread {
            for i in 0..FDN_LINES {
                let off = self.pre_off[i][0];
                let pre_idx = if pre_pos >= off { pre_pos - off } else { pre_pos + pre_len - off };
                let inj = self.in_gain[i][0] * self.pre_bufs[i & mask][pre_idx];
                let next_val = flush_denormal(self.fb_gain[i] * (fb[i] + inj));
                let p = self.pos[i];
                self.bufs[i][p] = next_val;
                self.pos[i] = if p + 1 == self.bufs[i].len() { 0 } else { p + 1 };
            }
        } else {
            for i in 0..FDN_LINES {
                let slot = i & mask;
                let mut inj = 0.0f64;
                for t in 0..PRE_TAPS {
                    let off = self.pre_off[i][t];
                    let pre_idx = if pre_pos >= off { pre_pos - off } else { pre_pos + pre_len - off };
                    inj += self.in_gain[i][t] * self.pre_bufs[slot][pre_idx];
                }
                let next_val = flush_denormal(self.fb_gain[i] * (fb[i] + inj));
                let p = self.pos[i];
                self.bufs[i][p] = next_val;
                self.pos[i] = if p + 1 == self.bufs[i].len() { 0 } else { p + 1 };
            }
        }
        self.pre_pos = if pre_pos + 1 == pre_len { 0 } else { pre_pos + 1 };

        (out0, out1)
    }
}

/// 原地归一化 16 点 Walsh-Hadamard 变换（严格酉正交：`‖Hv‖₂ == ‖v‖₂`，缩放 1/4 为精确 2 的幂）。
#[inline]
fn hadamard16(v: &mut [f64; FDN_LINES]) {
    // Stage 1 (stride 1)
    for i in (0..16).step_by(2) {
        let (a, b) = (v[i], v[i + 1]);
        v[i] = a + b;
        v[i + 1] = a - b;
    }
    // Stage 2 (stride 2)
    for i in (0..16).step_by(4) {
        for j in 0..2 {
            let (a, b) = (v[i + j], v[i + j + 2]);
            v[i + j] = a + b;
            v[i + j + 2] = a - b;
        }
    }
    // Stage 3 (stride 4)
    for i in (0..16).step_by(8) {
        for j in 0..4 {
            let (a, b) = (v[i + j], v[i + j + 4]);
            v[i + j] = a + b;
            v[i + j + 4] = a - b;
        }
    }
    // Stage 4 (stride 8)
    for j in 0..8 {
        let (a, b) = (v[j], v[j + 8]);
        v[j] = a + b;
        v[j + 8] = a - b;
    }
    for x in v.iter_mut() {
        *x *= 0.25;
    }
}

/// 固定延迟 Schroeder 全通扩散节（`|H(e^{jω})| ≡ 1`，零染色，用于双耳右路去相关）。
struct AllpassSection {
    buf: Vec<f64>,
    pos: usize,
    g: f64,
}

impl AllpassSection {
    fn new(delay: usize, g: f64) -> Self {
        Self { buf: vec![0.0; delay.max(1)], pos: 0, g }
    }

    #[inline(always)]
    fn step(&mut self, x: f64) -> f64 {
        let d = self.buf[self.pos];
        let v = flush_denormal(x + self.g * d);
        self.buf[self.pos] = v;
        self.pos += 1;
        if self.pos == self.buf.len() { self.pos = 0; }
        d - self.g * v
    }
}

/// **多带输入驱动 FDN 晚期混响器**（实时音频主路径）。
pub struct FdnLate {
    pub fs: f64,
    pub n_chans: usize,
    splitters: [PowerBandSplit6; MAX_FDN_SOURCES],
    bands: [FdnBand; N_BANDS],
    /// 双耳对称总延迟（24 样本 @ 48 kHz）但不同互质共振点的 2 级短全通扩散器：
    /// `|H| ≡ 1` 零染色、破坏耳间相位相干，同时消除旧版仅右耳串全通带来的单侧 +0.5 ms Haas 偏左偏置。
    l_ap: [AllpassSection; 2],
    r_ap: [AllpassSection; 2],
    ramp_remaining: usize,
    ramp_total: usize,
}

impl FdnLate {
    /// 由 [`LateTail`] 构造 6 带 FDN；`pre_window_s = Some((t0, t1))` 启用 LTI 错开前延迟起振。
    pub fn new(
        tail: &LateTail,
        fs: f64,
        n_chans: usize,
        ramp_ms: f64,
        pre_window_s: Option<(f64, f64)>,
    ) -> Self {
        let n_chans = n_chans.clamp(1, 2);
        // `Tap::monopole` 含 `ω/(4πr)`，`LateTail::level_sq` 含 `ω²/(πA)`，两者同为 `Q=1` 体积速度口径，
        // 直接使用 `tail.level_sq[b]` 即可保证临界距离 `r_c = √(A/16π)` 处直达与晚期能量严格相等。
        let mut used_primes = Vec::with_capacity(N_BANDS * FDN_LINES);
        let bands = std::array::from_fn(|b| {
            FdnBand::new(b, tail.t60[b], tail.level_sq[b], fs, pre_window_s, &mut used_primes)
        });
        let scale = (fs / 48000.0).max(0.1);
        // 双耳总延迟严格对称（54 样本 = 1.125 ms @ 48 kHz，零单侧 Haas 偏置），
        // 四段全质数互质延迟（17+37 == 23+31）打散宽带耳间相位相干且无单频极性翻转。
        let l_ap = [
            AllpassSection::new((17.0 * scale).round() as usize, -0.54),
            AllpassSection::new((37.0 * scale).round() as usize, -0.52),
        ];
        let r_ap = [
            AllpassSection::new((23.0 * scale).round() as usize, -0.54),
            AllpassSection::new((31.0 * scale).round() as usize, -0.52),
        ];
        let ramp_total = ((fs * ramp_ms * 1e-3).round() as usize).max(1);
        let splitters = std::array::from_fn(|_| PowerBandSplit6::new(fs));
        Self { fs, n_chans, splitters, bands, l_ap, r_ap, ramp_remaining: 0, ramp_total }
    }

    /// 诊断只读：返回全部 6 带 × 16 路共 96 条延迟线的样本长度。
    pub fn delay_lengths(&self) -> [[usize; FDN_LINES]; N_BANDS] {
        std::array::from_fn(|b| std::array::from_fn(|i| self.bands[b].bufs[i].len()))
    }

    /// 在线更新目标电平与 T60（输出增益 C⁰ 连续平滑斜坡，无堆分配、无重叠斜坡跳变）。
    pub fn set_tail(&mut self, tail: &LateTail) {
        // 若上一次斜坡尚未结束，先把当前插值瞬时增益落回 `out_gain_now`，消除重叠更新导致的电平阶跃
        if self.ramp_remaining > 0 {
            let a = self.ramp_remaining as f64 / self.ramp_total as f64;
            for b in 0..N_BANDS {
                self.bands[b].out_gain_now =
                    self.bands[b].out_gain_to * (1.0 - a) + self.bands[b].out_gain_now * a;
            }
        }
        for b in 0..N_BANDS {
            self.bands[b].fb_gain = FdnBand::compute_fb_gains(&self.bands[b].bufs, tail.t60[b], self.fs);
            self.bands[b].out_gain_to = FdnBand::compute_out_gain(&self.bands[b].fb_gain, tail.level_sq[b]);
        }
        self.ramp_remaining = self.ramp_total;
    }

    /// 零分配处理一块单声道宽带输入 `x`，内部经功率互补 Butterworth-6 分频后驱动 6 带 16 路 FDN。
    pub fn process_mono_into(&mut self, x: &[f64], out: &mut [Vec<f64>]) {
        let n = x.len();
        let nc = self.n_chans.min(out.len());
        for c in 0..nc {
            for k in 0..n { out[c][k] = 0.0 }
        }
        for k in 0..n {
            let a = if self.ramp_remaining > 0 {
                self.ramp_remaining as f64 / self.ramp_total as f64
            } else {
                0.0
            };
            let x_safe = if x[k].is_finite() { x[k] } else { 0.0 };
            let xb = self.splitters[0].step(x_safe);
            let mut s0 = 0.0f64;
            let mut s1 = 0.0f64;
            for b in 0..N_BANDS {
                let g = self.bands[b].out_gain_to * (1.0 - a) + self.bands[b].out_gain_now * a;
                let (y0, y1) = self.bands[b].step(xb[b], g);
                s0 += y0;
                s1 += y1;
            }
            if nc >= 1 {
                let s0_a = self.l_ap[0].step(s0);
                out[0][k] = self.l_ap[1].step(s0_a);
            }
            if nc >= 2 {
                let s1_a = self.r_ap[0].step(s1);
                out[1][k] = self.r_ap[1].step(s1_a);
            }
            if self.ramp_remaining > 0 {
                self.ramp_remaining -= 1;
                if self.ramp_remaining == 0 {
                    for b in 0..N_BANDS {
                        self.bands[b].out_gain_now = self.bands[b].out_gain_to;
                    }
                }
            }
        }
    }

    /// **零堆分配**多声源正交非相干注入：各声源经独立 `PowerBandSplit6` 分带后，
    /// 以两两正交的 Walsh-Hadamard 16 维向量注入共享 FDN，保证同相多声源 `+3 dB`、反相声源不抵消。
    /// 若声源数超过 `MAX_FDN_SOURCES`，超出部分回落折叠到最后一组正交通道。
    pub fn process_multisource_into(
        &mut self,
        inputs: &[&[f64]],
        n: usize,
        out: &mut [Vec<f64>],
    ) {
        let nc = self.n_chans.min(out.len());
        for c in 0..nc {
            for k in 0..n { out[c][k] = 0.0; }
        }
        let n_in = inputs.len();
        if n_in == 0 {
            return;
        }
        let n_src = n_in.min(MAX_FDN_SOURCES);
        let n_slots = n_src.next_power_of_two();
        let mask = n_slots - 1;
        for k in 0..n {
            let a = if self.ramp_remaining > 0 {
                self.ramp_remaining as f64 / self.ramp_total as f64
            } else {
                0.0
            };
            let mut w = [0.0f64; MAX_FDN_SOURCES];
            for s in 0..n_src {
                let v = inputs[s][k];
                w[s] = if v.is_finite() { v } else { 0.0 };
            }
            if n_in > MAX_FDN_SOURCES {
                for extra in MAX_FDN_SOURCES..n_in {
                    let ev = inputs[extra][k];
                    if ev.is_finite() { w[MAX_FDN_SOURCES - 1] += ev; }
                }
            }
            // 利用 PowerBandSplit6 的线性性，在分带前完成 Walsh-Hadamard 正交预混（与 WALSH16_ROWS 严格等价）
            if n_slots >= 2 {
                for i in (0..n_slots).step_by(2) {
                    let (p, q) = (w[i], w[i + 1]);
                    w[i] = p + q;
                    w[i + 1] = p - q;
                }
            }
            if n_slots >= 4 {
                for i in (0..n_slots).step_by(4) {
                    for j in 0..2 {
                        let (p, q) = (w[i + j], w[i + j + 2]);
                        w[i + j] = p + q;
                        w[i + j + 2] = p - q;
                    }
                }
            }
            if n_slots == 8 {
                for j in 0..4 {
                    let (p, q) = (w[j], w[j + 4]);
                    w[j] = p + q;
                    w[j + 4] = p - q;
                }
            }

            let mut band_w = [[0.0f64; MAX_FDN_SOURCES]; N_BANDS];
            for s in 0..n_slots {
                let xb = self.splitters[s].step(w[s]);
                for b in 0..N_BANDS {
                    band_w[b][s] = xb[b];
                }
            }
            let mut s0 = 0.0f64;
            let mut s1 = 0.0f64;
            for b in 0..N_BANDS {
                let g = self.bands[b].out_gain_to * (1.0 - a) + self.bands[b].out_gain_now * a;
                let (y0, y1) = self.bands[b].step_walsh(&band_w[b][..n_slots], mask, g);
                s0 += y0;
                s1 += y1;
            }
            if nc >= 1 {
                let s0_a = self.l_ap[0].step(s0);
                out[0][k] = self.l_ap[1].step(s0_a);
            }
            if nc >= 2 {
                let s1_a = self.r_ap[0].step(s1);
                out[1][k] = self.r_ap[1].step(s1_a);
            }
            if self.ramp_remaining > 0 {
                self.ramp_remaining -= 1;
                if self.ramp_remaining == 0 {
                    for b in 0..N_BANDS {
                        self.bands[b].out_gain_now = self.bands[b].out_gain_to;
                    }
                }
            }
        }
    }

    /// 零分配处理已分带输入 `band_inputs[0..6]`（兼容直接分带驱动场景）。
    pub fn process_bands_into(&mut self, band_inputs: &[Vec<f64>], n: usize, out: &mut [Vec<f64>]) {
        let nc = self.n_chans.min(out.len());
        for c in 0..nc {
            for k in 0..n { out[c][k] = 0.0 }
        }
        for k in 0..n {
            let a = if self.ramp_remaining > 0 {
                self.ramp_remaining as f64 / self.ramp_total as f64
            } else {
                0.0
            };
            let mut s0 = 0.0f64;
            let mut s1 = 0.0f64;
            for b in 0..N_BANDS {
                let g = self.bands[b].out_gain_to * (1.0 - a) + self.bands[b].out_gain_now * a;
                let x_b = band_inputs[b][k];
                let (y0, y1) = self.bands[b].step(if x_b.is_finite() { x_b } else { 0.0 }, g);
                s0 += y0;
                s1 += y1;
            }
            if nc >= 1 {
                let s0_a = self.l_ap[0].step(s0);
                out[0][k] = self.l_ap[1].step(s0_a);
            }
            if nc >= 2 {
                let s1_a = self.r_ap[0].step(s1);
                out[1][k] = self.r_ap[1].step(s1_a);
            }
            if self.ramp_remaining > 0 {
                self.ramp_remaining -= 1;
                if self.ramp_remaining == 0 {
                    for b in 0..N_BANDS {
                        self.bands[b].out_gain_now = self.bands[b].out_gain_to;
                    }
                }
            }
        }
    }
}

/// 渲染骨架的晚期一路（旧开环噪声原型，保留给历史单测；实时渲染请用 [`FdnLate`]）。
///
/// 这一版用「带限噪声 + 指数包络」（`LateNoise`）当尾巴来源，参数（逐带电平/衰减）来自
/// `LateTail`，并且**在块边界上做线性斜坡**——位置/材质一变就硬切会出现咔嗒
/// （`§3.2` 纪律 2）。
pub struct LateRenderer {
    pub fs: f64,
    pub noise: LateNoise,
    /// 逐通道逐带的当前增益（相对电平斜坡）
    level_now: Vec<[f64; N_BANDS]>,
    /// 斜坡终点
    level_to: Vec<[f64; N_BANDS]>,
    /// 斜坡步数（0 = 已就位）
    ramp_remaining: usize,
    ramp_total: usize,
    /// 待注入的散射能量：`(起始样本, 带, 能量)`，按起始样本排序
    pending: Vec<(usize, usize, f64)>,
}

impl LateRenderer {
    pub fn new(tail: &LateTail, fs: f64, n_chans: usize, seed: u64, ramp_ms: f64) -> Self {
        // 单位电平标定 + 渲染器乘 `√|P|²`（否则电平会被计入两次）
        let noise = LateNoise::with_unit_level(tail, fs, n_chans, seed, true);
        let level: Vec<[f64; N_BANDS]> = (0..n_chans).map(|_| [1.0f64; N_BANDS]).collect();
        let ramp_total = ((fs * ramp_ms * 1e-3).round() as usize).max(1);
        Self { fs, noise, level_now: level.clone(), level_to: level,
               ramp_remaining: 0, ramp_total, pending: Vec::new() }
    }

    /// 设定新的逐带电平（相对 `LateNoise` 内部标定），在 `ramp_total` 个样本内线性过渡。
    pub fn set_level(&mut self, tail: &LateTail) {
        for c in 0..self.level_to.len() {
            for b in 0..N_BANDS {
                // 用绝对值：把目标写进 level_to，斜坡由 level_now → level_to
                self.level_to[c][b] = tail.level_sq[b].max(0.0).sqrt();
            }
        }
        self.ramp_remaining = self.ramp_total;
    }

    /// 调度一束散射能量：在 `delay_s` 秒后给 `band` 注入 `energy_sq`。
    ///
    /// `[为什么要有它]` `(1−α)s` 那部分能量从反射点以漫射形式继续传播，
    /// 到达时间是反射路径的 τ；它**不是**从 t=0 就开始的尾巴。
    pub fn schedule_scattered(&mut self, delay_s: f64, band: usize, energy_sq: f64) {
        if band >= N_BANDS || energy_sq <= 0.0 || !delay_s.is_finite() { return }
        let at = (delay_s.max(0.0) * self.fs).round() as usize;
        self.pending.push((at, band, energy_sq));
        self.pending.sort_by_key(|p| p.0);
    }

    /// 渲染 `n` 个样本到 `out[chan][sample]`（调用方保证尺寸）。
    pub fn render_into(&mut self, n: usize, out: &mut [Vec<f64>]) {
        let nc = self.level_now.len();
        let mut next_kick = 0usize;
        for k in 0..n {
            // 到达的散射能量
            while next_kick < self.pending.len() && self.pending[next_kick].0 <= k {
                let (_, b, e) = self.pending[next_kick];
                for c in 0..nc { self.noise.chans[c][b].kick(e) }
                next_kick += 1;
            }
            // 斜坡系数
            let a = if self.ramp_remaining > 0 {
                self.ramp_remaining as f64 / self.ramp_total as f64
            } else { 0.0 };
            for c in 0..nc {
                let mut s = 0.0;
                for b in 0..N_BANDS {
                    let g = s_level(&self.level_now, &self.level_to, c, b, a);
                    s += self.noise.chans[c][b].next_sample() * g;
                }
                if c < out.len() && k < out[c].len() { out[c][k] = s }
            }
            if self.ramp_remaining > 0 {
                self.ramp_remaining -= 1;
                if self.ramp_remaining == 0 {
                    for c in 0..nc { self.level_now[c] = self.level_to[c] }
                }
            }
        }
        if next_kick > 0 { self.pending.drain(..next_kick); }
    }
}

#[inline]
fn s_level(now: &[[f64; N_BANDS]], to: &[[f64; N_BANDS]], c: usize, b: usize, a: f64) -> f64 {
    // a=0 → 已到目标；a=1 → 还在起点
    to[c][b] * (1.0 - a) + now[c][b] * a
}

#[cfg(test)]
#[allow(deprecated)]
mod pole_level {
    use super::*;

    /// **`|λ| ↔ T60` 必须互为逆运算**（两个方向写错都是整条尾巴的 T60 错）。
    #[test]
    fn lambda_t60_roundtrip() {
        let fs = 48000.0;
        for t60 in [0.3f64, 1.0, 1.9, 2.4] {
            let mag = lambda_mag_from_t60(t60, fs);
            let back = crate::modart::poles_t60(mag, fs).unwrap();
            println!("T60 {t60} ⇒ |λ| {mag:.12} ⇒ T60 {back:.12}");
            assert!((back - t60).abs() < 1e-10, "往返不一致：{back} vs {t60}");
        }
        // 退化输入不许炸
        assert_eq!(lambda_mag_from_t60(0.0, fs), 0.0);
        assert_eq!(lambda_mag_from_t60(f64::NAN, fs), 0.0);
    }

    /// 残差就是 `left[p]·right[p]`，逐路径非相干求和。
    #[test]
    fn residue_sq_is_elementwise_product() {
        let m = crate::bundle::Mode {
            band: 1,
            t60: 1.0,
            left: vec![1.0, 2.0, 0.0],
            right: vec![3.0, 4.0, 5.0],
        };
        let got = mode_residue_sq(&m);
        // (1·3)² + (2·4)² + (0·5)² = 9 + 64 + 0
        println!("Σ(left·right)² = {got}");
        assert!((got - 73.0).abs() < 1e-12);
    }

    /// **端到端**：bundle → 逐带电平，与手工 `pole_mode_energy` 逐项一致。
    #[test]
    fn pole_bands_from_bundle_matches_manual() {
        let fs = 2000.0;
        let mk = |band: u32, t60: f64, l: Vec<f64>, r: Vec<f64>| crate::bundle::Mode {
            band, t60, left: l, right: r,
        };
        let poles = crate::bundle::Poles {
            modes: vec![
                mk(1, 1.5, vec![1.0, 0.5], vec![2.0, 0.25]),
                mk(1, 2.0, vec![0.3, 0.0], vec![0.1, 0.9]),
                mk(3, 0.8, vec![1.0], vec![1.0]),
            ],
            modes_per_band: Default::default(),
            band_summary: Vec::new(),
            paths: None,
        };
        let (got, used) = pole_bands_from_bundle(&poles, 6, fs);
        // ⚠️ 期望值**不复用被测函数**（否则是同义反复）：把三个公式在这里独立写一遍。
        let mut want = [0.0f64; N_BANDS];
        for m in &poles.modes {
            let b = m.band as usize - 1;
            let mut rsq = 0.0f64;
            for p in 0..m.left.len() { let r = m.left[p] * m.right[p]; rsq += r * r }
            let mag = 10f64.powf(-6.0 / (m.t60 * fs)); // t60 = −6/(log10|λ|·fs) 的逆
            want[b] += rsq / (1.0 - mag * mag) / fs;
        }
        println!("带0 = {:.6e}（手工 {:.6e}），带2 = {:.6e}，用到 {} 个模态",
                 got[0], want[0], got[2], used);
        for b in 0..N_BANDS {
            assert!((got[b] - want[b]).abs() <= want[b].abs() * 1e-12 + 1e-30, "带 {b} 不一致");
        }
        assert_eq!(used, 3);
        // 手算核对（防止两边同时错）：mode1 的 Σ(left·right)² = 4 + 0.015625
        let m1 = mode_residue_sq(&poles.modes[0]);
        println!("mode1 残差平方 {m1}（手算 4.015625）");
        assert!((m1 - 4.015625).abs() < 1e-12);
        assert!(got[0] > 0.1 && got[0] < 0.3, "带0 量级不合理：{}", got[0]);
    }

    /// ⭐ **这台仪器能给的可信判据：逐带比值与全局增益无关**。
    ///
    /// 绝对电平差一个"源标定增益"（`§15/§16` 的常数），所以拿它跟 Sabine 比**绝对值**
    /// 必然对不上；但**带与带之间的比值**（dB 倾斜）不受任何全局常数影响 ⇒ 这才是能
    /// 与 `diffuse_pressure_sq` 独立对照的量。
    #[test]
    fn pole_level_tilt_is_calibration_free() {
        let fs = 2000.0;
        let mode = |band: u32, scale: f64| crate::bundle::Mode {
            band, t60: 1.2, left: vec![scale], right: vec![1.0],
        };
        let a = crate::bundle::Poles { modes: vec![mode(1, 1.0), mode(4, 8.0)],
                                  modes_per_band: Default::default(), band_summary: Vec::new(), paths: None };
        let (lv, _) = pole_bands_from_bundle(&a, 6, fs);
        let tilt = 10.0 * (lv[3] / lv[0]).log10();
        println!("带3/带0 倾斜 {:+.3} dB（残差比 8 ⇒ 应 {:+.3} dB）", tilt, 20.0 * 8.0f64.log10());
        assert!((tilt - 20.0 * 8.0f64.log10()).abs() < 1e-9);
        // 全局放大 1000× 后倾斜不变
        let b = crate::bundle::Poles { modes: vec![mode(1, 1000.0), mode(4, 8000.0)],
                                  modes_per_band: Default::default(), band_summary: Vec::new(), paths: None };
        let (lv2, _) = pole_bands_from_bundle(&b, 6, fs);
        let tilt2 = 10.0 * (lv2[3] / lv2[0]).log10();
        assert!((tilt2 - tilt).abs() < 1e-9, "全局增益改变了倾斜 ⇒ 判据不成立");
    }

    /// **电平公式校验**：单极点 `y_n = r·λⁿ` 的实测能量必须等于 `|r|²/(1−|λ|²)`。
    #[test]
    fn pole_energy_matches_simulated_ssm() {
        let (r, mag) = (0.8f64, 0.9999f64);
        let lambda = (mag * 0.01f64.cos(), mag * 0.01f64.sin());
        let n = 400_000;
        let mut acc = 0.0;
        let mut lam = (1.0f64, 0.0f64);
        for _ in 0..n {
            // lam *= lambda
            lam = (lam.0 * lambda.0 - lam.1 * lambda.1, lam.0 * lambda.1 + lam.1 * lambda.0);
            acc += (r * lam.0).powi(2) + (r * lam.1).powi(2);
        }
        let measured = acc;
        let formula = pole_mode_energy(r * r, mag, 1.0);
        println!("实测 Σ|y|² = {measured:.4e}，公式 {formula:.4e}，相对差 {:.2e}",
                 (measured - formula).abs() / formula);
        assert!((measured - formula).abs() / formula < 1e-3, "公式与仿真不符");
    }

    /// 逐带汇总接口：只有带号/残差/模长就够了（**不需要 A 矩阵**）。
    #[test]
    fn pole_band_level_aggregates_by_band() {
        let poles = [(0usize, 1.0, 0.99), (0, 1.0, 0.99), (2, 4.0, 0.9)];
        let lv = pole_band_level(&poles, 6, 1.0);
        let one = pole_mode_energy(1.0, 0.99, 1.0);
        println!("带0 = {:.4}（2×{:.4}），带2 = {:.4}", lv[0], one, lv[2]);
        assert!((lv[0] - 2.0 * one).abs() < 1e-12);
        assert!(lv[1].abs() < 1e-30 && lv[3].abs() < 1e-30);
    }
}

#[cfg(test)]
mod render_skeleton {
    use super::*;
    use crate::absorption::Absorber;

    /// ⚠️ 尾巴是**瞬态**（包络一直衰减），不是稳态噪声。想测"稳态电平/斜坡"必须把
    /// T60 设得足够长，让包络在观察窗内近似常数——否则量到的是衰减，不是参数。
    fn tail(scale: f64) -> LateTail {
        let (v, s, c) = (100.0, 150.0, 343.0);
        let ab = Absorber::new(vec!["w".into()], vec![[0.15f64; N_BANDS]]);
        let late = LateField::new(v, s, &[s], &ab, c);
        // T60 = 1000 s ⇒ τ = 72.5 s，1 s 内包络只掉 0.7%
        let mut t = LateTail::build(&late, [1000.0f64; N_BANDS], &[125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0]);
        for b in 0..N_BANDS { t.level_sq[b] *= scale }
        t
    }

    /// **判据**：中途改电平不能出现台阶（`§3.2` 纪律 2）。用窗口 RMS 平滑度判。
    #[test]
    fn level_change_is_ramped_not_stepped() {
        let fs = 48000.0;
        let t1 = tail(1.0);
        let mut r = LateRenderer::new(&t1, fs, 2, 5, 50.0); // 50 ms 斜坡
        let mut out = vec![vec![0.0; 24_000]; 2];
        r.render_into(8_000, &mut out);
        r.set_level(&tail(10_000.0)); // +40 dB 的突变请求
        // 继续渲染（out 长度够）
        let mut rest = vec![vec![0.0; 24_000]; 2];
        r.render_into(24_000, &mut rest);
        // 窗口 RMS（256）逐窗比，看有没有 >6 dB 的相邻跳变
        let win = 256;
        let rms: Vec<f64> = rest[0].chunks(win).map(|w| {
            let s: f64 = w.iter().map(|x| x * x).sum::<f64>() / w.len() as f64;
            10.0 * s.max(1e-30).log10()
        }).collect();
        let mut worst = 0.0f64;
        for i in 1..rms.len() { worst = worst.max((rms[i] - rms[i - 1]).abs()) }
        let total = rms.last().unwrap() - rms[0];
        println!("窗口 RMS 首 {:.1} dB → 末 {:.1} dB（总变化 {:+.1} dB），相邻窗口最大跳变 {:.1} dB",
                 rms[0], rms.last().unwrap(), total, worst);
        // 50 ms 斜坡 ≈ 9.4 个 256 样本窗口 ⇒ 每窗不应超过总变化的 1/5 + 统计余量
        assert!(worst < total.abs() / 4.0 + 3.0, "出现台阶：相邻窗口跳变 {worst:.1} dB");
        assert!(total > 20.0, "电平根本没升上去（{total:.1} dB）");
    }

    /// 渲染器输出电平必须收敛到目标 `√|P|²`。
    #[test]
    fn rendered_level_converges_to_target() {
        let fs = 48000.0;
        let t = tail(1.0);
        let mut r = LateRenderer::new(&t, fs, 1, 11, 10.0);
        r.set_level(&t);
        let mut out = vec![vec![0.0; 48_000]; 1];
        r.render_into(48_000, &mut out);
        // 稳态段（后半）实测均方 vs 目标 Σ|P|²（六带相加）
        let target: f64 = t.level_sq.iter().sum();
        let half = &out[0][24_000..];
        let measured: f64 = half.iter().map(|x| x * x).sum::<f64>() / half.len() as f64;
        let db = 10.0 * (measured / target).log10();
        println!("目标 Σ|P|² = {target:.4e}，实测 {measured:.4e} ⇒ {db:+.2} dB");
        assert!(db.abs() < 2.0, "渲染电平偏离 {db:.2} dB");
    }
}

#[cfg(test)]
mod scatter_inject {
    use super::*;
    use crate::absorption::Absorber;
    use crate::geom::early::{first_order, plane_groups, EarlyOpts};
    use crate::geom::obj::MeshData;

    fn box_mesh() -> MeshData {
        let (lo, hi) = ([0.0f64, 0.0, 0.0], [4.0f64, 3.0, 2.4]);
        let v = [[lo[0],lo[1],lo[2]],[hi[0],lo[1],lo[2]],[hi[0],hi[1],lo[2]],[lo[0],hi[1],lo[2]],
                 [lo[0],lo[1],hi[2]],[hi[0],lo[1],hi[2]],[hi[0],hi[1],hi[2]],[lo[0],hi[1],hi[2]]];
        let f = [[0,1,2],[0,2,3],[4,6,5],[4,7,6],[0,5,1],[0,4,5],[1,6,2],[1,5,6],[2,7,3],[2,6,7],[3,4,0],[3,7,4]];
        let mut m = MeshData::default();
        for q in v { m.verts.push(q) }
        for (i, t) in f.iter().enumerate() {
            m.faces.push(*t); m.mats.push(format!("Patch_{}_Mat_wall", i + 1)); m.patches.push(i as u32);
        }
        m
    }

    /// **判据 2**：`s` 扫描时 ① 镜面单调降、② 镜面+散射**总量不变**（⇒ T60 不变，<2%）。
    #[test]
    fn scattering_sweep_moves_energy_but_keeps_total() {
        let c = 343.0;
        let m = box_mesh();
        let groups = plane_groups(&m, 0.5, 1e-3);
        let src = [1.0, 0.8, 0.9];
        let dst = [2.9, 2.2, 1.6];
        let taps = first_order(&m, &groups, src, dst, &EarlyOpts { c, tau_max: 0.08, tol: 1e-3 });
        let f = 500.0;
        println!("{:>6}{:>14}{:>14}{:>14}", "s", "镜面|P|²", "散射|P|²", "合计");
        let mut totals = Vec::new();
        let mut specs = Vec::new();
        for s in [0.0f64, 0.1, 0.25, 0.42] {
            let ab = Absorber::new(vec!["wall".into()], vec![[0.09f64; N_BANDS]])
                .with_scatter(vec![[s; N_BANDS]]);
            let (spec, scat) = early_split(&taps, &ab, 2, f);
            println!("{:>6.2}{:>14.4e}{:>14.4e}{:>14.4e}", s, spec, scat, spec + scat);
            specs.push(spec);
            totals.push(spec + scat);
        }
        // ① 镜面单调降
        for i in 1..specs.len() {
            assert!(specs[i] < specs[i - 1], "镜面没随 s 下降");
        }
        // ② 总量守恒（相对偏差 <1e-12）
        let t0 = totals[0];
        for &t in &totals { assert!((t / t0 - 1.0).abs() < 1e-12, "总量变了：{t:.4e} vs {t0:.4e}") }
        // ③ T60 不随 s 改变（我们模型里 T60 只由 α 与几何决定）
        let ab0 = Absorber::new(vec!["wall".into()], vec![[0.09f64; N_BANDS]]);
        let ab2 = Absorber::new(vec!["wall".into()], vec![[0.09f64; N_BANDS]])
            .with_scatter(vec![[0.42f64; N_BANDS]]);
        let late0 = LateField::new(115.2, 2.0 * (4.0 * 3.0 + 4.0 * 2.4 + 3.0 * 2.4), &[115.2], &ab0, c);
        let late2 = LateField::new(115.2, 2.0 * (4.0 * 3.0 + 4.0 * 2.4 + 3.0 * 2.4), &[115.2], &ab2, c);
        let d = (late2.t60[2] - late0.t60[2]).abs() / late0.t60[2];
        println!("s=0 → 0.42：T60 变化 {:.2e}（判据 <2%）", d);
        assert!(d < 0.02, "T60 随 s 变化了 {:.2}%", d * 100.0);
    }

    /// 散射注入：能量必须在**延迟之后**才出现，并且按该带 τ 衰减。
    #[test]
    fn scattered_energy_arrives_after_delay() {
        let fs = 48000.0;
        let (v, sa, c) = (100.0, 150.0, 343.0);
        let ab = Absorber::new(vec!["w".into()], vec![[0.15f64; N_BANDS]]);
        let late = LateField::new(v, sa, &[sa], &ab, c);
        // T60 长一点，让包络在观察窗内可视为常数；电平 1.0 ⇒ 渲染器增益 1，便于判读
        let mut tail = LateTail::build(&late, [1000.0f64; N_BANDS],
                                       &[125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0]);
        for b in 0..N_BANDS { tail.level_sq[b] = 1.0 }
        let mut r = LateRenderer::new(&tail, fs, 1, 3, 1.0);
        r.set_level(&tail);
        // 在 50 ms 处给 500 Hz 带注入能量 100（远大于底噪 env≈1 ⇒ 可判读）
        r.schedule_scattered(0.05, 2, 100.0);
        let n = (fs * 0.06) as usize; // 60 ms
        let mut out = vec![vec![0.0; n]; 1];
        r.render_into(n, &mut out);
        let split = (fs * 0.05) as usize;
        let mean_sq = |a: &[f64]| a.iter().map(|x| x * x).sum::<f64>() / a.len() as f64;
        let before = mean_sq(&out[0][..split - 100]);
        let after = mean_sq(&out[0][split + 100..]);
        println!("inject: before {:.2} after {:.1}", before, after);
        assert!(before > 5.0 && before < 40.0, "noise level wrong: {:.2}", before);
        assert!(after > 3.0 * before, "injection missing: {:.2e}", after);
    }
}

#[cfg(test)]
mod fx_cross {
    use super::*;
    use crate::absorption::Absorber;
    use crate::geom::early::{first_order, plane_groups, EarlyOpts};
    use crate::geom::obj::MeshData;

    fn box_mesh() -> MeshData {
        let (lo, hi) = ([0.0f64, 0.0, 0.0], [4.0f64, 3.0, 2.4]);
        let v = [[lo[0],lo[1],lo[2]],[hi[0],lo[1],lo[2]],[hi[0],hi[1],lo[2]],[lo[0],hi[1],lo[2]],
                 [lo[0],lo[1],hi[2]],[hi[0],lo[1],hi[2]],[hi[0],hi[1],hi[2]],[lo[0],hi[1],hi[2]]];
        let f = [[0,1,2],[0,2,3],[4,6,5],[4,7,6],[0,5,1],[0,4,5],[1,6,2],[1,5,6],[2,7,3],[2,6,7],[3,4,0],[3,7,4]];
        let mut m = MeshData::default();
        for q in v { m.verts.push(q) }
        for (i, t) in f.iter().enumerate() {
            m.faces.push(*t); m.mats.push(format!("Patch_{}_Mat_wall", i + 1)); m.patches.push(i as u32);
        }
        m
    }

    /// **判据 3 的数值对拍**：同一套 `s`，早期路（含角度修正）与 ART 核（用 α_rand）
    /// 的镜面/散射能量必须一致到角度修正的量级。
    ///
    /// 两者的差别**应当只有一处**：ART 用 `α_rand`，早期用 `α(θ)`（`§14`）。对低吸声材料
    /// 这一项 ≤0.5 dB；若差得更多，说明两条路读的不是同一套 `(α, s)`。
    #[test]
    fn early_taps_and_art_kernel_agree_on_specular_and_diffuse() {
        let c = 343.0;
        let (a_rand, s) = (0.09f64, 0.35f64);
        let m = box_mesh();
        let groups = plane_groups(&m, 0.5, 1e-3);
        let taps = first_order(&m, &groups, [1.0, 0.8, 0.9], [2.9, 2.2, 1.6],
                               &EarlyOpts { c, tau_max: 0.08, tol: 1e-3 });
        let ab = Absorber::new(vec!["wall".into()], vec![[a_rand; N_BANDS]])
            .with_scatter(vec![[s; N_BANDS]]);
        let n = taps.len() as f64;
        println!("{:>7}{:>13}{:>13}{:>9}{:>13}{:>13}{:>9}", "带", "早期镜面", "ART镜面", "差dB", "早期散射", "ART散射", "差dB");
        let mut worst = 0.0f64;
        for b in 0..N_BANDS {
            let (spec, scat) = early_split(&taps, &ab, b, 500.0);
            // ART 侧：`art/integrate.rs` 的核值本身就是**能量**比（能量域 radiance transfer）
            // ⚠️ 不能再平方——早期侧 `early_split` 已经返回 `|R|²`（能量）。
            let art_spec = n * (1.0 - a_rand) * (1.0 - s);
            let art_scat = n * (1.0 - a_rand) * s;
            let d1 = 10.0 * (spec / art_spec).log10();
            let d2 = 10.0 * (scat / art_scat).log10();
            worst = worst.max(d1.abs()).max(d2.abs());
            println!("{:>7}{:>13.4}{:>13.4}{:>9.2}{:>13.4}{:>13.4}{:>9.2}",
                     125 * (1 << b.min(5)) as i32 / 125 * 125, spec, art_spec, d1, scat, art_scat, d2);
        }
        println!("最大差 {worst:.2} dB（判据：只应剩角度修正的差异，<1.5 dB）");
        assert!(worst < 1.5, "两条路差的 {worst:.2} dB 超出角度修正的量级");
    }

    /// 审查修复 #10：48 kHz 下 6 带 × 16 路共 96 条 FDN 延迟线必须严格两两互异且均为素数。
    #[test]
    fn fdn_48k_has_96_strictly_distinct_primes() {
        let tail = LateTail {
            level_sq: [1.0; N_BANDS],
            t60: [1.5; N_BANDS],
            tau: [1.5 / 1e6f64.ln(); N_BANDS],
            from_poles: [false; N_BANDS],
        };
        let fdn = FdnLate::new(&tail, 48000.0, 2, 20.0, None);
        let lens = fdn.delay_lengths();
        let mut set = std::collections::HashSet::new();
        for b in 0..N_BANDS {
            for i in 0..FDN_LINES {
                let p = lens[b][i];
                assert!(is_prime(p), "延迟线非素数: band={b} line={i} len={p}");
                assert!(set.insert(p), "发现重复素数延迟线: {p}");
            }
        }
        assert_eq!(set.len(), N_BANDS * FDN_LINES);
    }

    /// 审查修复 #7：Sabine 房间常数 R = A / (1 − ᾱ) 在消声室 ᾱ = 1 时晚期混响能量必须严格归零。
    #[test]
    fn sabine_room_constant_vanishes_in_anechoic_room() {
        let ab = Absorber::new(vec!["anechoic".into()], vec![[1.0; N_BANDS]]);
        let lf = LateField::new(1000.0, 600.0, &[600.0], &ab, 343.0);
        let tail = LateTail::build_pressure(&lf, [f64::NAN; N_BANDS]);
        for b in 0..N_BANDS {
            assert_eq!(tail.level_sq[b], 0.0, "消声室 ᾱ=1 时晚期能量应严格为 0");
        }
        // 中等吸声 ᾱ = 0.5 时应为 16π(1-0.5)/A = 8π/A（比旧 16π/A 低 3.01 dB）
        let ab50 = Absorber::new(vec!["mid".into()], vec![[0.5; N_BANDS]]);
        let lf50 = LateField::new(1000.0, 600.0, &[600.0], &ab50, 343.0);
        let tail50 = LateTail::build_pressure(&lf50, [f64::NAN; N_BANDS]);
        let expected = 16.0 * std::f64::consts::PI * 0.5 / 300.0;
        assert!((tail50.level_sq[2] - expected).abs() < 1e-12);
    }

    /// 审查修复 #3：共享 FDN 多声源正交注入必须按功率非相干叠加——
    /// 2 路同相声源较单源增 +3.0 dB（而非 +6 dB），2 路反相（L = −R）声源同样为 +3.0 dB（而非 −∞ dB）。
    #[test]
    fn multisource_fdn_is_power_incoherent_for_inphase_and_antiphase() {
        let fs = 48000.0;
        let tail = LateTail {
            level_sq: [0.05; N_BANDS],
            t60: [0.8; N_BANDS],
            tau: [0.8 / 1e6f64.ln(); N_BANDS],
            from_poles: [false; N_BANDS],
        };
        let n = 24000;
        let mut st = 0x9E37_79B9_7F4A_7C15u64;
        let x: Vec<f64> = (0..n).map(|k| {
            if k < 4800 {
                st ^= st >> 12; st ^= st << 25; st ^= st >> 27;
                (st.wrapping_mul(0x2545F4914F6CDD1D) >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
            } else {
                0.0
            }
        }).collect();
        let neg_x: Vec<f64> = x.iter().map(|&v| -v).collect();

        let run = |srcs: &[&[f64]]| -> f64 {
            let mut fdn = FdnLate::new(&tail, fs, 2, 20.0, None);
            let mut out = vec![vec![0.0; n]; 2];
            fdn.process_multisource_into(srcs, n, &mut out);
            out[0].iter().map(|v| v * v).sum::<f64>() + out[1].iter().map(|v| v * v).sum::<f64>()
        };
        let e1 = run(&[&x]);
        let e_inphase = run(&[&x, &x]);
        let e_antiphase = run(&[&x, &neg_x]);
        let db_in = 10.0 * (e_inphase / e1).log10();
        let db_anti = 10.0 * (e_antiphase / e1).log10();
        println!("FDN multi-source: inphase={db_in:+.2} dB, antiphase={db_anti:+.2} dB (expect ~+3.01 dB)");
        assert!((db_in - 3.01).abs() < 0.6, "同相 2 源应为功率叠加 +3.0 dB，实测 {db_in:+.2} dB");
        assert!((db_anti - 3.01).abs() < 0.6, "反相 2 源不应抵消，应为 +3.0 dB，实测 {db_anti:+.2} dB");
    }
}
