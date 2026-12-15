//! 角度相关的吸声：把「随机入射 α」反解成实阻抗比 `ζ`，再按入射角取反射系数。
//!
//! # 为什么必须做这一步
//!
//! 我们手里只有 **扩散场（随机入射）** 的 α 表（BRAS 口径）。一阶反射是**镜面**路径，
//! 入射角是已知的、且通常是**掠入射**（听者在房间中间，侧墙的早期反射都很浅）。
//!
//! `[实测]` 用实阻抗比反解后（局部反应表面，`R(θ) = (ζcosθ−1)/(ζcosθ+1)`）：
//!
//! | α_rand | 拟合 ζ | α(0°) | α(60°) | α(75°) | 直接用 α_rand 的误差 @0° / @60° / @75° |
//! |---|---|---|---|---|---|
//! | 0.05 | 150 | 0.026 | 0.052 | 0.098 | +0.21 / −0.02 / −0.45 dB |
//! | 0.20 | 33 | 0.116 | 0.218 | 0.379 | +0.87 / −0.20 / −2.2 dB |
//! | 0.33 | 18 | 0.205 | 0.369 | 0.593 | +1.49 / −0.52 / −4.3 dB |
//! | 0.52 | 8.8 | 0.36 | 0.60 | 0.84 | +2.6 / −1.5 / **−10 dB** |
//!
//! 即：正入射偏过度吸声、掠入射偏欠吸声（反射太强），而早期反射正撞在掠入射那一格。
//!
//! # 三条硬规则
//!
//! 1. **不要用 `α(θ) = α_rand·cosθ` 这种捷径**：60° 处真值 0.369 而 cosθ 只给 0.165。
//! 2. **α_rand > 0.78 时不做角度修正**（实阻抗模型在硬支上最多到 0.939，且两解歧义）
//!    ⇒ 退回 α_rand 并标记；将来有复阻抗/流阻率数据再换。
//! 3. **θ 夹到 80°**：局部反应模型在严格掠射给出 `α→0`，多孔材料实际不会（那是模型假象）。
//!
//! # 与晚期场的一致性
//!
//! 晚期/扩散场**继续用 α_rand**（那是它自己的定义）。所以早期 tap 在掠射处的能量会
//! **系统性高于**扩散近似——这是有意的物理差异，写判据时要知道。
//!
//! # 已知局限
//!
//! 实 `ζ` 只给**幅值**，不给反射相移。要相位就得复阻抗（需要流阻率），本仓库暂无数据。

use crate::geom::early::EarlyTap;

/// 倍频程带数（与 `PLAN17` 的 6 带口径一致：125 … 4000 Hz）
pub const N_BANDS: usize = 6;

/// **标准 6 带的中心频率**（125 … 4000 Hz）。
///
/// # 为什么必须是常量，而不是"从产物里读"
///
/// 下游（`StreamSplit` / `LateNoise` / `LateField` / `LateTail`）**全部硬编码 6 带**，
/// 所以"第 b 个槽位 = 第 b 个倍频程"是它们的隐含契约。
/// 若把产物的 `band_centers_hz` 直接当槽位中心，一份 **5 带产物**
/// （`[250,500,1000,2000,4000]`）会变成 `[250,500,1000,2000,4000,4000]`：
///
/// * 槽位 0（下游当 **125 Hz**）拿到 **250 Hz** 的 α；
/// * 槽位 4/5 都是 4000 Hz ⇒ 2 kHz 消失、4 kHz 重复；
/// * 而 `align_to_octave_slots` 会认为"每个槽位都有源数据"⇒ **`missing` 为空、零告警**。
///
/// `[实测，PLAN22_4 的 I1]` 这个 bug 曾让 `S0-D` 的频带对齐在**生产路径上被完全架空**。
/// ⇒ 一切"槽位语义"都用本常量；产物里�� `band_centers_hz` **只用于报告/校验**。
pub const OCTAVE_CENTERS_HZ: [f64; N_BANDS] = [125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0];

/// 实阻抗模型能拟合的上界（硬支单调区间内留余量；超过就退回 α_rand）。
pub const MAX_FITTABLE_ALPHA: f64 = 0.78;

/// 入射角上限（弧度）：避免局部反应模型在严格掠射处给出 `α→0` 的假象。
pub const MAX_INCIDENCE: f64 = 80.0 * std::f64::consts::PI / 180.0;

/// 一条对齐到倍频带的反射（几何量来自 `crate::geom::early::EarlyTap`）。
#[derive(Debug, Clone, Copy)]
pub struct BandReflection {
    /// 逐带**压力反射系数幅值** `|R_b| = √(1 − α_b(θ))`
    ///
    /// ⚠️ `α` 是**能量**系数 ⇒ `|R|² = 1−α`，振幅必须开方。
    /// `[踩过]` 写成 `1−α` 相当于把吸收算了两遍（`α=0.45` 时振幅差 −2.6 dB；
    /// 而 `late.rs` 里再平方一次就是 `(1−α)²`，整条早期路偏暗）。
    pub reflect: [f64; N_BANDS],
    /// **镜面**压力反射幅值 `|R_spec| = √((1−s)(1−α(θ)))`
    ///
    /// 早期 tap 用这个（`§20.4` 档 1）。`[为什么必须乘 √(1−s)]` 散射掉的那部分能量
    /// 不再沿镜面方向到达听点；不扣就会把早期反射留得太亮（`s` 最大 0.418 ⇒ 最多多算 4.7 dB）。
    pub specular: [f64; N_BANDS],
    /// **散射**能量占**入射**能量的比例 `= (1−α(θ))·s`（能量域，**不要再开方**）
    ///
    /// 这部分要注入晚期场（按 τ 延迟），否则能量凭空消失。
    pub scattered: [f64; N_BANDS],
    /// 会计入扩散扩散的标记：`true` = 该带用了 α_rand 兜底（没有做角度修正）
    pub fallback: [bool; N_BANDS],
}

/// 单个材质 × 频段的阻抗反解结果。
#[derive(Debug, Clone, Copy)]
pub struct BandImpedance {
    /// `Some(ζ)` ⇒ 可做角度修正；`None` ⇒ 退回 α_rand
    pub zeta: Option<f64>,
    pub alpha_rand: f64,
}

/// 材质吸声表 + 反解出的阻抗。
#[derive(Debug, Clone, Default)]
pub struct Absorber {
    /// 材质名（与 `EarlyTap::material` 对应）
    pub names: Vec<String>,
    /// `alpha[mat][band]`：随机入射 α
    pub alpha: Vec<[f64; N_BANDS]>,
    /// `zeta[mat][band]`
    pub zeta: Vec<[BandImpedance; N_BANDS]>,
    /// `scatter[mat][band]`：散射系数 `s`（ISO 17497，定义"被漫反射的**反射**能量比例"）。
    /// 缺省全 0（= 纯镜面，与档 1 之前行为一致）。
    pub scatter: Vec<[f64; N_BANDS]>,
    /// **逐角度实测 α 表**（可选）：`angle_alpha[mat] = Some(vec![(30°, [α;6]), (45°, …), (60°, …)])`，
    /// 角度按升序。有它就**直接插值**，不再走 `ζ` 反解那条路。
    ///
    /// `[为什么需要]` BRAS 对场景 1–7 的材料给了**按入射角分别测量**的 `α`
    /// （`mat_RockFonSonarG_{30,45,60}deg.csv`、`mat_MDF12mm_structured_{30,45,60}deg.csv`）。
    /// 实测：多孔吸声体加硬背衬的 `α` **随入射角升高**（30°→60°：4 kHz 0.855→0.976），
    /// 而点反应阻抗模型 `α(θ)=1−|(ζcosθ−1)/(ζcosθ+1)|²` 在掠射时把 `α` 往 0 拉（方向相反）。
    /// 后果（`EVAL05 §2.3`）：RS1 absorbing 的 `|R|` 比实测高 3.3–5.7 dB，而**官方逐角度表**能解释实测。
    pub angle_alpha: Vec<Option<Vec<(f64, [f64; N_BANDS])>>>,
}

/// 在**逐角度实测表**里插值（角度线性，两端 clamp）。
///
/// `table` 必须按角度升序；空表返回 `None`。
pub fn interp_angle_alpha(table: &[(f64, [f64; N_BANDS])], theta_deg: f64, band: usize) -> Option<f64> {
    let n = table.len();
    if n == 0 { return None }
    if theta_deg <= table[0].0 { return Some(table[0].1[band]) }
    if theta_deg >= table[n - 1].0 { return Some(table[n - 1].1[band]) }
    for i in 0..n - 1 {
        let (t0, a0) = table[i];
        let (t1, a1) = table[i + 1];
        if theta_deg >= t0 && theta_deg <= t1 {
            let w = if (t1 - t0).abs() < 1e-12 { 0.0 } else { (theta_deg - t0) / (t1 - t0) };
            return Some(a0[band] * (1.0 - w) + a1[band] * w);
        }
    }
    Some(table[n - 1].1[band])
}

/// 局部反应表面的单角度吸收：`R(θ) = (ζcosθ − 1)/(ζcosθ + 1)`。
pub fn alpha_at_angle(zeta: f64, theta: f64) -> f64 {
    let c = theta.cos();
    if c <= 1e-12 { return 0.0 }
    let r = (zeta * c - 1.0) / (zeta * c + 1.0);
    (1.0 - r * r).clamp(0.0, 1.0)
}

/// 同上的反射系数幅值。
pub fn reflect_at_angle(zeta: f64, theta: f64) -> f64 {
    let c = theta.cos();
    if c <= 1e-12 { return 1.0 }
    ((zeta * c - 1.0) / (zeta * c + 1.0)).abs()
}

/// 扩散场（随机入射）吸收：`α_rand = 2∫₀^{π/2} α(θ) cosθ sinθ dθ`。
///
/// `n` 是求积点数；反解与校验用**不同的 n** 可以验证求积是否收敛。
pub fn alpha_random(zeta: f64, n: usize) -> f64 {
    let h = std::f64::consts::FRAC_PI_2 / n as f64;
    let mut s = 0.0;
    for i in 0..n {
        let th = (i as f64 + 0.5) * h;
        s += alpha_at_angle(zeta, th) * th.cos() * th.sin() * h;
    }
    s / 0.5
}

/// 由 `α_rand` 反解实阻抗比 `ζ`（**硬支** `ζ ≥ 2` 上二分；该支上 `α_rand(ζ)` 单调递减）。
///
/// 返回 `None`：目标 α 超过硬支可表达范围（≈0.939）或超过 `MAX_FITTABLE_ALPHA`。
pub fn fit_zeta(alpha_rand: f64) -> Option<f64> {
    if !(alpha_rand > 0.0) || alpha_rand > MAX_FITTABLE_ALPHA { return None }
    let (mut lo, mut hi) = (2.0f64, 1.0e6f64);
    if alpha_random(lo, 2000) < alpha_rand { return None } // 目标比硬支上界还大
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if alpha_random(mid, 2000) > alpha_rand { lo = mid } else { hi = mid }
    }
    Some(0.5 * (lo + hi))
}

impl Absorber {
    /// 从「材质名 + 6 个倍频程 α_rand」建表，并逐格反解 ζ。
    pub fn new(names: Vec<String>, alpha: Vec<[f64; N_BANDS]>) -> Self {
        let zeta = alpha.iter().map(|row| {
            row.map(|a| BandImpedance { zeta: fit_zeta(a), alpha_rand: a })
        }).collect();
        let scatter = vec![[0.0f64; N_BANDS]; names.len()];
        let angle_alpha = vec![None; names.len()];
        Self { names, alpha, zeta, scatter, angle_alpha }
    }

    /// 设置某个材质的**逐角度实测 α 表**（按角度升序）。名字不存在时返回 `false`。
    pub fn set_angle_table(&mut self, name: &str, table: Vec<(f64, [f64; N_BANDS])>) -> bool {
        let Some(i) = self.names.iter().position(|n| n == name) else { return false };
        let mut t = table;
        t.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        self.angle_alpha[i] = if t.is_empty() { None } else { Some(t) };
        true
    }

    /// 该材质是否用上了逐角度表（进报告，防“以为什么都没改”）。
    pub fn has_angle_table(&self, mat: Option<usize>) -> bool {
        mat.map(|m| self.angle_alpha.get(m).map(|t| t.is_some()).unwrap_or(false)).unwrap_or(false)
    }

    /// 带散射系数（与 `names` 等长；缺的按 0 处理）。
    pub fn with_scatter(mut self, scatter: Vec<[f64; N_BANDS]>) -> Self {
        for (i, row) in scatter.into_iter().enumerate() {
            if i < self.scatter.len() {
                self.scatter[i] = row.map(|v| v.clamp(0.0, 1.0));
            }
        }
        self
    }

    /// 某材质某带的散射系数（未匹配材质 ⇒ 0）。
    pub fn scatter_band(&self, mat: Option<usize>, band: usize) -> f64 {
        mat.and_then(|m| self.scatter.get(m)).map(|r| r[band]).unwrap_or(0.0)
    }

    pub fn index_of(&self, material: &str) -> Option<usize> {
        let m = material.rsplit("_Mat_").next().unwrap_or(material).trim();
        self.names.iter().position(|n| n == m)
    }

    /// 某材质在某频段、某入射角下的吸收系数。
    ///
    /// 未匹配材质 ⇒ 返回 `α_rand = 0`（全反射）；超上界 ⇒ 退回 `α_rand`。
    pub fn alpha_banded(&self, mat: Option<usize>, band: usize, incidence: f64) -> f64 {
        let Some(mi) = mat else { return 0.0 };
        // `[口径]` **逐角度实测表优先**：有实测就不要再让物理模型去“修正”它。
        if let Some(Some(table)) = self.angle_alpha.get(mi) {
            if let Some(a) = interp_angle_alpha(table, incidence.to_degrees(), band) {
                return a.clamp(0.0, 1.0);
            }
        }
        let bi = &self.zeta[mi][band];
        let th = incidence.clamp(0.0, MAX_INCIDENCE);
        match bi.zeta {
            Some(z) => alpha_at_angle(z, th),
            None => bi.alpha_rand,
        }
    }

    /// 把一条几何 tap 变成逐带反射幅值（`1 − α_b(θ)`）。
    pub fn reflect(&self, tap: &EarlyTap) -> BandReflection {
        let mi = self.index_of(&tap.material);
        let mut reflect = [1.0f64; N_BANDS];
        let mut fallback = [false; N_BANDS];
        let mut specular = [0.0f64; N_BANDS];
        let mut scattered = [0.0f64; N_BANDS];
        for b in 0..N_BANDS {
            let a = self.alpha_banded(mi, b, tap.incidence);
            let sv = self.scatter_band(mi, b);
            // 能量口径：吸收 α；反射 (1−α) 里 s 份散射、(1−s) 份镜面
            let reflected = (1.0 - a).clamp(0.0, 1.0);
            reflect[b] = reflected.sqrt();                       // √(1−α)  ← 只含吸收
            specular[b] = (reflected * (1.0 - sv)).max(0.0).sqrt(); // √((1−s)(1−α))
            scattered[b] = reflected * sv;                        // (1−α)·s（能量）
            fallback[b] = match mi { Some(m) => self.zeta[m][b].zeta.is_none(), None => true };
        }
        BandReflection { reflect, specular, scattered, fallback }
    }

    /// **多阶反射的逐带振幅**：把 `path` 里每一跳的 `|R_spec|` 连乘。
    ///
    /// 每跳用自己的（材质，入射角）：材质取自该跳的**平面组**，入射角由
    /// [`crate::geom::early::image_sources`] 逐跳算好放在 `path` 里。
    pub fn specular_path(
        &self, path: &[(u32, f64)], groups: &[crate::geom::early::PlaneGroup],
    ) -> [f64; N_BANDS] {
        let mut out = [1.0f64; N_BANDS];
        for &(gi, incidence) in path {
            let mat = groups.get(gi as usize).map(|g| g.material.as_str()).unwrap_or("");
            let mi = self.index_of(mat);
            for b in 0..N_BANDS {
                let a = self.alpha_banded(mi, b, incidence);
                let sv = self.scatter_band(mi, b);
                out[b] *= ((1.0 - a).clamp(0.0, 1.0) * (1.0 - sv)).max(0.0).sqrt();
            }
        }
        out
    }

    /// 该材质表里有没有"做不了角度修正"的格子（烘焙时该报警）。
    pub fn unfittable(&self) -> Vec<(String, usize, f64)> {
        let mut out = Vec::new();
        for (m, row) in self.zeta.iter().enumerate() {
            for (b, bi) in row.iter().enumerate() {
                if bi.zeta.is_none() {
                    out.push((self.names[m].clone(), b, bi.alpha_rand));
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **自洽性判据**：反解出的 ζ 必须能复现输入的 α_rand（用不同的求积点数校验）。
    #[test]
    fn zeta_reproduces_random_incidence_alpha() {
        let mut worst = 0.0f64;
        for a in [0.02f64, 0.05, 0.10, 0.20, 0.33, 0.45, 0.52, 0.65, 0.75] {
            let z = fit_zeta(a).unwrap_or_else(|| panic!("α_rand={a} 反解失败"));
            let back = alpha_random(z, 20_000); // 与反解用的 2000 点不同
            let e = (back - a).abs();
            worst = worst.max(e);
            println!("α_rand {a:.2} → ζ {z:8.2} → 回代 {back:.5}（差 {:.1e}）", e);
            assert!(e < 2e-3, "α_rand={a} 回代 {back} 差 {e:.2e}");
        }
    }

    /// **逐角度实测表优先**：插值/端点 clamp，且**不再**被 `ζ` 模型“修正”。
    ///
    /// `[为什么钉死]` BRAS 的 `mat_*_{30,45,60}deg.csv` 是**按入射角实测**的 α；
    /// 多孔吸声体加硬背衬的 α 随角度**升高**（30°→60°：4 kHz 0.855→0.976），
    /// 而点反应阻抗模型的 α 随角度**下降**（掠射→0）。方向相反 ⇒ 不能拿模型去“修”实测表。
    /// 实测症状（`EVAL05 §2.3`）：RS1 absorbing 的 |R| 比实测高 3.3–5.7 dB。
    #[test]
    fn measured_angle_table_overrides_zeta_model() {
        // 一个“随角度升高”的假材料：30°/45°/60° = 0.2/0.5/0.9
        let mk = |a: f64| [a; N_BANDS];
        let mut ab = Absorber::new(vec!["pad".into()], vec![[0.30; N_BANDS]]);
        assert!(ab.set_angle_table("pad", vec![(60.0, mk(0.9)), (30.0, mk(0.2)), (45.0, mk(0.5))]),
                "set_angle_table 应认名字（且自己排序）");
        let d = |deg: f64| ab.alpha_banded(Some(0), 0, deg.to_radians());
        assert!((d(30.0) - 0.2).abs() < 1e-12, "30° = {}", d(30.0));
        assert!((d(37.5) - 0.35).abs() < 1e-12, "37.5° 应线性插值 = {}", d(37.5));
        assert!((d(45.0) - 0.5).abs() < 1e-12);
        assert!((d(52.5) - 0.7).abs() < 1e-12);
        assert!((d(60.0) - 0.9).abs() < 1e-12);
        // 两端 clamp（不外推）
        assert!((d(0.0) - 0.2).abs() < 1e-12, "0° 应 clamp 到 30° = {}", d(0.0));
        assert!((d(89.0) - 0.9).abs() < 1e-12, "89° 应 clamp 到 60° = {}", d(89.0));
        // 关键：“随角度升高”这条实测关系必须被保留（ζ 模型会给相反的）
        assert!(d(60.0) > d(30.0));
        let zeta_only = alpha_at_angle(fit_zeta(0.30).unwrap(), 60f64.to_radians());
        assert!(d(60.0) - zeta_only > 0.05, "实测表 {:.2} 与 ζ 模型 {:.2} 应明显不同", d(60.0), zeta_only);
        assert!(ab.has_angle_table(Some(0)) && !ab.has_angle_table(Some(9)));
        // 名字不存在时不得静默成功
        assert!(!ab.set_angle_table("不存在的材质", vec![(30.0, mk(0.1))]));
    }

    /// 没有角度表的材质，行为**逐位不变**（房间路径 CR2/CR3/CR4 不被牵连）。
    #[test]
    fn materials_without_angle_table_are_unchanged() {
        let a = Absorber::new(vec!["m".into()], vec![[0.25, 0.35, 0.45, 0.55, 0.65, 0.75]]);
        for deg in [0f64, 15.0, 30.0, 45.0, 60.0, 75.0, 85.0] {
            for b in 0..N_BANDS {
                let x = a.alpha_banded(Some(0), b, deg.to_radians());
                let want = {
                    let bi = &a.zeta[0][b];
                    let th = deg.to_radians().clamp(0.0, MAX_INCIDENCE);
                    match bi.zeta { Some(z) => alpha_at_angle(z, th), None => bi.alpha_rand }
                };
                assert_eq!(x, want, "deg={deg} band={b}");
            }
        }
    }

    /// 超过上界必须**明确失效**，不能静默给个错数。
    #[test]
    fn unfittable_alpha_is_reported_not_silently_wrong() {
        assert!(fit_zeta(0.85).is_none(), "0.85 应判为不可拟合");
        let ab = Absorber::new(vec!["pad".into()], vec![[0.85; N_BANDS]]);
        let bad = ab.unfittable();
        assert_eq!(bad.len(), N_BANDS, "应报 6 个不可拟合格子");
        // 此时退回 α_rand（不做角度修正）
        assert!((ab.alpha_banded(Some(0), 0, 1.2) - 0.85).abs() < 1e-12);
    }

    /// 角度趋势：α 随入射角增大而增大（到 ~80° 之后模型才开始回落）。
    #[test]
    fn absorption_grows_with_incidence() {
        for a in [0.05f64, 0.2, 0.33, 0.52] {
            let z = fit_zeta(a).unwrap();
            let (a0, a60, a75) = (
                alpha_at_angle(z, 0.0),
                alpha_at_angle(z, 60f64.to_radians()),
                alpha_at_angle(z, 75f64.to_radians()),
            );
            println!("α_rand {a:.2}：α(0)={a0:.3} α(60)={a60:.3} α(75)={a75:.3}");
            assert!(a0 < a, "正入射应比随机入射小（{a0} vs {a}）");
            assert!(a60 > a, "60° 应比随机入射大");
            assert!(a75 > a60, "75° 应比 60° 更大");
        }
    }

    /// `reflect()` 把 tap 的入射角与材质接上去：掠入射的反射必须比正入射弱。
    #[test]
    fn banded_reflection_uses_incidence_and_material() {
        let ab = Absorber::new(
            vec!["concrete".into(), "absorber".into()],
            vec![[0.06; N_BANDS], [0.45; N_BANDS]],
        );
        let mk = |material: &str, incidence: f64| EarlyTap {
            delay: 0.005, direction: [1.0, 0.0, 0.0], spread_gain: 0.5, image_gain: 0.5,
            d1: 1.0, d2: 1.0, point: [0.0; 3], group: 0,
            incidence, material: material.to_string(),
            ..Default::default()
        };
        let normal = ab.reflect(&mk("Patch_3_Mat_absorber", 0.0));
        let grazing = ab.reflect(&mk("absorber", 75f64.to_radians()));
        println!("absorber：正入射 R {:.3}，掠射 R {:.3}", normal.reflect[0], grazing.reflect[0]);
        assert!(grazing.reflect[0] < normal.reflect[0], "掠入射应吸得更多（R 更小）");
        // 材质名带 `Patch_x_Mat_` 前缀也要能认出来
        assert!(!normal.fallback[0]);
        // 未匹配材质 ⇒ 全反射，并标 fallback
        let unknown = ab.reflect(&mk("marble", 0.0));
        assert!((unknown.reflect[0] - 1.0).abs() < 1e-12 && unknown.fallback[0]);
    }
}

#[cfg(test)]
mod energy_split {
    use super::*;

    /// **判据 1（能量守恒）**：每带每角度 `α + specular² + scattered = 1`。
    ///
    /// 这是档 1 的全部意义：拆分不能凭空吃掉或造出能量。
    #[test]
    fn first_order_energy_is_conserved() {
        let names = vec!["a".into(), "b".into(), "c".into()];
        let alphas = vec![[0.06f64; N_BANDS], [0.45; N_BANDS], [0.85; N_BANDS]];
        let scatters = vec![[0.0f64; N_BANDS], [0.25; N_BANDS], [0.42; N_BANDS]];
        let ab = Absorber::new(names, alphas).with_scatter(scatters);
        let mut worst = 0.0f64;
        for m in 0..3 {
            for b in 0..N_BANDS {
                for deg in [0.0f64, 30.0, 60.0, 80.0] {
                    let tap = EarlyTap {
                        delay: 0.01, direction: [1.0, 0.0, 0.0], spread_gain: 1.0, image_gain: 1.0,
                        d1: 1.0, d2: 1.0, point: [0.0; 3], group: 0,
                        incidence: deg.to_radians(),
                        material: ab.names[m].clone(),
            ..Default::default()
                    };
                    let r = ab.reflect(&tap);
                    let a = ab.alpha_banded(Some(m), b, tap.incidence);
                    let total = a + r.specular[b] * r.specular[b] + r.scattered[b];
                    worst = worst.max((total - 1.0).abs());
                }
            }
        }
        println!("最大能量守恒误差 = {:.2e}（判据 <1%）", worst);
        assert!(worst < 0.01, "能量不守恒：{worst:.3e}");
    }

    /// 散射能量与镜面幅值的量纲关系：`specular² + scattered = (1−α)`
    #[test]
    fn specular_and_scattered_add_up_to_reflected() {
        let ab = Absorber::new(vec!["x".into()], vec![[0.30f64; N_BANDS]])
            .with_scatter(vec![[0.40f64; N_BANDS]]);
        let r = ab.reflect(&EarlyTap {
            delay: 0.0, direction: [1.0, 0.0, 0.0], spread_gain: 1.0, image_gain: 1.0,
            d1: 1.0, d2: 1.0, point: [0.0; 3], group: 0, incidence: 0.0,
            material: "x".into(),
            ..Default::default()
        });
        // ⚠️ 不能拿 α_rand=0.30 当入射 0° 的 α：角度修正后 α(0°) = 0.205（那才是代码用的值）。
        let a0 = ab.alpha_banded(Some(0), 0, 0.0);
        let reflected = 1.0 - a0;
        println!("α(0°)={a0:.4} ⇒ 反射 {reflected:.4}；镜面² = {:.4}，散射 = {:.4}，合计 {:.4}",
                 r.specular[0].powi(2), r.scattered[0], r.specular[0].powi(2) + r.scattered[0]);
        assert!((r.specular[0].powi(2) + r.scattered[0] - reflected).abs() < 1e-12);
        // 没乘 √(1−s) 的话镜面² 会是 0.70（多算 (1/(1-0.4)) = +2.2 dB）
        assert!((r.specular[0] - (reflected * 0.6).sqrt()).abs() < 1e-12);
    }
}

/// **按频率对齐**：把"任意频段中心"的系数表映射到 **6 个标准倍频程槽位**。
///
/// # 为什么必须按频率、不许按下标（`S0-D`，2026-12-14）
///
/// `[实测]` 现存产物里有 **5 带**的（`[250, 500, 1000, 2000, 4000]`，例如 `cr4v8_release`）。
/// 若按 `row[b] = coeffs[b]` 直接拷贝：
///
/// | 槽位 | 应为 | 5 带按下标塞进去的 | 后果 |
/// |---|---|---|---|
/// | 0 | 125 Hz | 250 Hz 的 α | 低频吸收用错 |
/// | 4 | 2000 Hz | 4000 Hz 的 α | 高频吸收用错 |
/// | 5 | 4000 Hz | **0.0（全反射！）** | 凭空多出刚性面 |
///
/// 而 `StreamSplit` / `LateNoise` / `LateField` **都硬编码 6 带** ⇒ 一旦按下标塞，
/// **整个分带器 / 晚期噪声带通 / 吸收面积都整体错位一个倍频程**。
///
/// # 判据
///
/// 按 `|log2(f_slot / f_src)| ≤ 半倍频程` 匹配；匹配不到的槽位填 `fallback`
/// （由调用方决定填 `alpha_rand` 外推还是 `NaN`），**绝不静默填 0**。
///
/// 返回 `(对齐后的 6 带, 实际命中的源频段数, 未命中的槽位)`。
pub fn align_to_octave_slots(
    src_centers_hz: &[f64],
    src_coeffs: &[f64],
    slot_centers_hz: &[f64; N_BANDS],
    fallback: f64,
) -> ([f64; N_BANDS], usize, Vec<usize>) {
    let mut out = [fallback; N_BANDS];
    let mut hit = 0usize;
    let mut missing = Vec::new();
    for (slot, &fs) in slot_centers_hz.iter().enumerate() {
        // 找最近的源频段（按 log2 距离）
        let mut best: Option<(usize, f64)> = None;
        for (i, &fc) in src_centers_hz.iter().enumerate() {
            let Some(&v) = src_coeffs.get(i) else { continue };
            if !v.is_finite() { continue }
            if fc <= 0.0 || fs <= 0.0 { continue }
            let d = (fs / fc).log2().abs();
            if best.map_or(true, |(_, bd)| d < bd) { best = Some((i, d)) }
        }
        // 半倍频程（0.5）以内才算命中；否则视为该槽位无数据
        match best {
            Some((i, d)) if d <= 0.5 => { out[slot] = src_coeffs[i]; hit += 1 }
            _ => missing.push(slot),
        }
    }
    (out, hit, missing)
}

#[cfg(test)]
mod align_tests {
    use super::*;

    const SLOTS: [f64; N_BANDS] = [125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0];

    /// **判据（`S0-D`）**：5 带输入必须落到**正确的频率槽位**，且 125 Hz 槽位**不许**被填 0。
    #[test]
    fn five_band_input_lands_on_matching_slots() {
        let src = [250.0, 500.0, 1000.0, 2000.0, 4000.0];
        let v = [0.25, 0.50, 0.10, 0.20, 0.40];
        let (out, hit, missing) = align_to_octave_slots(&src, &v, &SLOTS, -1.0);
        println!("out={out:?} hit={hit} missing={missing:?}");
        // 250→槽位1、500→2、1000→3、2000→4、4000→5
        assert_eq!(out[1], 0.25);
        assert_eq!(out[2], 0.50);
        assert_eq!(out[3], 0.10);
        assert_eq!(out[4], 0.20);
        assert_eq!(out[5], 0.40);
        // 125 Hz 无源 ⇒ fallback（**绝不能是 0.0**，那是全反射）
        assert_eq!(out[0], -1.0, "125 Hz 无数据时必须用 fallback，不许填 0");
        assert_eq!(hit, 5);
        assert_eq!(missing, vec![0]);
        // 逐槽位核对：**不许**出现"按下标塞"的情形（那会让槽位0 = 0.25）
        assert_ne!(out[0], 0.25, "125 Hz 槽位不许拿到 250 Hz 的 α");
    }

    /// **判据**：6 带输入必须原样落位（对齐不得改变正常产物）。
    #[test]
    fn six_band_input_is_identity() {
        let v = [0.11, 0.22, 0.33, 0.44, 0.55, 0.66];
        let (out, hit, missing) = align_to_octave_slots(&SLOTS, &v, &SLOTS, f64::NAN);
        assert_eq!(out, v, "6 带必须逐槽位不变");
        assert_eq!(hit, 6);
        assert!(missing.is_empty());
    }

    /// **判据**：相隔超过半倍频程的源频段**不许**被误匹配。
    #[test]
    fn distant_band_is_not_matched() {
        let src = [1000.0];
        let v = [0.9];
        let (out, hit, missing) = align_to_octave_slots(&src, &v, &SLOTS, f64::NAN);
        println!("out={out:?} hit={hit} missing={missing:?}");
        assert_eq!(hit, 1, "只有 1000 Hz 槽位该命中");
        assert_eq!(out[3], 0.9);
        assert_eq!(missing.len(), 5);
        for &s in &missing {
            assert!(!out[s].is_finite(), "未命中槽位应保持 fallback");
        }
    }
}
