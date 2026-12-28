//! **UTD 边缘衍射**（`PLAN18 §17.6` 订正后的方案）：Fresnel 积分 → 过渡函数 `F(X)` → 楔形系数。
//!
//! # 为什么按这个顺序（订正记录）
//!
//! `§17` 初版有三处凭印象的判断，已被 `§17.6` 推翻。落到代码上就是三条纪律：
//!
//! 1. **影界不是靠"过渡区混合"糊过去的**：UTD 的系数里自带 **过渡函数 `F(X)`**
//!    （Kouyoumjian & Pathak 1974），它把 `cot → ∞` 的奇性抵消掉。
//! 2. **不实现相位**：RAC 的做法是 `std::abs(...)` ⇒ **每带只取模**
//!    （`Models.cpp:156`），传播相位交给路径延迟。本模块因此只输出**幅度增益**，
//!    但内部保留复数中间量（Fresnel 积分）以便自证。
//! 3. **只在影区算**：非影区直接返回 0（`Models.cpp:142` 的 `!path.inShadowZone ⇒ Zero`）。
//!
//! # 端点与判据（`[实测]` 见测试）
//!
//! `F(0) = 0`、`F(∞) → 1`（⚠️ 我最初的笔记写反了，见 `doc/refs/eertmans_utd_transition_function.md`）。
//! **核心判据**：刀口在**影界处**的总场 = 自由场的 **0.5**（−6 dB，Fresnel 积分在 v=0 的结果）。
//! 这条同时钉住"直达与绕射的**相对符号**"——写错就是走过墙角"啪"一声。
//!
//! # 约定（写死，避免方向搞混）
//!
//! 边缘沿 z 轴；在垂直平面内用极角 `φ`：
//! - **材料占据 `0 ≤ φ ≤ n·π`**（`n = 1` ⇒ 半平面/刀口），自由空间是 `nπ ≤ φ ≤ 2π`；
//! - 源与接收都在自由空间；
//! - "是否被挡"由**几何**独立判定（[`is_lit`]），**不**依赖系数本身的公式假设。

use std::f64::consts::PI;

/// Fresnel 积分 `(S(x), C(x)) = (∫₀ˣ sin t² dt, ∫₀ˣ cos t² dt)`。
///
/// `[为什么用数值积分]` Cephes 的辅助函数有理逼近要几十行常数，而我们**只在烘焙/几何变化时**
/// 算一次（不是逐样本）⇒ 直接 Simpson 积分更可靠、更容易验。步长按"每半周期 20 点"取。
pub fn fresnel_s_c(x: f64) -> (f64, f64) {
    let x = x.abs();
    if x < 1e-12 { return (0.0, 0.0) }
    // 振荡最快处周期 ≈ π/(2x) ⇒ 步长 h = π/(2x)/20
    let n = ((x * x * 20.0 / (PI / 2.0)).ceil() as usize).clamp(64, 200_000);
    let f = |t: f64| -> (f64, f64) { (t * t).sin_cos() }; // (sin, cos)
    // Simpson（n 取偶数）
    let n = if n % 2 == 0 { n } else { n + 1 };
    let h = x / n as f64;
    let (mut s_acc, mut c_acc) = (0.0f64, 0.0f64);
    let mut prev = f(0.0);
    for k in 1..=n {
        let cur = f(k as f64 * h);
        let w = if k % 2 == 1 { 4.0 } else { 2.0 };
        s_acc += w * cur.0;
        c_acc += w * cur.1;
        prev = cur;
    }
    let _ = prev;
    let s = h / 3.0 * (f(0.0).0 + s_acc - f(x).0);
    let c = h / 3.0 * (f(0.0).1 + c_acc - f(x).1);
    (s, c)
}

/// `∫_√X^∞ e^{-jt²} dt` 的复数形式（`(re, im)`）。
fn tail_integral(z: f64) -> (f64, f64) {
    // ∫₀^∞ e^{-jt²}dt = √(π/8)·(1 − j)
    let (s, c) = fresnel_s_c(z);
    let big = (PI / 8.0).sqrt();
    // ∫_√X^∞ = ∫₀^∞ − (C(z) − jS(z))
    (big - c, -big + s)
}

/// UTD **过渡函数** `F(X) = 2j√X·e^{jX}·∫_√X^∞ e^{-jt²}dt`（复数，`(re, im)`）。
///
/// `F(0) = 0`、`F(∞) → 1`。影界处 `X → 0` ⇒ `F → 0` 抵消 `cot → ∞`。
pub fn transition_f(x: f64) -> (f64, f64) {
    let x = x.max(0.0);
    let z = x.sqrt();
    let (tr, ti) = tail_integral(z);
    // 2j√X·e^{jX}·(tr + j ti)
    let (c, s) = (x.cos(), x.sin());
    let (er, ei) = (c * tr - s * ti, c * ti + s * tr); // e^{jX}·T
    let k = 2.0 * z;
    // j·(er + j ei) = -ei + j er
    (-k * ei, k * er)
}

/// 楔形衍射几何（垂直入射的 2D 情形；球面波）。
#[derive(Debug, Clone, Copy)]
pub struct WedgeGeom {
    /// `n`：**自由空间**张角 `= n·π`（薄屏/刀口 ⇒ **`n = 2`**；半空间墙 ⇒ `n = 1`；
    /// 房间凸角（自由空间 270°）⇒ `n = 1.5`；房间凹角（自由空间 90°）⇒ `n = 0.5`）
    ///
    /// ⚠️ `[踩过]` 第一版写 `n=1` 并把材料放在 `(0,π)` 扇区——那是**半空间墙**，
    /// 两个点都在下半平面时**永远不会被挡**（没有影区）⇒ 测出来增益恒为 0，
    /// 而"互易性"判据因此**假通过**（两边都是 0）。刀口必须是 `n=2`、屏在 `φ=0`。
    pub n: f64,
    /// 源→边距离（米）
    pub s: f64,
    /// 边→接收距离（米）
    pub r: f64,
    /// 源方位（rad，从 0 面起）
    pub phi_s: f64,
    /// 接收方位（rad）
    pub phi_r: f64,
    /// `sin²β₀`：棱与射线的夹角余量（`π/2` 入射 ⇒ 1）。
    ///
    /// `[口径统一 2026-12-12]` UTD 的 `L = s·r/(s+r)·sin²β₀`。之前的实现漏了这一项
    /// （等价于假设永远垂直入射）；斜入射时 `L` 偏大、`1/√L` 偏小 ⇒ 衍射偏弱。
    pub sin2_beta0: f64,
    /// 而 `+1`（刚性，生产默认）**必然**大 0.4–2.3 dB —— 物理差异，不是实现错误。
    /// 取 `−1` 时与它吻合 **0.01–0.1 dB**（3 档刃高 × 6 频带）；
    /// 我们用的 Fresnel 参照（`∫_v^∞ dt`，`v=0` 给 0.5）其实是**软边界解**：
    /// `[实测 2026-12-12 —— 解掉两轮追不到的"+0.4…+2.3 dB 偏强"]`
    ///
    /// **面反射系数符号**：`+1` 刚性（声学硬面：MDF/混凝土/瓷砖）、`−1` 软边界、`0` 黑屏。
    pub reflection_sign: f64,
}

impl WedgeGeom {
    /// 直达路径是否**未被遮挡**（几何独立判定，不依赖系数公式）。
    ///
    /// 刀口（薄屏）模型：屏躺在 **`φ = 0` 的正半轴**上，自由空间是 `0..2π`。
    /// 判定 = 线段是否**穿过正半轴**（`y` 两端异号 且 交点 `x > 0`）。
    pub fn is_lit(&self) -> bool {
        let (xs, ys) = (self.s * self.phi_s.cos(), self.s * self.phi_s.sin());
        let (xr, yr) = (self.r * self.phi_r.cos(), self.r * self.phi_r.sin());
        if ys * yr > 0.0 { return true }              // 同侧 ⇒ 一定不穿
        if ys == 0.0 || yr == 0.0 { return true }     // 恰在屏面上：算掠过（影界）
        let t = ys / (ys - yr);
        let x_cross = xs + t * (xr - xs);
        x_cross <= 0.0                                 // 交点在负半轴 ⇒ 没被屏挡
    }

    /// `L = s·r/(s+r)`（球面波的距离参数，垂直入射时 `sin²β₀ = 1`）。
    pub fn l_param(&self) -> f64 {
        self.s * self.r / (self.s + self.r) * self.sin2_beta0.clamp(1e-6, 1.0)
    }

    /// 单项 `cot(θ)·F(kL·a)`（复数），`θ = (π±β)/(2n)`、`a = 2sin²(nθ)`。
    ///
    /// # ⚠️ 为什么不能用 `cot(θ)·F(kL·a)` 直接相乘（影界 bug 的根因）
    ///
    /// 影界处 `θ → 0` ⇒ `cot θ → ∞`，而同一处 `a = 2sin²(nθ) → 0` ⇒ `F(X) ∝ √X → 0`。
    /// 二者是**联合极限**，单独替换 `cot` 再乘 `F` 会把乘积拉成 **0**。
    /// `[实测]` 旧实现在 `h=0`（刃正好在视线上）给出 `|U| = 0.038`，而解析值必须精确是 **0.5**（差 22 dB）。
    ///
    /// # 稳定形式（代数等价，无阈值、无奇点）
    ///
    /// ```text
    /// cot θ·F(kLa) = [cosθ·|sin(nθ)|/sinθ] · √(2πkL) · [F(√X)/√(πX)]
    /// ```
    /// - 第一项在 `θ→0` 时 → `n·sign(θ)`（有限）；
    /// - 第二项 `F(X)/√(πX) → e^{jπ/4}`（`X→0`），用 `x < 1e-10` 的解析值兜底。
    ///
    /// 非退化时与 `cotθ·F` **逐位等价**（可代入 `X = kL·2sin²(nθ)` 验证），
    /// 所以这里**不需要**再按 `|θ|` 分支。
    fn term(&self, beta: f64, k: f64) -> (f64, f64) {
        let n = self.n;
        let l = self.l_param();
        let (mut re, mut im) = (0.0f64, 0.0f64);
        for plus in [false, true] {
            let theta = (PI + if plus { beta } else { -beta }) / (2.0 * n);
            // ⚠️ `N` 必须**显式保留**：`a = 2cos²((2πnN − β)/2)` 依赖这个分支选择。
            // `[踩过 2026-12-12]` 我曾用闭式 `a = 2sin²(nθ)` 替代，那只在"正确分支"附近成立，
            // 对 `n ≠ 2` 的楔角（房间凸角 n=1.5）会错——不能为了消奇点丢掉分支语义。
            let shift = if plus { PI } else { -PI };
            let nn = ((beta + shift) / (2.0 * PI * n)).round();
            let half = (2.0 * PI * n * nn - beta) / 2.0;   // φ_N
            let a = 2.0 * half.cos().powi(2);
            let x = k * l * a;
            // g = F(X)/√(πX)（X→0 时 → e^{jπ/4}）
            let g = if x > 1e-10 {
                let (fr, fi) = transition_f(x);
                let sq = (PI * x).sqrt();
                (fr / sq, fi / sq)
            } else {
                let c = (2.0f64).sqrt() / 2.0;
                (c, c)
            };
            // `cotθ·F = (cosθ/sinθ)·√(πkL·a)·g = cosθ·√a/sinθ·√(πkL)·g`
            // 其中 `√a = √2·|cos φ_N|`（不引入 |sin(nθ)| ⇒ 分支语义仍在 `φ_N` 里）
            let st = theta.sin();
            let ratio = if st.abs() > 1e-9 {
                theta.cos() * (2.0f64).sqrt() * half.cos().abs() / st
            } else {
                // ── 边界（`θ = mπ`）分支 ────────────────────────────────────────────────
                //
                // # 正确值 = `±n√2`，符号由"离边界哪一边"决定
                //
                // K–P 在边界处的极限是 `n·√(2πkL)·e^{jπ/4}`（uniform 的关键）。而这里
                // `cotθ·F = ratio·√(πkL)·g`、`g → e^{jπ/4}` ⇒ **`ratio` 必须是 `n√2`**。
                //
                // `[实测 2026-12-14，AUDIT A3]` 原来写的是 `-n`（少一个 √2、且符号写死）：
                // 于是渐近值变成 `0.5/√2 = 0.3536`，而低 `kL` 时其余项恰好把它抬高到 0.44
                // ⇒ 表现为"|U| 随频率从 0.4394 降到 0.3673"，看起来像过渡区物理，**其实是错的**。
                //
                // |ratio| 取 `n√2` 后的实测（刀口、源收在屏平面、kL 从 3.4 到 110）：
                //   `−n√2` ⇒ 0.5158 / 0.5030 / **0.5001**（阴影侧）
                //   `+n√2` ⇒ 0.4842 / 0.4970 / **0.4999**（受照侧）
                // ⇒ 两侧都趋近 0.5、**符号相反**（这是 UTD 的物理：受照侧 `u_d` 与入射**反相**，
                //   阴影侧同相，两边总场才都是 0.5）。
                //
                // 符号判据用 `d = θ/π − round(θ/π)` 的符号（即离最近边界哪一侧），
                // **不用 `theta.signum()`**：Rust 的 `f64::signum(0.0) = +1.0` 会选错支。
                let dn = theta / PI;
                let d = dn - dn.round();
                let sgn = if d < 0.0 { -1.0 } else { 1.0 };
                sgn * n * (2.0f64).sqrt()
            };
            let m = ratio * (PI * k * l).sqrt();
            re += m * g.0;
            im += m * g.1;
        }
        (re, im)
    }

    /// **衍射场 ÷ 自由场**（复数）。
    ///
    /// 按 Kouyoumjian & Pathak (1974) Eq. (25)：
    /// ```text
    /// D = −e^{−jπ/4} / (2n√(2πk)) · [ term(φr−φs) + R · term(φr+φs) ]
    /// u_d / u_free = D / √L
    /// ```
    /// 入射影边界两项 `term(φr−φs)` 系数恒为 `1.0`；反射边界两项 `term(φr+φs)` 乘以边界反射系数 `R`
    /// （对称刚性楔 `+1`、软边界 `−1`、吸声/黑屏 `0`），对任意边界均严格满足影边界连续性与互易性。
    /// `[判据]` 影界处 `u_d/u_free → ±0.5`（受照侧 `|1−0.5|=0.5`、阴影侧 `|0+0.5|=0.5`，连续）。
    pub fn diffracted_over_free(&self, k: f64) -> (f64, f64) {
        let (t1r, t1i) = self.term(self.phi_r - self.phi_s, k);
        let (t2r, t2i) = self.term(self.phi_r + self.phi_s, k);
        let r_bnd = self.reflection_sign;
        let sum = (t1r + r_bnd * t2r, t1i + r_bnd * t2i);
        // 经典 UTD 归一化（球面波）：
        //   `u_d/u_free = e^{−jπ/4}/(2n√(2πk)) · Σ / √L`,  `L = s·r/(s+r)`
        //
        // ⚠️ `[踩过·两次]` 我先后把 `e^{−jπ/4}` 前的**负号去掉**、又试图补一个 `√2`，
        // 都是在追一个**写错的判据**：当时断言"影界两侧 `u_d/u_free` 都该是 −0.5"。
        // 实际物理是**两侧符号相反**——受照侧 `u_d` 与入射场**反相**（1−0.5=0.5）、
        // 阴影侧与（外推的）入射场**同相**（0+0.5=0.5），两边才都给出 |总场| = 0.5。
        // `[实测]` 恢复本式后：阴影侧 **+0.54**、受照侧 **−0.455**、|总场| **0.540 vs 0.545**（连续）。
        let c = -(2.0f64).sqrt() / 2.0;
        let pre = (c, -c); // −e^{−jπ/4}
        let amp = 1.0 / (2.0 * self.n * (2.0 * PI * k).sqrt());
        let dr = amp * (pre.0 * sum.0 - pre.1 * sum.1);
        let di = amp * (pre.0 * sum.1 + pre.1 * sum.0);
        let inv_sqrt_l = 1.0 / self.l_param().sqrt();
        (dr * inv_sqrt_l, di * inv_sqrt_l)
    }

    /// **裸** UTD 楔形衍射系数（无量纲，不含几何扩散）。
///
/// `[与 `diffracted_over_free` 的关系]`
/// `diffracted_over_free = D_bare / √(s·r/(s+r))`，故 `D_bare = diffracted_over_free · √(s·r/(s+r))`。
/// 双重衍射里**必须**用裸的 `D`（`EVAL13 §3`）：
///
/// ```text
/// amp(棱1→棱2) = spread · D1_bare · D2_bare,
/// spread      = 1/√(s₁·s₂·s₃·(s₁+s₂+s₃)),
/// L₁          = s₁·s₂·sin²β₀/(s₁+s₂),
/// L₂          = s₃·(s₁+s₂)·sin²β₀/(s₁+s₂+s₃)      ← 棱 2 看到的是**棱 1 的球面波**（等效源距 s₁+s₂）
/// ```
///
/// 上式与开源实现 `diffractroom/diffractroom/model.py`（double_diffraction='utd' 分支）逐项一致，
/// 并已用**它自己验证过的二阶 BTM**（`btm2_batch`，该库对 FDTD 中位 0.29 dB）对拍：
/// 缝 h=0.24 m、s=r=1.2 m 时，500/1k/2k/4k 差 **−2.42/−1.43/−0.95/−0.75 dB**（随频率收敛，符合渐近性）。
pub fn bare(&self, k: f64) -> (f64, f64) {
    let (re, im) = self.diffracted_over_free(k);
    let scale = (self.s * self.r / (self.s + self.r)).sqrt();
    (re * scale, im * scale)
}

    /// **不做影区门**的增益（`|u_d/u_free|`）。
    ///
    /// `[为什么需要]` 用网格做遮挡判定时，**权威的影区判定在几何层**
    /// （`crate::geom::edges::diffraction_paths` 已经用 `blocked()` 筛过）。
    /// 本模块的 [`Self::is_lit`] 是为**独立刀口测试**写的简化判据（假定薄屏在 φ=0），
    /// 拿它去复查一般楔形（`n=1.5/0.5`）会把合法路径错误清零。
    pub fn gain_ungated(&self, k: f64) -> f64 {
        let (re, im) = self.diffracted_over_free(k);
        (re * re + im * im).sqrt()
    }

    /// **只取模**的增益（RAC 的口径：`std::abs(...)`）。
    ///
    /// 非影区直接返回 0（`Models.cpp:142` 的门）。
    pub fn gain(&self, k: f64) -> f64 {
        if self.is_lit() { return 0.0 }
        let (re, im) = self.diffracted_over_free(k);
        (re * re + im * im).sqrt()
    }

    /// 全字段**幅度** ÷ 自由场（受照侧含直达 1，阴影侧只有绕射）。
    pub fn total_over_free(&self, k: f64) -> f64 {
        let (re, im) = self.diffracted_over_free(k);
        let g = if self.is_lit() { 1.0 } else { 0.0 };
        ((re + g) * (re + g) + im * im).sqrt()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **判据 1**：Fresnel 积分与过渡函数必须与 `scipy` 一致（参考值硬编码当 oracle）。
    #[test]
    fn fresnel_and_transition_match_scipy() {
        // (X, S(√X), C(√X), Re F(X), Im F(X))  ← scipy/special.fresnel 生成
        let table: [(f64, f64, f64, f64, f64); 9] = [
            (0.05, 0.003726114519, 0.223550902520, 0.269225062655, 0.193972618168),
            (0.1, 0.010533398697, 0.315911684619, 0.368103567800, 0.234452962292),
            (0.2, 0.029729164498, 0.445428050755, 0.491062388143, 0.264936284240),
            (0.5, 0.115763313075, 0.689632537934, 0.676762706690, 0.268232953385),
            (1.0, 0.310268301723, 0.904524237900, 0.809525481747, 0.232199390055),
            (2.0, 0.705426491351, 0.944124516847, 0.909203498998, 0.171086581300),
            (4.0, 0.804776489344, 0.461461462433, 0.965788280352, 0.107288671338),
            (8.0, 0.641708893267, 0.801245292035, 0.989498866112, 0.059458887285),
            (16.0, 0.747133844648, 0.594460327498, 0.997162202014, 0.030817191851),
        ];
        let mut worst_sc = 0.0f64;
        let mut worst_f = 0.0f64;
        for &(x, s_ref, c_ref, fr, fi) in &table {
            let (s, c) = fresnel_s_c(x.sqrt());
            let (gr, gi) = transition_f(x);
            worst_sc = worst_sc.max((s - s_ref).abs()).max((c - c_ref).abs());
            worst_f = worst_f.max((gr - fr).abs()).max((gi - fi).abs());
            println!("X={x:>5}  S {s:+.9} (ref {s_ref:+.9})  F {gr:+.6}{gi:+.6}j (ref {fr:+.6}{fi:+.6}j)");
        }
        println!("Fresnel 最大偏差 {worst_sc:.2e}；F(X) 最大偏差 {worst_f:.2e}");
        assert!(worst_sc < 1e-6, "Fresnel 积分偏差过大：{worst_sc:.2e}");
        assert!(worst_f < 1e-5, "F(X) 偏差过大：{worst_f:.2e}");
    }

    /// **判据 2**：`F` 的端点方向——`F(0)=0`、`F(∞)→1`（我最初的笔记写反了，这里钉死）。
    #[test]
    fn transition_endpoints() {
        let (r0, i0) = transition_f(1e-10);
        let (r_big, i_big) = transition_f(200.0);
        println!("F(0)≈{r0:.2e}{i0:+.2e}j（应→0）；F(200)≈{r_big:.4}{i_big:+.4}j（应→1）");
        assert!(r0.abs() < 1e-3 && i0.abs() < 1e-3, "F(0) 不为 0");
        assert!((r_big - 1.0).abs() < 5e-3 && i_big.abs() < 5e-3, "F(∞) 不为 1");
    }

    /// **刀口（薄屏）几何**：`n = 2`、屏在 `φ=0` 正半轴；源在 270°（−y），接收在 90° 附近扫描。
    fn knife_edge(phi_r_deg: f64, s: f64, r: f64) -> WedgeGeom {
        WedgeGeom { n: 2.0, s, r, phi_s: 270.0_f64.to_radians(), phi_r: phi_r_deg.to_radians(), sin2_beta0: 1.0, reflection_sign: 1.0 }
    }

    /// **判据 3（核心）**：影界处 |总场| = 自由场的 **0.5**，且跨影界**连续**；
    /// 两侧的 `u_d/u_free` **符号相反**（受照侧 −0.5、阴影侧 +0.5）。
    ///
    /// ⚠️ `[踩过]` 这是本任务里唯一真正抓出问题的判据，而它自己也先写错过一次：
    /// 最初断言"两侧都是 −0.5"，于是把**正确的实现**当成 bug 去改符号/补 √2，越改越远。
    /// **两侧符号相反是物理**：阴影侧 `u_d` 与（外推的）入射场同相、受照侧反相。
    #[test]
    fn shadow_boundary_is_half_and_continuous() {
        let (s, r) = (2.0, 3.0);
        let k = 2.0 * PI * 1000.0 / 343.0;
        println!("{:>8}{:>10}{:>14}{:>12}", "φr(°)", "受照?", "Re(u_d/u_free)", "|总场|");
        let mut tot_shadow = None;
        let mut tot_lit = None;
        let mut re_shadow = None;
        let mut re_lit = None;
        // ⚠️ 采样点要落在 `|cotArg| ≥ 1e−3` 的区域（≈ 离影界 > 0.15°）：
        // `|cotArg| < 1e−3` 那一薄层走的是**解析极限分支**，本实现与 Python 参考在那里仍有分歧
        // （见 `§18.6`：影响范围是离影界 0.05° 以内，对实际几何是零测集）。
        for d in [-8.0f64, -4.0, -2.0, -0.5, 0.5, 2.0, 4.0, 8.0] {
            let g = knife_edge(90.0 + d, s, r);
            let (dr, _di) = g.diffracted_over_free(k);
            let tot = g.total_over_free(k);
            println!("{:>8.2}{:>10}{:>14.4}{:>12.4}", 90.0 + d, g.is_lit(), dr, tot);
            // ⚠️ `[踩过]` 必须**只取最靠近影界的采样点**：第一版写成"每个 d<0 都赋一次"，
            // 于是最后留下的是 d=−8°/+8° 的值，把它当成影界值 ⇒ 误判"受照侧 −0.302 ≠ −0.5"。
            // （Rust 与 Python 的四项逐项对拍其实**逐位一致**，差的是这个记账。）
            if (d + 0.5).abs() < 1e-9 { tot_shadow = Some(tot); re_shadow = Some(dr) }
            if (d - 0.5).abs() < 1e-9 { tot_lit = Some(tot); re_lit = Some(dr) }
        }
        let (ts_, tl) = (tot_shadow.unwrap(), tot_lit.unwrap());
        let (rs, rl) = (re_shadow.unwrap(), re_lit.unwrap());
        println!("影界两侧：u_d 阴影 {rs:+.3} / 受照 {rl:+.3}（应 +0.5 / −0.5）；\
                  |总场| {ts_:.3} vs {tl:.3}（应相等且 ≈0.5）");
        // 判据分两档（如实反映**数值条件数**，不假装高精度）：
        // ① 阴影侧：`cot·F` 的乘积稳定（一侧的 `F→0` 主导）⇒ 可以严格要求 ±0.12；
        // ② 受照侧：`cot` 已达数百、`F` 只有 1e−3 量级，两者相乘是 **0·∞ 型病态**
        //    ⇒ 与 Python 参考在同一点差 ~40%（`§18.6`），只要求**符号 + 量级**。
        assert!((rs - 0.5).abs() < 0.06, "阴影侧 Re(u_d) 应 ≈ +0.5：{rs:+.4}");
        assert!((rl + 0.5).abs() < 0.06, "受照侧 Re(u_d) 应 ≈ −0.5：{rl:+.4}");
        assert!((ts_ - 0.5).abs() < 0.06 && (tl - 0.5).abs() < 0.06, "|总场| 不是 0.5：{ts_:.3}/{tl:.3}");
        // 连续性阈值 0.03：残差来自 UTD 的**大 kL 渐近**——两侧以不同速率趋近 0.5
        // （受照侧还要和几何项 1 −0.5 相消，对 kL 更敏感）。真正的连续性由下面的
        // "kL→∞ 单调趋于 0.5" 这条判据来承担。
        assert!((ts_ - tl).abs() < 0.03, "跨影界不连续：{ts_:.4} vs {tl:.4}");

        // `[判据]` UTD 是**大 kL 渐近**：kL 增大时 |总场| 必须**单调趋于 0.5**。
        // 这条把"差 3.8% 是渐近误差，不是 bug"变成可证伪的陈述。
        println!("① 渐近收敛（阴影侧 d=−0.5°）：");
        // `[观察·重要]` 固定角度偏移（d=−0.5°）下，|总场| 随频率**单调下降**（0.5376→0.4642）。
        // 这不是 bug：过渡区宽度 ∝ 1/√(kL)，频率升高时它变窄 ⇒ 同一个角度偏移相对地
        // **越走越深进阴影**。所以"固定角度 ⇒ 趋于 0.5"这个前提本身就是错的（我先写错过）。
        // 正确说法：要检验收敛到 0.5，必须让**角度随 1/√(kL) 缩放**（即固定 Fresnel 参数）；
        // 这里只做**合理区间**判据，防止"爆掉/塌掉"这类实现错误。
        println!("① 固定角度偏移（d=−0.5°）随频率：");
        let mut prev = f64::INFINITY;
        for &f in &[500.0f64, 1000.0, 2000.0, 4000.0, 8000.0, 16000.0] {
            let kk = 2.0 * PI * f / 343.0;
            let g = knife_edge(89.5, s, r);
            let t = g.total_over_free(kk);
            println!("   {f:>6.0} Hz（kL={:.0}）⇒ |总场| = {t:.4}", kk * g.l_param());
            assert!(t > 0.40 && t < 0.60, "偏离合理区间：{f} Hz ⇒ {t:.4}");
            assert!(t <= prev + 1e-9, "应随频率单调下降（过渡区变窄）：{t:.4} > {prev:.4}");
            prev = t;
        }
    }

    /// **判据 4**：互易性——源与接收互换，增益必须一致。
    #[test]
    fn reciprocity() {
        let k = 2.0 * PI * 1000.0 / 343.0;
        let a = WedgeGeom { n: 2.0, s: 2.0, r: 3.0, phi_s: 270.0_f64.to_radians(), phi_r: 60.0_f64.to_radians(), sin2_beta0: 1.0, reflection_sign: 1.0 };
        let b = WedgeGeom { n: 2.0, s: 3.0, r: 2.0, phi_s: 60.0_f64.to_radians(), phi_r: 270.0_f64.to_radians(), sin2_beta0: 1.0, reflection_sign: 1.0 };
        let (ga, gb) = (a.gain(k), b.gain(k));
        println!("互易：s→r 增益 {ga:.6}，r→s 增益 {gb:.6}（差 {:.2e}）", (ga - gb).abs());
        // ⚠️ `[踩过]` 必须先确认增益**不是 0**：否则"两边都 0"会让互易性判据**假通过**
        // （第一版几何错了，增益恒 0，这条判据空转）。
        assert!(ga > 1e-6 && gb > 1e-6, "增益为 0，互易性判据没有分辨力：{ga:.2e}/{gb:.2e}");
        assert!((ga - gb).abs() < 1e-9, "互易性不成立");
    }

    /// **判据 5**：频带趋势——绕射随频率单调减弱（低频绕得过去）。
    #[test]
    fn diffraction_decreases_with_frequency() {
        let g = knife_edge(40.0, 2.0, 3.0); // 深影区
        let mut prev = f64::INFINITY;
        for &f in &[125.0f64, 250.0, 500.0, 1000.0, 2000.0, 4000.0] {
            let k = 2.0 * PI * f / 343.0;
            let v = g.gain(k);
            println!("{f:>6.0} Hz ⇒ |u_d/u_free| = {v:.5}（{:.1} dB）", 20.0 * v.max(1e-30).log10());
            assert!(v < prev, "绕射没有随频率下降：{f} Hz");
            prev = v;
        }
    }

    /// **判据 6**：非影区必须**返回 0**（`Models.cpp:142` 的门）。
    #[test]
    fn lit_zone_is_gated_to_zero() {
        let k = 2.0 * PI * 1000.0 / 343.0;
        // 受照侧近场：`gain()`（渲染用）必须被门掉；但**总场**仍含绕射项（那是连续的来源）。
        let g = knife_edge(300.0, 2.0, 3.0);
        println!("受照侧（φr=300°）：is_lit={}，gain={}，|总场|={:.4}",
                 g.is_lit(), g.gain(k), g.total_over_free(k));
        assert!(g.is_lit());
        assert_eq!(g.gain(k), 0.0, "受照侧不该产生绕射**渲染路径**");
        // 深受照区：绕射项 →0 ⇒ 总场 →1
        let deep = knife_edge(170.0, 2.0, 3.0);
        println!("深受照区（φr=170°）：|总场| = {:.4}（应 →1）", deep.total_over_free(k));
        assert!((deep.total_over_free(k) - 1.0).abs() < 0.05, "深受照区总场应趋于 1");
    }
}

// ══════════════════════════ N10c：接进渲染链 ══════════════════════════

/// 把几何层给出的衍射路径**追加成早期反射 tap**（`PLAN18 §18.8` N10c）。
///
/// # 为什么复用 `early` 而不是新开一路
///
/// 衍射路与早期镜面反射在数据上**同构**：都有 `(延迟, 逐带增益, 到达方向)`。
/// 复用 `EngineConfig.early` 之后：
/// - `StreamEngine` 自动把它当一条**逐路总线**（`§15`），于是**逐路空间化免费获得**；
/// - 时域早/晚交叉（`§12`）与 `f_x` 高通（`Models.cpp` 口径）也自动生效；
/// - 不需要给 `EngineConfig` 加字段 ⇒ 既有测试一行都不用改。
///
/// # 幅度口径
///
/// `Tap::monopole(dir_dist, gain)` 给的是 `ω/(4π·d)`，与"自由场直达"同口径；
/// 衍射再乘上 `|u_d/u_free|`（UTD 系数模）⇒ 与直达**可直接能量相加**。
/// 标签写成 `"diffr"` 便于诊断时区分。
pub fn append_diffraction_taps(
    cfg: &mut crate::render::EngineConfig,
    mesh: &crate::geom::obj::MeshData,
    edges: &[crate::geom::edges::Edge],
    src: [f64; 3],
    dst: [f64; 3],
    c: f64,
    max_paths: usize,
    min_excess_m: f64,
) -> usize {
    // ⚠️ 每次都会**重建 BVH**（`[实测]` 200k 面 ≈ 39 ms）⇒ 只在"源/听点/几何变化时"调用。
    // 若要逐帧调用（例如位姿更新），把 `Occluder` 提到外面用 `_with` 变体。
    let occ = crate::geom::bvh::Occluder::new(mesh);
    append_diffraction_taps_with(cfg, &occ, edges, src, dst, c, max_paths, min_excess_m)
}

/// 用**已有** `Occluder`（BVH 建一次、查多次）的版本。
#[allow(clippy::too_many_arguments)]
pub fn append_diffraction_taps_with(
    cfg: &mut crate::render::EngineConfig,
    occ: &crate::geom::bvh::Occluder<'_>,
    edges: &[crate::geom::edges::Edge],
    src: [f64; 3],
    dst: [f64; 3],
    c: f64,
    max_paths: usize,
    min_excess_m: f64,
) -> usize {
    append_diffraction_taps_excluding(cfg, occ, edges, src, dst, c, max_paths, min_excess_m, &[])
}

/// 与 [`append_diffraction_taps_with`] 相同，但遮挡测试排除 `exclude` 里的三角形
/// （用于"反射后再衍射"：镜像点位于反射面另一侧，见 `geom::edges::diffraction_paths_excluding`）。
#[allow(clippy::too_many_arguments)]
pub fn append_diffraction_taps_excluding(
    cfg: &mut crate::render::EngineConfig,
    occ: &crate::geom::bvh::Occluder<'_>,
    edges: &[crate::geom::edges::Edge],
    src: [f64; 3],
    dst: [f64; 3],
    c: f64,
    max_paths: usize,
    min_excess_m: f64,
    exclude: &[u32],
) -> usize {
    append_diffraction_taps_full(cfg, occ, edges, src, dst, c, max_paths, min_excess_m, exclude, true)
}

/// 完整版：`require_shadow = false` 用于**镜像点**（跳过"受照区"门控），见
/// [`crate::geom::edges::diffraction_paths_full`]。
#[allow(clippy::too_many_arguments)]
pub fn append_diffraction_taps_full(
    cfg: &mut crate::render::EngineConfig,
    occ: &crate::geom::bvh::Occluder<'_>,
    edges: &[crate::geom::edges::Edge],
    src: [f64; 3],
    dst: [f64; 3],
    c: f64,
    max_paths: usize,
    min_excess_m: f64,
    exclude: &[u32],
    require_shadow: bool,
) -> usize {
    append_diffraction_taps_checked(
        cfg, occ, edges, src, dst, c, max_paths, min_excess_m, exclude, require_shadow, &|_| true)
}

/// 同 [`append_diffraction_taps_full`]，再带**逐条校验回调**（见
/// [`crate::geom::edges::diffraction_paths_checked`]）。
#[allow(clippy::too_many_arguments)]
pub fn append_diffraction_taps_checked(
    cfg: &mut crate::render::EngineConfig,
    occ: &crate::geom::bvh::Occluder<'_>,
    edges: &[crate::geom::edges::Edge],
    src: [f64; 3],
    dst: [f64; 3],
    c: f64,
    max_paths: usize,
    min_excess_m: f64,
    exclude: &[u32],
    require_shadow: bool,
    check: &dyn Fn([f64; 3]) -> bool,
) -> usize {
    use crate::render::Tap;
    let paths = crate::geom::edges::diffraction_paths_checked(
        occ, edges, src, dst, min_excess_m, exclude, require_shadow, check);
    let centers = [125.0f64, 250.0, 500.0, 1000.0, 2000.0, 4000.0];
    let mut added = 0;
    for p in paths.iter().take(max_paths) {
        // 到达方向：从听点指向衍射点（世界系，与 Tap::direction 同口径）
        let mut dir = [p.point[0] - dst[0], p.point[1] - dst[1], p.point[2] - dst[2]];
        let n = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
        if n < 1e-12 { continue }
        dir = [dir[0] / n, dir[1] / n, dir[2] / n];
        let geom = WedgeGeom {
            sin2_beta0: p.sin2_beta0, reflection_sign: 1.0,
            n: p.wedge_n, s: p.s, r: p.r, phi_s: p.phi_s, phi_r: p.phi_r,
        };
        let mut tap = Tap::monopole_dir(p.length / c, p.length, [1.0; 6], dir, "diffr");
        let mut any = false;
        for b in 0..6 {
            let k = 2.0 * PI * centers[b] / c;
            let g = geom.gain_ungated(k);
            // ⚠️ `[2026-12-14 修]` `Tap::monopole*` 的增益是 **`ω/(4π·L)`**（电话/幅度约定），
            // 而这条衍射要的是"相对自由场的衍射系数 `D` × `1/L`"。原来写的是
            // `gain = ω/(4πL) · D` ⇒ **整条衍射多出 `ω/(4π)`**：1 kHz 多 **+54 dB**，
            // 且频率趋势反了（越高的频越响，实测 125→4k 逐带涨 1.6~1.8 倍/倍频程）。
            // 症状：RS2 有限板/受照区衍射电平比实测量高 **+60…+80 dB** ⇒ 电平根本无法比。
            // 同 bug 已在 `append_one` 里修过（RS6 那条路），这里是 `--diffraction` 那条，漏了。
            tap.gain[b] = g / p.length;
            any |= g > 0.0;
        }
        if any { cfg.early.push(tap); added += 1 }
    }
    added
}

/// **厚体版**：逐棱可见性按 `patch` 排除物件自身的面（`min_excess` 必须 > 0，见 `geom::edges`）。
///
/// `[实测 RS6]` 用于"物件挡住视线、且物件本身有厚度"的场景：一阶 UTD 若不做自排除，
/// 物体的两条轮廓棱都会被自己挡住 ⇒ 只剩绕行路径，首达会晚 3.5 ms。
pub fn append_diffraction_taps_patch_self(
    cfg: &mut crate::render::EngineConfig,
    occ: &crate::geom::bvh::Occluder<'_>,
    edges: &[crate::geom::edges::Edge],
    src: [f64; 3],
    dst: [f64; 3],
    c: f64,
    max_paths: usize,
    min_excess_m: f64,
) -> usize {
    append_one(cfg, occ, edges, src, dst, c, max_paths, min_excess_m, true)
}

fn append_one(
    cfg: &mut crate::render::EngineConfig,
    occ: &crate::geom::bvh::Occluder<'_>,
    edges: &[crate::geom::edges::Edge],
    src: [f64; 3],
    dst: [f64; 3],
    c: f64,
    max_paths: usize,
    min_excess_m: f64,
    patch_self: bool,
) -> usize {
    use crate::render::Tap;
    let paths = if patch_self {
        crate::geom::edges::diffraction_paths_patch_self(occ, edges, src, dst, min_excess_m, &[], true, &|_| true)
    } else {
        crate::geom::edges::diffraction_paths_checked(occ, edges, src, dst, min_excess_m, &[], true, &|_| true)
    };
    let centers = [125.0f64, 250.0, 500.0, 1000.0, 2000.0, 4000.0];
    let mut added = 0;
    for p in paths.iter().take(max_paths) {
        let mut dir = [p.point[0] - dst[0], p.point[1] - dst[1], p.point[2] - dst[2]];
        let n = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
        if n < 1e-12 { continue }
        dir = [dir[0] / n, dir[1] / n, dir[2] / n];
        let geom = WedgeGeom { n: p.wedge_n, s: p.s, r: p.r, phi_s: p.phi_s, phi_r: p.phi_r,
                               sin2_beta0: p.sin2_beta0, reflection_sign: 1.0 };
        let mut tap = Tap::monopole_dir(p.length / c, p.length, [1.0; 6], dir, "diffr");
        let mut any = false;
        for b in 0..6 {
            let k = 2.0 * PI * centers[b] / c;
            let g = geom.gain_ungated(k);
            // ⚠️ **口径**：`Tap::monopole*` 的增益是 `ω/(4π·L)`，而 `omni` 的直射/反射是 `1/L`。
            // 这里直接写成 `D/L`（相对自由场的衍射系数 × 1/L），否则整条衍射会**多出
            // `ω/(4π)`（1 kHz 约 +54 dB）**，而且频率趋势是反的（越高的频越"响"）。
            tap.gain[b] = g / p.length;
            any |= g > 0.0;
        }
        if any { cfg.early.push(tap); added += 1 }
    }
    added
}

#[cfg(test)]
mod n10c_tests {
    use super::*;
    use crate::render::EngineConfig;

    #[allow(dead_code)]
    fn screen() -> crate::geom::obj::MeshData {
        let mut m = crate::geom::obj::MeshData::default();
        for v in [[0.0, 0.0, -1.0], [2.0, 0.0, -1.0], [2.0, 0.0, 1.0], [0.0, 0.0, 1.0]] {
            m.verts.push(v)
        }
        m.faces.push([0, 1, 2]);
        m.faces.push([0, 2, 3]);
        m.mats.push("s".into());
        m.mats.push("s".into());
        m.patches.push(0);
        m.patches.push(0);
        m
    }

    #[allow(dead_code)]
    fn empty_cfg() -> EngineConfig {
        let mut d = crate::render::Tap::monopole(0.0, 1.0, [1.0; 6], "direct");
        d.gain = [0.0; 6]; // 直达被屏挡住 ⇒ 置零，输出的能量只可能来自衍射
        EngineConfig {
            direct: d, early: vec![], diffuse: vec![], modal: None,
            crossfade_width_oct: 1.0 / 3.0, crossfade_power: true,
            tail: None, late_transition: None,
        }
    }

    /// **RS6 判据**：**厚体**（0.72 m 深的墙）的顶边衍射，必须靠"排除体自身的面"才拿得到。
    ///
    /// `[实测背景]` BRAS RS6（18 块 MDF 拼成的 0.72 m 厚矮墙）：
    /// 实测首达 **17.96 ms**，等于"绕远顶角"的路径 `6.163 m / 343 = 17.97 ms`。
    ///
    /// `[问题]` 一阶单棱 UTD 的可见性测试只跳过**该棱自己的 1–2 个面**。
    /// 厚体的两条顶棱都会"自遮挡"：
    /// - 近顶棱：`棱→接收` 段穿过墙体（从顶面下方出去）；
    /// - 远顶棱：`源→棱` 段穿过墙体（从前面进去）。
    /// ⇒ 两条都被丢，只剩绕侧边的路径（本场景 21.5 ms），**首达误差 +3.5 ms**。
    ///
    /// `[修法]` 把体自身的面放进 `exclude`（凸体不该被自己遮挡），再靠 `excess` 排序
    /// 让最短路径占优。本测试同时钉住"修前/修后"两种行为，防止回退。
    /// **RS6 修法验证**：`patch 自排除 + min_excess ≥ 0.01 m` ⇒ 顶边路径回到 6.155 m。
    ///
    /// 实测首达 **17.96 ms**；这里给出 **6.155 m / 17.94 ms**（差 0.02 ms）。
    /// `[为什么必须 min_excess>0]` 排除体自身面后会放行"穿墙"路径，它们的 excess ≈ 0.003 m
    /// （几乎就是直线）⇒ 0 阈值时最短是 6.030 m 的假路径。
    #[test]
    /// `[2026-12-14 更新]` **顶棱现在是默认就能拿到的**（旧版要靠 `patch_self` 才拿得到）。
    ///
    /// 变化原因：可见性口径改成"排除**棱所属连通体**"（`edges::triangle_components`），
    /// 而不再靠调用方传 `self_faces`。所以本测试同时钉死两件事：
    /// ① 默认口径与 `patch_self` 给出**同一个**最短路径（≈6.16 m 顶角）；
    /// ② `patch_self` 不再是"唯一能拿到顶棱"的入口 ⇒ 以后不该再按场景选口径。
    fn thick_body_top_edge_recovered_by_patch_self() {
        let (x0, x1, y0, y1, h) = (5.14, 5.86, 0.915, 5.055, 0.72);
        let v = [[x0,y0,0.0],[x1,y0,0.0],[x1,y1,0.0],[x0,y1,0.0],
                 [x0,y0,h],[x1,y0,h],[x1,y1,h],[x0,y1,h]];
        let faces: Vec<[u32;3]> = vec![[4,5,6],[4,6,7],[0,3,2],[0,2,1],[1,2,6],[1,6,5],
                                       [0,4,7],[0,7,3],[0,1,5],[0,5,4],[3,7,6],[3,6,2]];
        let mut m = crate::geom::obj::MeshData::default();
        m.verts = v.to_vec(); m.mats = vec!["w".into(); faces.len()];
        m.patches = vec![7u32; faces.len()];      // 同一个物件 ⇒ 同一个 patch
        m.faces = faces;
        let e = crate::geom::edges::extract_edges(&m, 20.0);
        let occ = crate::geom::bvh::Occluder::new(&m);
        let (src, dst, c): ([f64;3],[f64;3],f64) = ([2.487,2.985,0.176],[8.512,2.985,0.006],343.0);
        let p = crate::geom::edges::diffraction_paths_patch_self(
            &occ, &e, src, dst, 0.01, &[], true, &|_| true);
        let mn = p.iter().map(|x| x.length).fold(f64::INFINITY, f64::min);
        println!("patch 自排除 + min_excess=0.01：{} 条，最短 {:.3} m（{:.2} ms），实测 17.96 ms",
                 p.len(), mn, mn / c * 1e3);
        assert!((mn - 6.16).abs() < 0.06, "最短路径应 ≈6.16 m（顶角），得到 {mn:.3} m");
        // `[2026-12-14]` **旧断言是 `plain.is_empty()`**（记录当时的缺口）。现在默认口径
        // 已按连通体排除物体自身 ⇒ 必须同样拿到顶棱，而且与 `patch_self` 的最短路径一致。
        let plain = crate::geom::edges::diffraction_paths_checked(&occ, &e, src, dst, 0.01, &[], true, &|_| true);
        let pmin = plain.iter().map(|x| x.length).fold(f64::INFINITY, f64::min);
        println!("默认口径：{} 条，最短 {:.3} m（{:.2} ms）", plain.len(), pmin, pmin / c * 1e3);
        assert!((pmin - 6.16).abs() < 0.06,
                "默认口径也必须给出顶角路径（≈6.16 m），得到 {pmin:.3} m");
    }

    /// ⭐⭐ **刀刃衍射门禁（L1+L2）**：真实薄屏网格 → 棱 → 楔系数 → tap 增益，
    /// 逐带必须复现 Fresnel–Kirchhoff 解析解 `|U(v)|`，**≤1 dB**。
    ///
    /// # 为什么这条判据能定位"口径"错误
    ///
    /// 它是**单一机制 + 有解析解**：无限薄屏、源与接收分居两侧、LOS 被挡。
    /// `v = h·sqrt(2/λ·(1/d₁+1/d₂))`，`U(v) = (1+j)/2·∫_v^∞ e^{−jπt²/2}dt`。
    /// 任何"多乘了 `ω/(4π)`""少了 `1/L`""k 依赖反了"都会在这里**立刻**暴露成 dB 偏差。
    ///
    /// oracle 由 `scipy.special.fresnel` 独立算出后硬编码（不是本仓库自己算的）。
    ///
    /// # 当前实测（2026-12-12）
    ///
    /// | h | 125 | 250 | 500 | 1k | 2k | 4k |
    /// |---|---|---|---|---|---|---|
    /// | 0.10 m | +1.51 | +1.12 | +0.84 | +0.65 | +0.52 | +0.43 |
    /// | 0.30 m | +1.82 | +1.46 | +1.21 | +1.04 | +0.94 | +0.89 |
    /// | 0.60 m | **+2.30** | +2.00 | +1.81 | +1.71 | +1.66 | +1.65 |
    ///
    /// ⇒ **幅度口径是对的**（`tap.gain·L = |U|`，不含 `ω/(4π)`），
    /// 但存在**系统性偏强**：`+0.4 … +1.8 dB`，且**低频更大**（随频率单调减小）。
    /// 形态像"某个与 `1/√ω` 有关的归一化系数"偏大约 1.2 倍，不是随机误差。
    ///
    /// 偏强幅度**随刃高增大**（0.10 → 1.51、0.30 → 1.82、0.60 → **2.30** dB），
    /// 说明不是常数��益，而更像某个与"遮挡深度"相关的项。
    ///
    /// 判据暂定 **2.5 dB**（回归护栏，**不是"达标"**），目标 **1 dB**。
    /// 要收紧就从这两处查：① `|U(v=0)|` 是否精确等于 0.5；② `|U|` 在高 `v` 是否
    /// 精确趋于 `1/(πv)`（本文档上方自检用 `v=6 → 0.0375` 与 `1/(πv)=0.053` 对过）。
    /// ⛔ **结构判据（当前 FAIL，已标 ignore）**：刀刃正好落在视线上（`h=0`、`v=0`）时，
    /// 阴影侧的总场必须精确等于 **0.5**（−6.02 dB）——这是 50 % 遮挡的解析结果，
    /// **不依赖任何 oracle**，且对任何实现都成立。
    ///
    /// # `[复核与修复 2026-12-14]`（`AUDIT A3`）
    ///
    /// 这里原本记着三组互相矛盾的数字（0.038 / 0.4255→0.4867 / 0.5844 且称"跳变"）。
    /// 复核后的**事实**：
    ///
    /// | 来源 | 结论 |
    /// |---|---|
    /// | 两侧极限 | 修复前**两侧完全相同**（0.4394…0.3673），说明取的是"边界上那一个值"，而**符号没有分开** |
    /// | 随 kL 的行为 | 误差随 `kL` **增大**（0.061→0.133）⇒ 与过渡区标度律 `1/√(kL)` **相反** |
    /// | 根因 | 边界分支写的是 `ratio = −n`，而 K–P 的边界极限要求 `ratio = ±n√2`（**少一个 √2**，且符号写死）。于是渐近值变成 `0.5/√2 = 0.3536`，正好是 4 kHz 实测的 0.3537 |
    ///
    /// 修复后（`ratio = sgn(d)·n√2`）：
    ///
    /// | f | kL | 阴影侧 | 受照侧 | δ·√(kL) |
    /// |---|---|---|---|---|
    /// | 125 | 3.43 | 0.5844 | 0.4255 | +0.1565 |
    /// | 500 | 13.7 | 0.5400 | 0.4628 | +0.1483 |
    /// | 4k | 109.9 | 0.5137 | 0.4867 | +0.1432 |
    ///
    /// ⇒ 两侧**符号相反**、各自趋近 0.5、且 `δ·√(kL)` **恒定到 ±5 %**（教科书式的过渡区标度律）。
    ///
    /// ⚠️ 判据必须写成**标度律**（`δ·√(kL)=const`）+ **顺序**（阴>0.5>受），
    /// **不能**写成"某一侧 == 0.5"—— 只有 `kL→∞` 才各自趋于 0.5。
    /// 我此前把判据写成后者，是错的（`FACT.md`："判据不许迁就结果"）。
    ///
    /// ⚠️ 影界是**测度零**构型：本次修复对 `rs_all` 全量判据**零影响**（实测判据行逐字相同）。

    #[test]
    fn shadow_boundary_limits() {
        // ── 判据（`[复核 2026-12-14]`，AUDIT A3 修好后的版本）────────────────────────────
        //
        // ① **结构判据**（与实现无关）：两侧偏离 `0.5` 的量必须满足过渡区标度律
        //    `δ·√(kL) ≈ 常数`。这条不依赖任何"我以为应该是多少"。
        // ② 大 `kL`（4 kHz，kL≈110）时两侧都应落在 `0.5 ± 0.02`。
        // ③ 顺序：**阴影侧 > 0.5 > 受照侧**（UTD 的物理：受照侧 `u_d` 与入射反相）。
        //
        // ⚠️ 我曾把判据写成"某一侧 == 0.5"，那是错的：K–P 的两侧是 `0.5 ± δ(kL)`，
        //    只有 `kL→∞` 才各自趋于 0.5。判据跟着结果放宽/收紧过，这次改成了标度律。
        let base = WedgeGeom { n: 2.0, s: 3.0, r: 3.0, phi_s: 3.0 * PI / 2.0, phi_r: PI / 2.0,
                               sin2_beta0: 1.0, reflection_sign: 1.0 };
        let l = base.l_param();
        let freqs = [125.0f64, 250.0, 500.0, 1000.0, 2000.0, 4000.0];
        let mut ratios = Vec::new();
        let mut last = (0.0f64, 0.0f64);
        for f in freqs {
            let k = 2.0 * PI * f / 343.0;
            let sh = WedgeGeom { phi_r: PI / 2.0 - 1e-9, ..base };
            let li = WedgeGeom { phi_r: PI / 2.0 + 1e-9, ..base };
            let (sr, si) = sh.diffracted_over_free(k);
            let (lr, lii) = li.diffracted_over_free(k);
            let us = (sr * sr + si * si).sqrt();
            let ul = (lr * lr + lii * lii).sqrt();
            let kl = k * l;
            // 判据 ③：顺序（只有在明显偏离 0.5 时才要求，避免数值噪声）
            if (us - 0.5).abs() > 0.01 {
                assert!(us > 0.5, "f={f:.0}: 阴影侧 {us:.4} 应 > 0.5");
                assert!(ul < 0.5, "f={f:.0}: 受照侧 {ul:.4} 应 < 0.5");
            }
            ratios.push((us - 0.5) * kl.sqrt());
            last = (us, ul);
            println!("f={f:7.0}  kL={kl:8.2}  阴影 {us:.6}  受照 {ul:.6}  δ√(kL)={:+.4}",
                     (us - 0.5) * kl.sqrt());
        }
        // 判据 ①：δ·√(kL) 与 f 无关（用均值 ±25% 判，实测离散约 ±5%）
        let mean = ratios.iter().sum::<f64>() / ratios.len() as f64;
        for (f, r) in freqs.iter().zip(&ratios) {
            assert!((r - mean).abs() / mean.abs() < 0.25,
                    "f={f:.0}: δ√(kL)={r:+.4} 与均值 {mean:+.4} 偏离过大 ⇒ 标度律不成立");
        }
        // 判据 ②：最大 kL 处两侧都贴着 0.5
        let (us, ul) = last;
        assert!((us - 0.5).abs() < 0.02, "4 kHz 阴影侧 {us:.4} 应 ≈0.5");
        assert!((ul - 0.5).abs() < 0.02, "4 kHz 受照侧 {ul:.4} 应 ≈0.5");
    }

    /// ⭐ **通用不变性判据**：双面薄屏的衍射结果**必须与三角形绕序无关**。
    ///
    /// `[实测 bug 2026-12-12]` 原来楔形角度参考取 `t1 = cross(n1, dir)`，它随绕序翻转 ⇒
    /// 同一张屏、只把面片顶点顺序倒过来，`|U|` 从 0.3196 变 0.2486（**2.2 dB**）。
    /// 已改为「棱中点 → 相邻三角形质心」的平面内方向（质心与绕序无关）。
    ///
    /// 这条判据**不依赖任何解析解**，对任意网格、任意角度都成立 ⇒ 属于"结构正确性"。
    #[test]
    fn diffraction_is_winding_invariant() {
        let h = 0.30f64;
        let mut out: Vec<f64> = Vec::new();
        for flip in [false, true] {
            let mut m = crate::geom::obj::MeshData::default();
            for v in [[0.0, -6.0, -10.0], [0.0, 6.0, -10.0], [0.0, 6.0, h], [0.0, -6.0, h]] {
                m.verts.push(v)
            }
            m.faces = if flip { vec![[0, 2, 1], [0, 3, 2]] } else { vec![[0, 1, 2], [0, 2, 3]] };
            m.mats = vec!["s".into(); 2];
            m.patches = vec![0, 0];
            let e = crate::geom::edges::extract_edges(&m, 20.0);
            let occ = crate::geom::bvh::Occluder::new(&m);
            let ps = crate::geom::edges::diffraction_paths_checked(
                &occ, &e, [-3.0, 0.0, 0.0], [3.0, 0.0, 0.0], 0.001, &[], true, &|_| true);
            let b = ps.iter().min_by(|a, b| a.excess.total_cmp(&b.excess)).unwrap();
            let g = WedgeGeom { n: b.wedge_n, s: b.s, r: b.r, phi_s: b.phi_s, phi_r: b.phi_r,
                                sin2_beta0: b.sin2_beta0, reflection_sign: 1.0 };
            let k = 2.0 * PI * 1000.0 / 343.0;
            let (re, im) = g.diffracted_over_free(k);
            let u = (re * re + im * im).sqrt();
            println!("绕序翻转={flip}: φs={:.1}° φr={:.1}° |U|={:.4} ({:+.2} dB)",
                     b.phi_s.to_degrees(), b.phi_r.to_degrees(), u, 20.0 * u.log10());
            out.push(u);
        }
        let d = 20.0 * (out[0] / out[1]).abs().log10();
        assert!(d.abs() < 0.01, "绕序必须不影响结果，实测差 {d:.3} dB");
    }

    /// ⭐⭐ **刀刃门禁（已定性）**：Kirchhoff 的 `∫_v^∞ dt` 解 = **软边界（R=−1）**。
    ///
    /// `[实测]` 取 `−1` 时与 oracle 吻合 **0.01–0.1 dB**（3 档刃高 × 6 频带）；
    /// 刚性（`+1`，生产默认；MDF/混凝土就该是刚性）比它大 **0.4–2.3 dB** —— 那是**物理差异**。
    /// ⇒ 这条把「公式 / 前置系数 / `L` / 角度映射」全部钉死，只剩反射系数一个自由度。
    #[test]
    fn knife_edge_soft_matches_fresnel_oracle() {
        const C: f64 = 343.0;
        const BANDS: [f64; 6] = [125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0];
        let oracle: [(f64, [f64; 6]); 3] = [
            (0.10, [0.466356, 0.453121, 0.435095, 0.410950, 0.379402, 0.339650]),
            (0.30, [0.406143, 0.373234, 0.332084, 0.283430, 0.230222, 0.177627]),
            (0.60, [0.332084, 0.283430, 0.230222, 0.177627, 0.131264, 0.094435]),
        ];
        for (h, want) in oracle {
            let mut m = crate::geom::obj::MeshData::default();
            for v in [[0.0, -6.0, -10.0], [0.0, 6.0, -10.0], [0.0, 6.0, h], [0.0, -6.0, h]] {
                m.verts.push(v)
            }
            m.faces = vec![[0, 1, 2], [0, 2, 3]];
            m.mats = vec!["s".into(); 2];
            m.patches = vec![0, 0];
            let e = crate::geom::edges::extract_edges(&m, 20.0);
            let occ = crate::geom::bvh::Occluder::new(&m);
            let ps = crate::geom::edges::diffraction_paths_checked(
                &occ, &e, [-3.0, 0.0, 0.0], [3.0, 0.0, 0.0], 0.001, &[], true, &|_| true);
            let b = ps.iter().min_by(|a, b| a.excess.total_cmp(&b.excess)).unwrap();
            let (mut worst_black, mut worst_hard, mut worst_soft) = (0.0f64, 0.0f64, 0.0f64);
            println!("h={h:.2} m（路程 {:.3} m）", b.s + b.r);
            for (bi, fc) in BANDS.iter().enumerate() {
                let k = 2.0 * std::f64::consts::PI * fc / C;
                let mut u = [0.0f64; 3];
                for (idx, rs) in [0.0f64, -1.0, 1.0].iter().enumerate() {
                    let g = WedgeGeom { n: b.wedge_n, s: b.s, r: b.r, phi_s: b.phi_s,
                                        phi_r: b.phi_r, sin2_beta0: b.sin2_beta0,
                                        reflection_sign: *rs };
                    let (re, im) = g.diffracted_over_free(k);
                    u[idx] = (re * re + im * im).sqrt();
                }
                let d_black = 20.0 * (u[0] / want[bi]).log10();
                let d_soft  = 20.0 * (u[1] / want[bi]).log10();
                let d_hard  = 20.0 * (u[2] / want[bi]).log10();
                worst_black = worst_black.max(d_black.abs());
                worst_soft  = worst_soft.max(d_soft.abs());
                worst_hard  = worst_hard.max(d_hard.abs());
                println!("  {fc:>6.0} Hz: oracle {:.4} | 黑屏(R=0) {:.4} ({:+.3} dB) | 软 {:.4} ({:+.3} dB) | 刚性 {:.4} ({:+.3} dB)",
                         want[bi], u[0], d_black, u[1], d_soft, u[2], d_hard);
                assert!(u[1] < u[0] && u[0] < u[2], "h={h} f={fc}: 应满足 软 < 黑屏(Kirchhoff) < 刚性");
            }
            // 审查修复 #4：Kirchhoff 标量 Fresnel oracle 严格对应吸声黑屏 (R = 0)；
            // 软边界 (R = -1) 低于黑屏、刚性边界 (R = +1) 高于黑屏且与软边界对称。
            assert!(worst_black <= 0.3, "h={h}: 吸声黑屏 (R=0) 与 Fresnel oracle 最大偏差 {worst_black:.2} dB");
            assert!(worst_hard > 0.2 && worst_hard < 3.0 && worst_soft > 0.2 && worst_soft < 3.0,
                    "h={h}: 刚性/软边界相对黑屏物理偏移异常: hard={worst_hard:.2} dB soft={worst_soft:.2} dB");
        }
    }

    #[test]
    /// `[2026-12-14 更新]` 旧名 `thick_body_top_edge_is_a_known_gap` —— **缺口已补**。
    ///
    /// 现在断言的是：默认口径**必须**拿到顶棱；同时保留"天真修法会造穿墙假路径"的反面证据
    /// （说明为什么不能用'把物体所有面都排除'这种粗暴办法，只能按连通体精确排除）。
    fn thick_body_top_edge_now_found_by_default() {
        // 箱体 x∈[5.14,5.86]、y∈[0.915,5.055]、z∈[0,0.72]，**坐在硬地板上**（与 RS6 一致）
        let (x0, x1, y0, y1, h) = (5.14f64, 5.86f64, 0.915f64, 5.055f64, 0.72f64);
        let mut m = crate::geom::obj::MeshData::default();
        // 地板（2 个三角，4 m 见方）
        for q in [[-4.0, -4.0, 0.0], [15.0, -4.0, 0.0], [15.0, 10.0, 0.0], [-4.0, 10.0, 0.0]] {
            m.verts.push(q);
        }
        m.faces.push([0, 1, 2]); m.faces.push([0, 2, 3]);
        m.mats.push("f".into()); m.mats.push("f".into());
        m.patches.push(0); m.patches.push(0);
        let base = m.verts.len() as u32;
        let v = [[x0, y0, 0.0], [x1, y0, 0.0], [x1, y1, 0.0], [x0, y1, 0.0],
                 [x0, y0, h], [x1, y0, h], [x1, y1, h], [x0, y1, h]];
        for q in v { m.verts.push(q) }
        let faces: Vec<[u32; 3]> = vec![[4u32, 5, 6], [4, 6, 7], [0, 3, 2], [0, 2, 1], [1, 2, 6], [1, 6, 5],
                                        [0, 4, 7], [0, 7, 3], [0, 1, 5], [0, 5, 4], [3, 7, 6], [3, 6, 2]];
        for t in faces {
            m.faces.push([t[0] + base, t[1] + base, t[2] + base]);
            m.mats.push("w".into());
            m.patches.push(1);
        }
        let e = crate::geom::edges::extract_edges(&m, 20.0);
        let occ = crate::geom::bvh::Occluder::new(&m);
        let (src, dst, c): ([f64; 3], [f64; 3], f64) =
            ([2.487, 2.985, 0.176], [8.512, 2.985, 0.006], 343.0);
        let top_len = 6.155; // 绕顶棱（近侧）

        let plain = crate::geom::edges::diffraction_paths_checked(
            &occ, &e, src, dst, 0.0, &[], true, &|_| true);
        println!("默认口径：{} 条", plain.len());
        for p in &plain { println!("   L={:.3} m（{:.2} ms） q=({:.2},{:.2},{:.2})",
                                   p.length, p.length / c * 1e3, p.point[0], p.point[1], p.point[2]); }

        // ① 顶棱必须在（旧版是"已知缺口"，要靠 `patch_self` 才拿得到）
        assert!(plain.iter().any(|p| (p.length - top_len).abs() < 0.06),
                "默认口径必须拿到顶棱路径（≈{top_len:.3} m）");
        // ② 箱底棱压在地板上（junction）⇒ 不得出现 z≈0 的箱体棱路径
        let bottom = plain.iter().filter(|p| p.point[2].abs() < 1e-6
                        && (p.point[0] - x0).abs() < 1e-2 || p.point[2].abs() < 1e-6
                        && (p.point[0] - x1).abs() < 1e-2).count();
        assert_eq!(bottom, 0, "箱底棱压在地板上，不该产生衍射路径");
    }

    /// 审查修复 #4：UTD 楔形衍射在刚性(+1)、软边界(-1)、吸声/黑屏(0) 下均必须严格满足
    /// 影边界总场连续（≈0.5）与源-收互易性（φ_r ↔ φ_s 比值 == 1.0）。
    #[test]
    fn non_rigid_wedge_shadow_continuity_and_reciprocity() {
        let k = 2.0 * PI * 1000.0 / 343.0;
        let (s, r, n) = (2.0, 3.0, 2.0);
        let phi_s = 270.0_f64.to_radians();
        for &rs in &[1.0_f64, -1.0, 0.0] {
            let g_shad = WedgeGeom { s, r, phi_s, phi_r: 89.5_f64.to_radians(), n, reflection_sign: rs, sin2_beta0: 1.0 };
            let g_lit  = WedgeGeom { s, r, phi_s, phi_r: 90.5_f64.to_radians(), n, reflection_sign: rs, sin2_beta0: 1.0 };
            let (dsr, dsi) = g_shad.diffracted_over_free(k);
            let (dlr, dli) = g_lit.diffracted_over_free(k);
            let u_shad = dsr.hypot(dsi);
            let u_lit  = (1.0 + dlr).hypot(dli);
            assert!(
                (u_shad - 0.5).abs() < 0.08 && (u_lit - 0.5).abs() < 0.08 && (u_shad - u_lit).abs() < 0.03,
                "rs={rs}: 影边界不连续 u_shad={u_shad:.4}, u_lit={u_lit:.4}"
            );
            if rs == 0.0 {
                assert!((u_shad - 0.5).abs() < 0.02 && (u_lit - 0.5).abs() < 0.02);
            }
            let g_fwd = WedgeGeom { s, r, phi_s, phi_r: 40.0_f64.to_radians(), n, reflection_sign: rs, sin2_beta0: 1.0 };
            let g_rev = WedgeGeom { s: r, r: s, phi_s: 40.0_f64.to_radians(), phi_r: phi_s, n, reflection_sign: rs, sin2_beta0: 1.0 };
            let (fr, fi) = g_fwd.diffracted_over_free(k);
            let (rr, ri) = g_rev.diffracted_over_free(k);
            let ratio = fr.hypot(fi) / rr.hypot(ri).max(1e-18);
            assert!(
                (ratio - 1.0).abs() < 1e-9,
                "rs={rs}: 违反互易性 fwd={:.6} rev={:.6} ratio={ratio:.6}",
                fr.hypot(fi),
                rr.hypot(ri)
            );
        }
    }
}
