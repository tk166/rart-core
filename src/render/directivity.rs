//! **声源指向性**：把"声源朝哪、在不同方向发多大声"做成数据驱动的接口。
//!
//! # 为什么必须有（`[实测]` 依据）
//!
//! BRAS RS4 实测里**反射比直达强 1.1~2.8 dB**。在"全向源 + 镜面反射"下这不可能
//! （镜面路径 7.60 m vs 直达 3.80 m ⇒ 必然 −6 dB 量级）。
//! 原因：Genelec 8020c 被**瞄准反射板**（−150°/−135°/−120°），麦克风在离轴方向。
//! ⇒ 不做指向性，这类场景的电平**永远对不上**（差 7.9 / 7.0 / 1.5 dB）。
//!
//! # 接口约定（数据与算法分离）
//!
//! 本模块只管"给定方向 → 逐带振幅增益"，不绑定任何厂商格式。
//! 数据源可以是：BRAS 的指向性测量、SOFA（AES69）、厂商极坐标表、或实测标定表。
//! 统一先转成下面的 [`Directivity::from_json`] 网格格式。
//!
//! ```json
//! {
//!   "az_deg": [-180, -90, 0, 90, 180],
//!   "el_deg": [-90, 0, 90],
//!   "gains_db": [[[0,0,0,0,0], ...], ...]   // [el][az][band]，dB（0 = 1.0）
//! }
//! ```
//!
//! # 角度约定
//!
//! 声源朝向 `aim`（世界系）定义**前方 +x_local**；
//! `az` 绕世界 +z 轴（右手），`el` 从水平面起（+z 为正）。

use crate::room::absorption::N_BANDS;

#[derive(Debug, Clone)]
pub struct Directivity {
    pub az_deg: Vec<f64>,
    pub el_deg: Vec<f64>,
    /// 逐带振幅增益（线性，1.0 = 0 dB）
    pub gains: Vec<Vec<Vec<f64>>>,
    /// 数据来源标签（进报告，防止"这是哪来的曲线"说不清）
    pub source: String,
}

impl Directivity {
    /// 全向：所有方向 1.0。用它可**逐位复现**没有指向性时的结果（回归安全）。
    pub fn omni() -> Self {
        Self {
            az_deg: vec![-180.0, 180.0],
            el_deg: vec![-90.0, 90.0],
            gains: vec![vec![vec![1.0; N_BANDS]; 2]; 2],
            source: "omni".into(),
        }
    }

    pub fn is_omni(&self) -> bool { self.source == "omni" }

    /// 从 JSON 网格加载。`gains_db[el][az][band]`。
    pub fn from_json(txt: &str) -> Result<Self, String> {
        let v: serde_json::Value = serde_json::from_str(txt).map_err(|e| format!("解析指向性 JSON: {e}"))?;
        let get = |k: &str| -> Result<Vec<f64>, String> {
            v[k].as_array().ok_or_else(|| format!("缺 {k}"))?
                .iter().map(|x| x.as_f64().ok_or_else(|| format!("{k} 里有非数字"))).collect()
        };
        let az_deg = get("az_deg")?;
        let el_deg = get("el_deg")?;
        let g = v["gains_db"].as_array().ok_or("缺 gains_db")?;
        let mut gains = Vec::with_capacity(g.len());
        for row in g {
            let azs = row.as_array().ok_or("gains_db 维度不对")?;
            let mut r2 = Vec::with_capacity(azs.len());
            for b in azs {
                let band = b.as_array().ok_or("gains_db 维度不对")?;
                let mut r3 = Vec::with_capacity(band.len());
                for x in band {
                    let db = x.as_f64().ok_or("gains_db 里有非数字")?;
                    r3.push(10f64.powf(db / 20.0));
                }
                if r3.len() != N_BANDS { return Err(format!("每格要给 {N_BANDS} 个频段")) }
                r2.push(r3);
            }
            if r2.len() != az_deg.len() { return Err("gains_db 的 az 数与 az_deg 不一致".into()) }
            gains.push(r2);
        }
        if gains.len() != el_deg.len() { return Err("gains_db 的 el 数与 el_deg 不一致".into()) }
        Ok(Self { az_deg, el_deg, gains, source: v["source"].as_str().unwrap_or("json").to_string() })
    }

    /// 按世界系方向与声源朝向取逐带振幅。
    ///
    /// `dir_world`：**从声源指向发出方向**；`aim_world`：声源朝向（前方）。
    pub fn gain(&self, dir_world: [f64; 3], aim_world: [f64; 3]) -> [f64; N_BANDS] {
        if self.is_omni() { return [1.0; N_BANDS] }
        let (az, el) = to_local_angles(dir_world, aim_world);
        self.lookup(az, el)
    }

    /// 双线性插值（角度做 clamp，不环绕外的越界）。
    pub fn lookup(&self, az: f64, el: f64) -> [f64; N_BANDS] {
        let (i0, i1, t) = span(&self.az_deg, az);
        let (j0, j1, u) = span(&self.el_deg, el);
        let mut out = [1.0f64; N_BANDS];
        for b in 0..N_BANDS {
            let g = |j: usize, i: usize| self.gains[j][i][b];
            let a = g(j0, i0) * (1.0 - t) + g(j0, i1) * t;
            let c = g(j1, i0) * (1.0 - t) + g(j1, i1) * t;
            out[b] = a * (1.0 - u) + c * u;
        }
        out
    }
}

/// 找插值区间：返回 (i0, i1, 比例)。
fn span(grid: &[f64], x: f64) -> (usize, usize, f64) {
    if grid.len() == 1 { return (0, 0, 0.0) }
    if x <= grid[0] { return (0, 0, 0.0) }
    let n = grid.len();
    if x >= grid[n - 1] { return (n - 1, n - 1, 0.0) }
    let mut i = 0;
    while i + 1 < n && grid[i + 1] < x { i += 1 }
    let t = ((x - grid[i]) / (grid[i + 1] - grid[i]).max(1e-12)).clamp(0.0, 1.0);
    (i, i + 1, t)
}

/// 世界系方向 → 声源局部 (az, el)（度）。局部 x = 声源朝向。
pub fn to_local_angles(dir_world: [f64; 3], aim_world: [f64; 3]) -> (f64, f64) {
    let f = unit(aim_world);
    let d = unit(dir_world);
    // 局部 z：世界 +z 去掉沿 f 的分量
    let mut z = [0.0, 0.0, 1.0];
    let dotfz = f[2];
    z = [z[0] - f[0] * dotfz, z[1] - f[1] * dotfz, z[2] - f[2] * dotfz];
    if norm(z) < 1e-6 { z = [1.0, 0.0, 0.0] } else { z = unit(z) }
    // 右手系（X 前 / Y 左 / Z 上）：y = z × f
    let y = [z[1] * f[2] - z[2] * f[1], z[2] * f[0] - z[0] * f[2], z[0] * f[1] - z[1] * f[0]];
    let xc = d[0] * f[0] + d[1] * f[1] + d[2] * f[2];
    let yc = d[0] * y[0] + d[1] * y[1] + d[2] * y[2];
    let zc = d[0] * z[0] + d[1] * z[1] + d[2] * z[2];
    let az = yc.atan2(xc).to_degrees();
    let el = zc.clamp(-1.0, 1.0).asin().to_degrees();
    (az, el)
}

fn norm(a: [f64; 3]) -> f64 { (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt() }
fn unit(a: [f64; 3]) -> [f64; 3] {
    let n = norm(a);
    if n < 1e-12 { [1.0, 0.0, 0.0] } else { [a[0] / n, a[1] / n, a[2] / n] }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn omni_is_flat_everywhere() {
        let d = Directivity::omni();
        for dir in [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]] {
            let g = d.gain(dir, [1.0, 0.0, 0.0]);
            assert!(g.iter().all(|v| (*v - 1.0).abs() < 1e-15), "全向必须逐位等于 1");
        }
    }

    #[test]
    fn aim_rotates_with_source() {
        // 朝向 +x 时，+x 方向是 0°；朝向 +y 时，+y 方向是 0°
        let (az, el) = to_local_angles([1.0, 0.0, 0.0], [1.0, 0.0, 0.0]);
        assert!(az.abs() < 1e-9 && el.abs() < 1e-9);
        let (az2, _) = to_local_angles([0.0, 1.0, 0.0], [0.0, 1.0, 0.0]);
        assert!(az2.abs() < 1e-9, "转向后正前方仍是 0°，实际 {az2}");
        // 朝 +x 看时，+y（左侧）在 +90°（右手系 X 前 / Y 左 / Z 上，az = atan2(y_local, x_local)）
        let (az3, el3) = to_local_angles([0.0, 1.0, 0.0], [1.0, 0.0, 0.0]);
        assert!((az3 - 90.0).abs() < 1e-6, "az={az3} el={el3}");
    }

    #[test]
    fn cardioid_drops_behind_by_expected_amount() {
        // 前向 0 dB、后向 −20 dB 的两点网格
        let txt = r#"{"az_deg":[0,180],"el_deg":[0],"gains_db":[[[0,0,0,0,0,0],[-20,-20,-20,-20,-20,-20]]],"source":"test"}"#;
        let d = Directivity::from_json(txt).unwrap();
        let front = d.gain([1.0, 0.0, 0.0], [1.0, 0.0, 0.0])[0];
        let back = d.gain([-1.0, 0.0, 0.0], [1.0, 0.0, 0.0])[0];
        println!("front={front:.3} back={back:.4}");
        assert!((front - 1.0).abs() < 1e-9);
        assert!((20.0 * back.log10() + 20.0).abs() < 0.5, "后向应约 −20 dB，实际 {:.1}", 20.0 * back.log10());
    }
}
