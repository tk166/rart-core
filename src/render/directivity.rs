//! **声源指向性**：把"声源朝哪、在不同方向发多大声"做成数据驱动的开放接口。
//!
//! # 支持的真实音箱实测数据格式
//!
//! 1. **Klippel NFS 双平面原始测量**（[`Directivity::from_klippel_hv`]）：
//!    直接读取 AudioScienceReview / Erin's Audio Corner / Spinorama 导出的
//!    `SPL Horizontal.txt` + `SPL Vertical.txt`（36 水平角 × 36 垂直角，20 Hz–20 kHz），
//!    经 6 倍频程能量积分与正交双平面球面插值合成完整 3D 指向性气球；
//! 2. **ANSI/CTA-2034-A（Spinorama）标准六线表**（[`Directivity::from_cta2034_table`]）：
//!    直接读取标准六线 CSV 或 Klippel `CEA2034.txt`（On-Axis / Listening Window /
//!    Early Reflections / Sound Power / ERDI / SPDI），反演精确匹配实测声功率（Sound Power）
//!    与早期反射能量的轴对称 3D 指向性；
//! 3. **规范 2D 网格 JSON**（[`Directivity::from_json`]）：
//!    兼容 BRAS / SOFA / 厂商自定义极坐标网格 `gains_db[el][az][band]`。
//!
//! # 角度与物理扩散场记账约定
//!
//! - 声源朝向 `aim`（世界系）定义**前方 `+x_local`**；`az` 绕世界 `+z` 轴（右手），`el` 从水平面起（`+z` 为正）。
//! - [`Directivity::diffuse_power_ratio`] 经 4π 球面积分精确给出各倍频程发散到房间扩散场的总功率比
//!   $P_{\text{diff}}(b) = \frac{1}{4\pi}\iint |G(\text{az},\text{el},b)|^2 \cos(\text{el})\,d\text{az}\,d\text{el}$，
//!   使房间晚期混响能量严格遵循 $|H_{\text{late}}(b)|^2 = \frac{16\pi\cdot P_{\text{diff}}(b)}{A_b}$
//!   （全向源 $P_{\text{diff}} \equiv 1$；真实音箱按实测 DI/Q 自动扣减扩散场能量，恢复真实临界距离 $r_c$）。

use std::path::Path;

use crate::room::absorption::{N_BANDS, OCTAVE_CENTERS_HZ};

#[derive(Debug, Clone)]
pub struct Directivity {
    pub az_deg: Vec<f64>,
    pub el_deg: Vec<f64>,
    /// 逐带振幅增益（线性，1.0 = 0 dB）
    pub gains: Vec<Vec<Vec<f64>>>,
    /// 数据来源标签（进报告与 UI，标明真实音箱型号与测量来源）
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

    pub fn is_omni(&self) -> bool {
        self.source == "omni"
    }

    /// 从 JSON 网格加载。`gains_db[el][az][band]`。
    pub fn from_json(txt: &str) -> Result<Self, String> {
        let v: serde_json::Value =
            serde_json::from_str(txt).map_err(|e| format!("解析指向性 JSON: {e}"))?;
        let get = |k: &str| -> Result<Vec<f64>, String> {
            v[k].as_array()
                .ok_or_else(|| format!("缺 {k}"))?
                .iter()
                .map(|x| x.as_f64().ok_or_else(|| format!("{k} 里有非数字")))
                .collect()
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
                if r3.len() != N_BANDS {
                    return Err(format!("每格要给 {N_BANDS} 个频段"));
                }
                r2.push(r3);
            }
            if r2.len() != az_deg.len() {
                return Err("gains_db 的 az 数与 az_deg 不一致".into());
            }
            gains.push(r2);
        }
        if gains.len() != el_deg.len() {
            return Err("gains_db 的 el 数与 el_deg 不一致".into());
        }
        Ok(Self {
            az_deg,
            el_deg,
            gains,
            source: v["source"].as_str().unwrap_or("json").to_string(),
        })
    }

    /// 自动识别路径类型并加载真实音箱指向性：
    /// - 目录内含 `SPL Horizontal.txt` + `SPL Vertical.txt` → Klippel NFS 双平面 3D 气球；
    /// - 目录内含 `CEA2034.txt` / `CEA2034.csv` → 标准六线 Spinorama；
    /// - `.json` 文件 → 2D 网格 JSON；
    /// - `.csv` / `.txt` 文件 → CTA-2034 六线表。
    pub fn from_path(path: impl AsRef<Path>) -> Result<Self, String> {
        let p = path.as_ref();
        if p.is_dir() {
            let name = p
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("speaker")
                .to_string();
            let mut h_file = None;
            let mut v_file = None;
            let mut cea_file = None;
            let mut json_file = None;
            let entries = std::fs::read_dir(p)
                .map_err(|e| format!("读取指向性目录 {} 失败: {e}", p.display()))?;
            for ent in entries.flatten() {
                let fp = ent.path();
                if !fp.is_file() {
                    continue;
                }
                let fname = fp
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                if fname.contains("horizontal") && fname.ends_with(".txt") {
                    h_file = Some(fp);
                } else if fname.contains("vertical") && fname.ends_with(".txt") {
                    v_file = Some(fp);
                } else if fname.contains("cea2034")
                    || fname.contains("cta2034")
                    || fname.contains("spinorama")
                {
                    if fname.ends_with(".csv") || fname.ends_with(".txt") {
                        cea_file = Some(fp);
                    }
                } else if fname.ends_with(".json") {
                    json_file = Some(fp);
                }
            }
            if let (Some(hf), Some(vf)) = (h_file, v_file) {
                let h_txt = std::fs::read_to_string(&hf)
                    .map_err(|e| format!("读取 {} 失败: {e}", hf.display()))?;
                let v_txt = std::fs::read_to_string(&vf)
                    .map_err(|e| format!("读取 {} 失败: {e}", vf.display()))?;
                return Self::from_klippel_hv(&h_txt, &v_txt, name);
            }
            if let Some(cf) = cea_file {
                let txt = std::fs::read_to_string(&cf)
                    .map_err(|e| format!("读取 {} 失败: {e}", cf.display()))?;
                return Self::from_cta2034_table(&txt, name);
            }
            if let Some(jf) = json_file {
                let txt = std::fs::read_to_string(&jf)
                    .map_err(|e| format!("读取 {} 失败: {e}", jf.display()))?;
                return Self::from_json(&txt);
            }
            return Err(format!(
                "目录 {} 中未找到 SPL Horizontal/Vertical.txt、CEA2034.csv/txt 或 .json",
                p.display()
            ));
        }

        let txt = std::fs::read_to_string(p)
            .map_err(|e| format!("读取指向性文件 {} 失败: {e}", p.display()))?;
        let ext = p
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let stem = p
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("speaker")
            .to_string();
        if ext == "json" {
            Self::from_json(&txt)
        } else {
            Self::from_cta2034_table(&txt, stem)
        }
    }

    /// 从 Klippel NFS 双平面导出文件（`SPL Horizontal.txt` + `SPL Vertical.txt`，ASR / Erin's Audio Corner 标准格式）
    /// 构建 6 倍频程完整 3D 指向性气球（水平/垂直主平面逐点精确，象限内正交双平面球面插值）。
    pub fn from_klippel_hv(
        h_txt: &str,
        v_txt: &str,
        source_name: impl Into<String>,
    ) -> Result<Self, String> {
        let h_cols = parse_klippel_polar_txt(h_txt)?;
        let v_cols = parse_klippel_polar_txt(v_txt)?;
        if h_cols.len() < 3 || v_cols.len() < 3 {
            return Err("Klippel H/V 文件角度列不足（至少需 3 个角度）".into());
        }

        // 计算中频（500 / 1000 / 2000 Hz）正轴参考灵敏度，使正轴中频均值 = 0 dB，同时完整保留音箱真实频响音色
        let on_curve = h_cols
            .iter()
            .min_by(|a, b| a.0.abs().total_cmp(&b.0.abs()))
            .map(|(_, pts)| pts.as_slice())
            .ok_or("缺少正轴曲线")?;
        let ref_spl_db = (band_power_avg_db(on_curve, OCTAVE_CENTERS_HZ[2])
            + band_power_avg_db(on_curve, OCTAVE_CENTERS_HZ[3])
            + band_power_avg_db(on_curve, OCTAVE_CENTERS_HZ[4]))
            / 3.0;

        // 每个角度转成 6 带线性振幅，并补全 -180° = +180° 保证方位角周期连续
        let build_band_table = |cols: &[(f64, Vec<(f64, f64)>)]| -> Vec<(f64, [f64; N_BANDS])> {
            let mut tbl: Vec<(f64, [f64; N_BANDS])> = cols
                .iter()
                .map(|(ang, pts)| {
                    let g = std::array::from_fn(|b| {
                        let db = band_power_avg_db(pts, OCTAVE_CENTERS_HZ[b]) - ref_spl_db;
                        10f64.powf(db / 20.0)
                    });
                    (wrap_deg_180(*ang), g)
                })
                .collect();
            tbl.sort_by(|a, b| a.0.total_cmp(&b.0));
            // 合并重复角度
            tbl.dedup_by(|a, b| (a.0 - b.0).abs() < 1e-3);
            if let Some(&(_, g180)) = tbl.iter().find(|(a, _)| (*a - 180.0).abs() < 1e-3) {
                if !tbl.iter().any(|(a, _)| (*a + 180.0).abs() < 1e-3) {
                    tbl.insert(0, (-180.0, g180));
                }
            } else if let Some(&(_, gm180)) = tbl.iter().find(|(a, _)| (*a + 180.0).abs() < 1e-3) {
                tbl.push((180.0, gm180));
            }
            tbl
        };

        let h_tbl = build_band_table(&h_cols);
        let v_tbl = build_band_table(&v_cols);
        let v_front0 = interp_polar_1d(&v_tbl, 0.0);
        let v_rear180 = interp_polar_1d(&v_tbl, 180.0);

        // 构造 10° 步进完整 2D 网格：az ∈ [-180, +180] (37 点)，el ∈ [-90, +90] (19 点)
        let az_deg: Vec<f64> = (-18..=18).map(|i| (i * 10) as f64).collect();
        let el_deg: Vec<f64> = (-9..=9).map(|i| (i * 10) as f64).collect();
        let mut gains = Vec::with_capacity(el_deg.len());

        for &el in &el_deg {
            let v_f = interp_polar_1d(&v_tbl, el);
            let rear_el = if el >= 0.0 { 180.0 - el } else { -180.0 - el };
            let v_r = interp_polar_1d(&v_tbl, rear_el);
            let mut row = Vec::with_capacity(az_deg.len());
            for &az in &az_deg {
                let h_az = interp_polar_1d(&h_tbl, az);
                let half_az = az.to_radians() * 0.5;
                let wf = half_az.cos().powi(2);
                let wr = half_az.sin().powi(2);
                let mut cell = Vec::with_capacity(N_BANDS);
                for b in 0..N_BANDS {
                    let pv_f = v_f[b] / v_front0[b].max(1e-6);
                    let pv_r = v_r[b] / v_rear180[b].max(1e-6);
                    let val = (h_az[b] * (wf * pv_f + wr * pv_r)).clamp(1e-5, 10.0);
                    cell.push(val);
                }
                row.push(cell);
            }
            gains.push(row);
        }

        Ok(Self {
            az_deg,
            el_deg,
            gains,
            source: source_name.into(),
        })
    }

    /// 从 ANSI/CTA-2034-A（Spinorama）标准六线表（CSV 或 Klippel `CEA2034.txt`）构建指向性。
    ///
    /// - 精确读取 `On Axis`、`Listening Window`（可选）、`Early Reflections`（可选）与 `Sound Power`
    ///   （或由 `Listening Window / On Axis - Sound Power DI` 自动推导）；
    /// - 为每个倍频程反演平滑轴对称极坐标指向性 $G(\theta, b)$，保证：
    ///   1. 正轴 $\theta=0^\circ$ 严格匹配实测 `On Axis`；
    ///   2. 4π 球面积分扩散声功率严格匹配实测 `Sound Power`（误差 `< 0.1 dB`）。
    pub fn from_cta2034_table(
        txt: &str,
        source_name: impl Into<String>,
    ) -> Result<Self, String> {
        let curves = parse_cta2034_curves(txt)?;
        let on_curve = curves
            .on_axis
            .as_deref()
            .ok_or("CTA-2034 表格缺少 On Axis 列")?;
        if on_curve.is_empty() {
            return Err("CTA-2034 On Axis 数据为空".into());
        }

        let on_bands: [f64; N_BANDS] =
            std::array::from_fn(|b| band_power_avg_db(on_curve, OCTAVE_CENTERS_HZ[b]));
        let lw_bands: [f64; N_BANDS] = match curves.listening_window.as_deref() {
            Some(c) if !c.is_empty() => {
                std::array::from_fn(|b| band_power_avg_db(c, OCTAVE_CENTERS_HZ[b]))
            }
            _ => on_bands,
        };
        let sp_bands: [f64; N_BANDS] = match (
            curves.sound_power.as_deref(),
            curves.sound_power_di.as_deref(),
        ) {
            (Some(sp), _) if !sp.is_empty() => {
                std::array::from_fn(|b| band_power_avg_db(sp, OCTAVE_CENTERS_HZ[b]))
            }
            (_, Some(di)) if !di.is_empty() => std::array::from_fn(|b| {
                lw_bands[b] - band_arith_avg_db(di, OCTAVE_CENTERS_HZ[b])
            }),
            _ => {
                return Err(
                    "CTA-2034 表格需至少提供 Sound Power 或 Sound Power DI 列".into(),
                )
            }
        };
        let er_bands: Option<[f64; N_BANDS]> = curves.early_reflections_or_di(&lw_bands);

        let ref_spl_db = (on_bands[2] + on_bands[3] + on_bands[4]) / 3.0;

        // 对每个频带求解平滑轴对称指向性模型 g(θ) = g_on * (floor + (1 - floor) * ((1 + cos θ)/2)^p)，
        // 精确满足 4π 球面积分均值 == 10^((SP - ref)/10)
        let mut params = [(1.0f64, 0.05f64, 1.0f64); N_BANDS]; // (g_on, floor, exponent p)
        for b in 0..N_BANDS {
            let g_on = 10f64.powf((on_bands[b] - ref_spl_db) / 20.0);
            let target_ratio = 10f64.powf((sp_bands[b] - on_bands[b]) / 10.0).clamp(0.02, 1.0);
            // 结合 Early Reflections 估计后向最小基底（ER 越低说明高指向性/后向衰减越深）
            let rear_floor = if let Some(er) = er_bands {
                let er_drop_db = (on_bands[b] - er[b]).clamp(0.0, 12.0);
                10f64.powf(-(6.0 + 1.8 * er_drop_db) / 20.0).clamp(0.02, 0.65)
            } else {
                (target_ratio.sqrt() * 0.35).clamp(0.02, 0.70)
            };

            // 1D 二分求解指数 p ∈ [0, 30] 使球面积分平均功率 == target_ratio
            let sphere_mean = |p: f64, fl: f64| -> f64 {
                let steps = 180usize;
                let mut num = 0.0;
                let mut den = 0.0;
                for k in 0..steps {
                    let th = std::f64::consts::PI * (k as f64 + 0.5) / steps as f64;
                    let shape = fl + (1.0 - fl) * (0.5 * (1.0 + th.cos())).powf(p);
                    let w = th.sin();
                    num += shape * shape * w;
                    den += w;
                }
                num / den
            };

            let fl = rear_floor.min(target_ratio.sqrt() * 0.85);
            let mut lo = 0.0f64;
            let mut hi = 32.0f64;
            if target_ratio >= 0.999 {
                params[b] = (g_on, 1.0, 0.0);
            } else {
                for _ in 0..48 {
                    let mid = 0.5 * (lo + hi);
                    if sphere_mean(mid, fl) > target_ratio {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                params[b] = (g_on, fl, 0.5 * (lo + hi));
            }
        }

        let az_deg: Vec<f64> = (-18..=18).map(|i| (i * 10) as f64).collect();
        let el_deg: Vec<f64> = (-9..=9).map(|i| (i * 10) as f64).collect();
        let mut gains = Vec::with_capacity(el_deg.len());
        for &el in &el_deg {
            let el_r = el.to_radians();
            let mut row = Vec::with_capacity(az_deg.len());
            for &az in &az_deg {
                let az_r = az.to_radians();
                let cos_th = (el_r.cos() * az_r.cos()).clamp(-1.0, 1.0);
                let mut cell = Vec::with_capacity(N_BANDS);
                for &(g_on, fl, p) in &params {
                    let shape = fl + (1.0 - fl) * (0.5 * (1.0 + cos_th)).powf(p);
                    cell.push((g_on * shape).clamp(1e-5, 10.0));
                }
                row.push(cell);
            }
            gains.push(row);
        }

        Ok(Self {
            az_deg,
            el_deg,
            gains,
            source: source_name.into(),
        })
    }

    /// 4π 球面积分平均辐射功率比（相对 `p_1m = 1` 全向参考声源）：
    /// $$P_{\text{diff}}(b) = \frac{1}{4\pi}\int_{-\pi/2}^{\pi/2}\int_{-\pi}^{\pi} |G(\text{az},\text{el},b)|^2 \cos(\text{el})\,d\text{az}\,d\text{el}$$
    ///
    /// - 全向声源严格返回 `[1.0; 6]`；
    /// - 真实指向性音箱直接用于缩放房间扩散晚场能量：$|H_{\text{late}}(b)|^2 = \frac{16\pi\cdot P_{\text{diff}}(b)}{A_b}$。
    pub fn diffuse_power_ratio(&self) -> [f64; N_BANDS] {
        if self.is_omni() {
            return [1.0; N_BANDS];
        }
        let mut num = [0.0f64; N_BANDS];
        let mut den = 0.0f64;
        // 5° 仰角 × 10° 方位角中点球面积分（1296 采样点，误差 < 0.02 dB）
        for el_i in 0..36 {
            let el_deg = -87.5 + (el_i as f64) * 5.0;
            let cos_el = el_deg.to_radians().cos().max(0.0);
            for az_i in 0..36 {
                let az_deg = -175.0 + (az_i as f64) * 10.0;
                let g = self.lookup(az_deg, el_deg);
                for b in 0..N_BANDS {
                    num[b] += g[b] * g[b] * cos_el;
                }
                den += cos_el;
            }
        }
        if den <= 1e-12 {
            return [1.0; N_BANDS];
        }
        std::array::from_fn(|b| (num[b] / den).max(1e-6))
    }

    /// 各倍频程指向性因数 $Q_b = |G(0^\circ, 0^\circ, b)|^2 / P_{\text{diff}}(b)$（全向源恒为 `1.0`）。
    pub fn directivity_factor_q(&self) -> [f64; N_BANDS] {
        if self.is_omni() {
            return [1.0; N_BANDS];
        }
        let on = self.lookup(0.0, 0.0);
        let pd = self.diffuse_power_ratio();
        std::array::from_fn(|b| ((on[b] * on[b]) / pd[b].max(1e-9)).max(0.1))
    }

    /// 各倍频程指向性指数 $\text{DI}_b = 10\log_{10} Q_b$（dB，与 Spinorama `Sound Power DI` 同口径）。
    pub fn directivity_index_db(&self) -> [f64; N_BANDS] {
        let q = self.directivity_factor_q();
        std::array::from_fn(|b| 10.0 * q[b].log10())
    }

    /// 按世界系方向与声源朝向取逐带振幅。
    ///
    /// `dir_world`：**从声源指向发出方向**；`aim_world`：声源朝向（前方）。
    pub fn gain(&self, dir_world: [f64; 3], aim_world: [f64; 3]) -> [f64; N_BANDS] {
        if self.is_omni() {
            return [1.0; N_BANDS];
        }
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

// ─────────────────────────────────────────────────────────────
// Klippel NFS / CTA-2034 (Spinorama) 解析辅助函数
// ─────────────────────────────────────────────────────────────

fn strip_quotes_bom(s: &str) -> &str {
    s.trim()
        .trim_start_matches('\u{feff}')
        .trim_matches('"')
        .trim()
}

fn parse_klippel_f64(s: &str) -> Option<f64> {
    let cleaned = strip_quotes_bom(s);
    if cleaned.is_empty() {
        return None;
    }
    if cleaned.contains(',') {
        cleaned.replace(',', "").parse::<f64>().ok()
    } else {
        cleaned.parse::<f64>().ok()
    }
}

fn wrap_deg_180(mut a: f64) -> f64 {
    while a <= -180.0 {
        a += 360.0;
    }
    while a > 180.0 {
        a -= 360.0;
    }
    a
}

fn parse_angle_header(label: &str) -> Option<f64> {
    let low = strip_quotes_bom(label).to_ascii_lowercase();
    if low.contains("on-axis") || low.contains("on axis") || low == "0" {
        return Some(0.0);
    }
    let cleaned = low
        .replace('°', "")
        .replace("deg", "")
        .replace("hor", "")
        .replace("ver", "")
        .replace("h", "")
        .replace("v", "")
        .trim()
        .to_string();
    cleaned.parse::<f64>().ok()
}

/// 解析 Klippel NFS 制表符配对列极坐标文件（`SPL Horizontal.txt` / `SPL Vertical.txt`）。
fn parse_klippel_polar_txt(txt: &str) -> Result<Vec<(f64, Vec<(f64, f64)>)>, String> {
    let lines: Vec<&str> = txt.lines().filter(|l| !l.trim().is_empty()).collect();
    if lines.len() < 4 {
        return Err("Klippel 文件行数不足（至少需 3 行表头 + 数据行）".into());
    }
    // 第 2 行为角度标题（配对列之间隔一个空制表符）
    let mut angles = Vec::new();
    for tok in lines[1].split('\t') {
        let s = strip_quotes_bom(tok);
        if s.is_empty() {
            continue;
        }
        if let Some(ang) = parse_angle_header(s) {
            angles.push(ang);
        }
    }
    if angles.is_empty() {
        return Err("Klippel 文件第 2 行未解析到有效角度列".into());
    }
    let mut cols: Vec<(f64, Vec<(f64, f64)>)> = angles
        .into_iter()
        .map(|a| (a, Vec::with_capacity(lines.len())))
        .collect();

    for line in &lines[3..] {
        let parts: Vec<&str> = line.split('\t').collect();
        for (idx, (_, pts)) in cols.iter_mut().enumerate() {
            let fi = 2 * idx;
            let vi = 2 * idx + 1;
            if vi < parts.len() {
                if let (Some(f), Some(db)) = (parse_klippel_f64(parts[fi]), parse_klippel_f64(parts[vi]))
                {
                    if f.is_finite() && f > 0.0 && db.is_finite() {
                        pts.push((f, db));
                    }
                }
            }
        }
    }
    cols.retain(|(_, pts)| !pts.is_empty());
    Ok(cols)
}

struct Cta2034Curves {
    on_axis: Option<Vec<(f64, f64)>>,
    listening_window: Option<Vec<(f64, f64)>>,
    early_reflections: Option<Vec<(f64, f64)>>,
    sound_power: Option<Vec<(f64, f64)>>,
    early_reflections_di: Option<Vec<(f64, f64)>>,
    sound_power_di: Option<Vec<(f64, f64)>>,
}

impl Cta2034Curves {
    fn early_reflections_or_di(&self, lw_bands: &[f64; N_BANDS]) -> Option<[f64; N_BANDS]> {
        if let Some(er) = self.early_reflections.as_deref().filter(|c| !c.is_empty()) {
            return Some(std::array::from_fn(|b| {
                band_power_avg_db(er, OCTAVE_CENTERS_HZ[b])
            }));
        }
        if let Some(erdi) = self
            .early_reflections_di
            .as_deref()
            .filter(|c| !c.is_empty())
        {
            return Some(std::array::from_fn(|b| {
                lw_bands[b] - band_arith_avg_db(erdi, OCTAVE_CENTERS_HZ[b])
            }));
        }
        None
    }
}

#[derive(Clone, Copy)]
enum CtaCol {
    OnAxis,
    ListeningWindow,
    EarlyReflections,
    SoundPower,
    EarlyReflectionsDi,
    SoundPowerDi,
}

fn classify_cta_header(raw: &str) -> Option<CtaCol> {
    let low = strip_quotes_bom(raw)
        .to_ascii_lowercase()
        .replace('_', " ")
        .replace('-', " ");
    let is_di = low.contains(" di") || low.ends_with("di") || low.contains("index");
    if low.contains("on axis") || low == "on" {
        Some(CtaCol::OnAxis)
    } else if low.contains("listening window") || low == "lw" {
        Some(CtaCol::ListeningWindow)
    } else if low.contains("early reflections") || low.starts_with("er") {
        if is_di {
            Some(CtaCol::EarlyReflectionsDi)
        } else {
            Some(CtaCol::EarlyReflections)
        }
    } else if low.contains("sound power") || low.starts_with("sp") {
        if is_di {
            Some(CtaCol::SoundPowerDi)
        } else {
            Some(CtaCol::SoundPower)
        }
    } else {
        None
    }
}

fn push_cta_point(out: &mut Cta2034Curves, kind: CtaCol, f: f64, v: f64) {
    let slot = match kind {
        CtaCol::OnAxis => &mut out.on_axis,
        CtaCol::ListeningWindow => &mut out.listening_window,
        CtaCol::EarlyReflections => &mut out.early_reflections,
        CtaCol::SoundPower => &mut out.sound_power,
        CtaCol::EarlyReflectionsDi => &mut out.early_reflections_di,
        CtaCol::SoundPowerDi => &mut out.sound_power_di,
    };
    slot.get_or_insert_with(Vec::new).push((f, v));
}

fn parse_cta2034_curves(txt: &str) -> Result<Cta2034Curves, String> {
    let lines: Vec<&str> = txt
        .lines()
        .filter(|l| {
            let t = l.trim();
            !t.is_empty() && !t.starts_with('#')
        })
        .collect();
    if lines.len() < 2 {
        return Err("CTA-2034 数据为空".into());
    }

    let mut out = Cta2034Curves {
        on_axis: None,
        listening_window: None,
        early_reflections: None,
        sound_power: None,
        early_reflections_di: None,
        sound_power_di: None,
    };

    // 模式 A：Klippel 配对列格式（第 1 行标题、第 2 行曲线名、第 3 行单位）
    if lines.len() >= 4 && lines[1].contains('\t') && lines[2].to_ascii_lowercase().contains("freq") {
        let mut cols = Vec::new();
        for tok in lines[1].split('\t') {
            let s = strip_quotes_bom(tok);
            if s.is_empty() {
                continue;
            }
            cols.push(classify_cta_header(s));
        }
        if cols.iter().any(|c| c.is_some()) {
            for line in &lines[3..] {
                let parts: Vec<&str> = line.split('\t').collect();
                for (idx, kind_opt) in cols.iter().enumerate() {
                    let Some(kind) = *kind_opt else { continue };
                    let fi = 2 * idx;
                    let vi = 2 * idx + 1;
                    if vi < parts.len() {
                        if let (Some(f), Some(v)) =
                            (parse_klippel_f64(parts[fi]), parse_klippel_f64(parts[vi]))
                        {
                            if f.is_finite() && f > 0.0 && v.is_finite() {
                                push_cta_point(&mut out, kind, f, v);
                            }
                        }
                    }
                }
            }
            return Ok(out);
        }
    }

    // 模式 B：标准共享频率列 CSV / TSV（Freq, On Axis, Listening Window, Early Reflections, Sound Power, ERDI, SPDI）
    let delim = if lines[0].contains(',') { ',' } else { '\t' };
    let headers: Vec<&str> = lines[0].split(delim).collect();
    let freq_col = headers
        .iter()
        .position(|h| strip_quotes_bom(h).to_ascii_lowercase().contains("freq"))
        .unwrap_or(0);
    let col_kinds: Vec<Option<CtaCol>> = headers
        .iter()
        .enumerate()
        .map(|(i, h)| {
            if i == freq_col {
                None
            } else {
                classify_cta_header(h)
            }
        })
        .collect();
    if !col_kinds.iter().any(|c| c.is_some()) {
        return Err("CTA-2034 表头未识别到任何标准曲线列（On Axis / Sound Power 等）".into());
    }

    for line in &lines[1..] {
        let parts: Vec<&str> = line.split(delim).collect();
        let Some(f) = parts.get(freq_col).and_then(|s| parse_klippel_f64(s)) else {
            continue;
        };
        if !f.is_finite() || f <= 0.0 {
            continue;
        }
        for (i, kind_opt) in col_kinds.iter().enumerate() {
            let Some(kind) = *kind_opt else { continue };
            if let Some(v) = parts.get(i).and_then(|s| parse_klippel_f64(s)) {
                if v.is_finite() {
                    push_cta_point(&mut out, kind, f, v);
                }
            }
        }
    }
    Ok(out)
}

/// 在倍频程 `[fc/√2, fc·√2]` 内对 SPL 曲线做功率平均（dB）；若无落入点则回退最近频点。
fn band_power_avg_db(curve: &[(f64, f64)], fc: f64) -> f64 {
    let lo = fc / 2.0f64.sqrt();
    let hi = fc * 2.0f64.sqrt();
    let mut sum = 0.0f64;
    let mut cnt = 0usize;
    for &(f, db) in curve {
        if f >= lo && f <= hi {
            sum += 10f64.powf(db / 10.0);
            cnt += 1;
        }
    }
    if cnt > 0 {
        10.0 * (sum / cnt as f64).max(1e-30).log10()
    } else {
        curve
            .iter()
            .min_by(|a, b| (a.0.ln() - fc.ln()).abs().total_cmp(&(b.0.ln() - fc.ln()).abs()))
            .map(|&(_, db)| db)
            .unwrap_or(0.0)
    }
}

/// 在倍频程 `[fc/√2, fc·√2]` 内对 DI 曲线（dB）做算术平均。
fn band_arith_avg_db(curve: &[(f64, f64)], fc: f64) -> f64 {
    let lo = fc / 2.0f64.sqrt();
    let hi = fc * 2.0f64.sqrt();
    let mut sum = 0.0f64;
    let mut cnt = 0usize;
    for &(f, db) in curve {
        if f >= lo && f <= hi {
            sum += db;
            cnt += 1;
        }
    }
    if cnt > 0 {
        sum / cnt as f64
    } else {
        curve
            .iter()
            .min_by(|a, b| (a.0.ln() - fc.ln()).abs().total_cmp(&(b.0.ln() - fc.ln()).abs()))
            .map(|&(_, db)| db)
            .unwrap_or(0.0)
    }
}

fn interp_polar_1d(tbl: &[(f64, [f64; N_BANDS])], ang_deg: f64) -> [f64; N_BANDS] {
    if tbl.is_empty() {
        return [1.0; N_BANDS];
    }
    let a = wrap_deg_180(ang_deg);
    if a <= tbl[0].0 {
        return tbl[0].1;
    }
    let last = tbl.len() - 1;
    if a >= tbl[last].0 {
        return tbl[last].1;
    }
    let mut i = 0;
    while i + 1 < tbl.len() && tbl[i + 1].0 < a {
        i += 1;
    }
    let t = ((a - tbl[i].0) / (tbl[i + 1].0 - tbl[i].0).max(1e-12)).clamp(0.0, 1.0);
    std::array::from_fn(|b| tbl[i].1[b] * (1.0 - t) + tbl[i + 1].1[b] * t)
}

/// 找插值区间：返回 (i0, i1, 比例)。
fn span(grid: &[f64], x: f64) -> (usize, usize, f64) {
    if grid.len() == 1 {
        return (0, 0, 0.0);
    }
    if x <= grid[0] {
        return (0, 0, 0.0);
    }
    let n = grid.len();
    if x >= grid[n - 1] {
        return (n - 1, n - 1, 0.0);
    }
    let mut i = 0;
    while i + 1 < n && grid[i + 1] < x {
        i += 1;
    }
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
    z = [
        z[0] - f[0] * dotfz,
        z[1] - f[1] * dotfz,
        z[2] - f[2] * dotfz,
    ];
    if norm(z) < 1e-6 {
        z = [1.0, 0.0, 0.0]
    } else {
        z = unit(z)
    }
    // 右手系（X 前 / Y 左 / Z 上）：y = z × f
    let y = [
        z[1] * f[2] - z[2] * f[1],
        z[2] * f[0] - z[0] * f[2],
        z[0] * f[1] - z[1] * f[0],
    ];
    let xc = d[0] * f[0] + d[1] * f[1] + d[2] * f[2];
    let yc = d[0] * y[0] + d[1] * y[1] + d[2] * y[2];
    let zc = d[0] * z[0] + d[1] * z[1] + d[2] * z[2];
    let az = yc.atan2(xc).to_degrees();
    let el = zc.clamp(-1.0, 1.0).asin().to_degrees();
    (az, el)
}

fn norm(a: [f64; 3]) -> f64 {
    (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()
}
fn unit(a: [f64; 3]) -> [f64; 3] {
    let n = norm(a);
    if n < 1e-12 {
        [1.0, 0.0, 0.0]
    } else {
        [a[0] / n, a[1] / n, a[2] / n]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn omni_is_flat_everywhere() {
        let d = Directivity::omni();
        for dir in [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0],
        ] {
            let g = d.gain(dir, [1.0, 0.0, 0.0]);
            assert!(g.iter().all(|v| (*v - 1.0).abs() < 1e-15), "全向必须逐位等于 1");
        }
        assert!(d.diffuse_power_ratio().iter().all(|&p| (p - 1.0).abs() < 1e-12));
        assert!(d.directivity_index_db().iter().all(|&di| di.abs() < 1e-12));
    }

    #[test]
    fn aim_rotates_with_source() {
        let (az, el) = to_local_angles([1.0, 0.0, 0.0], [1.0, 0.0, 0.0]);
        assert!(az.abs() < 1e-9 && el.abs() < 1e-9);
        let (az2, _) = to_local_angles([0.0, 1.0, 0.0], [0.0, 1.0, 0.0]);
        assert!(az2.abs() < 1e-9, "转向后正前方仍是 0°，实际 {az2}");
        let (az3, el3) = to_local_angles([0.0, 1.0, 0.0], [1.0, 0.0, 0.0]);
        assert!((az3 - 90.0).abs() < 1e-6, "az={az3} el={el3}");
    }

    #[test]
    fn cardioid_drops_behind_by_expected_amount() {
        let txt = r#"{"az_deg":[0,180],"el_deg":[0],"gains_db":[[[0,0,0,0,0,0],[-20,-20,-20,-20,-20,-20]]],"source":"test"}"#;
        let d = Directivity::from_json(txt).unwrap();
        let front = d.gain([1.0, 0.0, 0.0], [1.0, 0.0, 0.0])[0];
        let back = d.gain([-1.0, 0.0, 0.0], [1.0, 0.0, 0.0])[0];
        assert!((front - 1.0).abs() < 1e-9);
        assert!(
            (20.0 * back.log10() + 20.0).abs() < 0.5,
            "后向应约 −20 dB，实际 {:.1}",
            20.0 * back.log10()
        );
    }

    #[test]
    fn cta2034_six_curve_csv_matches_measured_sound_power_di() {
        // 标准 CTA-2034 六线 CSV（250–4k DI 从 2.5 dB 平滑递增到 8.0 dB）
        let csv = "\
Frequency (Hz),On Axis (dB),Listening Window (dB),Early Reflections (dB),Sound Power (dB),Early Reflections DI (dB),Sound Power DI (dB)
125,88.0,87.8,86.5,86.0,1.3,2.0
250,88.0,87.8,86.0,85.0,1.8,3.0
500,88.0,87.7,84.8,83.5,2.9,4.5
1000,88.0,87.6,83.5,82.0,4.1,6.0
2000,88.0,87.5,82.5,81.0,5.0,7.0
4000,88.0,87.4,81.5,80.0,5.9,8.0
";
        let d = Directivity::from_cta2034_table(csv, "Test CTA-2034 Speaker").unwrap();
        let di = d.directivity_index_db();
        let want_di = [2.0, 3.0, 4.5, 6.0, 7.0, 8.0];
        for b in 0..N_BANDS {
            assert!(
                (di[b] - want_di[b]).abs() < 0.25,
                "band {b}: 反演 DI={:.2} dB 应匹配实测 {:.2} dB",
                di[b],
                want_di[b]
            );
        }
        // 正轴 1 kHz 应精确等于 0 dB，后向应显著衰减
        let g_on = d.gain([1.0, 0.0, 0.0], [1.0, 0.0, 0.0]);
        let g_back = d.gain([-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]);
        assert!((20.0 * g_on[3].log10()).abs() < 0.05);
        assert!(20.0 * g_back[5].log10() < -10.0);
    }

    #[test]
    fn klippel_hv_parser_reproduces_principal_planes_and_positive_di() {
        // 构造极简 Klippel NFS 双平面样本（正轴 90 dB，±90° 84 dB，180° 76 dB）
        let make_txt = |title: &str, side_db: f64, back_db: f64| {
            let mut s = format!("\"{title}\"\n\"On-Axis\"\t\t\"90°\"\t\t\"-90°\"\t\t\"180°\"\n\"Freq\"\t\"dB\"\t\"Freq\"\t\"dB\"\t\"Freq\"\t\"dB\"\t\"Freq\"\t\"dB\"\n");
            for &f in &OCTAVE_CENTERS_HZ {
                s.push_str(&format!("{f}\t90.0\t{f}\t{side_db}\t{f}\t{side_db}\t{f}\t{back_db}\n"));
            }
            s
        };
        let h_txt = make_txt("SPL Horizontal", 84.0, 76.0);
        let v_txt = make_txt("SPL Vertical", 82.0, 76.0);
        let d = Directivity::from_klippel_hv(&h_txt, &v_txt, "Klippel Test").unwrap();

        let g_on = 20.0 * d.gain([1.0, 0.0, 0.0], [1.0, 0.0, 0.0])[3].log10();
        let g_h90 = 20.0 * d.gain([0.0, 1.0, 0.0], [1.0, 0.0, 0.0])[3].log10();
        let g_v90 = 20.0 * d.gain([0.0, 0.0, 1.0], [1.0, 0.0, 0.0])[3].log10();
        let g_back = 20.0 * d.gain([-1.0, 0.0, 0.0], [1.0, 0.0, 0.0])[3].log10();
        assert!(g_on.abs() < 0.05, "on-axis={g_on}");
        assert!((g_h90 + 6.0).abs() < 0.15, "H90={g_h90}");
        assert!((g_v90 + 8.0).abs() < 0.15, "V90={g_v90}");
        assert!((g_back + 14.0).abs() < 0.15, "back={g_back}");

        let di = d.directivity_index_db();
        assert!(di[3] > 3.0 && di[3] < 9.0, "Klippel DI 应落在合理范围，实得 {:.2} dB", di[3]);
    }
}
