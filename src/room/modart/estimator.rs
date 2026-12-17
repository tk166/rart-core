//! T60 估计量的**统一接口**：一次准备中间结果，多种方法同时算、最后挑。
//!
//! # 为什么要这层
//!
//! 同一个反射核 `A` 与同一组整数延迟 `m`，可以喂给几种完全不同的估计量：
//!
//! | 方法 | 依赖 | 成本 | 现在的用处 |
//! |---|---|---|---|
//! | `Perron` | 只要 `A` | 秒级 | 快速筛查，但**极值统计量**、对采样敏感（§19.3）|
//! | `Edc` | `A` + 延迟线（SSM）| 十几秒 | **能量口径**，与实测 T20/T30 同口径 |
//! | `Poles` | `A` + 延迟线 + 特征值 | 分钟~小时 | 出声（残差/模态）才需要 |
//!
//! 前两者共享同一个 `SSM`（`build_ssm` 是大头），所以接口设计成
//! **「先 `prepare`，再对每个方法分别 `run`」**，烘焙界面可以多选、
//! 复用中间结果并排比较，最后挑一个口径收工。
//!
//! 判据（`EVAL03 §20`）：`Edc` 在 0.15 点/m² 与 1.2 点/m² 两种采样下，
//! T30 差应 < 5%；`Perron` 目前是 10~20% 且非单调 ⇒ 不进最终结论。

use std::collections::BTreeMap;

use crate::modart::edc::{self, EdcResult, Recursion};
use crate::modart::ssm::{self, StateSpace};
use crate::bundle::Csr;

/// 可选的估计量。命令行按名字多选（`--methods perron,edc`）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Method {
    /// kernel 的 Perron 根 × 平均自由程（秒级，极值统计量）
    Perron,
    /// 时域递推 → EDC → ISO 3382 拟合（能量口径）
    Edc,
}

impl Method {
    pub fn name(&self) -> &'static str {
        match self { Method::Perron => "perron", Method::Edc => "edc" }
    }
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "perron" => Some(Method::Perron),
            "edc" => Some(Method::Edc),
            _ => None,
        }
    }
    /// 是否需要延迟线（`build_ssm`）。不需要就不会白建 92 万阶矩阵。
    pub fn needs_ssm(&self) -> bool { matches!(self, Method::Edc) }
}

/// 一次估计的全部输入（可被多个方法复用）。
pub struct Prepared {
    /// 反射核 `A`（路径 × 路径）
    pub kernel: Csr,
    /// 每条路径的整数延迟
    pub delays: Vec<u32>,
    /// 每条路径的 etendue（注入权重）
    pub etendues: Vec<f64>,
    /// 平均自由程（米）—— `Perron` 换算成时间用
    pub mean_free_path: f64,
    /// 递推参数
    pub rec: Recursion,
    ssm: Option<StateSpace>,
}

impl Prepared {
    pub fn new(kernel: Csr, delays: Vec<u32>, etendues: Vec<f64>,
               mean_free_path: f64, rec: Recursion) -> Self {
        Self { kernel, delays, etendues, mean_free_path, rec, ssm: None }
    }

    /// 按需建 SSM（多个方法共享，只建一次）。
    pub fn ensure_ssm(&mut self) -> crate::Result<&StateSpace> {
        if self.ssm.is_none() {
            self.ssm = Some(ssm::build_ssm(&self.kernel, &self.delays)?);
        }
        Ok(self.ssm.as_ref().unwrap())
    }
}

/// 单个方法的结果。
#[derive(Debug, Clone)]
pub struct MethodResult {
    pub method: Method,
    /// 主估计量（秒）。`Perron` = 单指数衰减率；`Edc` = T30
    pub t60: Option<f64>,
    /// EDC 的 T20（只有 `Edc` 有）
    pub t20: Option<f64>,
    /// 拟合残差（dB RMS），用来判「是不是单指数」
    pub fit_rms_db: Option<f64>,
    /// 附加信息（样本数、λ 等）
    pub note: String,
    /// 完整 EDC（只有 `Edc` 有；界面可以画曲线）
    pub energy: Option<Vec<f64>>,
    pub edc: Option<EdcResult>,
}

/// 对一个方法跑一次（中间结果共用）。
pub fn run(prep: &mut Prepared, method: Method) -> crate::Result<MethodResult> {
    match method {
        Method::Perron => {
            let lam = perron(&prep.kernel);
            let step = prep.mean_free_path / crate::phys::analytic::SPEED_OF_SOUND;
            let t60 = if lam > 0.0 && lam < 1.0 {
                Some(-6.0 * std::f64::consts::LN_10 / (lam.ln() / step))
            } else { None };
            Ok(MethodResult {
                method, t60, t20: None, fit_rms_db: None,
                note: format!("λ₁ = {lam:.6}（每弹跳损耗 {:+.3} dB）",
                             -10.0 * lam.log10()),
                energy: None, edc: None,
            })
        }
        Method::Edc => {
            let rec = prep.rec;
            let weights = prep.etendues.clone();
            let ssm = prep.ensure_ssm()?;
            let dec = edc::energy_decay2(ssm, &weights, rec);
            let e = dec.energy.clone();
            let r = edc::fit_edc_checked(&e, rec.fs, rec.min_record_ratio);
            Ok(MethodResult {
                method, t60: r.t30, t20: r.t20,
                fit_rms_db: Some(r.t30_rms_db),
                note: format!(
                    "T30 用了 {} 个样本，残差 {:.2} dB RMS；有效反射 {:.0} 次/秒（理想混合 = c/(4V/S)）",
                    r.t30_samples, r.t30_rms_db, dec.passes_per_s),
                energy: Some(e), edc: Some(r),
            })
        }
    }
}

/// 一次性跑多个方法，返回按方法名索引的结果表。
pub fn run_all(prep: &mut Prepared, methods: &[Method]) -> crate::Result<BTreeMap<&'static str, MethodResult>> {
    let mut out = BTreeMap::new();
    for &m in methods {
        out.insert(m.name(), run(prep, m)?);
    }
    Ok(out)
}

/// kernel 的 Perron 根（幂迭代；非负矩阵主特征值必为实正）。
pub fn perron(a: &Csr) -> f64 {
    let n = a.cols;
    if n == 0 { return 0.0 }
    let mut v = vec![1.0 / n as f64; n];
    let mut w = vec![0.0f64; n];
    let mut lam = 0.0;
    for _ in 0..4000 {
        w.iter_mut().for_each(|x| *x = 0.0);
        for r in 0..a.rows {
            let (s, t) = (a.indptr[r] as usize, a.indptr[r + 1] as usize);
            let mut acc = 0.0;
            for k in s..t { acc += a.data[k] as f64 * v[a.indices[k] as usize] }
            w[r] = acc;
        }
        let norm: f64 = w.iter().map(|x| x.abs()).sum();
        if norm == 0.0 { return 0.0 }
        for k in 0..n { v[k] = w[k] / norm }
        if (lam - norm).abs() < 1e-13 * norm && lam > 0.0 { return norm }
        lam = norm;
    }
    lam
}
