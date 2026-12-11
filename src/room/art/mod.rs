//! 声学辐射度传递（ART）：形状因子积分 → 反射核 `A`。
//!
//! # 数学结构（PLAN05 §2.1）
//!
//! ```text
//! s(z) = A·T_a(z)·s(z) + B(z)·x(z)     ← 状态方程
//! y(z) = C(z)·s(z) + D(z)·x(z)         ← 输出方程
//! ```
//!
//! | 量 | 物理含义 | 依赖 |
//! |---|---|---|
//! | `A` | 能量在体路径间如何交换（含吸声、散射、形状因子）| **只与几何+材质有关** |
//! | `T_a` | 每条路径的传播延迟 | 只与几何有关 |
//! | `B`/`C` | 声源/听者的耦合 | 只与位置有关 |
//! | `D` | 直达声 | 位置 + 材质 |
//!
//! ⇒ **`A` 与极点离线算一次**，运行时只更新 `B`/`C`。
//!
//! # 核心量的定义（必须与 raves 一致才能对拍）
//!
//! | 量 | 定义 | 出处 |
//! |---|---|---|
//! | `path_lengths` | 每次命中把距离累加，最后**除以命中数**（不是射线总数） | `TracingThread.cpp:237` |
//! | `energy_contributions` | 命中的射线比例，`÷ numRays` | 同上 `:241` |
//! | `path_etendue` | `G·L`（几何因子 × 路径长度），用于功率/辐射度换算 | `compute_MoDART.py:294` |
//! | kernel | `diag(1−α) · [c_d·K_diffuse + c_s·K_specular] · diag(air_gain)` | `compute_ART.py:922-938` |

pub mod full_integrate;
pub mod integrate;
pub mod kernel;
pub mod sampler;

use crate::prep::Mesh;
use crate::bundle::{Csr, Materials};

/// 形状因子积分策略。
pub trait Integrator {
    fn integrate(&self, scene: &Scene, opts: &IntegrateOpts) -> crate::Result<Kernels>;
}

/// 参与积分的场景。
pub struct Scene<'a> {
    pub mesh: &'a Mesh,
    pub materials: &'a Materials,
}

#[derive(Debug, Clone)]
pub struct IntegrateOpts {
    /// 表面采样密度（点/m²），raves 默认 30
    pub points_per_square_meter: f64,
    /// 每个采样点的半球射线数，raves 默认 1000
    pub rays_per_hemisphere: u32,
}

impl Default for IntegrateOpts {
    fn default() -> Self {
        Self { points_per_square_meter: 30.0, rays_per_hemisphere: 1000 }
    }
}

/// 积分产物。每个频段一套核。
#[derive(Debug, Clone, Default)]
pub struct Kernels {
    /// `num_paths = num_patches²`（raves 的定义；无可见性的路径长度为 0）
    pub num_paths: usize,
    /// 每条路径的平均长度（米）。**0 表示不可见**
    pub path_lengths: Vec<f32>,
    /// 每条路径的 etendue（`G·L`）
    pub path_etendues: Vec<f32>,
    /// 每个频段的反射核（`num_paths × num_paths` 稀疏）
    pub bands: Vec<BandKernel>,
    /// patch 对 → 路径编号。**1 起，0 = 无效**（与 raves 一致）
    pub path_indexing: Vec<i32>,
}

#[derive(Debug, Clone, Default)]
pub struct BandKernel {
    pub center_hz: f64,
    pub diffuse: Csr,
    pub specular: Csr,
    /// 完整核 = 吸声 + 散射 + 空气吸收（与 raves 的 `ART_kernel_band_*.mtx` 对应）
    pub total: Csr,
}
