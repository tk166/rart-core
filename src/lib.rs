//! `rart-core` —— **RART Core**：空间音频核心算法库。
//!
//! # 边界（`PLAN21` §0）
//!
//! Core **只出数、不出设备**：没有 UI、没有音频设备、没有文件系统假设（除产物读写）。
//! 依赖**单向**：`rart-baker → core ← rart-spatial`。
//!
//! | 谁 | 用 core 的哪些部分 |
//! |---|---|
//! | RART Baker | `geom` / `room` / `bundle` / `metrics` |
//! | RART Spatial Audio | `bundle` / `render` / `hrtf` / `pose` / `runtime` |
//!
//! # 模块（`PLAN21` §1.3）
//!
//! - [`geom`] 几何前端：OBJ / CSG 去重 / 体素腔体 / 早期镜像 / 边提取 / BVH
//! - [`room`] 房间声学：ART 形状因子 / MoD-ART 模态 / FEM / 吸声 / 分带 / 几何预处理
//! - [`render`] 实时渲染：6 路引擎 / 双耳卷积 / 晚期 / 衍射 / 分带流式
//! - [`hrtf`] HRTF 产物、方向插值、分数延迟
//! - [`pose`] 头追姿态：帧 / 融合 / 重锚 / 漏积分 / 验收
//! - [`runtime`] 运行时接线：位姿队列 + 固定延迟 + IR 阈值更新
//! - [`bundle`] 产物格式 `.sabundle`（Baker 与运行时之间的唯一契约）
//! - [`metrics`] ISO 3382-1 指标：EDT / T20 / T30 / C50 / C80 / D50 / ts / G / IACC
//! - [`verify`] 验证判据：散射指纹、与解析解对拍
//!
//! # 双轨命名（迁移期）
//!
//! 老 crate 名（`sacore` / `sageo` / `sabundle` / `sahrf` / `saheadpose` / `saruntime`）
//! 在 crate 根**仍然可用**（见文件末尾的 `pub use`）。第二轮统一到新名字后再删。
//!
//! # 置信度标记约定
//!
//! `[实测]` 本机跑出 · `[文献]` 原文 · `[推导]` 推理 · `[待验]` 未验

pub mod bundle;
pub mod geom;
pub mod hrtf;
pub mod metrics;
pub mod pose;
pub mod render;
pub mod room;
pub mod runtime;
pub mod verify;

// ── 迁移期别名：老 crate 名 → 新模块（双轨期结束后删除）──
pub use bundle as sabundle;
pub use geom as sageo;
pub use hrtf as sahrf;
pub use pose as saheadpose;
pub use room::{absorption, art, crossover, fem, modart, phys, prep, split};
pub use render::{diffraction, graph, late, spatial, stream};
pub use runtime as saruntime;

pub use room::prep::{Grid, Mesh};

/// 统一错误类型。
///
/// 用 `String` 而不是 `thiserror`：本项目**零外部依赖是刻意的**
/// （烘焙工具要能在任何机器上 `cargo build`），
/// 而错误信息要写给人看，`String` 已经够用。
pub type Error = String;
pub type Result<T> = std::result::Result<T, Error>;

/// 从 `.sabundle` 目录读出 RAC 需要的一维布局。
///
/// 这是「烘焙」与「运行时」之间的唯一衔接点。
pub fn load_rac_layout(dir: impl AsRef<std::path::Path>) -> Result<bundle::RacModartLayout> {
    let b = bundle::Bundle::read(dir)?;
    let n_tri = b.geometry.num_triangles();
    // `bundle` 的 poles 里没有 path_indexing（它属于 kernels 的一部分），
    // 这里从 topology 的 recipe 反推：patches 数 = num_patches
    // ⚠️ 暂时用「全填满」的索引（与真实路径数一致），
    //    真正的 path_indexing 要在 kernels 里存 —— 见 TODO
    let np = b.poles.modes.first().map_or(0, |m| m.left.len());
    let idx: Vec<i32> = (0..n_tri * n_tri).map(|i| (i % np.max(1)) as i32).collect();
    b.poles.to_rac_layout(&idx, n_tri)
}
