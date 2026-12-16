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
//! # 双轨命名（**长期保留**）
//!
//! 老 crate 名（`sacore` / `sageo` / `sabundle` / `sahrf` / `saheadpose` / `saruntime`）
//! 以及老模块名（`art` / `modart` / `absorption` / `late` / `stream` / …）在 crate 根
//! **永久可用**（见文件末尾的 `pub use`）。这是**故意**的：让存量代码零成本复用。
//!
//! ⚠️ 但它让依赖边不可见（可以绕过 `room::`/`render::` 全路径）⇒ **新代码用全路径**。
//!
//! # 置信度标记约定
//!
//! `[实测]` 本机跑出 · `[文献]` 原文 · `[推导]` 推理 · `[待验]` 未验

pub mod audio;
#[cfg(feature = "bundle")]
pub mod bundle;
#[cfg(feature = "geom")]
pub mod geom;
#[cfg(feature = "hrtf")]
pub mod hrtf;
#[cfg(feature = "metrics")]
pub mod metrics;
#[cfg(feature = "pose")]
pub mod pose;
pub mod progress;
#[cfg(feature = "render")]
pub mod render;
#[cfg(any(feature = "acoustics", feature = "room"))]
pub mod room;
#[cfg(feature = "runtime")]
pub mod runtime;
#[cfg(feature = "verify")]
pub mod verify;

/// 口径模式（ISO / raves）的单一真源。
#[cfg(feature = "acoustics")]
pub use room::convention::{Convention, T60Summary};

// ── **长期**兼容层：老 crate 名 → 新模块 ──
//
// `[决策]` 这些别名**不删**（用户 2026-12-11 定）：目的是复用已有工作——
// 老代码（`sabake` 的 2k 行 CLI、散落的 `crate::art::…`）不需要为改名付出迁移成本，
// 且两个 app 可以自由选择用新名还是老名。
//
// ⚠️ 代价（必须记住）：别名把子模块提到了 crate 根 ⇒ 可以用 `crate::absorption::…`
// 绕过 `crate::room::absorption::…`，让**依赖边变得不可见**（feature 切分时就漏了
// `render → room` 的 23 处引用）。⇒ 新增代码请用**全路径**；别名是给存量代码的。
//
// 与 feature 同名，所以直接用同名 feature 门控。
#[cfg(feature = "bundle")]
pub use bundle as sabundle;
#[cfg(feature = "geom")]
pub use geom as sageo;
#[cfg(feature = "hrtf")]
pub use hrtf as sahrf;
#[cfg(feature = "pose")]
pub use pose as saheadpose;
#[cfg(feature = "runtime")]
pub use runtime as saruntime;
#[cfg(feature = "acoustics")]
pub use room::{absorption, crossover, fem, modart, phys};
#[cfg(feature = "room")]
pub use room::{art, prep};
#[cfg(feature = "render")]
pub use render::{diffraction, graph, late, spatial, split, stream};

#[cfg(feature = "room")]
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
#[cfg(feature = "bundle")]
pub fn load_rac_layout(dir: impl AsRef<std::path::Path>) -> Result<bundle::RacModartLayout> {
    let b = bundle::Bundle::read(dir)?;
    // ⚠️ 节点数是 **patch 数**（RAC 的 path_indexing 是 patch×patch），不是三角形数
    let n_nodes = b.geometry.num_patches();
    // `bundle` 的 poles 里没有 path_indexing（它属于 kernels 的一部分），
    // 这里从 topology 的 recipe 反推：patches 数 = num_patches
    // ⚠️ 暂时用「全填满」的索引（与真实路径数一致），
    //    真正的 path_indexing 要在 kernels 里存 —— 见 TODO
    let np = b.poles.modes.first().map_or(0, |m| m.left.len());
    let idx: Vec<i32> = (0..n_nodes * n_nodes).map(|i| (i % np.max(1)) as i32).collect();
    b.poles.to_rac_layout(&idx, n_nodes)
}


/// 外部数据目录（`261208-sa-temp`，按纪律不进版本控制）。
///
/// `[审计 2026-12-14]` 此前这些测试直接 `load_obj("/Users/tkalpha/...").unwrap()` ⇒
/// 换一台机器 / 换一个工作目录时 `cargo test` 会 **panic**（不是 skip），
/// 而 panic 会被误读成"代码坏了"。现在缺目录时**显式跳过并打印原因**。
#[cfg(test)]
pub fn data_dir() -> Option<std::path::PathBuf> {
    let root = std::env::var("RART_DATA_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|_| std::path::PathBuf::from("/Users/tkalpha/prj/261208-sa-temp"));
    if root.is_dir() { Some(root) } else {
        eprintln!("⚠️ 跳过：找不到数据目录 {}（可用 RART_DATA_DIR 指定）", root.display());
        None
    }
}

#[cfg(test)]
macro_rules! data_path {
    ($rel:expr) => {
        match crate::data_dir() {
            Some(d) => match d.join($rel) {
                p if p.exists() => p,
                p => { eprintln!("⚠️ 跳过：{} 不存在", p.display()); return }
            },
            None => return,
        }
    };
}
#[cfg(test)]
pub(crate) use data_path;
