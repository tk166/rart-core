//! 房间声学：ART 形状因子 / MoD-ART 模态分解 / FEM / 吸声 / 分带 / 物理 / 几何预处理。
//!
//! ⚠️ [`prep`] 原名 `sacore::geom`，与 [`crate::geom`]（原 `sageo`）撞名 ⇒ 改名。

pub mod absorption;
pub mod transmission;
#[cfg(feature = "room")]
pub mod art;
pub mod convention;
pub mod crossover;
pub mod fem;
pub mod late_summary;
pub mod modart;
pub mod phys;
#[cfg(feature = "room")]
pub mod prep;
