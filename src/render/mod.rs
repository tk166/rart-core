//! 实时渲染：6 路引擎 / 双耳卷积 / 晚期 / 衍射 / 分带流式。
//!
//! ⚠️ [`graph`] 原名 `sacore::render`（避免出现 `render::render`）。

pub mod diffraction;
pub mod directivity;
pub mod double_diffraction;
pub mod graph;
pub mod late;
pub mod spatial;
pub mod split;
pub mod stream;

/// 让 `crate::render::<旧 sacore::render 的公开项>` 继续可用。
pub use graph::*;
