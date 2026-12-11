//! 头追姿态：**帧契约 → 融合 → yaw 重锚 → 漏积分平移 → 验收分析器**。
//!
//! 对应 `doc/PLAN19_头追6DoF_渲染侧需求与传感器边界.md` 的 R1–R10 与 `hw/doc/D02` 的链路契约。
//! 纯 `std`，无外部依赖。
//!
//! # 这个 crate 故意**不**做什么（边界）
//!
//! - **不做传感器驱动/USB**：那是 S3 侧固件的事。这里只认"已经解好的 21/22 字节帧"。
//! - **不做绝对 yaw**：6 轴（陀螺+加计、无磁）里 yaw 不可观测（`PLAN19 §5`）。
//!   本 crate 只做**有界的重锚**（静止检测 + 用户复位 + 限速），不假装能消掉漂移。
//! - **不承诺 R1/R7 的最终验收**：那必须有**独立物理基准**（转台/相机）。
//!   本 crate 提供的是**分析器**（能从"估计 vs 基准"两条轨迹算出 p95/jitter/drift），
//!   以及**合成真值自测**（证明分析器与融合本身没写错）。
//!
//! # 为什么"合成真值自测"不是同源门禁
//!
//! 门禁的禁忌是"用与设计同源的前提去验证设计"。这里的合成真值验的是
//! **分析器能否从已知答案里把答案还原出来**（数学正确性），**不**声称传感器系统达标。
//! 传感器系统是否达标只由物理基准判定——两者在文档与代码里都分开标注。

pub mod frame;
pub mod math;
pub mod fusion;
pub mod anchor;
pub mod translate;
pub mod verify;

pub use anchor::{AnchorConfig, AnchorOut, YawAnchor};
pub use frame::{Frame, FrameError};
pub use fusion::{Fusion, FusionConfig, FusionStep};
pub use math::{Quat, Vec3};
pub use translate::{LeakyPosition, TranslateConfig};
pub use verify::{analyze, PoseSample, Report};
