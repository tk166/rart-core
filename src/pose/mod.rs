//! 头追姿态：**v3 帧契约（0xA5 + 0x5A）→ 时间轴 → 融合 → yaw 重锚 → 模式降级 → 漏积分平移 → 验收分析器**。
//!
//! 对应 `doc/PLAN19` R1–R12、`hw/doc/D19` 与 `doc/PLAN24` 统一真源实现。
//! 纯 `std`，无外部依赖。
//!
//! # 职责边界
//!
//! - **不做串口 I/O**：串口打开与热拔插放在 `rart-spatial`（可选 `imu` feature）；本模块只吃字节流，
//!   全链路可离线回放实板抓包入 CI。
//! - **不做安装外参标定与 UX 编排**：系统级安装旋转与三轴零偏交互校准放在 `rart-spatial::calibration`
//!   / `rart-spatial::tracker`，便于向未来 GUI 暴露状态与指令，同时兼容 RP2040 原始 IMU 与 AirPods Pro 等已融合姿态源。

pub mod anchor;
pub mod driver;
pub mod frame;
pub mod fusion;
pub mod linkclock;
pub mod math;
pub mod mode;
pub mod translate;
pub mod verify;

pub use anchor::{AnchorConfig, AnchorEvent, AnchorOut, StillnessDetector, YawAnchor};
pub use driver::{Link, LinkStats, Output, SpikeDetector, TimedSample};
pub use frame::{
    crc16, Deframer, DeviceFrame, Event, Frame, FrameError, Header, Msg, RxStats,
};
pub use fusion::{Fusion, FusionConfig, FusionStep};
pub use linkclock::{DtStats, LinkClock};
pub use math::{Quat, Vec3};
pub use mode::{DegradeReason, ModeOut, ModeSelector, ModeSelectorConfig, TrackMode};
pub use translate::{LeakyPosition, TranslateConfig};
pub use verify::{analyze, PoseSample, Report};
