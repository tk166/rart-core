//! `sageo` —— 几何前处理（Rust 版，替代 `tools/art/*.py`）
//!
//! # 为什么要有它
//!
//! `extract_cavity.py` / `csg_dedupe.py` 目前是 Python + numpy + scipy + shapely。
//! 它们是**烘焙前的固定步骤**，要在 Rust 工具链里复现（`PLAN17` N0），所以整体搬进 Rust：
//! 脚本退化为「一行调用」，不再持有算法。
//!
//! # 与 Python 版的关系（对拍口径）
//!
//! 移植必须**逐项可比**，因此照抄了下面两个容易漏的语义：
//!
//! 1. `scipy.ndimage.binary_dilation` 默认结构元是**交叉**（6 邻域），
//!    连续 `iterations = k` 等价于「曼哈顿距离 ≤ k 的球」——**不是立方体**；
//! 2. `scipy.ndimage.label` 默认连通性是 **6 邻域**。
//!
//! 对拍判据：同一输入的 `kept_area`（逐材质）与 `dropped_area` 必须与 Python 版一致。

pub mod csg;
pub mod early;
pub mod bvh;
pub mod edges;
pub mod obj;
pub mod parallel2d;
pub mod voxel;

// ── Phase 3：可复用的网格诊断 / 面选择拓扑 / 参数化声学元件 ──
// 这三块**只出数**（零 GUI、零音频设备、零 FFI），`rart-ar` 与 `rart-baker` 共用同一份实现：
//   * `preflight` —— 导入前诊断（漏缝 / 非流形 / 退化 / 单位错配）
//   * `selection` —— 面选择拓扑预计算（L2 共面泛洪 / L3 连通体 / L5 法向分类与小面继承）
//   * `acoustic_elements` —— `AbsorberBlock` / `AcousticBaffle` 的水密 12 三角盒体（含 2 mm 贴墙间隙）
pub mod acoustic_elements;
pub mod preflight;
pub mod selection;

pub use csg::{csg_dedupe, CsgOpts, CsgReport};
pub use obj::{load_obj, write_obj, MeshData};
pub use voxel::{extract_cavity, CavityOpts, CavityReport};

pub use acoustic_elements::{
    AbsorberBlock, AcousticBaffle, AcousticElementMesh, BoxFaceGroup, ElementFrame, BOX_TRIANGLES,
    MAX_AIR_GAP_M, WALL_CLEARANCE_M,
};
pub use preflight::{
    analyze_mesh_preflight, analyze_mesh_preflight_mesh, MeshPreflightReport, DEGENERATE_AREA_M2,
    SCALE_WARN_TOO_LARGE_M, SCALE_WARN_TOO_SMALL_M,
};
pub use selection::{
    MeshSelectionTopology, SurfaceNormalClass, CEILING_NZ_MAX, DEFAULT_COPLANAR_DEG,
    DEFAULT_TINY_FACE_M2, FLOOR_NZ_MIN, WALL_NZ_ABS_MAX,
};
