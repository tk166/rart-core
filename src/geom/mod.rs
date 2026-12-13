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

pub use csg::{csg_dedupe, CsgOpts, CsgReport};
pub use obj::{load_obj, write_obj, MeshData};
pub use voxel::{extract_cavity, CavityOpts, CavityReport};
