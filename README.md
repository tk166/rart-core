# rart-core

> 📄 **文档不放在本仓**：架构、验收标准、排查记录统一在
> `/Users/tkalpha/prj/261204-space-audio/doc/`（demo 工程）。
> 本仓只放干净的代码；临时产物/数据集在 `/Users/tkalpha/prj/261208-sa-temp/`。

**RART Core** —— 空间音频核心算法库。RART Baker 与 RART Spatial Audio 共同引入的唯一底层库。

> 架构定稿见 [`doc/PLAN21_全链路架构_RART_Core_Baker_SpatialAudio.md`](doc/PLAN21_全链路架构_RART_Core_Baker_SpatialAudio.md)。
> 合并过程与验收见 [`doc/MIGRATION_20261211.md`](doc/MIGRATION_20261211.md)。

## 边界（PLAN21 §0）

**Core 只出数、不出设备**：没有 UI、没有音频设备、没有文件系统假设（产物读写除外）。
依赖**单向**：`rart-baker → core ← rart-spatial`。

| 谁 | 用 core 的哪些部分 |
|---|---|
| RART Baker | `geom` / `room` / `bundle` / `metrics` |
| RART Spatial Audio | `bundle` / `render` / `hrtf` / `pose` / `runtime` |

## 模块

| 模块 | 内容 |
|---|---|
| `geom` | OBJ 读写 / CSG 去重 / 体素腔体提取 / 早期镜像 / 边提取 / BVH |
| `room` | ART 形状因子 / MoD-ART 模态分解 / FEM / 吸声 / 分带 / 几何预处理（`prep`） |
| `render` | 6 路引擎 / 双耳卷积 / 晚期尾 / 衍射 / 分带流式（`graph` = 旧 `sacore::render`） |
| `hrtf` | HRTF 产物 `.sahrf`、方向 k-NN 插值、窗函数 sinc 分数延迟 |
| `pose` | 头追：帧契约 / 融合 / yaw 重锚 / 漏积分平移 / 验收分析 |
| `runtime` | 位姿队列 + 固定延迟 + IR 阈值更新 |
| `bundle` | 产物格式 `.sabundle`（Baker 与运行时之间**唯一**契约）|
| `metrics` | ISO 3382-1：EDT / T20 / T30 / C50 / C80 / D50 / ts / G / IACC |
| `verify` | 验证判据：散射指纹、与解析解对拍 |

**双轨命名（长期保留）**：老 crate 名（`sacore` / `sageo` / `sabundle` / `sahrf` /
`saheadpose` / `saruntime`）与老模块名（`art` / `modart` / `absorption` / `late` / `stream` …）
在 crate 根**永久可用**——目的是让存量代码（如 2k 行的烘焙 CLI）零成本复用。

⚠️ 代价：别名让依赖边不可见（可绕过 `room::` / `render::` 全路径）。**新代码请用全路径。**

## Features（按 `PLAN21 §1.2` 切分）

| feature | 拉什么 | 给谁 |
|---|---|---|
| *(空)* | **零外部依赖**（`cargo tree --no-default-features` 只有自己）| 只需要 `Error`/`Result` |
| `bundle` | serde + serde_json | 读写 `.sabundle` |
| `geom` | geo（布尔运算 + earcut）| 几何前端 |
| `metrics` | — | ISO 3382-1 |
| `hrtf` / `pose` | — | HRTF / 头追 |
| `room` | geom + bundle | **Baker**：ART / MoD-ART / FEM / 吸声 |
| `render` | geom + bundle + hrtf + pose + **room** | **Spatial Audio**：6 路引擎 |
| `runtime` | hrtf + pose | 位姿队列 + IR 阈值更新 |
| `verify` | room | 与解析解对拍 |
| `full` | 以上全部 | 测试 |
| **default** | geom + bundle + metrics | 轻量（能读产物 + 算指标）|

⚠️ `render` **依赖 `room`**（23 处，`BandReflection` 等类型）——运行时解读反射要用烘焙侧的吸声模型。
这是实测出来的边界，不是设计愿望。

## 构建

```bash
cargo test --all-features --no-fail-fast   # 273 个用例（默认特征只跑 33 个）
cargo build --no-default-features          # 零依赖自检
```

⚠️ **macOS 专属依赖**：`build.rs` 链接 Accelerate（系统自带），并从 `tools/` 取三个自编库：

| 库 | 路径 | 缺了会怎样 |
|---|---|---|
| `arpack_bundle` | `tools/arpack/dist/` | ARPACK 稀疏特征求解不可用（打了 warning，部分测试挂）|
| `superlu` | `tools/superlu/dist/` | SuperLU 后端不可用（默认走 Apple 稀疏 LU）|
| （加速框架）| 系统 | — |

`src/shim/sparse_shim.c` 由 `build.rs` 用 clang 现场编译（Apple Sparse 结构体布局也从 SDK 头文件**自动探测**，不手抄）。

## 置信度标记约定

`[实测]` 本机跑出 · `[文献]` 原文 · `[推导]` 推理 · `[待验]` 未验

## 许可证（License）

本项目采用 **GNU General Public License v3.0 or later (`GPL-3.0-or-later`)** 强传染性开源协议发布，详见 [LICENSE](LICENSE)。任何分发或基于本项目的衍生作品均须遵循 GPL-3.0 条款公开相应源代码。
