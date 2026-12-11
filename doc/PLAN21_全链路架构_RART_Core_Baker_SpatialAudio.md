# PLAN21 · 全链路软件架构：RART Core / RART Baker / RART Spatial Audio

> **本文件是什么**：三个产物的**边界、契约、依赖方向、技术选型、验收门槛**。
> **不是什么**：不是实现计划（实现细节在各 `PLAN18/19/20` 与 `EVAL*`），不重复算法推导。
> **口径**：`[实测]` = 本仓跑过的数字；`[建议]` = 我的判断，可回滚；`[待拍板]` = 需要用户决定；
> `[未验证]` = 没证据，别当结论用。行号/路径都是**快照**。
> **现状基线**：9 个 crate、约 21 500 行 Rust（`sacore` 13 912 行占 65%），测试全绿。

---

## 0. 一句话定位

| 产物 | 一句话 | 谁用 | 依赖方向 |
|---|---|---|---|
| **RART Core** | 算法库：几何 / 房间声学 / HRTF / 渲染 / 指标，**无 UI、无设备、无文件系统假设** | 下面两个都引入 | 不依赖任何人 |
| **RART Baker** | 出**烘焙产物**（`.sabundle` + 报告）：建模预处理、ART 积分、模态、早期路径、T60/C50/STI | 内容方 / 我们自己 | `→ Core` |
| **RART Spatial Audio** | 吃**烘焙产物 + 头追**做实时渲染：房间声学 + HRTF + 3D 场景漫游 | 终端用户 | `→ Core` |

**铁律**：依赖**单向**。Core 里出现 `egui` / `wgpu` / `cpal` / `std::fs` 的**语义假设**都是越界。
渲染后端、文件格式、设备都留在两个 app 里，Core 只收 `&[f64]`、出 `&mut [f64]`。

---

## 1. 命名与仓库切分

### 1.1 三个仓库

```
rart-core/      ← git submodule，两边都引，版本靠 tag 固定（不对 submodule 用 branch 跟随）
rart-baker/     ← 独立 git，vendor 一份 core
rart-spatial/   ← 独立 git，vendor 一份 core
```

⛔ **不要**用 monorepo：Baker 与 Spatial Audio 的发布节奏、依赖体量（GUI vs 实时音频）完全不同，
合成一个仓库后每次 `cargo build` 都要拖上对方的重依赖（wgpu / cpal / 字体）。
⚠️ 代价：两份 vendor ⇒ **Core 的 API 变更必须走 semver**，不能"顺手改签名"（见 §2.4）。

### 1.2 Core 从 9 个 crate 收敛成 1 个 crate + features `[建议]`

现状：

| crate | 行数 | 实际职责 | 谁需要 |
|---|---|---|---|
| `sacore` | 13 912 | 几何/ART/MoD-ART/FEM/吸收/晚期/分带/渲染/衍射/指标/流式 | 全部 |
| `sageo` | 2 259 | OBJ 载入、CSG 去重、体素化、早期镜像、边提取、BVH | 全部（运行时也要：衍射边 + BVH 遮挡）|
| `sabundle` | 721 | 产物格式（纯数据，无依赖）| 全部 |
| `sahrf` | 1 285 | HRTF 产物、方向插值、分数延迟、卷积 | 只有运行时 |
| `saheadpose` | 1 486 | 姿态帧/融合/重锚/漏积分/验收 | 只有运行时 |
| `sabake` | 2 083 | 离线烘焙 CLI | 只有 Baker |
| `saruntime` | 473 | 位姿队列 + 渲染接线 | 只有运行时 |
| `sagpu` | 694 | Metal 后端（ART 积分加速）| 只有 Baker（Mac）|
| `sarac` | 642 | RoomAcoustiCpp FFI（oracle）| 只有测试 |

**问题**：作为 submodule 被引时，消费方要同时理解 9 个 crate 的 feature 交互，
而其中 `sagpu`（Metal）/`sarac`（LGPL 动态库）是**平台/许可敏感**的，
跟 `sahrf` 这种纯 Rust 摆在同一层，等于把"能不能编"和"想不想要"混在一起。

**建议**：一个 crate `rart-core`，模块化 + features：

```toml
[features]
default   = ["geom", "bundle", "metrics"]          # 轻：能读产物、能量指标
room      = ["geom", "bundle", "dep:nalgebra"]     # Baker：ART / modart / FEM
render    = ["bundle", "geom", "dep:rustfft"]      # 运行时：6 路引擎 + 双耳卷积
hrtf      = ["render"]                             # .sah + 方向插值
pose      = ["nanoserde"]                          # 头追
gpu       = ["room", "dep:metal"]                  # Metal ART（仅 macOS）
oracle    = ["room"]                               # RAC FFI（测试用，默认不编）
```

**迁移方式（可回滚）**：保留 9 个 crate 作为**薄 re-export**（`pub use rart_core::art::*;`），
先让两边都通过 `rart-core` 引用，确认全绿后再删旧 crate。
⇒ 回滚 = 删掉新 crate，旧的还在。

### 1.3 Core 的模块名（对外稳定，内部随便重构）

```
rart_core::geom       ← sageo          （obj / csg / voxel / early / edges / bvh）
rart_core::room       ← sacore::art, modart, fem, absorption, crossover, split
rart_core::bundle     ← sabundle
rart_core::render     ← sacore::stream, render, spatial, late, diffraction
rart_core::hrtf       ← sahrf
rart_core::pose       ← saheadpose
rart_core::metrics    ← sacore::metrics
rart_core::scene      ← 【新】场景模型（§5.1）
```

---

## 2. 唯一的跨进程契约：`.sabundle`

**这是三个产物之间唯一允许的数据通道**。设计目标不是"方便"，而是**能存档**：
Baker 今天出的产物，三年后的 Spatial Audio 必须能读。
⇒ 凡是"运行时能便宜算出来"的东西，**一律不进契约**（`§21.8` 的教训：`residue_sq` 差点白加一个字段）。

### 2.1 现有（v1.0）

```
Bundle { manifest, geometry, materials, poles, kernels: Option<Csr>, topology }
```

`manifest.version` = `major.minor`，**major 不一致直接拒绝**（`sabundle/src/lib.rs:552`）。

### 2.2 缺什么

| 缺项 | 影响 | 能不能派生 | 结论 |
|---|---|---|---|
| **衍射边**（顶点对 + 楔形角 + 两面法线）| 运行时 `append_diffraction_taps` 要重建（`sageo::edges` 在 200k 面上要 39 ms）| 能从 `geometry` 重算，但**每次启动都要 39 ms** | **进契约**（可选字段）|
| **验证报告**（逐带 T60/C50/C80/D50/EDT/ts/STI）| 无法回答"这个产物凭什么可信" | 不能（要跑仿真） | **进契约** |
| **元信息**（工具版本、几何哈希、采样率假设、材质表来源、烘焙耗时）| 复现性归零 | 不能 | **进契约** |
| **HRTF 绑定**（用哪个 `.sah` + 版本 + 耳道补偿口径）| 双耳结果不可复现 | 不能 | **进契约** |
| **探针场**（多听点的 T60/EDT/SPL 网格）| 应用侧要自己生成 | 能（但要重跑仿真） | 进契约（可选）|
| `residue_sq` | — | ✅ **能**（`left·right`）| ⛔ **不进**（`§21.8`）|

### 2.3 v1.1 提案（只增不改）

新增三个**全部可选**的顶层段（缺失 ⇒ 退回 v1.0 行为，老产物照读）：

```rust
pub struct Bundle {
    // …v1.0 原样保留…
    #[serde(default)] pub meta: Option<Meta>,            // 工具版本/哈希/假设
    #[serde(default)] pub report: Option<Report>,        // §3.3 的指标
    #[serde(default)] pub diffraction: Option<Edges>,    // 边 + 楔形角
    #[serde(default)] pub hrtf_ref: Option<HrtfRef>,     // .sah 名字 + 版本
}
```

⚠️ `minor` 的语义必须是"**多了可选段**"而不是"**语义变了**"。
读者必须做到：`minor` 比自己新 ⇒ 忽略不认识的段继续读（`serde` 默认行为，但要写进测试）。

### 2.4 兼容纪律

1. **semver 只保护 API，不保护产物**——产物版本独立演进（`FORMAT_VERSION`）。
2. 加字段 ⇒ `minor+1`；改语义/删字段 ⇒ `major+1`（**拒绝加载**，给明确报错："产物 v2，本工具 v1"）。
3. 每个新增可选段都要有一条**"老产物 + 新代码"**的测试（现在没有，`§8` 列了）。

---

## 3. RART Baker

### 3.1 流水线（8 步，每步带门槛）

| # | 步骤 | 现有 | 门槛（不过 ⇒ 不往下走）|
|---|---|---|---|
| 1 | 载入（OBJ/glTF）| `sageo::obj` | 网格水密性 / 退化三角形数 / 是否有孤立顶点 |
| 2 | 预处理（体素 / 腔体 / CSG 去重）| `sageo::{voxel,csg}`、`sacore::cavity` | 腔体体积 vs 包围盒体积（比值跃变 ⇒ 泄漏）|
| 3 | 材质映射（逐面 α / 散射）| `sacore::absorption` | 每个面都有材质；α∈[0,1]；无 NaN |
| 4 | ART 积分（CPU / Metal）| `sacore::art`、`sagpu` | 逐带核的**行和守恒**（能量不凭空增）；对称性 |
| 5 | MoD-ART（特征分解 → 极点）| `sacore::modart` | 极点都在单位圆内（`|λ|<1`）；逐带 T60 单调性 |
| 6 | 早期路径（镜像 + 衍射）| `sageo::early`、`sacore::diffraction` | 与**独立**方法（ray tracing 或 RAC）对拍 |
| 7 | 指标（ISO 3382-1）| `sacore::metrics` | 报告里的每个数都能从 IR 复算 |
| 8 | 打包（`.sabundle`）| `sabundle` | 载入回读一致（round-trip 逐位）|

⛔ **第 5 步的门槛是硬红线**：`|λ| ≥ 1` 意味着"能量不衰减"（无吸声），
现在的实现是 `poles_t60` 直接返回 `Err`（`modart/mod.rs:124`）——这是对的，别放宽。

### 3.2 建模环境的技术选择

需求拆成两半：**A. 几何预处理**（减面、补洞、拆腔体、逐面材质、放声源/听点/探针）；
**B. 效果预览**（听、看 IR/EDC、看指标随位置变化）。

| 方案 | 优点 | 缺点 | 
|---|---|---|
| **Rust + `wgpu` + `egui`**（Baker 自带编辑器）| 与 Core 同语言同类型，场景数据零转换；`egui` 足够做面板/gizmo | 编辑器功能全靠自己写（拾取、撤销、补洞工具）|
| Blender 插件 + CLI | 建模能力天花板 | 要维持 Python 桥；用户被迫装 Blender |
| Web + three.js | 3D 交互最快出效果 | **场景逻辑要写两遍**（JS/TS + Rust），违反单一真源 |

`[建议]` **Rust + wgpu + egui**，理由排序：
① 场景模型只有一份（`core::scene`），Baker 与 Runtime 共享；
② 用户是同一个人的工具链，省掉 Blender 依赖；
③ 预览要画的 EDC/指标图可以直接复用 Core 的 `metrics`。
**可回滚**：几何编辑若成为瓶颈，退路是"Baker 只做导入 + 材质 + 试听"，建模外包给 Blender（导出 glTF）。

⚠️ **不引入 bevy 做 Baker 的编辑器** `[建议]`：bevy 的 ECS 与"逐面材质 + 可撤销编辑"不是一类问题，
引入后 Core 的 `MeshData` 要跟 ECS 组件来回搬。Runtime 另说（§4.4）。

### 3.3 指标报告要有什么

现有 `sacore::metrics` 已有：`EDC`、`T20/T30`、`EDT`、`C50/C80`、`D50`、`ts`（中心时间）、
`strength`（相对 10 m 参考）、`IACC`、倍频程/分数倍频程滤波 —— 覆盖 ISO 3382-1 的**主体**。

| 缺 | 为什么要 | 优先级 |
|---|---|---|
| **STI / MTF** | 房间"清晰度"的可比标量；也是 §0 的 `T60` 之外的第二个背书 | P1 |
| **LF / BR**（低频比、低中频比）| 空间音频最大的主观问题就是低频过量 | P1 |
| **逐带 G**（需要绝对参考）| 现有 `strength` 是相对参考，报告里要写明口径 | P2 |
| **IACC 的逐带版** | 单值不够，低频 IACC 决定"包围感" | P2 |

⛔ **报告必须带口径标签**（`PLAN18 §0` 的教训：缺失口径的曲线把"真根因"藏了两轮）：
每个数字写清"哪条 IR / 哪一段 EDC / 哪个带宽 / 什么参考"。

### 3.4 验收清单（过不了不许出 bundle）

1. 第 4/5 步的能量守恒 + `|λ|<1`
2. 第 6 步与 oracle（RAC 或光线追踪）的**逐条路径延迟**对比（`[实测]` 经验：延迟误差 > 0.5 样本就是几何错）
3. 第 7 步报告能从 IR 复算
4. round-trip（写 → 读 → 逐位一致）
5. **§21.8 的逐带倾斜对照**：模态残差 vs `diffuse_pressure_sq`，倾斜差 < 3 dB

---

## 4. RART Spatial Audio

### 4.1 线程/时钟模型

```
[传感器线程]  IMU → saheadpose 融合 → PoseQueue ──┐（无锁，单生产者）
                                                  ↓
[音频 callback]（硬实时，core audio / ASIO）  ← 取"播放时刻对应"的位姿 → 渲染
                                                  ↑
[场景线程]  听者/声源移动 → 场景图变更 ────────────┘（低频，可阻塞）
[UI/渲染线程] wgpu：与音频完全解耦，只读场景快照
```

**硬约束（音频 callback 内）**：零分配、零锁、零 `println!`、零 `fs`。
`[实测]` 现在 `StreamEngine::process_into` 已经零分配（`P0-1`），整链 RTF **0.049 → 0.013**（有 79× 余量）。

⚠️ **一个真问题、一条被实测否掉的疑虑**：

| # | 事 | 证据 | 结论 |
|---|---|---|---|
| 1 | `PoseQueue::drop_oldest` / `push` 用 `Vec::remove(0)`、`Vec::insert` ⇒ O(n) memmove | `saruntime/src/lib.rs:69` | ⛔ **不值得改**：`[实测]` cap 16/64/256/1024 满队列 push = **0.009/0.030/0.102/0.373 µs**，1000 Hz 下占一个核 **0.003%（cap 64）** ⇒ 为它引入 `UnsafeCell` 是无谓复杂度。`queue_cost::push_cost_at_sensor_rates` 钉住这个数 |
| 2 | **跨线程**：`PoseQueue` 是 `Vec`，生产者（IMU 线程）与消费者（音频 callback）不能共用一份 | 同上 | ✅ **真问题，但属 M3 的设计选择**，不是这个结构的 bug：退路有 ① 中间加 `mpsc` 通道（音频侧 `try_recv` 清零）；② 无锁 SPSC 环形。判据：**音频 callback 里不许出现锁**，所以 ① 只有在"通道本身无锁"时才可接受 |

### 4.2 六路引擎在运行时的接线

`PLAN18 §20` 已经把路数从 4 改成 6：

| 路 | 来源 | 契约 |
|---|---|---|
| 直达 | bundle 的几何 + 声源位置 | 每块算一次距离/方向 |
| 早期镜面 | bundle 的 `early taps` | 静态（烘焙期已定）|
| 早期散射 | 档 2（未接）| 待接 |
| 低频模态 | `ResonatorBank`（并联谐振器，接法不同）| **未接** |
| 晚期极点尾 | `poles`（缺 `residue_sq` — 已有解，`§21.8`）| 部分 |
| 晚期扩散噪声 | `LateNoise` + `LateTail` | 已接 |

⚠️ **`§20` 的"未接三路"是 Baker 与 Runtime 的**共同**缺口**：
模态/极点尾需要 bundle 里的极点参数，而**验收要在 Baker 侧做**（有真 IR 可比），
Runtime 只消费结果。⇒ `§7` 的 M3 必须排在 M2 后面，顺序不能反。

### 4.3 更新成本预算

| 事件 | 频率 | 成本 | 预算依据 |
|---|---|---|---|
| 位姿 → 方向插值（`Map::interp_k`）| 每块（可能降频）| `[实测]` 见 `bench` | — |
| 换 IR（`apply_delay_sinc` + 双耳卷积器重建）| 姿态越阈值才换（90°/s 时 ≈45 次/s）| `[实测]` 33 抽头 × 320 拍 × 2 耳 ≈ 10 560 乘加/耳/次 | 相对卷积可忽略 |
| 晚期电平斜坡 | 每块 | 常数 | 已在块边界做斜坡（防咔嗒）|
| 场景变更（换声源位置）| 低频 | 重新取 bundle 的早期 taps + 重算直达 | 可接受 |

⛔ **禁止**：在音频线程里重建 BVH / 重跑衍射边提取（`[实测]` 200k 面建树 39 ms = 17 个块）。
⇒ 衍射边必须**烘焙进 bundle**（§2.2），这是把它抬进契约的**唯一理由**。

### 4.4 3D 场景播放（游戏式）

需求：实时贴图渲染、控制声源位置、听者在场景内漫游。技术选择：

| 方案 | 判断 |
|---|---|
| **自研最小渲染器（wgpu，glTF 子集 + PBR + 阴影）** | `[建议]` 若只要"够用的场景预览 + 漫游"|
| **bevy** | 若需要物理/动画/粒子等游戏特性 |

`[待拍板]` **这条要用户定**：自研渲染器约 3–5 k 行（glTF 载入、PBR、级联阴影、相机控制器），
bevy 引入后依赖体量大但省这些。判据建议：**"是否需要非音频的游戏特性"**——
只有漫游 + 贴图 ⇒ 自研；要角色动画/物理 ⇒ bevy。

⚠️ 无论哪种：**渲染与音频必须解耦到只共享 `core::scene` 的只读快照**。
渲染 30 fps 抖、音频 48 kHz 不许抖；听者位置要按"音频块的时间戳"取自**同一条**位姿曲线，
否则走过去的时候声像会"跳"（这是空间音频最典型的手感 bug）。

### 4.5 耳机补偿在下游

`[已定]` 用户决定：**耳机补偿（HE400SE 的 EQ）不进 Core，放到下游 EQ**。
⇒ Core 输出的双耳信号是"耳道入口、未做耳机补偿"的口径，报告里必须写明，
否则换耳机就得重烘（这是最容易埋的坑）。

---

## 5. 两边共享、必须同步的东西

### 5.1 场景模型放 Core（`rart_core::scene`）

```rust
pub struct Scene {
    pub mesh: MeshData,              // 复用 sageo 的类型
    pub materials: Vec<u32>,         // 逐面 → materials 下标
    pub sources: Vec<Source>,        // 位置 + 方向 + 增益 + 是否可移动
    pub listener: Listener,          // 位姿 + 头模型（HRTF 用）
    pub probes: Vec<Vec3>,           // 指标探针点
}
```

序列化：glTF 2.0 的子集 + 我们的 sidecar（`sources`/`probes`/材质表引用）。
⛔ 不进 `scene`：光源、相机、贴图、动画。它们属于各自 app 的渲染层。

### 5.2 HRTF 产物单一真源

`.sah` 由 `tools/bake_hrtf.py` 出，`sahrf::Map` 读。
`hrtf_ref`（§2.3）记的是**名字 + 内容哈希**，不是路径——路径会失效，哈希不会。

---

## 6. 风险与未决

| # | 风险 | 可证伪判据 | 谁来定 |
|---|---|---|---|
| R1 | Core 单 crate 后 feature 组合爆炸（`2^9`）| `cargo check` 的组合只在 4 个"角色"上跑（baker / runtime / test / minimal）| 我 |
| R2 | Baker 的编辑器吃掉 60% 工期 | 里程碑 M2 的判据是"能出 bundle + 报告"，**不是**"编辑功能齐全"| 我 |
| R3 | 3D 自研渲染器低估 | 先做 §4.4 的功能清单 → 若超过 5 k 行就换 bevy | **待拍板** |
| R4 | 衍射边进契约后几何变更不同步 | 产物带几何哈希；边段带哈希，不匹配即报错 | 我 |
| R5 | 两端 Core 版本漂移（A 用 v1.2，B 用 v1.4）| 产物在 `meta` 里记生成者版本；CI 跑"产物 × 3 个 Core 版本"矩阵 | 我 |
| R6 | 耳机补偿口径丢失 | 报告里有 `headphone_eq: none` 字段 + 文档 | 我 |

**`[待拍板]` 只剩三条**：
1. **§4.4** 3D 渲染：自研最小渲染器 vs bevy；
2. **Baker 是否需要"实时试听"**（离线渲染听 → 便宜；真流式 → 等于把 Runtime 塞进 Baker）；
3. **平台优先级**：先 macOS（CoreAudio/CoreMotion/`sagpu` 已就绪）还是先 iOS（更贴近"戴着走"）。

---

## 7. 分阶段与门槛

| 阶段 | 交付 | 门槛（不过 ⇒ 停在原地，不算完成）|
|---|---|---|
| **M0**（现在）| Core 算法面收敛 | `PLAN18 §20` 的 P0 全关；全仓测试绿；`§17.5` 的"不做"清单不越界 |
| **M1** | Core 单 crate 化 + 产物 v1.1 + 兼容层 | 4 个 feature 角色 `cargo check` 通过；**老产物仍能读**（v1.0 测试在）|
| **M2** | Baker MVP（OBJ in → bundle + report out）| §3.4 五条全过；**T60 与独立方法（Sabine/镜面射线）逐带 < 3 dB** |
| **M3** | Runtime MVP（CoreAudio 出音 + 头追 + 漫游）| 端到端延迟可测且 < 目标；`holes/concealed = 0`；转头无咔嗒 |
| **M4** | 两端 3D 场景 | 渲染与音频的时间戳同源（`§4.4`）；30 fps 下声像不跳 |
| **M5** | 验收 | ISO 3382-1 报告可复算；ITD 与文献对拍（`§19` 的 JND）；24 h soak |

⭐ **M2 的门槛是整条链的第一道真门禁**：在此之前所有"好听"都是主观的。
`[建议]` M2 不要等 M1 完全收尾——Core 单 crate 化可以只做"新 crate + re-export"，
让 Baker 先跑起来（**可回滚**，旧 crate 还在）。

---

## 8. 与现状的差距清单（哪些代码要动）

| # | 事 | 现状 | 工作量 |
|---|---|---|---|
| 1 | Core 单 crate + features | 9 crate 平铺 | 中（搬文件 + feature 门，无逻辑改）|
| 2 | 产物 v1.1（meta/report/diffraction/hrtf_ref）| 无 | 中（`sabundle` 70 行 + Baker 侧填）|
| 3 | "老产物 + 新代码"兼容测试 | **没有** | 小 |
| 4 | 位姿跨线程通道（§4.1 第 2 条）| 单线程 `Vec` 队列 | 小（M3 时定形）|
| 5 | 三路未接（模态 / 极点尾 / 早期散射方向）| 见 `§20` | 大（Baker 侧验收）|
| 6 | STI/LF 指标 | 无 | 小（公式短，判据要参考）|
| 7 | `core::scene` + glTF 子集 | 无 | 中 |
| 8 | Baker GUI / Runtime 3D | 无 | **大**（M2/M4 的主体）|

---

## 9. 一句话总结

> **Core 只出数、不出设备**；**Baker 与 Runtime 只共享一个产物文件**；
> **凡是能便宜算出来的东西都不进契约**（`§21.8` 的血）；
> **门槛在 M2**——在 T60 能与独立方法对上之前，"空间音频好不好听"没有讨论价值。
