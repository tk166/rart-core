# 合并记录：9 个 crate → `rart-core` 单 crate（2026-12-11）

来源：`/Users/tkalpha/prj/261204-space-audio/studio/crates`（9 crate，工作区）
去向：`/Users/tkalpha/prj/261211-rart-core`（**单 crate**，按 `PLAN21 §1.2` 收敛）

判据（门禁）：**用例数必须与老仓逐一对应**，且新的失败=0。

---

## 1. 结果

| 项 | 老仓（6 个纳入的 crate）| 新仓 |
|---|---|---|
| 测试用例总数 | **273** | **273** |
| 通过 | 270 | **272** |
| 失败 | **2**（既有 bug）| **0** |
| ignored | 1（性能基准）| 1 |
| 测试目标数 | 32 | 22（6 个 lib → 1 个 lib）|
| 源码行数 | ~20 200 | 20 200 |
| 断言 | `cargo test --no-fail-fast` 退出码 0；`--release` 同样 272 过 | ✅ |

⭐ **273 = 273 是这次迁移唯一的硬证据**：逻辑一行没动，只是搬运与路径重写。
老仓那两个失败**不是迁移引入的**（老仓自己跑也挂，见 §3）。

---

## 2. 模块映射（`PLAN21 §1.3`）

| 老位置 | 新位置 | 备注 |
|---|---|---|
| `sabundle/src/lib.rs` | `src/bundle/mod.rs` | 纯数据，无外部依赖 |
| `sageo/src/*.rs` | `src/geom/*.rs` | `lib.rs` → `mod.rs` |
| `sacore/src/art`, `modart`, `fem`, `phys` | `src/room/{art,modart,fem,phys}` | |
| `sacore/src/{absorption,crossover,split}.rs` | `src/room/*.rs` | |
| `sacore/src/geom/*` | `src/room/prep/*` | ⚠️ 与 `sageo` 的新名 `geom` 撞 ⇒ 改名 `prep` |
| `sacore/src/render.rs` | `src/render/graph.rs` | ⚠️ 避免 `render::render` |
| `sacore/src/{stream,spatial,late,diffraction}.rs` | `src/render/*.rs` | |
| `sacore/src/metrics.rs` | `src/metrics.rs` | |
| `sacore/src/verify/*` | `src/verify/*` | |
| `sacore/src/shim/sparse_shim.c` | `src/shim/sparse_shim.c` | `build.rs` 路径不变 |
| `saheadpose/src/*` | `src/pose/*` | |
| `sahrf/src/*` + `assets/*` | `src/hrtf/*` + `src/assets/*` | `include_bytes!` 路径已修 |
| `saruntime/src/lib.rs` | `src/runtime/mod.rs` | |
| `sacore/tests/*`、`sabundle/tests/*` | `tests/*` | 名字冲突的前缀化 |

**路径重写只有三条规则**（其余靠 crate 根的 `pub use` 别名免改）：

1. 搬家 crate 的自引用 `crate::` → `crate::<新模块>::`（`bundle`/`geom`/`hrtf`/`pose`/`runtime`）
2. 跨 crate 名 → `crate::<新模块>::`（`sageo::`→`crate::geom::`、`sabundle::`→`crate::bundle::`…）
3. `sacore` 自己的 `crate::geom::` → `crate::prep::`（唯一的重名冲突）

`sacore` 的其余模块名**一个都没改**：crate 根 `pub use room::{art, modart, …}` 让
`crate::art::…` 继续有效 ⇒ 13 912 行的 sacore 内部**零改动**，把迁移风险压到最低。

### 双轨命名（迁移期）

老 crate 名在 crate 根仍然可用：`rart_core::sacore`（隐式）、`rart_core::sageo`、
`rart_core::sabundle`、`rart_core::sahrf`、`rart_core::saheadpose`、`rart_core::saruntime`。
**第二轮**统一到新名字后删除这些 `pub use`（`PLAN21` M1 的收尾项）。

---

## 3. ⭐ 迁移暴露的既有 bug（老仓同样存在，已修）

`src/render/stream.rs`（原 `sacore/src/stream.rs:357`）：

```rust
let base = self.fx_hp.len() - nc;   // ← 无模态路时 n_hp = 0 ⇒ 0 - 2 下溢
```

- `fx_enabled == false`（没有模态路）时 `n_hp = 0`，`fx_hp` 是空 `Vec`；
  而 `base` 被**无条件**计算 ⇒ **整数下溢**。
- `base` 只在 `if self.fx_enabled` 分支里被使用 ⇒ **release 下回绕后无害**，
  所以只有 debug/`cargo test` 才炸。这就是它一直没被发现的原因。
- 修法：`self.fx_hp.len().saturating_sub(nc)`（`fx_enabled` 时 `n_hp ≥ late_chans` 恒成立）。
- 影响用例：`two_late_channels_are_independent`、`diffuse_coherence_knob_works`。

⚠️ **顺带纠正一个假绿**：先前"全仓全绿"的判断来自
`cargo test --release --workspace | grep FAILED`——`--workspace` 里含 `sarac`（要 LGPL 动态库），
编译阶段就中止，测试根本没跑，而 grep 当然什么都没匹配到。
⇒ 纪律重申：**`rc=0` ≠ 成功**；门禁必须看**退出码**与**用例计数**，不能只看有没有报错字样。

---

## 4. 没纳入的东西（各有归处，可回滚）

| 老 crate | 去向 | 为什么现在不纳入 |
|---|---|---|
| `sabake`（2 083 行）| **RART Baker** | 它是离线烘焙 CLI（`PLAN21 §3`），属于 Baker 的壳；Core 只需要它调用的库函数（已在 `room`) |
| `sagpu`（694 行）| **RART Baker** | 原设计刻意隔离（"`sacore` 零外部依赖、Metal `unsafe` 面大、混进去不可审计"）⇒ 保持独立 crate，后续 `path` 依赖 `rart-core` |
| `sarac`（642 行）| **RART Baker 验收** | 绑定 RoomAcoustiCpp（28 MB LGPL 动态库），是 oracle；`PLAN21` 定为 `oracle` feature **默认关** |

三个都还在老仓里，随时可搬。⇒ 回滚成本 = 0。

---

## 5. 还没做的（下一轮）

1. **feature 切分**（`PLAN21 §1.2` 的 `geom`/`room`/`render`/`hrtf`/`pose`/`metrics`）——
   现在**全部无条件编译**。切分要给每个跨模块引用加 `cfg`，属独立一轮，不该混进"搬运零改动"里。
2. 删双轨 `pub use` 别名。
3. Baker / Spatial Audio 两个仓的脚手架。

## 6. 工具链

- `build.rs` 从 `sacore/build.rs` 搬来，只改两处路径：`../../tools/arpack/dist` → `tools/arpack/dist`，
  `../../tools/superlu/dist` → `tools/superlu/dist`（新仓是单 crate，`tools/` 在仓根）。
- `tools/arpack/dist/`（3 个 dylib）与 `tools/superlu/dist/`（1 个）**入库**——与老仓的做法一致
  （老仓也是跟踪的）。`src/shim/sparse_shim.c` 由 clang 现场编译，Apple Sparse 的结构体布局
  从 SDK 头文件**自动探测**，不手抄（手抄会随 SDK 漂移，且错了的表现是**静默算错**）。
