# 夹具来源

| 项 | 值 |
|---|---|
| 文件 | `sadie2_d1_az30_el15.sahrf` |
| 原始数据 | **SADIE II — D1（Neumann KU100 人工头）**，`D1_48K_24bit_256tap_FIR_SOFA.sofa` |
| 下载 | `https://sofacoustics.org/data/database/sadie/D1_48K_24bit_256tap_FIR_SOFA.sofa`（35 MB）|
| 许可 | **Apache-2.0**（Copyright 2018 University of York；许可原文写在 SOFA 的 `License` 属性里）|
| 处理 | `tools/bake_hrtf.py --grid 30 15`（抽成 az 30° / el 15° 的经纬网格，每格取最近实测方向）|
| 规模 | **132 方向 × 320 拍 × 2 耳 × int16 = 169 KB** |
| 采样率 | 48000 Hz |
| 阶段 | `flags=1`（taps 已做 ITD 对齐；`delay` 存每耳残余延迟）|
| 复现 | `uv run --with h5py --with numpy python tools/bake_hrtf.py <sofa> -o out.sahrf --grid 30 15` |

⚠️ 这是**派生产物**（对齐 + int16 量化），不是原始测量。判据只对"本管线前后一致"负责，
不对"等于 SADIE 原始 float64 数据"负责（量化与对齐的偏差在烘焙器的 `--report` 里量过）。
