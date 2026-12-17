# rart-core

[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)

**RART Core** is the shared Rust acoustics and spatial-audio DSP engine powering the RART ecosystem:
- **[rart-baker](https://github.com/tk166/rart-baker)** — offline room acoustics baking & verification CLI/library
- **[rart-spatial-renderer](https://github.com/tk166/rart-spatial-renderer)** — real-time binaural renderer & head-tracking host

`rart-core` is strictly algorithmic: no GUI, no audio device drivers, and unidirectional dependency boundaries (`rart-baker → rart-core ← rart-spatial-renderer`).

## What It Includes

| Module | Feature Gate | Capabilities |
|---|---|---|
| `geom` | `geom` | OBJ loader, CSG deduplication, voxel cavity extraction, 1st/multi-order image-source early reflections, diffraction edge extraction, BVH ray tracing |
| `room` | `room` | Topological per-component inward-normal validation (ray-parity nesting), Acoustic Radiance Transfer (ART) form-factor integration, MoD-ART modal decomposition & EDC T30/T20 fitting, ISO 9613-1 air absorption, low-frequency FEM pressure modes (`fem_modes`), material absorption & scattering |
| `render` | `render` | Pure-Rust 6-path streaming acoustic engine (`StreamEngine`), binaural spatializer (`SpatialRenderer`), 16-ch orthogonal FDN late reverberation (`FdnLate` + `conserve_first_order`), LR-4 / Butterworth crossover filtering, UTD/BTM single & 3D double diffraction, directional source patterns |
| `hrtf` | `hrtf` | `.sahrf` HRTF container, spherical grid O(1) LUT k-NN interpolation, windowed-sinc fractional delay, automatic multi-rate HRTF resampling, zero-allocation partitioned convolution with clickless crossfade |
| `pose` | `pose` | 6-DoF/3-DoF head-tracking frame codec (`saheadpose` v3), Madgwick/complementary `Fusion` with soft gyro-rate gating, single-channel `YawAnchor` smooth recentering, drift & mode telemetry |
| `runtime` | `runtime` | Lock-free SPSC pose queue, fixed-buffer delay & slew-rate limiting, threshold-based HRIR update scheduling |
| `bundle` | `bundle` | Portable `.sabundle` v1.1 contract between Baker and Renderer (geometry, materials, poles/EDC, optional `kernels` & `fem_modes.bin`, canonical `Geometry::geom_hash`) |
| `metrics` | `metrics` | ISO 3382-1 room acoustic metrics: EDT, T20, T30, C50, C80, D50, Ts, G, IACC |
| `verify` | `verify` | Analytic Sabine/Eyring benchmarks and scattering verification helpers |

### Compile-Time Feature Isolation

| Feature | External Crates | Native FFI | Target Consumer |
|---|---|---|---|
| `--no-default-features` | None | None | Minimal `Error` / `Result` |
| `default` (`geom`, `bundle`, `metrics`) | `geo`, `serde`, `serde_json` | None | Bundle inspection & ISO 3382-1 metrics |
| `render`, `hrtf`, `pose`, `runtime` | `geo`, `serde`, `serde_json` | **None (100% pure Rust)** | `rart-spatial-renderer` |
| `room` (includes `native-solvers`) | `geo`, `serde`, `serde_json` | ARPACK / SuperLU / Accelerate | `rart-baker` |
| `full` | All above | Optional native solvers | Full test suite & `rart-eval` |

## How to Use

### Add as a Cargo Dependency

```toml
# For real-time rendering (pure Rust, zero native FFI)
rart-core = { path = "../rart-core", default-features = false, features = ["render", "hrtf", "pose", "runtime"] }

# For offline room baking (ART / MoD-ART / FEM)
rart-core = { path = "../rart-core", default-features = false, features = ["room", "metrics"] }
```

### Build & Test

```bash
# Verify zero-dependency minimal build
cargo build --no-default-features

# Run pure-Rust renderer / HRTF / pose / runtime tests (no native FFI required)
cargo test --no-default-features --features "render,hrtf,pose,runtime" --lib

# Run full test suite (300+ unit & integration tests, requires native solvers on macOS)
cargo test --features full --lib
```

### Native Solvers Note (macOS, `native-solvers` feature only)

When `room` / `native-solvers` is enabled, `build.rs` links macOS `Accelerate` (auto-probed from the SDK headers via `src/shim/sparse_shim.c`) and optional bundled libraries in `tools/arpack/dist` and `tools/superlu/dist`. Without `native-solvers`, `build.rs` exits immediately with zero C/Fortran toolchain requirements.

## License

Licensed under the **GNU General Public License v3.0 or later (`GPL-3.0-or-later`)**. See [LICENSE](LICENSE) for the full text. Any distribution or derivative work must be released under the terms of GPL-3.0.
