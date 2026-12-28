//! 链接两套数值库 + 编译 `src/shim/sparse_shim.c`（`native-solvers` 特性，短期锁定 macOS）。
//!
//! # 为什么是两套
//!
//! | 符号 | Accelerate 主框架 | arpack_bundle |
//! |---|---|---|
//! | `dgeev_` / `dgetrf_` / `dgetrs_` | ✅ | ✅ |
//! | `dnaupd_` / `dneupd_` | ❌ **全无** | ✅ |
//! | **`SparseFactorLU_Double`** / `SparseSolveOpaque_Double` | ✅ **有** | ❌ |
//!
//! ⇒ LAPACK 与**稀疏 LU** 都用系统的（Apple Sparse/Spark，在 Accelerate 里），
//! ARPACK / SuperLU 用仓库自编的 `@rpath` 动态库。

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    // `[PLAN22_6 Phase 2 / S1-A]` 仅在启用 `native-solvers` 时链接 Accelerate / ARPACK / SuperLU
    // 并调用 xcrun/clang 编译 sparse_shim.c；运行时（rart-spatial）及纯 Rust 特征组合零原生依赖。
    if std::env::var_os("CARGO_FEATURE_NATIVE_SOLVERS").is_none() {
        return;
    }
    println!("cargo:rerun-if-env-changed=ARPACK_LIB_DIR");
    println!("cargo:rerun-if-env-changed=SUPERLU_LIB_DIR");

    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os != "macos" {
        println!(
            "cargo:warning=rart-core 的 `native-solvers` 特性在非 macOS 目标 `{target_os}` 上跳过 Apple Accelerate/macOS dylib 链接；\
             如需使用外部 ARPACK/SuperLU，请通过 ARPACK_LIB_DIR / SUPERLU_LIB_DIR 提供本平台库，\
             或使用纯 Rust 特征集 `--no-default-features --features \"render,hrtf,pose,runtime\"`。"
        );
        if let Ok(dir) = std::env::var("ARPACK_LIB_DIR") {
            println!("cargo:rustc-link-search=native={dir}");
            println!("cargo:rustc-link-lib=arpack");
        }
        if let Ok(dir) = std::env::var("SUPERLU_LIB_DIR") {
            println!("cargo:rustc-link-search=native={dir}");
            println!("cargo:rustc-link-lib=superlu");
        }
        return;
    }

    // LAPACK + Sparse 都在 Accelerate 里
    println!("cargo:rustc-link-lib=framework=Accelerate");
    link_arpack();
    link_superlu();
    build_sparse_shim();
}

fn link_arpack() {
    let dir = std::env::var("ARPACK_LIB_DIR").unwrap_or_else(|_| {
        let m = std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR");
        format!("{m}/tools/arpack/dist")
    });
    let lib = std::path::Path::new(&dir).join("libarpack_bundle.dylib");
    if !lib.exists() {
        println!(
            "cargo:warning=找不到 {}，ArpackSolver 将无法链接（可用 ARPACK_LIB_DIR 指定）",
            lib.display()
        );
        return;
    }
    println!("cargo:rustc-link-search=native={dir}");
    println!("cargo:rustc-link-lib=dylib=arpack_bundle");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{dir}");
    println!("cargo:rerun-if-changed={dir}");
}

/// 链接自编的 SuperLU（`tools/superlu/dist/libsuperlu.dylib`）。
///
/// 找不到就只打 warning：Apple 后端仍然可用（`--lu apple` 是默认）。
fn link_superlu() {
    let dir = std::env::var("SUPERLU_LIB_DIR").unwrap_or_else(|_| {
        let here = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        here.join("tools/superlu/dist").to_string_lossy().to_string()
    });
    let lib = std::path::Path::new(&dir).join("libsuperlu.dylib");
    if !lib.exists() {
        println!("cargo:warning=找不到 {}（SuperLU 后端不可用；跑 tools/superlu/build_superlu.sh）",
                 lib.display());
        return;
    }
    println!("cargo:rustc-link-search=native={dir}");
    println!("cargo:rustc-link-lib=dylib=superlu");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{dir}");
    println!("cargo:rerun-if-changed={dir}");
}

/// 编译 `src/shim/sparse_shim.c`。
///
/// # 为什么用 C 而不是在 Rust 里拼结构体
///
/// `SparseSymbolicFactorOptions` 里有 `.malloc`/`.free` **函数指针**，
/// 全零会让库内部调空指针 ⇒ SIGSEGV。
/// `[实测]` 我在 Rust 里复制结构体布局时踩到了这个坑。
///
/// ⇒ 让 C 侧 include 官方头文件构造选项，Rust 只拿「不透明句柄」。
/// 这样布局永远与 SDK 一致，也不需要手工维护 `sizeof`/`offsetof`。
fn build_sparse_shim() {
    let out_dir = std::env::var("OUT_DIR").expect("OUT_DIR");
    let src = std::path::Path::new(&std::env::var("CARGO_MANIFEST_DIR").unwrap())
        .join("src/shim/sparse_shim.c");
    if !src.exists() {
        println!("cargo:warning=找不到 {}，稀疏 LU 将不可用", src.display());
        return;
    }
    println!("cargo:rerun-if-changed={}", src.display());

    let sdk = std::process::Command::new("xcrun").args(["--show-sdk-path"]).output()
        .ok().and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_string());
    let Some(sdk) = sdk else {
        println!("cargo:warning=找不到 SDK，稀疏 LU 将不可用");
        return;
    };
    let hdr = format!("{sdk}/System/Library/Frameworks/Accelerate.framework/Versions/A/Frameworks/vecLib.framework/Versions/A/Headers/Sparse");

    let obj = std::path::Path::new(&out_dir).join("sparse_shim.o");
    let ok = std::process::Command::new("clang")
        .args(["-O2", "-c", "-o"]).arg(&obj)
        .arg(format!("-I{hdr}"))
        .arg(&src)
        .status().map(|s| s.success()).unwrap_or(false);
    if !ok {
        println!("cargo:warning=编译 sparse_shim.c 失败，稀疏 LU 将不可用");
        return;
    }
    let lib = std::path::Path::new(&out_dir).join("libsparse_shim.a");
    let _ = std::fs::remove_file(&lib);
    let ok = std::process::Command::new("ar")
        .arg("crs").arg(&lib).arg(&obj)
        .status().map(|s| s.success()).unwrap_or(false);
    if !ok {
        println!("cargo:warning=打包 libsparse_shim.a 失败");
        return;
    }
    println!("cargo:rustc-link-search=native={out_dir}");
    println!("cargo:rustc-link-lib=static=sparse_shim");
}
