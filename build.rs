//! 链接两套数值库 + **从 SDK 头文件自动生成 Sparse 布局常量**。
//!
//! # 为什么是两套
//!
//! `[实测]` 用 `dlopen` 逐个探测：
//!
//! | 符号 | Accelerate 主框架 | arpack_bundle |
//! |---|---|---|
//! | `dgeev_` / `dgetrf_` / `dgetrs_` | ✅ | ✅ |
//! | `dnaupd_` / `dneupd_` | ❌ **全无** | ✅ |
//! | **`SparseFactorLU_Double`** / `SparseSolveOpaque_Double` | ✅ **有** | ❌ |
//!
//! ⇒ LAPACK 与**稀疏 LU** 都用系统的（Apple Sparse/Spark，在 Accelerate 里），
//! ARPACK 用仓库自编的那份。
//!
//! # rart-core 里的这一份
//!
//! 从 `sacore/build.rs` 搬来，只改了两处路径：
//! `../../tools/arpack/dist` → `tools/arpack/dist`、`../../tools/superlu/dist` → `tools/superlu/dist`
//! （新仓是**单 crate**，`tools/` 就在仓根）。
//!
//! # 为什么要生成布局常量
//!
//! Apple 的 `SparseMatrix_Double` / `SparseOpaqueFactorization_Double` 是
//! **C 结构体**，Rust 侧要按值传递就必须逐字节对齐。手抄布局会随 SDK 版本漂移，
//! 而且错了的表现是**静默算错**（不是崩溃）。
//! ⇒ 用 `clang` 把 `sizeof`/`offsetof` 编成常量，与 SDK 严格一致。

use std::io::Write;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    // `[PLAN22_6 Phase 2 / S1-A]` 仅在启用 `native-solvers` 时链接 Accelerate / ARPACK / SuperLU
    // 并调用 xcrun/clang 编译 sparse_shim.c；运行时（rart-spatial）及纯 Rust 特征组合零原生依赖。
    if std::env::var_os("CARGO_FEATURE_NATIVE_SOLVERS").is_none() {
        return;
    }
    println!("cargo:rerun-if-env-changed=ARPACK_LIB_DIR");
    println!("cargo:rerun-if-env-changed=SUPERLU_LIB_DIR");

    // LAPACK + Sparse 都在 Accelerate 里
    println!("cargo:rustc-link-lib=framework=Accelerate");
    link_arpack();
    gen_sparse_layout();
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
    link_superlu();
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

/// 用 `clang` 从 SDK 头文件读出 Sparse 结构体的真实布局，生成 Rust 常量。
fn gen_sparse_layout() {
    let out_dir = std::env::var("OUT_DIR").expect("OUT_DIR");
    let out = std::path::Path::new(&out_dir).join("sparse_layout.rs");

    // 找到带 Sparse 头文件的 SDK（CLT 与 Xcode 下路径可能不同）
    let sdk = std::process::Command::new("xcrun")
        .args(["--show-sdk-path"])
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_string());
    let Some(sdk) = sdk else {
        write_fallback(&out);
        return;
    };
    let hdr_dir = format!("{sdk}/System/Library/Frameworks/Accelerate.framework/Versions/A/Frameworks/vecLib.framework/Versions/A/Headers/Sparse");
    if !std::path::Path::new(&hdr_dir).join("Solve.h").exists() {
        write_fallback(&out);
        return;
    }

    let probe = std::env::temp_dir().join(format!("sa_sparse_probe_{}.c", std::process::id()));
    let bin = std::env::temp_dir().join(format!("sa_sparse_probe_{}", std::process::id()));
    let src = r#"
#include <stdio.h>
#include <stddef.h>
#include "Solve.h"
int main(void){
    printf("pub const SPARSE_MATRIX_DOUBLE_SIZE: usize = %zu;\n", sizeof(SparseMatrix_Double));
    printf("pub const SPARSE_MATRIX_STRUCTURE_SIZE: usize = %zu;\n", sizeof(SparseMatrixStructure));
    printf("pub const SPARSE_OPAQUE_FACTORIZATION_DOUBLE_SIZE: usize = %zu;\n", sizeof(SparseOpaqueFactorization_Double));
    printf("pub const SPARSE_SYMBOLIC_FACTOR_OPTIONS_SIZE: usize = %zu;\n", sizeof(SparseSymbolicFactorOptions));
    printf("pub const SPARSE_NUMERIC_FACTOR_OPTIONS_SIZE: usize = %zu;\n", sizeof(SparseNumericFactorOptions));
    printf("pub const OFFSET_MATRIX_STRUCTURE: usize = %zu;\n", offsetof(SparseMatrix_Double, structure));
    printf("pub const OFFSET_MATRIX_DATA: usize = %zu;\n", offsetof(SparseMatrix_Double, data));
    return 0;
}
"#;
    if std::fs::write(&probe, src).is_err() { write_fallback(&out); return }
    let ok = std::process::Command::new("clang")
        .arg("-I").arg(&hdr_dir)
        .arg(&probe).arg("-o").arg(&bin)
        .status().map(|s| s.success()).unwrap_or(false);
    let _ = std::fs::remove_file(&probe);
    if !ok { write_fallback(&out); return }

    let res = std::process::Command::new(&bin).output();
    let _ = std::fs::remove_file(&bin);
    match res {
        Ok(o) if o.status.success() => {
            let mut f = std::fs::File::create(&out).expect("写 layout");
            f.write_all(&o.stdout).expect("写 layout");
            println!("cargo:warning=已从 SDK 生成 Sparse 布局常量");
        }
        _ => write_fallback(&out),
    }
}

/// SDK 不可用时的兜底（数值取自 macOS 15.4 / 26.2 SDK 实测）。
fn write_fallback(out: &std::path::Path) {
    let mut f = std::fs::File::create(out).expect("写 fallback layout");
    f.write_all(br#"
pub const SPARSE_MATRIX_DOUBLE_SIZE: usize = 40;
pub const SPARSE_MATRIX_STRUCTURE_SIZE: usize = 32;
pub const SPARSE_OPAQUE_FACTORIZATION_DOUBLE_SIZE: usize = 104;
pub const SPARSE_SYMBOLIC_FACTOR_OPTIONS_SIZE: usize = 0;
pub const SPARSE_NUMERIC_FACTOR_OPTIONS_SIZE: usize = 0;
pub const OFFSET_MATRIX_STRUCTURE: usize = 0;
pub const OFFSET_MATRIX_DATA: usize = 32;
"#).expect("写 fallback");
    println!("cargo:warning=未能从 SDK 生成 Sparse 布局，使用兜底值");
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
