//! native-solvers uses Accelerate on macOS and the SuperLU bridge on Windows GNU.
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
    println!("cargo:rerun-if-env-changed=SUPERLU_INCLUDE_DIR");
    println!("cargo:rerun-if-env-changed=LAPACK_LIB_DIR");
    println!("cargo:rerun-if-env-changed=CC");
    println!("cargo:rerun-if-env-changed=AR");

    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os != "macos" {
        configure_non_macos(&target_os);
        return;
    }

    // LAPACK + Sparse 都在 Accelerate 里
    println!("cargo:rustc-link-lib=framework=Accelerate");
    link_arpack();
    link_superlu();
    build_sparse_shim();
}

fn configure_non_macos(target_os: &str) {
    let arpack_dir = std::env::var("ARPACK_LIB_DIR").ok().filter(|s| !s.is_empty());
    let superlu_dir = std::env::var("SUPERLU_LIB_DIR").ok().filter(|s| !s.is_empty());
    let lapack_dir = std::env::var("LAPACK_LIB_DIR").ok().filter(|s| !s.is_empty());

    if arpack_dir.is_none() && superlu_dir.is_none() {
        println!(
            "cargo:warning=rart-core 的 `native-solvers` 特性在非 macOS 目标 `{target_os}` 上未配置 ARPACK_LIB_DIR / SUPERLU_LIB_DIR；\
             如需使用原生求解器，请设置 ARPACK_LIB_DIR 与 SUPERLU_LIB_DIR，\
             或使用纯 Rust 特征集 `--no-default-features --features \"render,hrtf,pose,runtime\"`。"
        );
        return;
    }

    let mut search_dirs: Vec<std::path::PathBuf> = Vec::new();
    for dir in [&superlu_dir, &arpack_dir, &lapack_dir].into_iter().flatten() {
        let p = std::path::PathBuf::from(dir);
        if !search_dirs.iter().any(|d| d == &p) {
            search_dirs.push(p);
        }
    }

    // Windows GNU 下直接把整个 MSYS2/MinGW `lib/` 加进 `-L` 会遮蔽 rustup self-contained
    // 的 `libmingw32.a`/`libmsvcrt.a`/`libmingwex.a` 导致 `crt2.o` 链接失败。
    // 将所需的数值库（优先 `.dll.a` 导入库）单独暂存到 `OUT_DIR/native_libs` 再传 `-L`。
    let out_dir = std::path::PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR"));
    let stage_dir = out_dir.join("native_libs");
    let use_stage = target_os == "windows";
    if use_stage {
        std::fs::create_dir_all(&stage_dir).expect("创建 OUT_DIR/native_libs 失败");
        println!("cargo:rustc-link-search=native={}", stage_dir.display());
    } else {
        for p in &search_dirs {
            println!("cargo:rustc-link-search=native={}", p.display());
        }
    }

    // 先编译并链接 C 桥接静态库（GNU 链接器要求依赖方在前、被依赖库在后）
    if superlu_dir.is_some() {
        build_superlu_shim(&search_dirs);
    }

    if superlu_dir.is_some() {
        if !use_stage || stage_lib(&search_dirs, &stage_dir, "superlu") {
            println!("cargo:rustc-link-lib=superlu");
        } else {
            println!("cargo:warning=在 SUPERLU_LIB_DIR 中找不到 superlu 库文件");
        }
    }
    if arpack_dir.is_some() {
        if !use_stage || stage_lib(&search_dirs, &stage_dir, "arpack") {
            println!("cargo:rustc-link-lib=arpack");
        } else {
            println!("cargo:warning=在 ARPACK_LIB_DIR 中找不到 arpack 库文件");
        }
    }
    let lapack_staged = if use_stage {
        stage_lib(&search_dirs, &stage_dir, "lapack")
    } else {
        lapack_dir.is_some() || has_lib_in_dirs(&search_dirs, "lapack")
    };
    if lapack_staged {
        println!("cargo:rustc-link-lib=lapack");
    } else if arpack_dir.is_some() {
        println!("cargo:warning=未在搜索目录中找到 lapack 库（dgeev_/dgetrf_/dgetrs_ 需要 lapack；可设置 LAPACK_LIB_DIR）");
    }
    let blas_staged = if use_stage {
        stage_lib(&search_dirs, &stage_dir, "blas")
    } else {
        has_lib_in_dirs(&search_dirs, "blas")
    };
    if blas_staged {
        println!("cargo:rustc-link-lib=blas");
    }
}

fn find_lib_file(dirs: &[std::path::PathBuf], name: &str) -> Option<std::path::PathBuf> {
    let candidates = [
        format!("lib{name}.dll.a"),
        format!("{name}.dll.lib"),
        format!("{name}.lib"),
        format!("lib{name}.a"),
        format!("lib{name}.so"),
    ];
    for d in dirs {
        for c in &candidates {
            let p = d.join(c);
            if p.exists() {
                return Some(p);
            }
        }
    }
    None
}

fn stage_lib(dirs: &[std::path::PathBuf], stage_dir: &std::path::Path, name: &str) -> bool {
    let Some(src) = find_lib_file(dirs, name) else {
        return false;
    };
    println!("cargo:rerun-if-changed={}", src.display());
    let dst = stage_dir.join(src.file_name().expect("lib file name"));
    let needs_copy = match (std::fs::metadata(&src), std::fs::metadata(&dst)) {
        (Ok(sm), Ok(dm)) => sm.len() != dm.len() || sm.modified().ok() != dm.modified().ok(),
        _ => true,
    };
    if needs_copy {
        std::fs::copy(&src, &dst).unwrap_or_else(|e| {
            panic!("复制 {} 到 {} 失败: {e}", src.display(), dst.display())
        });
    }
    true
}

fn has_lib_in_dirs(dirs: &[std::path::PathBuf], name: &str) -> bool {
    find_lib_file(dirs, name).is_some()
}

fn find_tool(env_var: &str, search_dirs: &[std::path::PathBuf], names: &[&str]) -> Option<std::path::PathBuf> {
    if let Ok(val) = std::env::var(env_var) {
        if !val.trim().is_empty() {
            return Some(std::path::PathBuf::from(val));
        }
    }
    for dir in search_dirs {
        if let Some(prefix) = dir.parent() {
            let bin = prefix.join("bin");
            for &name in names {
                let exe = bin.join(if cfg!(windows) { format!("{name}.exe") } else { name.to_string() });
                if exe.exists() {
                    return Some(exe);
                }
            }
        }
    }
    for &name in names {
        let ok = std::process::Command::new(name)
            .arg("--version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false);
        if ok {
            return Some(std::path::PathBuf::from(name));
        }
    }
    None
}

fn find_superlu_include(search_dirs: &[std::path::PathBuf]) -> Option<std::path::PathBuf> {
    if let Ok(inc) = std::env::var("SUPERLU_INCLUDE_DIR") {
        let p = std::path::PathBuf::from(inc);
        if p.join("slu_ddefs.h").exists() {
            return Some(p);
        }
    }
    for dir in search_dirs {
        if let Some(prefix) = dir.parent() {
            for rel in ["include/superlu", "include"] {
                let p = prefix.join(rel);
                if p.join("slu_ddefs.h").exists() {
                    return Some(p);
                }
            }
        }
    }
    for fallback in ["/usr/include/superlu", "/usr/local/include/superlu"] {
        let p = std::path::PathBuf::from(fallback);
        if p.join("slu_ddefs.h").exists() {
            return Some(p);
        }
    }
    None
}

fn build_superlu_shim(search_dirs: &[std::path::PathBuf]) {
    let out_dir = std::env::var("OUT_DIR").expect("OUT_DIR");
    let src = std::path::Path::new(&std::env::var("CARGO_MANIFEST_DIR").unwrap())
        .join("src/shim/superlu_shim.c");
    if !src.exists() {
        println!("cargo:warning=找不到 {}，SuperLU 桥接将不可用", src.display());
        return;
    }
    println!("cargo:rerun-if-changed={}", src.display());

    let Some(inc_dir) = find_superlu_include(search_dirs) else {
        println!("cargo:warning=找不到 SuperLU 头文件 slu_ddefs.h（可设置 SUPERLU_INCLUDE_DIR）");
        return;
    };
    let Some(cc) = find_tool("CC", search_dirs, &["gcc", "cc", "clang"]) else {
        println!("cargo:warning=找不到 C 编译器（CC / gcc / cc / clang），无法编译 superlu_shim.c");
        return;
    };
    let Some(ar) = find_tool("AR", search_dirs, &["ar", "gcc-ar", "llvm-ar"]) else {
        println!("cargo:warning=找不到归档工具（AR / ar），无法打包 libsuperlu_shim.a");
        return;
    };

    let obj = std::path::Path::new(&out_dir).join("superlu_shim.o");
    let mut cmd = std::process::Command::new(&cc);
    if let Some(cc_bin) = cc.parent() {
        if !cc_bin.as_os_str().is_empty() {
            let cur = std::env::var_os("PATH").unwrap_or_default();
            let mut paths = vec![cc_bin.to_path_buf()];
            paths.extend(std::env::split_paths(&cur));
            if let Ok(joined) = std::env::join_paths(paths) {
                cmd.env("PATH", joined);
            }
        }
    }
    let cc_out = cmd
        .args(["-O2", "-Wall", "-Wextra", "-c", "-o"])
        .arg(&obj)
        .arg(format!("-I{}", inc_dir.display()))
        .arg(&src)
        .output();
    match cc_out {
        Ok(o) if o.status.success() => {}
        Ok(o) => {
            let stderr = String::from_utf8_lossy(&o.stderr);
            panic!("编译 superlu_shim.c 失败（{}）:\n{stderr}", cc.display());
        }
        Err(e) => panic!("无法执行 C 编译器 {}: {e}", cc.display()),
    }

    let lib = std::path::Path::new(&out_dir).join("libsuperlu_shim.a");
    let _ = std::fs::remove_file(&lib);
    let ar_out = std::process::Command::new(&ar)
        .arg("crs")
        .arg(&lib)
        .arg(&obj)
        .output();
    match ar_out {
        Ok(o) if o.status.success() => {}
        Ok(o) => {
            let stderr = String::from_utf8_lossy(&o.stderr);
            panic!("打包 libsuperlu_shim.a 失败（{}）:\n{stderr}", ar.display());
        }
        Err(e) => panic!("无法执行归档工具 {}: {e}", ar.display()),
    }

    println!("cargo:rustc-link-search=native={out_dir}");
    println!("cargo:rustc-link-lib=static=superlu_shim");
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
