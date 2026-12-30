//! **测试 fixture 的统一入口**（`S0-A`，2026-12-14）。
//!
//! # 为什么需要它（这是一次事故的产物）
//!
//! `[实测 2026-12-14]` 8 个"与 raves / scipy 逐值对拍"的测试文件里有 **20 个用例
//! 写着 `if !Path::new(&p).exists() { eprintln!("跳过…"); return }`**。
//! 它们依赖 `/tmp/sa_fixture/…`，而那个目录**早已不存在** ⇒
//! 20 个用例**全部静默跳过，却计入 `cargo test` 的 passed**：
//!
//! ```text
//! test result: ok. 309 passed; 0 failed; 1 ignored
//!                        ^^^^^^^^^^ 其中 20 个什么都没测
//! ```
//!
//! ⇒ "全绿"必须能回答「**它测到了被测对象吗**」。
//!
//! # 本模块的两条规矩
//!
//! 1. **缺 fixture ⇒ `panic!`，绝不 `return`**。测试要么真跑，要么由 `#[ignore]` 显式标出。
//! 2. **不许写死 `/tmp`**（`FACT.md`：文档/测试里不许留 `/tmp` 路径）。
//!    根目录由 `RART_FIXTURE_DIR` 环境变量指定，回退到 `261208-sa-temp/raves_fixture`。
//!
//! # 用法
//!
//! ```ignore
//! mod common;
//!
//! #[test]
//! #[ignore = "requires raves fixture: sb12"]
//! fn ssm_matches_raves() {
//!     let p = common::path("sb12/path_delays.csv");
//!     let txt = common::read(&p);
//!     ...
//! }
//! ```

#![allow(dead_code)]

use std::path::{Path, PathBuf};

/// fixture 根目录。
///
/// 优先 `RART_FIXTURE_DIR`；否则回退到本机约定位置（**不是 `/tmp`**）。
pub fn root() -> PathBuf {
    std::env::var("RART_FIXTURE_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            std::env::var_os("RART_DATA_DIR").map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../261208-sa-temp"))
                .join("raves_fixture")
        })
}

/// 拼出 fixture 路径（不检查存在性）。
pub fn path(rel: &str) -> PathBuf {
    root().join(rel)
}

/// 要求某个 fixture **存在**，否则 panic 并给出可操作的补救提示。
pub fn require(rel: &str) -> PathBuf {
    let p = path(rel);
    if p.exists() {
        return p;
    }
    panic!(
        "\n缺 fixture：{}\n\
         \n\
         这不是「跳过」——本测试被 #[ignore] 标出，只有显式 `cargo test -- --ignored` 时才会跑；\n\
         既然跑了，就说明你以为数据在。\n\
         \n\
         补救：\n\
         \x20 1) 用 RART_FIXTURE_DIR=<dir> 指向已有 fixture；或\n\
         \x20 2) 重新生成：见 261204-space-audio/studio/tools/raves_fixture/README.md\n\
         \x20    （uv venv + `pip install \"numpy<2\" \"scipy>=1.14\" raves` + gen_shoebox_env.py）\n",
        p.display()
    )
}

/// 读一个文本 fixture，缺失时 panic（同 [`require`] 的语义）。
pub fn read(rel: &str) -> String {
    let p = require(rel);
    std::fs::read_to_string(&p)
        .unwrap_or_else(|e| panic!("读 fixture {} 失败：{e}", p.display()))
}

/// 读一个二进制 fixture，缺失时 panic。
pub fn read_bytes(rel: &str) -> Vec<u8> {
    let p = require(rel);
    std::fs::read(&p).unwrap_or_else(|e| panic!("读 fixture {} 失败：{e}", p.display()))
}

/// 把 `[a, b, c]` 或 `a\nb\nc` 或 `a, b, c` 统一解析成 `Vec<f64>`。
///
/// `[为什么需要]` raves 与我们的产物在 `path_*.csv` 上格式不同：
/// raves 是一次一行一个数，我们写的是逗号分隔一行。历史上测试只认后者，
/// 于是"换一份 fixture 就崩"。这里两种都吃。
pub fn parse_floats(txt: &str) -> Vec<f64> {
    txt.trim()
        .trim_start_matches('[')
        .trim_end_matches(']')
        .split(|c: char| c == ',' || c.is_whitespace())
        .filter_map(|s| s.trim().parse::<f64>().ok())
        .collect()
}

/// 判断一份 fixture 子树是否齐备（用于在测试**开头**给出统一的可读错误）。
pub fn require_all(rels: &[&str]) {
    let missing: Vec<PathBuf> = rels.iter().map(|r| path(r)).filter(|p| !p.exists()).collect();
    if missing.is_empty() {
        return;
    }
    let list: Vec<String> = missing.iter().map(|p| format!("  - {}", p.display())).collect();
    panic!(
        "\n缺 {} 个 fixture（根目录 {}）：\n{}\n\
         \n补救见 261204-space-audio/studio/tools/raves_fixture/README.md，或设 RART_FIXTURE_DIR。\n",
        missing.len(),
        root().display(),
        list.join("\n")
    );
}

/// 给 `#[ignore]` 用的标准文案，保证 20 处一致、便于 `grep`。
pub fn ignore_reason(name: &str) -> String {
    format!("requires external fixture `{name}`（RART_FIXTURE_DIR 或 261208-sa-temp/raves_fixture）")
}

/// 便捷：把 `Path` 转成 `&str`（老测试的读取函数签名是 `&str`）。
pub fn s(p: &Path) -> String {
    p.to_string_lossy().to_string()
}
