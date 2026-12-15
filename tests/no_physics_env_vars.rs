//! **架构守卫**（`PLAN22_4` 的 I4）：核心库不许读"会改变结果的"环境变量。
//!
//! # 为什么要有这条测试
//!
//! ART 曾有三个环境变量直接决定产物内容：
//! `RART_VISIBILITY`（可见性口径）、`RART_FILL_EMPTY_DIFFUSE`（补空列）、
//! `RART_DUMP_RAYS`（诊断 dump）。后果：
//!
//! * **同一份输入在不同 shell 里给出不同产物**，而 `.sabundle` 里没有任何记录；
//! * 我本人在一天之内用它们做过 6 次对照实验，事后无法确定某个数字是哪个口径算的
//!   （`PLAN22_5 §5.1` 的教训）。
//!
//! ⇒ `ArtOpts` 现在是**显式字段**（`rart-core::room::art::kernel::ArtOpts`），
//! 核心库内部不再读这三个变量；只有 CLI 兼容层 `ArtOpts::from_env_compat()` 会读。
//!
//! 本测试用**源码扫描**守住这条边界（不是行为测试——行为测试没法证明"不存在别的读取点"）。

use std::fs;
use std::path::Path;

/// 允许出现 `env::var` 的位置（都**不影响物理结果**）。
const ALLOWED: &[(&str, &str)] = &[
    // 兼容层与已废弃的便捷函数（过渡期用，明确标注）
    ("src/room/art/kernel.rs", "RART_VISIBILITY"),
    ("src/room/art/kernel.rs", "RART_FILL_EMPTY_DIFFUSE"),
    ("src/room/art/kernel.rs", "RART_DUMP_RAYS"),
    ("src/room/art/sampler.rs", "SACORE_SAMPLER"),
    // 纯调试打印 / 数据目录 / 进度显示：都不改变计算结果
    ("src/room/fem/damping.rs", "SA_DAMP_DEBUG"),
    ("src/room/modart/arpack.rs", "SACORE_ARPACK_DEBUG"),
    ("src/room/modart/sparselu.rs", "SA_DEBUG_FACTOR"),
    // ARPACK 的调试输出：打印/落盘 Z 矩阵，**不进产物**
    ("src/room/modart/arpack.rs", "SACORE_DUMP_Z"),
    ("src/room/modart/arpack.rs", "SACORE_Z_DEBUG"),
    ("src/lib.rs", "RART_DATA_DIR"),
    ("src/progress.rs", "RART_PROGRESS"),
];

fn walk(dir: &Path, out: &mut Vec<std::path::PathBuf>) {
    for e in fs::read_dir(dir).expect("读目录失败").flatten() {
        let p = e.path();
        if p.is_dir() {
            walk(&p, out);
        } else if p.extension().map(|x| x == "rs").unwrap_or(false) {
            out.push(p);
        }
    }
}

#[test]
fn core_does_not_read_physics_env_vars() {
    // `CARGO_MANIFEST_DIR` 是仓库根；只扫 `src/`（测试自身不算）
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    walk(&root, &mut files);
    assert!(files.len() > 20, "只找到 {} 个 .rs，路径可能不对: {root:?}", files.len());

    let mut bad = Vec::new();
    let mut seen = Vec::new();
    for f in &files {
        let rel = f.strip_prefix(Path::new(env!("CARGO_MANIFEST_DIR")))
            .unwrap_or(f).to_string_lossy().replace('\\', "/");
        let txt = fs::read_to_string(f).unwrap();
        for (i, line) in txt.lines().enumerate() {
            if !line.contains("env::var(") {
                continue;
            }
            // 提取 env::var("NAME")
            let Some(rest) = line.split("env::var(").nth(1) else { continue };
            let Some(name) = rest.split('"').nth(1) else { continue };
            seen.push(format!("{rel}:{}:{name}", i + 1));
            if !ALLOWED.iter().any(|(p, n)| *p == rel && *n == name) {
                bad.push(format!("{rel}:{} 读取 {name}", i + 1));
            }
        }
    }

    println!("扫描 {} 个文件，发现 {} 处 env::var：", files.len(), seen.len());
    for s in &seen {
        println!("  {s}");
    }
    assert!(bad.is_empty(),
        "核心库出现了**未列入白名单**的环境变量读取（会改变产物却没有记录）：\n  {}\n\
         修法：改成 `ArtOpts` 之类的显式字段，由 CLI 层映射。", bad.join("\n  "));
}

/// **判据**：`ArtOpts::default()` 必须与"不设任何环境变量"的旧行为一致。
///
/// 这条钉住"默认值不许悄悄变"——它是 P3 改造的安全网。
#[test]
fn art_opts_default_is_the_old_behavior() {
    use rart_core::room::art::kernel::{ArtOpts, Visibility};
    let d = ArtOpts::default();
    assert_eq!(d.visibility, Visibility::Intersect, "默认可见性必须是 intersect（raves 原样）");
    assert!(!d.fill_empty_diffuse, "默认不补空列");
    assert!(d.dump_rays.is_none(), "默认不 dump");
}

/// **判据**：`Visibility::parse` 遇到未知字符串必须返回 `None`（不猜）。
#[test]
fn visibility_parse_rejects_unknown() {
    use rart_core::room::art::kernel::Visibility;
    assert_eq!(Visibility::parse("intersect"), Some(Visibility::Intersect));
    assert_eq!(Visibility::parse("  UNION "), Some(Visibility::Union));
    assert_eq!(Visibility::parse("unionn"), None);
    assert_eq!(Visibility::parse(""), None);
}
