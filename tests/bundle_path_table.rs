//! 路径表（`PathTable`）的契约测试。
//!
//! 这个结构是为了修一个**实测**出来的坑：`indexing` 里出现一个 `-1`
//! 就让 RAC 输出恒为零。相关机制见 `crates/README.md`。

use rart_core::sabundle::*;
use std::collections::BTreeMap;

fn poles(n_slots: usize, n_modes: usize) -> Poles {
    Poles {
        modes: (0..n_modes)
            .map(|i| Mode {
                band: (i % 5) as u32 + 1,
                t60: 1.5 - i as f64 * 0.1,
                left: vec![0.5; n_slots],
                right: vec![0.5; n_slots],
            })
            .collect(),
        modes_per_band: BTreeMap::new(),
        paths: None,
    }
}

/// 2 个 patch 的小例子：4 对，其中对角线（2 个）是「无效对」。
fn two_patch_table() -> PathTable {
    // pair 0=(0,0) 无效, 1=(0,1) 有效, 2=(1,0) 有效, 3=(1,1) 无效
    // ⇒ 2 个无效对，各给一个专属槽位（槽 2、槽 3）
    PathTable {
        pairs: vec![Some(2), Some(0), Some(1), Some(3)],
        num_slots: 4,
        num_valid_pairs: 4,
        planar_slots: 2,
    }
}

#[test]
fn table_matches_indexing() {
    let t = two_patch_table();
    let idx = vec![2, 0, 1, 3];
    assert!(t.check(&idx, 2).is_ok());
}

/// 路径表与 `indexing` 不一致时必须报错（否则运行时槽位错配，静默算错）。
#[test]
fn mismatch_with_indexing_is_rejected() {
    let t = two_patch_table();
    let bad = vec![2, 0, 1, -1]; // 最后一格不一致
    let e = t.check(&bad, 2).unwrap_err();
    assert!(e.contains("不一致"), "{e}");
}

#[test]
fn wrong_pair_count_is_rejected() {
    let mut t = two_patch_table();
    t.pairs.pop();
    assert!(t.check(&[2, 0, 1], 2).is_err());
}

#[test]
fn wrong_num_valid_pairs_is_rejected() {
    let mut t = two_patch_table();
    t.num_valid_pairs = 99;
    assert!(t.check(&[2, 0, 1, 3], 2).is_err());
}

/// `from_indexing` 的槽位 = indexing 的值，`-1` → `None`。
#[test]
fn from_indexing_maps_slots() {
    let t = PathTable::from_indexing(&[2, 0, 1, -1], 4);
    assert_eq!(t.pairs, vec![Some(2), Some(0), Some(1), None]);
    assert_eq!(t.num_valid_pairs, 3);
    assert_eq!(t.num_slots, 4);
}

/// ★ 核心回归：用路径表转 RAC 布局时，**不允许出现 `-1`**。
///
/// 这是那个坑的直接判据：`-1` 会让 RAC 输出恒为零。
#[test]
fn rac_layout_has_no_minus_one() {
    let p = poles(4, 3);
    let t = two_patch_table();
    let lay = p.to_rac_layout_from_table(&t, 2).unwrap();
    assert_eq!(lay.num_paths, 4);
    assert_eq!(lay.num_nodes, 2);
    assert!(
        lay.indexing.iter().all(|&v| v >= 0),
        "RAC 布局里出现了 -1 ⇒ 输出会恒为零：{:?}",
        lay.indexing
    );
}

/// 槽位数与模态向量长度不一致时必须在**转换前**就报错。
#[test]
fn slot_count_must_match_mode_vectors() {
    let p = poles(4, 3);          // 模态向量长 4
    let mut t = two_patch_table();
    t.num_slots = 7;              // 路径表说 7 槽
    let e = p.to_rac_layout_from_table(&t, 2).unwrap_err();
    assert!(e.contains("num_slots"), "{e}");
}

/// 旧产物（无 paths）仍能转换，但调用方要知道它没有真实可见性。
#[test]
fn legacy_without_table_still_converts() {
    let p = poles(4, 2);
    assert!(p.paths.is_none());
    let idx = vec![0, 1, 2, 3];
    let lay = p.to_rac_layout(&idx, 2).unwrap();
    assert_eq!(lay.num_paths, 4);
}
