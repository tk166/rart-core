#![cfg(feature = "bundle")]
//! `.sabundle` 的读写往返与完整性校验。

use rart_core::sabundle::*;
use std::collections::BTreeMap;

fn shoebox() -> Bundle {
    // 单位立方体 6 面 × 2 三角形 = 12 三角形，每面一个 patch
    let mut vertices = Vec::new();
    let c = [[0.0f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0],
             [0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [1.0, 1.0, 1.0]];
    for v in c { vertices.extend_from_slice(&v); }
    let quads = [
        [0usize, 1, 2, 3], [4, 6, 5, 7], [0, 4, 1, 5],
        [2, 3, 6, 7], [0, 2, 4, 6], [1, 5, 3, 7],
    ];
    let mut triangles = Vec::new();
    let mut patch_ids = Vec::new();
    let mut material_ids = Vec::new();
    for (p, q) in quads.iter().enumerate() {
        for t in 0..2 {
            let tri = if t == 0 { [q[0], q[1], q[2]] } else { [q[0], q[2], q[3]] };
            triangles.extend(tri.iter().map(|&i| i as u32));
            patch_ids.push(p as u32);
            material_ids.push(0);
        }
    }
    let nt = triangles.len() / 3;
    let mut g = Geometry {
        vertices, triangles, patch_ids, material_ids,
        normals: vec![0.0; nt * 3],
    };
    for t in 0..nt {
        // 简单法向：用三角形两条边叉积归一化
        let idx = |k: usize| -> [f32; 3] {
            let i = g.triangles[t * 3 + k] as usize;
            [g.vertices[i * 3], g.vertices[i * 3 + 1], g.vertices[i * 3 + 2]]
        };
        let (a, b, cc) = (idx(0), idx(1), idx(2));
        let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let v = [cc[0] - a[0], cc[1] - a[1], cc[2] - a[2]];
        let n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
        let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-12);
        g.normals[t * 3] = n[0] / l;
        g.normals[t * 3 + 1] = n[1] / l;
        g.normals[t * 3 + 2] = n[2] / l;
    }

    let mut materials = BTreeMap::new();
    materials.insert("wood".to_string(), Material {
        absorption: vec![0.15, 0.11, 0.10, 0.07, 0.06],
        scattering: vec![0.1; 5],
        transmission_loss: vec![],
    });

    let modes = vec![
        Mode { band: 1, t60: 1.5, left: vec![0.7; 4], right: vec![0.7; 4] },
        Mode { band: 2, t60: 0.8, left: vec![0.5; 4], right: vec![0.5; 4] },
    ];

    Bundle {
        manifest: Manifest {
            version: FORMAT_VERSION,
            created_at: "2026-12-05T00:00:00Z".into(),
            generator: "test".into(),
            files: BTreeMap::new(),
            recipe: Recipe::default(),
        },
        geometry: g,
        materials: Materials { band_centers_hz: vec![250.0, 500.0, 1000.0, 2000.0, 4000.0], materials },
        poles: Poles { modes, modes_per_band: BTreeMap::new(), band_summary: Vec::new(), paths: None },
        kernels: None,
        fem_modes: None,
        topology: Topology { surface_m2: 6.0, volume_m3: 1.0, normals_inward: true, ..Default::default() },
    }
}

#[test]
fn write_read_roundtrip() {
    let dir = std::env::temp_dir().join(format!("sabundle_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let b = shoebox();
    b.write(&dir).unwrap();
    let r = Bundle::read(&dir).unwrap();
    assert_eq!(r.geometry.num_triangles(), 12);
    assert_eq!(r.geometry.num_patches(), 6);
    assert_eq!(r.poles.modes.len(), 2);
    assert_eq!(r.materials.materials.len(), 1);
    assert_eq!(r.manifest.version, FORMAT_VERSION);
    // manifest 应记录所有文件的校验和
    assert!(r.manifest.files.contains_key(Bundle::PATCHES));
    assert!(r.manifest.files.contains_key(Bundle::POLES));
    std::fs::remove_dir_all(&dir).ok();
}

/// 篡改一个字节必须被校验和抓住。
#[test]
fn corruption_is_detected() {
    let dir = std::env::temp_dir().join(format!("sabundle_corrupt_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    shoebox().write(&dir).unwrap();

    // 改 patches.bin 的中间一个字节
    let p = dir.join(Bundle::PATCHES);
    let mut bytes = std::fs::read(&p).unwrap();
    let mid = bytes.len() / 2;
    bytes[mid] ^= 0xFF;
    std::fs::write(&p, &bytes).unwrap();

    let e = Bundle::read(&dir).unwrap_err();
    assert!(e.contains("校验和"), "应报告校验和错误，实际：{e}");
    std::fs::remove_dir_all(&dir).ok();
}

/// major 版本不一致必须拒绝。
#[test]
fn incompatible_major_version_is_rejected() {
    let dir = std::env::temp_dir().join(format!("sabundle_ver_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    shoebox().write(&dir).unwrap();

    let mp = dir.join(Bundle::MANIFEST);
    let mut m: Manifest = serde_json::from_slice(&std::fs::read(&mp).unwrap()).unwrap();
    m.version.major = 999;
    std::fs::write(&mp, serde_json::to_vec_pretty(&m).unwrap()).unwrap();

    let e = Bundle::read(&dir).unwrap_err();
    assert!(e.contains("major"), "应报告版本不兼容，实际：{e}");
    std::fs::remove_dir_all(&dir).ok();
}

/// `Poles::to_rac_layout` 必须产出 RAC 要的一维布局。
#[test]
fn rac_layout_dimensions() {
    let b = shoebox();
    // 6 patch ⇒ 36 路径；这里 fake 成 4 路径以避免构造
    let mut poles = b.poles.clone();
    for m in poles.modes.iter_mut() {
        m.left = vec![0.5; 4];
        m.right = vec![0.5; 4];
    }
    let idx: Vec<i32> = (0..144).map(|i| (i % 4) as i32).collect();
    let lay = poles.to_rac_layout(&idx, 12).unwrap();
    assert_eq!(lay.num_fdns, 2);
    assert_eq!(lay.num_nodes, 12);
    assert_eq!(lay.num_paths, 4);
    assert_eq!(lay.indexing.len(), 144);
    assert_eq!(lay.indexing.len(), 12 * 12);
    assert_eq!(lay.left_eigenvectors.len(), 2 * 4);
    assert_eq!(lay.frequency_indexing, vec![1, 2]);
}

/// 频段编号不能是 0（raves/RAC 都 1 起）。
#[test]
fn band_zero_is_rejected() {
    let mut p = shoebox().poles;
    p.modes[0].band = 0;
    assert!(p.validate(4).is_err());
}

#[test]
fn fnv1a_is_deterministic_and_sensitive() {
    assert_eq!(fnv1a64(b"hello"), fnv1a64(b"hello"));
    assert_ne!(fnv1a64(b"hello"), fnv1a64(b"hellp"));
}

/// 二进制几何的往返。
#[test]
fn geometry_binary_roundtrip() {
    let g = shoebox().geometry;
    let bytes = g.to_bytes();
    let r = Geometry::from_bytes(&bytes).unwrap();
    assert_eq!(r.vertices, g.vertices);
    assert_eq!(r.triangles, g.triangles);
    assert_eq!(r.patch_ids, g.patch_ids);
    assert_eq!(r.material_ids, g.material_ids);
    assert_eq!(r.normals.len(), g.normals.len());
}

/// magic 不对必须拒绝（防止把别的文件当 patches.bin 读）。
#[test]
fn wrong_magic_is_rejected() {
    let mut bytes = shoebox().geometry.to_bytes();
    bytes[0] = b'X';
    assert!(Geometry::from_bytes(&bytes).is_err());
}

/// Phase D 门禁：`.sabundle` 独立 `fem_modes.bin` 往返、三线性插值、`4π` 声压口径与损坏拦截。
#[test]
fn fem_modes_roundtrip_trilinear_and_corruption_check() {
    let dir = std::env::temp_dir().join(format!("rart_fem_modes_rt_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);

    // 2x2x2 规则网格，步长 2.0 m，线性场 ψ_0(x,y,z) = x / 2.0
    let mut psi = vec![0.0f32; 8];
    for k in 0..2 {
        for j in 0..2 {
            for i in 0..2 {
                psi[i + 2 * (j + 2 * k)] = i as f32;
            }
        }
    }
    let fm = FemModes {
        dims: [2, 2, 2],
        origin: [0.0, 0.0, 0.0],
        spacing: 2.0,
        freq_hz: vec![85.0],
        zeta: vec![0.02],
        mass_norm: vec![1e-3],
        psi,
    };
    let mut b = shoebox();
    b.fem_modes = Some(fm);
    b.write(&dir).expect("write bundle with fem_modes");

    let back = Bundle::read(&dir).expect("read bundle with fem_modes");
    let fm2 = back.fem_modes.as_ref().expect("fem_modes 必须存在");
    assert_eq!(fm2.n_modes(), 1);
    assert_eq!(fm2.dims, [2, 2, 2]);
    // 中心点 x=1.0 => 三线性插值应精确为 0.5
    let s = fm2.sample_at([1.0, 1.0, 1.0]);
    assert!((s[0] - 0.5).abs() < 1e-6, "三线性插值应为 0.5，实得 {}", s[0]);

    let pp = fm2.eval_pressure_params([1.0, 1.0, 1.0], [2.0, 1.0, 1.0], 200.0);
    let vp = fm2.eval_volume_velocity_params([1.0, 1.0, 1.0], [2.0, 1.0, 1.0], 200.0);
    assert_eq!(pp.len(), 1);
    assert_eq!(vp.len(), 1);
    let ratio = pp[0].2 / vp[0].2;
    assert!(
        (ratio - 4.0 * std::f64::consts::PI).abs() < 1e-9,
        "声压口径增益与体积速度口径之比必须精确等于 4π，实得 {ratio}"
    );

    // 破坏 fem_modes.bin 必须触发校验和拦截
    let fp = dir.join(Bundle::FEM_MODES);
    let mut raw = std::fs::read(&fp).unwrap();
    raw[20] ^= 0x55;
    std::fs::write(&fp, raw).unwrap();
    assert!(Bundle::read(&dir).is_err(), "损坏的 fem_modes.bin 必须被拦截");

    let _ = std::fs::remove_dir_all(&dir);
}
