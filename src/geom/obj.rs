//! OBJ 读写（只支持我们用到的那一小撮语法）。
//!
//! 命名约定与烘焙链路一致：`usemtl Patch_<k>_Mat_<材质名>`。
//! `Patch_` 给出 patch 号（1 起），`_Mat_` 之后是材质名。

use std::collections::BTreeMap;
use std::path::Path;

#[derive(Debug, Clone, Default)]
pub struct MeshData {
    pub verts: Vec<[f64; 3]>,
    /// 每个三角形的三个顶点索引（0 起）
    pub faces: Vec<[u32; 3]>,
    /// 每个三角形的材质名
    pub mats: Vec<String>,
    /// 每个三角形的 patch 号（0 起；没有 `Patch_` 前缀时按出现顺序编号）
    pub patches: Vec<u32>,
}

impl MeshData {
    pub fn area(&self, t: usize) -> f64 {
        let [a, b, c] = self.tri(t);
        let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let n = cross(e1, e2);
        0.5 * norm(n)
    }
    pub fn tri(&self, t: usize) -> [[f64; 3]; 3] {
        let f = self.faces[t];
        [self.verts[f[0] as usize], self.verts[f[1] as usize], self.verts[f[2] as usize]]
    }
    pub fn num_triangles(&self) -> usize { self.faces.len() }
}

pub fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
pub fn norm(a: [f64; 3]) -> f64 { (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt() }

/// 原始 OBJ 解析结果：保留每个三角形的 `usemtl` 原始字符串，供 `MeshData` 与 `prep::Mesh` 共用。
#[derive(Debug, Clone, Default)]
pub struct RawObj {
    pub verts: Vec<[f64; 3]>,
    /// 每个三角形的三个顶点索引（0 起）
    pub faces: Vec<[u32; 3]>,
    /// 每个三角形对应的原始 `usemtl` 名称（未声明时为 `"default"`）
    pub raw_mtls: Vec<String>,
}

/// 唯一 OBJ 文本解析器（`PLAN22_6 Phase 3 / S1-C` 统一入口）：
/// 解析 `v`、`usemtl` 与 `f`（支持 `v/vt/vn`、负索引与多边形扇形三角化）。
pub fn parse_obj_raw(txt: &str) -> Result<RawObj, String> {
    let mut out = RawObj::default();
    let mut cur_mtl = String::from("default");
    for line in txt.lines() {
        let l = line.split('#').next().unwrap_or("").trim();
        if l.is_empty() { continue }
        let mut it = l.split_whitespace();
        match it.next() {
            Some("v") => {
                let mut c = [0.0f64; 3];
                for coord in &mut c {
                    *coord = it.next().ok_or("顶点坐标不足 3 个")?
                        .parse().map_err(|e| format!("顶点解析失败: {e}"))?;
                }
                out.verts.push(c);
            }
            Some("usemtl") => {
                // 保留材质名中的空格（避免按空白截断含空格的材质名）
                let rest = l.strip_prefix("usemtl").unwrap_or("").trim();
                cur_mtl = if rest.is_empty() { "default".to_string() } else { rest.to_string() };
            }
            Some("f") => {
                let nv = out.verts.len() as i64;
                let mut idx = Vec::new();
                for tok in it {
                    let head = tok.split('/').next().unwrap_or("");
                    if head.is_empty() { continue }
                    let raw: i64 = head
                        .parse()
                        .map_err(|_| format!("OBJ 面顶点下标无法解析: {tok:?}"))?;
                    let zero_based = if raw < 0 { nv + raw } else { raw - 1 };
                    if zero_based < 0 || zero_based >= nv {
                        return Err(format!(
                            "OBJ 面顶点下标 {raw} 越界（当前仅定义了 {nv} 个顶点）"
                        ));
                    }
                    idx.push(zero_based as u32);
                }
                for k in 1..idx.len().saturating_sub(1) {
                    out.faces.push([idx[0], idx[k], idx[k + 1]]);
                    out.raw_mtls.push(cur_mtl.clone());
                }
            }
            _ => {}
        }
    }
    Ok(out)
}

/// 从磁盘读取原始 OBJ（唯一文件解析入口）。
pub fn load_obj_raw(path: &Path) -> Result<RawObj, String> {
    let txt = std::fs::read_to_string(path)
        .map_err(|e| format!("读 {} 失败: {e}", path.display()))?;
    parse_obj_raw(&txt)
}

/// 读 OBJ 为 [`MeshData`]。`usemtl` 里解析 `Patch_<k>_Mat_<name>`。
pub fn load_obj(path: &Path) -> Result<MeshData, String> {
    let raw = load_obj_raw(path)?;
    let mut m = MeshData {
        verts: raw.verts,
        faces: raw.faces,
        mats: Vec::with_capacity(raw.raw_mtls.len()),
        patches: Vec::with_capacity(raw.raw_mtls.len()),
    };
    let mut patch_ids: BTreeMap<String, u32> = BTreeMap::new();
    for mtl in &raw.raw_mtls {
        let (cur_patch, cur_mat) = if let Some(rest) = mtl.strip_prefix("Patch_") {
            if let Some((k, tail)) = rest.split_once("_Mat_") {
                (k.parse::<u32>().unwrap_or(1).saturating_sub(1), tail.to_string())
            } else {
                let next = patch_ids.len() as u32;
                let p = *patch_ids.entry(mtl.clone()).or_insert(next);
                (p, rest.to_string())
            }
        } else if let Some((_, tail)) = mtl.split_once("_Mat_") {
            let next = patch_ids.len() as u32;
            let p = *patch_ids.entry(mtl.clone()).or_insert(next);
            (p, tail.to_string())
        } else {
            let next = patch_ids.len() as u32;
            let p = *patch_ids.entry(mtl.clone()).or_insert(next);
            (p, mtl.clone())
        };
        m.patches.push(cur_patch);
        m.mats.push(cur_mat);
    }
    Ok(m)
}

/// 写 OBJ：每个三角一行 `usemtl Patch_<k+1>_Mat_<材质>`。
pub fn write_obj(path: &Path, m: &MeshData) {
    let mut out = String::with_capacity(m.verts.len() * 40 + m.faces.len() * 40);
    for v in &m.verts {
        out.push_str(&format!("v {:.6} {:.6} {:.6}\n", v[0], v[1], v[2]));
    }
    for t in 0..m.faces.len() {
        let f = m.faces[t];
        out.push_str(&format!("usemtl Patch_{}_Mat_{}\n", m.patches[t] + 1, m.mats[t]));
        out.push_str(&format!("f {} {} {}\n", f[0] + 1, f[1] + 1, f[2] + 1));
    }
    std::fs::write(path, out).ok();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_obj_raw_handles_quad_fan_and_usemtl() {
        let txt = "\
# comment
v 0 0 0
v 1 0 0
v 1 1 0
v 0 1 0
usemtl Patch_2_Mat_wood
f 1/1/1 2/2/1 3/3/1 4/4/1
";
        let raw = parse_obj_raw(txt).unwrap();
        assert_eq!(raw.verts.len(), 4);
        assert_eq!(raw.faces, vec![[0, 1, 2], [0, 2, 3]]);
        assert_eq!(raw.raw_mtls, vec!["Patch_2_Mat_wood", "Patch_2_Mat_wood"]);
    }

    #[test]
    fn parse_obj_raw_rejects_oob_index_and_keeps_spaced_material_name() {
        let ok_txt = "v 0 0 0\nv 1 0 0\nv 0 1 0\nusemtl Gypsum Board 12mm\nf 1 2 3\n";
        let raw = parse_obj_raw(ok_txt).unwrap();
        assert_eq!(raw.raw_mtls, vec!["Gypsum Board 12mm"]);

        let oob_txt = "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 99\n";
        assert!(parse_obj_raw(oob_txt).is_err(), "越界顶点下标必须报错");
    }
}
