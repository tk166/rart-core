//! 统一场景契约：听者 + 多声源摆位（世界坐标，米）。
//!
//! `[PLAN21 §5.1 / PLAN23_1 Phase D]` 上移至 `rart-core::scene`，
//! 作为 `rart-baker` 与 `rart-spatial` 之间的唯一场景模型真源。

use serde::{Deserialize, Serialize};

/// 场景中的单个声源。
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Source {
    pub name: String,
    /// 世界坐标（米）
    pub pos: [f64; 3],
    /// 相对增益（dB）
    #[serde(default)]
    pub gain_db: f64,
}

/// 房间场景：听者位置 + 任意数量声源。
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Scene {
    /// 听者位置（米）。朝向由实时头追/位姿源决定。
    pub listener: [f64; 3],
    pub sources: Vec<Source>,
}

impl Default for Scene {
    fn default() -> Self {
        Self {
            listener: [1.0, 0.0, 0.0],
            sources: vec![Source {
                name: "src0".into(),
                pos: [-1.0, 0.0, 0.0],
                gain_db: 0.0,
            }],
        }
    }
}

impl Scene {
    pub fn from_json_str(txt: &str) -> Result<Self, String> {
        let s: Self = serde_json::from_str(txt).map_err(|e| format!("解析场景 JSON 失败: {e}"))?;
        s.validate()?;
        Ok(s)
    }

    pub fn from_json_file(p: impl AsRef<std::path::Path>) -> Result<Self, String> {
        let p = p.as_ref();
        let txt = std::fs::read_to_string(p).map_err(|e| format!("读 {} 失败: {e}", p.display()))?;
        Self::from_json_str(&txt).map_err(|e| format!("{}：{e}", p.display()))
    }

    pub fn to_json_pretty(&self) -> String {
        serde_json::to_string_pretty(self).unwrap_or_default()
    }

    pub fn source(&self, i: usize) -> Option<&Source> {
        self.sources.get(i)
    }

    /// 校验坐标与增益有限性。
    pub fn validate(&self) -> Result<(), String> {
        if self.listener.iter().any(|v| !v.is_finite()) {
            return Err(format!("listener 坐标含非有限值: {:?}", self.listener));
        }
        for (i, s) in self.sources.iter().enumerate() {
            if s.pos.iter().any(|v| !v.is_finite()) {
                return Err(format!("sources[{i}] ({}) 坐标含非有限值: {:?}", s.name, s.pos));
            }
            if !s.gain_db.is_finite() {
                return Err(format!("sources[{i}] ({}) gain_db 非有限: {}", s.name, s.gain_db));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scene_json_roundtrip_and_validation() {
        let s = Scene {
            listener: [2.0, 1.5, 1.2],
            sources: vec![
                Source { name: "left".into(), pos: [2.0, 2.5, 1.2], gain_db: -3.0 },
                Source { name: "right".into(), pos: [2.0, 0.5, 1.2], gain_db: 0.0 },
            ],
        };
        let j = s.to_json_pretty();
        let back = Scene::from_json_str(&j).expect("parse scene");
        assert_eq!(back, s);

        let mut bad = s.clone();
        bad.sources[0].gain_db = f64::NAN;
        assert!(bad.validate().is_err());
    }
}
