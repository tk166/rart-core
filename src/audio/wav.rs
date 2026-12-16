//! 统一 WAV 读写（纯 Rust、零外部依赖，`PLAN22_6 Phase 3 / S1-C`）。
//!
//! - 读取：支持 16/24/32-bit 整数 PCM（tag=1）与 32-bit IEEE float（tag=3），任意声道数（`>= 1`）；
//! - 写出：支持 16-bit PCM（`write_wav_16` / `encode_wav_16`）与 32-bit IEEE float（`write_wav_f32` / `encode_wav_f32`）。

use std::path::Path;

/// 多声道音频缓冲（`f32` 归一化样本，范围通常 `[-1, 1]`）。
#[derive(Debug, Clone)]
pub struct Audio {
    pub fs: f64,
    /// 逐声道样本（`channels[0]` = 左/单声道）
    pub channels: Vec<Vec<f32>>,
}

impl Audio {
    pub fn n_ch(&self) -> usize { self.channels.len() }
    pub fn frames(&self) -> usize { self.channels.first().map_or(0, |c| c.len()) }

    /// 下混成单声道 `f32`（多声道取算术平均）。
    pub fn mono(&self) -> Vec<f32> {
        if self.n_ch() == 0 { return Vec::new() }
        if self.n_ch() == 1 { return self.channels[0].clone() }
        let n = self.frames();
        let inv = 1.0 / self.n_ch() as f32;
        (0..n).map(|i| self.channels.iter().map(|c| c[i]).sum::<f32>() * inv).collect()
    }

    /// 逐声道转为 `f64`（供 ISO 3382 指标评估等双精度路径使用）。
    pub fn channels_f64(&self) -> Vec<Vec<f64>> {
        self.channels.iter().map(|ch| ch.iter().map(|&v| v as f64).collect()).collect()
    }

    /// 下混成单声道 `f64`。
    pub fn mono_f64(&self) -> Vec<f64> {
        if self.n_ch() == 0 { return Vec::new() }
        let n = self.frames();
        let inv = 1.0 / self.n_ch() as f64;
        (0..n).map(|i| self.channels.iter().map(|c| c[i] as f64).sum::<f64>() * inv).collect()
    }
}

#[inline]
fn rd_u32(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}

#[inline]
fn rd_u16(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([b[o], b[o + 1]])
}

/// 解析 RIFF/WAVE 字节流（16/24/32-bit PCM 或 32-bit IEEE float，任意声道数）。
pub fn read_wav(bytes: &[u8]) -> Result<Audio, String> {
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err("不是 RIFF/WAVE".into());
    }
    let (mut pos, mut fmt, mut data) = (12usize, None, None);
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let len = rd_u32(bytes, pos + 4) as usize;
        let body = pos + 8;
        match id {
            b"fmt " => {
                if body + 16 > bytes.len() { return Err("fmt 块截断".into()) }
                fmt = Some((
                    rd_u16(bytes, body) as u32,        // 1=PCM, 3=float
                    rd_u16(bytes, body + 2) as usize,  // 声道数
                    rd_u32(bytes, body + 4) as f64,    // 采样率
                    rd_u16(bytes, body + 14) as usize, // 位深
                ));
            }
            b"data" => data = Some((body, len.min(bytes.len().saturating_sub(body)))),
            _ => {}
        }
        pos = body.saturating_add(len).saturating_add(len & 1);
    }
    let (tag, ch, fs, bits) = fmt.ok_or("缺 fmt 块")?;
    let (off, len) = data.ok_or("缺 data 块")?;
    if ch == 0 { return Err("声道数 0".into()) }
    let bytes_per = bits / 8;
    if bytes_per == 0 { return Err("位深 0".into()) }
    let frames = len / (bytes_per * ch);
    let mut channels = vec![Vec::with_capacity(frames); ch];
    for f in 0..frames {
        for (c, out) in channels.iter_mut().enumerate() {
            let o = off + (f * ch + c) * bytes_per;
            let v = match (tag, bits) {
                (1, 16) => i16::from_le_bytes([bytes[o], bytes[o + 1]]) as f32 / 32768.0,
                (1, 24) => {
                    // 小端 24-bit 有符号补码：左移到高位做算术右移 8 位，保留全部 24 bit 精度与符号位
                    let b = [0, bytes[o], bytes[o + 1], bytes[o + 2]];
                    (i32::from_le_bytes(b) >> 8) as f32 / 8_388_608.0
                }
                (1, 32) => {
                    i32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]) as f32
                        / 2_147_483_648.0
                }
                (3, 32) => f32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]),
                (t, b) => return Err(format!("不支持 tag={t} bits={b}")),
            };
            out.push(v);
        }
    }
    Ok(Audio { fs, channels })
}

/// 编码为 16-bit PCM WAV 字节流（对称 `32768.0` 满量程缩放，保证往返误差 ≤ 1 LSB）。
pub fn encode_wav_16(a: &Audio) -> Vec<u8> {
    let ch = a.n_ch().max(1);
    let frames = a.frames();
    let data_len = frames * ch * 2;
    let mut out = Vec::with_capacity(44 + data_len);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&((36 + data_len) as u32).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&(ch as u16).to_le_bytes());
    out.extend_from_slice(&(a.fs as u32).to_le_bytes());
    out.extend_from_slice(&((a.fs as u32) * ch as u32 * 2).to_le_bytes());
    out.extend_from_slice(&((ch * 2) as u16).to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&(data_len as u32).to_le_bytes());
    for f in 0..frames {
        for c in 0..ch {
            let v = a.channels.get(c).and_then(|x| x.get(f)).copied().unwrap_or(0.0);
            let s = (v.clamp(-1.0, 1.0) * 32768.0).clamp(-32768.0, 32767.0) as i16;
            out.extend_from_slice(&s.to_le_bytes());
        }
    }
    out
}

/// 写 16-bit PCM WAV 文件。
pub fn write_wav_16(a: &Audio, path: &Path) -> Result<(), String> {
    let bytes = encode_wav_16(a);
    std::fs::write(path, bytes).map_err(|e| format!("写 {} 失败: {e}", path.display()))
}

/// 编码为多声道 32-bit IEEE float WAV 字节流（无削波量化，供多带 IR 导出使用）。
pub fn encode_wav_f32(chans: &[Vec<f32>], fs: f64) -> Vec<u8> {
    let ch = chans.len().max(1);
    let frames = chans.first().map_or(0, |c| c.len());
    let data_len = frames * ch * 4;
    let mut out = Vec::with_capacity(44 + data_len);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&((36 + data_len) as u32).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&3u16.to_le_bytes()); // IEEE float
    out.extend_from_slice(&(ch as u16).to_le_bytes());
    out.extend_from_slice(&(fs as u32).to_le_bytes());
    out.extend_from_slice(&((fs as u32) * ch as u32 * 4).to_le_bytes());
    out.extend_from_slice(&((ch * 4) as u16).to_le_bytes());
    out.extend_from_slice(&32u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&(data_len as u32).to_le_bytes());
    for f in 0..frames {
        for c in 0..ch {
            let v = chans.get(c).and_then(|x| x.get(f)).copied().unwrap_or(0.0);
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    out
}

/// 写多声道 32-bit IEEE float WAV 文件。
pub fn write_wav_f32(chans: &[Vec<f32>], fs: f64, path: &Path) -> Result<(), String> {
    let bytes = encode_wav_f32(chans, fs);
    std::fs::write(path, bytes).map_err(|e| format!("写 {} 失败: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wav_pcm16_roundtrip_within_1lsb() {
        let a = Audio {
            fs: 48000.0,
            channels: vec![
                vec![0.0, 0.25, -0.5, 0.75, -0.999],
                vec![-0.125, 0.5, 0.0, -0.75, 0.5],
            ],
        };
        let bytes = encode_wav_16(&a);
        let back = read_wav(&bytes).unwrap();
        assert_eq!(back.fs, 48000.0);
        assert_eq!(back.n_ch(), 2);
        assert_eq!(back.frames(), 5);
        for c in 0..2 {
            for i in 0..5 {
                let err = (a.channels[c][i] - back.channels[c][i]).abs();
                assert!(err <= 3.1e-5, "ch {c}[{i}] 误差 {err}");
            }
        }
    }

    #[test]
    fn wav_f32_multichannel_roundtrip_exact() {
        let chans: Vec<Vec<f32>> = (0..6)
            .map(|b| vec![b as f32 * 0.1 - 0.25, (b as f32 + 1.0) * 1.5, -3.25])
            .collect();
        let bytes = encode_wav_f32(&chans, 48000.0);
        let back = read_wav(&bytes).unwrap();
        assert_eq!(back.fs, 48000.0);
        assert_eq!(back.n_ch(), 6);
        assert_eq!(back.channels, chans);
        let m = back.mono_f64();
        assert_eq!(m.len(), 3);
        let want0: f64 = chans.iter().map(|c| c[0] as f64).sum::<f64>() / 6.0;
        assert!((m[0] - want0).abs() < 1e-6);
    }

    #[test]
    fn wav_pcm24_sign_extension_and_full_scale_exact() {
        // 覆盖 0、+1、-1（0xFFFFFF）、正满量程（+8388607）、负满量程（-8388608）、中等正负值
        let samples_i24: [i32; 7] = [0, 1, -1, 8_388_607, -8_388_608, 4_194_304, -2_097_152];
        let frames = samples_i24.len();
        let data_len = frames * 3;
        let mut bytes = Vec::with_capacity(44 + data_len);
        bytes.extend_from_slice(b"RIFF");
        bytes.extend_from_slice(&((36 + data_len) as u32).to_le_bytes());
        bytes.extend_from_slice(b"WAVEfmt ");
        bytes.extend_from_slice(&16u32.to_le_bytes());
        bytes.extend_from_slice(&1u16.to_le_bytes()); // PCM
        bytes.extend_from_slice(&1u16.to_le_bytes()); // mono
        bytes.extend_from_slice(&48000u32.to_le_bytes());
        bytes.extend_from_slice(&(48000u32 * 3).to_le_bytes());
        bytes.extend_from_slice(&3u16.to_le_bytes());
        bytes.extend_from_slice(&24u16.to_le_bytes());
        bytes.extend_from_slice(b"data");
        bytes.extend_from_slice(&(data_len as u32).to_le_bytes());
        for &s in &samples_i24 {
            let le = s.to_le_bytes();
            bytes.extend_from_slice(&le[0..3]);
        }

        let back = read_wav(&bytes).unwrap();
        assert_eq!(back.fs, 48000.0);
        assert_eq!(back.n_ch(), 1);
        assert_eq!(back.frames(), frames);
        for (i, (&s, &got)) in samples_i24.iter().zip(&back.channels[0]).enumerate() {
            let want = s as f32 / 8_388_608.0;
            let err = (got - want).abs();
            assert!(err < 2e-7, "24-bit sample[{i}] s={s}: got={got}, want={want}, err={err}");
        }
        // 特别断言 -1 为负值、-8388608 精确等于 -1.0
        assert!(back.channels[0][2] < 0.0, "-1 解码必须为负值");
        assert_eq!(back.channels[0][4], -1.0);
    }
}
