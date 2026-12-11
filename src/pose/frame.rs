//! 头端 → 主机的**线上契约**（`hw/doc/D02 §6.1`）：解析 + CRC + 量纲。
//!
//! # ⚠️ 文档冲突（`[实测]` 字段表加起来是 22 B，D02 正文写 21 B）
//!
//! D02 §6.1 的字段表：帧头(1) + seq(1) + t_us(4) + gyro(6) + accel(6) + temp(1) + flags(1) + crc16(2)
//! = **22 B**，而同一节写"21 B"、"21 B × 1 kHz = 21 kB/s"。**两者不能同时成立。**
//! ⇒ 本实现**以字段表为准（22 B）**，并把这条冲突记进 `PLAN20`；若最终定为 21 B，
//! 唯一可省的是把 `temp` 与 `flags` pack 进 1 字节（各 4 bit），届时改 [`Frame::SIZE`] 与 `flags` 掩码即可。
//!
//! # 量纲（由满量程反算，**不是**猜的）
//!
//! | 字段 | 原始 | 满量程 | 换算 |
//! |---|---|---|---|
//! | `gyro` | `i16` | ±2000 dps | `2000 / 32768 = 0.0610352 dps/LSB` |
//! | `accel` | `i16` | ±4 g | `4 / 32768 = 1.220703e-4 g/LSB` |
//! | `temp` | `i8` | ±128 °C | `1 °C/LSB` |
//!
//! `[判据]` 量纲错一位的表现**不是**明显乱转，而是"角度系统性偏 2 倍/一半" ⇒
//! 必须用"已知转过 90° 的机械止挡"校准（`PLAN20 §2`），不能用"看起来像"通过。

/// 帧头魔数（`0xA5`）。
pub const MAGIC: u8 = 0xA5;
/// 线上帧长 = **22 B**（D02 字段表：1+1+4+6+6+1+1+2）。
///
/// `[冲突 1]` D02 正文写 "21 B / 21 kB/s"，字段表却是 22 B。
/// `[冲突 2]` D02 表里 `0xA5 + ver` 标为 **1 字节**，但 `0xA5` 已占满该字节 ⇒
///   **version 无处可放**。本实现把 `ver` 放进 **`flags` 的高 4 bit**（低 4 bit 是状态位），
///   这样 22 B 自洽且 `D02 §6.1` 的状态位一个不少。两条都已记进 `PLAN20`。
pub const SIZE: usize = 22;

/// `flags` 位定义（`D02 §6.1` 的"饱和/自检/校准状态"）。
pub mod flags {
    pub const GYRO_SATURATED: u8 = 1 << 0;
    pub const ACCEL_SATURATED: u8 = 1 << 1;
    pub const SELF_TEST_OK: u8 = 1 << 2;
    pub const CALIBRATED: u8 = 1 << 3;
}

pub const GYRO_LSB_PER_DPS: f64 = 2000.0 / 32768.0;
pub const ACCEL_LSB_PER_G: f64 = 4.0 / 32768.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameError {
    /// 长度不足
    Short,
    /// 魔数不符（可能错位）
    BadMagic,
    /// CRC 不符（线上误码）
    BadCrc,
}

/// 一帧原始数据（已换成物理量，便于下游直接用）。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Frame {
    pub version: u8,
    pub seq: u8,
    /// 头端 µs 时间戳（INT 边沿捕获；71 min 回绕）
    pub t_us: u32,
    /// dps
    pub gyro: [f64; 3],
    /// g（**比力**，不是加速度；含 +1 g 的重力分量）
    pub accel: [f64; 3],
    pub temp_c: i8,
    pub flags: u8,
}

impl Frame {
    /// CRC16/CCITT-FALSE（poly 0x1021, init 0xFFFF），覆盖前 [`SIZE`]−2 字节。
    pub fn crc16(bytes: &[u8]) -> u16 {
        let mut crc: u16 = 0xFFFF;
        for &b in bytes {
            crc ^= (b as u16) << 8;
            for _ in 0..8 {
                crc = if crc & 0x8000 != 0 { (crc << 1) ^ 0x1021 } else { crc << 1 };
            }
        }
        crc
    }

    /// 编码成线上字节（自测与回环测试用）。
    pub fn encode(&self) -> [u8; SIZE] {
        let mut out = [0u8; SIZE];
        out[0] = MAGIC;
        out[1] = self.seq;
        out[2..6].copy_from_slice(&self.t_us.to_le_bytes());
        for i in 0..3 {
            let v = (self.gyro[i] / GYRO_LSB_PER_DPS).round().clamp(-32768.0, 32767.0) as i16;
            out[6 + 2 * i..8 + 2 * i].copy_from_slice(&v.to_le_bytes());
        }
        for i in 0..3 {
            let v = (self.accel[i] / ACCEL_LSB_PER_G).round().clamp(-32768.0, 32767.0) as i16;
            out[12 + 2 * i..14 + 2 * i].copy_from_slice(&v.to_le_bytes());
        }
        out[18] = self.temp_c as u8;
        // ver(高 4 bit) + 状态(低 4 bit)
        out[19] = ((self.version & 0x0F) << 4) | (self.flags & 0x0F);
        let crc = Self::crc16(&out[..SIZE - 2]);
        out[SIZE - 2..].copy_from_slice(&crc.to_le_bytes());
        out
    }

    /// 解析（含 CRC 校验与魔数校验）。
    pub fn decode(bytes: &[u8]) -> Result<Self, FrameError> {
        if bytes.len() < SIZE { return Err(FrameError::Short) }
        if bytes[0] != MAGIC { return Err(FrameError::BadMagic) }
        let crc = u16::from_le_bytes([bytes[SIZE - 2], bytes[SIZE - 1]]);
        if crc != Self::crc16(&bytes[..SIZE - 2]) { return Err(FrameError::BadCrc) }
        let t_us = u32::from_le_bytes([bytes[2], bytes[3], bytes[4], bytes[5]]);
        let mut gyro = [0.0f64; 3];
        let mut accel = [0.0f64; 3];
        for i in 0..3 {
            let v = i16::from_le_bytes([bytes[6 + 2 * i], bytes[7 + 2 * i]]);
            gyro[i] = v as f64 * GYRO_LSB_PER_DPS;
        }
        for i in 0..3 {
            let v = i16::from_le_bytes([bytes[12 + 2 * i], bytes[13 + 2 * i]]);
            accel[i] = v as f64 * ACCEL_LSB_PER_G;
        }
        Ok(Self {
            version: bytes[19] >> 4,
            seq: bytes[1],
            t_us,
            gyro,
            accel,
            temp_c: bytes[18] as i8,
            flags: bytes[19] & 0x0F,
        })
    }

    /// 物理合理性检查（`D02 §6.3`：拦掉偶发错字节）。
    ///
    /// `[判据]` 这些上界**远宽于**真实头部运动（真实转头 <720 °/s），
    /// 只用来拦"错位/错字节"造成的离谱值，不用来限幅（限幅会掩盖问题）。
    pub fn sanity(&self) -> bool {
        self.gyro.iter().all(|g| g.abs() < 3000.0)
            && self.accel.iter().all(|a| a.abs() < 16.0)
    }
}

/// 环形解帧：从任意字节流里切帧（丢字节也不怕，靠魔数 + CRC 重同步）。
#[derive(Debug, Default)]
pub struct Deframer {
    pub bad_magic: u64,
    pub bad_crc: u64,
    pub seq_gaps: u64,
    last_seq: Option<u8>,
}

impl Deframer {
    /// 从 `buf` 里尽量多地取帧，返回 (帧, 消耗的字节数)。
    pub fn feed(&mut self, buf: &[u8]) -> (Vec<Frame>, usize) {
        let mut out = Vec::new();
        let mut i = 0usize;
        while i + SIZE <= buf.len() {
            if buf[i] != MAGIC {
                self.bad_magic += 1;
                i += 1;
                continue;
            }
            match Frame::decode(&buf[i..i + SIZE]) {
                Ok(f) => {
                    if let Some(prev) = self.last_seq {
                        if f.seq != prev.wrapping_add(1) { self.seq_gaps += 1 }
                    }
                    self.last_seq = Some(f.seq);
                    out.push(f);
                    i += SIZE;
                }
                Err(FrameError::BadCrc) => { self.bad_crc += 1; i += 1 }
                Err(_) => { i += 1 }
            }
        }
        (out, i)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Frame {
        Frame {
            version: 1,
            seq: 7,
            t_us: 1_234_567,
            gyro: [0.0, 12.5, -345.0],
            accel: [0.01, -0.02, 0.997],
            temp_c: 31,
            flags: flags::SELF_TEST_OK | flags::CALIBRATED,
        }
    }

    #[test]
    fn size_matches_field_table_not_the_prose() {
        // 字段表：1+1+4+6+6+1+1+2 = 22；D02 正文写 21（冲突已记录）
        let table = 1 + 1 + 4 + 6 + 6 + 1 + 1 + 2;
        assert_eq!(table, SIZE, "字段表与 SIZE 不符");
        assert_ne!(table, 21, "D02 正文的 21 B 与字段表矛盾（已记入 PLAN20）");
    }

    #[test]
    fn roundtrip_within_one_lsb() {
        let f = sample();
        let b = f.encode();
        let g = Frame::decode(&b).expect("应能解回");
        for i in 0..3 {
            assert!((g.gyro[i] - f.gyro[i]).abs() <= GYRO_LSB_PER_DPS,
                    "gyro[{i}] 误差超 1 LSB");
            assert!((g.accel[i] - f.accel[i]).abs() <= ACCEL_LSB_PER_G,
                    "accel[{i}] 误差超 1 LSB");
        }
        assert_eq!(g.t_us, f.t_us);
        assert_eq!(g.temp_c, f.temp_c);
        assert_eq!(g.flags, f.flags);
        assert_eq!(g.seq, f.seq);
    }

    #[test]
    fn crc_catches_single_bit_errors() {
        let b = sample().encode();
        let mut caught = 0;
        for bit in 0..(SIZE * 8) {
            let mut m = b;
            m[bit / 8] ^= 1 << (bit % 8);
            if Frame::decode(&m).is_err() { caught += 1 }
        }
        // CRC16 漏检率 ≈ 2^-16，176 位里允许漏 0 个
        assert_eq!(caught, SIZE * 8, "CRC 漏检了单比特错误");
    }

    #[test]
    fn deframer_resyncs_after_garbage_and_truncation() {
        let mut stream = Vec::new();
        stream.extend_from_slice(&[0x00, 0x11, 0x22]); // 前导垃圾
        for seq in 0..5u8 {
            let mut f = sample();
            f.seq = seq;
            stream.extend_from_slice(&f.encode());
            stream.extend_from_slice(&[0x7F]); // 帧间噪声
        }
        let mut d = Deframer::default();
        let (frames, _) = d.feed(&stream);
        assert_eq!(frames.len(), 5, "应切出 5 帧");
        assert_eq!(d.seq_gaps, 0, "序号有跳变");
        assert!(d.bad_magic >= 3, "应记录到拒绝的字节");
        assert_eq!(d.bad_crc, 0);
    }

    #[test]
    fn sanity_rejects_absurd_values() {
        let mut f = sample();
        assert!(f.sanity());
        f.gyro[0] = 4000.0;
        assert!(!f.sanity());
    }
}
