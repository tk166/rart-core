//! 头端 → 主机的**线上契约（v3，2026-12-15）**：解帧 + CRC + 把器件原始帧原样交出去。
//!
//! # 与旧版（22 B）的关系
//!
//! 旧帧是"头端已把 20 bit 换算成 i16 定点"的口径（±4 g / ±2000 dps），它在链路上
//! 丢掉了位深，并把量纲决定权锁死在固件里。**v3 改成透传**：器件自己的 20 B FIFO 帧
//! 一个比特都不改地送到主机，量纲/降采样/滤波全部留给上层。
//!
//! 权威定义在 `hw/doc/D19 §13`；固件侧唯一实现是 `fw_common/include/sa_link.h`。
//!
//! # 通用头（两种帧类型共用；`ver` 固定在偏移 6 ⇒ 据此查帧长）
//!
//! | 偏移 | 字段 |
//! |---|---|
//! | 0 | `0xA5` |
//! | 1 | `seq`（**全局**：采样帧与事件帧共用一条序列）|
//! | 2–5 | `t_us` u32 LE（**头端** RP2040 微秒计时，71.58 min 回绕）|
//! | 6 | `ver`(高4) + `flags`(低4) |
//!
//! # v3 采样帧（30 B）
//!
//! `dev_fmt`(1) + 器件原始帧 + `crc16`。器件 20 B 帧的布局见 [`DeviceFrame`]。
//!
//! # v2 事件帧（21 B）
//!
//! `body[12]` + `crc16`。`body[0]` 是事件码（重锚按键 / 自诊断 / 计数器）。
//! **事件绝不能混进融合**（见 [`crate::pose::driver`]）。

/// 帧头魔数（传感器板数据/事件帧）。
pub const MAGIC: u8 = 0xA5;
/// 接收板状态帧魔数（USB CDC 侧同流混发，独立魔数）。
pub const RX_MAGIC: u8 = 0x5A;
/// 接收板状态帧头长：`0x5A | seq | type | len`。
pub const RX_HDR_LEN: usize = 4;
/// 接收板状态帧最大载荷长（与 `sa_link.h::SA_RX_MAX_PAYLOAD` 一致）。
pub const RX_MAX_PAYLOAD: usize = 120;
/// 接收板 `STATS` 载荷长（与 `sa_link.h::SA_RXSTAT_LEN` 一致）：44 B（v4，尾部含 `fwd_drop`）。
pub const RXSTAT_LEN: usize = 44;
/// 历史 `STATS` 载荷长（v3，40 B，无 `fwd_drop`）。解码器**同时接受** 40 / 44 B，
/// 以便回放旧抓包；新固件发 44 B。
pub const RXSTAT_LEN_MIN: usize = 40;

pub mod rx_type {
    pub const STATS: u8 = 0x01;
    pub const TEXT: u8 = 0x02;
    pub const RAW: u8 = 0x03;
}

/// 通用头长度：magic + seq + t_us(4) + ver|flags。
pub const HDR_LEN: usize = 7;

/// 事件帧总长。
pub const EVENT_SIZE: usize = 21;
/// 采样帧总长。
pub const RAW_SIZE: usize = 30;
/// 收帧窗口上限。
pub const MAX_SIZE: usize = 30;

pub const OFF_SEQ: usize = 1;
pub const OFF_T_US: usize = 2;
pub const OFF_VER: usize = 6;
pub const OFF_BODY: usize = 7; // v2
pub const OFF_DEVFMT: usize = 7; // v3
pub const OFF_DEVRAW: usize = 8; // v3

/// `ver`（高 4 bit）：事件帧。
pub const VER_EVENT: u8 = 2;
/// `ver`（高 4 bit）：原始器件帧透传。
pub const VER_RAW: u8 = 3;

/// `flags`（低 4 bit），采样帧专用。
pub mod flags {
    /// 器件帧头不符合 `accel+gyro+tmst` 的期望（数据仍在帧里，由上层决定丢不丢）。
    pub const DEV_HDR_ODD: u8 = 1 << 0;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameError {
    /// 长度不足
    Short,
    /// 魔数不符（可能错位）
    BadMagic,
    /// `ver` 不认识（**不猜帧长**）
    UnknownVersion(u8),
    /// CRC 不符（线上误码）
    BadCrc,
}

impl core::fmt::Display for FrameError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Short => write!(f, "帧长不足"),
            Self::BadMagic => write!(f, "魔数不符"),
            Self::UnknownVersion(v) => write!(f, "未知帧版本 ver={v}"),
            Self::BadCrc => write!(f, "CRC 不符"),
        }
    }
}

/// 由 `ver` 查帧长；`None` = 不认识的版本（接收端应当滑 1 字节重同步，**不要猜**）。
pub const fn frame_len_for(ver: u8) -> Option<usize> {
    match ver {
        VER_EVENT => Some(EVENT_SIZE),
        VER_RAW => Some(RAW_SIZE),
        _ => None,
    }
}

/// CRC16/CCITT-FALSE（poly 0x1021, init 0xFFFF）。
///
/// 标准检验值 `"123456789"` → `0x29B1`（独立来源：CRC 目录），与固件
/// `fw_common/sa_link.c` 逐位一致。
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

/// 一帧的**通用头**（两种帧类型都有）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Header {
    pub seq: u8,
    pub t_us: u32,
    pub ver: u8,
    pub flags: u8,
}

impl Header {
    pub fn decode(b: &[u8]) -> Result<Self, FrameError> {
        if b.len() < HDR_LEN {
            return Err(FrameError::Short);
        }
        if b[0] != MAGIC {
            return Err(FrameError::BadMagic);
        }
        Ok(Self {
            seq: b[OFF_SEQ],
            t_us: u32::from_le_bytes([b[2], b[3], b[4], b[5]]),
            ver: b[OFF_VER] >> 4,
            flags: b[OFF_VER] & 0x0F,
        })
    }
}

/// **器件自己的 20 B FIFO 帧（hires）**——本 crate 对它只做"原样保存 + 只读视图"。
///
/// 刻度由 **ICM-45686 datasheet DS-000577 §6** 固定，**与配置的 FSR 无关**：
///
/// > …this high-resolution 20-bit data format is always scaled to **±4000 dps
/// > (131.1 LSB/dps)** for gyroscope and **±32 g (16384 LSB/g)** for accelerometer.
///
/// 其中陀螺是 20 bit 实际数据；加计是 **19 bit** 实际数据、**LSB 恒为 0**。
///
/// 低 4 bit 的分配（`DEV_LSB` 那 3 字节）：**accel 在高半字节、gyro 在低半字节**。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceFrame {
    raw: [u8; 20],
}

/// 20 bit 域的刻度（`2^19 / 满量程`）。
pub const ACCEL_LSB_PER_G: f64 = 16_384.0; // = 2^19 / 32
pub const GYRO_LSB_PER_DPS: f64 = 131.072; // = 2^19 / 4000

// 20 B 帧内偏移（与 `fw_sensor/src/icm45686_fifo.h` 一致，也与 datasheet §6.1 包图一致）
const DEV_HDR: usize = 0;
const DEV_ACC: usize = 1; // 3 × i16（高 16 bit）
const DEV_GYR: usize = 7; // 3 × i16（高 16 bit）
const DEV_TEMP: usize = 13; // i16，1/128 °C/LSB，零点 25 °C
const DEV_TMST: usize = 15; // u16，1 µs **（器件自己的时钟，实测慢 0.9%，只用于排序/判丢帧）**
const DEV_LSB: usize = 17; // 3 B：高半字节 = accel 低 4 bit，低半字节 = gyro 低 4 bit

impl DeviceFrame {
    pub fn from_bytes(b: &[u8]) -> Option<Self> {
        if b.len() < 20 {
            return None;
        }
        let mut raw = [0u8; 20];
        raw.copy_from_slice(&b[..20]);
        Some(Self { raw })
    }

    #[inline]
    pub fn bytes(&self) -> &[u8; 20] {
        &self.raw
    }

    /// 器件帧头（`0x78` = accel+gyro+tmst+20bit）。
    #[inline]
    pub fn header(&self) -> u8 {
        self.raw[DEV_HDR]
    }

    /// 帧头是否符合"accel + gyro + tmst + 20 bit、无扩展头"。
    pub fn header_ok(&self) -> bool {
        let h = self.raw[DEV_HDR];
        let accel_bit = (h >> 6) & 1;
        let gyro_bit = (h >> 5) & 1;
        let twenty = (h >> 4) & 1;
        let tmst_bit = (h >> 3) & 1;
        let ext = (h >> 7) & 1;
        accel_bit == 1 && gyro_bit == 1 && twenty == 1 && tmst_bit == 1 && ext == 0
    }

    #[inline]
    fn w16(&self, off: usize) -> i16 {
        i16::from_le_bytes([self.raw[off], self.raw[off + 1]])
    }

    /// 20 bit 原始值（**权威数据**）。`accel` 的 bit0 恒为 0（datasheet）。
    pub fn accel20(&self) -> [i32; 3] {
        let mut out = [0i32; 3];
        for i in 0..3 {
            let hi = self.w16(DEV_ACC + 2 * i) as i32;
            let lo = ((self.raw[DEV_LSB + i] >> 4) & 0x0F) as i32;
            out[i] = (hi << 4) | lo;
        }
        out
    }

    pub fn gyro20(&self) -> [i32; 3] {
        let mut out = [0i32; 3];
        for i in 0..3 {
            let hi = self.w16(DEV_GYR + 2 * i) as i32;
            let lo = (self.raw[DEV_LSB + i] & 0x0F) as i32;
            out[i] = (hi << 4) | lo;
        }
        out
    }

    /// 加速度（g），按 datasheet 的 ±32 g / 16384 LSB/g。
    pub fn accel_g(&self) -> [f64; 3] {
        let a = self.accel20();
        [a[0] as f64 / ACCEL_LSB_PER_G, a[1] as f64 / ACCEL_LSB_PER_G, a[2] as f64 / ACCEL_LSB_PER_G]
    }

    /// 角速度（dps），按 datasheet 的 ±4000 dps / 131.072 LSB/dps。
    pub fn gyro_dps(&self) -> [f64; 3] {
        let g = self.gyro20();
        [g[0] as f64 / GYRO_LSB_PER_DPS, g[1] as f64 / GYRO_LSB_PER_DPS, g[2] as f64 / GYRO_LSB_PER_DPS]
    }

    /// 温度（°C）：`raw / 128 + 25`（20 B 模式是 i16；16 B 模式才是 i8、0.5 °C/LSB）。
    pub fn temp_c(&self) -> f64 {
        self.w16(DEV_TEMP) as f64 / 128.0 + 25.0
    }

    /// 器件时间戳（u16, 1 µs, **65.536 ms 回绕**）。
    ///
    /// ⚠️ 它来自器件内部 RC，**实测比真实时间慢 0.9%**（`D19 §13.4`：器件 625 µs/帧
    /// vs 头端实测 619.4 µs/帧）。**只用于排序与判丢帧，不能当 dt。**
    pub fn dev_tmst(&self) -> u16 {
        u16::from_le_bytes([self.raw[DEV_TMST], self.raw[DEV_TMST + 1]])
    }

    /// 结构自检：`accel` 的 LSB bit0 必须全 0（datasheet：19 bit、LSB 恒 0）。
    ///
    /// 这是个**免费判据**：若解析时把 accel/gyro 的低 4 bit 弄反，它会立刻变 1。
    pub fn accel_lsb_ok(&self) -> bool {
        (0..3).all(|i| ((self.raw[DEV_LSB + i] >> 4) & 1) == 0)
    }
}

/// **v3 采样帧**：头 + 器件原始帧原样。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Frame {
    pub header: Header,
    /// 器件帧长（16 或 20）。
    pub dev_fmt: u8,
    pub dev: DeviceFrame,
}

impl Frame {
    /// 编码（自测与回环测试用）。
    pub fn encode(&self) -> [u8; RAW_SIZE] {
        let mut out = [0u8; RAW_SIZE];
        out[0] = MAGIC;
        out[OFF_SEQ] = self.header.seq;
        out[OFF_T_US..OFF_T_US + 4].copy_from_slice(&self.header.t_us.to_le_bytes());
        out[OFF_VER] = ((VER_RAW & 0x0F) << 4) | (self.header.flags & 0x0F);
        out[OFF_DEVFMT] = self.dev_fmt;
        out[OFF_DEVRAW..OFF_DEVRAW + 20].copy_from_slice(self.dev.bytes());
        let crc = crc16(&out[..RAW_SIZE - 2]);
        out[RAW_SIZE - 2..].copy_from_slice(&crc.to_le_bytes());
        out
    }

    /// 解析（含 CRC）。**只接受 ver=3**。
    pub fn decode(b: &[u8]) -> Result<Self, FrameError> {
        let header = Header::decode(b)?;
        if header.ver != VER_RAW {
            return Err(FrameError::UnknownVersion(header.ver));
        }
        if b.len() < RAW_SIZE {
            return Err(FrameError::Short);
        }
        let crc = u16::from_le_bytes([b[RAW_SIZE - 2], b[RAW_SIZE - 1]]);
        if crc != crc16(&b[..RAW_SIZE - 2]) {
            return Err(FrameError::BadCrc);
        }
        let dev_fmt = b[OFF_DEVFMT];
        let dev = DeviceFrame::from_bytes(&b[OFF_DEVRAW..OFF_DEVRAW + 20]).expect("长度已检查");
        Ok(Self { header, dev_fmt, dev })
    }

    /// 物理合理性检查（拦"错位到别的字节上"造成的离谱值）。
    pub fn sanity(&self) -> bool {
        self.dev.gyro_dps().iter().all(|g| g.abs() < 4000.0)
            && self.dev.accel_g().iter().all(|a| a.abs() < 32.0)
    }
}

/// **v2 事件帧**（`ver=2`）：`body[0]` = 事件码。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Event {
    pub header: Header,
    pub body: [u8; 12],
}

pub mod evt {
    pub const BOOT: u8 = 0x01;
    pub const BUTTON: u8 = 0x02;
    pub const STATS: u8 = 0x03;
    pub const IMU_FAULT: u8 = 0x04;
    pub const SELFTEST: u8 = 0x05;
}

impl Event {
    pub fn code(&self) -> u8 {
        self.body[0]
    }

    pub fn encode(&self) -> [u8; EVENT_SIZE] {
        let mut out = [0u8; EVENT_SIZE];
        out[0] = MAGIC;
        out[OFF_SEQ] = self.header.seq;
        out[OFF_T_US..OFF_T_US + 4].copy_from_slice(&self.header.t_us.to_le_bytes());
        out[OFF_VER] = ((VER_EVENT & 0x0F) << 4) | (self.header.flags & 0x0F);
        out[OFF_BODY..OFF_BODY + 12].copy_from_slice(&self.body);
        let crc = crc16(&out[..EVENT_SIZE - 2]);
        out[EVENT_SIZE - 2..].copy_from_slice(&crc.to_le_bytes());
        out
    }

    pub fn decode(b: &[u8]) -> Result<Self, FrameError> {
        let header = Header::decode(b)?;
        if header.ver != VER_EVENT {
            return Err(FrameError::UnknownVersion(header.ver));
        }
        if b.len() < EVENT_SIZE {
            return Err(FrameError::Short);
        }
        let crc = u16::from_le_bytes([b[EVENT_SIZE - 2], b[EVENT_SIZE - 1]]);
        if crc != crc16(&b[..EVENT_SIZE - 2]) {
            return Err(FrameError::BadCrc);
        }
        let mut body = [0u8; 12];
        body.copy_from_slice(&b[OFF_BODY..OFF_BODY + 12]);
        Ok(Self { header, body })
    }

    /// 重锚按键的按下计数（`evt::BUTTON`）。
    pub fn button_count(&self) -> Option<u16> {
        if self.code() != evt::BUTTON {
            return None;
        }
        Some(u16::from_le_bytes([self.body[1], self.body[2]]))
    }
}

/// 接收板 1 Hz 遥测统计帧（`0x5A`, `type = 0x01`, 44 B 载荷，与 `fw_receiver/src/main.c` 对齐）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RxStats {
    pub seq: u8,
    pub frames: u32,
    pub crc_bad: u32,
    pub resync: u32,
    pub fe: u32,
    pub be: u32,
    pub rx_rate_hz: u16,
    pub status: u16,
    pub rx_bytes: u32,
    pub uart_ovf: u32,
    pub ring_ovf: u32,
    pub boot_count: u16,
    pub reset_cause: u8,
    pub telem_drop: u8,
    /// 数据帧（`0xA5`）因 USB TX 缓冲满而没转发出去的字节数（44 B 版本才有；40 B 旧帧为 0）。
    pub fwd_drop: u32,
}

impl RxStats {
    pub fn decode_payload(seq: u8, p: &[u8]) -> Result<Self, FrameError> {
        if p.len() < RXSTAT_LEN_MIN {
            return Err(FrameError::Short);
        }
        let u32_at = |o: usize| u32::from_le_bytes([p[o], p[o + 1], p[o + 2], p[o + 3]]);
        let u16_at = |o: usize| u16::from_le_bytes([p[o], p[o + 1]]);
        Ok(Self {
            seq,
            frames: u32_at(0),
            crc_bad: u32_at(4),
            resync: u32_at(8),
            fe: u32_at(12),
            be: u32_at(16),
            rx_rate_hz: u16_at(20),
            status: u16_at(22),
            rx_bytes: u32_at(24),
            uart_ovf: u32_at(28),
            ring_ovf: u32_at(32),
            boot_count: u16_at(36),
            reset_cause: p[38],
            telem_drop: p[39],
            fwd_drop: if p.len() >= RXSTAT_LEN { u32_at(40) } else { 0 },
        })
    }

    /// 编码为完整的 `0x5A` 50 B 帧（测试与自检用）。
    pub fn encode_frame(&self) -> [u8; RX_HDR_LEN + RXSTAT_LEN + 2] {
        let mut out = [0u8; RX_HDR_LEN + RXSTAT_LEN + 2];
        out[0] = RX_MAGIC;
        out[1] = self.seq;
        out[2] = rx_type::STATS;
        out[3] = RXSTAT_LEN as u8;
        let p = &mut out[RX_HDR_LEN..RX_HDR_LEN + RXSTAT_LEN];
        p[0..4].copy_from_slice(&self.frames.to_le_bytes());
        p[4..8].copy_from_slice(&self.crc_bad.to_le_bytes());
        p[8..12].copy_from_slice(&self.resync.to_le_bytes());
        p[12..16].copy_from_slice(&self.fe.to_le_bytes());
        p[16..20].copy_from_slice(&self.be.to_le_bytes());
        p[20..22].copy_from_slice(&self.rx_rate_hz.to_le_bytes());
        p[22..24].copy_from_slice(&self.status.to_le_bytes());
        p[24..28].copy_from_slice(&self.rx_bytes.to_le_bytes());
        p[28..32].copy_from_slice(&self.uart_ovf.to_le_bytes());
        p[32..36].copy_from_slice(&self.ring_ovf.to_le_bytes());
        p[36..38].copy_from_slice(&self.boot_count.to_le_bytes());
        p[38] = self.reset_cause;
        p[39] = self.telem_drop;
        p[40..44].copy_from_slice(&self.fwd_drop.to_le_bytes());
        let crc = crc16(&out[..RX_HDR_LEN + RXSTAT_LEN]);
        out[RX_HDR_LEN + RXSTAT_LEN..].copy_from_slice(&crc.to_le_bytes());
        out
    }
}

/// 解帧得到的消息（同时覆盖 `0xA5` 传感器帧与 `0x5A` 接收板状态帧）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Msg {
    Sample(Frame),
    Event(Event),
    RxStats(RxStats),
    RxText(String),
    RxRaw(Vec<u8>),
}

/// 环形解帧：从任意字节流里切分 `0xA5` 传感器帧与 `0x5A` 接收板遥测帧（零单帧堆拷贝）。
///
/// - `0xA5`：帧长靠偏移 6 的 `ver` 查表（事件 21 B / 采样 30 B）；未知 `ver` 滑 1 字节。
/// - `0x5A`：帧长 = `4 + len + 2`（`len <= 120`），CRC 通过后完整消费，避免载荷内随机出现的 `0xA5`
///   字节污染传感器解帧或虚增 `bad_magic` / `bad_crc`（`PLAN24 §11.2 P0-2`）。
#[derive(Debug, Default)]
pub struct Deframer {
    buf: Vec<u8>,
    head: usize,
    pub bad_magic: u64,
    pub bad_crc: u64,
    pub unknown_ver: u64,
    pub seq_gaps: u64,
    pub rx_frames: u64,
    last_seq: Option<u8>,
}

impl Deframer {
    #[inline]
    fn compact_if_needed(&mut self) {
        if self.head == 0 {
            return;
        }
        if self.head >= self.buf.len() {
            self.buf.clear();
            self.head = 0;
        } else if self.head >= 4096 {
            self.buf.copy_within(self.head.., 0);
            let new_len = self.buf.len() - self.head;
            self.buf.truncate(new_len);
            self.head = 0;
        }
    }

    /// 喂入字节，返回解出的消息（按到达顺序）。
    pub fn feed(&mut self, data: &[u8]) -> Vec<Msg> {
        self.buf.extend_from_slice(data);
        let mut out = Vec::new();
        loop {
            let rem = &self.buf[self.head..];
            if rem.is_empty() {
                break;
            }
            // 寻找下一个 `0xA5` 或 `0x5A` 魔数
            match rem.iter().position(|&b| b == MAGIC || b == RX_MAGIC) {
                None => {
                    self.bad_magic += rem.len() as u64;
                    self.head = self.buf.len();
                    break;
                }
                Some(0) => {}
                Some(i) => {
                    self.bad_magic += i as u64;
                    self.head += i;
                }
            }
            let rem = &self.buf[self.head..];
            let magic = rem[0];

            if magic == RX_MAGIC {
                if rem.len() < RX_HDR_LEN {
                    break;
                }
                let seq = rem[1];
                let rtype = rem[2];
                let plen = rem[3] as usize;
                let valid_type = matches!(rtype, rx_type::STATS | rx_type::TEXT | rx_type::RAW);
                let stats_len_ok = plen == RXSTAT_LEN || plen == RXSTAT_LEN_MIN;
                if !valid_type || plen > RX_MAX_PAYLOAD || (rtype == rx_type::STATS && !stats_len_ok) {
                    self.bad_magic += 1;
                    self.head += 1;
                    continue;
                }
                let need = RX_HDR_LEN + plen + 2;
                if rem.len() < need {
                    break;
                }
                let frame = &rem[..need];
                let crc = u16::from_le_bytes([frame[need - 2], frame[need - 1]]);
                if crc == crc16(&frame[..need - 2]) {
                    let payload = &frame[RX_HDR_LEN..RX_HDR_LEN + plen];
                    let msg = match rtype {
                        rx_type::STATS => RxStats::decode_payload(seq, payload).ok().map(Msg::RxStats),
                        rx_type::TEXT => Some(Msg::RxText(String::from_utf8_lossy(payload).into_owned())),
                        rx_type::RAW => Some(Msg::RxRaw(payload.to_vec())),
                        _ => None,
                    };
                    if let Some(m) = msg {
                        self.rx_frames += 1;
                        out.push(m);
                    }
                    self.head += need;
                } else {
                    // 非法 0x5A（例如随机字节）滑 1 字节重同步，不计入传感器 CRC 错
                    self.bad_magic += 1;
                    self.head += 1;
                }
                continue;
            }

            // `0xA5` 传感器帧
            if rem.len() <= OFF_VER {
                break; // 还不知道帧长
            }
            let ver = rem[OFF_VER] >> 4;
            let Some(need) = frame_len_for(ver) else {
                self.unknown_ver += 1;
                self.head += 1; // 不猜帧长
                continue;
            };
            if rem.len() < need {
                break; // 没收全
            }
            let frame = &rem[..need];
            let msg = match ver {
                VER_RAW => Frame::decode(frame).map(Msg::Sample),
                _ => Event::decode(frame).map(Msg::Event),
            };
            match msg {
                Ok(m) => {
                    let seq = match &m {
                        Msg::Sample(f) => f.header.seq,
                        Msg::Event(e) => e.header.seq,
                        _ => unreachable!(),
                    };
                    if let Some(prev) = self.last_seq {
                        if seq != prev.wrapping_add(1) {
                            self.seq_gaps += 1;
                        }
                    }
                    self.last_seq = Some(seq);
                    out.push(m);
                    self.head += need;
                }
                Err(FrameError::BadCrc) => {
                    self.bad_crc += 1;
                    self.head += 1; // 错位：滑 1 字节重找
                }
                Err(_) => {
                    self.head += 1;
                }
            }
        }
        self.compact_if_needed();
        out
    }

    /// 缓冲里残留的未成帧字节数（诊断用）。
    pub fn buffered(&self) -> usize {
        self.buf.len().saturating_sub(self.head)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dev_fixture() -> DeviceFrame {
        // 造一个 apprx 1 g 重力在 -Z 的 20 B 帧
        let mut raw = [0u8; 20];
        raw[DEV_HDR] = 0x78;
        let az: i32 = -16_384; // -1 g
        let hi = (az >> 4) as i16;
        raw[DEV_ACC + 4..DEV_ACC + 6].copy_from_slice(&hi.to_le_bytes());
        raw[DEV_LSB + 2] = ((az & 0x0F) as u8) << 4;
        raw[DEV_TEMP..DEV_TEMP + 2].copy_from_slice(&(-900i16).to_le_bytes()); // 17.97 °C
        raw[DEV_TMST..DEV_TMST + 2].copy_from_slice(&1234u16.to_le_bytes());
        DeviceFrame::from_bytes(&raw).unwrap()
    }

    fn sample() -> Frame {
        Frame {
            header: Header { seq: 7, t_us: 1_234_567, ver: VER_RAW, flags: 0 },
            dev_fmt: 20,
            dev: dev_fixture(),
        }
    }

    #[test]
    fn frame_sizes_match_contract() {
        assert_eq!(RAW_SIZE, 30);
        assert_eq!(EVENT_SIZE, 21);
        assert_eq!(frame_len_for(VER_RAW), Some(30));
        assert_eq!(frame_len_for(VER_EVENT), Some(21));
        assert_eq!(frame_len_for(9), None, "未知 ver 必须返回 None，不许猜");
    }

    #[test]
    fn crc_standard_check_value() {
        assert_eq!(crc16(b"123456789"), 0x29B1);
    }

    #[test]
    fn raw_frame_roundtrip_is_lossless() {
        let f = sample();
        let b = f.encode();
        let g = Frame::decode(&b).expect("应能解回");
        assert_eq!(g.header, f.header);
        assert_eq!(g.dev_fmt, 20);
        // **透传的核心判据**：器件原始 20 字节必须一模一样
        assert_eq!(g.dev.bytes(), f.dev.bytes());
        assert_eq!(g.dev.accel20(), f.dev.accel20());
        assert_eq!(g.dev.gyro20(), f.dev.gyro20());
        assert_eq!(g.dev.dev_tmst(), 1234);
    }

    #[test]
    fn device_scaling_matches_datasheet() {
        let d = dev_fixture();
        // datasheet DS-000577 §6：±32 g / 16384 LSB/g；±4000 dps / 131.072 LSB/dps
        let a = d.accel_g();
        assert!((a[2] + 1.0).abs() < 1e-9, "az 应精确 -1 g，实得 {}", a[2]);
        let mut raw = *d.bytes();
        let gz: i32 = 131_072; // 1000 dps
        raw[DEV_GYR + 4..DEV_GYR + 6].copy_from_slice(&((gz >> 4) as i16).to_le_bytes());
        raw[DEV_LSB + 2] = (raw[DEV_LSB + 2] & 0xF0) | ((gz & 0x0F) as u8);
        let d2 = DeviceFrame::from_bytes(&raw).unwrap();
        assert!((d2.gyro_dps()[2] - 1000.0).abs() < 1e-6);
    }

    #[test]
    fn accel_lsb_bit0_must_be_zero() {
        let d = dev_fixture();
        assert!(d.accel_lsb_ok(), "fixture 应满足 datasheet 的『accel LSB 恒 0』");
        // 故意破坏：把 accel 的低 4 bit bit0 置 1
        let mut raw = *d.bytes();
        raw[DEV_LSB + 1] |= 0x10;
        let bad = DeviceFrame::from_bytes(&raw).unwrap();
        assert!(!bad.accel_lsb_ok(), "结构自检必须能抓到 nibble 分配错");
    }

    #[test]
    fn crc_catches_every_single_bit_error() {
        let b = sample().encode();
        let mut caught = 0;
        for bit in 0..(RAW_SIZE * 8) {
            let mut m = b;
            m[bit / 8] ^= 1 << (bit % 8);
            if Frame::decode(&m).is_err() {
                caught += 1;
            }
        }
        assert_eq!(caught, RAW_SIZE * 8, "CRC 漏检了单比特错误");
    }

    #[test]
    fn event_roundtrip_and_button_count() {
        let mut body = [0u8; 12];
        body[0] = evt::BUTTON;
        body[1..3].copy_from_slice(&3u16.to_le_bytes());
        let e = Event {
            header: Header { seq: 9, t_us: 42, ver: VER_EVENT, flags: 0 },
            body,
        };
        let g = Event::decode(&e.encode()).expect("应能解回");
        assert_eq!(g.code(), evt::BUTTON);
        assert_eq!(g.button_count(), Some(3));
    }

    #[test]
    fn deframer_handles_mixed_lengths() {
        let mut stream = Vec::new();
        stream.extend_from_slice(&sample().encode());
        let mut body = [0u8; 12];
        body[0] = evt::BOOT;
        stream.extend_from_slice(
            &Event { header: Header { seq: 8, t_us: 0, ver: VER_EVENT, flags: 0 }, body }.encode(),
        );
        let mut f2 = sample();
        f2.header.seq = 9;
        stream.extend_from_slice(&f2.encode());

        let mut d = Deframer::default();
        let msgs = d.feed(&stream);
        assert_eq!(msgs.len(), 3);
        assert_eq!(d.seq_gaps, 0);
        assert!(matches!(msgs[1], Msg::Event(_)));
    }

    #[test]
    fn deframer_resyncs_after_garbage_and_dropped_byte() {
        let mut stream = vec![0x00, 0x11, 0x22];
        for seq in 0..5u8 {
            let mut f = sample();
            f.header.seq = seq;
            stream.extend_from_slice(&f.encode());
            stream.extend_from_slice(&[0x7F]); // 帧间噪声
        }
        let mut d = Deframer::default();
        let msgs = d.feed(&stream);
        assert_eq!(msgs.len(), 5, "应切出 5 帧");
        assert!(d.bad_magic >= 3);

        // 丢 1 字节后必须能重同步
        let good: Vec<u8> = (0..5u8)
            .flat_map(|s| {
                let mut f = sample();
                f.header.seq = s;
                f.encode().to_vec()
            })
            .collect();
        let mut chopped = good[..50].to_vec();
        chopped.extend_from_slice(&good[51..]);
        let mut d2 = Deframer::default();
        let n = d2.feed(&chopped).len();
        assert!(n >= 3, "丢字节后只解出 {n} 帧");
    }

    #[test]
    fn deframer_never_emits_partial_frame() {
        let mut d = Deframer::default();
        assert!(d.feed(&sample().encode()[..15]).is_empty());
        assert_eq!(d.buffered(), 15);
    }

    #[test]
    fn unknown_version_does_not_stall() {
        let mut f = sample().encode();
        f[OFF_VER] = 0x90; // ver 9
        let mut d = Deframer::default();
        let _ = d.feed(&f);
        assert!(d.unknown_ver >= 1);
        assert_eq!(d.buffered(), 0, "未知版本必须被丢弃，不能卡住缓冲");
    }

    /// **真实抓包的回归**：`fixtures/link_1600hz_3mbaud.bin` 是从实板录的
    /// 145590 字节 / 3 s（3 Mbaud、1600 Hz、20 bit 透传）。
    #[test]
    fn replay_real_capture() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/link_1600hz_3mbaud.bin");
        let Ok(data) = std::fs::read(path) else {
            eprintln!("跳过：缺 fixture {path}");
            return;
        };
        let mut d = Deframer::default();
        let msgs = d.feed(&data);
        let samples: Vec<&Frame> =
            msgs.iter().filter_map(|m| if let Msg::Sample(f) = m { Some(f) } else { None }).collect();
        assert!(samples.len() > 4000, "实板数据只解出 {} 帧", samples.len());

        // ① 每帧的器件原始字节必须是 20 B 且结构自检通过
        assert!(samples.iter().all(|f| f.dev_fmt == 20));
        let lsb_ok = samples.iter().filter(|f| f.dev.accel_lsb_ok()).count();
        assert_eq!(lsb_ok, samples.len(), "有帧违反 datasheet 的『accel LSB 恒 0』");

        // ② 头端时间戳间隔应非常稳定（实测 std 0.5 µs）
        let dt: Vec<i64> = samples
            .windows(2)
            .map(|w| (w[1].header.t_us.wrapping_sub(w[0].header.t_us)) as i64)
            .filter(|&x| x > 0 && x < 5000)
            .collect();
        let mean = dt.iter().sum::<i64>() as f64 / dt.len() as f64;
        let var = dt.iter().map(|&x| (x as f64 - mean).powi(2)).sum::<f64>() / dt.len() as f64;
        assert!((mean - 619.4).abs() < 5.0, "实测帧间隔应 ≈619.4 µs，实得 {mean}");
        assert!(var.sqrt() < 2.0, "头端时间戳抖动应 <2 µs，实得 {}", var.sqrt());

        // ③ 器件时间戳的间隔恒为 625（器件自己的时基），与头端 619.4 不同
        let dev_dt: Vec<i32> = samples
            .windows(2)
            .map(|w| {
                (w[1].dev.dev_tmst().wrapping_sub(w[0].dev.dev_tmst())) as i32
            })
            .filter(|&x| (0..=2000).contains(&x))
            .collect();
        let tail = &dev_dt[dev_dt.len() / 2..];
        let mode625 = tail.iter().filter(|&&x| x == 625).count();
        assert!(
            mode625 * 100 / tail.len() > 90,
            "器件时间戳应主要为 625 µs（占 {}%）",
            mode625 * 100 / tail.len()
        );

        // ④ 物理量合理：重力模长 ≈1 g
        let norms: Vec<f64> = samples
            .iter()
            .map(|f| f.dev.accel_g().iter().map(|x| x * x).sum::<f64>().sqrt())
            .collect();
        let a_mean = norms.iter().sum::<f64>() / norms.len() as f64;
        assert!((a_mean - 1.0).abs() < 0.15, "|a| 均值应 ≈1 g，实得 {a_mean}");
    }
}
