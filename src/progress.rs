//! **烘焙进度埋点**（`EVAL14`）：让"慢"变成"可预期"。
//!
//! # 为什么需要
//!
//! 一次房间 bake 可以是分钟级（CR3 `--diff-refl 1` 实测 **143.9 s**），而 CLI 只在结束时
//! 打印一行 ⇒ 用户无法区分"在算"与"卡死"。埋点的目的不是美化输出，是**给出可证伪的进度**：
//! 已知总量的一部分做完了几分之几 + 预计剩余时间。
//!
//! # 三条设计约束（都来自踩过的坑）
//!
//! 1. **进度必须自带时间戳与序号**（`FACT.md` 观测纪律 G7）："只在变化时发布"的实体，
//!    它的值本身不是新鲜度证据。每行都带 `t=`（已耗时）与 `seq=`，UI 才能判"进程还活着"。
//! 2. **不许猜总量**：只有调用方给了 `total` 才算 ETA；没给就只报"已做 N 个"（`eta=` 缺省）。
//!    谎报的进度条比没有进度条更糟。
//! 3. **节流到 4 Hz**：否则日志本身成为 I/O 热点（一万对组合会刷爆管道）。
//!
//! # 输出格式（给 UI 解析，不给人读）
//!
//! ```text
//! PROGRESS seq=12 t=3.412 stage=diffraction done=2400 total=96100 eta=384.6 note=LS2→MP3
//! ```
//!
//! 键值用空格分隔、值里不许有空格（`note` 已做替换）。开启方式：环境变量
//! `RART_PROGRESS=1`（或 `RART_PROGRESS=2` 连 0 %/100 % 也打）。**默认静默**——不影响既有输出与判据。
//!
//! # 用法
//!
//! ```no_run
//! use rart_core::progress::Reporter;
//! let mut r = Reporter::new("bake");
//! {
//!     let mut s = r.stage("mesh", None);       // 总量未知 ⇒ 不报百分比
//!     s.done(1, "12.4 MB");
//! }
//! {
//!     let mut d = r.stage("diffraction", Some(96_100));
//!     d.done(2400, "LS2->MP3");
//! }
//! r.finish();
//! ```

use std::io::Write;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

static SEQ: AtomicU64 = AtomicU64::new(0);

fn enabled() -> u8 {
    std::env::var("RART_PROGRESS").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
}

fn sanitize(s: &str) -> String {
    s.chars().map(|c| if c.is_whitespace() { '_' } else { c }).collect()
}

/// 一个烘焙任务的总进度。
pub struct Reporter {
    label: String,
    t0: Instant,
    last_emit: f64,
    throttle: f64,
    level: u8,
}

impl Reporter {
    pub fn new(label: &str) -> Self {
        Self {
            label: sanitize(label),
            t0: Instant::now(),
            last_emit: -1e9,
            throttle: 0.25,       // 4 Hz
            level: enabled(),
        }
    }

    pub fn elapsed(&self) -> f64 { self.t0.elapsed().as_secs_f64() }

    fn emit(&mut self, stage: &str, done: u64, total: Option<u64>, note: &str, force: bool) {
        if self.level == 0 { return }
        let t = self.elapsed();
        let pct = total.map(|tt| if tt == 0 { 100.0 } else { 100.0 * done as f64 / tt as f64 });
        let interesting = matches!(pct, Some(p) if p > 0.0 && p < 100.0);
        if !force && !interesting && self.level < 2 { return }
        if !force && t - self.last_emit < self.throttle { return }
        self.last_emit = t;
        // `[决策 2026-12-14 用户定]` ETA = 已做比例 × 已耗时。**不做加权/学习**：
        // 进度条只给主观反馈，均匀递增的百分比比"忽高忽低的精确值"更可接受。
        let eta = match (total, pct) {
            (Some(_), Some(p)) if done > 0 && p > 0.5 => {
                let per = t / done as f64;
                let rest = (total.unwrap().saturating_sub(done)) as f64;
                format!("{:.1}", per * rest)
            }
            _ => "-".into(),
        };
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let mut e = std::io::stderr().lock();
        let _ = writeln!(
            e,
            "PROGRESS seq={} t={:.3} job={} stage={} done={}{} eta={} note={}",
            seq, t, self.label, stage, done,
            total.map(|v| format!(" total={} pct={:.1}", v, pct.unwrap_or(0.0))).unwrap_or_default(),
            eta, sanitize(note),
        );
    }

    /// 开一个阶段。`total = None` ⇒ 只报"已做 N"，不报百分比（**不猜**）。
    pub fn stage(&mut self, name: &str, total: Option<u64>) -> Stage<'_> {
        self.emit(name, 0, total, "start", true);
        Stage { rep: self, name: name.to_string(), total }
    }

    /// 阶段之外的瞬时事件（如"材质表 12 组"这种一次性信息）。
    pub fn note(&mut self, stage: &str, note: &str) {
        self.emit(stage, 0, None, note, true);
    }

    pub fn finish(&mut self) {
        self.emit("done", 1, Some(1), "finished", true);
    }
}

/// 一个阶段的句柄（`Drop` 时自动打完成行，调用方不需要记得收尾）。
pub struct Stage<'a> {
    rep: &'a mut Reporter,
    name: String,
    total: Option<u64>,
}

impl Stage<'_> {
    pub fn done(&mut self, n: u64, note: &str) {
        self.rep.emit(&self.name, n, self.total, note, false);
    }
    /// 强制打一行（阶段开始/结束用，不受节流限制）。
    pub fn done_force(&mut self, n: u64, note: &str) {
        self.rep.emit(&self.name, n, self.total, note, true);
    }
    pub fn total(&self) -> Option<u64> { self.total }
}

impl Drop for Stage<'_> {
    fn drop(&mut self) {
        let t = self.total.unwrap_or(1);
        self.rep.emit(&self.name, t, self.total, "stage_done", true);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn silent_by_default() {
        // 未设 RART_PROGRESS ⇒ 不产生任何副作用（不能污染既有判据的输出）
        std::env::remove_var("RART_PROGRESS");
        let mut r = Reporter::new("t");
        { let mut s = r.stage("x", Some(10)); s.done(5, "half"); }
        r.finish();
        assert_eq!(enabled(), 0);
    }

    #[test]
    fn eta_is_not_invented_without_total() {
        std::env::set_var("RART_PROGRESS", "1");
        let mut r = Reporter::new("t");
        let s = r.stage("unknown", None);
        assert_eq!(s.total(), None, "没给总量就必须是 None（不许猜）");
        drop(s);
        let s2 = r.stage("known", Some(100));
        assert_eq!(s2.total(), Some(100));
        drop(s2);
        std::env::remove_var("RART_PROGRESS");
    }

    #[test]
    fn note_is_space_free() {
        assert_eq!(sanitize("LS2 → MP3 x"), "LS2_→_MP3_x");
    }
}
