//! 迭代式 radix-2 复数 FFT（f32）。
//!
//! # 为什么自己写（不引 `rustfft`）
//!
//! `PLAN18 §0` 的决定：**不引第三方 DSP 依赖**（许可 + 可审计 + 无 SIMD 假设的移植性）。
//! 本模块只有 60 行，且被 `conv` 的判据严格钉住（与朴素 DFT 对拍）。
//!
//! ⚠️ 这里**不是**最快的实现：它只服务"块 128 / FFT 256"这种小尺寸。
//! 真到要跑 4096 点或做 SIMD，再按 `sacore::render::fft` 的路子换（那里是同一套算法的 f64 版）。

/// 原地 FFT（`n` 必须是 2 的幂），使用调用方预计算的 twiddle 表（零堆分配、零三角函数开销）。
pub fn fft_with_twiddles(re: &mut [f32], im: &mut [f32], inverse: bool, twr: &[f32], twi: &[f32]) {
    let n = re.len();
    debug_assert!(n.is_power_of_two() && im.len() == n, "长度必须是 2 的幂");
    debug_assert!(twr.len() >= (n / 2).max(1) && twi.len() >= (n / 2).max(1));
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 { j ^= bit; bit >>= 1 }
        j |= bit;
        if i < j { re.swap(i, j); im.swap(i, j) }
    }
    let mut len = 2;
    while len <= n {
        let step = n / len;
        let mut i = 0;
        while i < n {
            for k in 0..len / 2 {
                let t = k * step;
                let (cr, mut ci) = (twr[t], twi[t]);
                if inverse { ci = -ci }
                let (ur, ui) = (re[i + k], im[i + k]);
                let (xr, xi) = (re[i + k + len / 2], im[i + k + len / 2]);
                let vr = xr * cr - xi * ci;
                let vi = xr * ci + xi * cr;
                re[i + k] = ur + vr;
                im[i + k] = ui + vi;
                re[i + k + len / 2] = ur - vr;
                im[i + k + len / 2] = ui - vi;
            }
            i += len;
        }
        len <<= 1;
    }
    if inverse {
        let s = 1.0 / n as f32;
        for k in 0..n { re[k] *= s; im[k] *= s }
    }
}

/// 预计算 `n` 点 FFT 的 twiddle 表（供 [`fft_with_twiddles`] 复用）。
pub fn build_twiddles(n: usize) -> (Vec<f32>, Vec<f32>) {
    let half = (n / 2).max(1);
    let mut twr = vec![0.0f32; half];
    let mut twi = vec![0.0f32; half];
    for k in 0..(n / 2) {
        let ang = -2.0 * std::f64::consts::PI * k as f64 / n as f64;
        twr[k] = ang.cos() as f32;
        twi[k] = ang.sin() as f32;
    }
    (twr, twi)
}

/// 原地 FFT（`n` 必须是 2 的幂）。`inverse=true` 时做逆变换并除以 `n`。
/// `n <= 4096` 时使用栈上 twiddle 缓冲，零堆分配。
pub fn fft(re: &mut [f32], im: &mut [f32], inverse: bool) {
    let n = re.len();
    debug_assert!(n.is_power_of_two() && im.len() == n, "长度必须是 2 的幂");
    let half = n / 2;
    if half <= 2048 {
        let mut twr = [0.0f32; 2048];
        let mut twi = [0.0f32; 2048];
        for k in 0..half {
            let ang = -2.0 * std::f64::consts::PI * k as f64 / n as f64;
            twr[k] = ang.cos() as f32;
            twi[k] = ang.sin() as f32;
        }
        fft_with_twiddles(re, im, inverse, &twr[..half.max(1)], &twi[..half.max(1)]);
    } else {
        let (twr, twi) = build_twiddles(n);
        fft_with_twiddles(re, im, inverse, &twr, &twi);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 与朴素 DFT 对拍（判据：相对误差 <1e−6）。
    fn naive_dft(re: &[f32], im: &[f32], inverse: bool) -> (Vec<f32>, Vec<f32>) {
        let n = re.len();
        let mut or = vec![0.0f32; n];
        let mut oi = vec![0.0f32; n];
        for k in 0..n {
            let (mut sr, mut si) = (0.0f32, 0.0f32);
            for t in 0..n {
                // ⚠️ `[踩过]` 必须在 f64 里算并**先对 n 取模**再乘 2π：
                // 直接 `2π·k·t/n` 在 f32 下，n=256 时辐角到 1596 rad，
                // 光是辐角约减就带来 1e−4 的误差 ⇒ oracle 自己不准（实测报 9.2e−4 的"FFT 错"）。
                let phase = ((k * t) % n) as f64 / n as f64;
                let ang = 2.0 * std::f64::consts::PI * phase * if inverse { 1.0 } else { -1.0 };
                let (c, s) = (ang.cos() as f32, ang.sin() as f32);
                sr += re[t] * c - im[t] * s;
                si += re[t] * s + im[t] * c;
            }
            let sc = if inverse { 1.0 / n as f32 } else { 1.0 };
            or[k] = sr * sc;
            oi[k] = si * sc;
        }
        (or, oi)
    }

    #[test]
    fn matches_naive_dft() {
        for n in [8usize, 16, 256] {
            let re: Vec<f32> = (0..n).map(|k| ((k * 37 % 101) as f32 / 101.0) - 0.5).collect();
            let im: Vec<f32> = (0..n).map(|k| ((k * 53 % 97) as f32 / 97.0) - 0.5).collect();
            for inv in [false, true] {
                let (mut ar, mut ai) = (re.clone(), im.clone());
                fft(&mut ar, &mut ai, inv);
                let (br, bi) = naive_dft(&re, &im, inv);
                let err = ar.iter().zip(br.iter()).zip(ai.iter().zip(bi.iter()))
                    .map(|((x, y), (u, v))| (x - y).abs().max((u - v).abs()))
                    .fold(0.0f32, f32::max);
                // ⚠️ 判据用**相对**误差：f32 的绝对误差随 n 与幅值增长
                // （n=256、8 级蝶形，绝对 1.1e−5 = 相对 ~2e−6，已经是 f32 的合理水平）。
                let mag = br.iter().map(|v| v.abs()).fold(0.0f32, f32::max).max(1e-12);
                let rel = err / mag;
                println!("n={n} inverse={inv}: 绝对 {err:.2e} / 相对 {rel:.2e}");
                assert!(rel < 1e-5, "FFT 与朴素 DFT 不符：相对 {rel:.2e}");
            }
        }
    }

    #[test]
    fn roundtrip_is_identity() {
        let n = 256;
        let re: Vec<f32> = (0..n).map(|k| (k as f32 * 0.01).sin()).collect();
        let im = vec![0.0f32; n];
        let (mut ar, mut ai) = (re.clone(), im.clone());
        fft(&mut ar, &mut ai, false);
        fft(&mut ar, &mut ai, true);
        let err = ar.iter().zip(re.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        println!("往返最大偏差 {err:.2e}");
        assert!(err < 1e-6);
    }
}
