//! Deterministic numerical primitives, exact integer accumulators, `libm`-backed
//! transcendentals, robust statistics, multiple-testing corrections, and pyramid
//! coordinate math with 0-bit drift between native and `wasm32-unknown-unknown`.

use pixelogy_codecs::types::PixelBuffer;
use rand_chacha::rand_core::{Rng, SeedableRng};
pub use rand_chacha::ChaCha8Rng;

use crate::error::{EngineError, EngineResult};

pub const PI: f64 = core::f64::consts::PI;
pub const TAU: f64 = core::f64::consts::TAU;
pub const LN_2: f64 = core::f64::consts::LN_2;
pub const SQRT_2: f64 = core::f64::consts::SQRT_2;

// ---------------------------------------------------------------------------
// Deterministic PRNG (64-bit native <-> 32-bit WASM identical)
// ---------------------------------------------------------------------------

/// Construct a deterministic `ChaCha8Rng` seeded from a 64-bit seed.
#[inline]
pub fn deterministic_rng(seed: u64) -> ChaCha8Rng {
    ChaCha8Rng::seed_from_u64(seed)
}

/// Draw a uniform `f64` in `[0.0, 1.0)` strictly from `next_u64` (53 bits of precision).
/// Identical on 64-bit native and 32-bit WASM targets.
#[inline]
pub fn next_f64_unit(rng: &mut ChaCha8Rng) -> f64 {
    let bits = rng.next_u64() >> 11;
    (bits as f64) * (1.0 / ((1u64 << 53) as f64))
}

/// Draw an unbiased `u64` in `[0, upper)` strictly from `next_u64` (never depends on `usize` width).
#[inline]
pub fn next_u64_below(rng: &mut ChaCha8Rng, upper: u64) -> u64 {
    if upper <= 1 {
        return 0;
    }
    let zone = u64::MAX - (u64::MAX % upper);
    loop {
        let v = rng.next_u64();
        if v < zone {
            return v % upper;
        }
    }
}

/// Draw a standard normal `N(0, 1)` variate via Box-Muller backed by `libm`.
#[inline]
pub fn next_normal_f64(rng: &mut ChaCha8Rng) -> f64 {
    let u1 = next_f64_unit(rng).max(1e-15);
    let u2 = next_f64_unit(rng);
    let r = det_sqrt(-2.0 * det_ln(u1));
    r * det_cos(TAU * u2)
}

/// Draw a Poisson variate with mean `lambda` using Knuth's method for small `lambda`
/// and a `libm`-backed normal approximation for large `lambda`.
pub fn next_poisson_u64(rng: &mut ChaCha8Rng, lambda: f64) -> u64 {
    if lambda <= 0.0 || !lambda.is_finite() {
        return 0;
    }
    if lambda < 30.0 {
        let l = det_exp(-lambda);
        let mut k: u64 = 0;
        let mut p = 1.0;
        loop {
            k += 1;
            p *= next_f64_unit(rng).max(1e-16);
            if p <= l {
                return k - 1;
            }
        }
    } else {
        let sample = lambda + det_sqrt(lambda) * next_normal_f64(rng);
        if sample <= 0.0 {
            0
        } else {
            det_round(sample) as u64
        }
    }
}

/// Deterministic Fisher-Yates shuffle strictly driven by `next_u64_below` (0-bit drift native<->WASM).
pub fn deterministic_shuffle<T>(rng: &mut ChaCha8Rng, slice: &mut [T]) {
    let len = slice.len();
    if len <= 1 {
        return;
    }
    let mut i = len - 1;
    while i > 0 {
        let j = next_u64_below(rng, (i as u64) + 1) as usize;
        slice.swap(i, j);
        i -= 1;
    }
}

// ---------------------------------------------------------------------------
// Compensated floating-point summation (Neumaier & Kahan)
// ---------------------------------------------------------------------------

/// Improved Kahan-Babuška-Neumaier compensated floating-point accumulator.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct NeumaierSum {
    sum: f64,
    comp: f64,
}

impl NeumaierSum {
    #[inline]
    pub const fn new() -> Self {
        Self {
            sum: 0.0,
            comp: 0.0,
        }
    }

    #[inline]
    pub fn add(&mut self, value: f64) {
        let t = self.sum + value;
        if det_fabs(self.sum) >= det_fabs(value) {
            self.comp += (self.sum - t) + value;
        } else {
            self.comp += (value - t) + self.sum;
        }
        self.sum = t;
    }

    #[inline]
    pub fn add_slice(&mut self, values: &[f64]) {
        for &v in values {
            self.add(v);
        }
    }

    /// Deterministically merge another `NeumaierSum` accumulator into `self`.
    #[inline]
    pub fn merge(&mut self, other: Self) {
        self.add(other.sum);
        self.add(other.comp);
    }

    #[inline]
    pub fn total(&self) -> f64 {
        self.sum + self.comp
    }
}

/// Neumaier compensated sum over a slice of `f64`.
pub fn neumaier_sum_f64(values: &[f64]) -> f64 {
    let mut acc = NeumaierSum::new();
    acc.add_slice(values);
    acc.total()
}

/// Classic Kahan compensated summation over a slice of `f64`.
pub fn kahan_sum_f64(values: &[f64]) -> f64 {
    let mut sum = 0.0_f64;
    let mut c = 0.0_f64;
    for &x in values {
        let y = x - c;
        let t = sum + y;
        c = (t - sum) - y;
        sum = t;
    }
    sum
}

// ---------------------------------------------------------------------------
// Exact overflow-free integer pixel accumulation helpers
// ---------------------------------------------------------------------------

/// Exact `u64` sum of 8-bit pixels (overflow-free up to `7.2e16` pixels).
#[inline]
pub fn sum_u8_exact(pixels: &[u8]) -> u64 {
    let mut total: u64 = 0;
    for &p in pixels {
        total += p as u64;
    }
    total
}

/// Exact `u64` sum of 16-bit pixels (overflow-free up to `2.8e14` pixels, i.e., `> 16M x 16M`).
#[inline]
pub fn sum_u16_exact(pixels: &[u16]) -> u64 {
    let mut total: u64 = 0;
    for &p in pixels {
        total += p as u64;
    }
    total
}

/// Exact `u128` sum of squared 16-bit pixels (zero overflow for any image size).
#[inline]
pub fn sum_u16_squared_exact(pixels: &[u16]) -> u128 {
    let mut total: u128 = 0;
    for &p in pixels {
        let v = p as u128;
        total += v * v;
    }
    total
}

/// Exact `i128` sum of signed 16-bit pixels.
#[inline]
pub fn sum_i16_exact(pixels: &[i16]) -> i128 {
    let mut total: i128 = 0;
    for &p in pixels {
        total += p as i128;
    }
    total
}

/// Exact overflow-free `i128` background-subtracted densitometry sum over `u16` pixels.
/// Preserves negative residuals without clamping bias.
#[inline]
pub fn sum_u16_minus_bg_exact(pixels: &[u16], background: u16) -> i128 {
    let bg = background as i128;
    let mut total: i128 = 0;
    for &p in pixels {
        total += (p as i128) - bg;
    }
    total
}

/// Exact `u64` masked pixel sum returning `(sum, included_count)`.
pub fn sum_u16_masked_exact(pixels: &[u16], mask: &[bool]) -> EngineResult<(u64, u64)> {
    if pixels.len() != mask.len() {
        return Err(EngineError::DimensionMismatch {
            expected: pixels.len().to_string(),
            actual: mask.len().to_string(),
        });
    }
    let mut total: u64 = 0;
    let mut count: u64 = 0;
    for (&p, &m) in pixels.iter().zip(mask.iter()) {
        if m {
            total += p as u64;
            count += 1;
        }
    }
    Ok((total, count))
}

/// Checked overflow-free `u64` sum of a rectangular ROI `[x0, x1) x [y0, y1)` in a `u16` plane.
pub fn sum_u16_rect_exact(
    pixels: &[u16],
    width: usize,
    height: usize,
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
) -> Option<(u64, u64)> {
    let expected_len = width.checked_mul(height)?;
    if pixels.len() < expected_len || x0 > x1 || y0 > y1 || x1 > width || y1 > height {
        return None;
    }
    let mut total: u64 = 0;
    let mut count: u64 = 0;
    for y in y0..y1 {
        let row_start = y * width;
        let row = &pixels[row_start + x0..row_start + x1];
        for &p in row {
            total += p as u64;
            count += 1;
        }
    }
    Some((total, count))
}

// ---------------------------------------------------------------------------
// `libm`-backed deterministic transcendentals
// ---------------------------------------------------------------------------

#[inline]
pub fn det_exp(x: f64) -> f64 {
    libm::exp(x)
}

#[inline]
pub fn det_ln(x: f64) -> f64 {
    libm::log(x)
}

#[inline]
pub fn det_log10(x: f64) -> f64 {
    libm::log10(x)
}

#[inline]
pub fn det_log2(x: f64) -> f64 {
    libm::log2(x)
}

#[inline]
pub fn det_pow(x: f64, y: f64) -> f64 {
    libm::pow(x, y)
}

#[inline]
pub fn det_sqrt(x: f64) -> f64 {
    libm::sqrt(x)
}

#[inline]
pub fn det_cbrt(x: f64) -> f64 {
    libm::cbrt(x)
}

#[inline]
pub fn det_sin(x: f64) -> f64 {
    libm::sin(x)
}

#[inline]
pub fn det_cos(x: f64) -> f64 {
    libm::cos(x)
}

#[inline]
pub fn det_tan(x: f64) -> f64 {
    libm::tan(x)
}

#[inline]
pub fn det_atan2(y: f64, x: f64) -> f64 {
    libm::atan2(y, x)
}

#[inline]
pub fn det_hypot(x: f64, y: f64) -> f64 {
    libm::hypot(x, y)
}

#[inline]
pub fn det_floor(x: f64) -> f64 {
    libm::floor(x)
}

#[inline]
pub fn det_ceil(x: f64) -> f64 {
    libm::ceil(x)
}

#[inline]
pub fn det_round(x: f64) -> f64 {
    libm::round(x)
}

#[inline]
pub fn det_fabs(x: f64) -> f64 {
    // IEEE-754 bit-exact sign-bit clear (bit-identical to `libm::fabs` on native & wasm32)
    f64::from_bits(x.to_bits() & 0x7FFF_FFFF_FFFF_FFFF)
}

#[inline]
pub fn det_erf(x: f64) -> f64 {
    libm::erf(x)
}

#[inline]
pub fn det_erfc(x: f64) -> f64 {
    libm::erfc(x)
}

#[inline]
pub fn det_asinh(x: f64) -> f64 {
    libm::asinh(x)
}

// ---------------------------------------------------------------------------
// Robust descriptive statistics
// ---------------------------------------------------------------------------

fn sorted_finite(values: &[f64]) -> Vec<f64> {
    let mut v: Vec<f64> = values.iter().copied().filter(|x| x.is_finite()).collect();
    v.sort_by(f64::total_cmp);
    v
}

/// Deterministic median of finite `f64` values. Returns `None` if no finite values exist.
pub fn median_f64(values: &[f64]) -> Option<f64> {
    let v = sorted_finite(values);
    if v.is_empty() {
        return None;
    }
    let n = v.len();
    if n % 2 == 1 {
        Some(v[n / 2])
    } else {
        Some(0.5 * (v[n / 2 - 1] + v[n / 2]))
    }
}

/// Raw Median Absolute Deviation: `median(|x_i - median(x)|)`.
pub fn mad_f64(values: &[f64]) -> Option<f64> {
    let med = median_f64(values)?;
    let devs: Vec<f64> = values
        .iter()
        .copied()
        .filter(|x| x.is_finite())
        .map(|x| det_fabs(x - med))
        .collect();
    median_f64(&devs)
}

/// Normal-consistent MAD scale estimator: `1.4826 * mad_f64(values)`.
pub fn mad_sigma_f64(values: &[f64]) -> Option<f64> {
    mad_f64(values).map(|m| 1.4826 * m)
}

/// Linear-interpolated percentile (`p` in `[0.0, 100.0]`, NumPy/SciPy `linear` convention).
pub fn percentile_f64(values: &[f64], p: f64) -> Option<f64> {
    if !p.is_finite() {
        return None;
    }
    let v = sorted_finite(values);
    if v.is_empty() {
        return None;
    }
    let p_clamped = p.clamp(0.0, 100.0);
    if v.len() == 1 {
        return Some(v[0]);
    }
    let pos = (p_clamped / 100.0) * ((v.len() - 1) as f64);
    let lo = det_floor(pos) as usize;
    let hi = det_ceil(pos) as usize;
    let frac = pos - (lo as f64);
    Some(v[lo] * (1.0 - frac) + v[hi] * frac)
}

/// Two-pass compensated mean and sample standard deviation (`ddof = 1`, `0.0` if `n == 1`).
pub fn mean_std_f64(values: &[f64]) -> Option<(f64, f64)> {
    let mut sum = NeumaierSum::new();
    let mut n: usize = 0;
    for &x in values {
        if x.is_finite() {
            sum.add(x);
            n += 1;
        }
    }
    if n == 0 {
        return None;
    }
    let mean = sum.total() / (n as f64);
    if n == 1 {
        return Some((mean, 0.0));
    }
    let mut sq = NeumaierSum::new();
    for &x in values {
        if x.is_finite() {
            let d = x - mean;
            sq.add(d * d);
        }
    }
    let var = (sq.total() / ((n - 1) as f64)).max(0.0);
    Some((mean, det_sqrt(var)))
}

/// Symmetric trimmed mean dropping `trim_fraction` (e.g. `0.10` for 10%) from each tail.
pub fn trimmed_mean_f64(values: &[f64], trim_fraction: f64) -> Option<f64> {
    let v = sorted_finite(values);
    if v.is_empty() {
        return None;
    }
    let tf = trim_fraction.clamp(0.0, 0.49);
    let k = det_floor((v.len() as f64) * tf) as usize;
    let slice = if 2 * k < v.len() {
        &v[k..v.len() - k]
    } else {
        &v[..]
    };
    Some(neumaier_sum_f64(slice) / (slice.len() as f64))
}

// ---------------------------------------------------------------------------
// Multiple-testing correction (Benjamini-Hochberg FDR & Holm-Bonferroni FWER)
// ---------------------------------------------------------------------------

/// Benjamini-Hochberg step-up False Discovery Rate (FDR) adjustment.
/// Returns adjusted p-values in the original input order, clamped to `[0.0, 1.0]`.
pub fn benjamini_hochberg_fdr(p_values: &[f64]) -> Vec<f64> {
    let n = p_values.len();
    let mut out = vec![f64::NAN; n];
    let mut valid: Vec<(usize, f64)> = p_values
        .iter()
        .enumerate()
        .filter(|(_, p)| p.is_finite())
        .map(|(i, &p)| (i, p.clamp(0.0, 1.0)))
        .collect();
    let m = valid.len();
    if m == 0 {
        return out;
    }
    valid.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));

    let mut adj = vec![0.0_f64; m];
    let mut running_min = 1.0_f64;
    for rank_rev in (0..m).rev() {
        let rank_1based = (rank_rev + 1) as f64;
        let candidate = (valid[rank_rev].1 * (m as f64)) / rank_1based;
        if candidate < running_min {
            running_min = candidate;
        }
        adj[rank_rev] = running_min.clamp(0.0, 1.0);
    }
    for (pos, &(orig_idx, _)) in valid.iter().enumerate() {
        out[orig_idx] = adj[pos];
    }
    out
}

/// Holm-Bonferroni step-down Family-Wise Error Rate (FWER) adjustment.
/// Returns adjusted p-values in the original input order, clamped to `[0.0, 1.0]`.
pub fn holm_bonferroni_fwer(p_values: &[f64]) -> Vec<f64> {
    let n = p_values.len();
    let mut out = vec![f64::NAN; n];
    let mut valid: Vec<(usize, f64)> = p_values
        .iter()
        .enumerate()
        .filter(|(_, p)| p.is_finite())
        .map(|(i, &p)| (i, p.clamp(0.0, 1.0)))
        .collect();
    let m = valid.len();
    if m == 0 {
        return out;
    }
    valid.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));

    let mut running_max = 0.0_f64;
    for (k, &(orig_idx, p)) in valid.iter().enumerate() {
        let candidate = p * ((m - k) as f64);
        if candidate > running_max {
            running_max = candidate;
        }
        out[orig_idx] = running_max.clamp(0.0, 1.0);
    }
    out
}

// ---------------------------------------------------------------------------
// PixelBuffer linear f64 conversion & Pyramid coordinate math (Kani-verified)
// ---------------------------------------------------------------------------

/// Convert any `PixelBuffer` into linear native `f64` sensor intensities.
pub fn pixel_buffer_to_f64(buf: &PixelBuffer) -> Vec<f64> {
    match buf {
        PixelBuffer::U8(v) => v.iter().map(|&x| x as f64).collect(),
        PixelBuffer::U16(v) => v.iter().map(|&x| x as f64).collect(),
        PixelBuffer::I16(v) => v.iter().map(|&x| x as f64).collect(),
        PixelBuffer::F32(v) => v.iter().map(|&x| x as f64).collect(),
    }
}

/// Dimension of a power-of-two resolution pyramid at `level` (`level = 0` is full-res).
/// Returns at least `1` whenever `base_dim >= 1`, and `0` when `base_dim == 0`.
#[inline]
pub fn pyramid_level_dim(base_dim: u32, level: u32) -> u32 {
    if base_dim == 0 {
        return 0;
    }
    if level >= 32 {
        return 1;
    }
    let shifted = base_dim >> level;
    if shifted == 0 {
        1
    } else {
        shifted
    }
}

/// Number of tiles needed to cover `dim` pixels with non-zero `tile_size`.
#[inline]
pub fn pyramid_tile_count(dim: u32, tile_size: u32) -> Option<u32> {
    if tile_size == 0 {
        return None;
    }
    Some(dim.div_ceil(tile_size))
}

/// Exact pixel bounds `(x0, y0, x1, y1)` of tile `(tx, ty)` at pyramid level `level`.
/// Guaranteed `x0 <= x1 <= level_w` and `y0 <= y1 <= level_h` when `Some(...)` is returned.
#[inline]
pub fn pyramid_tile_bounds(
    base_w: u32,
    base_h: u32,
    level: u32,
    tile_size: u32,
    tx: u32,
    ty: u32,
) -> Option<(u32, u32, u32, u32)> {
    if base_w == 0 || base_h == 0 || tile_size == 0 {
        return None;
    }
    let lw = pyramid_level_dim(base_w, level);
    let lh = pyramid_level_dim(base_h, level);
    let nx = pyramid_tile_count(lw, tile_size)?;
    let ny = pyramid_tile_count(lh, tile_size)?;
    if tx >= nx || ty >= ny {
        return None;
    }
    let x0 = tx.checked_mul(tile_size)?;
    let y0 = ty.checked_mul(tile_size)?;
    if x0 >= lw || y0 >= lh {
        return None;
    }
    let x1 = x0.saturating_add(tile_size).min(lw);
    let y1 = y0.saturating_add(tile_size).min(lh);
    Some((x0, y0, x1, y1))
}

/// Deterministic small dense linear solver `A * x = b` (`n x n` row-major) via Gaussian
/// elimination with partial pivoting. Returns `None` if singular.
pub(crate) fn solve_linear_system(a: &[f64], b: &[f64], n: usize) -> Option<Vec<f64>> {
    if n == 0 || a.len() != n * n || b.len() != n {
        return None;
    }
    let mut m = a.to_vec();
    let mut rhs = b.to_vec();

    for col in 0..n {
        let mut pivot_row = col;
        let mut pivot_abs = det_fabs(m[col * n + col]);
        for row in (col + 1)..n {
            let v = det_fabs(m[row * n + col]);
            if v > pivot_abs {
                pivot_abs = v;
                pivot_row = row;
            }
        }
        if pivot_abs < 1e-14 || !pivot_abs.is_finite() {
            return None;
        }
        if pivot_row != col {
            for k in col..n {
                m.swap(col * n + k, pivot_row * n + k);
            }
            rhs.swap(col, pivot_row);
        }
        let diag = m[col * n + col];
        for row in (col + 1)..n {
            let factor = m[row * n + col] / diag;
            m[row * n + col] = 0.0;
            for k in (col + 1)..n {
                m[row * n + k] -= factor * m[col * n + k];
            }
            rhs[row] -= factor * rhs[col];
        }
    }

    let mut x = vec![0.0_f64; n];
    for row in (0..n).rev() {
        let mut s = NeumaierSum::new();
        for k in (row + 1)..n {
            s.add(m[row * n + k] * x[k]);
        }
        let val = (rhs[row] - s.total()) / m[row * n + row];
        if !val.is_finite() {
            return None;
        }
        x[row] = val;
    }
    Some(x)
}

/// Simple deterministic 1D radix-2 FFT + Bluestein arbitrary-length exact FFT
/// (backed strictly by `libm::sin`/`libm::cos` for 0-bit drift native <-> WASM).
pub(crate) fn fft_1d(re: &mut [f64], im: &mut [f64], inverse: bool) {
    let n = re.len();
    debug_assert_eq!(n, im.len());
    if n <= 1 {
        return;
    }
    if n.is_power_of_two() {
        fft_radix2(re, im, inverse);
    } else {
        fft_bluestein(re, im, inverse);
    }
}

fn fft_radix2(re: &mut [f64], im: &mut [f64], inverse: bool) {
    let n = re.len();
    // Bit-reversal permutation
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    let sign = if inverse { 1.0 } else { -1.0 };
    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let angle_step = sign * TAU / (len as f64);
        let mut start = 0usize;
        while start < n {
            for k in 0..half {
                let ang = angle_step * (k as f64);
                let wr = det_cos(ang);
                let wi = det_sin(ang);
                let idx1 = start + k;
                let idx2 = idx1 + half;
                let tr = wr * re[idx2] - wi * im[idx2];
                let ti = wr * im[idx2] + wi * re[idx2];
                re[idx2] = re[idx1] - tr;
                im[idx2] = im[idx1] - ti;
                re[idx1] += tr;
                im[idx1] += ti;
            }
            start += len;
        }
        len <<= 1;
    }

    if inverse {
        let inv_n = 1.0 / (n as f64);
        for i in 0..n {
            re[i] *= inv_n;
            im[i] *= inv_n;
        }
    }
}

fn fft_bluestein(re: &mut [f64], im: &mut [f64], inverse: bool) {
    let n = re.len();
    let m = (2 * n - 1).next_power_of_two();
    let sign = if inverse { 1.0 } else { -1.0 };

    let mut chirp_re = vec![0.0_f64; n];
    let mut chirp_im = vec![0.0_f64; n];
    for k in 0..n {
        let k2 = ((k as u64) * (k as u64)) % ((2 * n) as u64);
        let ang = sign * PI * (k2 as f64) / (n as f64);
        chirp_re[k] = det_cos(ang);
        chirp_im[k] = det_sin(ang);
    }

    let mut a_re = vec![0.0_f64; m];
    let mut a_im = vec![0.0_f64; m];
    for k in 0..n {
        a_re[k] = re[k] * chirp_re[k] - im[k] * chirp_im[k];
        a_im[k] = re[k] * chirp_im[k] + im[k] * chirp_re[k];
    }

    let mut b_re = vec![0.0_f64; m];
    let mut b_im = vec![0.0_f64; m];
    b_re[0] = chirp_re[0];
    b_im[0] = -chirp_im[0];
    for k in 1..n {
        b_re[k] = chirp_re[k];
        b_im[k] = -chirp_im[k];
        b_re[m - k] = chirp_re[k];
        b_im[m - k] = -chirp_im[k];
    }

    fft_radix2(&mut a_re, &mut a_im, false);
    fft_radix2(&mut b_re, &mut b_im, false);
    for i in 0..m {
        let tr = a_re[i] * b_re[i] - a_im[i] * b_im[i];
        let ti = a_re[i] * b_im[i] + a_im[i] * b_re[i];
        a_re[i] = tr;
        a_im[i] = ti;
    }
    fft_radix2(&mut a_re, &mut a_im, true);

    let scale = if inverse { 1.0 / (n as f64) } else { 1.0 };
    for k in 0..n {
        let tr = a_re[k] * chirp_re[k] - a_im[k] * chirp_im[k];
        let ti = a_re[k] * chirp_im[k] + a_im[k] * chirp_re[k];
        re[k] = tr * scale;
        im[k] = ti * scale;
    }
}

/// Deterministic 2D FFT (row-major `height x width`).
pub(crate) fn fft_2d(re: &mut [f64], im: &mut [f64], width: usize, height: usize, inverse: bool) {
    debug_assert_eq!(re.len(), width * height);
    debug_assert_eq!(im.len(), width * height);
    // Row transforms
    for y in 0..height {
        let start = y * width;
        fft_1d(
            &mut re[start..start + width],
            &mut im[start..start + width],
            inverse,
        );
    }
    // Column transforms
    let mut col_re = vec![0.0_f64; height];
    let mut col_im = vec![0.0_f64; height];
    for x in 0..width {
        for y in 0..height {
            col_re[y] = re[y * width + x];
            col_im[y] = im[y * width + x];
        }
        fft_1d(&mut col_re, &mut col_im, inverse);
        for y in 0..height {
            re[y * width + x] = col_re[y];
            im[y * width + x] = col_im[y];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_chacha8_determinism() {
        let mut r1 = deterministic_rng(42);
        let mut r2 = deterministic_rng(42);
        for _ in 0..32 {
            assert_eq!(r1.next_u64(), r2.next_u64());
        }
        let mut a = vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
        let mut b = a.clone();
        deterministic_shuffle(&mut r1, &mut a);
        deterministic_shuffle(&mut r2, &mut b);
        assert_eq!(a, b);
    }

    #[test]
    fn test_neumaier_and_kahan_precision() {
        let vals = [1.0, 1e16, 1.0, -1e16];
        let mut ns = NeumaierSum::new();
        ns.add_slice(&vals);
        assert!((ns.total() - 2.0).abs() < 1e-12);
        let tiny = vec![1e-10_f64; 10_000];
        assert!((kahan_sum_f64(&tiny) - 1e-6).abs() < 1e-15);
    }

    #[test]
    fn test_exact_accumulators() {
        let pix = vec![65535_u16; 1000];
        assert_eq!(sum_u16_exact(&pix), 65_535_000);
        assert_eq!(sum_u16_minus_bg_exact(&[100, 200, 50], 120), -10);
        let (s, c) = sum_u16_rect_exact(&[1, 2, 3, 4, 5, 6], 3, 2, 1, 0, 3, 2).unwrap();
        assert_eq!((s, c), (2 + 3 + 5 + 6, 4));
    }

    #[test]
    fn test_robust_stats_and_fdr_fwer() {
        let data = [10.0, 12.0, 11.0, 13.0, 100.0];
        assert_eq!(median_f64(&data), Some(12.0));
        assert_eq!(mad_f64(&data), Some(1.0));
        assert!((percentile_f64(&[1.0, 2.0, 3.0, 4.0], 50.0).unwrap() - 2.5).abs() < 1e-12);

        let ps = [0.001, 0.04, 0.03, 0.5];
        let fdr = benjamini_hochberg_fdr(&ps);
        assert!((fdr[0] - 0.004).abs() < 1e-12);
        assert!((fdr[2] - 0.05333333333333334).abs() < 1e-12);
        assert!((fdr[1] - 0.05333333333333334).abs() < 1e-12);
        assert!((fdr[3] - 0.5).abs() < 1e-12);

        let fwer = holm_bonferroni_fwer(&ps);
        assert!((fwer[0] - 0.004).abs() < 1e-12);
        assert!((fwer[2] - 0.09).abs() < 1e-12);
        assert!((fwer[1] - 0.09).abs() < 1e-12);
        assert!((fwer[3] - 0.5).abs() < 1e-12);
    }

    #[test]
    fn test_fft_roundtrip_power2_and_arbitrary() {
        for n in [16usize, 17, 25] {
            let orig: Vec<f64> = (0..n).map(|i| det_sin(i as f64 * 0.7) + 0.5).collect();
            let mut re = orig.clone();
            let mut im = vec![0.0; n];
            fft_1d(&mut re, &mut im, false);
            fft_1d(&mut re, &mut im, true);
            for i in 0..n {
                assert!((re[i] - orig[i]).abs() < 1e-10);
                assert!(im[i].abs() < 1e-10);
            }
        }
    }
}
