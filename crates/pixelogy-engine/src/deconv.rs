//! Pure-Rust, `libm`-deterministic 2D & 3D Richardson–Lucy Deconvolution Engine.
//!
//! Features:
//! - Deterministic 1D / 2D / 3D FFT (precomputed `libm` twiddle mixed-radix `{2, 3, 4, 5}`
//!   Stockham auto-sort FFT + Bluestein arbitrary-length fallback + real-input Hermitian
//!   `r2c`/`c2r` 3D convolution engine) guaranteeing 0-bit drift between native and
//!   `wasm32-unknown-unknown`.
//! - Analytical 2D & 3D Gaussian PSF generators.
//! - Analytical 3D Gibson–Lanni scalar optical diffraction PSF generator (NA, emission wavelength,
//!   immersion/coverslip/specimen refractive indices, fluorophore depth, anisotropic voxel pitch)
//!   using cancellation-free optical path difference and `libm::j0`.
//! - Iterative 2D & 3D Richardson–Lucy deconvolution with optional Dey et al. (2006)
//!   Total Variation (TV) regularization, strict non-negativity, reflective/taper boundary
//!   handling, flux-conservation telemetry, and per-iteration convergence/sharpening metrics.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};

use serde::{Deserialize, Serialize};

use crate::error::{EngineError, EngineResult};
use crate::math::{det_cos, det_exp, det_fabs, det_sin, det_sqrt, NeumaierSum, PI, TAU};

// ---------------------------------------------------------------------------
// 1. Deterministic `libm` 1D / 2D / 3D FFT (Mixed-Radix {2,3,4,5} + Bluestein + R2C/C2R)
// ---------------------------------------------------------------------------

const MAX_PSF_AXIS: usize = 513;
const MAX_PSF_VOXELS: usize = 16_777_216;
const MAX_FFT_VOXELS: usize = 134_217_728;
const FFT_TILE: usize = 16;
const BATCH_LANES: usize = 8;
#[cfg(not(target_arch = "wasm32"))]
const Z_TRANSPOSE_Y_SLAB: usize = 32;
#[cfg(not(target_arch = "wasm32"))]
const PARALLEL_MIN_VOXELS: usize = 32_768;

/// Global optional override capping worker threads spawned by 3D deconvolution kernels.
/// `0` denotes unset (fall back to `RAYON_NUM_THREADS` env var, then `available_parallelism().clamp(1, 16)`).
static DECONV_MAX_THREADS: AtomicUsize = AtomicUsize::new(0);

/// Configure an explicit thread cap for 3D deconvolution FFT and TV kernels.
///
/// Passing `Some(1)` enforces strictly single-threaded execution without requiring external CPU
/// pinning (`taskset`). Passing `None` clears the override so `RAYON_NUM_THREADS` (or host
/// parallelism clamped to `1..=16`) applies.
pub fn set_deconv_max_threads(max_threads: Option<usize>) {
    let val = match max_threads {
        Some(n) => n.max(1),
        None => 0,
    };
    DECONV_MAX_THREADS.store(val, Ordering::Relaxed);
}

/// Return the currently configured explicit thread cap for 3D deconvolution, or `None` if automatic.
pub fn get_deconv_max_threads() -> Option<usize> {
    let val = DECONV_MAX_THREADS.load(Ordering::Relaxed);
    if val == 0 {
        None
    } else {
        Some(val)
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[inline]
fn worker_count_for_voxels(voxels: usize) -> usize {
    if voxels < PARALLEL_MIN_VOXELS {
        return 1;
    }
    let explicit = DECONV_MAX_THREADS.load(Ordering::Relaxed);
    if explicit > 0 {
        return explicit.clamp(1, 64);
    }
    if let Ok(raw) = std::env::var("RAYON_NUM_THREADS") {
        if let Ok(parsed) = raw.trim().parse::<usize>() {
            if parsed > 0 {
                return parsed.clamp(1, 64);
            }
        }
    }
    std::thread::available_parallelism()
        .map(|n| n.get().clamp(1, 16))
        .unwrap_or(1)
}

/// Return `true` iff `n >= 1` factors exclusively into primes `{2, 3, 5}`.
#[inline]
fn is_smooth_235(mut n: usize) -> bool {
    if n == 0 {
        return false;
    }
    while (n & 1) == 0 {
        n >>= 1;
    }
    while n % 3 == 0 {
        n /= 3;
    }
    while n % 5 == 0 {
        n /= 5;
    }
    n == 1
}

/// Smallest `{2, 3, 5}`-smooth length `>= min_len` (optionally required to be even for R2C/C2R).
fn next_smooth_235(min_len: usize, require_even: bool) -> Option<usize> {
    if min_len <= 1 {
        return Some(if require_even { 2 } else { 1 });
    }
    let mut best: Option<usize> = None;
    let mut p5 = 1usize;
    loop {
        let mut p35 = p5;
        loop {
            let cand_opt = if p35 >= min_len {
                Some(p35)
            } else {
                let q = min_len.div_ceil(p35);
                q.checked_next_power_of_two()
                    .and_then(|p2| p35.checked_mul(p2))
            };
            if let Some(mut cand) = cand_opt {
                if require_even && (cand & 1) != 0 {
                    cand = match cand.checked_mul(2) {
                        Some(v) => v,
                        None => {
                            if p35 >= min_len {
                                break;
                            }
                            match p35.checked_mul(3) {
                                Some(next) => {
                                    p35 = next;
                                    continue;
                                }
                                None => break,
                            }
                        }
                    };
                }
                if best.is_none_or(|b| cand < b) {
                    best = Some(cand);
                }
            }
            if p35 >= min_len {
                break;
            }
            match p35.checked_mul(3) {
                Some(next) => p35 = next,
                None => break,
            }
        }
        if p5 >= min_len {
            break;
        }
        match p5.checked_mul(5) {
            Some(next) => p5 = next,
            None => break,
        }
    }
    best
}

struct StockhamStage {
    radix: u8,
    m: usize,
    q: usize,
    tw_offset: usize,
}

/// Deterministic mixed-radix `{2, 3, 4, 5}` Stockham auto-sort FFT plan using precomputed
/// `libm::{cos, sin}` twiddles (zero bit-reversal permutation, unit-stride inner loops).
struct StockhamPlan {
    n: usize,
    inverse: bool,
    stages: Vec<StockhamStage>,
    tw_re: Vec<f64>,
    tw_im: Vec<f64>,
    s3: f64,
    c51: f64,
    s51: f64,
    c52: f64,
    s52: f64,
}

impl StockhamPlan {
    fn new(n: usize, inverse: bool) -> Self {
        debug_assert!(is_smooth_235(n));
        let mut radices = Vec::new();
        let mut rem = n;
        while rem % 4 == 0 {
            radices.push(4u8);
            rem /= 4;
        }
        if rem % 2 == 0 {
            radices.push(2u8);
            rem /= 2;
        }
        while rem % 3 == 0 {
            radices.push(3u8);
            rem /= 3;
        }
        while rem % 5 == 0 {
            radices.push(5u8);
            rem /= 5;
        }
        debug_assert_eq!(rem, 1);

        let sign = if inverse { 1.0 } else { -1.0 };
        let mut stages = Vec::with_capacity(radices.len());
        let mut tw_re = Vec::new();
        let mut tw_im = Vec::new();
        let mut m = 1usize;

        for r in radices {
            let ru = r as usize;
            let q = n / (m * ru);
            let tw_offset = tw_re.len();
            if m > 1 {
                let step = sign * TAU / ((ru * m) as f64);
                tw_re.reserve((ru - 1) * m);
                tw_im.reserve((ru - 1) * m);
                for p in 1..ru {
                    for j in 0..m {
                        let ang = step * ((j * p) as f64);
                        tw_re.push(det_cos(ang));
                        tw_im.push(det_sin(ang));
                    }
                }
            }
            stages.push(StockhamStage {
                radix: r,
                m,
                q,
                tw_offset,
            });
            m *= ru;
        }

        let s3 = sign * det_sin(TAU / 3.0);
        let c51 = det_cos(TAU / 5.0);
        let s51 = sign * det_sin(TAU / 5.0);
        let c52 = det_cos(2.0 * TAU / 5.0);
        let s52 = sign * det_sin(2.0 * TAU / 5.0);

        Self {
            n,
            inverse,
            stages,
            tw_re,
            tw_im,
            s3,
            c51,
            s51,
            c52,
            s52,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_stage(
        &self,
        stage: &StockhamStage,
        src_re: &[f64],
        src_im: &[f64],
        dst_re: &mut [f64],
        dst_im: &mut [f64],
    ) {
        let m = stage.m;
        let q = stage.q;
        let qm = q * m;
        let tw_off = stage.tw_offset;
        match stage.radix {
            2 => {
                if m == 1 {
                    let (s0r, s1r) = src_re.split_at(q);
                    let (s0i, s1i) = src_im.split_at(q);
                    for k in 0..q {
                        let a0r = s0r[k];
                        let a0i = s0i[k];
                        let a1r = s1r[k];
                        let a1i = s1i[k];
                        let d = k * 2;
                        dst_re[d] = a0r + a1r;
                        dst_im[d] = a0i + a1i;
                        dst_re[d + 1] = a0r - a1r;
                        dst_im[d + 1] = a0i - a1i;
                    }
                } else {
                    let w1r = &self.tw_re[tw_off..tw_off + m];
                    let w1i = &self.tw_im[tw_off..tw_off + m];
                    for k in 0..q {
                        let km = k * m;
                        let s0r = &src_re[km..km + m];
                        let s0i = &src_im[km..km + m];
                        let s1r = &src_re[qm + km..qm + km + m];
                        let s1i = &src_im[qm + km..qm + km + m];
                        let d0 = k * 2 * m;
                        let (d0r, d1r) = dst_re[d0..d0 + 2 * m].split_at_mut(m);
                        let (d0i, d1i) = dst_im[d0..d0 + 2 * m].split_at_mut(m);
                        for j in 0..m {
                            let wr = w1r[j];
                            let wi = w1i[j];
                            let r1 = s1r[j];
                            let i1 = s1i[j];
                            let a1r = wr * r1 - wi * i1;
                            let a1i = wr * i1 + wi * r1;
                            let a0r = s0r[j];
                            let a0i = s0i[j];
                            d0r[j] = a0r + a1r;
                            d0i[j] = a0i + a1i;
                            d1r[j] = a0r - a1r;
                            d1i[j] = a0i - a1i;
                        }
                    }
                }
            }
            4 => {
                let sign_i = if self.inverse { 1.0 } else { -1.0 };
                if m == 1 {
                    let s0r = &src_re[..q];
                    let s1r = &src_re[q..2 * q];
                    let s2r = &src_re[2 * q..3 * q];
                    let s3r = &src_re[3 * q..4 * q];
                    let s0i = &src_im[..q];
                    let s1i = &src_im[q..2 * q];
                    let s2i = &src_im[2 * q..3 * q];
                    let s3i = &src_im[3 * q..4 * q];
                    for k in 0..q {
                        let t0r = s0r[k] + s2r[k];
                        let t0i = s0i[k] + s2i[k];
                        let t1r = s0r[k] - s2r[k];
                        let t1i = s0i[k] - s2i[k];
                        let t2r = s1r[k] + s3r[k];
                        let t2i = s1i[k] + s3i[k];
                        let t3r = s1r[k] - s3r[k];
                        let t3i = s1i[k] - s3i[k];
                        // sign_i * i * t3 = (-sign_i * t3i, sign_i * t3r)
                        let jt3r = -sign_i * t3i;
                        let jt3i = sign_i * t3r;
                        let d = k * 4;
                        dst_re[d] = t0r + t2r;
                        dst_im[d] = t0i + t2i;
                        dst_re[d + 1] = t1r + jt3r;
                        dst_im[d + 1] = t1i + jt3i;
                        dst_re[d + 2] = t0r - t2r;
                        dst_im[d + 2] = t0i - t2i;
                        dst_re[d + 3] = t1r - jt3r;
                        dst_im[d + 3] = t1i - jt3i;
                    }
                } else {
                    let w1r = &self.tw_re[tw_off..tw_off + m];
                    let w1i = &self.tw_im[tw_off..tw_off + m];
                    let w2r = &self.tw_re[tw_off + m..tw_off + 2 * m];
                    let w2i = &self.tw_im[tw_off + m..tw_off + 2 * m];
                    let w3r = &self.tw_re[tw_off + 2 * m..tw_off + 3 * m];
                    let w3i = &self.tw_im[tw_off + 2 * m..tw_off + 3 * m];
                    let qm2 = 2 * qm;
                    let qm3 = 3 * qm;
                    for k in 0..q {
                        let km = k * m;
                        let s0r = &src_re[km..km + m];
                        let s0i = &src_im[km..km + m];
                        let s1r = &src_re[qm + km..qm + km + m];
                        let s1i = &src_im[qm + km..qm + km + m];
                        let s2r = &src_re[qm2 + km..qm2 + km + m];
                        let s2i = &src_im[qm2 + km..qm2 + km + m];
                        let s3r = &src_re[qm3 + km..qm3 + km + m];
                        let s3i = &src_im[qm3 + km..qm3 + km + m];
                        let d0 = k * 4 * m;
                        let (d0r, rem_r) = dst_re[d0..d0 + 4 * m].split_at_mut(m);
                        let (d1r, rem_r) = rem_r.split_at_mut(m);
                        let (d2r, d3r) = rem_r.split_at_mut(m);
                        let (d0i, rem_i) = dst_im[d0..d0 + 4 * m].split_at_mut(m);
                        let (d1i, rem_i) = rem_i.split_at_mut(m);
                        let (d2i, d3i) = rem_i.split_at_mut(m);
                        for j in 0..m {
                            let a0r = s0r[j];
                            let a0i = s0i[j];
                            let r1 = s1r[j];
                            let i1 = s1i[j];
                            let a1r = w1r[j] * r1 - w1i[j] * i1;
                            let a1i = w1r[j] * i1 + w1i[j] * r1;
                            let r2 = s2r[j];
                            let i2 = s2i[j];
                            let a2r = w2r[j] * r2 - w2i[j] * i2;
                            let a2i = w2r[j] * i2 + w2i[j] * r2;
                            let r3 = s3r[j];
                            let i3 = s3i[j];
                            let a3r = w3r[j] * r3 - w3i[j] * i3;
                            let a3i = w3r[j] * i3 + w3i[j] * r3;

                            let t0r = a0r + a2r;
                            let t0i = a0i + a2i;
                            let t1r = a0r - a2r;
                            let t1i = a0i - a2i;
                            let t2r = a1r + a3r;
                            let t2i = a1i + a3i;
                            let t3r = a1r - a3r;
                            let t3i = a1i - a3i;
                            let jt3r = -sign_i * t3i;
                            let jt3i = sign_i * t3r;

                            d0r[j] = t0r + t2r;
                            d0i[j] = t0i + t2i;
                            d1r[j] = t1r + jt3r;
                            d1i[j] = t1i + jt3i;
                            d2r[j] = t0r - t2r;
                            d2i[j] = t0i - t2i;
                            d3r[j] = t1r - jt3r;
                            d3i[j] = t1i - jt3i;
                        }
                    }
                }
            }
            3 => {
                let s3 = self.s3;
                if m == 1 {
                    let s0r = &src_re[..q];
                    let s1r = &src_re[q..2 * q];
                    let s2r = &src_re[2 * q..3 * q];
                    let s0i = &src_im[..q];
                    let s1i = &src_im[q..2 * q];
                    let s2i = &src_im[2 * q..3 * q];
                    for k in 0..q {
                        let a0r = s0r[k];
                        let a0i = s0i[k];
                        let t1r = s1r[k] + s2r[k];
                        let t1i = s1i[k] + s2i[k];
                        let t2r = s1r[k] - s2r[k];
                        let t2i = s1i[k] - s2i[k];
                        let m1r = a0r - 0.5 * t1r;
                        let m1i = a0i - 0.5 * t1i;
                        let m2r = -s3 * t2i;
                        let m2i = s3 * t2r;
                        let d = k * 3;
                        dst_re[d] = a0r + t1r;
                        dst_im[d] = a0i + t1i;
                        dst_re[d + 1] = m1r + m2r;
                        dst_im[d + 1] = m1i + m2i;
                        dst_re[d + 2] = m1r - m2r;
                        dst_im[d + 2] = m1i - m2i;
                    }
                } else {
                    let w1r = &self.tw_re[tw_off..tw_off + m];
                    let w1i = &self.tw_im[tw_off..tw_off + m];
                    let w2r = &self.tw_re[tw_off + m..tw_off + 2 * m];
                    let w2i = &self.tw_im[tw_off + m..tw_off + 2 * m];
                    let qm2 = 2 * qm;
                    for k in 0..q {
                        let km = k * m;
                        let s0r = &src_re[km..km + m];
                        let s0i = &src_im[km..km + m];
                        let s1r = &src_re[qm + km..qm + km + m];
                        let s1i = &src_im[qm + km..qm + km + m];
                        let s2r = &src_re[qm2 + km..qm2 + km + m];
                        let s2i = &src_im[qm2 + km..qm2 + km + m];
                        let d0 = k * 3 * m;
                        let (d0r, rem_r) = dst_re[d0..d0 + 3 * m].split_at_mut(m);
                        let (d1r, d2r) = rem_r.split_at_mut(m);
                        let (d0i, rem_i) = dst_im[d0..d0 + 3 * m].split_at_mut(m);
                        let (d1i, d2i) = rem_i.split_at_mut(m);
                        for j in 0..m {
                            let a0r = s0r[j];
                            let a0i = s0i[j];
                            let r1 = s1r[j];
                            let i1 = s1i[j];
                            let a1r = w1r[j] * r1 - w1i[j] * i1;
                            let a1i = w1r[j] * i1 + w1i[j] * r1;
                            let r2 = s2r[j];
                            let i2 = s2i[j];
                            let a2r = w2r[j] * r2 - w2i[j] * i2;
                            let a2i = w2r[j] * i2 + w2i[j] * r2;

                            let t1r = a1r + a2r;
                            let t1i = a1i + a2i;
                            let t2r = a1r - a2r;
                            let t2i = a1i - a2i;
                            let m1r = a0r - 0.5 * t1r;
                            let m1i = a0i - 0.5 * t1i;
                            let m2r = -s3 * t2i;
                            let m2i = s3 * t2r;

                            d0r[j] = a0r + t1r;
                            d0i[j] = a0i + t1i;
                            d1r[j] = m1r + m2r;
                            d1i[j] = m1i + m2i;
                            d2r[j] = m1r - m2r;
                            d2i[j] = m1i - m2i;
                        }
                    }
                }
            }
            5 => {
                let c51 = self.c51;
                let s51 = self.s51;
                let c52 = self.c52;
                let s52 = self.s52;
                if m == 1 {
                    let s0r = &src_re[..q];
                    let s1r = &src_re[q..2 * q];
                    let s2r = &src_re[2 * q..3 * q];
                    let s3r = &src_re[3 * q..4 * q];
                    let s4r = &src_re[4 * q..5 * q];
                    let s0i = &src_im[..q];
                    let s1i = &src_im[q..2 * q];
                    let s2i = &src_im[2 * q..3 * q];
                    let s3i = &src_im[3 * q..4 * q];
                    let s4i = &src_im[4 * q..5 * q];
                    for k in 0..q {
                        let a0r = s0r[k];
                        let a0i = s0i[k];
                        let t1r = s1r[k] + s4r[k];
                        let t1i = s1i[k] + s4i[k];
                        let t2r = s2r[k] + s3r[k];
                        let t2i = s2i[k] + s3i[k];
                        let t3r = s1r[k] - s4r[k];
                        let t3i = s1i[k] - s4i[k];
                        let t4r = s2r[k] - s3r[k];
                        let t4i = s2i[k] - s3i[k];

                        let m1r = a0r + c51 * t1r + c52 * t2r;
                        let m1i = a0i + c51 * t1i + c52 * t2i;
                        let m2r = a0r + c52 * t1r + c51 * t2r;
                        let m2i = a0i + c52 * t1i + c51 * t2i;
                        let n1r = -(s51 * t3i + s52 * t4i);
                        let n1i = s51 * t3r + s52 * t4r;
                        let n2r = -(s52 * t3i - s51 * t4i);
                        let n2i = s52 * t3r - s51 * t4r;

                        let d = k * 5;
                        dst_re[d] = a0r + t1r + t2r;
                        dst_im[d] = a0i + t1i + t2i;
                        dst_re[d + 1] = m1r + n1r;
                        dst_im[d + 1] = m1i + n1i;
                        dst_re[d + 2] = m2r + n2r;
                        dst_im[d + 2] = m2i + n2i;
                        dst_re[d + 3] = m2r - n2r;
                        dst_im[d + 3] = m2i - n2i;
                        dst_re[d + 4] = m1r - n1r;
                        dst_im[d + 4] = m1i - n1i;
                    }
                } else {
                    let w1r = &self.tw_re[tw_off..tw_off + m];
                    let w1i = &self.tw_im[tw_off..tw_off + m];
                    let w2r = &self.tw_re[tw_off + m..tw_off + 2 * m];
                    let w2i = &self.tw_im[tw_off + m..tw_off + 2 * m];
                    let w3r = &self.tw_re[tw_off + 2 * m..tw_off + 3 * m];
                    let w3i = &self.tw_im[tw_off + 2 * m..tw_off + 3 * m];
                    let w4r = &self.tw_re[tw_off + 3 * m..tw_off + 4 * m];
                    let w4i = &self.tw_im[tw_off + 3 * m..tw_off + 4 * m];
                    let qm2 = 2 * qm;
                    let qm3 = 3 * qm;
                    let qm4 = 4 * qm;
                    for k in 0..q {
                        let km = k * m;
                        let s0r = &src_re[km..km + m];
                        let s0i = &src_im[km..km + m];
                        let s1r = &src_re[qm + km..qm + km + m];
                        let s1i = &src_im[qm + km..qm + km + m];
                        let s2r = &src_re[qm2 + km..qm2 + km + m];
                        let s2i = &src_im[qm2 + km..qm2 + km + m];
                        let s3r = &src_re[qm3 + km..qm3 + km + m];
                        let s3i = &src_im[qm3 + km..qm3 + km + m];
                        let s4r = &src_re[qm4 + km..qm4 + km + m];
                        let s4i = &src_im[qm4 + km..qm4 + km + m];
                        let d0 = k * 5 * m;
                        let (d0r, rem_r) = dst_re[d0..d0 + 5 * m].split_at_mut(m);
                        let (d1r, rem_r) = rem_r.split_at_mut(m);
                        let (d2r, rem_r) = rem_r.split_at_mut(m);
                        let (d3r, d4r) = rem_r.split_at_mut(m);
                        let (d0i, rem_i) = dst_im[d0..d0 + 5 * m].split_at_mut(m);
                        let (d1i, rem_i) = rem_i.split_at_mut(m);
                        let (d2i, rem_i) = rem_i.split_at_mut(m);
                        let (d3i, d4i) = rem_i.split_at_mut(m);
                        for j in 0..m {
                            let a0r = s0r[j];
                            let a0i = s0i[j];
                            let r1 = s1r[j];
                            let i1 = s1i[j];
                            let a1r = w1r[j] * r1 - w1i[j] * i1;
                            let a1i = w1r[j] * i1 + w1i[j] * r1;
                            let r2 = s2r[j];
                            let i2 = s2i[j];
                            let a2r = w2r[j] * r2 - w2i[j] * i2;
                            let a2i = w2r[j] * i2 + w2i[j] * r2;
                            let r3 = s3r[j];
                            let i3 = s3i[j];
                            let a3r = w3r[j] * r3 - w3i[j] * i3;
                            let a3i = w3r[j] * i3 + w3i[j] * r3;
                            let r4 = s4r[j];
                            let i4 = s4i[j];
                            let a4r = w4r[j] * r4 - w4i[j] * i4;
                            let a4i = w4r[j] * i4 + w4i[j] * r4;

                            let t1r = a1r + a4r;
                            let t1i = a1i + a4i;
                            let t2r = a2r + a3r;
                            let t2i = a2i + a3i;
                            let t3r = a1r - a4r;
                            let t3i = a1i - a4i;
                            let t4r = a2r - a3r;
                            let t4i = a2i - a3i;

                            let m1r = a0r + c51 * t1r + c52 * t2r;
                            let m1i = a0i + c51 * t1i + c52 * t2i;
                            let m2r = a0r + c52 * t1r + c51 * t2r;
                            let m2i = a0i + c52 * t1i + c51 * t2i;
                            let n1r = -(s51 * t3i + s52 * t4i);
                            let n1i = s51 * t3r + s52 * t4r;
                            let n2r = -(s52 * t3i - s51 * t4i);
                            let n2i = s52 * t3r - s51 * t4r;

                            d0r[j] = a0r + t1r + t2r;
                            d0i[j] = a0i + t1i + t2i;
                            d1r[j] = m1r + n1r;
                            d1i[j] = m1i + n1i;
                            d2r[j] = m2r + n2r;
                            d2i[j] = m2i + n2i;
                            d3r[j] = m2r - n2r;
                            d3i[j] = m2i - n2i;
                            d4r[j] = m1r - n1r;
                            d4i[j] = m1i - n1i;
                        }
                    }
                }
            }
            _ => unreachable!("StockhamPlan only uses radices 2, 3, 4, 5"),
        }
    }

    fn execute(&self, re: &mut [f64], im: &mut [f64], work_re: &mut [f64], work_im: &mut [f64]) {
        let n = self.n;
        debug_assert_eq!(re.len(), n);
        debug_assert_eq!(im.len(), n);
        if n <= 1 {
            return;
        }
        let wr = &mut work_re[..n];
        let wi = &mut work_im[..n];
        let mut in_primary = true;
        for stage in &self.stages {
            if in_primary {
                self.run_stage(stage, re, im, wr, wi);
            } else {
                self.run_stage(stage, wr, wi, re, im);
            }
            in_primary = !in_primary;
        }
        if !in_primary {
            if self.inverse {
                let inv_n = 1.0 / (n as f64);
                for i in 0..n {
                    re[i] = wr[i] * inv_n;
                    im[i] = wi[i] * inv_n;
                }
            } else {
                re.copy_from_slice(wr);
                im.copy_from_slice(wi);
            }
        } else if self.inverse {
            let inv_n = 1.0 / (n as f64);
            for i in 0..n {
                re[i] *= inv_n;
                im[i] *= inv_n;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_stage_batched8(
        &self,
        stage: &StockhamStage,
        src_re: &[f64],
        src_im: &[f64],
        dst_re: &mut [f64],
        dst_im: &mut [f64],
    ) {
        const L: usize = BATCH_LANES;
        let m = stage.m;
        let q = stage.q;
        let qm = q * m;
        let tw_off = stage.tw_offset;
        match stage.radix {
            2 => {
                if m == 1 {
                    for k in 0..q {
                        let s0 = k * L;
                        let s1 = (q + k) * L;
                        let d0 = (k * 2) * L;
                        let d1 = (k * 2 + 1) * L;
                        let a0r: &[f64; L] = src_re[s0..s0 + L].try_into().unwrap();
                        let a0i: &[f64; L] = src_im[s0..s0 + L].try_into().unwrap();
                        let a1r: &[f64; L] = src_re[s1..s1 + L].try_into().unwrap();
                        let a1i: &[f64; L] = src_im[s1..s1 + L].try_into().unwrap();
                        let (dr0, dr1) = dst_re[d0..d1 + L].split_at_mut(L);
                        let (di0, di1) = dst_im[d0..d1 + L].split_at_mut(L);
                        for l in 0..L {
                            dr0[l] = a0r[l] + a1r[l];
                            di0[l] = a0i[l] + a1i[l];
                            dr1[l] = a0r[l] - a1r[l];
                            di1[l] = a0i[l] - a1i[l];
                        }
                    }
                } else {
                    let w1r = &self.tw_re[tw_off..tw_off + m];
                    let w1i = &self.tw_im[tw_off..tw_off + m];
                    for k in 0..q {
                        let km = k * m;
                        let dbase = k * 2 * m;
                        for j in 0..m {
                            let wr = w1r[j];
                            let wi = w1i[j];
                            let s0 = (km + j) * L;
                            let s1 = (qm + km + j) * L;
                            let d0 = (dbase + j) * L;
                            let d1 = (dbase + m + j) * L;
                            let a0r: &[f64; L] = src_re[s0..s0 + L].try_into().unwrap();
                            let a0i: &[f64; L] = src_im[s0..s0 + L].try_into().unwrap();
                            let r1: &[f64; L] = src_re[s1..s1 + L].try_into().unwrap();
                            let i1: &[f64; L] = src_im[s1..s1 + L].try_into().unwrap();
                            let mut o0r = [0.0_f64; L];
                            let mut o0i = [0.0_f64; L];
                            let mut o1r = [0.0_f64; L];
                            let mut o1i = [0.0_f64; L];
                            for l in 0..L {
                                let a1r = wr * r1[l] - wi * i1[l];
                                let a1i = wr * i1[l] + wi * r1[l];
                                o0r[l] = a0r[l] + a1r;
                                o0i[l] = a0i[l] + a1i;
                                o1r[l] = a0r[l] - a1r;
                                o1i[l] = a0i[l] - a1i;
                            }
                            dst_re[d0..d0 + L].copy_from_slice(&o0r);
                            dst_im[d0..d0 + L].copy_from_slice(&o0i);
                            dst_re[d1..d1 + L].copy_from_slice(&o1r);
                            dst_im[d1..d1 + L].copy_from_slice(&o1i);
                        }
                    }
                }
            }
            4 => {
                let sign_i = if self.inverse { 1.0 } else { -1.0 };
                let qm2 = 2 * qm;
                let qm3 = 3 * qm;
                if m == 1 {
                    for k in 0..q {
                        let s0 = k * L;
                        let s1 = (q + k) * L;
                        let s2 = (2 * q + k) * L;
                        let s3 = (3 * q + k) * L;
                        let a0r: &[f64; L] = src_re[s0..s0 + L].try_into().unwrap();
                        let a0i: &[f64; L] = src_im[s0..s0 + L].try_into().unwrap();
                        let a1r: &[f64; L] = src_re[s1..s1 + L].try_into().unwrap();
                        let a1i: &[f64; L] = src_im[s1..s1 + L].try_into().unwrap();
                        let a2r: &[f64; L] = src_re[s2..s2 + L].try_into().unwrap();
                        let a2i: &[f64; L] = src_im[s2..s2 + L].try_into().unwrap();
                        let a3r: &[f64; L] = src_re[s3..s3 + L].try_into().unwrap();
                        let a3i: &[f64; L] = src_im[s3..s3 + L].try_into().unwrap();
                        let d0 = k * 4 * L;
                        let (dr0, rem_r) = dst_re[d0..d0 + 4 * L].split_at_mut(L);
                        let (dr1, rem_r) = rem_r.split_at_mut(L);
                        let (dr2, dr3) = rem_r.split_at_mut(L);
                        let (di0, rem_i) = dst_im[d0..d0 + 4 * L].split_at_mut(L);
                        let (di1, rem_i) = rem_i.split_at_mut(L);
                        let (di2, di3) = rem_i.split_at_mut(L);
                        for l in 0..L {
                            let t0r = a0r[l] + a2r[l];
                            let t0i = a0i[l] + a2i[l];
                            let t1r = a0r[l] - a2r[l];
                            let t1i = a0i[l] - a2i[l];
                            let t2r = a1r[l] + a3r[l];
                            let t2i = a1i[l] + a3i[l];
                            let t3r = a1r[l] - a3r[l];
                            let t3i = a1i[l] - a3i[l];
                            let jt3r = -sign_i * t3i;
                            let jt3i = sign_i * t3r;
                            dr0[l] = t0r + t2r;
                            di0[l] = t0i + t2i;
                            dr1[l] = t1r + jt3r;
                            di1[l] = t1i + jt3i;
                            dr2[l] = t0r - t2r;
                            di2[l] = t0i - t2i;
                            dr3[l] = t1r - jt3r;
                            di3[l] = t1i - jt3i;
                        }
                    }
                } else {
                    let w1r = &self.tw_re[tw_off..tw_off + m];
                    let w1i = &self.tw_im[tw_off..tw_off + m];
                    let w2r = &self.tw_re[tw_off + m..tw_off + 2 * m];
                    let w2i = &self.tw_im[tw_off + m..tw_off + 2 * m];
                    let w3r = &self.tw_re[tw_off + 2 * m..tw_off + 3 * m];
                    let w3i = &self.tw_im[tw_off + 2 * m..tw_off + 3 * m];
                    for k in 0..q {
                        let km = k * m;
                        let dbase = k * 4 * m;
                        for j in 0..m {
                            let (c1, s1w) = (w1r[j], w1i[j]);
                            let (c2, s2w) = (w2r[j], w2i[j]);
                            let (c3, s3w) = (w3r[j], w3i[j]);
                            let s0 = (km + j) * L;
                            let s1 = (qm + km + j) * L;
                            let s2 = (qm2 + km + j) * L;
                            let s3 = (qm3 + km + j) * L;
                            let a0r: &[f64; L] = src_re[s0..s0 + L].try_into().unwrap();
                            let a0i: &[f64; L] = src_im[s0..s0 + L].try_into().unwrap();
                            let r1: &[f64; L] = src_re[s1..s1 + L].try_into().unwrap();
                            let i1: &[f64; L] = src_im[s1..s1 + L].try_into().unwrap();
                            let r2: &[f64; L] = src_re[s2..s2 + L].try_into().unwrap();
                            let i2: &[f64; L] = src_im[s2..s2 + L].try_into().unwrap();
                            let r3: &[f64; L] = src_re[s3..s3 + L].try_into().unwrap();
                            let i3: &[f64; L] = src_im[s3..s3 + L].try_into().unwrap();
                            let mut o0r = [0.0_f64; L];
                            let mut o0i = [0.0_f64; L];
                            let mut o1r = [0.0_f64; L];
                            let mut o1i = [0.0_f64; L];
                            let mut o2r = [0.0_f64; L];
                            let mut o2i = [0.0_f64; L];
                            let mut o3r = [0.0_f64; L];
                            let mut o3i = [0.0_f64; L];
                            for l in 0..L {
                                let a1r = c1 * r1[l] - s1w * i1[l];
                                let a1i = c1 * i1[l] + s1w * r1[l];
                                let a2r = c2 * r2[l] - s2w * i2[l];
                                let a2i = c2 * i2[l] + s2w * r2[l];
                                let a3r = c3 * r3[l] - s3w * i3[l];
                                let a3i = c3 * i3[l] + s3w * r3[l];
                                let t0r = a0r[l] + a2r;
                                let t0i = a0i[l] + a2i;
                                let t1r = a0r[l] - a2r;
                                let t1i = a0i[l] - a2i;
                                let t2r = a1r + a3r;
                                let t2i = a1i + a3i;
                                let t3r = a1r - a3r;
                                let t3i = a1i - a3i;
                                let jt3r = -sign_i * t3i;
                                let jt3i = sign_i * t3r;
                                o0r[l] = t0r + t2r;
                                o0i[l] = t0i + t2i;
                                o1r[l] = t1r + jt3r;
                                o1i[l] = t1i + jt3i;
                                o2r[l] = t0r - t2r;
                                o2i[l] = t0i - t2i;
                                o3r[l] = t1r - jt3r;
                                o3i[l] = t1i - jt3i;
                            }
                            let d0 = (dbase + j) * L;
                            let d1 = (dbase + m + j) * L;
                            let d2 = (dbase + 2 * m + j) * L;
                            let d3 = (dbase + 3 * m + j) * L;
                            dst_re[d0..d0 + L].copy_from_slice(&o0r);
                            dst_im[d0..d0 + L].copy_from_slice(&o0i);
                            dst_re[d1..d1 + L].copy_from_slice(&o1r);
                            dst_im[d1..d1 + L].copy_from_slice(&o1i);
                            dst_re[d2..d2 + L].copy_from_slice(&o2r);
                            dst_im[d2..d2 + L].copy_from_slice(&o2i);
                            dst_re[d3..d3 + L].copy_from_slice(&o3r);
                            dst_im[d3..d3 + L].copy_from_slice(&o3i);
                        }
                    }
                }
            }
            3 => {
                let s3 = self.s3;
                let qm2 = 2 * qm;
                if m == 1 {
                    for k in 0..q {
                        let s0 = k * L;
                        let s1 = (q + k) * L;
                        let s2 = (2 * q + k) * L;
                        let a0r: &[f64; L] = src_re[s0..s0 + L].try_into().unwrap();
                        let a0i: &[f64; L] = src_im[s0..s0 + L].try_into().unwrap();
                        let a1r: &[f64; L] = src_re[s1..s1 + L].try_into().unwrap();
                        let a1i: &[f64; L] = src_im[s1..s1 + L].try_into().unwrap();
                        let a2r: &[f64; L] = src_re[s2..s2 + L].try_into().unwrap();
                        let a2i: &[f64; L] = src_im[s2..s2 + L].try_into().unwrap();
                        let d0 = k * 3 * L;
                        let (dr0, rem_r) = dst_re[d0..d0 + 3 * L].split_at_mut(L);
                        let (dr1, dr2) = rem_r.split_at_mut(L);
                        let (di0, rem_i) = dst_im[d0..d0 + 3 * L].split_at_mut(L);
                        let (di1, di2) = rem_i.split_at_mut(L);
                        for l in 0..L {
                            let t1r = a1r[l] + a2r[l];
                            let t1i = a1i[l] + a2i[l];
                            let t2r = a1r[l] - a2r[l];
                            let t2i = a1i[l] - a2i[l];
                            let m1r = a0r[l] - 0.5 * t1r;
                            let m1i = a0i[l] - 0.5 * t1i;
                            let m2r = -s3 * t2i;
                            let m2i = s3 * t2r;
                            dr0[l] = a0r[l] + t1r;
                            di0[l] = a0i[l] + t1i;
                            dr1[l] = m1r + m2r;
                            di1[l] = m1i + m2i;
                            dr2[l] = m1r - m2r;
                            di2[l] = m1i - m2i;
                        }
                    }
                } else {
                    let w1r = &self.tw_re[tw_off..tw_off + m];
                    let w1i = &self.tw_im[tw_off..tw_off + m];
                    let w2r = &self.tw_re[tw_off + m..tw_off + 2 * m];
                    let w2i = &self.tw_im[tw_off + m..tw_off + 2 * m];
                    for k in 0..q {
                        let km = k * m;
                        let dbase = k * 3 * m;
                        for j in 0..m {
                            let (c1, s1w) = (w1r[j], w1i[j]);
                            let (c2, s2w) = (w2r[j], w2i[j]);
                            let s0 = (km + j) * L;
                            let s1 = (qm + km + j) * L;
                            let s2 = (qm2 + km + j) * L;
                            let a0r: &[f64; L] = src_re[s0..s0 + L].try_into().unwrap();
                            let a0i: &[f64; L] = src_im[s0..s0 + L].try_into().unwrap();
                            let r1: &[f64; L] = src_re[s1..s1 + L].try_into().unwrap();
                            let i1: &[f64; L] = src_im[s1..s1 + L].try_into().unwrap();
                            let r2: &[f64; L] = src_re[s2..s2 + L].try_into().unwrap();
                            let i2: &[f64; L] = src_im[s2..s2 + L].try_into().unwrap();
                            let mut o0r = [0.0_f64; L];
                            let mut o0i = [0.0_f64; L];
                            let mut o1r = [0.0_f64; L];
                            let mut o1i = [0.0_f64; L];
                            let mut o2r = [0.0_f64; L];
                            let mut o2i = [0.0_f64; L];
                            for l in 0..L {
                                let a1r = c1 * r1[l] - s1w * i1[l];
                                let a1i = c1 * i1[l] + s1w * r1[l];
                                let a2r = c2 * r2[l] - s2w * i2[l];
                                let a2i = c2 * i2[l] + s2w * r2[l];
                                let t1r = a1r + a2r;
                                let t1i = a1i + a2i;
                                let t2r = a1r - a2r;
                                let t2i = a1i - a2i;
                                let m1r = a0r[l] - 0.5 * t1r;
                                let m1i = a0i[l] - 0.5 * t1i;
                                let m2r = -s3 * t2i;
                                let m2i = s3 * t2r;
                                o0r[l] = a0r[l] + t1r;
                                o0i[l] = a0i[l] + t1i;
                                o1r[l] = m1r + m2r;
                                o1i[l] = m1i + m2i;
                                o2r[l] = m1r - m2r;
                                o2i[l] = m1i - m2i;
                            }
                            let d0 = (dbase + j) * L;
                            let d1 = (dbase + m + j) * L;
                            let d2 = (dbase + 2 * m + j) * L;
                            dst_re[d0..d0 + L].copy_from_slice(&o0r);
                            dst_im[d0..d0 + L].copy_from_slice(&o0i);
                            dst_re[d1..d1 + L].copy_from_slice(&o1r);
                            dst_im[d1..d1 + L].copy_from_slice(&o1i);
                            dst_re[d2..d2 + L].copy_from_slice(&o2r);
                            dst_im[d2..d2 + L].copy_from_slice(&o2i);
                        }
                    }
                }
            }
            5 => {
                let c51 = self.c51;
                let s51 = self.s51;
                let c52 = self.c52;
                let s52 = self.s52;
                let qm2 = 2 * qm;
                let qm3 = 3 * qm;
                let qm4 = 4 * qm;
                if m == 1 {
                    for k in 0..q {
                        let s0 = k * L;
                        let s1 = (q + k) * L;
                        let s2 = (2 * q + k) * L;
                        let s3 = (3 * q + k) * L;
                        let s4 = (4 * q + k) * L;
                        let a0r: &[f64; L] = src_re[s0..s0 + L].try_into().unwrap();
                        let a0i: &[f64; L] = src_im[s0..s0 + L].try_into().unwrap();
                        let a1r: &[f64; L] = src_re[s1..s1 + L].try_into().unwrap();
                        let a1i: &[f64; L] = src_im[s1..s1 + L].try_into().unwrap();
                        let a2r: &[f64; L] = src_re[s2..s2 + L].try_into().unwrap();
                        let a2i: &[f64; L] = src_im[s2..s2 + L].try_into().unwrap();
                        let a3r: &[f64; L] = src_re[s3..s3 + L].try_into().unwrap();
                        let a3i: &[f64; L] = src_im[s3..s3 + L].try_into().unwrap();
                        let a4r: &[f64; L] = src_re[s4..s4 + L].try_into().unwrap();
                        let a4i: &[f64; L] = src_im[s4..s4 + L].try_into().unwrap();
                        let d0 = k * 5 * L;
                        let (dr0, rem_r) = dst_re[d0..d0 + 5 * L].split_at_mut(L);
                        let (dr1, rem_r) = rem_r.split_at_mut(L);
                        let (dr2, rem_r) = rem_r.split_at_mut(L);
                        let (dr3, dr4) = rem_r.split_at_mut(L);
                        let (di0, rem_i) = dst_im[d0..d0 + 5 * L].split_at_mut(L);
                        let (di1, rem_i) = rem_i.split_at_mut(L);
                        let (di2, rem_i) = rem_i.split_at_mut(L);
                        let (di3, di4) = rem_i.split_at_mut(L);
                        for l in 0..L {
                            let t1r = a1r[l] + a4r[l];
                            let t1i = a1i[l] + a4i[l];
                            let t2r = a2r[l] + a3r[l];
                            let t2i = a2i[l] + a3i[l];
                            let t3r = a1r[l] - a4r[l];
                            let t3i = a1i[l] - a4i[l];
                            let t4r = a2r[l] - a3r[l];
                            let t4i = a2i[l] - a3i[l];
                            let m1r = a0r[l] + c51 * t1r + c52 * t2r;
                            let m1i = a0i[l] + c51 * t1i + c52 * t2i;
                            let m2r = a0r[l] + c52 * t1r + c51 * t2r;
                            let m2i = a0i[l] + c52 * t1i + c51 * t2i;
                            let n1r = -(s51 * t3i + s52 * t4i);
                            let n1i = s51 * t3r + s52 * t4r;
                            let n2r = -(s52 * t3i - s51 * t4i);
                            let n2i = s52 * t3r - s51 * t4r;
                            dr0[l] = a0r[l] + t1r + t2r;
                            di0[l] = a0i[l] + t1i + t2i;
                            dr1[l] = m1r + n1r;
                            di1[l] = m1i + n1i;
                            dr2[l] = m2r + n2r;
                            di2[l] = m2i + n2i;
                            dr3[l] = m2r - n2r;
                            di3[l] = m2i - n2i;
                            dr4[l] = m1r - n1r;
                            di4[l] = m1i - n1i;
                        }
                    }
                } else {
                    let w1r = &self.tw_re[tw_off..tw_off + m];
                    let w1i = &self.tw_im[tw_off..tw_off + m];
                    let w2r = &self.tw_re[tw_off + m..tw_off + 2 * m];
                    let w2i = &self.tw_im[tw_off + m..tw_off + 2 * m];
                    let w3r = &self.tw_re[tw_off + 2 * m..tw_off + 3 * m];
                    let w3i = &self.tw_im[tw_off + 2 * m..tw_off + 3 * m];
                    let w4r = &self.tw_re[tw_off + 3 * m..tw_off + 4 * m];
                    let w4i = &self.tw_im[tw_off + 3 * m..tw_off + 4 * m];
                    for k in 0..q {
                        let km = k * m;
                        let dbase = k * 5 * m;
                        for j in 0..m {
                            let (c1, s1w) = (w1r[j], w1i[j]);
                            let (c2, s2w) = (w2r[j], w2i[j]);
                            let (c3, s3w) = (w3r[j], w3i[j]);
                            let (c4, s4w) = (w4r[j], w4i[j]);
                            let s0 = (km + j) * L;
                            let s1 = (qm + km + j) * L;
                            let s2 = (qm2 + km + j) * L;
                            let s3 = (qm3 + km + j) * L;
                            let s4 = (qm4 + km + j) * L;
                            let a0r: &[f64; L] = src_re[s0..s0 + L].try_into().unwrap();
                            let a0i: &[f64; L] = src_im[s0..s0 + L].try_into().unwrap();
                            let r1: &[f64; L] = src_re[s1..s1 + L].try_into().unwrap();
                            let i1: &[f64; L] = src_im[s1..s1 + L].try_into().unwrap();
                            let r2: &[f64; L] = src_re[s2..s2 + L].try_into().unwrap();
                            let i2: &[f64; L] = src_im[s2..s2 + L].try_into().unwrap();
                            let r3: &[f64; L] = src_re[s3..s3 + L].try_into().unwrap();
                            let i3: &[f64; L] = src_im[s3..s3 + L].try_into().unwrap();
                            let r4: &[f64; L] = src_re[s4..s4 + L].try_into().unwrap();
                            let i4: &[f64; L] = src_im[s4..s4 + L].try_into().unwrap();
                            let mut o0r = [0.0_f64; L];
                            let mut o0i = [0.0_f64; L];
                            let mut o1r = [0.0_f64; L];
                            let mut o1i = [0.0_f64; L];
                            let mut o2r = [0.0_f64; L];
                            let mut o2i = [0.0_f64; L];
                            let mut o3r = [0.0_f64; L];
                            let mut o3i = [0.0_f64; L];
                            let mut o4r = [0.0_f64; L];
                            let mut o4i = [0.0_f64; L];
                            for l in 0..L {
                                let a1r = c1 * r1[l] - s1w * i1[l];
                                let a1i = c1 * i1[l] + s1w * r1[l];
                                let a2r = c2 * r2[l] - s2w * i2[l];
                                let a2i = c2 * i2[l] + s2w * r2[l];
                                let a3r = c3 * r3[l] - s3w * i3[l];
                                let a3i = c3 * i3[l] + s3w * r3[l];
                                let a4r = c4 * r4[l] - s4w * i4[l];
                                let a4i = c4 * i4[l] + s4w * r4[l];
                                let t1r = a1r + a4r;
                                let t1i = a1i + a4i;
                                let t2r = a2r + a3r;
                                let t2i = a2i + a3i;
                                let t3r = a1r - a4r;
                                let t3i = a1i - a4i;
                                let t4r = a2r - a3r;
                                let t4i = a2i - a3i;
                                let m1r = a0r[l] + c51 * t1r + c52 * t2r;
                                let m1i = a0i[l] + c51 * t1i + c52 * t2i;
                                let m2r = a0r[l] + c52 * t1r + c51 * t2r;
                                let m2i = a0i[l] + c52 * t1i + c51 * t2i;
                                let n1r = -(s51 * t3i + s52 * t4i);
                                let n1i = s51 * t3r + s52 * t4r;
                                let n2r = -(s52 * t3i - s51 * t4i);
                                let n2i = s52 * t3r - s51 * t4r;
                                o0r[l] = a0r[l] + t1r + t2r;
                                o0i[l] = a0i[l] + t1i + t2i;
                                o1r[l] = m1r + n1r;
                                o1i[l] = m1i + n1i;
                                o2r[l] = m2r + n2r;
                                o2i[l] = m2i + n2i;
                                o3r[l] = m2r - n2r;
                                o3i[l] = m2i - n2i;
                                o4r[l] = m1r - n1r;
                                o4i[l] = m1i - n1i;
                            }
                            let d0 = (dbase + j) * L;
                            let d1 = (dbase + m + j) * L;
                            let d2 = (dbase + 2 * m + j) * L;
                            let d3 = (dbase + 3 * m + j) * L;
                            let d4 = (dbase + 4 * m + j) * L;
                            dst_re[d0..d0 + L].copy_from_slice(&o0r);
                            dst_im[d0..d0 + L].copy_from_slice(&o0i);
                            dst_re[d1..d1 + L].copy_from_slice(&o1r);
                            dst_im[d1..d1 + L].copy_from_slice(&o1i);
                            dst_re[d2..d2 + L].copy_from_slice(&o2r);
                            dst_im[d2..d2 + L].copy_from_slice(&o2i);
                            dst_re[d3..d3 + L].copy_from_slice(&o3r);
                            dst_im[d3..d3 + L].copy_from_slice(&o3i);
                            dst_re[d4..d4 + L].copy_from_slice(&o4r);
                            dst_im[d4..d4 + L].copy_from_slice(&o4i);
                        }
                    }
                }
            }
            _ => unreachable!("StockhamPlan only uses radices 2, 3, 4, 5"),
        }
    }

    fn execute_batched8(
        &self,
        re: &mut [f64],
        im: &mut [f64],
        work_re: &mut [f64],
        work_im: &mut [f64],
    ) {
        let len = self.n * BATCH_LANES;
        if self.n <= 1 {
            return;
        }
        let wr = &mut work_re[..len];
        let wi = &mut work_im[..len];
        let mut in_primary = true;
        for stage in &self.stages {
            if in_primary {
                self.run_stage_batched8(stage, &re[..len], &im[..len], wr, wi);
            } else {
                self.run_stage_batched8(stage, wr, wi, &mut re[..len], &mut im[..len]);
            }
            in_primary = !in_primary;
        }
        if !in_primary {
            if self.inverse {
                let inv_n = 1.0 / (self.n as f64);
                for i in 0..len {
                    re[i] = wr[i] * inv_n;
                    im[i] = wi[i] * inv_n;
                }
            } else {
                re[..len].copy_from_slice(wr);
                im[..len].copy_from_slice(wi);
            }
        } else if self.inverse {
            let inv_n = 1.0 / (self.n as f64);
            for i in 0..len {
                re[i] *= inv_n;
                im[i] *= inv_n;
            }
        }
    }
}

#[allow(clippy::large_enum_variant)]
enum Fft1dPlan {
    Trivial,
    Stockham(StockhamPlan),
    Bluestein {
        n: usize,
        m: usize,
        inverse: bool,
        chirp_re: Vec<f64>,
        chirp_im: Vec<f64>,
        b_fft_re: Vec<f64>,
        b_fft_im: Vec<f64>,
        fwd_m: StockhamPlan,
        inv_m: StockhamPlan,
    },
}

impl Fft1dPlan {
    fn new(n: usize, inverse: bool) -> Self {
        if n <= 1 {
            return Self::Trivial;
        }
        if is_smooth_235(n) {
            return Self::Stockham(StockhamPlan::new(n, inverse));
        }

        let m =
            next_smooth_235(2 * n - 1, false).unwrap_or_else(|| (2 * n - 1).next_power_of_two());
        let sign = if inverse { 1.0 } else { -1.0 };
        let mut chirp_re = vec![0.0_f64; n];
        let mut chirp_im = vec![0.0_f64; n];
        for k in 0..n {
            let k2 = ((k as u64) * (k as u64)) % ((2 * n) as u64);
            let ang = sign * PI * (k2 as f64) / (n as f64);
            chirp_re[k] = det_cos(ang);
            chirp_im[k] = det_sin(ang);
        }

        let mut b_fft_re = vec![0.0_f64; m];
        let mut b_fft_im = vec![0.0_f64; m];
        b_fft_re[0] = chirp_re[0];
        b_fft_im[0] = -chirp_im[0];
        for k in 1..n {
            b_fft_re[k] = chirp_re[k];
            b_fft_im[k] = -chirp_im[k];
            b_fft_re[m - k] = chirp_re[k];
            b_fft_im[m - k] = -chirp_im[k];
        }

        let fwd_m = StockhamPlan::new(m, false);
        let inv_m = StockhamPlan::new(m, true);
        let mut tmp_re = vec![0.0_f64; m];
        let mut tmp_im = vec![0.0_f64; m];
        fwd_m.execute(&mut b_fft_re, &mut b_fft_im, &mut tmp_re, &mut tmp_im);

        Self::Bluestein {
            n,
            m,
            inverse,
            chirp_re,
            chirp_im,
            b_fft_re,
            b_fft_im,
            fwd_m,
            inv_m,
        }
    }

    fn execute(
        &self,
        re: &mut [f64],
        im: &mut [f64],
        scratch_re: &mut [f64],
        scratch_im: &mut [f64],
    ) {
        match self {
            Self::Trivial => {}
            Self::Stockham(plan) => plan.execute(re, im, scratch_re, scratch_im),
            Self::Bluestein {
                n,
                m,
                inverse,
                chirp_re,
                chirp_im,
                b_fft_re,
                b_fft_im,
                fwd_m,
                inv_m,
            } => {
                let (a_re, w_re) = scratch_re[..2 * *m].split_at_mut(*m);
                let (a_im, w_im) = scratch_im[..2 * *m].split_at_mut(*m);
                a_re.fill(0.0);
                a_im.fill(0.0);
                for k in 0..*n {
                    a_re[k] = re[k] * chirp_re[k] - im[k] * chirp_im[k];
                    a_im[k] = re[k] * chirp_im[k] + im[k] * chirp_re[k];
                }
                fwd_m.execute(a_re, a_im, w_re, w_im);
                for i in 0..*m {
                    let tr = a_re[i] * b_fft_re[i] - a_im[i] * b_fft_im[i];
                    let ti = a_re[i] * b_fft_im[i] + a_im[i] * b_fft_re[i];
                    a_re[i] = tr;
                    a_im[i] = ti;
                }
                inv_m.execute(a_re, a_im, w_re, w_im);
                let scale = if *inverse { 1.0 / (*n as f64) } else { 1.0 };
                for k in 0..*n {
                    let tr = a_re[k] * chirp_re[k] - a_im[k] * chirp_im[k];
                    let ti = a_re[k] * chirp_im[k] + a_im[k] * chirp_re[k];
                    re[k] = tr * scale;
                    im[k] = ti * scale;
                }
            }
        }
    }

    fn scratch_len(&self) -> usize {
        match self {
            Self::Trivial => 0,
            Self::Stockham(plan) => plan.n,
            Self::Bluestein { m, .. } => 2 * *m,
        }
    }

    #[inline]
    fn as_stockham(&self) -> Option<&StockhamPlan> {
        match self {
            Self::Stockham(plan) => Some(plan),
            _ => None,
        }
    }
}

/// Real-to-Complex (`r2c`) and Complex-to-Real (`c2r`) 1D Hermitian FFT plan.
///
/// For any even length `N = 2M` (all padded deconvolution X axes), packs the real input into
/// an `M`-point complex FFT and unpacks the `M + 1` non-redundant Hermitian frequency bins,
/// cutting both arithmetic and downstream Y/Z FFT work by ~2x with 0-bit native <-> WASM parity.
struct RealFft1dPlan {
    n: usize,
    half_len: usize,
    is_even: bool,
    fwd_inner: Fft1dPlan,
    inv_inner: Fft1dPlan,
    tw_re: Vec<f64>,
    tw_im: Vec<f64>,
}

impl RealFft1dPlan {
    fn new(n: usize) -> Self {
        let half_len = n / 2 + 1;
        if n <= 1 {
            return Self {
                n,
                half_len,
                is_even: false,
                fwd_inner: Fft1dPlan::Trivial,
                inv_inner: Fft1dPlan::Trivial,
                tw_re: Vec::new(),
                tw_im: Vec::new(),
            };
        }
        if n % 2 == 0 {
            let m = n / 2;
            let pair_end = (m - 1) / 2;
            let mut tw_re = Vec::with_capacity(pair_end + 1);
            let mut tw_im = Vec::with_capacity(pair_end + 1);
            let step = PI / (m as f64);
            for k in 0..=pair_end {
                let ang = step * (k as f64);
                tw_re.push(det_cos(ang));
                tw_im.push(-det_sin(ang));
            }
            Self {
                n,
                half_len,
                is_even: true,
                fwd_inner: Fft1dPlan::new(m, false),
                inv_inner: Fft1dPlan::new(m, true),
                tw_re,
                tw_im,
            }
        } else {
            Self {
                n,
                half_len,
                is_even: false,
                fwd_inner: Fft1dPlan::new(n, false),
                inv_inner: Fft1dPlan::new(n, true),
                tw_re: Vec::new(),
                tw_im: Vec::new(),
            }
        }
    }

    fn buf_len(&self) -> usize {
        if self.n <= 1 {
            1
        } else if self.is_even {
            self.n / 2
        } else {
            self.n
        }
    }

    fn scratch_len(&self) -> usize {
        self.fwd_inner
            .scratch_len()
            .max(self.inv_inner.scratch_len())
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_r2c(
        &self,
        real_in: &[f64],
        out_re: &mut [f64],
        out_im: &mut [f64],
        z_re: &mut [f64],
        z_im: &mut [f64],
        s_re: &mut [f64],
        s_im: &mut [f64],
    ) {
        let n = self.n;
        if n == 0 {
            return;
        }
        if n == 1 {
            out_re[0] = real_in[0];
            out_im[0] = 0.0;
            return;
        }
        if self.is_even {
            let m = n / 2;
            let zr = &mut z_re[..m];
            let zi = &mut z_im[..m];
            for j in 0..m {
                zr[j] = real_in[2 * j];
                zi[j] = real_in[2 * j + 1];
            }
            self.fwd_inner.execute(zr, zi, s_re, s_im);

            out_re[0] = zr[0] + zi[0];
            out_im[0] = 0.0;
            out_re[m] = zr[0] - zi[0];
            out_im[m] = 0.0;

            let pair_end = (m - 1) / 2;
            for k in 1..=pair_end {
                let mk = m - k;
                let zkr = zr[k];
                let zki = zi[k];
                let zmkr = zr[mk];
                let zmki = zi[mk];
                let er = 0.5 * (zkr + zmkr);
                let ei = 0.5 * (zki - zmki);
                let or = 0.5 * (zki + zmki);
                let oi = -0.5 * (zkr - zmkr);
                let wr = self.tw_re[k];
                let wi = self.tw_im[k];
                let tr = wr * or - wi * oi;
                let ti = wr * oi + wi * or;
                out_re[k] = er + tr;
                out_im[k] = ei + ti;
                out_re[mk] = er - tr;
                out_im[mk] = -ei + ti;
            }
            if m % 2 == 0 {
                let hm = m / 2;
                out_re[hm] = zr[hm];
                out_im[hm] = -zi[hm];
            }
        } else {
            let zr = &mut z_re[..n];
            let zi = &mut z_im[..n];
            zr.copy_from_slice(real_in);
            zi.fill(0.0);
            self.fwd_inner.execute(zr, zi, s_re, s_im);
            out_re[..self.half_len].copy_from_slice(&zr[..self.half_len]);
            out_im[..self.half_len].copy_from_slice(&zi[..self.half_len]);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn inverse_c2r(
        &self,
        in_re: &[f64],
        in_im: &[f64],
        real_out: &mut [f64],
        z_re: &mut [f64],
        z_im: &mut [f64],
        s_re: &mut [f64],
        s_im: &mut [f64],
    ) {
        let n = self.n;
        if n == 0 {
            return;
        }
        if n == 1 {
            real_out[0] = in_re[0];
            return;
        }
        if self.is_even {
            let m = n / 2;
            let zr = &mut z_re[..m];
            let zi = &mut z_im[..m];
            zr[0] = 0.5 * (in_re[0] + in_re[m]);
            zi[0] = 0.5 * (in_re[0] - in_re[m]);

            let pair_end = (m - 1) / 2;
            for k in 1..=pair_end {
                let mk = m - k;
                let xkr = in_re[k];
                let xki = in_im[k];
                let xmkr = in_re[mk];
                let xmki = in_im[mk];
                let er = 0.5 * (xkr + xmkr);
                let ei = 0.5 * (xki - xmki);
                let dr = 0.5 * (xkr - xmkr);
                let di = 0.5 * (xki + xmki);
                let wr = self.tw_re[k];
                let wi = self.tw_im[k];
                let or = wr * dr + wi * di;
                let oi = wr * di - wi * dr;
                zr[k] = er - oi;
                zi[k] = ei + or;
                zr[mk] = er + oi;
                zi[mk] = -ei + or;
            }
            if m % 2 == 0 {
                let hm = m / 2;
                zr[hm] = in_re[hm];
                zi[hm] = -in_im[hm];
            }

            self.inv_inner.execute(zr, zi, s_re, s_im);
            for j in 0..m {
                real_out[2 * j] = zr[j];
                real_out[2 * j + 1] = zi[j];
            }
        } else {
            let zr = &mut z_re[..n];
            let zi = &mut z_im[..n];
            zr[..self.half_len].copy_from_slice(&in_re[..self.half_len]);
            zi[..self.half_len].copy_from_slice(&in_im[..self.half_len]);
            for k in 1..self.half_len {
                zr[n - k] = in_re[k];
                zi[n - k] = -in_im[k];
            }
            self.inv_inner.execute(zr, zi, s_re, s_im);
            real_out.copy_from_slice(zr);
        }
    }
}

/// Deterministic 1D FFT (mixed-radix `{2, 3, 4, 5}` Stockham + Bluestein arbitrary length)
/// using `libm::{sin, cos}`.
pub fn fft_1d(re: &mut [f64], im: &mut [f64], inverse: bool) -> EngineResult<()> {
    if re.len() != im.len() {
        return Err(EngineError::DimensionMismatch {
            expected: re.len().to_string(),
            actual: im.len().to_string(),
        });
    }
    if re.len() > MAX_FFT_VOXELS {
        return Err(EngineError::InvalidInput(format!(
            "1D FFT length {} exceeds maximum bound {}",
            re.len(),
            MAX_FFT_VOXELS
        )));
    }
    let plan = Fft1dPlan::new(re.len(), inverse);
    let mut s_re = vec![0.0_f64; plan.scratch_len()];
    let mut s_im = vec![0.0_f64; plan.scratch_len()];
    plan.execute(re, im, &mut s_re, &mut s_im);
    Ok(())
}

/// Deterministic 2D FFT (row-major `height x width`) using `libm::{sin, cos}`.
pub fn fft_2d(
    re: &mut [f64],
    im: &mut [f64],
    width: usize,
    height: usize,
    inverse: bool,
) -> EngineResult<()> {
    fft_3d(re, im, width, height, 1, inverse)
}

#[allow(clippy::too_many_arguments)]
fn execute_xy_slice_fft(
    re_slice: &mut [f64],
    im_slice: &mut [f64],
    w: usize,
    h: usize,
    plan_x: &Fft1dPlan,
    plan_y: &Fft1dPlan,
    tile_re: &mut [f64],
    tile_im: &mut [f64],
    s_re: &mut [f64],
    s_im: &mut [f64],
) {
    if w > 1 {
        for y in 0..h {
            let row = y * w;
            plan_x.execute(
                &mut re_slice[row..row + w],
                &mut im_slice[row..row + w],
                s_re,
                s_im,
            );
        }
    }
    if h > 1 {
        let mut x0 = 0usize;
        while x0 < w {
            let bw = (w - x0).min(FFT_TILE);
            for y in 0..h {
                let row = y * w + x0;
                for bx in 0..bw {
                    tile_re[bx * h + y] = re_slice[row + bx];
                    tile_im[bx * h + y] = im_slice[row + bx];
                }
            }
            for bx in 0..bw {
                let off = bx * h;
                plan_y.execute(
                    &mut tile_re[off..off + h],
                    &mut tile_im[off..off + h],
                    s_re,
                    s_im,
                );
            }
            for y in 0..h {
                let row = y * w + x0;
                for bx in 0..bw {
                    re_slice[row + bx] = tile_re[bx * h + y];
                    im_slice[row + bx] = tile_im[bx * h + y];
                }
            }
            x0 += bw;
        }
    }
}

/// Deterministic 3D FFT (`depth x height x width`, index `(z * height + y) * width + x`)
/// using `libm::{sin, cos}`.
pub fn fft_3d(
    re: &mut [f64],
    im: &mut [f64],
    width: usize,
    height: usize,
    depth: usize,
    inverse: bool,
) -> EngineResult<()> {
    let expected = width
        .checked_mul(height)
        .and_then(|n| n.checked_mul(depth))
        .ok_or_else(|| EngineError::InvalidInput("3D FFT dimensions overflow usize".into()))?;
    if expected > MAX_FFT_VOXELS {
        return Err(EngineError::InvalidInput(format!(
            "3D FFT volume {width}x{height}x{depth} ({expected} voxels) exceeds maximum bound {MAX_FFT_VOXELS}"
        )));
    }
    if re.len() != expected || im.len() != expected {
        return Err(EngineError::DimensionMismatch {
            expected: format!("{width}x{height}x{depth} ({expected})"),
            actual: format!("re={}, im={}", re.len(), im.len()),
        });
    }
    if expected == 0 {
        return Ok(());
    }

    let mut ws = Fft3dWorkspace::new(width, height, depth);
    ws.execute(re, im, inverse);
    Ok(())
}

// Reusable 3D FFT executor for iterative RL loops (zero per-call heap allocations, cache-tiled
// Y/Z gathers, and optional deterministic slice parallelism on native targets with 0-bit WASM parity).
struct Fft3dWorkspace {
    width: usize,
    height: usize,
    depth: usize,
    fwd_x: Fft1dPlan,
    fwd_y: Fft1dPlan,
    fwd_z: Fft1dPlan,
    inv_x: Fft1dPlan,
    inv_y: Fft1dPlan,
    inv_z: Fft1dPlan,
    #[cfg(not(target_arch = "wasm32"))]
    max_scratch: usize,
    tile_re: Vec<f64>,
    tile_im: Vec<f64>,
    s_re: Vec<f64>,
    s_im: Vec<f64>,
    #[cfg(not(target_arch = "wasm32"))]
    z_slab_re: Vec<f64>,
    #[cfg(not(target_arch = "wasm32"))]
    z_slab_im: Vec<f64>,
}

impl Fft3dWorkspace {
    fn new(width: usize, height: usize, depth: usize) -> Self {
        let fwd_x = Fft1dPlan::new(width, false);
        let fwd_y = Fft1dPlan::new(height, false);
        let fwd_z = Fft1dPlan::new(depth, false);
        let inv_x = Fft1dPlan::new(width, true);
        let inv_y = Fft1dPlan::new(height, true);
        let inv_z = Fft1dPlan::new(depth, true);
        let max_scratch = fwd_x
            .scratch_len()
            .max(fwd_y.scratch_len())
            .max(fwd_z.scratch_len())
            .max(inv_x.scratch_len())
            .max(inv_y.scratch_len())
            .max(inv_z.scratch_len());
        let tile_len = FFT_TILE * height.max(depth).max(1);
        #[cfg(not(target_arch = "wasm32"))]
        let slab_len = {
            let slab_rows = if depth > 1 {
                height.min(Z_TRANSPOSE_Y_SLAB)
            } else {
                0
            };
            slab_rows * depth * width
        };
        Self {
            width,
            height,
            depth,
            fwd_x,
            fwd_y,
            fwd_z,
            inv_x,
            inv_y,
            inv_z,
            #[cfg(not(target_arch = "wasm32"))]
            max_scratch,
            tile_re: vec![0.0_f64; tile_len],
            tile_im: vec![0.0_f64; tile_len],
            s_re: vec![0.0_f64; max_scratch],
            s_im: vec![0.0_f64; max_scratch],
            #[cfg(not(target_arch = "wasm32"))]
            z_slab_re: vec![0.0_f64; slab_len],
            #[cfg(not(target_arch = "wasm32"))]
            z_slab_im: vec![0.0_f64; slab_len],
        }
    }

    fn execute(&mut self, re: &mut [f64], im: &mut [f64], inverse: bool) {
        let (plan_x, plan_y, plan_z) = if inverse {
            (&self.inv_x, &self.inv_y, &self.inv_z)
        } else {
            (&self.fwd_x, &self.fwd_y, &self.fwd_z)
        };
        let w = self.width;
        let h = self.height;
        let d = self.depth;
        let slice_stride = w * h;
        #[cfg(not(target_arch = "wasm32"))]
        let max_scratch = self.max_scratch;

        #[cfg(not(target_arch = "wasm32"))]
        let workers = worker_count_for_voxels(w * h * d);

        // 1 & 2. Fused per-Z-slice X and cache-tiled Y transforms
        if w > 1 || h > 1 {
            #[cfg(not(target_arch = "wasm32"))]
            if workers > 1 && d > 1 {
                let z_per_worker = d.div_ceil(workers);
                let chunk_elems = z_per_worker * slice_stride;
                std::thread::scope(|scope| {
                    for (re_ch, im_ch) in re.chunks_mut(chunk_elems).zip(im.chunks_mut(chunk_elems))
                    {
                        scope.spawn(move || {
                            let mut t_re = vec![0.0_f64; FFT_TILE * h.max(1)];
                            let mut t_im = vec![0.0_f64; FFT_TILE * h.max(1)];
                            let mut sr = vec![0.0_f64; max_scratch];
                            let mut si = vec![0.0_f64; max_scratch];
                            for (rs, is) in re_ch
                                .chunks_exact_mut(slice_stride)
                                .zip(im_ch.chunks_exact_mut(slice_stride))
                            {
                                execute_xy_slice_fft(
                                    rs, is, w, h, plan_x, plan_y, &mut t_re, &mut t_im, &mut sr,
                                    &mut si,
                                );
                            }
                        });
                    }
                });
            } else {
                for z in 0..d {
                    let z0 = z * slice_stride;
                    execute_xy_slice_fft(
                        &mut re[z0..z0 + slice_stride],
                        &mut im[z0..z0 + slice_stride],
                        w,
                        h,
                        plan_x,
                        plan_y,
                        &mut self.tile_re,
                        &mut self.tile_im,
                        &mut self.s_re,
                        &mut self.s_im,
                    );
                }
            }
            #[cfg(target_arch = "wasm32")]
            for z in 0..d {
                let z0 = z * slice_stride;
                execute_xy_slice_fft(
                    &mut re[z0..z0 + slice_stride],
                    &mut im[z0..z0 + slice_stride],
                    w,
                    h,
                    plan_x,
                    plan_y,
                    &mut self.tile_re,
                    &mut self.tile_im,
                    &mut self.s_re,
                    &mut self.s_im,
                );
            }
        }

        // 3. Cache-tiled Z transform (with L3-resident Y-slab transpose on multi-thread native)
        if d > 1 {
            #[cfg(not(target_arch = "wasm32"))]
            if workers > 1 && h >= 4 {
                let row_slab_stride = d * w;
                let mut y_base = 0usize;
                while y_base < h {
                    let slab_h = (h - y_base).min(Z_TRANSPOSE_Y_SLAB);
                    let active_len = slab_h * row_slab_stride;
                    let slab_re = &mut self.z_slab_re[..active_len];
                    let slab_im = &mut self.z_slab_im[..active_len];

                    // Phase A: parallel over rows `ly in 0..slab_h`, reading `&re, &im`
                    {
                        let re_ref: &[f64] = re;
                        let im_ref: &[f64] = im;
                        let rows_per_worker = slab_h.div_ceil(workers).max(1);
                        let chunk_len = rows_per_worker * row_slab_stride;
                        std::thread::scope(|scope| {
                            for (chunk_idx, (sr_ch, si_ch)) in slab_re
                                .chunks_mut(chunk_len)
                                .zip(slab_im.chunks_mut(chunk_len))
                                .enumerate()
                            {
                                let ly_start = chunk_idx * rows_per_worker;
                                scope.spawn(move || {
                                    let mut t_re = vec![0.0_f64; FFT_TILE * d];
                                    let mut t_im = vec![0.0_f64; FFT_TILE * d];
                                    let mut scr_re = vec![0.0_f64; max_scratch];
                                    let mut scr_im = vec![0.0_f64; max_scratch];
                                    for (off_y, (dst_r_row, dst_i_row)) in sr_ch
                                        .chunks_exact_mut(row_slab_stride)
                                        .zip(si_ch.chunks_exact_mut(row_slab_stride))
                                        .enumerate()
                                    {
                                        let y = y_base + ly_start + off_y;
                                        let y_off = y * w;
                                        let mut x0 = 0usize;
                                        while x0 < w {
                                            let bw = (w - x0).min(FFT_TILE);
                                            for z in 0..d {
                                                let src_row = z * slice_stride + y_off + x0;
                                                for bx in 0..bw {
                                                    t_re[bx * d + z] = re_ref[src_row + bx];
                                                    t_im[bx * d + z] = im_ref[src_row + bx];
                                                }
                                            }
                                            for bx in 0..bw {
                                                let p_off = bx * d;
                                                plan_z.execute(
                                                    &mut t_re[p_off..p_off + d],
                                                    &mut t_im[p_off..p_off + d],
                                                    &mut scr_re,
                                                    &mut scr_im,
                                                );
                                            }
                                            for z in 0..d {
                                                let dst_off = z * w + x0;
                                                for bx in 0..bw {
                                                    dst_r_row[dst_off + bx] = t_re[bx * d + z];
                                                    dst_i_row[dst_off + bx] = t_im[bx * d + z];
                                                }
                                            }
                                            x0 += bw;
                                        }
                                    }
                                });
                            }
                        });
                    }

                    // Phase B: parallel scatter back across `z in 0..d` via unit-stride memcpy
                    {
                        let sr_ref: &[f64] = slab_re;
                        let si_ref: &[f64] = slab_im;
                        let z_per_worker = d.div_ceil(workers).max(1);
                        let z_chunk_elems = z_per_worker * slice_stride;
                        std::thread::scope(|scope| {
                            for (chunk_idx, (re_zch, im_zch)) in re
                                .chunks_mut(z_chunk_elems)
                                .zip(im.chunks_mut(z_chunk_elems))
                                .enumerate()
                            {
                                let z_start = chunk_idx * z_per_worker;
                                scope.spawn(move || {
                                    for (dz, (re_sl, im_sl)) in re_zch
                                        .chunks_exact_mut(slice_stride)
                                        .zip(im_zch.chunks_exact_mut(slice_stride))
                                        .enumerate()
                                    {
                                        let z = z_start + dz;
                                        for ly in 0..slab_h {
                                            let src_off = (ly * d + z) * w;
                                            let dst_off = (y_base + ly) * w;
                                            re_sl[dst_off..dst_off + w]
                                                .copy_from_slice(&sr_ref[src_off..src_off + w]);
                                            im_sl[dst_off..dst_off + w]
                                                .copy_from_slice(&si_ref[src_off..src_off + w]);
                                        }
                                    }
                                });
                            }
                        });
                    }

                    y_base += slab_h;
                }
                return;
            }

            // Single-thread cache-tiled Z pass (WASM & small volumes)
            for y in 0..h {
                let y_base = y * w;
                let mut x0 = 0usize;
                while x0 < w {
                    let bw = (w - x0).min(FFT_TILE);
                    for z in 0..d {
                        let row = z * slice_stride + y_base + x0;
                        for bx in 0..bw {
                            self.tile_re[bx * d + z] = re[row + bx];
                            self.tile_im[bx * d + z] = im[row + bx];
                        }
                    }
                    for bx in 0..bw {
                        let off = bx * d;
                        plan_z.execute(
                            &mut self.tile_re[off..off + d],
                            &mut self.tile_im[off..off + d],
                            &mut self.s_re,
                            &mut self.s_im,
                        );
                    }
                    for z in 0..d {
                        let row = z * slice_stride + y_base + x0;
                        for bx in 0..bw {
                            re[row + bx] = self.tile_re[bx * d + z];
                            im[row + bx] = self.tile_im[bx * d + z];
                        }
                    }
                    x0 += bw;
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn execute_y_columns_slice(
    freq_re_slice: &mut [f64],
    freq_im_slice: &mut [f64],
    half_x: usize,
    h: usize,
    plan_y: &Fft1dPlan,
    tile_re: &mut [f64],
    tile_im: &mut [f64],
    s_re: &mut [f64],
    s_im: &mut [f64],
) {
    if h <= 1 {
        return;
    }
    let mut x0 = 0usize;
    if let Some(stockham) = plan_y.as_stockham() {
        let blen = h * BATCH_LANES;
        let (buf_re, work_re) = tile_re[..2 * blen].split_at_mut(blen);
        let (buf_im, work_im) = tile_im[..2 * blen].split_at_mut(blen);
        while x0 + BATCH_LANES <= half_x {
            for y in 0..h {
                let row = y * half_x + x0;
                let dst = y * BATCH_LANES;
                buf_re[dst..dst + BATCH_LANES]
                    .copy_from_slice(&freq_re_slice[row..row + BATCH_LANES]);
                buf_im[dst..dst + BATCH_LANES]
                    .copy_from_slice(&freq_im_slice[row..row + BATCH_LANES]);
            }
            stockham.execute_batched8(buf_re, buf_im, work_re, work_im);
            for y in 0..h {
                let row = y * half_x + x0;
                let src = y * BATCH_LANES;
                freq_re_slice[row..row + BATCH_LANES]
                    .copy_from_slice(&buf_re[src..src + BATCH_LANES]);
                freq_im_slice[row..row + BATCH_LANES]
                    .copy_from_slice(&buf_im[src..src + BATCH_LANES]);
            }
            x0 += BATCH_LANES;
        }
    }
    while x0 < half_x {
        let bw = (half_x - x0).min(FFT_TILE);
        for y in 0..h {
            let row = y * half_x + x0;
            for bx in 0..bw {
                tile_re[bx * h + y] = freq_re_slice[row + bx];
                tile_im[bx * h + y] = freq_im_slice[row + bx];
            }
        }
        for bx in 0..bw {
            let off = bx * h;
            plan_y.execute(
                &mut tile_re[off..off + h],
                &mut tile_im[off..off + h],
                s_re,
                s_im,
            );
        }
        for y in 0..h {
            let row = y * half_x + x0;
            for bx in 0..bw {
                freq_re_slice[row + bx] = tile_re[bx * h + y];
                freq_im_slice[row + bx] = tile_im[bx * h + y];
            }
        }
        x0 += bw;
    }
}

#[allow(clippy::too_many_arguments)]
fn execute_xy_slice_r2c(
    real_slice: &[f64],
    freq_re_slice: &mut [f64],
    freq_im_slice: &mut [f64],
    w: usize,
    half_x: usize,
    h: usize,
    plan_x: &RealFft1dPlan,
    plan_y: &Fft1dPlan,
    z_re: &mut [f64],
    z_im: &mut [f64],
    tile_re: &mut [f64],
    tile_im: &mut [f64],
    s_re: &mut [f64],
    s_im: &mut [f64],
) {
    for y in 0..h {
        let r_off = y * w;
        let f_off = y * half_x;
        plan_x.forward_r2c(
            &real_slice[r_off..r_off + w],
            &mut freq_re_slice[f_off..f_off + half_x],
            &mut freq_im_slice[f_off..f_off + half_x],
            z_re,
            z_im,
            s_re,
            s_im,
        );
    }
    execute_y_columns_slice(
        freq_re_slice,
        freq_im_slice,
        half_x,
        h,
        plan_y,
        tile_re,
        tile_im,
        s_re,
        s_im,
    );
}

#[allow(clippy::too_many_arguments)]
fn execute_xy_slice_c2r(
    freq_re_slice: &mut [f64],
    freq_im_slice: &mut [f64],
    real_slice: &mut [f64],
    w: usize,
    half_x: usize,
    h: usize,
    plan_x: &RealFft1dPlan,
    plan_y: &Fft1dPlan,
    z_re: &mut [f64],
    z_im: &mut [f64],
    tile_re: &mut [f64],
    tile_im: &mut [f64],
    s_re: &mut [f64],
    s_im: &mut [f64],
) {
    execute_y_columns_slice(
        freq_re_slice,
        freq_im_slice,
        half_x,
        h,
        plan_y,
        tile_re,
        tile_im,
        s_re,
        s_im,
    );
    for y in 0..h {
        let r_off = y * w;
        let f_off = y * half_x;
        plan_x.inverse_c2r(
            &freq_re_slice[f_off..f_off + half_x],
            &freq_im_slice[f_off..f_off + half_x],
            &mut real_slice[r_off..r_off + w],
            z_re,
            z_im,
            s_re,
            s_im,
        );
    }
}

/// Reusable 3D Hermitian `r2c` / `c2r` FFT workspace for convolution & iterative Richardson–Lucy.
///
/// Exploits real-input Hermitian symmetry along the innermost X axis (`half_x = width / 2 + 1`),
/// cutting frequency-domain memory and Y/Z FFT work by ~2x with zero per-iteration allocations
/// and 0-bit native <-> `wasm32-unknown-unknown` determinism.
struct R2cFft3dWorkspace {
    width: usize,
    half_x: usize,
    height: usize,
    depth: usize,
    plan_x: RealFft1dPlan,
    fwd_y: Fft1dPlan,
    inv_y: Fft1dPlan,
    fwd_z: Fft1dPlan,
    inv_z: Fft1dPlan,
    #[cfg(not(target_arch = "wasm32"))]
    max_scratch: usize,
    z_re: Vec<f64>,
    z_im: Vec<f64>,
    tile_re: Vec<f64>,
    tile_im: Vec<f64>,
    s_re: Vec<f64>,
    s_im: Vec<f64>,
    #[cfg(not(target_arch = "wasm32"))]
    z_slab_re: Vec<f64>,
    #[cfg(not(target_arch = "wasm32"))]
    z_slab_im: Vec<f64>,
}

impl R2cFft3dWorkspace {
    fn new(width: usize, height: usize, depth: usize) -> Self {
        let half_x = width / 2 + 1;
        let plan_x = RealFft1dPlan::new(width);
        let fwd_y = Fft1dPlan::new(height, false);
        let inv_y = Fft1dPlan::new(height, true);
        let fwd_z = Fft1dPlan::new(depth, false);
        let inv_z = Fft1dPlan::new(depth, true);
        let max_scratch = plan_x
            .scratch_len()
            .max(fwd_y.scratch_len())
            .max(inv_y.scratch_len())
            .max(fwd_z.scratch_len())
            .max(inv_z.scratch_len());
        let tile_len = FFT_TILE * height.max(depth).max(1);
        let x_buf_len = plan_x.buf_len();
        #[cfg(not(target_arch = "wasm32"))]
        let slab_len = {
            let slab_rows = if depth > 1 {
                height.min(Z_TRANSPOSE_Y_SLAB)
            } else {
                0
            };
            slab_rows * depth * half_x
        };
        Self {
            width,
            half_x,
            height,
            depth,
            plan_x,
            fwd_y,
            inv_y,
            fwd_z,
            inv_z,
            #[cfg(not(target_arch = "wasm32"))]
            max_scratch,
            z_re: vec![0.0_f64; x_buf_len],
            z_im: vec![0.0_f64; x_buf_len],
            tile_re: vec![0.0_f64; tile_len],
            tile_im: vec![0.0_f64; tile_len],
            s_re: vec![0.0_f64; max_scratch],
            s_im: vec![0.0_f64; max_scratch],
            #[cfg(not(target_arch = "wasm32"))]
            z_slab_re: vec![0.0_f64; slab_len],
            #[cfg(not(target_arch = "wasm32"))]
            z_slab_im: vec![0.0_f64; slab_len],
        }
    }

    #[inline]
    fn freq_len(&self) -> usize {
        self.half_x * self.height * self.depth
    }

    fn execute_z_axis(&mut self, re: &mut [f64], im: &mut [f64], inverse: bool) {
        let d = self.depth;
        if d <= 1 {
            return;
        }
        let w = self.half_x;
        let h = self.height;
        let slice_stride = w * h;
        let plan_z = if inverse { &self.inv_z } else { &self.fwd_z };
        #[cfg(not(target_arch = "wasm32"))]
        let max_scratch = self.max_scratch;
        #[cfg(not(target_arch = "wasm32"))]
        let workers = worker_count_for_voxels(self.width * h * d);

        #[cfg(not(target_arch = "wasm32"))]
        if workers > 1 && h >= 4 {
            let row_slab_stride = d * w;
            let mut y_base = 0usize;
            while y_base < h {
                let slab_h = (h - y_base).min(Z_TRANSPOSE_Y_SLAB);
                let active_len = slab_h * row_slab_stride;
                let slab_re = &mut self.z_slab_re[..active_len];
                let slab_im = &mut self.z_slab_im[..active_len];

                {
                    let re_ref: &[f64] = re;
                    let im_ref: &[f64] = im;
                    let rows_per_worker = slab_h.div_ceil(workers).max(1);
                    let chunk_len = rows_per_worker * row_slab_stride;
                    std::thread::scope(|scope| {
                        for (chunk_idx, (sr_ch, si_ch)) in slab_re
                            .chunks_mut(chunk_len)
                            .zip(slab_im.chunks_mut(chunk_len))
                            .enumerate()
                        {
                            let ly_start = chunk_idx * rows_per_worker;
                            scope.spawn(move || {
                                let mut t_re = vec![0.0_f64; FFT_TILE * d];
                                let mut t_im = vec![0.0_f64; FFT_TILE * d];
                                let mut scr_re = vec![0.0_f64; max_scratch];
                                let mut scr_im = vec![0.0_f64; max_scratch];
                                for (off_y, (dst_r_row, dst_i_row)) in sr_ch
                                    .chunks_exact_mut(row_slab_stride)
                                    .zip(si_ch.chunks_exact_mut(row_slab_stride))
                                    .enumerate()
                                {
                                    let y = y_base + ly_start + off_y;
                                    let y_off = y * w;
                                    let mut x0 = 0usize;
                                    while x0 < w {
                                        let bw = (w - x0).min(FFT_TILE);
                                        for z in 0..d {
                                            let src_row = z * slice_stride + y_off + x0;
                                            for bx in 0..bw {
                                                t_re[bx * d + z] = re_ref[src_row + bx];
                                                t_im[bx * d + z] = im_ref[src_row + bx];
                                            }
                                        }
                                        for bx in 0..bw {
                                            let p_off = bx * d;
                                            plan_z.execute(
                                                &mut t_re[p_off..p_off + d],
                                                &mut t_im[p_off..p_off + d],
                                                &mut scr_re,
                                                &mut scr_im,
                                            );
                                        }
                                        for z in 0..d {
                                            let dst_off = z * w + x0;
                                            for bx in 0..bw {
                                                dst_r_row[dst_off + bx] = t_re[bx * d + z];
                                                dst_i_row[dst_off + bx] = t_im[bx * d + z];
                                            }
                                        }
                                        x0 += bw;
                                    }
                                }
                            });
                        }
                    });
                }

                {
                    let sr_ref: &[f64] = slab_re;
                    let si_ref: &[f64] = slab_im;
                    let z_per_worker = d.div_ceil(workers).max(1);
                    let z_chunk_elems = z_per_worker * slice_stride;
                    std::thread::scope(|scope| {
                        for (chunk_idx, (re_zch, im_zch)) in re
                            .chunks_mut(z_chunk_elems)
                            .zip(im.chunks_mut(z_chunk_elems))
                            .enumerate()
                        {
                            let z_start = chunk_idx * z_per_worker;
                            scope.spawn(move || {
                                for (dz, (re_sl, im_sl)) in re_zch
                                    .chunks_exact_mut(slice_stride)
                                    .zip(im_zch.chunks_exact_mut(slice_stride))
                                    .enumerate()
                                {
                                    let z = z_start + dz;
                                    for ly in 0..slab_h {
                                        let src_off = (ly * d + z) * w;
                                        let dst_off = (y_base + ly) * w;
                                        re_sl[dst_off..dst_off + w]
                                            .copy_from_slice(&sr_ref[src_off..src_off + w]);
                                        im_sl[dst_off..dst_off + w]
                                            .copy_from_slice(&si_ref[src_off..src_off + w]);
                                    }
                                }
                            });
                        }
                    });
                }

                y_base += slab_h;
            }
            return;
        }

        let blen = d * BATCH_LANES;
        for y in 0..h {
            let y_base = y * w;
            let mut x0 = 0usize;
            if let Some(stockham) = plan_z.as_stockham() {
                let (buf_re, work_re) = self.tile_re[..2 * blen].split_at_mut(blen);
                let (buf_im, work_im) = self.tile_im[..2 * blen].split_at_mut(blen);
                while x0 + BATCH_LANES <= w {
                    for z in 0..d {
                        let row = z * slice_stride + y_base + x0;
                        let dst = z * BATCH_LANES;
                        buf_re[dst..dst + BATCH_LANES].copy_from_slice(&re[row..row + BATCH_LANES]);
                        buf_im[dst..dst + BATCH_LANES].copy_from_slice(&im[row..row + BATCH_LANES]);
                    }
                    stockham.execute_batched8(buf_re, buf_im, work_re, work_im);
                    for z in 0..d {
                        let row = z * slice_stride + y_base + x0;
                        let src = z * BATCH_LANES;
                        re[row..row + BATCH_LANES].copy_from_slice(&buf_re[src..src + BATCH_LANES]);
                        im[row..row + BATCH_LANES].copy_from_slice(&buf_im[src..src + BATCH_LANES]);
                    }
                    x0 += BATCH_LANES;
                }
            }
            while x0 < w {
                let bw = (w - x0).min(FFT_TILE);
                for z in 0..d {
                    let row = z * slice_stride + y_base + x0;
                    for bx in 0..bw {
                        self.tile_re[bx * d + z] = re[row + bx];
                        self.tile_im[bx * d + z] = im[row + bx];
                    }
                }
                for bx in 0..bw {
                    let off = bx * d;
                    plan_z.execute(
                        &mut self.tile_re[off..off + d],
                        &mut self.tile_im[off..off + d],
                        &mut self.s_re,
                        &mut self.s_im,
                    );
                }
                for z in 0..d {
                    let row = z * slice_stride + y_base + x0;
                    for bx in 0..bw {
                        re[row + bx] = self.tile_re[bx * d + z];
                        im[row + bx] = self.tile_im[bx * d + z];
                    }
                }
                x0 += bw;
            }
        }
    }

    fn forward_r2c(&mut self, real_in: &[f64], freq_re: &mut [f64], freq_im: &mut [f64]) {
        let w = self.width;
        let half_x = self.half_x;
        let h = self.height;
        let d = self.depth;
        let real_slice_stride = w * h;
        let freq_slice_stride = half_x * h;
        #[cfg(not(target_arch = "wasm32"))]
        let workers = worker_count_for_voxels(w * h * d);

        #[cfg(not(target_arch = "wasm32"))]
        if workers > 1 && d > 1 {
            let z_per_worker = d.div_ceil(workers);
            let real_chunk = z_per_worker * real_slice_stride;
            let freq_chunk = z_per_worker * freq_slice_stride;
            let plan_x = &self.plan_x;
            let plan_y = &self.fwd_y;
            let x_buf_len = plan_x.buf_len();
            let max_scratch = self.max_scratch;
            std::thread::scope(|scope| {
                for ((r_ch, fr_ch), fi_ch) in real_in
                    .chunks(real_chunk)
                    .zip(freq_re.chunks_mut(freq_chunk))
                    .zip(freq_im.chunks_mut(freq_chunk))
                {
                    scope.spawn(move || {
                        let mut zr = vec![0.0_f64; x_buf_len];
                        let mut zi = vec![0.0_f64; x_buf_len];
                        let mut t_re = vec![0.0_f64; FFT_TILE * h.max(1)];
                        let mut t_im = vec![0.0_f64; FFT_TILE * h.max(1)];
                        let mut sr = vec![0.0_f64; max_scratch];
                        let mut si = vec![0.0_f64; max_scratch];
                        for ((rs, frs), fis) in r_ch
                            .chunks_exact(real_slice_stride)
                            .zip(fr_ch.chunks_exact_mut(freq_slice_stride))
                            .zip(fi_ch.chunks_exact_mut(freq_slice_stride))
                        {
                            execute_xy_slice_r2c(
                                rs, frs, fis, w, half_x, h, plan_x, plan_y, &mut zr, &mut zi,
                                &mut t_re, &mut t_im, &mut sr, &mut si,
                            );
                        }
                    });
                }
            });
        } else {
            for z in 0..d {
                let r0 = z * real_slice_stride;
                let f0 = z * freq_slice_stride;
                execute_xy_slice_r2c(
                    &real_in[r0..r0 + real_slice_stride],
                    &mut freq_re[f0..f0 + freq_slice_stride],
                    &mut freq_im[f0..f0 + freq_slice_stride],
                    w,
                    half_x,
                    h,
                    &self.plan_x,
                    &self.fwd_y,
                    &mut self.z_re,
                    &mut self.z_im,
                    &mut self.tile_re,
                    &mut self.tile_im,
                    &mut self.s_re,
                    &mut self.s_im,
                );
            }
        }
        #[cfg(target_arch = "wasm32")]
        for z in 0..d {
            let r0 = z * real_slice_stride;
            let f0 = z * freq_slice_stride;
            execute_xy_slice_r2c(
                &real_in[r0..r0 + real_slice_stride],
                &mut freq_re[f0..f0 + freq_slice_stride],
                &mut freq_im[f0..f0 + freq_slice_stride],
                w,
                half_x,
                h,
                &self.plan_x,
                &self.fwd_y,
                &mut self.z_re,
                &mut self.z_im,
                &mut self.tile_re,
                &mut self.tile_im,
                &mut self.s_re,
                &mut self.s_im,
            );
        }

        self.execute_z_axis(freq_re, freq_im, false);
    }

    fn inverse_c2r(&mut self, freq_re: &mut [f64], freq_im: &mut [f64], real_out: &mut [f64]) {
        self.execute_z_axis(freq_re, freq_im, true);

        let w = self.width;
        let half_x = self.half_x;
        let h = self.height;
        let d = self.depth;
        let real_slice_stride = w * h;
        let freq_slice_stride = half_x * h;
        #[cfg(not(target_arch = "wasm32"))]
        let workers = worker_count_for_voxels(w * h * d);

        #[cfg(not(target_arch = "wasm32"))]
        if workers > 1 && d > 1 {
            let z_per_worker = d.div_ceil(workers);
            let real_chunk = z_per_worker * real_slice_stride;
            let freq_chunk = z_per_worker * freq_slice_stride;
            let plan_x = &self.plan_x;
            let plan_y = &self.inv_y;
            let x_buf_len = plan_x.buf_len();
            let max_scratch = self.max_scratch;
            std::thread::scope(|scope| {
                for ((fr_ch, fi_ch), r_ch) in freq_re
                    .chunks_mut(freq_chunk)
                    .zip(freq_im.chunks_mut(freq_chunk))
                    .zip(real_out.chunks_mut(real_chunk))
                {
                    scope.spawn(move || {
                        let mut zr = vec![0.0_f64; x_buf_len];
                        let mut zi = vec![0.0_f64; x_buf_len];
                        let mut t_re = vec![0.0_f64; FFT_TILE * h.max(1)];
                        let mut t_im = vec![0.0_f64; FFT_TILE * h.max(1)];
                        let mut sr = vec![0.0_f64; max_scratch];
                        let mut si = vec![0.0_f64; max_scratch];
                        for ((frs, fis), rs) in fr_ch
                            .chunks_exact_mut(freq_slice_stride)
                            .zip(fi_ch.chunks_exact_mut(freq_slice_stride))
                            .zip(r_ch.chunks_exact_mut(real_slice_stride))
                        {
                            execute_xy_slice_c2r(
                                frs, fis, rs, w, half_x, h, plan_x, plan_y, &mut zr, &mut zi,
                                &mut t_re, &mut t_im, &mut sr, &mut si,
                            );
                        }
                    });
                }
            });
        } else {
            for z in 0..d {
                let r0 = z * real_slice_stride;
                let f0 = z * freq_slice_stride;
                execute_xy_slice_c2r(
                    &mut freq_re[f0..f0 + freq_slice_stride],
                    &mut freq_im[f0..f0 + freq_slice_stride],
                    &mut real_out[r0..r0 + real_slice_stride],
                    w,
                    half_x,
                    h,
                    &self.plan_x,
                    &self.inv_y,
                    &mut self.z_re,
                    &mut self.z_im,
                    &mut self.tile_re,
                    &mut self.tile_im,
                    &mut self.s_re,
                    &mut self.s_im,
                );
            }
        }
        #[cfg(target_arch = "wasm32")]
        for z in 0..d {
            let r0 = z * real_slice_stride;
            let f0 = z * freq_slice_stride;
            execute_xy_slice_c2r(
                &mut freq_re[f0..f0 + freq_slice_stride],
                &mut freq_im[f0..f0 + freq_slice_stride],
                &mut real_out[r0..r0 + real_slice_stride],
                w,
                half_x,
                h,
                &self.plan_x,
                &self.inv_y,
                &mut self.z_re,
                &mut self.z_im,
                &mut self.tile_re,
                &mut self.tile_im,
                &mut self.s_re,
                &mut self.s_im,
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Analytical Gaussian (2D/3D) & Gibson–Lanni (3D Optical) PSF Generators
// ---------------------------------------------------------------------------

/// Physical parameters for the Gibson–Lanni (1991) scalar diffraction 3D optical PSF model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GibsonLanniPsfParams {
    /// Lateral kernel width in voxels (odd recommended, e.g., 15).
    #[serde(default = "default_psf_xy")]
    pub size_x: usize,
    /// Lateral kernel height in voxels (odd recommended, e.g., 15).
    #[serde(default = "default_psf_xy")]
    pub size_y: usize,
    /// Axial kernel depth in Z slices (odd recommended, e.g., 15).
    #[serde(default = "default_psf_z")]
    pub size_z: usize,
    /// Objective numerical aperture (e.g. `1.4` oil, `1.2` water, `0.75` air).
    #[serde(default = "default_na")]
    pub na: f64,
    /// Emission wavelength in nanometers (e.g. `520.0`).
    #[serde(default = "default_wavelength_nm")]
    pub wavelength_nm: f64,
    /// Actual immersion medium refractive index (e.g. `1.518` oil).
    #[serde(default = "default_ni")]
    pub ni: f64,
    /// Design immersion medium refractive index (defaults to `1.518`).
    #[serde(default = "default_ni")]
    pub ni0: f64,
    /// Specimen refractive index (e.g. `1.33` aqueous / `1.47` mounting medium).
    #[serde(default = "default_ns")]
    pub ns: f64,
    /// Actual coverslip refractive index (`1.525` standard #1.5 borosilicate).
    #[serde(default = "default_ng")]
    pub ng: f64,
    /// Design coverslip refractive index (`1.525`).
    #[serde(default = "default_ng")]
    pub ng0: f64,
    /// Actual coverslip thickness in µm (`170.0`).
    #[serde(default = "default_tg_um")]
    pub tg_um: f64,
    /// Design coverslip thickness in µm (`170.0`).
    #[serde(default = "default_tg_um")]
    pub tg0_um: f64,
    /// Design immersion working distance in µm (`150.0`).
    #[serde(default = "default_ti0_um")]
    pub ti0_um: f64,
    /// Fluorophore depth below coverslip in µm (`0.0` = diffraction-limited at coverslip).
    #[serde(default)]
    pub particle_depth_um: f64,
    /// Lateral voxel spacing along X in µm.
    #[serde(default = "default_dxy_um")]
    pub dx_um: f64,
    /// Lateral voxel spacing along Y in µm.
    #[serde(default = "default_dxy_um")]
    pub dy_um: f64,
    /// Axial voxel spacing along Z in µm.
    #[serde(default = "default_dz_um")]
    pub dz_um: f64,
    /// Radial pupil quadrature samples in `[0, 1]` (default `64`).
    #[serde(default = "default_pupil_samples")]
    pub num_pupil_samples: usize,
}

fn default_psf_xy() -> usize {
    15
}
fn default_psf_z() -> usize {
    15
}
fn default_na() -> f64 {
    1.4
}
fn default_wavelength_nm() -> f64 {
    520.0
}
fn default_ni() -> f64 {
    1.518
}
fn default_ns() -> f64 {
    1.33
}
fn default_ng() -> f64 {
    1.525
}
fn default_tg_um() -> f64 {
    170.0
}
fn default_ti0_um() -> f64 {
    150.0
}
fn default_dxy_um() -> f64 {
    0.1
}
fn default_dz_um() -> f64 {
    0.25
}
fn default_pupil_samples() -> usize {
    64
}

impl Default for GibsonLanniPsfParams {
    fn default() -> Self {
        Self {
            size_x: default_psf_xy(),
            size_y: default_psf_xy(),
            size_z: default_psf_z(),
            na: default_na(),
            wavelength_nm: default_wavelength_nm(),
            ni: default_ni(),
            ni0: default_ni(),
            ns: default_ns(),
            ng: default_ng(),
            ng0: default_ng(),
            tg_um: default_tg_um(),
            tg0_um: default_tg_um(),
            ti0_um: default_ti0_um(),
            particle_depth_um: 0.0,
            dx_um: default_dxy_um(),
            dy_um: default_dxy_um(),
            dz_um: default_dz_um(),
            num_pupil_samples: default_pupil_samples(),
        }
    }
}

/// Declarative PSF specification for JSON / WASM deconvolution calls.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PsfSpec {
    Gaussian2d {
        size_x: usize,
        size_y: usize,
        sigma_x: f64,
        sigma_y: f64,
    },
    Gaussian3d {
        size_x: usize,
        size_y: usize,
        size_z: usize,
        sigma_x: f64,
        sigma_y: f64,
        sigma_z: f64,
    },
    GibsonLanni3d(GibsonLanniPsfParams),
}

/// Generate a unit-sum 2D Gaussian PSF centered at `(width / 2, height / 2)`.
pub fn generate_gaussian_psf_2d(
    width: usize,
    height: usize,
    sigma_x: f64,
    sigma_y: f64,
) -> EngineResult<Vec<f64>> {
    generate_gaussian_psf_3d(width, height, 1, sigma_x, sigma_y, 1.0)
}

/// Generate a unit-sum 3D Gaussian PSF centered at `(width / 2, height / 2, depth / 2)`.
pub fn generate_gaussian_psf_3d(
    width: usize,
    height: usize,
    depth: usize,
    sigma_x: f64,
    sigma_y: f64,
    sigma_z: f64,
) -> EngineResult<Vec<f64>> {
    if width > MAX_PSF_AXIS || height > MAX_PSF_AXIS || depth > MAX_PSF_AXIS {
        return Err(EngineError::InvalidInput(format!(
            "PSF dimensions {width}x{height}x{depth} exceed max axis bound {MAX_PSF_AXIS}"
        )));
    }
    let total = width
        .checked_mul(height)
        .and_then(|n| n.checked_mul(depth))
        .filter(|&n| n > 0 && n <= MAX_PSF_VOXELS)
        .ok_or_else(|| {
            EngineError::InvalidInput(format!("invalid PSF dimensions {width}x{height}x{depth}"))
        })?;
    if !sigma_x.is_finite()
        || !sigma_y.is_finite()
        || !sigma_z.is_finite()
        || sigma_x <= 0.0
        || sigma_y <= 0.0
        || sigma_z <= 0.0
    {
        return Err(EngineError::InvalidInput(
            "Gaussian PSF sigmas must be finite and > 0".into(),
        ));
    }

    let cx = (width / 2) as f64;
    let cy = (height / 2) as f64;
    let cz = (depth / 2) as f64;
    let inv_2sx2 = 1.0 / (2.0 * sigma_x * sigma_x);
    let inv_2sy2 = 1.0 / (2.0 * sigma_y * sigma_y);
    let inv_2sz2 = 1.0 / (2.0 * sigma_z * sigma_z);

    let mut psf = vec![0.0_f64; total];
    let mut sum = NeumaierSum::new();
    let slice_stride = width * height;
    for z in 0..depth {
        let dz = (z as f64) - cz;
        let ez = if depth > 1 { dz * dz * inv_2sz2 } else { 0.0 };
        for y in 0..height {
            let dy = (y as f64) - cy;
            let ey = if height > 1 { dy * dy * inv_2sy2 } else { 0.0 };
            let row = z * slice_stride + y * width;
            for x in 0..width {
                let dx = (x as f64) - cx;
                let ex = if width > 1 { dx * dx * inv_2sx2 } else { 0.0 };
                let val = det_exp(-(ex + ey + ez));
                psf[row + x] = val;
                sum.add(val);
            }
        }
    }

    let total_sum = sum.total();
    if total_sum <= 0.0 || !total_sum.is_finite() {
        return Err(EngineError::NumericalError(
            "Gaussian PSF sum collapsed to zero".into(),
        ));
    }
    let inv = 1.0 / total_sum;
    for v in &mut psf {
        *v *= inv;
    }
    Ok(psf)
}

/// Cancellation-free evaluation of `sqrt(n^2 - s^2) - n = -s^2 / (sqrt(n^2 - s^2) + n)`.
#[inline]
fn opd_slab_delta(n: f64, s2: f64) -> f64 {
    let rad = (n * n - s2).max(0.0);
    -s2 / (det_sqrt(rad) + n)
}

/// Generate a unit-sum 3D optical PSF using the Gibson–Lanni (1991) scalar diffraction integral:
///
/// `PSF(r, dz) = | integral_0^{rho_max} J_0(k0 * NA * r * rho) * exp(i * k0 * OPD(rho, dz)) * T(rho) * rho d rho |^2`
///
/// Uses exact cancellation-free OPD centered at paraxial focus and `libm::j0` for 0-bit
/// native <-> WASM determinism.
pub fn generate_gibson_lanni_psf_3d(params: &GibsonLanniPsfParams) -> EngineResult<Vec<f64>> {
    let w = params.size_x;
    let h = params.size_y;
    let d = params.size_z;
    if w > MAX_PSF_AXIS || h > MAX_PSF_AXIS || d > MAX_PSF_AXIS {
        return Err(EngineError::InvalidInput(format!(
            "Gibson-Lanni PSF dimensions {w}x{h}x{d} exceed max axis bound {MAX_PSF_AXIS}"
        )));
    }
    let total = w
        .checked_mul(h)
        .and_then(|n| n.checked_mul(d))
        .filter(|&n| n > 0 && n <= MAX_PSF_VOXELS)
        .ok_or_else(|| {
            EngineError::InvalidInput(format!("invalid Gibson-Lanni PSF dimensions {w}x{h}x{d}"))
        })?;

    let positive_checks = [
        ("na", params.na),
        ("wavelength_nm", params.wavelength_nm),
        ("ni", params.ni),
        ("ni0", params.ni0),
        ("ns", params.ns),
        ("ng", params.ng),
        ("ng0", params.ng0),
        ("dx_um", params.dx_um),
        ("dy_um", params.dy_um),
        ("dz_um", params.dz_um),
    ];
    for (name, val) in positive_checks {
        if !val.is_finite() || val <= 0.0 {
            return Err(EngineError::InvalidInput(format!(
                "Gibson-Lanni parameter `{name}` must be finite and > 0 (got {val})"
            )));
        }
    }
    let nonneg_checks = [
        ("tg_um", params.tg_um),
        ("tg0_um", params.tg0_um),
        ("ti0_um", params.ti0_um),
        ("particle_depth_um", params.particle_depth_um),
    ];
    for (name, val) in nonneg_checks {
        if !val.is_finite() || val < 0.0 {
            return Err(EngineError::InvalidInput(format!(
                "Gibson-Lanni parameter `{name}` must be finite and >= 0 (got {val})"
            )));
        }
    }

    let lambda_um = params.wavelength_nm * 1e-3;
    let k0 = TAU / lambda_um;
    let na = params.na;
    let m = params.num_pupil_samples.clamp(16, 512);

    // Propagating pupil limit across immersion and coverslip media (blocks TIR rays cleanly).
    let max_n_prop = params.ni.min(params.ni0).min(params.ng).min(params.ng0);
    let rho_max = (max_n_prop / na).min(1.0);
    if rho_max <= 0.0 {
        return Err(EngineError::InvalidInput(
            "effective Gibson-Lanni pupil radius <= 0".into(),
        ));
    }

    let d_rho = rho_max / (m as f64);
    let mut rhos = Vec::with_capacity(m);
    let mut base_weights = Vec::with_capacity(m);
    let mut static_opd = Vec::with_capacity(m);
    let mut defocus_slope = Vec::with_capacity(m);

    // Paraxial focal immersion thickness so PSF peak is centered at delta_z = 0
    let ti_focus = params.ni
        * (params.ti0_um / params.ni0
            - params.particle_depth_um / params.ns
            - params.tg_um / params.ng
            + params.tg0_um / params.ng0);

    for j in 0..m {
        let rho = ((j as f64) + 0.5) * d_rho;
        let s = na * rho;
        let s2 = s * s;

        // Evanescent attenuation for supercritical specimen rays (NA * rho > ns) at depth zp > 0
        let (spec_opd, atten) = if s < params.ns {
            (
                params.particle_depth_um * opd_slab_delta(params.ns, s2),
                1.0,
            )
        } else {
            let decay = if params.particle_depth_um > 0.0 {
                det_exp(
                    -k0 * params.particle_depth_um
                        * det_sqrt((s2 - params.ns * params.ns).max(0.0)),
                )
            } else {
                1.0
            };
            (-params.particle_depth_um * params.ns, decay)
        };

        let glass_opd = params.tg_um * opd_slab_delta(params.ng, s2)
            - params.tg0_um * opd_slab_delta(params.ng0, s2);
        let imm_slope = opd_slab_delta(params.ni, s2);
        let imm_static = ti_focus * imm_slope - params.ti0_um * opd_slab_delta(params.ni0, s2);

        rhos.push(rho);
        base_weights.push(rho * d_rho * atten);
        static_opd.push(spec_opd + glass_opd + imm_static);
        defocus_slope.push(imm_slope);
    }

    let cx = (w / 2) as isize;
    let cy = (h / 2) as isize;
    let cz = (d / 2) as isize;

    // Deduplicate physical radii across the XY grid (exploits 4x/8x symmetry in O(WH log WH)).
    let mut radius_map: BTreeMap<u64, usize> = BTreeMap::new();
    let mut unique_radii: Vec<f64> = Vec::new();
    let mut xy_to_r_idx = vec![0usize; w * h];
    for y in 0..h {
        let dy = ((y as isize - cy) as f64) * params.dy_um;
        for x in 0..w {
            let dx = ((x as isize - cx) as f64) * params.dx_um;
            let r = det_sqrt(dx * dx + dy * dy);
            let key = r.to_bits();
            let r_idx = *radius_map.entry(key).or_insert_with(|| {
                let pos = unique_radii.len();
                unique_radii.push(r);
                pos
            });
            xy_to_r_idx[y * w + x] = r_idx;
        }
    }

    // Precompute weighted J0 table: j0_table[r_idx * m + j] = J0(k0 * NA * r * rho_j) * w_j
    let n_r = unique_radii.len();
    let mut j0_table = vec![0.0_f64; n_r * m];
    for (r_idx, &r) in unique_radii.iter().enumerate() {
        let k_na_r = k0 * na * r;
        let row = r_idx * m;
        for j in 0..m {
            j0_table[row + j] = libm::j0(k_na_r * rhos[j]) * base_weights[j];
        }
    }

    let mut psf = vec![0.0_f64; total];
    let mut sum = NeumaierSum::new();
    let mut cos_phi = vec![0.0_f64; m];
    let mut sin_phi = vec![0.0_f64; m];
    let mut r_intensity = vec![0.0_f64; n_r];
    let slice_stride = w * h;

    for z in 0..d {
        let dz = ((z as isize - cz) as f64) * params.dz_um;
        for j in 0..m {
            let phi = k0 * (static_opd[j] + dz * defocus_slope[j]);
            cos_phi[j] = det_cos(phi);
            sin_phi[j] = det_sin(phi);
        }
        for (r_idx, slot) in r_intensity.iter_mut().enumerate().take(n_r) {
            let row = r_idx * m;
            let mut acc_re = 0.0_f64;
            let mut acc_im = 0.0_f64;
            for j in 0..m {
                let wj = j0_table[row + j];
                acc_re += wj * cos_phi[j];
                acc_im += wj * sin_phi[j];
            }
            *slot = acc_re * acc_re + acc_im * acc_im;
        }
        let z_base = z * slice_stride;
        for xy in 0..slice_stride {
            let val = r_intensity[xy_to_r_idx[xy]];
            psf[z_base + xy] = val;
            sum.add(val);
        }
    }

    let total_sum = sum.total();
    if total_sum <= 0.0 || !total_sum.is_finite() {
        return Err(EngineError::NumericalError(
            "Gibson-Lanni PSF integral collapsed to zero".into(),
        ));
    }
    let inv = 1.0 / total_sum;
    for v in &mut psf {
        *v *= inv;
    }
    Ok(psf)
}

// ---------------------------------------------------------------------------
// 3. FFT Convolution Helpers (2D & 3D)
// ---------------------------------------------------------------------------

/// Boundary extension mode for FFT convolution and Richardson–Lucy deconvolution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BoundaryMode {
    /// Mirror reflection padding into next power-of-two FFT grid (zero wraparound, flat-field exact).
    #[default]
    Reflective,
    /// Mirror reflection across the PSF halo + smooth cosine taper at the outer FFT wrap seam.
    ReflectiveTaper,
    /// Zero padding into next power-of-two FFT grid.
    ZeroPad,
    /// Direct periodic circular convolution on the original dimensions (uses Bluestein if non-pow2).
    Periodic,
}

#[inline]
fn reflect_index(idx: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let n = len as isize;
    let period = 2 * n;
    let mut m = idx.rem_euclid(period);
    if m >= n {
        m = period - 1 - m;
    }
    m as usize
}

fn compute_pad_axis(
    len: usize,
    psf_len: usize,
    boundary: BoundaryMode,
    require_even: bool,
) -> EngineResult<(usize, usize, usize)> {
    if psf_len > MAX_PSF_AXIS {
        return Err(EngineError::InvalidInput(format!(
            "PSF axis length {psf_len} exceeds maximum bound {MAX_PSF_AXIS}"
        )));
    }
    if len <= 1 || psf_len <= 1 || boundary == BoundaryMode::Periodic {
        return Ok((len, 0, 0));
    }
    let r = psf_len / 2;
    let padded = len
        .checked_add(2 * r)
        .and_then(|min_len| next_smooth_235(min_len, require_even))
        .ok_or_else(|| EngineError::InvalidInput("padded FFT axis overflows usize".into()))?;
    let offset = (padded - len) / 2;
    Ok((padded, offset, r))
}

struct PadLayout3d {
    dims: [usize; 3],
    padded: [usize; 3],
    offset: [usize; 3],
    radius: [usize; 3],
}

impl PadLayout3d {
    fn try_new(
        dims: [usize; 3],
        psf_dims: [usize; 3],
        boundary: BoundaryMode,
    ) -> EngineResult<Self> {
        let (pw, off_x, rx) = compute_pad_axis(dims[0], psf_dims[0], boundary, true)?;
        let (ph, off_y, ry) = compute_pad_axis(dims[1], psf_dims[1], boundary, false)?;
        let (pd, off_z, rz) = compute_pad_axis(dims[2], psf_dims[2], boundary, false)?;
        let n_pad = pw
            .checked_mul(ph)
            .and_then(|v| v.checked_mul(pd))
            .ok_or_else(|| {
                EngineError::InvalidInput("padded 3D FFT volume overflows usize".into())
            })?;
        if n_pad > MAX_FFT_VOXELS {
            return Err(EngineError::InvalidInput(format!(
                "padded 3D FFT volume {pw}x{ph}x{pd} ({n_pad} voxels) exceeds OOM guard {MAX_FFT_VOXELS}"
            )));
        }
        Ok(Self {
            dims,
            padded: [pw, ph, pd],
            offset: [off_x, off_y, off_z],
            radius: [rx, ry, rz],
        })
    }
}

fn fill_padded_volume(src: &[f64], layout: &PadLayout3d, boundary: BoundaryMode) -> Vec<f64> {
    let [w, h, d] = layout.dims;
    let [pw, ph, pd] = layout.padded;
    let [off_x, off_y, off_z] = layout.offset;
    let [rx, ry, rz] = layout.radius;
    let n_pad = pw * ph * pd;
    let mut dst = vec![0.0_f64; n_pad];
    let src_stride = w * h;
    let dst_stride = pw * ph;

    // Border mean used as far-field target for ReflectiveTaper
    let border_mean = if boundary == BoundaryMode::ReflectiveTaper {
        let mut s = NeumaierSum::new();
        let mut cnt = 0usize;
        for z in 0..d {
            for y in 0..h {
                for x in 0..w {
                    if x == 0
                        || x + 1 == w
                        || y == 0
                        || y + 1 == h
                        || (d > 1 && (z == 0 || z + 1 == d))
                    {
                        s.add(src[z * src_stride + y * w + x]);
                        cnt += 1;
                    }
                }
            }
        }
        if cnt > 0 {
            s.total() / (cnt as f64)
        } else {
            0.0
        }
    } else {
        0.0
    };

    let taper_axis = |p: usize, off: usize, len: usize, p_len: usize, r: usize| -> f64 {
        if boundary != BoundaryMode::ReflectiveTaper || p_len <= len {
            return 1.0;
        }
        let inner_lo = off.saturating_sub(r);
        let inner_hi = (off + len + r).min(p_len);
        if p < inner_lo && inner_lo > 0 {
            let t = (p as f64) / (inner_lo as f64);
            0.5 * (1.0 - det_cos(PI * t))
        } else if p >= inner_hi && p_len > inner_hi {
            let dist = (p_len - 1 - p) as f64;
            let span = (p_len - inner_hi) as f64;
            0.5 * (1.0 - det_cos(PI * (dist / span)))
        } else {
            1.0
        }
    };

    for pz in 0..pd {
        let tz = taper_axis(pz, off_z, d, pd, rz);
        let sz_signed = (pz as isize) - (off_z as isize);
        let z_in = sz_signed >= 0 && (sz_signed as usize) < d;
        let sz = reflect_index(sz_signed, d);
        for py in 0..ph {
            let ty = taper_axis(py, off_y, h, ph, ry);
            let sy_signed = (py as isize) - (off_y as isize);
            let y_in = sy_signed >= 0 && (sy_signed as usize) < h;
            let sy = reflect_index(sy_signed, h);
            let dst_row = pz * dst_stride + py * pw;
            for px in 0..pw {
                let sx_signed = (px as isize) - (off_x as isize);
                let x_in = sx_signed >= 0 && (sx_signed as usize) < w;
                let val = if x_in && y_in && z_in {
                    src[(sz_signed as usize) * src_stride
                        + (sy_signed as usize) * w
                        + (sx_signed as usize)]
                } else {
                    match boundary {
                        BoundaryMode::ZeroPad => 0.0,
                        BoundaryMode::Periodic => {
                            let wx = sx_signed.rem_euclid(w as isize) as usize;
                            let wy = sy_signed.rem_euclid(h as isize) as usize;
                            let wz = sz_signed.rem_euclid(d as isize) as usize;
                            src[wz * src_stride + wy * w + wx]
                        }
                        BoundaryMode::Reflective => {
                            let sx = reflect_index(sx_signed, w);
                            src[sz * src_stride + sy * w + sx]
                        }
                        BoundaryMode::ReflectiveTaper => {
                            let sx = reflect_index(sx_signed, w);
                            let tx = taper_axis(px, off_x, w, pw, rx);
                            let raw = src[sz * src_stride + sy * w + sx];
                            let w_taper = tx * ty * tz;
                            border_mean + w_taper * (raw - border_mean)
                        }
                    }
                };
                dst[dst_row + px] = val;
            }
        }
    }
    dst
}

/// When a 3D PSF (`psf_d > 1`) is applied to a single-slice 2D volume (`depth == 1`),
/// extract and renormalize the central focal slice (`kz = psf_d / 2`) so out-of-focus Z-planes
/// do not wrap into slice 0 via periodic Z-folding.
fn effective_psf_for_depth<'a>(
    psf: &'a [f64],
    psf_w: usize,
    psf_h: usize,
    psf_d: usize,
    depth: usize,
) -> EngineResult<(Cow<'a, [f64]>, usize)> {
    if psf_w > MAX_PSF_AXIS || psf_h > MAX_PSF_AXIS || psf_d > MAX_PSF_AXIS {
        return Err(EngineError::InvalidInput(format!(
            "PSF dimensions {psf_w}x{psf_h}x{psf_d} exceed max axis bound {MAX_PSF_AXIS}"
        )));
    }
    let expected = psf_w
        .checked_mul(psf_h)
        .and_then(|n| n.checked_mul(psf_d))
        .filter(|&n| n > 0 && n <= MAX_PSF_VOXELS)
        .ok_or_else(|| EngineError::InvalidInput("invalid PSF dimensions".into()))?;
    if psf.len() != expected {
        return Err(EngineError::DimensionMismatch {
            expected: format!("{psf_w}x{psf_h}x{psf_d} ({expected})"),
            actual: psf.len().to_string(),
        });
    }
    if depth == 1 && psf_d > 1 {
        for &v in psf {
            if !v.is_finite() || v < 0.0 {
                return Err(EngineError::InvalidInput(
                    "PSF must contain only finite non-negative values".into(),
                ));
            }
        }
        let slice_len = psf_w * psf_h;
        let kz = psf_d / 2;
        let central = &psf[kz * slice_len..(kz + 1) * slice_len];
        let mut sum = NeumaierSum::new();
        for &v in central {
            sum.add(v);
        }
        let total = sum.total();
        if total <= 0.0 || !total.is_finite() {
            return Err(EngineError::InvalidInput(
                "central focal slice of 3D PSF has zero energy".into(),
            ));
        }
        let inv = 1.0 / total;
        let renorm: Vec<f64> = central.iter().map(|&v| v * inv).collect();
        Ok((Cow::Owned(renorm), 1))
    } else {
        Ok((Cow::Borrowed(psf), psf_d))
    }
}

fn build_otf_3d_r2c(
    psf: &[f64],
    psf_dims: [usize; 3],
    padded_dims: [usize; 3],
    ws: &mut R2cFft3dWorkspace,
) -> EngineResult<(Vec<f64>, Vec<f64>)> {
    let [kw, kh, kd] = psf_dims;
    let [pw, ph, pd] = padded_dims;
    let expected = kw
        .checked_mul(kh)
        .and_then(|n| n.checked_mul(kd))
        .filter(|&n| n > 0)
        .ok_or_else(|| EngineError::InvalidInput("invalid PSF dimensions".into()))?;
    if psf.len() != expected {
        return Err(EngineError::DimensionMismatch {
            expected: format!("{kw}x{kh}x{kd} ({expected})"),
            actual: psf.len().to_string(),
        });
    }

    let mut sum = NeumaierSum::new();
    for &v in psf {
        if !v.is_finite() || v < 0.0 {
            return Err(EngineError::InvalidInput(
                "PSF must contain only finite non-negative values".into(),
            ));
        }
        sum.add(v);
    }
    let psf_sum = sum.total();
    if psf_sum <= 0.0 || !psf_sum.is_finite() {
        return Err(EngineError::InvalidInput(
            "PSF sum must be strictly positive".into(),
        ));
    }
    let inv_sum = 1.0 / psf_sum;

    let n_pad = pw * ph * pd;
    let mut psf_pad = vec![0.0_f64; n_pad];
    let cx = (kw / 2) as isize;
    let cy = (kh / 2) as isize;
    let cz = (kd / 2) as isize;
    let psf_stride = kw * kh;
    let pad_stride = pw * ph;

    for kz in 0..kd {
        let wz = (kz as isize - cz).rem_euclid(pd as isize) as usize;
        for ky in 0..kh {
            let wy = (ky as isize - cy).rem_euclid(ph as isize) as usize;
            let psf_row = kz * psf_stride + ky * kw;
            let dst_row = wz * pad_stride + wy * pw;
            for kx in 0..kw {
                let wx = (kx as isize - cx).rem_euclid(pw as isize) as usize;
                psf_pad[dst_row + wx] += psf[psf_row + kx] * inv_sum;
            }
        }
    }

    let n_freq = ws.freq_len();
    let mut otf_re = vec![0.0_f64; n_freq];
    let mut otf_im = vec![0.0_f64; n_freq];
    ws.forward_r2c(&psf_pad, &mut otf_re, &mut otf_im);
    Ok((otf_re, otf_im))
}

/// Deterministic 2D FFT linear convolution with zero-shift PSF centering.
pub fn convolve_2d_fft(
    image: &[f64],
    width: usize,
    height: usize,
    psf: &[f64],
    psf_w: usize,
    psf_h: usize,
    boundary: BoundaryMode,
) -> EngineResult<Vec<f64>> {
    convolve_3d_fft(image, width, height, 1, psf, psf_w, psf_h, 1, boundary)
}

/// Deterministic 3D FFT linear convolution with zero-shift PSF centering.
#[allow(clippy::too_many_arguments)]
pub fn convolve_3d_fft(
    volume: &[f64],
    width: usize,
    height: usize,
    depth: usize,
    psf: &[f64],
    psf_w: usize,
    psf_h: usize,
    psf_d: usize,
    boundary: BoundaryMode,
) -> EngineResult<Vec<f64>> {
    let n = width
        .checked_mul(height)
        .and_then(|v| v.checked_mul(depth))
        .filter(|&v| v > 0)
        .ok_or_else(|| {
            EngineError::InvalidInput(format!(
                "invalid volume dimensions {width}x{height}x{depth}"
            ))
        })?;
    if volume.len() != n {
        return Err(EngineError::DimensionMismatch {
            expected: format!("{width}x{height}x{depth} ({n})"),
            actual: volume.len().to_string(),
        });
    }
    if !volume.iter().any(|v| v.is_finite()) {
        return Err(EngineError::InvalidInput(
            "convolve_3d_fft: input volume contains no finite values".into(),
        ));
    }

    let (eff_psf, eff_psf_d) = effective_psf_for_depth(psf, psf_w, psf_h, psf_d, depth)?;
    let sanitized: Vec<f64> = volume
        .iter()
        .map(|&v| if v.is_finite() { v } else { 0.0 })
        .collect();
    let layout = PadLayout3d::try_new([width, height, depth], [psf_w, psf_h, eff_psf_d], boundary)?;
    let [pw, ph, pd] = layout.padded;
    let [off_x, off_y, off_z] = layout.offset;

    let mut ws = R2cFft3dWorkspace::new(pw, ph, pd);
    let (otf_re, otf_im) =
        build_otf_3d_r2c(&eff_psf, [psf_w, psf_h, eff_psf_d], layout.padded, &mut ws)?;

    let mut real_buf = fill_padded_volume(&sanitized, &layout, boundary);
    let n_freq = ws.freq_len();
    let mut freq_re = vec![0.0_f64; n_freq];
    let mut freq_im = vec![0.0_f64; n_freq];
    ws.forward_r2c(&real_buf, &mut freq_re, &mut freq_im);
    for i in 0..n_freq {
        let tr = freq_re[i] * otf_re[i] - freq_im[i] * otf_im[i];
        let ti = freq_re[i] * otf_im[i] + freq_im[i] * otf_re[i];
        freq_re[i] = tr;
        freq_im[i] = ti;
    }
    ws.inverse_c2r(&mut freq_re, &mut freq_im, &mut real_buf);

    let mut out = vec![0.0_f64; n];
    let dst_stride = width * height;
    let pad_stride = pw * ph;
    for z in 0..depth {
        for y in 0..height {
            let src_row = (z + off_z) * pad_stride + (y + off_y) * pw + off_x;
            let dst_row = z * dst_stride + y * width;
            out[dst_row..dst_row + width].copy_from_slice(&real_buf[src_row..src_row + width]);
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// 4. Total Variation (TV) Divergence & Iterative Richardson–Lucy 2D/3D
// ---------------------------------------------------------------------------

struct TvWorkspace {
    px: Vec<f64>,
    py: Vec<f64>,
    pz: Vec<f64>,
    div: Vec<f64>,
}

impl TvWorkspace {
    fn new(n: usize) -> Self {
        Self {
            px: vec![0.0_f64; n],
            py: vec![0.0_f64; n],
            pz: vec![0.0_f64; n],
            div: vec![0.0_f64; n],
        }
    }
}

/// Compute normalized Total Variation divergence `div(grad(x) / sqrt(|grad(x)|^2 + eps^2))`
/// with zero-flux Neumann boundary conditions, physical voxel spacing weights, and zero allocations.
fn compute_tv_divergence_3d(
    x: &[f64],
    w: usize,
    h: usize,
    d: usize,
    voxel_size_um: [f64; 3],
    tv_eps: f64,
    tv: &mut TvWorkspace,
) {
    let slice_stride = w * h;
    let min_v = voxel_size_um[0]
        .min(voxel_size_um[1])
        .min(if d > 1 {
            voxel_size_um[2]
        } else {
            voxel_size_um[0]
        })
        .max(1e-9);
    let inv_dx = min_v / voxel_size_um[0].max(1e-9);
    let inv_dy = min_v / voxel_size_um[1].max(1e-9);
    let inv_dz = if d > 1 {
        min_v / voxel_size_um[2].max(1e-9)
    } else {
        0.0
    };
    let eps2 = tv_eps * tv_eps;

    let compute_grad_slice = |z: usize, px_s: &mut [f64], py_s: &mut [f64], pz_s: &mut [f64]| {
        let z_base = z * slice_stride;
        for y in 0..h {
            let row = y * w;
            let g_row = z_base + row;
            for xi in 0..w {
                let l_idx = row + xi;
                let idx = g_row + xi;
                let cur = x[idx];
                let gx = if xi + 1 < w {
                    (x[idx + 1] - cur) * inv_dx
                } else {
                    0.0
                };
                let gy = if y + 1 < h {
                    (x[idx + w] - cur) * inv_dy
                } else {
                    0.0
                };
                let gz = if z + 1 < d {
                    (x[idx + slice_stride] - cur) * inv_dz
                } else {
                    0.0
                };
                let norm = det_sqrt(gx * gx + gy * gy + gz * gz + eps2);
                px_s[l_idx] = gx / norm;
                py_s[l_idx] = gy / norm;
                pz_s[l_idx] = gz / norm;
            }
        }
    };

    #[cfg(not(target_arch = "wasm32"))]
    let workers = worker_count_for_voxels(w * h * d);

    #[cfg(not(target_arch = "wasm32"))]
    if workers > 1 && d > 1 {
        let z_per_w = d.div_ceil(workers);
        let chunk_elems = z_per_w * slice_stride;
        std::thread::scope(|scope| {
            for (ci, ((px_ch, py_ch), pz_ch)) in tv
                .px
                .chunks_mut(chunk_elems)
                .zip(tv.py.chunks_mut(chunk_elems))
                .zip(tv.pz.chunks_mut(chunk_elems))
                .enumerate()
            {
                let z0 = ci * z_per_w;
                scope.spawn(move || {
                    for (dz, ((px_s, py_s), pz_s)) in px_ch
                        .chunks_exact_mut(slice_stride)
                        .zip(py_ch.chunks_exact_mut(slice_stride))
                        .zip(pz_ch.chunks_exact_mut(slice_stride))
                        .enumerate()
                    {
                        compute_grad_slice(z0 + dz, px_s, py_s, pz_s);
                    }
                });
            }
        });
    } else {
        for z in 0..d {
            let z0 = z * slice_stride;
            compute_grad_slice(
                z,
                &mut tv.px[z0..z0 + slice_stride],
                &mut tv.py[z0..z0 + slice_stride],
                &mut tv.pz[z0..z0 + slice_stride],
            );
        }
    }
    #[cfg(target_arch = "wasm32")]
    for z in 0..d {
        let z0 = z * slice_stride;
        compute_grad_slice(
            z,
            &mut tv.px[z0..z0 + slice_stride],
            &mut tv.py[z0..z0 + slice_stride],
            &mut tv.pz[z0..z0 + slice_stride],
        );
    }

    let px = &tv.px[..];
    let py = &tv.py[..];
    let pz = &tv.pz[..];
    let compute_div_slice = |z: usize, div_s: &mut [f64]| {
        let z_base = z * slice_stride;
        for y in 0..h {
            let row = y * w;
            let g_row = z_base + row;
            for xi in 0..w {
                let l_idx = row + xi;
                let idx = g_row + xi;
                let dx_term = if xi == 0 {
                    px[idx]
                } else if xi + 1 == w {
                    -px[idx - 1]
                } else {
                    px[idx] - px[idx - 1]
                };
                let dy_term = if y == 0 {
                    py[idx]
                } else if y + 1 == h {
                    -py[idx - w]
                } else {
                    py[idx] - py[idx - w]
                };
                let dz_term = if d <= 1 {
                    0.0
                } else if z == 0 {
                    pz[idx]
                } else if z + 1 == d {
                    -pz[idx - slice_stride]
                } else {
                    pz[idx] - pz[idx - slice_stride]
                };
                div_s[l_idx] = dx_term * inv_dx + dy_term * inv_dy + dz_term * inv_dz;
            }
        }
    };

    #[cfg(not(target_arch = "wasm32"))]
    if workers > 1 && d > 1 {
        let z_per_w = d.div_ceil(workers);
        let chunk_elems = z_per_w * slice_stride;
        std::thread::scope(|scope| {
            for (ci, div_ch) in tv.div.chunks_mut(chunk_elems).enumerate() {
                let z0 = ci * z_per_w;
                scope.spawn(move || {
                    for (dz, div_s) in div_ch.chunks_exact_mut(slice_stride).enumerate() {
                        compute_div_slice(z0 + dz, div_s);
                    }
                });
            }
        });
    } else {
        for z in 0..d {
            let z0 = z * slice_stride;
            compute_div_slice(z, &mut tv.div[z0..z0 + slice_stride]);
        }
    }
    #[cfg(target_arch = "wasm32")]
    for z in 0..d {
        let z0 = z * slice_stride;
        compute_div_slice(z, &mut tv.div[z0..z0 + slice_stride]);
    }
}

/// Parameters controlling 2D / 3D Richardson–Lucy deconvolution.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeconvParams {
    /// Number of Richardson–Lucy iterations (default `20`).
    #[serde(default = "default_iterations")]
    pub iterations: usize,
    /// Total Variation regularization weight (`0.0` disables TV; typical `0.001..0.02`).
    #[serde(default)]
    pub tv_lambda: f64,
    /// Smoothing floor inside the TV gradient magnitude `sqrt(|grad x|^2 + tv_eps^2)`.
    #[serde(default = "default_tv_eps")]
    pub tv_eps: f64,
    /// Denominator stabilization floor for `y / max(H x, epsilon)`.
    #[serde(default = "default_deconv_eps")]
    pub epsilon: f64,
    /// Boundary extension mode (default `Reflective`).
    #[serde(default)]
    pub boundary: BoundaryMode,
    /// Physical voxel size `[dx_um, dy_um, dz_um]` used for anisotropic TV scaling.
    #[serde(default = "default_voxel_um")]
    pub voxel_size_um: [f64; 3],
    /// Optional early stopping tolerance on relative L2 iterate change (`0.0` = run all iterations).
    #[serde(default)]
    pub stop_rel_tol: f64,
}

fn default_iterations() -> usize {
    20
}
fn default_tv_eps() -> f64 {
    1e-6
}
fn default_deconv_eps() -> f64 {
    1e-12
}
fn default_voxel_um() -> [f64; 3] {
    [1.0, 1.0, 1.0]
}

impl Default for DeconvParams {
    fn default() -> Self {
        Self {
            iterations: default_iterations(),
            tv_lambda: 0.0,
            tv_eps: default_tv_eps(),
            epsilon: default_deconv_eps(),
            boundary: BoundaryMode::Reflective,
            voxel_size_um: default_voxel_um(),
            stop_rel_tol: 0.0,
        }
    }
}

/// Per-iteration convergence and sharpening diagnostics from Richardson–Lucy deconvolution.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeconvIterationMetric {
    pub iteration: usize,
    pub relative_change: f64,
    pub residual_l2: f64,
    pub peak_intensity: f64,
    pub flux_ratio: f64,
}

/// Complete output of 2D or 3D Richardson–Lucy deconvolution.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeconvResult {
    pub width: usize,
    pub height: usize,
    pub depth: usize,
    pub restored: Vec<f64>,
    pub iterations_run: usize,
    pub flux_input: f64,
    pub flux_output: f64,
    pub flux_relative_error: f64,
    pub initial_peak: f64,
    pub final_peak: f64,
    pub sharpening_ratio: f64,
    pub history: Vec<DeconvIterationMetric>,
}

/// 2D Richardson–Lucy deconvolution with optional TV regularization.
pub fn richardson_lucy_2d(
    image: &[f64],
    width: usize,
    height: usize,
    psf: &[f64],
    psf_w: usize,
    psf_h: usize,
    params: &DeconvParams,
) -> EngineResult<DeconvResult> {
    richardson_lucy_3d(image, width, height, 1, psf, psf_w, psf_h, 1, params)
}

/// 3D Richardson–Lucy deconvolution with optional Dey et al. (2006) Total Variation regularization,
/// strict non-negativity, reflective/taper boundary handling, and flux-conservation diagnostics.
#[allow(clippy::too_many_arguments)]
pub fn richardson_lucy_3d(
    volume: &[f64],
    width: usize,
    height: usize,
    depth: usize,
    psf: &[f64],
    psf_w: usize,
    psf_h: usize,
    psf_d: usize,
    params: &DeconvParams,
) -> EngineResult<DeconvResult> {
    let n = width
        .checked_mul(height)
        .and_then(|v| v.checked_mul(depth))
        .filter(|&v| v > 0)
        .ok_or_else(|| {
            EngineError::InvalidInput(format!(
                "invalid volume dimensions {width}x{height}x{depth}"
            ))
        })?;
    if volume.len() != n {
        return Err(EngineError::DimensionMismatch {
            expected: format!("{width}x{height}x{depth} ({n})"),
            actual: volume.len().to_string(),
        });
    }
    if !params.tv_lambda.is_finite() || params.tv_lambda < 0.0 {
        return Err(EngineError::InvalidInput(
            "tv_lambda must be finite and >= 0".into(),
        ));
    }
    if !params.tv_eps.is_finite() || params.tv_eps <= 0.0 {
        return Err(EngineError::InvalidInput(
            "tv_eps must be finite and > 0".into(),
        ));
    }
    if !params.epsilon.is_finite() || params.epsilon <= 0.0 {
        return Err(EngineError::InvalidInput(
            "epsilon must be finite and > 0".into(),
        ));
    }
    if params
        .voxel_size_um
        .iter()
        .any(|&v| !v.is_finite() || v <= 0.0)
    {
        return Err(EngineError::CalibrationError(
            "voxel_size_um entries must be finite and > 0".into(),
        ));
    }

    // Sanitize input: reject all-non-finite volumes; isolated non-finite and negative values are clamped to 0.
    let mut y_clean = vec![0.0_f64; n];
    let mut flux_in_acc = NeumaierSum::new();
    let mut initial_peak = 0.0_f64;
    let mut has_finite = false;
    for (dst, &src) in y_clean.iter_mut().zip(volume.iter()) {
        if src.is_finite() {
            has_finite = true;
            let v = if src > 0.0 { src } else { 0.0 };
            *dst = v;
            flux_in_acc.add(v);
            if v > initial_peak {
                initial_peak = v;
            }
        }
    }
    if !has_finite {
        return Err(EngineError::InvalidInput(
            "richardson_lucy_3d: input volume contains no finite values".into(),
        ));
    }
    let flux_input = flux_in_acc.total();

    // Validate PSF before potential early return on zero image so invalid PSFs are always caught.
    let (eff_psf, eff_psf_d) = effective_psf_for_depth(psf, psf_w, psf_h, psf_d, depth)?;
    let layout = PadLayout3d::try_new(
        [width, height, depth],
        [psf_w, psf_h, eff_psf_d],
        params.boundary,
    )?;
    let [pw, ph, pd] = layout.padded;
    let [off_x, off_y, off_z] = layout.offset;
    let mut ws = R2cFft3dWorkspace::new(pw, ph, pd);
    let (otf_re, otf_im) =
        build_otf_3d_r2c(&eff_psf, [psf_w, psf_h, eff_psf_d], layout.padded, &mut ws)?;

    if flux_input <= 0.0 || params.iterations == 0 {
        let final_peak = initial_peak;
        let sharpening_ratio = if initial_peak > 0.0 { 1.0 } else { 0.0 };
        return Ok(DeconvResult {
            width,
            height,
            depth,
            restored: y_clean,
            iterations_run: 0,
            flux_input,
            flux_output: flux_input,
            flux_relative_error: 0.0,
            initial_peak,
            final_peak,
            sharpening_ratio,
            history: Vec::new(),
        });
    }

    let n_pad = pw * ph * pd;
    let n_freq = ws.freq_len();
    let y_pad = fill_padded_volume(&y_clean, &layout, params.boundary);

    // Uniform positive initialization guarantees no voxel is multiplicatively locked at zero
    // and preserves total flux from iteration 0.
    let mut y_pad_sum = NeumaierSum::new();
    y_pad_sum.add_slice(&y_pad);
    let mean_init = (y_pad_sum.total() / (n_pad as f64)).max(params.epsilon);

    let mut x = vec![mean_init; n_pad];
    let mut x_next = vec![0.0_f64; n_pad];
    let mut freq_re = vec![0.0_f64; n_freq];
    let mut freq_im = vec![0.0_f64; n_freq];
    let mut tv_ws = if params.tv_lambda > 0.0 {
        Some(TvWorkspace::new(n_pad))
    } else {
        None
    };

    let mut history = Vec::with_capacity(params.iterations);
    let eps = params.epsilon;
    let use_tv = params.tv_lambda > 0.0;
    let roi_stride = width * height;
    let pad_stride = pw * ph;

    for iter in 1..=params.iterations {
        // 1. Forward projection: H * x (reuses `x_next` as real spatial scratch, zero per-iter allocs)
        ws.forward_r2c(&x, &mut freq_re, &mut freq_im);
        for i in 0..n_freq {
            let tr = freq_re[i] * otf_re[i] - freq_im[i] * otf_im[i];
            let ti = freq_re[i] * otf_im[i] + freq_im[i] * otf_re[i];
            freq_re[i] = tr;
            freq_im[i] = ti;
        }
        ws.inverse_c2r(&mut freq_re, &mut freq_im, &mut x_next);

        // Compute ROI residual L2 and overwrite `x_next` with ratio y / max(H * x, eps)
        let mut res_sq = NeumaierSum::new();
        for z in 0..depth {
            for y in 0..height {
                let p_row = (z + off_z) * pad_stride + (y + off_y) * pw + off_x;
                let r_row = z * roi_stride + y * width;
                for xi in 0..width {
                    let pred = x_next[p_row + xi].max(0.0);
                    let diff = pred - y_clean[r_row + xi];
                    res_sq.add(diff * diff);
                }
            }
        }
        let residual_l2 = det_sqrt(res_sq.total() / (n as f64));

        for i in 0..n_pad {
            let hx = x_next[i];
            let yi = y_pad[i];
            x_next[i] = if hx > eps {
                yi / hx
            } else if yi > 0.0 {
                yi / eps
            } else {
                0.0
            };
        }

        // 2. Adjoint back-projection: H^T * (y / (H * x)) using conj(OTF)
        ws.forward_r2c(&x_next, &mut freq_re, &mut freq_im);
        for i in 0..n_freq {
            // Multiply by conj(otf) = (otf_re, -otf_im)
            let tr = freq_re[i] * otf_re[i] + freq_im[i] * otf_im[i];
            let ti = freq_im[i] * otf_re[i] - freq_re[i] * otf_im[i];
            freq_re[i] = tr;
            freq_im[i] = ti;
        }
        ws.inverse_c2r(&mut freq_re, &mut freq_im, &mut x_next);

        // 3. Optional Total Variation denominator + 4. Multiplicative strictly non-negative update
        if let Some(ref mut tv) = tv_ws {
            compute_tv_divergence_3d(&x, pw, ph, pd, params.voxel_size_um, params.tv_eps, tv);
            let tv_div = &tv.div;
            let tv_lam = params.tv_lambda;
            for i in 0..n_pad {
                let corr = x_next[i].max(0.0);
                let denom = (1.0 - tv_lam * tv_div[i]).max(0.25);
                let updated = x[i] * (corr / denom);
                x_next[i] = if updated.is_finite() && updated > 0.0 {
                    updated
                } else {
                    0.0
                };
            }
        } else {
            for i in 0..n_pad {
                let corr = x_next[i].max(0.0);
                let updated = x[i] * corr;
                x_next[i] = if updated.is_finite() && updated > 0.0 {
                    updated
                } else {
                    0.0
                };
            }
        }

        // 5. ROI convergence, peak & flux metrics
        let mut diff_sq = NeumaierSum::new();
        let mut prev_sq = NeumaierSum::new();
        let mut cur_flux = NeumaierSum::new();
        let mut peak = 0.0_f64;
        for z in 0..depth {
            for y in 0..height {
                let p_row = (z + off_z) * pad_stride + (y + off_y) * pw + off_x;
                for xi in 0..width {
                    let old_v = x[p_row + xi];
                    let new_v = x_next[p_row + xi];
                    let d_v = new_v - old_v;
                    diff_sq.add(d_v * d_v);
                    prev_sq.add(old_v * old_v);
                    cur_flux.add(new_v);
                    if new_v > peak {
                        peak = new_v;
                    }
                }
            }
        }
        let relative_change = det_sqrt(diff_sq.total()) / (det_sqrt(prev_sq.total()) + 1e-15);
        let flux_ratio = cur_flux.total() / flux_input;

        history.push(DeconvIterationMetric {
            iteration: iter,
            relative_change,
            residual_l2,
            peak_intensity: peak,
            flux_ratio,
        });

        core::mem::swap(&mut x, &mut x_next);

        if params.stop_rel_tol > 0.0 && relative_change < params.stop_rel_tol {
            break;
        }
    }

    // Crop valid ROI
    let mut restored = vec![0.0_f64; n];
    let mut flux_out_acc = NeumaierSum::new();
    let mut final_peak = 0.0_f64;
    for z in 0..depth {
        for y in 0..height {
            let p_row = (z + off_z) * pad_stride + (y + off_y) * pw + off_x;
            let r_row = z * roi_stride + y * width;
            for xi in 0..width {
                let v = x[p_row + xi];
                restored[r_row + xi] = v;
                flux_out_acc.add(v);
                if v > final_peak {
                    final_peak = v;
                }
            }
        }
    }

    let mut flux_output = flux_out_acc.total();
    let mut flux_relative_error = det_fabs(flux_output - flux_input) / flux_input.max(1e-15);
    let iterations_run = history.len();

    // Preserve strict ROI photon flux conservation (< 1e-12) when boundary padding halos
    // or Dey-TV nonlinear denominator scaling introduce minor ROI-border flux exchange.
    if flux_output > 0.0
        && flux_input > 0.0
        && (params.boundary != BoundaryMode::Periodic || use_tv)
        && flux_relative_error > 1e-12
    {
        let scale = flux_input / flux_output;
        let mut renorm_acc = NeumaierSum::new();
        final_peak = 0.0;
        for v in &mut restored {
            *v *= scale;
            renorm_acc.add(*v);
            if *v > final_peak {
                final_peak = *v;
            }
        }
        flux_output = renorm_acc.total();
        flux_relative_error = det_fabs(flux_output - flux_input) / flux_input.max(1e-15);
    }

    let sharpening_ratio = if initial_peak > 0.0 {
        final_peak / initial_peak
    } else {
        0.0
    };

    Ok(DeconvResult {
        width,
        height,
        depth,
        restored,
        iterations_run,
        flux_input,
        flux_output,
        flux_relative_error,
        initial_peak,
        final_peak,
        sharpening_ratio,
        history,
    })
}

/// Generate PSF from `PsfSpec` and run 2D/3D Richardson–Lucy deconvolution.
pub fn deconvolve_with_psf_spec(
    volume: &[f64],
    width: usize,
    height: usize,
    depth: usize,
    psf_spec: &PsfSpec,
    params: &DeconvParams,
) -> EngineResult<DeconvResult> {
    match psf_spec {
        PsfSpec::Gaussian2d {
            size_x,
            size_y,
            sigma_x,
            sigma_y,
        } => {
            if depth != 1 {
                return Err(EngineError::InvalidInput(
                    "Gaussian2d PSF requires depth == 1".into(),
                ));
            }
            let psf = generate_gaussian_psf_2d(*size_x, *size_y, *sigma_x, *sigma_y)?;
            richardson_lucy_2d(volume, width, height, &psf, *size_x, *size_y, params)
        }
        PsfSpec::Gaussian3d {
            size_x,
            size_y,
            size_z,
            sigma_x,
            sigma_y,
            sigma_z,
        } => {
            let psf =
                generate_gaussian_psf_3d(*size_x, *size_y, *size_z, *sigma_x, *sigma_y, *sigma_z)?;
            richardson_lucy_3d(
                volume, width, height, depth, &psf, *size_x, *size_y, *size_z, params,
            )
        }
        PsfSpec::GibsonLanni3d(gl) => {
            let psf = generate_gibson_lanni_psf_3d(gl)?;
            richardson_lucy_3d(
                volume, width, height, depth, &psf, gl.size_x, gl.size_y, gl.size_z, params,
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn naive_dft_1d(re: &[f64], im: &[f64], inverse: bool) -> (Vec<f64>, Vec<f64>) {
        let n = re.len();
        let sign = if inverse { 1.0 } else { -1.0 };
        let scale = if inverse { 1.0 / (n as f64) } else { 1.0 };
        let mut out_re = vec![0.0; n];
        let mut out_im = vec![0.0; n];
        for k in 0..n {
            let mut ar = 0.0;
            let mut ai = 0.0;
            for j in 0..n {
                let ang = sign * TAU * ((k * j) as f64) / (n as f64);
                let c = det_cos(ang);
                let s = det_sin(ang);
                ar += re[j] * c - im[j] * s;
                ai += re[j] * s + im[j] * c;
            }
            out_re[k] = ar * scale;
            out_im[k] = ai * scale;
        }
        (out_re, out_im)
    }

    #[test]
    fn smooth_235_helpers_pick_exact_minimal_lengths() {
        assert!(is_smooth_235(1));
        assert!(is_smooth_235(25));
        assert!(is_smooth_235(36));
        assert!(is_smooth_235(400));
        assert!(is_smooth_235(432));
        assert!(!is_smooth_235(7));
        assert!(!is_smooth_235(14));
        assert_eq!(next_smooth_235(25, false), Some(25));
        assert_eq!(next_smooth_235(25, true), Some(30));
        assert_eq!(next_smooth_235(33, false), Some(36));
        assert_eq!(next_smooth_235(400, true), Some(400));
        assert_eq!(next_smooth_235(410, true), Some(432));
    }

    #[test]
    fn stockham_mixed_radix_matches_naive_dft_within_1e12() {
        for &n in &[
            2, 3, 4, 5, 6, 8, 9, 10, 12, 15, 16, 18, 24, 25, 30, 36, 45, 60,
        ] {
            let re0: Vec<f64> = (0..n).map(|i| det_sin(0.37 * (i as f64) + 0.2)).collect();
            let im0: Vec<f64> = (0..n).map(|i| det_cos(0.53 * (i as f64) - 0.1)).collect();
            let (ref_re, ref_im) = naive_dft_1d(&re0, &im0, false);

            let mut re = re0.clone();
            let mut im = im0.clone();
            fft_1d(&mut re, &mut im, false).unwrap();
            let mut max_err = 0.0_f64;
            for k in 0..n {
                max_err = max_err
                    .max((re[k] - ref_re[k]).abs())
                    .max((im[k] - ref_im[k]).abs());
            }
            assert!(
                max_err < 1e-12,
                "forward Stockham n={n} max_err={max_err:.3e}"
            );

            fft_1d(&mut re, &mut im, true).unwrap();
            let mut rt_err = 0.0_f64;
            for k in 0..n {
                rt_err = rt_err
                    .max((re[k] - re0[k]).abs())
                    .max((im[k] - im0[k]).abs());
            }
            assert!(
                rt_err < 1e-12,
                "roundtrip Stockham n={n} rt_err={rt_err:.3e}"
            );
        }
    }

    #[test]
    fn real_fft_r2c_c2r_matches_complex_fft_within_1e12() {
        for &n in &[1, 2, 3, 4, 5, 6, 10, 12, 15, 18, 24, 25, 30, 36, 60, 72] {
            let real_in: Vec<f64> = (0..n)
                .map(|i| 1.5 + det_sin(0.29 * (i as f64) + 0.4) + 0.3 * det_cos(0.71 * (i as f64)))
                .collect();
            let mut ref_re = real_in.clone();
            let mut ref_im = vec![0.0_f64; n];
            fft_1d(&mut ref_re, &mut ref_im, false).unwrap();

            let plan = RealFft1dPlan::new(n);
            let half = plan.half_len;
            let mut out_re = vec![0.0_f64; half];
            let mut out_im = vec![0.0_f64; half];
            let mut z_re = vec![0.0_f64; plan.buf_len()];
            let mut z_im = vec![0.0_f64; plan.buf_len()];
            let mut s_re = vec![0.0_f64; plan.scratch_len()];
            let mut s_im = vec![0.0_f64; plan.scratch_len()];

            plan.forward_r2c(
                &real_in,
                &mut out_re,
                &mut out_im,
                &mut z_re,
                &mut z_im,
                &mut s_re,
                &mut s_im,
            );
            let mut max_err = 0.0_f64;
            for k in 0..half {
                max_err = max_err
                    .max((out_re[k] - ref_re[k]).abs())
                    .max((out_im[k] - ref_im[k]).abs());
            }
            assert!(max_err < 1e-12, "r2c n={n} max_err={max_err:.3e}");

            let mut recovered = vec![0.0_f64; n];
            plan.inverse_c2r(
                &out_re,
                &out_im,
                &mut recovered,
                &mut z_re,
                &mut z_im,
                &mut s_re,
                &mut s_im,
            );
            let mut rt_err = 0.0_f64;
            for i in 0..n {
                rt_err = rt_err.max((recovered[i] - real_in[i]).abs());
            }
            assert!(rt_err < 1e-12, "c2r n={n} rt_err={rt_err:.3e}");
        }
    }

    #[test]
    fn thread_cap_override_is_honored_by_worker_count() {
        let prev = get_deconv_max_threads();
        set_deconv_max_threads(Some(1));
        assert_eq!(get_deconv_max_threads(), Some(1));
        #[cfg(not(target_arch = "wasm32"))]
        assert_eq!(worker_count_for_voxels(4_000_000), 1);

        set_deconv_max_threads(Some(4));
        assert_eq!(get_deconv_max_threads(), Some(4));
        #[cfg(not(target_arch = "wasm32"))]
        assert_eq!(worker_count_for_voxels(4_000_000), 4);

        set_deconv_max_threads(prev);
    }
}
