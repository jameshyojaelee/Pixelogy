//! Exact 8/16-bit and `f32` histograms, auto-contrast percentile bounds,
//! linear LUT mapping, and HiLo detector saturation detection (catching 8/12/14/16-bit
//! ceilings, left-shifted camera ceilings, and flat-top plateau saturation).

use std::cmp::Ordering;
use std::collections::VecDeque;

use pixelogy_codecs::types::PixelBuffer;
use serde::{Deserialize, Serialize};

use crate::math::{
    det_ceil, det_fabs, det_floor, det_pow, det_sqrt, mean_std_f64, sum_u16_exact,
    sum_u16_squared_exact, sum_u8_exact, NeumaierSum,
};

/// Bit-exact O(N) linear-interpolated percentile on finite values (permutes `buf` in-place).
fn percentile_in_place_f64(buf: &mut [f64], p: f64) -> Option<f64> {
    if !p.is_finite() || buf.is_empty() {
        return None;
    }
    let n = buf.len();
    if n == 1 {
        return Some(buf[0]);
    }
    let p_clamped = p.clamp(0.0, 100.0);
    let pos = (p_clamped / 100.0) * ((n - 1) as f64);
    let lo = det_floor(pos) as usize;
    let hi = det_ceil(pos) as usize;
    let frac = pos - (lo as f64);
    let (_, lo_ref, right) = buf.select_nth_unstable_by(lo, f64::total_cmp);
    let lo_v = *lo_ref;
    if hi <= lo || right.is_empty() {
        return Some(lo_v);
    }
    let mut hi_v = right[0];
    for &x in &right[1..] {
        if x.total_cmp(&hi_v) == Ordering::Less {
            hi_v = x;
        }
    }
    Some(lo_v * (1.0 - frac) + hi_v * frac)
}

/// Bit-exact O(N) median on finite values (permutes `buf` in-place).
fn median_in_place_f64(buf: &mut [f64]) -> Option<f64> {
    let n = buf.len();
    if n == 0 {
        return None;
    }
    if n % 2 == 1 {
        let (_, mid, _) = buf.select_nth_unstable_by(n / 2, f64::total_cmp);
        Some(*mid)
    } else {
        let half = n / 2;
        let (left, hi_ref, _) = buf.select_nth_unstable_by(half, f64::total_cmp);
        let hi_v = *hi_ref;
        let mut lo_v = left[0];
        for &x in &left[1..] {
            if x.total_cmp(&lo_v) == Ordering::Greater {
                lo_v = x;
            }
        }
        Some(0.5 * (lo_v + hi_v))
    }
}

/// Exact histogram and robust descriptive statistics for a single image plane or ROI.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Histogram {
    pub bins: Vec<u64>,
    pub bin_edges: Vec<f64>,
    pub min: f64,
    pub max: f64,
    pub count: u64,
    pub nan_count: u64,
    pub mean: f64,
    pub std_dev: f64,
    pub median: f64,
    pub mad: f64,
    pub p01: f64,
    pub p05: f64,
    pub p95: f64,
    pub p99: f64,
    pub p99_9: f64,
}

/// Auto-contrast display bounds computed from exact lower/upper percentiles.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AutoContrastBounds {
    pub min: f64,
    pub max: f64,
    pub low_percentile: f64,
    pub high_percentile: f64,
    pub clipped_low_count: u64,
    pub clipped_high_count: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SaturationSeverity {
    None,
    NearSaturated,
    Saturated,
}

/// Complete HiLo detector saturation & bit-depth container audit report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SaturationReport {
    pub declared_bit_depth: u8,
    pub inferred_effective_bit_depth: u8,
    pub detector_ceiling: f64,
    pub detector_floor: f64,
    pub total_pixels: u64,
    pub zero_pixel_count: u64,
    pub near_saturated_count: u64,
    pub saturated_pixel_count: u64,
    pub saturated_fraction: f64,
    pub max_value: f64,
    pub max_contiguous_plateau: usize,
    pub flat_top_plateau_detected: bool,
    pub severity: SaturationSeverity,
}

// ---------------------------------------------------------------------------
// Exact 8-bit, 16-bit, and f32 Histograms
// ---------------------------------------------------------------------------

/// Compute exact 65,536-bin count table for `u16` pixel data.
pub fn compute_exact_histogram_u16(pixels: &[u16]) -> Vec<u64> {
    let mut counts = vec![0u64; 65_536];
    for &p in pixels {
        counts[p as usize] += 1;
    }
    counts
}

fn quantile_from_exact_counts(counts: &[u64], total: u64, p: f64) -> f64 {
    if total == 0 {
        return 0.0;
    }
    if total == 1 {
        for (val, &c) in counts.iter().enumerate() {
            if c > 0 {
                return val as f64;
            }
        }
        return 0.0;
    }
    let pos = (p.clamp(0.0, 100.0) / 100.0) * ((total - 1) as f64);
    let lo_rank = det_floor(pos) as u64;
    let hi_rank = det_ceil(pos) as u64;
    let frac = pos - (lo_rank as f64);

    let mut cum: u64 = 0;
    let mut lo_val = 0.0;
    let mut hi_val = 0.0;
    let mut found_lo = false;
    for (val, &c) in counts.iter().enumerate() {
        if c == 0 {
            continue;
        }
        let next = cum + c;
        if !found_lo && lo_rank < next {
            lo_val = val as f64;
            found_lo = true;
        }
        if hi_rank < next {
            hi_val = val as f64;
            break;
        }
        cum = next;
    }
    lo_val * (1.0 - frac) + hi_val * frac
}

fn mad_from_exact_counts(counts: &[u64], total: u64, med: f64) -> f64 {
    if total == 0 {
        return 0.0;
    }
    // Collect distinct absolute deviations weighted by count (at most counts.len() entries)
    let mut devs: Vec<(f64, u64)> = counts
        .iter()
        .enumerate()
        .filter(|(_, &c)| c > 0)
        .map(|(v, &c)| (det_fabs((v as f64) - med), c))
        .collect();
    devs.sort_by(|a, b| a.0.total_cmp(&b.0));

    let pos = 0.5 * ((total - 1) as f64);
    let lo_rank = det_floor(pos) as u64;
    let hi_rank = det_ceil(pos) as u64;
    let frac = pos - (lo_rank as f64);

    let mut cum = 0u64;
    let mut lo_val = 0.0;
    let mut hi_val = 0.0;
    let mut found_lo = false;
    for &(d, c) in &devs {
        let next = cum + c;
        if !found_lo && lo_rank < next {
            lo_val = d;
            found_lo = true;
        }
        if hi_rank < next {
            hi_val = d;
            break;
        }
        cum = next;
    }
    lo_val * (1.0 - frac) + hi_val * frac
}

/// Compute exact 256-bin histogram for `u8` pixels.
pub fn compute_histogram_u8(pixels: &[u8]) -> Histogram {
    let mut counts = vec![0u64; 256];
    let mut min_v = u8::MAX;
    let mut max_v = u8::MIN;
    for &p in pixels {
        counts[p as usize] += 1;
        if p < min_v {
            min_v = p;
        }
        if p > max_v {
            max_v = p;
        }
    }
    let count = pixels.len() as u64;
    let bin_edges: Vec<f64> = (0..=256).map(|i| i as f64).collect();
    if count == 0 {
        return Histogram {
            bins: counts,
            bin_edges,
            min: 0.0,
            max: 0.0,
            count: 0,
            nan_count: 0,
            mean: 0.0,
            std_dev: 0.0,
            median: 0.0,
            mad: 0.0,
            p01: 0.0,
            p05: 0.0,
            p95: 0.0,
            p99: 0.0,
            p99_9: 0.0,
        };
    }

    let sum = sum_u8_exact(pixels) as f64;
    let mean = sum / (count as f64);
    let mut sq = NeumaierSum::new();
    for (v, &c) in counts.iter().enumerate() {
        if c > 0 {
            let d = (v as f64) - mean;
            sq.add(d * d * (c as f64));
        }
    }
    let std_dev = if count > 1 {
        det_sqrt((sq.total() / ((count - 1) as f64)).max(0.0))
    } else {
        0.0
    };
    let median = quantile_from_exact_counts(&counts, count, 50.0);
    let mad = mad_from_exact_counts(&counts, count, median);

    Histogram {
        p01: quantile_from_exact_counts(&counts, count, 1.0),
        p05: quantile_from_exact_counts(&counts, count, 5.0),
        p95: quantile_from_exact_counts(&counts, count, 95.0),
        p99: quantile_from_exact_counts(&counts, count, 99.0),
        p99_9: quantile_from_exact_counts(&counts, count, 99.9),
        bins: counts,
        bin_edges,
        min: min_v as f64,
        max: max_v as f64,
        count,
        nan_count: 0,
        mean,
        std_dev,
        median,
        mad,
    }
}

/// Compute exact 16-bit histogram. Percentiles, median, MAD, mean, and std_dev are always
/// computed with ZERO binning approximation from the exact 65,536-level integer distribution;
/// `num_bins` controls only the returned `bins` resolution (clamped to `1..=65536`).
pub fn compute_histogram_u16(pixels: &[u16], num_bins: usize) -> Histogram {
    let exact = compute_exact_histogram_u16(pixels);
    let nb = num_bins.clamp(1, 65_536);
    let count = pixels.len() as u64;

    if count == 0 {
        let bin_edges: Vec<f64> = (0..=nb)
            .map(|i| (i as f64) * 65_536.0 / (nb as f64))
            .collect();
        return Histogram {
            bins: vec![0; nb],
            bin_edges,
            min: 0.0,
            max: 0.0,
            count: 0,
            nan_count: 0,
            mean: 0.0,
            std_dev: 0.0,
            median: 0.0,
            mad: 0.0,
            p01: 0.0,
            p05: 0.0,
            p95: 0.0,
            p99: 0.0,
            p99_9: 0.0,
        };
    }

    let mut min_v = 0u16;
    for (v, &c) in exact.iter().enumerate() {
        if c > 0 {
            min_v = v as u16;
            break;
        }
    }
    let mut max_v = 0u16;
    for (v, &c) in exact.iter().enumerate().rev() {
        if c > 0 {
            max_v = v as u16;
            break;
        }
    }

    let sum = sum_u16_exact(pixels);
    let _sum_sq = sum_u16_squared_exact(pixels);
    let mean = (sum as f64) / (count as f64);
    // Two-pass over exact 65536 counts avoids catastrophic cancellation on high offsets!
    let mut sq = NeumaierSum::new();
    for (v, &c) in exact.iter().enumerate() {
        if c > 0 {
            let d = (v as f64) - mean;
            sq.add(d * d * (c as f64));
        }
    }
    let std_dev = if count > 1 {
        det_sqrt((sq.total() / ((count - 1) as f64)).max(0.0))
    } else {
        0.0
    };

    let median = quantile_from_exact_counts(&exact, count, 50.0);
    let mad = mad_from_exact_counts(&exact, count, median);
    let p01 = quantile_from_exact_counts(&exact, count, 1.0);
    let p05 = quantile_from_exact_counts(&exact, count, 5.0);
    let p95 = quantile_from_exact_counts(&exact, count, 95.0);
    let p99 = quantile_from_exact_counts(&exact, count, 99.0);
    let p99_9 = quantile_from_exact_counts(&exact, count, 99.9);

    let (bins, bin_edges) = if nb == 65_536 {
        let edges: Vec<f64> = (0..=65_536).map(|i| i as f64).collect();
        (exact, edges)
    } else {
        let mut bins = vec![0u64; nb];
        let lo = min_v as f64;
        let hi = if max_v > min_v {
            max_v as f64
        } else {
            lo + 1.0
        };
        let span = hi - lo;
        for (v, &c) in exact.iter().enumerate() {
            if c == 0 {
                continue;
            }
            let frac = ((v as f64) - lo) / span;
            let idx = (det_floor(frac * (nb as f64)) as usize).min(nb - 1);
            bins[idx] += c;
        }
        let edges: Vec<f64> = (0..=nb)
            .map(|i| lo + span * (i as f64) / (nb as f64))
            .collect();
        (bins, edges)
    };

    Histogram {
        bins,
        bin_edges,
        min: min_v as f64,
        max: max_v as f64,
        count,
        nan_count: 0,
        mean,
        std_dev,
        median,
        mad,
        p01,
        p05,
        p95,
        p99,
        p99_9,
    }
}

/// Compute histogram and exact finite quantiles for `f32` pixels (filtering NaN/Inf cleanly).
pub fn compute_histogram_f32(pixels: &[f32], num_bins: usize) -> Histogram {
    let nb = num_bins.clamp(1, 65_536);
    let mut finite = Vec::with_capacity(pixels.len());
    let mut nan_count: u64 = 0;
    for &p in pixels {
        let v = p as f64;
        if v.is_finite() {
            finite.push(v);
        } else {
            nan_count += 1;
        }
    }
    let count = finite.len() as u64;
    if count == 0 {
        let bin_edges: Vec<f64> = (0..=nb).map(|i| i as f64).collect();
        return Histogram {
            bins: vec![0; nb],
            bin_edges,
            min: 0.0,
            max: 0.0,
            count: 0,
            nan_count,
            mean: 0.0,
            std_dev: 0.0,
            median: 0.0,
            mad: 0.0,
            p01: 0.0,
            p05: 0.0,
            p95: 0.0,
            p99: 0.0,
            p99_9: 0.0,
        };
    }

    let (mean, std_dev) = mean_std_f64(&finite).unwrap_or((0.0, 0.0));
    let mut min_v = finite[0];
    let mut max_v = finite[0];
    for &v in &finite[1..] {
        if v.total_cmp(&min_v) == Ordering::Less {
            min_v = v;
        }
        if v.total_cmp(&max_v) == Ordering::Greater {
            max_v = v;
        }
    }
    let hi = if max_v > min_v { max_v } else { min_v + 1.0 };
    let span = hi - min_v;

    let mut bins = vec![0u64; nb];
    for &v in &finite {
        let idx = (det_floor(((v - min_v) / span) * (nb as f64)) as usize).min(nb - 1);
        bins[idx] += 1;
    }
    let bin_edges: Vec<f64> = (0..=nb)
        .map(|i| min_v + span * (i as f64) / (nb as f64))
        .collect();

    let p01 = percentile_in_place_f64(&mut finite, 1.0).unwrap_or(min_v);
    let p05 = percentile_in_place_f64(&mut finite, 5.0).unwrap_or(min_v);
    let median = median_in_place_f64(&mut finite).unwrap_or(0.0);
    let p95 = percentile_in_place_f64(&mut finite, 95.0).unwrap_or(max_v);
    let p99 = percentile_in_place_f64(&mut finite, 99.0).unwrap_or(max_v);
    let p99_9 = percentile_in_place_f64(&mut finite, 99.9).unwrap_or(max_v);
    for v in &mut finite {
        *v = det_fabs(*v - median);
    }
    let mad = median_in_place_f64(&mut finite).unwrap_or(0.0);

    Histogram {
        bins,
        bin_edges,
        min: min_v,
        max: max_v,
        count,
        nan_count,
        mean,
        std_dev,
        median,
        mad,
        p01,
        p05,
        p95,
        p99,
        p99_9,
    }
}

/// Dispatch histogram computation for any `PixelBuffer`.
pub fn compute_histogram(pixels: &PixelBuffer, num_bins: usize) -> Histogram {
    match pixels {
        PixelBuffer::U8(v) => compute_histogram_u8(v),
        PixelBuffer::U16(v) => compute_histogram_u16(v, num_bins),
        PixelBuffer::I16(v) => {
            let as_f32: Vec<f32> = v.iter().map(|&x| x as f32).collect();
            compute_histogram_f32(&as_f32, num_bins)
        }
        PixelBuffer::F32(v) => compute_histogram_f32(v, num_bins),
    }
}

/// Compute auto-contrast display `[min, max]` bounds from lower and upper percentiles
/// (e.g., `0.1` and `99.9`). Guarantees `max > min` and finite bounds.
pub fn auto_contrast_bounds(
    pixels: &PixelBuffer,
    low_pct: f64,
    high_pct: f64,
) -> AutoContrastBounds {
    let lo_p = if low_pct.is_finite() {
        low_pct.clamp(0.0, 100.0)
    } else {
        0.0
    };
    let hi_p = if high_pct.is_finite() {
        high_pct.clamp(lo_p, 100.0)
    } else {
        100.0
    };

    let (min_b, max_b, clip_lo, clip_hi) = match pixels {
        PixelBuffer::U8(v) => {
            let mut counts = vec![0u64; 256];
            for &p in v {
                counts[p as usize] += 1;
            }
            let total = v.len() as u64;
            let lo = quantile_from_exact_counts(&counts, total, lo_p);
            let hi = quantile_from_exact_counts(&counts, total, hi_p);
            let mut c_lo = 0u64;
            let mut c_hi = 0u64;
            for &p in v {
                let x = p as f64;
                if x < lo {
                    c_lo += 1;
                }
                if x > hi {
                    c_hi += 1;
                }
            }
            (lo, hi, c_lo, c_hi)
        }
        PixelBuffer::U16(v) => {
            let exact = compute_exact_histogram_u16(v);
            let total = v.len() as u64;
            let lo = quantile_from_exact_counts(&exact, total, lo_p);
            let hi = quantile_from_exact_counts(&exact, total, hi_p);
            let mut c_lo = 0u64;
            let mut c_hi = 0u64;
            for &p in v {
                let x = p as f64;
                if x < lo {
                    c_lo += 1;
                }
                if x > hi {
                    c_hi += 1;
                }
            }
            (lo, hi, c_lo, c_hi)
        }
        PixelBuffer::I16(v) => {
            let mut vals: Vec<f64> = v.iter().map(|&x| x as f64).collect();
            let lo = percentile_in_place_f64(&mut vals, lo_p).unwrap_or(0.0);
            let hi = percentile_in_place_f64(&mut vals, hi_p).unwrap_or(1.0);
            let c_lo = vals.iter().filter(|&&x| x < lo).count() as u64;
            let c_hi = vals.iter().filter(|&&x| x > hi).count() as u64;
            (lo, hi, c_lo, c_hi)
        }
        PixelBuffer::F32(v) => {
            let mut vals: Vec<f64> = v
                .iter()
                .map(|&x| x as f64)
                .filter(|x| x.is_finite())
                .collect();
            let lo = percentile_in_place_f64(&mut vals, lo_p).unwrap_or(0.0);
            let hi = percentile_in_place_f64(&mut vals, hi_p).unwrap_or(1.0);
            let c_lo = vals.iter().filter(|&&x| x < lo).count() as u64;
            let c_hi = vals.iter().filter(|&&x| x > hi).count() as u64;
            (lo, hi, c_lo, c_hi)
        }
    };

    let safe_max = if max_b > min_b { max_b } else { min_b + 1.0 };
    AutoContrastBounds {
        min: min_b,
        max: safe_max,
        low_percentile: lo_p,
        high_percentile: hi_p,
        clipped_low_count: clip_lo,
        clipped_high_count: clip_hi,
    }
}

// ---------------------------------------------------------------------------
// HiLo Classification, Linear LUT Mapping & Saturation Detector
// ---------------------------------------------------------------------------

/// Pre-interpolation raw HiLo pixel classifier for `u16` (invariant to display contrast/gamma).
/// Returns `0` (normal), `1` (floor/zero clipped), or `2` (ceiling/saturated).
#[inline]
pub fn classify_hilo_u16(raw: u16, floor: u16, ceiling: u16) -> u8 {
    if raw >= ceiling {
        2
    } else if raw <= floor {
        1
    } else {
        0
    }
}

/// Pre-interpolation raw HiLo pixel classifier for `f32`.
/// Returns `0` (normal), `1` (floor/underflow), or `2` (ceiling/saturated or non-finite high).
#[inline]
pub fn classify_hilo_f32(raw: f32, floor: f32, ceiling: f32) -> u8 {
    if raw.is_nan() {
        0
    } else if raw >= ceiling {
        2
    } else if raw <= floor {
        1
    } else {
        0
    }
}

/// Non-destructive linear display window + optional invert + gamma transfer function.
/// Always returns a finite value in `[0.0, 1.0]`, even for degenerate `display_min >= display_max`
/// or non-positive `gamma`.
#[inline]
pub fn map_linear_lut(
    raw: f64,
    display_min: f64,
    display_max: f64,
    gamma: f64,
    invert: bool,
) -> f64 {
    if !raw.is_finite() || !display_min.is_finite() || !display_max.is_finite() {
        return 0.0;
    }
    let span = display_max - display_min;
    let mut t = if span > 1e-12 {
        ((raw - display_min) / span).clamp(0.0, 1.0)
    } else if raw >= display_max {
        1.0
    } else {
        0.0
    };
    if invert {
        t = 1.0 - t;
    }
    let g = if gamma.is_finite() && gamma > 0.0 {
        gamma
    } else {
        1.0
    };
    if det_fabs(g - 1.0) > 1e-12 {
        t = det_pow(t, g).clamp(0.0, 1.0);
    }
    if t.is_finite() {
        t.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

fn largest_4connected_plateau(is_max_pixel: &[bool], width: usize, height: usize) -> usize {
    let Some(expected) = width.checked_mul(height) else {
        return 0;
    };
    if width == 0 || height == 0 || is_max_pixel.len() != expected {
        return 0;
    }
    let mut visited = vec![false; expected];
    let mut best = 0usize;
    let mut queue = VecDeque::new();

    for idx in 0..is_max_pixel.len() {
        if !is_max_pixel[idx] || visited[idx] {
            continue;
        }
        visited[idx] = true;
        queue.push_back(idx);
        let mut size = 0usize;
        while let Some(cur) = queue.pop_front() {
            size += 1;
            let x = cur % width;
            let y = cur / width;
            if x > 0 {
                let n = cur - 1;
                if is_max_pixel[n] && !visited[n] {
                    visited[n] = true;
                    queue.push_back(n);
                }
            }
            if x + 1 < width {
                let n = cur + 1;
                if is_max_pixel[n] && !visited[n] {
                    visited[n] = true;
                    queue.push_back(n);
                }
            }
            if y > 0 {
                let n = cur - width;
                if is_max_pixel[n] && !visited[n] {
                    visited[n] = true;
                    queue.push_back(n);
                }
            }
            if y + 1 < height {
                let n = cur + width;
                if is_max_pixel[n] && !visited[n] {
                    visited[n] = true;
                    queue.push_back(n);
                }
            }
        }
        if size > best {
            best = size;
        }
    }
    best
}

/// Detect HiLo detector saturation across a full image plane, automatically catching:
/// - Standard 8/12/14/16-bit detector ceilings (`255`, `4095`, `16383`, `65535`)
/// - Left-shifted 12/14-bit-in-16-bit camera ceilings (`65520`, `65532`)
/// - Arbitrary flat-top plateau saturation (`>= 4` contiguous pixels pinned at upper-tail `max_value`)
pub fn detect_saturation(
    pixels: &PixelBuffer,
    width: usize,
    height: usize,
    declared_bit_depth: u8,
) -> SaturationReport {
    detect_saturation_in_roi(pixels, width, height, declared_bit_depth, None)
}

/// Direct zero-copy pixel length of a `PixelBuffer`.
#[inline]
fn pixel_buffer_len(pixels: &PixelBuffer) -> usize {
    match pixels {
        PixelBuffer::U8(v) => v.len(),
        PixelBuffer::U16(v) => v.len(),
        PixelBuffer::I16(v) => v.len(),
        PixelBuffer::F32(v) => v.len(),
    }
}

/// Direct zero-copy `f64` read at index `i` of a `PixelBuffer`.
#[inline]
fn pixel_buffer_get_f64(pixels: &PixelBuffer, i: usize) -> f64 {
    match pixels {
        PixelBuffer::U8(v) => v[i] as f64,
        PixelBuffer::U16(v) => v[i] as f64,
        PixelBuffer::I16(v) => v[i] as f64,
        PixelBuffer::F32(v) => v[i] as f64,
    }
}

/// Detect HiLo detector saturation restricted to an optional boolean ROI mask.
pub fn detect_saturation_in_roi(
    pixels: &PixelBuffer,
    width: usize,
    height: usize,
    declared_bit_depth: u8,
    roi_mask: Option<&[bool]>,
) -> SaturationReport {
    let n = pixel_buffer_len(pixels);
    let use_mask = roi_mask.filter(|m| m.len() == n);

    let unit_tol = 1e-5_f64;
    let mut total_pixels: u64 = 0;
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    let mut has_unit_interior = false;
    for i in 0..n {
        if let Some(m) = use_mask {
            if !m[i] {
                continue;
            }
        }
        let v = pixel_buffer_get_f64(pixels, i);
        if v.is_finite() {
            total_pixels += 1;
            if v < min_v {
                min_v = v;
            }
            if v > max_v {
                max_v = v;
            }
            if !has_unit_interior && v > unit_tol && v < 1.0 - unit_tol {
                has_unit_interior = true;
            }
        }
    }

    let default_ceiling = match pixels {
        PixelBuffer::I16(_) => match declared_bit_depth {
            8 => 255.0,
            12 => 4095.0,
            14 => 16383.0,
            _ => 32767.0,
        },
        _ => match declared_bit_depth {
            8 => 255.0,
            12 => 4095.0,
            14 => 16383.0,
            16 => 65535.0,
            _ => match pixels {
                PixelBuffer::U8(_) => 255.0,
                PixelBuffer::U16(_) => 65535.0,
                PixelBuffer::I16(_) => 32767.0,
                PixelBuffer::F32(_) => 65535.0,
            },
        },
    };

    let default_floor = match pixels {
        PixelBuffer::I16(_) => match declared_bit_depth {
            8 | 12 | 14 => 0.0_f64,
            _ => f64::from(i16::MIN),
        },
        _ => 0.0_f64,
    };

    if total_pixels == 0 {
        return SaturationReport {
            declared_bit_depth,
            inferred_effective_bit_depth: declared_bit_depth,
            detector_ceiling: default_ceiling,
            detector_floor: default_floor,
            total_pixels: 0,
            zero_pixel_count: 0,
            near_saturated_count: 0,
            saturated_pixel_count: 0,
            saturated_fraction: 0.0,
            max_value: 0.0,
            max_contiguous_plateau: 0,
            flat_top_plateau_detected: false,
            severity: SaturationSeverity::None,
        };
    }

    // Count pixels equal to `max_v` (within ROI if provided); only allocate 2D mask & BFS
    // when >= 2 pixels share `max_v`.
    let tol = match pixels {
        PixelBuffer::F32(_) => 1e-5 * max_v.abs().max(1.0),
        _ => 0.0,
    };
    let mut max_count: usize = 0;
    for i in 0..n {
        if let Some(m) = use_mask {
            if !m[i] {
                continue;
            }
        }
        let v = pixel_buffer_get_f64(pixels, i);
        if v.is_finite() && det_fabs(v - max_v) <= tol {
            max_count += 1;
        }
    }
    let max_contiguous_plateau = if width.checked_mul(height) == Some(n) {
        if max_count <= 1 {
            max_count
        } else {
            let max_flags: Vec<bool> = (0..n)
                .map(|i| {
                    let in_roi = use_mask.map(|m| m[i]).unwrap_or(true);
                    if !in_roi {
                        return false;
                    }
                    let v = pixel_buffer_get_f64(pixels, i);
                    v.is_finite() && det_fabs(v - max_v) <= tol
                })
                .collect();
            largest_4connected_plateau(&max_flags, width, height)
        }
    } else {
        0
    };

    // Determine effective ceiling and effective bit depth
    let mut inferred_bit_depth = declared_bit_depth;
    let mut ceiling = default_ceiling;
    let mut flat_top_plateau_detected = false;

    let is_non_constant = max_v > min_v;

    if let PixelBuffer::U16(raw_u16) = pixels {
        let max_u16 = max_v as u16;
        let all_low4_zero = raw_u16.iter().enumerate().all(|(i, &v)| {
            let in_roi = use_mask.map(|m| m[i]).unwrap_or(true);
            !in_roi || (v & 0xF) == 0
        });
        let all_low2_zero = raw_u16.iter().enumerate().all(|(i, &v)| {
            let in_roi = use_mask.map(|m| m[i]).unwrap_or(true);
            !in_roi || (v & 0x3) == 0
        });

        if declared_bit_depth == 12 {
            if max_u16 > 4095 {
                if all_low4_zero {
                    ceiling = 65520.0;
                    inferred_bit_depth = 12;
                } else {
                    ceiling = 65535.0;
                    inferred_bit_depth = 16;
                }
            } else {
                ceiling = 4095.0;
                inferred_bit_depth = 12;
            }
        } else if declared_bit_depth == 14 {
            if max_u16 > 16383 {
                if all_low2_zero {
                    ceiling = 65532.0;
                    inferred_bit_depth = 14;
                } else {
                    ceiling = 65535.0;
                    inferred_bit_depth = 16;
                }
            } else {
                ceiling = 16383.0;
                inferred_bit_depth = 14;
            }
        } else if max_u16 == 65535 {
            ceiling = 65535.0;
            inferred_bit_depth = 16;
        } else if max_u16 == 4095 && (is_non_constant || use_mask.is_some()) {
            // 12-bit camera stored inside 16-bit TIFF container
            ceiling = 4095.0;
            inferred_bit_depth = 12;
        } else if max_u16 == 16383 && (is_non_constant || use_mask.is_some()) {
            // 14-bit camera stored inside 16-bit TIFF container
            ceiling = 16383.0;
            inferred_bit_depth = 14;
        } else if max_u16 == 65520 && (all_low4_zero || is_non_constant) {
            // Left-shifted 12-bit (`4095 << 4`)
            ceiling = 65520.0;
            inferred_bit_depth = 12;
        } else if max_u16 == 65532 && (all_low2_zero || is_non_constant) {
            // Left-shifted 14-bit (`16383 << 2`)
            ceiling = 65532.0;
            inferred_bit_depth = 14;
        }
    } else if matches!(pixels, PixelBuffer::F32(_)) {
        // Normalized [0, 1] float32 images have ceiling 1.0 even when < 4 pixels are clipped.
        let is_f32_unit_range = min_v >= -unit_tol
            && max_v <= 1.0 + unit_tol
            && (declared_bit_depth == 32 || declared_bit_depth == 0 || has_unit_interior);
        if is_f32_unit_range {
            ceiling = 1.0;
        }
    }

    // Flat-top plateau check:
    // - On 8-bit (`U8` or `declared_bit_depth == 8`), discrete quantization causes frequent
    //   >=4-px flat patches on bright non-saturated backgrounds (e.g., max=247 < 255 in blobs.tif),
    //   so plateau clipping only triggers at the actual 8-bit ceiling (`255`).
    // - On high-bit-depth sensors (`U16`/`I16`/`F32`), catches known detector ceilings
    //   (`4095`, `16383`, `32767`, `65520`, `65532`, `65535`, normalized `1.0`) AND gain-capped
    //   ADC plateaus at `max_v >= 4095.0` (or `>= 0.99 * ceiling`), including heavily clipped
    //   (>= 25% of frame) saturation plateaus.
    let plateau_eligible = match pixels {
        PixelBuffer::U8(_) => max_v >= ceiling - tol,
        PixelBuffer::U16(_) | PixelBuffer::I16(_) => {
            if declared_bit_depth == 8 {
                max_v >= ceiling - tol
            } else {
                max_v >= 4095.0 - tol || max_v >= 0.99 * ceiling - tol
            }
        }
        PixelBuffer::F32(_) => {
            if declared_bit_depth == 8 {
                max_v >= ceiling - tol
            } else {
                max_v >= 4095.0 - tol
                    || max_v >= 0.99 * ceiling - tol
                    || (min_v >= -tol && det_fabs(max_v - 1.0) <= tol)
            }
        }
    };

    let at_known_ceiling = max_v >= ceiling - tol && max_v > 0.0;
    let non_background_plateau = plateau_eligible
        && max_contiguous_plateau >= 4
        && max_v > 0.0
        && (is_non_constant || at_known_ceiling);

    if non_background_plateau {
        flat_top_plateau_detected = true;
        if max_v < ceiling {
            ceiling = max_v;
        }
    }

    let floor = match pixels {
        PixelBuffer::I16(_) => {
            if declared_bit_depth == 12 && (-2048.0..0.0).contains(&min_v) {
                -2048.0
            } else if declared_bit_depth == 14 && (-8192.0..0.0).contains(&min_v) {
                -8192.0
            } else if matches!(declared_bit_depth, 8 | 12 | 14) && min_v >= 0.0 {
                0.0
            } else {
                f64::from(i16::MIN)
            }
        }
        _ => 0.0_f64,
    };
    let near_thresh = 0.995 * ceiling;

    let mut zero_pixel_count: u64 = 0;
    let mut near_saturated_count: u64 = 0;
    let mut saturated_pixel_count: u64 = 0;

    for i in 0..n {
        if let Some(m) = use_mask {
            if !m[i] {
                continue;
            }
        }
        let v = pixel_buffer_get_f64(pixels, i);
        if !v.is_finite() {
            continue;
        }
        if v <= floor {
            zero_pixel_count += 1;
        }
        if v >= ceiling - tol {
            saturated_pixel_count += 1;
        } else if v >= near_thresh {
            near_saturated_count += 1;
        }
    }

    let saturated_fraction = (saturated_pixel_count as f64) / (total_pixels as f64);
    let severity = if saturated_pixel_count > 0 || flat_top_plateau_detected {
        SaturationSeverity::Saturated
    } else if near_saturated_count > 0 {
        SaturationSeverity::NearSaturated
    } else {
        SaturationSeverity::None
    };

    SaturationReport {
        declared_bit_depth,
        inferred_effective_bit_depth: inferred_bit_depth,
        detector_ceiling: ceiling,
        detector_floor: floor,
        total_pixels,
        zero_pixel_count,
        near_saturated_count,
        saturated_pixel_count,
        saturated_fraction,
        max_value: max_v,
        max_contiguous_plateau,
        flat_top_plateau_detected,
        severity,
    }
}

/// Produce a per-pixel HiLo mask (`0 = normal`, `1 = low/floor`, `2 = high/ceiling`).
pub fn compute_hilo_mask(pixels: &PixelBuffer, floor: f64, ceiling: f64) -> Vec<u8> {
    match pixels {
        PixelBuffer::U8(v) => {
            let f = floor.clamp(0.0, 255.0) as u8;
            let c = ceiling.clamp(0.0, 255.0) as u8;
            v.iter()
                .map(|&p| classify_hilo_u16(p as u16, f as u16, c as u16))
                .collect()
        }
        PixelBuffer::U16(v) => {
            let f = floor.clamp(0.0, 65535.0) as u16;
            let c = ceiling.clamp(0.0, 65535.0) as u16;
            v.iter().map(|&p| classify_hilo_u16(p, f, c)).collect()
        }
        PixelBuffer::I16(v) => v
            .iter()
            .map(|&p| classify_hilo_f32(p as f32, floor as f32, ceiling as f32))
            .collect(),
        PixelBuffer::F32(v) => v
            .iter()
            .map(|&p| classify_hilo_f32(p, floor as f32, ceiling as f32))
            .collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_exact_u16_histogram_and_auto_contrast() {
        let mut pixels = vec![100u16; 900];
        pixels.extend(vec![1000u16; 90]);
        pixels.extend(vec![50_000u16; 10]);
        let hist = compute_histogram_u16(&pixels, 256);
        assert_eq!(hist.count, 1000);
        assert_eq!(hist.min, 100.0);
        assert_eq!(hist.max, 50_000.0);
        assert_eq!(hist.median, 100.0);
        // Linear percentile at 0.99 * 999 = 989.01 interpolates 99% of 1000 + 1% of 50000 = 1490.0
        assert!((hist.p99 - 1490.0).abs() < 1e-6);

        let bounds = auto_contrast_bounds(&PixelBuffer::U16(pixels), 1.0, 99.5);
        assert!(bounds.max > bounds.min);
    }

    #[test]
    fn test_saturation_catches_12bit_14bit_16bit_and_plateaus() {
        // 12-bit-in-16-bit detector ceiling (4095)
        let mut img12 = vec![200u16; 64 * 64];
        for y in 20..24 {
            for x in 20..24 {
                img12[y * 64 + x] = 4095;
            }
        }
        let rep12 = detect_saturation(&PixelBuffer::U16(img12), 64, 64, 16);
        assert_eq!(rep12.inferred_effective_bit_depth, 12);
        assert_eq!(rep12.detector_ceiling, 4095.0);
        assert_eq!(rep12.saturated_pixel_count, 16);
        assert_eq!(rep12.max_contiguous_plateau, 16);
        assert_eq!(rep12.severity, SaturationSeverity::Saturated);

        // 14-bit-in-16-bit detector ceiling (16383)
        let mut img14 = vec![400u16; 64 * 64];
        img14[10 * 64 + 10] = 16383;
        let rep14 = detect_saturation(&PixelBuffer::U16(img14), 64, 64, 16);
        assert_eq!(rep14.inferred_effective_bit_depth, 14);
        assert_eq!(rep14.detector_ceiling, 16383.0);
        assert_eq!(rep14.saturated_pixel_count, 1);

        // Clipped ADC flat-top plateau near ceiling (65000 >= 0.99 * 65535)
        let mut img_plat = vec![500u16; 64 * 64];
        for y in 30..33 {
            for x in 30..33 {
                img_plat[y * 64 + x] = 65_000;
            }
        }
        let rep_plat = detect_saturation(&PixelBuffer::U16(img_plat), 64, 64, 16);
        assert!(rep_plat.flat_top_plateau_detected);
        assert_eq!(rep_plat.max_contiguous_plateau, 9);
        assert_eq!(rep_plat.severity, SaturationSeverity::Saturated);

        // Sub-ceiling 8-bit image with flat bright background (max=247 < 255, like blobs.tif)
        // must NOT trigger false plateau saturation!
        let mut img_blobs = vec![190u8; 64 * 64];
        for y in 10..18 {
            for x in 10..18 {
                img_blobs[y * 64 + x] = 247;
            }
        }
        let rep_blobs = detect_saturation(&PixelBuffer::U8(img_blobs), 64, 64, 8);
        assert_eq!(rep_blobs.severity, SaturationSeverity::None);
        assert!(!rep_blobs.flat_top_plateau_detected);
        assert_eq!(rep_blobs.saturated_pixel_count, 0);
    }

    #[test]
    fn test_clean_image_not_flagged_saturated() {
        let mut img = vec![300u16; 64 * 64];
        img[32 * 64 + 32] = 28_000;
        img[32 * 64 + 33] = 24_000;
        let rep = detect_saturation(&PixelBuffer::U16(img), 64, 64, 16);
        assert_eq!(rep.severity, SaturationSeverity::None);
        assert!(!rep.flat_top_plateau_detected);
        assert_eq!(rep.saturated_pixel_count, 0);
    }
}
