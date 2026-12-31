//! Quantitative Western Blot, DNA/Agarose Gel, and Dot Blot Densitometry Engine (M1.3).
//!
//! All computations execute in linear calibrated `f64` physical intensity space using
//! `libm`-backed deterministic math and compensated summation:
//! - Fiji-parity Sliding Paraboloid & Sternberg Rolling-Ball background subtraction
//! - LI-COR local lane-border median background subtraction
//! - Bio-Rad Valley-to-Valley (V2V) and 1D rolling-disk baseline subtraction
//! - Automated lane detection & Viterbi curved/smiling lane spine tracking
//! - BIC-gated 1D multi-Gaussian peak deconvolution (Levenberg-Marquardt)
//! - Log-Linear, Point-to-Point, and Monotone PCHIP `kDa`/`bp` MW calibration
//! - Total Protein Normalization (TPN default) + HKP CV & invariance audit
//! - Dot Blot grid quantification with annular background & spillover warning

use serde::{Deserialize, Serialize};

use crate::error::{EngineError, EngineResult};
use crate::histogram::{detect_saturation_in_roi, SaturationReport};
use crate::math::{
    det_ceil, det_exp, det_fabs, det_floor, det_ln, det_log10, det_pow, det_round, det_sqrt,
    mad_f64, mad_sigma_f64, mean_std_f64, median_f64, percentile_f64, solve_linear_system,
    NeumaierSum, PI, SQRT_2,
};
use pixelogy_codecs::types::PixelBuffer;

// ---------------------------------------------------------------------------
// 0. Automatic Blot / Gel Polarity Detection
// ---------------------------------------------------------------------------

/// Contrast polarity mode for gels, Western blots, and colony/assay images.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PolarityMode {
    /// Automatically infer dark-on-light vs light-on-dark from border median and tail asymmetry.
    #[default]
    Auto,
    /// Dark bands/colonies on a bright background (e.g., film scans, Coomassie/Ponceau, NIH `gel.tif`).
    DarkOnLight,
    /// Bright bands/colonies on a dark background (e.g., chemiluminescence, fluorescence imagers).
    LightOnDark,
}

/// Diagnostic summary returned by `detect_blot_polarity`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BlotPolarityReport {
    pub light_background: bool,
    pub border_median: f64,
    pub image_median: f64,
    pub p01: f64,
    pub p99: f64,
}

/// Deterministically infer whether a blot/gel/assay image has dark features on a light
/// background (`light_background = true`) or bright features on a dark background (`false`)
/// by comparing outer 5% border median and lower/upper tail asymmetry.
pub fn detect_blot_polarity(
    image: &[f64],
    width: usize,
    height: usize,
) -> EngineResult<BlotPolarityReport> {
    if width == 0 || height == 0 || width.checked_mul(height) != Some(image.len()) {
        return Err(EngineError::DimensionMismatch {
            expected: format!("{}x{}", width, height),
            actual: image.len().to_string(),
        });
    }
    let mut finite_all = Vec::with_capacity(image.len());
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    for &v in image {
        if v.is_finite() {
            finite_all.push(v);
            if v < min_v {
                min_v = v;
            }
            if v > max_v {
                max_v = v;
            }
        }
    }
    if finite_all.is_empty() {
        return Err(EngineError::EmptyData("no finite pixels in image".into()));
    }

    let bx = (width / 20).max(1);
    let by = (height / 20).max(1);
    let mut border_vals = Vec::new();
    for y in 0..height {
        for x in 0..width {
            if x < bx || x + bx >= width || y < by || y + by >= height {
                let v = image[y * width + x];
                if v.is_finite() {
                    border_vals.push(v);
                }
            }
        }
    }

    let image_median = median_f64(&finite_all).unwrap_or(0.0);
    let border_median = median_f64(&border_vals).unwrap_or(image_median);
    let p001 = percentile_f64(&finite_all, 0.1).unwrap_or(min_v);
    let p01 = percentile_f64(&finite_all, 1.0).unwrap_or(min_v);
    let p99 = percentile_f64(&finite_all, 99.0).unwrap_or(max_v);
    let p999 = percentile_f64(&finite_all, 99.9).unwrap_or(max_v);
    let mid_range = 0.5 * (min_v + max_v);
    let mid_robust = 0.5 * (p001 + p999);
    let tail_low = (image_median - p001).max(0.0);
    let tail_high = (p999 - image_median).max(0.0);
    let border_low = (border_median - p001).max(0.0);
    let border_high = (p999 - border_median).max(0.0);

    // Supports standard blots, tight single-band strips (where the dark band occupies up to ~45%
    // of the strip while borders stay on the bright membrane), and ultra-sparse (<1%) dark bands.
    let light_background = (border_median > mid_range
        && (tail_low > 1.25 * tail_high
            || (border_low > 1.5 * border_high && image_median >= p001 + 0.40 * (p999 - p001))))
        || (image_median > mid_robust && tail_low > 1.35 * tail_high)
        || (border_median > mid_range
            && image_median > mid_range
            && (border_median - min_v) > 2.5 * (max_v - border_median).max(0.0));

    Ok(BlotPolarityReport {
        light_background,
        border_median,
        image_median,
        p01,
        p99,
    })
}

/// Resolve `light_background: bool` for a given `PolarityMode`.
pub fn resolve_light_background(
    image: &[f64],
    width: usize,
    height: usize,
    mode: PolarityMode,
) -> EngineResult<bool> {
    match mode {
        PolarityMode::Auto => Ok(detect_blot_polarity(image, width, height)?.light_background),
        PolarityMode::DarkOnLight => Ok(true),
        PolarityMode::LightOnDark => Ok(false),
    }
}

// ---------------------------------------------------------------------------
// 1. Background Subtraction: Sliding Paraboloid & Sternberg Rolling-Ball
// ---------------------------------------------------------------------------

/// 3x3 box mean presmoothing matching ImageJ `BackgroundSubtracter` default (`smoothing = true`).
fn box_smooth_3x3(image: &[f64], width: usize, height: usize) -> Vec<f64> {
    let mut out = vec![0.0_f64; width * height];
    for y in 0..height {
        let y0 = y.saturating_sub(1);
        let y1 = (y + 1).min(height - 1);
        for x in 0..width {
            let x0 = x.saturating_sub(1);
            let x1 = (x + 1).min(width - 1);
            let mut sum = 0.0;
            let mut cnt = 0.0;
            for yy in y0..=y1 {
                for xx in x0..=x1 {
                    sum += image[yy * width + xx];
                    cnt += 1.0;
                }
            }
            out[y * width + x] = sum / cnt;
        }
    }
    out
}

/// Exact 1D lower parabolic envelope in $O(N)$ (Felzenszwalb-Huttenlocher) using caller-provided
/// scratch buffers (`v.len() >= f.len()`, `z.len() >= f.len() + 1`):
/// `out[q] = min_p (f[p] + c * (q - p)^2)` for `c > 0`.
pub(crate) fn parabolic_envelope_1d_min_with_scratch(
    f: &[f64],
    c: f64,
    out: &mut [f64],
    v: &mut [usize],
    z: &mut [f64],
) {
    let n = f.len();
    debug_assert_eq!(n, out.len());
    if n == 0 {
        return;
    }
    if n == 1 || !c.is_finite() || c <= 0.0 {
        out.copy_from_slice(f);
        return;
    }
    debug_assert!(v.len() >= n && z.len() > n);

    let mut k: usize = 0;
    v[0] = 0;
    z[0] = f64::NEG_INFINITY;
    z[1] = f64::INFINITY;

    for q in 1..n {
        let qf = q as f64;
        let fq_term = f[q] + c * qf * qf;
        loop {
            let r = v[k];
            let rf = r as f64;
            let s = (fq_term - (f[r] + c * rf * rf)) / (2.0 * c * (qf - rf));
            if s <= z[k] {
                if k == 0 {
                    v[0] = q;
                    z[1] = f64::INFINITY;
                    break;
                }
                k -= 1;
            } else {
                k += 1;
                v[k] = q;
                z[k] = s;
                z[k + 1] = f64::INFINITY;
                break;
            }
        }
    }

    let mut cur = 0usize;
    for (q, dst) in out.iter_mut().enumerate() {
        let qf = q as f64;
        while z[cur + 1] < qf {
            cur += 1;
        }
        let r = v[cur];
        let d = qf - (r as f64);
        *dst = f[r] + c * d * d;
    }
}

/// Exact 1D lower parabolic envelope in $O(N)$ (Felzenszwalb-Huttenlocher):
/// `out[q] = min_p (f[p] + c * (q - p)^2)` for `c > 0`.
pub(crate) fn parabolic_envelope_1d_min(f: &[f64], c: f64, out: &mut [f64]) {
    let n = f.len();
    debug_assert_eq!(n, out.len());
    if n == 0 {
        return;
    }
    if n == 1 || !c.is_finite() || c <= 0.0 {
        out.copy_from_slice(f);
        return;
    }
    let mut v = vec![0usize; n];
    let mut z = vec![0.0_f64; n + 1];
    parabolic_envelope_1d_min_with_scratch(f, c, out, &mut v, &mut z);
}

/// Exact 1D upper parabolic envelope: `out[q] = max_p (f[p] - c * (q - p)^2)`.
fn parabolic_envelope_1d_max(f: &[f64], c: f64, out: &mut [f64]) {
    let neg: Vec<f64> = f.iter().map(|&x| -x).collect();
    parabolic_envelope_1d_min(&neg, c, out);
    for v in out.iter_mut() {
        *v = -*v;
    }
}

/// Exact 2D rotationally-symmetric parabolic morphological opening with structuring
/// surface $P_R(dx, dy) = -(dx^2 + dy^2) / (2 R)$ using separable $O(W \cdot H)$ sweeps.
fn parabolic_opening_2d(data: &[f64], width: usize, height: usize, c: f64) -> Vec<f64> {
    let n = width * height;
    // 1. Separable 2D parabolic erosion: min_x then min_y
    let mut tmp = vec![0.0_f64; n];
    for y in 0..height {
        let s = y * width;
        parabolic_envelope_1d_min(&data[s..s + width], c, &mut tmp[s..s + width]);
    }
    let mut eroded = vec![0.0_f64; n];
    let mut col_in = vec![0.0_f64; height];
    let mut col_out = vec![0.0_f64; height];
    for x in 0..width {
        for y in 0..height {
            col_in[y] = tmp[y * width + x];
        }
        parabolic_envelope_1d_min(&col_in, c, &mut col_out);
        for y in 0..height {
            eroded[y * width + x] = col_out[y];
        }
    }

    // 2. Separable 2D parabolic dilation: max_x then max_y
    for y in 0..height {
        let s = y * width;
        parabolic_envelope_1d_max(&eroded[s..s + width], c, &mut tmp[s..s + width]);
    }
    let mut opened = vec![0.0_f64; n];
    for x in 0..width {
        for y in 0..height {
            col_in[y] = tmp[y * width + x];
        }
        parabolic_envelope_1d_max(&col_in, c, &mut col_out);
        for y in 0..height {
            opened[y * width + x] = col_out[y];
        }
    }
    opened
}

/// Estimate background-anchored curvature reference span from the lower-65% background
/// distribution so isolated bright/saturated bands never steepen the paraboloid or rolling ball
/// by 50x-100x across neighboring weak bands. Falls back to `full_span` on noiseless flat inputs.
fn robust_background_reference_span(oriented_pos: &[f64], full_span: f64) -> f64 {
    if oriented_pos.is_empty() || full_span <= 0.0 {
        return full_span.max(1e-12);
    }
    let p02 = percentile_f64(oriented_pos, 2.0).unwrap_or(0.0);
    let p55 = percentile_f64(oriented_pos, 55.0).unwrap_or(0.0);
    let bg_slice: Vec<f64> = oriented_pos
        .iter()
        .copied()
        .filter(|&v| v <= p55 + 1e-12)
        .collect();
    let bg_mad = mad_sigma_f64(&bg_slice).unwrap_or(0.0);
    let bg_span = (3.0 * (p55 - p02).max(0.0)).max(10.0 * bg_mad);
    if bg_span > 1e-12 {
        bg_span.min(full_span)
    } else {
        full_span
    }
}

/// Fiji/ImageJ-parity Sliding Paraboloid background subtraction.
///
/// Rescales high-dynamic-range inputs (e.g. 16-bit) to `[0, 255]` during paraboloid
/// rolling so spatial radius `radius_px` and intensity curvature stay commensurate
/// (matching ImageJ `BackgroundSubtracter.java`), then maps the estimated background
/// back to native physical units. Returns `(corrected_without_clamping, background)`.
pub fn sliding_paraboloid_background(
    image: &[f64],
    width: usize,
    height: usize,
    radius_px: f64,
    light_background: bool,
    presmooth: bool,
) -> EngineResult<(Vec<f64>, Vec<f64>)> {
    if width == 0 || height == 0 || width.checked_mul(height) != Some(image.len()) {
        return Err(EngineError::DimensionMismatch {
            expected: format!("{}x{}", width, height),
            actual: image.len().to_string(),
        });
    }
    if !radius_px.is_finite() || radius_px <= 0.5 {
        return Err(EngineError::InvalidInput(
            "radius_px must be finite and > 0.5".into(),
        ));
    }
    if image.iter().any(|v| !v.is_finite()) {
        return Err(EngineError::NumericalError(
            "sliding_paraboloid_background requires finite pixel values".into(),
        ));
    }

    let work_raw = if presmooth {
        box_smooth_3x3(image, width, height)
    } else {
        image.to_vec()
    };

    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    for &v in &work_raw {
        if v.is_finite() {
            if v < min_v {
                min_v = v;
            }
            if v > max_v {
                max_v = v;
            }
        }
    }
    if !min_v.is_finite() || max_v <= min_v {
        return Ok((vec![0.0; image.len()], image.to_vec()));
    }

    let span = max_v - min_v;
    if !span.is_finite() {
        return Err(EngineError::NumericalError(
            "sliding_paraboloid_background pixel dynamic range overflows finite f64".into(),
        ));
    }
    let mut oriented = Vec::with_capacity(work_raw.len());
    for &v in &work_raw {
        oriented.push(if light_background {
            max_v - v
        } else {
            v - min_v
        });
    }
    let ref_span = robust_background_reference_span(&oriented, span);
    let scale = 255.0 / ref_span;
    let norm: Vec<f64> = oriented.iter().map(|&s| s * scale).collect();

    // Exact 2D parabolic opening with curvature c = 1 / (2 * R)
    let c = 0.5 / radius_px;
    let bg_norm = parabolic_opening_2d(&norm, width, height, c);

    let mut background = vec![0.0_f64; image.len()];
    let mut corrected = vec![0.0_f64; image.len()];
    let inv_scale = ref_span / 255.0;
    for i in 0..image.len() {
        let b_pos = bg_norm[i] * inv_scale;
        let b = if light_background {
            max_v - b_pos
        } else {
            min_v + b_pos
        };
        background[i] = b;
        corrected[i] = if light_background {
            b - image[i]
        } else {
            image[i] - b
        };
    }

    Ok((corrected, background))
}

/// Fiji/ImageJ-parity Sternberg Rolling-Ball background subtraction with shrink-factor
/// min-pooling, `[0, 255]` dynamic-range normalization, spherical structuring element,
/// and bilinear upsampling. Returns `(corrected_without_clamping, background)`.
pub fn rolling_ball_background(
    image: &[f64],
    width: usize,
    height: usize,
    radius_px: f64,
    light_background: bool,
    presmooth: bool,
) -> EngineResult<(Vec<f64>, Vec<f64>)> {
    if width == 0 || height == 0 || width.checked_mul(height) != Some(image.len()) {
        return Err(EngineError::DimensionMismatch {
            expected: format!("{}x{}", width, height),
            actual: image.len().to_string(),
        });
    }
    if !radius_px.is_finite() || radius_px <= 0.5 {
        return Err(EngineError::InvalidInput(
            "radius_px must be finite and > 0.5".into(),
        ));
    }
    if image.iter().any(|v| !v.is_finite()) {
        return Err(EngineError::NumericalError(
            "rolling_ball_background requires finite pixel values".into(),
        ));
    }

    let work_raw = if presmooth {
        box_smooth_3x3(image, width, height)
    } else {
        image.to_vec()
    };

    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    for &v in &work_raw {
        if v.is_finite() {
            if v < min_v {
                min_v = v;
            }
            if v > max_v {
                max_v = v;
            }
        }
    }
    if !min_v.is_finite() || max_v <= min_v {
        return Ok((vec![0.0; image.len()], image.to_vec()));
    }

    let span = max_v - min_v;
    if !span.is_finite() {
        return Err(EngineError::NumericalError(
            "rolling_ball_background pixel dynamic range overflows finite f64".into(),
        ));
    }
    let mut oriented = Vec::with_capacity(work_raw.len());
    for &v in &work_raw {
        oriented.push(if light_background {
            max_v - v
        } else {
            v - min_v
        });
    }
    let ref_span = robust_background_reference_span(&oriented, span);
    let scale = 255.0 / ref_span;
    let norm: Vec<f64> = oriented.iter().map(|&s| s * scale).collect();

    // Exact ImageJ shrink factor & arcTrimPer schedule
    let (shrink, arc_trim_per): (usize, usize) = if radius_px <= 10.0 {
        (1, 24)
    } else if radius_px <= 30.0 {
        (2, 24)
    } else if radius_px <= 100.0 {
        (4, 32)
    } else {
        (8, 40)
    };

    let sw = width.div_ceil(shrink);
    let sh = height.div_ceil(shrink);
    let mut small = vec![f64::INFINITY; sw * sh];
    for sy in 0..sh {
        let y0 = sy * shrink;
        let y1 = (y0 + shrink).min(height);
        for sx in 0..sw {
            let x0 = sx * shrink;
            let x1 = (x0 + shrink).min(width);
            let mut m = f64::INFINITY;
            for y in y0..y1 {
                for x in x0..x1 {
                    let v = norm[y * width + x];
                    if v < m {
                        m = v;
                    }
                }
            }
            small[sy * sw + sx] = m;
        }
    }

    // Build spherical ball patch (trimmed outer steep rim & shrink-scaled height as in ImageJ RollingBall)
    let r_small = (radius_px / (shrink as f64)).max(1.0);
    let trim = ((arc_trim_per as f64) * r_small / 100.0) as usize;
    let half_w = (det_round(r_small) as usize).saturating_sub(trim).max(1);
    let patch_width = 2 * half_w + 1;
    let r_sq = r_small * r_small;
    let shrink_f = shrink as f64;
    let mut ball = vec![0.0_f64; patch_width * patch_width];
    for dy in 0..patch_width {
        let y_off = (dy as isize - half_w as isize) as f64;
        for dx in 0..patch_width {
            let x_off = (dx as isize - half_w as isize) as f64;
            let d2 = x_off * x_off + y_off * y_off;
            let h = if d2 < r_sq {
                det_sqrt(r_sq - d2) * shrink_f
            } else {
                0.0
            };
            ball[dy * patch_width + dx] = h;
        }
    }

    // Roll ball beneath `small`: morphological opening with spherical structuring element
    let hw = half_w as isize;
    let sw_i = sw as isize;
    let sh_i = sh as isize;
    let mut bg_small = vec![f64::NEG_INFINITY; sw * sh];
    for y in -hw..(sh_i + hw) {
        let y_lo = (0isize).max(y - hw);
        let y_hi = (sh_i - 1).min(y + hw);
        if y_lo > y_hi {
            continue;
        }
        for x in -hw..(sw_i + hw) {
            let x_lo = (0isize).max(x - hw);
            let x_hi = (sw_i - 1).min(x + hw);
            if x_lo > x_hi {
                continue;
            }
            let mut z = f64::INFINITY;
            for py in y_lo..=y_hi {
                let by = (py - y + hw) as usize;
                for px in x_lo..=x_hi {
                    let bx = (px - x + hw) as usize;
                    let candidate =
                        small[(py as usize) * sw + (px as usize)] - ball[by * patch_width + bx];
                    if candidate < z {
                        z = candidate;
                    }
                }
            }
            for py in y_lo..=y_hi {
                let by = (py - y + hw) as usize;
                for px in x_lo..=x_hi {
                    let bx = (px - x + hw) as usize;
                    let surf = z + ball[by * patch_width + bx];
                    let idx = (py as usize) * sw + (px as usize);
                    if surf > bg_small[idx] {
                        bg_small[idx] = surf;
                    }
                }
            }
        }
    }

    // Bilinear upsampling back to (width, height)
    let mut background = vec![0.0_f64; image.len()];
    let mut corrected = vec![0.0_f64; image.len()];
    let inv_scale = ref_span / 255.0;
    for y in 0..height {
        let fy = if shrink == 1 {
            y as f64
        } else {
            ((y as f64) / (shrink as f64)).clamp(0.0, (sh - 1) as f64)
        };
        let y0 = det_floor(fy) as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let wy = fy - (y0 as f64);

        for x in 0..width {
            let fx = if shrink == 1 {
                x as f64
            } else {
                ((x as f64) / (shrink as f64)).clamp(0.0, (sw - 1) as f64)
            };
            let x0 = det_floor(fx) as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let wx = fx - (x0 as f64);

            let v00 = bg_small[y0 * sw + x0];
            let v10 = bg_small[y0 * sw + x1];
            let v01 = bg_small[y1 * sw + x0];
            let v11 = bg_small[y1 * sw + x1];
            let top = v00 * (1.0 - wx) + v10 * wx;
            let bot = v01 * (1.0 - wx) + v11 * wx;
            let b_norm = top * (1.0 - wy) + bot * wy;

            let b_pos = b_norm * inv_scale;
            let b = if light_background {
                max_v - b_pos
            } else {
                min_v + b_pos
            };
            let idx = y * width + x;
            background[idx] = b;
            corrected[idx] = if light_background {
                b - image[idx]
            } else {
                image[idx] - b
            };
        }
    }

    Ok((corrected, background))
}

// ---------------------------------------------------------------------------
// 2. LI-COR Local Lane-Border Median Background Subtraction
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BorderMode {
    TopBottom,
    LeftRight,
    AllSides,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LocalBorderQuantResult {
    pub raw_sum: f64,
    pub net_signal: f64,
    pub background_per_pixel: f64,
    pub background_mad: f64,
    pub band_area_px: usize,
    pub border_pixel_count: usize,
    pub max_band_intensity: f64,
    pub high_border_variance_warning: bool,
}

/// LI-COR Empiria / Image Studio local lane-border median/quantile background subtraction
/// for rectangular band ROI `[x0, x1) x [y0, y1)` with outer border width `border_width` px.
#[allow(clippy::too_many_arguments)]
pub fn local_lane_border_median(
    image: &[f64],
    width: usize,
    height: usize,
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
    border_width: usize,
    mode: BorderMode,
    quantile_pct: f64,
) -> EngineResult<LocalBorderQuantResult> {
    if width == 0 || height == 0 || width.checked_mul(height) != Some(image.len()) {
        return Err(EngineError::DimensionMismatch {
            expected: format!("{}x{}", width, height),
            actual: image.len().to_string(),
        });
    }
    if !quantile_pct.is_finite() {
        return Err(EngineError::InvalidInput(
            "quantile_pct must be finite".into(),
        ));
    }
    if x0 >= x1 || y0 >= y1 || x1 > width || y1 > height {
        return Err(EngineError::InvalidInput("invalid band ROI bounds".into()));
    }
    if image.iter().any(|v| !v.is_finite()) {
        return Err(EngineError::NumericalError(
            "local_lane_border_median requires finite pixel values".into(),
        ));
    }
    let bw = border_width.clamp(1, 32);

    let mut band_sum = NeumaierSum::new();
    let mut max_band = f64::NEG_INFINITY;
    let mut area = 0usize;
    for y in y0..y1 {
        for x in x0..x1 {
            let v = image[y * width + x];
            band_sum.add(v);
            if v > max_band {
                max_band = v;
            }
            area += 1;
        }
    }

    let mut border_vals = Vec::new();
    let bx0 = x0.saturating_sub(bw);
    let bx1 = (x1 + bw).min(width);
    let by0 = y0.saturating_sub(bw);
    let by1 = (y1 + bw).min(height);

    for y in by0..by1 {
        let in_y = y >= y0 && y < y1;
        for x in bx0..bx1 {
            let in_x = x >= x0 && x < x1;
            if in_x && in_y {
                continue;
            }
            let take = match mode {
                BorderMode::TopBottom => in_x && !in_y,
                BorderMode::LeftRight => !in_x && in_y,
                BorderMode::AllSides => true,
            };
            if take {
                border_vals.push(image[y * width + x]);
            }
        }
    }

    if border_vals.is_empty() {
        return Err(EngineError::EmptyData(
            "band ROI border contains zero pixels within image bounds".into(),
        ));
    }

    let bg = percentile_f64(&border_vals, quantile_pct.clamp(0.0, 100.0)).unwrap_or(0.0);
    let bg_mad = mad_f64(&border_vals).unwrap_or(0.0);
    let raw_sum = band_sum.total();
    let net_signal = raw_sum - bg * (area as f64);
    let high_var = (max_band - bg) > 0.0 && bg_mad > 0.25 * (max_band - bg);

    Ok(LocalBorderQuantResult {
        raw_sum,
        net_signal,
        background_per_pixel: bg,
        background_mad: bg_mad,
        band_area_px: area,
        border_pixel_count: border_vals.len(),
        max_band_intensity: max_band,
        high_border_variance_warning: high_var,
    })
}

// ---------------------------------------------------------------------------
// 3. Bio-Rad Valley-to-Valley (V2V) & 1D Rolling-Disk Baseline
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct V2vBandResult {
    pub y_left: usize,
    pub y_right: usize,
    pub volume_positive: f64,
    pub volume_signed: f64,
    pub baseline_left: f64,
    pub baseline_right: f64,
    pub peak_height_above_baseline: f64,
}

/// Bio-Rad Image Lab Valley-to-Valley 1D linear baseline chord across `[y_left, y_right]`.
pub fn valley_to_valley_baseline(
    profile: &[f64],
    y_left: usize,
    y_right: usize,
) -> EngineResult<V2vBandResult> {
    if profile.is_empty() || y_left >= y_right || y_right >= profile.len() {
        return Err(EngineError::InvalidInput(
            "invalid valley bounds for 1D lane profile".into(),
        ));
    }
    let bl = profile[y_left];
    let br = profile[y_right];
    let span = (y_right - y_left) as f64;

    let mut vol_pos = NeumaierSum::new();
    let mut vol_signed = NeumaierSum::new();
    let mut peak_h = 0.0_f64;

    for (offset, &val) in profile[y_left..=y_right].iter().enumerate() {
        let base = bl + (br - bl) * (offset as f64) / span;
        let diff = val - base;
        vol_signed.add(diff);
        if diff > 0.0 {
            vol_pos.add(diff);
            if diff > peak_h {
                peak_h = diff;
            }
        }
    }

    Ok(V2vBandResult {
        y_left,
        y_right,
        volume_positive: vol_pos.total(),
        volume_signed: vol_signed.total(),
        baseline_left: bl,
        baseline_right: br,
        peak_height_above_baseline: peak_h,
    })
}

/// 1D rolling-disk / parabolic lower baseline along a lane profile (Bio-Rad "Lane Background Subtraction").
pub fn rolling_disk_1d_baseline(profile: &[f64], radius_px: f64) -> Vec<f64> {
    let n = profile.len();
    if n == 0 || !radius_px.is_finite() || radius_px <= 0.5 {
        return profile.to_vec();
    }
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    for &v in profile {
        if v.is_finite() {
            if v < min_v {
                min_v = v;
            }
            if v > max_v {
                max_v = v;
            }
        }
    }
    if !min_v.is_finite() || max_v <= min_v {
        return profile.to_vec();
    }
    let full_span = max_v - min_v;
    let oriented: Vec<f64> = profile
        .iter()
        .map(|&v| (if v.is_finite() { v } else { min_v }) - min_v)
        .collect();
    let ref_span = robust_background_reference_span(&oriented, full_span);
    let scale = 255.0 / ref_span;
    let norm: Vec<f64> = oriented.iter().map(|&s| s * scale).collect();
    let c = 0.5 / radius_px;
    let mut eroded = vec![0.0_f64; n];
    let mut opened = vec![0.0_f64; n];
    parabolic_envelope_1d_min(&norm, c, &mut eroded);
    parabolic_envelope_1d_max(&eroded, c, &mut opened);
    let inv = ref_span / 255.0;
    opened.into_iter().map(|v| min_v + v * inv).collect()
}

// ---------------------------------------------------------------------------
// 4. Automated Lane Detection & Viterbi Curved-Lane Spine Tracking
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrackedLane {
    pub lane_index: usize,
    pub initial_center_x: f64,
    pub lane_width_px: f64,
    /// Per-row spine X coordinate (`len == height`).
    pub spine_x: Vec<f64>,
    /// Straightened area-preserving 1D integrated profile (`len == height`).
    pub profile: Vec<f64>,
    /// Mean intensity along lane width per row (`len == height`).
    pub mean_profile: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LaneTrackingParams {
    /// If `Some`, track these exact initial lane center X positions; if `None`, auto-detect.
    pub initial_centers_x: Option<Vec<f64>>,
    pub lane_width_px: f64,
    pub max_lateral_shift_px: usize,
    pub strip_stride_px: usize,
    pub lambda_slope: f64,
    pub lambda_curvature: f64,
}

impl Default for LaneTrackingParams {
    fn default() -> Self {
        Self {
            initial_centers_x: None,
            lane_width_px: 64.0,
            max_lateral_shift_px: 20,
            strip_stride_px: 16,
            lambda_slope: 2.0,
            lambda_curvature: 4.0,
        }
    }
}

fn gaussian_smooth_1d(data: &[f64], sigma: f64) -> Vec<f64> {
    let n = data.len();
    if n <= 1 || sigma <= 0.1 {
        return data.to_vec();
    }
    let r = (det_ceil(3.0 * sigma) as usize).max(1);
    let mut k = vec![0.0_f64; 2 * r + 1];
    let mut ksum = 0.0;
    for (i, slot) in k.iter_mut().enumerate() {
        let d = (i as isize - r as isize) as f64;
        let w = det_exp(-(d * d) / (2.0 * sigma * sigma));
        *slot = w;
        ksum += w;
    }
    for w in &mut k {
        *w /= ksum;
    }
    let mut out = vec![0.0_f64; n];
    for (i, slot) in out.iter_mut().enumerate() {
        let mut s = 0.0;
        for (j, &w) in k.iter().enumerate() {
            let idx = (i as isize + j as isize - r as isize).clamp(0, (n - 1) as isize) as usize;
            s += data[idx] * w;
        }
        *slot = s;
    }
    out
}

/// Build top-8% positive column signal profile along `[y_top, y_bot)` for lane detection
/// (sensitive even to lanes carrying a single thin horizontal band).
fn lane_column_signal_profile(bg_subtracted: &[f64], width: usize, height: usize) -> Vec<f64> {
    let y_top = height / 20;
    let y_bot = (height - y_top).max(y_top + 1).min(height);
    let rows = y_bot - y_top;
    let top_k = ((rows as f64) * 0.08).ceil() as usize;
    let top_k = top_k.clamp(1, rows).max(3.min(rows));

    let mut h_proj = vec![0.0_f64; width];
    let mut col = Vec::with_capacity(rows);
    for x in 0..width {
        col.clear();
        for y in y_top..y_bot {
            let v = bg_subtracted[y * width + x];
            col.push(if v.is_finite() { v.max(0.0) } else { 0.0 });
        }
        col.sort_by(f64::total_cmp);
        let start = col.len().saturating_sub(top_k);
        let mut s = NeumaierSum::new();
        for &v in &col[start..] {
            s.add(v);
        }
        h_proj[x] = s.total() / ((col.len() - start).max(1) as f64);
    }
    h_proj
}

/// Estimate characteristic lane width in pixels from the first prominent periodic lag
/// of the 1D horizontal column-signal autocorrelation.
pub fn estimate_lane_width_px(bg_subtracted: &[f64], width: usize, height: usize) -> f64 {
    if width < 24 || height == 0 || width.checked_mul(height) != Some(bg_subtracted.len()) {
        return (width as f64 * 0.15).clamp(8.0, 64.0);
    }
    let raw = lane_column_signal_profile(bg_subtracted, width, height);
    let smooth = gaussian_smooth_1d(&raw, ((width as f64) * 0.008).clamp(1.2, 4.0));
    let mean = smooth.iter().sum::<f64>() / (width as f64);
    let centered: Vec<f64> = smooth.iter().map(|&v| v - mean).collect();
    let var: f64 = centered.iter().map(|&v| v * v).sum();
    if var < 1e-12 {
        return (width as f64 * 0.12).clamp(12.0, 64.0);
    }

    let lag_min = (width / 24).max(10);
    let lag_max = (width / 3).max(lag_min + 2).min(width.saturating_sub(2));
    let mut acf = vec![0.0_f64; lag_max + 1];
    for lag in 1..=lag_max {
        let mut num = 0.0;
        for x in 0..(width - lag) {
            num += centered[x] * centered[x + lag];
        }
        acf[lag] = num / var;
    }

    // Find first prominent local maximum of autocorrelation >= lag_min
    let mut best_lag = None;
    let mut best_acf = 0.15_f64;
    for lag in lag_min..lag_max {
        if acf[lag] >= acf[lag - 1] && acf[lag] > acf[lag + 1] && acf[lag] > best_acf {
            best_acf = acf[lag];
            best_lag = Some(lag);
            // Stop at the first strong fundamental pitch peak so harmonics don't override
            if acf[lag] > 0.25 {
                break;
            }
        }
    }
    let pitch = best_lag.unwrap_or((width / 8).max(16)) as f64;
    (0.72 * pitch).clamp(12.0, ((width as f64) / 3.0).max(12.0))
}

/// Auto-detect lane X centers from a background-subtracted blot/gel image using a
/// top-8% positive column signal profile, lower-quartile valley baseline, and peak prominence
/// filtering (robust across sparse 1-band blots, dense 12-lane blots, and 8-bit/16-bit gels).
/// Pass `approx_lane_width_px <= 0.0` to auto-estimate lane pitch from 1D autocorrelation.
pub fn detect_lane_centers(
    bg_subtracted: &[f64],
    width: usize,
    height: usize,
    approx_lane_width_px: f64,
) -> EngineResult<Vec<f64>> {
    if width == 0 || height == 0 || width.checked_mul(height) != Some(bg_subtracted.len()) {
        return Err(EngineError::DimensionMismatch {
            expected: format!("{}x{}", width, height),
            actual: bg_subtracted.len().to_string(),
        });
    }
    if !approx_lane_width_px.is_finite() || approx_lane_width_px < 0.0 {
        return Err(EngineError::InvalidInput(
            "approx_lane_width_px must be finite and >= 0.0 (0 = auto)".into(),
        ));
    }

    let eff_lane_w = if approx_lane_width_px <= 0.0 {
        estimate_lane_width_px(bg_subtracted, width, height)
    } else if width >= 64 && approx_lane_width_px > (width as f64) * 0.20 {
        // Prevent overly-wide default lane width (e.g. 64 px on a 276 px gel) from merging lanes
        estimate_lane_width_px(bg_subtracted, width, height)
            .min((width as f64) * 0.20)
            .max(12.0)
    } else {
        approx_lane_width_px
    };

    let h_proj = lane_column_signal_profile(bg_subtracted, width, height);
    let sigma = (0.14 * eff_lane_w).clamp(1.5, 10.0);
    let smooth = gaussian_smooth_1d(&h_proj, sigma);

    let p15 = percentile_f64(&smooth, 15.0).unwrap_or(0.0);
    let p95 = percentile_f64(&smooth, 95.0).unwrap_or(0.0);
    let span = (p95 - p15).max(0.0);
    if span <= 1e-6 {
        return Ok(Vec::new());
    }
    let threshold = p15 + 0.18 * span;
    let min_prominence = 0.10 * span;
    let min_dist = (0.55 * eff_lane_w).max(8.0) as usize;

    let mut candidates: Vec<(usize, f64)> = Vec::new();
    for x in 1..(width.saturating_sub(1)) {
        if smooth[x] >= threshold && smooth[x] >= smooth[x - 1] && smooth[x] > smooth[x + 1] {
            // Compute local prominence relative to surrounding valleys within +/- min_dist
            let l_lo = x.saturating_sub(min_dist);
            let r_hi = (x + min_dist).min(width - 1);
            let left_min = smooth[l_lo..x].iter().copied().fold(smooth[x], f64::min);
            let right_min = smooth[(x + 1)..=r_hi]
                .iter()
                .copied()
                .fold(smooth[x], f64::min);
            let prominence = smooth[x] - left_min.max(right_min);
            if prominence >= min_prominence || smooth[x] >= p15 + 0.40 * span {
                candidates.push((x, smooth[x]));
            }
        }
    }
    // Greedy non-maximum suppression by peak height, then sort left-to-right
    candidates.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let mut kept: Vec<usize> = Vec::new();
    for (x, _) in candidates {
        if kept.iter().all(|&kx| kx.abs_diff(x) >= min_dist) {
            kept.push(x);
        }
    }
    kept.sort_unstable();
    Ok(kept.into_iter().map(|x| x as f64).collect())
}

fn sample_bilinear(image: &[f64], width: usize, height: usize, x: f64, y: f64) -> f64 {
    let xc = x.clamp(0.0, (width - 1) as f64);
    let yc = y.clamp(0.0, (height - 1) as f64);
    let x0 = det_floor(xc) as usize;
    let y0 = det_floor(yc) as usize;
    let x1 = (x0 + 1).min(width - 1);
    let y1 = (y0 + 1).min(height - 1);
    let wx = xc - (x0 as f64);
    let wy = yc - (y0 as f64);
    let v00 = image[y0 * width + x0];
    let v10 = image[y0 * width + x1];
    let v01 = image[y1 * width + x0];
    let v11 = image[y1 * width + x1];
    let top = v00 * (1.0 - wx) + v10 * wx;
    let bot = v01 * (1.0 - wx) + v11 * wx;
    top * (1.0 - wy) + bot * wy
}

/// Track curved / smiling lanes using Viterbi dynamic programming with slope + curvature
/// regularization and coupled non-crossing monotonicity enforcement, then extract
/// area-preserving straightened 1D profiles along each lane spine.
pub fn track_curved_lanes(
    bg_subtracted: &[f64],
    width: usize,
    height: usize,
    params: &LaneTrackingParams,
) -> EngineResult<Vec<TrackedLane>> {
    if width == 0 || height == 0 || width.checked_mul(height) != Some(bg_subtracted.len()) {
        return Err(EngineError::DimensionMismatch {
            expected: format!("{}x{}", width, height),
            actual: bg_subtracted.len().to_string(),
        });
    }
    if !params.lane_width_px.is_finite() || params.lane_width_px < 0.0 {
        return Err(EngineError::InvalidInput(
            "lane_width_px must be finite and >= 0.0 (0 = auto)".into(),
        ));
    }

    let auto_detected_centers = params
        .initial_centers_x
        .as_ref()
        .map(|c| c.is_empty())
        .unwrap_or(true);
    let mut centers = match &params.initial_centers_x {
        Some(c) if !c.is_empty() => c.clone(),
        _ => detect_lane_centers(bg_subtracted, width, height, params.lane_width_px)?,
    };
    if centers.is_empty() {
        return Err(EngineError::EmptyData("no lanes detected".into()));
    }
    if centers.iter().any(|c| !c.is_finite()) {
        return Err(EngineError::InvalidInput(
            "all initial lane centers must be finite".into(),
        ));
    }
    centers.sort_by(f64::total_cmp);

    let mut eff_lane_width = if params.lane_width_px < 1.0 {
        estimate_lane_width_px(bg_subtracted, width, height)
    } else {
        params.lane_width_px
    };
    if auto_detected_centers && centers.len() >= 2 {
        let gaps: Vec<f64> = centers.windows(2).map(|w| w[1] - w[0]).collect();
        if let Some(med_gap) = median_f64(&gaps) {
            if med_gap > 4.0 && eff_lane_width > 0.85 * med_gap {
                eff_lane_width = (0.85 * med_gap).max(8.0);
            }
        }
    }

    let stride = params.strip_stride_px.clamp(4, height.max(4));
    let mut strip_ys: Vec<usize> = (0..height).step_by(stride).collect();
    if *strip_ys.last().unwrap_or(&0) != height - 1 {
        strip_ys.push(height - 1);
    }
    let m = strip_ys.len();
    let max_shift = params.max_lateral_shift_px;
    let num_states = 2 * max_shift + 1;
    let half_w = (eff_lane_width * 0.5).max(2.0);
    let half_w_i = det_round(half_w) as isize;

    // Normalize data term scale so regularization weights are invariant to bit depth
    let global_sigma = mad_sigma_f64(bg_subtracted).unwrap_or(1.0).max(1.0);

    // Track each lane spine independently via Viterbi DP across strips
    let mut strip_spines: Vec<Vec<f64>> = Vec::with_capacity(centers.len());
    for &x0 in &centers {
        let base_x = det_round(x0) as isize;
        // Precompute matched-filter strip score C(m, state)
        let mut scores = vec![vec![0.0_f64; num_states]; m];
        for (si, &cy) in strip_ys.iter().enumerate() {
            let y_lo = cy.saturating_sub(stride / 2);
            let y_hi = (cy + stride / 2).min(height - 1);
            for (state, score_slot) in scores[si].iter_mut().enumerate() {
                let offset = state as isize - max_shift as isize;
                let cx = (base_x + offset).clamp(0, (width - 1) as isize);
                let x_lo = (cx - half_w_i).max(0) as usize;
                let x_hi = (cx + half_w_i).min((width - 1) as isize) as usize;
                let mut sum = 0.0;
                let mut cnt = 0.0;
                for y in y_lo..=y_hi {
                    for x in x_lo..=x_hi {
                        sum += bg_subtracted[y * width + x].max(0.0);
                        cnt += 1.0;
                    }
                }
                *score_slot = if cnt > 0.0 {
                    (sum / cnt) / global_sigma
                } else {
                    0.0
                };
            }
        }

        // First-order + second-order smoothness Viterbi over (prev_state, cur_state)
        // To keep state-space fast (O(M * S^2)), track best predecessor per state and add
        // approximate curvature from best predecessor's predecessor.
        let mut dp = vec![vec![f64::INFINITY; num_states]; m];
        let mut parent = vec![vec![max_shift; num_states]; m];

        for s in 0..num_states {
            let dev = (s as isize - max_shift as isize) as f64;
            dp[0][s] = -scores[0][s] + 0.1 * params.lambda_slope * dev * dev;
        }
        for si in 1..m {
            for s in 0..num_states {
                let mut best_cost = f64::INFINITY;
                let mut best_p = max_shift;
                for p in 0..num_states {
                    let dx1 = (s as isize - p as isize) as f64;
                    let mut cost = dp[si - 1][p] + params.lambda_slope * dx1 * dx1;
                    if si >= 2 {
                        let pp = parent[si - 1][p];
                        let d2 = (s as isize - 2 * p as isize + pp as isize) as f64;
                        cost += params.lambda_curvature * d2 * d2;
                    }
                    if cost < best_cost {
                        best_cost = cost;
                        best_p = p;
                    }
                }
                dp[si][s] = best_cost - scores[si][s];
                parent[si][s] = best_p;
            }
        }

        // Backtrack minimum-energy path
        let mut best_last = max_shift;
        let mut best_val = f64::INFINITY;
        for (s, &v) in dp[m - 1].iter().enumerate() {
            if v < best_val {
                best_val = v;
                best_last = s;
            }
        }
        let mut path = vec![0usize; m];
        path[m - 1] = best_last;
        for si in (1..m).rev() {
            path[si - 1] = parent[si][path[si]];
        }
        let xs: Vec<f64> = path
            .into_iter()
            .map(|s| (x0 + (s as isize - max_shift as isize) as f64).clamp(0.0, (width - 1) as f64))
            .collect();
        strip_spines.push(xs);
    }

    // Coupled non-crossing monotonicity enforcement across lanes at every strip via
    // exact Pool Adjacent Violators (PAV) projected isotonic regression.
    let num_lanes = strip_spines.len();
    if num_lanes >= 2 {
        let max_x = (width - 1) as f64;
        let requested_gap = (0.5 * eff_lane_width).max(4.0);
        let eff_gap = requested_gap.min(max_x / ((num_lanes - 1) as f64));
        let max_z = (max_x - ((num_lanes - 1) as f64) * eff_gap).max(0.0);

        for si in 0..m {
            let mut blocks: Vec<(f64, usize)> = Vec::with_capacity(num_lanes);
            for (l, spine) in strip_spines.iter().enumerate() {
                let z = spine[si] - (l as f64) * eff_gap;
                blocks.push((z, 1));
                while blocks.len() >= 2 {
                    let b_len = blocks.len();
                    let prev = blocks[b_len - 2];
                    let curr = blocks[b_len - 1];
                    if prev.0 / (prev.1 as f64) > curr.0 / (curr.1 as f64) {
                        blocks.pop();
                        blocks[b_len - 2] = (prev.0 + curr.0, prev.1 + curr.1);
                    } else {
                        break;
                    }
                }
            }
            let mut l = 0usize;
            for (sum, cnt) in blocks {
                let z_iso = (sum / (cnt as f64)).clamp(0.0, max_z);
                for _ in 0..cnt {
                    strip_spines[l][si] = (z_iso + (l as f64) * eff_gap).clamp(0.0, max_x);
                    l += 1;
                }
            }
        }
    }

    // Interpolate per-row spine X and extract area-preserving straightened 1D profiles
    let n_samples = (det_round(eff_lane_width) as usize).max(3);
    let mut tracked = Vec::with_capacity(centers.len());
    for (lane_idx, &x0) in centers.iter().enumerate() {
        let mut spine_x = vec![x0; height];
        if m == 1 {
            spine_x[0] = strip_spines[lane_idx][0];
        } else {
            for seg in 0..(m - 1) {
                let y_a = strip_ys[seg];
                let y_b = strip_ys[seg + 1];
                let x_a = strip_spines[lane_idx][seg];
                let x_b = strip_spines[lane_idx][seg + 1];
                let span = (y_b - y_a).max(1) as f64;
                for (y, slot) in spine_x.iter_mut().enumerate().take(y_b + 1).skip(y_a) {
                    let t = ((y - y_a) as f64) / span;
                    *slot = x_a * (1.0 - t) + x_b * t;
                }
            }
        }
        // Smooth spine gently for subpixel continuity
        let spine_smooth = gaussian_smooth_1d(&spine_x, (stride as f64) * 0.5);

        let mut profile = vec![0.0_f64; height];
        let mut mean_profile = vec![0.0_f64; height];
        let dx_step = eff_lane_width / (n_samples as f64);
        for y in 0..height {
            let cx = spine_smooth[y];
            let mut sum = NeumaierSum::new();
            for s in 0..n_samples {
                let off = -0.5 * eff_lane_width + ((s as f64) + 0.5) * dx_step;
                sum.add(sample_bilinear(
                    bg_subtracted,
                    width,
                    height,
                    cx + off,
                    y as f64,
                ));
            }
            let mean_v = sum.total() / (n_samples as f64);
            mean_profile[y] = mean_v;
            // By Cavalieri's principle, horizontal slice integration across constant width
            // preserves exact 2D band area without arc-length over-weighting.
            profile[y] = sum.total() * dx_step;
        }

        tracked.push(TrackedLane {
            lane_index: lane_idx + 1,
            initial_center_x: x0,
            lane_width_px: eff_lane_width,
            spine_x: spine_smooth,
            profile,
            mean_profile,
        });
    }

    Ok(tracked)
}

// ---------------------------------------------------------------------------
// 5. BIC-Gated 1D Gaussian Multi-Peak Deconvolution (Levenberg-Marquardt)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeconvolvedPeak {
    pub center_y: f64,
    pub amplitude: f64,
    pub sigma: f64,
    pub fwhm: f64,
    pub area: f64,
    pub snr: f64,
    pub cluster_y_start: usize,
    pub cluster_y_end: usize,
    pub cluster_r_squared: f64,
    pub cluster_rmse: f64,
    pub cluster_bic: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PeakDeconvParams {
    pub min_snr: f64,
    pub min_sigma_px: f64,
    pub max_sigma_px: f64,
    pub max_peaks_per_cluster: usize,
    pub delta_bic_threshold: f64,
    pub smooth_sigma_px: f64,
}

impl Default for PeakDeconvParams {
    fn default() -> Self {
        Self {
            min_snr: 3.0,
            min_sigma_px: 1.2,
            max_sigma_px: 40.0,
            max_peaks_per_cluster: 4,
            delta_bic_threshold: -10.0,
            smooth_sigma_px: 1.5,
        }
    }
}

#[derive(Clone, Debug)]
struct GaussParam {
    amp: f64,
    mu: f64,
    sigma: f64,
}

fn eval_multi_gauss(y: f64, peaks: &[GaussParam]) -> f64 {
    let mut s = 0.0;
    for p in peaks {
        let d = (y - p.mu) / p.sigma;
        s += p.amp * det_exp(-0.5 * d * d);
    }
    s
}

fn fit_multi_gaussian_lm(
    ys: &[f64],
    vals: &[f64],
    init: &[GaussParam],
    y_min: f64,
    y_max: f64,
    sigma_min: f64,
    sigma_max: f64,
) -> (Vec<GaussParam>, f64) {
    let k = init.len();
    let n = ys.len();
    let m = 3 * k;
    let mut cur = init.to_vec();

    let calc_rss = |params: &[GaussParam]| -> f64 {
        let mut rss = NeumaierSum::new();
        for i in 0..n {
            let r = eval_multi_gauss(ys[i], params) - vals[i];
            rss.add(r * r);
        }
        rss.total()
    };

    let mut cur_rss = calc_rss(&cur);
    let mut lambda = 1e-2_f64;

    for _iter in 0..40 {
        let mut jtj = vec![0.0_f64; m * m];
        let mut jtr = vec![0.0_f64; m];
        let mut j_row = vec![0.0_f64; m];

        for i in 0..n {
            let y = ys[i];
            let pred = eval_multi_gauss(y, &cur);
            let res = pred - vals[i];
            for (pk_idx, p) in cur.iter().enumerate() {
                let inv_s = 1.0 / p.sigma;
                let d = (y - p.mu) * inv_s;
                let g = det_exp(-0.5 * d * d);
                let base = 3 * pk_idx;
                j_row[base] = g;
                j_row[base + 1] = p.amp * g * d * inv_s;
                j_row[base + 2] = p.amp * g * d * d * inv_s;
            }
            for r in 0..m {
                jtr[r] -= j_row[r] * res;
                for c in r..m {
                    jtj[r * m + c] += j_row[r] * j_row[c];
                }
            }
        }
        for r in 0..m {
            for c in 0..r {
                jtj[r * m + c] = jtj[c * m + r];
            }
            let diag = jtj[r * m + r];
            jtj[r * m + r] = diag + lambda * diag.max(1e-6);
        }

        let Some(delta) = solve_linear_system(&jtj, &jtr, m) else {
            lambda *= 10.0;
            continue;
        };

        let mut cand = cur.clone();
        let mut max_rel_step = 0.0_f64;
        for (pk_idx, p) in cand.iter_mut().enumerate() {
            let base = 3 * pk_idx;
            let da = delta[base];
            let dm = delta[base + 1];
            let ds = delta[base + 2];
            max_rel_step = max_rel_step
                .max(det_fabs(da) / p.amp.abs().max(1.0))
                .max(det_fabs(dm))
                .max(det_fabs(ds));
            p.amp = (p.amp + da).max(1e-6);
            p.mu = (p.mu + dm).clamp(y_min, y_max);
            p.sigma = (p.sigma + ds).clamp(sigma_min, sigma_max);
        }

        let cand_rss = calc_rss(&cand);
        if cand_rss < cur_rss {
            cur = cand;
            let improvement = (cur_rss - cand_rss) / cur_rss.max(1e-12);
            cur_rss = cand_rss;
            lambda = (lambda * 0.3).max(1e-7);
            if improvement < 1e-8 || max_rel_step < 1e-6 {
                break;
            }
        } else {
            lambda = (lambda * 5.0).min(1e8);
        }
    }

    (cur, cur_rss)
}

/// Deconvolve 1D bands in a background-subtracted lane profile using noise-gated peak/shoulder
/// detection, damped Levenberg-Marquardt multi-Gaussian fitting, BIC model selection
/// (`delta_bic <= -10.0`), and the Rayleigh resolution floor.
pub fn deconvolve_lane_peaks(
    profile: &[f64],
    params: &PeakDeconvParams,
) -> EngineResult<Vec<DeconvolvedPeak>> {
    let n = profile.len();
    if n < 5 {
        return Err(EngineError::EmptyData(
            "lane profile too short for peak deconvolution".into(),
        ));
    }
    if !params.min_sigma_px.is_finite()
        || !params.max_sigma_px.is_finite()
        || !params.min_snr.is_finite()
        || !params.smooth_sigma_px.is_finite()
        || !params.delta_bic_threshold.is_finite()
        || params.min_sigma_px <= 0.0
        || params.min_sigma_px > params.max_sigma_px
        || !(0.0..=128.0).contains(&params.smooth_sigma_px)
        || params.min_snr < 0.0
    {
        return Err(EngineError::InvalidInput(
            "invalid PeakDeconvParams: sigma bounds, min_snr, smooth_sigma_px (0..=128), and delta_bic_threshold must be finite with 0 < min_sigma_px <= max_sigma_px".into(),
        ));
    }
    if profile.iter().any(|v| !v.is_finite()) {
        return Err(EngineError::NumericalError(
            "lane profile contains non-finite values".into(),
        ));
    }

    // Early-return on flat (including flat positive or saturated) lanes before baseline/noise estimation
    let min_val = profile.iter().copied().fold(f64::INFINITY, f64::min);
    let max_val = profile.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let dyn_span = max_val - min_val;
    if !min_val.is_finite()
        || !max_val.is_finite()
        || !dyn_span.is_finite()
        || dyn_span <= 1e-12 * max_val.abs().max(1.0)
    {
        return Ok(Vec::new());
    }

    // Difference MAD noise scale estimator: preserves exact lag-1 MAD on smooth noiseless profiles
    // while upgrading to multi-lag & half-rectified estimation when oscillatory film grain is present.
    let diffs1: Vec<f64> = profile.windows(2).map(|w| w[1] - w[0]).collect();
    let mut noise_sigma = mad_sigma_f64(&diffs1).unwrap_or(0.0) / SQRT_2;

    let slope_eps = 1e-12 * dyn_span.max(1.0);
    let mut sign_flips = 0usize;
    let mut prev_sign = 0i8;
    for &d in &diffs1 {
        let s = if d > slope_eps {
            1i8
        } else if d < -slope_eps {
            -1i8
        } else {
            0i8
        };
        if s != 0 {
            if prev_sign != 0 && s != prev_sign {
                sign_flips += 1;
            }
            prev_sign = s;
        }
    }

    if sign_flips >= 8 {
        let p55 = percentile_f64(profile, 55.0).unwrap_or(max_val);
        for &lag in &[3usize, 6usize] {
            if n > lag + 2 {
                // Restrict multi-lag differences to lower-55% background-like rows so dense
                // multi-band MW/DNA ladder lanes do not poison the noise floor with inter-band
                // peak slopes; divide by 0.635 to correct for lower-55% normal truncation.
                let dk: Vec<f64> = profile
                    .windows(lag + 1)
                    .filter(|w| w[0] <= p55 && w[lag] <= p55)
                    .map(|w| w[lag] - w[0])
                    .collect();
                if dk.len() >= 8 {
                    let s_k = (mad_sigma_f64(&dk).unwrap_or(0.0) / SQRT_2) / 0.635;
                    if s_k > noise_sigma {
                        noise_sigma = s_k;
                    }
                }
            }
        }
        let floor_eps = min_val + slope_eps;
        let p05 = percentile_f64(profile, 5.0).unwrap_or(min_val);
        let p35 = percentile_f64(profile, 35.0).unwrap_or(min_val);
        if (noise_sigma < 1e-9 || (p35 - p05) <= slope_eps) && n > 10 {
            let nz_diffs: Vec<f64> = profile
                .windows(7)
                .filter(|w| w[0] > floor_eps || w[6] > floor_eps)
                .map(|w| w[6] - w[0])
                .collect();
            if nz_diffs.len() >= 8 {
                let s_nz = mad_sigma_f64(&nz_diffs).unwrap_or(0.0);
                if s_nz > noise_sigma {
                    noise_sigma = s_nz;
                }
            }
        }
    }
    if noise_sigma < 1e-9 {
        // Noiseless synthetic profile fallback
        noise_sigma = (dyn_span * 1e-4).max(1e-6);
    }

    let smooth = gaussian_smooth_1d(profile, params.smooth_sigma_px);
    let baseline = percentile_f64(&smooth, 10.0).unwrap_or(0.0);
    let detect_floor = baseline + (params.min_snr * 0.5) * noise_sigma;
    let peak_gate = baseline + params.min_snr * noise_sigma;

    // Partition into contiguous above-floor clusters
    let mut clusters: Vec<(usize, usize)> = Vec::new();
    let mut i = 0;
    while i < n {
        if smooth[i] > detect_floor {
            let start = i;
            let mut peak_max = smooth[i];
            while i < n && smooth[i] > detect_floor {
                if smooth[i] > peak_max {
                    peak_max = smooth[i];
                }
                i += 1;
            }
            let end = i - 1;
            if peak_max >= peak_gate && end >= start + 2 {
                let pad_start = start.saturating_sub(2);
                let pad_end = (end + 2).min(n - 1);
                clusters.push((pad_start, pad_end));
            }
        } else {
            i += 1;
        }
    }

    let mut results = Vec::new();
    let fwhm_factor = 2.0 * det_sqrt(2.0 * det_ln(2.0));
    let sqrt_2pi = det_sqrt(2.0 * PI);

    for (c_start, c_end) in clusters {
        let ys: Vec<f64> = (c_start..=c_end).map(|y| y as f64).collect();
        let vals: Vec<f64> = profile[c_start..=c_end]
            .iter()
            .map(|&v| (v - baseline).max(0.0))
            .collect();
        let cl_len = ys.len();
        if cl_len < 3 {
            continue;
        }

        // Initial 1-peak guess at maximum
        let (max_idx, &max_y_val) = vals
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap();
        let init_sigma = ((cl_len as f64) * 0.2).clamp(params.min_sigma_px, params.max_sigma_px);
        let init1 = vec![GaussParam {
            amp: max_y_val.max(1e-6),
            mu: ys[max_idx],
            sigma: init_sigma,
        }];

        let (mut best_peaks, mut best_rss) = fit_multi_gaussian_lm(
            &ys,
            &vals,
            &init1,
            c_start as f64,
            c_end as f64,
            params.min_sigma_px,
            params.max_sigma_px,
        );
        let n_f = cl_len as f64;
        let mut best_bic = n_f * det_ln((best_rss / n_f).max(1e-18)) + 3.0 * det_ln(n_f);

        // Detect flat-top clipped / saturated single-band plateaus so BIC does not shatter a single
        // boxcar-clipped band into 4-14 edge-fitting sub-Gaussians.
        let s_cluster: Vec<f64> = smooth[c_start..=c_end]
            .iter()
            .map(|&v| (v - baseline).max(0.0))
            .collect();
        let max_s_val = s_cluster.iter().copied().fold(0.0_f64, f64::max);
        let plateau_tol = (2.5 * noise_sigma).max(0.015 * max_y_val);
        let mut max_plateau_run = 0usize;
        let mut cur_run = 0usize;
        for &v in &vals {
            if max_y_val - v <= plateau_tol {
                cur_run += 1;
                if cur_run > max_plateau_run {
                    max_plateau_run = cur_run;
                }
            } else {
                cur_run = 0;
            }
        }
        // Check if smoothed cluster has any genuine interior valley (> 4% dip + > 2*noise)
        let mut has_interior_valley = false;
        if cl_len >= 5 && max_s_val > 0.0 {
            let mut prefix_max = s_cluster[0];
            let mut suffix_max = vec![0.0_f64; cl_len];
            suffix_max[cl_len - 1] = s_cluster[cl_len - 1];
            for k in (0..(cl_len - 1)).rev() {
                suffix_max[k] = suffix_max[k + 1].max(s_cluster[k]);
            }
            let min_dip = (2.5 * noise_sigma).max(0.04 * max_s_val);
            for k in 1..(cl_len - 1) {
                prefix_max = prefix_max.max(s_cluster[k - 1]);
                let flank = prefix_max.min(suffix_max[k + 1]);
                if flank - s_cluster[k] > min_dip {
                    has_interior_valley = true;
                    break;
                }
            }
        }
        let is_unimodal_flattop = max_plateau_run >= 5 && !has_interior_valley;

        // Collect distinct interior local maxima of the smoothed cluster to escape symmetric
        // bimodal local minima when adding peaks to a wide 1-Gaussian fit.
        let mut local_maxima: Vec<usize> = Vec::new();
        for k in 1..cl_len.saturating_sub(1) {
            if s_cluster[k] >= s_cluster[k - 1] && s_cluster[k] > s_cluster[k + 1] {
                local_maxima.push(k);
            }
        }
        local_maxima.sort_by(|&a, &b| s_cluster[b].total_cmp(&s_cluster[a]));

        // Iteratively try adding another peak at largest positive residual, gated by BIC + Rayleigh floor
        while !is_unimodal_flattop
            && best_peaks.len() < params.max_peaks_per_cluster
            && cl_len > 3 * (best_peaks.len() + 1) + 1
        {
            let mut max_res = f64::NEG_INFINITY;
            let mut max_res_idx = 0usize;
            for idx in 0..cl_len {
                let res = vals[idx] - eval_multi_gauss(ys[idx], &best_peaks);
                if res > max_res {
                    max_res = res;
                    max_res_idx = idx;
                }
            }
            if max_res < params.min_snr * noise_sigma * 0.5 {
                break;
            }
            let target_k = best_peaks.len() + 1;
            let mut cand_init = best_peaks.clone();
            cand_init.push(GaussParam {
                amp: max_res.max(1e-6),
                mu: ys[max_res_idx],
                sigma: (init_sigma * 0.7).clamp(params.min_sigma_px, params.max_sigma_px),
            });

            let (mut cand_peaks, mut cand_rss) = fit_multi_gaussian_lm(
                &ys,
                &vals,
                &cand_init,
                c_start as f64,
                c_end as f64,
                params.min_sigma_px,
                params.max_sigma_px,
            );

            if local_maxima.len() >= target_k {
                let mode_sigma = ((cl_len as f64 / target_k as f64) * 0.22)
                    .clamp(params.min_sigma_px, params.max_sigma_px);
                let lmax_init: Vec<GaussParam> = local_maxima
                    .iter()
                    .take(target_k)
                    .map(|&idx| GaussParam {
                        amp: vals[idx].max(1e-6),
                        mu: ys[idx],
                        sigma: mode_sigma,
                    })
                    .collect();
                let (lm_peaks, lm_rss) = fit_multi_gaussian_lm(
                    &ys,
                    &vals,
                    &lmax_init,
                    c_start as f64,
                    c_end as f64,
                    params.min_sigma_px,
                    params.max_sigma_px,
                );
                if lm_rss < cand_rss {
                    cand_peaks = lm_peaks;
                    cand_rss = lm_rss;
                }
            }

            // Check Rayleigh resolution floor across all peak pairs
            let mut rayleigh_ok = true;
            for a in 0..cand_peaks.len() {
                for b in (a + 1)..cand_peaks.len() {
                    let min_fwhm = fwhm_factor * cand_peaks[a].sigma.min(cand_peaks[b].sigma);
                    if det_fabs(cand_peaks[a].mu - cand_peaks[b].mu) < 0.75 * min_fwhm {
                        rayleigh_ok = false;
                        break;
                    }
                }
                if !rayleigh_ok {
                    break;
                }
            }
            if !rayleigh_ok {
                break;
            }

            let p_count = (3 * cand_peaks.len()) as f64;
            let cand_bic = n_f * det_ln((cand_rss / n_f).max(1e-18)) + p_count * det_ln(n_f);
            if cand_bic - best_bic <= params.delta_bic_threshold {
                best_peaks = cand_peaks;
                best_rss = cand_rss;
                best_bic = cand_bic;
            } else {
                break;
            }
        }

        // Compute cluster R^2 and RMSE
        let mean_val = vals.iter().copied().sum::<f64>() / n_f;
        let tss: f64 = vals.iter().map(|&v| (v - mean_val) * (v - mean_val)).sum();
        let r2 = if tss > 1e-12 {
            (1.0 - best_rss / tss).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let rmse = det_sqrt(best_rss / n_f);

        best_peaks.sort_by(|a, b| a.mu.total_cmp(&b.mu));
        for pk in best_peaks {
            let snr = pk.amp / noise_sigma;
            if snr < params.min_snr {
                continue;
            }
            results.push(DeconvolvedPeak {
                center_y: pk.mu,
                amplitude: pk.amp,
                sigma: pk.sigma,
                fwhm: fwhm_factor * pk.sigma,
                area: pk.amp * pk.sigma * sqrt_2pi,
                snr,
                cluster_y_start: c_start,
                cluster_y_end: c_end,
                cluster_r_squared: r2,
                cluster_rmse: rmse,
                cluster_bic: best_bic,
            });
        }
    }

    results.sort_by(|a, b| a.center_y.total_cmp(&b.center_y));
    Ok(results)
}

// ---------------------------------------------------------------------------
// 6. Molecular-Weight (kDa) & Fragment-Length (bp) Calibration
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MwModelKind {
    LogLinear,
    Pchip,
    PointToPoint,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MwPrediction {
    pub rf: f64,
    pub mw: f64,
    pub log10_mw: f64,
    pub extrapolated: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MwCalibration {
    pub kind: MwModelKind,
    pub unit: String,
    pub rfs: Vec<f64>,
    pub log10_mws: Vec<f64>,
    /// OLS intercept & slope for `LogLinear` (`log10(MW) = a + b * Rf`).
    pub intercept: f64,
    pub slope: f64,
    /// Fritsch-Carlson Hermite node derivatives for `Pchip`.
    pub pchip_slopes: Vec<f64>,
    pub r_squared: f64,
    pub max_abs_pct_error: f64,
    /// Per-standard log10(MW) fit residuals (`pred_log10_mw - true_log10_mw`) ordered by ascending `rfs`.
    #[serde(default)]
    pub residuals: Vec<f64>,
}

/// Ordinary least squares linear standard curve fit (e.g., serial dilution linearity / protein assay).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LinearStandardCurve {
    pub slope: f64,
    pub intercept: f64,
    pub r_squared: f64,
    pub rmse: f64,
    pub residuals: Vec<f64>,
    pub pct_residuals: Vec<f64>,
}

/// Fit an OLS linear standard curve `y = intercept + slope * x` returning `r_squared` and residuals.
pub fn fit_standard_curve_linear(xs: &[f64], ys: &[f64]) -> EngineResult<LinearStandardCurve> {
    if xs.len() != ys.len() || xs.len() < 2 {
        return Err(EngineError::CalibrationError(
            "standard curve requires >= 2 matching (x, y) points".into(),
        ));
    }
    if xs.iter().any(|v| !v.is_finite()) || ys.iter().any(|v| !v.is_finite()) {
        return Err(EngineError::InvalidInput(
            "all standard curve coordinates must be finite".into(),
        ));
    }
    let n = xs.len() as f64;
    let mut sx = NeumaierSum::new();
    let mut sy = NeumaierSum::new();
    for i in 0..xs.len() {
        sx.add(xs[i]);
        sy.add(ys[i]);
    }
    let mx = sx.total() / n;
    let my = sy.total() / n;
    let mut sxx = NeumaierSum::new();
    let mut sxy = NeumaierSum::new();
    let mut syy = NeumaierSum::new();
    for i in 0..xs.len() {
        let dx = xs[i] - mx;
        let dy = ys[i] - my;
        sxx.add(dx * dx);
        sxy.add(dx * dy);
        syy.add(dy * dy);
    }
    if sxx.total() <= 1e-15 {
        return Err(EngineError::CalibrationError(
            "standard curve x coordinates must not be identical".into(),
        ));
    }
    let slope = sxy.total() / sxx.total();
    let intercept = my - slope * mx;
    let mut residuals = Vec::with_capacity(xs.len());
    let mut pct_residuals = Vec::with_capacity(xs.len());
    let mut rss = NeumaierSum::new();
    for i in 0..xs.len() {
        let pred = intercept + slope * xs[i];
        let res = pred - ys[i];
        rss.add(res * res);
        residuals.push(res);
        let pct = if det_fabs(ys[i]) > 1e-12 {
            100.0 * res / ys[i]
        } else {
            0.0
        };
        pct_residuals.push(pct);
    }
    let r_squared = if syy.total() > 1e-15 {
        (1.0 - rss.total() / syy.total()).clamp(0.0, 1.0)
    } else {
        1.0
    };
    let rmse = det_sqrt((rss.total() / n).max(0.0));
    Ok(LinearStandardCurve {
        slope,
        intercept,
        r_squared,
        rmse,
        residuals,
        pct_residuals,
    })
}

/// Compute Relative Front $R_f \in [0, 1]$ from pixel migration position.
#[inline]
pub fn compute_rf(y: f64, y_top: f64, y_front: f64) -> EngineResult<f64> {
    let span = y_front - y_top;
    if !span.is_finite() || det_fabs(span) < 1e-9 {
        return Err(EngineError::CalibrationError(
            "gel top and dye front positions must be distinct".into(),
        ));
    }
    Ok((y - y_top) / span)
}

fn compute_pchip_slopes(xs: &[f64], ys: &[f64]) -> Vec<f64> {
    let n = xs.len();
    if n < 2 {
        return vec![0.0; n];
    }
    if n == 2 {
        let s = (ys[1] - ys[0]) / (xs[1] - xs[0]);
        return vec![s, s];
    }
    let mut h = vec![0.0_f64; n - 1];
    let mut delta = vec![0.0_f64; n - 1];
    for i in 0..(n - 1) {
        h[i] = xs[i + 1] - xs[i];
        delta[i] = (ys[i + 1] - ys[i]) / h[i];
    }

    let mut d = vec![0.0_f64; n];
    // Interior Fritsch-Carlson weighted harmonic mean
    for k in 1..(n - 1) {
        if delta[k - 1] * delta[k] > 0.0 {
            let w1 = 2.0 * h[k] + h[k - 1];
            let w2 = h[k] + 2.0 * h[k - 1];
            d[k] = (w1 + w2) / (w1 / delta[k - 1] + w2 / delta[k]);
        } else {
            d[k] = 0.0;
        }
    }

    // One-sided shape-preserving endpoint formulas (SciPy PchipInterpolator exact rule)
    let edge_slope = |h0: f64, h1: f64, m0: f64, m1: f64| -> f64 {
        let mut s = ((2.0 * h0 + h1) * m0 - h0 * m1) / (h0 + h1);
        if s.signum() != m0.signum() {
            s = 0.0;
        } else if m0.signum() != m1.signum() && det_fabs(s) > 3.0 * det_fabs(m0) {
            s = 3.0 * m0;
        }
        s
    };
    d[0] = edge_slope(h[0], h[1], delta[0], delta[1]);
    d[n - 1] = edge_slope(h[n - 2], h[n - 3], delta[n - 2], delta[n - 3]);
    d
}

/// Fit a molecular-weight (`kDa`) or fragment-length (`bp`) ladder calibration curve
/// from `(rf, mw)` standard pairs.
pub fn fit_mw_calibration(
    standards: &[(f64, f64)],
    kind: MwModelKind,
    unit: impl Into<String>,
) -> EngineResult<MwCalibration> {
    if standards.len() < 2 {
        return Err(EngineError::CalibrationError(
            "at least 2 ladder standards are required".into(),
        ));
    }
    let mut pts: Vec<(f64, f64)> = Vec::with_capacity(standards.len());
    for &(rf, mw) in standards {
        if !rf.is_finite() || !mw.is_finite() || mw <= 0.0 {
            return Err(EngineError::CalibrationError(
                "all standards must have finite Rf and positive MW".into(),
            ));
        }
        pts.push((rf, det_log10(mw)));
    }
    pts.sort_by(|a, b| a.0.total_cmp(&b.0));
    for w in pts.windows(2) {
        if (w[1].0 - w[0].0) <= 1e-9 {
            return Err(EngineError::CalibrationError(
                "ladder standard Rf positions must be strictly distinct".into(),
            ));
        }
        // Physical electrophoresis constraint: smaller molecules migrate further (higher Rf),
        // so log10(MW) must strictly decrease with increasing Rf.
        if w[1].1 >= w[0].1 - 1e-12 {
            return Err(EngineError::CalibrationError(
                "ladder standard molecular weights must strictly decrease with increasing Rf"
                    .into(),
            ));
        }
    }

    let rfs: Vec<f64> = pts.iter().map(|p| p.0).collect();
    let zs: Vec<f64> = pts.iter().map(|p| p.1).collect();
    let n = rfs.len() as f64;
    let mean_x = rfs.iter().sum::<f64>() / n;
    let mean_z = zs.iter().sum::<f64>() / n;
    let mut sxx = NeumaierSum::new();
    let mut sxz = NeumaierSum::new();
    let mut szz = NeumaierSum::new();
    for i in 0..rfs.len() {
        let dx = rfs[i] - mean_x;
        let dz = zs[i] - mean_z;
        sxx.add(dx * dx);
        sxz.add(dx * dz);
        szz.add(dz * dz);
    }
    let slope = if sxx.total() > 1e-15 {
        sxz.total() / sxx.total()
    } else {
        0.0
    };
    let intercept = mean_z - slope * mean_x;
    let pchip_slopes = compute_pchip_slopes(&rfs, &zs);

    let mut cal = MwCalibration {
        kind,
        unit: unit.into(),
        rfs,
        log10_mws: zs,
        intercept,
        slope,
        pchip_slopes,
        r_squared: 1.0,
        max_abs_pct_error: 0.0,
        residuals: Vec::new(),
    };

    // Evaluate fit diagnostics at all standards
    let mut rss = NeumaierSum::new();
    let mut max_pct = 0.0_f64;
    let mut residuals = Vec::with_capacity(cal.rfs.len());
    for (&rf, &z_true) in cal.rfs.iter().zip(cal.log10_mws.iter()) {
        let pred = cal.predict(rf);
        let err = pred.log10_mw - z_true;
        residuals.push(err);
        rss.add(err * err);
        let mw_true = det_pow(10.0, z_true);
        let pct = 100.0 * det_fabs(pred.mw - mw_true) / mw_true;
        if pct > max_pct {
            max_pct = pct;
        }
    }
    cal.r_squared = if szz.total() > 1e-15 {
        (1.0 - rss.total() / szz.total()).clamp(0.0, 1.0)
    } else {
        1.0
    };
    cal.max_abs_pct_error = max_pct;
    cal.residuals = residuals;

    Ok(cal)
}

impl MwCalibration {
    /// Predict molecular weight (`kDa` or `bp`) at migration coordinate `rf`.
    pub fn predict(&self, rf: f64) -> MwPrediction {
        let n = self.rfs.len();
        if !rf.is_finite()
            || n < 2
            || self.log10_mws.len() != n
            || (self.kind == MwModelKind::Pchip && self.pchip_slopes.len() != n)
        {
            return MwPrediction {
                rf,
                mw: f64::NAN,
                log10_mw: f64::NAN,
                extrapolated: true,
            };
        }
        let extrapolated = rf < self.rfs[0] || rf > self.rfs[n - 1];
        let z = match self.kind {
            MwModelKind::LogLinear => self.intercept + self.slope * rf,
            MwModelKind::PointToPoint => {
                if rf <= self.rfs[0] {
                    let s = (self.log10_mws[1] - self.log10_mws[0]) / (self.rfs[1] - self.rfs[0]);
                    self.log10_mws[0] + s * (rf - self.rfs[0])
                } else if rf >= self.rfs[n - 1] {
                    let s = (self.log10_mws[n - 1] - self.log10_mws[n - 2])
                        / (self.rfs[n - 1] - self.rfs[n - 2]);
                    self.log10_mws[n - 1] + s * (rf - self.rfs[n - 1])
                } else {
                    let mut idx = 0;
                    for i in 0..(n - 1) {
                        if rf >= self.rfs[i] && rf <= self.rfs[i + 1] {
                            idx = i;
                            break;
                        }
                    }
                    let t = (rf - self.rfs[idx]) / (self.rfs[idx + 1] - self.rfs[idx]);
                    self.log10_mws[idx] * (1.0 - t) + self.log10_mws[idx + 1] * t
                }
            }
            MwModelKind::Pchip => {
                if rf <= self.rfs[0] {
                    let s = if det_fabs(self.pchip_slopes[0]) < 1e-12 {
                        (self.log10_mws[1] - self.log10_mws[0]) / (self.rfs[1] - self.rfs[0])
                    } else {
                        self.pchip_slopes[0]
                    };
                    self.log10_mws[0] + s * (rf - self.rfs[0])
                } else if rf >= self.rfs[n - 1] {
                    let s = if det_fabs(self.pchip_slopes[n - 1]) < 1e-12 {
                        (self.log10_mws[n - 1] - self.log10_mws[n - 2])
                            / (self.rfs[n - 1] - self.rfs[n - 2])
                    } else {
                        self.pchip_slopes[n - 1]
                    };
                    self.log10_mws[n - 1] + s * (rf - self.rfs[n - 1])
                } else {
                    let mut idx = 0;
                    for i in 0..(n - 1) {
                        if rf >= self.rfs[i] && rf <= self.rfs[i + 1] {
                            idx = i;
                            break;
                        }
                    }
                    let h = self.rfs[idx + 1] - self.rfs[idx];
                    let t = (rf - self.rfs[idx]) / h;
                    let t2 = t * t;
                    let t3 = t2 * t;
                    let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
                    let h10 = t3 - 2.0 * t2 + t;
                    let h01 = -2.0 * t3 + 3.0 * t2;
                    let h11 = t3 - t2;
                    h00 * self.log10_mws[idx]
                        + h10 * h * self.pchip_slopes[idx]
                        + h01 * self.log10_mws[idx + 1]
                        + h11 * h * self.pchip_slopes[idx + 1]
                }
            }
        };

        MwPrediction {
            rf,
            mw: det_pow(10.0, z),
            log10_mw: z,
            extrapolated,
        }
    }
}

// ---------------------------------------------------------------------------
// 7. Total Protein Normalization (TPN Default) + HKP CV & Invariance Audit
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NormalizationMode {
    /// Total Protein Normalization relative to maximum lane (LI-COR Empiria default).
    #[default]
    TotalProteinMax,
    /// Total Protein Normalization relative to median lane.
    TotalProteinMedian,
    /// Housekeeping Protein (requires CV & invariance audit per JBC guidelines).
    HousekeepingProtein,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BlotLaneInput {
    pub lane_index: usize,
    pub sample_id: String,
    pub condition: String,
    pub is_control: bool,
    pub target_signal: f64,
    pub normalizer_signal: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NormalizedLaneResult {
    pub lane_index: usize,
    pub sample_id: String,
    pub condition: String,
    pub target_signal: f64,
    pub normalizer_signal: f64,
    pub lane_normalization_factor: f64,
    pub normalized_signal: f64,
    pub relative_fold_change: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BlotNormalizationReport {
    pub mode: NormalizationMode,
    pub lanes: Vec<NormalizedLaneResult>,
    pub normalizer_cv: f64,
    pub hkp_cv_warning: bool,
    pub hkp_anova_f: Option<f64>,
    pub hkp_group_variation_warning: bool,
    pub notes: Vec<String>,
}

/// Normalize Western blot lane target signals using TPN (default) or HKP, computing
/// Lane Normalization Factors (LNF), fold-change vs control lanes, and HKP CV/variance audits.
pub fn normalize_blot(
    lanes: &[BlotLaneInput],
    mode: NormalizationMode,
) -> EngineResult<BlotNormalizationReport> {
    if lanes.is_empty() {
        return Err(EngineError::EmptyData("no lanes supplied".into()));
    }
    if lanes.iter().any(|l| !l.target_signal.is_finite()) {
        return Err(EngineError::InvalidInput(
            "all target signals must be finite".into(),
        ));
    }
    let norms: Vec<f64> = lanes.iter().map(|l| l.normalizer_signal).collect();
    if norms.iter().any(|&v| !v.is_finite() || v <= 0.0) {
        return Err(EngineError::InvalidInput(
            "all normalizer signals must be strictly positive and finite".into(),
        ));
    }

    let ref_denom = match mode {
        NormalizationMode::TotalProteinMax => {
            norms.iter().copied().fold(f64::NEG_INFINITY, f64::max)
        }
        NormalizationMode::TotalProteinMedian => median_f64(&norms).unwrap_or(1.0),
        NormalizationMode::HousekeepingProtein => 1.0,
    };

    let (mean_norm, sd_norm) = mean_std_f64(&norms).unwrap_or((1.0, 0.0));
    let normalizer_cv = if mean_norm > 0.0 {
        sd_norm / mean_norm
    } else {
        0.0
    };

    let mut interim: Vec<(f64, f64)> = Vec::with_capacity(lanes.len());
    for l in lanes {
        let lnf = match mode {
            NormalizationMode::TotalProteinMax | NormalizationMode::TotalProteinMedian => {
                l.normalizer_signal / ref_denom
            }
            NormalizationMode::HousekeepingProtein => l.normalizer_signal,
        };
        let norm_sig = l.target_signal / lnf;
        interim.push((lnf, norm_sig));
    }

    // Reference baseline for fold change: mean of control lanes (or first lane if none flagged)
    let ctrl_vals: Vec<f64> = lanes
        .iter()
        .zip(interim.iter())
        .filter(|(l, _)| l.is_control)
        .map(|(_, &(_, ns))| ns)
        .collect();
    let ctrl_mean = if !ctrl_vals.is_empty() {
        ctrl_vals.iter().sum::<f64>() / (ctrl_vals.len() as f64)
    } else {
        interim[0].1
    };

    let mut out_lanes = Vec::with_capacity(lanes.len());
    for (l, &(lnf, norm_sig)) in lanes.iter().zip(interim.iter()) {
        let fc = if det_fabs(ctrl_mean) > 1e-12 {
            norm_sig / ctrl_mean
        } else {
            0.0
        };
        out_lanes.push(NormalizedLaneResult {
            lane_index: l.lane_index,
            sample_id: l.sample_id.clone(),
            condition: l.condition.clone(),
            target_signal: l.target_signal,
            normalizer_signal: l.normalizer_signal,
            lane_normalization_factor: lnf,
            normalized_signal: norm_sig,
            relative_fold_change: fc,
        });
    }

    // HKP CV & one-way ANOVA F-statistic check across conditions
    let mut notes = Vec::new();
    let mut hkp_cv_warning = false;
    let mut hkp_anova_f = None;
    let mut hkp_group_variation_warning = false;

    if mode == NormalizationMode::HousekeepingProtein {
        if normalizer_cv > 0.20 {
            hkp_cv_warning = true;
            notes.push(format!(
                "HKP CV is {:.1}% (> 20%); per JBC guidelines prefer Total Protein Normalization (TPN).",
                normalizer_cv * 100.0
            ));
        }
        // Group normalizer values by condition for one-way ANOVA F-ratio
        let mut groups: std::collections::BTreeMap<&str, Vec<f64>> =
            std::collections::BTreeMap::new();
        for l in lanes {
            groups
                .entry(l.condition.as_str())
                .or_default()
                .push(l.normalizer_signal);
        }
        let k_groups = groups.len();
        let n_total = lanes.len();
        if k_groups >= 2 && n_total > k_groups {
            let mut ssb = NeumaierSum::new();
            let mut ssw = NeumaierSum::new();
            for vals in groups.values() {
                let g_mean = vals.iter().sum::<f64>() / (vals.len() as f64);
                let dg = g_mean - mean_norm;
                ssb.add((vals.len() as f64) * dg * dg);
                for &v in vals {
                    let dw = v - g_mean;
                    ssw.add(dw * dw);
                }
            }
            let df_b = (k_groups - 1) as f64;
            let df_w = (n_total - k_groups) as f64;
            let msb = ssb.total() / df_b;
            let msw = ssw.total() / df_w;
            if msw > 1e-12 {
                let f_stat = msb / msw;
                hkp_anova_f = Some(f_stat);
                // Conservative screening threshold: F > 4.0 flags systematic HKP shift across conditions
                if f_stat > 4.0 {
                    hkp_group_variation_warning = true;
                    notes.push(format!(
                        "HKP signal varies systematically across conditions (ANOVA F = {:.2}); HKP invariance assumption violated.",
                        f_stat
                    ));
                }
            } else if msb > 1e-12 {
                hkp_anova_f = Some(f64::INFINITY);
                hkp_group_variation_warning = true;
                notes.push(
                    "HKP signal varies systematically across conditions with zero within-group variance (ANOVA F = inf); HKP invariance assumption violated.".into(),
                );
            }
        }
    }

    Ok(BlotNormalizationReport {
        mode,
        lanes: out_lanes,
        normalizer_cv,
        hkp_cv_warning,
        hkp_anova_f,
        hkp_group_variation_warning,
        notes,
    })
}

// ---------------------------------------------------------------------------
// 8. Dot Blot Grid Quantification
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DotBlotGridSpec {
    pub rows: usize,
    pub cols: usize,
    pub origin_x: f64,
    pub origin_y: f64,
    pub spacing_x: f64,
    pub spacing_y: f64,
    pub spot_radius_px: f64,
    pub bg_ring_inner_pad_px: f64,
    pub bg_ring_outer_pad_px: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DotBlotSpotResult {
    pub row: usize,
    pub col: usize,
    pub center_x: f64,
    pub center_y: f64,
    pub spot_area_px: usize,
    pub raw_integrated_density: f64,
    pub bg_median_per_pixel: f64,
    pub net_integrated_density: f64,
    pub mean_net_intensity: f64,
    pub max_intensity: f64,
    pub saturated_pixel_count: u64,
    pub spillover_warning: bool,
}

/// Quantify a regular grid of dot-blot spots with local annular ring median background,
/// neighbor spillover detection, and HiLo saturation audit per spot.
pub fn quantify_dot_blot(
    pixels: &PixelBuffer,
    width: usize,
    height: usize,
    declared_bit_depth: u8,
    grid: &DotBlotGridSpec,
) -> EngineResult<Vec<DotBlotSpotResult>> {
    if width == 0 || height == 0 || width.checked_mul(height) != Some(pixels.len()) {
        return Err(EngineError::DimensionMismatch {
            expected: format!("{}x{}", width, height),
            actual: pixels.len().to_string(),
        });
    }
    if grid.rows == 0
        || grid.cols == 0
        || !grid.origin_x.is_finite()
        || !grid.origin_y.is_finite()
        || !grid.spacing_x.is_finite()
        || !grid.spacing_y.is_finite()
        || !grid.spot_radius_px.is_finite()
        || !grid.bg_ring_inner_pad_px.is_finite()
        || !grid.bg_ring_outer_pad_px.is_finite()
        || grid.spot_radius_px <= 0.5
        || grid.bg_ring_inner_pad_px < 0.0
        || grid.bg_ring_outer_pad_px < 0.0
    {
        return Err(EngineError::InvalidInput(
            "invalid dot blot grid specification".into(),
        ));
    }

    let img_f64 = crate::math::pixel_buffer_to_f64(pixels);
    let r_spot = grid.spot_radius_px;
    let r_in = r_spot + grid.bg_ring_inner_pad_px.max(1.0);
    let r_out = (r_spot
        + grid
            .bg_ring_outer_pad_px
            .max(grid.bg_ring_inner_pad_px + 2.0))
    .max(r_in + 1.0);
    let r_spot_sq = r_spot * r_spot;
    let r_in_sq = r_in * r_in;
    let r_out_sq = r_out * r_out;
    let spillover = (grid.cols > 1 && grid.spacing_x < 2.2 * r_spot)
        || (grid.rows > 1 && grid.spacing_y < 2.2 * r_spot);

    let mut out = Vec::with_capacity(grid.rows * grid.cols);
    let mut spot_mask = vec![false; width * height];

    let w_max = (width - 1) as isize;
    let h_max = (height - 1) as isize;

    for r in 0..grid.rows {
        let cy = grid.origin_y + (r as f64) * grid.spacing_y;
        for c in 0..grid.cols {
            let cx = grid.origin_x + (c as f64) * grid.spacing_x;
            let x_lo_i = det_floor(cx - r_out) as isize;
            let x_hi_i = det_ceil(cx + r_out) as isize;
            let y_lo_i = det_floor(cy - r_out) as isize;
            let y_hi_i = det_ceil(cy + r_out) as isize;
            if x_hi_i < 0 || x_lo_i > w_max || y_hi_i < 0 || y_lo_i > h_max {
                out.push(DotBlotSpotResult {
                    row: r,
                    col: c,
                    center_x: cx,
                    center_y: cy,
                    spot_area_px: 0,
                    raw_integrated_density: 0.0,
                    bg_median_per_pixel: 0.0,
                    net_integrated_density: 0.0,
                    mean_net_intensity: 0.0,
                    max_intensity: 0.0,
                    saturated_pixel_count: 0,
                    spillover_warning: spillover,
                });
                continue;
            }
            let x0 = x_lo_i.clamp(0, w_max) as usize;
            let x1 = x_hi_i.clamp(0, w_max) as usize;
            let y0 = y_lo_i.clamp(0, h_max) as usize;
            let y1 = y_hi_i.clamp(0, h_max) as usize;

            let mut raw_sum = NeumaierSum::new();
            let mut spot_area = 0usize;
            let mut max_v = f64::NEG_INFINITY;
            let mut ring_vals = Vec::new();
            let mut touched_indices = Vec::new();

            for y in y0..=y1 {
                let dy = (y as f64) - cy;
                for x in x0..=x1 {
                    let dx = (x as f64) - cx;
                    let d2 = dx * dx + dy * dy;
                    let idx = y * width + x;
                    let v = img_f64[idx];
                    if d2 <= r_spot_sq {
                        raw_sum.add(v);
                        spot_area += 1;
                        if v > max_v {
                            max_v = v;
                        }
                        spot_mask[idx] = true;
                        touched_indices.push(idx);
                    } else if d2 >= r_in_sq && d2 <= r_out_sq {
                        ring_vals.push(v);
                    }
                }
            }

            let sat: SaturationReport = detect_saturation_in_roi(
                pixels,
                width,
                height,
                declared_bit_depth,
                Some(&spot_mask),
            );
            for idx in touched_indices {
                spot_mask[idx] = false;
            }

            let bg_med = median_f64(&ring_vals).unwrap_or(0.0);
            let raw_int = raw_sum.total();
            let net_int = raw_int - bg_med * (spot_area as f64);
            let mean_net = if spot_area > 0 {
                net_int / (spot_area as f64)
            } else {
                0.0
            };

            out.push(DotBlotSpotResult {
                row: r,
                col: c,
                center_x: cx,
                center_y: cy,
                spot_area_px: spot_area,
                raw_integrated_density: raw_int,
                bg_median_per_pixel: bg_med,
                net_integrated_density: net_int,
                mean_net_intensity: mean_net,
                max_intensity: if max_v.is_finite() { max_v } else { 0.0 },
                saturated_pixel_count: sat.saturated_pixel_count,
                spillover_warning: spillover,
            });
        }
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sliding_paraboloid_and_rolling_ball_recover_tilted_background() {
        let w = 128;
        let h = 128;
        let mut img = vec![0.0_f64; w * h];
        let mut true_bg = vec![0.0_f64; w * h];
        let mut true_sig = 0.0_f64;
        for y in 0..h {
            for x in 0..w {
                let bg = 500.0 + 1.5 * (x as f64) + 2.0 * (y as f64);
                true_bg[y * w + x] = bg;
                let dx = (x as f64) - 64.0;
                let dy = (y as f64) - 64.0;
                let band = 12_000.0
                    * det_exp(-(dx * dx) / (2.0 * 5.0 * 5.0) - (dy * dy) / (2.0 * 3.5 * 3.5));
                true_sig += band;
                img[y * w + x] = bg + band;
            }
        }

        let (corr_sp, bg_sp) =
            sliding_paraboloid_background(&img, w, h, 80.0, false, false).unwrap();
        let mut recovered_sp = 0.0;
        for y in 48..80 {
            for x in 44..84 {
                recovered_sp += corr_sp[y * w + x];
            }
        }
        assert!(
            (recovered_sp - true_sig).abs() / true_sig < 0.03,
            "recovered_sp={recovered_sp} vs true_sig={true_sig}"
        );
        assert!((bg_sp[10 * w + 10] - true_bg[10 * w + 10]).abs() < 15.0);

        let (corr_rb, _bg_rb) = rolling_ball_background(&img, w, h, 80.0, false, false).unwrap();
        let mut recovered_rb = 0.0;
        for y in 48..80 {
            for x in 44..84 {
                recovered_rb += corr_rb[y * w + x];
            }
        }
        assert!(
            (recovered_rb - true_sig).abs() / true_sig < 0.06,
            "recovered_rb={recovered_rb} vs true_sig={true_sig}"
        );
    }

    #[test]
    fn test_local_border_median_and_v2v() {
        let w = 40;
        let h = 40;
        let mut img = vec![200.0_f64; w * h];
        for y in 15..25 {
            for x in 10..30 {
                img[y * w + x] = 1200.0;
            }
        }
        // Dust speck in border should NOT perturb median
        img[13 * w + 15] = 60_000.0;
        let res =
            local_lane_border_median(&img, w, h, 10, 15, 30, 25, 3, BorderMode::TopBottom, 50.0)
                .unwrap();
        assert!((res.background_per_pixel - 200.0).abs() < 1e-9);
        assert!((res.net_signal - 200_000.0).abs() < 1e-6);

        let prof: Vec<f64> = (0..40)
            .map(|y| {
                let base = 100.0 + 2.0 * (y as f64);
                let d = (y as f64) - 20.0;
                base + 500.0 * det_exp(-0.5 * d * d / 9.0)
            })
            .collect();
        let v2v = valley_to_valley_baseline(&prof, 8, 32).unwrap();
        let expected_area = 500.0 * 3.0 * det_sqrt(2.0 * PI);
        assert!((v2v.volume_positive - expected_area).abs() / expected_area < 0.01);
    }

    #[test]
    fn test_bic_gaussian_deconvolution_doublet_vs_single() {
        // Unresolved doublet: mu1=40, mu2=52, sigma=3.5
        let n = 100;
        let a1 = 800.0;
        let a2 = 500.0;
        let s1 = 3.5;
        let s2 = 3.5;
        let prof: Vec<f64> = (0..n)
            .map(|y| {
                let yf = y as f64;
                a1 * det_exp(-0.5 * ((yf - 40.0) / s1).powi(2))
                    + a2 * det_exp(-0.5 * ((yf - 52.0) / s2).powi(2))
            })
            .collect();
        let peaks = deconvolve_lane_peaks(&prof, &PeakDeconvParams::default()).unwrap();
        assert_eq!(peaks.len(), 2);
        assert!((peaks[0].center_y - 40.0).abs() < 0.2);
        assert!((peaks[1].center_y - 52.0).abs() < 0.2);
        let true_area_1 = a1 * s1 * det_sqrt(2.0 * PI);
        let true_area_2 = a2 * s2 * det_sqrt(2.0 * PI);
        assert!((peaks[0].area - true_area_1).abs() / true_area_1 < 0.01);
        assert!((peaks[1].area - true_area_2).abs() / true_area_2 < 0.01);
    }

    #[test]
    fn test_mw_calibration_log_linear_and_monotonic_pchip() {
        let ladder = [
            (0.10, 250.0),
            (0.22, 150.0),
            (0.35, 100.0),
            (0.47, 75.0),
            (0.61, 50.0),
            (0.73, 37.0),
            (0.84, 25.0),
            (0.94, 15.0),
        ];
        let cal_pchip = fit_mw_calibration(&ladder, MwModelKind::Pchip, "kDa").unwrap();
        assert!(cal_pchip.max_abs_pct_error < 1e-6);
        // Verify strict monotonicity across the entire gel
        let mut prev = cal_pchip.predict(0.10).mw;
        for step in 1..=84 {
            let rf = 0.10 + (step as f64) * 0.01;
            let cur = cal_pchip.predict(rf).mw;
            assert!(cur < prev, "PCHIP must be strictly decreasing with Rf");
            prev = cur;
        }
    }

    #[test]
    fn test_tpn_and_hkp_audit() {
        let lanes = vec![
            BlotLaneInput {
                lane_index: 1,
                sample_id: "Ctrl1".into(),
                condition: "Ctrl".into(),
                is_control: true,
                target_signal: 1000.0,
                normalizer_signal: 5000.0,
            },
            BlotLaneInput {
                lane_index: 2,
                sample_id: "Ctrl2".into(),
                condition: "Ctrl".into(),
                is_control: true,
                target_signal: 1050.0,
                normalizer_signal: 5250.0,
            },
            BlotLaneInput {
                lane_index: 3,
                sample_id: "Treat1".into(),
                condition: "Treat".into(),
                is_control: false,
                target_signal: 2000.0,
                normalizer_signal: 5000.0,
            },
        ];
        let tpn = normalize_blot(&lanes, NormalizationMode::TotalProteinMax).unwrap();
        assert!((tpn.lanes[2].relative_fold_change - 2.0).abs() < 1e-9);
        assert!(!tpn.hkp_cv_warning);

        // Unstable HKP triggers CV warning
        let bad_hkp = vec![
            BlotLaneInput {
                normalizer_signal: 2000.0,
                ..lanes[0].clone()
            },
            BlotLaneInput {
                normalizer_signal: 2100.0,
                ..lanes[1].clone()
            },
            BlotLaneInput {
                normalizer_signal: 6000.0,
                ..lanes[2].clone()
            },
            BlotLaneInput {
                lane_index: 4,
                sample_id: "Treat2".into(),
                condition: "Treat".into(),
                is_control: false,
                target_signal: 2100.0,
                normalizer_signal: 6200.0,
            },
        ];
        let hkp_rep = normalize_blot(&bad_hkp, NormalizationMode::HousekeepingProtein).unwrap();
        assert!(hkp_rep.hkp_cv_warning);
        assert!(hkp_rep.hkp_group_variation_warning);
    }

    #[test]
    fn test_dot_blot_grid() {
        let w = 80;
        let h = 80;
        let mut buf = vec![300u16; w * h];
        // 2x2 grid with known signals
        let centers = [
            (20.0, 20.0, 5000.0),
            (55.0, 20.0, 2500.0),
            (20.0, 55.0, 1000.0),
            (55.0, 55.0, 0.0),
        ];
        for &(cx, cy, amp) in &centers {
            for y in 0..h {
                for x in 0..w {
                    let d2 = ((x as f64) - cx).powi(2) + ((y as f64) - cy).powi(2);
                    if d2 <= 36.0 {
                        buf[y * w + x] = (300.0 + amp) as u16;
                    }
                }
            }
        }
        let grid = DotBlotGridSpec {
            rows: 2,
            cols: 2,
            origin_x: 20.0,
            origin_y: 20.0,
            spacing_x: 35.0,
            spacing_y: 35.0,
            spot_radius_px: 6.0,
            bg_ring_inner_pad_px: 2.0,
            bg_ring_outer_pad_px: 5.0,
        };
        let res = quantify_dot_blot(&PixelBuffer::U16(buf), w, h, 16, &grid).unwrap();
        assert_eq!(res.len(), 4);
        assert!((res[0].mean_net_intensity - 5000.0).abs() < 1e-6);
        assert!((res[1].mean_net_intensity - 2500.0).abs() < 1e-6);
        assert!((res[3].mean_net_intensity).abs() < 1e-6);
        assert!(!res[0].spillover_warning);
    }
}
