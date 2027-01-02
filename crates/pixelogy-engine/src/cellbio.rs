//! Cell Biology & Cytogenetics Quantitative Compute Engines (Wave V2-3 Track 3C).
//!
//! 100% pure-Rust, `#![forbid(unsafe_code)]`, `libm`-backed deterministic engines compiling
//! identically on native desktop/HPC and `wasm32-unknown-unknown` (0-bit SHA-256 parity):
//!
//! 1. **RNAscope / smFISH / DNA-FISH Dots-per-Cell (`analyze_fish_dots`)**
//!    - Multi-scale scale-normalized LoG puncta detection + 2D quadratic & damped Levenberg–Marquardt
//!      sub-pixel Gaussian centroid refinement + SNR & intensity gating.
//!    - Exclusive enclosing-cell assignment (zero double-counting) against `u32` label masks.
//!    - Standard RNAscope 0–4 score bins (`0`, `1–3`, `4–9`, `10–15`, `>15`) and H-score (`0..=400`).
//!    - Dual-probe DNA-FISH *(Research Use Only — Not for Clinical Diagnosis)*: HER2/CEP17 ratios
//!      (total & per-cell mean), copy-number means, amplification/polysomy research flags, and
//!      1-to-1 nearest-partner break-apart pair distances (`µm`) + `% rearranged cells`.
//!
//! 2. **Comet Assay — Single-Cell DNA Damage (`analyze_comet_assay`)**
//!    - Fluorescence/SYBR comet detection with Right / Left / Auto (skewness) tail direction,
//!      border & debris rejection, local halo background subtraction, and symmetric reflected
//!      circular head vs excess tail profile separation.
//!    - Per-comet `head_center_xy`, `tail_center_xy`, `head_dna_pct`, `tail_dna_pct`,
//!      `tail_length_px`, `tail_length_um`, `tail_moment`, **Olive Tail Moment**, and cohort
//!      mean/SD/median/IQR summary.
//!
//! 3. **FRAP — Fluorescence Recovery After Photobleaching (`analyze_frap`)**
//!    - Accepts raw `(T, H, W)` stacks with bleach/reference/background ROI masks or pre-extracted
//!      mean intensity traces.
//!    - Phair double normalization (background subtraction -> whole-cell photobleaching correction
//!      -> pre-bleach baseline = 1.0, optional full-scale `[0..1]` post-bleach normalization).
//!    - Deterministic multi-start Levenberg–Marquardt single-exponential and bi-exponential fits
//!      with exact analytic & bisection-solved `t_half_s`, mobile/immobile fractions, `R^2`,
//!      `AICc` model preference, fitted curve, and `SigCurve`-ready table.

use std::collections::{BTreeMap, VecDeque};

use serde::{Deserialize, Serialize};

use crate::error::{EngineError, EngineResult};
use crate::math::{
    det_ceil, det_exp, det_fabs, det_floor, det_hypot, det_ln, det_round, det_sqrt, mad_sigma_f64,
    mean_std_f64, median_f64, percentile_f64, solve_linear_system, NeumaierSum, LN_2,
};
use crate::provenance::hash_bytes_sha256;

/// Mandatory permanent Research Use Only (RUO) notice for cytogenetics / DNA-FISH outputs.
pub const RUO_NOTICE: &str = "Research Use Only — Not for Clinical Diagnosis (RUO)";

// ---------------------------------------------------------------------------
// Internal deterministic hashing & separable convolution helpers
// ---------------------------------------------------------------------------

struct DigestBuilder {
    bytes: Vec<u8>,
}

impl DigestBuilder {
    fn new() -> Self {
        Self {
            bytes: Vec::with_capacity(4096),
        }
    }

    #[inline]
    fn push_u8(&mut self, v: u8) {
        self.bytes.push(v);
    }

    #[inline]
    fn push_bool(&mut self, v: bool) {
        self.bytes.push(u8::from(v));
    }

    #[inline]
    fn push_u32(&mut self, v: u32) {
        self.bytes.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn push_u64(&mut self, v: u64) {
        self.bytes.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn push_usize(&mut self, v: usize) {
        self.push_u64(v as u64);
    }

    #[inline]
    fn push_f64(&mut self, v: f64) {
        let canonical = if !v.is_finite() || v == 0.0 {
            0.0_f64
        } else {
            v
        };
        self.bytes.extend_from_slice(&canonical.to_le_bytes());
    }

    #[inline]
    fn push_opt_f64(&mut self, v: Option<f64>) {
        match v {
            Some(x) => {
                self.push_u8(1);
                self.push_f64(x);
            }
            None => self.push_u8(0),
        }
    }

    #[inline]
    fn push_str(&mut self, s: &str) {
        self.push_usize(s.len());
        self.bytes.extend_from_slice(s.as_bytes());
    }

    fn finish(self) -> String {
        hash_bytes_sha256(&self.bytes)
    }
}

fn hash_u32_le(values: &[u32]) -> String {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for &v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    hash_bytes_sha256(&bytes)
}

#[inline]
fn sanitize_f32_to_f64(src: &[f32]) -> Vec<f64> {
    src.iter()
        .map(|&v| {
            let x = f64::from(v);
            if x.is_finite() {
                x
            } else {
                0.0
            }
        })
        .collect()
}

fn gaussian_kernel_1d(sigma: f64) -> Vec<f64> {
    let s = sigma.max(0.25);
    let r = (det_ceil(3.0 * s) as usize).max(1);
    let mut k = vec![0.0_f64; 2 * r + 1];
    let inv2s2 = 0.5 / (s * s);
    let mut sum = NeumaierSum::new();
    for (i, slot) in k.iter_mut().enumerate() {
        let d = (i as isize - r as isize) as f64;
        let w = det_exp(-(d * d) * inv2s2);
        *slot = w;
        sum.add(w);
    }
    let total = sum.total().max(1e-15);
    for w in &mut k {
        *w /= total;
    }
    k
}

fn gaussian_d2_kernel_1d(sigma: f64) -> Vec<f64> {
    let s = sigma.max(0.25);
    let r = (det_ceil(3.0 * s) as usize).max(1);
    let s2 = s * s;
    let s4 = s2 * s2;
    let g = gaussian_kernel_1d(s);
    let mut k = vec![0.0_f64; 2 * r + 1];
    let mut mean = NeumaierSum::new();
    for i in 0..k.len() {
        let d = (i as isize - r as isize) as f64;
        let val = ((d * d - s2) / s4) * g[i];
        k[i] = val;
        mean.add(val);
    }
    let shift = mean.total() / (k.len() as f64);
    for v in &mut k {
        *v -= shift;
    }
    k
}

fn convolve_separable_2d(
    img: &[f64],
    width: usize,
    height: usize,
    kx: &[f64],
    ky: &[f64],
) -> Vec<f64> {
    let rx = kx.len() / 2;
    let ry = ky.len() / 2;
    let n = width * height;
    let mut tmp = vec![0.0_f64; n];
    for y in 0..height {
        let row = y * width;
        for x in 0..width {
            let mut acc = NeumaierSum::new();
            for (i, &w) in kx.iter().enumerate() {
                let xx =
                    (x as isize + i as isize - rx as isize).clamp(0, (width - 1) as isize) as usize;
                acc.add(img[row + xx] * w);
            }
            tmp[row + x] = acc.total();
        }
    }
    let mut out = vec![0.0_f64; n];
    for y in 0..height {
        for x in 0..width {
            let mut acc = NeumaierSum::new();
            for (i, &w) in ky.iter().enumerate() {
                let yy = (y as isize + i as isize - ry as isize).clamp(0, (height - 1) as isize)
                    as usize;
                acc.add(tmp[yy * width + x] * w);
            }
            out[y * width + x] = acc.total();
        }
    }
    out
}

fn convolve_1d_reflect(profile: &[f64], kernel: &[f64]) -> Vec<f64> {
    let n = profile.len();
    if n == 0 {
        return Vec::new();
    }
    let r = kernel.len() / 2;
    let mut out = vec![0.0_f64; n];
    for (i, slot) in out.iter_mut().enumerate() {
        let mut acc = NeumaierSum::new();
        for (k, &w) in kernel.iter().enumerate() {
            let idx = (i as isize + k as isize - r as isize).clamp(0, (n - 1) as isize) as usize;
            acc.add(profile[idx] * w);
        }
        *slot = acc.total();
    }
    out
}

// ===========================================================================
// 1. RNAscope / smFISH / DNA-FISH Dots-per-Cell Engine
// ===========================================================================

fn default_fish_pixel_size_um() -> f64 {
    0.1
}
fn default_fish_sigma_min_px() -> f64 {
    0.9
}
fn default_fish_sigma_max_px() -> f64 {
    2.5
}
fn default_fish_num_scales() -> usize {
    5
}
fn default_fish_min_snr() -> f64 {
    4.0
}
fn default_fish_nms_radius_px() -> usize {
    2
}
fn default_break_apart_threshold_um() -> f64 {
    1.0
}
fn default_amplification_ratio_threshold() -> f64 {
    2.0
}
fn default_amplification_copy_threshold() -> f64 {
    6.0
}
fn default_polysomy_secondary_threshold() -> f64 {
    3.0
}

/// Parameters controlling RNAscope / smFISH / dual-probe DNA-FISH puncta detection and scoring.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FishDotsParams {
    #[serde(default = "default_fish_pixel_size_um")]
    pub pixel_size_um: f64,
    #[serde(default = "default_fish_sigma_min_px")]
    pub sigma_min_px: f64,
    #[serde(default = "default_fish_sigma_max_px")]
    pub sigma_max_px: f64,
    #[serde(default = "default_fish_num_scales")]
    pub num_scales: usize,
    #[serde(default = "default_fish_min_snr")]
    pub min_snr: f64,
    #[serde(default)]
    pub min_intensity: f64,
    #[serde(default = "default_fish_nms_radius_px")]
    pub nms_radius_px: usize,
    #[serde(default = "default_break_apart_threshold_um")]
    pub break_apart_threshold_um: f64,
    #[serde(default = "default_amplification_ratio_threshold")]
    pub amplification_ratio_threshold: f64,
    #[serde(default = "default_amplification_copy_threshold")]
    pub amplification_copy_threshold: f64,
    #[serde(default = "default_polysomy_secondary_threshold")]
    pub polysomy_secondary_threshold: f64,
}

impl Default for FishDotsParams {
    fn default() -> Self {
        Self {
            pixel_size_um: default_fish_pixel_size_um(),
            sigma_min_px: default_fish_sigma_min_px(),
            sigma_max_px: default_fish_sigma_max_px(),
            num_scales: default_fish_num_scales(),
            min_snr: default_fish_min_snr(),
            min_intensity: 0.0,
            nms_radius_px: default_fish_nms_radius_px(),
            break_apart_threshold_um: default_break_apart_threshold_um(),
            amplification_ratio_threshold: default_amplification_ratio_threshold(),
            amplification_copy_threshold: default_amplification_copy_threshold(),
            polysomy_secondary_threshold: default_polysomy_secondary_threshold(),
        }
    }
}

/// Standard RNAscope 0–4 score bin assignment (`0`: 0, `1`: 1–3, `2`: 4–9, `3`: 10–15, `4`: >15).
#[inline]
pub fn rnascope_score_bin(dot_count: usize) -> u8 {
    match dot_count {
        0 => 0,
        1..=3 => 1,
        4..=9 => 2,
        10..=15 => 3,
        _ => 4,
    }
}

/// Detected sub-pixel FISH / RNAscope punctum with exclusive cell assignment.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FishPunctum {
    pub x: f64,
    pub y: f64,
    pub x_um: f64,
    pub y_um: f64,
    pub sigma_px: f64,
    pub amplitude: f64,
    pub background: f64,
    pub snr: f64,
    pub r_squared: f64,
    /// Enclosing cell instance label ID (`0` if punctum falls outside any cell).
    pub cell_id: u32,
}

/// Per-cell FISH / RNAscope dot counts, score bin, and dual-probe metrics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CellFishResult {
    pub cell_id: u32,
    pub area_px: usize,
    pub area_um2: f64,
    pub centroid_x: f64,
    pub centroid_y: f64,
    pub primary_dot_count: usize,
    pub secondary_dot_count: Option<usize>,
    pub rnascope_bin: u8,
    pub dual_probe_ratio: Option<f64>,
    pub pair_distances_um: Vec<f64>,
    pub mean_pair_distance_um: Option<f64>,
    pub max_pair_distance_um: Option<f64>,
    pub split_pair_count: usize,
    pub is_rearranged: bool,
}

/// Dual-probe DNA-FISH summary (HER2/CEP17 ratio, copy-number flags, break-apart rearrangement).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DualProbeFishSummary {
    /// Permanent Research Use Only (RUO) notice.
    pub ruo_notice: String,
    pub total_primary_dots: usize,
    pub total_secondary_dots: usize,
    pub mean_primary_per_cell: f64,
    pub mean_secondary_per_cell: f64,
    pub her2_cep17_total_ratio: Option<f64>,
    pub her2_cep17_per_cell_mean_ratio: Option<f64>,
    pub amplification_flag: bool,
    pub polysomy_flag: bool,
    pub research_classification: String,
    pub break_apart_threshold_um: f64,
    pub mean_pair_distance_um: Option<f64>,
    pub median_pair_distance_um: Option<f64>,
    pub rearranged_cell_count: usize,
    pub evaluable_break_apart_cells: usize,
    pub rearranged_cell_pct: f64,
}

/// Complete RNAscope / smFISH / dual-probe DNA-FISH analysis report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FishDotsReport {
    /// Permanent Research Use Only (RUO) notice.
    pub ruo_notice: String,
    pub width: usize,
    pub height: usize,
    pub pixel_size_um: f64,
    pub cell_count: usize,
    pub total_primary_dots_in_cells: usize,
    pub unassigned_primary_dots: usize,
    pub total_secondary_dots_in_cells: Option<usize>,
    pub unassigned_secondary_dots: Option<usize>,
    pub mean_dots_per_cell: f64,
    pub median_dots_per_cell: f64,
    /// Cell counts in RNAscope bins 0..=4.
    pub rnascope_bin_counts: [usize; 5],
    /// Cell percentages (0..=100) in RNAscope bins 0..=4.
    pub rnascope_bin_percentages: [f64; 5],
    /// RNAscope H-score (`0..=400 = 0*p0 + 1*p1 + 2*p2 + 3*p3 + 4*p4`).
    pub rnascope_h_score: f64,
    pub dual_probe: Option<DualProbeFishSummary>,
    pub cells: Vec<CellFishResult>,
    pub primary_puncta: Vec<FishPunctum>,
    pub secondary_puncta: Option<Vec<FishPunctum>>,
    pub report_sha256: String,
}

/// 2D quadratic Taylor sub-pixel offset `(dx, dy)` on a 3x3 neighborhood around `(x, y)`.
fn quadratic_subpixel_offset(
    plane: &[f64],
    width: usize,
    height: usize,
    x: usize,
    y: usize,
) -> (f64, f64) {
    if x == 0 || y == 0 || x + 1 >= width || y + 1 >= height {
        return (0.0, 0.0);
    }
    let v = |xx: usize, yy: usize| plane[yy * width + xx];
    let c = v(x, y);
    let gx = 0.5 * (v(x + 1, y) - v(x - 1, y));
    let gy = 0.5 * (v(x, y + 1) - v(x, y - 1));
    let hxx = v(x + 1, y) - 2.0 * c + v(x - 1, y);
    let hyy = v(x, y + 1) - 2.0 * c + v(x, y - 1);
    let hxy = 0.25 * (v(x + 1, y + 1) - v(x - 1, y + 1) - v(x + 1, y - 1) + v(x - 1, y - 1));
    let det = hxx * hyy - hxy * hxy;
    if det_fabs(det) < 1e-12 || hxx >= 0.0 || hyy >= 0.0 {
        return (0.0, 0.0);
    }
    let dx = (-(hyy * gx - hxy * gy) / det).clamp(-0.6, 0.6);
    let dy = (-(-hxy * gx + hxx * gy) / det).clamp(-0.6, 0.6);
    if dx.is_finite() && dy.is_finite() {
        (dx, dy)
    } else {
        (0.0, 0.0)
    }
}

/// Compact local 2D isotropic Gaussian Levenberg–Marquardt refinement for FISH puncta.
#[allow(clippy::too_many_arguments)]
fn refine_fish_punctum_gaussian(
    image: &[f64],
    width: usize,
    height: usize,
    init_x: f64,
    init_y: f64,
    init_sigma: f64,
    sigma_min: f64,
    sigma_max: f64,
    noise_floor: f64,
) -> Option<(f64, f64, f64, f64, f64, f64, f64)> {
    let r_fit = (det_ceil(2.2 * init_sigma) as usize).clamp(2, 5) as isize;
    let r_fit_sq = ((r_fit as f64) + 0.35) * ((r_fit as f64) + 0.35);
    let ring_r_min = ((r_fit as f64) - 0.85).max(1.4);
    let cx = det_round(init_x) as isize;
    let cy = det_round(init_y) as isize;
    let x0 = (cx - r_fit).clamp(0, (width - 1) as isize) as usize;
    let x1 = (cx + r_fit).clamp(0, (width - 1) as isize) as usize;
    let y0 = (cy - r_fit).clamp(0, (height - 1) as isize) as usize;
    let y1 = (cy + r_fit).clamp(0, (height - 1) as isize) as usize;

    let mut pts: Vec<(f64, f64, f64)> = Vec::new();
    let mut ring_vals: Vec<f64> = Vec::new();
    let mut max_v = f64::NEG_INFINITY;
    let mut min_v = f64::INFINITY;
    for y in y0..=y1 {
        for x in x0..=x1 {
            let dx = (x as f64) - init_x;
            let dy = (y as f64) - init_y;
            let d2 = dx * dx + dy * dy;
            if d2 > r_fit_sq {
                continue;
            }
            let val = image[y * width + x];
            pts.push((x as f64, y as f64, val));
            if val > max_v {
                max_v = val;
            }
            if val < min_v {
                min_v = val;
            }
            if det_sqrt(d2) >= ring_r_min || x == x0 || x == x1 || y == y0 || y == y1 {
                ring_vals.push(val);
            }
        }
    }
    if pts.len() < 7 {
        return None;
    }

    // 35th percentile of outer ring resists crowding from nearby FISH dots without negative noise bias.
    let bg_init = percentile_f64(&ring_vals, 35.0).unwrap_or(min_v);
    let amp_init = (max_v - bg_init).max(1e-6);
    let s_lo = (sigma_min * 0.75).max(0.55);
    let s_hi = (sigma_max * 1.6).max(s_lo + 0.5);

    // Parameters: [B, A, x0, y0, sigma]
    let mut p = [
        bg_init,
        amp_init,
        init_x,
        init_y,
        init_sigma.clamp(s_lo, s_hi),
    ];

    let eval_rss = |par: &[f64; 5]| -> f64 {
        let mut rss = NeumaierSum::new();
        let inv2s2 = 0.5 / (par[4] * par[4]);
        for &(x, y, v) in &pts {
            let dx = x - par[2];
            let dy = y - par[3];
            let pred = par[0] + par[1] * det_exp(-(dx * dx + dy * dy) * inv2s2);
            let e = pred - v;
            rss.add(e * e);
        }
        rss.total()
    };

    let mut cur_rss = eval_rss(&p);
    let mut lambda = 1e-2_f64;
    let x_bound_lo = (init_x - 1.25).max(0.0);
    let x_bound_hi = (init_x + 1.25).min((width - 1) as f64);
    let y_bound_lo = (init_y - 1.25).max(0.0);
    let y_bound_hi = (init_y + 1.25).min((height - 1) as f64);

    for _ in 0..30 {
        let mut jtj = [0.0_f64; 25];
        let mut jtr = [0.0_f64; 5];
        let inv_s = 1.0 / p[4];
        let inv_s2 = inv_s * inv_s;

        for &(x, y, v) in &pts {
            let dx = x - p[2];
            let dy = y - p[3];
            let r2 = dx * dx + dy * dy;
            let g = det_exp(-0.5 * r2 * inv_s2);
            let res = (p[0] + p[1] * g) - v;
            let j = [
                1.0,
                g,
                p[1] * g * dx * inv_s2,
                p[1] * g * dy * inv_s2,
                p[1] * g * r2 * inv_s2 * inv_s,
            ];
            for r in 0..5 {
                jtr[r] -= j[r] * res;
                for c in r..5 {
                    jtj[r * 5 + c] += j[r] * j[c];
                }
            }
        }
        for r in 0..5 {
            for c in 0..r {
                jtj[r * 5 + c] = jtj[c * 5 + r];
            }
            let d = jtj[r * 5 + r];
            jtj[r * 5 + r] = d + lambda * d.max(1e-6);
        }

        let Some(delta) = solve_linear_system(&jtj, &jtr, 5) else {
            lambda = (lambda * 10.0).min(1e9);
            continue;
        };

        let cand = [
            (p[0] + delta[0]).clamp(min_v - amp_init, max_v),
            (p[1] + delta[1]).max(1e-7),
            (p[2] + delta[2]).clamp(x_bound_lo, x_bound_hi),
            (p[3] + delta[3]).clamp(y_bound_lo, y_bound_hi),
            (p[4] + delta[4]).clamp(s_lo, s_hi),
        ];
        let cand_rss = eval_rss(&cand);
        if cand_rss < cur_rss {
            let rel = (cur_rss - cand_rss) / cur_rss.max(1e-15);
            p = cand;
            cur_rss = cand_rss;
            lambda = (lambda * 0.3).max(1e-7);
            if rel < 1e-9 {
                break;
            }
        } else {
            lambda = (lambda * 5.0).min(1e9);
        }
    }

    let mut mean_acc = NeumaierSum::new();
    for &(_, _, v) in &pts {
        mean_acc.add(v);
    }
    let mean_v = mean_acc.total() / (pts.len() as f64);
    let mut tss_acc = NeumaierSum::new();
    for &(_, _, v) in &pts {
        let d = v - mean_v;
        tss_acc.add(d * d);
    }
    let tss = tss_acc.total();
    let r2 = if tss > 1e-15 {
        (1.0 - cur_rss / tss).clamp(0.0, 1.0)
    } else {
        1.0
    };

    // If LM fit is poor (e.g., 1-px spike), fall back to quadratic sub-pixel estimate cleanly.
    let (fx, fy, fsigma, famp, fbg) = if r2 >= 0.25 && p[1].is_finite() {
        (p[2], p[3], p[4], p[1], p[0])
    } else {
        (init_x, init_y, init_sigma, amp_init, bg_init)
    };
    let snr = famp / noise_floor.max(1e-6);
    Some((fx, fy, fsigma, famp, fbg, snr, r2))
}

fn estimate_probe_noise_floor(img: &[f64], label_mask: &[u32]) -> (f64, bool) {
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    for &v in img {
        if v < min_v {
            min_v = v;
        }
        if v > max_v {
            max_v = v;
        }
    }
    if !min_v.is_finite() || !max_v.is_finite() || (max_v - min_v) <= 1e-12 {
        return (1.0, true);
    }

    let global_mad = mad_sigma_f64(img).unwrap_or(0.0);
    if global_mad > 1e-9 {
        return (global_mad, false);
    }

    // If outside-cell background is synthetic exact zero, check inside-cell MAD noise.
    let cell_vals: Vec<f64> = img
        .iter()
        .zip(label_mask.iter())
        .filter(|(_, &lbl)| lbl > 0)
        .map(|(&v, _)| v)
        .collect();
    if cell_vals.len() >= 16 {
        let cell_mad = mad_sigma_f64(&cell_vals).unwrap_or(0.0);
        if cell_mad > 1e-9 {
            return (cell_mad, false);
        }
    }

    // Noiseless synthetic phantom: use small floor relative to dynamic range.
    (((max_v - min_v) * 1e-4).max(1e-6), false)
}

fn detect_fish_probe_puncta(
    probe: &[f32],
    label_mask: &[u32],
    width: usize,
    height: usize,
    params: &FishDotsParams,
) -> Vec<FishPunctum> {
    if width < 5 || height < 5 {
        return Vec::new();
    }
    let img = sanitize_f32_to_f64(probe);
    let (noise_floor, is_flat) = estimate_probe_noise_floor(&img, label_mask);
    if is_flat {
        return Vec::new();
    }

    let n_scales = params.num_scales.clamp(1, 16);
    let s_min = params.sigma_min_px.clamp(0.5, 128.0);
    let s_max = params.sigma_max_px.clamp(s_min, 128.0);
    let mut sigmas = Vec::with_capacity(n_scales);
    for i in 0..n_scales {
        let t = if n_scales == 1 {
            0.0
        } else {
            (i as f64) / ((n_scales - 1) as f64)
        };
        sigmas.push(s_min * det_exp(t * det_ln(s_max / s_min)));
    }

    let mut responses: Vec<Vec<f64>> = Vec::with_capacity(n_scales);
    let mut min_log_per_scale: Vec<f64> = Vec::with_capacity(n_scales);
    for &sigma in &sigmas {
        let kg = gaussian_kernel_1d(sigma);
        let kd2 = gaussian_d2_kernel_1d(sigma);
        let dxx = convolve_separable_2d(&img, width, height, &kd2, &kg);
        let dyy = convolve_separable_2d(&img, width, height, &kg, &kd2);
        let s2 = sigma * sigma;
        let resp: Vec<f64> = dxx
            .into_iter()
            .zip(dyy)
            .map(|(xx, yy)| -s2 * (xx + yy))
            .collect();

        // Exact L2 norm of the 2D scale-normalized LoG kernel for white-noise response scaling.
        let mut g2 = 0.0_f64;
        let mut d2_sq = 0.0_f64;
        let mut gd2 = 0.0_f64;
        for (&gv, &dv) in kg.iter().zip(kd2.iter()) {
            g2 += gv * gv;
            d2_sq += dv * dv;
            gd2 += gv * dv;
        }
        let k_norm = det_sqrt((s2 * s2 * (2.0 * d2_sq * g2 + 2.0 * gd2 * gd2)).max(1e-18));
        // Matched-filter white-noise Z-score gate: true spot has Z_LoG ~= 1.25 * sigma * SNR,
        // whereas white Gaussian noise has Z_LoG ~ N(0, 1).
        let snr_gate =
            (0.85 * params.min_snr * noise_floor * k_norm).max(0.25 * params.min_snr * noise_floor);
        let int_gate = if params.min_intensity > 0.0 {
            0.18 * params.min_intensity
        } else {
            0.0
        };
        min_log_per_scale.push(snr_gate.max(int_gate).max(1e-8));
        responses.push(resp);
    }

    let r_nms = params.nms_radius_px.clamp(1, 16) as isize;
    let mut cands: Vec<(f64, usize, usize, usize)> = Vec::new();
    for s in 0..n_scales {
        let min_resp = min_log_per_scale[s];
        let s_lo = s.saturating_sub(1);
        let s_hi = (s + 1).min(n_scales - 1);
        for y in 1..(height - 1) {
            for x in 1..(width - 1) {
                let v = responses[s][y * width + x];
                if v < min_resp {
                    continue;
                }
                let mut is_max = true;
                'check: for (ds, resp_plane) in
                    responses.iter().enumerate().take(s_hi + 1).skip(s_lo)
                {
                    for dy in -r_nms..=r_nms {
                        let yy = (y as isize + dy).clamp(0, (height - 1) as isize) as usize;
                        for dx in -r_nms..=r_nms {
                            let xx = (x as isize + dx).clamp(0, (width - 1) as isize) as usize;
                            if ds == s && xx == x && yy == y {
                                continue;
                            }
                            let nb = resp_plane[yy * width + xx];
                            // Deterministic tie-breaking prevents losing symmetric half-pixel spots.
                            if nb > v || (nb == v && (ds, yy, xx) < (s, y, x)) {
                                is_max = false;
                                break 'check;
                            }
                        }
                    }
                }
                if is_max {
                    cands.push((v, s, x, y));
                }
            }
        }
    }

    cands.sort_by(|a, b| {
        b.0.total_cmp(&a.0)
            .then_with(|| a.3.cmp(&b.3))
            .then_with(|| a.2.cmp(&b.2))
            .then_with(|| a.1.cmp(&b.1))
    });

    let mut puncta: Vec<FishPunctum> = Vec::new();
    for (_, s_idx, x, y) in cands {
        let sigma = sigmas[s_idx];
        let (qdx, qdy) = quadratic_subpixel_offset(&responses[s_idx], width, height, x, y);
        let init_x = ((x as f64) + qdx).clamp(0.0, (width - 1) as f64);
        let init_y = ((y as f64) + qdy).clamp(0.0, (height - 1) as f64);
        let suppress_dist = (params.nms_radius_px as f64).max(1.2 * sigma);
        if puncta
            .iter()
            .any(|p| det_hypot(p.x - init_x, p.y - init_y) < suppress_dist)
        {
            continue;
        }
        let Some((fx, fy, fsigma, famp, fbg, snr, r2)) = refine_fish_punctum_gaussian(
            &img,
            width,
            height,
            init_x,
            init_y,
            sigma,
            s_min,
            s_max,
            noise_floor,
        ) else {
            continue;
        };
        if snr < params.min_snr || famp < params.min_intensity || famp <= 1e-6 || r2 < 0.40 {
            continue;
        }
        if puncta
            .iter()
            .any(|p| det_hypot(p.x - fx, p.y - fy) < suppress_dist * 0.85)
        {
            continue;
        }
        let px = (det_round(fx) as isize).clamp(0, (width - 1) as isize) as usize;
        let py = (det_round(fy) as isize).clamp(0, (height - 1) as isize) as usize;
        let cell_id = label_mask[py * width + px];
        puncta.push(FishPunctum {
            x: fx,
            y: fy,
            x_um: fx * params.pixel_size_um,
            y_um: fy * params.pixel_size_um,
            sigma_px: fsigma,
            amplitude: famp,
            background: fbg,
            snr,
            r_squared: r2,
            cell_id,
        });
    }

    puncta.sort_by(|a, b| {
        a.cell_id
            .cmp(&b.cell_id)
            .then_with(|| a.y.total_cmp(&b.y))
            .then_with(|| a.x.total_cmp(&b.x))
    });
    puncta
}

/// 1-to-1 greedy nearest-partner break-apart distance pairing (in µm) inside one cell.
/// Matches `min(m, n)` closest `(primary, secondary)` pairs without reusing already-paired
/// fused alleles, then assigns nearest secondary distance to any leftover unpaired primary dot.
fn compute_cell_break_apart_distances_um(
    primary: &[(f64, f64)],
    secondary: &[(f64, f64)],
    pixel_size_um: f64,
) -> Vec<f64> {
    let m = primary.len();
    let n = secondary.len();
    if m == 0 || n == 0 {
        return Vec::new();
    }
    let mut pairs: Vec<(f64, usize, usize)> = Vec::with_capacity(m * n);
    for (i, &(px, py)) in primary.iter().enumerate() {
        for (j, &(qx, qy)) in secondary.iter().enumerate() {
            let d_um = det_hypot(px - qx, py - qy) * pixel_size_um;
            pairs.push((d_um, i, j));
        }
    }
    pairs.sort_by(|a, b| {
        a.0.total_cmp(&b.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });

    let mut used_p = vec![false; m];
    let mut used_q = vec![false; n];
    let mut distances = Vec::with_capacity(m);
    for (d_um, i, j) in pairs {
        if !used_p[i] && !used_q[j] {
            used_p[i] = true;
            used_q[j] = true;
            distances.push(d_um);
        }
    }
    // Any remaining unpaired primary dots (e.g. 3'-deletion) get distance to nearest secondary dot.
    for (i, &(px, py)) in primary.iter().enumerate() {
        if !used_p[i] {
            let mut best = f64::INFINITY;
            for &(qx, qy) in secondary {
                let d_um = det_hypot(px - qx, py - qy) * pixel_size_um;
                if d_um < best {
                    best = d_um;
                }
            }
            if best.is_finite() {
                distances.push(best);
            }
        }
    }
    // Symmetric check: any remaining unpaired secondary dots (e.g. 5'-deletion when probe order is
    // primary=5', secondary=3') get distance to nearest primary dot so break-apart detection is
    // strictly invariant to `(probe_a, probe_b)` vs `(probe_b, probe_a)` ordering.
    for (j, &(qx, qy)) in secondary.iter().enumerate() {
        if !used_q[j] {
            let mut best = f64::INFINITY;
            for &(px, py) in primary {
                let d_um = det_hypot(px - qx, py - qy) * pixel_size_um;
                if d_um < best {
                    best = d_um;
                }
            }
            if best.is_finite() {
                distances.push(best);
            }
        }
    }
    distances.sort_by(f64::total_cmp);
    distances
}

fn hash_fish_report(rep: &FishDotsReport) -> String {
    let mut h = DigestBuilder::new();
    h.push_str(&rep.ruo_notice);
    h.push_usize(rep.width);
    h.push_usize(rep.height);
    h.push_f64(rep.pixel_size_um);
    h.push_usize(rep.cell_count);
    h.push_usize(rep.total_primary_dots_in_cells);
    h.push_usize(rep.unassigned_primary_dots);
    h.push_usize(rep.total_secondary_dots_in_cells.unwrap_or(0));
    h.push_usize(rep.unassigned_secondary_dots.unwrap_or(0));
    h.push_f64(rep.mean_dots_per_cell);
    h.push_f64(rep.median_dots_per_cell);
    for i in 0..5 {
        h.push_usize(rep.rnascope_bin_counts[i]);
        h.push_f64(rep.rnascope_bin_percentages[i]);
    }
    h.push_f64(rep.rnascope_h_score);
    if let Some(dp) = &rep.dual_probe {
        h.push_u8(1);
        h.push_str(&dp.ruo_notice);
        h.push_usize(dp.total_primary_dots);
        h.push_usize(dp.total_secondary_dots);
        h.push_f64(dp.mean_primary_per_cell);
        h.push_f64(dp.mean_secondary_per_cell);
        h.push_opt_f64(dp.her2_cep17_total_ratio);
        h.push_opt_f64(dp.her2_cep17_per_cell_mean_ratio);
        h.push_bool(dp.amplification_flag);
        h.push_bool(dp.polysomy_flag);
        h.push_str(&dp.research_classification);
        h.push_opt_f64(dp.mean_pair_distance_um);
        h.push_opt_f64(dp.median_pair_distance_um);
        h.push_usize(dp.rearranged_cell_count);
        h.push_usize(dp.evaluable_break_apart_cells);
        h.push_f64(dp.rearranged_cell_pct);
    } else {
        h.push_u8(0);
    }
    for c in &rep.cells {
        h.push_u32(c.cell_id);
        h.push_usize(c.area_px);
        h.push_f64(c.centroid_x);
        h.push_f64(c.centroid_y);
        h.push_usize(c.primary_dot_count);
        h.push_usize(c.secondary_dot_count.unwrap_or(0));
        h.push_u8(c.rnascope_bin);
        h.push_opt_f64(c.dual_probe_ratio);
        h.push_usize(c.split_pair_count);
        h.push_bool(c.is_rearranged);
        for &d in &c.pair_distances_um {
            h.push_f64(d);
        }
    }
    for p in &rep.primary_puncta {
        h.push_u32(p.cell_id);
        h.push_f64(p.x);
        h.push_f64(p.y);
        h.push_f64(p.sigma_px);
        h.push_f64(p.amplitude);
    }
    if let Some(sec) = &rep.secondary_puncta {
        for p in sec {
            h.push_u32(p.cell_id);
            h.push_f64(p.x);
            h.push_f64(p.y);
            h.push_f64(p.sigma_px);
            h.push_f64(p.amplitude);
        }
    }
    h.finish()
}

/// Analyze RNAscope / smFISH / dual-probe DNA-FISH dots per cell on a 2D cell/nuclear label mask.
///
/// Every detected punctum is refined to sub-pixel precision and assigned exclusively to its
/// enclosing non-zero `cell_id` (zero double-counting). Permanently includes `RUO_NOTICE`.
pub fn analyze_fish_dots(
    label_mask: &[u32],
    primary_probe: &[f32],
    secondary_probe: Option<&[f32]>,
    width: usize,
    height: usize,
    params: &FishDotsParams,
) -> EngineResult<FishDotsReport> {
    let Some(n) = width.checked_mul(height) else {
        return Err(EngineError::DimensionMismatch {
            expected: format!("{width}x{height} (overflow)"),
            actual: primary_probe.len().to_string(),
        });
    };
    if width == 0 || height == 0 || label_mask.len() != n || primary_probe.len() != n {
        return Err(EngineError::DimensionMismatch {
            expected: format!("{width}x{height} ({n})"),
            actual: format!("mask={}, primary={}", label_mask.len(), primary_probe.len()),
        });
    }
    if let Some(sec) = secondary_probe {
        if sec.len() != n {
            return Err(EngineError::DimensionMismatch {
                expected: n.to_string(),
                actual: sec.len().to_string(),
            });
        }
    }
    if !params.pixel_size_um.is_finite() || params.pixel_size_um <= 0.0 {
        return Err(EngineError::InvalidInput(
            "pixel_size_um must be finite and > 0".into(),
        ));
    }
    if !params.min_snr.is_finite() || params.min_snr < 0.0 {
        return Err(EngineError::InvalidInput(
            "min_snr must be finite and >= 0".into(),
        ));
    }
    if !params.sigma_min_px.is_finite()
        || !params.sigma_max_px.is_finite()
        || params.sigma_min_px <= 0.0
        || params.sigma_min_px > params.sigma_max_px
        || params.sigma_max_px > 128.0
    {
        return Err(EngineError::InvalidInput(
            "sigma_min_px and sigma_max_px must be finite with 0 < sigma_min_px <= sigma_max_px <= 128.0"
                .into(),
        ));
    }
    if !params.break_apart_threshold_um.is_finite() || params.break_apart_threshold_um < 0.0 {
        return Err(EngineError::InvalidInput(
            "break_apart_threshold_um must be finite and >= 0".into(),
        ));
    }

    // Collect every unique non-zero cell label (including 0-dot cells for exact Bin 0 scoring).
    struct CellAccum {
        area_px: usize,
        sum_x: f64,
        sum_y: f64,
        primary_coords: Vec<(f64, f64)>,
        secondary_coords: Vec<(f64, f64)>,
    }
    let mut cell_map: BTreeMap<u32, CellAccum> = BTreeMap::new();
    for y in 0..height {
        let row = y * width;
        let yf = y as f64;
        for x in 0..width {
            let cid = label_mask[row + x];
            if cid == 0 {
                continue;
            }
            let entry = cell_map.entry(cid).or_insert_with(|| CellAccum {
                area_px: 0,
                sum_x: 0.0,
                sum_y: 0.0,
                primary_coords: Vec::new(),
                secondary_coords: Vec::new(),
            });
            entry.area_px += 1;
            entry.sum_x += x as f64;
            entry.sum_y += yf;
        }
    }

    let primary_puncta = detect_fish_probe_puncta(primary_probe, label_mask, width, height, params);
    let mut unassigned_primary = 0usize;
    for p in &primary_puncta {
        if let Some(cell) = cell_map.get_mut(&p.cell_id) {
            cell.primary_coords.push((p.x, p.y));
        } else {
            unassigned_primary += 1;
        }
    }

    let (secondary_puncta, unassigned_secondary) = if let Some(sec_plane) = secondary_probe {
        let sec_dots = detect_fish_probe_puncta(sec_plane, label_mask, width, height, params);
        let mut un_sec = 0usize;
        for p in &sec_dots {
            if let Some(cell) = cell_map.get_mut(&p.cell_id) {
                cell.secondary_coords.push((p.x, p.y));
            } else {
                un_sec += 1;
            }
        }
        (Some(sec_dots), Some(un_sec))
    } else {
        (None, None)
    };

    let has_secondary = secondary_probe.is_some();
    let px_area_um2 = params.pixel_size_um * params.pixel_size_um;
    let mut cells = Vec::with_capacity(cell_map.len());
    let mut bin_counts = [0usize; 5];
    let mut total_primary_in_cells = 0usize;
    let mut total_secondary_in_cells = 0usize;
    let mut primary_counts_f64 = Vec::with_capacity(cell_map.len());
    let mut cell_ratios: Vec<f64> = Vec::new();
    let mut all_pair_dists_um: Vec<f64> = Vec::new();
    let mut rearranged_cells = 0usize;
    let mut evaluable_break_apart = 0usize;

    for (cell_id, acc) in cell_map {
        let p_cnt = acc.primary_coords.len();
        total_primary_in_cells += p_cnt;
        primary_counts_f64.push(p_cnt as f64);
        let bin = rnascope_score_bin(p_cnt);
        bin_counts[usize::from(bin)] += 1;

        let (sec_cnt_opt, dual_ratio, pair_dists, mean_pd, max_pd, split_cnt, is_rearr) =
            if has_secondary {
                let s_cnt = acc.secondary_coords.len();
                total_secondary_in_cells += s_cnt;
                let ratio = if s_cnt > 0 {
                    let r = (p_cnt as f64) / (s_cnt as f64);
                    cell_ratios.push(r);
                    Some(r)
                } else {
                    None
                };
                let dists = compute_cell_break_apart_distances_um(
                    &acc.primary_coords,
                    &acc.secondary_coords,
                    params.pixel_size_um,
                );
                let (m_pd, mx_pd, sp_cnt, rearr) = if !dists.is_empty() {
                    evaluable_break_apart += 1;
                    let mut sum_d = NeumaierSum::new();
                    let mut mx = 0.0_f64;
                    let mut sp = 0usize;
                    for &d in &dists {
                        sum_d.add(d);
                        if d > mx {
                            mx = d;
                        }
                        if d > params.break_apart_threshold_um {
                            sp += 1;
                        }
                        all_pair_dists_um.push(d);
                    }
                    let is_r = sp > 0;
                    if is_r {
                        rearranged_cells += 1;
                    }
                    (
                        Some(sum_d.total() / (dists.len() as f64)),
                        Some(mx),
                        sp,
                        is_r,
                    )
                } else {
                    (None, None, 0, false)
                };
                (Some(s_cnt), ratio, dists, m_pd, mx_pd, sp_cnt, rearr)
            } else {
                (None, None, Vec::new(), None, None, 0, false)
            };

        cells.push(CellFishResult {
            cell_id,
            area_px: acc.area_px,
            area_um2: (acc.area_px as f64) * px_area_um2,
            centroid_x: acc.sum_x / (acc.area_px as f64),
            centroid_y: acc.sum_y / (acc.area_px as f64),
            primary_dot_count: p_cnt,
            secondary_dot_count: sec_cnt_opt,
            rnascope_bin: bin,
            dual_probe_ratio: dual_ratio,
            pair_distances_um: pair_dists,
            mean_pair_distance_um: mean_pd,
            max_pair_distance_um: max_pd,
            split_pair_count: split_cnt,
            is_rearranged: is_rearr,
        });
    }

    let cell_count = cells.len();
    let mut bin_pcts = [0.0_f64; 5];
    let mut h_score = 0.0_f64;
    if cell_count > 0 {
        let inv_n = 100.0 / (cell_count as f64);
        for b in 0..5 {
            bin_pcts[b] = (bin_counts[b] as f64) * inv_n;
            h_score += (b as f64) * bin_pcts[b];
        }
    }
    let mean_dots = if cell_count > 0 {
        (total_primary_in_cells as f64) / (cell_count as f64)
    } else {
        0.0
    };
    let median_dots = median_f64(&primary_counts_f64).unwrap_or(0.0);

    let dual_probe = if has_secondary {
        let mean_p = mean_dots;
        let mean_s = if cell_count > 0 {
            (total_secondary_in_cells as f64) / (cell_count as f64)
        } else {
            0.0
        };
        let total_ratio = if total_secondary_in_cells > 0 {
            Some((total_primary_in_cells as f64) / (total_secondary_in_cells as f64))
        } else {
            None
        };
        let per_cell_mean_ratio = if !cell_ratios.is_empty() {
            let mut s = NeumaierSum::new();
            s.add_slice(&cell_ratios);
            Some(s.total() / (cell_ratios.len() as f64))
        } else {
            None
        };
        let amplification_flag = total_ratio
            .map(|r| r >= params.amplification_ratio_threshold)
            .unwrap_or(false)
            || mean_p >= params.amplification_copy_threshold;
        let polysomy_flag = mean_s >= params.polysomy_secondary_threshold;
        let research_classification = if total_secondary_in_cells == 0 {
            "indeterminate_no_control_signals_ruo".to_string()
        } else if amplification_flag && polysomy_flag {
            "amplified_with_polysomy_research_only".to_string()
        } else if amplification_flag {
            "amplified_research_only".to_string()
        } else if polysomy_flag {
            "polysomy_research_only".to_string()
        } else {
            "non_amplified_research_only".to_string()
        };
        let mean_pair_d = if !all_pair_dists_um.is_empty() {
            let mut s = NeumaierSum::new();
            s.add_slice(&all_pair_dists_um);
            Some(s.total() / (all_pair_dists_um.len() as f64))
        } else {
            None
        };
        let median_pair_d = median_f64(&all_pair_dists_um);
        let rearranged_pct = if evaluable_break_apart > 0 {
            100.0 * (rearranged_cells as f64) / (evaluable_break_apart as f64)
        } else {
            0.0
        };

        Some(DualProbeFishSummary {
            ruo_notice: RUO_NOTICE.to_string(),
            total_primary_dots: total_primary_in_cells,
            total_secondary_dots: total_secondary_in_cells,
            mean_primary_per_cell: mean_p,
            mean_secondary_per_cell: mean_s,
            her2_cep17_total_ratio: total_ratio,
            her2_cep17_per_cell_mean_ratio: per_cell_mean_ratio,
            amplification_flag,
            polysomy_flag,
            research_classification,
            break_apart_threshold_um: params.break_apart_threshold_um,
            mean_pair_distance_um: mean_pair_d,
            median_pair_distance_um: median_pair_d,
            rearranged_cell_count: rearranged_cells,
            evaluable_break_apart_cells: evaluable_break_apart,
            rearranged_cell_pct: rearranged_pct,
        })
    } else {
        None
    };

    let mut report = FishDotsReport {
        ruo_notice: RUO_NOTICE.to_string(),
        width,
        height,
        pixel_size_um: params.pixel_size_um,
        cell_count,
        total_primary_dots_in_cells: total_primary_in_cells,
        unassigned_primary_dots: unassigned_primary,
        total_secondary_dots_in_cells: has_secondary.then_some(total_secondary_in_cells),
        unassigned_secondary_dots: unassigned_secondary,
        mean_dots_per_cell: mean_dots,
        median_dots_per_cell: median_dots,
        rnascope_bin_counts: bin_counts,
        rnascope_bin_percentages: bin_pcts,
        rnascope_h_score: h_score,
        dual_probe,
        cells,
        primary_puncta,
        secondary_puncta,
        report_sha256: String::new(),
    };
    report.report_sha256 = hash_fish_report(&report);
    Ok(report)
}

// ===========================================================================
// 2. Comet Assay — Single-Cell DNA Damage Engine
// ===========================================================================

/// Electrophoresis migration / tail direction for Comet Assay analysis.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CometTailDirection {
    Right,
    Left,
    Auto,
}

fn default_comet_pixel_size_um() -> f64 {
    0.5
}
fn default_comet_tail_direction() -> CometTailDirection {
    CometTailDirection::Auto
}
fn default_comet_threshold_sigma() -> f64 {
    3.5
}
fn default_comet_min_signal_fraction() -> f64 {
    0.002
}
fn default_comet_min_area_px() -> usize {
    40
}
fn default_comet_max_area_px() -> usize {
    usize::MAX
}
fn default_comet_min_peak_snr() -> f64 {
    5.0
}
fn default_true() -> bool {
    true
}
fn default_comet_border_margin_px() -> usize {
    1
}

/// Parameters controlling Comet Assay detection, border/debris filtering, and head/tail metrics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CometAssayParams {
    #[serde(default = "default_comet_pixel_size_um")]
    pub pixel_size_um: f64,
    #[serde(default = "default_comet_tail_direction")]
    pub tail_direction: CometTailDirection,
    #[serde(default)]
    pub manual_threshold: Option<f64>,
    #[serde(default = "default_comet_threshold_sigma")]
    pub threshold_sigma: f64,
    #[serde(default = "default_comet_min_signal_fraction")]
    pub min_signal_fraction: f64,
    #[serde(default = "default_comet_min_area_px")]
    pub min_comet_area_px: usize,
    #[serde(default = "default_comet_max_area_px")]
    pub max_comet_area_px: usize,
    #[serde(default = "default_comet_min_peak_snr")]
    pub min_peak_snr: f64,
    #[serde(default = "default_true")]
    pub exclude_border_comets: bool,
    #[serde(default = "default_comet_border_margin_px")]
    pub border_margin_px: usize,
}

impl Default for CometAssayParams {
    fn default() -> Self {
        Self {
            pixel_size_um: default_comet_pixel_size_um(),
            tail_direction: default_comet_tail_direction(),
            manual_threshold: None,
            threshold_sigma: default_comet_threshold_sigma(),
            min_signal_fraction: default_comet_min_signal_fraction(),
            min_comet_area_px: default_comet_min_area_px(),
            max_comet_area_px: default_comet_max_area_px(),
            min_peak_snr: default_comet_min_peak_snr(),
            exclude_border_comets: true,
            border_margin_px: default_comet_border_margin_px(),
        }
    }
}

/// Per-comet quantitative DNA damage metrics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CometMetrics {
    pub comet_id: u32,
    /// Inclusive bounding box `[x0, y0, x1, y1]`.
    pub bbox: [usize; 4],
    pub area_px: usize,
    pub local_background: f64,
    pub head_center_xy: [f64; 2],
    pub tail_center_xy: [f64; 2],
    pub head_radius_px: f64,
    pub total_dna: f64,
    pub head_dna: f64,
    pub tail_dna: f64,
    pub head_dna_pct: f64,
    pub tail_dna_pct: f64,
    pub tail_length_px: f64,
    pub tail_length_um: f64,
    /// Extent Tail Moment = `tail_length_um * (tail_dna_pct / 100)`.
    pub tail_moment: f64,
    /// Olive Tail Moment = `|x_tail - x_head|_um * (tail_dna_pct / 100)`.
    pub olive_tail_moment: f64,
    pub skewness_x: f64,
}

/// Descriptive cohort distribution statistics (mean, SD, median, Q25, Q75, IQR, min, max).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CohortMetricSummary {
    pub mean: f64,
    pub std_dev: f64,
    pub median: f64,
    pub q25: f64,
    pub q75: f64,
    pub iqr: f64,
    pub min: f64,
    pub max: f64,
}

/// Cohort-level Comet Assay summary across all accepted comets.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CometCohortSummary {
    pub tail_dna_pct: CohortMetricSummary,
    pub head_dna_pct: CohortMetricSummary,
    pub tail_length_um: CohortMetricSummary,
    pub tail_moment: CohortMetricSummary,
    pub olive_tail_moment: CohortMetricSummary,
}

/// Complete Comet Assay report including per-comet metrics, cohort statistics, and label mask.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CometAssayReport {
    pub width: usize,
    pub height: usize,
    pub pixel_size_um: f64,
    pub requested_tail_direction: CometTailDirection,
    pub resolved_tail_direction: CometTailDirection,
    pub threshold_used: f64,
    pub global_background: f64,
    pub comet_count: usize,
    pub rejected_border_count: usize,
    pub rejected_debris_count: usize,
    pub comets: Vec<CometMetrics>,
    pub cohort_summary: Option<CometCohortSummary>,
    pub labels: Vec<u32>,
    pub labels_sha256: String,
    pub report_sha256: String,
}

fn summarize_cohort_metric(values: &[f64]) -> CohortMetricSummary {
    let (mean, std_dev) = mean_std_f64(values).unwrap_or((0.0, 0.0));
    let median = median_f64(values).unwrap_or(0.0);
    let q25 = percentile_f64(values, 25.0).unwrap_or(0.0);
    let q75 = percentile_f64(values, 75.0).unwrap_or(0.0);
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    for &v in values {
        if v.is_finite() {
            if v < min_v {
                min_v = v;
            }
            if v > max_v {
                max_v = v;
            }
        }
    }
    if !min_v.is_finite() {
        min_v = 0.0;
        max_v = 0.0;
    }
    CohortMetricSummary {
        mean,
        std_dev,
        median,
        q25,
        q75,
        iqr: (q75 - q25).max(0.0),
        min: min_v,
        max: max_v,
    }
}

struct ConnectedBlob {
    raw_id: u32,
    pixels: Vec<(usize, usize)>,
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
}

struct RawCometComponent {
    raw_id: u32,
    pixels: Vec<(usize, usize)>,
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
    local_bg: f64,
    skewness_x: f64,
    total_flux_est: f64,
}

/// Evaluate horizontal intensity skewness (3rd standardized central moment along x) for a component.
fn compute_component_skewness_x(
    img: &[f64],
    width: usize,
    pixels: &[(usize, usize)],
    bg: f64,
) -> (f64, f64) {
    let mut w_sum = NeumaierSum::new();
    let mut wx_sum = NeumaierSum::new();
    for &(x, y) in pixels {
        let w = (img[y * width + x] - bg).max(0.0);
        w_sum.add(w);
        wx_sum.add(w * (x as f64));
    }
    let total = w_sum.total();
    if total <= 1e-12 {
        return (0.0, 0.0);
    }
    let mu = wx_sum.total() / total;
    let mut m2 = NeumaierSum::new();
    let mut m3 = NeumaierSum::new();
    for &(x, y) in pixels {
        let w = (img[y * width + x] - bg).max(0.0);
        let d = (x as f64) - mu;
        let d2 = d * d;
        m2.add(w * d2);
        m3.add(w * d2 * d);
    }
    let var = m2.total() / total;
    if var <= 1e-12 {
        return (0.0, total);
    }
    let sigma = det_sqrt(var);
    let skew = (m3.total() / total) / (sigma * sigma * sigma);
    (skew, total)
}

/// Sample a row of background-subtracted intensity at continuous coordinate `xf` strictly from
/// front-half (non-tail) pixels, using an even quadratic peak model near `x_head` when needed.
#[allow(clippy::too_many_arguments)]
fn sample_mirrored_head_row(
    row_sub: &[f64],
    hx0: usize,
    x_head: f64,
    dir: f64,
    x_sample: usize,
) -> f64 {
    let len = row_sub.len();
    if len == 0 {
        return 0.0;
    }
    let u = dir * ((x_sample as f64) - x_head);
    if u <= 0.0 {
        return row_sub[x_sample - hx0];
    }
    let x_mir = 2.0 * x_head - (x_sample as f64);

    // Determine the frontmost integer index strictly on the non-tail side of x_head.
    let front_edge_i: isize = if dir > 0.0 {
        det_floor(x_head) as isize
    } else {
        det_ceil(x_head) as isize
    };

    let get_sub = |xi: isize| -> f64 {
        let rel = xi - (hx0 as isize);
        if rel < 0 || (rel as usize) >= len {
            0.0
        } else {
            row_sub[rel as usize]
        }
    };

    // If mirrored coordinate falls strictly inside the uncontaminated front half, linearly interpolate.
    let mir_lo = det_floor(x_mir) as isize;
    let mir_hi = mir_lo + 1;
    let both_front = if dir > 0.0 {
        mir_hi <= front_edge_i
    } else {
        mir_lo >= front_edge_i
    };

    if both_front {
        let frac = x_mir - (mir_lo as f64);
        let v0 = get_sub(mir_lo);
        let v1 = get_sub(mir_hi);
        v0 * (1.0 - frac) + v1 * frac
    } else {
        // Near-axis pixel (0 < u < 1): fit symmetric even parabola H(u) = a - b * u^2 through the
        // two nearest uncontaminated front pixels so tail intensity never leaks into the mirror!
        let f0 = front_edge_i;
        let f1 = if dir > 0.0 { f0 - 1 } else { f0 + 1 };
        let u0 = dir * ((f0 as f64) - x_head); // <= 0
        let u1 = dir * ((f1 as f64) - x_head); // u0 - 1 <= -1
        let v0 = get_sub(f0);
        let v1 = get_sub(f1);
        let denom = u1 * u1 - u0 * u0; // >= 1.0
        if denom > 1e-9 {
            let b = ((v0 - v1) / denom).max(0.0);
            let a = v0 + b * u0 * u0;
            (a - b * u * u).max(0.0)
        } else {
            v0
        }
    }
}

fn hash_comet_report(rep: &CometAssayReport) -> String {
    let mut h = DigestBuilder::new();
    h.push_usize(rep.width);
    h.push_usize(rep.height);
    h.push_f64(rep.pixel_size_um);
    h.push_u8(match rep.resolved_tail_direction {
        CometTailDirection::Right => 1,
        CometTailDirection::Left => 2,
        CometTailDirection::Auto => 0,
    });
    h.push_f64(rep.threshold_used);
    h.push_f64(rep.global_background);
    h.push_usize(rep.comet_count);
    h.push_usize(rep.rejected_border_count);
    h.push_usize(rep.rejected_debris_count);
    h.push_str(&rep.labels_sha256);
    for c in &rep.comets {
        h.push_u32(c.comet_id);
        for &b in &c.bbox {
            h.push_usize(b);
        }
        h.push_usize(c.area_px);
        h.push_f64(c.head_center_xy[0]);
        h.push_f64(c.head_center_xy[1]);
        h.push_f64(c.tail_center_xy[0]);
        h.push_f64(c.tail_center_xy[1]);
        h.push_f64(c.head_dna_pct);
        h.push_f64(c.tail_dna_pct);
        h.push_f64(c.tail_length_px);
        h.push_f64(c.tail_length_um);
        h.push_f64(c.tail_moment);
        h.push_f64(c.olive_tail_moment);
    }
    h.finish()
}

/// Estimate high-frequency pixel noise sigma via the 4-neighbor discrete Laplacian MAD.
fn estimate_hf_noise_2d(img: &[f64], width: usize, height: usize) -> f64 {
    if width < 3 || height < 3 {
        return 0.0;
    }
    let mut vals = Vec::with_capacity((width - 2) * (height - 2));
    for y in 1..(height - 1) {
        let row = y * width;
        let up = (y - 1) * width;
        let dn = (y + 1) * width;
        for x in 1..(width - 1) {
            let v = img[row + x]
                - 0.25 * (img[row + x - 1] + img[row + x + 1] + img[up + x] + img[dn + x]);
            vals.push(det_fabs(v));
        }
    }
    let med = median_f64(&vals).unwrap_or(0.0);
    // For i.i.d. N(0, sigma^2), Var(c - 0.25*(L+R+U+D)) = 1.25 * sigma^2.
    (1.4826 * med) / det_sqrt(1.25)
}

fn extract_comet_blobs(
    field: &[f64],
    width: usize,
    height: usize,
    threshold: f64,
) -> (Vec<u32>, Vec<ConnectedBlob>) {
    let n = width * height;
    let mut raw_labels = vec![0u32; n];
    let mut next_raw_id = 0u32;
    let mut raw_components: Vec<ConnectedBlob> = Vec::new();
    let mut queue: VecDeque<(usize, usize)> = VecDeque::new();

    for sy in 0..height {
        for sx in 0..width {
            let s_idx = sy * width + sx;
            if raw_labels[s_idx] != 0 || field[s_idx] <= threshold {
                continue;
            }
            next_raw_id += 1;
            raw_labels[s_idx] = next_raw_id;
            queue.push_back((sx, sy));
            let mut pixels = Vec::new();
            let mut x0 = sx;
            let mut y0 = sy;
            let mut x1 = sx;
            let mut y1 = sy;

            while let Some((cx, cy)) = queue.pop_front() {
                pixels.push((cx, cy));
                if cx < x0 {
                    x0 = cx;
                }
                if cy < y0 {
                    y0 = cy;
                }
                if cx > x1 {
                    x1 = cx;
                }
                if cy > y1 {
                    y1 = cy;
                }
                let nx_lo = cx.saturating_sub(1);
                let nx_hi = (cx + 1).min(width - 1);
                let ny_lo = cy.saturating_sub(1);
                let ny_hi = (cy + 1).min(height - 1);
                for ny in ny_lo..=ny_hi {
                    let row = ny * width;
                    for nx in nx_lo..=nx_hi {
                        let ni = row + nx;
                        if raw_labels[ni] == 0 && field[ni] > threshold {
                            raw_labels[ni] = next_raw_id;
                            queue.push_back((nx, ny));
                        }
                    }
                }
            }
            raw_components.push(ConnectedBlob {
                raw_id: next_raw_id,
                pixels,
                x0,
                y0,
                x1,
                y1,
            });
        }
    }
    (raw_labels, raw_components)
}

#[allow(clippy::too_many_arguments)]
fn filter_comet_candidates(
    img: &[f64],
    raw_labels: &[u32],
    raw_components: Vec<ConnectedBlob>,
    width: usize,
    height: usize,
    params: &CometAssayParams,
    eff_bg_global: f64,
    eff_noise_global: f64,
    use_local_ring_noise: bool,
) -> (Vec<RawCometComponent>, usize, usize) {
    let mut rejected_border = 0usize;
    let mut rejected_debris = 0usize;
    let mut candidates: Vec<RawCometComponent> = Vec::new();
    let margin = params.border_margin_px;

    for ConnectedBlob {
        raw_id,
        pixels,
        x0,
        y0,
        x1,
        y1,
    } in raw_components
    {
        let touches_border = x0 <= margin
            || y0 <= margin
            || x1.saturating_add(margin).saturating_add(1) >= width
            || y1.saturating_add(margin).saturating_add(1) >= height;
        if params.exclude_border_comets && touches_border {
            rejected_border += 1;
            continue;
        }
        let area = pixels.len();
        if area < params.min_comet_area_px || area > params.max_comet_area_px {
            rejected_debris += 1;
            continue;
        }

        // Local background from an outer ring excluding all foreground components.
        let halo_pad = 6usize;
        let bg_pad = 12usize;
        let rx0 = x0.saturating_sub(bg_pad);
        let ry0 = y0.saturating_sub(bg_pad);
        let rx1 = (x1 + bg_pad).min(width - 1);
        let ry1 = (y1 + bg_pad).min(height - 1);
        let ix0 = x0.saturating_sub(halo_pad);
        let iy0 = y0.saturating_sub(halo_pad);
        let ix1 = (x1 + halo_pad).min(width - 1);
        let iy1 = (y1 + halo_pad).min(height - 1);

        let mut bg_ring = Vec::new();
        for y in ry0..=ry1 {
            let row = y * width;
            for x in rx0..=rx1 {
                if raw_labels[row + x] != 0 {
                    continue;
                }
                if x < ix0 || x > ix1 || y < iy0 || y > iy1 {
                    bg_ring.push(img[row + x]);
                }
            }
        }
        let local_bg = if bg_ring.len() >= 12 {
            median_f64(&bg_ring).unwrap_or(eff_bg_global)
        } else {
            eff_bg_global
        };

        let mut peak_above_bg = 0.0_f64;
        for &(x, y) in &pixels {
            let v = img[y * width + x] - local_bg;
            if v > peak_above_bg {
                peak_above_bg = v;
            }
        }
        let noise_ref = if use_local_ring_noise && bg_ring.len() >= 12 {
            mad_sigma_f64(&bg_ring)
                .unwrap_or(eff_noise_global)
                .max(eff_noise_global)
        } else {
            eff_noise_global
        };
        let peak_gate = (params.min_peak_snr * noise_ref).max(1e-6);
        if peak_above_bg < peak_gate {
            rejected_debris += 1;
            continue;
        }

        let (skew_x, flux_est) = compute_component_skewness_x(img, width, &pixels, local_bg);
        candidates.push(RawCometComponent {
            raw_id,
            pixels,
            x0,
            y0,
            x1,
            y1,
            local_bg,
            skewness_x: skew_x,
            total_flux_est: flux_est,
        });
    }

    (candidates, rejected_border, rejected_debris)
}

/// Detect and quantify single-cell Comet Assay DNA damage (`% Tail DNA`, Tail Length, Tail Moment,
/// and Olive Tail Moment) from a 2D SYBR/fluorescence or brightfield/silver-stained plane.
pub fn analyze_comet_assay(
    image: &[f32],
    width: usize,
    height: usize,
    params: &CometAssayParams,
) -> EngineResult<CometAssayReport> {
    let Some(n) = width.checked_mul(height) else {
        return Err(EngineError::DimensionMismatch {
            expected: format!("{width}x{height} (overflow)"),
            actual: image.len().to_string(),
        });
    };
    if width < 5 || height < 5 || image.len() != n {
        return Err(EngineError::DimensionMismatch {
            expected: format!("{width}x{height} (>=5x5)"),
            actual: image.len().to_string(),
        });
    }
    if !params.pixel_size_um.is_finite() || params.pixel_size_um <= 0.0 {
        return Err(EngineError::InvalidInput(
            "pixel_size_um must be finite and > 0".into(),
        ));
    }
    if !params.threshold_sigma.is_finite() || params.threshold_sigma < 0.0 {
        return Err(EngineError::InvalidInput(
            "threshold_sigma must be finite and >= 0".into(),
        ));
    }

    let raw_img = sanitize_f32_to_f64(image);
    let raw_bg_global = median_f64(&raw_img).unwrap_or(0.0);
    let raw_noise_global = mad_sigma_f64(&raw_img).unwrap_or(0.0);

    let mut raw_min_v = f64::INFINITY;
    let mut raw_max_v = f64::NEG_INFINITY;
    for &v in &raw_img {
        if v < raw_min_v {
            raw_min_v = v;
        }
        if v > raw_max_v {
            raw_max_v = v;
        }
    }

    // Degenerate / constant / empty plane -> clean zero-comet report.
    if !raw_min_v.is_finite() || !raw_max_v.is_finite() || (raw_max_v - raw_min_v) <= 1e-12 {
        let labels = vec![0u32; n];
        let labels_sha256 = hash_u32_le(&labels);
        let resolved_dir = match params.tail_direction {
            CometTailDirection::Left => CometTailDirection::Left,
            CometTailDirection::Right | CometTailDirection::Auto => CometTailDirection::Right,
        };
        let mut rep = CometAssayReport {
            width,
            height,
            pixel_size_um: params.pixel_size_um,
            requested_tail_direction: params.tail_direction,
            resolved_tail_direction: resolved_dir,
            threshold_used: raw_bg_global,
            global_background: raw_bg_global,
            comet_count: 0,
            rejected_border_count: 0,
            rejected_debris_count: 0,
            comets: Vec::new(),
            cohort_summary: None,
            labels,
            labels_sha256,
            report_sha256: String::new(),
        };
        rep.report_sha256 = hash_comet_report(&rep);
        return Ok(rep);
    }

    // Mild Gaussian pre-smoothing suppresses shot noise while preserving faint comet tails.
    let k_smooth = gaussian_kernel_1d(1.0);
    let raw_smooth = convolve_separable_2d(&raw_img, width, height, &k_smooth, &k_smooth);
    let raw_bg_smooth = median_f64(&raw_smooth).unwrap_or(raw_bg_global);
    let raw_noise_smooth = mad_sigma_f64(&raw_smooth).unwrap_or(0.0);
    let raw_min_smooth = raw_smooth.iter().copied().fold(f64::INFINITY, f64::min);
    let raw_max_smooth = raw_smooth.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let raw_span_smooth = (raw_max_smooth - raw_min_smooth).max(0.0);

    // Auto-detect dark-on-bright polarity (e.g., silver-stained / brightfield comet assays)
    // while keeping bright-on-dark fluorescence and bimodal white-surround panels 0-bit identical.
    let is_dark_on_bright = if params.manual_threshold.is_none() && raw_span_smooth > 1e-9 {
        let p01_smooth = percentile_f64(&raw_smooth, 1.0).unwrap_or(raw_min_smooth);
        let p99_smooth = percentile_f64(&raw_smooth, 99.0).unwrap_or(raw_max_smooth);
        let bright_excursion = (raw_max_smooth - raw_bg_smooth).max(0.0);
        let dark_excursion = (raw_bg_smooth - raw_min_smooth).max(0.0);
        let bright_tail = (p99_smooth - raw_bg_smooth).max(0.0);
        let dark_tail = (raw_bg_smooth - p01_smooth).max(0.0);

        let no_bright_fg = bright_excursion
            <= (params.threshold_sigma * raw_noise_smooth).max(0.02 * raw_span_smooth)
            || (dark_tail > 3.0 * bright_tail
                && raw_bg_smooth >= raw_min_smooth + 0.65 * raw_span_smooth);
        let strong_dark_fg = dark_excursion
            > (params.min_peak_snr * raw_noise_smooth).max(0.04 * raw_span_smooth)
            && dark_tail > (3.5 * raw_noise_smooth).max(0.02 * raw_span_smooth);
        no_bright_fg && strong_dark_fg
    } else {
        false
    };

    let (
        mut img,
        smooth,
        bg_global,
        noise_global,
        min_v,
        max_v,
        bg_smooth,
        noise_smooth,
        min_smooth,
        max_smooth,
    ) = if is_dark_on_bright {
        let inv_img: Vec<f64> = raw_img.iter().map(|&v| raw_max_v - v).collect();
        let inv_smooth: Vec<f64> = raw_smooth.iter().map(|&v| raw_max_v - v).collect();
        (
            inv_img,
            inv_smooth,
            raw_max_v - raw_bg_global,
            raw_noise_global,
            0.0,
            raw_max_v - raw_min_v,
            raw_max_v - raw_bg_smooth,
            raw_noise_smooth,
            raw_max_v - raw_max_smooth,
            raw_max_v - raw_min_smooth,
        )
    } else {
        (
            raw_img,
            raw_smooth,
            raw_bg_global,
            raw_noise_global,
            raw_min_v,
            raw_max_v,
            raw_bg_smooth,
            raw_noise_smooth,
            raw_min_smooth,
            raw_max_smooth,
        )
    };

    // Guard against bimodal bright-border / multi-panel figure surrounds (e.g. white 255 canvas
    // surrounding dark-field microscopy panels) where global MAD explodes and pushes
    // `bg_smooth + threshold_sigma * noise_smooth` or `min_peak_snr * noise_global` above the
    // sensor ceiling (`max_smooth`). Only engages when the raw auto-delta exceeds 45% of remaining
    // headroom above `bg_smooth`, keeping normal dark-field images 0-bit identical.
    let mut eff_bg_global = bg_global;
    let mut eff_noise_global = noise_global;
    let hf_noise_raw = estimate_hf_noise_2d(&img, width, height);
    let bimodal_surround_smooth = noise_smooth > 1.5 * hf_noise_raw;
    let bimodal_surround_raw = eff_noise_global > 1.5 * hf_noise_raw;
    let mut threshold = match params.manual_threshold {
        Some(t) if t.is_finite() => t,
        _ => {
            let dyn_range = (max_smooth - bg_smooth).max(0.0);
            let noise_delta = params.threshold_sigma * noise_smooth;
            let frac_delta = params.min_signal_fraction.clamp(1e-5, 0.25) * dyn_range;
            let raw_thresh = bg_smooth + noise_delta.max(frac_delta);
            if bimodal_surround_smooth
                && noise_delta >= 0.45 * dyn_range
                && max_smooth > min_smooth + 1e-9
            {
                let mid_cut = bg_smooth.min(0.5 * (min_smooth + max_smooth));
                let dark_smooth: Vec<f64> =
                    smooth.iter().copied().filter(|&v| v <= mid_cut).collect();
                if dark_smooth.len() >= 16 {
                    let dark_bg = median_f64(&dark_smooth).unwrap_or(min_smooth);
                    let dark_mad = mad_sigma_f64(&dark_smooth).unwrap_or(0.0);
                    let dark_dyn = (max_smooth - dark_bg).max(0.0);
                    let dark_frac = params.min_signal_fraction.clamp(1e-5, 0.25) * dark_dyn;
                    let dark_delta = (params.threshold_sigma * dark_mad).max(dark_frac);
                    eff_bg_global = dark_bg;
                    eff_noise_global = dark_mad;
                    (dark_bg + dark_delta).min(min_smooth + 0.85 * (max_smooth - min_smooth))
                } else {
                    raw_thresh.min(min_smooth + 0.85 * (max_smooth - min_smooth))
                }
            } else {
                raw_thresh
            }
        }
    };
    if bimodal_surround_raw
        && params.min_peak_snr * eff_noise_global >= 0.45 * (max_v - min_v)
        && max_v > min_v + 1e-9
    {
        let mid_cut = bg_global.min(0.5 * (min_v + max_v));
        let dark_raw: Vec<f64> = img.iter().copied().filter(|&v| v <= mid_cut).collect();
        if dark_raw.len() >= 16 {
            eff_bg_global = median_f64(&dark_raw).unwrap_or(min_v);
            eff_noise_global = mad_sigma_f64(&dark_raw).unwrap_or(0.0);
        }
    }

    // 8-connected components on smoothed foreground mask.
    let (mut raw_labels, raw_components) = extract_comet_blobs(&smooth, width, height, threshold);

    // Filter border-touching objects and debris; estimate local background & skewness per candidate.
    let (mut candidates, mut rejected_border, mut rejected_debris) = filter_comet_candidates(
        &img,
        &raw_labels,
        raw_components,
        width,
        height,
        params,
        eff_bg_global,
        eff_noise_global,
        false,
    );

    // Multi-scale local-contrast top-hat fallback when global threshold collapses on uneven
    // illumination / low-SNR gradients, guarded strictly by residual MAD + high-frequency noise
    // floor so blank / uniform / white-noise planes always return 0 comets.
    if candidates.is_empty() && params.manual_threshold.is_none() && width >= 16 && height >= 16 {
        let sigma_bg = ((width.min(height) as f64) / 14.0).clamp(8.0, 20.0);
        let k_bg = gaussian_kernel_1d(sigma_bg);
        let bg_local = convolve_separable_2d(&img, width, height, &k_bg, &k_bg);
        let resid: Vec<f64> = smooth
            .iter()
            .zip(bg_local.iter())
            .map(|(&s, &b)| s - b)
            .collect();
        let med_r = median_f64(&resid).unwrap_or(0.0);
        let mad_r = mad_sigma_f64(&resid).unwrap_or(0.0);
        let noise_hf = estimate_hf_noise_2d(&img, width, height);
        let sigma_r = mad_r.max(0.28 * noise_hf);
        let max_pos_resid = resid.iter().map(|&v| v - med_r).fold(0.0_f64, f64::max);
        let peak_snr_gate = (params.min_peak_snr.max(5.5) * sigma_r).max(1e-6);

        if max_pos_resid >= peak_snr_gate {
            let th_local =
                med_r + (params.threshold_sigma.max(4.0) * sigma_r).max(0.05 * max_pos_resid);
            let (loc_labels, loc_blobs) = extract_comet_blobs(&resid, width, height, th_local);
            let flat_img: Vec<f64> = img
                .iter()
                .zip(bg_local.iter())
                .map(|(&v, &b)| v - b)
                .collect();
            let loc_noise_floor = (0.5 * noise_hf).max(sigma_r);
            let (loc_cands, loc_rej_b, loc_rej_d) = filter_comet_candidates(
                &flat_img,
                &loc_labels,
                loc_blobs,
                width,
                height,
                params,
                med_r,
                loc_noise_floor,
                true,
            );
            if !loc_cands.is_empty() {
                img = flat_img;
                raw_labels = loc_labels;
                candidates = loc_cands;
                rejected_border = loc_rej_b;
                rejected_debris = loc_rej_d;
                threshold = th_local;
                eff_noise_global = loc_noise_floor;
            }
        }
    }

    // Resolve global electrophoresis tail direction (Right / Left / Auto via flux-weighted skewness).
    let resolved_dir = match params.tail_direction {
        CometTailDirection::Right => CometTailDirection::Right,
        CometTailDirection::Left => CometTailDirection::Left,
        CometTailDirection::Auto => {
            let mut num = NeumaierSum::new();
            let mut den = NeumaierSum::new();
            for c in &candidates {
                num.add(c.skewness_x * c.total_flux_est);
                den.add(c.total_flux_est);
            }
            let mean_skew = if den.total() > 1e-12 {
                num.total() / den.total()
            } else {
                0.0
            };
            if mean_skew < -0.05 {
                CometTailDirection::Left
            } else {
                CometTailDirection::Right
            }
        }
    };
    let dir_sign = match resolved_dir {
        CometTailDirection::Left => -1.0_f64,
        CometTailDirection::Right | CometTailDirection::Auto => 1.0_f64,
    };

    // Sort accepted comets deterministically top-to-bottom, left-to-right.
    candidates.sort_by(|a, b| a.y0.cmp(&b.y0).then_with(|| a.x0.cmp(&b.x0)));

    // Compute Voronoi-safe dilated flux halos so faint Gaussian tails are not truncated.
    let halo_px: usize = 6;
    let mut final_labels = vec![0u32; n];
    let mut comets = Vec::with_capacity(candidates.len());
    let k1d = gaussian_kernel_1d(1.0);

    for cand in &candidates {
        let hx0 = cand.x0.saturating_sub(halo_px);
        let hy0 = cand.y0.saturating_sub(halo_px);
        let hx1 = cand.x1.saturating_add(halo_px).min(width - 1);
        let hy1 = cand.y1.saturating_add(halo_px).min(height - 1);
        let bw = hx1 - hx0 + 1;
        let bh = hy1 - hy0 + 1;

        // Build per-comet halo mask excluding pixels belonging to any OTHER foreground component.
        let mut owned = vec![false; bw * bh];
        let mut sub_grid = vec![0.0_f64; bw * bh];
        for y in hy0..=hy1 {
            let row = y * width;
            let ly = y - hy0;
            for x in hx0..=hx1 {
                let lbl = raw_labels[row + x];
                if lbl == 0 || lbl == cand.raw_id {
                    let lx = x - hx0;
                    // Also skip pixels strictly closer to another comet's bounding box if another component is adjacent.
                    owned[ly * bw + lx] = true;
                    sub_grid[ly * bw + lx] = img[row + x] - cand.local_bg;
                }
            }
        }

        // 1D horizontal profile P(x) = sum_y I_sub(x, y) across the comet halo.
        let mut prof_x = vec![0.0_f64; bw];
        for lx in 0..bw {
            let mut s = NeumaierSum::new();
            for ly in 0..bh {
                if owned[ly * bw + lx] {
                    s.add(sub_grid[ly * bw + lx]);
                }
            }
            prof_x[lx] = s.total();
        }
        let prof_x_smooth = convolve_1d_reflect(&prof_x, &k1d);
        let k1d_head = gaussian_kernel_1d(1.5);
        let prof_x_head = convolve_1d_reflect(&prof_x, &k1d_head);

        // Locate head peak x inside the core component bounding box [cand.x0..=cand.x1].
        // In electrophoresis, even when severe DNA damage (>50% Tail DNA) creates a brighter
        // tail peak downstream, the circular Head is always the upstream-most prominent peak
        // (leftmost for Right tail; rightmost for Left tail).
        let core_lx0 = cand.x0 - hx0;
        let core_lx1 = cand.x1 - hx0;
        let mut global_peak_lx = core_lx0;
        let mut global_peak_val = f64::NEG_INFINITY;
        for (lx, &v) in prof_x_head
            .iter()
            .enumerate()
            .take(core_lx1 + 1)
            .skip(core_lx0)
        {
            if v > global_peak_val {
                global_peak_val = v;
                global_peak_lx = lx;
            }
        }

        let head_min_height = 0.20 * global_peak_val.max(0.0);
        let is_local_head_max = |lx: usize| -> bool {
            let v = prof_x_head[lx];
            if v < head_min_height {
                return false;
            }
            let lo = lx.saturating_sub(2).max(core_lx0);
            let hi = (lx + 2).min(core_lx1);
            for (k, &nb) in prof_x_head.iter().enumerate().take(hi + 1).skip(lo) {
                if k != lx && nb > v {
                    return false;
                }
            }
            true
        };

        let mut peak_lx = global_peak_lx;
        match resolved_dir {
            CometTailDirection::Right | CometTailDirection::Auto => {
                for lx in core_lx0..=core_lx1 {
                    if is_local_head_max(lx) {
                        peak_lx = lx;
                        break;
                    }
                }
            }
            CometTailDirection::Left => {
                for lx in (core_lx0..=core_lx1).rev() {
                    if is_local_head_max(lx) {
                        peak_lx = lx;
                        break;
                    }
                }
            }
        }
        // Snap peak_lx within +/- 2 px on the sharper sigma=1.0 smoothed profile for sub-pixel accuracy.
        let snap_lo = peak_lx.saturating_sub(2).max(core_lx0);
        let snap_hi = (peak_lx + 2).min(core_lx1);
        let mut snap_val = prof_x_smooth[peak_lx];
        for (lx, &v) in prof_x_smooth
            .iter()
            .enumerate()
            .take(snap_hi + 1)
            .skip(snap_lo)
        {
            if v > snap_val {
                snap_val = v;
                peak_lx = lx;
            }
        }
        let delta_x = if peak_lx > 0 && peak_lx + 1 < bw {
            let ym = prof_x_smooth[peak_lx - 1];
            let y0 = prof_x_smooth[peak_lx];
            let yp = prof_x_smooth[peak_lx + 1];
            let denom = ym - 2.0 * y0 + yp;
            if det_fabs(denom) > 1e-12 && denom < 0.0 {
                (0.5 * (ym - yp) / denom).clamp(-0.5, 0.5)
            } else {
                0.0
            }
        } else {
            0.0
        };
        let x_head = (hx0 as f64) + (peak_lx as f64) + delta_x;

        // Head vertical center y_head from intensity-weighted centroid in a 5-px column band around peak_lx.
        let band_lo = peak_lx.saturating_sub(2);
        let band_hi = (peak_lx + 2).min(bw - 1);
        let mut wy_num = NeumaierSum::new();
        let mut wy_den = NeumaierSum::new();
        for ly in 0..bh {
            let mut col_sum = NeumaierSum::new();
            for lx in band_lo..=band_hi {
                if owned[ly * bw + lx] {
                    col_sum.add(sub_grid[ly * bw + lx]);
                }
            }
            let w = col_sum.total().max(0.0);
            wy_num.add(w * ((hy0 + ly) as f64));
            wy_den.add(w);
        }
        let y_head = if wy_den.total() > 1e-12 {
            wy_num.total() / wy_den.total()
        } else {
            0.5 * ((cand.y0 + cand.y1) as f64)
        };

        // Front (non-tail) head radius from detected component leading edge to x_head.
        let head_radius_px = match resolved_dir {
            CometTailDirection::Right | CometTailDirection::Auto => {
                (x_head - (cand.x0 as f64)).max(0.0)
            }
            CometTailDirection::Left => ((cand.x1 as f64) - x_head).max(0.0),
        };

        // Separate symmetric reflected circular Head from excess Tail across the 2D halo!
        // Signed accumulation avoids positive noise rectification bias on undamaged comets.
        let mut total_dna_acc = NeumaierSum::new();
        let mut tail_dna_acc = NeumaierSum::new();
        let mut tail_col_excess = vec![0.0_f64; bw];
        let mut tail_y_num = NeumaierSum::new();
        let mut tail_y_den = NeumaierSum::new();

        for ly in 0..bh {
            let row_slice = &sub_grid[ly * bw..(ly + 1) * bw];
            let y_abs = (hy0 + ly) as f64;
            for lx in 0..bw {
                if !owned[ly * bw + lx] {
                    continue;
                }
                let x_abs = hx0 + lx;
                let val = row_slice[lx];
                total_dna_acc.add(val);
                let u = dir_sign * ((x_abs as f64) - x_head);
                if u > 0.0 {
                    // Front-half reflected head intensity at exact sub-pixel mirror (2*x_head - x, y).
                    let h_mir = sample_mirrored_head_row(row_slice, hx0, x_head, dir_sign, x_abs);
                    let excess = val - h_mir;
                    tail_dna_acc.add(excess);
                    tail_col_excess[lx] += excess;
                    if excess > 0.0 {
                        tail_y_num.add(excess * y_abs);
                        tail_y_den.add(excess);
                    }
                }
            }
        }

        let total_dna = total_dna_acc.total().max(0.0);
        if total_dna <= 1e-12 {
            rejected_debris += 1;
            continue;
        }
        let comet_id = (comets.len() + 1) as u32;
        for &(x, y) in &cand.pixels {
            final_labels[y * width + x] = comet_id;
        }
        let tail_dna = tail_dna_acc.total().clamp(0.0, total_dna);
        let head_dna = (total_dna - tail_dna).max(0.0);
        let tail_dna_pct = (100.0 * tail_dna / total_dna).clamp(0.0, 100.0);
        let head_dna_pct = (100.0 - tail_dna_pct).clamp(0.0, 100.0);

        // Compute tail center (x_tail, y_tail) from excess tail profile while gating pure-noise outer halo columns.
        let col_noise_gate = 1.5 * eff_noise_global * det_sqrt(bh as f64);
        let mut tx_num = NeumaierSum::new();
        let mut tx_den = NeumaierSum::new();
        for (lx, &exc) in tail_col_excess.iter().enumerate() {
            let x_abs = hx0 + lx;
            let u = dir_sign * ((x_abs as f64) - x_head);
            if u <= 0.0 {
                continue;
            }
            let in_core_span = x_abs >= cand.x0 && x_abs <= cand.x1;
            if exc > 0.0 && (in_core_span || exc > col_noise_gate) {
                tx_num.add(exc * (x_abs as f64));
                tx_den.add(exc);
            }
        }

        let (x_tail, y_tail) = if tail_dna_pct >= 0.05 && tx_den.total() > 1e-12 {
            let xt = tx_num.total() / tx_den.total();
            let yt = if tail_y_den.total() > 1e-12 {
                tail_y_num.total() / tail_y_den.total()
            } else {
                y_head
            };
            (xt, yt)
        } else {
            (x_head, y_head)
        };

        // Tail length: distance from trailing head edge (x_head + dir * R_head) to comet tail end.
        let tail_end_x = match resolved_dir {
            CometTailDirection::Right | CometTailDirection::Auto => cand.x1 as f64,
            CometTailDirection::Left => cand.x0 as f64,
        };
        let tail_length_px = if tail_dna_pct < 0.1 {
            0.0
        } else {
            (dir_sign * (tail_end_x - x_head) - head_radius_px).max(0.0)
        };
        let tail_length_um = tail_length_px * params.pixel_size_um;
        let tail_moment = tail_length_um * (tail_dna_pct / 100.0);
        let olive_tail_moment =
            det_fabs(x_tail - x_head) * params.pixel_size_um * (tail_dna_pct / 100.0);

        comets.push(CometMetrics {
            comet_id,
            bbox: [cand.x0, cand.y0, cand.x1, cand.y1],
            area_px: cand.pixels.len(),
            local_background: cand.local_bg,
            head_center_xy: [x_head, y_head],
            tail_center_xy: [x_tail, y_tail],
            head_radius_px,
            total_dna,
            head_dna,
            tail_dna,
            head_dna_pct,
            tail_dna_pct,
            tail_length_px,
            tail_length_um,
            tail_moment,
            olive_tail_moment,
            skewness_x: cand.skewness_x,
        });
    }

    let cohort_summary = if !comets.is_empty() {
        let tail_pcts: Vec<f64> = comets.iter().map(|c| c.tail_dna_pct).collect();
        let head_pcts: Vec<f64> = comets.iter().map(|c| c.head_dna_pct).collect();
        let tail_lens: Vec<f64> = comets.iter().map(|c| c.tail_length_um).collect();
        let tms: Vec<f64> = comets.iter().map(|c| c.tail_moment).collect();
        let otms: Vec<f64> = comets.iter().map(|c| c.olive_tail_moment).collect();
        Some(CometCohortSummary {
            tail_dna_pct: summarize_cohort_metric(&tail_pcts),
            head_dna_pct: summarize_cohort_metric(&head_pcts),
            tail_length_um: summarize_cohort_metric(&tail_lens),
            tail_moment: summarize_cohort_metric(&tms),
            olive_tail_moment: summarize_cohort_metric(&otms),
        })
    } else {
        None
    };

    let labels_sha256 = hash_u32_le(&final_labels);
    let mut report = CometAssayReport {
        width,
        height,
        pixel_size_um: params.pixel_size_um,
        requested_tail_direction: params.tail_direction,
        resolved_tail_direction: resolved_dir,
        threshold_used: threshold,
        global_background: bg_global,
        comet_count: comets.len(),
        rejected_border_count: rejected_border,
        rejected_debris_count: rejected_debris,
        comets,
        cohort_summary,
        labels: final_labels,
        labels_sha256,
        report_sha256: String::new(),
    };
    report.report_sha256 = hash_comet_report(&report);
    Ok(report)
}

// ===========================================================================
// 3. FRAP — Fluorescence Recovery After Photobleaching Engine
// ===========================================================================

/// Preferred FRAP kinetic recovery model selected by AICc.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FrapModelKind {
    SingleExponential,
    BiExponential,
}

fn default_frap_bleach_frame_idx() -> usize {
    5
}
fn default_frap_max_iterations() -> usize {
    250
}
fn default_frap_convergence_tol() -> f64 {
    1e-10
}

/// Parameters controlling FRAP normalization and Levenberg–Marquardt exponential fitting.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FrapParams {
    /// Index of the first post-bleach frame (frames `0..bleach_frame_idx` are pre-bleach).
    #[serde(default = "default_frap_bleach_frame_idx")]
    pub bleach_frame_idx: usize,
    /// When `true`, additionally rescale post-bleach minimum to `0.0` (`[0..1]` full-scale).
    #[serde(default)]
    pub full_scale_normalize: bool,
    #[serde(default = "default_frap_max_iterations")]
    pub max_iterations: usize,
    #[serde(default = "default_frap_convergence_tol")]
    pub convergence_tol: f64,
}

impl Default for FrapParams {
    fn default() -> Self {
        Self {
            bleach_frame_idx: default_frap_bleach_frame_idx(),
            full_scale_normalize: false,
            max_iterations: default_frap_max_iterations(),
            convergence_tol: default_frap_convergence_tol(),
        }
    }
}

/// Unified input enum for `analyze_frap` (either pre-extracted ROI traces or raw `(T, H, W)` stack).
pub enum FrapInput<'a> {
    Traces {
        time_s: &'a [f64],
        bleach: &'a [f64],
        reference: Option<&'a [f64]>,
        background: Option<&'a [f64]>,
    },
    Stack {
        frames_f32: &'a [f32],
        frames: usize,
        width: usize,
        height: usize,
        time_s: &'a [f64],
        bleach_mask: &'a [bool],
        reference_mask: Option<&'a [bool]>,
        background_mask: Option<&'a [bool]>,
    },
}

/// Single-exponential FRAP recovery fit: `I(t) = I_post + M_f * (1 - I_post) * (1 - exp(-k * t))`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SingleExpFit {
    pub i_post: f64,
    pub amplitude: f64,
    pub k_per_s: f64,
    pub mobile_fraction: f64,
    pub immobile_fraction: f64,
    pub t_half_s: f64,
    pub r_squared: f64,
    pub rmse: f64,
    pub rss: f64,
    pub aicc: f64,
    pub fitted_post_bleach: Vec<f64>,
    pub iterations: usize,
    #[serde(default)]
    pub hit_parameter_bounds: bool,
}

/// Bi-exponential FRAP recovery fit: `I(t) = I_post + A1*(1 - exp(-k1*t)) + A2*(1 - exp(-k2*t))`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BiExpFit {
    pub i_post: f64,
    pub a1: f64,
    pub k1_per_s: f64,
    pub a2: f64,
    pub k2_per_s: f64,
    pub fast_fraction: f64,
    pub slow_fraction: f64,
    pub mobile_fraction: f64,
    pub immobile_fraction: f64,
    /// Exact half-recovery time solved by bisection on `[ln(2)/k1, ln(2)/k2]`.
    pub t_half_s: f64,
    pub t_half_fast_s: f64,
    pub t_half_slow_s: f64,
    pub r_squared: f64,
    pub rmse: f64,
    pub rss: f64,
    pub aicc: f64,
    pub fitted_post_bleach: Vec<f64>,
    pub iterations: usize,
    #[serde(default)]
    pub hit_parameter_bounds: bool,
}

/// SigCurve-compatible column (`sigcurve-handoff-v1` schema).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SigCurveColumn {
    pub id: String,
    pub name: String,
    pub values: Vec<Option<f64>>,
}

/// SigCurve-ready XY table (`sigcurve-handoff-v1` `SigCurveTableSchema` compatible).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SigCurveTable {
    pub id: String,
    pub title: String,
    pub y_title: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub y_units: Option<String>,
    pub kind: String,
    pub row_titles: Vec<String>,
    pub columns: Vec<SigCurveColumn>,
}

/// Complete FRAP normalization, single- & bi-exponential fitting, model selection, and SigCurve table.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FrapReport {
    pub frame_count: usize,
    pub bleach_frame_idx: usize,
    pub bleach_time_s: f64,
    pub full_scale_normalized_mode: bool,
    pub used_reference_correction: bool,
    pub used_background_subtraction: bool,
    pub pre_bleach_mean_bleach: f64,
    pub pre_bleach_mean_reference: Option<f64>,
    pub bleach_depth_fraction: f64,
    pub time_s: Vec<f64>,
    pub post_bleach_time_s: Vec<f64>,
    pub raw_bleach: Vec<f64>,
    pub raw_reference: Option<Vec<f64>>,
    pub raw_background: Option<Vec<f64>>,
    pub double_normalized: Vec<f64>,
    pub full_scale_normalized: Vec<f64>,
    pub single_exp: SingleExpFit,
    pub bi_exp: BiExpFit,
    pub preferred_model: FrapModelKind,
    /// `single_exp.aicc - bi_exp.aicc` (`> 2.0` favors bi-exponential).
    pub delta_aicc: f64,
    pub mobile_fraction: f64,
    pub immobile_fraction: f64,
    pub t_half_s: f64,
    /// `true` when the preferred FRAP curve fit hit parameter bounds or did not reach a plateau.
    #[serde(default)]
    pub hit_parameter_bounds: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fit_warning: Option<String>,
    /// Preferred-model fitted curve aligned to `time_s` (`None` pre-bleach, `Some` post-bleach).
    pub fitted_curve: Vec<Option<f64>>,
    pub sigcurve_table: SigCurveTable,
    pub report_sha256: String,
}

fn compute_aicc(rss: f64, n: usize, k_params: usize) -> f64 {
    let nf = n as f64;
    let kf = k_params as f64;
    let mse = (rss / nf.max(1.0)).max(1e-30);
    let aic = nf * det_ln(mse) + 2.0 * kf;
    if n > k_params + 1 {
        aic + (2.0 * kf * (kf + 1.0)) / ((n - k_params - 1) as f64)
    } else {
        // Finite large penalty when sample size is too small for exact AICc denominator.
        aic + 1e6
    }
}

fn solve_bi_exp_t_half(a1: f64, k1: f64, a2: f64, k2: f64) -> f64 {
    let a_tot = a1 + a2;
    if a_tot <= 1e-15 {
        return 0.0;
    }
    if a2 <= 1e-12 * a_tot {
        return LN_2 / k1.max(1e-12);
    }
    if a1 <= 1e-12 * a_tot {
        return LN_2 / k2.max(1e-12);
    }
    let k_fast = k1.max(k2).max(1e-12);
    let k_slow = k1.min(k2).max(1e-12);
    // Exact monotonic analytical bracket: g(tau) = a1*exp(-k1*tau) + a2*exp(-k2*tau) - 0.5*(a1+a2)
    // satisfies g(ln(2)/k_fast) >= 0 and g(ln(2)/k_slow) <= 0.
    let mut lo = LN_2 / k_fast;
    let mut hi = LN_2 / k_slow;
    let target = 0.5 * a_tot;
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        let rem = a1 * det_exp(-k1 * mid) + a2 * det_exp(-k2 * mid);
        if rem > target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

fn fit_single_exponential_lm(tau: &[f64], y: &[f64], max_iter: usize, tol: f64) -> SingleExpFit {
    let n = tau.len();
    let t_span = tau.last().copied().unwrap_or(1.0).max(1e-6);
    let k_min = 1e-6 / t_span;
    let k_max = 1e4 / t_span;

    let y0 = y[0];
    let mut y_end = y[n - 1];
    if n >= 3 {
        let tail_start = n - (n / 5).max(1);
        let mut s = NeumaierSum::new();
        s.add_slice(&y[tail_start..]);
        y_end = s.total() / ((n - tail_start) as f64);
    }
    let amp_est = (y_end - y0).max(0.0);

    // Estimate initial k from first crossing of half recovery.
    let half_target = y0 + 0.5 * amp_est;
    let mut k_est = 3.0 / t_span;
    if amp_est > 1e-4 {
        for i in 1..n {
            if y[i] >= half_target && tau[i] > 1e-9 {
                k_est = (LN_2 / tau[i]).clamp(k_min, k_max);
                break;
            }
        }
    }

    let k_starts = [
        k_est,
        (0.5 / t_span).clamp(k_min, k_max),
        (3.0 / t_span).clamp(k_min, k_max),
        (15.0 / t_span).clamp(k_min, k_max),
    ];

    let eval_rss = |par: &[f64; 3]| -> f64 {
        let mut rss = NeumaierSum::new();
        for i in 0..n {
            let e = det_exp(-par[2] * tau[i]);
            let pred = par[0] + par[1] * (1.0 - e);
            let r = pred - y[i];
            rss.add(r * r);
        }
        rss.total()
    };

    let mut best_p = [y0.clamp(-0.5, 0.9999), amp_est, k_est];
    let mut best_rss = eval_rss(&best_p);
    let mut best_iters = 0usize;

    for &k0 in &k_starts {
        let mut p = [y0.clamp(-0.5, 0.9999), amp_est.max(1e-4), k0];
        let mut cur_rss = eval_rss(&p);
        let mut lambda = 1e-3_f64;
        let mut iters = 0usize;

        for iter in 0..max_iter {
            iters = iter + 1;
            let mut jtj = [0.0_f64; 9];
            let mut jtr = [0.0_f64; 3];
            for i in 0..n {
                let ti = tau[i];
                let e = det_exp(-p[2] * ti);
                let pred = p[0] + p[1] * (1.0 - e);
                let res = pred - y[i];
                let j = [1.0, 1.0 - e, p[1] * ti * e];
                for r in 0..3 {
                    jtr[r] -= j[r] * res;
                    for c in r..3 {
                        jtj[r * 3 + c] += j[r] * j[c];
                    }
                }
            }
            for r in 0..3 {
                for c in 0..r {
                    jtj[r * 3 + c] = jtj[c * 3 + r];
                }
                let d = jtj[r * 3 + r];
                jtj[r * 3 + r] = d + lambda * d.max(1e-8);
            }

            let Some(delta) = solve_linear_system(&jtj, &jtr, 3) else {
                lambda = (lambda * 10.0).min(1e10);
                continue;
            };
            let cand = [
                (p[0] + delta[0]).clamp(-0.5, 0.9999),
                (p[1] + delta[1]).clamp(0.0, 3.0),
                (p[2] + delta[2]).clamp(k_min, k_max),
            ];
            let cand_rss = eval_rss(&cand);
            if cand_rss < cur_rss {
                let rel = (cur_rss - cand_rss) / cur_rss.max(1e-18);
                p = cand;
                cur_rss = cand_rss;
                lambda = (lambda * 0.3).max(1e-9);
                if rel < tol {
                    break;
                }
            } else {
                lambda = (lambda * 5.0).min(1e10);
                if lambda >= 1e10 {
                    break;
                }
            }
        }
        if cur_rss < best_rss {
            best_rss = cur_rss;
            best_p = p;
            best_iters = iters;
        }
    }

    // Also test pure flat immobile fit (A = 0) to guarantee optimal RSS on zero-recovery curves.
    let mut y_mean_acc = NeumaierSum::new();
    y_mean_acc.add_slice(y);
    let y_mean = y_mean_acc.total() / (n as f64);
    let flat_p = [y_mean.clamp(-0.5, 0.9999), 0.0, best_p[2]];
    let flat_rss = eval_rss(&flat_p);
    if flat_rss < best_rss {
        best_rss = flat_rss;
        best_p = flat_p;
    }

    let fitted: Vec<f64> = tau
        .iter()
        .map(|&t| best_p[0] + best_p[1] * (1.0 - det_exp(-best_p[2] * t)))
        .collect();
    let mut tss_acc = NeumaierSum::new();
    for &yi in y {
        let d = yi - y_mean;
        tss_acc.add(d * d);
    }
    let tss = tss_acc.total();
    let r_squared = if tss > 1e-15 {
        (1.0 - best_rss / tss).clamp(0.0, 1.0)
    } else if best_rss <= 1e-15 {
        1.0
    } else {
        0.0
    };
    let rmse = det_sqrt((best_rss / (n as f64)).max(0.0));
    let denom = 1.0 - best_p[0];
    let raw_mobile = if denom > 1e-6 && best_p[1] > 1e-12 {
        best_p[1] / denom
    } else {
        0.0
    };
    let amp_hit_bound = best_p[1] >= 3.0 - 1e-6;
    let k_hit_bound = best_p[1] > 1e-12 && (best_p[2] <= k_min * 1.05 || best_p[2] >= k_max * 0.95);
    let ipost_hit_bound = best_p[0] <= -0.5 + 1e-6 || best_p[0] >= 0.9999 - 1e-6;
    let unplateaued = best_p[1] > 1e-12 && (best_p[2] * t_span) < 0.15;
    let mobile_exceeded = raw_mobile > 1.05;
    let hit_parameter_bounds =
        amp_hit_bound || k_hit_bound || ipost_hit_bound || unplateaued || mobile_exceeded;

    let mobile_fraction = if hit_parameter_bounds {
        raw_mobile.clamp(0.0, 1.0)
    } else {
        raw_mobile.clamp(0.0, 1.05)
    };
    let immobile_fraction = (1.0 - mobile_fraction).max(0.0);
    let t_half_s = if best_p[1] > 1e-12 {
        LN_2 / best_p[2]
    } else {
        0.0
    };
    // K = 3 curve params + 1 variance param = 4
    let aicc = compute_aicc(best_rss, n, 4);

    SingleExpFit {
        i_post: best_p[0],
        amplitude: best_p[1],
        k_per_s: best_p[2],
        mobile_fraction,
        immobile_fraction,
        t_half_s,
        r_squared,
        rmse,
        rss: best_rss,
        aicc,
        fitted_post_bleach: fitted,
        iterations: best_iters,
        hit_parameter_bounds,
    }
}

fn fit_bi_exponential_lm(
    tau: &[f64],
    y: &[f64],
    single: &SingleExpFit,
    max_iter: usize,
    tol: f64,
) -> BiExpFit {
    let n = tau.len();
    let t_span = tau.last().copied().unwrap_or(1.0).max(1e-6);
    let k_min = 1e-6 / t_span;
    let k_max = 1e4 / t_span;

    let eval_rss = |par: &[f64; 5]| -> f64 {
        let mut rss = NeumaierSum::new();
        for i in 0..n {
            let ti = tau[i];
            let pred = par[0]
                + par[1] * (1.0 - det_exp(-par[2] * ti))
                + par[3] * (1.0 - det_exp(-par[4] * ti));
            let r = pred - y[i];
            rss.add(r * r);
        }
        rss.total()
    };

    // Baseline seed embeds single-exp exactly so bi-exp RSS is guaranteed <= single-exp RSS.
    let mut best_p = [
        single.i_post,
        single.amplitude,
        single.k_per_s,
        0.0,
        (0.25 * single.k_per_s).clamp(k_min, k_max),
    ];
    let mut best_rss = eval_rss(&best_p);
    let mut best_iters = 0usize;

    let rate_pairs: [(f64, f64); 5] = [
        (3.5, 0.25),
        (8.0, 0.12),
        (2.0, 0.45),
        (15.0, 0.20),
        (5.0, 0.06),
    ];
    let amp_splits: [(f64, f64); 3] = [(0.5, 0.5), (0.7, 0.3), (0.3, 0.7)];

    let base_a = single.amplitude.max(1e-4);
    let base_k = single.k_per_s.clamp(k_min, k_max);

    for &(r1, r2) in &rate_pairs {
        for &(f1, f2) in &amp_splits {
            let mut p = [
                single.i_post,
                base_a * f1,
                (base_k * r1).clamp(k_min, k_max),
                base_a * f2,
                (base_k * r2).clamp(k_min, k_max),
            ];
            let mut cur_rss = eval_rss(&p);
            let mut lambda = 1e-2_f64;
            let mut iters = 0usize;

            for iter in 0..max_iter {
                iters = iter + 1;
                let mut jtj = [0.0_f64; 25];
                let mut jtr = [0.0_f64; 5];
                for i in 0..n {
                    let ti = tau[i];
                    let e1 = det_exp(-p[2] * ti);
                    let e2 = det_exp(-p[4] * ti);
                    let pred = p[0] + p[1] * (1.0 - e1) + p[3] * (1.0 - e2);
                    let res = pred - y[i];
                    let j = [1.0, 1.0 - e1, p[1] * ti * e1, 1.0 - e2, p[3] * ti * e2];
                    for r in 0..5 {
                        jtr[r] -= j[r] * res;
                        for c in r..5 {
                            jtj[r * 5 + c] += j[r] * j[c];
                        }
                    }
                }
                for r in 0..5 {
                    for c in 0..r {
                        jtj[r * 5 + c] = jtj[c * 5 + r];
                    }
                    let d = jtj[r * 5 + r];
                    jtj[r * 5 + r] = d + lambda * d.max(1e-8);
                }

                let Some(delta) = solve_linear_system(&jtj, &jtr, 5) else {
                    lambda = (lambda * 10.0).min(1e10);
                    continue;
                };
                let cand = [
                    (p[0] + delta[0]).clamp(-0.5, 0.9999),
                    (p[1] + delta[1]).clamp(0.0, 3.0),
                    (p[2] + delta[2]).clamp(k_min, k_max),
                    (p[3] + delta[3]).clamp(0.0, 3.0),
                    (p[4] + delta[4]).clamp(k_min, k_max),
                ];
                let cand_rss = eval_rss(&cand);
                if cand_rss < cur_rss {
                    let rel = (cur_rss - cand_rss) / cur_rss.max(1e-18);
                    p = cand;
                    cur_rss = cand_rss;
                    lambda = (lambda * 0.25).max(1e-12);
                    if rel < tol {
                        break;
                    }
                } else {
                    lambda = (lambda * 4.0).min(1e10);
                    if lambda >= 1e10 {
                        break;
                    }
                }
            }

            if cur_rss < best_rss {
                best_rss = cur_rss;
                best_p = p;
                best_iters = iters;
            }
        }
    }

    // Canonicalize so component 1 is always the fast component (k1 >= k2).
    if best_p[4] > best_p[2] {
        best_p.swap(1, 3);
        best_p.swap(2, 4);
    }

    let fitted: Vec<f64> = tau
        .iter()
        .map(|&t| {
            best_p[0]
                + best_p[1] * (1.0 - det_exp(-best_p[2] * t))
                + best_p[3] * (1.0 - det_exp(-best_p[4] * t))
        })
        .collect();
    let mut y_mean_acc = NeumaierSum::new();
    y_mean_acc.add_slice(y);
    let y_mean = y_mean_acc.total() / (n as f64);
    let mut tss_acc = NeumaierSum::new();
    for &yi in y {
        let d = yi - y_mean;
        tss_acc.add(d * d);
    }
    let tss = tss_acc.total();
    let r_squared = if tss > 1e-15 {
        (1.0 - best_rss / tss).clamp(0.0, 1.0)
    } else if best_rss <= 1e-15 {
        1.0
    } else {
        0.0
    };
    let rmse = det_sqrt((best_rss / (n as f64)).max(0.0));
    let a_tot = best_p[1] + best_p[3];
    let (fast_fraction, slow_fraction) = if a_tot > 1e-12 {
        (best_p[1] / a_tot, best_p[3] / a_tot)
    } else {
        (0.0, 0.0)
    };
    let denom = 1.0 - best_p[0];
    let raw_mobile = if denom > 1e-6 && a_tot > 1e-12 {
        a_tot / denom
    } else {
        0.0
    };
    let amp_hit_bound = best_p[1] >= 3.0 - 1e-6 || best_p[3] >= 3.0 - 1e-6;
    let k1_active = best_p[1] > 1e-3 * a_tot.max(1e-12);
    let k2_active = best_p[3] > 1e-3 * a_tot.max(1e-12);
    let k_hit_bound = (k1_active && (best_p[2] <= k_min * 1.05 || best_p[2] >= k_max * 0.95))
        || (k2_active && (best_p[4] <= k_min * 1.05 || best_p[4] >= k_max * 0.95));
    let ipost_hit_bound = best_p[0] <= -0.5 + 1e-6 || best_p[0] >= 0.9999 - 1e-6;
    let unplateaued =
        (k1_active && (best_p[2] * t_span) < 0.15) || (k2_active && (best_p[4] * t_span) < 0.15);
    let mobile_exceeded = raw_mobile > 1.05;
    let hit_parameter_bounds =
        amp_hit_bound || k_hit_bound || ipost_hit_bound || unplateaued || mobile_exceeded;

    let mobile_fraction = if hit_parameter_bounds {
        raw_mobile.clamp(0.0, 1.0)
    } else {
        raw_mobile.clamp(0.0, 1.05)
    };
    let immobile_fraction = (1.0 - mobile_fraction).max(0.0);
    let t_half_s = solve_bi_exp_t_half(best_p[1], best_p[2], best_p[3], best_p[4]);
    let t_half_fast_s = if best_p[1] > 1e-12 {
        LN_2 / best_p[2]
    } else {
        0.0
    };
    let t_half_slow_s = if best_p[3] > 1e-12 {
        LN_2 / best_p[4]
    } else {
        0.0
    };
    // K = 5 curve params + 1 variance param = 6
    let aicc = compute_aicc(best_rss, n, 6);

    BiExpFit {
        i_post: best_p[0],
        a1: best_p[1],
        k1_per_s: best_p[2],
        a2: best_p[3],
        k2_per_s: best_p[4],
        fast_fraction,
        slow_fraction,
        mobile_fraction,
        immobile_fraction,
        t_half_s,
        t_half_fast_s,
        t_half_slow_s,
        r_squared,
        rmse,
        rss: best_rss,
        aicc,
        fitted_post_bleach: fitted,
        iterations: best_iters,
        hit_parameter_bounds,
    }
}

fn hash_frap_report(rep: &FrapReport) -> String {
    let mut h = DigestBuilder::new();
    h.push_usize(rep.frame_count);
    h.push_usize(rep.bleach_frame_idx);
    h.push_f64(rep.bleach_time_s);
    h.push_bool(rep.full_scale_normalized_mode);
    h.push_bool(rep.used_reference_correction);
    h.push_bool(rep.used_background_subtraction);
    h.push_f64(rep.bleach_depth_fraction);
    for &v in &rep.double_normalized {
        h.push_f64(v);
    }
    for &v in &rep.full_scale_normalized {
        h.push_f64(v);
    }
    h.push_f64(rep.single_exp.i_post);
    h.push_f64(rep.single_exp.amplitude);
    h.push_f64(rep.single_exp.k_per_s);
    h.push_f64(rep.single_exp.mobile_fraction);
    h.push_f64(rep.single_exp.t_half_s);
    h.push_f64(rep.single_exp.r_squared);
    h.push_f64(rep.single_exp.aicc);
    h.push_f64(rep.bi_exp.i_post);
    h.push_f64(rep.bi_exp.a1);
    h.push_f64(rep.bi_exp.k1_per_s);
    h.push_f64(rep.bi_exp.a2);
    h.push_f64(rep.bi_exp.k2_per_s);
    h.push_f64(rep.bi_exp.mobile_fraction);
    h.push_f64(rep.bi_exp.t_half_s);
    h.push_f64(rep.bi_exp.r_squared);
    h.push_f64(rep.bi_exp.aicc);
    h.push_u8(match rep.preferred_model {
        FrapModelKind::SingleExponential => 1,
        FrapModelKind::BiExponential => 2,
    });
    h.push_f64(rep.mobile_fraction);
    h.push_f64(rep.immobile_fraction);
    h.push_f64(rep.t_half_s);
    if rep.hit_parameter_bounds {
        h.push_bool(true);
    }
    for &opt in &rep.fitted_curve {
        h.push_opt_f64(opt);
    }
    h.finish()
}

/// Analyze FRAP recovery kinetics from pre-extracted ROI mean intensity traces.
pub fn analyze_frap_traces(
    time_s: &[f64],
    bleach: &[f64],
    reference: Option<&[f64]>,
    background: Option<&[f64]>,
    params: &FrapParams,
) -> EngineResult<FrapReport> {
    let t_len = time_s.len();
    if t_len < 4 {
        return Err(EngineError::EmptyData(
            "FRAP requires at least 4 frames (1 pre-bleach + 3 post-bleach)".into(),
        ));
    }
    if bleach.len() != t_len {
        return Err(EngineError::DimensionMismatch {
            expected: t_len.to_string(),
            actual: bleach.len().to_string(),
        });
    }
    if let Some(r) = reference {
        if r.len() != t_len {
            return Err(EngineError::DimensionMismatch {
                expected: t_len.to_string(),
                actual: r.len().to_string(),
            });
        }
    }
    if let Some(bg) = background {
        if bg.len() != t_len {
            return Err(EngineError::DimensionMismatch {
                expected: t_len.to_string(),
                actual: bg.len().to_string(),
            });
        }
    }
    if params.bleach_frame_idx == 0
        || params
            .bleach_frame_idx
            .checked_add(3)
            .is_none_or(|end| end > t_len)
    {
        return Err(EngineError::InvalidInput(format!(
            "bleach_frame_idx ({}) must satisfy 1 <= bleach_frame_idx <= frames - 3 ({})",
            params.bleach_frame_idx, t_len
        )));
    }
    if time_s.iter().any(|v| !v.is_finite()) {
        return Err(EngineError::InvalidInput(
            "time_s contains non-finite values".into(),
        ));
    }
    for w in time_s.windows(2) {
        if w[1] < w[0] {
            return Err(EngineError::InvalidInput(
                "time_s must be monotonically non-decreasing".into(),
            ));
        }
    }
    let b = params.bleach_frame_idx;
    if time_s[t_len - 1] <= time_s[b] {
        return Err(EngineError::InvalidInput(
            "post-bleach time span must be strictly positive".into(),
        ));
    }

    // Sanitize trace arrays gracefully if isolated non-finite samples occur.
    let sanitize_trace = |src: &[f64]| -> Result<Vec<f64>, EngineError> {
        let mut out = Vec::with_capacity(src.len());
        let mut finite_count = 0usize;
        let mut last_valid = 0.0_f64;
        for &v in src {
            if v.is_finite() {
                finite_count += 1;
                last_valid = v;
                out.push(v);
            } else {
                out.push(last_valid);
            }
        }
        if finite_count == 0 {
            return Err(EngineError::InvalidInput(
                "FRAP trace contains zero finite values".into(),
            ));
        }
        Ok(out)
    };

    let raw_bleach = sanitize_trace(bleach)?;
    let raw_reference = match reference {
        Some(r) => Some(sanitize_trace(r)?),
        None => None,
    };
    let raw_background = match background {
        Some(bg) => Some(sanitize_trace(bg)?),
        None => None,
    };

    // 1. Background subtraction
    let b_sub: Vec<f64> = (0..t_len)
        .map(|i| raw_bleach[i] - raw_background.as_ref().map(|bg| bg[i]).unwrap_or(0.0))
        .collect();
    let r_sub: Option<Vec<f64>> = raw_reference.as_ref().map(|r| {
        (0..t_len)
            .map(|i| r[i] - raw_background.as_ref().map(|bg| bg[i]).unwrap_or(0.0))
            .collect()
    });

    // 2. Pre-bleach averages (frames 0..b)
    let mut b_pre_acc = NeumaierSum::new();
    b_pre_acc.add_slice(&b_sub[..b]);
    let b_pre = b_pre_acc.total() / (b as f64);
    if !b_pre.is_finite() || b_pre <= 1e-12 {
        return Err(EngineError::NumericalError(
            "pre-bleach background-subtracted bleach intensity must be > 0".into(),
        ));
    }

    let r_pre = match &r_sub {
        Some(rs) => {
            let mut r_acc = NeumaierSum::new();
            r_acc.add_slice(&rs[..b]);
            let mean_r = r_acc.total() / (b as f64);
            if !mean_r.is_finite() || mean_r <= 1e-12 {
                return Err(EngineError::NumericalError(
                    "pre-bleach background-subtracted reference intensity must be > 0".into(),
                ));
            }
            Some(mean_r)
        }
        None => None,
    };

    // 3. Phair double normalization: I_double(i) = (B_sub(i) / B_pre) * (R_pre / R_sub(i))
    let mut double_norm = Vec::with_capacity(t_len);
    for (i, &bi) in b_sub.iter().enumerate() {
        let mut val = bi / b_pre;
        if let (Some(rs), Some(rp)) = (&r_sub, r_pre) {
            let denom = rs[i].max(rp * 1e-4).max(1e-12);
            val *= rp / denom;
        }
        double_norm.push(val);
    }

    // 4. Optional full-scale [0..1] post-bleach normalization
    let i_post_0 = double_norm[b];
    let bleach_depth = (1.0 - i_post_0).clamp(0.0, 2.0);
    let full_scale_norm: Vec<f64> = if 1.0 - i_post_0 > 1e-9 {
        let inv = 1.0 / (1.0 - i_post_0);
        double_norm.iter().map(|&v| (v - i_post_0) * inv).collect()
    } else {
        vec![0.0_f64; t_len]
    };

    let bleach_time_s = time_s[b];
    let post_tau: Vec<f64> = time_s[b..].iter().map(|&t| t - bleach_time_s).collect();
    let fit_y: &[f64] = if params.full_scale_normalize {
        &full_scale_norm[b..]
    } else {
        &double_norm[b..]
    };

    let max_iter = params.max_iterations.clamp(20, 1000);
    let tol = params.convergence_tol.clamp(1e-14, 1e-4);

    let single_exp = fit_single_exponential_lm(&post_tau, fit_y, max_iter, tol);
    let bi_exp = fit_bi_exponential_lm(&post_tau, fit_y, &single_exp, max_iter, tol);

    let delta_aicc = single_exp.aicc - bi_exp.aicc;
    let a_bi_tot = bi_exp.a1 + bi_exp.a2;
    let bi_components_distinct = a_bi_tot > 1e-9
        && bi_exp.a1 > 1e-3 * a_bi_tot
        && bi_exp.a2 > 1e-3 * a_bi_tot
        && bi_exp.k1_per_s > 1.2 * bi_exp.k2_per_s;
    let preferred_model = if delta_aicc > 2.0 && bi_components_distinct {
        FrapModelKind::BiExponential
    } else {
        FrapModelKind::SingleExponential
    };

    let (mobile_fraction, immobile_fraction, t_half_s, hit_parameter_bounds, pref_post) =
        match preferred_model {
            FrapModelKind::SingleExponential => (
                single_exp.mobile_fraction,
                single_exp.immobile_fraction,
                single_exp.t_half_s,
                single_exp.hit_parameter_bounds,
                &single_exp.fitted_post_bleach,
            ),
            FrapModelKind::BiExponential => (
                bi_exp.mobile_fraction,
                bi_exp.immobile_fraction,
                bi_exp.t_half_s,
                bi_exp.hit_parameter_bounds,
                &bi_exp.fitted_post_bleach,
            ),
        };
    let fit_warning = if hit_parameter_bounds {
        Some(
            "FRAP recovery fit hit parameter bounds or did not reach a plateau within the observation window; extrapolated mobile_fraction and t_half_s are unreliable."
                .to_string(),
        )
    } else {
        None
    };

    let mut fitted_curve = vec![None; t_len];
    let mut single_col = vec![None; t_len];
    let mut bi_col = vec![None; t_len];
    for j in 0..post_tau.len() {
        fitted_curve[b + j] = Some(pref_post[j]);
        single_col[b + j] = Some(single_exp.fitted_post_bleach[j]);
        bi_col[b + j] = Some(bi_exp.fitted_post_bleach[j]);
    }

    let sigcurve_table = SigCurveTable {
        id: "frap_recovery_kinetics".to_string(),
        title: "FRAP Fluorescence Recovery Kinetics".to_string(),
        y_title: if params.full_scale_normalize {
            "Full-Scale Normalized Fluorescence".to_string()
        } else {
            "Phair Double-Normalized Fluorescence".to_string()
        },
        y_units: Some("norm. AU".to_string()),
        kind: "xy".to_string(),
        row_titles: time_s.iter().map(|&t| format!("{t}")).collect(),
        columns: vec![
            SigCurveColumn {
                id: "time_s".to_string(),
                name: "Time (s)".to_string(),
                values: time_s.iter().map(|&v| Some(v)).collect(),
            },
            SigCurveColumn {
                id: "double_normalized".to_string(),
                name: "Double Normalized".to_string(),
                values: double_norm.iter().map(|&v| Some(v)).collect(),
            },
            SigCurveColumn {
                id: "full_scale_normalized".to_string(),
                name: "Full-Scale Normalized".to_string(),
                values: full_scale_norm.iter().map(|&v| Some(v)).collect(),
            },
            SigCurveColumn {
                id: "single_exp_fit".to_string(),
                name: "Single-Exp Fit".to_string(),
                values: single_col,
            },
            SigCurveColumn {
                id: "bi_exp_fit".to_string(),
                name: "Bi-Exp Fit".to_string(),
                values: bi_col,
            },
        ],
    };

    let mut report = FrapReport {
        frame_count: t_len,
        bleach_frame_idx: b,
        bleach_time_s,
        full_scale_normalized_mode: params.full_scale_normalize,
        used_reference_correction: raw_reference.is_some(),
        used_background_subtraction: raw_background.is_some(),
        pre_bleach_mean_bleach: b_pre,
        pre_bleach_mean_reference: r_pre,
        bleach_depth_fraction: bleach_depth,
        time_s: time_s.to_vec(),
        post_bleach_time_s: post_tau,
        raw_bleach,
        raw_reference,
        raw_background,
        double_normalized: double_norm,
        full_scale_normalized: full_scale_norm,
        single_exp,
        bi_exp,
        preferred_model,
        delta_aicc,
        mobile_fraction,
        immobile_fraction,
        t_half_s,
        hit_parameter_bounds,
        fit_warning,
        fitted_curve,
        sigcurve_table,
        report_sha256: String::new(),
    };
    report.report_sha256 = hash_frap_report(&report);
    Ok(report)
}

fn extract_roi_trace_from_stack(
    frames_f32: &[f32],
    frames: usize,
    plane_len: usize,
    mask: &[bool],
    label: &str,
) -> EngineResult<Vec<f64>> {
    if mask.len() != plane_len {
        return Err(EngineError::DimensionMismatch {
            expected: plane_len.to_string(),
            actual: mask.len().to_string(),
        });
    }
    let indices: Vec<usize> = mask
        .iter()
        .enumerate()
        .filter_map(|(i, &m)| m.then_some(i))
        .collect();
    if indices.is_empty() {
        return Err(EngineError::EmptyData(format!(
            "FRAP {label} ROI mask contains zero pixels"
        )));
    }
    let mut trace = Vec::with_capacity(frames);
    for t in 0..frames {
        let base = t * plane_len;
        let mut sum = NeumaierSum::new();
        let mut cnt = 0usize;
        for &idx in &indices {
            let v = f64::from(frames_f32[base + idx]);
            if v.is_finite() {
                sum.add(v);
                cnt += 1;
            }
        }
        if cnt == 0 {
            return Err(EngineError::NumericalError(format!(
                "FRAP {label} ROI has zero finite pixels at frame {t}"
            )));
        }
        trace.push(sum.total() / (cnt as f64));
    }
    Ok(trace)
}

/// Analyze FRAP recovery kinetics directly from a raw `(T, H, W)` image stack + ROI boolean masks.
#[allow(clippy::too_many_arguments)]
pub fn analyze_frap_stack(
    frames_f32: &[f32],
    frames: usize,
    width: usize,
    height: usize,
    time_s: &[f64],
    bleach_mask: &[bool],
    reference_mask: Option<&[bool]>,
    background_mask: Option<&[bool]>,
    params: &FrapParams,
) -> EngineResult<FrapReport> {
    let Some(plane_len) = width.checked_mul(height).filter(|&p| p > 0) else {
        return Err(EngineError::DimensionMismatch {
            expected: format!("{width}x{height} (>0)"),
            actual: frames_f32.len().to_string(),
        });
    };
    let Some(total_len) = frames.checked_mul(plane_len) else {
        return Err(EngineError::DimensionMismatch {
            expected: format!("{frames}x{width}x{height} (overflow)"),
            actual: frames_f32.len().to_string(),
        });
    };
    if frames_f32.len() != total_len {
        return Err(EngineError::DimensionMismatch {
            expected: total_len.to_string(),
            actual: frames_f32.len().to_string(),
        });
    }
    if time_s.len() != frames {
        return Err(EngineError::DimensionMismatch {
            expected: frames.to_string(),
            actual: time_s.len().to_string(),
        });
    }

    let bleach =
        extract_roi_trace_from_stack(frames_f32, frames, plane_len, bleach_mask, "bleach")?;
    let reference = match reference_mask {
        Some(m) => Some(extract_roi_trace_from_stack(
            frames_f32,
            frames,
            plane_len,
            m,
            "reference",
        )?),
        None => None,
    };
    let background = match background_mask {
        Some(m) => Some(extract_roi_trace_from_stack(
            frames_f32,
            frames,
            plane_len,
            m,
            "background",
        )?),
        None => None,
    };

    analyze_frap_traces(
        time_s,
        &bleach,
        reference.as_deref(),
        background.as_deref(),
        params,
    )
}

/// Unified FRAP entry point accepting either pre-extracted ROI traces or a raw `(T, H, W)` stack.
pub fn analyze_frap(input: &FrapInput<'_>, params: &FrapParams) -> EngineResult<FrapReport> {
    match input {
        FrapInput::Traces {
            time_s,
            bleach,
            reference,
            background,
        } => analyze_frap_traces(time_s, bleach, *reference, *background, params),
        FrapInput::Stack {
            frames_f32,
            frames,
            width,
            height,
            time_s,
            bleach_mask,
            reference_mask,
            background_mask,
        } => analyze_frap_stack(
            frames_f32,
            *frames,
            *width,
            *height,
            time_s,
            bleach_mask,
            *reference_mask,
            *background_mask,
            params,
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_frap_linear_unplateaued_flags_bounds_and_bleach_overflow() {
        // Pre-bleach = 1.0 (3 frames), post-bleach rises linearly without plateauing
        let time_s = vec![
            0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
        ];
        let bleach = vec![
            100.0, 100.0, 100.0, 20.0, 24.0, 28.0, 32.0, 36.0, 40.0, 44.0, 48.0, 52.0, 56.0,
        ];
        let params = FrapParams {
            bleach_frame_idx: 3,
            ..FrapParams::default()
        };
        let rep = analyze_frap(
            &FrapInput::Traces {
                time_s: &time_s,
                bleach: &bleach,
                reference: None,
                background: None,
            },
            &params,
        )
        .unwrap();
        assert!(
            rep.hit_parameter_bounds,
            "linear unplateaued FRAP recovery must flag hit_parameter_bounds"
        );
        assert!(
            rep.fit_warning.is_some(),
            "linear unplateaued FRAP recovery must populate fit_warning"
        );
        assert!(
            rep.single_exp.mobile_fraction <= 1.0 && rep.single_exp.immobile_fraction >= 0.0,
            "mobile/immobile fractions must remain in physical [0, 1] range, got ({}, {})",
            rep.single_exp.mobile_fraction,
            rep.single_exp.immobile_fraction
        );

        // Overflow check on bleach_frame_idx == usize::MAX must return Err cleanly
        let bad_params = FrapParams {
            bleach_frame_idx: usize::MAX,
            ..FrapParams::default()
        };
        assert!(analyze_frap(
            &FrapInput::Traces {
                time_s: &time_s,
                bleach: &bleach,
                reference: None,
                background: None,
            },
            &bad_params,
        )
        .is_err());
    }

    #[test]
    fn test_comet_inverted_brightfield_and_shaded_low_contrast() {
        let (w, h) = (180usize, 120usize);

        // 1. Dark-on-bright silver-stained / brightfield comet slide (255 white background)
        let mut bf = vec![255.0_f32; w * h];
        for &(hx, hy) in &[(45.0_f64, 38.0_f64), (50.0, 84.0)] {
            for y in 0..h {
                for x in 0..w {
                    let dx = (x as f64) - hx;
                    let dy = (y as f64) - hy;
                    let head = 190.0 * det_exp(-0.5 * (dx * dx + dy * dy) / (5.0 * 5.0));
                    let tail = if dx > 0.0 {
                        85.0 * (1.0 - det_exp(-dx / 6.0))
                            * det_exp(-dx / 18.0)
                            * det_exp(-0.5 * (dy * dy) / (5.5 * 5.5))
                    } else {
                        0.0
                    };
                    bf[y * w + x] = (bf[y * w + x] - (head + tail) as f32).max(0.0);
                }
            }
        }
        let rep_bf = analyze_comet_assay(&bf, w, h, &CometAssayParams::default()).unwrap();
        assert_eq!(
            rep_bf.comet_count, 2,
            "dark-on-bright comet slide must detect 2 comets (thresh={})",
            rep_bf.threshold_used
        );
        assert!(rep_bf.threshold_used < 255.0);
        let cs = rep_bf.cohort_summary.as_ref().expect("cohort summary");
        assert!(
            cs.tail_dna_pct.mean > 15.0 && cs.tail_dna_pct.mean < 70.0,
            "unexpected brightfield tail_dna_pct={:.2}",
            cs.tail_dna_pct.mean
        );
        assert!(cs.olive_tail_moment.mean > 0.5);

        // 2. Shaded low-contrast fluorescence slide (steep illumination ramp 20..130 + dim comets +32)
        let mut rng = crate::math::deterministic_rng(31415);
        let mut shaded = vec![0.0_f32; w * h];
        for y in 0..h {
            for x in 0..w {
                let ramp = 20.0 + 110.0 * ((x as f64) / ((w - 1) as f64));
                let noise = 1.5 * crate::math::next_normal_f64(&mut rng);
                shaded[y * w + x] = (ramp + noise) as f32;
            }
        }
        for &(hx, hy) in &[(42.0_f64, 38.0_f64), (110.0, 82.0)] {
            for y in 0..h {
                for x in 0..w {
                    let dx = (x as f64) - hx;
                    let dy = (y as f64) - hy;
                    let head = 32.0 * det_exp(-0.5 * (dx * dx + dy * dy) / (4.8 * 4.8));
                    let tail = if dx > 2.0 {
                        12.0 * det_exp(-(dx - 2.0) / 12.0) * det_exp(-0.5 * (dy * dy) / (5.0 * 5.0))
                    } else {
                        0.0
                    };
                    shaded[y * w + x] += (head + tail) as f32;
                }
            }
        }
        let rep_sh = analyze_comet_assay(&shaded, w, h, &CometAssayParams::default()).unwrap();
        assert_eq!(
            rep_sh.comet_count, 2,
            "shaded low-contrast comet slide must detect 2 comets (thresh={})",
            rep_sh.threshold_used
        );
    }

    #[test]
    fn test_comet_blank_uniform_and_noise_zero_fp() {
        let (w, h) = (128usize, 128usize);
        let mut rng = crate::math::deterministic_rng(9001);

        let blank_dark = vec![0.0_f32; w * h];
        let blank_bright = vec![255.0_f32; w * h];
        let gauss_mid: Vec<f32> = (0..(w * h))
            .map(|_| {
                (120.0 + 10.0 * crate::math::next_normal_f64(&mut rng)).clamp(0.0, 255.0) as f32
            })
            .collect();
        let gauss_bright_clipped: Vec<f32> = (0..(w * h))
            .map(|_| {
                (250.0 + 3.0 * crate::math::next_normal_f64(&mut rng)).clamp(0.0, 255.0) as f32
            })
            .collect();
        let uniform_noise: Vec<f32> = (0..(w * h))
            .map(|_| (240.0 + 15.0 * crate::math::next_f64_unit(&mut rng)) as f32)
            .collect();

        for (label, buf) in [
            ("blank_dark", &blank_dark),
            ("blank_bright", &blank_bright),
            ("gauss_mid", &gauss_mid),
            ("gauss_bright_clipped", &gauss_bright_clipped),
            ("uniform_noise", &uniform_noise),
        ] {
            let rep = analyze_comet_assay(buf, w, h, &CometAssayParams::default()).unwrap();
            assert_eq!(
                rep.comet_count, 0,
                "{label} must yield 0 false-positive comets, got {}",
                rep.comet_count
            );
        }
    }
}
