//! Brightfield & Histology Quantitative Pathology Engine (M1.6 / Phase B).
//!
//! 100% deterministic, `#![forbid(unsafe_code)]`, `libm`-backed implementation:
//! - Exact Ruifrok & Johnston (2001) Beer–Lambert Optical Density (OD) color deconvolution
//!   (`HE`, `HDab`, `HAec`, `FastRedFastBlueDab`, and `Custom([[f64; 3]; 3])`)
//! - Exact 3×3 cofactor inversion with determinant & 2-norm condition number guard
//! - Automatic 99th-percentile white-point estimation or explicit white-point calibration
//! - Tissue mask (`||OD||_2 >= tau_tissue_od`) excluding unstained white slide glass
//! - Hematoxylin nuclear watershed segmentation (+ optional Voronoi cytoplasmic ring)
//! - QuPath-standard 0 / 1+ / 2+ / 3+ IHC scoring: `% Positive Area`, Pixel H-Score (`0..300`),
//!   Nuclear H-Score (`0..300`), and Allred Score (`0` or `2..8`).

use std::collections::{BTreeMap, VecDeque};

use serde::{Deserialize, Serialize};

use crate::error::{EngineError, EngineResult};
use crate::math::{
    det_atan2, det_ceil, det_cos, det_exp, det_fabs, det_log10, det_round, det_sin, det_sqrt,
    median_f64, percentile_f64, NeumaierSum, PI,
};
use crate::microscopy::{
    connected_components_2d, euclidean_distance_transform_2d, h_maxima_2d, threshold_otsu,
    voronoi_cytoplasmic_rings, watershed_2d,
};

/// Canonical brightfield histopathology stain presets (Ruifrok & Johnston 2001 / Fiji Colour Deconvolution).
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
#[serde(tag = "preset", content = "matrix", rename_all = "snake_case")]
pub enum StainPreset {
    #[serde(rename = "he")]
    HE,
    #[default]
    #[serde(rename = "hdab")]
    HDab,
    #[serde(rename = "haec")]
    HAec,
    #[serde(rename = "fast_red_fast_blue_dab")]
    FastRedFastBlueDab,
    /// Three stain column vectors `[[r1, g1, b1], [r2, g2, b2], [r3, g3, b3]]` in OD space.
    Custom([[f64; 3]; 3]),
}

fn default_tau_tissue() -> f64 {
    0.08
}
fn default_t1() -> f64 {
    0.10
}
fn default_t2() -> f64 {
    0.30
}
fn default_t3() -> f64 {
    0.60
}
fn default_true() -> bool {
    true
}
fn default_min_nuc_area() -> usize {
    12
}
fn default_h_max() -> f64 {
    0.8
}

/// Parameters for full brightfield histology Beer–Lambert OD deconvolution & IHC scoring.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HistologyParams {
    #[serde(default)]
    pub preset: StainPreset,
    /// Optional explicit white-point `[I0_R, I0_G, I0_B]`. If `None`, auto-estimated from 99th percentile.
    #[serde(default)]
    pub white_point_rgb: Option<[f64; 3]>,
    /// Tissue OD Euclidean norm threshold (`||OD||_2 >= tau_tissue_od`, default `0.08`).
    #[serde(default = "default_tau_tissue")]
    pub tau_tissue_od: f64,
    /// 1+ positivity threshold on stain 2 OD (default `0.10`).
    #[serde(default = "default_t1")]
    pub tier_1_od: f64,
    /// 2+ positivity threshold on stain 2 OD (default `0.30`).
    #[serde(default = "default_t2")]
    pub tier_2_od: f64,
    /// 3+ positivity threshold on stain 2 OD (default `0.60`).
    #[serde(default = "default_t3")]
    pub tier_3_od: f64,
    /// Segment Hematoxylin (`stain1_od`) nuclei via H-maxima watershed (default `true`).
    #[serde(default = "default_true")]
    pub segment_nuclei: bool,
    /// Minimum segmented nuclear area in pixels (default `12`).
    #[serde(default = "default_min_nuc_area")]
    pub min_nucleus_area_px: usize,
    /// H-maxima prominence for nuclear watershed clump splitting (default `0.8`).
    #[serde(default = "default_h_max")]
    pub nuclei_h_maxima_h: f64,
    /// Optional cytoplasmic/membranous ring width in pixels around segmented nuclei (`0` = nuclear only).
    #[serde(default)]
    pub cytoplasm_ring_px: usize,
    /// When true, segment nuclei strictly from stain 1 (Hematoxylin) so membranous/cytoplasmic DAB
    /// staining is never mistaken for nuclear objects.
    #[serde(default, alias = "membranous_hematoxylin_only")]
    pub nuclear_channel_only: bool,
    /// Optional physical pixel size in µm/px (`None` = uncalibrated; physical mm² & density stay `None`).
    #[serde(default, alias = "pixel_size_um")]
    pub um_per_px: Option<f64>,
}

impl Default for HistologyParams {
    fn default() -> Self {
        Self {
            preset: StainPreset::HDab,
            white_point_rgb: None,
            tau_tissue_od: default_tau_tissue(),
            tier_1_od: default_t1(),
            tier_2_od: default_t2(),
            tier_3_od: default_t3(),
            segment_nuclei: default_true(),
            min_nucleus_area_px: default_min_nuc_area(),
            nuclei_h_maxima_h: default_h_max(),
            cytoplasm_ring_px: 0,
            nuclear_channel_only: false,
            um_per_px: None,
        }
    }
}

/// Estimate a normalized 3×3 Beer–Lambert Optical Density stain matrix from two user-picked
/// stain RGB triplets (`[R, G, B]` in `0..=255` or matching `white_point`).
///
/// Each picked RGB triplet is converted to Optical Density (`OD = -log10(I / I0)`), normalized
/// to unit L2 length, and completed with a unit-norm orthogonal 3rd residual vector via
/// `normalize(v1 × v2)`. The returned matrix plugs directly into `StainPreset::Custom`.
pub fn estimate_stain_vectors_from_rgb(
    stain1_rgb: [f64; 3],
    stain2_rgb: [f64; 3],
    white_point: Option<[f64; 3]>,
) -> EngineResult<[[f64; 3]; 3]> {
    for c in 0..3 {
        if !stain1_rgb[c].is_finite() || !stain2_rgb[c].is_finite() {
            return Err(EngineError::InvalidInput(
                "stain RGB samples and white_point must be finite and positive".into(),
            ));
        }
    }
    let max_sample = stain1_rgb
        .iter()
        .chain(stain2_rgb.iter())
        .copied()
        .fold(0.0_f64, f64::max);
    let default_wp = if max_sample > 255.0 {
        [65535.0, 65535.0, 65535.0]
    } else if max_sample <= 1.05 {
        [1.0, 1.0, 1.0]
    } else {
        [255.0, 255.0, 255.0]
    };
    let wp = white_point.unwrap_or(default_wp);
    for &w_c in &wp {
        if !w_c.is_finite() || w_c <= 0.0 {
            return Err(EngineError::InvalidInput(
                "stain RGB samples and white_point must be finite and positive".into(),
            ));
        }
    }

    let to_unit_od = |rgb: [f64; 3]| -> EngineResult<[f64; 3]> {
        let mut od = [0.0_f64; 3];
        for c in 0..3 {
            let floor = (wp[c] * 1e-3).max(1e-9);
            let ratio = ((rgb[c].clamp(floor, wp[c])) / wp[c]).max(1e-12);
            od[c] = (-det_log10(ratio)).max(0.0);
        }
        let norm = det_sqrt(od[0] * od[0] + od[1] * od[1] + od[2] * od[2]);
        if norm <= 1e-6 {
            return Err(EngineError::InvalidInput(
                "sampled stain RGB is too close to pure white (zero optical density)".into(),
            ));
        }
        Ok([od[0] / norm, od[1] / norm, od[2] / norm])
    };

    let v1 = to_unit_od(stain1_rgb)?;
    let v2 = to_unit_od(stain2_rgb)?;

    // Orthogonal residual vector via 3D cross product `v1 x v2`
    let cross = [
        v1[1] * v2[2] - v1[2] * v2[1],
        v1[2] * v2[0] - v1[0] * v2[2],
        v1[0] * v2[1] - v1[1] * v2[0],
    ];
    let c_norm = det_sqrt(cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2]);
    if c_norm <= 1e-4 {
        return Err(EngineError::InvalidInput(
            "the two sampled stain RGB vectors are nearly collinear in OD space".into(),
        ));
    }
    let v3 = [cross[0] / c_norm, cross[1] / c_norm, cross[2] / c_norm];
    Ok([v1, v2, v3])
}

/// Raw unmixed Beer–Lambert OD stain planes returned by `deconvolve_rgb_od`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StainDeconvolutionOutput {
    pub width: usize,
    pub height: usize,
    pub white_point_rgb: [f64; 3],
    /// L2-normalized stain column vectors `[m1, m2, m3]`.
    pub stain_matrix: [[f64; 3]; 3],
    pub stain_names: [String; 3],
    pub condition_number: f64,
    pub reconstruction_rmse: f64,
    pub stain1_od: Vec<f32>,
    pub stain2_od: Vec<f32>,
    pub stain3_od: Vec<f32>,
}

/// Quantitative brightfield IHC / histology report (JSON-serializable).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HistologyReport {
    /// Mandatory Research Use Only (RUO) notice.
    pub ruo_notice: String,
    pub preset: StainPreset,
    pub width: usize,
    pub height: usize,
    pub white_point_rgb: [f64; 3],
    pub stain_names: [String; 3],
    pub stain_matrix: [[f64; 3]; 3],
    pub condition_number: f64,
    pub reconstruction_rmse: f64,
    pub tissue_area_px: usize,
    pub tissue_fraction: f64,
    pub positive_area_px: usize,
    pub positive_area_pct: f64,
    /// Pixel counts inside tissue classified into `[0, 1+, 2+, 3+]`.
    pub pixel_tier_counts: [usize; 4],
    /// Tissue-pixel H-Score in `[0, 300]`.
    pub pixel_h_score: f64,
    pub nuclei_count: usize,
    /// Segmented nuclei/cells classified into `[0, 1+, 2+, 3+]`.
    pub nuclear_tier_counts: [usize; 4],
    pub nuclear_positive_pct: f64,
    /// Nuclear/cellular H-Score in `[0, 300]`.
    pub nuclear_h_score: f64,
    /// Allred proportion score (`0..=5`).
    pub allred_proportion_score: u8,
    /// Allred intensity score (`0..=3`).
    pub allred_intensity_score: u8,
    /// Allred total score (`0` or `2..=8`).
    pub allred_score: u8,
    pub mean_stain1_od_tissue: f64,
    pub mean_stain2_od_tissue: f64,
    /// Physical calibration in µm/px (`None` when uncalibrated; physical area/density remain `None`).
    pub um_per_px: Option<f64>,
    pub calibration_source: String,
    pub tissue_area_mm2: Option<f64>,
    pub positive_area_mm2: Option<f64>,
    pub nuclei_per_mm2: Option<f64>,
}

/// Complete brightfield histology analysis bundle including unmixed OD planes and segmentation masks.
#[derive(Debug, Clone, PartialEq)]
pub struct HistologyAnalysisResult {
    pub report: HistologyReport,
    pub stain1_od: Vec<f32>,
    pub stain2_od: Vec<f32>,
    pub stain3_od: Vec<f32>,
    /// Binary tissue mask (`1 = tissue`, `0 = unstained slide glass`).
    pub tissue_mask: Vec<u8>,
    /// Segmented Hematoxylin nuclear instance labels (`0 = background`, `1..=K`).
    pub nuclei_labels: Vec<u32>,
    /// Per-pixel DAB/stain-2 tier classification (`0 = glass/negative`, `1 = 1+`, `2 = 2+`, `3 = 3+`).
    pub tier_mask: Vec<u8>,
}

fn normalize_vec3(v: [f64; 3]) -> Option<[f64; 3]> {
    if !v[0].is_finite() || !v[1].is_finite() || !v[2].is_finite() {
        return None;
    }
    let n = det_sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    if n < 1e-12 {
        return None;
    }
    Some([v[0] / n, v[1] / n, v[2] / n])
}

fn cross_vec3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Return L2-normalized column stain vectors `[m1, m2, m3]` and human-readable stain names.
pub fn stain_vectors(preset: StainPreset) -> ([[f64; 3]; 3], [String; 3]) {
    let (raw, names) = match preset {
        StainPreset::HE => (
            [
                [0.650, 0.704, 0.286],
                [0.072, 0.990, 0.105],
                [0.268, 0.570, 0.776],
            ],
            [
                "Hematoxylin".to_string(),
                "Eosin".to_string(),
                "Residual".to_string(),
            ],
        ),
        StainPreset::HDab => {
            let h = [0.650, 0.704, 0.286];
            let dab = [0.268, 0.570, 0.776];
            let res = cross_vec3(h, dab);
            (
                [h, dab, res],
                [
                    "Hematoxylin".to_string(),
                    "DAB".to_string(),
                    "Residual".to_string(),
                ],
            )
        }
        StainPreset::HAec => {
            let h = [0.650, 0.704, 0.286];
            let aec = [0.2743, 0.6796, 0.6803];
            let res = cross_vec3(h, aec);
            (
                [h, aec, res],
                [
                    "Hematoxylin".to_string(),
                    "AEC".to_string(),
                    "Residual".to_string(),
                ],
            )
        }
        StainPreset::FastRedFastBlueDab => (
            [
                [0.213939, 0.851127, 0.477940],
                [0.748903, 0.606242, 0.267311],
                [0.268148, 0.570314, 0.776427],
            ],
            [
                "FastRed".to_string(),
                "FastBlue".to_string(),
                "DAB".to_string(),
            ],
        ),
        StainPreset::Custom(cols) => (
            cols,
            [
                "Stain 1".to_string(),
                "Stain 2".to_string(),
                "Stain 3".to_string(),
            ],
        ),
    };

    let m0 = normalize_vec3(raw[0]).unwrap_or([1.0, 0.0, 0.0]);
    let m1 = normalize_vec3(raw[1]).unwrap_or([0.0, 1.0, 0.0]);
    let m2 = normalize_vec3(raw[2])
        .or_else(|| normalize_vec3(cross_vec3(m0, m1)))
        .unwrap_or([0.0, 0.0, 1.0]);
    ([m0, m1, m2], names)
}

/// Invert a 3×3 matrix stored as 3 column vectors `cols = [c0, c1, c2]` via exact cofactors.
/// Returns `(inv_rows, det)` where `c = inv_rows * od` (`c[k] = dot(inv_rows[k], od)`).
fn invert_3x3_columns(cols: [[f64; 3]; 3]) -> EngineResult<([[f64; 3]; 3], f64)> {
    // Matrix M with M[r][c] = cols[c][r]
    let a = cols[0][0];
    let b = cols[1][0];
    let c = cols[2][0];
    let d = cols[0][1];
    let e = cols[1][1];
    let f = cols[2][1];
    let g = cols[0][2];
    let h = cols[1][2];
    let i = cols[2][2];

    let c00 = e * i - f * h;
    let c01 = -(d * i - f * g);
    let c02 = d * h - e * g;
    let c10 = -(b * i - c * h);
    let c11 = a * i - c * g;
    let c12 = -(a * h - b * g);
    let c20 = b * f - c * e;
    let c21 = -(a * f - c * d);
    let c22 = a * e - b * d;

    let det = a * c00 + b * c01 + c * c02;
    if !det.is_finite() || det_fabs(det) < 1e-9 {
        return Err(EngineError::NumericalError(
            "singular or collinear 3x3 stain deconvolution matrix".into(),
        ));
    }
    let inv_det = 1.0 / det;
    // M^{-1} = adj(M) / det = cofactor^T / det; stored row-major!
    let inv_rows = [
        [c00 * inv_det, c10 * inv_det, c20 * inv_det],
        [c01 * inv_det, c11 * inv_det, c21 * inv_det],
        [c02 * inv_det, c12 * inv_det, c22 * inv_det],
    ];
    Ok((inv_rows, det))
}

/// Exact 2-norm condition number `sigma_max / sigma_min` of 3×3 matrix with columns `cols`
/// via cyclic Jacobi diagonalization of `M^T M`.
fn condition_number_3x3(cols: [[f64; 3]; 3]) -> f64 {
    let mut a = [[0.0_f64; 3]; 3];
    for r in 0..3 {
        for c in r..3 {
            let dot = cols[r][0] * cols[c][0] + cols[r][1] * cols[c][1] + cols[r][2] * cols[c][2];
            a[r][c] = dot;
            a[c][r] = dot;
        }
    }
    for _ in 0..30 {
        let mut max_off = 0.0_f64;
        for (p, q) in [(0, 1), (0, 2), (1, 2)] {
            let apq = a[p][q];
            let abs_apq = det_fabs(apq);
            if abs_apq > max_off {
                max_off = abs_apq;
            }
            if abs_apq < 1e-15 {
                continue;
            }
            let app = a[p][p];
            let aqq = a[q][q];
            let theta = 0.5 * det_atan2(2.0 * apq, aqq - app);
            let c = det_cos(theta);
            let s = det_sin(theta);
            for k in 0..3 {
                if k != p && k != q {
                    let akp = a[k][p];
                    let akq = a[k][q];
                    a[k][p] = c * akp - s * akq;
                    a[p][k] = a[k][p];
                    a[k][q] = s * akp + c * akq;
                    a[q][k] = a[k][q];
                }
            }
            a[p][p] = c * c * app - 2.0 * s * c * apq + s * s * aqq;
            a[q][q] = s * s * app + 2.0 * s * c * apq + c * c * aqq;
            a[p][q] = 0.0;
            a[q][p] = 0.0;
        }
        if max_off < 1e-13 {
            break;
        }
    }
    let mut min_ev = f64::INFINITY;
    let mut max_ev = 0.0_f64;
    for (i, row) in a.iter().enumerate() {
        let ev = row[i].max(0.0);
        if ev < min_ev {
            min_ev = ev;
        }
        if ev > max_ev {
            max_ev = ev;
        }
    }
    if min_ev <= 1e-15 {
        f64::INFINITY
    } else {
        det_sqrt(max_ev / min_ev)
    }
}

/// Scale-invariant physical sensor floor (`0.4%` of channel white point, clamped `>= 1e-6`).
///
/// Caps maximum single-channel optical density at `~2.40` (matching 8-bit `max(I, 1)` when
/// `wp ~ 250`) identically across 8-bit `[0, 255]`, 16-bit `[0, 65535]`, and float32 `[0, 1]`
/// RGB inputs, preventing black-clipped `R=0/G=0` dark-DAB cores from inverting to `0.0`.
#[inline]
pub(crate) fn od_channel_floor(wp_c: f64) -> f64 {
    (wp_c * 0.004).max(1e-6)
}

fn validate_and_resolve_white_point(
    r: &[f64],
    g: &[f64],
    b: &[f64],
    explicit: Option<[f64; 3]>,
) -> EngineResult<[f64; 3]> {
    if let Some(wp) = explicit {
        if wp.iter().any(|&v| !v.is_finite() || v <= 0.0) {
            return Err(EngineError::InvalidInput(
                "white_point_rgb values must be finite and strictly positive".into(),
            ));
        }
        return Ok(wp);
    }
    // Joint top-2% luminance median white point preserves per-pixel color balance across
    // warm/cool microscope illumination casts while staying exact on unstained white slide glass
    // and strictly scale-invariant across 8-bit, 16-bit, and [0, 1] float32 RGB inputs.
    let n = r.len();
    let mut lum = Vec::with_capacity(n);
    for i in 0..n {
        if r[i].is_finite() && g[i].is_finite() && b[i].is_finite() {
            lum.push(0.299 * r[i] + 0.587 * g[i] + 0.114 * b[i]);
        }
    }
    if let Some(q98) = percentile_f64(&lum, 98.0) {
        let mut top_r = Vec::new();
        let mut top_g = Vec::new();
        let mut top_b = Vec::new();
        for i in 0..n {
            if r[i].is_finite() && g[i].is_finite() && b[i].is_finite() {
                let l = 0.299 * r[i] + 0.587 * g[i] + 0.114 * b[i];
                if l >= q98 - 1e-12 {
                    top_r.push(r[i]);
                    top_g.push(g[i]);
                    top_b.push(b[i]);
                }
            }
        }
        if !top_r.is_empty() {
            let i0_r = median_f64(&top_r).unwrap_or(255.0).max(1e-4);
            let i0_g = median_f64(&top_g).unwrap_or(255.0).max(1e-4);
            let i0_b = median_f64(&top_b).unwrap_or(255.0).max(1e-4);
            return Ok([i0_r, i0_g, i0_b]);
        }
    }
    let i0_r = percentile_f64(r, 99.0).unwrap_or(255.0).max(1e-4);
    let i0_g = percentile_f64(g, 99.0).unwrap_or(255.0).max(1e-4);
    let i0_b = percentile_f64(b, 99.0).unwrap_or(255.0).max(1e-4);
    Ok([i0_r, i0_g, i0_b])
}

/// Exact Ruifrok & Johnston (2001) Beer–Lambert Optical Density (OD) color deconvolution
/// on planar RGB channels `r`, `g`, `b` (`len == width * height`).
pub fn deconvolve_rgb_od(
    r: &[f64],
    g: &[f64],
    b: &[f64],
    width: usize,
    height: usize,
    preset: StainPreset,
    white_point_rgb: Option<[f64; 3]>,
) -> EngineResult<StainDeconvolutionOutput> {
    let Some(n) = width.checked_mul(height) else {
        return Err(EngineError::DimensionMismatch {
            expected: format!("{}x{} (overflow)", width, height),
            actual: r.len().to_string(),
        });
    };
    if width == 0 || height == 0 || r.len() != n || g.len() != n || b.len() != n {
        return Err(EngineError::DimensionMismatch {
            expected: format!("{}x{} per RGB channel", width, height),
            actual: format!("r={}, g={}, b={}", r.len(), g.len(), b.len()),
        });
    }

    // Validate custom stain matrix inputs before normalization
    if let StainPreset::Custom(cols) = preset {
        for col in &cols {
            if normalize_vec3(*col).is_none() {
                return Err(EngineError::InvalidInput(
                    "custom stain vectors must be finite and non-zero".into(),
                ));
            }
        }
    }

    let (stain_matrix, stain_names) = stain_vectors(preset);
    let (inv_rows, _det) = invert_3x3_columns(stain_matrix)?;
    let cond = condition_number_3x3(stain_matrix);
    if !cond.is_finite() || cond > 1e6 {
        return Err(EngineError::NumericalError(format!(
            "ill-conditioned stain matrix (kappa = {:.2})",
            cond
        )));
    }

    let wp = validate_and_resolve_white_point(r, g, b, white_point_rgb)?;
    let floor_r = od_channel_floor(wp[0]);
    let floor_g = od_channel_floor(wp[1]);
    let floor_b = od_channel_floor(wp[2]);
    let mut stain1 = vec![0.0_f32; n];
    let mut stain2 = vec![0.0_f32; n];
    let mut stain3 = vec![0.0_f32; n];
    let mut sse = NeumaierSum::new();

    for i in 0..n {
        let rv = if r[i].is_finite() { r[i] } else { wp[0] };
        let gv = if g[i].is_finite() { g[i] } else { wp[1] };
        let bv = if b[i].is_finite() { b[i] } else { wp[2] };

        let od_r = (-det_log10((rv.max(floor_r) / wp[0]).clamp(1e-6, 10.0))).max(0.0);
        let od_g = (-det_log10((gv.max(floor_g) / wp[1]).clamp(1e-6, 10.0))).max(0.0);
        let od_b = (-det_log10((bv.max(floor_b) / wp[2]).clamp(1e-6, 10.0))).max(0.0);

        let c0 = (inv_rows[0][0] * od_r + inv_rows[0][1] * od_g + inv_rows[0][2] * od_b).max(0.0);
        let c1 = (inv_rows[1][0] * od_r + inv_rows[1][1] * od_g + inv_rows[1][2] * od_b).max(0.0);
        let c2 = (inv_rows[2][0] * od_r + inv_rows[2][1] * od_g + inv_rows[2][2] * od_b).max(0.0);

        stain1[i] = c0 as f32;
        stain2[i] = c1 as f32;
        stain3[i] = c2 as f32;

        // Reconstruction error ||S * max(c, 0) - OD||_2^2
        let rec_r = stain_matrix[0][0] * c0 + stain_matrix[1][0] * c1 + stain_matrix[2][0] * c2;
        let rec_g = stain_matrix[0][1] * c0 + stain_matrix[1][1] * c1 + stain_matrix[2][1] * c2;
        let rec_b = stain_matrix[0][2] * c0 + stain_matrix[1][2] * c1 + stain_matrix[2][2] * c2;
        let er = rec_r - od_r;
        let eg = rec_g - od_g;
        let eb = rec_b - od_b;
        sse.add(er * er + eg * eg + eb * eb);
    }

    let rmse = det_sqrt((sse.total() / ((3 * n) as f64)).max(0.0));
    Ok(StainDeconvolutionOutput {
        width,
        height,
        white_point_rgb: wp,
        stain_matrix,
        stain_names,
        condition_number: cond,
        reconstruction_rmse: rmse,
        stain1_od: stain1,
        stain2_od: stain2,
        stain3_od: stain3,
    })
}

fn classify_tier(od: f64, t1: f64, t2: f64, t3: f64) -> u8 {
    if od >= t3 {
        3
    } else if od >= t2 {
        2
    } else if od >= t1 {
        1
    } else {
        0
    }
}

// ===========================================================================
// Deterministic Brightfield Nuclear Segmentation Primitives (Bugs A & B)
// ===========================================================================

/// Separable 1D Gaussian blur (deterministic `libm` `det_exp`, clamp-to-edge boundary).
fn gaussian_blur_2d(src: &[f64], width: usize, height: usize, sigma: f64) -> Vec<f64> {
    let n = width * height;
    if n == 0 || !sigma.is_finite() || sigma <= 0.1 {
        return src.to_vec();
    }
    let radius = (det_ceil(3.0 * sigma).clamp(1.0, 20.0)) as usize;
    let inv_2s2 = 1.0 / (2.0 * sigma * sigma);
    let mut kernel = vec![0.0_f64; 2 * radius + 1];
    let mut ksum = 0.0_f64;
    for k in 0..=radius {
        let d = k as f64;
        let v = det_exp(-(d * d) * inv_2s2);
        kernel[radius + k] = v;
        kernel[radius - k] = v;
        ksum += if k == 0 { v } else { 2.0 * v };
    }
    for v in &mut kernel {
        *v /= ksum;
    }

    let mut tmp = vec![0.0_f64; n];
    let w_last = width - 1;
    for y in 0..height {
        let row = y * width;
        for x in 0..width {
            let mut acc = 0.0_f64;
            for (ki, &kv) in kernel.iter().enumerate() {
                let dx = ki as isize - radius as isize;
                let sx = (x as isize + dx).clamp(0, w_last as isize) as usize;
                acc += src[row + sx] * kv;
            }
            tmp[row + x] = acc;
        }
    }

    let mut out = vec![0.0_f64; n];
    let h_last = height - 1;
    for y in 0..height {
        for x in 0..width {
            let mut acc = 0.0_f64;
            for (ki, &kv) in kernel.iter().enumerate() {
                let dy = ki as isize - radius as isize;
                let sy = (y as isize + dy).clamp(0, h_last as isize) as usize;
                acc += tmp[sy * width + x] * kv;
            }
            out[y * width + x] = acc;
        }
    }
    out
}

/// Exact `O(W * H)` 3-pass separable box blur for smooth large-radius brightfield illumination
/// background estimation (approximates Gaussian with `sigma ~ radius`).
fn smooth_background_box_3pass(
    src: &[f64],
    width: usize,
    height: usize,
    radius: usize,
) -> Vec<f64> {
    let n = width * height;
    if n == 0 || radius == 0 {
        return src.to_vec();
    }
    let mut cur = src.to_vec();
    let mut tmp = vec![0.0_f64; n];
    let win = (2 * radius + 1) as f64;
    let w_last = width - 1;
    let h_last = height - 1;

    for _ in 0..3 {
        // Horizontal pass via prefix sum with clamp-to-edge padding
        let mut pref = vec![0.0_f64; width + 1];
        for y in 0..height {
            let row = y * width;
            pref[0] = 0.0;
            for x in 0..width {
                pref[x + 1] = pref[x] + cur[row + x];
            }
            let left_val = cur[row];
            let right_val = cur[row + w_last];
            for x in 0..width {
                let x0 = x as isize - radius as isize;
                let x1 = x as isize + radius as isize;
                let left_pad = if x0 < 0 { (-x0) as f64 * left_val } else { 0.0 };
                let right_pad = if x1 > w_last as isize {
                    (x1 - w_last as isize) as f64 * right_val
                } else {
                    0.0
                };
                let lo = x0.max(0) as usize;
                let hi = (x1.min(w_last as isize) as usize) + 1;
                tmp[row + x] = (left_pad + (pref[hi] - pref[lo]) + right_pad) / win;
            }
        }
        // Vertical pass via prefix sum with clamp-to-edge padding
        let mut col_pref = vec![0.0_f64; height + 1];
        for x in 0..width {
            col_pref[0] = 0.0;
            for y in 0..height {
                col_pref[y + 1] = col_pref[y] + tmp[y * width + x];
            }
            let top_val = tmp[x];
            let bot_val = tmp[h_last * width + x];
            for y in 0..height {
                let y0 = y as isize - radius as isize;
                let y1 = y as isize + radius as isize;
                let top_pad = if y0 < 0 { (-y0) as f64 * top_val } else { 0.0 };
                let bot_pad = if y1 > h_last as isize {
                    (y1 - h_last as isize) as f64 * bot_val
                } else {
                    0.0
                };
                let lo = y0.max(0) as usize;
                let hi = (y1.min(h_last as isize) as usize) + 1;
                cur[y * width + x] = (top_pad + (col_pref[hi] - col_pref[lo]) + bot_pad) / win;
            }
        }
    }
    cur
}

/// 4-connected interior binary hole-filling via border flood-fill (`O(W * H)`).
pub(crate) fn fill_holes_2d(mask: &[bool], width: usize, height: usize) -> Vec<bool> {
    let n = width * height;
    if width < 3 || height < 3 || mask.len() != n {
        return mask.to_vec();
    }
    let mut outside = vec![false; n];
    let mut queue = VecDeque::new();

    for x in 0..width {
        let top = x;
        if !mask[top] && !outside[top] {
            outside[top] = true;
            queue.push_back(top);
        }
        let bot = (height - 1) * width + x;
        if !mask[bot] && !outside[bot] {
            outside[bot] = true;
            queue.push_back(bot);
        }
    }
    for y in 1..height.saturating_sub(1) {
        let left = y * width;
        if !mask[left] && !outside[left] {
            outside[left] = true;
            queue.push_back(left);
        }
        let right = left + width - 1;
        if !mask[right] && !outside[right] {
            outside[right] = true;
            queue.push_back(right);
        }
    }

    while let Some(cur) = queue.pop_front() {
        let cx = cur % width;
        let cy = cur / width;
        if cx > 0 {
            let ni = cur - 1;
            if !mask[ni] && !outside[ni] {
                outside[ni] = true;
                queue.push_back(ni);
            }
        }
        if cx + 1 < width {
            let ni = cur + 1;
            if !mask[ni] && !outside[ni] {
                outside[ni] = true;
                queue.push_back(ni);
            }
        }
        if cy > 0 {
            let ni = cur - width;
            if !mask[ni] && !outside[ni] {
                outside[ni] = true;
                queue.push_back(ni);
            }
        }
        if cy + 1 < height {
            let ni = cur + width;
            if !mask[ni] && !outside[ni] {
                outside[ni] = true;
                queue.push_back(ni);
            }
        }
    }

    (0..n).map(|i| mask[i] || !outside[i]).collect()
}

/// Binary dilation with 4-connected radius-1 cross structuring element.
fn binary_dilate_cross_2d(mask: &[bool], width: usize, height: usize) -> Vec<bool> {
    let n = width * height;
    let mut out = vec![false; n];
    for y in 0..height {
        let row = y * width;
        for x in 0..width {
            let i = row + x;
            let hit = mask[i]
                || (x > 0 && mask[i - 1])
                || (x + 1 < width && mask[i + 1])
                || (y > 0 && mask[i - width])
                || (y + 1 < height && mask[i + width]);
            out[i] = hit;
        }
    }
    out
}

/// Binary erosion with 4-connected radius-1 cross structuring element.
fn binary_erode_cross_2d(mask: &[bool], width: usize, height: usize) -> Vec<bool> {
    let n = width * height;
    let mut out = vec![false; n];
    for y in 0..height {
        let row = y * width;
        for x in 0..width {
            let i = row + x;
            if !mask[i] {
                continue;
            }
            let keep = (x == 0 || mask[i - 1])
                && (x + 1 == width || mask[i + 1])
                && (y == 0 || mask[i - width])
                && (y + 1 == height || mask[i + width]);
            out[i] = keep;
        }
    }
    out
}

/// Exact `O(W * H)` separable 2D sliding-window local maxima mask on `img` restricted to `fg`.
fn local_maxima_2d(
    img: &[f64],
    fg: &[bool],
    width: usize,
    height: usize,
    radius: usize,
    min_val: f64,
) -> Vec<bool> {
    let n = width * height;
    if n == 0 {
        return Vec::new();
    }
    let rad = radius.max(1);
    let mut row_max = vec![f64::NEG_INFINITY; n];
    let mut dq: VecDeque<usize> = VecDeque::with_capacity(2 * rad + 2);

    // 1D horizontal sliding-window maximum
    for y in 0..height {
        let row = y * width;
        dq.clear();
        let init_end = rad.min(width - 1);
        for x in 0..=init_end {
            let v = img[row + x];
            while let Some(&back) = dq.back() {
                if img[row + back] <= v {
                    dq.pop_back();
                } else {
                    break;
                }
            }
            dq.push_back(x);
        }
        for x in 0..width {
            let add_x = x + rad;
            if add_x > init_end && add_x < width {
                let v = img[row + add_x];
                while let Some(&back) = dq.back() {
                    if img[row + back] <= v {
                        dq.pop_back();
                    } else {
                        break;
                    }
                }
                dq.push_back(add_x);
            }
            let min_x = x.saturating_sub(rad);
            while let Some(&front) = dq.front() {
                if front < min_x {
                    dq.pop_front();
                } else {
                    break;
                }
            }
            if let Some(&front) = dq.front() {
                row_max[row + x] = img[row + front];
            }
        }
    }

    // 1D vertical sliding-window maximum -> compare with `img`
    let mut peaks = vec![false; n];
    for x in 0..width {
        dq.clear();
        let init_end = rad.min(height - 1);
        for y in 0..=init_end {
            let v = row_max[y * width + x];
            while let Some(&back) = dq.back() {
                if row_max[back * width + x] <= v {
                    dq.pop_back();
                } else {
                    break;
                }
            }
            dq.push_back(y);
        }
        for y in 0..height {
            let add_y = y + rad;
            if add_y > init_end && add_y < height {
                let v = row_max[add_y * width + x];
                while let Some(&back) = dq.back() {
                    if row_max[back * width + x] <= v {
                        dq.pop_back();
                    } else {
                        break;
                    }
                }
                dq.push_back(add_y);
            }
            let min_y = y.saturating_sub(rad);
            while let Some(&front) = dq.front() {
                if front < min_y {
                    dq.pop_front();
                } else {
                    break;
                }
            }
            let idx = y * width + x;
            if fg[idx] && img[idx] >= min_val {
                if let Some(&front) = dq.front() {
                    let win_max = row_max[front * width + x];
                    if img[idx] >= win_max - 1e-12 {
                        peaks[idx] = true;
                    }
                }
            }
        }
    }
    peaks
}

/// Shared scale-adaptive brightfield nuclear watershed segmentation:
/// hole filling -> gentle cross closing & opening -> area-weighted characteristic radius
/// estimation -> Gaussian-smoothed EDT -> separable local-maxima seeds -> Meyer watershed.
pub(crate) fn segment_brightfield_foreground_watershed(
    fg_raw: &[bool],
    width: usize,
    height: usize,
    h_maxima_h: f64,
    min_nucleus_area_px: usize,
    adaptive_min_area_frac: f64,
) -> (Vec<u32>, usize) {
    let n = width * height;
    if n == 0 || !fg_raw.iter().any(|&v| v) {
        return (vec![0u32; n], 0);
    }

    let min_a = min_nucleus_area_px.max(1);
    let mut fg = fill_holes_2d(fg_raw, width, height);
    // Gentle radius-1 cross closing bridges 1-2px clefts/open chromatin rims inside large nuclei
    let closed = binary_erode_cross_2d(&binary_dilate_cross_2d(&fg, width, height), width, height);
    fg = fill_holes_2d(&closed, width, height);
    // Gentle radius-1 cross opening removes 1px noise wisps while preserving disks of radius >= 2px
    if min_a >= 9 {
        let opened =
            binary_dilate_cross_2d(&binary_erode_cross_2d(&fg, width, height), width, height);
        if opened.iter().any(|&v| v) {
            fg = fill_holes_2d(&opened, width, height);
        }
    }

    let dist = euclidean_distance_transform_2d(&fg, width, height);
    let dist_fg: Vec<f64> = (0..n).filter(|&i| fg[i]).map(|i| dist[i]).collect();
    if dist_fg.is_empty() {
        return (vec![0u32; n], 0);
    }

    // Area-weighted characteristic nuclear radius: for disks of radius R, 2.0 * p75(EDT[fg]) == R.
    // Immune to small detached noise fragments because weighting is proportional to pixel area!
    let char_r = (2.0 * percentile_f64(&dist_fg, 75.0).unwrap_or(3.0)).clamp(2.0, 40.0);
    let edt_sigma = (0.18 * char_r).clamp(0.8, 4.5);
    let dist_s = gaussian_blur_2d(&dist, width, height, edt_sigma);

    // Scale seed separation & peak floor monotonically with `h_maxima_h` (default `0.8` -> scale 1.0)
    let h_eff = if h_maxima_h.is_finite() && h_maxima_h > 0.0 {
        h_maxima_h
    } else {
        0.8
    };
    let h_scale = (h_eff / 0.8).clamp(0.4, 4.0);
    let peak_rad = (det_round(0.32 * char_r * h_scale).clamp(2.0, 24.0)) as usize;
    let min_peak = (0.16 * char_r * h_scale).max(1.2).max(h_eff * 0.8);

    let seeds_mask = local_maxima_2d(&dist_s, &fg, width, height, peak_rad, min_peak);
    let (mut markers, seed_cnt) = connected_components_2d(&seeds_mask, width, height);

    // Guarantee every connected component with area >= min_a receives at least one marker at its
    // smoothed EDT peak (so isolated small nuclei such as lymphocytes are never lost).
    let (cc_labels, cc_count) = connected_components_2d(&fg, width, height);
    let cc_n = cc_count as usize;
    let mut cc_has_seed = vec![false; cc_n + 1];
    let mut cc_area = vec![0usize; cc_n + 1];
    let mut cc_peak: Vec<(usize, f64)> = vec![(usize::MAX, -1.0); cc_n + 1];
    for i in 0..n {
        let c = cc_labels[i] as usize;
        if c > 0 {
            cc_area[c] += 1;
            if markers[i] > 0 {
                cc_has_seed[c] = true;
            }
            if dist_s[i] > cc_peak[c].1 {
                cc_peak[c] = (i, dist_s[i]);
            }
        }
    }
    let mut next_m = seed_cnt;
    for c in 1..=cc_n {
        if !cc_has_seed[c] && cc_area[c] >= min_a && cc_peak[c].0 != usize::MAX {
            next_m += 1;
            markers[cc_peak[c].0] = next_m;
        }
    }

    let neg_dist: Vec<f64> = dist_s.iter().map(|&d| -d).collect();
    let raw_labels = watershed_2d(&neg_dist, &markers, &fg, width, height);

    let mut areas: BTreeMap<u32, usize> = BTreeMap::new();
    for &l in &raw_labels {
        if l > 0 {
            *areas.entry(l).or_insert(0) += 1;
        }
    }
    let mut eff_min_area = min_a;
    if adaptive_min_area_frac > 0.0 && char_r > 6.5 {
        let rel = det_round(adaptive_min_area_frac * PI * char_r * char_r) as usize;
        eff_min_area = eff_min_area.max(rel);
    }

    let mut remap: BTreeMap<u32, u32> = BTreeMap::new();
    let mut next_id = 0u32;
    for (id, area) in areas {
        if area >= eff_min_area {
            next_id += 1;
            remap.insert(id, next_id);
        }
    }
    let mut out = vec![0u32; n];
    for i in 0..n {
        out[i] = remap.get(&raw_labels[i]).copied().unwrap_or(0);
    }
    (out, next_id as usize)
}

/// Compute orthogonal-residual Hematoxylin OD projection using `[m0, m1, normalize(m0 x m1)]`.
///
/// Mathematically identical to `stain1_od` on exact 2-stain Beer–Lambert pixels (`c3 == 0`),
/// while preventing non-orthogonal 3rd residual columns (e.g., Fiji H-DAB's `[0.711, 0.423, 0.562]`,
/// which has `cos(H, R) = 0.92`) from stealing Hematoxylin optical density on blue/gray real slides.
fn orthogonal_hematoxylin_od(
    r: &[f64],
    g: &[f64],
    b: &[f64],
    wp: [f64; 3],
    stain_matrix: [[f64; 3]; 3],
    fallback_h: &[f64],
) -> Vec<f64> {
    let m0 = stain_matrix[0];
    let m1 = stain_matrix[1];
    let Some(m2_orth) = normalize_vec3(cross_vec3(m0, m1)) else {
        return fallback_h.to_vec();
    };
    let Ok((inv_rows, _)) = invert_3x3_columns([m0, m1, m2_orth]) else {
        return fallback_h.to_vec();
    };
    let row0 = inv_rows[0];
    let n = r.len();
    // Scale-invariant physical sensor floor (0.4% of white point -> OD <= 2.40, matching
    // 8-bit max(I, 1) when wp ~ 250) so black-clipped R=0/G=0 pixels never jump by +3 OD
    // to 5.35 and hijack Hematoxylin Otsu calibration on dark-DAB IHC slides.
    let floor_r = od_channel_floor(wp[0]);
    let floor_g = od_channel_floor(wp[1]);
    let floor_b = od_channel_floor(wp[2]);
    let mut out = vec![0.0_f64; n];
    for i in 0..n {
        let rv = if r[i].is_finite() { r[i] } else { wp[0] };
        let gv = if g[i].is_finite() { g[i] } else { wp[1] };
        let bv = if b[i].is_finite() { b[i] } else { wp[2] };
        let od_r = (-det_log10((rv.max(floor_r) / wp[0]).clamp(1e-6, 10.0))).max(0.0);
        let od_g = (-det_log10((gv.max(floor_g) / wp[1]).clamp(1e-6, 10.0))).max(0.0);
        let od_b = (-det_log10((bv.max(floor_b) / wp[2]).clamp(1e-6, 10.0))).max(0.0);
        out[i] = (row0[0] * od_r + row0[1] * od_g + row0[2] * od_b).max(0.0);
    }
    out
}

/// Independent dual-channel H-DAB / H-AEC nuclear segmentation (Bug A fix).
///
/// Segments blue Hematoxylin nuclei (`fg_h`) and brown chromogen nuclei (`fg_dab`) with
/// separate Otsu thresholds so intense DAB+ nuclei (`OD ~ 1.0–2.0`) never drown out weaker
/// Hematoxylin-only nuclei (`OD ~ 0.10–0.35`). When `nuclear_channel_only` is true (HER2 / PD-L1),
/// strictly uses `fg_h` so membranous/cytoplasmic DAB stays outside nuclear labels.
#[allow(clippy::too_many_arguments)]
pub(crate) fn segment_ihc_nuclei(
    r: &[f64],
    g: &[f64],
    b: &[f64],
    width: usize,
    height: usize,
    wp: [f64; 3],
    stain_matrix: [[f64; 3]; 3],
    tissue_mask: &[bool],
    h_od_std: &[f64],
    dab_od: &[f64],
    tier_1_od: f64,
    nuclear_channel_only: bool,
    h_maxima_h: f64,
    min_nucleus_area_px: usize,
) -> (Vec<u32>, usize) {
    let n = width * height;
    if n == 0 || !tissue_mask.iter().any(|&v| v) {
        return (vec![0u32; n], 0);
    }

    let h_seg = orthogonal_hematoxylin_od(r, g, b, wp, stain_matrix, h_od_std);
    let dab_gate = tier_1_od.max(0.05);
    let min_a = min_nucleus_area_px.max(1);

    // 1. Hematoxylin nuclear foreground (`fg_h`): calibrate Otsu strictly on non-DAB,
    // non-saturated-black pixels so dark brown DAB cores (where 8-bit R=0/G=0 clipping makes
    // Ruifrok DAB <= 0 while orthogonal H spikes) never hijack the blue-nucleus threshold.
    let mut h_non_dab_all = Vec::with_capacity(n);
    let mut h_non_dab_tiss = Vec::new();
    let mut h_max_tiss = 0.0_f64;
    let dark_r = 0.08 * wp[0];
    let dark_g = 0.08 * wp[1];
    let dark_b = 0.12 * wp[2];
    for i in 0..n {
        let rv = if r[i].is_finite() { r[i] } else { wp[0] };
        let gv = if g[i].is_finite() { g[i] } else { wp[1] };
        let bv = if b[i].is_finite() { b[i] } else { wp[2] };
        let is_saturated_dark = rv < dark_r && gv < dark_g && bv < dark_b;
        let is_h_candidate = if nuclear_channel_only {
            dab_od[i] < h_seg[i] * 1.2 + 0.15
        } else {
            dab_od[i] < dab_gate
        };
        if is_h_candidate && !is_saturated_dark {
            let v = h_seg[i];
            h_non_dab_all.push(v);
            if tissue_mask[i] {
                h_non_dab_tiss.push(v);
                if v > h_max_tiss {
                    h_max_tiss = v;
                }
            }
        }
    }

    let mut fg_h = vec![false; n];
    if !h_non_dab_tiss.is_empty() {
        // When non-DAB tissue covers >= 40% of the field, stroma resides inside `tissue_mask`, so
        // its 15th percentile estimates the stroma baseline (rejecting uniform stroma on 100%-DAB
        // slides). When non-DAB tissue is sparse (< 40%, e.g. clean pale background already
        // excluded by `tissue_mask`), estimate the background baseline over all non-DAB pixels so
        // uniform nuclei inside `tissue_mask` are never mistaken for stroma.
        let non_dab_tiss_frac = (h_non_dab_tiss.len() as f64) / (n as f64);
        let h_stroma_base = if non_dab_tiss_frac >= 0.40 {
            percentile_f64(&h_non_dab_tiss, 15.0).unwrap_or(0.0)
        } else {
            percentile_f64(&h_non_dab_all, 15.0).unwrap_or(0.0)
        };
        let h_floor = 0.06_f64.max(h_stroma_base + 0.035);
        if h_max_tiss >= h_floor {
            let h_otsu_src: &[f64] = if non_dab_tiss_frac >= 0.50 {
                &h_non_dab_tiss
            } else {
                &h_non_dab_all
            };
            let h_p990 = percentile_f64(h_otsu_src, 99.0).unwrap_or(h_max_tiss);
            let h_cap = if h_p990 >= h_floor {
                h_p990.min(1.2)
            } else {
                h_max_tiss.min(1.2)
            };
            let h_clamped: Vec<f64> = h_otsu_src.iter().map(|&v| v.min(h_cap)).collect();
            let t_h = threshold_otsu(&h_clamped).unwrap_or(h_floor).max(h_floor);
            for i in 0..n {
                if tissue_mask[i]
                    && h_seg[i] > t_h
                    && (!nuclear_channel_only || dab_od[i] < h_seg[i] * 1.2 + 0.15)
                {
                    fg_h[i] = true;
                }
            }
        }
    }

    // 2. Independent DAB+ nuclear foreground (`fg_dab`) for nuclear IHC (Ki-67, ER/PR, default HDab).
    let mut fg_dab = vec![false; n];
    if !nuclear_channel_only {
        let mut dab_above_cnt = 0usize;
        let mut dab_max_tiss = 0.0_f64;
        for i in 0..n {
            if tissue_mask[i] {
                let d = dab_od[i];
                if d >= dab_gate {
                    dab_above_cnt += 1;
                }
                if d > dab_max_tiss {
                    dab_max_tiss = d;
                }
            }
        }
        if dab_above_cnt >= min_a && dab_max_tiss >= dab_gate {
            // Preserve true dark-brown dynamic range up to p99.5 <= 2.2 so cytoplasmic DAB haze
            // is not pulled into `fg_dab` on intense slides, while mildly relaxing Otsu on weak
            // low-contrast DAB slides (`p99.5 < 0.80`) to recover faintly stained positive nuclei.
            let dab_p995 = percentile_f64(dab_od, 99.5).unwrap_or(dab_max_tiss);
            let dab_cap = if dab_p995 >= dab_gate {
                dab_p995.min(2.2)
            } else {
                dab_max_tiss.min(2.2)
            };
            let dab_clamped: Vec<f64> = dab_od.iter().map(|&v| v.min(dab_cap)).collect();
            let d_relax = if dab_p995 < 0.80 { 0.80 } else { 1.0 };
            let t_dab = (threshold_otsu(&dab_clamped).unwrap_or(dab_gate) * d_relax).max(dab_gate);
            for i in 0..n {
                if tissue_mask[i] && dab_od[i] > t_dab {
                    fg_dab[i] = true;
                }
            }
        }
    }

    let fg_raw: Vec<bool> = (0..n).map(|i| fg_h[i] || fg_dab[i]).collect();
    let adaptive_frac = if nuclear_channel_only { 0.0 } else { 0.08 };
    segment_brightfield_foreground_watershed(
        &fg_raw,
        width,
        height,
        h_maxima_h,
        min_nucleus_area_px,
        adaptive_frac,
    )
}

/// Brightfield H&E / single-nuclear-stain segmentation (anti-shattering clump-splitting watershed).
///
/// Handles both purple-pink H&E histopathology (using sharp Hematoxylin thresholding, scale-gated
/// vesicular closing, and QuPath-style hybrid EDT + Hematoxylin H-maxima watershed to separate
/// dense nuclear clumps without shattering large 40x vesicular nuclei) and unevenly illuminated
/// grayscale brightfield cultures (via orthogonal luminance OD + smooth illumination subtraction).
#[allow(clippy::too_many_arguments)]
fn segment_he_nuclei(
    r: &[f64],
    g: &[f64],
    b: &[f64],
    wp: [f64; 3],
    h_od: &[f64],
    e_od: &[f64],
    od_norm: &[f64],
    tissue_mask: &[bool],
    tissue_area_px: usize,
    width: usize,
    height: usize,
    h_maxima_h: f64,
    min_nucleus_area_px: usize,
) -> (Vec<u32>, usize) {
    let n = width * height;
    if n == 0 || tissue_area_px == 0 {
        return (vec![0u32; n], 0);
    }

    let mut e_tiss = Vec::with_capacity(tissue_area_px);
    for i in 0..n {
        if tissue_mask[i] {
            e_tiss.push(e_od[i]);
        }
    }
    let e_p75 = percentile_f64(&e_tiss, 75.0).unwrap_or(0.0);
    let tissue_frac = (tissue_area_px as f64) / (n as f64);
    // True monochrome brightfield cultures/smears have near-zero raw RGB chromaticity
    // (scale-invariant relative to max white point), whereas pink-Eosin H&E fields without a
    // white glass border retain strong raw RGB chroma even when white-point normalizes stroma.
    let wp_max = wp[0].max(wp[1]).max(wp[2]).max(1e-6);
    let step = (n / 4096).max(1);
    let mut chroma_samples = Vec::with_capacity((n / step) + 1);
    let mut idx_c = 0usize;
    while idx_c < n {
        let rv = if r[idx_c].is_finite() {
            r[idx_c]
        } else {
            wp[0]
        };
        let gv = if g[idx_c].is_finite() {
            g[idx_c]
        } else {
            wp[1]
        };
        let bv = if b[idx_c].is_finite() {
            b[idx_c]
        } else {
            wp[2]
        };
        let c_max = rv.max(gv).max(bv);
        let c_min = rv.min(gv).min(bv);
        chroma_samples.push((c_max - c_min) / wp_max);
        idx_c += step;
    }
    let med_chroma = median_f64(&chroma_samples).unwrap_or(0.0);
    let is_gray_bf =
        med_chroma < 0.05 && e_p75 < 0.03 && tissue_frac < 0.85 && width.min(height) >= 256;

    // 1. Dual-threshold hysteresis foreground mask & intensity guide surface (`guide_signal`):
    //    Right-skewed nuclear OD histograms bias Otsu ~25-35% high, shaving nuclear rims and
    //    dropping pale nuclei. Hysteresis thresholding grows full nuclear boundaries at `0.65*Otsu`
    //    anchored to high-confidence `1.0*Otsu` cores, while a separate `1.05*Otsu` core mask
    //    breaks pale bridges between touching nuclei during EDT seeding.
    let (fg_raw, fg_core_raw, guide_signal): (Vec<bool>, Vec<bool>, Vec<f64>) = if is_gray_bf {
        // Orthogonal luminance OD eliminates H/E crosstalk on monochrome brightfield smears.
        let inv_sqrt3 = 1.0 / det_sqrt(3.0);
        let lum_od: Vec<f64> = od_norm.iter().map(|&v| v * inv_sqrt3).collect();
        let bg = smooth_background_box_3pass(&lum_od, width, height, 24);
        let h_sub: Vec<f64> = (0..n).map(|i| (lum_od[i] - bg[i]).max(0.0)).collect();
        let h_smooth = gaussian_blur_2d(&h_sub, width, height, 1.0);

        let mut elevated = Vec::new();
        let mut max_s = 0.0_f64;
        for &v in &h_smooth {
            if v > max_s {
                max_s = v;
            }
            if v >= 0.06 {
                elevated.push(v);
            }
        }
        if elevated.is_empty() || max_s <= 0.14 {
            return (vec![0u32; n], 0);
        }
        let h_p995 = percentile_f64(&elevated, 99.5).unwrap_or(max_s);
        let h_cap = h_p995.clamp(0.14, 1.8);
        let clamped: Vec<f64> = elevated.iter().map(|&v| v.min(h_cap)).collect();
        let th_otsu = threshold_otsu(&clamped).unwrap_or(0.14).max(0.14);
        let th_lo = (th_otsu * 0.65).max(0.08);
        let th_hi = th_otsu.max(th_lo);
        let th_sd = (th_otsu * 1.05).max(th_lo);
        let fg_lo: Vec<bool> = h_smooth.iter().map(|&v| v > th_lo).collect();
        let fg_hi: Vec<bool> = h_smooth.iter().map(|&v| v > th_hi).collect();
        let fg_sd: Vec<bool> = h_smooth.iter().map(|&v| v > th_sd).collect();
        let (cc_lo, n_lo) = connected_components_2d(&fg_lo, width, height);
        let mut has_hi = vec![false; (n_lo as usize) + 1];
        for i in 0..n {
            if fg_hi[i] && cc_lo[i] > 0 {
                has_hi[cc_lo[i] as usize] = true;
            }
        }
        let fg: Vec<bool> = (0..n).map(|i| has_hi[cc_lo[i] as usize]).collect();
        (fg, fg_sd, h_smooth)
    } else {
        let max_h = (0..n)
            .filter(|&i| tissue_mask[i])
            .map(|i| h_od[i])
            .fold(0.0_f64, f64::max);
        if max_h <= 0.08 {
            return (vec![0u32; n], 0);
        }
        let h_p995 = percentile_f64(h_od, 99.5).unwrap_or(max_h);
        let h_cap = h_p995.clamp(0.10, 2.2);
        let h_clamped: Vec<f64> = h_od.iter().map(|&v| v.min(h_cap)).collect();
        let th_otsu = threshold_otsu(&h_clamped).unwrap_or(0.12).max(0.08);
        let th_lo = (th_otsu * 0.65).max(0.05);
        let th_hi = th_otsu.max(th_lo);
        let th_sd = (th_otsu * 1.05).max(th_lo);
        let fg_lo: Vec<bool> = (0..n).map(|i| tissue_mask[i] && h_od[i] > th_lo).collect();
        let fg_hi: Vec<bool> = (0..n).map(|i| tissue_mask[i] && h_od[i] > th_hi).collect();
        let fg_sd: Vec<bool> = (0..n).map(|i| tissue_mask[i] && h_od[i] > th_sd).collect();
        let (cc_lo, n_lo) = connected_components_2d(&fg_lo, width, height);
        let mut has_hi = vec![false; (n_lo as usize) + 1];
        for i in 0..n {
            if fg_hi[i] && cc_lo[i] > 0 {
                has_hi[cc_lo[i] as usize] = true;
            }
        }
        let fg: Vec<bool> = (0..n).map(|i| has_hi[cc_lo[i] as usize]).collect();
        (fg, fg_sd, h_od.to_vec())
    };

    if !fg_raw.iter().any(|&v| v) {
        return (vec![0u32; n], 0);
    }

    // 2. Morphology: hole-fill, scale-gated closing (only for large vesicular 40x nuclei so small
    //    touching clumps aren't bridged!), and gentle opening.
    let min_a = min_nucleus_area_px.max(1);
    let mut fg = fill_holes_2d(&fg_raw, width, height);
    let dist0 = euclidean_distance_transform_2d(&fg, width, height);
    let dist0_fg: Vec<f64> = (0..n).filter(|&i| fg[i]).map(|i| dist0[i]).collect();
    if dist0_fg.is_empty() {
        return (vec![0u32; n], 0);
    }
    let char_r0 = (2.0 * percentile_f64(&dist0_fg, 75.0).unwrap_or(3.0)).clamp(2.0, 40.0);
    if char_r0 >= 11.0 {
        let closed =
            binary_erode_cross_2d(&binary_dilate_cross_2d(&fg, width, height), width, height);
        fg = fill_holes_2d(&closed, width, height);
    }
    if min_a >= 9 {
        let opened =
            binary_dilate_cross_2d(&binary_erode_cross_2d(&fg, width, height), width, height);
        if opened.iter().any(|&v| v) {
            fg = fill_holes_2d(&opened, width, height);
        }
    }

    let dist = euclidean_distance_transform_2d(&fg, width, height);
    let dist_fg: Vec<f64> = (0..n).filter(|&i| fg[i]).map(|i| dist[i]).collect();
    if dist_fg.is_empty() {
        return (vec![0u32; n], 0);
    }

    // 3. Hybrid core-EDT + full-EDT + Hematoxylin H-maxima watershed
    let char_r = (2.0 * percentile_f64(&dist_fg, 75.0).unwrap_or(3.0)).clamp(2.0, 40.0);
    let core_raw: Vec<bool> = (0..n).map(|i| fg[i] && fg_core_raw[i]).collect();
    let dist_blend: Vec<f64> = if core_raw.iter().any(|&v| v) {
        let core_filled = fill_holes_2d(&core_raw, width, height);
        let dist_core = euclidean_distance_transform_2d(&core_filled, width, height);
        (0..n)
            .map(|i| 0.60 * dist_core[i] + 0.40 * dist[i])
            .collect()
    } else {
        dist
    };
    let edt_sigma = (0.16 * char_r).clamp(0.7, 4.0);
    let dist_s = gaussian_blur_2d(&dist_blend, width, height, edt_sigma);
    let h_seed_sigma = (0.15 * char_r).clamp(0.8, 3.0);
    let h_s = gaussian_blur_2d(&guide_signal, width, height, h_seed_sigma);

    let mut d_fg_vals = Vec::with_capacity(dist_fg.len());
    let mut h_fg_vals = Vec::with_capacity(dist_fg.len());
    for i in 0..n {
        if fg[i] {
            d_fg_vals.push(dist_s[i]);
            h_fg_vals.push(h_s[i]);
        }
    }
    let d_scale = percentile_f64(&d_fg_vals, 95.0).unwrap_or(1.0).max(1e-6);
    let h_lo = percentile_f64(&h_fg_vals, 10.0).unwrap_or(0.0);
    let h_hi = percentile_f64(&h_fg_vals, 95.0).unwrap_or(1.0);
    let h_span = (h_hi - h_lo).max(1e-6);

    let w_h = if is_gray_bf { 0.15 } else { 0.20 };
    let mut surf = vec![0.0_f64; n];
    for i in 0..n {
        if fg[i] {
            let d_norm = (dist_s[i] / d_scale).clamp(0.0, 1.5);
            let h_norm = ((h_s[i] - h_lo) / h_span).clamp(0.0, 1.5);
            surf[i] = (1.0 - w_h) * d_norm + w_h * h_norm;
        }
    }

    let h_eff = if h_maxima_h.is_finite() && h_maxima_h > 0.0 {
        h_maxima_h
    } else {
        0.8
    };
    let h_scale = (h_eff / 0.8).clamp(0.4, 4.0);
    let h_prom = 0.08 * h_scale;

    let seeds_mask = h_maxima_2d(&surf, width, height, h_prom);
    let seeds_fg: Vec<bool> = (0..n).map(|i| fg[i] && seeds_mask[i]).collect();
    let (mut markers, seed_cnt) = connected_components_2d(&seeds_fg, width, height);

    let (cc_labels, cc_count) = connected_components_2d(&fg, width, height);
    let cc_n = cc_count as usize;
    let mut cc_has_seed = vec![false; cc_n + 1];
    let mut cc_area = vec![0usize; cc_n + 1];
    let mut cc_peak: Vec<(usize, f64)> = vec![(usize::MAX, -1.0); cc_n + 1];
    for i in 0..n {
        let c = cc_labels[i] as usize;
        if c > 0 {
            cc_area[c] += 1;
            if markers[i] > 0 {
                cc_has_seed[c] = true;
            }
            if surf[i] > cc_peak[c].1 {
                cc_peak[c] = (i, surf[i]);
            }
        }
    }
    let mut next_m = seed_cnt;
    for c in 1..=cc_n {
        if !cc_has_seed[c] && cc_area[c] >= min_a && cc_peak[c].0 != usize::MAX {
            next_m += 1;
            markers[cc_peak[c].0] = next_m;
        }
    }

    let neg_surf: Vec<f64> = surf.iter().map(|&v| -v).collect();
    let raw_labels = watershed_2d(&neg_surf, &markers, &fg, width, height);

    let mut areas: BTreeMap<u32, usize> = BTreeMap::new();
    for &l in &raw_labels {
        if l > 0 {
            *areas.entry(l).or_insert(0) += 1;
        }
    }
    let mut eff_min_area = min_a;
    if char_r > 6.5 {
        let rel = det_round(0.06 * PI * char_r * char_r) as usize;
        eff_min_area = eff_min_area.max(rel);
    }

    let mut remap: BTreeMap<u32, u32> = BTreeMap::new();
    let mut next_id = 0u32;
    for (id, area) in areas {
        if area >= eff_min_area {
            next_id += 1;
            remap.insert(id, next_id);
        }
    }
    let mut out = vec![0u32; n];
    for i in 0..n {
        out[i] = remap.get(&raw_labels[i]).copied().unwrap_or(0);
    }
    (out, next_id as usize)
}

fn allred_scores(positive_pct: f64, tier_counts: [usize; 4]) -> (u8, u8, u8) {
    let pos_count = tier_counts[1] + tier_counts[2] + tier_counts[3];
    if pos_count == 0 || positive_pct <= 0.0 {
        return (0, 0, 0);
    }
    let ps: u8 = if positive_pct < 1.0 {
        1
    } else if positive_pct < 10.0 {
        2
    } else if positive_pct < 33.0 {
        3
    } else if positive_pct <= 66.0 {
        4
    } else {
        5
    };
    // Mean intensity across positive cells/pixels rounded to {1, 2, 3}
    let mean_pos_tier =
        (tier_counts[1] as f64 + 2.0 * (tier_counts[2] as f64) + 3.0 * (tier_counts[3] as f64))
            / (pos_count as f64);
    let is_score: u8 = if mean_pos_tier < 1.5 {
        1
    } else if mean_pos_tier < 2.5 {
        2
    } else {
        3
    };
    (ps, is_score, ps + is_score)
}

/// Full Brightfield & Histology quantitative analysis:
/// Beer–Lambert Ruifrok–Johnston OD deconvolution, white-glass-excluding tissue mask,
/// Hematoxylin nuclear watershed segmentation (+ optional Voronoi cytoplasmic ring),
/// QuPath-standard 0/1+/2+/3+ tier classification, Pixel & Nuclear H-Scores (`0..=300`),
/// and Allred Score (`0` or `2..=8`).
pub fn analyze_histology_rgb(
    r: &[f64],
    g: &[f64],
    b: &[f64],
    width: usize,
    height: usize,
    params: &HistologyParams,
) -> EngineResult<HistologyAnalysisResult> {
    if !params.tau_tissue_od.is_finite()
        || params.tau_tissue_od < 0.0
        || !params.tier_1_od.is_finite()
        || !params.tier_2_od.is_finite()
        || !params.tier_3_od.is_finite()
        || params.tier_1_od < 0.0
        || params.tier_2_od < params.tier_1_od
        || params.tier_3_od < params.tier_2_od
    {
        return Err(EngineError::InvalidInput(
            "invalid HistologyParams: require finite 0 <= tier_1_od <= tier_2_od <= tier_3_od and tau_tissue_od >= 0".into(),
        ));
    }

    let dec = deconvolve_rgb_od(
        r,
        g,
        b,
        width,
        height,
        params.preset,
        params.white_point_rgb,
    )?;
    let n = width * height;
    let wp = dec.white_point_rgb;

    // 1. Tissue mask: ||OD||_2 >= tau_tissue_od (excludes unstained white slide glass)
    let floor_r = od_channel_floor(wp[0]);
    let floor_g = od_channel_floor(wp[1]);
    let floor_b = od_channel_floor(wp[2]);
    let mut tissue_bool = vec![false; n];
    let mut tissue_mask = vec![0u8; n];
    let mut tier_mask = vec![0u8; n];
    let mut tissue_area_px = 0usize;
    let mut pixel_tier_counts = [0usize; 4];
    let mut sum_s1 = NeumaierSum::new();
    let mut sum_s2 = NeumaierSum::new();
    let mut stain1_f64 = vec![0.0_f64; n];
    let mut stain2_f64 = vec![0.0_f64; n];
    let mut od_norm_buf = vec![0.0_f64; n];

    for i in 0..n {
        let rv = if r[i].is_finite() { r[i] } else { wp[0] };
        let gv = if g[i].is_finite() { g[i] } else { wp[1] };
        let bv = if b[i].is_finite() { b[i] } else { wp[2] };
        let od_r = (-det_log10((rv.max(floor_r) / wp[0]).clamp(1e-6, 10.0))).max(0.0);
        let od_g = (-det_log10((gv.max(floor_g) / wp[1]).clamp(1e-6, 10.0))).max(0.0);
        let od_b = (-det_log10((bv.max(floor_b) / wp[2]).clamp(1e-6, 10.0))).max(0.0);
        let od_norm = det_sqrt(od_r * od_r + od_g * od_g + od_b * od_b);
        od_norm_buf[i] = od_norm;

        let s1 = dec.stain1_od[i] as f64;
        let s2 = dec.stain2_od[i] as f64;
        stain1_f64[i] = s1;
        stain2_f64[i] = s2;

        if od_norm >= params.tau_tissue_od {
            tissue_bool[i] = true;
            tissue_mask[i] = 1;
            tissue_area_px += 1;
            sum_s1.add(s1);
            sum_s2.add(s2);

            let tier = classify_tier(s2, params.tier_1_od, params.tier_2_od, params.tier_3_od);
            tier_mask[i] = tier;
            pixel_tier_counts[tier as usize] += 1;
        }
    }

    let positive_area_px = pixel_tier_counts[1] + pixel_tier_counts[2] + pixel_tier_counts[3];
    let tissue_fraction = (tissue_area_px as f64) / (n as f64);
    let positive_area_pct = if tissue_area_px > 0 {
        100.0 * (positive_area_px as f64) / (tissue_area_px as f64)
    } else {
        0.0
    };
    let pixel_h_score = if tissue_area_px > 0 {
        100.0
            * ((pixel_tier_counts[1] as f64)
                + 2.0 * (pixel_tier_counts[2] as f64)
                + 3.0 * (pixel_tier_counts[3] as f64))
            / (tissue_area_px as f64)
    } else {
        0.0
    };

    // 2. Segment brightfield nuclei inside tissue
    //    - H-DAB / H-AEC: independent dual-channel Hematoxylin + DAB thresholding + smoothed EDT watershed
    //    - H&E / other: vesicular-chromatin-aware pre-smoothed H_od + scale-adaptive EDT watershed
    let mut nuclei_labels = vec![0u32; n];
    let mut nuclei_count = 0usize;
    let mut nuclear_tier_counts = [0usize; 4];

    if params.segment_nuclei && tissue_area_px > 0 {
        let (seg_labels, seg_count) = match params.preset {
            StainPreset::HDab | StainPreset::HAec => segment_ihc_nuclei(
                r,
                g,
                b,
                width,
                height,
                wp,
                dec.stain_matrix,
                &tissue_bool,
                &stain1_f64,
                &stain2_f64,
                params.tier_1_od,
                params.nuclear_channel_only,
                params.nuclei_h_maxima_h,
                params.min_nucleus_area_px,
            ),
            _ => segment_he_nuclei(
                r,
                g,
                b,
                wp,
                &stain1_f64,
                &stain2_f64,
                &od_norm_buf,
                &tissue_bool,
                tissue_area_px,
                width,
                height,
                params.nuclei_h_maxima_h,
                params.min_nucleus_area_px,
            ),
        };
        nuclei_labels = seg_labels;
        nuclei_count = seg_count;

        if nuclei_count > 0 {
            // Optional Voronoi cytoplasmic/membranous expansion inside tissue mask
            let eval_labels = if params.cytoplasm_ring_px > 0 {
                match voronoi_cytoplasmic_rings(
                    &nuclei_labels,
                    width,
                    height,
                    1.0,
                    0.0,
                    params.cytoplasm_ring_px as f64,
                    Some(&tissue_bool),
                ) {
                    Ok((whole_cell, _ring)) => whole_cell,
                    Err(_) => nuclei_labels.clone(),
                }
            } else {
                nuclei_labels.clone()
            };

            let mut cell_s2_sum = vec![0.0_f64; nuclei_count + 1];
            let mut cell_cnt = vec![0usize; nuclei_count + 1];
            for i in 0..n {
                let cid = eval_labels[i] as usize;
                if cid > 0 && cid <= nuclei_count {
                    cell_s2_sum[cid] += dec.stain2_od[i] as f64;
                    cell_cnt[cid] += 1;
                }
            }
            for cid in 1..=nuclei_count {
                if cell_cnt[cid] == 0 {
                    continue;
                }
                let mean_s2 = cell_s2_sum[cid] / (cell_cnt[cid] as f64);
                let tier = classify_tier(
                    mean_s2,
                    params.tier_1_od,
                    params.tier_2_od,
                    params.tier_3_od,
                );
                nuclear_tier_counts[tier as usize] += 1;
            }
        }
    }

    let nuclear_pos = nuclear_tier_counts[1] + nuclear_tier_counts[2] + nuclear_tier_counts[3];
    let nuclear_positive_pct = if nuclei_count > 0 {
        100.0 * (nuclear_pos as f64) / (nuclei_count as f64)
    } else {
        0.0
    };
    let nuclear_h_score = if nuclei_count > 0 {
        100.0
            * ((nuclear_tier_counts[1] as f64)
                + 2.0 * (nuclear_tier_counts[2] as f64)
                + 3.0 * (nuclear_tier_counts[3] as f64))
            / (nuclei_count as f64)
    } else {
        0.0
    };

    let (allred_ps, allred_is, allred_total) = if nuclei_count > 0 {
        allred_scores(nuclear_positive_pct, nuclear_tier_counts)
    } else {
        allred_scores(positive_area_pct, pixel_tier_counts)
    };

    let valid_um_per_px = params.um_per_px.filter(|v| v.is_finite() && *v > 0.0);
    let px_area_mm2 = valid_um_per_px.map(|u| (u * u) / 1_000_000.0);
    let tissue_area_mm2 = px_area_mm2.map(|a| (tissue_area_px as f64) * a);
    let positive_area_mm2 = px_area_mm2.map(|a| (positive_area_px as f64) * a);
    let nuclei_per_mm2 = tissue_area_mm2
        .filter(|&a| a > 0.0)
        .map(|a| (nuclei_count as f64) / a);
    let calibration_source = if valid_um_per_px.is_some() {
        "calibrated".to_string()
    } else {
        "uncalibrated".to_string()
    };

    let report = HistologyReport {
        ruo_notice: "Research Use Only (RUO) - Not for Clinical Diagnosis".to_string(),
        preset: params.preset,
        width,
        height,
        white_point_rgb: wp,
        stain_names: dec.stain_names,
        stain_matrix: dec.stain_matrix,
        condition_number: dec.condition_number,
        reconstruction_rmse: dec.reconstruction_rmse,
        tissue_area_px,
        tissue_fraction,
        positive_area_px,
        positive_area_pct,
        pixel_tier_counts,
        pixel_h_score,
        nuclei_count,
        nuclear_tier_counts,
        nuclear_positive_pct,
        nuclear_h_score,
        allred_proportion_score: allred_ps,
        allred_intensity_score: allred_is,
        allred_score: allred_total,
        mean_stain1_od_tissue: if tissue_area_px > 0 {
            sum_s1.total() / (tissue_area_px as f64)
        } else {
            0.0
        },
        mean_stain2_od_tissue: if tissue_area_px > 0 {
            sum_s2.total() / (tissue_area_px as f64)
        } else {
            0.0
        },
        um_per_px: valid_um_per_px,
        calibration_source,
        tissue_area_mm2,
        positive_area_mm2,
        nuclei_per_mm2,
    };

    Ok(HistologyAnalysisResult {
        report,
        stain1_od: dec.stain1_od,
        stain2_od: dec.stain2_od,
        stain3_od: dec.stain3_od,
        tissue_mask,
        nuclei_labels,
        tier_mask,
    })
}

/// Convenience wrapper accepting interleaved RGB or RGBA pixel buffers (`samples_per_pixel >= 3`).
pub fn analyze_histology_interleaved_rgb(
    rgb: &[f64],
    samples_per_pixel: usize,
    width: usize,
    height: usize,
    params: &HistologyParams,
) -> EngineResult<HistologyAnalysisResult> {
    if samples_per_pixel < 3 {
        return Err(EngineError::InvalidInput(
            "analyze_histology_interleaved_rgb requires samples_per_pixel >= 3".into(),
        ));
    }
    let Some(n) = width.checked_mul(height) else {
        return Err(EngineError::DimensionMismatch {
            expected: format!("{}x{} (overflow)", width, height),
            actual: rgb.len().to_string(),
        });
    };
    let Some(expected_len) = n.checked_mul(samples_per_pixel) else {
        return Err(EngineError::DimensionMismatch {
            expected: format!("{}x{}x{} (overflow)", width, height, samples_per_pixel),
            actual: rgb.len().to_string(),
        });
    };
    if width == 0 || height == 0 || rgb.len() != expected_len {
        return Err(EngineError::DimensionMismatch {
            expected: expected_len.to_string(),
            actual: rgb.len().to_string(),
        });
    }
    let mut r = Vec::with_capacity(n);
    let mut g = Vec::with_capacity(n);
    let mut b = Vec::with_capacity(n);
    for px in rgb.chunks_exact(samples_per_pixel) {
        r.push(px[0]);
        g.push(px[1]);
        b.push(px[2]);
    }
    analyze_histology_rgb(&r, &g, &b, width, height, params)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::{det_hypot, det_pow};

    #[test]
    fn test_ruifrok_johnston_hdab_exact_unmixing_and_h_score() {
        // Synthesize 128x128 RGB brightfield slide with white glass border + tissue + 16 nuclei
        // across exact 0 / 1+ / 2+ / 3+ DAB OD levels (4 nuclei each -> exact H-score = 150.0!)
        let w = 128usize;
        let h = 128usize;
        let (cols, _) = stain_vectors(StainPreset::HDab);
        let wp = [248.0, 248.0, 248.0];
        let mut r = vec![wp[0]; w * h];
        let mut g = vec![wp[1]; w * h];
        let mut b = vec![wp[2]; w * h];

        // 16 well-separated nuclei in a 4x4 grid inside central tissue patch [16..112)^2
        let mut nuc_centers = Vec::new();
        for gy in 0..4 {
            for gx in 0..4 {
                let tier = gy; // row 0 => 0 (neg), row 1 => 1+, row 2 => 2+, row 3 => 3+
                let dab_od = match tier {
                    0 => 0.02,
                    1 => 0.20,
                    2 => 0.45,
                    _ => 0.85,
                };
                nuc_centers.push((28.0 + (gx as f64) * 24.0, 28.0 + (gy as f64) * 24.0, dab_od));
            }
        }

        for y in 16..112 {
            for x in 16..112 {
                let mut h_od = 0.08_f64; // faint stroma background
                let mut dab_od = 0.01_f64;
                for &(cx, cy, d_od) in &nuc_centers {
                    if det_hypot((x as f64) - cx, (y as f64) - cy) <= 5.5 {
                        h_od = 0.55;
                        dab_od = d_od;
                        break;
                    }
                }
                let od_r = cols[0][0] * h_od + cols[1][0] * dab_od;
                let od_g = cols[0][1] * h_od + cols[1][1] * dab_od;
                let od_b = cols[0][2] * h_od + cols[1][2] * dab_od;
                let idx = y * w + x;
                r[idx] = wp[0] * det_pow(10.0, -od_r);
                g[idx] = wp[1] * det_pow(10.0, -od_g);
                b[idx] = wp[2] * det_pow(10.0, -od_b);
            }
        }

        let res = analyze_histology_rgb(&r, &g, &b, w, h, &HistologyParams::default()).unwrap();
        assert!(res.report.reconstruction_rmse < 1e-4);
        assert!(res.report.condition_number < 10.0);
        // Glass border excluded cleanly: tissue is 96x96 = 9216 px out of 16384 (~56.25%)
        assert_eq!(res.report.tissue_area_px, 96 * 96);
        assert_eq!(res.report.nuclei_count, 16);
        assert_eq!(res.report.nuclear_tier_counts, [4, 4, 4, 4]);
        assert!(
            (res.report.nuclear_h_score - 150.0).abs() < 1e-6,
            "expected H-Score 150.0, got {}",
            res.report.nuclear_h_score
        );
        assert!((res.report.nuclear_positive_pct - 75.0).abs() < 1e-6);
        // Allred: 75% > 66% -> PS=5, mean positive tier = (4*1 + 4*2 + 4*3)/12 = 2.0 -> IS=2 => Total=7
        assert_eq!(res.report.allred_proportion_score, 5);
        assert_eq!(res.report.allred_intensity_score, 2);
        assert_eq!(res.report.allred_score, 7);
    }

    #[test]
    fn test_he_and_haec_presets_well_conditioned() {
        for preset in [
            StainPreset::HE,
            StainPreset::HDab,
            StainPreset::HAec,
            StainPreset::FastRedFastBlueDab,
        ] {
            let (cols, _) = stain_vectors(preset);
            let cond = condition_number_3x3(cols);
            assert!(
                cond.is_finite() && cond < 20.0,
                "preset {:?} poorly conditioned: kappa={}",
                preset,
                cond
            );
        }
    }

    #[test]
    fn test_estimate_stain_vectors_from_rgb_orthogonal_unit_od() {
        // Hematoxylin-like purple-blue & DAB-like brown RGB samples
        let mat = estimate_stain_vectors_from_rgb([55.0, 52.0, 128.0], [115.0, 68.0, 34.0], None)
            .expect("valid stain vectors");
        for row in &mat {
            let norm = det_sqrt(row[0] * row[0] + row[1] * row[1] + row[2] * row[2]);
            assert!((norm - 1.0).abs() < 1e-9, "row not unit-norm: {norm}");
        }
        // Residual 3rd vector is strictly orthogonal to both stain1 and stain2
        let dot13 = mat[0][0] * mat[2][0] + mat[0][1] * mat[2][1] + mat[0][2] * mat[2][2];
        let dot23 = mat[1][0] * mat[2][0] + mat[1][1] * mat[2][1] + mat[1][2] * mat[2][2];
        assert!(dot13.abs() < 1e-9);
        assert!(dot23.abs() < 1e-9);
        // White glass sample must be rejected cleanly
        assert!(
            estimate_stain_vectors_from_rgb([255.0, 255.0, 255.0], [115.0, 68.0, 34.0], None)
                .is_err()
        );
    }

    #[test]
    fn test_histology_and_ihc_reports_compute_mm2_only_when_calibrated() {
        let w = 40usize;
        let h = 40usize;
        let mut r = vec![250.0_f64; w * h];
        let mut g = vec![250.0_f64; w * h];
        let mut b = vec![250.0_f64; w * h];
        for y in 10..30 {
            for x in 10..30 {
                let idx = y * w + x;
                r[idx] = 120.0;
                g[idx] = 80.0;
                b[idx] = 60.0;
            }
        }

        let uncal = analyze_histology_rgb(&r, &g, &b, w, h, &HistologyParams::default()).unwrap();
        assert_eq!(uncal.report.um_per_px, None);
        assert_eq!(uncal.report.calibration_source, "uncalibrated");
        assert_eq!(uncal.report.tissue_area_mm2, None);
        assert_eq!(uncal.report.positive_area_mm2, None);
        assert_eq!(uncal.report.nuclei_per_mm2, None);

        let cal = analyze_histology_rgb(
            &r,
            &g,
            &b,
            w,
            h,
            &HistologyParams {
                um_per_px: Some(0.5),
                ..HistologyParams::default()
            },
        )
        .unwrap();
        assert_eq!(cal.report.um_per_px, Some(0.5));
        assert_eq!(cal.report.calibration_source, "calibrated");
        // 20x20 = 400 tissue pixels * (0.5 um)^2 = 100 um^2 = 1e-4 mm^2
        let expected_mm2 = (cal.report.tissue_area_px as f64) * 0.25 / 1_000_000.0;
        assert!((cal.report.tissue_area_mm2.unwrap() - expected_mm2).abs() < 1e-12);

        // Verify IhcScoringReport physical area & density calibration parity
        let rf: Vec<f32> = r.iter().map(|&v| v as f32).collect();
        let gf: Vec<f32> = g.iter().map(|&v| v as f32).collect();
        let bf: Vec<f32> = b.iter().map(|&v| v as f32).collect();
        let ihc_uncal = crate::pathology::analyze_ihc_scoring(
            &rf,
            &gf,
            &bf,
            w,
            h,
            None,
            None,
            &crate::pathology::IhcScoringParams::default(),
        )
        .unwrap();
        assert_eq!(ihc_uncal.um_per_px, None);
        assert_eq!(ihc_uncal.tissue_area_mm2, None);
        assert_eq!(ihc_uncal.cells_per_mm2, None);

        let ihc_cal = crate::pathology::analyze_ihc_scoring(
            &rf,
            &gf,
            &bf,
            w,
            h,
            None,
            None,
            &crate::pathology::IhcScoringParams {
                um_per_px: Some(0.5),
                ..crate::pathology::IhcScoringParams::default()
            },
        )
        .unwrap();
        assert_eq!(ihc_cal.um_per_px, Some(0.5));
        assert!(ihc_cal.tissue_area_mm2.unwrap() > 0.0);
    }

    #[test]
    fn test_nuclear_channel_only_prevents_membranous_dab_false_nuclei() {
        let w = 64usize;
        let h = 64usize;
        let (cols, _) = stain_vectors(StainPreset::HDab);
        let wp = [248.0, 248.0, 248.0];
        let mut r = vec![wp[0]; w * h];
        let mut g = vec![wp[1]; w * h];
        let mut b = vec![wp[2]; w * h];

        // Tissue region with 1 real Hematoxylin nucleus at (20, 32) and 1 pure DAB membranous deposit at (46, 32)
        for y in 8..56 {
            for x in 8..56 {
                let d_nuc = det_hypot((x as f64) - 20.0, (y as f64) - 32.0);
                let d_dab = det_hypot((x as f64) - 46.0, (y as f64) - 32.0);
                let mut h_od = 0.08;
                let mut dab_od = 0.01;
                if d_nuc <= 5.0 {
                    h_od = 0.65;
                } else if d_dab <= 5.0 {
                    dab_od = 0.85;
                }
                let od_r = cols[0][0] * h_od + cols[1][0] * dab_od;
                let od_g = cols[0][1] * h_od + cols[1][1] * dab_od;
                let od_b = cols[0][2] * h_od + cols[1][2] * dab_od;
                let idx = y * w + x;
                r[idx] = wp[0] * det_pow(10.0, -od_r);
                g[idx] = wp[1] * det_pow(10.0, -od_g);
                b[idx] = wp[2] * det_pow(10.0, -od_b);
            }
        }

        let default_res =
            analyze_histology_rgb(&r, &g, &b, w, h, &HistologyParams::default()).unwrap();
        assert_eq!(default_res.report.nuclei_count, 2);

        let hem_only_res = analyze_histology_rgb(
            &r,
            &g,
            &b,
            w,
            h,
            &HistologyParams {
                nuclear_channel_only: true,
                ..HistologyParams::default()
            },
        )
        .unwrap();
        assert_eq!(hem_only_res.report.nuclei_count, 1);

        // Verify alias deserialization works identically
        let alias_params: HistologyParams =
            serde_json::from_str(r#"{"membranous_hematoxylin_only": true}"#).unwrap();
        assert!(alias_params.nuclear_channel_only);
    }
}
