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

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::error::{EngineError, EngineResult};
use crate::math::{
    det_atan2, det_cos, det_fabs, det_log10, det_sin, det_sqrt, percentile_f64, NeumaierSum,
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
    let wp = white_point.unwrap_or([255.0, 255.0, 255.0]);
    for c in 0..3 {
        if !wp[c].is_finite()
            || wp[c] <= 0.0
            || !stain1_rgb[c].is_finite()
            || !stain2_rgb[c].is_finite()
        {
            return Err(EngineError::InvalidInput(
                "stain RGB samples and white_point must be finite and positive".into(),
            ));
        }
    }

    let to_unit_od = |rgb: [f64; 3]| -> EngineResult<[f64; 3]> {
        let mut od = [0.0_f64; 3];
        for c in 0..3 {
            let floor = 1e-3_f64.min(wp[c] * 1e-3);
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
        StainPreset::HDab => (
            [
                [0.650, 0.704, 0.286],
                [0.268, 0.570, 0.776],
                [0.711, 0.423, 0.562],
            ],
            [
                "Hematoxylin".to_string(),
                "DAB".to_string(),
                "Residual".to_string(),
            ],
        ),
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
    let i0_r = percentile_f64(r, 99.0).unwrap_or(255.0).max(1.0);
    let i0_g = percentile_f64(g, 99.0).unwrap_or(255.0).max(1.0);
    let i0_b = percentile_f64(b, 99.0).unwrap_or(255.0).max(1.0);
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
    let mut stain1 = vec![0.0_f32; n];
    let mut stain2 = vec![0.0_f32; n];
    let mut stain3 = vec![0.0_f32; n];
    let mut sse = NeumaierSum::new();

    for i in 0..n {
        let rv = if r[i].is_finite() { r[i] } else { wp[0] };
        let gv = if g[i].is_finite() { g[i] } else { wp[1] };
        let bv = if b[i].is_finite() { b[i] } else { wp[2] };

        let od_r = (-det_log10((rv.max(1e-3) / wp[0]).clamp(1e-6, 10.0))).max(0.0);
        let od_g = (-det_log10((gv.max(1e-3) / wp[1]).clamp(1e-6, 10.0))).max(0.0);
        let od_b = (-det_log10((bv.max(1e-3) / wp[2]).clamp(1e-6, 10.0))).max(0.0);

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
    let mut tissue_bool = vec![false; n];
    let mut tissue_mask = vec![0u8; n];
    let mut tier_mask = vec![0u8; n];
    let mut tissue_area_px = 0usize;
    let mut pixel_tier_counts = [0usize; 4];
    let mut sum_s1 = NeumaierSum::new();
    let mut sum_s2 = NeumaierSum::new();
    let mut stain1_f64 = vec![0.0_f64; n];
    let mut stain1_tissue_vals = Vec::new();

    for i in 0..n {
        let rv = if r[i].is_finite() { r[i] } else { wp[0] };
        let gv = if g[i].is_finite() { g[i] } else { wp[1] };
        let bv = if b[i].is_finite() { b[i] } else { wp[2] };
        let od_r = (-det_log10((rv.max(1e-3) / wp[0]).clamp(1e-6, 10.0))).max(0.0);
        let od_g = (-det_log10((gv.max(1e-3) / wp[1]).clamp(1e-6, 10.0))).max(0.0);
        let od_b = (-det_log10((bv.max(1e-3) / wp[2]).clamp(1e-6, 10.0))).max(0.0);
        let od_norm = det_sqrt(od_r * od_r + od_g * od_g + od_b * od_b);

        let s1 = dec.stain1_od[i] as f64;
        let s2 = dec.stain2_od[i] as f64;
        stain1_f64[i] = s1;

        if od_norm >= params.tau_tissue_od {
            tissue_bool[i] = true;
            tissue_mask[i] = 1;
            tissue_area_px += 1;
            sum_s1.add(s1);
            sum_s2.add(s2);
            stain1_tissue_vals.push(s1);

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

    // 2. Segment Hematoxylin nuclei inside tissue (H-maxima distance-transform watershed)
    let mut nuclei_labels = vec![0u32; n];
    let mut nuclei_count = 0usize;
    let mut nuclear_tier_counts = [0usize; 4];

    if params.segment_nuclei && tissue_area_px > 0 {
        // Compute nuclear OD threshold over tissue pixels (combining Hematoxylin + DAB so
        // strongly DAB-stained nuclei are also captured in nuclear IHC like Ki67/ER/p53!)
        let mut nuc_signal = vec![0.0_f64; n];
        let mut nuc_tissue_vals = Vec::with_capacity(tissue_area_px);
        for i in 0..n {
            if tissue_bool[i] {
                let v = if params.nuclear_channel_only {
                    stain1_f64[i]
                } else {
                    match params.preset {
                        StainPreset::HDab | StainPreset::HAec => {
                            stain1_f64[i].max(dec.stain2_od[i] as f64)
                        }
                        _ => stain1_f64[i],
                    }
                };
                nuc_signal[i] = v;
                nuc_tissue_vals.push(v);
            }
        }
        let max_nuc = nuc_tissue_vals.iter().copied().fold(0.0_f64, f64::max);
        if max_nuc > 0.12 {
            let nuc_thresh = threshold_otsu(&nuc_tissue_vals).unwrap_or(0.18).max(0.12);
            let nuc_fg: Vec<bool> = (0..n)
                .map(|i| tissue_bool[i] && nuc_signal[i] > nuc_thresh)
                .collect();
            let dist = euclidean_distance_transform_2d(&nuc_fg, width, height);
            let h_val = if params.nuclei_h_maxima_h.is_finite() && params.nuclei_h_maxima_h > 0.0 {
                params.nuclei_h_maxima_h
            } else {
                0.8
            };
            let seeds_mask = h_maxima_2d(&dist, width, height, h_val);
            let (mut markers, seed_cnt) = connected_components_2d(&seeds_mask, width, height);
            // Guarantee isolated small nuclei whose max EDT <= h_val still receive a marker
            let (cc_labels, cc_count) = connected_components_2d(&nuc_fg, width, height);
            let mut cc_has_seed = vec![false; (cc_count as usize) + 1];
            for i in 0..n {
                if markers[i] > 0 && cc_labels[i] > 0 {
                    cc_has_seed[cc_labels[i] as usize] = true;
                }
            }
            let mut cc_peak: Vec<(usize, f64)> = vec![(usize::MAX, -1.0); (cc_count as usize) + 1];
            for i in 0..n {
                let c = cc_labels[i] as usize;
                if c > 0 && !cc_has_seed[c] && dist[i] > cc_peak[c].1 {
                    cc_peak[c] = (i, dist[i]);
                }
            }
            let mut next_m = seed_cnt;
            for &(idx, _) in cc_peak.iter().skip(1) {
                if idx != usize::MAX {
                    next_m += 1;
                    markers[idx] = next_m;
                }
            }
            let neg_dist: Vec<f64> = dist.iter().map(|&d| -d).collect();
            let raw_labels = watershed_2d(&neg_dist, &markers, &nuc_fg, width, height);

            let mut areas: BTreeMap<u32, usize> = BTreeMap::new();
            for &l in &raw_labels {
                if l > 0 {
                    *areas.entry(l).or_insert(0) += 1;
                }
            }
            let min_a = params.min_nucleus_area_px.max(1);
            let mut remap: BTreeMap<u32, u32> = BTreeMap::new();
            let mut next_id = 0u32;
            for (id, area) in areas {
                if area >= min_a {
                    next_id += 1;
                    remap.insert(id, next_id);
                }
            }
            for i in 0..n {
                nuclei_labels[i] = remap.get(&raw_labels[i]).copied().unwrap_or(0);
            }
            nuclei_count = next_id as usize;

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
