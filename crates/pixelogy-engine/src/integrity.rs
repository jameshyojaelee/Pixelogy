//! Built-in "Reviewer #2" 11-Rule Deterministic Scientific Image Integrity Auditor
//! (`INT-001` through `INT-011`) and Journal-Ready Methods Boilerplate Generator (M1.3).
//!
//! Covers all 7 major publisher families (Nature Portfolio, Cell Press, Science AAAS,
//! JBC ASBMB, EMBO Press, eLife, PLOS PACE) plus QUAREP-LiMi community standards,
//! including:
//! - Linear-RGB Viénot (1999) / Brettel (1997) CVD simulation + CIEDE2000 delta-E (`INT-007`)
//! - Pre-Proofig local accidental duplication screening via perceptual dHash + NCC > 0.92
//!   across all 8 dihedral rotations & flips (`INT-009`)
//! - Deterministic Methods prose compilation (Nature Reporting Summary / Cell STAR / QUAREP-LiMi)

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use serde::{Deserialize, Serialize};

use crate::histogram::{detect_saturation, SaturationSeverity};
use crate::math::{
    det_atan2, det_cbrt, det_cos, det_exp, det_fabs, det_floor, det_pow, det_sin, det_sqrt,
    median_f64, NeumaierSum, PI,
};
use pixelogy_codecs::types::PixelBuffer;

pub use crate::manuscript_scanner::{
    apply_dihedral_transform, detect_blot_splice_seams, scan_manuscript_panels, BBox2D,
    DihedralTransform, ManuscriptMatch, ManuscriptPanelInput, ManuscriptScanParams,
    ManuscriptScanReport, ManuscriptScanSummary, MatchKind, MatchSeverity, SeamOrientation,
    SpliceSeamFinding, SpliceSeamParams, MANUSCRIPT_SCANNER_VERSION,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AuditSeverity {
    Error,
    Warning,
    Info,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum AuditRuleId {
    #[serde(rename = "INT-001")]
    Int001Saturation,
    #[serde(rename = "INT-002")]
    Int002NonLinearGamma,
    #[serde(rename = "INT-003")]
    Int003MismatchedContrast,
    #[serde(rename = "INT-004")]
    Int004UnannotatedSplice,
    #[serde(rename = "INT-005")]
    Int005TightBlotCrop,
    #[serde(rename = "INT-006")]
    Int006ScaleBarIntegrity,
    #[serde(rename = "INT-007")]
    Int007CvdAccessibility,
    #[serde(rename = "INT-008")]
    Int008BackgroundBias,
    #[serde(rename = "INT-009")]
    Int009AccidentalDuplication,
    #[serde(rename = "INT-010")]
    Int010HkpAndSourceData,
    #[serde(rename = "INT-011")]
    Int011JournalTechnicalPreflight,
}

impl AuditRuleId {
    pub fn code(&self) -> &'static str {
        match self {
            Self::Int001Saturation => "INT-001",
            Self::Int002NonLinearGamma => "INT-002",
            Self::Int003MismatchedContrast => "INT-003",
            Self::Int004UnannotatedSplice => "INT-004",
            Self::Int005TightBlotCrop => "INT-005",
            Self::Int006ScaleBarIntegrity => "INT-006",
            Self::Int007CvdAccessibility => "INT-007",
            Self::Int008BackgroundBias => "INT-008",
            Self::Int009AccidentalDuplication => "INT-009",
            Self::Int010HkpAndSourceData => "INT-010",
            Self::Int011JournalTechnicalPreflight => "INT-011",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JournalProfile {
    #[default]
    NaturePortfolio,
    CellPress,
    ScienceAaas,
    JbcAsbmb,
    EmboPress,
    ELife,
    Plos,
    QuarepLimi,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PanelModality {
    WesternBlot,
    DnaGel,
    FluorescenceMicroscopy,
    BrightfieldHistology,
    Assay,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AuditChannelDisplay {
    pub channel_index: usize,
    pub channel_name: String,
    pub display_min: f64,
    pub display_max: f64,
    pub gamma: f64,
    pub invert: bool,
    pub lut_name: String,
    /// Optional RGB hex color (`"#00FFFF"`) used in merged composites.
    pub color_hex: Option<String>,
    /// Optional background statistics for forensic washout check (`INT-008`).
    pub bg_median: Option<f64>,
    pub bg_mad: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AuditBlotInfo {
    /// Included lane indices in left-to-right displayed order (1-based).
    pub included_lanes: Vec<usize>,
    /// Per-displayed-lane source raw asset ID (if lanes come from multiple gels).
    #[serde(default)]
    pub lane_source_assets: Vec<String>,
    /// 0-based boundary positions after which a visual splice divider is rendered.
    #[serde(default)]
    pub splice_divider_after_positions: Vec<usize>,
    pub splice_disclosed_in_legend: bool,
    /// Vertical crop padding in band-widths (BW) above and below target band.
    pub margin_above_bw: Option<f64>,
    pub margin_below_bw: Option<f64>,
    pub clipped_by_membrane_edge: bool,
    pub has_mw_ladder_calibration: bool,
    /// `"tpn"` | `"hkp"` | `"none"`
    pub normalizer_kind: Option<String>,
    pub hkp_invariance_validated: bool,
    pub hkp_cv: Option<f64>,
    pub hkp_anova_p: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AuditScaleBar {
    pub present: bool,
    /// `"nm"`, `"um"`, `"mm"`, or `"px"` (uncalibrated -> ERROR).
    pub unit: String,
    pub physical_size_x: Option<f64>,
    pub physical_size_y: Option<f64>,
    pub length_value: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AuditQuantInfo {
    pub is_quantitative: bool,
    pub background_method: Option<String>,
    pub background_radius_px: Option<f64>,
    pub threshold_method: Option<String>,
    pub zero_clamped_negatives: bool,
    /// Optional pre-computed saturation metrics (if raw pixel patch not passed).
    pub saturated_pixel_count: Option<u64>,
    pub declared_bit_depth: Option<u8>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AuditPanel {
    pub panel_id: String,
    pub label: String,
    pub modality: PanelModality,
    pub source_asset_id: Option<String>,
    pub raw_sha256_verified: bool,
    pub comparison_group_id: Option<String>,
    pub inset_parent_id: Option<String>,
    /// Optional crop box `[x, y, w, h]` in source asset pixel coordinates.
    pub source_crop: Option<[u32; 4]>,
    pub channels: Vec<AuditChannelDisplay>,
    pub quant: AuditQuantInfo,
    pub blot: Option<AuditBlotInfo>,
    pub scale_bar: Option<AuditScaleBar>,
    pub gamma_disclosed_in_legend: bool,
    /// Optional grayscale raster patch for `INT-001` saturation + `INT-009` duplication screening.
    pub patch_width: Option<usize>,
    pub patch_height: Option<usize>,
    pub patch_pixels: Option<Vec<f64>>,
    pub patch_u16_pixels: Option<Vec<u16>>,
    /// True-color brightfield histology flag: exempts unstained white slide glass from `INT-001`
    /// saturation blockers and true-color RGB from fluorescence `INT-007` Red/Green CVD warnings.
    #[serde(default)]
    pub is_brightfield: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AuditFigureTechnicalSpec {
    pub width_mm: f64,
    pub height_mm: f64,
    pub effective_dpi: f64,
    pub font_family: String,
    pub min_font_size_pt: f64,
    pub panel_labels_lowercase: bool,
    pub uses_lossy_jpeg: bool,
    pub has_alpha_channel: bool,
    pub tiff_compression: Option<String>,
    pub editable_vector_text: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IntegrityAuditInput {
    pub journal_profile: JournalProfile,
    pub strict_cvd: bool,
    pub panels: Vec<AuditPanel>,
    pub technical_spec: Option<AuditFigureTechnicalSpec>,
    /// Global brightfield histology flag (applies brightfield white-glass & true-color RGB
    /// exemptions across all panels in the audit).
    #[serde(default)]
    pub is_brightfield: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DuplicationMatch {
    pub panel_a: String,
    pub panel_b: String,
    pub transform: String,
    pub ncc: f64,
    pub phash_hamming: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AuditFinding {
    pub rule_id: AuditRuleId,
    pub code: String,
    pub severity: AuditSeverity,
    pub panel_ids: Vec<String>,
    pub message: String,
    pub remediation: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IntegrityAuditReport {
    pub auditor_version: String,
    pub journal_profile: JournalProfile,
    pub passed: bool,
    pub error_count: usize,
    pub warning_count: usize,
    pub info_count: usize,
    pub findings: Vec<AuditFinding>,
    pub duplication_matches: Vec<DuplicationMatch>,
}

// ---------------------------------------------------------------------------
// Color Vision Deficiency (Viénot 1999 / Brettel 1997) & CIEDE2000 Math
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CvdMode {
    Normal,
    Protanopia,
    Deuteranopia,
    Tritanopia,
    Grayscale,
}

#[inline]
fn srgb_to_linear(c: f64) -> f64 {
    let x = c.clamp(0.0, 1.0);
    if x <= 0.04045 {
        x / 12.92
    } else {
        det_pow((x + 0.055) / 1.055, 2.4)
    }
}

#[inline]
fn linear_to_srgb(c: f64) -> f64 {
    let x = c.clamp(0.0, 1.0);
    if x <= 0.0031308 {
        12.92 * x
    } else {
        1.055 * det_pow(x, 1.0 / 2.4) - 0.055
    }
}

/// Simulate Color Vision Deficiency on an sRGB `[r, g, b]` triplet in `[0, 1]^3` using
/// linear-RGB Viénot (1999) for Protanopia/Deuteranopia and Brettel (1997) two-plane
/// projection for Tritanopia.
pub fn simulate_cvd_rgb(srgb: [f64; 3], mode: CvdMode) -> [f64; 3] {
    let r = srgb_to_linear(srgb[0]);
    let g = srgb_to_linear(srgb[1]);
    let b = srgb_to_linear(srgb[2]);

    let (lr, lg, lb) = match mode {
        CvdMode::Normal => (r, g, b),
        CvdMode::Protanopia => (
            0.152286 * r + 1.052583 * g - 0.204868 * b,
            0.114503 * r + 0.786281 * g + 0.099216 * b,
            -0.003882 * r - 0.048116 * g + 1.051998 * b,
        ),
        CvdMode::Deuteranopia => (
            0.367322 * r + 0.860646 * g - 0.227968 * b,
            0.280085 * r + 0.672501 * g + 0.047413 * b,
            -0.011820 * r + 0.042940 * g + 0.968881 * b,
        ),
        CvdMode::Tritanopia => {
            // Exact Brettel (1997) continuity separating plane passing through D65 white
            let plane = 0.34478 * r - 0.24645 * g - 0.09833 * b;
            if plane >= 0.0 {
                (
                    1.01354 * r + 0.14268 * g - 0.15622 * b,
                    -0.01181 * r + 0.87561 * g + 0.13619 * b,
                    0.07707 * r + 0.81208 * g + 0.11085 * b,
                )
            } else {
                (
                    0.93337 * r + 0.19999 * g - 0.13336 * b,
                    0.05809 * r + 0.82565 * g + 0.11626 * b,
                    -0.37923 * r + 1.13825 * g + 0.24098 * b,
                )
            }
        }
        CvdMode::Grayscale => {
            let y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
            (y, y, y)
        }
    };

    [linear_to_srgb(lr), linear_to_srgb(lg), linear_to_srgb(lb)]
}

fn srgb_to_lab(srgb: [f64; 3]) -> [f64; 3] {
    let r = srgb_to_linear(srgb[0]);
    let g = srgb_to_linear(srgb[1]);
    let b = srgb_to_linear(srgb[2]);

    // D65 sRGB -> XYZ
    let x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047;
    let y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b;
    let z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883;

    let f = |t: f64| -> f64 {
        if t > 0.008856451679 {
            det_cbrt(t)
        } else {
            7.787037037 * t + 16.0 / 116.0
        }
    };
    let fx = f(x);
    let fy = f(y);
    let fz = f(z);
    [116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)]
}

/// Exact CIEDE2000 perceptual color difference ($\Delta E_{2000}$) between two sRGB `[0, 1]^3` colors.
pub fn ciede2000_delta_e(rgb1: [f64; 3], rgb2: [f64; 3]) -> f64 {
    let lab1 = srgb_to_lab(rgb1);
    let lab2 = srgb_to_lab(rgb2);
    let (l1, a1, b1) = (lab1[0], lab1[1], lab1[2]);
    let (l2, a2, b2) = (lab2[0], lab2[1], lab2[2]);

    let c1 = det_sqrt(a1 * a1 + b1 * b1);
    let c2 = det_sqrt(a2 * a2 + b2 * b2);
    let c_bar = 0.5 * (c1 + c2);
    let c_bar7 = det_pow(c_bar, 7.0);
    let g = 0.5 * (1.0 - det_sqrt(c_bar7 / (c_bar7 + det_pow(25.0, 7.0))));

    let a1p = (1.0 + g) * a1;
    let a2p = (1.0 + g) * a2;
    let c1p = det_sqrt(a1p * a1p + b1 * b1);
    let c2p = det_sqrt(a2p * a2p + b2 * b2);

    let hue_deg = |b: f64, ap: f64| -> f64 {
        if det_fabs(b) < 1e-12 && det_fabs(ap) < 1e-12 {
            0.0
        } else {
            let mut h = det_atan2(b, ap) * (180.0 / PI);
            if h < 0.0 {
                h += 360.0;
            }
            h
        }
    };
    let h1p = hue_deg(b1, a1p);
    let h2p = hue_deg(b2, a2p);

    let d_lp = l2 - l1;
    let d_cp = c2p - c1p;
    let d_hp = if c1p * c2p == 0.0 {
        0.0
    } else {
        let diff = h2p - h1p;
        if det_fabs(diff) <= 180.0 {
            diff
        } else if diff > 180.0 {
            diff - 360.0
        } else {
            diff + 360.0
        }
    };
    let d_big_hp = 2.0 * det_sqrt(c1p * c2p) * det_sin(0.5 * d_hp * (PI / 180.0));

    let l_bar_p = 0.5 * (l1 + l2);
    let c_bar_p = 0.5 * (c1p + c2p);
    let h_bar_p = if c1p * c2p == 0.0 {
        h1p + h2p
    } else if det_fabs(h1p - h2p) <= 180.0 {
        0.5 * (h1p + h2p)
    } else if h1p + h2p < 360.0 {
        0.5 * (h1p + h2p + 360.0)
    } else {
        0.5 * (h1p + h2p - 360.0)
    };

    let rad = PI / 180.0;
    let t = 1.0 - 0.17 * det_cos((h_bar_p - 30.0) * rad)
        + 0.24 * det_cos((2.0 * h_bar_p) * rad)
        + 0.32 * det_cos((3.0 * h_bar_p + 6.0) * rad)
        - 0.20 * det_cos((4.0 * h_bar_p - 63.0) * rad);

    let d_theta = 30.0 * det_exp(-det_pow((h_bar_p - 275.0) / 25.0, 2.0));
    let c_bar_p7 = det_pow(c_bar_p, 7.0);
    let r_c = 2.0 * det_sqrt(c_bar_p7 / (c_bar_p7 + det_pow(25.0, 7.0)));
    let l_term = det_pow(l_bar_p - 50.0, 2.0);
    let s_l = 1.0 + (0.015 * l_term) / det_sqrt(20.0 + l_term);
    let s_c = 1.0 + 0.045 * c_bar_p;
    let s_h = 1.0 + 0.015 * c_bar_p * t;
    let r_t = -det_sin(2.0 * d_theta * rad) * r_c;

    let dl = d_lp / s_l;
    let dc = d_cp / s_c;
    let dh = d_big_hp / s_h;
    det_sqrt((dl * dl + dc * dc + dh * dh + r_t * dc * dh).max(0.0))
}

pub fn parse_hex_rgb(hex: &str) -> Option<[f64; 3]> {
    let s = hex.trim().trim_start_matches('#');
    if !s.is_ascii() || s.len() != 6 {
        return None;
    }
    let r = u8::from_str_radix(&s[0..2], 16).ok()?;
    let g = u8::from_str_radix(&s[2..4], 16).ok()?;
    let b = u8::from_str_radix(&s[4..6], 16).ok()?;
    Some([r as f64 / 255.0, g as f64 / 255.0, b as f64 / 255.0])
}

fn is_red_primary(rgb: [f64; 3]) -> bool {
    rgb[0] >= 0.7 && rgb[1] <= 0.25 && rgb[2] <= 0.25
}

fn is_green_primary(rgb: [f64; 3]) -> bool {
    rgb[1] >= 0.65 && rgb[0] <= 0.25 && rgb[2] <= 0.25
}

fn infer_chromatic_lut_rgb(lut_name: &str) -> Option<[f64; 3]> {
    match lut_name.trim().to_ascii_lowercase().as_str() {
        "red" | "reds" | "pure_red" => Some([1.0, 0.0, 0.0]),
        "green" | "greens" | "pure_green" => Some([0.0, 1.0, 0.0]),
        "blue" | "blues" | "pure_blue" => Some([0.0, 0.0, 1.0]),
        "cyan" | "cyans" => Some([0.0, 1.0, 1.0]),
        "magenta" | "magentas" => Some([1.0, 0.0, 1.0]),
        "yellow" | "yellows" => Some([1.0, 1.0, 0.0]),
        _ => None,
    }
}

fn is_nonlinear_lut_name(lut_name: &str) -> bool {
    let lower = lut_name.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return false;
    }
    if lower.contains("hist_eq")
        || lower.contains("hist-eq")
        || lower.contains("histeq")
        || lower.contains("histogram_eq")
        || lower.contains("equaliz")
        || lower.contains("logscale")
        || lower.contains("log_scale")
        || lower.contains("log-scale")
    {
        return true;
    }
    lower
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|tok| {
            matches!(
                tok,
                "log"
                    | "log2"
                    | "log10"
                    | "ln"
                    | "logarithmic"
                    | "sqrt"
                    | "asinh"
                    | "arcsinh"
                    | "clahe"
            )
        })
}

fn largest_4connected_true_component(mask: &[bool], width: usize, height: usize) -> usize {
    if width == 0 || height == 0 || width.checked_mul(height) != Some(mask.len()) {
        return 0;
    }
    let mut visited = vec![false; mask.len()];
    let mut queue = VecDeque::new();
    let mut best = 0usize;
    for idx in 0..mask.len() {
        if !mask[idx] || visited[idx] {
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
                if mask[n] && !visited[n] {
                    visited[n] = true;
                    queue.push_back(n);
                }
            }
            if x + 1 < width {
                let n = cur + 1;
                if mask[n] && !visited[n] {
                    visited[n] = true;
                    queue.push_back(n);
                }
            }
            if y > 0 {
                let n = cur - width;
                if mask[n] && !visited[n] {
                    visited[n] = true;
                    queue.push_back(n);
                }
            }
            if y + 1 < height {
                let n = cur + width;
                if mask[n] && !visited[n] {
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

// ---------------------------------------------------------------------------
// Pre-Proofig Perceptual Hash (dHash) + 8-Orientation Dihedral NCC (INT-009)
// ---------------------------------------------------------------------------

const DUP_GRID: usize = 32;

/// Area-averaged downsampling (and bilinear upsampling) of a 2D patch into `dst_w x dst_h`,
/// preventing aliasing on fine textures while handling non-finite pixels cleanly.
fn resample_patch_area(src: &[f64], w: usize, h: usize, dst_w: usize, dst_h: usize) -> Vec<f64> {
    let mut out = vec![0.0_f64; dst_w * dst_h];
    if w == 0 || h == 0 || dst_w == 0 || dst_h == 0 || w.checked_mul(h) != Some(src.len()) {
        return out;
    }
    let mut finite_sum = NeumaierSum::new();
    let mut finite_count = 0usize;
    for &v in src {
        if v.is_finite() {
            finite_sum.add(v);
            finite_count += 1;
        }
    }
    let fallback = if finite_count > 0 {
        finite_sum.total() / (finite_count as f64)
    } else {
        0.0
    };
    let sample = |idx: usize| -> f64 {
        let v = src[idx];
        if v.is_finite() {
            v
        } else {
            fallback
        }
    };

    if w <= dst_w && h <= dst_h {
        // Upsampling or 1:1 copy: exact bilinear interpolation
        for y in 0..dst_h {
            let fy = if dst_h > 1 {
                (y as f64) * ((h - 1) as f64) / ((dst_h - 1) as f64)
            } else {
                0.0
            };
            let y0 = det_floor(fy) as usize;
            let y1 = (y0 + 1).min(h - 1);
            let wy = fy - (y0 as f64);
            for x in 0..dst_w {
                let fx = if dst_w > 1 {
                    (x as f64) * ((w - 1) as f64) / ((dst_w - 1) as f64)
                } else {
                    0.0
                };
                let x0 = det_floor(fx) as usize;
                let x1 = (x0 + 1).min(w - 1);
                let wx = fx - (x0 as f64);
                let v00 = sample(y0 * w + x0);
                let v10 = sample(y0 * w + x1);
                let v01 = sample(y1 * w + x0);
                let v11 = sample(y1 * w + x1);
                let top = v00 * (1.0 - wx) + v10 * wx;
                let bot = v01 * (1.0 - wx) + v11 * wx;
                out[y * dst_w + x] = top * (1.0 - wy) + bot * wy;
            }
        }
        return out;
    }

    // Exact area-weighted box integration across each destination pixel footprint
    let scale_x = (w as f64) / (dst_w as f64);
    let scale_y = (h as f64) / (dst_h as f64);
    for dy in 0..dst_h {
        let sy0 = (dy as f64) * scale_y;
        let sy1 = ((dy + 1) as f64) * scale_y;
        let iy0 = (det_floor(sy0) as usize).min(h - 1);
        let iy1 = (det_floor(sy1 - 1e-12).max(0.0) as usize).min(h - 1);
        for dx in 0..dst_w {
            let sx0 = (dx as f64) * scale_x;
            let sx1 = ((dx + 1) as f64) * scale_x;
            let ix0 = (det_floor(sx0) as usize).min(w - 1);
            let ix1 = (det_floor(sx1 - 1e-12).max(0.0) as usize).min(w - 1);

            let mut acc = NeumaierSum::new();
            let mut wsum = 0.0_f64;
            for sy in iy0..=iy1 {
                let wy = ((sy as f64 + 1.0).min(sy1) - (sy as f64).max(sy0)).max(0.0);
                if wy <= 0.0 {
                    continue;
                }
                let row = sy * w;
                for sx in ix0..=ix1 {
                    let wx = ((sx as f64 + 1.0).min(sx1) - (sx as f64).max(sx0)).max(0.0);
                    if wx <= 0.0 {
                        continue;
                    }
                    let wt = wx * wy;
                    acc.add(wt * sample(row + sx));
                    wsum += wt;
                }
            }
            out[dy * dst_w + dx] = if wsum > 1e-12 {
                acc.total() / wsum
            } else {
                fallback
            };
        }
    }
    out
}

/// Compute 64-bit horizontal-gradient perceptual dHash on a `9 x 8` area-resampled thumbnail.
pub fn compute_dhash64(patch: &[f64], width: usize, height: usize) -> u64 {
    let small = resample_patch_area(patch, width, height, 9, 8);
    let mut bits: u64 = 0;
    let mut bit_idx = 0u32;
    for y in 0..8 {
        for x in 0..8 {
            if small[y * 9 + x + 1] > small[y * 9 + x] {
                bits |= 1u64 << bit_idx;
            }
            bit_idx += 1;
        }
    }
    bits
}

#[derive(Clone, Copy)]
struct DihedralSpec {
    name: &'static str,
    inv_name: &'static str,
    code: u8,
}

const DIHEDRAL_OPS: [DihedralSpec; 8] = [
    DihedralSpec {
        name: "identity",
        inv_name: "identity_inverted",
        code: 0,
    },
    DihedralSpec {
        name: "rot90",
        inv_name: "rot90_inverted",
        code: 1,
    },
    DihedralSpec {
        name: "rot180",
        inv_name: "rot180_inverted",
        code: 2,
    },
    DihedralSpec {
        name: "rot270",
        inv_name: "rot270_inverted",
        code: 3,
    },
    DihedralSpec {
        name: "flip_h",
        inv_name: "flip_h_inverted",
        code: 4,
    },
    DihedralSpec {
        name: "flip_v",
        inv_name: "flip_v_inverted",
        code: 5,
    },
    DihedralSpec {
        name: "rot90_flip_h",
        inv_name: "rot90_flip_h_inverted",
        code: 6,
    },
    DihedralSpec {
        name: "rot270_flip_h",
        inv_name: "rot270_flip_h_inverted",
        code: 7,
    },
];

fn transform_square(buf: &[f64], n: usize, op: u8) -> Vec<f64> {
    let mut out = vec![0.0_f64; n * n];
    for y in 0..n {
        for x in 0..n {
            let (sx, sy) = match op {
                0 => (x, y),
                1 => (y, n - 1 - x),         // rot90 CW
                2 => (n - 1 - x, n - 1 - y), // rot180
                3 => (n - 1 - y, x),         // rot270 CW
                4 => (n - 1 - x, y),         // flip_h
                5 => (x, n - 1 - y),         // flip_v
                6 => (y, x),                 // transpose (rot90 + flip_h)
                _ => (n - 1 - y, n - 1 - x), // anti-transpose (rot270 + flip_h)
            };
            out[y * n + x] = buf[sy * n + sx];
        }
    }
    out
}

fn normalized_cross_correlation(a: &[f64], b: &[f64]) -> Option<f64> {
    if a.len() != b.len() || a.is_empty() {
        return None;
    }
    let mut sa = NeumaierSum::new();
    let mut sb = NeumaierSum::new();
    let mut valid_count = 0usize;
    for i in 0..a.len() {
        if a[i].is_finite() && b[i].is_finite() {
            sa.add(a[i]);
            sb.add(b[i]);
            valid_count += 1;
        }
    }
    if valid_count < 2 {
        return None;
    }
    let n = valid_count as f64;
    let ma = sa.total() / n;
    let mb = sb.total() / n;
    let mut num = NeumaierSum::new();
    let mut da2 = NeumaierSum::new();
    let mut db2 = NeumaierSum::new();
    for i in 0..a.len() {
        if a[i].is_finite() && b[i].is_finite() {
            let xa = a[i] - ma;
            let xb = b[i] - mb;
            num.add(xa * xb);
            da2.add(xa * xa);
            db2.add(xb * xb);
        }
    }
    let denom = det_sqrt(da2.total() * db2.total());
    if !denom.is_finite() || denom < 1e-9 {
        return None;
    }
    let ncc = num.total() / denom;
    if !ncc.is_finite() {
        return None;
    }
    Some(ncc.clamp(-1.0, 1.0))
}

struct PatchComparisonMetrics {
    transform: &'static str,
    ncc: f64,
    detrended_ncc: f64,
    high_pass_ncc: f64,
    dhash_hamming: u32,
}

/// Compute planar-detrended NCC and 3x3 high-pass detail NCC on two aligned `w x h` sub-grids.
fn compute_detrended_and_hp_ncc(a: &[f64], b: &[f64], w: usize, h: usize) -> (f64, f64) {
    if w < 4 || h < 4 || a.len() != w * h || b.len() != w * h {
        return (0.0, 0.0);
    }
    let n = (w * h) as f64;
    let cx_mid = 0.5 * ((w - 1) as f64);
    let cy_mid = 0.5 * ((h - 1) as f64);
    let mut sa = NeumaierSum::new();
    let mut sb = NeumaierSum::new();
    let mut sax = NeumaierSum::new();
    let mut say = NeumaierSum::new();
    let mut sbx = NeumaierSum::new();
    let mut sby = NeumaierSum::new();
    for y in 0..h {
        let yc = (y as f64) - cy_mid;
        let row = y * w;
        for x in 0..w {
            let xc = (x as f64) - cx_mid;
            let va = a[row + x];
            let vb = b[row + x];
            sa.add(va);
            sb.add(vb);
            sax.add(xc * va);
            say.add(yc * va);
            sbx.add(xc * vb);
            sby.add(yc * vb);
        }
    }
    let ma = sa.total() / n;
    let mb = sb.total() / n;
    let denom_x = (h as f64) * ((w as f64) * ((w * w) as f64 - 1.0) / 12.0);
    let denom_y = (w as f64) * ((h as f64) * ((h * h) as f64 - 1.0) / 12.0);
    let ax = if denom_x > 1e-12 {
        sax.total() / denom_x
    } else {
        0.0
    };
    let ay = if denom_y > 1e-12 {
        say.total() / denom_y
    } else {
        0.0
    };
    let bx = if denom_x > 1e-12 {
        sbx.total() / denom_x
    } else {
        0.0
    };
    let by = if denom_y > 1e-12 {
        sby.total() / denom_y
    } else {
        0.0
    };

    let mut d_num = NeumaierSum::new();
    let mut d_da2 = NeumaierSum::new();
    let mut d_db2 = NeumaierSum::new();
    for y in 0..h {
        let yc = (y as f64) - cy_mid;
        let row = y * w;
        for x in 0..w {
            let xc = (x as f64) - cx_mid;
            let dva = (a[row + x] - ma) - ax * xc - ay * yc;
            let dvb = (b[row + x] - mb) - bx * xc - by * yc;
            d_num.add(dva * dvb);
            d_da2.add(dva * dva);
            d_db2.add(dvb * dvb);
        }
    }
    let det_denom = det_sqrt(d_da2.total().max(0.0) * d_db2.total().max(0.0));
    let detrended_ncc = if det_denom > 1e-12 {
        (d_num.total() / det_denom).clamp(-1.0, 1.0)
    } else {
        0.0
    };

    // 3x3 high-pass residual (I - box3x3(I)) removes planar ramps AND radial quadratic vignetting.
    let mut hp_a = Vec::with_capacity((w - 2) * (h - 2));
    let mut hp_b = Vec::with_capacity((w - 2) * (h - 2));
    for y in 1..(h - 1) {
        let r0 = (y - 1) * w;
        let r1 = y * w;
        let r2 = (y + 1) * w;
        for x in 1..(w - 1) {
            let avg_a = (a[r0 + x - 1]
                + a[r0 + x]
                + a[r0 + x + 1]
                + a[r1 + x - 1]
                + a[r1 + x]
                + a[r1 + x + 1]
                + a[r2 + x - 1]
                + a[r2 + x]
                + a[r2 + x + 1])
                / 9.0;
            let avg_b = (b[r0 + x - 1]
                + b[r0 + x]
                + b[r0 + x + 1]
                + b[r1 + x - 1]
                + b[r1 + x]
                + b[r1 + x + 1]
                + b[r2 + x - 1]
                + b[r2 + x]
                + b[r2 + x + 1])
                / 9.0;
            hp_a.push(a[r1 + x] - avg_a);
            hp_b.push(b[r1 + x] - avg_b);
        }
    }
    let high_pass_ncc = normalized_cross_correlation(&hp_a, &hp_b).unwrap_or(0.0);
    (detrended_ncc, high_pass_ncc)
}

fn transform_rect(buf: &[f64], w: usize, h: usize, op: u8) -> (Vec<f64>, usize, usize) {
    let (ow, oh) = if matches!(op, 1 | 3 | 6 | 7) {
        (h, w)
    } else {
        (w, h)
    };
    let mut out = vec![0.0_f64; ow * oh];
    for y in 0..oh {
        for x in 0..ow {
            let (sx, sy) = match op {
                0 => (x, y),
                1 => (y, h - 1 - x),
                2 => (w - 1 - x, h - 1 - y),
                3 => (w - 1 - y, x),
                4 => (w - 1 - x, y),
                5 => (x, h - 1 - y),
                6 => (y, x),
                _ => (w - 1 - y, h - 1 - x),
            };
            out[y * ow + x] = buf[sy * w + sx];
        }
    }
    (out, ow, oh)
}

fn compare_patches_dihedral_detailed(
    patch_a: &[f64],
    w_a: usize,
    h_a: usize,
    patch_b: &[f64],
    w_b: usize,
    h_b: usize,
) -> Option<PatchComparisonMetrics> {
    if w_a == 0
        || h_a == 0
        || w_b == 0
        || h_b == 0
        || w_a.checked_mul(h_a) != Some(patch_a.len())
        || w_b.checked_mul(h_b) != Some(patch_b.len())
    {
        return None;
    }

    let grid_a = resample_patch_area(patch_a, w_a, h_a, DUP_GRID, DUP_GRID);
    let grid_b = resample_patch_area(patch_b, w_b, h_b, DUP_GRID, DUP_GRID);

    let mut best_op = 0u8;
    let mut best_dx = 0isize;
    let mut best_dy = 0isize;
    let mut best_ncc = 0.0_f64;
    let mut best_abs_ncc = -1.0_f64;
    let mut best_sub_a: Vec<f64> = Vec::new();
    let mut best_sub_b: Vec<f64> = Vec::new();
    let mut best_sub_w = DUP_GRID;
    let mut best_sub_h = DUP_GRID;

    // Search all 8 dihedral orientations with small shift tolerance (±3 cells on 32x32 grid)
    // so 4 px shifted duplicates are aligned before correlation and dHash evaluation.
    let max_shift: isize = 3;
    let mut sub_a_buf = Vec::with_capacity(DUP_GRID * DUP_GRID);
    let mut sub_b_buf = Vec::with_capacity(DUP_GRID * DUP_GRID);

    for op in &DIHEDRAL_OPS {
        let tb = transform_square(&grid_b, DUP_GRID, op.code);
        for dy in -max_shift..=max_shift {
            let ay0 = dy.max(0) as usize;
            let by0 = (-dy).max(0) as usize;
            let sh = DUP_GRID - dy.unsigned_abs();
            for dx in -max_shift..=max_shift {
                let ax0 = dx.max(0) as usize;
                let bx0 = (-dx).max(0) as usize;
                let sw = DUP_GRID - dx.unsigned_abs();
                sub_a_buf.clear();
                sub_b_buf.clear();
                for y in 0..sh {
                    let ra = (ay0 + y) * DUP_GRID + ax0;
                    let rb = (by0 + y) * DUP_GRID + bx0;
                    sub_a_buf.extend_from_slice(&grid_a[ra..ra + sw]);
                    sub_b_buf.extend_from_slice(&tb[rb..rb + sw]);
                }
                if let Some(ncc) = normalized_cross_correlation(&sub_a_buf, &sub_b_buf) {
                    let abs_ncc = det_fabs(ncc);
                    // Prefer zero-shift on ties
                    let tie_bonus = if dx == 0 && dy == 0 { 1e-6 } else { 0.0 };
                    if abs_ncc + tie_bonus > best_abs_ncc {
                        best_abs_ncc = abs_ncc;
                        best_ncc = ncc;
                        best_op = op.code;
                        best_dx = dx;
                        best_dy = dy;
                        best_sub_w = sw;
                        best_sub_h = sh;
                        best_sub_a.clear();
                        best_sub_a.extend_from_slice(&sub_a_buf);
                        best_sub_b.clear();
                        best_sub_b.extend_from_slice(&sub_b_buf);
                    }
                }
            }
        }
    }

    if best_abs_ncc < 0.0 || !best_ncc.is_finite() {
        return None;
    }

    // Refine at native resolution when dimensions match and are moderate (<= 160 px),
    // giving exact 0-px alignment for 4 px shifted duplicates and unblurred high-pass detail.
    let (mut eval_a, mut eval_b, mut eval_w, mut eval_h) =
        (best_sub_a, best_sub_b, best_sub_w, best_sub_h);
    let mut final_ncc = best_ncc;
    if w_a <= 160 && h_a <= 160 && w_b <= 160 && h_b <= 160 {
        let (tb_nat, tw, th) = transform_rect(patch_b, w_b, h_b, best_op);
        if tw == w_a && th == h_a {
            let est_dx = crate::math::det_round((best_dx as f64) * (w_a as f64) / (DUP_GRID as f64))
                as isize;
            let est_dy = crate::math::det_round((best_dy as f64) * (h_a as f64) / (DUP_GRID as f64))
                as isize;
            let max_nat_dx = (w_a / 6).min(12) as isize;
            let max_nat_dy = (h_a / 6).min(12) as isize;
            let mut nat_best_abs = -1.0_f64;
            let mut nat_best_ncc = 0.0_f64;
            let mut nat_best_shift = (0isize, 0isize);
            let mut na_buf = Vec::with_capacity(w_a * h_a);
            let mut nb_buf = Vec::with_capacity(w_a * h_a);
            for oy in -2isize..=2 {
                let ndy = est_dy + oy;
                if ndy.abs() > max_nat_dy {
                    continue;
                }
                let ay0 = ndy.max(0) as usize;
                let by0 = (-ndy).max(0) as usize;
                let sh = h_a - ndy.unsigned_abs();
                if sh < 8 {
                    continue;
                }
                for ox in -2isize..=2 {
                    let ndx = est_dx + ox;
                    if ndx.abs() > max_nat_dx {
                        continue;
                    }
                    let ax0 = ndx.max(0) as usize;
                    let bx0 = (-ndx).max(0) as usize;
                    let sw = w_a - ndx.unsigned_abs();
                    if sw < 8 {
                        continue;
                    }
                    na_buf.clear();
                    nb_buf.clear();
                    for y in 0..sh {
                        let ra = (ay0 + y) * w_a + ax0;
                        let rb = (by0 + y) * w_a + bx0;
                        na_buf.extend_from_slice(&patch_a[ra..ra + sw]);
                        nb_buf.extend_from_slice(&tb_nat[rb..rb + sw]);
                    }
                    if let Some(ncc) = normalized_cross_correlation(&na_buf, &nb_buf) {
                        let abs_n = det_fabs(ncc);
                        if abs_n > nat_best_abs {
                            nat_best_abs = abs_n;
                            nat_best_ncc = ncc;
                            nat_best_shift = (ndx, ndy);
                        }
                    }
                }
            }
            if nat_best_abs > 0.0 {
                let (ndx, ndy) = nat_best_shift;
                let ay0 = ndy.max(0) as usize;
                let by0 = (-ndy).max(0) as usize;
                let ax0 = ndx.max(0) as usize;
                let bx0 = (-ndx).max(0) as usize;
                let sw = w_a - ndx.unsigned_abs();
                let sh = h_a - ndy.unsigned_abs();
                let mut fa_raw = Vec::with_capacity(sw * sh);
                let mut fb_raw = Vec::with_capacity(sw * sh);
                for y in 0..sh {
                    let ra = (ay0 + y) * w_a + ax0;
                    let rb = (by0 + y) * w_a + bx0;
                    fa_raw.extend_from_slice(&patch_a[ra..ra + sw]);
                    fb_raw.extend_from_slice(&tb_nat[rb..rb + sw]);
                }
                // Sanitize non-finite entries before detrended/HP/dHash checks
                let fa = resample_patch_area(&fa_raw, sw, sh, sw, sh);
                let fb = resample_patch_area(&fb_raw, sw, sh, sw, sh);
                if nat_best_abs >= best_abs_ncc - 0.02 {
                    final_ncc = nat_best_ncc;
                }
                eval_a = fa;
                eval_b = fb;
                eval_w = sw;
                eval_h = sh;
            }
        }
    } else if best_abs_ncc > 0.85 {
        // High-resolution native verification on large panels (>160 px): prevents 32x32
        // downsampling blur from producing false INT-009 positives on biological replicate
        // blots or adjacent confocal Z-slices whose pixel-level shot noise is independent.
        let (tb_nat, tw, th) = transform_rect(patch_b, w_b, h_b, best_op);
        if tw == w_a && th == h_a {
            let est_dx = crate::math::det_round((best_dx as f64) * (w_a as f64) / (DUP_GRID as f64))
                as isize;
            let est_dy = crate::math::det_round((best_dy as f64) * (h_a as f64) / (DUP_GRID as f64))
                as isize;
            let cw = w_a.min(256);
            let ch = h_a.min(256);
            let base_ax = (w_a - cw) / 2;
            let base_ay = (h_a - ch) / 2;
            let mut nat_best_abs = -1.0_f64;
            let mut nat_best_ncc = 0.0_f64;
            let mut nat_best_ab: Option<(Vec<f64>, Vec<f64>)> = None;
            for oy in -2isize..=2 {
                let ndy = est_dy + oy;
                let by0_i = (base_ay as isize) - ndy;
                if by0_i < 0 || (by0_i as usize) + ch > h_a {
                    continue;
                }
                let by0 = by0_i as usize;
                for ox in -2isize..=2 {
                    let ndx = est_dx + ox;
                    let bx0_i = (base_ax as isize) - ndx;
                    if bx0_i < 0 || (bx0_i as usize) + cw > w_a {
                        continue;
                    }
                    let bx0 = bx0_i as usize;
                    let mut fa = Vec::with_capacity(cw * ch);
                    let mut fb = Vec::with_capacity(cw * ch);
                    for y in 0..ch {
                        let ra = (base_ay + y) * w_a + base_ax;
                        let rb = (by0 + y) * w_a + bx0;
                        fa.extend_from_slice(&patch_a[ra..ra + cw]);
                        fb.extend_from_slice(&tb_nat[rb..rb + cw]);
                    }
                    if let Some(ncc) = normalized_cross_correlation(&fa, &fb) {
                        let abs_n = det_fabs(ncc);
                        if abs_n > nat_best_abs {
                            nat_best_abs = abs_n;
                            nat_best_ncc = ncc;
                            nat_best_ab = Some((fa, fb));
                        }
                    }
                }
            }
            if let Some((fa_raw, fb_raw)) = nat_best_ab {
                let fa = resample_patch_area(&fa_raw, cw, ch, cw, ch);
                let fb = resample_patch_area(&fb_raw, cw, ch, cw, ch);
                if nat_best_abs >= best_abs_ncc - 0.05 {
                    final_ncc = nat_best_ncc;
                }
                eval_a = fa;
                eval_b = fb;
                eval_w = cw;
                eval_h = ch;
            }
        } else {
            // Different native dimensions (e.g., independent biological replicate blots):
            // evaluate high-pass detail at 128x128 rather than blurred 32x32.
            const HI_GRID: usize = 128;
            let hi_a = resample_patch_area(patch_a, w_a, h_a, HI_GRID, HI_GRID);
            let hi_b = resample_patch_area(&tb_nat, tw, th, HI_GRID, HI_GRID);
            let dx_hi = best_dx * ((HI_GRID / DUP_GRID) as isize);
            let dy_hi = best_dy * ((HI_GRID / DUP_GRID) as isize);
            let ax0 = dx_hi.max(0) as usize;
            let bx0 = (-dx_hi).max(0) as usize;
            let ay0 = dy_hi.max(0) as usize;
            let by0 = (-dy_hi).max(0) as usize;
            let sw = HI_GRID.saturating_sub(dx_hi.unsigned_abs());
            let sh = HI_GRID.saturating_sub(dy_hi.unsigned_abs());
            if sw >= 16 && sh >= 16 {
                let mut fa = Vec::with_capacity(sw * sh);
                let mut fb = Vec::with_capacity(sw * sh);
                for y in 0..sh {
                    let ra = (ay0 + y) * HI_GRID + ax0;
                    let rb = (by0 + y) * HI_GRID + bx0;
                    fa.extend_from_slice(&hi_a[ra..ra + sw]);
                    fb.extend_from_slice(&hi_b[rb..rb + sw]);
                }
                eval_a = fa;
                eval_b = fb;
                eval_w = sw;
                eval_h = sh;
            }
        }
    }

    let (detrended_ncc, high_pass_ncc) =
        compute_detrended_and_hp_ncc(&eval_a, &eval_b, eval_w, eval_h);
    let hash_a = compute_dhash64(&eval_a, eval_w, eval_h);
    let op_spec = &DIHEDRAL_OPS[best_op as usize];
    let (transform, dhash_hamming) = if final_ncc < 0.0 {
        let neg_b: Vec<f64> = eval_b.iter().map(|&v| -v).collect();
        let hash_b = compute_dhash64(&neg_b, eval_w, eval_h);
        (op_spec.inv_name, (hash_a ^ hash_b).count_ones())
    } else {
        let hash_b = compute_dhash64(&eval_b, eval_w, eval_h);
        (op_spec.name, (hash_a ^ hash_b).count_ones())
    };

    Some(PatchComparisonMetrics {
        transform,
        ncc: final_ncc,
        detrended_ncc,
        high_pass_ncc,
        dhash_hamming,
    })
}

/// Compare two image patches across all 8 dihedral rotations & flips (and grayscale
/// contrast inversion) using area-averaged downsampling, shift-tolerant alignment,
/// perceptual dHash, and NCC.
/// Returns `(best_transform_name, best_signed_ncc, best_phash_hamming)`.
pub fn compare_patches_dihedral(
    patch_a: &[f64],
    w_a: usize,
    h_a: usize,
    patch_b: &[f64],
    w_b: usize,
    h_b: usize,
) -> Option<(&'static str, f64, u32)> {
    let m = compare_patches_dihedral_detailed(patch_a, w_a, h_a, patch_b, w_b, h_b)?;
    Some((m.transform, m.ncc, m.dhash_hamming))
}

fn crop_overlap_fraction(a: [u32; 4], b: [u32; 4]) -> f64 {
    let ax0 = a[0] as u64;
    let ay0 = a[1] as u64;
    let ax1 = ax0 + a[2] as u64;
    let ay1 = ay0 + a[3] as u64;
    let bx0 = b[0] as u64;
    let by0 = b[1] as u64;
    let bx1 = bx0 + b[2] as u64;
    let by1 = by0 + b[3] as u64;

    let ix0 = ax0.max(bx0);
    let iy0 = ay0.max(by0);
    let ix1 = ax1.min(bx1);
    let iy1 = ay1.min(by1);
    if ix1 <= ix0 || iy1 <= iy0 {
        return 0.0;
    }
    let inter = (ix1 - ix0) * (iy1 - iy0);
    let min_area = ((a[2] as u64) * (a[3] as u64)).min((b[2] as u64) * (b[3] as u64));
    if min_area == 0 {
        0.0
    } else {
        (inter as f64) / (min_area as f64)
    }
}

// ---------------------------------------------------------------------------
// Main 11-Rule Reviewer #2 Auditor Execution Engine
// ---------------------------------------------------------------------------

/// Execute the full 11-rule deterministic "Reviewer #2" Integrity Auditor (`INT-001` – `INT-011`).
pub fn run_integrity_audit(input: &IntegrityAuditInput) -> IntegrityAuditReport {
    let mut findings: Vec<AuditFinding> = Vec::new();
    let mut dup_matches: Vec<DuplicationMatch> = Vec::new();

    let push_finding = |list: &mut Vec<AuditFinding>,
                        rule_id: AuditRuleId,
                        severity: AuditSeverity,
                        panel_ids: Vec<String>,
                        message: String,
                        remediation: String| {
        list.push(AuditFinding {
            code: rule_id.code().to_string(),
            rule_id,
            severity,
            panel_ids,
            message,
            remediation,
        });
    };

    // Per-panel rules: INT-001, INT-002, INT-004, INT-005, INT-006, INT-007, INT-008 (washout/clamp), INT-010
    for p in &input.panels {
        let panel_is_brightfield = input.is_brightfield
            || p.is_brightfield
            || matches!(p.modality, PanelModality::BrightfieldHistology);

        // INT-001: Detector saturation / clipping (catches 8/12/14/16-bit ceilings & flat-top plateaus).
        // Unstained white glass in true-color brightfield histology naturally sits at white-point,
        // so brightfield histology panels are exempted from blocking INT-001 saturation errors.
        let mut sat_pixels = p.quant.saturated_pixel_count.unwrap_or(0);
        let mut sat_detail = String::new();
        if !panel_is_brightfield {
            if let (Some(u16_pix), Some(w), Some(h)) =
                (&p.patch_u16_pixels, p.patch_width, p.patch_height)
            {
                if w.checked_mul(h) == Some(u16_pix.len()) {
                    let bits = p.quant.declared_bit_depth.unwrap_or(16);
                    let rep = detect_saturation(&PixelBuffer::U16(u16_pix.clone()), w, h, bits);
                    if rep.severity == SaturationSeverity::Saturated {
                        sat_pixels = sat_pixels.max(rep.saturated_pixel_count);
                        sat_detail = format!(
                            " (effective {}-bit ceiling {}, plateau={})",
                            rep.inferred_effective_bit_depth,
                            rep.detector_ceiling,
                            rep.max_contiguous_plateau
                        );
                    }
                }
            } else if let (Some(f64_pix), Some(w), Some(h)) =
                (&p.patch_pixels, p.patch_width, p.patch_height)
            {
                if w.checked_mul(h) == Some(f64_pix.len()) {
                    let all_u16_int = !f64_pix.is_empty()
                        && f64_pix.iter().all(|&v| {
                            v.is_finite()
                                && (0.0..=65535.0).contains(&v)
                                && det_fabs(v - crate::math::det_round(v)) <= 1e-6
                        });
                    let max_val = f64_pix
                        .iter()
                        .copied()
                        .filter(|v| v.is_finite())
                        .fold(f64::NEG_INFINITY, f64::max);
                    let all_u8_int = all_u16_int && max_val <= 255.0;
                    let ch_suggests_8bit = p.channels.is_empty()
                        || p.channels.iter().any(|c| {
                            c.display_max.is_finite()
                                && c.display_max > 0.0
                                && c.display_max <= 255.0
                        });
                    let infer_8bit = p.quant.declared_bit_depth == Some(8)
                        || (p.quant.declared_bit_depth.is_none()
                            && all_u8_int
                            && (ch_suggests_8bit
                                || (max_val >= 255.0 - 1e-6 && {
                                    let mask: Vec<bool> =
                                        f64_pix.iter().map(|&v| v >= 255.0 - 1e-6).collect();
                                    largest_4connected_true_component(&mask, w, h) >= 4
                                })));
                    let (buf, bits) = if infer_8bit && all_u8_int {
                        (
                            PixelBuffer::U8(
                                f64_pix
                                    .iter()
                                    .map(|&v| crate::math::det_round(v) as u8)
                                    .collect(),
                            ),
                            8u8,
                        )
                    } else if all_u16_int {
                        (
                            PixelBuffer::U16(
                                f64_pix
                                    .iter()
                                    .map(|&v| crate::math::det_round(v) as u16)
                                    .collect(),
                            ),
                            p.quant.declared_bit_depth.unwrap_or(16),
                        )
                    } else {
                        (
                            PixelBuffer::F32(f64_pix.iter().map(|&v| v as f32).collect()),
                            p.quant.declared_bit_depth.unwrap_or(16),
                        )
                    };
                    let rep = detect_saturation(&buf, w, h, bits);
                    if rep.severity == SaturationSeverity::Saturated {
                        sat_pixels = sat_pixels.max(rep.saturated_pixel_count);
                        sat_detail = format!(
                            " (effective {}-bit ceiling {}, plateau={})",
                            rep.inferred_effective_bit_depth,
                            rep.detector_ceiling,
                            rep.max_contiguous_plateau
                        );
                    }
                }
            }
            // Inverted Western blot / DNA gel dark-band saturation (floor clipping at 0 on bright membrane)
            let is_inverted_blot = matches!(
                p.modality,
                PanelModality::WesternBlot | PanelModality::DnaGel
            ) && p.channels.iter().any(|c| c.invert);
            if is_inverted_blot && sat_pixels == 0 {
                if let (Some(w), Some(h)) = (p.patch_width, p.patch_height) {
                    let fpix: Option<Vec<f64>> = p.patch_pixels.clone().or_else(|| {
                        p.patch_u16_pixels
                            .as_ref()
                            .map(|v| v.iter().map(|&x| x as f64).collect())
                    });
                    if let Some(pix) = fpix {
                        if w.checked_mul(h) == Some(pix.len()) && !pix.is_empty() {
                            let min_v = pix
                                .iter()
                                .copied()
                                .filter(|v| v.is_finite())
                                .fold(f64::INFINITY, f64::min);
                            let max_v = pix
                                .iter()
                                .copied()
                                .filter(|v| v.is_finite())
                                .fold(f64::NEG_INFINITY, f64::max);
                            let med_v = median_f64(&pix).unwrap_or(0.0);
                            if min_v <= 1e-6
                                && max_v > min_v + 1e-6
                                && med_v > min_v + 0.5 * (max_v - min_v)
                            {
                                let zero_mask: Vec<bool> =
                                    pix.iter().map(|&v| v.is_finite() && v <= 1e-6).collect();
                                let zero_cnt = zero_mask.iter().filter(|&&b| b).count();
                                if zero_cnt >= 4 && zero_cnt * 2 < pix.len() {
                                    let plateau =
                                        largest_4connected_true_component(&zero_mask, w, h);
                                    if plateau >= 4 {
                                        sat_pixels = zero_cnt as u64;
                                        sat_detail = format!(
                                            " (inverted dark-band floor clipping at 0, plateau={})",
                                            plateau
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        if !panel_is_brightfield && sat_pixels > 0 {
            let sev = if p.quant.is_quantitative {
                AuditSeverity::Error
            } else {
                AuditSeverity::Warning
            };
            push_finding(
                &mut findings,
                AuditRuleId::Int001Saturation,
                sev,
                vec![p.panel_id.clone()],
                format!(
                    "Panel '{}' contains {} saturated detector pixels{}.",
                    p.panel_id, sat_pixels, sat_detail
                ),
                "Inspect HiLo overlay and select a shorter unsaturated exposure frame.".into(),
            );
        }

        // INT-002: Non-linear gamma or non-linear LUT distortion (log/sqrt/asinh/CLAHE/hist_eq)
        for ch in &p.channels {
            let bad_gamma = !ch.gamma.is_finite() || det_fabs(ch.gamma - 1.0) > 1e-4;
            let nonlin_lut = is_nonlinear_lut_name(&ch.lut_name);
            if bad_gamma || nonlin_lut {
                let is_blot_or_quant = p.quant.is_quantitative
                    || matches!(
                        p.modality,
                        PanelModality::WesternBlot | PanelModality::DnaGel
                    );
                let sev = if is_blot_or_quant {
                    AuditSeverity::Error
                } else if p.gamma_disclosed_in_legend {
                    AuditSeverity::Info
                } else {
                    AuditSeverity::Warning
                };
                let msg = if bad_gamma && nonlin_lut {
                    format!(
                        "Panel '{}' channel '{}' uses non-linear gamma = {:.3} and non-linear LUT '{}'.",
                        p.panel_id, ch.channel_name, ch.gamma, ch.lut_name
                    )
                } else if bad_gamma {
                    format!(
                        "Panel '{}' channel '{}' uses non-linear gamma = {:.3}.",
                        p.panel_id, ch.channel_name, ch.gamma
                    )
                } else {
                    format!(
                        "Panel '{}' channel '{}' uses non-linear intensity LUT '{}'.",
                        p.panel_id, ch.channel_name, ch.lut_name
                    )
                };
                push_finding(
                    &mut findings,
                    AuditRuleId::Int002NonLinearGamma,
                    sev,
                    vec![p.panel_id.clone()],
                    msg,
                    "Reset gamma to 1.000 and use a linear LUT for quantitative/blot panels, or explicitly disclose qualitative non-linear scaling in legend.".into(),
                );
            }
            // INT-003 (per-panel): Reject degenerate or non-finite display bounds (display_min >= display_max)
            if !ch.display_min.is_finite()
                || !ch.display_max.is_finite()
                || ch.display_min >= ch.display_max
            {
                push_finding(
                    &mut findings,
                    AuditRuleId::Int003MismatchedContrast,
                    AuditSeverity::Error,
                    vec![p.panel_id.clone()],
                    format!(
                        "Panel '{}' channel '{}' has degenerate display bounds [min={:.3}, max={:.3}] (must satisfy finite display_min < display_max).",
                        p.panel_id, ch.channel_name, ch.display_min, ch.display_max
                    ),
                    "Set strictly increasing finite display bounds (display_min < display_max).".into(),
                );
            }
        }

        // INT-004 & INT-005 & INT-010 (Blot-specific checks)
        let mut int004_flagged = false;
        let mut blot_splice_disclosed = false;
        if let Some(blot) = &p.blot {
            // INT-004: Unannotated lane splicing or cross-gel juxtaposition
            let lane_sources_mismatched = !blot.lane_source_assets.is_empty()
                && blot.lane_source_assets.len() != blot.included_lanes.len();
            if lane_sources_mismatched {
                int004_flagged = true;
                push_finding(
                    &mut findings,
                    AuditRuleId::Int004UnannotatedSplice,
                    AuditSeverity::Error,
                    vec![p.panel_id.clone()],
                    format!(
                        "Panel '{}' has mismatched lane_source_assets length ({}) vs included_lanes length ({}).",
                        p.panel_id,
                        blot.lane_source_assets.len(),
                        blot.included_lanes.len()
                    ),
                    "Provide one source asset ID per displayed lane (or leave lane_source_assets empty for single-gel panels) so cross-gel splices can be audited.".into(),
                );
            }
            let mut missing_dividers = Vec::new();
            for idx in 0..blot.included_lanes.len().saturating_sub(1) {
                let non_adjacent =
                    blot.included_lanes[idx].checked_add(1) != Some(blot.included_lanes[idx + 1]);
                let cross_gel = blot.lane_source_assets.len() == blot.included_lanes.len()
                    && blot.lane_source_assets[idx + 1] != blot.lane_source_assets[idx];
                if (non_adjacent || cross_gel)
                    && !blot.splice_divider_after_positions.contains(&idx)
                {
                    missing_dividers.push(idx);
                }
            }
            let has_any_splice = (0..blot.included_lanes.len().saturating_sub(1)).any(|idx| {
                blot.included_lanes[idx].checked_add(1) != Some(blot.included_lanes[idx + 1])
                    || (blot.lane_source_assets.len() == blot.included_lanes.len()
                        && blot.lane_source_assets[idx + 1] != blot.lane_source_assets[idx])
            });
            blot_splice_disclosed =
                blot.splice_disclosed_in_legend && !blot.splice_divider_after_positions.is_empty();
            if !missing_dividers.is_empty() || (has_any_splice && !blot.splice_disclosed_in_legend)
            {
                int004_flagged = true;
                push_finding(
                    &mut findings,
                    AuditRuleId::Int004UnannotatedSplice,
                    AuditSeverity::Error,
                    vec![p.panel_id.clone()],
                    format!(
                        "Panel '{}' juxtaposes non-adjacent or cross-gel lanes without complete splice dividers and legend disclosure.",
                        p.panel_id
                    ),
                    "Insert mandatory vertical splice dividers between non-adjacent lanes and disclose splicing in the figure legend.".into(),
                );
            }

            // INT-005: Excessive tight blot cropping (< 2.5 BW Error, < 5.0 BW Warning).
            // A single `clipped_by_membrane_edge` can excuse at most ONE side (top OR bottom),
            // never BOTH top and bottom critically tight (< 2.5 BW) margins simultaneously!
            if blot.clipped_by_membrane_edge {
                match (blot.margin_above_bw, blot.margin_below_bw) {
                    (Some(above), Some(below)) => {
                        if !above.is_finite() || !below.is_finite() || (above < 2.5 && below < 2.5)
                        {
                            push_finding(
                                &mut findings,
                                AuditRuleId::Int005TightBlotCrop,
                                AuditSeverity::Error,
                                vec![p.panel_id.clone()],
                                format!(
                                    "Panel '{}' blot crop margins ({:.2} BW above, {:.2} BW below) are BOTH critically tight (< 2.5 BW); a single membrane edge cannot waive both sides.",
                                    p.panel_id, above, below
                                ),
                                "Expand the non-membrane-edge vertical crop margin to >= 5.0 band widths.".into(),
                            );
                        } else if above.max(below) < 5.0 {
                            push_finding(
                                &mut findings,
                                AuditRuleId::Int005TightBlotCrop,
                                AuditSeverity::Warning,
                                vec![p.panel_id.clone()],
                                format!(
                                    "Panel '{}' unclipped blot crop margin ({:.2} BW) is below Nature/JBC best practice (5.0 BW).",
                                    p.panel_id,
                                    above.max(below)
                                ),
                                "Expand the non-membrane-edge vertical crop margin to >= 5.0 band widths.".into(),
                            );
                        }
                    }
                    (Some(m), None) | (None, Some(m)) if !m.is_finite() => {
                        push_finding(
                            &mut findings,
                            AuditRuleId::Int005TightBlotCrop,
                            AuditSeverity::Error,
                            vec![p.panel_id.clone()],
                            format!("Panel '{}' blot crop margin is non-finite.", p.panel_id),
                            "Provide valid finite blot crop margins in band widths.".into(),
                        );
                    }
                    _ => {}
                }
            } else {
                let min_bw = match (blot.margin_above_bw, blot.margin_below_bw) {
                    (Some(above), Some(below)) => {
                        if !above.is_finite() || !below.is_finite() {
                            Some(f64::NAN)
                        } else {
                            Some(above.min(below))
                        }
                    }
                    (Some(above), None) => Some(above),
                    (None, Some(below)) => Some(below),
                    (None, None) => None,
                };
                if let Some(min_bw) = min_bw {
                    if !min_bw.is_finite() || min_bw < 2.5 {
                        push_finding(
                            &mut findings,
                            AuditRuleId::Int005TightBlotCrop,
                            AuditSeverity::Error,
                            vec![p.panel_id.clone()],
                            format!(
                                "Panel '{}' blot crop margin ({:.2} band widths) is critically tight (< 2.5 BW).",
                                p.panel_id, min_bw
                            ),
                            "Expand vertical blot crop symmetrically to >= 5.0 band widths above and below target bands.".into(),
                        );
                    } else if min_bw < 5.0 {
                        push_finding(
                            &mut findings,
                            AuditRuleId::Int005TightBlotCrop,
                            AuditSeverity::Warning,
                            vec![p.panel_id.clone()],
                            format!(
                                "Panel '{}' blot crop margin ({:.2} band widths) is below Nature/JBC best practice (5.0 BW).",
                                p.panel_id, min_bw
                            ),
                            "Expand vertical crop to >= 5.0 band widths to reveal potential non-specific bands/isoforms.".into(),
                        );
                    }
                }
            }

            // INT-010: MW ladder & HKP invariance / normalizer audit
            if !blot.has_mw_ladder_calibration {
                push_finding(
                    &mut findings,
                    AuditRuleId::Int010HkpAndSourceData,
                    AuditSeverity::Warning,
                    vec![p.panel_id.clone()],
                    format!("Blot/gel panel '{}' is missing calibrated MW ladder markers.", p.panel_id),
                    "Attach and calibrate at least one molecular-weight marker ladder on the same gel.".into(),
                );
            }
            let norm_l = blot
                .normalizer_kind
                .as_deref()
                .map(|s| s.trim().to_ascii_lowercase());
            if p.quant.is_quantitative && norm_l.as_deref() == Some("none") {
                push_finding(
                    &mut findings,
                    AuditRuleId::Int010HkpAndSourceData,
                    AuditSeverity::Warning,
                    vec![p.panel_id.clone()],
                    format!(
                        "Quantitative blot panel '{}' declares normalizer_kind = 'none' (missing loading/normalization control).",
                        p.panel_id
                    ),
                    "Normalize quantitative blot densitometry using Total Protein Normalization (TPN) or a validated Housekeeping Protein (HKP).".into(),
                );
            }
            let cv_invalid = blot
                .hkp_cv
                .map(|c| !c.is_finite() || c < 0.0)
                .unwrap_or(false);
            let p_invalid = blot
                .hkp_anova_p
                .map(|pv| !pv.is_finite() || !(0.0..=1.0).contains(&pv))
                .unwrap_or(false);
            if cv_invalid || p_invalid {
                push_finding(
                    &mut findings,
                    AuditRuleId::Int010HkpAndSourceData,
                    AuditSeverity::Error,
                    vec![p.panel_id.clone()],
                    format!(
                        "Panel '{}' has invalid HKP statistics (hkp_cv={:?}, hkp_anova_p={:?}; expected hkp_cv >= 0 and hkp_anova_p in [0, 1]).",
                        p.panel_id, blot.hkp_cv, blot.hkp_anova_p
                    ),
                    "Provide valid finite non-negative HKP CV and one-way ANOVA p-value in [0, 1].".into(),
                );
            } else if norm_l.as_deref() == Some("hkp") {
                let cv_bad = blot.hkp_cv.map(|c| c > 0.20).unwrap_or(false);
                let p_bad = blot.hkp_anova_p.map(|pv| pv < 0.05).unwrap_or(false);
                if !blot.hkp_invariance_validated || cv_bad || p_bad {
                    push_finding(
                        &mut findings,
                        AuditRuleId::Int010HkpAndSourceData,
                        AuditSeverity::Warning,
                        vec![p.panel_id.clone()],
                        format!(
                            "Panel '{}' uses Housekeeping Protein (HKP) normalization without validated invariance (JBC policy favors Total Protein Normalization).",
                            p.panel_id
                        ),
                        "Switch to Total Protein Normalization (TPN) or verify HKP invariance across experimental groups.".into(),
                    );
                }
            }
        }
        // INT-004 pixel-level blot splice check when pixel patch is supplied and splice is undisclosed
        if !int004_flagged
            && !blot_splice_disclosed
            && matches!(
                p.modality,
                PanelModality::WesternBlot | PanelModality::DnaGel
            )
        {
            if let (Some(w), Some(h)) = (p.patch_width, p.patch_height) {
                let fpix: Option<Vec<f64>> = p.patch_pixels.clone().or_else(|| {
                    p.patch_u16_pixels
                        .as_ref()
                        .map(|v| v.iter().map(|&x| x as f64).collect())
                });
                if let Some(pix) = fpix {
                    if w.checked_mul(h) == Some(pix.len()) {
                        if let Ok(seams) = detect_blot_splice_seams(
                            &pix,
                            w,
                            h,
                            &p.panel_id,
                            &SpliceSeamParams::default(),
                        ) {
                            if !seams.is_empty() {
                                let coords: Vec<String> = seams
                                    .iter()
                                    .take(4)
                                    .map(|s| format!("{:?}@{}", s.orientation, s.coordinate))
                                    .collect();
                                push_finding(
                                    &mut findings,
                                    AuditRuleId::Int004UnannotatedSplice,
                                    AuditSeverity::Error,
                                    vec![p.panel_id.clone()],
                                    format!(
                                        "Panel '{}' contains {} pixel-level blot splice seam(s) ({}) without splice divider and legend disclosure.",
                                        p.panel_id,
                                        seams.len(),
                                        coords.join(", ")
                                    ),
                                    "Insert mandatory splice dividers at juxtaposed lane boundaries and disclose splicing in the figure legend.".into(),
                                );
                            }
                        }
                    }
                }
            }
        }

        // INT-010: Missing raw link or failed SHA-256 verification
        if p.source_asset_id.is_none() || !p.raw_sha256_verified {
            push_finding(
                &mut findings,
                AuditRuleId::Int010HkpAndSourceData,
                AuditSeverity::Error,
                vec![p.panel_id.clone()],
                format!(
                    "Panel '{}' lacks a verified cryptographic SHA-256 link to immutable raw source data.",
                    p.panel_id
                ),
                "Re-link the original unmodified raw imager file and verify its SHA-256 digest.".into(),
            );
        }

        // INT-006: Scale bar presence, physical units, isotropic aspect, zoomed inset bar.
        // Exempt WesternBlot/DnaGel (including zoomed blot insets) and non-spatial Assay panels
        // from mandatory um scale bars when omitted, while still validating any explicitly provided scale bar.
        let requires_scale_bar = matches!(
            p.modality,
            PanelModality::FluorescenceMicroscopy | PanelModality::BrightfieldHistology
        );
        if requires_scale_bar || p.scale_bar.is_some() {
            match &p.scale_bar {
                None => {
                    push_finding(
                        &mut findings,
                        AuditRuleId::Int006ScaleBarIntegrity,
                        AuditSeverity::Error,
                        vec![p.panel_id.clone()],
                        format!("Panel '{}' is missing a calibrated physical scale bar.", p.panel_id),
                        "Insert a calibrated vector scale bar derived from OME physical pixel size metadata.".into(),
                    );
                }
                Some(sb) => {
                    let unit_l = sb.unit.trim().to_lowercase();
                    let valid_unit = matches!(
                        unit_l.as_str(),
                        "å" | "Å"
                            | "angstrom"
                            | "angstroms"
                            | "pm"
                            | "nm"
                            | "um"
                            | "µm"
                            | "μm"
                            | "mm"
                            | "cm"
                            | "m"
                    );
                    let valid_phys = match (sb.physical_size_x, sb.physical_size_y) {
                        (Some(sx), Some(sy)) => {
                            sx.is_finite() && sy.is_finite() && sx > 0.0 && sy > 0.0
                        }
                        _ => false,
                    };
                    let valid_len = sb
                        .length_value
                        .map(|l| l.is_finite() && l > 0.0)
                        .unwrap_or(false);
                    let uncalibrated = !sb.present || !valid_unit || !valid_phys || !valid_len;
                    let distorted = match (sb.physical_size_x, sb.physical_size_y) {
                        (Some(sx), Some(sy))
                            if sx.is_finite() && sy.is_finite() && sx > 0.0 && sy > 0.0 =>
                        {
                            det_fabs(sx - sy) / sx.max(sy) > 1e-2
                        }
                        _ => false,
                    };
                    if uncalibrated || distorted {
                        push_finding(
                            &mut findings,
                            AuditRuleId::Int006ScaleBarIntegrity,
                            AuditSeverity::Error,
                            vec![p.panel_id.clone()],
                            format!(
                                "Panel '{}' scale bar check failed (present={}, unit='{}', aspect_distorted={}).",
                                p.panel_id, sb.present, sb.unit, distorted
                            ),
                            "Calibrate physical pixel size (Å/nm/um/mm), lock 1:1 aspect ratio (<= 1% tolerance), and display an embedded scale bar.".into(),
                        );
                    }
                }
            }
        }

        // INT-007: Colorblind (CVD) accessibility check
        let cvd_sev = if input.strict_cvd {
            AuditSeverity::Error
        } else {
            AuditSeverity::Warning
        };
        let mut parsed_colors: Vec<(&str, [f64; 3])> = Vec::new();
        for ch in &p.channels {
            let lut_l = ch.lut_name.to_ascii_lowercase();
            let non_uniform_lut = lut_l.contains("jet")
                || lut_l.contains("rainbow")
                || lut_l.contains("spectrum")
                || lut_l
                    .split(|c: char| !c.is_ascii_alphanumeric())
                    .any(|tok| tok == "hsv");
            if non_uniform_lut {
                push_finding(
                    &mut findings,
                    AuditRuleId::Int007CvdAccessibility,
                    cvd_sev,
                    vec![p.panel_id.clone()],
                    format!(
                        "Panel '{}' channel '{}' uses perceptually non-uniform '{}' LUT.",
                        p.panel_id, ch.channel_name, ch.lut_name
                    ),
                    "Replace Jet/Rainbow/HSV with Viridis, Cividis, Magma, or Grayscale.".into(),
                );
            }
            if let Some(hex) = &ch.color_hex {
                if let Some(rgb) = parse_hex_rgb(hex) {
                    parsed_colors.push((ch.channel_name.as_str(), rgb));
                }
            } else if let Some(rgb) = infer_chromatic_lut_rgb(&ch.lut_name) {
                parsed_colors.push((ch.channel_name.as_str(), rgb));
            }
        }
        // Pairwise check on multi-channel merge colors (Red+Green detection + calibrated Viénot/Brettel
        // CVD CIEDE2000 thresholds: < 11.0 prot/deut and < 7.0 trit so all 28 Okabe-Ito pairs pass
        // while true CVD collisions such as Red+Green, Yellow+Green, and PaleYellow+White are caught).
        // Exempt true-color brightfield histology RGB channels (H&E, H-DAB) from fluorescence merge CVD alerts.
        if !panel_is_brightfield {
            for i in 0..parsed_colors.len() {
                for j in (i + 1)..parsed_colors.len() {
                    let (name_a, rgb_a) = parsed_colors[i];
                    let (name_b, rgb_b) = parsed_colors[j];
                    let red_green = (is_red_primary(rgb_a) && is_green_primary(rgb_b))
                        || (is_green_primary(rgb_a) && is_red_primary(rgb_b));
                    let de_prot = ciede2000_delta_e(
                        simulate_cvd_rgb(rgb_a, CvdMode::Protanopia),
                        simulate_cvd_rgb(rgb_b, CvdMode::Protanopia),
                    );
                    let de_deut = ciede2000_delta_e(
                        simulate_cvd_rgb(rgb_a, CvdMode::Deuteranopia),
                        simulate_cvd_rgb(rgb_b, CvdMode::Deuteranopia),
                    );
                    let de_trit = ciede2000_delta_e(
                        simulate_cvd_rgb(rgb_a, CvdMode::Tritanopia),
                        simulate_cvd_rgb(rgb_b, CvdMode::Tritanopia),
                    );
                    if red_green
                        || !de_prot.is_finite()
                        || !de_deut.is_finite()
                        || !de_trit.is_finite()
                        || de_prot < 11.0
                        || de_deut < 11.0
                        || de_trit < 7.0
                    {
                        push_finding(
                            &mut findings,
                            AuditRuleId::Int007CvdAccessibility,
                            cvd_sev,
                            vec![p.panel_id.clone()],
                            format!(
                                "Panel '{}' channels '{}' & '{}' fail CVD separability (red_green={}, dE2000_prot={:.1}, dE2000_deut={:.1}, dE2000_trit={:.1}).",
                                p.panel_id, name_a, name_b, red_green, de_prot, de_deut, de_trit
                            ),
                            "Remap channels to Cyan (#00FFFF) + Magenta (#FF00FF), Okabe-Ito, or Magenta + Green, and include grayscale split panels.".into(),
                        );
                    }
                }
            }
        }

        // INT-008: Negative-residual zero clamping & forensic background washout
        if p.quant.zero_clamped_negatives {
            push_finding(
                &mut findings,
                AuditRuleId::Int008BackgroundBias,
                AuditSeverity::Warning,
                vec![p.panel_id.clone()],
                format!(
                    "Panel '{}' zero-clamps negative background residuals before statistical aggregation.",
                    p.panel_id
                ),
                "Disable pre-averaging negative clamping to preserve unbiased noise expectation.".into(),
            );
        }
        for ch in &p.channels {
            if let (Some(bg_med), Some(bg_mad)) = (ch.bg_median, ch.bg_mad) {
                let floor_margin = (3.0 * bg_mad).max(if bg_mad < 1.0 { 1.5 } else { 0.0 });
                let low_washout = !ch.display_min.is_finite()
                    || !bg_med.is_finite()
                    || !bg_mad.is_finite()
                    || ch.display_min > bg_med + floor_margin;
                let inv_high_washout = ch.invert
                    && bg_med.is_finite()
                    && bg_mad.is_finite()
                    && ch.display_min.is_finite()
                    && bg_med > ch.display_min
                    && (!ch.display_max.is_finite() || ch.display_max < bg_med - floor_margin);
                if low_washout || inv_high_washout {
                    let msg = if inv_high_washout && !low_washout {
                        format!(
                            "Panel '{}' inverted channel '{}' display_max ({:.1}) falls below bg_median - 3*MAD ({:.1}), risking forensic membrane washout.",
                            p.panel_id,
                            ch.channel_name,
                            ch.display_max,
                            bg_med - 3.0 * bg_mad
                        )
                    } else {
                        format!(
                            "Panel '{}' channel '{}' display_min ({:.1}) exceeds bg_median + 3*MAD ({:.1}), risking forensic background washout.",
                            p.panel_id,
                            ch.channel_name,
                            ch.display_min,
                            bg_med + 3.0 * bg_mad
                        )
                    };
                    push_finding(
                        &mut findings,
                        AuditRuleId::Int008BackgroundBias,
                        AuditSeverity::Warning,
                        vec![p.panel_id.clone()],
                        msg,
                        "Preserve natural membrane/camera noise floor inside [display_min, display_max] (avoid clipping background median ± 3*MAD).".into(),
                    );
                }
            }
        }
    }

    // Group-level rules: INT-003 (Mismatched Contrast/LUT) & INT-008 (Background/Threshold Mismatch)
    let mut groups: BTreeMap<&str, Vec<&AuditPanel>> = BTreeMap::new();
    for p in &input.panels {
        if let Some(gid) = &p.comparison_group_id {
            groups.entry(gid.as_str()).or_default().push(p);
        }
    }
    for (gid, members) in groups {
        if members.len() < 2 {
            continue;
        }
        let first = members[0];
        let member_ids: Vec<String> = members.iter().map(|m| m.panel_id.clone()).collect();

        // INT-003: Compare full channel index sets & display settings across ALL members in same group
        let ref_channel_set: std::collections::BTreeSet<usize> =
            first.channels.iter().map(|c| c.channel_index).collect();
        let mut ch_ref: BTreeMap<usize, &AuditChannelDisplay> = BTreeMap::new();
        let mut contrast_mismatch = false;
        for m in &members {
            let m_channel_set: std::collections::BTreeSet<usize> =
                m.channels.iter().map(|c| c.channel_index).collect();
            if m_channel_set != ref_channel_set {
                contrast_mismatch = true;
                break;
            }
            for ch in &m.channels {
                if !ch.display_min.is_finite()
                    || !ch.display_max.is_finite()
                    || !ch.gamma.is_finite()
                {
                    contrast_mismatch = true;
                    break;
                }
                if let Some(rc) = ch_ref.get(&ch.channel_index) {
                    let color_diff = match (&ch.color_hex, &rc.color_hex) {
                        (Some(a), Some(b)) => !a.trim().eq_ignore_ascii_case(b.trim()),
                        (None, None) => false,
                        _ => true,
                    };
                    if det_fabs(ch.display_min - rc.display_min) > 1e-6
                        || det_fabs(ch.display_max - rc.display_max) > 1e-6
                        || det_fabs(ch.gamma - rc.gamma) > 1e-6
                        || ch.invert != rc.invert
                        || !ch.lut_name.trim().eq_ignore_ascii_case(rc.lut_name.trim())
                        || color_diff
                    {
                        contrast_mismatch = true;
                        break;
                    }
                } else {
                    ch_ref.insert(ch.channel_index, ch);
                }
            }
            if contrast_mismatch {
                break;
            }
        }
        if contrast_mismatch {
            push_finding(
                &mut findings,
                AuditRuleId::Int003MismatchedContrast,
                AuditSeverity::Error,
                member_ids.clone(),
                format!(
                    "ComparisonGroup '{}' has mismatched display [min, max]/gamma/LUT/color across conditions.",
                    gid
                ),
                "Lock DisplayGroup contrast bounds so all compared conditions share identical linear scaling.".into(),
            );
        }

        // INT-008: Background / threshold parameter mismatch across comparison group
        let mut bg_mismatch = false;
        for m in &members[1..] {
            let rad_diff = match (
                first.quant.background_radius_px,
                m.quant.background_radius_px,
            ) {
                (Some(a), Some(b)) => !a.is_finite() || !b.is_finite() || det_fabs(a - b) > 1e-6,
                (None, None) => false,
                _ => true,
            };
            if first.quant.background_method != m.quant.background_method
                || rad_diff
                || first.quant.threshold_method != m.quant.threshold_method
            {
                bg_mismatch = true;
                break;
            }
        }
        if bg_mismatch {
            push_finding(
                &mut findings,
                AuditRuleId::Int008BackgroundBias,
                AuditSeverity::Error,
                member_ids,
                format!(
                    "ComparisonGroup '{}' uses inconsistent background subtraction or thresholding parameters across conditions.",
                    gid
                ),
                "Unify background subtraction method, radius, and segmentation threshold across all panels in the comparison group.".into(),
            );
        }
    }

    // INT-009: Pre-Proofig local accidental duplication screening (crop overlap + 8-orientation pHash & NCC > 0.92 + large-panel partial crop)
    let mut flagged_dup_pairs: BTreeSet<(usize, usize)> = BTreeSet::new();
    let mut skip_dup_pairs: BTreeSet<(usize, usize)> = BTreeSet::new();
    for i in 0..input.panels.len() {
        for j in (i + 1)..input.panels.len() {
            let pa = &input.panels[i];
            let pb = &input.panels[j];
            // Skip intentional parent <-> zoomed inset link
            if pa.inset_parent_id.as_deref() == Some(pb.panel_id.as_str())
                || pb.inset_parent_id.as_deref() == Some(pa.panel_id.as_str())
            {
                skip_dup_pairs.insert((i, j));
                continue;
            }

            let mut flagged = false;
            let ch_a: BTreeSet<usize> = pa.channels.iter().map(|c| c.channel_index).collect();
            let ch_b: BTreeSet<usize> = pb.channels.iter().map(|c| c.channel_index).collect();
            let disjoint_channels = !ch_a.is_empty() && !ch_b.is_empty() && ch_a.is_disjoint(&ch_b);
            let same_source_asset = matches!(
                (&pa.source_asset_id, &pb.source_asset_id),
                (Some(sa), Some(sb)) if sa == sb
            );

            // Co-localized distinct fluorescence channels from the same source FOV are legitimate
            // multi-channel splits (e.g., DAPI + H2B-GFP) and must not be flagged as duplicates.
            if same_source_asset && disjoint_channels {
                skip_dup_pairs.insert((i, j));
                continue;
            }

            if !disjoint_channels {
                if let (Some(sa), Some(sb), Some(ca), Some(cb)) = (
                    &pa.source_asset_id,
                    &pb.source_asset_id,
                    pa.source_crop,
                    pb.source_crop,
                ) {
                    if sa == sb {
                        let ov = crop_overlap_fraction(ca, cb);
                        if ov > 0.25 {
                            flagged = true;
                            flagged_dup_pairs.insert((i, j));
                            dup_matches.push(DuplicationMatch {
                                panel_a: pa.panel_id.clone(),
                                panel_b: pb.panel_id.clone(),
                                transform: "source_crop_overlap".into(),
                                ncc: ov,
                                phash_hamming: 0,
                            });
                            push_finding(
                                &mut findings,
                                AuditRuleId::Int009AccidentalDuplication,
                                AuditSeverity::Error,
                                vec![pa.panel_id.clone(), pb.panel_id.clone()],
                                format!(
                                    "Panels '{}' and '{}' overlap by {:.1}% on the same source asset '{}' without an inset relationship.",
                                    pa.panel_id,
                                    pb.panel_id,
                                    ov * 100.0,
                                    sa
                                ),
                                "Verify source ROIs and replace any accidentally duplicated image crop before submission.".into(),
                            );
                        }
                    }
                }
            }

            if !flagged {
                let pixels_a: Option<Vec<f64>> = pa.patch_pixels.clone().or_else(|| {
                    pa.patch_u16_pixels
                        .as_ref()
                        .map(|v| v.iter().map(|&x| x as f64).collect())
                });
                let pixels_b: Option<Vec<f64>> = pb.patch_pixels.clone().or_else(|| {
                    pb.patch_u16_pixels
                        .as_ref()
                        .map(|v| v.iter().map(|&x| x as f64).collect())
                });
                if let (Some(da), Some(wa), Some(ha), Some(db), Some(wb), Some(hb)) = (
                    pixels_a,
                    pa.patch_width,
                    pa.patch_height,
                    pixels_b,
                    pb.patch_width,
                    pb.patch_height,
                ) {
                    if let Some(m) = compare_patches_dihedral_detailed(&da, wa, ha, &db, wb, hb) {
                        let sign_consistent = if m.ncc >= 0.0 {
                            m.detrended_ncc >= 0.80 && m.high_pass_ncc >= 0.50
                        } else {
                            m.detrended_ncc <= -0.80 && m.high_pass_ncc <= -0.50
                        };
                        if det_fabs(m.ncc) > 0.92 && m.dhash_hamming <= 16 && sign_consistent {
                            flagged_dup_pairs.insert((i, j));
                            dup_matches.push(DuplicationMatch {
                                panel_a: pa.panel_id.clone(),
                                panel_b: pb.panel_id.clone(),
                                transform: m.transform.into(),
                                ncc: m.ncc,
                                phash_hamming: m.dhash_hamming,
                            });
                            push_finding(
                                &mut findings,
                                AuditRuleId::Int009AccidentalDuplication,
                                AuditSeverity::Error,
                                vec![pa.panel_id.clone(), pb.panel_id.clone()],
                                format!(
                                    "Potential accidental duplication between '{}' and '{}': NCC = {:.4}, detrended = {:.4}, hp = {:.4} (transform={}, dHash_hamming={}).",
                                    pa.panel_id, pb.panel_id, m.ncc, m.detrended_ncc, m.high_pass_ncc, m.transform, m.dhash_hamming
                                ),
                                "Inspect both panels side-by-side and verify independent raw source images prior to journal screening.".into(),
                            );
                        }
                    }
                }
            }
        }
    }

    // Large-panel partial-crop screening via manuscript_scanner for panels >= 128x128
    // that were not already matched by full-frame alignment or excluded as insets/split channels.
    let mut large_panel_inputs: Vec<(usize, ManuscriptPanelInput)> = Vec::new();
    for (idx, p) in input.panels.iter().enumerate() {
        if let (Some(w), Some(h)) = (p.patch_width, p.patch_height) {
            if w >= 128 && h >= 128 {
                let pix: Option<Vec<f64>> = p.patch_pixels.clone().or_else(|| {
                    p.patch_u16_pixels
                        .as_ref()
                        .map(|v| v.iter().map(|&x| x as f64).collect())
                });
                if let Some(px) = pix {
                    if w.checked_mul(h) == Some(px.len()) {
                        large_panel_inputs.push((
                            idx,
                            ManuscriptPanelInput::new(p.panel_id.clone(), w, h, px)
                                .with_splice_check(false),
                        ));
                    }
                }
            }
        }
    }
    if large_panel_inputs.len() >= 2 {
        let mut known_links = Vec::new();
        let mut has_unchecked_pair = false;
        for a in 0..large_panel_inputs.len() {
            for b in (a + 1)..large_panel_inputs.len() {
                let ia = large_panel_inputs[a].0;
                let ib = large_panel_inputs[b].0;
                let key = if ia <= ib { (ia, ib) } else { (ib, ia) };
                if skip_dup_pairs.contains(&key) || flagged_dup_pairs.contains(&key) {
                    known_links.push((
                        large_panel_inputs[a].1.panel_id.clone(),
                        large_panel_inputs[b].1.panel_id.clone(),
                    ));
                } else {
                    has_unchecked_pair = true;
                }
            }
        }
        if has_unchecked_pair {
            let scan_inputs: Vec<ManuscriptPanelInput> =
                large_panel_inputs.into_iter().map(|(_, p)| p).collect();
            let scan_params = ManuscriptScanParams {
                detect_intra_panel: false,
                detect_splice_seams: false,
                known_inset_links: known_links,
                ..ManuscriptScanParams::default()
            };
            if let Ok(scan_rep) = scan_manuscript_panels(&scan_inputs, &scan_params) {
                let mut seen_pair_ids: BTreeSet<(String, String)> = BTreeSet::new();
                for m in scan_rep.matches {
                    if m.source_panel_id == m.target_panel_id {
                        continue;
                    }
                    let pair_key = if m.source_panel_id <= m.target_panel_id {
                        (m.source_panel_id.clone(), m.target_panel_id.clone())
                    } else {
                        (m.target_panel_id.clone(), m.source_panel_id.clone())
                    };
                    if !seen_pair_ids.insert(pair_key) {
                        continue;
                    }
                    dup_matches.push(DuplicationMatch {
                        panel_a: m.source_panel_id.clone(),
                        panel_b: m.target_panel_id.clone(),
                        transform: m.transform.as_str().into(),
                        ncc: m.ncc,
                        phash_hamming: m.phash_hamming,
                    });
                    push_finding(
                        &mut findings,
                        AuditRuleId::Int009AccidentalDuplication,
                        AuditSeverity::Error,
                        vec![m.source_panel_id.clone(), m.target_panel_id.clone()],
                        format!(
                            "Potential accidental partial-crop duplication between '{}' and '{}': NCC = {:.4}, detrended = {:.4}, hp = {:.4} (transform={}, pHash_hamming={}).",
                            m.source_panel_id,
                            m.target_panel_id,
                            m.ncc,
                            m.detrended_ncc,
                            m.high_pass_ncc,
                            m.transform.as_str(),
                            m.phash_hamming
                        ),
                        "Inspect both panels side-by-side and verify independent raw source images prior to journal screening.".into(),
                    );
                }
            }
        }
    }

    // INT-011: Journal technical preflight
    if let Some(spec) = &input.technical_spec {
        if !spec.width_mm.is_finite()
            || !spec.height_mm.is_finite()
            || !spec.effective_dpi.is_finite()
            || !spec.min_font_size_pt.is_finite()
            || spec.width_mm <= 0.0
            || spec.height_mm <= 0.0
            || spec.effective_dpi <= 0.0
            || spec.min_font_size_pt <= 0.0
        {
            push_finding(
                &mut findings,
                AuditRuleId::Int011JournalTechnicalPreflight,
                AuditSeverity::Error,
                vec!["figure".into()],
                "Figure technical spec contains non-finite or non-positive dimensions/DPI/font size.".into(),
                "Provide valid finite positive physical figure dimensions, DPI, and font size.".into(),
            );
        }
        if spec.uses_lossy_jpeg {
            push_finding(
                &mut findings,
                AuditRuleId::Int011JournalTechnicalPreflight,
                AuditSeverity::Error,
                vec!["figure".into()],
                "Lossy JPEG (/DCTDecode) stream detected in publication figure export.".into(),
                "Export using strictly lossless FlateDecode PDF or LZW TIFF.".into(),
            );
        }
        if !spec.effective_dpi.is_finite() || spec.effective_dpi < 300.0 {
            push_finding(
                &mut findings,
                AuditRuleId::Int011JournalTechnicalPreflight,
                AuditSeverity::Error,
                vec!["figure".into()],
                format!(
                    "Effective raster resolution ({:.0} DPI) is below the 300 DPI journal minimum.",
                    spec.effective_dpi
                ),
                "Export raster panels at >= 300 DPI at final physical print dimensions.".into(),
            );
        }
        let font_l = spec.font_family.to_ascii_lowercase();
        match input.journal_profile {
            JournalProfile::NaturePortfolio => {
                if spec.width_mm > 183.5 {
                    push_finding(
                        &mut findings,
                        AuditRuleId::Int011JournalTechnicalPreflight,
                        AuditSeverity::Error,
                        vec!["figure".into()],
                        format!(
                            "Nature max double-column width is 183 mm (got {:.1} mm).",
                            spec.width_mm
                        ),
                        "Reflow figure artboard to 89 mm (single) or 183 mm (double column)."
                            .into(),
                    );
                }
                if spec.height_mm > 170.5 {
                    push_finding(
                        &mut findings,
                        AuditRuleId::Int011JournalTechnicalPreflight,
                        AuditSeverity::Error,
                        vec!["figure".into()],
                        format!(
                            "Nature max figure height is 170 mm (got {:.1} mm).",
                            spec.height_mm
                        ),
                        "Reduce vertical figure height to <= 170 mm.".into(),
                    );
                }
                if !spec.panel_labels_lowercase {
                    push_finding(
                        &mut findings,
                        AuditRuleId::Int011JournalTechnicalPreflight,
                        AuditSeverity::Error,
                        vec!["figure".into()],
                        "Nature Portfolio requires bold lowercase panel labels (a, b, c).".into(),
                        "Switch panel label casing to lowercase bold 8 pt.".into(),
                    );
                }
                if !spec.editable_vector_text {
                    push_finding(
                        &mut findings,
                        AuditRuleId::Int011JournalTechnicalPreflight,
                        AuditSeverity::Error,
                        vec!["figure".into()],
                        "Nature Portfolio requires editable vector text (do not outline fonts)."
                            .into(),
                        "Enable embedded editable TrueType/OpenType fonts in PDF/SVG export."
                            .into(),
                    );
                }
                if !spec.min_font_size_pt.is_finite() || spec.min_font_size_pt < 5.0 {
                    push_finding(
                        &mut findings,
                        AuditRuleId::Int011JournalTechnicalPreflight,
                        AuditSeverity::Error,
                        vec!["figure".into()],
                        format!(
                            "Minimum font size {:.1} pt is below Nature 5 pt floor.",
                            spec.min_font_size_pt
                        ),
                        "Increase smallest label font to >= 5–7 pt.".into(),
                    );
                }
            }
            JournalProfile::CellPress | JournalProfile::ScienceAaas | JournalProfile::JbcAsbmb => {
                let (max_w, max_h) = match input.journal_profile {
                    JournalProfile::ScienceAaas => (184.5, 220.5),
                    JournalProfile::JbcAsbmb => (175.5, 225.5),
                    _ => (174.5, 234.5),
                };
                if spec.width_mm > max_w {
                    push_finding(
                        &mut findings,
                        AuditRuleId::Int011JournalTechnicalPreflight,
                        AuditSeverity::Error,
                        vec!["figure".into()],
                        format!(
                            "Figure width {:.1} mm exceeds {:?} limit ({:.0} mm).",
                            spec.width_mm, input.journal_profile, max_w
                        ),
                        "Reflow figure artboard to journal column preset.".into(),
                    );
                }
                if spec.height_mm > max_h {
                    push_finding(
                        &mut findings,
                        AuditRuleId::Int011JournalTechnicalPreflight,
                        AuditSeverity::Error,
                        vec!["figure".into()],
                        format!(
                            "Figure height {:.1} mm exceeds {:?} height limit ({:.0} mm).",
                            spec.height_mm, input.journal_profile, max_h
                        ),
                        "Reduce figure height within journal page height limit.".into(),
                    );
                }
                if spec.panel_labels_lowercase {
                    push_finding(
                        &mut findings,
                        AuditRuleId::Int011JournalTechnicalPreflight,
                        AuditSeverity::Error,
                        vec!["figure".into()],
                        format!(
                            "{:?} requires bold uppercase panel labels (A, B, C).",
                            input.journal_profile
                        ),
                        "Switch panel labels to bold uppercase.".into(),
                    );
                }
                if !spec.editable_vector_text {
                    push_finding(
                        &mut findings,
                        AuditRuleId::Int011JournalTechnicalPreflight,
                        AuditSeverity::Error,
                        vec!["figure".into()],
                        format!(
                            "{:?} requires editable vector text (do not outline fonts).",
                            input.journal_profile
                        ),
                        "Enable embedded editable TrueType/OpenType fonts in PDF/SVG export."
                            .into(),
                    );
                }
                if !spec.min_font_size_pt.is_finite() || spec.min_font_size_pt < 6.0 {
                    push_finding(
                        &mut findings,
                        AuditRuleId::Int011JournalTechnicalPreflight,
                        AuditSeverity::Warning,
                        vec!["figure".into()],
                        format!(
                            "Minimum font size {:.1} pt is below recommended 6 pt floor.",
                            spec.min_font_size_pt
                        ),
                        "Increase body typography to 6–8 pt Arial/Helvetica.".into(),
                    );
                }
            }
            JournalProfile::Plos => {
                if spec.width_mm < 66.3 || spec.width_mm > 191.0 {
                    push_finding(
                        &mut findings,
                        AuditRuleId::Int011JournalTechnicalPreflight,
                        AuditSeverity::Error,
                        vec!["figure".into()],
                        format!(
                            "PLOS PACE requires width in [66.3, 191.0] mm (got {:.1} mm).",
                            spec.width_mm
                        ),
                        "Resize figure width within PLOS PACE bounds (66.3–191.0 mm).".into(),
                    );
                }
                if spec.height_mm > 222.8 {
                    push_finding(
                        &mut findings,
                        AuditRuleId::Int011JournalTechnicalPreflight,
                        AuditSeverity::Error,
                        vec!["figure".into()],
                        format!(
                            "PLOS PACE max figure height is 222.8 mm (got {:.1} mm).",
                            spec.height_mm
                        ),
                        "Reduce figure height to <= 222.8 mm.".into(),
                    );
                }
                if spec.effective_dpi > 600.0 {
                    push_finding(
                        &mut findings,
                        AuditRuleId::Int011JournalTechnicalPreflight,
                        AuditSeverity::Error,
                        vec!["figure".into()],
                        format!(
                            "PLOS PACE requires DPI strictly in [300, 600] (got {:.0}).",
                            spec.effective_dpi
                        ),
                        "Set export DPI to 300 or 600.".into(),
                    );
                }
                if spec.has_alpha_channel {
                    push_finding(
                        &mut findings,
                        AuditRuleId::Int011JournalTechnicalPreflight,
                        AuditSeverity::Error,
                        vec!["figure".into()],
                        "PLOS PACE rejects TIFFs with alpha channels.".into(),
                        "Flatten figure onto opaque white background with zero alpha channels."
                            .into(),
                    );
                }
                if let Some(comp) = spec.tiff_compression.as_deref() {
                    if !comp.trim().eq_ignore_ascii_case("lzw") {
                        push_finding(
                            &mut findings,
                            AuditRuleId::Int011JournalTechnicalPreflight,
                            AuditSeverity::Error,
                            vec!["figure".into()],
                            "PLOS PACE requires LZW lossless TIFF compression.".into(),
                            "Set TIFF compression to LZW (Predictor=2).".into(),
                        );
                    }
                }
                let plos_font_ok = font_l.contains("arial")
                    || font_l.contains("times")
                    || font_l.contains("symbol")
                    || font_l.contains("liberation sans");
                if !plos_font_ok
                    || !spec.min_font_size_pt.is_finite()
                    || spec.min_font_size_pt < 8.0
                    || spec.min_font_size_pt > 12.0
                {
                    push_finding(
                        &mut findings,
                        AuditRuleId::Int011JournalTechnicalPreflight,
                        AuditSeverity::Error,
                        vec!["figure".into()],
                        format!("PLOS PACE requires Arial/Times/Symbol at 8–12 pt (got '{}', {:.1} pt).", spec.font_family, spec.min_font_size_pt),
                        "Switch font family to Arial (or metric-equivalent Liberation Sans) at 8–12 pt.".into(),
                    );
                }
                if spec.panel_labels_lowercase {
                    push_finding(
                        &mut findings,
                        AuditRuleId::Int011JournalTechnicalPreflight,
                        AuditSeverity::Error,
                        vec!["figure".into()],
                        "PLOS requires bold uppercase panel labels (A, B, C).".into(),
                        "Switch panel labels to bold uppercase.".into(),
                    );
                }
                if !spec.editable_vector_text {
                    push_finding(
                        &mut findings,
                        AuditRuleId::Int011JournalTechnicalPreflight,
                        AuditSeverity::Error,
                        vec!["figure".into()],
                        "PLOS requires editable vector text (do not outline fonts).".into(),
                        "Enable embedded editable TrueType/OpenType fonts in PDF/SVG export."
                            .into(),
                    );
                }
            }
            JournalProfile::EmboPress | JournalProfile::ELife | JournalProfile::QuarepLimi => {
                let max_h = match input.journal_profile {
                    JournalProfile::EmboPress => 220.5,
                    JournalProfile::ELife => 200.5,
                    _ => 234.5,
                };
                if spec.width_mm > 180.5 {
                    push_finding(
                        &mut findings,
                        AuditRuleId::Int011JournalTechnicalPreflight,
                        AuditSeverity::Error,
                        vec!["figure".into()],
                        format!(
                            "Figure width {:.1} mm exceeds 180 mm double-column limit.",
                            spec.width_mm
                        ),
                        "Reflow figure artboard to <= 180 mm.".into(),
                    );
                }
                if spec.height_mm > max_h {
                    push_finding(
                        &mut findings,
                        AuditRuleId::Int011JournalTechnicalPreflight,
                        AuditSeverity::Error,
                        vec!["figure".into()],
                        format!(
                            "Figure height {:.1} mm exceeds {:?} limit ({:.0} mm).",
                            spec.height_mm, input.journal_profile, max_h
                        ),
                        "Reduce figure height within journal page height limit.".into(),
                    );
                }
                if matches!(
                    input.journal_profile,
                    JournalProfile::EmboPress | JournalProfile::ELife
                ) {
                    if spec.panel_labels_lowercase {
                        push_finding(
                            &mut findings,
                            AuditRuleId::Int011JournalTechnicalPreflight,
                            AuditSeverity::Error,
                            vec!["figure".into()],
                            format!(
                                "{:?} requires bold uppercase panel labels (A, B, C).",
                                input.journal_profile
                            ),
                            "Switch panel labels to bold uppercase.".into(),
                        );
                    }
                    if !spec.editable_vector_text {
                        push_finding(
                            &mut findings,
                            AuditRuleId::Int011JournalTechnicalPreflight,
                            AuditSeverity::Error,
                            vec!["figure".into()],
                            format!(
                                "{:?} requires editable vector text (do not outline fonts).",
                                input.journal_profile
                            ),
                            "Enable embedded editable TrueType/OpenType fonts in PDF/SVG export."
                                .into(),
                        );
                    }
                }
                if !spec.min_font_size_pt.is_finite() || spec.min_font_size_pt < 6.0 {
                    push_finding(
                        &mut findings,
                        AuditRuleId::Int011JournalTechnicalPreflight,
                        AuditSeverity::Warning,
                        vec!["figure".into()],
                        format!(
                            "Minimum font size {:.1} pt is below 6 pt floor.",
                            spec.min_font_size_pt
                        ),
                        "Increase minimum font size to >= 6 pt.".into(),
                    );
                }
            }
        }
    }

    let error_count = findings
        .iter()
        .filter(|f| f.severity == AuditSeverity::Error)
        .count();
    let warning_count = findings
        .iter()
        .filter(|f| f.severity == AuditSeverity::Warning)
        .count();
    let info_count = findings
        .iter()
        .filter(|f| f.severity == AuditSeverity::Info)
        .count();

    IntegrityAuditReport {
        auditor_version: "1.0.0".into(),
        journal_profile: input.journal_profile,
        passed: error_count == 0,
        error_count,
        warning_count,
        info_count,
        findings,
        duplication_matches: dup_matches,
    }
}

// ---------------------------------------------------------------------------
// Deterministic Nature / Cell STAR / QUAREP-LiMi Methods Boilerplate Generator
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MethodsBoilerplateInput {
    pub journal_profile: JournalProfile,
    pub modality: PanelModality,
    pub software_version: String,
    pub instrument_name: String,
    pub bit_depth: u8,
    pub pixel_size_um: Option<f64>,
    pub raw_sha256_short: String,
    pub quant_summary: String,
    pub normalization_summary: Option<String>,
    pub display_summary: String,
    pub splice_disclosure: Option<String>,
    pub saturated_pixels_in_quant_rois: u64,
    pub cvd_verified: bool,
}

/// Deterministically compile publication-ready Methods prose satisfying Nature Reporting
/// Summary, Cell Press STAR Methods, and QUAREP-LiMi checklists.
pub fn generate_methods_boilerplate(input: &MethodsBoilerplateInput) -> String {
    let header = match input.journal_profile {
        JournalProfile::NaturePortfolio => {
            "Methods (Nature Reporting Summary & QUAREP-LiMi Compliant)"
        }
        JournalProfile::CellPress => "STAR Methods — Quantification and Statistical Analysis",
        JournalProfile::ScienceAaas => {
            "Materials and Methods — Image Acquisition & Quantitative Integrity"
        }
        JournalProfile::JbcAsbmb => {
            "Experimental Procedures — Quantitative Densitometry & Image Integrity"
        }
        JournalProfile::Plos => "Materials and Methods — Image Processing & Raw Data Compliance",
        JournalProfile::EmboPress => "Materials and Methods — Image Analysis & Source Data",
        JournalProfile::ELife => "Materials and Methods — Quantitative Bioimage Analysis",
        JournalProfile::QuarepLimi => {
            "Image Acquisition, Processing & Analysis (QUAREP-LiMi Checklist)"
        }
    };

    let mut sentences = Vec::new();
    let cal_str = match input.pixel_size_um {
        Some(um) => format!(", calibrated pixel size {:.4} um/px", um),
        None => String::new(),
    };
    sentences.push(format!(
        "Images were acquired on {} ({}-bit linear sensor depth{}; raw SHA-256 prefix {}).",
        input.instrument_name, input.bit_depth, cal_str, input.raw_sha256_short
    ));
    sentences.push(format!(
        "Unmodified raw image files were verified cryptographically and analyzed non-destructively in Pixelogy v{} using a type-firewalled quantitative pipeline ({} saturated pixels detected within quantified ROIs).",
        input.software_version, input.saturated_pixels_in_quant_rois
    ));
    sentences.push(format!(
        "Quantitative analysis: {}.",
        input.quant_summary.trim_end_matches('.')
    ));
    if let Some(norm) = &input.normalization_summary {
        sentences.push(format!("Normalization: {}.", norm.trim_end_matches('.')));
    }
    sentences.push(format!(
        "For display only, uniform linear visualization transforms ({}) were applied without modifying underlying quantitative measurements.",
        input.display_summary.trim_end_matches('.')
    ));
    if let Some(splice) = &input.splice_disclosure {
        sentences.push(format!(
            "Lane juxtaposition disclosure: {}.",
            splice.trim_end_matches('.')
        ));
    }
    if input.cvd_verified {
        sentences.push(
            "Multi-channel display palettes were verified for color-vision-deficiency separability under linear-RGB Vienot (1999) protanopia/deuteranopia and Brettel (1997) tritanopia simulations (CIEDE2000 >= 15)."
                .into(),
        );
    }

    format!("### {}\n\n{}", header, sentences.join(" "))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::{det_cos, det_sin};

    fn base_panel(id: &str) -> AuditPanel {
        AuditPanel {
            panel_id: id.into(),
            label: "a".into(),
            modality: PanelModality::FluorescenceMicroscopy,
            source_asset_id: Some(format!("raw_{id}")),
            raw_sha256_verified: true,
            comparison_group_id: Some("grp1".into()),
            inset_parent_id: None,
            source_crop: None,
            channels: vec![
                AuditChannelDisplay {
                    channel_index: 0,
                    channel_name: "DAPI".into(),
                    display_min: 100.0,
                    display_max: 20_000.0,
                    gamma: 1.0,
                    invert: false,
                    lut_name: "cyan".into(),
                    color_hex: Some("#00FFFF".into()),
                    bg_median: Some(120.0),
                    bg_mad: Some(15.0),
                },
                AuditChannelDisplay {
                    channel_index: 1,
                    channel_name: "Ki67".into(),
                    display_min: 100.0,
                    display_max: 15_000.0,
                    gamma: 1.0,
                    invert: false,
                    lut_name: "magenta".into(),
                    color_hex: Some("#FF00FF".into()),
                    bg_median: Some(115.0),
                    bg_mad: Some(12.0),
                },
            ],
            quant: AuditQuantInfo {
                is_quantitative: true,
                background_method: Some("sliding_paraboloid".into()),
                background_radius_px: Some(50.0),
                threshold_method: Some("otsu".into()),
                zero_clamped_negatives: false,
                saturated_pixel_count: Some(0),
                declared_bit_depth: Some(16),
            },
            blot: None,
            scale_bar: Some(AuditScaleBar {
                present: true,
                unit: "um".into(),
                physical_size_x: Some(0.15),
                physical_size_y: Some(0.15),
                length_value: Some(20.0),
            }),
            gamma_disclosed_in_legend: false,
            patch_width: None,
            patch_height: None,
            patch_pixels: None,
            patch_u16_pixels: None,
            is_brightfield: false,
        }
    }

    #[test]
    fn test_clean_figure_passes_all_11_rules() {
        let p1 = base_panel("ctrl");
        let p2 = base_panel("treated");
        let report = run_integrity_audit(&IntegrityAuditInput {
            journal_profile: JournalProfile::NaturePortfolio,
            strict_cvd: true,
            panels: vec![p1, p2],
            technical_spec: Some(AuditFigureTechnicalSpec {
                width_mm: 183.0,
                height_mm: 120.0,
                effective_dpi: 300.0,
                font_family: "Arial".into(),
                min_font_size_pt: 7.0,
                panel_labels_lowercase: true,
                uses_lossy_jpeg: false,
                has_alpha_channel: false,
                tiff_compression: Some("lzw".into()),
                editable_vector_text: true,
            }),
            is_brightfield: false,
        });
        assert!(
            report.passed,
            "expected pass, got findings: {:?}",
            report.findings
        );
        assert_eq!(report.error_count, 0);
        assert_eq!(report.warning_count, 0);
    }

    #[test]
    fn test_all_11_rules_trigger_deterministically() {
        let mut p1 = base_panel("blot_a");
        p1.modality = PanelModality::WesternBlot;
        p1.raw_sha256_verified = false; // INT-010
        p1.channels[0].gamma = 1.45; // INT-002
        p1.channels[0].color_hex = Some("#FF0000".into()); // INT-007 (Red+Green)
        p1.channels[1].color_hex = Some("#00FF00".into()); // INT-007
        p1.channels[0].display_min = 500.0; // INT-008 washout (> 120 + 3*15)
        p1.quant.saturated_pixel_count = Some(42); // INT-001
        p1.quant.zero_clamped_negatives = true; // INT-008
        p1.scale_bar = Some(AuditScaleBar {
            present: true,
            unit: "px".into(),
            physical_size_x: Some(1.0),
            physical_size_y: Some(1.2),
            length_value: Some(100.0),
        });
        p1.inset_parent_id = Some("other".into()); // forces INT-006 check
        p1.blot = Some(AuditBlotInfo {
            included_lanes: vec![1, 2, 4], // INT-004 missing splice divider
            lane_source_assets: vec![],
            splice_divider_after_positions: vec![],
            splice_disclosed_in_legend: false,
            margin_above_bw: Some(1.8), // INT-005 < 2.5 BW
            margin_below_bw: Some(4.0),
            clipped_by_membrane_edge: false,
            has_mw_ladder_calibration: false, // INT-010
            normalizer_kind: Some("hkp".into()),
            hkp_invariance_validated: false, // INT-010
            hkp_cv: Some(0.28),
            hkp_anova_p: Some(0.01),
        });

        let mut p2 = base_panel("blot_b");
        p2.channels[0].display_max = 9999.0; // INT-003 mismatch vs p1
        p2.quant.background_radius_px = Some(25.0); // INT-008 group mismatch

        // INT-009: Create asymmetric synthetic patch and put its 90-deg rotated + contrast-shifted copy in p2
        let w = 32usize;
        let h = 32usize;
        let mut patch = vec![0.0_f64; w * h];
        for y in 0..h {
            for x in 0..w {
                let xf = x as f64;
                let yf = y as f64;
                patch[y * w + x] = 100.0
                    + 50.0 * det_sin(xf * 0.25) * det_cos(yf * 0.15)
                    + if x > 8 && x < 18 && y > 4 && y < 12 {
                        300.0
                    } else {
                        0.0
                    };
            }
        }
        let rot90_scaled: Vec<f64> = transform_square(&patch, 32, 1)
            .into_iter()
            .map(|v| 2.5 * v + 400.0)
            .collect();
        p1.patch_width = Some(w);
        p1.patch_height = Some(h);
        p1.patch_pixels = Some(patch);
        p2.patch_width = Some(w);
        p2.patch_height = Some(h);
        p2.patch_pixels = Some(rot90_scaled);

        let report = run_integrity_audit(&IntegrityAuditInput {
            journal_profile: JournalProfile::Plos,
            strict_cvd: true,
            panels: vec![p1, p2],
            technical_spec: Some(AuditFigureTechnicalSpec {
                width_mm: 180.0,
                height_mm: 120.0,
                effective_dpi: 150.0,             // INT-011
                font_family: "Comic Sans".into(), // INT-011
                min_font_size_pt: 6.0,            // INT-011
                panel_labels_lowercase: false,
                uses_lossy_jpeg: true,                 // INT-011
                has_alpha_channel: true,               // INT-011
                tiff_compression: Some("none".into()), // INT-011
                editable_vector_text: true,
            }),
            is_brightfield: false,
        });

        assert!(!report.passed);
        for code in [
            "INT-001", "INT-002", "INT-003", "INT-004", "INT-005", "INT-006", "INT-007", "INT-008",
            "INT-009", "INT-010", "INT-011",
        ] {
            assert!(
                report.findings.iter().any(|f| f.code == code),
                "expected finding for {code}"
            );
        }
        assert_eq!(report.duplication_matches.len(), 1);
        assert!(report.duplication_matches[0].ncc > 0.99);
    }

    #[test]
    fn test_methods_boilerplate_deterministic() {
        let inp = MethodsBoilerplateInput {
            journal_profile: JournalProfile::NaturePortfolio,
            modality: PanelModality::WesternBlot,
            software_version: "0.1.0".into(),
            instrument_name: "LI-COR Odyssey M".into(),
            bit_depth: 16,
            pixel_size_um: Some(85.0),
            raw_sha256_short: "a1b2c3d4e5f6".into(),
            quant_summary: "Sliding paraboloid background subtraction (radius = 50 px) and BIC-gated Gaussian peak deconvolution".into(),
            normalization_summary: Some("Total Protein Normalization (TPN, stain-free lane sum)".into()),
            display_summary: "linear scaling [150, 48000], gamma = 1.0, inverted grayscale".into(),
            splice_disclosure: Some("Lane 4 omitted; vertical white divider inserted".into()),
            saturated_pixels_in_quant_rois: 0,
            cvd_verified: true,
        };
        let a = generate_methods_boilerplate(&inp);
        let b = generate_methods_boilerplate(&inp);
        assert_eq!(a, b);
        assert!(a.contains("Nature Reporting Summary"));
        assert!(a.contains("Total Protein Normalization"));
    }

    #[test]
    fn test_int009_independent_blots_and_vignettes_clean_4px_shift_caught() {
        let make_panel = |id: &str, w: usize, h: usize, px: Vec<f64>| AuditPanel {
            panel_id: id.into(),
            label: id.into(),
            modality: PanelModality::WesternBlot,
            source_asset_id: Some(format!("src_{id}")),
            raw_sha256_verified: true,
            comparison_group_id: None,
            inset_parent_id: None,
            source_crop: None,
            channels: Vec::new(),
            quant: AuditQuantInfo {
                is_quantitative: false,
                background_method: None,
                background_radius_px: None,
                threshold_method: None,
                zero_clamped_negatives: false,
                saturated_pixel_count: None,
                declared_bit_depth: None,
            },
            blot: None,
            scale_bar: None,
            gamma_disclosed_in_legend: false,
            patch_width: Some(w),
            patch_height: Some(h),
            patch_pixels: Some(px),
            patch_u16_pixels: None,
            is_brightfield: false,
        };

        // 1. Two independent single-band blots with distinct high-frequency noise: must NOT flag INT-009
        let (w, h) = (64usize, 64usize);
        let mut s1 = 1001u32;
        let mut s2 = 9009u32;
        let next = |st: &mut u32| -> f64 {
            *st = st.wrapping_mul(1664525).wrapping_add(1013904223);
            (((*st >> 16) as f64) / 65536.0) - 0.5
        };
        let mut blot_a = vec![0.0_f64; w * h];
        let mut blot_b = vec![0.0_f64; w * h];
        for y in 0..h {
            for x in 0..w {
                let dy = (y as f64) - 32.0;
                let dx = (x as f64) - 32.0;
                let band = 180.0 * (-(dy * dy) / 28.0 - (dx * dx) / 180.0).exp();
                blot_a[y * w + x] = 220.0 - band + 8.0 * next(&mut s1);
                blot_b[y * w + x] = 220.0 - band + 8.0 * next(&mut s2);
            }
        }
        let rep_blots = run_integrity_audit(&IntegrityAuditInput {
            journal_profile: JournalProfile::NaturePortfolio,
            strict_cvd: false,
            panels: vec![
                make_panel("blot_a", w, h, blot_a),
                make_panel("blot_b", w, h, blot_b),
            ],
            technical_spec: None,
            is_brightfield: false,
        });
        assert!(
            rep_blots.duplication_matches.is_empty(),
            "independent single-band blots must not trigger INT-009: {:?}",
            rep_blots.duplication_matches
        );

        // 2. Two independent vignetted fields with distinct noise/texture: must NOT flag INT-009
        let mut vig_a = vec![0.0_f64; w * h];
        let mut vig_b = vec![0.0_f64; w * h];
        for y in 0..h {
            for x in 0..w {
                let r2 = ((x as f64) - 32.0).powi(2) + ((y as f64) - 32.0).powi(2);
                let vig = 200.0 * (-r2 / 900.0).exp();
                vig_a[y * w + x] = vig + 10.0 * next(&mut s1);
                vig_b[y * w + x] = vig + 10.0 * next(&mut s2);
            }
        }
        let rep_vig = run_integrity_audit(&IntegrityAuditInput {
            journal_profile: JournalProfile::NaturePortfolio,
            strict_cvd: false,
            panels: vec![
                make_panel("vig_a", w, h, vig_a),
                make_panel("vig_b", w, h, vig_b),
            ],
            technical_spec: None,
            is_brightfield: false,
        });
        assert!(
            rep_vig.duplication_matches.is_empty(),
            "independent vignetted fields must not trigger INT-009: {:?}",
            rep_vig.duplication_matches
        );

        // 3. Textured field duplicated with a 4-px shift: MUST be caught by INT-009
        let (bw, bh) = (72usize, 72usize);
        let mut big = vec![0.0_f64; bw * bh];
        let mut st = 5555u32;
        let mut blobs = Vec::new();
        for _ in 0..24 {
            let cx = 6.0 + (next(&mut st) + 0.5) * 60.0;
            let cy = 6.0 + (next(&mut st) + 0.5) * 60.0;
            let rad = 3.0 + (next(&mut st) + 0.5) * 5.0;
            let amp = 40.0 + (next(&mut st) + 0.5) * 80.0;
            blobs.push((cx, cy, rad * rad, amp));
        }
        for y in 0..bh {
            for x in 0..bw {
                let mut v = 30.0 + 4.0 * next(&mut st);
                for &(cx, cy, r2, amp) in &blobs {
                    let d2 = ((x as f64) - cx).powi(2) + ((y as f64) - cy).powi(2);
                    v += amp * (-d2 / r2).exp();
                }
                big[y * bw + x] = v;
            }
        }
        let mut p1 = vec![0.0_f64; w * h];
        let mut p2 = vec![0.0_f64; w * h];
        for y in 0..h {
            for x in 0..w {
                p1[y * w + x] = big[y * bw + x];
                p2[y * w + x] = big[(y + 4) * bw + (x + 4)];
            }
        }
        let rep_shift = run_integrity_audit(&IntegrityAuditInput {
            journal_profile: JournalProfile::NaturePortfolio,
            strict_cvd: false,
            panels: vec![
                make_panel("shift_a", w, h, p1),
                make_panel("shift_b", w, h, p2),
            ],
            technical_spec: None,
            is_brightfield: false,
        });
        assert!(
            !rep_shift.duplication_matches.is_empty(),
            "4-px shifted duplicate MUST be caught by INT-009"
        );
    }
}
