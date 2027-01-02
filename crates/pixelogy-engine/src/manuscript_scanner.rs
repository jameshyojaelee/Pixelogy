//! Local Proofig / ImageTwin-Style Cross-Panel, Cross-Folder & Intra-Panel
//! Manuscript Integrity Scanner + Western Blot Splice-Seam Detector.
//!
//! 100% pure-Rust, `#![forbid(unsafe_code)]`, `libm`-deterministic implementation
//! compiling with 0-bit drift across Native Desktop/HPC and `wasm32-unknown-unknown`.
//!
//! ## Core Capabilities
//! 1. **Multi-Scale Perceptual Tile Hashing + 8-Dihedral NCC Matching** (`scan_manuscript_panels`):
//!    - Adaptive multi-scale overlapping tiles (default `24×24`, `32×32`, `48×48`).
//!    - Exact 2D Type-II DCT `pHash` (64-bit, with symmetric `5×5` low-frequency 24-bit sub-hash
//!      and exact $D_4$ sign/transpose derivation across all 8 dihedral symmetries) + 64-bit `dHash`.
//!    - Variance + planar-detrended texture filtering to eliminate false positives on blank/uniform
//!      backgrounds and smooth illumination ramps.
//!    - Multi-band LSH / exact candidate indexing + 2-stage coarse-to-fine sub-stride alignment +
//!      exact Normalized Cross-Correlation (NCC) + planar-detrended NCC verification.
//!    - Exact pixel-accurate bounding-box extraction via micro-block connected-component growing
//!      and 1-pixel edge refinement, covering:
//!      - Exact & transformed (`Rot90`, `Rot180`, `Rot270`, `FlipH`, `FlipV`, `FlipHRot90`, `FlipVRot90`)
//!        cross-panel & cross-folder duplications
//!      - Arbitrary-offset partial crop overlaps
//!      - Disjoint intra-panel self-cloning / patch stamping
//!    - **Intentional Zoom Inset Exclusion** (`inset_parent_id` and `known_inset_links`).
//! 2. **Blot-Splice Seam Detector** (`detect_blot_splice_seams`):
//!    - 1D vertical & horizontal discontinuity scanner combining flanking-detrended Sobel
//!      edge-step Z-score, outlier-rejected background median/MAD noise-floor step analysis,
//!      full-height/width quartile coherence gating, and 1D non-maximum suppression.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::{EngineError, EngineResult};
use crate::math::{
    det_cos, det_fabs, det_floor, det_ln, det_sqrt, mad_sigma_f64, median_f64, percentile_f64,
    NeumaierSum, PI, SQRT_2,
};
use crate::provenance::bytes_to_hex;

pub const MANUSCRIPT_SCANNER_VERSION: &str = "2.0.0";

// ---------------------------------------------------------------------------
// Public Data Types
// ---------------------------------------------------------------------------

/// All 8 symmetries of the square dihedral group $D_4$.
/// Defines the transform applied to a source region to produce the target region.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DihedralTransform {
    Identity,
    Rot90,
    Rot180,
    Rot270,
    FlipH,
    FlipV,
    FlipHRot90,
    FlipVRot90,
}

impl DihedralTransform {
    pub const ALL: [Self; 8] = [
        Self::Identity,
        Self::Rot90,
        Self::Rot180,
        Self::Rot270,
        Self::FlipH,
        Self::FlipV,
        Self::FlipHRot90,
        Self::FlipVRot90,
    ];

    /// Inverse dihedral transform such that `t.inverse()` undoes `t`.
    #[inline]
    pub const fn inverse(self) -> Self {
        match self {
            Self::Identity => Self::Identity,
            Self::Rot90 => Self::Rot270,
            Self::Rot180 => Self::Rot180,
            Self::Rot270 => Self::Rot90,
            Self::FlipH => Self::FlipH,
            Self::FlipV => Self::FlipV,
            Self::FlipHRot90 => Self::FlipHRot90,
            Self::FlipVRot90 => Self::FlipVRot90,
        }
    }

    #[inline]
    pub const fn swaps_axes(self) -> bool {
        matches!(
            self,
            Self::Rot90 | Self::Rot270 | Self::FlipHRot90 | Self::FlipVRot90
        )
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Identity => "identity",
            Self::Rot90 => "rot90",
            Self::Rot180 => "rot180",
            Self::Rot270 => "rot270",
            Self::FlipH => "flip_h",
            Self::FlipV => "flip_v",
            Self::FlipHRot90 => "flip_h_rot90",
            Self::FlipVRot90 => "flip_v_rot90",
        }
    }

    #[inline]
    const fn code(self) -> u8 {
        match self {
            Self::Identity => 0,
            Self::Rot90 => 1,
            Self::Rot180 => 2,
            Self::Rot270 => 3,
            Self::FlipH => 4,
            Self::FlipV => 5,
            Self::FlipHRot90 => 6,
            Self::FlipVRot90 => 7,
        }
    }
}

/// Classification of a detected duplication match.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MatchKind {
    ExactDuplicate,
    TransformedDuplicate,
    PartialCropOverlap,
    IntraPanelClone,
}

/// Risk severity level for duplication and splice-seam findings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MatchSeverity {
    Medium,
    High,
    Critical,
}

/// Orientation of a detected blot-splice seam.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SeamOrientation {
    Vertical,
    Horizontal,
}

/// Axis-aligned 2D integer bounding box (`[x, x + width) × [y, y + height)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct BBox2D {
    pub x: usize,
    pub y: usize,
    pub width: usize,
    pub height: usize,
}

impl BBox2D {
    #[inline]
    pub const fn new(x: usize, y: usize, width: usize, height: usize) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    #[inline]
    pub const fn area(self) -> usize {
        self.width.saturating_mul(self.height)
    }

    #[inline]
    pub const fn x1(self) -> usize {
        self.x.saturating_add(self.width)
    }

    #[inline]
    pub const fn y1(self) -> usize {
        self.y.saturating_add(self.height)
    }

    #[inline]
    pub fn intersection_area(self, other: Self) -> usize {
        let ix0 = self.x.max(other.x);
        let iy0 = self.y.max(other.y);
        let ix1 = self.x1().min(other.x1());
        let iy1 = self.y1().min(other.y1());
        if ix1 <= ix0 || iy1 <= iy0 {
            0
        } else {
            (ix1 - ix0).saturating_mul(iy1 - iy0)
        }
    }

    #[inline]
    pub fn overlaps(self, other: Self) -> bool {
        self.intersection_area(other) > 0
    }

    #[inline]
    pub fn iou(self, other: Self) -> f64 {
        let inter = self.intersection_area(other) as f64;
        if inter <= 0.0 {
            return 0.0;
        }
        let union = (self.area() + other.area()) as f64 - inter;
        if union <= 0.0 {
            0.0
        } else {
            inter / union
        }
    }
}

fn default_true() -> bool {
    true
}

/// Input grayscale panel for multi-panel / multi-folder manuscript integrity scanning.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ManuscriptPanelInput {
    pub panel_id: String,
    #[serde(default)]
    pub folder_group: Option<String>,
    #[serde(default)]
    pub inset_parent_id: Option<String>,
    #[serde(default = "default_true")]
    pub check_splice_seams: bool,
    pub width: usize,
    pub height: usize,
    pub pixels: Vec<f64>,
}

impl ManuscriptPanelInput {
    pub fn new(panel_id: impl Into<String>, width: usize, height: usize, pixels: Vec<f64>) -> Self {
        Self {
            panel_id: panel_id.into(),
            folder_group: None,
            inset_parent_id: None,
            check_splice_seams: true,
            width,
            height,
            pixels,
        }
    }

    pub fn with_folder(mut self, folder: impl Into<String>) -> Self {
        self.folder_group = Some(folder.into());
        self
    }

    pub fn with_inset_parent(mut self, parent_id: impl Into<String>) -> Self {
        self.inset_parent_id = Some(parent_id.into());
        self
    }

    pub fn with_splice_check(mut self, enabled: bool) -> Self {
        self.check_splice_seams = enabled;
        self
    }
}

fn default_min_seam_z() -> f64 {
    5.5
}
fn default_min_bg_step_sigma() -> f64 {
    1.8
}
fn default_min_coherence() -> f64 {
    0.60
}
fn default_border_margin() -> usize {
    6
}
fn default_strip_width() -> usize {
    8
}
fn default_nms_radius() -> usize {
    4
}

/// Configuration for the 1D vertical & horizontal blot-splice seam detector.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpliceSeamParams {
    #[serde(default = "default_min_seam_z")]
    pub min_z_score: f64,
    #[serde(default = "default_min_bg_step_sigma")]
    pub min_bg_step_sigma: f64,
    #[serde(default = "default_min_coherence")]
    pub min_coherence: f64,
    #[serde(default = "default_border_margin")]
    pub border_margin_px: usize,
    #[serde(default = "default_strip_width")]
    pub strip_width_px: usize,
    #[serde(default = "default_nms_radius")]
    pub nms_radius_px: usize,
    #[serde(default = "default_true")]
    pub detect_vertical: bool,
    #[serde(default = "default_true")]
    pub detect_horizontal: bool,
}

impl Default for SpliceSeamParams {
    fn default() -> Self {
        Self {
            min_z_score: default_min_seam_z(),
            min_bg_step_sigma: default_min_bg_step_sigma(),
            min_coherence: default_min_coherence(),
            border_margin_px: default_border_margin(),
            strip_width_px: default_strip_width(),
            nms_radius_px: default_nms_radius(),
            detect_vertical: true,
            detect_horizontal: true,
        }
    }
}

fn default_tile_sizes() -> Vec<usize> {
    vec![24, 32, 48]
}
fn default_min_ncc() -> f64 {
    0.92
}
fn default_min_detrended_ncc() -> f64 {
    0.84
}
fn default_min_high_pass_ncc() -> f64 {
    0.55
}
fn default_max_phash_hamming() -> u32 {
    20
}
fn default_max_dhash_hamming() -> u32 {
    20
}
fn default_min_tile_std() -> f64 {
    1e-3
}
fn default_min_texture_ratio() -> f64 {
    0.05
}
fn default_min_match_size() -> usize {
    20
}

/// Configuration for `scan_manuscript_panels`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ManuscriptScanParams {
    #[serde(default = "default_tile_sizes")]
    pub tile_sizes: Vec<usize>,
    #[serde(default)]
    pub stride_px: Option<usize>,
    #[serde(default = "default_min_ncc")]
    pub min_ncc: f64,
    #[serde(default = "default_min_detrended_ncc")]
    pub min_detrended_ncc: f64,
    #[serde(default = "default_min_high_pass_ncc")]
    pub min_high_pass_ncc: f64,
    #[serde(default = "default_max_phash_hamming")]
    pub max_phash_hamming: u32,
    #[serde(default = "default_max_dhash_hamming")]
    pub max_dhash_hamming: u32,
    #[serde(default = "default_min_tile_std")]
    pub min_tile_std: f64,
    #[serde(default = "default_min_texture_ratio")]
    pub min_texture_ratio: f64,
    #[serde(default = "default_min_match_size")]
    pub min_match_size_px: usize,
    #[serde(default = "default_true")]
    pub detect_intra_panel: bool,
    #[serde(default = "default_true")]
    pub detect_splice_seams: bool,
    #[serde(default)]
    pub splice_params: SpliceSeamParams,
    #[serde(default)]
    pub known_inset_links: Vec<(String, String)>,
}

impl Default for ManuscriptScanParams {
    fn default() -> Self {
        Self {
            tile_sizes: default_tile_sizes(),
            stride_px: None,
            min_ncc: default_min_ncc(),
            min_detrended_ncc: default_min_detrended_ncc(),
            min_high_pass_ncc: default_min_high_pass_ncc(),
            max_phash_hamming: default_max_phash_hamming(),
            max_dhash_hamming: default_max_dhash_hamming(),
            min_tile_std: default_min_tile_std(),
            min_texture_ratio: default_min_texture_ratio(),
            min_match_size_px: default_min_match_size(),
            detect_intra_panel: true,
            detect_splice_seams: true,
            splice_params: SpliceSeamParams::default(),
            known_inset_links: Vec::new(),
        }
    }
}

/// Verified cross-panel, cross-folder, or intra-panel duplication finding.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ManuscriptMatch {
    pub source_panel_id: String,
    pub source_bbox: BBox2D,
    pub target_panel_id: String,
    pub target_bbox: BBox2D,
    pub transform: DihedralTransform,
    pub kind: MatchKind,
    pub is_cross_folder: bool,
    pub ncc: f64,
    pub detrended_ncc: f64,
    pub high_pass_ncc: f64,
    pub phash_hamming: u32,
    pub dhash_hamming: u32,
    pub confidence: f64,
    pub severity: MatchSeverity,
}

/// Detected 1D vertical or horizontal Western blot / gel splice seam finding.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpliceSeamFinding {
    pub panel_id: String,
    pub orientation: SeamOrientation,
    /// Exact seam coordinate (`x` for `Vertical`, `y` for `Horizontal`).
    pub coordinate: usize,
    pub z_score: f64,
    pub bg_step_sigma: f64,
    pub mad_ratio: f64,
    pub coherence: f64,
    pub confidence: f64,
    pub severity: MatchSeverity,
    pub bbox: BBox2D,
}

/// Summary statistics for a completed manuscript integrity scan.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManuscriptScanSummary {
    pub panel_count: usize,
    pub total_tiles_indexed: usize,
    pub uniform_tiles_filtered: usize,
    pub excluded_inset_pairs: usize,
    pub total_matches: usize,
    pub cross_panel_matches: usize,
    pub cross_folder_matches: usize,
    pub intra_panel_matches: usize,
    pub total_splice_seams: usize,
    pub vertical_splice_seams: usize,
    pub horizontal_splice_seams: usize,
    pub critical_count: usize,
    pub high_count: usize,
    pub medium_count: usize,
    pub clean: bool,
}

/// Full deterministic report produced by `scan_manuscript_panels`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ManuscriptScanReport {
    pub scanner_version: String,
    pub summary: ManuscriptScanSummary,
    pub matches: Vec<ManuscriptMatch>,
    pub splice_seams: Vec<SpliceSeamFinding>,
    pub provenance_sha256: String,
}

// ---------------------------------------------------------------------------
// Exact Dihedral Coordinate & Image Transforms
// ---------------------------------------------------------------------------

/// Apply any of the 8 dihedral transforms to a 2D row-major image `(width × height)`.
/// Returns `(transformed_pixels, new_width, new_height)`.
pub fn apply_dihedral_transform(
    pixels: &[f64],
    width: usize,
    height: usize,
    transform: DihedralTransform,
) -> EngineResult<(Vec<f64>, usize, usize)> {
    let expected = width.checked_mul(height).ok_or_else(|| {
        EngineError::InvalidInput(format!("dimensions overflow: {width}x{height}"))
    })?;
    if width == 0 || height == 0 {
        return Err(EngineError::InvalidInput(format!(
            "image dimensions must be positive, got {width}x{height}"
        )));
    }
    if pixels.len() != expected {
        return Err(EngineError::DimensionMismatch {
            expected: expected.to_string(),
            actual: pixels.len().to_string(),
        });
    }

    let (dst_w, dst_h) = if transform.swaps_axes() {
        (height, width)
    } else {
        (width, height)
    };
    let mut out = vec![0.0_f64; expected];

    for v in 0..dst_h {
        for u in 0..dst_w {
            let (sx, sy) = match transform {
                DihedralTransform::Identity => (u, v),
                DihedralTransform::Rot90 => (v, height - 1 - u),
                DihedralTransform::Rot180 => (width - 1 - u, height - 1 - v),
                DihedralTransform::Rot270 => (width - 1 - v, u),
                DihedralTransform::FlipH => (width - 1 - u, v),
                DihedralTransform::FlipV => (u, height - 1 - v),
                DihedralTransform::FlipHRot90 => (width - 1 - v, height - 1 - u),
                DihedralTransform::FlipVRot90 => (v, u),
            };
            out[v * dst_w + u] = pixels[sy * width + sx];
        }
    }

    Ok((out, dst_w, dst_h))
}

#[inline]
fn forward_point(x: i64, y: i64, op: DihedralTransform, tx: i64, ty: i64) -> (i64, i64) {
    match op {
        DihedralTransform::Identity => (x + tx, y + ty),
        DihedralTransform::Rot90 => (-y + tx, x + ty),
        DihedralTransform::Rot180 => (-x + tx, -y + ty),
        DihedralTransform::Rot270 => (y + tx, -x + ty),
        DihedralTransform::FlipH => (-x + tx, y + ty),
        DihedralTransform::FlipV => (x + tx, -y + ty),
        DihedralTransform::FlipHRot90 => (-y + tx, -x + ty),
        DihedralTransform::FlipVRot90 => (y + tx, x + ty),
    }
}

#[inline]
fn inverse_point(u: i64, v: i64, op: DihedralTransform, tx: i64, ty: i64) -> (i64, i64) {
    match op {
        DihedralTransform::Identity => (u - tx, v - ty),
        DihedralTransform::Rot90 => (v - ty, tx - u),
        DihedralTransform::Rot180 => (tx - u, ty - v),
        DihedralTransform::Rot270 => (ty - v, u - tx),
        DihedralTransform::FlipH => (tx - u, v - ty),
        DihedralTransform::FlipV => (u - tx, ty - v),
        DihedralTransform::FlipHRot90 => (ty - v, tx - u),
        DihedralTransform::FlipVRot90 => (v - ty, u - tx),
    }
}

/// Compute scale-invariant translation `(tx, ty)` for a matched `S × S` tile pair
/// where source tile `(xa, ya)` maps to target tile `(xb, yb)` under `op`.
#[inline]
fn tile_pair_translation(
    xa: usize,
    ya: usize,
    xb: usize,
    yb: usize,
    tile_size: usize,
    op: DihedralTransform,
) -> (i64, i64) {
    let xa = xa as i64;
    let ya = ya as i64;
    let xb = xb as i64;
    let yb = yb as i64;
    let s1 = (tile_size as i64) - 1;
    match op {
        DihedralTransform::Identity => (xb - xa, yb - ya),
        DihedralTransform::Rot90 => (xb + ya + s1, yb - xa),
        DihedralTransform::Rot180 => (xb + xa + s1, yb + ya + s1),
        DihedralTransform::Rot270 => (xb - ya, yb + xa + s1),
        DihedralTransform::FlipH => (xb + xa + s1, yb - ya),
        DihedralTransform::FlipV => (xb - xa, yb + ya + s1),
        DihedralTransform::FlipHRot90 => (xb + ya + s1, yb + xa + s1),
        DihedralTransform::FlipVRot90 => (xb - ya, yb - xa),
    }
}

/// Map a source `BBox2D` forward under `(op, tx, ty)` into target panel coordinates.
fn map_bbox_forward(
    bbox: BBox2D,
    op: DihedralTransform,
    tx: i64,
    ty: i64,
    target_w: usize,
    target_h: usize,
) -> Option<BBox2D> {
    if bbox.width == 0 || bbox.height == 0 {
        return None;
    }
    let ax0 = bbox.x as i64;
    let ay0 = bbox.y as i64;
    let ax1 = (bbox.x + bbox.width - 1) as i64;
    let ay1 = (bbox.y + bbox.height - 1) as i64;

    let (u0, v0) = forward_point(ax0, ay0, op, tx, ty);
    let (u1, v1) = forward_point(ax1, ay1, op, tx, ty);

    let bx0 = u0.min(u1);
    let bx1 = u0.max(u1);
    let by0 = v0.min(v1);
    let by1 = v0.max(v1);

    if bx0 < 0 || by0 < 0 || bx1 >= target_w as i64 || by1 >= target_h as i64 {
        return None;
    }
    Some(BBox2D::new(
        bx0 as usize,
        by0 as usize,
        (bx1 - bx0 + 1) as usize,
        (by1 - by0 + 1) as usize,
    ))
}

/// Exact overlapping rectangle in source Panel A whose image under `(op, tx, ty)`
/// lies inside target Panel B `(wb × hb)`.
fn overlap_domain_in_source(
    wa: usize,
    ha: usize,
    wb: usize,
    hb: usize,
    op: DihedralTransform,
    tx: i64,
    ty: i64,
) -> Option<BBox2D> {
    if wa == 0 || ha == 0 || wb == 0 || hb == 0 {
        return None;
    }
    let (x0, y0) = inverse_point(0, 0, op, tx, ty);
    let (x1, y1) = inverse_point((wb - 1) as i64, (hb - 1) as i64, op, tx, ty);

    let ix0 = x0.min(x1).max(0);
    let iy0 = y0.min(y1).max(0);
    let ix1 = x0.max(x1).min((wa - 1) as i64);
    let iy1 = y0.max(y1).min((ha - 1) as i64);

    if ix1 < ix0 || iy1 < iy0 {
        return None;
    }
    Some(BBox2D::new(
        ix0 as usize,
        iy0 as usize,
        (ix1 - ix0 + 1) as usize,
        (iy1 - iy0 + 1) as usize,
    ))
}

// ---------------------------------------------------------------------------
// Sanitization & Deterministic Statistics Helpers
// ---------------------------------------------------------------------------

#[inline]
fn canonical_f64(v: f64) -> f64 {
    if v == 0.0 {
        0.0
    } else {
        v
    }
}

fn sanitize_plane(pixels: &[f64], width: usize, height: usize) -> EngineResult<Vec<f64>> {
    let expected = width.checked_mul(height).ok_or_else(|| {
        EngineError::InvalidInput(format!("panel dimensions overflow: {width}x{height}"))
    })?;
    if width == 0 || height == 0 {
        return Err(EngineError::InvalidInput(format!(
            "panel dimensions must be non-zero, got {width}x{height}"
        )));
    }
    if pixels.len() != expected {
        return Err(EngineError::DimensionMismatch {
            expected: expected.to_string(),
            actual: pixels.len().to_string(),
        });
    }

    let has_non_finite = pixels.iter().any(|v| !v.is_finite());
    if !has_non_finite {
        return Ok(pixels.iter().map(|&v| canonical_f64(v)).collect());
    }
    let fill = canonical_f64(median_f64(pixels).unwrap_or(0.0));
    Ok(pixels
        .iter()
        .map(|&v| {
            if v.is_finite() {
                canonical_f64(v)
            } else {
                fill
            }
        })
        .collect())
}

/// Bilinear resampling of a rectangular region `[rx..rx+rw, ry..ry+rh]` into `dst_w × dst_h`.
#[allow(clippy::too_many_arguments)]
fn resample_region_bilinear(
    src: &[f64],
    src_w: usize,
    rx: usize,
    ry: usize,
    rw: usize,
    rh: usize,
    dst_w: usize,
    dst_h: usize,
    out: &mut [f64],
) {
    debug_assert_eq!(out.len(), dst_w * dst_h);
    if rw == dst_w && rh == dst_h {
        for y in 0..dst_h {
            let srow = (ry + y) * src_w + rx;
            let drow = y * dst_w;
            out[drow..drow + dst_w].copy_from_slice(&src[srow..srow + dst_w]);
        }
        return;
    }

    let x_scale = if dst_w > 1 {
        ((rw - 1) as f64) / ((dst_w - 1) as f64)
    } else {
        0.0
    };
    let y_scale = if dst_h > 1 {
        ((rh - 1) as f64) / ((dst_h - 1) as f64)
    } else {
        0.0
    };

    for y in 0..dst_h {
        let fy = (y as f64) * y_scale;
        let y0 = det_floor(fy) as usize;
        let y1 = (y0 + 1).min(rh - 1);
        let wy = fy - (y0 as f64);
        let row0 = (ry + y0) * src_w + rx;
        let row1 = (ry + y1) * src_w + rx;
        for x in 0..dst_w {
            let fx = (x as f64) * x_scale;
            let x0 = det_floor(fx) as usize;
            let x1 = (x0 + 1).min(rw - 1);
            let wx = fx - (x0 as f64);
            let v00 = src[row0 + x0];
            let v10 = src[row0 + x1];
            let v01 = src[row1 + x0];
            let v11 = src[row1 + x1];
            let top = v00 * (1.0 - wx) + v10 * wx;
            let bot = v01 * (1.0 - wx) + v11 * wx;
            out[y * dst_w + x] = top * (1.0 - wy) + bot * wy;
        }
    }
}

/// Exact tile statistics: `(mean, std_dev, detrended_var_ratio)`.
/// Subtracting the orthogonal 2D linear plane `c0 + cx*(x - xc) + cy*(y - yc)` cleanly
/// separates genuine texture/features from smooth illumination gradients.
fn tile_variance_and_texture(
    pixels: &[f64],
    img_w: usize,
    x0: usize,
    y0: usize,
    s: usize,
) -> (f64, f64, f64) {
    let n = (s * s) as f64;
    let center = 0.5 * ((s - 1) as f64);
    let mut sum = NeumaierSum::new();
    let mut sum_x = NeumaierSum::new();
    let mut sum_y = NeumaierSum::new();

    for dy in 0..s {
        let yc = (dy as f64) - center;
        let row = (y0 + dy) * img_w + x0;
        for dx in 0..s {
            let xc = (dx as f64) - center;
            let v = pixels[row + dx];
            sum.add(v);
            sum_x.add(xc * v);
            sum_y.add(yc * v);
        }
    }

    let mean = sum.total() / n;
    let axis_denom = (s as f64) * ((s as f64) * ((s * s) as f64 - 1.0) / 12.0);
    let (cx, cy) = if axis_denom > 1e-12 {
        (sum_x.total() / axis_denom, sum_y.total() / axis_denom)
    } else {
        (0.0, 0.0)
    };

    let mut raw_ss = NeumaierSum::new();
    let mut det_ss = NeumaierSum::new();
    for dy in 0..s {
        let yc = (dy as f64) - center;
        let row = (y0 + dy) * img_w + x0;
        for dx in 0..s {
            let xc = (dx as f64) - center;
            let v = pixels[row + dx];
            let dr = v - mean;
            let dd = dr - cx * xc - cy * yc;
            raw_ss.add(dr * dr);
            det_ss.add(dd * dd);
        }
    }

    let raw_var = (raw_ss.total() / n).max(0.0);
    let det_var = (det_ss.total() / n).max(0.0);
    let std_dev = det_sqrt(raw_var);
    let ratio = if raw_var > 1e-18 {
        (det_var / raw_var).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (mean, std_dev, ratio)
}

/// Compute isotropic, $D_4$-invariant 3×3 high-pass detail residual `I - mean_3x3(I)`.
/// Interior pixels `1..w-1 × 1..h-1` depend strictly on their 3×3 neighborhood, so
/// high-pass correlation on the interior of any copied rectangle has zero boundary leakage
/// and commutes identically with all 8 dihedral transforms and affine intensity scaling.
fn compute_high_pass_plane(pixels: &[f64], width: usize, height: usize) -> Vec<f64> {
    let mut hp = vec![0.0_f64; width * height];
    if width < 3 || height < 3 {
        return hp;
    }
    for y in 1..(height - 1) {
        let r0 = (y - 1) * width;
        let r1 = y * width;
        let r2 = (y + 1) * width;
        for x in 1..(width - 1) {
            let sum = pixels[r0 + x - 1]
                + pixels[r0 + x]
                + pixels[r0 + x + 1]
                + pixels[r1 + x - 1]
                + pixels[r1 + x]
                + pixels[r1 + x + 1]
                + pixels[r2 + x - 1]
                + pixels[r2 + x]
                + pixels[r2 + x + 1];
            hp[r1 + x] = pixels[r1 + x] - (sum / 9.0);
        }
    }
    hp
}

/// Exact NCC, planar-detrended NCC, and 3×3 high-pass detail NCC between `bbox_a` in Panel A
/// and its image under `(op, tx, ty)` in Panel B. Also returns `(alpha, beta, std_a, std_b)`.
struct RegionCorrelation {
    ncc: f64,
    detrended_ncc: f64,
    high_pass_ncc: f64,
    hp_sign_concordance: f64,
    alpha: f64,
    beta: f64,
    std_a: f64,
    std_b: f64,
    detrended_ratio_a: f64,
    detrended_ratio_b: f64,
}

fn compute_region_correlation(
    panel_a: &PreparedPanel<'_>,
    panel_b: &PreparedPanel<'_>,
    bbox_a: BBox2D,
    op: DihedralTransform,
    tx: i64,
    ty: i64,
) -> Option<RegionCorrelation> {
    if bbox_a.width == 0 || bbox_a.height == 0 {
        return None;
    }
    let wa = panel_a.width;
    let wb = panel_b.width;
    let pix_a = &panel_a.pixels;
    let pix_b = &panel_b.pixels;
    let hp_a = &panel_a.hp_pixels;
    let hp_b = &panel_b.hp_pixels;

    let w = bbox_a.width;
    let h = bbox_a.height;
    let n = (w * h) as f64;
    let cx_mid = 0.5 * ((w - 1) as f64);
    let cy_mid = 0.5 * ((h - 1) as f64);

    let mut sa = NeumaierSum::new();
    let mut sb = NeumaierSum::new();
    let mut sax = NeumaierSum::new();
    let mut say = NeumaierSum::new();
    let mut sbx = NeumaierSum::new();
    let mut sby = NeumaierSum::new();

    for dy in 0..h {
        let y = bbox_a.y + dy;
        let yc = (dy as f64) - cy_mid;
        let row_a = y * wa;
        for dx in 0..w {
            let x = bbox_a.x + dx;
            let xc = (dx as f64) - cx_mid;
            let (u, v) = forward_point(x as i64, y as i64, op, tx, ty);
            let va = pix_a[row_a + x];
            let vb = pix_b[(v as usize) * wb + (u as usize)];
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
    let (ax, ay) = (
        if denom_x > 1e-12 {
            sax.total() / denom_x
        } else {
            0.0
        },
        if denom_y > 1e-12 {
            say.total() / denom_y
        } else {
            0.0
        },
    );
    let (bx, by) = (
        if denom_x > 1e-12 {
            sbx.total() / denom_x
        } else {
            0.0
        },
        if denom_y > 1e-12 {
            sby.total() / denom_y
        } else {
            0.0
        },
    );

    let mut num = NeumaierSum::new();
    let mut da2 = NeumaierSum::new();
    let mut db2 = NeumaierSum::new();
    let mut d_num = NeumaierSum::new();
    let mut d_da2 = NeumaierSum::new();
    let mut d_db2 = NeumaierSum::new();

    for dy in 0..h {
        let y = bbox_a.y + dy;
        let yc = (dy as f64) - cy_mid;
        let row_a = y * wa;
        for dx in 0..w {
            let x = bbox_a.x + dx;
            let xc = (dx as f64) - cx_mid;
            let (u, v) = forward_point(x as i64, y as i64, op, tx, ty);
            let va = pix_a[row_a + x] - ma;
            let vb = pix_b[(v as usize) * wb + (u as usize)] - mb;
            num.add(va * vb);
            da2.add(va * va);
            db2.add(vb * vb);

            let dva = va - ax * xc - ay * yc;
            let dvb = vb - bx * xc - by * yc;
            d_num.add(dva * dvb);
            d_da2.add(dva * dva);
            d_db2.add(dvb * dvb);
        }
    }

    let raw_da2 = da2.total().max(0.0);
    let raw_db2 = db2.total().max(0.0);
    let denom = det_sqrt(raw_da2 * raw_db2);
    if denom < 1e-12 {
        return None;
    }
    let ncc = (num.total() / denom).clamp(-1.0, 1.0);

    let det_da2 = d_da2.total().max(0.0);
    let det_db2 = d_db2.total().max(0.0);
    let det_denom = det_sqrt(det_da2 * det_db2);
    let detrended_ncc = if det_denom > 1e-12 {
        (d_num.total() / det_denom).clamp(-1.0, 1.0)
    } else {
        0.0
    };

    // Interior 3×3 high-pass detail NCC + non-parametric sign concordance
    // (strictly inside [1..w-1, 1..h-1] so zero outer leakage; sign concordance gives every
    // pixel equal weight so a single bright straight cut edge can never dominate the score!)
    let (high_pass_ncc, hp_sign_concordance) = if w >= 4 && h >= 4 {
        let hn = ((w - 2) * (h - 2)) as f64;
        let mut h_sa = NeumaierSum::new();
        let mut h_sb = NeumaierSum::new();
        for dy in 1..(h - 1) {
            let y = bbox_a.y + dy;
            let row_a = y * wa;
            for dx in 1..(w - 1) {
                let x = bbox_a.x + dx;
                let (u, v) = forward_point(x as i64, y as i64, op, tx, ty);
                h_sa.add(hp_a[row_a + x]);
                h_sb.add(hp_b[(v as usize) * wb + (u as usize)]);
            }
        }
        let h_ma = h_sa.total() / hn;
        let h_mb = h_sb.total() / hn;
        let mut h_num = NeumaierSum::new();
        let mut h_da2 = NeumaierSum::new();
        let mut h_db2 = NeumaierSum::new();
        let mut sign_agree = 0usize;
        let mut sign_total = 0usize;
        for dy in 1..(h - 1) {
            let y = bbox_a.y + dy;
            let row_a = y * wa;
            for dx in 1..(w - 1) {
                let x = bbox_a.x + dx;
                let (u, v) = forward_point(x as i64, y as i64, op, tx, ty);
                let hva = hp_a[row_a + x] - h_ma;
                let hvb = hp_b[(v as usize) * wb + (u as usize)] - h_mb;
                h_num.add(hva * hvb);
                h_da2.add(hva * hva);
                h_db2.add(hvb * hvb);
                if det_fabs(hva) > 1e-12 && det_fabs(hvb) > 1e-12 {
                    sign_total += 1;
                    let same = if ncc < 0.0 {
                        hva * hvb < 0.0
                    } else {
                        hva * hvb > 0.0
                    };
                    if same {
                        sign_agree += 1;
                    }
                }
            }
        }
        let h_denom = det_sqrt(h_da2.total().max(0.0) * h_db2.total().max(0.0));
        let hp_ncc = if h_denom > 1e-12 {
            (h_num.total() / h_denom).clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let conc = if sign_total > 0 {
            (sign_agree as f64) / (sign_total as f64)
        } else {
            0.0
        };
        (hp_ncc, conc)
    } else {
        (detrended_ncc, 1.0)
    };

    let std_a = det_sqrt(raw_da2 / n);
    let std_b = det_sqrt(raw_db2 / n);
    let ncc_sign = if ncc < 0.0 { -1.0 } else { 1.0 };
    let alpha = if std_a > 1e-12 {
        ncc_sign * (std_b / std_a)
    } else {
        ncc_sign
    };
    let beta = mb - alpha * ma;

    Some(RegionCorrelation {
        ncc,
        detrended_ncc,
        high_pass_ncc,
        hp_sign_concordance,
        alpha,
        beta,
        std_a,
        std_b,
        detrended_ratio_a: if raw_da2 > 1e-18 {
            (det_da2 / raw_da2).clamp(0.0, 1.0)
        } else {
            0.0
        },
        detrended_ratio_b: if raw_db2 > 1e-18 {
            (det_db2 / raw_db2).clamp(0.0, 1.0)
        } else {
            0.0
        },
    })
}

/// Fast exact NCC for an `s × s` square tile under `(op, tx, ty)` with `NeumaierSum`.
#[allow(clippy::too_many_arguments)]
fn compute_square_ncc(
    panel_a: &[f64],
    wa: usize,
    panel_b: &[f64],
    wb: usize,
    xa: usize,
    ya: usize,
    s: usize,
    op: DihedralTransform,
    tx: i64,
    ty: i64,
) -> Option<f64> {
    let n = (s * s) as f64;
    let mut sa = NeumaierSum::new();
    let mut sb = NeumaierSum::new();
    for dy in 0..s {
        let y = ya + dy;
        let row_a = y * wa;
        for dx in 0..s {
            let x = xa + dx;
            let (u, v) = forward_point(x as i64, y as i64, op, tx, ty);
            sa.add(panel_a[row_a + x]);
            sb.add(panel_b[(v as usize) * wb + (u as usize)]);
        }
    }
    let ma = sa.total() / n;
    let mb = sb.total() / n;
    let mut num = NeumaierSum::new();
    let mut da2 = NeumaierSum::new();
    let mut db2 = NeumaierSum::new();
    for dy in 0..s {
        let y = ya + dy;
        let row_a = y * wa;
        for dx in 0..s {
            let x = xa + dx;
            let (u, v) = forward_point(x as i64, y as i64, op, tx, ty);
            let va = panel_a[row_a + x] - ma;
            let vb = panel_b[(v as usize) * wb + (u as usize)] - mb;
            num.add(va * vb);
            da2.add(va * va);
            db2.add(vb * vb);
        }
    }
    let denom = det_sqrt(da2.total().max(0.0) * db2.total().max(0.0));
    if denom < 1e-12 {
        return None;
    }
    Some((num.total() / denom).clamp(-1.0, 1.0))
}

/// Linear `(step_x, step_y)` strides in target panel B's flat `row * wb + col` buffer
/// corresponding to `dx += 1` and `dy += 1` in source panel A under dihedral `op`.
#[inline]
fn dihedral_index_strides(op: DihedralTransform, wb: usize) -> (isize, isize) {
    let w = wb as isize;
    match op {
        DihedralTransform::Identity => (1, w),
        DihedralTransform::Rot90 => (w, -1),
        DihedralTransform::Rot180 => (-1, -w),
        DihedralTransform::Rot270 => (-w, 1),
        DihedralTransform::FlipH => (-1, w),
        DihedralTransform::FlipV => (1, -w),
        DihedralTransform::FlipHRot90 => (-w, -1),
        DihedralTransform::FlipVRot90 => (w, 1),
    }
}

/// Top-left `(off_u, off_v)` offset of the image of a `2×2` block `[(x, y)..=(x+1, y+1)]`
/// relative to `forward_point(x, y)` under dihedral `op` for O(1) `box2_pixels` lookup.
#[inline]
fn dihedral_box2_corner_offset(op: DihedralTransform) -> (i64, i64) {
    match op {
        DihedralTransform::Identity | DihedralTransform::FlipVRot90 => (0, 0),
        DihedralTransform::Rot90 | DihedralTransform::FlipH => (-1, 0),
        DihedralTransform::Rot270 | DihedralTransform::FlipV => (0, -1),
        DihedralTransform::Rot180 | DihedralTransform::FlipHRot90 => (-1, -1),
    }
}

/// Precompute a `w × h` 2×2 box-averaged plane (`box2[y*w + x] = avg of [x..=x+1, y..=y+1]`)
/// once per panel so `compute_coarse_square_ncc_box2` performs 1 load per coarse sample.
fn compute_box2_plane(pixels: &[f64], w: usize, h: usize) -> Vec<f64> {
    if w < 2 || h < 2 {
        return pixels.to_vec();
    }
    let mut out = vec![0.0_f64; w * h];
    for y in 0..(h - 1) {
        let r0 = y * w;
        let r1 = (y + 1) * w;
        for x in 0..(w - 1) {
            out[r0 + x] =
                0.25 * (pixels[r0 + x] + pixels[r0 + x + 1] + pixels[r1 + x] + pixels[r1 + x + 1]);
        }
        out[r0 + w - 1] = 0.5 * (pixels[r0 + w - 1] + pixels[r1 + w - 1]);
    }
    let rl = (h - 1) * w;
    for x in 0..(w - 1) {
        out[rl + x] = 0.5 * (pixels[rl + x] + pixels[rl + x + 1]);
    }
    out[rl + w - 1] = pixels[rl + w - 1];
    out
}

/// Fast deterministic `f64` NCC for local shift search in `refine_tile_alignment` (hoists
/// dihedral index strides outside the inner loop while keeping fixed deterministic summation
/// order for 0-bit Native<->WASM parity; accepted seeds are always re-verified with
/// `NeumaierSum` via `compute_region_correlation`).
#[allow(clippy::too_many_arguments)]
fn compute_square_ncc_fast(
    panel_a: &[f64],
    wa: usize,
    panel_b: &[f64],
    wb: usize,
    xa: usize,
    ya: usize,
    s: usize,
    op: DihedralTransform,
    tx: i64,
    ty: i64,
) -> Option<f64> {
    let n = (s * s) as f64;
    let (u0, v0) = forward_point(xa as i64, ya as i64, op, tx, ty);
    let (step_x, step_y) = dihedral_index_strides(op, wb);
    let mut row_b = (v0 as isize) * (wb as isize) + (u0 as isize);

    let mut sa = 0.0_f64;
    let mut sb = 0.0_f64;
    let mut saa = 0.0_f64;
    let mut sbb = 0.0_f64;
    let mut sab = 0.0_f64;
    for dy in 0..s {
        let row_a = (ya + dy) * wa + xa;
        let mut idx_b = row_b;
        for dx in 0..s {
            let va = panel_a[row_a + dx];
            let vb = panel_b[idx_b as usize];
            sa += va;
            sb += vb;
            saa += va * va;
            sbb += vb * vb;
            sab += va * vb;
            idx_b += step_x;
        }
        row_b += step_y;
    }
    let da2 = (saa - (sa * sa) / n).max(0.0);
    let db2 = (sbb - (sb * sb) / n).max(0.0);
    let denom = det_sqrt(da2 * db2);
    if denom < 1e-12 {
        return None;
    }
    Some(((sab - (sa * sb) / n) / denom).clamp(-1.0, 1.0))
}

/// Zero-allocation fast coarse NCC over precomputed 2×2 box-averaged planes (`box2_pixels`)
/// with hoisted dihedral index strides (1 load/cell instead of 4 + 4 `forward_point` calls).
#[allow(clippy::too_many_arguments)]
fn compute_coarse_square_ncc_box2(
    box2_a: &[f64],
    wa: usize,
    box2_b: &[f64],
    wb: usize,
    xa: usize,
    ya: usize,
    s: usize,
    op: DihedralTransform,
    tx: i64,
    ty: i64,
) -> Option<f64> {
    let cs = s / 2;
    if cs < 4 {
        return compute_square_ncc_fast(box2_a, wa, box2_b, wb, xa, ya, s, op, tx, ty);
    }
    let n = (cs * cs) as f64;
    let (u0, v0) = forward_point(xa as i64, ya as i64, op, tx, ty);
    let (off_u, off_v) = dihedral_box2_corner_offset(op);
    let (step_x, step_y) = dihedral_index_strides(op, wb);
    let step2_x = step_x * 2;
    let step2_y = step_y * 2;
    let mut row_b = ((v0 + off_v) as isize) * (wb as isize) + ((u0 + off_u) as isize);

    let mut sa = 0.0_f64;
    let mut sb = 0.0_f64;
    let mut saa = 0.0_f64;
    let mut sbb = 0.0_f64;
    let mut sab = 0.0_f64;

    for cy in 0..cs {
        let row_a = (ya + 2 * cy) * wa + xa;
        let mut idx_b = row_b;
        for cx in 0..cs {
            let va = box2_a[row_a + 2 * cx];
            let vb = box2_b[idx_b as usize];
            sa += va;
            sb += vb;
            saa += va * va;
            sbb += vb * vb;
            sab += va * vb;
            idx_b += step2_x;
        }
        row_b += step2_y;
    }
    let da2 = (saa - (sa * sa) / n).max(0.0);
    let db2 = (sbb - (sb * sb) / n).max(0.0);
    let denom = det_sqrt(da2 * db2);
    if denom < 1e-12 {
        return None;
    }
    Some(((sab - (sa * sb) / n) / denom).clamp(-1.0, 1.0))
}

/// Zero-`sqrt` squared-NCC version of `compute_coarse_square_ncc_box2` for Stage-1 alignment on
/// large panels (`>= 192px`). Returns `Some(r²)` in `[0.0, 1.0]` (or `Some(0.0)` when `num <= 0`
/// and `!allow_inverted`), eliminating all software `libm::sqrt` calls from coarse search.
#[allow(clippy::too_many_arguments)]
#[inline]
fn compute_coarse_square_r2_box2(
    box2_a: &[f64],
    wa: usize,
    box2_b: &[f64],
    wb: usize,
    xa: usize,
    ya: usize,
    s: usize,
    op: DihedralTransform,
    tx: i64,
    ty: i64,
    allow_inverted: bool,
) -> Option<f64> {
    let cs = s / 2;
    if cs < 4 {
        let v = compute_square_ncc_fast(box2_a, wa, box2_b, wb, xa, ya, s, op, tx, ty)?;
        let sc = if allow_inverted { det_fabs(v) } else { v };
        return Some(if sc > 0.0 { sc * sc } else { 0.0 });
    }
    let inv_n = 1.0_f64 / ((cs * cs) as f64);
    let (u0, v0) = forward_point(xa as i64, ya as i64, op, tx, ty);
    let (off_u, off_v) = dihedral_box2_corner_offset(op);
    let (step_x, step_y) = dihedral_index_strides(op, wb);
    let step2_x = step_x * 2;
    let step2_y = step_y * 2;
    let mut row_b = ((v0 + off_v) as isize) * (wb as isize) + ((u0 + off_u) as isize);

    let mut sa = 0.0_f64;
    let mut sb = 0.0_f64;
    let mut saa = 0.0_f64;
    let mut sbb = 0.0_f64;
    let mut sab = 0.0_f64;

    for cy in 0..cs {
        let row_a = (ya + 2 * cy) * wa + xa;
        let mut idx_b = row_b;
        for cx in 0..cs {
            let va = box2_a[row_a + 2 * cx];
            let vb = box2_b[idx_b as usize];
            sa += va;
            sb += vb;
            saa += va * va;
            sbb += vb * vb;
            sab += va * vb;
            idx_b += step2_x;
        }
        row_b += step2_y;
    }
    let da2 = (saa - (sa * sa) * inv_n).max(0.0);
    let db2 = (sbb - (sb * sb) * inv_n).max(0.0);
    let den = da2 * db2;
    if den < 1e-24 {
        return None;
    }
    let num = sab - (sa * sb) * inv_n;
    if !allow_inverted && num <= 0.0 {
        return Some(0.0);
    }
    Some(((num * num) / den).clamp(0.0, 1.0))
}

// ---------------------------------------------------------------------------
// Exact 2D-DCT pHash + 8-Dihedral dHash Engine
// ---------------------------------------------------------------------------

const DCT_N: usize = 32;
const DCT_K: usize = 8;
const PHASH_MASK: u64 = 0x7FFF_FFFF_FFFF_FFFF;

/// Compute isotropic, $D_4$-invariant 5×5 band-pass detail residual `I - mean_5x5(I)`
/// on interior `[2..w-2, 2..h-2]` of `bbox_a` vs its forward-mapped image in Panel B.
/// Unlike 3×3 high-pass (which is dominated by single-pixel Nyquist noise wiped out by
/// JPEG 8×8 DCT quantization and mild sensor noise), 5×5 band-pass preserves true
/// cellular/histological/blot structure under JPEG Q=60..90 and noise while rejecting
/// smooth illumination ramps.
fn compute_band_pass5_ncc(
    panel_a: &PreparedPanel<'_>,
    panel_b: &PreparedPanel<'_>,
    bbox_a: BBox2D,
    op: DihedralTransform,
    tx: i64,
    ty: i64,
    ncc_sign: f64,
) -> (f64, f64) {
    let w = bbox_a.width;
    let h = bbox_a.height;
    if w < 8 || h < 8 {
        return (0.0, 0.0);
    }
    let wa = panel_a.width;
    let wb = panel_b.width;
    let pix_a = &panel_a.pixels;
    let pix_b = &panel_b.pixels;

    // Extract aligned local patches so 5x5 box mean commutes exactly with all D4 transforms
    // and has zero leakage across bbox boundaries.
    let mut pa = vec![0.0_f64; w * h];
    let mut pb = vec![0.0_f64; w * h];
    for dy in 0..h {
        let y = bbox_a.y + dy;
        let row_a = y * wa;
        let out_row = dy * w;
        for dx in 0..w {
            let x = bbox_a.x + dx;
            let (u, v) = forward_point(x as i64, y as i64, op, tx, ty);
            pa[out_row + dx] = pix_a[row_a + x];
            pb[out_row + dx] = pix_b[(v as usize) * wb + (u as usize)];
        }
    }

    let iw = w - 4;
    let ih = h - 4;
    let n = (iw * ih) as f64;
    let mut ba = vec![0.0_f64; iw * ih];
    let mut bb = vec![0.0_f64; iw * ih];
    let mut sa = NeumaierSum::new();
    let mut sb = NeumaierSum::new();

    for y in 2..(h - 2) {
        let iy = (y - 2) * iw;
        for x in 2..(w - 2) {
            let mut sum_a = 0.0;
            let mut sum_b = 0.0;
            for ky in (y - 2)..=(y + 2) {
                let r = ky * w;
                for kx in (x - 2)..=(x + 2) {
                    sum_a += pa[r + kx];
                    sum_b += pb[r + kx];
                }
            }
            let va = pa[y * w + x] - sum_a * (1.0 / 25.0);
            let vb = pb[y * w + x] - sum_b * (1.0 / 25.0);
            ba[iy + (x - 2)] = va;
            bb[iy + (x - 2)] = vb;
            sa.add(va);
            sb.add(vb);
        }
    }

    let ma = sa.total() / n;
    let mb = sb.total() / n;
    let mut num = NeumaierSum::new();
    let mut da2 = NeumaierSum::new();
    let mut db2 = NeumaierSum::new();
    let mut agree = 0usize;
    let mut total = 0usize;
    for k in 0..(iw * ih) {
        let va = ba[k] - ma;
        let vb = bb[k] - mb;
        num.add(va * vb);
        da2.add(va * va);
        db2.add(vb * vb);
        if det_fabs(va) > 1e-12 && det_fabs(vb) > 1e-12 {
            total += 1;
            let same = if ncc_sign < 0.0 {
                va * vb < 0.0
            } else {
                va * vb > 0.0
            };
            if same {
                agree += 1;
            }
        }
    }
    let denom = det_sqrt(da2.total().max(0.0) * db2.total().max(0.0));
    let bp_ncc = if denom > 1e-12 {
        (num.total() / denom).clamp(-1.0, 1.0)
    } else {
        0.0
    };
    let conc = if total > 0 {
        (agree as f64) / (total as f64)
    } else {
        0.0
    };
    (bp_ncc, conc)
}

/// 2D structural complexity metrics for a rectangular region:
/// - `isotropy`: `lambda_2 / lambda_1` of the interior 2×2 gradient structure tensor (`[0, 1]`).
///   1D straight lines, gutters, borders, and scale bars have `isotropy < 0.05`.
/// - `active_cells`: number of cells in a 4×4 spatial sub-grid with `std >= min_cell_std`.
/// - `active_rows`, `active_cols`: number of distinct rows/columns in the 4×4 grid that contain
///   at least one active cell (a horizontal scale bar occupies only 1 row!).
struct RegionStructure {
    isotropy: f64,
    active_cells: usize,
    active_rows: usize,
    active_cols: usize,
}

fn compute_region_structure(
    pixels: &[f64],
    img_w: usize,
    bbox: BBox2D,
    min_cell_std: f64,
) -> RegionStructure {
    if bbox.width < 4 || bbox.height < 4 {
        return RegionStructure {
            isotropy: 0.0,
            active_cells: 0,
            active_rows: 0,
            active_cols: 0,
        };
    }

    let mut sxx = NeumaierSum::new();
    let mut syy = NeumaierSum::new();
    let mut sxy = NeumaierSum::new();
    for dy in 1..(bbox.height - 1) {
        let y = bbox.y + dy;
        let r_up = (y - 1) * img_w;
        let r_mid = y * img_w;
        let r_dn = (y + 1) * img_w;
        for dx in 1..(bbox.width - 1) {
            let x = bbox.x + dx;
            let gx = pixels[r_mid + x + 1] - pixels[r_mid + x - 1];
            let gy = pixels[r_dn + x] - pixels[r_up + x];
            sxx.add(gx * gx);
            syy.add(gy * gy);
            sxy.add(gx * gy);
        }
    }
    let xx = sxx.total().max(0.0);
    let yy = syy.total().max(0.0);
    let xy = sxy.total();
    let tr = xx + yy;
    let isotropy = if tr > 1e-12 {
        let det = (xx * yy - xy * xy).max(0.0);
        let disc = det_sqrt((tr * tr - 4.0 * det).max(0.0));
        let l1 = 0.5 * (tr + disc);
        let l2 = 0.5 * (tr - disc).max(0.0);
        if l1 > 1e-12 {
            (l2 / l1).clamp(0.0, 1.0)
        } else {
            0.0
        }
    } else {
        0.0
    };

    let mut row_mask = 0u8;
    let mut col_mask = 0u8;
    let mut active_cells = 0usize;
    let min_var = min_cell_std * min_cell_std;
    for gy in 0..4usize {
        let y0 = bbox.y + (gy * bbox.height) / 4;
        let y1 = bbox.y + (((gy + 1) * bbox.height) / 4).max((gy * bbox.height) / 4 + 1);
        for gx in 0..4usize {
            let x0 = bbox.x + (gx * bbox.width) / 4;
            let x1 = bbox.x + (((gx + 1) * bbox.width) / 4).max((gx * bbox.width) / 4 + 1);
            let cnt = ((y1 - y0) * (x1 - x0)) as f64;
            if cnt <= 1.0 {
                continue;
            }
            let mut sum = 0.0;
            for y in y0..y1 {
                let r = y * img_w;
                for x in x0..x1 {
                    sum += pixels[r + x];
                }
            }
            let mean = sum / cnt;
            let mut ss = 0.0;
            for y in y0..y1 {
                let r = y * img_w;
                for x in x0..x1 {
                    let d = pixels[r + x] - mean;
                    ss += d * d;
                }
            }
            if (ss / cnt) >= min_var {
                active_cells += 1;
                row_mask |= 1u8 << gy;
                col_mask |= 1u8 << gx;
            }
        }
    }

    RegionStructure {
        isotropy,
        active_cells,
        active_rows: row_mask.count_ones() as usize,
        active_cols: col_mask.count_ones() as usize,
    }
}

/// Automatically segment a multi-panel composite publication figure (single image containing
/// two or more panels separated by uniform white or pure-black canvas gutters, optional panel
/// letters A-F, and optional 1-2px panel frame boxes) into its constituent sub-panel bounding
/// boxes. Returns an empty vector if the image is a single panel (never splits single
/// brightfield/H&E slides with uneven white glass background or sparse dark fluorescence images).
fn segment_composite_subpanels(pixels: &[f64], w: usize, h: usize) -> Vec<BBox2D> {
    // A multi-panel composite figure with >=2 panels + gutters is always >= 360px on its longer axis
    if w < 200 || h < 200 || w.max(h) < 360 {
        return Vec::new();
    }
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    for &v in pixels {
        if v < min_v {
            min_v = v;
        }
        if v > max_v {
            max_v = v;
        }
    }
    let range = max_v - min_v;
    if !range.is_finite() || range <= 1e-6 {
        return Vec::new();
    }

    // Sample the 2-pixel outer perimeter to determine if the figure sits on a uniform page canvas
    let mut border_vals = Vec::with_capacity(4 * (w + h));
    for x in 0..w {
        border_vals.push(pixels[x]);
        border_vals.push(pixels[w + x]);
        border_vals.push(pixels[(h - 2) * w + x]);
        border_vals.push(pixels[(h - 1) * w + x]);
    }
    for y in 2..(h - 2) {
        let r = y * w;
        border_vals.push(pixels[r]);
        border_vals.push(pixels[r + 1]);
        border_vals.push(pixels[r + w - 2]);
        border_vals.push(pixels[r + w - 1]);
    }
    let edge_bg = median_f64(&border_vals).unwrap_or(0.0);
    // Scale-invariant tolerance works identically on [0,1] float32, [0,255] u8, and [0,65535] u16.
    let tol = (0.03 * range).max(1e-6);
    let strict_tol = (0.005 * range).max(1e-6);
    let border_match = border_vals
        .iter()
        .filter(|&&v| det_fabs(v - edge_bg) <= tol)
        .count();
    let border_match_strict = border_vals
        .iter()
        .filter(|&&v| det_fabs(v - edge_bg) <= strict_tol)
        .count();
    let is_bright_bg = edge_bg >= min_v + 0.92 * range;
    let is_dark_bg = edge_bg <= min_v + 0.08 * range;

    // Fast path for unpadded multi-panel composites (e.g., 6px white gutters without an outer
    // page border, or 0px-gutter abutting regular grids such as 1x3, 1x4, 2x2, 2x3).
    if border_match * 100 < border_vals.len() * 92 || (!is_bright_bg && !is_dark_bg) {
        let unpadded =
            segment_unpadded_internal_gutter_subpanels(pixels, w, h, min_v, max_v, range);
        if unpadded.len() >= 2 {
            return unpadded;
        }
        return segment_zero_gutter_grid_subpanels(pixels, w, h, min_v, range);
    }

    let is_gutter_row = |x0: usize, x1: usize, y: usize| -> bool {
        let len = x1.saturating_sub(x0);
        if len < 16 {
            return false;
        }
        let r = y * w;
        let mut bg_cnt = 0usize;
        let mut smooth_cnt = 0usize;
        let d_tol = tol * 0.5;
        for x in x0..x1 {
            if det_fabs(pixels[r + x] - edge_bg) <= tol {
                bg_cnt += 1;
            }
            if x > x0 && det_fabs(pixels[r + x] - pixels[r + x - 1]) <= d_tol {
                smooth_cnt += 1;
            }
        }
        bg_cnt * 100 >= len * 90 && smooth_cnt * 100 >= (len - 1) * 90
    };

    let is_gutter_col = |y0: usize, y1: usize, x: usize| -> bool {
        let len = y1.saturating_sub(y0);
        if len < 16 {
            return false;
        }
        let mut bg_cnt = 0usize;
        let mut smooth_cnt = 0usize;
        let d_tol = tol * 0.5;
        for y in y0..y1 {
            let v = pixels[y * w + x];
            if det_fabs(v - edge_bg) <= tol {
                bg_cnt += 1;
            }
            if y > y0 && det_fabs(v - pixels[(y - 1) * w + x]) <= d_tol {
                smooth_cnt += 1;
            }
        }
        bg_cnt * 100 >= len * 90 && smooth_cnt * 100 >= (len - 1) * 90
    };

    // Trim leading/trailing uniform gutter rows & cols from a box
    let trim_outer = |mut bx: BBox2D| -> Option<BBox2D> {
        let mut x0 = bx.x;
        let mut x1 = bx.x1();
        let mut y0 = bx.y;
        let mut y1 = bx.y1();
        while y0 < y1 && is_gutter_row(x0, x1, y0) {
            y0 += 1;
        }
        while y1 > y0 && is_gutter_row(x0, x1, y1 - 1) {
            y1 -= 1;
        }
        while x0 < x1 && is_gutter_col(y0, y1, x0) {
            x0 += 1;
        }
        while x1 > x0 && is_gutter_col(y0, y1, x1 - 1) {
            x1 -= 1;
        }
        if x1.saturating_sub(x0) < 56 || y1.saturating_sub(y0) < 56 {
            return None;
        }
        bx = BBox2D::new(x0, y0, x1 - x0, y1 - y0);
        Some(bx)
    };

    // Split a 1D boolean mask (true = gutter) into non-gutter segments separated by >=4px gutters
    let split_mask =
        |mask: &[bool], base: usize, min_seg: usize, min_gap: usize| -> Vec<(usize, usize)> {
            let n = mask.len();
            let mut segs: Vec<(usize, usize)> = Vec::new();
            let mut cur_start: Option<usize> = None;
            let mut i = 0usize;
            while i < n {
                if !mask[i] {
                    if cur_start.is_none() {
                        cur_start = Some(i);
                    }
                    i += 1;
                } else {
                    let g0 = i;
                    while i < n && mask[i] {
                        i += 1;
                    }
                    let gap = i - g0;
                    if gap >= min_gap {
                        if let Some(s0) = cur_start.take() {
                            if g0.saturating_sub(s0) >= min_seg {
                                segs.push((base + s0, base + g0));
                            }
                        }
                    }
                }
            }
            if let Some(s0) = cur_start {
                if n.saturating_sub(s0) >= min_seg {
                    segs.push((base + s0, base + n));
                }
            }
            segs
        };

    let Some(root) = trim_outer(BBox2D::new(0, 0, w, h)) else {
        let unpadded =
            segment_unpadded_internal_gutter_subpanels(pixels, w, h, min_v, max_v, range);
        if unpadded.len() >= 2 {
            return unpadded;
        }
        return segment_zero_gutter_grid_subpanels(pixels, w, h, min_v, range);
    };

    let mut queue = VecDeque::new();
    queue.push_back((root, 0usize));
    let mut leaves: Vec<BBox2D> = Vec::new();

    while let Some((cur, depth)) = queue.pop_front() {
        if depth >= 4 || leaves.len() >= 16 {
            leaves.push(cur);
            continue;
        }
        let row_mask: Vec<bool> = (cur.y..cur.y1())
            .map(|y| is_gutter_row(cur.x, cur.x1(), y))
            .collect();
        let y_segs = split_mask(&row_mask, cur.y, 56, 4);
        if y_segs.len() >= 2 {
            for (sy0, sy1) in y_segs {
                if let Some(sub) = trim_outer(BBox2D::new(cur.x, sy0, cur.width, sy1 - sy0)) {
                    queue.push_back((sub, depth + 1));
                }
            }
            continue;
        }
        let col_mask: Vec<bool> = (cur.x..cur.x1())
            .map(|x| is_gutter_col(cur.y, cur.y1(), x))
            .collect();
        let x_segs = split_mask(&col_mask, cur.x, 56, 4);
        if x_segs.len() >= 2 {
            for (sx0, sx1) in x_segs {
                if let Some(sub) = trim_outer(BBox2D::new(sx0, cur.y, sx1 - sx0, cur.height)) {
                    queue.push_back((sub, depth + 1));
                }
            }
            continue;
        }
        leaves.push(cur);
    }

    if leaves.len() < 2 {
        let unpadded =
            segment_unpadded_internal_gutter_subpanels(pixels, w, h, min_v, max_v, range);
        if unpadded.len() >= 2 {
            return unpadded;
        }
        return segment_zero_gutter_grid_subpanels(pixels, w, h, min_v, range);
    }

    // Detect strict digital-canvas regular grid on dark outer borders (e.g., 2x2 fluorescence
    // composite on 100%-flat pure black outer pad + >=4px pure black internal gutters) so
    // dark-background fluorescence composites are split cleanly while single sparse dark
    // fluorescence images with natural camera noise are NEVER split.
    let dark_digital_regular_grid = !is_bright_bg
        && leaves.len() >= 2
        && border_match_strict * 100 >= border_vals.len() * 98
        && root.x >= 4
        && root.y >= 4
        && w.saturating_sub(root.x1()) >= 4
        && h.saturating_sub(root.y1()) >= 4
        && leaves.iter().all(|b| b.width >= 96 && b.height >= 96)
        && {
            let w0 = leaves[0].width;
            let h0 = leaves[0].height;
            let same_dims = leaves
                .iter()
                .all(|b| b.width.abs_diff(w0) <= 4 && b.height.abs_diff(h0) <= 4);
            let mut has_strict_internal_gutter = false;
            // Check that at least one internal horizontal or vertical gutter stripe between leaves
            // is >=4px wide with >=99% pixels strictly constant at edge_bg.
            let mut row_strict_run = 0usize;
            for y in root.y..root.y1() {
                let r = y * w;
                let mut ok = 0usize;
                for x in root.x..root.x1() {
                    if det_fabs(pixels[r + x] - edge_bg) <= strict_tol {
                        ok += 1;
                    }
                }
                if ok * 1000 >= root.width * 990 {
                    row_strict_run += 1;
                    if row_strict_run >= 4 {
                        has_strict_internal_gutter = true;
                        break;
                    }
                } else {
                    row_strict_run = 0;
                }
            }
            if !has_strict_internal_gutter {
                let mut col_strict_run = 0usize;
                for x in root.x..root.x1() {
                    let mut ok = 0usize;
                    for y in root.y..root.y1() {
                        if det_fabs(pixels[y * w + x] - edge_bg) <= strict_tol {
                            ok += 1;
                        }
                    }
                    if ok * 1000 >= root.height * 990 {
                        col_strict_run += 1;
                        if col_strict_run >= 4 {
                            has_strict_internal_gutter = true;
                            break;
                        }
                    } else {
                        col_strict_run = 0;
                    }
                }
            }
            same_dims && has_strict_internal_gutter
        };

    // Peel optional 1-2px solid frame border lines tightly around each sub-panel and validate
    let mut valid_subs: Vec<BBox2D> = Vec::new();
    for mut sub in leaves {
        // Peel up to 2px of uniform frame/border or leftover gutter margin
        for _ in 0..2 {
            if sub.width < 68 || sub.height < 68 {
                break;
            }
            let edge_row_is_frame = |y: usize, adj_y: usize, x0: usize, x1: usize| -> bool {
                let len = x1 - x0;
                let mut diff_cnt = 0usize;
                let mut vals = Vec::with_capacity(len);
                for x in x0..x1 {
                    let v = pixels[y * w + x];
                    vals.push(v);
                    if det_fabs(v - pixels[adj_y * w + x]) >= 0.12 * range {
                        diff_cnt += 1;
                    }
                }
                let med = median_f64(&vals).unwrap_or(0.0);
                let flat = vals.iter().filter(|&&v| det_fabs(v - med) <= tol).count();
                flat * 100 >= len * 85
                    && (det_fabs(med - edge_bg) <= tol || diff_cnt * 100 >= len * 60)
            };
            let edge_col_is_frame = |x: usize, adj_x: usize, y0: usize, y1: usize| -> bool {
                let len = y1 - y0;
                let mut diff_cnt = 0usize;
                let mut vals = Vec::with_capacity(len);
                for y in y0..y1 {
                    let v = pixels[y * w + x];
                    vals.push(v);
                    if det_fabs(v - pixels[y * w + adj_x]) >= 0.12 * range {
                        diff_cnt += 1;
                    }
                }
                let med = median_f64(&vals).unwrap_or(0.0);
                let flat = vals.iter().filter(|&&v| det_fabs(v - med) <= tol).count();
                flat * 100 >= len * 85
                    && (det_fabs(med - edge_bg) <= tol || diff_cnt * 100 >= len * 60)
            };
            let mut peeled = false;
            if edge_row_is_frame(sub.y, sub.y + 1, sub.x, sub.x1()) {
                sub.y += 1;
                sub.height -= 1;
                peeled = true;
            }
            if sub.height >= 64 && edge_row_is_frame(sub.y1() - 1, sub.y1() - 2, sub.x, sub.x1()) {
                sub.height -= 1;
                peeled = true;
            }
            if sub.width >= 64 && edge_col_is_frame(sub.x, sub.x + 1, sub.y, sub.y1()) {
                sub.x += 1;
                sub.width -= 1;
                peeled = true;
            }
            if sub.width >= 64 && edge_col_is_frame(sub.x1() - 1, sub.x1() - 2, sub.y, sub.y1()) {
                sub.width -= 1;
                peeled = true;
            }
            if !peeled {
                break;
            }
        }

        if sub.width < 64 || sub.height < 64 {
            continue;
        }
        // For dark-background images, require EITHER crisp rectangular edges along sub-panel
        // boundaries OR a verified strict digital-canvas regular grid so sparse dark fluorescence
        // images with empty inter-cell gaps are NEVER erroneously split.
        if !is_bright_bg && !dark_digital_regular_grid {
            let mut edge_non_bg = 0usize;
            let mut edge_tot = 0usize;
            for x in sub.x..sub.x1() {
                edge_tot += 2;
                if det_fabs(pixels[sub.y * w + x] - edge_bg) > tol {
                    edge_non_bg += 1;
                }
                if det_fabs(pixels[(sub.y1() - 1) * w + x] - edge_bg) > tol {
                    edge_non_bg += 1;
                }
            }
            for y in sub.y..sub.y1() {
                edge_tot += 2;
                if det_fabs(pixels[y * w + sub.x] - edge_bg) > tol {
                    edge_non_bg += 1;
                }
                if det_fabs(pixels[y * w + (sub.x1() - 1)] - edge_bg) > tol {
                    edge_non_bg += 1;
                }
            }
            if edge_non_bg * 100 < edge_tot * 65 {
                valid_subs.clear();
                break;
            }
        }

        // Verify sub-panel has non-trivial interior texture (scale-invariant floor 0.006 * range)
        let n = (sub.width * sub.height) as f64;
        let mut sum = 0.0;
        for y in sub.y..sub.y1() {
            let r = y * w;
            for x in sub.x..sub.x1() {
                sum += pixels[r + x];
            }
        }
        let mean = sum / n;
        let mut ss = 0.0;
        for y in sub.y..sub.y1() {
            let r = y * w;
            for x in sub.x..sub.x1() {
                let d = pixels[r + x] - mean;
                ss += d * d;
            }
        }
        if det_sqrt((ss / n).max(0.0)) >= 0.006 * range {
            valid_subs.push(sub);
        }
    }

    if valid_subs.len() >= 2 {
        valid_subs.sort();
        valid_subs
    } else {
        let unpadded =
            segment_unpadded_internal_gutter_subpanels(pixels, w, h, min_v, max_v, range);
        if unpadded.len() >= 2 {
            return unpadded;
        }
        segment_zero_gutter_grid_subpanels(pixels, w, h, min_v, range)
    }
}

/// Split unpadded multi-panel composites (e.g., >=5 px flat bright/white, black, or mid-gray
/// internal gutters separating panels without an outer page border) into their constituent
/// sub-panel bounding boxes. Uses `min_gap >= 5` so narrow 1-3 px Western blot splice gaps are
/// never mistaken for publication panel gutters.
fn segment_unpadded_internal_gutter_subpanels(
    pixels: &[f64],
    w: usize,
    h: usize,
    min_v: f64,
    _max_v: f64,
    range: f64,
) -> Vec<BBox2D> {
    if w < 200 || h < 200 || w.max(h) < 360 || !range.is_finite() || range <= 1e-6 {
        return Vec::new();
    }
    let bright_floor = min_v + 0.80 * range;
    let tol_bright = (0.012 * range).max(1e-6);
    let d_tol_bright = (0.006 * range).max(1e-6);
    let tol_strict = (0.005 * range).max(1e-6);
    let d_tol_strict = (0.003 * range).max(1e-6);

    let try_split = |bright_only: bool| -> Vec<BBox2D> {
        let flat_gutter_row_val = |x0: usize, x1: usize, y: usize| -> Option<(f64, bool)> {
            let len = x1.saturating_sub(x0);
            if len < 32 {
                return None;
            }
            let r = y * w;
            let ref_v = median_f64(&pixels[r + x0..r + x1]).unwrap_or(0.0);
            let is_bright = ref_v >= bright_floor;
            if bright_only && !is_bright {
                return None;
            }
            let (t, dt, pct_req) = if is_bright {
                (tol_bright, d_tol_bright, 980usize)
            } else {
                (tol_strict, d_tol_strict, 995usize)
            };
            let mut flat_cnt = 0usize;
            let mut smooth_cnt = 0usize;
            for x in x0..x1 {
                if det_fabs(pixels[r + x] - ref_v) <= t {
                    flat_cnt += 1;
                }
                if x > x0 && det_fabs(pixels[r + x] - pixels[r + x - 1]) <= dt {
                    smooth_cnt += 1;
                }
            }
            if flat_cnt * 1000 >= len * pct_req && smooth_cnt * 1000 >= (len - 1) * pct_req {
                Some((ref_v, is_bright))
            } else {
                None
            }
        };

        let flat_gutter_col_val = |y0: usize, y1: usize, x: usize| -> Option<(f64, bool)> {
            let len = y1.saturating_sub(y0);
            if len < 32 {
                return None;
            }
            let mut vals = Vec::with_capacity(len);
            for y in y0..y1 {
                vals.push(pixels[y * w + x]);
            }
            let ref_v = median_f64(&vals).unwrap_or(0.0);
            let is_bright = ref_v >= bright_floor;
            if bright_only && !is_bright {
                return None;
            }
            let (t, dt, pct_req) = if is_bright {
                (tol_bright, d_tol_bright, 980usize)
            } else {
                (tol_strict, d_tol_strict, 995usize)
            };
            let mut flat_cnt = 0usize;
            let mut smooth_cnt = 0usize;
            for (i, &v) in vals.iter().enumerate() {
                if det_fabs(v - ref_v) <= t {
                    flat_cnt += 1;
                }
                if i > 0 && det_fabs(v - vals[i - 1]) <= dt {
                    smooth_cnt += 1;
                }
            }
            if flat_cnt * 1000 >= len * pct_req && smooth_cnt * 1000 >= (len - 1) * pct_req {
                Some((ref_v, is_bright))
            } else {
                None
            }
        };

        let split_mask = |mask: &[Option<(f64, bool)>],
                          base: usize,
                          min_seg: usize,
                          min_gap: usize|
         -> (Vec<(usize, usize)>, bool) {
            let n = mask.len();
            let mut segs = Vec::new();
            let mut cur_start: Option<usize> = None;
            let mut used_non_bright = false;
            let mut i = 0usize;
            while i < n {
                let Some((g_ref, is_bright)) = mask[i] else {
                    if cur_start.is_none() {
                        cur_start = Some(i);
                    }
                    i += 1;
                    continue;
                };
                let g_tol = if is_bright { tol_bright } else { tol_strict };
                let g0 = i;
                while i < n {
                    if let Some((v, _)) = mask[i] {
                        if det_fabs(v - g_ref) <= g_tol {
                            i += 1;
                            continue;
                        }
                    }
                    break;
                }
                if i - g0 >= min_gap {
                    if !is_bright {
                        used_non_bright = true;
                    }
                    if let Some(s0) = cur_start.take() {
                        if g0.saturating_sub(s0) >= min_seg {
                            segs.push((base + s0, base + g0));
                        }
                    }
                } else if cur_start.is_none() {
                    cur_start = Some(g0);
                }
            }
            if let Some(s0) = cur_start {
                if n.saturating_sub(s0) >= min_seg {
                    segs.push((base + s0, base + n));
                }
            }
            (segs, used_non_bright)
        };

        let mut queue = VecDeque::new();
        queue.push_back((BBox2D::new(0, 0, w, h), 0usize));
        let mut leaves = Vec::new();
        let mut any_non_bright_split = false;
        while let Some((cur, depth)) = queue.pop_front() {
            if depth >= 4 || leaves.len() >= 16 {
                leaves.push(cur);
                continue;
            }
            let row_mask: Vec<Option<(f64, bool)>> = (cur.y..cur.y1())
                .map(|y| flat_gutter_row_val(cur.x, cur.x1(), y))
                .collect();
            let (y_segs, y_nb) = split_mask(&row_mask, cur.y, 64, 5);
            if y_segs.len() >= 2 {
                any_non_bright_split |= y_nb;
                for (sy0, sy1) in y_segs {
                    queue.push_back((BBox2D::new(cur.x, sy0, cur.width, sy1 - sy0), depth + 1));
                }
                continue;
            }
            let col_mask: Vec<Option<(f64, bool)>> = (cur.x..cur.x1())
                .map(|x| flat_gutter_col_val(cur.y, cur.y1(), x))
                .collect();
            let (x_segs, x_nb) = split_mask(&col_mask, cur.x, 64, 5);
            if x_segs.len() >= 2 {
                any_non_bright_split |= x_nb;
                for (sx0, sx1) in x_segs {
                    queue.push_back((BBox2D::new(sx0, cur.y, sx1 - sx0, cur.height), depth + 1));
                }
                continue;
            }
            leaves.push(cur);
        }

        if leaves.len() < 2 {
            return Vec::new();
        }

        // For non-bright (black or mid-gray) unpadded internal gutters, require either a regular
        // grid of equal-sized sub-panels (>=128x128) OR a crisp contrast step along internal borders
        // so single dark sparse fluorescence images are never split by random empty gaps.
        if any_non_bright_split {
            let w0 = leaves[0].width;
            let h0 = leaves[0].height;
            let regular_grid = leaves.iter().all(|b| {
                b.width >= 128
                    && b.height >= 128
                    && b.width.abs_diff(w0) <= 4
                    && b.height.abs_diff(h0) <= 4
            });
            if !regular_grid {
                let mut strong_border_edges = 0usize;
                for b in &leaves {
                    let mut diff_ok = 0usize;
                    let mut tot = 0usize;
                    if b.y > 0 {
                        for x in b.x..b.x1() {
                            tot += 1;
                            if det_fabs(pixels[b.y * w + x] - pixels[(b.y - 1) * w + x])
                                >= 0.10 * range
                            {
                                diff_ok += 1;
                            }
                        }
                    }
                    if b.x > 0 {
                        for y in b.y..b.y1() {
                            tot += 1;
                            if det_fabs(pixels[y * w + b.x] - pixels[y * w + (b.x - 1)])
                                >= 0.10 * range
                            {
                                diff_ok += 1;
                            }
                        }
                    }
                    if tot > 0 && diff_ok * 100 >= tot * 60 {
                        strong_border_edges += 1;
                    }
                }
                if strong_border_edges < leaves.len().saturating_sub(1) {
                    return Vec::new();
                }
            }
        }

        let mut valid = Vec::new();
        for sub in leaves {
            if sub.width < 64 || sub.height < 64 {
                continue;
            }
            let n = (sub.width * sub.height) as f64;
            let mut sum = 0.0;
            for y in sub.y..sub.y1() {
                let r = y * w;
                for x in sub.x..sub.x1() {
                    sum += pixels[r + x];
                }
            }
            let mean = sum / n;
            let mut ss = 0.0;
            for y in sub.y..sub.y1() {
                let r = y * w;
                for x in sub.x..sub.x1() {
                    let d = pixels[r + x] - mean;
                    ss += d * d;
                }
            }
            if det_sqrt((ss / n).max(0.0)) >= 0.002 * range {
                valid.push(sub);
            }
        }
        if valid.len() >= 2 {
            valid.sort();
            valid
        } else {
            Vec::new()
        }
    };

    // Prefer bright (white) publication gutters first so dark/gray zoom-out canvas margins inside
    // a panel never interfere with splitting an unpadded white-gutter composite!
    let bright_split = try_split(true);
    if bright_split.len() >= 2 {
        bright_split
    } else {
        try_split(false)
    }
}

/// Fraction of interior pixels in `bbox` whose local gradient `|gx| + |gy|` exceeds `0.04 * range`,
/// plus the region median intensity. Distinguishes densely textured microscopy/histology panels
/// (`act >= 0.22`) from smooth-membrane Western blots (`act <= 0.12`).
fn region_texture_activity_and_median(
    pixels: &[f64],
    w: usize,
    bbox: BBox2D,
    range: f64,
) -> (f64, f64) {
    if bbox.width < 4 || bbox.height < 4 || range <= 1e-12 {
        return (0.0, 0.0);
    }
    let thr = 0.04 * range;
    let mut active = 0usize;
    let mut total = 0usize;
    let step = if bbox.width * bbox.height > 80_000 {
        2
    } else {
        1
    };
    let mut sample_vals =
        Vec::with_capacity(((bbox.width / step) + 1) * ((bbox.height / step) + 1));
    let mut y = bbox.y + 1;
    while y + 1 < bbox.y1() {
        let r_cur = y * w;
        let r_prev = (y - 1) * w;
        let mut x = bbox.x + 1;
        while x + 1 < bbox.x1() {
            let v = pixels[r_cur + x];
            sample_vals.push(v);
            let g = det_fabs(v - pixels[r_cur + x - 1]) + det_fabs(v - pixels[r_prev + x]);
            if g > thr {
                active += 1;
            }
            total += 1;
            x += step;
        }
        y += step;
    }
    let act = if total > 0 {
        (active as f64) / (total as f64)
    } else {
        0.0
    };
    let med = median_f64(&sample_vals).unwrap_or(0.0);
    (act, med)
}

#[derive(Debug, Clone, Copy)]
struct AbutmentEvidence {
    strong: bool,
    extreme: bool,
    mirror: bool,
    dark_pair: bool,
}

fn evaluate_zero_gutter_line(
    pixels: &[f64],
    w: usize,
    h: usize,
    pos: usize,
    vertical: bool,
    min_v: f64,
    range: f64,
) -> AbutmentEvidence {
    let axis_len = if vertical { w } else { h };
    let span_len = if vertical { h } else { w };
    if pos < 8 || pos + 8 >= axis_len || span_len < 64 || !range.is_finite() || range <= 1e-6 {
        return AbutmentEvidence {
            strong: false,
            extreme: false,
            mirror: false,
            dark_pair: false,
        };
    }

    let get_px = |a: usize, s: usize| -> f64 {
        if vertical {
            pixels[s * w + a]
        } else {
            pixels[a * w + s]
        }
    };

    // Scale-invariant floors (identical relative thresholds across [0,1], [0,255], [0,65535])
    let floor_small = 0.001 * range;
    let floor_q = 0.0024 * range;
    let floor_med = 0.006 * range;
    let floor_mean = 0.005 * range;
    let floor_p85 = 0.018 * range;
    let floor_mirror = 0.003 * range;

    // Check ±1 px around exact grid division to tolerate 1-px rounding
    let mut best = AbutmentEvidence {
        strong: false,
        extreme: false,
        mirror: false,
        dark_pair: false,
    };
    let mut diffs = Vec::with_capacity(span_len);
    let mut left_vals = Vec::with_capacity(span_len);
    let mut right_vals = Vec::with_capacity(span_len);

    for cand in [pos, pos - 1, pos + 1] {
        if cand < 7 || cand + 7 >= axis_len {
            continue;
        }
        let mut meds = [0.0_f64; 13];
        let mut means = [0.0_f64; 13];
        let mut p85s = [0.0_f64; 13];
        for (idx, cx) in ((cand - 6)..=(cand + 6)).enumerate() {
            diffs.clear();
            let mut sum = 0.0;
            for s in 0..span_len {
                let d = det_fabs(get_px(cx, s) - get_px(cx - 1, s));
                diffs.push(d);
                sum += d;
            }
            meds[idx] = median_f64(&diffs).unwrap_or(0.0);
            means[idx] = sum / (span_len as f64);
            p85s[idx] = percentile_f64(&diffs, 85.0).unwrap_or(0.0);
        }

        let center = 6usize;
        let mut flank_med_v = Vec::with_capacity(10);
        let mut flank_mean_v = Vec::with_capacity(10);
        let mut flank_p85_v = Vec::with_capacity(10);
        for idx in 0usize..13 {
            if idx.abs_diff(center) >= 2 {
                flank_med_v.push(meds[idx]);
                flank_mean_v.push(means[idx]);
                flank_p85_v.push(p85s[idx]);
            }
        }
        let flank_med = median_f64(&flank_med_v).unwrap_or(0.0);
        let flank_mean = median_f64(&flank_mean_v).unwrap_or(0.0);
        let flank_p85 = median_f64(&flank_p85_v).unwrap_or(0.0);

        let adj_med = meds[center - 1].max(meds[center + 1]);
        let adj_mean = means[center - 1].max(means[center + 1]);
        let adj_p85 = p85s[center - 1].max(p85s[center + 1]);

        let sharp_med = meds[center] >= floor_med
            && meds[center] >= 2.0 * adj_med.max(floor_small)
            && meds[center] >= 2.2 * flank_med.max(floor_small);
        let sharp_mean = means[center] >= floor_mean
            && means[center] >= 1.75 * adj_mean.max(floor_small)
            && means[center] >= 1.95 * flank_mean.max(floor_small);
        let sharp_p85 = p85s[center] >= floor_p85
            && p85s[center] >= 2.0 * adj_p85.max(floor_small)
            && p85s[center] >= 2.2 * flank_p85.max(floor_small);

        // Quartile persistence along the full height/width so an isolated bright cell never fakes a panel border
        let mut q_ok = 0usize;
        for q in 0..4 {
            let s0 = (q * span_len) / 4;
            let s1 = (((q + 1) * span_len) / 4).max(s0 + 1).min(span_len);
            let qlen = (s1 - s0) as f64;
            let mut q_peak = 0.0;
            for s in s0..s1 {
                q_peak += det_fabs(get_px(cand, s) - get_px(cand - 1, s));
            }
            q_peak /= qlen;
            let mut q_flank_vals = [0.0_f64; 6];
            for (fi, &off) in [-4isize, -3, -2, 2, 3, 4].iter().enumerate() {
                let cx = (cand as isize + off) as usize;
                let mut qf = 0.0;
                for s in s0..s1 {
                    qf += det_fabs(get_px(cx, s) - get_px(cx - 1, s));
                }
                q_flank_vals[fi] = qf / qlen;
            }
            let q_flank = median_f64(&q_flank_vals).unwrap_or(0.0);
            if q_peak >= 1.5 * q_flank.max(floor_small * 0.8) && q_peak >= floor_q {
                q_ok += 1;
            }
        }

        let strong = (sharp_med || sharp_mean || sharp_p85) && q_ok >= 2;
        let extreme = means[center] >= 8.0 * adj_mean.max(floor_small)
            && means[center] >= 0.15 * range
            && q_ok >= 3;

        // Exact mirror-symmetry seam (e.g., A | FlipH(A) directly abutting with 0-px gutter)
        let mut mir1_sum = 0.0;
        let mut mir2_sum = 0.0;
        left_vals.clear();
        right_vals.clear();
        for s in 0..span_len {
            let l0 = get_px(cand - 1, s);
            let r0 = get_px(cand, s);
            left_vals.push(l0);
            right_vals.push(r0);
            mir1_sum += det_fabs(l0 - r0);
            mir2_sum += det_fabs(get_px(cand - 2, s) - get_px(cand + 1, s));
        }
        let mir1 = mir1_sum / (span_len as f64);
        let mir2 = mir2_sum / (span_len as f64);
        let mirror =
            flank_mean >= floor_mirror && mir1 <= 0.15 * flank_mean && mir2 <= 0.35 * flank_mean;

        let l_med = median_f64(&left_vals).unwrap_or(0.0);
        let r_med = median_f64(&right_vals).unwrap_or(0.0);
        let dark_pair = l_med <= min_v + 0.08 * range && r_med <= min_v + 0.08 * range;

        if strong || extreme || mirror || dark_pair {
            best.strong |= strong;
            best.extreme |= extreme;
            best.mirror |= mirror;
            best.dark_pair |= dark_pair;
        }
        if best.strong && best.extreme {
            break;
        }
    }
    best
}

/// Split 0-px-gutter abutting multi-panel grids (`1x3`, `1x4`, `3x1`, `4x1`, `2x2`, `2x3`,
/// `3x2`, `2x4`, `4x2`, plus non-blot `1x2`/`2x1` near-square microscopy/mixed-modality pairs
/// and unequal `2x2` grids with both crisp vertical & horizontal cuts) so clean panel borders
/// never trigger false Western blot splice seams and cross-panel duplicate/rescale detection
/// runs cleanly across all constituent sub-panels.
fn segment_zero_gutter_grid_subpanels(
    pixels: &[f64],
    w: usize,
    h: usize,
    min_v: f64,
    range: f64,
) -> Vec<BBox2D> {
    if w < 256 || h < 128 || w.max(h) < 384 || !range.is_finite() || range <= 1e-6 {
        return Vec::new();
    }

    const CANDIDATE_GRIDS: &[(usize, usize)] = &[
        (1, 3),
        (1, 4),
        (3, 1),
        (4, 1),
        (2, 2),
        (2, 3),
        (3, 2),
        (2, 4),
        (4, 2),
    ];

    for &(rows, cols) in CANDIDATE_GRIDS {
        let sub_w = w / cols;
        let sub_h = h / rows;
        if sub_w < 128 || sub_h < 128 {
            continue;
        }
        let w_rem = w % cols;
        let h_rem = h % rows;
        if w_rem > 2 && w_rem + 2 < cols {
            continue;
        }
        if h_rem > 2 && h_rem + 2 < rows {
            continue;
        }
        let aspect = (sub_w as f64) / (sub_h as f64);
        if !(0.65..=1.65).contains(&aspect) {
            continue;
        }

        let mut evidences = Vec::with_capacity((cols - 1) + (rows - 1));
        for c in 1..cols {
            let x = (c * w) / cols;
            evidences.push(evaluate_zero_gutter_line(
                pixels, w, h, x, true, min_v, range,
            ));
        }
        for r in 1..rows {
            let y = (r * h) / rows;
            evidences.push(evaluate_zero_gutter_line(
                pixels, w, h, y, false, min_v, range,
            ));
        }

        let any_strong = evidences.iter().any(|e| e.strong);
        let any_extreme = evidences.iter().any(|e| e.extreme);
        let near_square = (0.85..=1.18).contains(&aspect);
        let all_supported = any_strong
            && evidences
                .iter()
                .all(|e| e.strong || e.mirror || (e.dark_pair && any_extreme && near_square));

        if !all_supported {
            continue;
        }

        // Guard against misclassifying a 3-way or 4-way spliced Western blot strip (e.g., 480x160
        // or 640x160) as a 1x3/1x4 abutting composite: Western blot strips have height < 192 and
        // very low 2D interior gradient activity (act <= 0.14) across all strips, whereas real
        // multi-panel microscopy composites (e.g. Tweet 5 224x224) have sub_dim >= 192 or dense texture.
        let mut subs = Vec::with_capacity(rows * cols);
        let mut all_textured = true;
        for r in 0..rows {
            let y0 = (r * h) / rows;
            let y1 = ((r + 1) * h) / rows;
            for c in 0..cols {
                let x0 = (c * w) / cols;
                let x1 = ((c + 1) * w) / cols;
                let sb = BBox2D::new(x0, y0, x1 - x0, y1 - y0);
                let n = (sb.width * sb.height) as f64;
                let mut sum = 0.0;
                for y in sb.y..sb.y1() {
                    let row = y * w;
                    for x in sb.x..sb.x1() {
                        sum += pixels[row + x];
                    }
                }
                let mean = sum / n;
                let mut ss = 0.0;
                for y in sb.y..sb.y1() {
                    let row = y * w;
                    for x in sb.x..sb.x1() {
                        let d = pixels[row + x] - mean;
                        ss += d * d;
                    }
                }
                if det_sqrt((ss / n).max(0.0)) < 0.002 * range {
                    all_textured = false;
                    break;
                }
                subs.push(sb);
            }
            if !all_textured {
                break;
            }
        }
        if all_textured && subs.len() == rows * cols {
            if (rows == 1 || cols == 1) && sub_w.min(sub_h) < 192 {
                let max_act = subs
                    .iter()
                    .map(|&sb| region_texture_activity_and_median(pixels, w, sb, range).0)
                    .fold(0.0_f64, f64::max);
                if max_act < 0.18 {
                    continue;
                }
            }
            subs.sort();
            return subs;
        }
    }

    // 1x2 and 2x1 near-square abutting composites (each panel >= 192x192, aspect in [0.85, 1.18]):
    // Strictly gated against smooth Western blot splices via 2D tissue texture activity or
    // extreme cross-modality luminance jump (e.g., Fluo | IHC).
    for &(rows, cols) in &[(1usize, 2usize), (2usize, 1usize)] {
        let sub_w = w / cols;
        let sub_h = h / rows;
        if sub_w < 192 || sub_h < 192 {
            continue;
        }
        if (w % cols) > 1 || (h % rows) > 1 {
            continue;
        }
        let aspect = (sub_w as f64) / (sub_h as f64);
        if !(0.85..=1.18).contains(&aspect) {
            continue;
        }
        let vertical = cols == 2;
        let pos = if vertical { w / 2 } else { h / 2 };
        let ev = evaluate_zero_gutter_line(pixels, w, h, pos, vertical, min_v, range);
        if !ev.strong && !ev.mirror {
            continue;
        }
        let (sb_a, sb_b) = if vertical {
            (BBox2D::new(0, 0, pos, h), BBox2D::new(pos, 0, w - pos, h))
        } else {
            (BBox2D::new(0, 0, w, pos), BBox2D::new(0, pos, w, h - pos))
        };
        let (act_a, med_a) = region_texture_activity_and_median(pixels, w, sb_a, range);
        let (act_b, med_b) = region_texture_activity_and_median(pixels, w, sb_b, range);
        let dense_tissue_both = act_a >= 0.22 && act_b >= 0.22;
        let cross_modality = det_fabs(med_a - med_b) >= 0.35 * range && act_a.max(act_b) >= 0.22;
        if dense_tissue_both || cross_modality || ev.mirror {
            let mut subs = vec![sb_a, sb_b];
            subs.sort();
            return subs;
        }
    }

    // Unequal 2x2 abutting composite (e.g., 280|220 x 250|250): requires BOTH a sharp full-height
    // vertical seam AND a sharp full-width horizontal seam crossing inside [30%..70%], forming
    // four >=128x128 textured panels.
    if w >= 384 && h >= 384 {
        let find_top_cut_candidates = |vertical: bool| -> Vec<usize> {
            let axis = if vertical { w } else { h };
            let span = if vertical { h } else { w };
            let lo = (axis * 30) / 100;
            let hi = (axis * 70) / 100;
            let step_s = if span > 256 { 2 } else { 1 };
            let mut scores = vec![0.0_f64; axis];
            let mut buf = Vec::with_capacity(span / step_s + 2);
            for a in lo.saturating_sub(6)..=(hi + 6).min(axis - 2) {
                if a == 0 {
                    continue;
                }
                buf.clear();
                let mut s = 0usize;
                while s < span {
                    let d = if vertical {
                        det_fabs(pixels[s * w + a] - pixels[s * w + a - 1])
                    } else {
                        det_fabs(pixels[a * w + s] - pixels[(a - 1) * w + s])
                    };
                    buf.push(d);
                    s += step_s;
                }
                scores[a] = median_f64(&buf).unwrap_or(0.0);
            }
            let mut peaks: Vec<(f64, usize)> = Vec::new();
            for a in lo..=hi {
                let adj = scores[a - 1].max(scores[a + 1]);
                let f2 = scores[a.saturating_sub(2)].max(scores[(a + 2).min(axis - 1)]);
                if scores[a] >= 0.008 * range
                    && scores[a] >= 1.8 * adj.max(0.001 * range)
                    && scores[a] >= 2.0 * f2.max(0.001 * range)
                {
                    peaks.push((scores[a], a));
                }
            }
            peaks.sort_by(|x, y| y.0.total_cmp(&x.0).then_with(|| x.1.cmp(&y.1)));
            let mut out = Vec::new();
            for (_, a) in peaks {
                if out.iter().all(|&p: &usize| p.abs_diff(a) >= 16) {
                    out.push(a);
                    if out.len() >= 3 {
                        break;
                    }
                }
            }
            out
        };

        let x_cands = find_top_cut_candidates(true);
        let y_cands = find_top_cut_candidates(false);
        for &xc in &x_cands {
            if xc < 128 || w.saturating_sub(xc) < 128 {
                continue;
            }
            if !evaluate_zero_gutter_line(pixels, w, h, xc, true, min_v, range).strong {
                continue;
            }
            for &yc in &y_cands {
                if yc < 128 || h.saturating_sub(yc) < 128 {
                    continue;
                }
                if !evaluate_zero_gutter_line(pixels, w, h, yc, false, min_v, range).strong {
                    continue;
                }
                let mut subs = vec![
                    BBox2D::new(0, 0, xc, yc),
                    BBox2D::new(xc, 0, w - xc, yc),
                    BBox2D::new(0, yc, xc, h - yc),
                    BBox2D::new(xc, yc, w - xc, h - yc),
                ];
                let mut active_quads = 0usize;
                let mut all_ok = true;
                for &sb in &subs {
                    let (act, _) = region_texture_activity_and_median(pixels, w, sb, range);
                    if act >= 0.20 {
                        active_quads += 1;
                    }
                    let n = (sb.width * sb.height) as f64;
                    let mut sum = 0.0;
                    for y in sb.y..sb.y1() {
                        let r = y * w;
                        for x in sb.x..sb.x1() {
                            sum += pixels[r + x];
                        }
                    }
                    let mean = sum / n;
                    let mut ss = 0.0;
                    for y in sb.y..sb.y1() {
                        let r = y * w;
                        for x in sb.x..sb.x1() {
                            let d = pixels[r + x] - mean;
                            ss += d * d;
                        }
                    }
                    if det_sqrt((ss / n).max(0.0)) < 0.005 * range {
                        all_ok = false;
                        break;
                    }
                }
                if all_ok && active_quads >= 2 {
                    subs.sort();
                    return subs;
                }
            }
        }
    }

    Vec::new()
}

/// Compute directional 1D high-pass correlations (`min_dir_hp = min(sign*hpx, sign*hpy)`),
/// 4th-order biharmonic pixel-noise correlation (`biharmonic_ncc = sign * corr(hp3 - box3(hp3))`),
/// bilateral self-symmetry across BOTH `pa` and `pb` (`max_self_sym`), and synthetic
/// graphical-overlay indicators (`flat_h`, `flat_v`, `big_jump_h`, `big_jump_v`) on two
/// already-aligned `w × h` buffers.
struct AlignedPatchForensics {
    min_dir_hp: f64,
    biharmonic_ncc: f64,
    max_self_sym: f64,
    hp_to_std_ratio: f64,
    synthetic_overlay: bool,
    periodic_pattern: bool,
}

impl AlignedPatchForensics {
    /// True when either patch exhibits digitally rasterized graphical overlay characteristics
    /// (flat synthetic fills >= 58% AND razor-sharp >= 25% dynamic-range 1-px edge steps on
    /// >= 35% of active edges in BOTH X and Y — impossible under any real optical/chemi PSF!).
    #[inline]
    fn is_synthetic_graphic_overlay(&self) -> bool {
        self.synthetic_overlay
    }
}

/// Detect strongly periodic 1D repeating patterns (e.g., millimeter ruler tick marks,
/// calibration grids, striped scale bars) via oscillatory translational autocorrelation:
/// requires a genuine rebound peak (`r(k) >= 0.85` and `r(k) - min_{j < k} r(j) >= 0.25`
/// for lag `k >= 3`) confirmed by strong 1D high-pass periodicity (`r_hp(k) >= 0.65`).
/// Monotonically smooth biological structures (e.g., Western blot bands, cell nuclei)
/// have near-zero rebound and near-zero high-pass periodicity and are never flagged.
fn patch_is_periodic_1d_pattern(p: &[f64], w: usize, h: usize) -> bool {
    let shifted_corr_x = |buf: &[f64], bw: usize, bh: usize, lag: usize| -> f64 {
        let len = (bw - lag) * bh;
        if len < 16 {
            return 0.0;
        }
        let n = len as f64;
        let mut sa = 0.0;
        let mut sb = 0.0;
        for y in 0..bh {
            let r = y * bw;
            for x in 0..(bw - lag) {
                sa += buf[r + x];
                sb += buf[r + x + lag];
            }
        }
        let ma = sa / n;
        let mb = sb / n;
        let mut num = 0.0;
        let mut da2 = 0.0;
        let mut db2 = 0.0;
        for y in 0..bh {
            let r = y * bw;
            for x in 0..(bw - lag) {
                let a = buf[r + x] - ma;
                let b = buf[r + x + lag] - mb;
                num += a * b;
                da2 += a * a;
                db2 += b * b;
            }
        }
        let den = det_sqrt(da2.max(0.0) * db2.max(0.0));
        if den > 1e-12 {
            (num / den).clamp(-1.0, 1.0)
        } else {
            0.0
        }
    };

    let check_horizontal = |buf: &[f64], bw: usize, bh: usize| -> bool {
        if bw < 12 || bh < 6 {
            return false;
        }
        let max_lag = (bw / 2).min(24);
        let mut min_so_far = 1.0_f64;
        let mut hp_buf: Option<Vec<f64>> = None;
        let hp_w = bw - 2;
        for lag in 1..=max_lag {
            let r = shifted_corr_x(buf, bw, bh, lag);
            if lag >= 3 && r >= 0.85 && (r - min_so_far) >= 0.25 && lag <= hp_w / 2 {
                let hp = hp_buf.get_or_insert_with(|| {
                    let mut v = vec![0.0_f64; hp_w * bh];
                    for y in 0..bh {
                        let sr = y * bw;
                        let dr = y * hp_w;
                        for x in 1..(bw - 1) {
                            v[dr + (x - 1)] =
                                buf[sr + x] - 0.5 * (buf[sr + x - 1] + buf[sr + x + 1]);
                        }
                    }
                    v
                });
                if shifted_corr_x(hp, hp_w, bh, lag) >= 0.65 {
                    return true;
                }
            }
            if r < min_so_far {
                min_so_far = r;
            }
        }
        false
    };

    if check_horizontal(p, w, h) {
        return true;
    }
    if h >= 12 && w >= 6 {
        let mut transposed = vec![0.0_f64; w * h];
        for y in 0..h {
            for x in 0..w {
                transposed[x * h + y] = p[y * w + x];
            }
        }
        if check_horizontal(&transposed, h, w) {
            return true;
        }
    }
    false
}

fn patch_is_synthetic_graphic_overlay(p: &[f64], w: usize, h: usize, panel_range: f64) -> bool {
    let rng = panel_range.max(1e-9);
    let flat_tol = 0.005 * rng;
    let act_thr = 0.02 * rng;
    let big_thr = 0.25 * rng;
    let mut flat_h_cnt = 0usize;
    let mut flat_v_cnt = 0usize;
    let mut active_h = 0usize;
    let mut big_h = 0usize;
    let mut active_v = 0usize;
    let mut big_v = 0usize;
    for y in 0..h {
        let r = y * w;
        for x in 0..(w - 1) {
            let dh = det_fabs(p[r + x] - p[r + x + 1]);
            if dh <= flat_tol {
                flat_h_cnt += 1;
            }
            if dh > act_thr {
                active_h += 1;
                if dh >= big_thr {
                    big_h += 1;
                }
            }
        }
    }
    for y in 0..(h - 1) {
        let r = y * w;
        let rn = (y + 1) * w;
        for x in 0..w {
            let dv = det_fabs(p[r + x] - p[rn + x]);
            if dv <= flat_tol {
                flat_v_cnt += 1;
            }
            if dv > act_thr {
                active_v += 1;
                if dv >= big_thr {
                    big_v += 1;
                }
            }
        }
    }
    let h_edges = (h * (w - 1)).max(1) as f64;
    let v_edges = ((h - 1) * w).max(1) as f64;
    let flat_h = (flat_h_cnt as f64) / h_edges;
    let flat_v = (flat_v_cnt as f64) / v_edges;
    let big_jump_h = (big_h as f64) / (active_h.max(1) as f64);
    let big_jump_v = (big_v as f64) / (active_v.max(1) as f64);
    (flat_h >= 0.58 && flat_v >= 0.58 && big_jump_h >= 0.25 && big_jump_v >= 0.25)
        || (flat_h >= 0.40 && flat_v >= 0.40 && big_jump_h >= 0.65 && big_jump_v >= 0.65)
}

fn compute_aligned_patch_forensics(
    pa: &[f64],
    pb: &[f64],
    w: usize,
    h: usize,
    ncc_sign: f64,
    panel_range: f64,
) -> AlignedPatchForensics {
    if w < 6 || h < 6 || pa.len() != w * h || pb.len() != w * h {
        return AlignedPatchForensics {
            min_dir_hp: 1.0,
            biharmonic_ncc: 1.0,
            max_self_sym: 0.0,
            hp_to_std_ratio: 1.0,
            synthetic_overlay: false,
            periodic_pattern: false,
        };
    }

    let corr_slices = |u: &[f64], v: &[f64]| -> f64 {
        let n = u.len() as f64;
        if n < 4.0 {
            return 0.0;
        }
        let mut su = 0.0;
        let mut sv = 0.0;
        for i in 0..u.len() {
            su += u[i];
            sv += v[i];
        }
        let mu = su / n;
        let mv = sv / n;
        let mut num = 0.0;
        let mut du2 = 0.0;
        let mut dv2 = 0.0;
        for i in 0..u.len() {
            let a = u[i] - mu;
            let b = v[i] - mv;
            num += a * b;
            du2 += a * a;
            dv2 += b * b;
        }
        let den = det_sqrt(du2.max(0.0) * dv2.max(0.0));
        if den > 1e-12 {
            (num / den).clamp(-1.0, 1.0)
        } else {
            0.0
        }
    };

    let inner = (w - 2) * (h - 2);
    let mut hpx_a = Vec::with_capacity(inner);
    let mut hpx_b = Vec::with_capacity(inner);
    let mut hpy_a = Vec::with_capacity(inner);
    let mut hpy_b = Vec::with_capacity(inner);
    let mut hp3_a = vec![0.0_f64; inner];
    let mut hp3_b = vec![0.0_f64; inner];
    let iw = w - 2;
    let ih = h - 2;
    for y in 1..(h - 1) {
        let r0 = (y - 1) * w;
        let r1 = y * w;
        let r2 = (y + 1) * w;
        let out_r = (y - 1) * iw;
        for x in 1..(w - 1) {
            hpx_a.push(pa[r1 + x] - 0.5 * (pa[r1 + x - 1] + pa[r1 + x + 1]));
            hpx_b.push(pb[r1 + x] - 0.5 * (pb[r1 + x - 1] + pb[r1 + x + 1]));
            hpy_a.push(pa[r1 + x] - 0.5 * (pa[r0 + x] + pa[r2 + x]));
            hpy_b.push(pb[r1 + x] - 0.5 * (pb[r0 + x] + pb[r2 + x]));
            let m3a = (pa[r0 + x - 1]
                + pa[r0 + x]
                + pa[r0 + x + 1]
                + pa[r1 + x - 1]
                + pa[r1 + x]
                + pa[r1 + x + 1]
                + pa[r2 + x - 1]
                + pa[r2 + x]
                + pa[r2 + x + 1])
                * (1.0 / 9.0);
            let m3b = (pb[r0 + x - 1]
                + pb[r0 + x]
                + pb[r0 + x + 1]
                + pb[r1 + x - 1]
                + pb[r1 + x]
                + pb[r1 + x + 1]
                + pb[r2 + x - 1]
                + pb[r2 + x]
                + pb[r2 + x + 1])
                * (1.0 / 9.0);
            hp3_a[out_r + (x - 1)] = pa[r1 + x] - m3a;
            hp3_b[out_r + (x - 1)] = pb[r1 + x] - m3b;
        }
    }
    let hpx = ncc_sign * corr_slices(&hpx_a, &hpx_b);
    let hpy = ncc_sign * corr_slices(&hpy_a, &hpy_b);
    let min_dir_hp = hpx.min(hpy);

    // 4th-order biharmonic residual `hp3 - box3(hp3)`: cancels smooth Gaussian band curvature
    // (`-∇²G` on chemiluminescent blots) while retaining true pixel-scale noise/texture!
    let biharmonic_ncc = if iw >= 4 && ih >= 4 {
        let b_inner = (iw - 2) * (ih - 2);
        let mut bh_a = Vec::with_capacity(b_inner);
        let mut bh_b = Vec::with_capacity(b_inner);
        for y in 1..(ih - 1) {
            let r0 = (y - 1) * iw;
            let r1 = y * iw;
            let r2 = (y + 1) * iw;
            for x in 1..(iw - 1) {
                let ma = (hp3_a[r0 + x - 1]
                    + hp3_a[r0 + x]
                    + hp3_a[r0 + x + 1]
                    + hp3_a[r1 + x - 1]
                    + hp3_a[r1 + x]
                    + hp3_a[r1 + x + 1]
                    + hp3_a[r2 + x - 1]
                    + hp3_a[r2 + x]
                    + hp3_a[r2 + x + 1])
                    * (1.0 / 9.0);
                let mb = (hp3_b[r0 + x - 1]
                    + hp3_b[r0 + x]
                    + hp3_b[r0 + x + 1]
                    + hp3_b[r1 + x - 1]
                    + hp3_b[r1 + x]
                    + hp3_b[r1 + x + 1]
                    + hp3_b[r2 + x - 1]
                    + hp3_b[r2 + x]
                    + hp3_b[r2 + x + 1])
                    * (1.0 / 9.0);
                bh_a.push(hp3_a[r1 + x] - ma);
                bh_b.push(hp3_b[r1 + x] - mb);
            }
        }
        ncc_sign * corr_slices(&bh_a, &bh_b)
    } else {
        1.0
    };

    // Bilateral self-symmetry across BOTH `pa` and `pb` (catches smooth circular dot-blot spots
    // and symmetric smooth Western blot bands even when only one of the pair is highly symmetric!)
    let mut pa_fh = Vec::with_capacity(w * h);
    let mut pa_fv = Vec::with_capacity(w * h);
    let mut pb_fh = Vec::with_capacity(w * h);
    let mut pb_fv = Vec::with_capacity(w * h);
    for y in 0..h {
        let r = y * w;
        let rv = (h - 1 - y) * w;
        for x in 0..w {
            pa_fh.push(pa[r + (w - 1 - x)]);
            pa_fv.push(pa[rv + x]);
            pb_fh.push(pb[r + (w - 1 - x)]);
            pb_fv.push(pb[rv + x]);
        }
    }
    let max_self_sym = corr_slices(pa, &pa_fh)
        .max(corr_slices(pa, &pa_fv))
        .max(corr_slices(pb, &pb_fh))
        .max(corr_slices(pb, &pb_fv));

    // High-pass-to-raw std ratio: ultra-smooth JPEG-blurred circular dot blots have hp3_std / std
    // < 0.036 (~1 gray level of quantization rounding) while real biological clones exceed >= 0.055.
    let slice_std = |u: &[f64]| -> f64 {
        let n = u.len() as f64;
        if n < 2.0 {
            return 0.0;
        }
        let mut s = 0.0;
        for &v in u {
            s += v;
        }
        let mu = s / n;
        let mut ss = 0.0;
        for &v in u {
            let d = v - mu;
            ss += d * d;
        }
        det_sqrt((ss / n).max(0.0))
    };
    let std_pa = slice_std(pa);
    let std_pb = slice_std(pb);
    let r_a = if std_pa > 1e-9 {
        slice_std(&hp3_a) / std_pa
    } else {
        1.0
    };
    let r_b = if std_pb > 1e-9 {
        slice_std(&hp3_b) / std_pb
    } else {
        1.0
    };
    let hp_to_std_ratio = r_a.min(r_b);

    // Synthetic graphic overlay statistics checked on BOTH `pa` and `pb` so order-dependent
    // noisy blot margins on one side of a drawn MW ladder / label never bypass the gate!
    let synthetic_overlay = patch_is_synthetic_graphic_overlay(pa, w, h, panel_range)
        || patch_is_synthetic_graphic_overlay(pb, w, h, panel_range);
    let periodic_pattern =
        patch_is_periodic_1d_pattern(pa, w, h) || patch_is_periodic_1d_pattern(pb, w, h);
    AlignedPatchForensics {
        min_dir_hp,
        biharmonic_ncc,
        max_self_sym,
        hp_to_std_ratio,
        synthetic_overlay,
        periodic_pattern,
    }
}

fn compute_region_forensics(
    panel_a: &PreparedPanel<'_>,
    panel_b: &PreparedPanel<'_>,
    bbox_a: BBox2D,
    op: DihedralTransform,
    tx: i64,
    ty: i64,
    ncc_sign: f64,
) -> AlignedPatchForensics {
    let w = bbox_a.width;
    let h = bbox_a.height;
    if w < 6 || h < 6 {
        return AlignedPatchForensics {
            min_dir_hp: 1.0,
            biharmonic_ncc: 1.0,
            max_self_sym: 0.0,
            hp_to_std_ratio: 1.0,
            synthetic_overlay: false,
            periodic_pattern: false,
        };
    }
    let wa = panel_a.width;
    let wb = panel_b.width;
    let mut pa = vec![0.0_f64; w * h];
    let mut pb = vec![0.0_f64; w * h];
    for dy in 0..h {
        let y = bbox_a.y + dy;
        let row_a = y * wa;
        let out_r = dy * w;
        for dx in 0..w {
            let x = bbox_a.x + dx;
            let (u, v) = forward_point(x as i64, y as i64, op, tx, ty);
            pa[out_r + dx] = panel_a.pixels[row_a + x];
            pb[out_r + dx] = panel_b.pixels[(v as usize) * wb + (u as usize)];
        }
    }
    compute_aligned_patch_forensics(&pa, &pb, w, h, ncc_sign, panel_a.panel_range)
}

/// Full region verification combining standard 3×3 high-pass verification with:
/// 1) Scale-invariant dynamic range & 2D structural complexity (rejects 1D scale bars,
///    borders, and near-zero quantization noise patches on realistic panels >= 192px).
/// 2) 2D orthogonal directional high-pass (`min(hpx, hpy)`) + self-symmetry gating to eliminate
///    natural blot lane ridges (`WB_raw`) and independent smooth circular dots (`Dot_Blot`).
/// 3) 5×5 band-pass detail fallback for JPEG-recompressed and sensor-noise-corrupted copies
///    over substantial regions (`>= 64×64` px) whose macro & detrended correlation is overwhelming.
#[allow(clippy::too_many_arguments)]
fn corr_passes_verified(
    panel_a: &PreparedPanel<'_>,
    panel_b: &PreparedPanel<'_>,
    bbox_a: BBox2D,
    op: DihedralTransform,
    tx: i64,
    ty: i64,
    corr: &RegionCorrelation,
    params: &ManuscriptScanParams,
    enforce_structure: bool,
) -> bool {
    let sign = if corr.ncc < 0.0 { -1.0 } else { 1.0 };
    let abs_ncc = sign * corr.ncc;
    let abs_det = sign * corr.detrended_ncc;
    if abs_ncc < params.min_ncc
        || abs_det < params.min_detrended_ncc
        || corr.std_a < params.min_tile_std
        || corr.std_b < params.min_tile_std
        || corr.detrended_ratio_a < params.min_texture_ratio
        || corr.detrended_ratio_b < params.min_texture_ratio
    {
        return false;
    }

    // Reject binary-quantized / near-constant patches while remaining scale-invariant on [0,1]
    // float32 images AND low-luminance blue-channel Rec.709 DAPI images (range ~15, std ~1.3).
    let min_std_a = (0.008 * panel_a.panel_range).min(1.8);
    let min_std_b = (0.008 * panel_b.panel_range).min(1.8);
    if panel_a.panel_range >= 10.0 && corr.std_a < min_std_a {
        return false;
    }
    if panel_b.panel_range >= 10.0 && corr.std_b < min_std_b {
        return false;
    }

    let abs_hp3 = sign * corr.high_pass_ncc;
    let std_hp_ok = abs_hp3 >= params.min_high_pass_ncc && corr.hp_sign_concordance >= 0.65;

    let large_context = enforce_structure
        && panel_a
            .width
            .max(panel_a.height)
            .max(panel_b.width.max(panel_b.height))
            >= 192;
    let is_full_panel = bbox_a.width * 100 >= panel_a.width * 85
        && bbox_a.height * 100 >= panel_a.height * 85
        && bbox_a.width >= 96
        && bbox_a.height >= 96;
    let is_small_partial = bbox_a.area() < 80 * 80;
    let min_iso = if is_full_panel { 0.02 } else { 0.06 };

    if large_context {
        let min_cell_a = params.min_tile_std.max(0.15 * corr.std_a);
        let sa = compute_region_structure(&panel_a.pixels, panel_a.width, bbox_a, min_cell_a);
        if sa.isotropy < min_iso {
            return false;
        }
        if is_small_partial && (sa.active_rows < 2 || sa.active_cols < 2 || sa.active_cells < 4) {
            return false;
        }
        if let Some(bbox_b) = map_bbox_forward(bbox_a, op, tx, ty, panel_b.width, panel_b.height) {
            let min_cell_b = params.min_tile_std.max(0.15 * corr.std_b);
            let sb = compute_region_structure(&panel_b.pixels, panel_b.width, bbox_b, min_cell_b);
            if sb.isotropy < min_iso {
                return false;
            }
            if is_small_partial && (sb.active_rows < 2 || sb.active_cols < 2 || sb.active_cells < 4)
            {
                return false;
            }
        }
        // Directional 2D high-pass, 4th-order biharmonic noise, self-symmetry & synthetic-overlay
        // gates on non-full-panel matches:
        // 1) Rejects natural 1D Western blot band ridges (`min_dir_hp < 0.30`).
        // 2) Rejects independent circular dot-blot spots / symmetric bands (`max_self_sym >= 0.88`).
        // 3) Rejects unrelated smooth 16-bit chemiluminescent Gaussian blot bands (`WB_raw`) whose
        //    3x3 Laplacian correlates only via smooth Gaussian curvature while true 4th-order
        //    pixel noise (`biharmonic_ncc = corr(hp3 - box3(hp3))`) is uncorrelated (`< 0.03`).
        // 4) Rejects digitally rasterized graphical overlays (scale bars + text, colorbar legends,
        //    channel legend boxes, corner labels A-D, drawn MW ladders, annotated blot text).
        if !is_full_panel {
            let forensics = compute_region_forensics(panel_a, panel_b, bbox_a, op, tx, ty, sign);
            if forensics.min_dir_hp < 0.30 {
                return false;
            }
            if forensics.max_self_sym >= 0.88 && (abs_hp3 < 0.72 || forensics.min_dir_hp < 0.65) {
                return false;
            }
            if abs_hp3 < 0.72 && forensics.biharmonic_ncc < 0.03 {
                return false;
            }
            if abs_hp3 < 0.65 && forensics.hp_to_std_ratio < 0.036 && forensics.max_self_sym >= 0.50
            {
                return false;
            }
            if forensics.is_synthetic_graphic_overlay() {
                return false;
            }
            if forensics.periodic_pattern && (abs_ncc < 0.995 || abs_hp3 < 0.92) {
                return false;
            }
        }
    }

    if std_hp_ok {
        return true;
    }

    // Band-pass 5×5 detail fallback for JPEG recompression / Gaussian noise / clipping:
    // Restricted to substantial regions (>= 64×64) OR large-panel tiles (>= 32×32 with very high
    // correlation >= 0.97). For full-panel matches with weak 3×3 HP (e.g., JPEG Q=50 blots/fluo vs
    // adjacent confocal Z-slices), require abs_ncc >= 0.985 && abs_det >= 0.96 so adjacent Z-slices
    // (ncc ~0.975-0.979) are cleanly rejected while real JPEG Q=50 duplicates (ncc >= 0.994) pass.
    let bp_eligible_region = bbox_a.width >= 64
        && bbox_a.height >= 64
        && if is_full_panel {
            abs_ncc >= 0.985 && abs_det >= 0.96
        } else {
            abs_ncc >= params.min_ncc.max(0.94)
                && abs_det >= params.min_detrended_ncc.max(0.88)
                && abs_hp3 >= 0.34
        };
    let bp_eligible_seed = !enforce_structure
        && bbox_a.width >= 32
        && bbox_a.height >= 32
        && panel_a
            .width
            .max(panel_a.height)
            .max(panel_b.width.max(panel_b.height))
            >= 192
        && abs_ncc >= 0.97
        && abs_det >= 0.94
        && abs_hp3 >= 0.34;

    if bp_eligible_region || bp_eligible_seed {
        let min_cell_a = params.min_tile_std.max(0.15 * corr.std_a);
        let sa = compute_region_structure(&panel_a.pixels, panel_a.width, bbox_a, min_cell_a);
        if sa.isotropy < 0.08 {
            return false;
        }
        let (bp_ncc, bp_conc) = compute_band_pass5_ncc(panel_a, panel_b, bbox_a, op, tx, ty, sign);
        let abs_bp = sign * bp_ncc;
        if bp_eligible_seed {
            return abs_bp >= 0.65 && bp_conc >= 0.64;
        }
        if abs_bp >= params.min_high_pass_ncc.max(0.50) && bp_conc >= 0.60 {
            return true;
        }
        // Full-panel smooth chemiluminescent Western blots under JPEG Q=50..90 or additive noise
        // lose almost all 3x3/5x5 pixel shot noise, yet preserve overwhelming full-panel macro &
        // planar-detrended structure (NCC >= 0.985, detrended >= 0.96, non-ramp texture >= 0.12).
        if is_full_panel
            && abs_ncc >= 0.985
            && abs_det >= 0.96
            && corr.detrended_ratio_a >= 0.12
            && corr.detrended_ratio_b >= 0.12
            && abs_bp >= 0.20
        {
            return true;
        }
    }

    false
}

struct DctHasher {
    cos_basis: [[f64; DCT_N]; DCT_K],
    /// 63 AC modes in deterministic frequency order:
    /// indices `0..24` are the symmetric `5×5 \ {(0,0)}` low-frequency modes (`low24`),
    /// indices `24..63` are the remaining `8×8` AC modes.
    ac_modes: [(usize, usize); 63],
}

impl DctHasher {
    fn new() -> Self {
        let mut cos_basis = [[0.0_f64; DCT_N]; DCT_K];
        for (k, row) in cos_basis.iter_mut().enumerate() {
            for (n, cell) in row.iter_mut().enumerate() {
                let angle = PI * ((2 * n + 1) as f64) * (k as f64) / ((2 * DCT_N) as f64);
                *cell = det_cos(angle);
            }
        }

        let mut low = Vec::with_capacity(24);
        let mut high = Vec::with_capacity(39);
        for v in 0..DCT_K {
            for u in 0..DCT_K {
                if v == 0 && u == 0 {
                    continue;
                }
                if v < 5 && u < 5 {
                    low.push((v, u));
                } else {
                    high.push((v, u));
                }
            }
        }
        low.sort_by_key(|&(v, u)| (v * v + u * u, v.max(u), v, u));
        high.sort_by_key(|&(v, u)| (v * v + u * u, v.max(u), v, u));

        let mut ac_modes = [(0usize, 0usize); 63];
        for (idx, &pair) in low.iter().chain(high.iter()).enumerate() {
            ac_modes[idx] = pair;
        }
        Self {
            cos_basis,
            ac_modes,
        }
    }

    /// Compute 8×8 top-left 2D Type-II DCT of a `32×32` tile, then derive exact 64-bit
    /// pHash bit-signatures for ALL 8 dihedral symmetries in O(64) sign-flips/transposes.
    fn compute_dihedral_phashes(&self, grid32: &[f64]) -> [u64; 8] {
        let mut tmp = [[0.0_f64; DCT_K]; DCT_N];
        for y in 0..DCT_N {
            let row = &grid32[y * DCT_N..(y + 1) * DCT_N];
            for u in 0..DCT_K {
                let basis = &self.cos_basis[u];
                let mut acc = NeumaierSum::new();
                for x in 0..DCT_N {
                    acc.add(row[x] * basis[x]);
                }
                tmp[y][u] = acc.total();
            }
        }

        let mut dct = [[0.0_f64; DCT_K]; DCT_K];
        for v in 0..DCT_K {
            let basis = &self.cos_basis[v];
            for u in 0..DCT_K {
                let mut acc = NeumaierSum::new();
                for (y, tmp_row) in tmp.iter().enumerate() {
                    acc.add(tmp_row[u] * basis[y]);
                }
                dct[v][u] = acc.total();
            }
        }

        let mut out = [0u64; 8];
        for op in DihedralTransform::ALL {
            let mut bits = 0u64;
            for (bit_idx, &(v, u)) in self.ac_modes.iter().enumerate() {
                let val = match op {
                    DihedralTransform::Identity => dct[v][u],
                    DihedralTransform::Rot90 => {
                        let c = dct[u][v];
                        if u % 2 == 1 {
                            -c
                        } else {
                            c
                        }
                    }
                    DihedralTransform::Rot180 => {
                        let c = dct[v][u];
                        if (u + v) % 2 == 1 {
                            -c
                        } else {
                            c
                        }
                    }
                    DihedralTransform::Rot270 => {
                        let c = dct[u][v];
                        if v % 2 == 1 {
                            -c
                        } else {
                            c
                        }
                    }
                    DihedralTransform::FlipH => {
                        let c = dct[v][u];
                        if u % 2 == 1 {
                            -c
                        } else {
                            c
                        }
                    }
                    DihedralTransform::FlipV => {
                        let c = dct[v][u];
                        if v % 2 == 1 {
                            -c
                        } else {
                            c
                        }
                    }
                    DihedralTransform::FlipHRot90 => {
                        let c = dct[u][v];
                        if (u + v) % 2 == 1 {
                            -c
                        } else {
                            c
                        }
                    }
                    DihedralTransform::FlipVRot90 => dct[u][v],
                };
                if val > 0.0 {
                    bits |= 1u64 << bit_idx;
                }
            }
            out[op.code() as usize] = bits;
        }
        out
    }

    /// Compute 64-bit pHash (identity orientation) for any rectangular region.
    fn compute_region_phash(
        &self,
        pixels: &[f64],
        img_w: usize,
        bbox: BBox2D,
        op: DihedralTransform,
    ) -> u64 {
        let mut grid = [0.0_f64; DCT_N * DCT_N];
        resample_region_bilinear(
            pixels,
            img_w,
            bbox.x,
            bbox.y,
            bbox.width,
            bbox.height,
            DCT_N,
            DCT_N,
            &mut grid,
        );
        self.compute_dihedral_phashes(&grid)[op.code() as usize]
    }
}

/// Compute 64-bit dHash across all 8 dihedral symmetries from a single `9×9` resampled tile.
fn compute_dihedral_dhashes(grid9: &[f64; 81]) -> [u64; 8] {
    let mut out = [0u64; 8];
    let mut trans = [0.0_f64; 81];

    for op in DihedralTransform::ALL {
        for v in 0..9 {
            for u in 0..9 {
                let (sx, sy) = match op {
                    DihedralTransform::Identity => (u, v),
                    DihedralTransform::Rot90 => (v, 8 - u),
                    DihedralTransform::Rot180 => (8 - u, 8 - v),
                    DihedralTransform::Rot270 => (8 - v, u),
                    DihedralTransform::FlipH => (8 - u, v),
                    DihedralTransform::FlipV => (u, 8 - v),
                    DihedralTransform::FlipHRot90 => (8 - v, 8 - u),
                    DihedralTransform::FlipVRot90 => (v, u),
                };
                trans[v * 9 + u] = grid9[sy * 9 + sx];
            }
        }
        let mut bits = 0u64;
        let mut bit_idx = 0u32;
        for y in 0..8 {
            let row = y * 9;
            for x in 0..8 {
                if trans[row + x + 1] > trans[row + x] {
                    bits |= 1u64 << bit_idx;
                }
                bit_idx += 1;
            }
        }
        out[op.code() as usize] = bits;
    }
    out
}

fn compute_region_dhash(pixels: &[f64], img_w: usize, bbox: BBox2D, op: DihedralTransform) -> u64 {
    let mut grid9 = [0.0_f64; 81];
    resample_region_bilinear(
        pixels,
        img_w,
        bbox.x,
        bbox.y,
        bbox.width,
        bbox.height,
        9,
        9,
        &mut grid9,
    );
    compute_dihedral_dhashes(&grid9)[op.code() as usize]
}

/// Extract 6 balanced 12-bit bands (4,096 buckets each) over low-frequency DCT bits `0..24`:
/// - Band 0: bits `0..12`
/// - Band 1: bits `12..24`
/// - Band 2: even bits `0, 2, ..., 22`
/// - Band 3: odd bits `1, 3, ..., 23`
/// - Band 4: bits `0..6` | `12..18`
/// - Band 5: bits `6..12` | `18..24`
///
/// By pigeonhole, ANY `<= 2`-bit error in `low24` guarantees `>= 1` exact colliding band,
/// eliminating half-stride + JPEG Q=50 blind spots without noisy 12-flip bucket fanout!
#[inline]
fn extract_low24_bands_12_x6(phash: u64) -> [usize; 6] {
    let b0 = (phash & 0x0FFF) as usize;
    let b1 = ((phash >> 12) & 0x0FFF) as usize;
    let mut b2 = 0usize;
    let mut b3 = 0usize;
    for k in 0..12 {
        if ((phash >> (k * 2)) & 1) != 0 {
            b2 |= 1 << k;
        }
        if ((phash >> (k * 2 + 1)) & 1) != 0 {
            b3 |= 1 << k;
        }
    }
    let b4 = ((phash & 0x003F) | (((phash >> 12) & 0x003F) << 6)) as usize;
    let b5 = (((phash >> 6) & 0x003F) | (((phash >> 18) & 0x003F) << 6)) as usize;
    [b0, b1, b2, b3, b4, b5]
}

/// Extract 4 balanced 12-bit bands (4,096 buckets each) over low-frequency DCT bits `0..24`
/// (used by the compact Stage-2 resized tile index).
#[inline]
fn extract_low24_bands_12(phash: u64) -> [usize; 4] {
    let b = extract_low24_bands_12_x6(phash);
    [b[0], b[1], b[2], b[3]]
}

/// Compact flat CSR (Compressed Sparse Row) LSH table for 6 bands with zero per-bucket
/// heap allocations and strictly deterministic tile ordering.
struct Csr6BandIndex {
    offsets: [Vec<u32>; 6],
    entries: [Vec<u32>; 6],
}

impl Csr6BandIndex {
    fn build<F>(num_buckets: usize, n_items: usize, mut band_fn: F) -> Self
    where
        F: FnMut(usize) -> [usize; 6],
    {
        let mut offsets: [Vec<u32>; 6] = std::array::from_fn(|_| vec![0u32; num_buckets + 1]);
        for i in 0..n_items {
            let bands = band_fn(i);
            for b in 0..6 {
                offsets[b][bands[b] + 1] += 1;
            }
        }
        for band_offsets in &mut offsets {
            for k in 1..=num_buckets {
                band_offsets[k] += band_offsets[k - 1];
            }
        }
        let mut cursors: [Vec<u32>; 6] =
            std::array::from_fn(|b| offsets[b][..num_buckets].to_vec());
        let mut entries: [Vec<u32>; 6] = std::array::from_fn(|_| vec![0u32; n_items]);
        for i in 0..n_items {
            let bands = band_fn(i);
            let idx_u32 = i as u32;
            for b in 0..6 {
                let pos = cursors[b][bands[b]] as usize;
                entries[b][pos] = idx_u32;
                cursors[b][bands[b]] += 1;
            }
        }
        Self { offsets, entries }
    }

    #[inline]
    fn bucket(&self, band: usize, code: usize) -> &[u32] {
        let start = self.offsets[band][code] as usize;
        let end = self.offsets[band][code + 1] as usize;
        &self.entries[band][start..end]
    }
}

/// Extract 4 disjoint interleaved 16-bit bands (65,536 buckets each) covering all 64 bits
/// of a dHash. By pigeonhole, any pair with Hamming distance <= 3 collides in >= 1 band.
#[inline]
fn extract_dhash_bands_16(dhash: u64) -> [usize; 4] {
    let mut bands = [0usize; 4];
    for (b, slot) in bands.iter_mut().enumerate() {
        let mut code = 0usize;
        for k in 0..16 {
            let bit_pos = k * 4 + b;
            if ((dhash >> bit_pos) & 1) != 0 {
                code |= 1 << k;
            }
        }
        *slot = code;
    }
    bands
}

/// Compact flat CSR (Compressed Sparse Row) LSH table for 4 bands with zero per-bucket
/// heap allocations and strictly deterministic tile ordering.
struct Csr4BandIndex {
    offsets: [Vec<u32>; 4],
    entries: [Vec<u32>; 4],
}

impl Csr4BandIndex {
    fn build<F>(num_buckets: usize, n_items: usize, mut band_fn: F) -> Self
    where
        F: FnMut(usize) -> [usize; 4],
    {
        let mut offsets = [
            vec![0u32; num_buckets + 1],
            vec![0u32; num_buckets + 1],
            vec![0u32; num_buckets + 1],
            vec![0u32; num_buckets + 1],
        ];
        for i in 0..n_items {
            let bands = band_fn(i);
            for b in 0..4 {
                offsets[b][bands[b] + 1] += 1;
            }
        }
        for band_offsets in &mut offsets {
            for k in 1..=num_buckets {
                band_offsets[k] += band_offsets[k - 1];
            }
        }
        let mut cursors = [
            offsets[0][..num_buckets].to_vec(),
            offsets[1][..num_buckets].to_vec(),
            offsets[2][..num_buckets].to_vec(),
            offsets[3][..num_buckets].to_vec(),
        ];
        let mut entries = [
            vec![0u32; n_items],
            vec![0u32; n_items],
            vec![0u32; n_items],
            vec![0u32; n_items],
        ];
        for i in 0..n_items {
            let bands = band_fn(i);
            let idx_u32 = i as u32;
            for b in 0..4 {
                let pos = cursors[b][bands[b]] as usize;
                entries[b][pos] = idx_u32;
                cursors[b][bands[b]] += 1;
            }
        }
        Self { offsets, entries }
    }

    #[inline]
    fn bucket(&self, band: usize, code: usize) -> &[u32] {
        let start = self.offsets[band][code] as usize;
        let end = self.offsets[band][code + 1] as usize;
        &self.entries[band][start..end]
    }
}

/// Exact linear-time deterministic median over finite values using a reusable scratch buffer.
fn fast_median_finite_buf(values: &[f64], scratch: &mut Vec<f64>) -> Option<f64> {
    scratch.clear();
    scratch.extend(values.iter().copied().filter(|v| v.is_finite()));
    let n = scratch.len();
    if n == 0 {
        return None;
    }
    let mid = n / 2;
    scratch.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    let hi = scratch[mid];
    if n % 2 == 1 {
        Some(hi)
    } else {
        let lo = scratch[..mid]
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        Some(0.5 * (lo + hi))
    }
}

/// Exact linear-time deterministic normal-consistent MAD sigma (`1.4826 * MAD`)
/// using reusable scratch buffers, bit-identical to `mad_sigma_f64`.
fn fast_mad_sigma_buf(
    values: &[f64],
    scratch_a: &mut Vec<f64>,
    scratch_b: &mut Vec<f64>,
) -> Option<f64> {
    let med = fast_median_finite_buf(values, scratch_a)?;
    scratch_b.clear();
    for &v in scratch_a.iter() {
        scratch_b.push(det_fabs(v - med));
    }
    let n = scratch_b.len();
    let mid = n / 2;
    scratch_b.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    let hi = scratch_b[mid];
    let mad = if n % 2 == 1 {
        hi
    } else {
        let lo = scratch_b[..mid]
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        0.5 * (lo + hi)
    };
    Some(1.4826 * mad)
}

// ---------------------------------------------------------------------------
// Multi-Scale Manuscript Panel Scanner
// ---------------------------------------------------------------------------

struct PreparedPanel<'a> {
    orig_idx: usize,
    input: &'a ManuscriptPanelInput,
    offset_x: usize,
    offset_y: usize,
    is_subpanel: bool,
    pixels: Vec<f64>,
    hp_pixels: Vec<f64>,
    box2_pixels: Vec<f64>,
    width: usize,
    height: usize,
    panel_range: f64,
}

fn compute_plane_range(pixels: &[f64]) -> f64 {
    let mut mn = f64::INFINITY;
    let mut mx = f64::NEG_INFINITY;
    for &v in pixels {
        if v < mn {
            mn = v;
        }
        if v > mx {
            mx = v;
        }
    }
    if mx > mn {
        mx - mn
    } else {
        0.0
    }
}

#[derive(Clone)]
struct IndexedTile {
    panel_idx: usize,
    x: usize,
    y: usize,
    size: usize,
    phash: [u64; 8],
    dhash: [u64; 8],
    thumb8: [f32; 64],
    thumb8_z: [f32; 64],
}

/// Normalize an `8×8` thumbnail to zero-mean unit-variance `f32` (computed in `f64` once per tile)
/// so fast `f32` shift-tolerant pre-screening preserves full 24-bit precision across 16-bit and
/// `[0, 1]` float32 images alike.
fn normalize_thumb8_z(t: &[f32; 64]) -> [f32; 64] {
    let mut sum = 0.0_f64;
    for &v in t {
        sum += v as f64;
    }
    let mu = sum * (1.0 / 64.0);
    let mut ss = 0.0_f64;
    for &v in t {
        let d = (v as f64) - mu;
        ss += d * d;
    }
    let std = det_sqrt((ss * (1.0 / 64.0)).max(0.0));
    let inv = if std > 1e-12 { 1.0 / std } else { 0.0 };
    let mut out = [0.0_f32; 64];
    for (i, &v) in t.iter().enumerate() {
        out[i] = (((v as f64) - mu) * inv) as f32;
    }
    out
}

/// Downsample a `32×32` tile into an `8×8` box-averaged `f32` thumbnail for O(1) shift-tolerant
/// coarse pre-screening before full local alignment.
fn compute_thumb8_from_grid32(grid32: &[f64; DCT_N * DCT_N]) -> [f32; 64] {
    let mut out = [0.0_f32; 64];
    for ty in 0..8 {
        for tx in 0..8 {
            let mut sum = 0.0_f64;
            for dy in 0..4 {
                let row = (ty * 4 + dy) * DCT_N + tx * 4;
                sum += grid32[row] + grid32[row + 1] + grid32[row + 2] + grid32[row + 3];
            }
            out[ty * 8 + tx] = (sum * (1.0 / 16.0)) as f32;
        }
    }
    out
}

/// Rotate/flip an `8×8` thumbnail ONCE under dihedral orientation `op` (hoisted outside LSH
/// bucket loops so we avoid repeating the permutation on every candidate pair).
#[inline]
fn rotate_thumb8(ta: &[f32; 64], op: DihedralTransform) -> [f32; 64] {
    let mut rot_a = [0.0_f32; 64];
    for v in 0..8 {
        for u in 0..8 {
            let (sx, sy) = match op {
                DihedralTransform::Identity => (u, v),
                DihedralTransform::Rot90 => (v, 7 - u),
                DihedralTransform::Rot180 => (7 - u, 7 - v),
                DihedralTransform::Rot270 => (7 - v, u),
                DihedralTransform::FlipH => (7 - u, v),
                DihedralTransform::FlipV => (u, 7 - v),
                DihedralTransform::FlipHRot90 => (7 - v, 7 - u),
                DihedralTransform::FlipVRot90 => (v, u),
            };
            rot_a[v * 8 + u] = ta[sy * 8 + sx];
        }
    }
    rot_a
}

/// Fast `±max_cell_shift`-cell shift-tolerant NCC over a pre-rotated `8×8` `f32` thumbnail `rot_a`
/// and target thumbnail `tb`. Uses single-pass variance formulas with deterministic loop order.
#[inline]
fn thumb8_max_shifted_ncc_prerot(
    rot_a: &[f32; 64],
    tb: &[f32; 64],
    max_cell_shift: i32,
    check_inverted: bool,
) -> (f64, i64, i64) {
    let lim = max_cell_shift.clamp(1, 2);
    let mut best = -1.0_f64;
    let mut best_dx = 0i64;
    let mut best_dy = 0i64;
    for dy in -lim..=lim {
        let y0 = dy.max(0) as usize;
        let y1 = (8 + dy).min(8) as usize;
        for dx in -lim..=lim {
            let x0 = dx.max(0) as usize;
            let x1 = (8 + dx).min(8) as usize;
            let n = ((x1 - x0) * (y1 - y0)) as f64;
            let mut sa = 0.0_f64;
            let mut sb = 0.0_f64;
            let mut saa = 0.0_f64;
            let mut sbb = 0.0_f64;
            let mut sab = 0.0_f64;
            for by in y0..y1 {
                let ay = (by as i32 - dy) as usize;
                let ra = ay * 8;
                let rb = by * 8;
                for bx in x0..x1 {
                    let ax = (bx as i32 - dx) as usize;
                    let va = rot_a[ra + ax] as f64;
                    let vb = tb[rb + bx] as f64;
                    sa += va;
                    sb += vb;
                    saa += va * va;
                    sbb += vb * vb;
                    sab += va * vb;
                }
            }
            let da2 = (saa - (sa * sa) / n).max(0.0);
            let db2 = (sbb - (sb * sb) / n).max(0.0);
            let denom = det_sqrt(da2 * db2);
            if denom > 1e-12 {
                let raw = ((sab - (sa * sb) / n) / denom).clamp(-1.0, 1.0);
                let score = if check_inverted { det_fabs(raw) } else { raw };
                if score > best {
                    best = score;
                    best_dx = dx as i64;
                    best_dy = dy as i64;
                }
            }
        }
    }
    (best, best_dx, best_dy)
}

/// Zero-`sqrt` SIMD-friendly `f32` shift-tolerant gate over pre-rotated zero-mean unit-variance
/// `8×8` thumbnails (`thumb8_z`, used on large scans `>= 192px`). Checks `(0, 0)` first via a
/// 64-element dot product, then checks remaining `±max_cell_shift` shifts in `f32` without `sqrt`.
#[inline]
fn thumb8_shifted_gate_prerot_fast(
    rot_a: &[f32; 64],
    tb: &[f32; 64],
    max_cell_shift: i32,
    check_inverted: bool,
    gate: f64,
) -> Option<(i64, i64)> {
    let lim = max_cell_shift.clamp(1, 2);
    let gate_f = gate as f32;
    let gate_sq = gate_f * gate_f;
    // Fast exact (0, 0) dot product on zero-mean unit-variance thumbnails
    let mut dot0 = 0.0_f32;
    for k in 0..64 {
        dot0 += rot_a[k] * tb[k];
    }
    let ncc0 = dot0 * (1.0_f32 / 64.0_f32);
    let mut best_r2 = if check_inverted || ncc0 > 0.0 {
        ncc0 * ncc0
    } else {
        -1.0_f32
    };
    if best_r2 >= 0.81_f32.max(gate_sq) {
        return Some((0, 0));
    }
    let mut best_dx = 0i64;
    let mut best_dy = 0i64;
    let eval_shift = |dx: i32, dy: i32, best_r2: &mut f32, best_dx: &mut i64, best_dy: &mut i64| {
        let y0 = dy.max(0) as usize;
        let y1 = (8 + dy).min(8) as usize;
        let x0 = dx.max(0) as usize;
        let x1 = (8 + dx).min(8) as usize;
        let inv_n = 1.0_f32 / (((x1 - x0) * (y1 - y0)) as f32);
        let mut sa = 0.0_f32;
        let mut sb = 0.0_f32;
        let mut saa = 0.0_f32;
        let mut sbb = 0.0_f32;
        let mut sab = 0.0_f32;
        for by in y0..y1 {
            let ay = (by as i32 - dy) as usize;
            let ra = ay * 8;
            let rb = by * 8;
            for bx in x0..x1 {
                let ax = (bx as i32 - dx) as usize;
                let va = rot_a[ra + ax];
                let vb = tb[rb + bx];
                sa += va;
                sb += vb;
                saa += va * va;
                sbb += vb * vb;
                sab += va * vb;
            }
        }
        let da2 = (saa - (sa * sa) * inv_n).max(0.0_f32);
        let db2 = (sbb - (sb * sb) * inv_n).max(0.0_f32);
        let den = da2 * db2;
        if den > 1e-12_f32 {
            let num = sab - (sa * sb) * inv_n;
            if check_inverted || num > 0.0_f32 {
                let r2 = (num * num) / den;
                if r2 > *best_r2 {
                    *best_r2 = r2;
                    *best_dx = dx as i64;
                    *best_dy = dy as i64;
                }
            }
        }
    };

    // Check 4 cardinal ±1 shifts first; skip diagonals when all 5 cross shifts have |corr| < 0.50
    for &(dx, dy) in &[(-1, 0), (1, 0), (0, -1), (0, 1)] {
        eval_shift(dx, dy, &mut best_r2, &mut best_dx, &mut best_dy);
    }
    if lim == 1 {
        if best_r2 < 0.25_f32 {
            return None;
        }
        for &(dx, dy) in &[(-1, -1), (1, -1), (-1, 1), (1, 1)] {
            eval_shift(dx, dy, &mut best_r2, &mut best_dx, &mut best_dy);
        }
    } else {
        for dy in -lim..=lim {
            for dx in -lim..=lim {
                if (dx == 0 && dy == 0) || (dx.abs() + dy.abs() == 1) {
                    continue;
                }
                eval_shift(dx, dy, &mut best_r2, &mut best_dx, &mut best_dy);
            }
        }
    }
    if best_r2 >= gate_sq {
        Some((best_dx, best_dy))
    } else {
        None
    }
}

/// Fast `±max_cell_shift`-cell shift-tolerant NCC over `8×8` thumbnails across dihedral orientation `op`.
fn thumb8_max_shifted_ncc(
    ta: &[f32; 64],
    tb: &[f32; 64],
    op: DihedralTransform,
    max_cell_shift: i32,
    check_inverted: bool,
) -> (f64, i64, i64) {
    let rot_a = rotate_thumb8(ta, op);
    thumb8_max_shifted_ncc_prerot(&rot_a, tb, max_cell_shift, check_inverted)
}

#[derive(Clone, Copy)]
struct VerifiedSeed {
    op: DihedralTransform,
    tx: i64,
    ty: i64,
    ncc: f64,
}

fn is_excluded_inset_pair(
    pa: &ManuscriptPanelInput,
    pb: &ManuscriptPanelInput,
    known_links: &BTreeSet<(String, String)>,
) -> bool {
    if pa.inset_parent_id.as_deref() == Some(pb.panel_id.as_str())
        || pb.inset_parent_id.as_deref() == Some(pa.panel_id.as_str())
    {
        return true;
    }
    let key = if pa.panel_id <= pb.panel_id {
        (pa.panel_id.clone(), pb.panel_id.clone())
    } else {
        (pb.panel_id.clone(), pa.panel_id.clone())
    };
    known_links.contains(&key)
}

fn tile_positions(dim: usize, tile_size: usize, stride: usize) -> Vec<usize> {
    if dim < tile_size {
        return Vec::new();
    }
    let last = dim - tile_size;
    let mut pos = Vec::new();
    let mut p = 0usize;
    while p <= last {
        pos.push(p);
        p += stride;
    }
    if pos.last().copied() != Some(last) {
        pos.push(last);
    }
    pos
}

/// 2-stage coarse-to-fine local shift refinement around `(tile_a, tile_b, op)`
/// within `±max_shift` pixels guided by the `8×8` coarse shift hint `(hint_dx8, hint_dy8)`.
#[allow(clippy::too_many_arguments)]
fn refine_tile_alignment(
    panel_a: &PreparedPanel<'_>,
    panel_b: &PreparedPanel<'_>,
    tile_a: &IndexedTile,
    tile_b: &IndexedTile,
    op: DihedralTransform,
    max_shift: i64,
    hint_dx8: i64,
    hint_dy8: i64,
    intra_panel: bool,
    allow_inverted: bool,
    fast_coarse: bool,
    params: &ManuscriptScanParams,
) -> Option<VerifiedSeed> {
    let s = tile_a.size;
    let box_a = BBox2D::new(tile_a.x, tile_a.y, s, s);
    let max_xb = (panel_b.width - s) as i64;
    let max_yb = (panel_b.height - s) as i64;

    // Stage 1: O(1) coarse search (step 2) focused around the thumb8 shift hint (which covers
    // ±max_shift via multi-cell thumb8 shifts) plus (0, 0).
    let cell = ((s / 8).max(2)) as i64;
    let cx_hint = (hint_dx8 * cell).clamp(-max_shift, max_shift);
    let cy_hint = (hint_dy8 * cell).clamp(-max_shift, max_shift);
    let mut coarse_offsets = [(0i64, 0i64); 26];
    let mut n_coarse = 0usize;
    let push_unique = |arr: &mut [(i64, i64)], len: &mut usize, pt: (i64, i64)| {
        if !arr[..*len].contains(&pt) && *len < arr.len() {
            arr[*len] = pt;
            *len += 1;
        }
    };
    push_unique(&mut coarse_offsets, &mut n_coarse, (0, 0));
    let span: &[i64] = if !fast_coarse && max_shift > cell + 2 {
        &[-4, -2, 0, 2, 4]
    } else {
        &[-2, 0, 2]
    };
    for &ody in span {
        for &odx in span {
            let dx = (cx_hint + odx).clamp(-max_shift, max_shift);
            let dy = (cy_hint + ody).clamp(-max_shift, max_shift);
            push_unique(&mut coarse_offsets, &mut n_coarse, (dx, dy));
        }
    }

    let large_pair = panel_a
        .width
        .max(panel_a.height)
        .max(panel_b.width.max(panel_b.height))
        >= 192;
    let coarse_gate = if large_pair {
        if intra_panel {
            (params.min_ncc - 0.08).clamp(0.76, 0.82)
        } else {
            (params.min_ncc - 0.14).clamp(0.70, 0.78)
        }
    } else {
        (params.min_ncc - 0.24).clamp(0.58, 0.76)
    };

    let mut coarse_candidates = [(f64::NEG_INFINITY, 0i64, 0i64); 26];
    let mut n_cands = 0usize;
    if large_pair {
        // Two-phase zero-sqrt coarse search on large panels: test (cx_hint, cy_hint) + 4 cardinal
        // step-2 neighbors first (5 zero-sqrt calls!) and early-reject hopeless false pairs before
        // evaluating diagonals or extended offsets.
        let coarse_gate_sq = coarse_gate * coarse_gate;
        let early_sq = (coarse_gate - 0.06).max(0.50);
        let early_sq = early_sq * early_sq;
        let mut tested_c = [(0i64, 0i64); 26];
        let mut n_tested_c = 0usize;
        let eval_coarse_r2 = |dx: i64,
                              dy: i64,
                              cands: &mut [(f64, i64, i64); 26],
                              n_cands: &mut usize| {
            let bx = (tile_b.x as i64) + dx;
            let by = (tile_b.y as i64) + dy;
            if bx >= 0 && by >= 0 && bx <= max_xb && by <= max_yb {
                let box_b = BBox2D::new(bx as usize, by as usize, s, s);
                if !intra_panel || !box_a.overlaps(box_b) {
                    let (tx, ty) =
                        tile_pair_translation(tile_a.x, tile_a.y, bx as usize, by as usize, s, op);
                    if let Some(r2) = compute_coarse_square_r2_box2(
                        &panel_a.box2_pixels,
                        panel_a.width,
                        &panel_b.box2_pixels,
                        panel_b.width,
                        tile_a.x,
                        tile_a.y,
                        s,
                        op,
                        tx,
                        ty,
                        allow_inverted,
                    ) {
                        cands[*n_cands] = (r2, dx, dy);
                        *n_cands += 1;
                    }
                }
            }
        };
        let cross_c: [(i64, i64); 5] = [(0, 0), (-2, 0), (2, 0), (0, -2), (0, 2)];
        let mut best_cross_r2 = -1.0_f64;
        for &(odx, ody) in &cross_c {
            let dx = (cx_hint + odx).clamp(-max_shift, max_shift);
            let dy = (cy_hint + ody).clamp(-max_shift, max_shift);
            if !tested_c[..n_tested_c].contains(&(dx, dy)) && n_tested_c < tested_c.len() {
                tested_c[n_tested_c] = (dx, dy);
                n_tested_c += 1;
                let prev = n_cands;
                eval_coarse_r2(dx, dy, &mut coarse_candidates, &mut n_cands);
                if n_cands > prev && coarse_candidates[prev].0 > best_cross_r2 {
                    best_cross_r2 = coarse_candidates[prev].0;
                }
            }
        }
        if best_cross_r2 < early_sq {
            return None;
        }
        for &(dx, dy) in &coarse_offsets[..n_coarse] {
            if !tested_c[..n_tested_c].contains(&(dx, dy)) && n_tested_c < tested_c.len() {
                tested_c[n_tested_c] = (dx, dy);
                n_tested_c += 1;
                eval_coarse_r2(dx, dy, &mut coarse_candidates, &mut n_cands);
            }
        }
        let coarse_slice = &mut coarse_candidates[..n_cands];
        coarse_slice.sort_by(|a, b| {
            b.0.total_cmp(&a.0)
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| a.2.cmp(&b.2))
        });
        let best_r2 = coarse_slice.first().map(|c| c.0).unwrap_or(-1.0);
        if best_r2 < coarse_gate_sq {
            return None;
        }
        // Convert only top 2 winning r² values to linear correlation scale for Stage 2 tie check
        for item in coarse_slice.iter_mut().take(2) {
            item.0 = det_sqrt(item.0.max(0.0));
        }
    } else {
        for &(dx, dy) in &coarse_offsets[..n_coarse] {
            let bx = (tile_b.x as i64) + dx;
            let by = (tile_b.y as i64) + dy;
            if bx >= 0 && by >= 0 && bx <= max_xb && by <= max_yb {
                let box_b = BBox2D::new(bx as usize, by as usize, s, s);
                if !intra_panel || !box_a.overlaps(box_b) {
                    let (tx, ty) =
                        tile_pair_translation(tile_a.x, tile_a.y, bx as usize, by as usize, s, op);
                    if let Some(c_ncc) = compute_coarse_square_ncc_box2(
                        &panel_a.box2_pixels,
                        panel_a.width,
                        &panel_b.box2_pixels,
                        panel_b.width,
                        tile_a.x,
                        tile_a.y,
                        s,
                        op,
                        tx,
                        ty,
                    ) {
                        let score = if allow_inverted {
                            det_fabs(c_ncc)
                        } else {
                            c_ncc
                        };
                        coarse_candidates[n_cands] = (score, dx, dy);
                        n_cands += 1;
                    }
                }
            }
        }
        let coarse_slice = &mut coarse_candidates[..n_cands];
        coarse_slice.sort_by(|a, b| {
            b.0.total_cmp(&a.0)
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| a.2.cmp(&b.2))
        });
    }

    let coarse_slice = &coarse_candidates[..n_cands];
    let best_coarse = coarse_slice.first().map(|c| c.0).unwrap_or(-1.0);
    if best_coarse < coarse_gate {
        return None;
    }

    // Stage 2: exact full-resolution |NCC| refinement (fast deterministic f64 search, then
    // confirmed via full NeumaierSum compute_region_correlation below)
    let mut best: Option<(f64, usize, usize, i64, i64)> = None;
    let eval_fine = |dx: i64, dy: i64, best: &mut Option<(f64, usize, usize, i64, i64)>| {
        let bx = (tile_b.x as i64) + dx;
        let by = (tile_b.y as i64) + dy;
        if bx < 0 || by < 0 || bx > max_xb || by > max_yb {
            return;
        }
        let b_ux = bx as usize;
        let b_uy = by as usize;
        let box_b = BBox2D::new(b_ux, b_uy, s, s);
        if intra_panel && box_a.overlaps(box_b) {
            return;
        }
        let (tx, ty) = tile_pair_translation(tile_a.x, tile_a.y, b_ux, b_uy, s, op);
        if let Some(ncc) = compute_square_ncc_fast(
            &panel_a.pixels,
            panel_a.width,
            &panel_b.pixels,
            panel_b.width,
            tile_a.x,
            tile_a.y,
            s,
            op,
            tx,
            ty,
        ) {
            let score = if allow_inverted { det_fabs(ncc) } else { ncc };
            let better = match *best {
                None => true,
                Some((bn, _, _, _, _)) => {
                    let best_score = if allow_inverted { det_fabs(bn) } else { bn };
                    score > best_score
                }
            };
            if better {
                *best = Some((ncc, b_ux, b_uy, tx, ty));
            }
        }
    };

    if large_pair {
        // Two-phase fine search for large panels (>= 192px): check best coarse offset + 4 cardinal
        // neighbors first (5 evals) and early-reject obvious false pairs before testing diagonals
        // or the 2nd coarse peak (cuts Stage 2 work 2.5-3x on dense round-nuclei images).
        let mut tested = [(0i64, 0i64); 19];
        let mut n_tested = 0usize;
        let (_, cdx0, cdy0) = coarse_slice[0];
        let cross: [(i64, i64); 5] = [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)];
        for &(ox, oy) in &cross {
            let ndx = (cdx0 + ox).clamp(-max_shift, max_shift);
            let ndy = (cdy0 + oy).clamp(-max_shift, max_shift);
            if !tested[..n_tested].contains(&(ndx, ndy)) && n_tested < tested.len() {
                tested[n_tested] = (ndx, ndy);
                n_tested += 1;
                eval_fine(ndx, ndy, &mut best);
            }
        }
        let cross_best = best
            .map(|(bn, _, _, _, _)| if allow_inverted { det_fabs(bn) } else { bn })
            .unwrap_or(-1.0);
        if cross_best < params.min_ncc - 0.08 {
            return None;
        }
        let diags: [(i64, i64); 4] = [(-1, -1), (1, -1), (-1, 1), (1, 1)];
        for &(ox, oy) in &diags {
            let ndx = (cdx0 + ox).clamp(-max_shift, max_shift);
            let ndy = (cdy0 + oy).clamp(-max_shift, max_shift);
            if !tested[..n_tested].contains(&(ndx, ndy)) && n_tested < tested.len() {
                tested[n_tested] = (ndx, ndy);
                n_tested += 1;
                eval_fine(ndx, ndy, &mut best);
            }
        }
        let cur_best = best
            .map(|(bn, _, _, _, _)| if allow_inverted { det_fabs(bn) } else { bn })
            .unwrap_or(-1.0);
        if cur_best < params.min_ncc && coarse_slice.len() > 1 {
            let (cncc1, cdx1, cdy1) = coarse_slice[1];
            if cncc1 >= coarse_gate && cncc1 + 0.015 >= best_coarse {
                for oy in -1..=1 {
                    for ox in -1..=1 {
                        let ndx = (cdx1 + ox).clamp(-max_shift, max_shift);
                        let ndy = (cdy1 + oy).clamp(-max_shift, max_shift);
                        if !tested[..n_tested].contains(&(ndx, ndy)) && n_tested < tested.len() {
                            tested[n_tested] = (ndx, ndy);
                            n_tested += 1;
                            eval_fine(ndx, ndy, &mut best);
                        }
                    }
                }
            }
        }
    } else {
        // Small panels (< 192px): preserve exact deterministic offset ordering for 0-bit golden parity
        let mut fine_offsets = [(0i64, 0i64); 19];
        let mut n_fine = 0usize;
        push_unique(&mut fine_offsets, &mut n_fine, (0, 0));
        for (rank, &(cncc, cdx, cdy)) in coarse_slice.iter().take(2).enumerate() {
            if cncc < coarse_gate || (rank == 1 && cncc + 0.03 < best_coarse) {
                break;
            }
            for oy in -1..=1 {
                for ox in -1..=1 {
                    let ndx = (cdx + ox).clamp(-max_shift, max_shift);
                    let ndy = (cdy + oy).clamp(-max_shift, max_shift);
                    push_unique(&mut fine_offsets, &mut n_fine, (ndx, ndy));
                }
            }
        }
        fine_offsets[..n_fine].sort_unstable();
        for &(dx, dy) in &fine_offsets[..n_fine] {
            eval_fine(dx, dy, &mut best);
        }
    }

    let (best_ncc, _, _, best_tx, best_ty) = best?;
    let best_score = if allow_inverted {
        det_fabs(best_ncc)
    } else {
        best_ncc
    };
    if best_score < params.min_ncc {
        return None;
    }

    // Ultra-fast high-pass pre-reject before expensive NeumaierSum planar detrending + structure:
    // Kills smooth unrelated fluorescence cell pairs (BBBC038/BBBC039) with macro NCC >= 0.90
    // yet near-zero high-pass correlation in ~150 ns!
    if s >= 8 {
        let hp_floor = params.min_high_pass_ncc.min(0.30);
        let hp_fast = compute_square_ncc_fast(
            &panel_a.hp_pixels,
            panel_a.width,
            &panel_b.hp_pixels,
            panel_b.width,
            tile_a.x + 1,
            tile_a.y + 1,
            s - 2,
            op,
            best_tx,
            best_ty,
        )?;
        let hp_score = if best_ncc < 0.0 { -hp_fast } else { hp_fast };
        if hp_score < hp_floor {
            return None;
        }
    }

    // Confirm planar-detrended NCC, high-pass/band-pass detail NCC & non-ramp texture on aligned tiles
    let corr = compute_region_correlation(panel_a, panel_b, box_a, op, best_tx, best_ty)?;
    if (!allow_inverted && corr.ncc < 0.0)
        || !corr_passes_verified(
            panel_a, panel_b, box_a, op, best_tx, best_ty, &corr, params, false,
        )
    {
        return None;
    }

    Some(VerifiedSeed {
        op,
        tx: best_tx,
        ty: best_ty,
        ncc: corr.ncc,
    })
}

/// Evaluate mean normalized squared residual along a 1-pixel horizontal or vertical strip
/// under the linear fit `B ≈ alpha * A + beta` AND its local 1D-difference high-pass residual
/// (preventing expansion into uncorrelated noisy membrane background around bright blot bands!).
/// Returns `(raw_norm_mse, hp_norm_mse, strip_var_a)`.
#[allow(clippy::too_many_arguments)]
fn strip_residual_stats(
    panel_a: &[f64],
    wa: usize,
    panel_b: &[f64],
    wb: usize,
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
    op: DihedralTransform,
    tx: i64,
    ty: i64,
    alpha: f64,
    beta: f64,
    var_b: f64,
) -> (f64, f64, f64) {
    let n = (w * h) as f64;
    if n <= 0.0 || var_b <= 1e-18 {
        return (f64::INFINITY, f64::INFINITY, 0.0);
    }
    let mut mse = NeumaierSum::new();
    let mut sa = NeumaierSum::new();
    let mut vals_a = Vec::with_capacity(w * h);
    let mut vals_b = Vec::with_capacity(w * h);
    for dy in 0..h {
        let y = y0 + dy;
        let row_a = y * wa;
        for dx in 0..w {
            let x = x0 + dx;
            let (u, v) = forward_point(x as i64, y as i64, op, tx, ty);
            let va = panel_a[row_a + x];
            let vb = panel_b[(v as usize) * wb + (u as usize)];
            vals_a.push(va);
            vals_b.push(vb);
            let err = vb - (alpha * va + beta);
            mse.add(err * err);
            sa.add(va);
        }
    }
    let ma = sa.total() / n;
    let mut da2 = NeumaierSum::new();
    for &va in &vals_a {
        let d = va - ma;
        da2.add(d * d);
    }

    // 1D along-strip high-pass residual: `(vb[k] - vb[k-1]) - alpha*(va[k] - va[k-1])`
    // Normalized by local strip high-pass energy so uncorrelated background noise gives ~2.0!
    let hp_norm_mse = if vals_a.len() >= 3 {
        let mut hp_err_ss = NeumaierSum::new();
        let mut hp_ref_ss = NeumaierSum::new();
        for k in 1..vals_a.len() {
            let d_a = vals_a[k] - vals_a[k - 1];
            let d_b = vals_b[k] - vals_b[k - 1];
            let he = d_b - alpha * d_a;
            hp_err_ss.add(he * he);
            hp_ref_ss.add(0.5 * (d_b * d_b + (alpha * d_a) * (alpha * d_a)));
        }
        let ref_e = hp_ref_ss.total();
        if ref_e > 1e-12 {
            hp_err_ss.total() / ref_e
        } else {
            0.0
        }
    } else {
        0.0
    };

    (
        (mse.total() / n) / var_b,
        hp_norm_mse,
        (da2.total() / n).max(0.0),
    )
}

/// Refine a candidate source bounding box inside `overlap` to 1-pixel accuracy
/// by trimming mismatched edge strips and expanding into tightly matching edge strips.
#[allow(clippy::too_many_arguments)]
fn refine_bbox_edges(
    panel_a: &PreparedPanel<'_>,
    panel_b: &PreparedPanel<'_>,
    initial_bbox: BBox2D,
    overlap: BBox2D,
    op: DihedralTransform,
    tx: i64,
    ty: i64,
    intra_panel: bool,
    max_expand: usize,
    params: &ManuscriptScanParams,
) -> Option<(BBox2D, RegionCorrelation)> {
    let initial_corr = compute_region_correlation(panel_a, panel_b, initial_bbox, op, tx, ty)?;
    let mut bbox = initial_bbox;
    let mut corr = compute_region_correlation(panel_a, panel_b, bbox, op, tx, ty)?;
    let min_side = params.min_match_size_px.max(8);
    let var_b = (corr.std_b * corr.std_b).max(1e-12);
    let min_strip_var = (params.min_tile_std * params.min_tile_std) * 0.25;

    // 1. Trim mismatched outer 1-pixel strips (up to max_expand per side)
    // Trim when raw MSE diverges (>0.14), when HP residual diverges with raw divergence, OR when
    // the 1D strip high-pass residual exceeds 1.35 (uncorrelated noise border around a copied
    // high-contrast blot band where macro MSE relative to band variance is small yet HP corr < 0.32).
    let trim_raw = 0.14;
    let trim_hp = 0.55;
    let trim_hp_raw_gate = 0.04;
    let trim_hp_uncorr = 1.35;
    for _ in 0..max_expand {
        let mut trimmed = false;
        if bbox.width > min_side {
            let (err_l, hp_l, _) = strip_residual_stats(
                &panel_a.pixels,
                panel_a.width,
                &panel_b.pixels,
                panel_b.width,
                bbox.x,
                bbox.y,
                1,
                bbox.height,
                op,
                tx,
                ty,
                corr.alpha,
                corr.beta,
                var_b,
            );
            if err_l > trim_raw
                || (hp_l > trim_hp && err_l > trim_hp_raw_gate)
                || hp_l > trim_hp_uncorr
            {
                bbox.x += 1;
                bbox.width -= 1;
                trimmed = true;
            }
        }
        if bbox.width > min_side {
            let (err_r, hp_r, _) = strip_residual_stats(
                &panel_a.pixels,
                panel_a.width,
                &panel_b.pixels,
                panel_b.width,
                bbox.x1() - 1,
                bbox.y,
                1,
                bbox.height,
                op,
                tx,
                ty,
                corr.alpha,
                corr.beta,
                var_b,
            );
            if err_r > trim_raw
                || (hp_r > trim_hp && err_r > trim_hp_raw_gate)
                || hp_r > trim_hp_uncorr
            {
                bbox.width -= 1;
                trimmed = true;
            }
        }
        if bbox.height > min_side {
            let (err_t, hp_t, _) = strip_residual_stats(
                &panel_a.pixels,
                panel_a.width,
                &panel_b.pixels,
                panel_b.width,
                bbox.x,
                bbox.y,
                bbox.width,
                1,
                op,
                tx,
                ty,
                corr.alpha,
                corr.beta,
                var_b,
            );
            if err_t > trim_raw
                || (hp_t > trim_hp && err_t > trim_hp_raw_gate)
                || hp_t > trim_hp_uncorr
            {
                bbox.y += 1;
                bbox.height -= 1;
                trimmed = true;
            }
        }
        if bbox.height > min_side {
            let (err_b, hp_b, _) = strip_residual_stats(
                &panel_a.pixels,
                panel_a.width,
                &panel_b.pixels,
                panel_b.width,
                bbox.x,
                bbox.y1() - 1,
                bbox.width,
                1,
                op,
                tx,
                ty,
                corr.alpha,
                corr.beta,
                var_b,
            );
            if err_b > trim_raw
                || (hp_b > trim_hp && err_b > trim_hp_raw_gate)
                || hp_b > trim_hp_uncorr
            {
                bbox.height -= 1;
                trimmed = true;
            }
        }
        if !trimmed {
            break;
        }
    }

    // Recompute linear fit after trimming
    corr = compute_region_correlation(panel_a, panel_b, bbox, op, tx, ty)?;
    let var_b = (corr.std_b * corr.std_b).max(1e-12);

    // 2. Expand outward 1 pixel at a time into tightly matching strips (both raw & high-pass!)
    let expand_raw = 0.08;
    let expand_hp = 0.25;
    for _ in 0..max_expand {
        let mut expanded = false;
        // Left
        if bbox.x > overlap.x {
            let cand = BBox2D::new(bbox.x - 1, bbox.y, bbox.width + 1, bbox.height);
            let non_ov = !intra_panel
                || map_bbox_forward(cand, op, tx, ty, panel_b.width, panel_b.height)
                    .map(|tb| !cand.overlaps(tb))
                    .unwrap_or(false);
            if non_ov {
                let (err, hp_err, sv) = strip_residual_stats(
                    &panel_a.pixels,
                    panel_a.width,
                    &panel_b.pixels,
                    panel_b.width,
                    bbox.x - 1,
                    bbox.y,
                    1,
                    bbox.height,
                    op,
                    tx,
                    ty,
                    corr.alpha,
                    corr.beta,
                    var_b,
                );
                if err < expand_raw && hp_err < expand_hp && sv >= min_strip_var {
                    bbox = cand;
                    expanded = true;
                }
            }
        }
        // Right
        if bbox.x1() < overlap.x1() {
            let cand = BBox2D::new(bbox.x, bbox.y, bbox.width + 1, bbox.height);
            let non_ov = !intra_panel
                || map_bbox_forward(cand, op, tx, ty, panel_b.width, panel_b.height)
                    .map(|tb| !cand.overlaps(tb))
                    .unwrap_or(false);
            if non_ov {
                let (err, hp_err, sv) = strip_residual_stats(
                    &panel_a.pixels,
                    panel_a.width,
                    &panel_b.pixels,
                    panel_b.width,
                    bbox.x1(),
                    bbox.y,
                    1,
                    bbox.height,
                    op,
                    tx,
                    ty,
                    corr.alpha,
                    corr.beta,
                    var_b,
                );
                if err < expand_raw && hp_err < expand_hp && sv >= min_strip_var {
                    bbox = cand;
                    expanded = true;
                }
            }
        }
        // Top
        if bbox.y > overlap.y {
            let cand = BBox2D::new(bbox.x, bbox.y - 1, bbox.width, bbox.height + 1);
            let non_ov = !intra_panel
                || map_bbox_forward(cand, op, tx, ty, panel_b.width, panel_b.height)
                    .map(|tb| !cand.overlaps(tb))
                    .unwrap_or(false);
            if non_ov {
                let (err, hp_err, sv) = strip_residual_stats(
                    &panel_a.pixels,
                    panel_a.width,
                    &panel_b.pixels,
                    panel_b.width,
                    bbox.x,
                    bbox.y - 1,
                    bbox.width,
                    1,
                    op,
                    tx,
                    ty,
                    corr.alpha,
                    corr.beta,
                    var_b,
                );
                if err < expand_raw && hp_err < expand_hp && sv >= min_strip_var {
                    bbox = cand;
                    expanded = true;
                }
            }
        }
        // Bottom
        if bbox.y1() < overlap.y1() {
            let cand = BBox2D::new(bbox.x, bbox.y, bbox.width, bbox.height + 1);
            let non_ov = !intra_panel
                || map_bbox_forward(cand, op, tx, ty, panel_b.width, panel_b.height)
                    .map(|tb| !cand.overlaps(tb))
                    .unwrap_or(false);
            if non_ov {
                let (err, hp_err, sv) = strip_residual_stats(
                    &panel_a.pixels,
                    panel_a.width,
                    &panel_b.pixels,
                    panel_b.width,
                    bbox.x,
                    bbox.y1(),
                    bbox.width,
                    1,
                    op,
                    tx,
                    ty,
                    corr.alpha,
                    corr.beta,
                    var_b,
                );
                if err < expand_raw && hp_err < expand_hp && sv >= min_strip_var {
                    bbox = cand;
                    expanded = true;
                }
            }
        }
        if !expanded {
            break;
        }
    }

    let final_corr = compute_region_correlation(panel_a, panel_b, bbox, op, tx, ty)?;
    // Safety fallback: if edge refinement degraded high-pass/raw |NCC| below thresholds, preserve initial_bbox
    if (det_fabs(final_corr.ncc) < params.min_ncc
        || det_fabs(final_corr.high_pass_ncc) < params.min_high_pass_ncc)
        && det_fabs(initial_corr.ncc) >= params.min_ncc
        && det_fabs(initial_corr.high_pass_ncc) >= params.min_high_pass_ncc
    {
        return Some((initial_bbox, initial_corr));
    }
    Some((bbox, final_corr))
}

#[allow(clippy::too_many_arguments)]
fn build_match_record(
    panel_a: &PreparedPanel<'_>,
    panel_b: &PreparedPanel<'_>,
    mut source_bbox: BBox2D,
    mut target_bbox: BBox2D,
    mut op: DihedralTransform,
    corr: &RegionCorrelation,
    intra_panel: bool,
    hasher: &DctHasher,
) -> ManuscriptMatch {
    if intra_panel && target_bbox < source_bbox {
        std::mem::swap(&mut source_bbox, &mut target_bbox);
        op = op.inverse();
    }

    let ph_a = hasher.compute_region_phash(&panel_a.pixels, panel_a.width, source_bbox, op);
    let ph_b = hasher.compute_region_phash(
        &panel_b.pixels,
        panel_b.width,
        target_bbox,
        DihedralTransform::Identity,
    );
    let eff_ph_a = if corr.ncc < 0.0 {
        (!ph_a) & PHASH_MASK
    } else {
        ph_a
    };
    let phash_hamming = (eff_ph_a ^ ph_b).count_ones();

    let dh_a = compute_region_dhash(&panel_a.pixels, panel_a.width, source_bbox, op);
    let dh_b = compute_region_dhash(
        &panel_b.pixels,
        panel_b.width,
        target_bbox,
        DihedralTransform::Identity,
    );
    let eff_dh_a = if corr.ncc < 0.0 { !dh_a } else { dh_a };
    let dhash_hamming = (eff_dh_a ^ dh_b).count_ones();

    let min_panel_area = (panel_a.width * panel_a.height).min(panel_b.width * panel_b.height);
    let coverage = if min_panel_area > 0 {
        (source_bbox.area() as f64) / (min_panel_area as f64)
    } else {
        0.0
    };

    let kind = if intra_panel {
        MatchKind::IntraPanelClone
    } else if coverage >= 0.85 {
        if op == DihedralTransform::Identity && corr.ncc >= 0.0 {
            MatchKind::ExactDuplicate
        } else {
            MatchKind::TransformedDuplicate
        }
    } else {
        MatchKind::PartialCropOverlap
    };

    let is_cross_folder = !intra_panel
        && match (&panel_a.input.folder_group, &panel_b.input.folder_group) {
            (Some(fa), Some(fb)) => fa != fb,
            _ => false,
        };

    let abs_ncc = det_fabs(corr.ncc).clamp(0.0, 1.0);
    let abs_det = det_fabs(corr.detrended_ncc).clamp(0.0, 1.0);
    let abs_hp = det_fabs(corr.high_pass_ncc).clamp(0.0, 1.0);
    let area_weight = ((source_bbox.area() as f64) / 576.0).clamp(0.75, 1.0);
    let confidence = (0.55 * abs_ncc + 0.25 * abs_det + 0.20 * abs_hp) * area_weight;
    let confidence = confidence.clamp(0.0, 1.0);

    let severity = if abs_ncc >= 0.97
        || (intra_panel && abs_ncc >= 0.95)
        || (matches!(
            kind,
            MatchKind::ExactDuplicate | MatchKind::TransformedDuplicate
        ) && abs_ncc >= 0.95)
    {
        MatchSeverity::Critical
    } else if abs_ncc >= 0.93 {
        MatchSeverity::High
    } else {
        MatchSeverity::Medium
    };

    ManuscriptMatch {
        source_panel_id: panel_a.input.panel_id.clone(),
        source_bbox,
        target_panel_id: panel_b.input.panel_id.clone(),
        target_bbox,
        transform: op,
        kind,
        is_cross_folder,
        ncc: canonical_f64(corr.ncc),
        detrended_ncc: canonical_f64(corr.detrended_ncc),
        high_pass_ncc: canonical_f64(corr.high_pass_ncc),
        phash_hamming,
        dhash_hamming,
        confidence: canonical_f64(confidence),
        severity,
    }
}

/// Extract verified merged bounding-box matches for a panel pair `(panel_a, panel_b)` from
/// its clustered `(op, tx, ty)` seed hypotheses.
fn extract_pair_matches(
    panel_a: &PreparedPanel<'_>,
    panel_b: &PreparedPanel<'_>,
    seeds: &[VerifiedSeed],
    intra_panel: bool,
    params: &ManuscriptScanParams,
    hasher: &DctHasher,
) -> Vec<ManuscriptMatch> {
    if seeds.is_empty() {
        return Vec::new();
    }

    // Sort seeds deterministically by highest |NCC| so clustering picks the sharpest alignment
    let mut sorted_seeds = seeds.to_vec();
    sorted_seeds.sort_by(|a, b| {
        det_fabs(b.ncc)
            .total_cmp(&det_fabs(a.ncc))
            .then_with(|| a.op.cmp(&b.op))
            .then_with(|| a.tx.cmp(&b.tx))
            .then_with(|| a.ty.cmp(&b.ty))
    });

    // Cluster nearby (op, tx, ty) hypotheses (within ±2 px)
    let mut clusters: Vec<VerifiedSeed> = Vec::new();
    for s in sorted_seeds {
        let already = clusters
            .iter()
            .any(|c| c.op == s.op && (c.tx - s.tx).abs() <= 2 && (c.ty - s.ty).abs() <= 2);
        if !already {
            clusters.push(s);
        }
    }

    let max_pair_dim = panel_a
        .width
        .max(panel_a.height)
        .max(panel_b.width.max(panel_b.height));
    let large_pair = max_pair_dim >= 192;
    let min_side = if max_pair_dim >= 256 {
        params.min_match_size_px.max(40)
    } else if max_pair_dim >= 192 {
        params.min_match_size_px.max(36)
    } else {
        params.min_match_size_px.max(8)
    };
    // Allow smaller rectangular single-band Western blot clones (e.g., 48x28, 56x32, 52x30) and
    // single-cell clones (e.g., 34x34) down to min_dim >= 24 when verified by pixel-exact 2D clone proof.
    let min_exact_side = if large_pair {
        params.min_match_size_px.max(24)
    } else {
        min_side
    };
    let min_block_ncc = (params.min_ncc - 0.06).max(0.80);
    let mut candidates: Vec<ManuscriptMatch> = Vec::new();

    for hyp in clusters {
        let Some(overlap) = overlap_domain_in_source(
            panel_a.width,
            panel_a.height,
            panel_b.width,
            panel_b.height,
            hyp.op,
            hyp.tx,
            hyp.ty,
        ) else {
            continue;
        };
        if overlap.width < min_exact_side || overlap.height < min_exact_side {
            continue;
        }

        // Fast-path: check if full overlapping domain is a full-panel / whole-crop match
        let min_panel_area = (panel_a.width * panel_a.height).min(panel_b.width * panel_b.height);
        let mut rejected_zslice_like = false;
        if !intra_panel {
            let ov_coverage = if min_panel_area > 0 {
                (overlap.area() as f64) / (min_panel_area as f64)
            } else {
                0.0
            };
            if ov_coverage >= 0.85 {
                if let Some(full_corr) =
                    compute_region_correlation(panel_a, panel_b, overlap, hyp.op, hyp.tx, hyp.ty)
                {
                    if corr_passes_verified(
                        panel_a, panel_b, overlap, hyp.op, hyp.tx, hyp.ty, &full_corr, params, true,
                    ) {
                        if let Some(target_bbox) = map_bbox_forward(
                            overlap,
                            hyp.op,
                            hyp.tx,
                            hyp.ty,
                            panel_b.width,
                            panel_b.height,
                        ) {
                            candidates.push(build_match_record(
                                panel_a,
                                panel_b,
                                overlap,
                                target_bbox,
                                hyp.op,
                                &full_corr,
                                false,
                                hasher,
                            ));
                            continue;
                        }
                    } else if large_pair
                        && det_fabs(full_corr.ncc) >= 0.92
                        && det_fabs(full_corr.detrended_ncc) >= 0.90
                        && det_fabs(full_corr.high_pass_ncc) < 0.48
                    {
                        // Adjacent optical confocal Z-slices (e.g., flybrain z=25..28) share global
                        // macro structure (NCC 0.94..0.98) yet uncorrelated 3x3 out-of-focus detail
                        // (HP < 0.48). Prevent micro-block growing from carving small <35% focal
                        // islands unless they are pixel-exact localized pastes!
                        rejected_zslice_like = true;
                    }
                }
            }
        }

        // Dense micro-block verification & 8-connected component growing inside `overlap`
        let win = 16usize.min(overlap.width).min(overlap.height).max(8);
        let step = if overlap.width.max(overlap.height) > 384 {
            8
        } else {
            4
        };
        let xs = tile_positions(overlap.width, win, step);
        let ys = tile_positions(overlap.height, win, step);
        let gx_len = xs.len();
        let gy_len = ys.len();
        if gx_len == 0 || gy_len == 0 {
            continue;
        }

        let hyp_sign = if hyp.ncc < 0.0 { -1.0 } else { 1.0 };
        let mut active = vec![false; gx_len * gy_len];
        for (gy, &ry) in ys.iter().enumerate() {
            let ay = overlap.y + ry;
            for (gx, &rx) in xs.iter().enumerate() {
                let ax = overlap.x + rx;
                let blk_a = BBox2D::new(ax, ay, win, win);
                if intra_panel {
                    let Some(blk_b) = map_bbox_forward(
                        blk_a,
                        hyp.op,
                        hyp.tx,
                        hyp.ty,
                        panel_b.width,
                        panel_b.height,
                    ) else {
                        continue;
                    };
                    if blk_a.overlaps(blk_b) {
                        continue;
                    }
                }
                let std_a_ok = if large_pair {
                    let inv_n = 1.0_f64 / ((win * win) as f64);
                    let mut sa = 0.0_f64;
                    let mut saa = 0.0_f64;
                    for dy in 0..win {
                        let r = (ay + dy) * panel_a.width + ax;
                        for dx in 0..win {
                            let v = panel_a.pixels[r + dx];
                            sa += v;
                            saa += v * v;
                        }
                    }
                    let var_a = (saa * inv_n - (sa * inv_n) * (sa * inv_n)).max(0.0);
                    var_a >= params.min_tile_std * params.min_tile_std
                } else {
                    let (_, std_a, _) =
                        tile_variance_and_texture(&panel_a.pixels, panel_a.width, ax, ay, win);
                    std_a >= params.min_tile_std
                };
                if !std_a_ok {
                    continue;
                }
                let blk_ncc = if large_pair {
                    compute_square_ncc_fast(
                        &panel_a.pixels,
                        panel_a.width,
                        &panel_b.pixels,
                        panel_b.width,
                        ax,
                        ay,
                        win,
                        hyp.op,
                        hyp.tx,
                        hyp.ty,
                    )
                } else {
                    compute_square_ncc(
                        &panel_a.pixels,
                        panel_a.width,
                        &panel_b.pixels,
                        panel_b.width,
                        ax,
                        ay,
                        win,
                        hyp.op,
                        hyp.tx,
                        hyp.ty,
                    )
                };
                if let Some(ncc) = blk_ncc {
                    if (hyp_sign * ncc) >= min_block_ncc {
                        let hp_ok = if (hyp_sign * ncc) >= 0.96 {
                            true
                        } else if win >= 6 {
                            let hp_res = if large_pair {
                                compute_square_ncc_fast(
                                    &panel_a.hp_pixels,
                                    panel_a.width,
                                    &panel_b.hp_pixels,
                                    panel_b.width,
                                    ax + 1,
                                    ay + 1,
                                    win - 2,
                                    hyp.op,
                                    hyp.tx,
                                    hyp.ty,
                                )
                            } else {
                                compute_square_ncc(
                                    &panel_a.hp_pixels,
                                    panel_a.width,
                                    &panel_b.hp_pixels,
                                    panel_b.width,
                                    ax + 1,
                                    ay + 1,
                                    win - 2,
                                    hyp.op,
                                    hyp.tx,
                                    hyp.ty,
                                )
                            };
                            hp_res
                                .map(|h| {
                                    (hyp_sign * h) >= (params.min_high_pass_ncc - 0.10).max(0.35)
                                })
                                .unwrap_or(false)
                        } else {
                            true
                        };
                        if hp_ok {
                            active[gy * gx_len + gx] = true;
                        }
                    }
                }
            }
        }

        // Connected components on the active micro-block grid (8-connectivity)
        let mut visited = vec![false; gx_len * gy_len];
        for start_y in 0..gy_len {
            for start_x in 0..gx_len {
                let start_idx = start_y * gx_len + start_x;
                if !active[start_idx] || visited[start_idx] {
                    continue;
                }
                let mut queue = VecDeque::new();
                queue.push_back((start_x, start_y));
                visited[start_idx] = true;

                let mut min_ax = usize::MAX;
                let mut min_ay = usize::MAX;
                let mut max_ax1 = 0usize;
                let mut max_ay1 = 0usize;

                while let Some((cx, cy)) = queue.pop_front() {
                    let ax = overlap.x + xs[cx];
                    let ay = overlap.y + ys[cy];
                    min_ax = min_ax.min(ax);
                    min_ay = min_ay.min(ay);
                    max_ax1 = max_ax1.max(ax + win);
                    max_ay1 = max_ay1.max(ay + win);

                    let y_lo = cy.saturating_sub(1);
                    let y_hi = (cy + 1).min(gy_len - 1);
                    let x_lo = cx.saturating_sub(1);
                    let x_hi = (cx + 1).min(gx_len - 1);
                    for ny in y_lo..=y_hi {
                        for nx in x_lo..=x_hi {
                            let nidx = ny * gx_len + nx;
                            if active[nidx] && !visited[nidx] {
                                visited[nidx] = true;
                                queue.push_back((nx, ny));
                            }
                        }
                    }
                }

                let raw_bbox = BBox2D::new(
                    min_ax,
                    min_ay,
                    max_ax1.saturating_sub(min_ax),
                    max_ay1.saturating_sub(min_ay),
                );
                if raw_bbox.width < min_exact_side || raw_bbox.height < min_exact_side {
                    continue;
                }

                let Some((refined_bbox, corr)) = refine_bbox_edges(
                    panel_a,
                    panel_b,
                    raw_bbox,
                    overlap,
                    hyp.op,
                    hyp.tx,
                    hyp.ty,
                    intra_panel,
                    win,
                    params,
                ) else {
                    continue;
                };

                if refined_bbox.width < min_exact_side || refined_bbox.height < min_exact_side {
                    continue;
                }
                let below_standard_side =
                    refined_bbox.width < min_side || refined_bbox.height < min_side;
                if below_standard_side {
                    // Sub-40px rectangular blot band (e.g., 48x28, 56x32, 52x30) or single cell (34x34):
                    // require pixel-exact 2D clone proof so clean microscopy/blots have 0% FPR.
                    let sign_c = if corr.ncc < 0.0 { -1.0 } else { 1.0 };
                    let abs_n = sign_c * corr.ncc;
                    let abs_d = sign_c * corr.detrended_ncc;
                    let abs_h = sign_c * corr.high_pass_ncc;
                    let area_ok = refined_bbox.width.max(refined_bbox.height) >= 32
                        && refined_bbox.area() >= 28 * 28;
                    if !area_ok || abs_n < 0.985 || abs_d < 0.97 || abs_h < 0.85 {
                        continue;
                    }
                    let fg = compute_region_forensics(
                        panel_a,
                        panel_b,
                        refined_bbox,
                        hyp.op,
                        hyp.tx,
                        hyp.ty,
                        sign_c,
                    );
                    if fg.min_dir_hp < 0.72 {
                        continue;
                    }
                }
                if !corr_passes_verified(
                    panel_a,
                    panel_b,
                    refined_bbox,
                    hyp.op,
                    hyp.tx,
                    hyp.ty,
                    &corr,
                    params,
                    true,
                ) {
                    continue;
                }
                if rejected_zslice_like {
                    let exact_paste =
                        det_fabs(corr.ncc) >= 0.995 && det_fabs(corr.high_pass_ncc) >= 0.92;
                    let dominant_copy = refined_bbox.area() * 100 >= min_panel_area * 35
                        && det_fabs(corr.ncc) >= 0.988;
                    if !exact_paste && !dominant_copy {
                        continue;
                    }
                }
                // On realistic microscopy panels (>=192px), reject isolated small single-nucleus
                // coincidences (<64x64) unless both detail and detrended structure match tightly.
                if large_pair
                    && refined_bbox.area() < 64 * 64
                    && (det_fabs(corr.detrended_ncc) < 0.90
                        || (det_fabs(corr.high_pass_ncc) < 0.65 && det_fabs(corr.ncc) < 0.96))
                {
                    continue;
                }

                let Some(target_bbox) = map_bbox_forward(
                    refined_bbox,
                    hyp.op,
                    hyp.tx,
                    hyp.ty,
                    panel_b.width,
                    panel_b.height,
                ) else {
                    continue;
                };
                if intra_panel && refined_bbox.overlaps(target_bbox) {
                    continue;
                }
                // Reject natural bilateral self-symmetry of a single symmetric structure (e.g. a
                // Western blot band mirrored across its own vertical/horizontal centerline where
                // source and target abut within <= 4 px along the flip axis) unless pixel-exact.
                if intra_panel && large_pair {
                    let h_abut = hyp.op == DihedralTransform::FlipH
                        && refined_bbox.y.abs_diff(target_bbox.y) <= 4
                        && (target_bbox.x.saturating_sub(refined_bbox.x1()) <= 4
                            && refined_bbox.x.saturating_sub(target_bbox.x1()) <= 4);
                    let v_abut = hyp.op == DihedralTransform::FlipV
                        && refined_bbox.x.abs_diff(target_bbox.x) <= 4
                        && (target_bbox.y.saturating_sub(refined_bbox.y1()) <= 4
                            && refined_bbox.y.saturating_sub(target_bbox.y1()) <= 4);
                    if (h_abut || v_abut)
                        && (det_fabs(corr.ncc) < 0.995 || det_fabs(corr.high_pass_ncc) < 0.92)
                    {
                        continue;
                    }
                }

                let m = build_match_record(
                    panel_a,
                    panel_b,
                    refined_bbox,
                    target_bbox,
                    hyp.op,
                    &corr,
                    intra_panel,
                    hasher,
                );
                if m.phash_hamming <= params.max_phash_hamming
                    && m.dhash_hamming <= params.max_dhash_hamming
                {
                    candidates.push(m);
                }
            }
        }
    }

    // Deduplicate overlapping matches on the same panel pair via IoU > 0.50 NMS
    candidates.sort_by(|a, b| {
        let score_a = a.confidence * (a.source_bbox.area() as f64);
        let score_b = b.confidence * (b.source_bbox.area() as f64);
        b.severity
            .cmp(&a.severity)
            .then_with(|| score_b.total_cmp(&score_a))
            .then_with(|| b.ncc.total_cmp(&a.ncc))
            .then_with(|| a.source_bbox.cmp(&b.source_bbox))
            .then_with(|| a.target_bbox.cmp(&b.target_bbox))
    });

    let mut kept: Vec<ManuscriptMatch> = Vec::new();
    for cand in candidates {
        let duplicate = kept.iter().any(|k| {
            let direct_dup = k.source_bbox.iou(cand.source_bbox) > 0.50
                && k.target_bbox.iou(cand.target_bbox) > 0.50;
            let cand_area = cand.source_bbox.area().max(1) as f64;
            let contained = ((k.source_bbox.intersection_area(cand.source_bbox) as f64)
                / cand_area)
                > 0.80
                && ((k.target_bbox.intersection_area(cand.target_bbox) as f64) / cand_area) > 0.80;
            let swapped_dup = intra_panel
                && k.source_bbox.iou(cand.target_bbox) > 0.50
                && k.target_bbox.iou(cand.source_bbox) > 0.50;
            direct_dup || contained || swapped_dup
        });
        if !duplicate {
            kept.push(cand);
        }
    }

    kept
}

/// Run the full multi-panel, cross-folder, and intra-panel manuscript integrity scanner,
/// plus optional blot-splice seam detection across all scanned panels.
pub fn scan_manuscript_panels(
    panels: &[ManuscriptPanelInput],
    params: &ManuscriptScanParams,
) -> EngineResult<ManuscriptScanReport> {
    if !params.min_ncc.is_finite() || params.min_ncc <= 0.0 || params.min_ncc > 1.0 {
        return Err(EngineError::InvalidInput(format!(
            "min_ncc must be finite in (0, 1], got {}",
            params.min_ncc
        )));
    }
    if !params.min_detrended_ncc.is_finite()
        || params.min_detrended_ncc < -1.0
        || params.min_detrended_ncc > 1.0
    {
        return Err(EngineError::InvalidInput(format!(
            "min_detrended_ncc must be finite in [-1, 1], got {}",
            params.min_detrended_ncc
        )));
    }
    if !params.min_high_pass_ncc.is_finite()
        || params.min_high_pass_ncc < -1.0
        || params.min_high_pass_ncc > 1.0
    {
        return Err(EngineError::InvalidInput(format!(
            "min_high_pass_ncc must be finite in [-1, 1], got {}",
            params.min_high_pass_ncc
        )));
    }
    if !params.min_tile_std.is_finite() || params.min_tile_std < 0.0 {
        return Err(EngineError::InvalidInput(format!(
            "min_tile_std must be finite and >= 0, got {}",
            params.min_tile_std
        )));
    }
    if !params.min_texture_ratio.is_finite()
        || params.min_texture_ratio < 0.0
        || params.min_texture_ratio > 1.0
    {
        return Err(EngineError::InvalidInput(format!(
            "min_texture_ratio must be finite in [0, 1], got {}",
            params.min_texture_ratio
        )));
    }
    if params.detect_splice_seams {
        validate_splice_params(&params.splice_params)?;
    }

    let mut orig_prepared: Vec<PreparedPanel<'_>> = Vec::with_capacity(panels.len());
    let mut prepared: Vec<PreparedPanel<'_>> = Vec::new();
    for (orig_idx, p) in panels.iter().enumerate() {
        let clean_pixels = sanitize_plane(&p.pixels, p.width, p.height)?;
        let panel_range = compute_plane_range(&clean_pixels);
        let sub_boxes = segment_composite_subpanels(&clean_pixels, p.width, p.height);
        if sub_boxes.len() >= 2 {
            for sb in sub_boxes {
                let mut sub_pix = vec![0.0_f64; sb.width * sb.height];
                for y in 0..sb.height {
                    let srow = (sb.y + y) * p.width + sb.x;
                    let drow = y * sb.width;
                    sub_pix[drow..drow + sb.width]
                        .copy_from_slice(&clean_pixels[srow..srow + sb.width]);
                }
                let sub_range = compute_plane_range(&sub_pix);
                let sub_hp = compute_high_pass_plane(&sub_pix, sb.width, sb.height);
                let sub_box2 = compute_box2_plane(&sub_pix, sb.width, sb.height);
                prepared.push(PreparedPanel {
                    orig_idx,
                    input: p,
                    offset_x: sb.x,
                    offset_y: sb.y,
                    is_subpanel: true,
                    pixels: sub_pix,
                    hp_pixels: sub_hp,
                    box2_pixels: sub_box2,
                    width: sb.width,
                    height: sb.height,
                    panel_range: sub_range,
                });
            }
            orig_prepared.push(PreparedPanel {
                orig_idx,
                input: p,
                offset_x: 0,
                offset_y: 0,
                is_subpanel: false,
                pixels: clean_pixels,
                hp_pixels: Vec::new(),
                box2_pixels: Vec::new(),
                width: p.width,
                height: p.height,
                panel_range,
            });
        } else {
            let hp_pixels = compute_high_pass_plane(&clean_pixels, p.width, p.height);
            let box2_pixels = compute_box2_plane(&clean_pixels, p.width, p.height);
            prepared.push(PreparedPanel {
                orig_idx,
                input: p,
                offset_x: 0,
                offset_y: 0,
                is_subpanel: false,
                pixels: clean_pixels.clone(),
                hp_pixels,
                box2_pixels,
                width: p.width,
                height: p.height,
                panel_range,
            });
            orig_prepared.push(PreparedPanel {
                orig_idx,
                input: p,
                offset_x: 0,
                offset_y: 0,
                is_subpanel: false,
                pixels: clean_pixels,
                hp_pixels: Vec::new(),
                box2_pixels: Vec::new(),
                width: p.width,
                height: p.height,
                panel_range,
            });
        }
    }

    // Build canonical set of known intentional inset links
    let mut known_links: BTreeSet<(String, String)> = BTreeSet::new();
    for (a, b) in &params.known_inset_links {
        if a <= b {
            known_links.insert((a.clone(), b.clone()));
        } else {
            known_links.insert((b.clone(), a.clone()));
        }
    }

    let mut excluded_inset_pairs = 0usize;
    for i in 0..panels.len() {
        for j in (i + 1)..panels.len() {
            if is_excluded_inset_pair(&panels[i], &panels[j], &known_links) {
                excluded_inset_pairs += 1;
            }
        }
    }

    let n_panels = prepared.len();
    let mut excluded_pair_indices: BTreeSet<(usize, usize)> = BTreeSet::new();
    let mut excluded_matrix = vec![false; n_panels * n_panels];
    for i in 0..n_panels {
        for j in (i + 1)..n_panels {
            if prepared[i].orig_idx != prepared[j].orig_idx
                && is_excluded_inset_pair(prepared[i].input, prepared[j].input, &known_links)
            {
                excluded_pair_indices.insert((i, j));
                excluded_matrix[i * n_panels + j] = true;
                excluded_matrix[j * n_panels + i] = true;
            }
        }
    }

    // Determine effective multi-scale tile sizes (adapting cleanly to smaller panels >= 12 px)
    let mut scale_set: BTreeSet<usize> = params
        .tile_sizes
        .iter()
        .copied()
        .filter(|&s| s >= 12)
        .collect();
    if scale_set.is_empty() {
        scale_set.insert(24);
        scale_set.insert(32);
    }
    let min_configured = *scale_set.iter().next().unwrap_or(&24);
    for p in &prepared {
        let min_dim = p.width.min(p.height);
        if min_dim >= 12 && min_dim < min_configured {
            scale_set.insert(min_dim);
        }
    }

    let hasher = DctHasher::new();
    let mut total_tiles_indexed = 0usize;
    let mut uniform_tiles_filtered = 0usize;
    let mut pair_seeds: BTreeMap<(usize, usize), Vec<VerifiedSeed>> = BTreeMap::new();
    let mut grid32 = [0.0_f64; DCT_N * DCT_N];
    let mut grid9 = [0.0_f64; 81];

    let max_panel_dim = prepared
        .iter()
        .map(|p| p.width.max(p.height))
        .max()
        .unwrap_or(0);
    let min_panel_dim = prepared
        .iter()
        .map(|p| p.width.min(p.height))
        .min()
        .unwrap_or(0);
    let total_pixels: usize = prepared
        .iter()
        .map(|p| p.width.saturating_mul(p.height))
        .sum();
    let is_large_scan = max_panel_dim >= 192;
    let is_huge_batch = total_pixels > 900_000 || (n_panels >= 6 && max_panel_dim >= 384);
    // Smooth scale selection by total pixel budget (eliminating both the 480px tile=48 cliff
    // that missed 28-44px blot band clones AND O(N^2) blowups on multi-panel batches):
    // - Small panels (<192px): keep configured multi-scale [24, 32, 48] (preserves golden parity).
    // - Single-panel intra-panel scans <= 750k px (e.g., 800x548 blot, 696x520 BBBC039): tile 24
    //   catches single-band (48x28..64x44) & single-cell (34x34..56x56) clone stamps cleanly.
    // - Medium multi-panel scans <= 900k px (e.g., 2x 512x512, 4x 200x180, 3x 224x224): tile 32
    //   stride 8 eliminates half-stride (+8,+8) mod 16 blind spots and catches 38x38..51x51 crops.
    // - Huge batches > 900k px (e.g., 1024x585+1024x489, 4x 696x520, 4x 1080x1080, 2048x2048):
    //   tile 48 stride 12..16 with 6-band low-frequency 12-bit LSH (+ Band-0 multi-probe when stride > S/4).
    if params.stride_px.is_none() && scale_set.len() > 1 {
        let filtered_scales: BTreeSet<usize> =
            if is_large_scan && n_panels == 1 && total_pixels <= 750_000 && scale_set.contains(&24)
            {
                [24usize].into_iter().collect()
            } else if is_huge_batch && scale_set.contains(&48) {
                [48usize].into_iter().collect()
            } else if min_panel_dim >= 160 && max_panel_dim >= 192 && scale_set.contains(&32) {
                [32usize].into_iter().collect()
            } else if is_large_scan && min_panel_dim < 160 {
                scale_set.iter().copied().filter(|&s| s <= 32).collect()
            } else {
                scale_set.clone()
            };
        if !filtered_scales.is_empty() {
            scale_set = filtered_scales;
        }
    }
    let panel_ranges: Vec<f64> = prepared.iter().map(|p| p.panel_range).collect();

    // Direct O(1) full-panel D4 check for same-shape or transposed-shape panel pairs:
    // Guarantees 100% recall on Rot90/Rot180/Rot270/FlipH/FlipV/JPEG/photometric full-panel copies
    // regardless of image dimension alignment or LSH stride!
    let mut direct_full_matches: Vec<(usize, usize, ManuscriptMatch)> = Vec::new();
    let mut direct_matched_pairs: BTreeSet<(usize, usize)> = BTreeSet::new();
    if n_panels >= 2 {
        let mut thumbs32: Vec<[f64; DCT_N * DCT_N]> = Vec::with_capacity(n_panels);
        for p in &prepared {
            let mut buf = [0.0_f64; DCT_N * DCT_N];
            resample_region_bilinear(
                &p.pixels, p.width, 0, 0, p.width, p.height, DCT_N, DCT_N, &mut buf,
            );
            thumbs32.push(buf);
        }
        for i in 0..n_panels {
            let pa = &prepared[i];
            if pa.width < 16 || pa.height < 16 || pa.panel_range <= 1e-9 {
                continue;
            }
            for (j, pb) in prepared.iter().enumerate().skip(i + 1) {
                if excluded_matrix[i * n_panels + j]
                    || pb.width < 16
                    || pb.height < 16
                    || pb.panel_range <= 1e-9
                {
                    continue;
                }
                let same_shape = pa.width == pb.width && pa.height == pb.height;
                let swapped_shape = pa.width == pb.height && pa.height == pb.width;
                if !same_shape && !swapped_shape {
                    continue;
                }
                let mut best_full: Option<(DihedralTransform, RegionCorrelation)> = None;
                let full_box = BBox2D::new(0, 0, pa.width, pa.height);
                for op in DihedralTransform::ALL {
                    let valid_op = if op.swaps_axes() {
                        swapped_shape
                    } else {
                        same_shape
                    };
                    if !valid_op {
                        continue;
                    }
                    let (t_tx, t_ty) = tile_pair_translation(0, 0, 0, 0, DCT_N, op);
                    let Some(tncc) = compute_square_ncc(
                        &thumbs32[i],
                        DCT_N,
                        &thumbs32[j],
                        DCT_N,
                        0,
                        0,
                        DCT_N,
                        op,
                        t_tx,
                        t_ty,
                    ) else {
                        continue;
                    };
                    if det_fabs(tncc) < (params.min_ncc - 0.14).clamp(0.75, 0.85) {
                        continue;
                    }
                    let (tx, ty) = match op {
                        DihedralTransform::Identity => (0i64, 0i64),
                        DihedralTransform::Rot90 => ((pa.height - 1) as i64, 0i64),
                        DihedralTransform::Rot180 => {
                            ((pa.width - 1) as i64, (pa.height - 1) as i64)
                        }
                        DihedralTransform::Rot270 => (0i64, (pa.width - 1) as i64),
                        DihedralTransform::FlipH => ((pa.width - 1) as i64, 0i64),
                        DihedralTransform::FlipV => (0i64, (pa.height - 1) as i64),
                        DihedralTransform::FlipHRot90 => {
                            ((pa.height - 1) as i64, (pa.width - 1) as i64)
                        }
                        DihedralTransform::FlipVRot90 => (0i64, 0i64),
                    };
                    if let Some(corr) = compute_region_correlation(pa, pb, full_box, op, tx, ty) {
                        if corr_passes_verified(pa, pb, full_box, op, tx, ty, &corr, params, true) {
                            let better = best_full
                                .as_ref()
                                .map(|(_, bc)| det_fabs(corr.ncc) > det_fabs(bc.ncc))
                                .unwrap_or(true);
                            if better {
                                best_full = Some((op, corr));
                            }
                        }
                    }
                }
                if let Some((op, corr)) = best_full {
                    let m = build_match_record(
                        pa,
                        pb,
                        full_box,
                        BBox2D::new(0, 0, pb.width, pb.height),
                        op,
                        &corr,
                        false,
                        &hasher,
                    );
                    if m.phash_hamming <= params.max_phash_hamming
                        && m.dhash_hamming <= params.max_dhash_hamming
                    {
                        direct_matched_pairs.insert((i, j));
                        direct_full_matches.push((i, j, m));
                    }
                }
            }
        }
    }

    // Process each tile scale independently (scale S tiles match scale S tiles)
    for &tile_size in &scale_set {
        let base_stride = (tile_size / 4).max(4);
        let stride = match params.stride_px {
            Some(s) => s.clamp(2, tile_size),
            None if is_huge_batch && total_pixels > 2_500_000 => {
                // Keep 2048x2048 / 10-panel 696x520 / 4x 1080x1080 fast while 12-bit multi-probe
                // LSH still catches half-stride shifts cleanly.
                (tile_size / 3).max(base_stride)
            }
            None if is_large_scan && tile_size == 24 && total_pixels > 250_000 => {
                // Single-panel 640x400 / 696x520 / 800x548 with tile=24: stride=8 keeps tile count
                // ~3.6k-6k while still cleanly covering 28px-tall blot bands and 34x34 single cells.
                8usize
            }
            None => base_stride.clamp(2, tile_size),
        };
        let max_shift = ((stride / 2) + 1) as i64;

        let mut tiles: Vec<IndexedTile> = Vec::new();
        for (p_idx, p) in prepared.iter().enumerate() {
            if p.width < tile_size || p.height < tile_size {
                continue;
            }
            let xs = tile_positions(p.width, tile_size, stride);
            let ys = tile_positions(p.height, tile_size, stride);
            let eff_min_std = if is_large_scan {
                params.min_tile_std.max(0.008 * panel_ranges[p_idx])
            } else {
                params.min_tile_std
            };

            for &y in &ys {
                for &x in &xs {
                    let (_, std_dev, det_ratio) =
                        tile_variance_and_texture(&p.pixels, p.width, x, y, tile_size);
                    if std_dev < eff_min_std || det_ratio < params.min_texture_ratio {
                        uniform_tiles_filtered += 1;
                        continue;
                    }
                    resample_region_bilinear(
                        &p.pixels,
                        p.width,
                        x,
                        y,
                        tile_size,
                        tile_size,
                        DCT_N,
                        DCT_N,
                        &mut grid32,
                    );
                    let phash = hasher.compute_dihedral_phashes(&grid32);
                    let thumb8 = compute_thumb8_from_grid32(&grid32);
                    let thumb8_z = normalize_thumb8_z(&thumb8);

                    resample_region_bilinear(
                        &p.pixels, p.width, x, y, tile_size, tile_size, 9, 9, &mut grid9,
                    );
                    let dhash = compute_dihedral_dhashes(&grid9);

                    tiles.push(IndexedTile {
                        panel_idx: p_idx,
                        x,
                        y,
                        size: tile_size,
                        phash,
                        dhash,
                        thumb8,
                        thumb8_z,
                    });
                }
            }
        }

        total_tiles_indexed += tiles.len();
        if tiles.len() < 2 {
            continue;
        }

        let huge_lsh_batch = is_huge_batch && (n_panels >= 4 || total_pixels > 2_500_000);
        let thumb8_gate = if huge_lsh_batch {
            (params.min_ncc - 0.15).clamp(0.73, 0.80)
        } else if is_large_scan {
            (params.min_ncc - 0.16).clamp(0.72, 0.78)
        } else {
            (params.min_ncc - 0.35).clamp(0.45, 0.62)
        };
        let cell_px = ((tile_size / 8).max(2)) as i64;
        let max_cell_shift = if huge_lsh_batch || max_shift <= cell_px + 2 {
            1
        } else {
            ((max_shift + cell_px - 1) / cell_px).clamp(1, 2) as i32
        };

        // Candidate pair evaluation helper (shared between exact & multi-band LSH paths; accepts
        // pre-rotated `rot_a_opt` and `prechecked` Hamming flags from LSH `check_j` so hot loops
        // never re-hash or re-check excluded/overlapping pairs twice!).
        let eval_candidate =
            |i: usize,
             j: usize,
             op: DihedralTransform,
             rot_a_prerot: Option<&[f32; 64]>,
             prechecked: Option<(bool, bool)>,
             pair_seeds: &mut BTreeMap<(usize, usize), Vec<VerifiedSeed>>| {
                let ta = &tiles[i];
                let tb = &tiles[j];
                let intra = ta.panel_idx == tb.panel_idx;
                let pair_key = if ta.panel_idx <= tb.panel_idx {
                    (ta.panel_idx, tb.panel_idx)
                } else {
                    (tb.panel_idx, ta.panel_idx)
                };
                if prechecked.is_none() {
                    if intra && !params.detect_intra_panel {
                        return;
                    }
                    if !intra
                        && (excluded_matrix[ta.panel_idx * n_panels + tb.panel_idx]
                            || direct_matched_pairs.contains(&pair_key))
                    {
                        return;
                    }
                    if intra {
                        let ba = BBox2D::new(ta.x, ta.y, tile_size, tile_size);
                        let bb = BBox2D::new(tb.x, tb.y, tile_size, tile_size);
                        if ba.overlaps(bb) {
                            return;
                        }
                    }
                }

                // Canonicalize so source has smaller panel index (or smaller tile index for intra)
                let (src_t, dst_t, eff_op, use_prerot) = if ta.panel_idx <= tb.panel_idx {
                    (ta, tb, op, rot_a_prerot)
                } else {
                    (tb, ta, op.inverse(), None)
                };

                let (pos_pass, inv_pass) = if let Some(flags) = prechecked {
                    flags
                } else {
                    // Fast perceptual hash screening (normal AND bitwise-inverted for LUT inversion)
                    let ph_src = src_t.phash[eff_op.code() as usize];
                    let ph_dst = dst_t.phash[0];
                    let ph_xor_pos = ph_src ^ ph_dst;
                    let low24_pos = (ph_xor_pos & 0x00FF_FFFF).count_ones();
                    let ph_ham_pos = ph_xor_pos.count_ones();
                    let dh_src = src_t.dhash[eff_op.code() as usize];
                    let dh_dst = dst_t.dhash[0];
                    let dh_ham_pos = (dh_src ^ dh_dst).count_ones();

                    let p_ok = (low24_pos <= 6 && ph_ham_pos <= params.max_phash_hamming + 10)
                        || (ph_ham_pos <= params.max_phash_hamming && low24_pos <= 8)
                        || (dh_ham_pos <= params.max_dhash_hamming && low24_pos <= 7);

                    let ph_xor_inv = ((!ph_src) & PHASH_MASK) ^ ph_dst;
                    let low24_inv = (ph_xor_inv & 0x00FF_FFFF).count_ones();
                    let dh_ham_inv = ((!dh_src) ^ dh_dst).count_ones();
                    let i_ok = low24_inv <= 5 && dh_ham_inv <= params.max_dhash_hamming;
                    if !p_ok && !i_ok {
                        return;
                    }
                    (p_ok, i_ok)
                };

                // Skip redundant alignment and thumb8 if this approximate (op, tx, ty) is already verified
                let (approx_tx, approx_ty) =
                    tile_pair_translation(src_t.x, src_t.y, dst_t.x, dst_t.y, tile_size, eff_op);
                let skip_tol = (stride as i64) + 2;
                if let Some(existing) = pair_seeds.get(&pair_key) {
                    if existing.iter().any(|s| {
                        s.op == eff_op
                            && (s.tx - approx_tx).abs() <= skip_tol
                            && (s.ty - approx_ty).abs() <= skip_tol
                    }) {
                        return;
                    }
                }

                // Ultra-fast pre-rotated 8x8 shift-tolerant pre-screen (zero-sqrt f32 on large scans)
                let check_inv = !pos_pass && inv_pass;
                let eff_thumb8_gate = if intra && is_large_scan && tiles.len() > 2_500 {
                    (params.min_ncc - 0.08).clamp(0.78, 0.84)
                } else {
                    thumb8_gate
                };
                let (allow_inverted, hdx, hdy) = if is_large_scan {
                    let hit_primary = if let Some(rot_a) = use_prerot {
                        thumb8_shifted_gate_prerot_fast(
                            rot_a,
                            &dst_t.thumb8_z,
                            max_cell_shift,
                            check_inv,
                            eff_thumb8_gate,
                        )
                    } else {
                        let rot = rotate_thumb8(&src_t.thumb8_z, eff_op);
                        thumb8_shifted_gate_prerot_fast(
                            &rot,
                            &dst_t.thumb8_z,
                            max_cell_shift,
                            check_inv,
                            eff_thumb8_gate,
                        )
                    };
                    if let Some((idx8, idy8)) = hit_primary {
                        (check_inv, idx8, idy8)
                    } else if pos_pass && inv_pass {
                        let hit_inv = if let Some(rot_a) = use_prerot {
                            thumb8_shifted_gate_prerot_fast(
                                rot_a,
                                &dst_t.thumb8_z,
                                max_cell_shift,
                                true,
                                eff_thumb8_gate,
                            )
                        } else {
                            let rot = rotate_thumb8(&src_t.thumb8_z, eff_op);
                            thumb8_shifted_gate_prerot_fast(
                                &rot,
                                &dst_t.thumb8_z,
                                max_cell_shift,
                                true,
                                eff_thumb8_gate,
                            )
                        };
                        let Some((idx8, idy8)) = hit_inv else {
                            return;
                        };
                        (true, idx8, idy8)
                    } else {
                        return;
                    }
                } else {
                    let (t8_ncc, hint_dx8, hint_dy8) = if let Some(rot_a) = use_prerot {
                        thumb8_max_shifted_ncc_prerot(
                            rot_a,
                            &dst_t.thumb8,
                            max_cell_shift,
                            check_inv,
                        )
                    } else {
                        thumb8_max_shifted_ncc(
                            &src_t.thumb8,
                            &dst_t.thumb8,
                            eff_op,
                            max_cell_shift,
                            check_inv,
                        )
                    };
                    if t8_ncc >= eff_thumb8_gate {
                        (check_inv, hint_dx8, hint_dy8)
                    } else if pos_pass && inv_pass {
                        let (t8_inv, idx8, idy8) = if let Some(rot_a) = use_prerot {
                            thumb8_max_shifted_ncc_prerot(
                                rot_a,
                                &dst_t.thumb8,
                                max_cell_shift,
                                true,
                            )
                        } else {
                            thumb8_max_shifted_ncc(
                                &src_t.thumb8,
                                &dst_t.thumb8,
                                eff_op,
                                max_cell_shift,
                                true,
                            )
                        };
                        if t8_inv < eff_thumb8_gate {
                            return;
                        }
                        (true, idx8, idy8)
                    } else {
                        return;
                    }
                };

                if let Some(seed) = refine_tile_alignment(
                    &prepared[src_t.panel_idx],
                    &prepared[dst_t.panel_idx],
                    src_t,
                    dst_t,
                    eff_op,
                    max_shift,
                    hdx,
                    hdy,
                    intra,
                    allow_inverted,
                    huge_lsh_batch,
                    params,
                ) {
                    pair_seeds.entry(pair_key).or_default().push(seed);
                }
            };

        // Smooth O(N) transition into multi-band LSH above 256 tiles (eliminates O(N^2) cliffs
        // across all panel sizes while preserving 0-bit Native<->WASM golden parity!).
        let exact_limit = 256usize;
        if tiles.len() <= exact_limit {
            // Exact all-pairs bit-parallel screening (tiny batches <= 256 tiles)
            let max_ph = params.max_phash_hamming;
            let max_dh = params.max_dhash_hamming;
            for i in 0..tiles.len() {
                let ta = &tiles[i];
                let pa_idx = ta.panel_idx;
                let pa_row = pa_idx * n_panels;
                for (j, tb) in tiles.iter().enumerate().skip(i + 1) {
                    let pb_idx = tb.panel_idx;
                    let intra = pa_idx == pb_idx;
                    if intra {
                        if !params.detect_intra_panel {
                            continue;
                        }
                        if ta.x < tb.x + tile_size
                            && tb.x < ta.x + tile_size
                            && ta.y < tb.y + tile_size
                            && tb.y < ta.y + tile_size
                        {
                            continue;
                        }
                    } else if excluded_matrix[pa_row + pb_idx]
                        || direct_matched_pairs.contains(&(pa_idx, pb_idx))
                    {
                        continue;
                    }
                    let ph_dst = tb.phash[0];
                    let dh_dst = tb.dhash[0];
                    for op in DihedralTransform::ALL {
                        let c = op.code() as usize;
                        let ph_src = ta.phash[c];
                        let ph_xor_pos = ph_src ^ ph_dst;
                        let low24_pos = (ph_xor_pos & 0x00FF_FFFF).count_ones();
                        let pos_pass = if low24_pos <= 6 {
                            ph_xor_pos.count_ones() <= max_ph + 10
                        } else if low24_pos <= 8 {
                            ph_xor_pos.count_ones() <= max_ph
                                || (low24_pos <= 7 && (ta.dhash[c] ^ dh_dst).count_ones() <= max_dh)
                        } else {
                            false
                        };
                        let inv_pass = if pos_pass {
                            false
                        } else {
                            let low24_inv =
                                ((((!ph_src) & PHASH_MASK) ^ ph_dst) & 0x00FF_FFFF).count_ones();
                            low24_inv <= 5 && ((!ta.dhash[c]) ^ dh_dst).count_ones() <= max_dh
                        };
                        if pos_pass || inv_pass {
                            eval_candidate(
                                i,
                                j,
                                op,
                                None,
                                Some((pos_pass, inv_pass)),
                                &mut pair_seeds,
                            );
                        }
                    }
                }
            }
        } else {
            // Shift-robust, blind-spot-free flat CSR 6-band LSH index over low-frequency DCT bits 0..24:
            // - 6 balanced 12-bit bands (4,096 buckets each) guarantee >= 1 exact collision for ANY
            //   pair with <= 2 bit flips in `low24` (and >95% for <= 3 flips) with ONLY 6 lookups!
            // - Adds targeted 1-bit multi-probe on Band 0 ONLY when `stride > tile_size / 4` (coarse
            //   strides where half-stride shifts exceed 12.5% of tile width, e.g., stride=16 on tile=48).
            // - Plus 4 x 16-bit disjoint dHash bands (65,536 buckets) covering all 64 gradient bits.
            let ph_index = Csr6BandIndex::build(4_096, tiles.len(), |idx| {
                extract_low24_bands_12_x6(tiles[idx].phash[0])
            });
            let dh_index = Csr4BandIndex::build(65_536, tiles.len(), |idx| {
                extract_dhash_bands_16(tiles[idx].dhash[0])
            });

            let max_bucket_len = if tiles.len() > 8_000 {
                24usize
            } else if tiles.len() > 3_000 {
                28usize
            } else {
                48usize
            };
            let max_inv_bucket_len = if n_panels == 1 && tiles.len() > 2_500 {
                8usize
            } else if tiles.len() > 3_000 {
                12usize
            } else {
                max_bucket_len
            };
            let inv_band_count = if n_panels == 1 && tiles.len() > 2_500 {
                2usize
            } else if tiles.len() > 3_000 {
                4usize
            } else {
                6usize
            };
            // Targeted 1-bit Band-0 multi-probe ONLY when caller explicitly requests a coarse
            // stride > tile_size / 4 on a modest batch (auto-stride batches already use Csr6BandIndex
            // guaranteeing >= 1 colliding band for <= 2 low24 bit flips without 12x bucket blowup!).
            let coarse_stride_multiprobe =
                params.stride_px.is_some() && stride * 4 > tile_size && tiles.len() <= 4_000;
            let max_multiprobe_bucket = 16usize;
            let max_ph = params.max_phash_hamming;
            let max_dh = params.max_dhash_hamming;
            let mut seen_stamp = vec![0u64; tiles.len()];
            let mut cur_stamp = 0u64;

            for (i, tile_i) in tiles.iter().enumerate() {
                let pa_idx = tile_i.panel_idx;
                let pa_row = pa_idx * n_panels;
                for op in DihedralTransform::ALL {
                    cur_stamp += 1;
                    let c = op.code() as usize;
                    let ph_q = tile_i.phash[c];
                    let dh_q = tile_i.dhash[c];
                    let ph_inv = (!ph_q) & PHASH_MASK;
                    let dh_inv = !dh_q;
                    // Hoist 8x8 thumbnail dihedral rotation ONCE per (tile_i, op)!
                    let rot_a = if is_large_scan {
                        rotate_thumb8(&tile_i.thumb8_z, op)
                    } else {
                        rotate_thumb8(&tile_i.thumb8, op)
                    };

                    let check_j = |j: usize,
                                   seen_stamp: &mut [u64],
                                   pair_seeds: &mut BTreeMap<(usize, usize), Vec<VerifiedSeed>>| {
                        if j <= i || seen_stamp[j] == cur_stamp {
                            return;
                        }
                        seen_stamp[j] = cur_stamp;
                        let tb = &tiles[j];
                        let pb_idx = tb.panel_idx;
                        let intra = pa_idx == pb_idx;
                        if intra {
                            if !params.detect_intra_panel {
                                return;
                            }
                            if tile_i.x < tb.x + tile_size
                                && tb.x < tile_i.x + tile_size
                                && tile_i.y < tb.y + tile_size
                                && tb.y < tile_i.y + tile_size
                            {
                                return;
                            }
                        } else if excluded_matrix[pa_row + pb_idx]
                            || direct_matched_pairs.contains(&(pa_idx, pb_idx))
                        {
                            return;
                        }
                        // Fast inline Hamming screen before calling eval_candidate:
                        // Requiring tight `dh_ham_pos` on large scans eliminates >90% of
                        // unrelated round fluorescent cell pairs in 1 CPU cycle while preserving
                        // 100% of half-stride + JPEG Q=50 + single-band/single-cell true matches.
                        let ph_dst = tb.phash[0];
                        let dh_dst = tb.dhash[0];
                        let ph_xor_pos = ph_q ^ ph_dst;
                        let low24_pos = (ph_xor_pos & 0x00FF_FFFF).count_ones();
                        let ph_ham_pos = ph_xor_pos.count_ones();
                        let dh_ham_pos = (dh_q ^ dh_dst).count_ones();
                        let pos_pass = if huge_lsh_batch {
                            (low24_pos <= 5
                                && ph_ham_pos <= max_ph + 6
                                && dh_ham_pos <= max_dh + 6)
                                || (low24_pos <= 7
                                    && ph_ham_pos <= max_ph + 2
                                    && dh_ham_pos <= max_dh + 4)
                                || (ph_ham_pos <= max_ph && dh_ham_pos <= max_dh && low24_pos <= 8)
                        } else if is_large_scan {
                            (low24_pos <= 6
                                && ph_ham_pos <= max_ph + 10
                                && dh_ham_pos <= max_dh + 10
                                && ph_ham_pos + dh_ham_pos <= max_ph + max_dh + 12)
                                || (low24_pos <= 8
                                    && ph_ham_pos <= max_ph
                                    && dh_ham_pos <= max_dh + 4)
                                || (low24_pos <= 7 && dh_ham_pos <= max_dh)
                        } else if low24_pos <= 6 {
                            ph_ham_pos <= max_ph + 10 || dh_ham_pos <= max_dh + 8
                        } else if low24_pos <= 8 {
                            ph_ham_pos <= max_ph || (low24_pos <= 7 && dh_ham_pos <= max_dh)
                        } else {
                            false
                        };
                        let inv_pass = if pos_pass {
                            false
                        } else {
                            let low24_inv = ((ph_inv ^ ph_dst) & 0x00FF_FFFF).count_ones();
                            low24_inv <= 5 && (dh_inv ^ dh_dst).count_ones() <= max_dh
                        };
                        if pos_pass || inv_pass {
                            eval_candidate(
                                i,
                                j,
                                op,
                                Some(&rot_a),
                                Some((pos_pass, inv_pass)),
                                pair_seeds,
                            );
                        }
                    };

                    for (q_idx, pq) in [ph_q, ph_inv].iter().copied().enumerate() {
                        let pb = extract_low24_bands_12_x6(pq);
                        let (n_bands, blim) = if q_idx == 0 {
                            (6usize, max_bucket_len)
                        } else {
                            (inv_band_count, max_inv_bucket_len)
                        };
                        for (b, &code) in pb[..n_bands].iter().enumerate() {
                            let bucket = ph_index.bucket(b, code);
                            if bucket.len() > blim {
                                continue;
                            }
                            for &j_u32 in bucket {
                                check_j(j_u32 as usize, &mut seen_stamp, &mut pair_seeds);
                            }
                        }
                        // Targeted 1-bit multi-probe on Band 0 ONLY for explicit coarse strides (> tile/4)
                        if q_idx == 0 && coarse_stride_multiprobe {
                            let b0 = pb[0];
                            for bit in 0..12 {
                                let bucket = ph_index.bucket(0, b0 ^ (1usize << bit));
                                if bucket.len() > max_multiprobe_bucket {
                                    continue;
                                }
                                for &j_u32 in bucket {
                                    check_j(j_u32 as usize, &mut seen_stamp, &mut pair_seeds);
                                }
                            }
                        }
                    }
                    for (q_idx, dq) in [dh_q, dh_inv].iter().copied().enumerate() {
                        let db = extract_dhash_bands_16(dq);
                        let (n_db, blim) = if q_idx == 0 {
                            (4usize, max_bucket_len)
                        } else {
                            (inv_band_count.min(4), max_inv_bucket_len)
                        };
                        for (b, &code) in db[..n_db].iter().enumerate() {
                            let bucket = dh_index.bucket(b, code);
                            if bucket.len() > blim {
                                continue;
                            }
                            for &j_u32 in bucket {
                                check_j(j_u32 as usize, &mut seen_stamp, &mut pair_seeds);
                            }
                        }
                    }
                }
            }
        }
    }

    // Grow & merge verified seeds into exact bounding-box matches
    let remap_match_to_orig =
        |mut m: ManuscriptMatch, idx_a: usize, idx_b: usize| -> ManuscriptMatch {
            let pa = &prepared[idx_a];
            let pb = &prepared[idx_b];
            if pa.is_subpanel || pb.is_subpanel {
                m.source_bbox.x += pa.offset_x;
                m.source_bbox.y += pa.offset_y;
                m.target_bbox.x += pb.offset_x;
                m.target_bbox.y += pb.offset_y;
                if pa.orig_idx == pb.orig_idx {
                    m.kind = MatchKind::IntraPanelClone;
                    m.is_cross_folder = false;
                    if m.target_bbox < m.source_bbox {
                        std::mem::swap(&mut m.source_bbox, &mut m.target_bbox);
                        m.transform = m.transform.inverse();
                    }
                }
            }
            m
        };

    let mut matches: Vec<ManuscriptMatch> = Vec::new();
    let mut matched_cross_pairs: BTreeSet<(usize, usize)> = direct_matched_pairs.clone();
    for (idx_a, idx_b, m) in direct_full_matches {
        matches.push(remap_match_to_orig(m, idx_a, idx_b));
    }
    for ((idx_a, idx_b), seeds) in &pair_seeds {
        let intra = idx_a == idx_b;
        if !intra && matched_cross_pairs.contains(&(*idx_a, *idx_b)) {
            continue;
        }
        let pair_matches = extract_pair_matches(
            &prepared[*idx_a],
            &prepared[*idx_b],
            seeds,
            intra,
            params,
            &hasher,
        );
        if !intra && !pair_matches.is_empty() {
            matched_cross_pairs.insert((*idx_a, *idx_b));
        }
        for m in pair_matches {
            matches.push(remap_match_to_orig(m, *idx_a, *idx_b));
        }
    }

    // Light multi-scale cross-panel check for resized duplicates (e.g. 0.75x, 0.85x, 1.15x, 1.25x)
    if prepared.len() >= 2 {
        let resized_matches = detect_resized_cross_panel_matches(
            &prepared,
            &excluded_pair_indices,
            &matched_cross_pairs,
            params,
            &hasher,
        );
        for (idx_a, idx_b, m) in resized_matches {
            matches.push(remap_match_to_orig(m, idx_a, idx_b));
        }
    }

    // Deterministic final sort of all duplication matches
    matches.sort_by(|a, b| {
        b.severity
            .cmp(&a.severity)
            .then_with(|| b.confidence.total_cmp(&a.confidence))
            .then_with(|| det_fabs(b.ncc).total_cmp(&det_fabs(a.ncc)))
            .then_with(|| a.source_panel_id.cmp(&b.source_panel_id))
            .then_with(|| a.target_panel_id.cmp(&b.target_panel_id))
            .then_with(|| a.source_bbox.cmp(&b.source_bbox))
            .then_with(|| a.target_bbox.cmp(&b.target_bbox))
    });

    // Optional blot-splice seam detection across panels (runs inside each sub-panel on composites!)
    let mut splice_seams: Vec<SpliceSeamFinding> = Vec::new();
    if params.detect_splice_seams {
        for p in &prepared {
            if !p.input.check_splice_seams {
                continue;
            }
            let mut seams = detect_blot_splice_seams_sanitized(
                &p.pixels,
                p.width,
                p.height,
                &p.input.panel_id,
                &params.splice_params,
            );
            if p.is_subpanel {
                for s in &mut seams {
                    match s.orientation {
                        SeamOrientation::Vertical => {
                            s.coordinate += p.offset_x;
                            s.bbox = BBox2D::new(s.coordinate, p.offset_y, 1, p.height);
                        }
                        SeamOrientation::Horizontal => {
                            s.coordinate += p.offset_y;
                            s.bbox = BBox2D::new(p.offset_x, s.coordinate, p.width, 1);
                        }
                    }
                }
            }
            splice_seams.extend(seams);
        }
    }

    splice_seams.sort_by(|a, b| {
        b.severity
            .cmp(&a.severity)
            .then_with(|| b.confidence.total_cmp(&a.confidence))
            .then_with(|| a.panel_id.cmp(&b.panel_id))
            .then_with(|| a.orientation.cmp(&b.orientation))
            .then_with(|| a.coordinate.cmp(&b.coordinate))
    });

    // Compile summary counts
    let mut cross_panel_matches = 0usize;
    let mut cross_folder_matches = 0usize;
    let mut intra_panel_matches = 0usize;
    let mut critical_count = 0usize;
    let mut high_count = 0usize;
    let mut medium_count = 0usize;

    for m in &matches {
        if m.kind == MatchKind::IntraPanelClone {
            intra_panel_matches += 1;
        } else {
            cross_panel_matches += 1;
            if m.is_cross_folder {
                cross_folder_matches += 1;
            }
        }
        match m.severity {
            MatchSeverity::Critical => critical_count += 1,
            MatchSeverity::High => high_count += 1,
            MatchSeverity::Medium => medium_count += 1,
        }
    }

    let mut vertical_splice_seams = 0usize;
    let mut horizontal_splice_seams = 0usize;
    for s in &splice_seams {
        match s.orientation {
            SeamOrientation::Vertical => vertical_splice_seams += 1,
            SeamOrientation::Horizontal => horizontal_splice_seams += 1,
        }
        match s.severity {
            MatchSeverity::Critical => critical_count += 1,
            MatchSeverity::High => high_count += 1,
            MatchSeverity::Medium => medium_count += 1,
        }
    }

    let summary = ManuscriptScanSummary {
        panel_count: panels.len(),
        total_tiles_indexed,
        uniform_tiles_filtered,
        excluded_inset_pairs,
        total_matches: matches.len(),
        cross_panel_matches,
        cross_folder_matches,
        intra_panel_matches,
        total_splice_seams: splice_seams.len(),
        vertical_splice_seams,
        horizontal_splice_seams,
        critical_count,
        high_count,
        medium_count,
        clean: matches.is_empty() && splice_seams.is_empty(),
    };

    let provenance_sha256 =
        compute_scan_provenance_sha256(&orig_prepared, params, &matches, &splice_seams);

    Ok(ManuscriptScanReport {
        scanner_version: MANUSCRIPT_SCANNER_VERSION.to_string(),
        summary,
        matches,
        splice_seams,
        provenance_sha256,
    })
}

/// Evaluate correlation metrics between two already-aligned `w x h` buffers (`a` and `b`).
fn compute_aligned_buffer_correlation(
    a: &[f64],
    b: &[f64],
    w: usize,
    h: usize,
) -> Option<RegionCorrelation> {
    if w < 4 || h < 4 || a.len() != w * h || b.len() != w * h {
        return None;
    }
    let hp_a = compute_high_pass_plane(a, w, h);
    let hp_b = compute_high_pass_plane(b, w, h);
    let dummy_in = ManuscriptPanelInput::new("_", w, h, Vec::new());
    let pa = PreparedPanel {
        orig_idx: 0,
        input: &dummy_in,
        offset_x: 0,
        offset_y: 0,
        is_subpanel: false,
        pixels: a.to_vec(),
        hp_pixels: hp_a,
        box2_pixels: Vec::new(),
        width: w,
        height: h,
        panel_range: compute_plane_range(a),
    };
    let pb = PreparedPanel {
        orig_idx: 0,
        input: &dummy_in,
        offset_x: 0,
        offset_y: 0,
        is_subpanel: false,
        pixels: b.to_vec(),
        hp_pixels: hp_b,
        box2_pixels: Vec::new(),
        width: w,
        height: h,
        panel_range: compute_plane_range(b),
    };
    compute_region_correlation(
        &pa,
        &pb,
        BBox2D::new(0, 0, w, h),
        DihedralTransform::Identity,
        0,
        0,
    )
}

/// Lightweight multi-scale cross-panel check catching resized full-panel and partial-crop
/// duplicates (e.g. 0.75x, 0.80x, 0.85x, 0.91x, 1.10x, 1.15x, 1.25x) across all 8 dihedral
/// orientations + LUT inversion, with 2D structural complexity & neighborhood expansion checks.
fn detect_resized_cross_panel_matches(
    prepared: &[PreparedPanel<'_>],
    excluded_pair_indices: &BTreeSet<(usize, usize)>,
    already_matched_pairs: &BTreeSet<(usize, usize)>,
    params: &ManuscriptScanParams,
    hasher: &DctHasher,
) -> Vec<(usize, usize, ManuscriptMatch)> {
    let mut out = Vec::new();
    let min_hp_resized = (params.min_high_pass_ncc - 0.12).max(0.40);
    let min_det_resized = (params.min_detrended_ncc - 0.04).max(0.76);
    let min_ncc_resized = (params.min_ncc - 0.02).max(0.88);

    let passes_resized = |corr: &RegionCorrelation, range_a: f64, range_b: f64| -> bool {
        let sign = if corr.ncc < 0.0 { -1.0 } else { 1.0 };
        if range_a >= 10.0 && corr.std_a < 2.0 {
            return false;
        }
        if range_b >= 10.0 && corr.std_b < 2.0 {
            return false;
        }
        (sign * corr.ncc) >= min_ncc_resized
            && (sign * corr.detrended_ncc) >= min_det_resized
            && (sign * corr.high_pass_ncc) >= min_hp_resized
            && corr.hp_sign_concordance >= 0.62
            && corr.std_a >= params.min_tile_std
            && corr.std_b >= params.min_tile_std
            && corr.detrended_ratio_a >= params.min_texture_ratio
            && corr.detrended_ratio_b >= params.min_texture_ratio
    };

    const RESIZE_SCALES: [f64; 7] = [0.75, 0.80, 0.85, 0.909, 1.10, 1.15, 1.25];
    let mut grid32 = [0.0_f64; DCT_N * DCT_N];
    let mut grid9 = [0.0_f64; 81];

    let panel_ranges: Vec<f64> = prepared.iter().map(|p| p.panel_range).collect();

    // Precompute coarse reference tiles ONCE per panel for O(1) lookup across pairs
    let mut extract_coarse_tiles =
        |p_idx: usize, tile_sz: usize, stride: usize| -> Vec<IndexedTile> {
            let p = &prepared[p_idx];
            if tile_sz < 14 || p.width < tile_sz || p.height < tile_sz {
                return Vec::new();
            }
            let xs = tile_positions(p.width, tile_sz, stride);
            let ys = tile_positions(p.height, tile_sz, stride);
            let eff_min_std = if p.width.max(p.height) >= 256 {
                params.min_tile_std.max(0.008 * panel_ranges[p_idx])
            } else {
                params.min_tile_std
            };
            let mut tiles = Vec::with_capacity(xs.len() * ys.len());
            for &y in &ys {
                for &x in &xs {
                    let (_, sd, dr) = tile_variance_and_texture(&p.pixels, p.width, x, y, tile_sz);
                    if sd < eff_min_std || dr < params.min_texture_ratio {
                        continue;
                    }
                    resample_region_bilinear(
                        &p.pixels,
                        p.width,
                        x,
                        y,
                        tile_sz,
                        tile_sz,
                        DCT_N,
                        DCT_N,
                        &mut grid32,
                    );
                    let phash = hasher.compute_dihedral_phashes(&grid32);
                    let thumb8 = compute_thumb8_from_grid32(&grid32);
                    let thumb8_z = normalize_thumb8_z(&thumb8);
                    resample_region_bilinear(
                        &p.pixels, p.width, x, y, tile_sz, tile_sz, 9, 9, &mut grid9,
                    );
                    let dhash = compute_dihedral_dhashes(&grid9);
                    tiles.push(IndexedTile {
                        panel_idx: p_idx,
                        x,
                        y,
                        size: tile_sz,
                        phash,
                        dhash,
                        thumb8,
                        thumb8_z,
                    });
                }
            }
            tiles
        };

    // Precompute Stage 1b 48x48 full + centered-crop thumbnails ONCE per panel (O(N) instead of O(N^2)!)
    // Includes exact 1/0.85 = 1.1765 scale alongside 1.10, 1.15, 1.25, 1.333, and 1.15x anisotropic stretches.
    const CENTER_SCALES: [(f64, f64); 7] = [
        (1.10, 1.10),
        (1.15, 1.15),
        (1.1765, 1.1765),
        (1.25, 1.25),
        (1.333, 1.333),
        (1.15, 1.0),
        (1.0, 1.15),
    ];
    type Crop48Entry = Option<(BBox2D, [f64; 48 * 48])>;
    let mut full48_by_panel: Vec<Option<[f64; 48 * 48]>> = Vec::with_capacity(prepared.len());
    let mut crop48_by_panel: Vec<Vec<Crop48Entry>> = Vec::with_capacity(prepared.len());
    for p in prepared {
        if p.width >= 96 && p.height >= 96 && p.panel_range > 1e-6 {
            let mut full = [0.0_f64; 48 * 48];
            resample_region_bilinear(
                &p.pixels, p.width, 0, 0, p.width, p.height, 48, 48, &mut full,
            );
            full48_by_panel.push(Some(full));
            let mut crops = Vec::with_capacity(CENTER_SCALES.len());
            for &(sx, sy) in &CENTER_SCALES {
                let cw = ((p.width as f64) / sx + 0.5) as usize;
                let ch = ((p.height as f64) / sy + 0.5) as usize;
                if cw < 48 || ch < 48 || (cw >= p.width && ch >= p.height) {
                    crops.push(None);
                } else {
                    let ax0 = (p.width - cw) / 2;
                    let ay0 = (p.height - ch) / 2;
                    let mut buf = [0.0_f64; 48 * 48];
                    resample_region_bilinear(
                        &p.pixels, p.width, ax0, ay0, cw, ch, 48, 48, &mut buf,
                    );
                    crops.push(Some((BBox2D::new(ax0, ay0, cw, ch), buf)));
                }
            }
            crop48_by_panel.push(crops);
        } else {
            full48_by_panel.push(None);
            crop48_by_panel.push(Vec::new());
        }
    }

    // Precompute Stage 2 reference tiles (size s_a) and scaled target tiles + CSR LSH index per panel ONCE
    let mut ref_tiles_by_panel: Vec<(usize, Vec<IndexedTile>)> = Vec::with_capacity(prepared.len());
    type ResizedTileCacheEntry = (Vec<IndexedTile>, Option<Csr4BandIndex>);
    let mut scaled_tiles_cache: BTreeMap<(usize, usize), ResizedTileCacheEntry> = BTreeMap::new();
    let total_resized_pixels: usize = prepared
        .iter()
        .map(|p| p.width.saturating_mul(p.height))
        .sum();
    let huge_resized_batch = total_resized_pixels > 1_200_000
        || (prepared.len() >= 6
            && prepared
                .iter()
                .map(|p| p.width.max(p.height))
                .max()
                .unwrap_or(0)
                >= 480);
    for (idx, p) in prepared.iter().enumerate() {
        if p.width < 16 || p.height < 16 {
            ref_tiles_by_panel.push((0, Vec::new()));
            continue;
        }
        let max_dim = p.width.max(p.height);
        let s_a = if max_dim >= 192 && p.width >= 48 && p.height >= 48 {
            48usize
        } else {
            32usize.min(p.width).min(p.height).max(16)
        };
        let stride_a = if huge_resized_batch {
            ((s_a * 3) / 4).max(32)
        } else if max_dim >= 192 {
            (s_a / 3).max(16)
        } else {
            (s_a / 2).max(12)
        };
        let tiles = extract_coarse_tiles(idx, s_a, stride_a);
        ref_tiles_by_panel.push((s_a, tiles));
    }

    for i in 0..prepared.len() {
        let pa = &prepared[i];
        if pa.width < 16 || pa.height < 16 {
            continue;
        }
        for (j, pb) in prepared.iter().enumerate().skip(i + 1) {
            if excluded_pair_indices.contains(&(i, j)) || already_matched_pairs.contains(&(i, j)) {
                continue;
            }
            if pb.width < 16 || pb.height < 16 {
                continue;
            }

            // Stage 1: Fast full-panel resize check (handles arbitrary scale factors when whole panel resized)
            let mut full_found = false;
            if pa.width != pb.width || pa.height != pb.height {
                let eval_w = pa.width.min(pb.width).clamp(16, 96);
                let eval_h = pa.height.min(pb.height).clamp(16, 96);
                let mut res_a = vec![0.0_f64; eval_w * eval_h];
                resample_region_bilinear(
                    &pa.pixels, pa.width, 0, 0, pa.width, pa.height, eval_w, eval_h, &mut res_a,
                );
                let mut best_full: Option<(DihedralTransform, RegionCorrelation)> = None;
                for op in DihedralTransform::ALL {
                    let swaps = matches!(
                        op,
                        DihedralTransform::Rot90
                            | DihedralTransform::Rot270
                            | DihedralTransform::FlipHRot90
                            | DihedralTransform::FlipVRot90
                    );
                    let (bw_eff, bh_eff) = if swaps {
                        (pb.height, pb.width)
                    } else {
                        (pb.width, pb.height)
                    };
                    let ar_a = (pa.width as f64) / (pa.height as f64);
                    let ar_b = (bw_eff as f64) / (bh_eff as f64);
                    if (ar_a / ar_b - 1.0).abs() > 0.35 {
                        continue;
                    }
                    let Ok((ta_pix, tw, th)) = apply_dihedral_transform(&res_a, eval_w, eval_h, op)
                    else {
                        continue;
                    };
                    let mut res_b = vec![0.0_f64; tw * th];
                    resample_region_bilinear(
                        &pb.pixels, pb.width, 0, 0, pb.width, pb.height, tw, th, &mut res_b,
                    );
                    if let Some(corr) = compute_aligned_buffer_correlation(&ta_pix, &res_b, tw, th)
                    {
                        if passes_resized(&corr, pa.panel_range, pb.panel_range) {
                            let better = best_full
                                .as_ref()
                                .map(|(_, bc)| det_fabs(corr.ncc) > det_fabs(bc.ncc))
                                .unwrap_or(true);
                            if better {
                                best_full = Some((op, corr));
                            }
                        }
                    }
                }
                if let Some((op, corr)) = best_full {
                    let m = build_match_record(
                        pa,
                        pb,
                        BBox2D::new(0, 0, pa.width, pa.height),
                        BBox2D::new(0, 0, pb.width, pb.height),
                        op,
                        &corr,
                        false,
                        hasher,
                    );
                    if m.phash_hamming <= params.max_phash_hamming
                        && m.dhash_hamming <= params.max_dhash_hamming
                    {
                        out.push((i, j, m));
                        full_found = true;
                    }
                }
            }
            if full_found {
                continue;
            }

            // Stage 1b: O(1) Same-Frame Centered Rescale & Anisotropic Stretch check (precomputed 48x48!)
            // Catches zoom-in (1.10x/1.15x/1.25x cropped back to same WxH), zoom-out
            // (0.80x/0.85x/0.91x centered on matching background canvas), AND non-uniform
            // 1.15x horizontal/vertical stretches cropped back to the same frame!
            if pa.width == pb.width && pa.height == pb.height {
                if let (Some(full_a48), Some(full_b48)) =
                    (full48_by_panel[i].as_ref(), full48_by_panel[j].as_ref())
                {
                    let mut centered_best: Option<(
                        BBox2D,
                        BBox2D,
                        DihedralTransform,
                        RegionCorrelation,
                    )> = None;
                    let mut c_a128 = vec![0.0_f64; 128 * 128];
                    let mut c_b128 = vec![0.0_f64; 128 * 128];

                    'center_loop: for s_idx in 0..CENTER_SCALES.len() {
                        let (Some((crop_bb_a, crop_a48)), Some((crop_bb_b, crop_b48))) =
                            (&crop48_by_panel[i][s_idx], &crop48_by_panel[j][s_idx])
                        else {
                            continue;
                        };
                        let cw = crop_bb_a.width;
                        let ch = crop_bb_a.height;
                        // Test BOTH directions: dir=0 (center crop of A zoomed to full B) and
                        // dir=1 (full A shrunk into center crop of B, i.e., 0.80x/0.85x zoom-out!)
                        for dir in 0..2usize {
                            let (src_bb, dst_bb, c_a48, c_b48) = if dir == 0 {
                                (
                                    *crop_bb_a,
                                    BBox2D::new(0, 0, pb.width, pb.height),
                                    crop_a48,
                                    full_b48,
                                )
                            } else {
                                (
                                    BBox2D::new(0, 0, pa.width, pa.height),
                                    *crop_bb_b,
                                    full_a48,
                                    crop_b48,
                                )
                            };
                            for op in DihedralTransform::ALL {
                                if op.swaps_axes() && pa.width != pa.height {
                                    continue;
                                }
                                let (t_tx, t_ty) = tile_pair_translation(0, 0, 0, 0, 48, op);
                                let Some(cncc) = compute_square_ncc_fast(
                                    c_a48, 48, c_b48, 48, 0, 0, 48, op, t_tx, t_ty,
                                ) else {
                                    continue;
                                };
                                if det_fabs(cncc) < 0.84 {
                                    continue;
                                }
                                // Refine small center-crop rounding shift (±2 px) at 128x128
                                type ShiftCorrBest =
                                    (BBox2D, BBox2D, RegionCorrelation, Vec<f64>, Vec<f64>);
                                let eval_sz = cw.min(ch).clamp(64, 128);
                                let mut best_shift_corr: Option<ShiftCorrBest> = None;
                                for sdy in [-2isize, 0, 2] {
                                    for sdx in [-2isize, 0, 2] {
                                        let (s_bb, d_bb) = if dir == 0 {
                                            let nx = (src_bb.x as isize + sdx)
                                                .clamp(0, (pa.width - src_bb.width) as isize)
                                                as usize;
                                            let ny = (src_bb.y as isize + sdy)
                                                .clamp(0, (pa.height - src_bb.height) as isize)
                                                as usize;
                                            (
                                                BBox2D::new(nx, ny, src_bb.width, src_bb.height),
                                                dst_bb,
                                            )
                                        } else {
                                            let nx = (dst_bb.x as isize + sdx)
                                                .clamp(0, (pb.width - dst_bb.width) as isize)
                                                as usize;
                                            let ny = (dst_bb.y as isize + sdy)
                                                .clamp(0, (pb.height - dst_bb.height) as isize)
                                                as usize;
                                            (
                                                src_bb,
                                                BBox2D::new(nx, ny, dst_bb.width, dst_bb.height),
                                            )
                                        };
                                        c_a128.resize(eval_sz * eval_sz, 0.0);
                                        c_b128.resize(eval_sz * eval_sz, 0.0);
                                        resample_region_bilinear(
                                            &pa.pixels,
                                            pa.width,
                                            s_bb.x,
                                            s_bb.y,
                                            s_bb.width,
                                            s_bb.height,
                                            eval_sz,
                                            eval_sz,
                                            &mut c_a128,
                                        );
                                        let Ok((ta_rot, _, _)) =
                                            apply_dihedral_transform(&c_a128, eval_sz, eval_sz, op)
                                        else {
                                            continue;
                                        };
                                        resample_region_bilinear(
                                            &pb.pixels,
                                            pb.width,
                                            d_bb.x,
                                            d_bb.y,
                                            d_bb.width,
                                            d_bb.height,
                                            eval_sz,
                                            eval_sz,
                                            &mut c_b128,
                                        );
                                        if let Some(corr) = compute_aligned_buffer_correlation(
                                            &ta_rot, &c_b128, eval_sz, eval_sz,
                                        ) {
                                            let better = best_shift_corr
                                                .as_ref()
                                                .map(|(_, _, bc, _, _)| {
                                                    det_fabs(corr.ncc) > det_fabs(bc.ncc)
                                                })
                                                .unwrap_or(true);
                                            if better {
                                                best_shift_corr = Some((
                                                    s_bb,
                                                    d_bb,
                                                    corr,
                                                    ta_rot,
                                                    c_b128.clone(),
                                                ));
                                            }
                                        }
                                    }
                                }
                                if let Some((s_bb, d_bb, corr, ta_rot, tb_buf)) = best_shift_corr {
                                    let sg = if corr.ncc < 0.0 { -1.0 } else { 1.0 };
                                    let abs_n = sg * corr.ncc;
                                    let abs_d = sg * corr.detrended_ncc;
                                    let abs_h = sg * corr.high_pass_ncc;
                                    let fg = compute_aligned_patch_forensics(
                                        &ta_rot,
                                        &tb_buf,
                                        eval_sz,
                                        eval_sz,
                                        sg,
                                        pa.panel_range,
                                    );
                                    let min_ca = params.min_tile_std.max(0.015 * pa.panel_range);
                                    let str_a = compute_region_structure(
                                        &ta_rot,
                                        eval_sz,
                                        BBox2D::new(0, 0, eval_sz, eval_sz),
                                        min_ca,
                                    );
                                    let min_std_a = (0.008 * pa.panel_range).min(1.8);
                                    let min_std_b = (0.008 * pb.panel_range).min(1.8);
                                    let std_ok = corr.std_a >= params.min_tile_std
                                        && corr.std_b >= params.min_tile_std
                                        && (pa.panel_range < 10.0 || corr.std_a >= min_std_a)
                                        && (pb.panel_range < 10.0 || corr.std_b >= min_std_b)
                                        && corr.detrended_ratio_a >= params.min_texture_ratio
                                        && corr.detrended_ratio_b >= params.min_texture_ratio;
                                    // Bicubic rescale + bilinear back-resample attenuates 3x3 HP on
                                    // smooth fluorescence while preserving macro & directional detail
                                    let hp_ok = (abs_h >= min_hp_resized
                                        && corr.hp_sign_concordance >= 0.62)
                                        || (abs_n >= 0.945
                                            && abs_d >= 0.91
                                            && abs_h >= 0.25
                                            && fg.min_dir_hp >= 0.24);
                                    if std_ok
                                        && abs_n >= min_ncc_resized.max(0.92)
                                        && abs_d >= min_det_resized.max(0.86)
                                        && hp_ok
                                        && fg.min_dir_hp >= 0.24
                                        && (abs_h >= 0.72 || fg.biharmonic_ncc >= 0.03)
                                        && str_a.isotropy >= 0.06
                                        && (fg.max_self_sym < 0.88 || abs_h >= 0.68)
                                    {
                                        let better = centered_best
                                            .as_ref()
                                            .map(|(_, _, _, bc)| {
                                                det_fabs(corr.ncc) > det_fabs(bc.ncc)
                                            })
                                            .unwrap_or(true);
                                        if better {
                                            centered_best = Some((s_bb, d_bb, op, corr));
                                            if abs_n >= 0.96 {
                                                break 'center_loop;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if let Some((src_bb, dst_bb, op, corr)) = centered_best {
                        let m =
                            build_match_record(pa, pb, src_bb, dst_bb, op, &corr, false, hasher);
                        if m.phash_hamming <= params.max_phash_hamming
                            && m.dhash_hamming <= params.max_dhash_hamming
                        {
                            out.push((i, j, m));
                            continue;
                        }
                    }
                }
            }

            // Stage 2: Fast LSH-accelerated multi-scale partial-crop search at [0.75..1.25]
            let (s_a, ref tiles_a) = ref_tiles_by_panel[i];
            if s_a == 0 || tiles_a.is_empty() {
                continue;
            }

            let mut best_crop: Option<(BBox2D, BBox2D, DihedralTransform, RegionCorrelation)> =
                None;
            let s_coarse = s_a.min(16);
            let s_fine = s_a.min(24);
            let mut buf_a = vec![0.0_f64; s_a * s_a];
            let mut buf_b = vec![0.0_f64; s_a * s_a];
            let mut buf_a_c = vec![0.0_f64; s_coarse * s_coarse];
            let mut buf_b_c = vec![0.0_f64; s_coarse * s_coarse];
            let mut buf_a_f = vec![0.0_f64; s_fine * s_fine];
            let mut buf_b_f = vec![0.0_f64; s_fine * s_fine];
            let thumb8_gate = (params.min_ncc - 0.16).clamp(0.70, 0.80);

            let large_resized_pair = pa.width.max(pa.height).max(pb.width.max(pb.height)) >= 192;
            const HUGE_BATCH_SCALES: [f64; 4] = [0.80, 0.909, 1.10, 1.25];
            let active_scales: &[f64] = if huge_resized_batch {
                &HUGE_BATCH_SCALES
            } else {
                &RESIZE_SCALES
            };
            for &scale in active_scales {
                let s_b = ((s_a as f64) * scale + 0.5) as usize;
                if s_b < 14 || s_b == s_a || s_b > pb.width || s_b > pb.height {
                    continue;
                }
                let stride_b = if huge_resized_batch {
                    ((s_b * 3) / 4).max(24)
                } else {
                    (s_b / 3).max(10)
                };
                let (ref tiles_b, ref lsh_opt) =
                    *scaled_tiles_cache.entry((j, s_b)).or_insert_with(|| {
                        let tb = extract_coarse_tiles(j, s_b, stride_b);
                        let idx = if tb.len() >= 24 {
                            Some(Csr4BandIndex::build(4_096, tb.len(), |k| {
                                extract_low24_bands_12(tb[k].phash[0])
                            }))
                        } else {
                            None
                        };
                        (tb, idx)
                    });
                if tiles_b.is_empty() {
                    continue;
                }

                let use_lsh =
                    tiles_a.len().saturating_mul(tiles_b.len()) > 600 && lsh_opt.is_some();
                let mut seen_b = vec![0u64; tiles_b.len()];
                let mut stamp = 0u64;
                let max_resized_bucket = if huge_resized_batch {
                    12usize
                } else if large_resized_pair {
                    16usize
                } else {
                    48usize
                };

                let max_shift_b = ((stride_b / 2) + 1) as i64;
                let max_xb = (pb.width - s_b) as i64;
                let max_yb = (pb.height - s_b) as i64;

                let mut eval_resized_pair = |ta: &IndexedTile,
                                             tb: &IndexedTile,
                                             op: DihedralTransform,
                                             rot_a8: &[f32; 64]|
                 -> bool {
                    let ph_src = ta.phash[op.code() as usize];
                    let ph_dst = tb.phash[0];
                    let ph_xor_pos = ph_src ^ ph_dst;
                    let low24_pos = (ph_xor_pos & 0x00FF_FFFF).count_ones();
                    let dh_src = ta.dhash[op.code() as usize];
                    let dh_dst = tb.dhash[0];
                    let dh_pos = (dh_src ^ dh_dst).count_ones();
                    let dh_lim = if huge_resized_batch {
                        params.max_dhash_hamming
                    } else {
                        params.max_dhash_hamming + 4
                    };
                    let pos_ok = low24_pos <= 4
                        && ph_xor_pos.count_ones() <= params.max_phash_hamming.min(18)
                        && (!large_resized_pair || dh_pos <= dh_lim);

                    let ph_xor_inv = ((!ph_src) & PHASH_MASK) ^ ph_dst;
                    let low24_inv = (ph_xor_inv & 0x00FF_FFFF).count_ones();
                    let dh_inv = ((!dh_src) ^ dh_dst).count_ones();
                    let inv_ok = low24_inv <= 4 && dh_inv <= params.max_dhash_hamming;
                    if !pos_ok && !inv_ok {
                        return false;
                    }

                    let (t8_ncc, hdx, hdy) =
                        thumb8_max_shifted_ncc_prerot(rot_a8, &tb.thumb8, 1, inv_ok);
                    if t8_ncc < thumb8_gate {
                        return false;
                    }

                    // 2-stage coarse (16x16) -> fine (24x24) -> exact (s_a x s_a) local shift
                    // search using fast hoisted f64 NCC (~15x faster than 17x 48x48 NeumaierSum!)
                    resample_region_bilinear(
                        &pa.pixels,
                        pa.width,
                        ta.x,
                        ta.y,
                        s_a,
                        s_a,
                        s_coarse,
                        s_coarse,
                        &mut buf_a_c,
                    );
                    let Ok((ta_c_rot, _, _)) =
                        apply_dihedral_transform(&buf_a_c, s_coarse, s_coarse, op)
                    else {
                        return false;
                    };

                    let cell_b = ((s_b / 8).max(2)) as i64;
                    let cx_h = (hdx * cell_b).clamp(-max_shift_b, max_shift_b);
                    let cy_h = (hdy * cell_b).clamp(-max_shift_b, max_shift_b);
                    let mut coarse_best: Option<(f64, usize, usize)> = None;
                    for &sdy in &[-2i64, 0, 2] {
                        let by = (tb.y as i64 + cy_h + sdy).clamp(0, max_yb) as usize;
                        for &sdx in &[-2i64, 0, 2] {
                            let bx = (tb.x as i64 + cx_h + sdx).clamp(0, max_xb) as usize;
                            resample_region_bilinear(
                                &pb.pixels,
                                pb.width,
                                bx,
                                by,
                                s_b,
                                s_b,
                                s_coarse,
                                s_coarse,
                                &mut buf_b_c,
                            );
                            if let Some(ncc) = compute_square_ncc_fast(
                                &ta_c_rot,
                                s_coarse,
                                &buf_b_c,
                                s_coarse,
                                0,
                                0,
                                s_coarse,
                                DihedralTransform::Identity,
                                0,
                                0,
                            ) {
                                let an = det_fabs(ncc);
                                if coarse_best.map(|b| an > b.0).unwrap_or(true) {
                                    coarse_best = Some((an, bx, by));
                                }
                            }
                        }
                    }
                    let Some((cn, cbx, cby)) = coarse_best else {
                        return false;
                    };
                    if cn < (min_ncc_resized - 0.14).max(0.74) {
                        return false;
                    }

                    resample_region_bilinear(
                        &pa.pixels,
                        pa.width,
                        ta.x,
                        ta.y,
                        s_a,
                        s_a,
                        s_fine,
                        s_fine,
                        &mut buf_a_f,
                    );
                    let Ok((ta_f_rot, _, _)) =
                        apply_dihedral_transform(&buf_a_f, s_fine, s_fine, op)
                    else {
                        return false;
                    };
                    let mut local_best: Option<(f64, usize, usize)> = None;
                    for sdy in -1i64..=1 {
                        let by = (cby as i64 + sdy).clamp(0, max_yb) as usize;
                        for sdx in -1i64..=1 {
                            let bx = (cbx as i64 + sdx).clamp(0, max_xb) as usize;
                            resample_region_bilinear(
                                &pb.pixels,
                                pb.width,
                                bx,
                                by,
                                s_b,
                                s_b,
                                s_fine,
                                s_fine,
                                &mut buf_b_f,
                            );
                            if let Some(ncc) = compute_square_ncc_fast(
                                &ta_f_rot,
                                s_fine,
                                &buf_b_f,
                                s_fine,
                                0,
                                0,
                                s_fine,
                                DihedralTransform::Identity,
                                0,
                                0,
                            ) {
                                let an = det_fabs(ncc);
                                if local_best.map(|b| an > b.0).unwrap_or(true) {
                                    local_best = Some((an, bx, by));
                                }
                            }
                        }
                    }
                    let Some((bn, best_bx, best_by)) = local_best else {
                        return false;
                    };
                    if bn >= (min_ncc_resized - 0.03).max(0.84) {
                        for dy in 0..s_a {
                            let row = (ta.y + dy) * pa.width;
                            buf_a[dy * s_a..(dy + 1) * s_a]
                                .copy_from_slice(&pa.pixels[row + ta.x..row + ta.x + s_a]);
                        }
                        let Ok((ta_rot, _, _)) = apply_dihedral_transform(&buf_a, s_a, s_a, op)
                        else {
                            return false;
                        };
                        resample_region_bilinear(
                            &pb.pixels, pb.width, best_bx, best_by, s_b, s_b, s_a, s_a, &mut buf_b,
                        );
                        if let Some(corr) =
                            compute_aligned_buffer_correlation(&ta_rot, &buf_b, s_a, s_a)
                        {
                            if passes_resized(&corr, pa.panel_range, pb.panel_range) {
                                // Enforce 2D structural complexity on both tiles (rejects 1D edges/borders)
                                let min_ca = params.min_tile_std.max(0.015 * pa.panel_range);
                                let min_cb = params.min_tile_std.max(0.015 * pb.panel_range);
                                let str_a = compute_region_structure(
                                    &pa.pixels,
                                    pa.width,
                                    BBox2D::new(ta.x, ta.y, s_a, s_a),
                                    min_ca,
                                );
                                let str_b = compute_region_structure(
                                    &pb.pixels,
                                    pb.width,
                                    BBox2D::new(best_bx, best_by, s_b, s_b),
                                    min_cb,
                                );
                                if str_a.isotropy < 0.08
                                    || str_b.isotropy < 0.08
                                    || (large_resized_pair
                                        && (str_a.active_rows < 2
                                            || str_a.active_cols < 2
                                            || str_b.active_rows < 2
                                            || str_b.active_cols < 2))
                                {
                                    return false;
                                }

                                // Spatial neighborhood expansion check on large pairs (>= 192px):
                                // ALWAYS verify a 1.75x expanded region (sliding inward cleanly near
                                // panel borders while keeping the exact scaled+dihedral correspondence!)
                                // so single-tile coincidences can NEVER bypass verification near edges.
                                let mut report_bb_a = BBox2D::new(ta.x, ta.y, s_a, s_a);
                                let mut report_bb_b = BBox2D::new(best_bx, best_by, s_b, s_b);
                                let mut report_corr = corr;
                                if large_resized_pair {
                                    let exp_a = ((s_a * 7) / 4).min(pa.width).min(pa.height);
                                    let exp_b = ((exp_a as f64) * scale + 0.5) as usize;
                                    if exp_a <= s_a
                                        || exp_b <= s_b
                                        || exp_b > pb.width
                                        || exp_b > pb.height
                                    {
                                        return false;
                                    }
                                    let half_da = (exp_a - s_a) / 2;
                                    // Choose desired inward-clamped anchor in A, then compute exact
                                    // corresponding anchor in B under `(op, scale)`!
                                    let ax0 = ta.x.saturating_sub(half_da).min(pa.width - exp_a);
                                    let ay0 = ta.y.saturating_sub(half_da).min(pa.height - exp_a);
                                    // Offset of ta inside [ax0..ax0+exp_a, ay0..ay0+exp_a]
                                    let rel_x = (ta.x - ax0) as i64;
                                    let rel_y = (ta.y - ay0) as i64;
                                    let max_rel = (exp_a - s_a) as i64;
                                    let (rot_rx, rot_ry) = match op {
                                        DihedralTransform::Identity => (rel_x, rel_y),
                                        DihedralTransform::Rot90 => (max_rel - rel_y, rel_x),
                                        DihedralTransform::Rot180 => {
                                            (max_rel - rel_x, max_rel - rel_y)
                                        }
                                        DihedralTransform::Rot270 => (rel_y, max_rel - rel_x),
                                        DihedralTransform::FlipH => (max_rel - rel_x, rel_y),
                                        DihedralTransform::FlipV => (rel_x, max_rel - rel_y),
                                        DihedralTransform::FlipHRot90 => {
                                            (max_rel - rel_y, max_rel - rel_x)
                                        }
                                        DihedralTransform::FlipVRot90 => (rel_y, rel_x),
                                    };
                                    let bx0_i =
                                        (best_bx as i64) - ((rot_rx as f64) * scale + 0.5) as i64;
                                    let by0_i =
                                        (best_by as i64) - ((rot_ry as f64) * scale + 0.5) as i64;
                                    if bx0_i < 0
                                        || by0_i < 0
                                        || (bx0_i as usize) + exp_b > pb.width
                                        || (by0_i as usize) + exp_b > pb.height
                                    {
                                        return false;
                                    }
                                    let bx0 = bx0_i as usize;
                                    let by0 = by0_i as usize;
                                    let mut ea_buf = vec![0.0_f64; exp_a * exp_a];
                                    for dy in 0..exp_a {
                                        let row = (ay0 + dy) * pa.width;
                                        ea_buf[dy * exp_a..(dy + 1) * exp_a].copy_from_slice(
                                            &pa.pixels[row + ax0..row + ax0 + exp_a],
                                        );
                                    }
                                    let Ok((ea_rot, _, _)) =
                                        apply_dihedral_transform(&ea_buf, exp_a, exp_a, op)
                                    else {
                                        return false;
                                    };
                                    let mut eb_buf = vec![0.0_f64; exp_a * exp_a];
                                    resample_region_bilinear(
                                        &pb.pixels,
                                        pb.width,
                                        bx0,
                                        by0,
                                        exp_b,
                                        exp_b,
                                        exp_a,
                                        exp_a,
                                        &mut eb_buf,
                                    );
                                    let Some(ec) = compute_aligned_buffer_correlation(
                                        &ea_rot, &eb_buf, exp_a, exp_a,
                                    ) else {
                                        return false;
                                    };
                                    let sg = if ec.ncc < 0.0 { -1.0 } else { 1.0 };
                                    // Enforce 2D directional high-pass & self-symmetry on expanded
                                    // resized patches so natural Western blot ridges (WB_raw) and
                                    // circular dots never trigger false resized matches!
                                    let exp_fg = compute_aligned_patch_forensics(
                                        &ea_rot,
                                        &eb_buf,
                                        exp_a,
                                        exp_a,
                                        sg,
                                        pa.panel_range,
                                    );
                                    if exp_fg.min_dir_hp < 0.26
                                        || ((sg * ec.high_pass_ncc) < 0.72
                                            && exp_fg.biharmonic_ncc < 0.03)
                                        || exp_fg.is_synthetic_graphic_overlay()
                                        || (exp_fg.periodic_pattern
                                            && ((sg * ec.ncc) < 0.995
                                                || (sg * ec.high_pass_ncc) < 0.92))
                                        || (exp_fg.max_self_sym >= 0.88
                                            && ((sg * ec.high_pass_ncc) < 0.68
                                                || exp_fg.min_dir_hp < 0.55))
                                    {
                                        return false;
                                    }
                                    // Double bilinear resampling (rescale + back-resample) attenuates
                                    // 3x3 high-pass noise while preserving macro & detrended NCC over
                                    // the 84x84 expanded window.
                                    let exp_hp_ok = (sg * ec.high_pass_ncc) >= 0.35
                                        || ((sg * ec.ncc) >= 0.94
                                            && (sg * ec.detrended_ncc) >= 0.90);
                                    if (sg * ec.ncc) < min_ncc_resized
                                        || (sg * ec.detrended_ncc) < min_det_resized
                                        || !exp_hp_ok
                                    {
                                        return false;
                                    }
                                    report_bb_a = BBox2D::new(ax0, ay0, exp_a, exp_a);
                                    report_bb_b = BBox2D::new(bx0, by0, exp_b, exp_b);
                                    report_corr = ec;
                                }

                                let better = best_crop
                                    .as_ref()
                                    .map(|(_, _, _, bc)| {
                                        det_fabs(report_corr.ncc) > det_fabs(bc.ncc)
                                    })
                                    .unwrap_or(true);
                                if better {
                                    let abs_c = det_fabs(report_corr.ncc);
                                    best_crop = Some((report_bb_a, report_bb_b, op, report_corr));
                                    if abs_c >= 0.94 {
                                        return true;
                                    }
                                }
                            }
                        }
                    }
                    false
                };

                'scale_search: for ta in tiles_a {
                    for op in DihedralTransform::ALL {
                        let rot_a8 = rotate_thumb8(&ta.thumb8, op);
                        if let Some(ph_index) = lsh_opt.as_ref().filter(|_| use_lsh) {
                            stamp += 1;
                            let ph_q = ta.phash[op.code() as usize];
                            for pq in [ph_q, (!ph_q) & PHASH_MASK] {
                                let bands = extract_low24_bands_12(pq);
                                for (b, &code) in bands.iter().enumerate() {
                                    let bucket = ph_index.bucket(b, code);
                                    if bucket.len() > max_resized_bucket {
                                        continue;
                                    }
                                    for &b_u32 in bucket {
                                        let b_idx = b_u32 as usize;
                                        if seen_b[b_idx] != stamp {
                                            seen_b[b_idx] = stamp;
                                            if eval_resized_pair(ta, &tiles_b[b_idx], op, &rot_a8) {
                                                break 'scale_search;
                                            }
                                        }
                                    }
                                }
                            }
                        } else {
                            for tb in tiles_b.iter() {
                                if eval_resized_pair(ta, tb, op, &rot_a8) {
                                    break 'scale_search;
                                }
                            }
                        }
                    }
                }
                if best_crop.is_some() {
                    break;
                }
            }

            if let Some((src_bb, dst_bb, op, corr)) = best_crop {
                let m = build_match_record(pa, pb, src_bb, dst_bb, op, &corr, false, hasher);
                let hash_ok = if large_resized_pair {
                    m.phash_hamming <= params.max_phash_hamming.min(18)
                        && m.dhash_hamming <= params.max_dhash_hamming.min(18)
                        && (det_fabs(corr.high_pass_ncc) >= 0.35 || det_fabs(corr.ncc) >= 0.94)
                } else {
                    m.phash_hamming <= params.max_phash_hamming
                        && m.dhash_hamming <= params.max_dhash_hamming
                };
                if hash_ok {
                    out.push((i, j, m));
                }
            }
        }
    }
    out
}

fn compute_scan_provenance_sha256(
    panels: &[PreparedPanel<'_>],
    params: &ManuscriptScanParams,
    matches: &[ManuscriptMatch],
    seams: &[SpliceSeamFinding],
) -> String {
    let mut h = Sha256::new();
    h.update(b"PIXELOLOGY_MANUSCRIPT_SCAN_V2\0");
    // Cryptographically bind scan parameters into provenance.
    h.update(b"PARAMS_V1\0");
    h.update((params.tile_sizes.len() as u64).to_le_bytes());
    for &ts in &params.tile_sizes {
        h.update((ts as u64).to_le_bytes());
    }
    match params.stride_px {
        Some(s) => {
            h.update([1u8]);
            h.update((s as u64).to_le_bytes());
        }
        None => h.update([0u8]),
    }
    h.update(canonical_f64(params.min_ncc).to_bits().to_le_bytes());
    h.update(
        canonical_f64(params.min_detrended_ncc)
            .to_bits()
            .to_le_bytes(),
    );
    h.update(
        canonical_f64(params.min_high_pass_ncc)
            .to_bits()
            .to_le_bytes(),
    );
    h.update(params.max_phash_hamming.to_le_bytes());
    h.update(params.max_dhash_hamming.to_le_bytes());
    h.update(canonical_f64(params.min_tile_std).to_bits().to_le_bytes());
    h.update(
        canonical_f64(params.min_texture_ratio)
            .to_bits()
            .to_le_bytes(),
    );
    h.update((params.min_match_size_px as u64).to_le_bytes());
    h.update([u8::from(params.detect_intra_panel)]);
    h.update([u8::from(params.detect_splice_seams)]);
    h.update(
        canonical_f64(params.splice_params.min_z_score)
            .to_bits()
            .to_le_bytes(),
    );
    h.update(
        canonical_f64(params.splice_params.min_bg_step_sigma)
            .to_bits()
            .to_le_bytes(),
    );
    h.update(
        canonical_f64(params.splice_params.min_coherence)
            .to_bits()
            .to_le_bytes(),
    );
    h.update((params.splice_params.border_margin_px as u64).to_le_bytes());
    h.update((params.splice_params.strip_width_px as u64).to_le_bytes());
    h.update((params.splice_params.nms_radius_px as u64).to_le_bytes());
    h.update([u8::from(params.splice_params.detect_vertical)]);
    h.update([u8::from(params.splice_params.detect_horizontal)]);
    h.update((params.known_inset_links.len() as u64).to_le_bytes());
    for (a, b) in &params.known_inset_links {
        h.update((a.len() as u64).to_le_bytes());
        h.update(a.as_bytes());
        h.update((b.len() as u64).to_le_bytes());
        h.update(b.as_bytes());
    }

    h.update((panels.len() as u64).to_le_bytes());
    for p in panels {
        h.update((p.input.panel_id.len() as u64).to_le_bytes());
        h.update(p.input.panel_id.as_bytes());
        h.update((p.width as u64).to_le_bytes());
        h.update((p.height as u64).to_le_bytes());
        for &px in &p.pixels {
            h.update(canonical_f64(px).to_bits().to_le_bytes());
        }
    }
    h.update((matches.len() as u64).to_le_bytes());
    for m in matches {
        h.update((m.source_panel_id.len() as u64).to_le_bytes());
        h.update(m.source_panel_id.as_bytes());
        h.update((m.target_panel_id.len() as u64).to_le_bytes());
        h.update(m.target_panel_id.as_bytes());
        h.update((m.source_bbox.x as u64).to_le_bytes());
        h.update((m.source_bbox.y as u64).to_le_bytes());
        h.update((m.source_bbox.width as u64).to_le_bytes());
        h.update((m.source_bbox.height as u64).to_le_bytes());
        h.update((m.target_bbox.x as u64).to_le_bytes());
        h.update((m.target_bbox.y as u64).to_le_bytes());
        h.update((m.target_bbox.width as u64).to_le_bytes());
        h.update((m.target_bbox.height as u64).to_le_bytes());
        h.update([m.transform.code()]);
        h.update(canonical_f64(m.ncc).to_bits().to_le_bytes());
        h.update(canonical_f64(m.detrended_ncc).to_bits().to_le_bytes());
        h.update(canonical_f64(m.high_pass_ncc).to_bits().to_le_bytes());
        h.update(canonical_f64(m.confidence).to_bits().to_le_bytes());
    }
    h.update((seams.len() as u64).to_le_bytes());
    for s in seams {
        h.update((s.panel_id.len() as u64).to_le_bytes());
        h.update(s.panel_id.as_bytes());
        h.update([match s.orientation {
            SeamOrientation::Vertical => 0u8,
            SeamOrientation::Horizontal => 1u8,
        }]);
        h.update((s.coordinate as u64).to_le_bytes());
        h.update(canonical_f64(s.z_score).to_bits().to_le_bytes());
        h.update(canonical_f64(s.bg_step_sigma).to_bits().to_le_bytes());
        h.update(canonical_f64(s.confidence).to_bits().to_le_bytes());
    }
    bytes_to_hex(h.finalize().as_slice())
}

// ---------------------------------------------------------------------------
// 1D Vertical & Horizontal Blot-Splice Seam Detector
// ---------------------------------------------------------------------------

/// Detect vertical and/or horizontal Western blot / gel splice seams in a single 2D panel
/// using flanking-detrended Sobel edge-step Z-scores, local background median/MAD noise-floor
/// step analysis, and full-height/width quartile coherence gating.
pub fn detect_blot_splice_seams(
    pixels: &[f64],
    width: usize,
    height: usize,
    panel_id: &str,
    params: &SpliceSeamParams,
) -> EngineResult<Vec<SpliceSeamFinding>> {
    validate_splice_params(params)?;

    let clean = sanitize_plane(pixels, width, height)?;
    Ok(detect_blot_splice_seams_sanitized(
        &clean, width, height, panel_id, params,
    ))
}

fn validate_splice_params(params: &SpliceSeamParams) -> EngineResult<()> {
    if !params.min_z_score.is_finite() || params.min_z_score <= 0.0 {
        return Err(EngineError::InvalidInput(format!(
            "min_z_score must be finite and > 0, got {}",
            params.min_z_score
        )));
    }
    if !params.min_bg_step_sigma.is_finite() || params.min_bg_step_sigma <= 0.0 {
        return Err(EngineError::InvalidInput(format!(
            "min_bg_step_sigma must be finite and > 0, got {}",
            params.min_bg_step_sigma
        )));
    }
    if !params.min_coherence.is_finite() || params.min_coherence < 0.0 || params.min_coherence > 1.0
    {
        return Err(EngineError::InvalidInput(format!(
            "min_coherence must be finite in [0, 1], got {}",
            params.min_coherence
        )));
    }
    Ok(())
}

/// Compute upper-trimmed mean dropping the highest `trim = (len / 10).max(1)` entries so
/// a single genuine on-grid splice seam never inflates the periodic 8x8 DCT blockiness baseline.
fn upper_trimmed_mean(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_unstable_by(|a, b| a.total_cmp(b));
    let trim = if sorted.len() >= 3 {
        (sorted.len() / 10).max(1)
    } else {
        0
    };
    let keep = sorted.len().saturating_sub(trim).max(1);
    let mut sum = NeumaierSum::new();
    for &v in &sorted[..keep] {
        sum.add(v);
    }
    sum.total() / (keep as f64)
}

/// Measure periodic 8-pixel JPEG DCT boundary step energy ratio (`E_8 / E_non8`) along X and Y.
/// Boundary index `c` separates `c - 1` and `c`, so JPEG 8x8 macroblock seams sit at `c % 8 == 0`.
fn compute_jpeg_8x8_blockiness_ratios(pixels: &[f64], width: usize, height: usize) -> (f64, f64) {
    let ratio_x = if width >= 32 && height >= 4 {
        let mut on8 = Vec::with_capacity(width / 8);
        let mut off8 = Vec::with_capacity(width);
        let h_f = height as f64;
        for x in 1..width {
            let mut sum = NeumaierSum::new();
            for y in 0..height {
                let idx = y * width + x;
                sum.add(det_fabs(pixels[idx] - pixels[idx - 1]));
            }
            let e = sum.total() / h_f;
            if x % 8 == 0 {
                on8.push(e);
            } else {
                off8.push(e);
            }
        }
        if on8.len() >= 3 && off8.len() >= 8 {
            let e8 = upper_trimmed_mean(&on8);
            let e_non8 = upper_trimmed_mean(&off8);
            if e_non8 > 1e-9 {
                e8 / e_non8
            } else if e8 > 1e-9 {
                10.0
            } else {
                1.0
            }
        } else {
            1.0
        }
    } else {
        1.0
    };

    let ratio_y = if height >= 32 && width >= 4 {
        let mut on8 = Vec::with_capacity(height / 8);
        let mut off8 = Vec::with_capacity(height);
        let w_f = width as f64;
        for y in 1..height {
            let r_cur = y * width;
            let r_prev = (y - 1) * width;
            let mut sum = NeumaierSum::new();
            for x in 0..width {
                sum.add(det_fabs(pixels[r_cur + x] - pixels[r_prev + x]));
            }
            let e = sum.total() / w_f;
            if y % 8 == 0 {
                on8.push(e);
            } else {
                off8.push(e);
            }
        }
        if on8.len() >= 3 && off8.len() >= 8 {
            let e8 = upper_trimmed_mean(&on8);
            let e_non8 = upper_trimmed_mean(&off8);
            if e_non8 > 1e-9 {
                e8 / e_non8
            } else if e8 > 1e-9 {
                10.0
            } else {
                1.0
            }
        } else {
            1.0
        }
    } else {
        1.0
    };

    (ratio_x, ratio_y)
}

fn detect_blot_splice_seams_sanitized(
    pixels: &[f64],
    width: usize,
    height: usize,
    panel_id: &str,
    params: &SpliceSeamParams,
) -> Vec<SpliceSeamFinding> {
    let (block_ratio_x, block_ratio_y) = compute_jpeg_8x8_blockiness_ratios(pixels, width, height);
    let mut findings = Vec::new();
    if params.detect_vertical {
        findings.extend(detect_vertical_seams_1d(
            pixels,
            width,
            height,
            panel_id,
            SeamOrientation::Vertical,
            params,
            block_ratio_x,
            block_ratio_y,
        ));
    }
    if params.detect_horizontal {
        let mut transposed = vec![0.0_f64; width * height];
        for y in 0..height {
            for x in 0..width {
                transposed[x * height + y] = pixels[y * width + x];
            }
        }
        findings.extend(detect_vertical_seams_1d(
            &transposed,
            height,
            width,
            panel_id,
            SeamOrientation::Horizontal,
            params,
            block_ratio_y,
            block_ratio_x,
        ));
    }

    findings.sort_by(|a, b| {
        b.severity
            .cmp(&a.severity)
            .then_with(|| b.confidence.total_cmp(&a.confidence))
            .then_with(|| a.orientation.cmp(&b.orientation))
            .then_with(|| a.coordinate.cmp(&b.coordinate))
    });
    findings
}

fn flanking_median(
    series: &[f64],
    x: usize,
    lo: usize,
    hi: usize,
    exclude_rad: usize,
    flank: usize,
) -> f64 {
    let mut vals = Vec::with_capacity(flank.saturating_mul(2).min(hi));
    let left_start = x.saturating_sub(flank).max(lo);
    let left_end = x.saturating_sub(exclude_rad);
    for &v in &series[left_start..left_end.max(left_start)] {
        vals.push(v);
    }
    let right_start = x.saturating_add(exclude_rad).saturating_add(1).min(hi);
    let right_end = x.saturating_add(flank).saturating_add(1).min(hi);
    for &v in &series[right_start..right_end.max(right_start)] {
        vals.push(v);
    }
    median_f64(&vals).unwrap_or(0.0)
}

#[allow(clippy::too_many_arguments)]
fn detect_vertical_seams_1d(
    img: &[f64],
    w: usize,
    h: usize,
    panel_id: &str,
    orientation: SeamOrientation,
    params: &SpliceSeamParams,
    axis_block_ratio: f64,
    cross_block_ratio: f64,
) -> Vec<SpliceSeamFinding> {
    let margin = params.border_margin_px.max(4);
    if w < margin.saturating_mul(2).saturating_add(5) || h < 12 {
        return Vec::new();
    }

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
    let panel_range = max_v - min_v;
    if !panel_range.is_finite() || panel_range < 1e-9 {
        return Vec::new();
    }

    let strip_w = params.strip_width_px.clamp(3, (w / 4).max(3));
    let n_rows = h - 2; // interior rows y = 1..h-1
    let mut signed_med = vec![0.0_f64; w];
    let mut abs_med = vec![0.0_f64; w];
    let mut q_signed_med = vec![[0.0_f64; 4]; w];
    let mut q_abs_med = vec![[0.0_f64; 4]; w];

    let mut col_signed = Vec::with_capacity(n_rows);
    let mut col_abs = Vec::with_capacity(n_rows);

    // Step 1: Vertically smoothed Sobel boundary step between column x-1 and column x
    for x in 1..w {
        col_signed.clear();
        col_abs.clear();
        for y in 1..(h - 1) {
            let d = 0.25 * (img[(y - 1) * w + x] - img[(y - 1) * w + x - 1])
                + 0.50 * (img[y * w + x] - img[y * w + x - 1])
                + 0.25 * (img[(y + 1) * w + x] - img[(y + 1) * w + x - 1]);
            col_signed.push(d);
            col_abs.push(det_fabs(d));
        }
        signed_med[x] = median_f64(&col_signed).unwrap_or(0.0);
        abs_med[x] = median_f64(&col_abs).unwrap_or(0.0);

        for q in 0..4 {
            let q0 = (q * n_rows) / 4;
            let q1 = (((q + 1) * n_rows) / 4).max(q0 + 1).min(n_rows);
            q_signed_med[x][q] = median_f64(&col_signed[q0..q1]).unwrap_or(0.0);
            q_abs_med[x][q] = median_f64(&col_abs[q0..q1]).unwrap_or(0.0);
        }
    }

    // Step 2: Subtract local flanking baselines to eliminate smooth illumination gradients
    // Exclude exact `margin`-px border-frame edges on both sides (e.g. 6-px solid screenshot
    // frames at y = margin or y = h - margin).
    let x_lo = margin.saturating_add(1);
    let x_hi = w.saturating_sub(margin.saturating_add(1)); // inclusive upper bound is x_hi
    if x_lo > x_hi {
        return Vec::new();
    }
    let flank = 10usize;
    let mut raw_abs_res = vec![0.0_f64; w];
    let mut raw_signed_res = vec![0.0_f64; w];
    let mut flank_abs_series = vec![0.0_f64; w];
    let mut flank_signed_series = vec![0.0_f64; w];

    let mut interior_abs_res = Vec::with_capacity(x_hi - x_lo + 1);
    let mut interior_signed_res = Vec::with_capacity(x_hi - x_lo + 1);

    for x in x_lo..=x_hi {
        let fa = flanking_median(&abs_med, x, 1, w, 1, flank);
        let fs = flanking_median(&signed_med, x, 1, w, 1, flank);
        flank_abs_series[x] = fa;
        flank_signed_series[x] = fs;
        raw_abs_res[x] = abs_med[x] - fa;
        raw_signed_res[x] = signed_med[x] - fs;
        interior_abs_res.push(raw_abs_res[x]);
        interior_signed_res.push(raw_signed_res[x]);
    }

    let med_abs_res = median_f64(&interior_abs_res).unwrap_or(0.0);
    let med_signed_res = median_f64(&interior_signed_res).unwrap_or(0.0);
    let scale_abs = mad_sigma_f64(&interior_abs_res)
        .unwrap_or(0.0)
        .max(1e-6 * panel_range);
    let scale_signed = mad_sigma_f64(&interior_signed_res)
        .unwrap_or(0.0)
        .max(1e-6 * panel_range);

    // Detect integer-quantized 8-bit/16-bit and coarsely quantized palette images (e.g., 5-bit
    // step-8 GIFs) so 0 -> 1 quantization-step MAD flips never trigger spurious noise-floor seams.
    let int_count = img
        .iter()
        .filter(|&&v| det_fabs(v - det_floor(v + 0.5)) < 1e-6)
        .count();
    let is_integer_quantized = panel_range >= 8.0 && int_count * 100 >= img.len() * 95;
    let sample_step = (img.len() / 65_536).max(1);
    let mut sample_vals: Vec<f64> = img
        .iter()
        .step_by(sample_step)
        .copied()
        .filter(|v| v.is_finite())
        .collect();
    sample_vals.sort_unstable_by(|a, b| a.total_cmp(b));
    let mut uniq_vals: Vec<f64> = Vec::new();
    for v in sample_vals {
        if uniq_vals
            .last()
            .is_none_or(|&prev| det_fabs(v - prev) > 1e-6)
        {
            uniq_vals.push(v);
            if uniq_vals.len() > 97 {
                break;
            }
        }
    }
    let coarse_quant_step = if (4..=96).contains(&uniq_vals.len()) {
        let mut gaps = Vec::with_capacity(uniq_vals.len() - 1);
        for i in 1..uniq_vals.len() {
            gaps.push(uniq_vals[i] - uniq_vals[i - 1]);
        }
        let med_gap = median_f64(&gaps).unwrap_or(0.0);
        let grid_hits = gaps
            .iter()
            .filter(|&&g| g >= 0.75 * med_gap && g <= 1.25 * med_gap)
            .count();
        if med_gap >= 0.012 * panel_range
            && med_gap <= 0.10 * panel_range
            && grid_hits * 2 >= gaps.len()
        {
            med_gap
        } else {
            0.0
        }
    } else {
        0.0
    };
    let quant_step = if coarse_quant_step > 0.0 {
        coarse_quant_step
    } else if is_integer_quantized {
        1.0
    } else {
        0.0
    };
    let quant_hf_sigma = if quant_step > 0.0 {
        quant_step * 1.4826 / SQRT_2
    } else {
        0.0
    };
    let abs_quant_floor = if quant_step > 0.0 {
        1.8 * quant_step
    } else {
        0.0
    };

    // Step 3: Local outlier-rejected background median & MAD noise-floor step across strips L vs R
    let mut bg_jump = vec![0.0_f64; w];
    let mut pooled_bg_sigma = vec![0.0_f64; w];
    let mut row_step_sigma_arr = vec![0.0_f64; w];
    let mut mad_ratio_arr = vec![1.0_f64; w];
    let mut ln_mad_ratio_arr = vec![0.0_f64; w];
    let mut q_mad_ratio_ok = vec![0.0_f64; w];
    let mut hf_mad_diff_arr = vec![0.0_f64; w];
    let mut hf_mad_dir_arr = vec![0.0_f64; w];
    let mut hf_mad_max_arr = vec![0.0_f64; w];
    let mut membrane_flat_arr = vec![false; w];

    let row_step = if h >= 512 { (h / 320).max(1) } else { 1 };
    let sampled_h = h.div_ceil(row_step);
    let mut l_row_med = vec![0.0_f64; sampled_h];
    let mut r_row_med = vec![0.0_f64; sampled_h];
    let mut row_buf = Vec::with_capacity(strip_w);
    let mut row_pair_diffs = Vec::with_capacity(sampled_h);
    let mut bg_l_vals = Vec::with_capacity(sampled_h * strip_w);
    let mut bg_r_vals = Vec::with_capacity(sampled_h * strip_w);
    let mut diff_l = Vec::with_capacity(sampled_h * strip_w);
    let mut diff_r = Vec::with_capacity(sampled_h * strip_w);
    let mut scratch_a = Vec::with_capacity(sampled_h * strip_w);
    let mut scratch_b = Vec::with_capacity(sampled_h * strip_w);
    let mut clean_rows = Vec::with_capacity(sampled_h);
    let mut ql = Vec::with_capacity((sampled_h / 4 + 2) * strip_w);
    let mut qr = Vec::with_capacity((sampled_h / 4 + 2) * strip_w);
    let hf_quant_floor = (0.008 * panel_range)
        .max(1.05 * quant_hf_sigma)
        .max(1e-6 * panel_range);

    let median_small = |slice: &[f64], buf: &mut Vec<f64>| -> f64 {
        let n = slice.len();
        if n == 0 {
            return 0.0;
        }
        if n <= 16 {
            let mut arr = [0.0_f64; 16];
            arr[..n].copy_from_slice(slice);
            arr[..n].sort_unstable_by(|a, b| a.total_cmp(b));
            if n % 2 == 1 {
                arr[n / 2]
            } else {
                0.5 * (arr[n / 2 - 1] + arr[n / 2])
            }
        } else {
            fast_median_finite_buf(slice, buf).unwrap_or(0.0)
        }
    };

    for x in x_lo..=x_hi {
        let l0 = x.saturating_sub(strip_w);
        let l1 = x;
        let r0 = x;
        let r1 = (x + strip_w).min(w);

        let mut sy = 0usize;
        let mut y = 0usize;
        while y < h {
            let rbase = y * w;
            l_row_med[sy] = median_small(&img[rbase + l0..rbase + l1], &mut row_buf);
            r_row_med[sy] = median_small(&img[rbase + r0..rbase + r1], &mut row_buf);
            sy += 1;
            y += row_step;
        }

        // Outlier rejection of band/object rows so real blot bands do not skew membrane background
        let med_l_rows = fast_median_finite_buf(&l_row_med, &mut scratch_a).unwrap_or(0.0);
        let mad_l_rows =
            fast_mad_sigma_buf(&l_row_med, &mut scratch_a, &mut scratch_b).unwrap_or(0.0);
        let med_r_rows = fast_median_finite_buf(&r_row_med, &mut scratch_a).unwrap_or(0.0);
        let mad_r_rows =
            fast_mad_sigma_buf(&r_row_med, &mut scratch_a, &mut scratch_b).unwrap_or(0.0);
        let thr_l = (3.0 * mad_l_rows).max(1e-6 * panel_range);
        let thr_r = (3.0 * mad_r_rows).max(1e-6 * panel_range);

        bg_l_vals.clear();
        bg_r_vals.clear();
        clean_rows.clear();
        for s_idx in 0..sampled_h {
            let ok_l = det_fabs(l_row_med[s_idx] - med_l_rows) <= thr_l;
            let ok_r = det_fabs(r_row_med[s_idx] - med_r_rows) <= thr_r;
            if ok_l && ok_r {
                clean_rows.push(s_idx);
            }
        }
        // Guarantee at least 50% of rows participate in background estimate
        if clean_rows.len() * 2 < sampled_h {
            clean_rows.clear();
            clean_rows.extend(0..sampled_h);
        }

        for &s_idx in &clean_rows {
            let ry = s_idx * row_step;
            let rbase = ry * w;
            bg_l_vals.extend_from_slice(&img[rbase + l0..rbase + l1]);
            bg_r_vals.extend_from_slice(&img[rbase + r0..rbase + r1]);
        }

        let med_l = fast_median_finite_buf(&bg_l_vals, &mut scratch_a).unwrap_or(0.0);
        let med_r = fast_median_finite_buf(&bg_r_vals, &mut scratch_a).unwrap_or(0.0);
        let raw_mad_l =
            fast_mad_sigma_buf(&bg_l_vals, &mut scratch_a, &mut scratch_b).unwrap_or(0.0);
        let raw_mad_r =
            fast_mad_sigma_buf(&bg_r_vals, &mut scratch_a, &mut scratch_b).unwrap_or(0.0);

        // Estimate true high-frequency background noise floor via parallel-axis first differences
        // (`I[y, x] - I[y-1, x]`) so smooth macro-scale bands across lanes do not inflate MAD!
        diff_l.clear();
        diff_r.clear();
        for &s_idx in &clean_rows {
            let ry = s_idx * row_step;
            if ry == 0 {
                continue;
            }
            let r_cur = ry * w;
            let r_prev = (ry - 1) * w;
            for cx in l0..l1 {
                diff_l.push(img[r_cur + cx] - img[r_prev + cx]);
            }
            for cx in r0..r1 {
                diff_r.push(img[r_cur + cx] - img[r_prev + cx]);
            }
        }
        let hf_mad_l =
            fast_mad_sigma_buf(&diff_l, &mut scratch_a, &mut scratch_b).unwrap_or(0.0) / SQRT_2;
        let hf_mad_r =
            fast_mad_sigma_buf(&diff_r, &mut scratch_a, &mut scratch_b).unwrap_or(0.0) / SQRT_2;

        bg_jump[x] = med_r - med_l;
        // Use actual clean strip spread for median-jump normalization so textured microscopy
        // panels and macro-scale blot bands do not produce spurious level-step sigma values.
        pooled_bg_sigma[x] = det_sqrt(0.5 * (raw_mad_l * raw_mad_l + raw_mad_r * raw_mad_r));

        // Row-paired step consistency: cancels any vertical illumination gradient along the seam
        // (e.g., bright top / dark bottom blot where raw_mad_l is inflated despite a crisp +26 step).
        row_pair_diffs.clear();
        for &s_idx in &clean_rows {
            row_pair_diffs.push(r_row_med[s_idx] - l_row_med[s_idx]);
        }
        let med_pair_step = fast_median_finite_buf(&row_pair_diffs, &mut scratch_a).unwrap_or(0.0);
        let mad_pair_step =
            fast_mad_sigma_buf(&row_pair_diffs, &mut scratch_a, &mut scratch_b).unwrap_or(0.0);
        let pooled_hf = det_sqrt(0.5 * (hf_mad_l * hf_mad_l + hf_mad_r * hf_mad_r));
        let pair_denom = mad_pair_step.max(pooled_hf).max(0.01 * panel_range);
        row_step_sigma_arr[x] = (det_fabs(med_pair_step) / pair_denom).clamp(0.0, 100.0);

        let hf_diff = det_fabs(hf_mad_r - hf_mad_l);
        let hf_max = hf_mad_l.max(hf_mad_r);
        hf_mad_diff_arr[x] = hf_diff;
        hf_mad_dir_arr[x] = hf_mad_r - hf_mad_l;
        hf_mad_max_arr[x] = hf_max;
        // True blot membrane noise-floor splices have a noise-dominated noisier side
        // (raw_mad_noisy ≈ hf_mad_noisy), whereas H&E histology tissue sections have huge
        // cellular macro texture (raw_mad_noisy >> hf_mad_noisy, typically > 3.5x).
        let (noisy_raw, noisy_hf) = if hf_mad_r >= hf_mad_l {
            (raw_mad_r, hf_mad_r)
        } else {
            (raw_mad_l, hf_mad_l)
        };
        membrane_flat_arr[x] = noisy_raw <= 2.6 * noisy_hf.max(2.0);

        // Guard against 8-bit flat-background quantization collapse (where MAD jumps 0 -> 1 gray level)
        let m_ratio = if hf_mad_l >= hf_quant_floor && hf_mad_r >= hf_quant_floor {
            (hf_mad_r / hf_mad_l).max(hf_mad_l / hf_mad_r)
        } else if hf_max >= 0.02 * panel_range && hf_diff >= 0.015 * panel_range {
            let eff_l = hf_mad_l.max(hf_quant_floor);
            let eff_r = hf_mad_r.max(hf_quant_floor);
            (eff_r / eff_l).max(eff_l / eff_r).clamp(1.0, 10.0)
        } else {
            1.0
        };
        mad_ratio_arr[x] = m_ratio;
        ln_mad_ratio_arr[x] = det_ln(m_ratio.max(1.0));

        // Quartile-level high-frequency noise-floor MAD ratio agreement
        if m_ratio >= 1.5 {
            let mut q_agree = 0usize;
            let right_noisier = hf_mad_r > hf_mad_l;
            for q in 0..4 {
                let q0 = (q * clean_rows.len()) / 4;
                let q1 = (((q + 1) * clean_rows.len()) / 4)
                    .max(q0 + 1)
                    .min(clean_rows.len());
                ql.clear();
                qr.clear();
                for &s_idx in &clean_rows[q0..q1] {
                    let ry = s_idx * row_step;
                    if ry == 0 {
                        continue;
                    }
                    let r_cur = ry * w;
                    let r_prev = (ry - 1) * w;
                    for cx in l0..l1 {
                        ql.push(img[r_cur + cx] - img[r_prev + cx]);
                    }
                    for cx in r0..r1 {
                        qr.push(img[r_cur + cx] - img[r_prev + cx]);
                    }
                }
                let qml =
                    fast_mad_sigma_buf(&ql, &mut scratch_a, &mut scratch_b).unwrap_or(0.0) / SQRT_2;
                let qmr =
                    fast_mad_sigma_buf(&qr, &mut scratch_a, &mut scratch_b).unwrap_or(0.0) / SQRT_2;
                let ok = if right_noisier {
                    qmr > qml * 1.35 + 1e-9
                } else {
                    qml > qmr * 1.35 + 1e-9
                };
                if ok {
                    q_agree += 1;
                }
            }
            q_mad_ratio_ok[x] = (q_agree as f64) / 4.0;
        }
    }

    // Detrend bg_jump against flanking strip jumps so global linear illumination ramps yield 0
    let interior_ln_mad: Vec<f64> = ln_mad_ratio_arr[x_lo..=x_hi].to_vec();
    let med_ln_mad = median_f64(&interior_ln_mad).unwrap_or(0.0);
    let scale_ln_mad = mad_sigma_f64(&interior_ln_mad).unwrap_or(0.0).max(0.08);

    // JPEG 8x8 DCT-blockiness periodicity & quantization-step baseline along the scan axis.
    // Separate on-grid (x % 8 == 0) vs off-grid (x % 8 != 0) Sobel step energy and noise-floor
    // MAD ratios so periodic 8x8 DCT block edges or coarsely quantized GIF bands never trigger
    // false splice seams, while genuine on-grid cuts exceeding the periodic baseline by >= 4.5 MAD
    // remain detected with full recall.
    let mut grid8_abs: Vec<f64> = Vec::with_capacity((x_hi - x_lo) / 8 + 2);
    let mut non8_abs: Vec<f64> = Vec::with_capacity(x_hi - x_lo + 1);
    let mut grid8_ln_mad: Vec<f64> = Vec::with_capacity((x_hi - x_lo) / 8 + 2);
    for x in x_lo..=x_hi {
        if x % 8 == 0 {
            grid8_abs.push(abs_med[x]);
            grid8_ln_mad.push(ln_mad_ratio_arr[x]);
        } else {
            non8_abs.push(abs_med[x]);
        }
    }
    let has_grid8_stats = grid8_abs.len() >= 3 && non8_abs.len() >= 8;
    let e8_sobel = upper_trimmed_mean(&grid8_abs);
    let e_non8_sobel = upper_trimmed_mean(&non8_abs);
    let sobel_block_ratio = if has_grid8_stats {
        if e_non8_sobel > 1e-9 {
            e8_sobel / e_non8_sobel
        } else if e8_sobel > 1e-9 {
            10.0
        } else {
            1.0
        }
    } else {
        1.0
    };
    let med_grid8_abs = median_f64(&grid8_abs).unwrap_or(0.0);
    let mad_grid8_abs = mad_sigma_f64(&grid8_abs).unwrap_or(0.0);
    let med_grid8_ln_mad = median_f64(&grid8_ln_mad).unwrap_or(0.0);
    let mad_grid8_ln_mad = mad_sigma_f64(&grid8_ln_mad).unwrap_or(0.0);
    let jpeg_axis_blocky =
        has_grid8_stats && (axis_block_ratio >= 1.15 || sobel_block_ratio >= 1.25);
    let jpeg_image_blocky = jpeg_axis_blocky || cross_block_ratio >= 1.20;
    let lossy_grid_artifact_prone = jpeg_image_blocky || coarse_quant_step > 0.0;

    // Per-column high-frequency noise profile for 1-px sharp noise-step impulse gating
    // (distinguishes razor-sharp 1-px noise splices from gradual multi-pixel noise ramps).
    // Floor at `hf_quant_floor` so smooth quantization/saturation transitions to 0 MAD never
    // synthesize a log-singularity delta spike.
    let mut col_hf_mad = vec![0.0_f64; w];
    let mut col_vdiff = Vec::with_capacity(h.saturating_sub(1));
    let hf_floor = hf_quant_floor.max(1e-9);
    for x in 0..w {
        col_vdiff.clear();
        for y in 1..h {
            col_vdiff.push(img[y * w + x] - img[(y - 1) * w + x]);
        }
        col_hf_mad[x] = (mad_sigma_f64(&col_vdiff).unwrap_or(0.0) / SQRT_2).max(hf_floor);
    }
    let mut d_noise = vec![0.0_f64; w];
    let mut d_noise_signed = vec![0.0_f64; w];
    for x in 1..w {
        let ds = det_ln(col_hf_mad[x]) - det_ln(col_hf_mad[x - 1]);
        d_noise_signed[x] = ds;
        d_noise[x] = det_fabs(ds);
    }

    // Step 4: Score every candidate coordinate x with full-height quartile coherence gating
    struct RawSeam {
        coord: usize,
        z_score: f64,
        bg_step_sigma: f64,
        mad_ratio: f64,
        coherence: f64,
        rank_score: f64,
        noise_only: bool,
    }

    let mut raw_seams: Vec<RawSeam> = Vec::new();
    for x in x_lo..=x_hi {
        let z_abs = ((raw_abs_res[x] - med_abs_res) / scale_abs).clamp(0.0, 100.0);
        let z_signed =
            (det_fabs(raw_signed_res[x] - med_signed_res) / scale_signed).clamp(0.0, 100.0);
        let z_sobel = z_abs.max(z_signed);

        let bg_flank = flanking_median(
            &bg_jump,
            x,
            x_lo,
            x_hi + 1,
            strip_w,
            strip_w.saturating_mul(2).saturating_add(4),
        );
        let detrended_jump = det_fabs(bg_jump[x] - bg_flank);
        let bg_level_sigma = if pooled_bg_sigma[x] > 1e-9 {
            (detrended_jump / pooled_bg_sigma[x]).clamp(0.0, 100.0)
        } else if detrended_jump > 1e-4 * panel_range {
            (detrended_jump / (0.01 * panel_range)).clamp(0.0, 100.0)
        } else {
            0.0
        };

        let bg_mad_z = if mad_ratio_arr[x] >= 1.65 {
            ((ln_mad_ratio_arr[x] - med_ln_mad) / scale_ln_mad).clamp(0.0, 100.0)
        } else {
            0.0
        };
        let bg_step_sigma = bg_level_sigma.max(bg_mad_z);

        // 1-pixel/2-pixel impulse sharpness evaluated on RAW Sobel step profiles
        // (`signed_med`, `abs_med`) relative to immediate (±1) and ±2 px neighbors:
        // Require `x` to be a strict local peak (rejecting flanks of wide monotonic gradients),
        // decay sharply by ±2 px, and match the polarity of the strip background jump (rejecting
        // 1-pixel thin black/white box lines where left_med ≈ right_med).
        let peak_signed = det_fabs(signed_med[x]);
        let adj_l_s = det_fabs(signed_med[x - 1]);
        let adj_r_s = det_fabs(signed_med[x + 1]);
        let min_adj_signed = adj_l_s.min(adj_r_s);
        let max_adj_signed = adj_l_s.max(adj_r_s);
        let max_2_signed = det_fabs(signed_med[x - 2]).max(det_fabs(signed_med[x + 2]));

        let peak_abs = abs_med[x];
        let adj_l_a = abs_med[x - 1];
        let adj_r_a = abs_med[x + 1];
        let min_adj_abs = adj_l_a.min(adj_r_a);
        let max_adj_abs = adj_l_a.max(adj_r_a);
        let max_2_abs = abs_med[x - 2].max(abs_med[x + 2]);

        let max_3_signed = if x >= 3 && x + 3 < w {
            det_fabs(signed_med[x - 3]).max(det_fabs(signed_med[x + 3]))
        } else {
            max_2_signed
        };
        let max_3_abs = if x >= 3 && x + 3 < w {
            abs_med[x - 3].max(abs_med[x + 3])
        } else {
            max_2_abs
        };

        let offgrid_jpeg_blur = jpeg_image_blocky && x % 8 != 0;
        let adj_sh_cap = if offgrid_jpeg_blur { 0.65 } else { 0.35 };
        let adj2_sh_cap = if offgrid_jpeg_blur { 0.42 } else { 0.26 };
        let min_adj_cap = if offgrid_jpeg_blur { 0.70 } else { 0.55 };
        let signed_shoulder_ok =
            max_adj_signed <= adj_sh_cap * peak_signed || max_2_signed <= adj2_sh_cap * peak_signed;
        let abs_shoulder_ok =
            max_adj_abs <= adj_sh_cap * peak_abs || max_2_abs <= adj2_sh_cap * peak_abs;
        let signed_sharp = peak_signed > 0.0
            && peak_signed >= max_adj_signed
            && peak_signed >= 2.0 * max_2_signed.max(1e-9)
            && peak_signed >= 2.2 * max_3_signed.max(1e-9)
            && min_adj_signed <= min_adj_cap * peak_signed
            && signed_shoulder_ok;
        let abs_sharp = peak_abs > 0.0
            && peak_abs >= max_adj_abs
            && peak_abs >= 2.0 * max_2_abs.max(1e-9)
            && peak_abs >= 2.2 * max_3_abs.max(1e-9)
            && min_adj_abs <= min_adj_cap * peak_abs
            && abs_shoulder_ok;
        let is_sharp_impulse = signed_sharp || abs_sharp;

        // Razor-sharp 1-px delta-function splice (handles opposite-sign top/bottom blot splices
        // AND vertical illumination gradients where abs_med spikes >= 4x above BOTH immediate
        // neighbors while rejecting partial-width graphic legend/label box outlines via both
        // persistent step2 check AND full-span step distribution uniformity p25/p75!).
        let razor_candidate = peak_abs >= (0.04 * panel_range).max(2.5 * abs_quant_floor)
            && peak_abs >= 3.5 * max_adj_abs.max(1e-9)
            && peak_abs >= 4.0 * max_2_abs.max(1e-9);
        let is_razor_1px_splice = if razor_candidate && x >= 3 && x + 2 < w {
            let mut step2 = Vec::with_capacity(h);
            let mut sobel_abs_col = Vec::with_capacity(h);
            for y in 1..(h - 1) {
                step2.push(det_fabs(img[y * w + x + 2] - img[y * w + x - 3]));
                let d = 0.25 * (img[(y - 1) * w + x] - img[(y - 1) * w + x - 1])
                    + 0.50 * (img[y * w + x] - img[y * w + x - 1])
                    + 0.25 * (img[(y + 1) * w + x] - img[(y + 1) * w + x - 1]);
                sobel_abs_col.push(det_fabs(d));
            }
            let med_step2 = fast_median_finite_buf(&step2, &mut scratch_a).unwrap_or(0.0);
            let p25_abs = percentile_f64(&sobel_abs_col, 25.0).unwrap_or(0.0);
            let p75_abs = percentile_f64(&sobel_abs_col, 75.0).unwrap_or(0.0);
            med_step2 >= 0.45 * peak_abs && p25_abs >= 0.15 * peak_abs && p75_abs <= 5.0 * peak_abs
        } else {
            false
        };

        let signed_bg_delta = bg_jump[x] - bg_flank;
        // True monotonic step seam: signed step matches strip jump polarity, is not a 1-px thin
        // line (detrended_jump >= 0.30 * |signed_med|), AND is not a wide smooth ramp where <18%
        // of the total drop happens at the peak column.
        let step_polarity_ok = (raw_signed_res[x] * signed_bg_delta) > 0.0
            && detrended_jump >= 0.30 * det_fabs(signed_med[x]).max(1e-9)
            && det_fabs(signed_med[x]) >= 0.18 * detrended_jump;

        // Noise-floor splice impulse check: require local peak at `x`, SAME direction as the
        // strip MAD jump (rejects gradual tissue-to-lumen transitions), and homogeneous noise
        // within each flanking strip (so cellular H&E/fluorescence texture never false-fires).
        let peak_dn = d_noise[x];
        let max_adj_dn = d_noise[x - 1].max(d_noise[x + 1]);
        let min_adj_dn = d_noise[x - 1].min(d_noise[x + 1]);
        let max_2_dn = d_noise[x - 2].max(d_noise[x + 2]);
        let dn_same_dir = (d_noise_signed[x] * hf_mad_dir_arr[x]) > 0.0;
        let l0_n = x.saturating_sub(strip_w);
        let r1_n = (x + strip_w).min(w);
        let within_l_med = if l0_n + 1 < x {
            median_f64(&d_noise[(l0_n + 1)..x]).unwrap_or(0.0)
        } else {
            0.0
        };
        let within_r_med = if x + 1 < r1_n {
            median_f64(&d_noise[(x + 1)..r1_n]).unwrap_or(0.0)
        } else {
            0.0
        };
        let strips_homogeneous = peak_dn >= 3.0 * within_l_med.max(within_r_med).max(0.12);
        // True 1-pixel noise-floor splices concentrate the bulk of the strip log-noise jump at
        // the exact cut `x - 1 -> x` with stable plateaus on both flanks, rejecting multi-pixel
        // biological texture ramps (e.g., diatom striae, ruler ticks, or GIF palette transitions).
        let med_col_hf_l = median_f64(&col_hf_mad[l0_n..x]).unwrap_or(hf_floor);
        let med_col_hf_r = median_f64(&col_hf_mad[x..r1_n]).unwrap_or(hf_floor);
        let total_strip_dn = det_fabs(det_ln(med_col_hf_r) - det_ln(med_col_hf_l));
        let left_edge_drift = det_fabs(det_ln(col_hf_mad[x - 1]) - det_ln(med_col_hf_l));
        let right_edge_drift = det_fabs(det_ln(col_hf_mad[x]) - det_ln(med_col_hf_r));
        let noise_step_pure = total_strip_dn > 0.45
            && peak_dn >= 0.68 * total_strip_dn
            && left_edge_drift <= 0.40 * total_strip_dn
            && right_edge_drift <= 0.40 * total_strip_dn;
        let is_sharp_noise_impulse = peak_dn > 0.65
            && dn_same_dir
            && peak_dn >= max_adj_dn
            && peak_dn >= 2.0 * max_2_dn.max(1e-9)
            && min_adj_dn <= 0.50 * peak_dn
            && strips_homogeneous
            && noise_step_pure;

        // Full-height quartile coherence (requires discontinuity across >= 3/4 of lane height)
        let mut q_signed_agree = 0usize;
        let mut q_abs_agree = 0usize;
        let expected_sign = if raw_signed_res[x] >= 0.0 { 1.0 } else { -1.0 };

        for q in 0..4 {
            let mut fq_s = Vec::with_capacity(2 * flank);
            let mut fq_a = Vec::with_capacity(2 * flank);
            let ls = x.saturating_sub(flank).max(1);
            let le = x.saturating_sub(1);
            for cx in ls..le.max(ls) {
                fq_s.push(q_signed_med[cx][q]);
                fq_a.push(q_abs_med[cx][q]);
            }
            let rs = (x + 2).min(w);
            let re = (x + flank + 1).min(w);
            for cx in rs..re.max(rs) {
                fq_s.push(q_signed_med[cx][q]);
                fq_a.push(q_abs_med[cx][q]);
            }
            let base_s = median_f64(&fq_s).unwrap_or(0.0);
            let base_a = median_f64(&fq_a).unwrap_or(0.0);

            let qs_res = q_signed_med[x][q] - base_s;
            if qs_res * expected_sign > 2.0 * scale_signed {
                q_signed_agree += 1;
            }
            let qa_res = q_abs_med[x][q] - base_a;
            if qa_res > 2.0 * scale_abs {
                q_abs_agree += 1;
            }
        }

        // Also check row-wise sign consistency for subtle background-level steps
        let row_sign_coh = if det_fabs(raw_signed_res[x]) > 2.0 * scale_signed {
            let mut agree = 0usize;
            for y in 1..(h - 1) {
                let d = 0.25 * (img[(y - 1) * w + x] - img[(y - 1) * w + x - 1])
                    + 0.50 * (img[y * w + x] - img[y * w + x - 1])
                    + 0.25 * (img[(y + 1) * w + x] - img[(y + 1) * w + x - 1]);
                let adj = d - flank_signed_series[x];
                if adj * expected_sign > 0.0 {
                    agree += 1;
                }
            }
            (agree as f64) / (n_rows as f64)
        } else {
            0.0
        };

        let q_coh = ((q_signed_agree.max(q_abs_agree) as f64) / 4.0).max(q_mad_ratio_ok[x]);
        // For signed steps, require both quartile persistence and directional row agreement
        let coherence = if q_signed_agree >= 3 && row_sign_coh >= 0.55 {
            ((q_signed_agree as f64) / 4.0).max(row_sign_coh)
        } else {
            q_coh
        };

        if coherence < params.min_coherence {
            continue;
        }

        // Guard against quantized flat-background columns where scale_abs collapses to 1e-6 * range
        let step_mag = raw_abs_res[x].max(det_fabs(raw_signed_res[x]));
        let has_physical_step = step_mag >= (0.02 * panel_range).max(abs_quant_floor);
        let has_physical_bg = detrended_jump >= (0.02 * panel_range).max(abs_quant_floor);
        let has_physical_noise_step = hf_mad_diff_arr[x]
            >= (0.015 * panel_range).max(abs_quant_floor)
            && hf_mad_max_arr[x] >= (0.02 * panel_range).max(2.0 * abs_quant_floor);

        let effective_bg_ok = bg_step_sigma >= params.min_bg_step_sigma
            || (row_step_sigma_arr[x] >= params.min_bg_step_sigma * 1.35
                && has_physical_bg
                && detrended_jump >= 0.06 * panel_range);

        let mut sobel_triggered = (is_sharp_impulse
            && step_polarity_ok
            && has_physical_step
            && has_physical_bg
            && z_sobel >= params.min_z_score
            && effective_bg_ok)
            || (is_razor_1px_splice && z_sobel >= params.min_z_score * 1.5 && q_abs_agree >= 3);
        let mut bg_triggered = is_sharp_impulse
            && step_polarity_ok
            && has_physical_step
            && has_physical_bg
            && bg_level_sigma >= params.min_bg_step_sigma * 2.0
            && z_sobel >= params.min_z_score * 0.65;
        let mut mad_noise_triggered = is_sharp_noise_impulse
            && membrane_flat_arr[x]
            && has_physical_noise_step
            && mad_ratio_arr[x] >= 1.75
            && bg_mad_z >= params.min_z_score
            && q_mad_ratio_ok[x] >= params.min_coherence;

        // JPEG 8x8 DCT-blockiness & coarse GIF quantization grid guard:
        // When an image exhibits strong 8x8 blockiness (or quantized banding) and a candidate
        // seam lands on an 8-pixel macroblock boundary (`x % 8 == 0`), require both non-periodic
        // step amplitude and flanking noise-floor discontinuity to exceed the periodic 8-pixel
        // baseline by >= 4.5 MAD before flagging a splice.
        if (sobel_triggered || bg_triggered || mad_noise_triggered)
            && x % 8 == 0
            && lossy_grid_artifact_prone
            && has_grid8_stats
        {
            let periodic_step_base = med_grid8_abs.max(e8_sobel);
            let periodic_step_scale = mad_grid8_abs
                .max(0.25 * periodic_step_base)
                .max(1e-6 * panel_range);
            let periodic_step_z = (abs_med[x] - periodic_step_base) / periodic_step_scale;
            let periodic_step_ok = periodic_step_z >= 4.5
                && abs_med[x] >= 2.2 * periodic_step_base.max(1e-6 * panel_range);
            if !periodic_step_ok {
                sobel_triggered = false;
                bg_triggered = false;
            }
            if mad_noise_triggered {
                let periodic_mad_scale = mad_grid8_ln_mad.max(0.12);
                let periodic_mad_z = (ln_mad_ratio_arr[x] - med_grid8_ln_mad) / periodic_mad_scale;
                if periodic_mad_z < 4.5 {
                    mad_noise_triggered = false;
                }
            }
        }

        // Exact 1-pixel axis-aligned straightness gate for intensity-step seams:
        // Genuine digital blot splices sit on one exact pixel boundary across all 4 quartiles
        // (even after JPEG Q=50..85 compression), whereas curved natural structures (tree rings,
        // diatoms) or slightly tilted photographic edges (rulers) drift ±1..4 px across quartiles.
        if sobel_triggered || bg_triggered {
            let win_q_lo = x.saturating_sub(4).max(1);
            let win_q_hi = (x + 4).min(w - 1);
            let offgrid_jpeg = jpeg_image_blocky && x % 8 != 0;
            let q_peak_tol = if offgrid_jpeg { 0.85 } else { 0.98 };
            let mut q_exact_peaks = 0usize;
            for q in 0..4 {
                let mut q_max = 0.0_f64;
                for col in q_abs_med.iter().take(win_q_hi + 1).skip(win_q_lo) {
                    if col[q] > q_max {
                        q_max = col[q];
                    }
                }
                if q_max > 0.0 && q_abs_med[x][q] >= q_peak_tol * q_max {
                    q_exact_peaks += 1;
                }
            }

            let win_r_lo = x.saturating_sub(3).max(1);
            let win_r_hi = (x + 3).min(w - 1);
            let mut exact_rows = 0usize;
            let mut active_rows = 0usize;
            for y in 1..(h - 1) {
                let r_prev = (y - 1) * w;
                let r_cur = y * w;
                let r_next = (y + 1) * w;
                let mut local_max = 0.0_f64;
                let mut at_x = 0.0_f64;
                for c in win_r_lo..=win_r_hi {
                    let d = det_fabs(
                        0.25 * (img[r_prev + c] - img[r_prev + c - 1])
                            + 0.50 * (img[r_cur + c] - img[r_cur + c - 1])
                            + 0.25 * (img[r_next + c] - img[r_next + c - 1]),
                    );
                    if d > local_max {
                        local_max = d;
                    }
                    if c == x {
                        at_x = d;
                    }
                }
                if local_max > 1e-9 {
                    active_rows += 1;
                    if at_x >= local_max - 1e-9 {
                        exact_rows += 1;
                    }
                }
            }
            let row_exact_frac = if active_rows > 0 {
                (exact_rows as f64) / (active_rows as f64)
            } else {
                0.0
            };
            let min_row_frac_4q = if offgrid_jpeg { 0.30 } else { 0.45 };
            let straight_1px_seam = (q_exact_peaks == 4 && row_exact_frac >= min_row_frac_4q)
                || (q_exact_peaks >= 3 && row_exact_frac >= 0.68);
            if !straight_1px_seam {
                sobel_triggered = false;
                bg_triggered = false;
            }
        }

        if sobel_triggered || bg_triggered || mad_noise_triggered {
            let noise_only = mad_noise_triggered && !sobel_triggered && !bg_triggered;
            let effective_z = if mad_noise_triggered && z_sobel < bg_mad_z {
                z_sobel.max(bg_mad_z)
            } else {
                z_sobel
            };
            // Prefer exact sharp Sobel step peak during 1D NMS
            let rank_score =
                effective_z + 2.5 * bg_step_sigma + 0.5 * (flank_abs_series[x] > 0.0) as u8 as f64;
            raw_seams.push(RawSeam {
                coord: x,
                z_score: effective_z,
                bg_step_sigma,
                mad_ratio: mad_ratio_arr[x],
                coherence,
                rank_score,
                noise_only,
            });
        }
    }

    // Step 5: 1D Non-Maximum Suppression within ±nms_radius_px
    raw_seams.sort_by(|a, b| {
        b.rank_score
            .total_cmp(&a.rank_score)
            .then_with(|| a.coord.cmp(&b.coord))
    });

    let mut kept: Vec<SpliceSeamFinding> = Vec::new();
    let mut kept_coords: Vec<usize> = Vec::new();
    let nms_r = params.nms_radius_px.max(1);

    for s in raw_seams {
        if kept_coords.iter().any(|&c| c.abs_diff(s.coord) <= nms_r) {
            continue;
        }
        kept_coords.push(s.coord);

        let z_norm = ((s.z_score / (params.min_z_score * 2.0)).clamp(0.0, 1.0)) * 0.55;
        let bg_norm = ((s.bg_step_sigma / (params.min_bg_step_sigma * 2.5)).clamp(0.0, 1.0)) * 0.30;
        let coh_norm = s.coherence.clamp(0.0, 1.0) * 0.15;
        let confidence = (z_norm + bg_norm + coh_norm).clamp(0.0, 1.0);

        let mut severity = if s.z_score >= params.min_z_score * 2.0
            || s.bg_step_sigma >= params.min_bg_step_sigma * 2.5
        {
            MatchSeverity::Critical
        } else if s.z_score >= params.min_z_score * 1.3
            || s.bg_step_sigma >= params.min_bg_step_sigma * 1.5
        {
            MatchSeverity::High
        } else {
            MatchSeverity::Medium
        };
        if s.noise_only && severity == MatchSeverity::Critical {
            severity = MatchSeverity::High;
        }

        let bbox = match orientation {
            SeamOrientation::Vertical => BBox2D::new(s.coord, 0, 1, h),
            SeamOrientation::Horizontal => BBox2D::new(0, s.coord, h, 1),
        };

        kept.push(SpliceSeamFinding {
            panel_id: panel_id.to_string(),
            orientation,
            coordinate: s.coord,
            z_score: canonical_f64(s.z_score),
            bg_step_sigma: canonical_f64(s.bg_step_sigma),
            mad_ratio: canonical_f64(s.mad_ratio),
            coherence: canonical_f64(s.coherence),
            confidence: canonical_f64(confidence),
            severity,
            bbox,
        });
    }

    kept
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dct_dihedral_symmetries_exact_identity() {
        let hasher = DctHasher::new();
        let mut tile = vec![0.0_f64; DCT_N * DCT_N];
        for y in 0..DCT_N {
            for x in 0..DCT_N {
                let xf = x as f64;
                let yf = y as f64;
                tile[y * DCT_N + x] = 50.0
                    + 25.0 * det_cos(0.17 * xf + 0.31 * yf)
                    + 18.0 * det_cos(0.43 * xf - 0.19 * yf)
                    + 0.7 * xf
                    - 0.4 * yf
                    + if x > 10 && x < 22 && y > 5 && y < 17 {
                        35.0
                    } else {
                        0.0
                    };
            }
        }
        let derived = hasher.compute_dihedral_phashes(&tile);
        for op in DihedralTransform::ALL {
            let (transformed, tw, th) = apply_dihedral_transform(&tile, DCT_N, DCT_N, op).unwrap();
            assert_eq!((tw, th), (DCT_N, DCT_N));
            let direct = hasher.compute_dihedral_phashes(&transformed)[0];
            assert_eq!(
                derived[op.code() as usize],
                direct,
                "DCT dihedral shortcut must exactly match direct DCT for {:?}",
                op
            );
        }
    }

    #[test]
    fn test_forward_inverse_point_roundtrip_all_dihedrals() {
        for op in DihedralTransform::ALL {
            let (tx, ty) = tile_pair_translation(17, 29, 63, 41, 32, op);
            for y in 17..49 {
                for x in 29..61 {
                    let (u, v) = forward_point(x, y, op, tx, ty);
                    let (rx, ry) = inverse_point(u, v, op, tx, ty);
                    assert_eq!((rx, ry), (x, y), "roundtrip failed for {:?}", op);
                }
            }
        }
    }

    fn make_textured_test_panel(w: usize, h: usize, seed: u32) -> Vec<f64> {
        let mut st = seed;
        let mut next = || -> u32 {
            st = st.wrapping_mul(1664525).wrapping_add(1013904223);
            st
        };
        let mut blobs = Vec::with_capacity(24);
        for _ in 0..24 {
            let cx = 6 + ((next() as usize) % w.saturating_sub(12).max(1)) as i32;
            let cy = 6 + ((next() as usize) % h.saturating_sub(12).max(1)) as i32;
            let r = 5 + ((next() as usize) % 8) as i32;
            let amp = 5 + ((next() as usize) % 9) as i32;
            blobs.push((cx, cy, r * r, amp));
        }
        let mut img = vec![0.0_f64; w * h];
        for y in 0..h {
            for x in 0..w {
                let n = (((next() >> 24) & 15) as i32) - 8;
                let mut val = 40 + n;
                for &(cx, cy, r2, amp) in &blobs {
                    let dx = x as i32 - cx;
                    let dy = y as i32 - cy;
                    let d2 = dx * dx + dy * dy;
                    if d2 < r2 {
                        val += ((r2 - d2) * amp) / 4;
                    }
                }
                img[y * w + x] = val as f64;
            }
        }
        img
    }

    #[test]
    fn test_lut_inverted_duplicate_detected() {
        let (w, h) = (64, 64);
        let src = make_textured_test_panel(w, h, 31337);
        let max_v = src.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let inv: Vec<f64> = src.iter().map(|&v| max_v - v).collect();
        let panels = vec![
            ManuscriptPanelInput::new("orig", w, h, src).with_splice_check(false),
            ManuscriptPanelInput::new("lut_inv", w, h, inv).with_splice_check(false),
        ];
        let params = ManuscriptScanParams {
            tile_sizes: vec![24],
            detect_splice_seams: false,
            ..ManuscriptScanParams::default()
        };
        let report = scan_manuscript_panels(&panels, &params).unwrap();
        assert!(
            !report.summary.clean && !report.matches.is_empty(),
            "LUT-inverted duplicate must be detected"
        );
        assert!(
            report.matches[0].ncc < -0.95,
            "expected negative NCC near -1.0, got {}",
            report.matches[0].ncc
        );
    }

    #[test]
    fn test_resized_duplicates_0_8x_1_1x_1_25x_detected() {
        let (w, h) = (64, 64);
        let src = make_textured_test_panel(w, h, 42424);
        for &(scale, tag) in &[(0.80_f64, "x0_8"), (1.10_f64, "x1_1"), (1.25_f64, "x1_25")] {
            let rw = ((w as f64) * scale + 0.5) as usize;
            let rh = ((h as f64) * scale + 0.5) as usize;
            let mut resized = vec![0.0_f64; rw * rh];
            resample_region_bilinear(&src, w, 0, 0, w, h, rw, rh, &mut resized);
            let panels = vec![
                ManuscriptPanelInput::new("base", w, h, src.clone()).with_splice_check(false),
                ManuscriptPanelInput::new(tag, rw, rh, resized).with_splice_check(false),
            ];
            let params = ManuscriptScanParams {
                tile_sizes: vec![24],
                detect_splice_seams: false,
                ..ManuscriptScanParams::default()
            };
            let report = scan_manuscript_panels(&panels, &params).unwrap();
            assert!(
                !report.summary.clean && !report.matches.is_empty(),
                "resized duplicate {tag} ({rw}x{rh}) must not be missed as clean"
            );
        }
    }

    #[test]
    fn test_gradual_12px_noise_ramp_never_critical_splice() {
        let (w, h) = (96usize, 96usize);
        let mut ramp = vec![0.0_f64; w * h];
        let mut st: u32 = 4242;
        let next = |s: &mut u32| -> u32 {
            *s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            *s
        };
        for y in 0..h {
            for x in 0..w {
                let u = ((next(&mut st) >> 16) as f64) / 65536.0 - 0.5;
                let t = ((x as f64 - 42.0) / 12.0).clamp(0.0, 1.0);
                let sigma = 1.0 + 7.0 * t;
                ramp[y * w + x] = 200.0 + u * sigma * 3.464;
            }
        }
        let seams =
            detect_blot_splice_seams(&ramp, w, h, "gradual_ramp", &SpliceSeamParams::default())
                .unwrap();
        assert!(
            seams.iter().all(|s| s.severity != MatchSeverity::Critical),
            "gradual 12-px noise ramp must NEVER be flagged as Critical: {:?}",
            seams
        );
        assert!(
            seams.is_empty(),
            "gradual 12-px noise ramp should produce 0 false splice seams, got {:?}",
            seams
        );
    }

    #[test]
    fn test_scan_provenance_binds_parameters() {
        let (w, h) = (48, 48);
        let p = make_textured_test_panel(w, h, 7777);
        let panels = vec![ManuscriptPanelInput::new("p0", w, h, p).with_splice_check(false)];
        let p1 = ManuscriptScanParams {
            tile_sizes: vec![24],
            detect_splice_seams: false,
            min_ncc: 0.90,
            ..ManuscriptScanParams::default()
        };
        let p2 = ManuscriptScanParams {
            min_ncc: 0.93,
            ..p1.clone()
        };
        let r1 = scan_manuscript_panels(&panels, &p1).unwrap();
        let r2 = scan_manuscript_panels(&panels, &p2).unwrap();
        assert_ne!(
            r1.provenance_sha256, r2.provenance_sha256,
            "provenance hash must change when scan parameters change"
        );
    }

    fn make_synthetic_blot_panel(w: usize, h: usize, bg: f64, sigma: f64, seed: u32) -> Vec<f64> {
        let mut st = seed;
        let mut next_u = || -> f64 {
            // Irwin-Hall approximate N(0, 1) using deterministic LCG (0-bit portable)
            let mut acc = 0.0;
            for _ in 0..12 {
                st = st.wrapping_mul(1664525).wrapping_add(1013904223);
                acc += ((st >> 8) as f64) / 16_777_216.0;
            }
            acc - 6.0
        };
        let mut img = vec![0.0_f64; w * h];
        for y in 0..h {
            let yf = y as f64;
            for x in 0..w {
                let xf = x as f64;
                let mut v = bg + sigma * next_u();
                for lane in 0..5 {
                    let cx = ((lane as f64) + 0.5) * (w as f64) / 5.0;
                    let dx = xf - cx;
                    for &(by_frac, amp) in &[(0.30_f64, 85.0), (0.65_f64, 65.0)] {
                        let dy = yf - by_frac * (h as f64);
                        let e = (dx * dx) / (2.0 * 9.0 * 9.0) + (dy * dy) / (2.0 * 4.5 * 4.5);
                        if e < 12.0 {
                            v -= amp * crate::math::det_exp(-e);
                        }
                    }
                }
                img[y * w + x] = v.clamp(0.0, 255.0);
            }
        }
        img
    }

    /// Deterministic pure-Rust 8x8 Type-II DCT + Annex-K luminance quantization + IDCT simulator
    /// reproducing genuine JPEG 8x8 macroblock boundary steps without external crates.
    fn simulate_jpeg_8x8_quantize(img: &[f64], w: usize, h: usize, quality: u32) -> Vec<f64> {
        const Q50: [[f64; 8]; 8] = [
            [16.0, 11.0, 10.0, 16.0, 24.0, 40.0, 51.0, 61.0],
            [12.0, 12.0, 14.0, 19.0, 26.0, 58.0, 60.0, 55.0],
            [14.0, 13.0, 16.0, 24.0, 40.0, 57.0, 69.0, 56.0],
            [14.0, 17.0, 22.0, 29.0, 51.0, 87.0, 80.0, 62.0],
            [18.0, 22.0, 37.0, 56.0, 68.0, 109.0, 103.0, 77.0],
            [24.0, 35.0, 55.0, 64.0, 81.0, 104.0, 113.0, 92.0],
            [49.0, 64.0, 78.0, 87.0, 103.0, 121.0, 120.0, 101.0],
            [72.0, 92.0, 95.0, 98.0, 112.0, 100.0, 103.0, 99.0],
        ];
        let q = quality.clamp(1, 100) as f64;
        let scale = if q < 50.0 {
            5000.0 / q
        } else {
            200.0 - 2.0 * q
        };
        let mut qtab = [[1.0_f64; 8]; 8];
        for v in 0..8 {
            for u in 0..8 {
                let s = det_floor((Q50[v][u] * scale + 50.0) / 100.0).clamp(1.0, 255.0);
                qtab[v][u] = s;
            }
        }
        let mut cos_tab = [[0.0_f64; 8]; 8];
        for (k, row) in cos_tab.iter_mut().enumerate() {
            for (n, slot) in row.iter_mut().enumerate() {
                *slot = det_cos(((2 * n + 1) * k) as f64 * PI / 16.0);
            }
        }
        let alpha = |k: usize| if k == 0 { 1.0 / SQRT_2 } else { 1.0 };

        let mut out = vec![0.0_f64; w * h];
        let mut block = [[0.0_f64; 8]; 8];
        let mut coeff = [[0.0_f64; 8]; 8];
        let mut tmp = [[0.0_f64; 8]; 8];

        let mut by = 0usize;
        while by < h {
            let mut bx = 0usize;
            while bx < w {
                for (dy, row) in block.iter_mut().enumerate() {
                    let sy = (by + dy).min(h - 1);
                    for (dx, slot) in row.iter_mut().enumerate() {
                        let sx = (bx + dx).min(w - 1);
                        *slot = img[sy * w + sx] - 128.0;
                    }
                }
                // Forward 2D DCT (separable)
                for y in 0..8 {
                    for u in 0..8 {
                        let mut s = 0.0;
                        for x in 0..8 {
                            s += block[y][x] * cos_tab[u][x];
                        }
                        tmp[y][u] = 0.5 * alpha(u) * s;
                    }
                }
                for v in 0..8 {
                    for u in 0..8 {
                        let mut s = 0.0;
                        for y in 0..8 {
                            s += tmp[y][u] * cos_tab[v][y];
                        }
                        let c = 0.5 * alpha(v) * s;
                        let qv = qtab[v][u];
                        coeff[v][u] = det_floor(c / qv + 0.5) * qv;
                    }
                }
                // Inverse 2D DCT (separable)
                for v in 0..8 {
                    for x in 0..8 {
                        let mut s = 0.0;
                        for u in 0..8 {
                            s += alpha(u) * coeff[v][u] * cos_tab[u][x];
                        }
                        tmp[v][x] = 0.5 * s;
                    }
                }
                #[allow(clippy::needless_range_loop)]
                for dy in 0..8 {
                    let sy = by + dy;
                    if sy >= h {
                        continue;
                    }
                    for dx in 0..8 {
                        let sx = bx + dx;
                        if sx >= w {
                            continue;
                        }
                        let mut s = 0.0;
                        for v in 0..8 {
                            s += alpha(v) * tmp[v][dx] * cos_tab[v][dy];
                        }
                        out[sy * w + sx] = det_floor((s * 0.5 + 128.0).clamp(0.0, 255.0) + 0.5);
                    }
                }
                bx += 8;
            }
            by += 8;
        }
        out
    }

    #[test]
    fn test_jpeg_8x8_blocky_clean_blots_and_quantized_gif_zero_fp() {
        let (w, h) = (160usize, 128usize);
        let clean = make_synthetic_blot_panel(w, h, 205.0, 4.0, 8101);
        // Also build a clean blot with a steep smooth illumination gradient (maximizes 8x8 DCT steps)
        let mut grad = clean.clone();
        for y in 0..h {
            for x in 0..w {
                grad[y * w + x] = (grad[y * w + x] + 0.35 * (x as f64) - 0.25 * (y as f64) - 20.0)
                    .clamp(0.0, 255.0);
            }
        }

        let (rx_clean, ry_clean) = compute_jpeg_8x8_blockiness_ratios(&clean, w, h);
        assert!(
            rx_clean < 1.15 && ry_clean < 1.15,
            "uncompressed clean blot should have ~1.0 8x8 ratio, got ({rx_clean:.3}, {ry_clean:.3})"
        );

        for &q in &[30u32, 50, 70] {
            for (tag, src) in [("flat", &clean), ("grad", &grad)] {
                let jpg = simulate_jpeg_8x8_quantize(src, w, h, q);
                let (rx, ry) = compute_jpeg_8x8_blockiness_ratios(&jpg, w, h);
                assert!(
                    rx > 1.25 && ry > 1.25,
                    "JPEG Q={q} {tag} blot must show measurable 8x8 blockiness > 1.25, got ({rx:.3}, {ry:.3})"
                );
                let seams = detect_blot_splice_seams(
                    &jpg,
                    w,
                    h,
                    &format!("clean_{tag}_q{q}"),
                    &SpliceSeamParams::default(),
                )
                .unwrap();
                assert!(
                    seams.is_empty(),
                    "clean JPEG Q={q} {tag} blot with 8x8 blockiness must produce 0 FP seams, got {:?}",
                    seams
                );
            }
        }

        // Coarsely quantized GIF-like 16-level palette blot -> 0 FP seams
        let gif16: Vec<f64> = grad
            .iter()
            .map(|&v| (det_floor(v / 16.0 + 0.5) * 16.0).clamp(0.0, 255.0))
            .collect();
        let gif_seams =
            detect_blot_splice_seams(&gif16, w, h, "clean_gif16", &SpliceSeamParams::default())
                .unwrap();
        assert!(
            gif_seams.is_empty(),
            "coarsely quantized GIF-like clean blot must produce 0 FP seams, got {:?}",
            gif_seams
        );
    }

    #[test]
    fn test_genuine_spliced_blots_offgrid_ongrid_and_jpeg_compressed() {
        let (w, h) = (160usize, 128usize);
        let left = make_synthetic_blot_panel(w, h, 198.0, 3.5, 8201);
        let right = make_synthetic_blot_panel(w, h, 216.0, 3.5, 8202);

        // 1. Vertical splices: off-grid (x = 82) & on-grid (x = 80), lossless + JPEG Q=70 & Q=50
        for &(x_cut, tag) in &[(82usize, "offgrid_82"), (80usize, "ongrid_80")] {
            let mut v_spliced = vec![0.0_f64; w * h];
            for y in 0..h {
                for x in 0..w {
                    v_spliced[y * w + x] = if x < x_cut {
                        left[y * w + x]
                    } else {
                        right[y * w + x]
                    };
                }
            }
            for &(q_opt, q_tag) in &[
                (None, "lossless"),
                (Some(70u32), "q70"),
                (Some(50u32), "q50"),
            ] {
                let img = match q_opt {
                    Some(q) => simulate_jpeg_8x8_quantize(&v_spliced, w, h, q),
                    None => v_spliced.clone(),
                };
                let seams = detect_blot_splice_seams(
                    &img,
                    w,
                    h,
                    &format!("v_{tag}_{q_tag}"),
                    &SpliceSeamParams::default(),
                )
                .unwrap();
                assert!(
                    seams.iter().any(|s| s.orientation == SeamOrientation::Vertical
                        && s.coordinate.abs_diff(x_cut) <= 1),
                    "genuine vertical blot splice ({tag}, {q_tag}) at x={x_cut} must be detected, got {:?}",
                    seams
                );
            }
        }

        // 2. Horizontal on-grid (y = 64) splice under JPEG Q=70
        let y_cut = 64usize;
        let mut h_spliced = vec![0.0_f64; w * h];
        for y in 0..h {
            for x in 0..w {
                h_spliced[y * w + x] = if y < y_cut {
                    left[y * w + x]
                } else {
                    right[y * w + x]
                };
            }
        }
        let h_q70 = simulate_jpeg_8x8_quantize(&h_spliced, w, h, 70);
        let h_seams = detect_blot_splice_seams(
            &h_q70,
            w,
            h,
            "h_ongrid_64_q70",
            &SpliceSeamParams::default(),
        )
        .unwrap();
        assert!(
            h_seams
                .iter()
                .any(|s| s.orientation == SeamOrientation::Horizontal
                    && s.coordinate.abs_diff(y_cut) <= 1),
            "genuine on-grid horizontal JPEG Q=70 blot splice at y={y_cut} must be detected, got {:?}",
            h_seams
        );

        // 3. On-grid matched-mean noise-floor MAD splice at x = 80
        let quiet = make_synthetic_blot_panel(w, h, 200.0, 2.0, 8205);
        let noisy = make_synthetic_blot_panel(w, h, 200.0, 8.5, 8206);
        let mut mad_spliced = vec![0.0_f64; w * h];
        for y in 0..h {
            for x in 0..w {
                mad_spliced[y * w + x] = if x < 80 {
                    quiet[y * w + x]
                } else {
                    noisy[y * w + x]
                };
            }
        }
        let mad_seams = detect_blot_splice_seams(
            &mad_spliced,
            w,
            h,
            "mad_ongrid_80",
            &SpliceSeamParams::default(),
        )
        .unwrap();
        assert!(
            mad_seams
                .iter()
                .any(|s| s.orientation == SeamOrientation::Vertical
                    && s.coordinate.abs_diff(80) <= 1),
            "genuine on-grid noise-floor MAD splice at x=80 must be detected, got {:?}",
            mad_seams
        );
    }

    #[test]
    fn test_curved_striations_and_periodic_ruler_zero_fp() {
        // 1. Curved vertical tree-ring-like striations must produce 0 false splice seams
        let (w, h) = (320usize, 160usize);
        let mut rings = vec![0.0_f64; w * h];
        for y in 0..h {
            let yn = ((y as f64) / (h as f64) - 0.5) * 2.0;
            let curve = 4.5 * yn * yn; // gentle 4.5-px ring curvature across height
            for x in 0..w {
                let phase = ((x as f64) + curve) % 28.0;
                // Sawtooth earlywood/latewood annual ring transition
                rings[y * w + x] = 60.0 + (phase / 28.0) * 65.0;
            }
        }
        let ring_seams =
            detect_blot_splice_seams(&rings, w, h, "curved_rings", &SpliceSeamParams::default())
                .unwrap();
        assert!(
            ring_seams.is_empty(),
            "curved natural striations must produce 0 false splice seams, got {:?}",
            ring_seams
        );

        // 2. Periodic 1D ruler tick patch must be flagged by periodic-pattern detector,
        //    whereas natural textured panels must not.
        let (rw, rh) = (56usize, 48usize);
        let mut ruler = vec![170.0_f64; rw * rh];
        for y in 0..rh {
            for x in 0..rw {
                let tick = (x % 6 == 0 && y >= 14) || (x % 30 == 0 && y >= 4);
                ruler[y * rw + x] = if tick { 55.0 } else { 172.0 };
            }
        }
        assert!(
            patch_is_periodic_1d_pattern(&ruler, rw, rh),
            "periodic millimeter ruler patch must be recognized as a 1D periodic pattern"
        );
        let bio = make_textured_test_panel(rw, rh, 9911);
        assert!(
            !patch_is_periodic_1d_pattern(&bio, rw, rh),
            "natural textured biological patch must NOT be flagged as a 1D periodic pattern"
        );
    }
}
