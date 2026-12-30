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
    det_cos, det_fabs, det_floor, det_ln, det_sqrt, mad_sigma_f64, median_f64, NeumaierSum, PI,
    SQRT_2,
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

/// Zero-allocation coarse NCC on 2×2 box-averaged pixels for fast sub-stride search.
#[allow(clippy::too_many_arguments)]
fn compute_coarse_square_ncc(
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
    let cs = s / 2;
    if cs < 4 {
        return compute_square_ncc(panel_a, wa, panel_b, wb, xa, ya, s, op, tx, ty);
    }
    let n = (cs * cs) as f64;
    let mut sa = NeumaierSum::new();
    let mut sb = NeumaierSum::new();

    for cy in 0..cs {
        let y0 = ya + 2 * cy;
        let y1 = y0 + 1;
        let r0 = y0 * wa;
        let r1 = y1 * wa;
        for cx in 0..cs {
            let x0 = xa + 2 * cx;
            let x1 = x0 + 1;
            let va =
                0.25 * (panel_a[r0 + x0] + panel_a[r0 + x1] + panel_a[r1 + x0] + panel_a[r1 + x1]);
            let (u00, v00) = forward_point(x0 as i64, y0 as i64, op, tx, ty);
            let (u10, v10) = forward_point(x1 as i64, y0 as i64, op, tx, ty);
            let (u01, v01) = forward_point(x0 as i64, y1 as i64, op, tx, ty);
            let (u11, v11) = forward_point(x1 as i64, y1 as i64, op, tx, ty);
            let vb = 0.25
                * (panel_b[(v00 as usize) * wb + (u00 as usize)]
                    + panel_b[(v10 as usize) * wb + (u10 as usize)]
                    + panel_b[(v01 as usize) * wb + (u01 as usize)]
                    + panel_b[(v11 as usize) * wb + (u11 as usize)]);
            sa.add(va);
            sb.add(vb);
        }
    }
    let ma = sa.total() / n;
    let mb = sb.total() / n;
    let mut num = NeumaierSum::new();
    let mut da2 = NeumaierSum::new();
    let mut db2 = NeumaierSum::new();
    for cy in 0..cs {
        let y0 = ya + 2 * cy;
        let y1 = y0 + 1;
        let r0 = y0 * wa;
        let r1 = y1 * wa;
        for cx in 0..cs {
            let x0 = xa + 2 * cx;
            let x1 = x0 + 1;
            let va = 0.25
                * (panel_a[r0 + x0] + panel_a[r0 + x1] + panel_a[r1 + x0] + panel_a[r1 + x1])
                - ma;
            let (u00, v00) = forward_point(x0 as i64, y0 as i64, op, tx, ty);
            let (u10, v10) = forward_point(x1 as i64, y0 as i64, op, tx, ty);
            let (u01, v01) = forward_point(x0 as i64, y1 as i64, op, tx, ty);
            let (u11, v11) = forward_point(x1 as i64, y1 as i64, op, tx, ty);
            let vb = 0.25
                * (panel_b[(v00 as usize) * wb + (u00 as usize)]
                    + panel_b[(v10 as usize) * wb + (u10 as usize)]
                    + panel_b[(v01 as usize) * wb + (u01 as usize)]
                    + panel_b[(v11 as usize) * wb + (u11 as usize)])
                - mb;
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

// ---------------------------------------------------------------------------
// Exact 2D-DCT pHash + 8-Dihedral dHash Engine
// ---------------------------------------------------------------------------

const DCT_N: usize = 32;
const DCT_K: usize = 8;
const PHASH_MASK: u64 = 0x7FFF_FFFF_FFFF_FFFF;

#[inline]
fn corr_passes_thresholds(corr: &RegionCorrelation, params: &ManuscriptScanParams) -> bool {
    let sign = if corr.ncc < 0.0 { -1.0 } else { 1.0 };
    (sign * corr.ncc) >= params.min_ncc
        && (sign * corr.detrended_ncc) >= params.min_detrended_ncc
        && (sign * corr.high_pass_ncc) >= params.min_high_pass_ncc
        && corr.hp_sign_concordance >= 0.65
        && corr.std_a >= params.min_tile_std
        && corr.std_b >= params.min_tile_std
        && corr.detrended_ratio_a >= params.min_texture_ratio
        && corr.detrended_ratio_b >= params.min_texture_ratio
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

/// Extract 4 balanced 12-bit bands (4,096 buckets each) over low-frequency DCT bits `0..24`:
/// - Band 0: bits `0..12`
/// - Band 1: bits `12..24`
/// - Band 2: even bits `0, 2, ..., 22`
/// - Band 3: odd bits `1, 3, ..., 23`
#[inline]
fn extract_low24_bands_12(phash: u64) -> [usize; 4] {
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
    [b0, b1, b2, b3]
}

/// Extract 4 high-selectivity 16-bit bands (65,536 buckets each) over DCT bits `0..32`
/// for very large tile indices (> 6,000 tiles), preventing bucket saturation.
#[inline]
fn extract_low24_bands_16(phash: u64) -> [usize; 4] {
    let b0 = (phash & 0xFFFF) as usize;
    let b1 = ((phash >> 8) & 0xFFFF) as usize;
    let b2 = (((phash & 0x00FF) | ((phash >> 8) & 0xFF00)) & 0xFFFF) as usize;
    let mut b3 = 0usize;
    for k in 0..16 {
        if ((phash >> (k * 2)) & 1) != 0 {
            b3 |= 1 << k;
        }
    }
    [b0, b1, b2, b3]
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
    input: &'a ManuscriptPanelInput,
    pixels: Vec<f64>,
    hp_pixels: Vec<f64>,
    width: usize,
    height: usize,
}

#[derive(Clone)]
struct IndexedTile {
    panel_idx: usize,
    x: usize,
    y: usize,
    size: usize,
    phash: [u64; 8],
    dhash: [u64; 8],
    thumb8: [f64; 64],
}

/// Downsample a `32×32` tile into an `8×8` box-averaged thumbnail for O(1) shift-tolerant
/// coarse pre-screening before full local alignment.
fn compute_thumb8_from_grid32(grid32: &[f64; DCT_N * DCT_N]) -> [f64; 64] {
    let mut out = [0.0_f64; 64];
    for ty in 0..8 {
        for tx in 0..8 {
            let mut sum = 0.0;
            for dy in 0..4 {
                let row = (ty * 4 + dy) * DCT_N + tx * 4;
                sum += grid32[row] + grid32[row + 1] + grid32[row + 2] + grid32[row + 3];
            }
            out[ty * 8 + tx] = sum * (1.0 / 16.0);
        }
    }
    out
}

/// Fast `±max_cell_shift`-cell shift-tolerant NCC over `8×8` thumbnails across dihedral orientation `op`.
/// Returns `(best_ncc, best_dx8, best_dy8)` so full alignment can focus right around the coarse peak.
fn thumb8_max_shifted_ncc(
    ta: &[f64; 64],
    tb: &[f64; 64],
    op: DihedralTransform,
    max_cell_shift: i32,
    check_inverted: bool,
) -> (f64, i64, i64) {
    let mut rot_a = [0.0_f64; 64];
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

    let lim = max_cell_shift.clamp(1, 2);
    let mut best = -1.0_f64;
    let mut best_dx = 0i64;
    let mut best_dy = 0i64;
    for dy in -lim..=lim {
        for dx in -lim..=lim {
            let x0 = dx.max(0) as usize;
            let y0 = dy.max(0) as usize;
            let x1 = (8 + dx).min(8) as usize;
            let y1 = (8 + dy).min(8) as usize;
            let n = ((x1 - x0) * (y1 - y0)) as f64;
            let mut sa = 0.0;
            let mut sb = 0.0;
            for by in y0..y1 {
                let ay = (by as i32 - dy) as usize;
                for bx in x0..x1 {
                    let ax = (bx as i32 - dx) as usize;
                    sa += rot_a[ay * 8 + ax];
                    sb += tb[by * 8 + bx];
                }
            }
            let ma = sa / n;
            let mb = sb / n;
            let mut num = 0.0;
            let mut da2 = 0.0;
            let mut db2 = 0.0;
            for by in y0..y1 {
                let ay = (by as i32 - dy) as usize;
                for bx in x0..x1 {
                    let ax = (bx as i32 - dx) as usize;
                    let va = rot_a[ay * 8 + ax] - ma;
                    let vb = tb[by * 8 + bx] - mb;
                    num += va * vb;
                    da2 += va * va;
                    db2 += vb * vb;
                }
            }
            let denom = det_sqrt(da2.max(0.0) * db2.max(0.0));
            if denom > 1e-12 {
                let raw = (num / denom).clamp(-1.0, 1.0);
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
    let span: &[i64] = if max_shift > cell + 2 && s < 32 {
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

    let mut coarse_candidates = [(f64::NEG_INFINITY, 0i64, 0i64); 26];
    let mut n_cands = 0usize;
    for &(dx, dy) in &coarse_offsets[..n_coarse] {
        let bx = (tile_b.x as i64) + dx;
        let by = (tile_b.y as i64) + dy;
        if bx >= 0 && by >= 0 && bx <= max_xb && by <= max_yb {
            let box_b = BBox2D::new(bx as usize, by as usize, s, s);
            if !intra_panel || !box_a.overlaps(box_b) {
                let (tx, ty) =
                    tile_pair_translation(tile_a.x, tile_a.y, bx as usize, by as usize, s, op);
                if let Some(c_ncc) = compute_coarse_square_ncc(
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

    let coarse_gate = (params.min_ncc - 0.28).clamp(0.55, 0.74);
    let best_coarse = coarse_slice.first().map(|c| c.0).unwrap_or(-1.0);
    if best_coarse < coarse_gate {
        return None;
    }

    // Collect fine search offsets around top-2 coarse candidates + (0, 0) on stack (zero heap alloc)
    let mut fine_offsets = [(0i64, 0i64); 19];
    let mut n_fine = 0usize;
    push_unique(&mut fine_offsets, &mut n_fine, (0, 0));
    for &(cncc, cdx, cdy) in coarse_slice.iter().take(2) {
        if cncc < coarse_gate {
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

    // Stage 2: exact full-resolution |NCC| refinement (catches both normal and LUT-inverted duplicates)
    let mut best: Option<(f64, usize, usize, i64, i64)> = None;
    for &(dx, dy) in &fine_offsets[..n_fine] {
        let bx = (tile_b.x as i64) + dx;
        let by = (tile_b.y as i64) + dy;
        if bx < 0 || by < 0 || bx > max_xb || by > max_yb {
            continue;
        }
        let b_ux = bx as usize;
        let b_uy = by as usize;
        let box_b = BBox2D::new(b_ux, b_uy, s, s);
        if intra_panel && box_a.overlaps(box_b) {
            continue;
        }
        let (tx, ty) = tile_pair_translation(tile_a.x, tile_a.y, b_ux, b_uy, s, op);
        if let Some(ncc) = compute_square_ncc(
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
            let better = match best {
                None => true,
                Some((bn, _, _, _, _)) => {
                    let best_score = if allow_inverted { det_fabs(bn) } else { bn };
                    score > best_score
                }
            };
            if better {
                best = Some((ncc, b_ux, b_uy, tx, ty));
            }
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

    // Confirm planar-detrended NCC, high-pass detail NCC & non-ramp texture on aligned tiles
    let corr = compute_region_correlation(panel_a, panel_b, box_a, op, best_tx, best_ty)?;
    if (!allow_inverted && corr.ncc < 0.0) || !corr_passes_thresholds(&corr, params) {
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
    let trim_raw = 0.14;
    let trim_hp = 0.55;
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
            if err_l > trim_raw || hp_l > trim_hp {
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
            if err_r > trim_raw || hp_r > trim_hp {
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
            if err_t > trim_raw || hp_t > trim_hp {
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
            if err_b > trim_raw || hp_b > trim_hp {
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

    let large_pair = panel_a
        .width
        .max(panel_a.height)
        .max(panel_b.width.max(panel_b.height))
        >= 256;
    let min_side = if large_pair {
        params.min_match_size_px.max(40)
    } else {
        params.min_match_size_px.max(8)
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
        if overlap.width < min_side || overlap.height < min_side {
            continue;
        }

        // Fast-path: check if full overlapping domain is a full-panel / whole-crop match
        if !intra_panel {
            let min_panel_area =
                (panel_a.width * panel_a.height).min(panel_b.width * panel_b.height);
            let ov_coverage = if min_panel_area > 0 {
                (overlap.area() as f64) / (min_panel_area as f64)
            } else {
                0.0
            };
            if ov_coverage >= 0.85 {
                if let Some(full_corr) =
                    compute_region_correlation(panel_a, panel_b, overlap, hyp.op, hyp.tx, hyp.ty)
                {
                    if corr_passes_thresholds(&full_corr, params) {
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
                let (_, std_a, _) =
                    tile_variance_and_texture(&panel_a.pixels, panel_a.width, ax, ay, win);
                if std_a < params.min_tile_std {
                    continue;
                }
                if let Some(ncc) = compute_square_ncc(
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
                ) {
                    if (hyp_sign * ncc) >= min_block_ncc {
                        let hp_ok = if win >= 6 {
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
                            .map(|h| (hyp_sign * h) >= (params.min_high_pass_ncc - 0.10).max(0.35))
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
                if raw_bbox.width < min_side || raw_bbox.height < min_side {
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

                if refined_bbox.width < min_side || refined_bbox.height < min_side {
                    continue;
                }
                if !corr_passes_thresholds(&corr, params) {
                    continue;
                }
                // On large microscopy panels (>256px), reject isolated small single-nucleus
                // coincidences (<64x64) unless both high-pass detail and detrended structure match tightly.
                if large_pair
                    && refined_bbox.area() < 64 * 64
                    && (det_fabs(corr.high_pass_ncc) < 0.65 || det_fabs(corr.detrended_ncc) < 0.90)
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

    let mut prepared: Vec<PreparedPanel<'_>> = Vec::with_capacity(panels.len());
    for p in panels {
        let clean_pixels = sanitize_plane(&p.pixels, p.width, p.height)?;
        let hp_pixels = compute_high_pass_plane(&clean_pixels, p.width, p.height);
        prepared.push(PreparedPanel {
            input: p,
            pixels: clean_pixels,
            hp_pixels,
            width: p.width,
            height: p.height,
        });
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

    let n_panels = prepared.len();
    let mut excluded_inset_pairs = 0usize;
    let mut excluded_pair_indices: BTreeSet<(usize, usize)> = BTreeSet::new();
    let mut excluded_matrix = vec![false; n_panels * n_panels];
    for i in 0..n_panels {
        for j in (i + 1)..n_panels {
            if is_excluded_inset_pair(prepared[i].input, prepared[j].input, &known_links) {
                excluded_inset_pairs += 1;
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
    let is_large_scan = max_panel_dim >= 256;
    // On large images, skip small sub-cell scales when larger configured scales are available
    // so single round nuclei do not cause O(tiles^2) false collisions across batches.
    if params.stride_px.is_none() && scale_set.len() > 1 {
        let min_keep = if min_panel_dim >= 480 && scale_set.contains(&48) {
            48
        } else if min_panel_dim >= 384 {
            32
        } else {
            0
        };
        if min_keep > 0 {
            let filtered_scales: BTreeSet<usize> = scale_set
                .iter()
                .copied()
                .filter(|&s| s >= min_keep)
                .collect();
            if !filtered_scales.is_empty() {
                scale_set = filtered_scales;
            }
        }
    }
    let panel_ranges: Vec<f64> = prepared
        .iter()
        .map(|p| {
            let mut mn = f64::INFINITY;
            let mut mx = f64::NEG_INFINITY;
            for &v in &p.pixels {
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
        })
        .collect();

    // Process each tile scale independently (scale S tiles match scale S tiles)
    for &tile_size in &scale_set {
        let base_stride = (tile_size / 4).max(4);
        let stride = match params.stride_px {
            Some(s) => s.clamp(2, tile_size),
            None if is_large_scan => {
                // Adaptive stride guard for large panels (>256px) while keeping <=256px fixtures exact
                (tile_size / 2).max(base_stride)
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
                    });
                }
            }
        }

        total_tiles_indexed += tiles.len();
        if tiles.len() < 2 {
            continue;
        }

        // Candidate pair evaluation helper (shared between exact & multi-band LSH paths)
        let eval_candidate =
            |i: usize,
             j: usize,
             op: DihedralTransform,
             pair_seeds: &mut BTreeMap<(usize, usize), Vec<VerifiedSeed>>| {
                let ta = &tiles[i];
                let tb = &tiles[j];
                let intra = ta.panel_idx == tb.panel_idx;
                if intra && !params.detect_intra_panel {
                    return;
                }
                let pair_key = if ta.panel_idx <= tb.panel_idx {
                    (ta.panel_idx, tb.panel_idx)
                } else {
                    (tb.panel_idx, ta.panel_idx)
                };
                if !intra && excluded_matrix[ta.panel_idx * n_panels + tb.panel_idx] {
                    return;
                }
                if intra {
                    let ba = BBox2D::new(ta.x, ta.y, tile_size, tile_size);
                    let bb = BBox2D::new(tb.x, tb.y, tile_size, tile_size);
                    if ba.overlaps(bb) {
                        return;
                    }
                }

                // Canonicalize so source has smaller panel index (or smaller tile index for intra)
                let (src_t, dst_t, eff_op) = if ta.panel_idx <= tb.panel_idx {
                    (ta, tb, op)
                } else {
                    (tb, ta, op.inverse())
                };

                // Fast perceptual hash screening (normal AND bitwise-inverted for LUT inversion):
                // Compare transformed source signature against target identity signature
                let ph_src = src_t.phash[eff_op.code() as usize];
                let ph_dst = dst_t.phash[0];
                let ph_xor_pos = ph_src ^ ph_dst;
                let low24_pos = (ph_xor_pos & 0x00FF_FFFF).count_ones();
                let ph_ham_pos = ph_xor_pos.count_ones();
                let dh_src = src_t.dhash[eff_op.code() as usize];
                let dh_dst = dst_t.dhash[0];
                let dh_ham_pos = (dh_src ^ dh_dst).count_ones();

                let pos_pass = low24_pos <= 6
                    || (ph_ham_pos <= params.max_phash_hamming && low24_pos <= 8)
                    || (dh_ham_pos <= params.max_dhash_hamming && low24_pos <= 7);

                let ph_xor_inv = ((!ph_src) & PHASH_MASK) ^ ph_dst;
                let low24_inv = (ph_xor_inv & 0x00FF_FFFF).count_ones();
                let dh_ham_inv = ((!dh_src) ^ dh_dst).count_ones();
                let inv_pass = low24_inv <= 5 && dh_ham_inv <= params.max_dhash_hamming;

                if !pos_pass && !inv_pass {
                    return;
                }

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

                // Ultra-fast 8x8 shift-tolerant pre-screen (~200 ns) before full local alignment
                let thumb8_gate = if is_large_scan {
                    (params.min_ncc - 0.18).clamp(0.70, 0.78)
                } else {
                    (params.min_ncc - 0.35).clamp(0.45, 0.62)
                };
                let cell_px = ((tile_size / 8).max(2)) as i64;
                let max_cell_shift = if is_large_scan {
                    1
                } else {
                    ((max_shift + cell_px / 2) / cell_px).clamp(1, 2) as i32
                };
                let check_inv = !pos_pass && inv_pass;
                let (t8_ncc, hint_dx8, hint_dy8) = thumb8_max_shifted_ncc(
                    &src_t.thumb8,
                    &dst_t.thumb8,
                    eff_op,
                    max_cell_shift,
                    check_inv,
                );
                let (allow_inverted, hdx, hdy) = if t8_ncc >= thumb8_gate {
                    (check_inv, hint_dx8, hint_dy8)
                } else if pos_pass && inv_pass {
                    let (t8_inv, idx8, idy8) = thumb8_max_shifted_ncc(
                        &src_t.thumb8,
                        &dst_t.thumb8,
                        eff_op,
                        max_cell_shift,
                        true,
                    );
                    if t8_inv < thumb8_gate {
                        return;
                    }
                    (true, idx8, idy8)
                } else {
                    return;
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
                    params,
                ) {
                    pair_seeds.entry(pair_key).or_default().push(seed);
                }
            };

        let exact_limit = if is_large_scan { 250usize } else { 1500usize };
        if tiles.len() <= exact_limit {
            // Exact all-pairs bit-parallel screening (guaranteed 0% LSH misses)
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
                    } else if excluded_matrix[pa_row + pb_idx] {
                        continue;
                    }
                    // Note: tiles are constructed in ascending panel_idx order, so pa_idx <= pb_idx.
                    let ph_dst = tb.phash[0];
                    let dh_dst = tb.dhash[0];
                    for op in DihedralTransform::ALL {
                        let c = op.code() as usize;
                        let ph_src = ta.phash[c];
                        let ph_xor_pos = ph_src ^ ph_dst;
                        let low24_pos = (ph_xor_pos & 0x00FF_FFFF).count_ones();
                        let pos_pass = if low24_pos <= 6 {
                            true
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
                            eval_candidate(i, j, op, &mut pair_seeds);
                        }
                    }
                }
            }
        } else {
            // High-selectivity flat CSR multi-band LSH index:
            // - 4 x 16-bit pHash bands (65,536 buckets) for large scans (>256px) or >2,500 tiles,
            //   4 x 12-bit pHash bands (4,096 buckets) for medium <=256px scans
            // - 4 x 16-bit disjoint dHash bands (65,536 buckets) covering all 64 bits
            // - Overcrowded low-information bucket cap prevents O(tiles^2) collision blowup
            let use_16bit_ph = is_large_scan || tiles.len() > 2500;
            let ph_index = if use_16bit_ph {
                Csr4BandIndex::build(65_536, tiles.len(), |idx| {
                    extract_low24_bands_16(tiles[idx].phash[0])
                })
            } else {
                Csr4BandIndex::build(4_096, tiles.len(), |idx| {
                    extract_low24_bands_12(tiles[idx].phash[0])
                })
            };
            let dh_index = Csr4BandIndex::build(65_536, tiles.len(), |idx| {
                extract_dhash_bands_16(tiles[idx].dhash[0])
            });

            let max_bucket_len = if is_large_scan {
                (n_panels.saturating_mul(2)).clamp(12, 24)
            } else if use_16bit_ph {
                (n_panels.saturating_mul(4)).clamp(16, 64)
            } else {
                (n_panels.saturating_mul(6)).clamp(48, 128)
            };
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
                    let ph_queries = [ph_q, ph_inv];
                    let dh_queries = [dh_q, dh_inv];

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
                        } else if excluded_matrix[pa_row + pb_idx] {
                            return;
                        }
                        // Fast inline Hamming screen before calling eval_candidate
                        let ph_dst = tb.phash[0];
                        let dh_dst = tb.dhash[0];
                        let ph_xor_pos = ph_q ^ ph_dst;
                        let low24_pos = (ph_xor_pos & 0x00FF_FFFF).count_ones();
                        let ph_ham_pos = ph_xor_pos.count_ones();
                        let dh_ham_pos = (dh_q ^ dh_dst).count_ones();
                        let pos_pass = if is_large_scan {
                            (low24_pos <= 6 && ph_ham_pos <= max_ph + 2 && dh_ham_pos <= max_dh + 4)
                                || (ph_ham_pos <= max_ph && dh_ham_pos <= max_dh && low24_pos <= 8)
                        } else if low24_pos <= 6 {
                            ph_ham_pos <= max_ph + 8 || dh_ham_pos <= max_dh + 8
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
                            eval_candidate(i, j, op, pair_seeds);
                        }
                    };

                    for pq in ph_queries {
                        let pb = if use_16bit_ph {
                            extract_low24_bands_16(pq)
                        } else {
                            extract_low24_bands_12(pq)
                        };
                        for (b, &code) in pb.iter().enumerate() {
                            let bucket = ph_index.bucket(b, code);
                            if bucket.len() > max_bucket_len {
                                continue;
                            }
                            for &j_u32 in bucket {
                                check_j(j_u32 as usize, &mut seen_stamp, &mut pair_seeds);
                            }
                        }
                    }
                    for dq in dh_queries {
                        let db = extract_dhash_bands_16(dq);
                        for (b, &code) in db.iter().enumerate() {
                            let bucket = dh_index.bucket(b, code);
                            if bucket.len() > max_bucket_len {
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
    let mut matches: Vec<ManuscriptMatch> = Vec::new();
    let mut matched_cross_pairs: BTreeSet<(usize, usize)> = BTreeSet::new();
    for ((idx_a, idx_b), seeds) in &pair_seeds {
        let intra = idx_a == idx_b;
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
        matches.extend(pair_matches);
    }

    // Light multi-scale cross-panel check for resized duplicates (e.g. 0.8x, 1.1x, 1.25x)
    if prepared.len() >= 2 {
        let resized_matches = detect_resized_cross_panel_matches(
            &prepared,
            &excluded_pair_indices,
            &matched_cross_pairs,
            params,
            &hasher,
        );
        matches.extend(resized_matches);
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

    // Optional blot-splice seam detection across panels
    let mut splice_seams: Vec<SpliceSeamFinding> = Vec::new();
    if params.detect_splice_seams {
        for p in &prepared {
            if !p.input.check_splice_seams {
                continue;
            }
            let seams = detect_blot_splice_seams_sanitized(
                &p.pixels,
                p.width,
                p.height,
                &p.input.panel_id,
                &params.splice_params,
            );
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
        panel_count: prepared.len(),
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
        compute_scan_provenance_sha256(&prepared, params, &matches, &splice_seams);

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
        input: &dummy_in,
        pixels: a.to_vec(),
        hp_pixels: hp_a,
        width: w,
        height: h,
    };
    let pb = PreparedPanel {
        input: &dummy_in,
        pixels: b.to_vec(),
        hp_pixels: hp_b,
        width: w,
        height: h,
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
/// duplicates (e.g. 0.8x, 1.1x, 1.25x) across all 8 dihedral orientations + LUT inversion.
fn detect_resized_cross_panel_matches(
    prepared: &[PreparedPanel<'_>],
    excluded_pair_indices: &BTreeSet<(usize, usize)>,
    already_matched_pairs: &BTreeSet<(usize, usize)>,
    params: &ManuscriptScanParams,
    hasher: &DctHasher,
) -> Vec<ManuscriptMatch> {
    let mut out = Vec::new();
    let min_hp_resized = (params.min_high_pass_ncc - 0.12).max(0.40);
    let min_det_resized = (params.min_detrended_ncc - 0.04).max(0.76);
    let min_ncc_resized = (params.min_ncc - 0.02).max(0.88);

    let passes_resized = |corr: &RegionCorrelation| -> bool {
        let sign = if corr.ncc < 0.0 { -1.0 } else { 1.0 };
        (sign * corr.ncc) >= min_ncc_resized
            && (sign * corr.detrended_ncc) >= min_det_resized
            && (sign * corr.high_pass_ncc) >= min_hp_resized
            && corr.hp_sign_concordance >= 0.62
            && corr.std_a >= params.min_tile_std
            && corr.std_b >= params.min_tile_std
            && corr.detrended_ratio_a >= params.min_texture_ratio
            && corr.detrended_ratio_b >= params.min_texture_ratio
    };

    const RESIZE_SCALES: [f64; 4] = [0.80, 0.909, 1.10, 1.25];
    let mut grid32 = [0.0_f64; DCT_N * DCT_N];
    let mut grid9 = [0.0_f64; 81];

    let panel_ranges: Vec<f64> = prepared
        .iter()
        .map(|p| {
            let mut mn = f64::INFINITY;
            let mut mx = f64::NEG_INFINITY;
            for &v in &p.pixels {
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
        })
        .collect();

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
                    });
                }
            }
            tiles
        };

    // Precompute Stage 2 reference tiles (size s_a) and scaled target tiles + CSR LSH index per panel ONCE
    let mut ref_tiles_by_panel: Vec<(usize, Vec<IndexedTile>)> = Vec::with_capacity(prepared.len());
    type ResizedTileCacheEntry = (Vec<IndexedTile>, Option<(Csr4BandIndex, bool)>);
    let mut scaled_tiles_cache: BTreeMap<(usize, usize), ResizedTileCacheEntry> = BTreeMap::new();
    for (idx, p) in prepared.iter().enumerate() {
        if p.width < 16 || p.height < 16 {
            ref_tiles_by_panel.push((0, Vec::new()));
            continue;
        }
        let max_dim = p.width.max(p.height);
        let s_a = if max_dim >= 256 && p.width >= 48 && p.height >= 48 {
            48usize
        } else {
            32usize.min(p.width).min(p.height).max(16)
        };
        let base_stride_a = (s_a / 2).max(12);
        let stride_a = if max_dim >= 256 {
            ((s_a * 3) / 4).max(base_stride_a)
        } else {
            base_stride_a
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
                        if passes_resized(&corr) {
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
                        out.push(m);
                        full_found = true;
                    }
                }
            }
            if full_found {
                continue;
            }

            // Stage 2: Fast LSH-accelerated multi-scale partial-crop search at [0.80, 0.91, 1.10, 1.25]
            let (s_a, ref tiles_a) = ref_tiles_by_panel[i];
            if s_a == 0 || tiles_a.is_empty() {
                continue;
            }

            let mut best_crop: Option<(BBox2D, BBox2D, DihedralTransform, RegionCorrelation)> =
                None;
            let mut buf_a = vec![0.0_f64; s_a * s_a];
            let mut buf_b = vec![0.0_f64; s_a * s_a];
            let thumb8_gate = (params.min_ncc - 0.16).clamp(0.70, 0.80);

            let large_resized_pair = pa.width.max(pa.height).max(pb.width.max(pb.height)) >= 256;
            for &scale in &RESIZE_SCALES {
                let s_b = ((s_a as f64) * scale + 0.5) as usize;
                if s_b < 14 || s_b == s_a || s_b > pb.width || s_b > pb.height {
                    continue;
                }
                let base_stride_b = (s_b / 2).max(10);
                let pb_max_dim = pb.width.max(pb.height);
                let stride_b = if pb_max_dim >= 256 {
                    ((s_b * 3) / 4).max(base_stride_b)
                } else {
                    base_stride_b
                };
                let (ref tiles_b, ref lsh_opt) =
                    *scaled_tiles_cache.entry((j, s_b)).or_insert_with(|| {
                        let tb = extract_coarse_tiles(j, s_b, stride_b);
                        let idx = if tb.len() >= 24 {
                            if pb_max_dim >= 256 {
                                Some((
                                    Csr4BandIndex::build(65_536, tb.len(), |k| {
                                        extract_low24_bands_16(tb[k].phash[0])
                                    }),
                                    true,
                                ))
                            } else {
                                Some((
                                    Csr4BandIndex::build(4_096, tb.len(), |k| {
                                        extract_low24_bands_12(tb[k].phash[0])
                                    }),
                                    false,
                                ))
                            }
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
                let max_resized_bucket = if large_resized_pair { 12usize } else { 48usize };

                let max_shift_b = ((stride_b / 2) + 1) as i64;
                let max_xb = (pb.width - s_b) as i64;
                let max_yb = (pb.height - s_b) as i64;

                let mut eval_resized_pair = |ta: &IndexedTile,
                                             tb: &IndexedTile,
                                             op: DihedralTransform|
                 -> bool {
                    let ph_src = ta.phash[op.code() as usize];
                    let ph_dst = tb.phash[0];
                    let ph_xor_pos = ph_src ^ ph_dst;
                    let low24_pos = (ph_xor_pos & 0x00FF_FFFF).count_ones();
                    let dh_src = ta.dhash[op.code() as usize];
                    let dh_dst = tb.dhash[0];
                    let dh_pos = (dh_src ^ dh_dst).count_ones();
                    let pos_ok = low24_pos <= 4 && dh_pos <= params.max_dhash_hamming;

                    let ph_xor_inv = ((!ph_src) & PHASH_MASK) ^ ph_dst;
                    let low24_inv = (ph_xor_inv & 0x00FF_FFFF).count_ones();
                    let dh_inv = ((!dh_src) ^ dh_dst).count_ones();
                    let inv_ok = low24_inv <= 4 && dh_inv <= params.max_dhash_hamming;
                    if !pos_ok && !inv_ok {
                        return false;
                    }

                    let (t8_ncc, hdx, hdy) =
                        thumb8_max_shifted_ncc(&ta.thumb8, &tb.thumb8, op, 1, inv_ok);
                    if t8_ncc < thumb8_gate {
                        return false;
                    }

                    for dy in 0..s_a {
                        let row = (ta.y + dy) * pa.width;
                        buf_a[dy * s_a..(dy + 1) * s_a]
                            .copy_from_slice(&pa.pixels[row + ta.x..row + ta.x + s_a]);
                    }
                    let Ok((ta_rot, _, _)) = apply_dihedral_transform(&buf_a, s_a, s_a, op) else {
                        return false;
                    };

                    // 2-stage coarse-to-fine local shift refinement (9 + 8 = 17 resamples max)
                    let cell_b = ((s_b / 8).max(2)) as i64;
                    let cx_h = (hdx * cell_b).clamp(-max_shift_b, max_shift_b);
                    let cy_h = (hdy * cell_b).clamp(-max_shift_b, max_shift_b);
                    let mut coarse_best: Option<(f64, usize, usize)> = None;
                    for &sdy in &[-2i64, 0, 2] {
                        let by = (tb.y as i64 + cy_h + sdy).clamp(0, max_yb) as usize;
                        for &sdx in &[-2i64, 0, 2] {
                            let bx = (tb.x as i64 + cx_h + sdx).clamp(0, max_xb) as usize;
                            resample_region_bilinear(
                                &pb.pixels, pb.width, bx, by, s_b, s_b, s_a, s_a, &mut buf_b,
                            );
                            if let Some(ncc) = compute_square_ncc(
                                &ta_rot,
                                s_a,
                                &buf_b,
                                s_a,
                                0,
                                0,
                                s_a,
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
                    if cn < (min_ncc_resized - 0.12).max(0.75) {
                        return false;
                    }
                    let mut local_best = (cn, cbx, cby);
                    for sdy in -1i64..=1 {
                        let by = (cby as i64 + sdy).clamp(0, max_yb) as usize;
                        for sdx in -1i64..=1 {
                            if sdx == 0 && sdy == 0 {
                                continue;
                            }
                            let bx = (cbx as i64 + sdx).clamp(0, max_xb) as usize;
                            resample_region_bilinear(
                                &pb.pixels, pb.width, bx, by, s_b, s_b, s_a, s_a, &mut buf_b,
                            );
                            if let Some(ncc) = compute_square_ncc(
                                &ta_rot,
                                s_a,
                                &buf_b,
                                s_a,
                                0,
                                0,
                                s_a,
                                DihedralTransform::Identity,
                                0,
                                0,
                            ) {
                                let an = det_fabs(ncc);
                                if an > local_best.0 {
                                    local_best = (an, bx, by);
                                }
                            }
                        }
                    }
                    let (bn, best_bx, best_by) = local_best;
                    if bn >= min_ncc_resized {
                        resample_region_bilinear(
                            &pb.pixels, pb.width, best_bx, best_by, s_b, s_b, s_a, s_a, &mut buf_b,
                        );
                        if let Some(corr) =
                            compute_aligned_buffer_correlation(&ta_rot, &buf_b, s_a, s_a)
                        {
                            if passes_resized(&corr) {
                                let better = best_crop
                                    .as_ref()
                                    .map(|(_, _, _, bc)| det_fabs(corr.ncc) > det_fabs(bc.ncc))
                                    .unwrap_or(true);
                                if better {
                                    let abs_c = det_fabs(corr.ncc);
                                    best_crop = Some((
                                        BBox2D::new(ta.x, ta.y, s_a, s_a),
                                        BBox2D::new(best_bx, best_by, s_b, s_b),
                                        op,
                                        corr,
                                    ));
                                    if abs_c >= 0.95 {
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
                        if let Some((ph_index, is_16bit)) = lsh_opt.as_ref().filter(|_| use_lsh) {
                            stamp += 1;
                            let ph_q = ta.phash[op.code() as usize];
                            for pq in [ph_q, (!ph_q) & PHASH_MASK] {
                                let bands = if *is_16bit {
                                    extract_low24_bands_16(pq)
                                } else {
                                    extract_low24_bands_12(pq)
                                };
                                for (b, &code) in bands.iter().enumerate() {
                                    let bucket = ph_index.bucket(b, code);
                                    if bucket.len() > max_resized_bucket {
                                        continue;
                                    }
                                    for &b_u32 in bucket {
                                        let b_idx = b_u32 as usize;
                                        if seen_b[b_idx] != stamp {
                                            seen_b[b_idx] = stamp;
                                            if eval_resized_pair(ta, &tiles_b[b_idx], op) {
                                                break 'scale_search;
                                            }
                                        }
                                    }
                                }
                            }
                        } else {
                            for tb in tiles_b.iter() {
                                if eval_resized_pair(ta, tb, op) {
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
                    m.phash_hamming <= params.max_phash_hamming.min(12)
                        && m.dhash_hamming <= params.max_dhash_hamming.min(14)
                        && det_fabs(corr.high_pass_ncc) >= 0.62
                } else {
                    m.phash_hamming <= params.max_phash_hamming
                        && m.dhash_hamming <= params.max_dhash_hamming
                };
                if hash_ok {
                    out.push(m);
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
    // Cryptographically bind scan parameters into provenance (D3-46).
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

fn detect_blot_splice_seams_sanitized(
    pixels: &[f64],
    width: usize,
    height: usize,
    panel_id: &str,
    params: &SpliceSeamParams,
) -> Vec<SpliceSeamFinding> {
    let mut findings = Vec::new();
    if params.detect_vertical {
        findings.extend(detect_vertical_seams_1d(
            pixels,
            width,
            height,
            panel_id,
            SeamOrientation::Vertical,
            params,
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

fn detect_vertical_seams_1d(
    img: &[f64],
    w: usize,
    h: usize,
    panel_id: &str,
    orientation: SeamOrientation,
    params: &SpliceSeamParams,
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
    let x_lo = margin;
    let x_hi = w - margin; // inclusive upper bound is x_hi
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

    // Step 3: Local outlier-rejected background median & MAD noise-floor step across strips L vs R
    let mut bg_jump = vec![0.0_f64; w];
    let mut pooled_bg_sigma = vec![0.0_f64; w];
    let mut mad_ratio_arr = vec![1.0_f64; w];
    let mut ln_mad_ratio_arr = vec![0.0_f64; w];
    let mut q_mad_ratio_ok = vec![0.0_f64; w];
    let mut hf_mad_diff_arr = vec![0.0_f64; w];

    let mut l_row_med = vec![0.0_f64; h];
    let mut r_row_med = vec![0.0_f64; h];
    let mut row_buf = Vec::with_capacity(strip_w);
    let mut bg_l_vals = Vec::with_capacity(h * strip_w);
    let mut bg_r_vals = Vec::with_capacity(h * strip_w);
    let mut diff_l = Vec::with_capacity(h * strip_w);
    let mut diff_r = Vec::with_capacity(h * strip_w);
    let mut scratch_a = Vec::with_capacity(h * strip_w);
    let mut scratch_b = Vec::with_capacity(h * strip_w);
    let mut clean_rows = Vec::with_capacity(h);
    let mut ql = Vec::with_capacity((h / 4 + 2) * strip_w);
    let mut qr = Vec::with_capacity((h / 4 + 2) * strip_w);
    let hf_quant_floor = (0.008 * panel_range).max(1e-6 * panel_range);

    for x in x_lo..=x_hi {
        let l0 = x.saturating_sub(strip_w);
        let l1 = x;
        let r0 = x;
        let r1 = (x + strip_w).min(w);

        for y in 0..h {
            let rbase = y * w;
            row_buf.clear();
            row_buf.extend_from_slice(&img[rbase + l0..rbase + l1]);
            l_row_med[y] = fast_median_finite_buf(&row_buf, &mut scratch_a).unwrap_or(0.0);

            row_buf.clear();
            row_buf.extend_from_slice(&img[rbase + r0..rbase + r1]);
            r_row_med[y] = fast_median_finite_buf(&row_buf, &mut scratch_a).unwrap_or(0.0);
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
        for y in 0..h {
            let ok_l = det_fabs(l_row_med[y] - med_l_rows) <= thr_l;
            let ok_r = det_fabs(r_row_med[y] - med_r_rows) <= thr_r;
            if ok_l && ok_r {
                clean_rows.push(y);
            }
        }
        // Guarantee at least 50% of rows participate in background estimate
        if clean_rows.len() * 2 < h {
            clean_rows.clear();
            clean_rows.extend(0..h);
        }

        for &y in &clean_rows {
            let rbase = y * w;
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
        for &y in &clean_rows {
            if y == 0 {
                continue;
            }
            let r_cur = y * w;
            let r_prev = (y - 1) * w;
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

        let hf_diff = det_fabs(hf_mad_r - hf_mad_l);
        let hf_max = hf_mad_l.max(hf_mad_r);
        hf_mad_diff_arr[x] = hf_diff;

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
                for &y in &clean_rows[q0..q1] {
                    if y == 0 {
                        continue;
                    }
                    let r_cur = y * w;
                    let r_prev = (y - 1) * w;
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

    // Per-column high-frequency noise profile for 1-px sharp noise-step impulse gating
    // (distinguishes razor-sharp 1-px noise splices from gradual multi-pixel noise ramps).
    let mut col_hf_mad = vec![0.0_f64; w];
    let mut col_vdiff = Vec::with_capacity(h.saturating_sub(1));
    let hf_floor = (1e-6 * panel_range).max(1e-9);
    for x in 0..w {
        col_vdiff.clear();
        for y in 1..h {
            col_vdiff.push(img[y * w + x] - img[(y - 1) * w + x]);
        }
        col_hf_mad[x] = (mad_sigma_f64(&col_vdiff).unwrap_or(0.0) / SQRT_2).max(hf_floor);
    }
    let mut d_noise = vec![0.0_f64; w];
    for x in 1..w {
        d_noise[x] = det_fabs(det_ln(col_hf_mad[x]) - det_ln(col_hf_mad[x - 1]));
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
        // True razor-sharp blot splices spike sharply at `x` while smooth Gaussian blot bands
        // or smooth microscopy textures remain broad across `x-2..x+2`.
        let peak_signed = det_fabs(signed_med[x]);
        let min_adj_signed = det_fabs(signed_med[x - 1]).min(det_fabs(signed_med[x + 1]));
        let max_2_signed = det_fabs(signed_med[x - 2]).max(det_fabs(signed_med[x + 2]));

        let peak_abs = abs_med[x];
        let min_adj_abs = abs_med[x - 1].min(abs_med[x + 1]);
        let max_2_abs = abs_med[x - 2].max(abs_med[x + 2]);

        let signed_sharp = peak_signed > 0.0
            && peak_signed >= 1.75 * max_2_signed.max(1e-9)
            && min_adj_signed <= 0.55 * peak_signed;
        let abs_sharp = peak_abs > 0.0
            && peak_abs >= 1.75 * max_2_abs.max(1e-9)
            && min_adj_abs <= 0.55 * peak_abs;
        let is_sharp_impulse = signed_sharp || abs_sharp;

        let peak_dn = d_noise[x];
        let min_adj_dn = d_noise[x - 1].min(d_noise[x + 1]);
        let max_2_dn = d_noise[x - 2].max(d_noise[x + 2]);
        let is_sharp_noise_impulse =
            peak_dn > 0.75 && peak_dn >= 2.0 * max_2_dn.max(1e-9) && min_adj_dn <= 0.50 * peak_dn;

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
        let has_physical_step = step_mag >= 0.02 * panel_range;
        let has_physical_bg = detrended_jump >= 0.02 * panel_range;
        let has_physical_noise_step = hf_mad_diff_arr[x] >= 0.015 * panel_range;

        let sobel_triggered = is_sharp_impulse
            && has_physical_step
            && z_sobel >= params.min_z_score
            && (bg_step_sigma >= params.min_bg_step_sigma
                || (z_sobel >= params.min_z_score * 1.65
                    && q_abs_agree >= 3
                    && (bg_step_sigma >= 0.30 * params.min_bg_step_sigma
                        || (step_mag >= 0.05 * panel_range
                            && detrended_jump >= 0.03 * panel_range))));
        let bg_triggered = is_sharp_impulse
            && has_physical_step
            && has_physical_bg
            && bg_level_sigma >= params.min_bg_step_sigma * 2.0
            && z_sobel >= params.min_z_score * 0.65;
        let mad_noise_triggered = (is_sharp_impulse || is_sharp_noise_impulse)
            && has_physical_noise_step
            && mad_ratio_arr[x] >= 1.75
            && bg_mad_z >= params.min_z_score
            && q_mad_ratio_ok[x] >= params.min_coherence;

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
            "provenance hash must change when scan parameters change (D3-46)"
        );
    }
}
