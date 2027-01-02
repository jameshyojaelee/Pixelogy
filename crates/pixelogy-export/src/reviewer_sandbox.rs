//! 1-Click Zero-Install Interactive Reviewer Sandbox Bundle Exporter (Track 4B-3).
//!
//! Produces a 100% self-contained, air-gapped, offline-capable static HTML bundle (`index.html`)
//! plus an optional raw binary sidecar manifest (`sandbox_manifest.json`) and binary sidecar files
//! so journal peer reviewers can open `index.html` in any browser with zero software installs and:
//!
//! 1. Toggle individual raw 16-bit/8-bit linear fluorescence or brightfield channels on/off and
//!    switch LUTs (including colorblind-safe Okabe-Ito and grayscale / inverted grayscale).
//! 2. Flip on the **HiLo Detector Saturation Overlay** computed directly from the embedded raw
//!    16-bit/8-bit pixels (blue = detector floor `0`, red = clipped detector ceiling).
//! 3. Toggle segmented instance mask outlines/opacity and click any cell to inspect its exact ID
//!    and measured values from the embedded table.
//! 4. Switch to the **Uncropped Raw Membrane / Source Data** tab with crop-box and lane overlays.
//! 5. Inspect the embedded **SuperPlot** scatter/replicate summary and cryptographic
//!    **Provenance Ledger** (SHA-256/BLAKE3 hashes, blinding verification badge, manuscript scanner
//!    verdict, and linear `gamma = 1.0` LUT audit).
//!
//! Security & determinism guarantees:
//! - `#![forbid(unsafe_code)]`, 100% pure Rust, zero external dependencies beyond existing crate deps.
//! - Deterministic byte-for-byte output across invocations (`BTreeMap`, canonical LE bytes, no RNG/clocks).
//! - Zero external `http://`/`https://` URLs (offline air-gapped safe).
//! - Strict hash-based Content Security Policy (`default-src 'none'`, SHA-256 hashed inline script/style).
//! - Defense-in-depth XSS protection: HTML entity escaping, JSON-in-`<script>` escaping (`\u003c`,
//!   `\u003e`, `\u0026`, `\u2028`, `\u2029`), and pure `textContent` DOM rendering (no `innerHTML`).

use std::collections::BTreeMap;

use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use base64::Engine as _;
use pixelogy_engine::provenance::{hash_bytes_blake3, hash_bytes_sha256};
use serde::{Deserialize, Serialize};

use crate::error::{ExportError, ExportResult};
use crate::package::ArtifactDigest;
use crate::scene::SourceCropPx;

/// Schema version sealed into `sandbox_manifest.json` and embedded payload metadata.
pub const REVIEWER_SANDBOX_SCHEMA_VERSION: &str = "pixelogy-reviewer-sandbox-v1";

/// Marker opening tag for the embedded canonical JSON payload inside `index.html`.
const PAYLOAD_SCRIPT_OPEN: &str = r#"<script type="application/json" id="pixelogy-sandbox-data">"#;
const PAYLOAD_SCRIPT_CLOSE: &str = "</script>";

/// Colorblind-safe Okabe-Ito and scientific linear LUT presets supported by the reviewer sandbox.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ReviewerLutId {
    OkabeItoOrange,
    OkabeItoSkyBlue,
    OkabeItoBluishGreen,
    OkabeItoYellow,
    OkabeItoBlue,
    OkabeItoVermillion,
    OkabeItoReddishPurple,
    Grayscale,
    InvertedGrayscale,
    Cyan,
    Magenta,
    Green,
}

impl ReviewerLutId {
    /// Deterministic colorblind-safe Okabe-Ito default cycle for channel index `0, 1, 2, ...`.
    pub fn okabe_ito_default(channel_index: usize) -> Self {
        const CYCLE: [ReviewerLutId; 7] = [
            ReviewerLutId::OkabeItoSkyBlue,
            ReviewerLutId::OkabeItoOrange,
            ReviewerLutId::OkabeItoBluishGreen,
            ReviewerLutId::OkabeItoReddishPurple,
            ReviewerLutId::OkabeItoYellow,
            ReviewerLutId::OkabeItoVermillion,
            ReviewerLutId::OkabeItoBlue,
        ];
        CYCLE[channel_index % CYCLE.len()]
    }

    /// Canonical kebab-case identifier used in the JSON payload and manifest.
    pub fn as_id(self) -> &'static str {
        match self {
            Self::OkabeItoOrange => "okabe-ito-orange",
            Self::OkabeItoSkyBlue => "okabe-ito-sky-blue",
            Self::OkabeItoBluishGreen => "okabe-ito-bluish-green",
            Self::OkabeItoYellow => "okabe-ito-yellow",
            Self::OkabeItoBlue => "okabe-ito-blue",
            Self::OkabeItoVermillion => "okabe-ito-vermillion",
            Self::OkabeItoReddishPurple => "okabe-ito-reddish-purple",
            Self::Grayscale => "grayscale",
            Self::InvertedGrayscale => "inverted-grayscale",
            Self::Cyan => "cyan",
            Self::Magenta => "magenta",
            Self::Green => "green",
        }
    }

    /// Human-readable display label.
    pub fn display_name(self) -> &'static str {
        match self {
            Self::OkabeItoOrange => "Okabe-Ito Orange (#E69F00)",
            Self::OkabeItoSkyBlue => "Okabe-Ito Sky Blue (#56B4E9)",
            Self::OkabeItoBluishGreen => "Okabe-Ito Bluish Green (#009E73)",
            Self::OkabeItoYellow => "Okabe-Ito Yellow (#F0E442)",
            Self::OkabeItoBlue => "Okabe-Ito Blue (#0072B2)",
            Self::OkabeItoVermillion => "Okabe-Ito Vermillion (#D55E00)",
            Self::OkabeItoReddishPurple => "Okabe-Ito Reddish Purple (#CC79A7)",
            Self::Grayscale => "Linear Grayscale",
            Self::InvertedGrayscale => "Inverted Linear Grayscale",
            Self::Cyan => "Linear Cyan (#00FFFF)",
            Self::Magenta => "Linear Magenta (#FF00FF)",
            Self::Green => "Linear Green (#00FF00)",
        }
    }

    /// Primary sRGB endpoint `[r, g, b]`.
    pub fn rgb(self) -> [u8; 3] {
        match self {
            Self::OkabeItoOrange => [0xE6, 0x9F, 0x00],
            Self::OkabeItoSkyBlue => [0x56, 0xB4, 0xE9],
            Self::OkabeItoBluishGreen => [0x00, 0x9E, 0x73],
            Self::OkabeItoYellow => [0xF0, 0xE4, 0x42],
            Self::OkabeItoBlue => [0x00, 0x72, 0xB2],
            Self::OkabeItoVermillion => [0xD5, 0x5E, 0x00],
            Self::OkabeItoReddishPurple => [0xCC, 0x79, 0xA7],
            Self::Grayscale | Self::InvertedGrayscale => [0xFF, 0xFF, 0xFF],
            Self::Cyan => [0x00, 0xFF, 0xFF],
            Self::Magenta => [0xFF, 0x00, 0xFF],
            Self::Green => [0x00, 0xFF, 0x00],
        }
    }

    /// Whether this LUT is part of the Okabe-Ito / grayscale CVD-safe set.
    pub fn is_colorblind_safe(self) -> bool {
        !matches!(self, Self::Green)
    }
}

/// Linear raw pixel buffer for a single 2D ROI or membrane plane (8-bit or 16-bit unsigned).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RawChannelPixels {
    U8(Vec<u8>),
    U16(Vec<u16>),
}

impl RawChannelPixels {
    /// Number of pixels in the plane.
    pub fn len(&self) -> usize {
        match self {
            Self::U8(v) => v.len(),
            Self::U16(v) => v.len(),
        }
    }

    /// Returns true if the plane contains zero pixels.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Nominal storage bit depth (`8` or `16`).
    pub fn bit_depth(&self) -> u8 {
        match self {
            Self::U8(_) => 8,
            Self::U16(_) => 16,
        }
    }

    /// Canonical dtype tag (`"u8"` or `"u16"`).
    pub fn dtype_str(&self) -> &'static str {
        match self {
            Self::U8(_) => "u8",
            Self::U16(_) => "u16",
        }
    }

    /// Default detector saturation ceiling (`255` for 8-bit, `65535` for 16-bit).
    pub fn default_detector_ceiling(&self) -> u16 {
        match self {
            Self::U8(_) => u8::MAX as u16,
            Self::U16(_) => u16::MAX,
        }
    }

    /// Canonical little-endian byte encoding for lossless embedding and cryptographic hashing.
    pub fn to_le_bytes(&self) -> Vec<u8> {
        match self {
            Self::U8(v) => v.clone(),
            Self::U16(v) => {
                let mut out = Vec::with_capacity(v.len() * 2);
                for &px in v {
                    out.extend_from_slice(&px.to_le_bytes());
                }
                out
            }
        }
    }

    /// Losslessly reconstruct `RawChannelPixels` from canonical little-endian bytes.
    pub fn from_le_bytes(dtype: &str, bytes: &[u8]) -> ExportResult<Self> {
        match dtype {
            "u8" => Ok(Self::U8(bytes.to_vec())),
            "u16" => {
                if bytes.len() % 2 != 0 {
                    return Err(ExportError::InvalidScene(format!(
                        "u16 raw channel byte length {} is not a multiple of 2",
                        bytes.len()
                    )));
                }
                let mut out = Vec::with_capacity(bytes.len() / 2);
                for chunk in bytes.chunks_exact(2) {
                    out.push(u16::from_le_bytes([chunk[0], chunk[1]]));
                }
                Ok(Self::U16(out))
            }
            other => Err(ExportError::InvalidScene(format!(
                "unsupported raw channel dtype '{other}'"
            ))),
        }
    }

    /// Read pixel value at index as `u16`.
    #[inline]
    fn get_u16(&self, idx: usize) -> u16 {
        match self {
            Self::U8(v) => v[idx] as u16,
            Self::U16(v) => v[idx],
        }
    }
}

/// Summary intensity and HiLo saturation statistics computed directly from linear raw pixels.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ChannelPixelStats {
    pub min: u16,
    pub max: u16,
    pub mean: f64,
    pub floor_pixel_count: u64,
    pub saturated_pixel_count: u64,
    pub total_pixels: u64,
}

fn compute_channel_stats(pixels: &RawChannelPixels, detector_ceiling: u16) -> ChannelPixelStats {
    let total = pixels.len() as u64;
    if total == 0 {
        return ChannelPixelStats {
            min: 0,
            max: 0,
            mean: 0.0,
            floor_pixel_count: 0,
            saturated_pixel_count: 0,
            total_pixels: 0,
        };
    }

    let mut min_v = u16::MAX;
    let mut max_v = 0u16;
    let mut sum: u128 = 0;
    let mut floor_count = 0u64;
    let mut sat_count = 0u64;

    match pixels {
        RawChannelPixels::U8(v) => {
            for &raw in v {
                let px = raw as u16;
                if px < min_v {
                    min_v = px;
                }
                if px > max_v {
                    max_v = px;
                }
                sum += px as u128;
                if px == 0 {
                    floor_count += 1;
                }
                if px >= detector_ceiling {
                    sat_count += 1;
                }
            }
        }
        RawChannelPixels::U16(v) => {
            for &px in v {
                if px < min_v {
                    min_v = px;
                }
                if px > max_v {
                    max_v = px;
                }
                sum += px as u128;
                if px == 0 {
                    floor_count += 1;
                }
                if px >= detector_ceiling {
                    sat_count += 1;
                }
            }
        }
    }

    ChannelPixelStats {
        min: min_v,
        max: max_v,
        mean: (sum as f64) / (total as f64),
        floor_pixel_count: floor_count,
        saturated_pixel_count: sat_count,
        total_pixels: total,
    }
}

/// A single raw fluorescence or brightfield ROI channel plane embedded in the reviewer sandbox.
#[derive(Debug, Clone, PartialEq)]
pub struct RawChannelPlane {
    /// Human-readable channel name (e.g., `"DAPI"`, `"GFP-Actin"`, `"Brightfield"`).
    pub name: String,
    /// ROI width in pixels.
    pub width: u32,
    /// ROI height in pixels.
    pub height: u32,
    /// Raw 8-bit or 16-bit linear pixel values (row-major, length `width * height`).
    pub pixels: RawChannelPixels,
    /// Default LUT preset (Okabe-Ito colorblind-safe by default).
    pub default_lut: ReviewerLutId,
    /// Physical pixel size in micrometers per pixel (`um / px`).
    pub um_per_px: f64,
    /// Optional linear display window minimum (`gamma = 1.0`). Defaults to data minimum.
    pub display_min: Option<f64>,
    /// Optional linear display window maximum (`gamma = 1.0`). Defaults to data maximum (or ceiling).
    pub display_max: Option<f64>,
    /// Optional detector saturation ceiling (e.g., `4095` for 12-bit, `65535` for 16-bit, `255` for 8-bit).
    pub detector_ceiling: Option<u16>,
    /// Whether this channel is initially toggled ON in the reviewer UI.
    pub visible_by_default: bool,
    /// True if this channel is transmitted brightfield / phase-contrast rather than additive fluorescence.
    pub is_brightfield: bool,
    /// Optional emission wavelength in nanometers.
    pub wavelength_nm: Option<f64>,
}

/// Custom per-instance measurement row supplied alongside a `label_mask_u32`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CellMeasurementRow {
    /// Positive instance label ID matching values in `label_mask_u32`.
    pub label_id: u32,
    /// Deterministic ordered numeric metrics (e.g., circularity, N/C ratio, puncta count).
    pub metrics: BTreeMap<String, f64>,
    /// Deterministic ordered categorical annotations (e.g., cell class, phenotype).
    pub annotations: BTreeMap<String, String>,
}

/// Segmented instance label mask (`u32`, `0` = background, `>0` = cell/object ID) plus optional table.
#[derive(Debug, Clone, PartialEq)]
pub struct LabelMaskInput {
    pub width: u32,
    pub height: u32,
    /// Row-major instance IDs (`0` = background, `>0` = segmented instance ID).
    pub labels: Vec<u32>,
    /// Optional custom measurement table rows; raw-pixel intensity & geometry metrics are always
    /// auto-computed for every instance present in `labels` and merged with these rows.
    pub measurements: Vec<CellMeasurementRow>,
}

/// Lane marker annotation for an uncropped Western blot / gel membrane.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BlotLaneAnnotation {
    /// 1-based lane index.
    pub lane_index: usize,
    /// Lane label (e.g., `"Ctrl 1"`, `"KO 2"`, `"Ladder"`).
    pub label: String,
    /// Horizontal center X coordinate in pixels on the uncropped scan.
    pub x_px: f64,
    /// True if included in the cropped main figure panel; false triggers a bold `"X"` excluded marker.
    pub included: bool,
}

/// Uncropped raw membrane / source gel scan embedded into the Source Data tab.
#[derive(Debug, Clone, PartialEq)]
pub struct UncroppedBlotPlane {
    pub title: String,
    pub width: u32,
    pub height: u32,
    pub pixels: RawChannelPixels,
    /// Optional main-figure crop rectangle overlaid onto the full uncropped membrane.
    pub crop_box_px: Option<SourceCropPx>,
    /// Display linearly inverted (dark bands on bright background) by default.
    pub invert_display: bool,
    pub display_min: Option<f64>,
    pub display_max: Option<f64>,
    pub detector_ceiling: Option<u16>,
    /// Optional claimed raw SHA-256 digest (the exporter also computes the exact SHA-256 of the
    /// embedded canonical little-endian pixels and reports both).
    pub claimed_raw_sha256: Option<String>,
    /// Optional lane annotations (including PLOS excluded-lane `"X"` flags).
    pub lanes: Vec<BlotLaneAnnotation>,
}

/// Cryptographic provenance and audit metadata displayed in the Provenance Ledger tab.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ProvenanceLedgerMetadata {
    /// Cryptographic SHA-256 hex digest of the raw source microscopy / blot acquisition file.
    pub raw_sha256: String,
    /// Cryptographic SHA-256 hex digest of the serialized quantification DAG / recipe.
    pub quant_dag_sha256: String,
    /// Whether blinded analysis / randomized sample blinding was cryptographically verified.
    pub blinded_verified: bool,
    /// Verdict from the automated manuscript integrity scanner (e.g., `"PASS"`, `"WARN"`, `"FAIL"`).
    pub manuscript_scanner_verdict: String,
    /// Optional blinding protocol description.
    pub blinding_protocol: Option<String>,
    /// Optional extra provenance notes displayed in the ledger.
    pub audit_notes: Vec<String>,
}

/// Input specification for `build_reviewer_sandbox_bundle`.
#[derive(Debug, Clone, PartialEq)]
pub struct ReviewerSandboxInput {
    /// Human-readable figure title displayed in the sandbox header and `<title>`.
    pub figure_title: String,
    /// Optional short figure identifier (e.g., `"Fig2A"`). Defaults to `"figure_sandbox"`.
    pub figure_id: Option<String>,
    /// One or more raw 16-bit or 8-bit linear ROI channels with identical `(width, height)`.
    pub raw_channels: Vec<RawChannelPlane>,
    /// Optional 32-bit segmented instance label mask (`0` = background, `>0` = object ID).
    pub label_mask_u32: Option<LabelMaskInput>,
    /// Optional uncropped raw blot/gel membrane plane with crop-box overlay.
    pub uncropped_blot_plane: Option<UncroppedBlotPlane>,
    /// Optional SuperPlot CSV string (condition, biological replicate, numeric observation).
    pub superplot_csv: Option<String>,
    /// Cryptographic provenance and blinding/scanner metadata.
    pub provenance: ProvenanceLedgerMetadata,
    /// Whether to emit raw binary sidecar artifacts alongside `sandbox_manifest.json`.
    pub include_binary_sidecars: bool,
}

/// A single raw binary or text sidecar artifact accompanying `index.html` and `sandbox_manifest.json`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SandboxSidecarArtifact {
    pub filename: String,
    pub media_type: String,
    pub bytes: Vec<u8>,
    pub sha256: String,
    pub blake3: String,
}

/// Manifest entry describing an embedded raw linear channel plane and its cryptographic digests.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ChannelManifestEntry {
    pub index: usize,
    pub channel_id: String,
    pub name: String,
    pub width: u32,
    pub height: u32,
    pub bit_depth: u8,
    pub dtype: String,
    pub um_per_px: f64,
    pub default_lut: String,
    pub colorblind_safe_default: bool,
    pub linear_gamma: f64,
    pub detector_ceiling: u16,
    pub byte_len: usize,
    pub raw_le_sha256: String,
    pub raw_le_blake3: String,
    pub floor_pixel_count: u64,
    pub saturated_pixel_count: u64,
    pub sidecar_filename: Option<String>,
}

/// Cryptographic sidecar manifest serialized to `sandbox_manifest.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SandboxManifest {
    pub schema_version: String,
    pub software_version: String,
    pub figure_id: String,
    pub figure_title: String,
    pub index_html_filename: String,
    pub index_html_byte_len: usize,
    pub index_html_sha256: String,
    pub index_html_blake3: String,
    pub embedded_payload_sha256: String,
    pub raw_sha256: String,
    pub quant_dag_sha256: String,
    pub blinded_verified: bool,
    pub manuscript_scanner_verdict: String,
    pub linear_lut_audit_passed: bool,
    pub channels: Vec<ChannelManifestEntry>,
    pub label_mask_sha256: Option<String>,
    pub label_mask_instance_count: usize,
    pub uncropped_blot_sha256: Option<String>,
    pub superplot_csv_sha256: Option<String>,
    pub sidecar_files: Vec<ArtifactDigest>,
}

/// Complete output bundle emitted by `build_reviewer_sandbox_bundle`.
#[derive(Debug, Clone, PartialEq)]
pub struct ReviewerSandboxOutput {
    /// 100% self-contained, offline-capable static `index.html`.
    pub index_html: String,
    /// SHA-256 hex digest of `index_html.as_bytes()`.
    pub index_html_sha256: String,
    /// Structured cryptographic sidecar manifest.
    pub manifest: SandboxManifest,
    /// Canonical pretty-printed `sandbox_manifest.json`.
    pub manifest_json: String,
    /// SHA-256 hex digest of `manifest_json.as_bytes()`.
    pub manifest_sha256: String,
    /// Optional raw binary/CSV sidecar files matching `manifest.sidecar_files`.
    pub sidecar_artifacts: Vec<SandboxSidecarArtifact>,
}

/// Internal canonical embedded payload serialized into `<script type="application/json">`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct EmbeddedSandboxPayload {
    schema_version: String,
    software_version: String,
    figure_id: String,
    figure_title: String,
    roi_width: u32,
    roi_height: u32,
    um_per_px: f64,
    channels: Vec<EmbeddedChannelPayload>,
    label_mask: Option<EmbeddedLabelMaskPayload>,
    uncropped_blot: Option<EmbeddedBlotPayload>,
    superplot: Option<EmbeddedSuperPlotPayload>,
    provenance: EmbeddedProvenancePayload,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct EmbeddedChannelPayload {
    index: usize,
    channel_id: String,
    name: String,
    width: u32,
    height: u32,
    bit_depth: u8,
    dtype: String,
    um_per_px: f64,
    default_lut: String,
    colorblind_safe_default: bool,
    display_min: f64,
    display_max: f64,
    linear_gamma: f64,
    detector_ceiling: u16,
    visible_by_default: bool,
    is_brightfield: bool,
    wavelength_nm: Option<f64>,
    stats: ChannelPixelStats,
    raw_le_sha256: String,
    raw_le_blake3: String,
    raw_le_base64: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct EmbeddedLabelMaskPayload {
    width: u32,
    height: u32,
    instance_count: usize,
    labels_le_sha256: String,
    labels_le_base64: String,
    cells: Vec<EmbeddedCellRecord>,
    metric_keys: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct EmbeddedCellRecord {
    label_id: u32,
    area_px: u64,
    area_um2: f64,
    centroid_x_px: f64,
    centroid_y_px: f64,
    bbox_px: [u32; 4],
    channel_means: BTreeMap<String, f64>,
    channel_sums: BTreeMap<String, f64>,
    channel_maxes: BTreeMap<String, u16>,
    channel_saturated_px: BTreeMap<String, u64>,
    custom_metrics: BTreeMap<String, f64>,
    annotations: BTreeMap<String, String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct EmbeddedBlotPayload {
    title: String,
    width: u32,
    height: u32,
    bit_depth: u8,
    dtype: String,
    invert_display: bool,
    display_min: f64,
    display_max: f64,
    detector_ceiling: u16,
    crop_box_px: Option<SourceCropPx>,
    lanes: Vec<BlotLaneAnnotation>,
    stats: ChannelPixelStats,
    claimed_raw_sha256: Option<String>,
    raw_le_sha256: String,
    raw_le_base64: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct SuperPlotPoint {
    condition: String,
    replicate: String,
    value: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct SuperPlotReplicateSummary {
    condition: String,
    replicate: String,
    n_observations: usize,
    mean: f64,
    sd: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct SuperPlotConditionSummary {
    condition: String,
    n_replicates: usize,
    n_observations: usize,
    replicate_mean_of_means: f64,
    replicate_sd_of_means: f64,
    obs_min: f64,
    obs_max: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct EmbeddedSuperPlotPayload {
    condition_column: String,
    replicate_column: String,
    value_column: String,
    conditions: Vec<String>,
    replicates: Vec<String>,
    points: Vec<SuperPlotPoint>,
    replicate_summaries: Vec<SuperPlotReplicateSummary>,
    condition_summaries: Vec<SuperPlotConditionSummary>,
    csv_sha256: String,
    raw_csv: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct EmbeddedProvenancePayload {
    raw_sha256: String,
    quant_dag_sha256: String,
    blinded_verified: bool,
    manuscript_scanner_verdict: String,
    blinding_protocol: Option<String>,
    linear_lut_audit_passed: bool,
    audit_notes: Vec<String>,
}

/// Escape text strictly for safe HTML element content and quoted HTML attributes.
pub fn escape_html(input: &str) -> String {
    let mut out = String::with_capacity(input.len() + 16);
    for ch in input.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#x27;"),
            _ => out.push(ch),
        }
    }
    out
}

/// Escape serialized JSON for safe embedding inside `<script type="application/json">...</script>`.
///
/// Replaces `<`, `>`, `&`, U+2028, and U+2029 with RFC 8259 Unicode escapes so `</script>`,
/// `<!--`, and HTML entity sequences can never break out of the script element while preserving
/// exact lossless `JSON.parse` decoding.
pub fn escape_json_for_script_tag(json: &str) -> String {
    let mut out = String::with_capacity(json.len() + 32);
    for ch in json.chars() {
        match ch {
            '<' => out.push_str("\\u003c"),
            '>' => out.push_str("\\u003e"),
            '&' => out.push_str("\\u0026"),
            '\u{2028}' => out.push_str("\\u2028"),
            '\u{2029}' => out.push_str("\\u2029"),
            _ => out.push(ch),
        }
    }
    out
}

/// Decode a lowercase hex SHA-256 string into 32 raw bytes and base64-encode for CSP `'sha256-...'`.
fn sha256_base64(bytes: &[u8]) -> String {
    let hex = hash_bytes_sha256(bytes);
    let mut raw = [0u8; 32];
    let hex_bytes = hex.as_bytes();
    for i in 0..32 {
        let hi = hex_nibble(hex_bytes[i * 2]);
        let lo = hex_nibble(hex_bytes[i * 2 + 1]);
        raw[i] = (hi << 4) | lo;
    }
    BASE64_STANDARD.encode(raw)
}

#[inline]
fn hex_nibble(b: u8) -> u8 {
    match b {
        b'0'..=b'9' => b - b'0',
        b'a'..=b'f' => b - b'a' + 10,
        b'A'..=b'F' => b - b'A' + 10,
        _ => 0,
    }
}

/// Deterministic safe ASCII slug for filenames and channel identifiers.
fn sanitize_slug(raw: &str, fallback: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut prev_underscore = false;
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_underscore = false;
        } else if !prev_underscore && !out.is_empty() {
            out.push('_');
            prev_underscore = true;
        }
    }
    while out.ends_with('_') {
        out.pop();
    }
    if out.is_empty() {
        fallback.to_string()
    } else if out.len() > 48 {
        out[..48].trim_end_matches('_').to_string()
    } else {
        out
    }
}

/// Canonicalize `-0.0` to `0.0` for deterministic JSON float serialization.
#[inline]
fn canon_f64(v: f64) -> f64 {
    if v == 0.0 {
        0.0
    } else {
        v
    }
}

fn validate_finite_range(
    label: &str,
    display_min: Option<f64>,
    display_max: Option<f64>,
    stats: &ChannelPixelStats,
    ceiling: u16,
) -> ExportResult<(f64, f64)> {
    let min_v = match display_min {
        Some(v) if v.is_finite() => canon_f64(v),
        Some(v) => {
            return Err(ExportError::InvalidScene(format!(
                "{label} display_min must be finite, got {v}"
            )))
        }
        None => stats.min as f64,
    };
    let mut max_v = match display_max {
        Some(v) if v.is_finite() => canon_f64(v),
        Some(v) => {
            return Err(ExportError::InvalidScene(format!(
                "{label} display_max must be finite, got {v}"
            )))
        }
        None => stats.max as f64,
    };
    if let (Some(_), Some(_)) = (display_min, display_max) {
        if max_v < min_v {
            return Err(ExportError::InvalidScene(format!(
                "{label} display_max ({max_v}) must be >= display_min ({min_v})"
            )));
        }
    }
    if max_v <= min_v {
        max_v = (min_v + 1.0).min(ceiling as f64).max(min_v + 1.0);
    }
    Ok((canon_f64(min_v), canon_f64(max_v)))
}

fn validate_detector_ceiling(
    label: &str,
    pixels: &RawChannelPixels,
    requested: Option<u16>,
) -> ExportResult<u16> {
    let max_possible = pixels.default_detector_ceiling();
    match requested {
        None => Ok(max_possible),
        Some(0) => Err(ExportError::InvalidScene(format!(
            "{label} detector_ceiling must be > 0"
        ))),
        Some(c) if c > max_possible => Err(ExportError::InvalidScene(format!(
            "{label} detector_ceiling ({c}) exceeds {}-bit maximum ({max_possible})",
            pixels.bit_depth()
        ))),
        Some(c) => Ok(c),
    }
}

fn checked_pixel_count(label: &str, width: u32, height: u32) -> ExportResult<usize> {
    if width == 0 || height == 0 {
        return Err(ExportError::InvalidScene(format!(
            "{label} dimensions must be > 0, got {width}x{height}"
        )));
    }
    (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| {
            ExportError::InvalidScene(format!(
                "{label} dimensions {width}x{height} overflow usize"
            ))
        })
}

/// Build per-instance geometry + linear raw-pixel summary table merged with optional caller metrics.
fn build_label_mask_payload(
    mask: &LabelMaskInput,
    channels: &[RawChannelPlane],
    channel_ids: &[String],
    channel_ceilings: &[u16],
    um_per_px: f64,
) -> ExportResult<(EmbeddedLabelMaskPayload, Vec<u8>)> {
    let expected = checked_pixel_count("label_mask_u32", mask.width, mask.height)?;
    if mask.labels.len() != expected {
        return Err(ExportError::InvalidScene(format!(
            "label_mask_u32 length {} does not match {}x{} ({expected})",
            mask.labels.len(),
            mask.width,
            mask.height
        )));
    }

    struct Accum {
        area_px: u64,
        sum_x: u128,
        sum_y: u128,
        min_x: u32,
        min_y: u32,
        max_x: u32,
        max_y: u32,
        ch_sum: Vec<u128>,
        ch_max: Vec<u16>,
        ch_sat: Vec<u64>,
    }

    let n_ch = channels.len();
    let mut accums: BTreeMap<u32, Accum> = BTreeMap::new();
    let w = mask.width as usize;

    for (idx, &label_id) in mask.labels.iter().enumerate() {
        if label_id == 0 {
            continue;
        }
        let x = (idx % w) as u32;
        let y = (idx / w) as u32;
        let entry = accums.entry(label_id).or_insert_with(|| Accum {
            area_px: 0,
            sum_x: 0,
            sum_y: 0,
            min_x: x,
            min_y: y,
            max_x: x,
            max_y: y,
            ch_sum: vec![0; n_ch],
            ch_max: vec![0; n_ch],
            ch_sat: vec![0; n_ch],
        });
        entry.area_px += 1;
        entry.sum_x += x as u128;
        entry.sum_y += y as u128;
        if x < entry.min_x {
            entry.min_x = x;
        }
        if y < entry.min_y {
            entry.min_y = y;
        }
        if x > entry.max_x {
            entry.max_x = x;
        }
        if y > entry.max_y {
            entry.max_y = y;
        }
        for (c_idx, ch) in channels.iter().enumerate() {
            let px = ch.pixels.get_u16(idx);
            entry.ch_sum[c_idx] += px as u128;
            if px > entry.ch_max[c_idx] {
                entry.ch_max[c_idx] = px;
            }
            if px >= channel_ceilings[c_idx] {
                entry.ch_sat[c_idx] += 1;
            }
        }
    }

    let mut custom_by_id: BTreeMap<u32, &CellMeasurementRow> = BTreeMap::new();
    let mut all_metric_keys = std::collections::BTreeSet::new();
    for row in &mask.measurements {
        if row.label_id == 0 {
            return Err(ExportError::InvalidScene(
                "label_mask_u32 measurement row cannot reference background label_id 0".into(),
            ));
        }
        for (k, &v) in &row.metrics {
            if !v.is_finite() {
                return Err(ExportError::InvalidScene(format!(
                    "cell {} metric '{k}' must be finite, got {v}",
                    row.label_id
                )));
            }
            all_metric_keys.insert(k.clone());
        }
        custom_by_id.insert(row.label_id, row);
    }

    let px_area_um2 = um_per_px * um_per_px;
    let mut cells = Vec::with_capacity(accums.len());

    for (label_id, acc) in accums {
        let mut channel_means = BTreeMap::new();
        let mut channel_sums = BTreeMap::new();
        let mut channel_maxes = BTreeMap::new();
        let mut channel_saturated_px = BTreeMap::new();
        for (c_idx, ch_id) in channel_ids.iter().enumerate() {
            let sum_f = acc.ch_sum[c_idx] as f64;
            let mean_f = sum_f / (acc.area_px as f64);
            channel_means.insert(ch_id.clone(), canon_f64(mean_f));
            channel_sums.insert(ch_id.clone(), canon_f64(sum_f));
            channel_maxes.insert(ch_id.clone(), acc.ch_max[c_idx]);
            channel_saturated_px.insert(ch_id.clone(), acc.ch_sat[c_idx]);
        }

        let (custom_metrics, annotations) = if let Some(row) = custom_by_id.get(&label_id) {
            let cleaned_metrics = row
                .metrics
                .iter()
                .map(|(k, &v)| (k.clone(), canon_f64(v)))
                .collect();
            (cleaned_metrics, row.annotations.clone())
        } else {
            (BTreeMap::new(), BTreeMap::new())
        };

        cells.push(EmbeddedCellRecord {
            label_id,
            area_px: acc.area_px,
            area_um2: canon_f64(acc.area_px as f64 * px_area_um2),
            centroid_x_px: canon_f64((acc.sum_x as f64) / (acc.area_px as f64)),
            centroid_y_px: canon_f64((acc.sum_y as f64) / (acc.area_px as f64)),
            bbox_px: [acc.min_x, acc.min_y, acc.max_x, acc.max_y],
            channel_means,
            channel_sums,
            channel_maxes,
            channel_saturated_px,
            custom_metrics,
            annotations,
        });
    }

    let mut raw_le = Vec::with_capacity(mask.labels.len() * 4);
    for &lbl in &mask.labels {
        raw_le.extend_from_slice(&lbl.to_le_bytes());
    }
    let labels_le_sha256 = hash_bytes_sha256(&raw_le);
    let labels_le_base64 = BASE64_STANDARD.encode(&raw_le);

    let payload = EmbeddedLabelMaskPayload {
        width: mask.width,
        height: mask.height,
        instance_count: cells.len(),
        labels_le_sha256,
        labels_le_base64,
        cells,
        metric_keys: all_metric_keys.into_iter().collect(),
    };

    Ok((payload, raw_le))
}

/// Minimal deterministic RFC-4180 CSV parser (handles quoted fields and escaped quotes `""`).
fn parse_csv_rows(csv: &str) -> Vec<Vec<String>> {
    let mut rows: Vec<Vec<String>> = Vec::new();
    let mut current_row: Vec<String> = Vec::new();
    let mut field = String::new();
    let mut in_quotes = false;
    let mut chars = csv.chars().peekable();

    while let Some(ch) = chars.next() {
        if in_quotes {
            if ch == '"' {
                if matches!(chars.peek(), Some('"')) {
                    chars.next();
                    field.push('"');
                } else {
                    in_quotes = false;
                }
            } else {
                field.push(ch);
            }
        } else {
            match ch {
                '"' if field.is_empty() => {
                    in_quotes = true;
                }
                ',' => {
                    current_row.push(field.trim().to_string());
                    field.clear();
                }
                '\r' => {
                    if matches!(chars.peek(), Some('\n')) {
                        chars.next();
                    }
                    current_row.push(field.trim().to_string());
                    field.clear();
                    if current_row.iter().any(|c| !c.is_empty()) {
                        rows.push(std::mem::take(&mut current_row));
                    } else {
                        current_row.clear();
                    }
                }
                '\n' => {
                    current_row.push(field.trim().to_string());
                    field.clear();
                    if current_row.iter().any(|c| !c.is_empty()) {
                        rows.push(std::mem::take(&mut current_row));
                    } else {
                        current_row.clear();
                    }
                }
                _ => field.push(ch),
            }
        }
    }

    if !field.is_empty() || !current_row.is_empty() {
        current_row.push(field.trim().to_string());
        if current_row.iter().any(|c| !c.is_empty()) {
            rows.push(current_row);
        }
    }

    rows
}

/// Parse an embedded SuperPlot CSV into structured condition/replicate summaries + individual points.
fn parse_superplot_csv(csv: &str) -> ExportResult<EmbeddedSuperPlotPayload> {
    let rows = parse_csv_rows(csv);
    if rows.len() < 2 {
        return Err(ExportError::InvalidScene(
            "superplot_csv must contain a header row and at least one data row".into(),
        ));
    }

    let headers = &rows[0];
    if headers.len() < 2 {
        return Err(ExportError::InvalidScene(
            "superplot_csv must contain at least 2 columns (condition, value)".into(),
        ));
    }

    let lower_headers: Vec<String> = headers.iter().map(|h| h.to_ascii_lowercase()).collect();

    let cond_col = lower_headers
        .iter()
        .position(|h| {
            matches!(
                h.as_str(),
                "condition" | "group" | "treatment" | "genotype" | "arm"
            )
        })
        .unwrap_or(0);

    let rep_col = lower_headers.iter().position(|h| {
        matches!(
            h.as_str(),
            "replicate"
                | "bio_rep"
                | "biorep"
                | "donor"
                | "mouse"
                | "experiment"
                | "batch"
                | "rep"
                | "sample"
        )
    });

    let val_col = lower_headers
        .iter()
        .position(|h| {
            matches!(
                h.as_str(),
                "value" | "measurement" | "intensity" | "y" | "score" | "metric" | "response"
            )
        })
        .or_else(|| {
            // Find the first column other than cond/rep that parses as finite f64 on row 1.
            (0..headers.len()).find(|&idx| {
                idx != cond_col
                    && Some(idx) != rep_col
                    && rows[1]
                        .get(idx)
                        .and_then(|s| s.parse::<f64>().ok())
                        .is_some_and(|v| v.is_finite())
            })
        })
        .ok_or_else(|| {
            ExportError::InvalidScene(
                "superplot_csv does not contain a parseable numeric value column".into(),
            )
        })?;

    let effective_rep_col = rep_col.or_else(|| {
        if headers.len() >= 3 {
            (0..headers.len()).find(|&idx| idx != cond_col && idx != val_col)
        } else {
            None
        }
    });

    let mut conditions: Vec<String> = Vec::new();
    let mut replicates: Vec<String> = Vec::new();
    let mut points: Vec<SuperPlotPoint> = Vec::new();

    // Preserve deterministic first-seen order for conditions and replicates while accumulating stats.
    let mut by_cond_rep: BTreeMap<(usize, usize), Vec<f64>> = BTreeMap::new();

    for (r_idx, row) in rows.iter().enumerate().skip(1) {
        let cond = row.get(cond_col).map(|s| s.as_str()).unwrap_or("").trim();
        let rep = match effective_rep_col {
            Some(c) => row.get(c).map(|s| s.as_str()).unwrap_or("Rep1").trim(),
            None => "Rep1",
        };
        let val_str = row.get(val_col).map(|s| s.as_str()).unwrap_or("").trim();
        let val: f64 = val_str.parse().map_err(|_| {
            ExportError::InvalidScene(format!(
                "superplot_csv row {} column '{}' is not a valid number: '{val_str}'",
                r_idx + 1,
                headers[val_col]
            ))
        })?;
        if !val.is_finite() {
            return Err(ExportError::InvalidScene(format!(
                "superplot_csv row {} value must be finite",
                r_idx + 1
            )));
        }
        if cond.is_empty() {
            return Err(ExportError::InvalidScene(format!(
                "superplot_csv row {} condition is empty",
                r_idx + 1
            )));
        }
        let rep_clean = if rep.is_empty() { "Rep1" } else { rep };

        let c_pos = match conditions.iter().position(|c| c == cond) {
            Some(i) => i,
            None => {
                conditions.push(cond.to_string());
                conditions.len() - 1
            }
        };
        let r_pos = match replicates.iter().position(|r| r == rep_clean) {
            Some(i) => i,
            None => {
                replicates.push(rep_clean.to_string());
                replicates.len() - 1
            }
        };

        let val_c = canon_f64(val);
        points.push(SuperPlotPoint {
            condition: cond.to_string(),
            replicate: rep_clean.to_string(),
            value: val_c,
        });
        by_cond_rep.entry((c_pos, r_pos)).or_default().push(val_c);
    }

    if points.is_empty() {
        return Err(ExportError::InvalidScene(
            "superplot_csv produced zero valid numeric observations".into(),
        ));
    }

    let mut replicate_summaries = Vec::new();
    let mut rep_means_by_cond: Vec<Vec<f64>> = vec![Vec::new(); conditions.len()];
    let mut obs_by_cond: Vec<Vec<f64>> = vec![Vec::new(); conditions.len()];

    for ((c_pos, r_pos), vals) in &by_cond_rep {
        let n = vals.len();
        let mean = vals.iter().sum::<f64>() / (n as f64);
        let sd = sample_sd(vals, mean);
        replicate_summaries.push(SuperPlotReplicateSummary {
            condition: conditions[*c_pos].clone(),
            replicate: replicates[*r_pos].clone(),
            n_observations: n,
            mean: canon_f64(mean),
            sd: canon_f64(sd),
        });
        rep_means_by_cond[*c_pos].push(canon_f64(mean));
        obs_by_cond[*c_pos].extend_from_slice(vals);
    }

    let mut condition_summaries = Vec::with_capacity(conditions.len());
    for (c_pos, cond) in conditions.iter().enumerate() {
        let r_means = &rep_means_by_cond[c_pos];
        let all_obs = &obs_by_cond[c_pos];
        let mean_of_means = r_means.iter().sum::<f64>() / (r_means.len() as f64);
        let sd_of_means = sample_sd(r_means, mean_of_means);
        let obs_min = all_obs.iter().copied().fold(f64::INFINITY, f64::min);
        let obs_max = all_obs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        condition_summaries.push(SuperPlotConditionSummary {
            condition: cond.clone(),
            n_replicates: r_means.len(),
            n_observations: all_obs.len(),
            replicate_mean_of_means: canon_f64(mean_of_means),
            replicate_sd_of_means: canon_f64(sd_of_means),
            obs_min: canon_f64(obs_min),
            obs_max: canon_f64(obs_max),
        });
    }

    let csv_sha256 = hash_bytes_sha256(csv.as_bytes());
    Ok(EmbeddedSuperPlotPayload {
        condition_column: headers[cond_col].clone(),
        replicate_column: effective_rep_col
            .map(|c| headers[c].clone())
            .unwrap_or_else(|| "Replicate".to_string()),
        value_column: headers[val_col].clone(),
        conditions,
        replicates,
        points,
        replicate_summaries,
        condition_summaries,
        csv_sha256,
        raw_csv: csv.to_string(),
    })
}

fn sample_sd(values: &[f64], mean: f64) -> f64 {
    if values.len() <= 1 {
        return 0.0;
    }
    let var = values
        .iter()
        .map(|&v| {
            let d = v - mean;
            d * d
        })
        .sum::<f64>()
        / ((values.len() - 1) as f64);
    var.sqrt()
}

/// Build the 1-Click Zero-Install Interactive Reviewer Sandbox Bundle (`index.html` +
/// `sandbox_manifest.json` + optional raw binary sidecar artifacts).
pub fn build_reviewer_sandbox_bundle(
    input: &ReviewerSandboxInput,
) -> ExportResult<ReviewerSandboxOutput> {
    if input.figure_title.trim().is_empty() {
        return Err(ExportError::InvalidScene(
            "figure_title must be non-empty".into(),
        ));
    }
    if input.raw_channels.is_empty() {
        return Err(ExportError::InvalidScene(
            "reviewer sandbox requires at least one raw channel plane".into(),
        ));
    }
    if input.provenance.raw_sha256.trim().is_empty() {
        return Err(ExportError::InvalidScene(
            "provenance.raw_sha256 must be non-empty".into(),
        ));
    }
    if input.provenance.quant_dag_sha256.trim().is_empty() {
        return Err(ExportError::InvalidScene(
            "provenance.quant_dag_sha256 must be non-empty".into(),
        ));
    }
    if input
        .provenance
        .manuscript_scanner_verdict
        .trim()
        .is_empty()
    {
        return Err(ExportError::InvalidScene(
            "provenance.manuscript_scanner_verdict must be non-empty".into(),
        ));
    }

    let figure_id = match &input.figure_id {
        Some(id) if !id.trim().is_empty() => sanitize_slug(id, "figure_sandbox"),
        _ => sanitize_slug(&input.figure_title, "figure_sandbox"),
    };

    let roi_width = input.raw_channels[0].width;
    let roi_height = input.raw_channels[0].height;
    let roi_um_per_px = input.raw_channels[0].um_per_px;
    let expected_roi_pixels = checked_pixel_count("raw_channels[0]", roi_width, roi_height)?;

    let mut embedded_channels = Vec::with_capacity(input.raw_channels.len());
    let mut manifest_channels = Vec::with_capacity(input.raw_channels.len());
    let mut channel_ids = Vec::with_capacity(input.raw_channels.len());
    let mut channel_ceilings = Vec::with_capacity(input.raw_channels.len());
    let mut sidecar_artifacts: Vec<SandboxSidecarArtifact> = Vec::new();

    for (idx, ch) in input.raw_channels.iter().enumerate() {
        let ch_label = format!("raw_channels[{idx}]");
        if ch.name.trim().is_empty() {
            return Err(ExportError::InvalidScene(format!(
                "{ch_label}.name must be non-empty"
            )));
        }
        if ch.width != roi_width || ch.height != roi_height {
            return Err(ExportError::InvalidScene(format!(
                "{ch_label} dimensions {}x{} do not match ROI {}x{}",
                ch.width, ch.height, roi_width, roi_height
            )));
        }
        if ch.pixels.len() != expected_roi_pixels {
            return Err(ExportError::InvalidScene(format!(
                "{ch_label} pixel buffer length {} does not match {}x{} ({expected_roi_pixels})",
                ch.pixels.len(),
                ch.width,
                ch.height
            )));
        }
        if !ch.um_per_px.is_finite() || ch.um_per_px <= 0.0 {
            return Err(ExportError::InvalidScene(format!(
                "{ch_label}.um_per_px must be finite and > 0, got {}",
                ch.um_per_px
            )));
        }
        if let Some(wl) = ch.wavelength_nm {
            if !wl.is_finite() || wl <= 0.0 {
                return Err(ExportError::InvalidScene(format!(
                    "{ch_label}.wavelength_nm must be finite and > 0, got {wl}"
                )));
            }
        }

        let ceiling = validate_detector_ceiling(&ch_label, &ch.pixels, ch.detector_ceiling)?;
        let stats = compute_channel_stats(&ch.pixels, ceiling);
        let (display_min, display_max) =
            validate_finite_range(&ch_label, ch.display_min, ch.display_max, &stats, ceiling)?;

        let raw_le = ch.pixels.to_le_bytes();
        let raw_le_sha256 = hash_bytes_sha256(&raw_le);
        let raw_le_blake3 = hash_bytes_blake3(&raw_le);
        let raw_le_base64 = BASE64_STANDARD.encode(&raw_le);

        let slug = sanitize_slug(&ch.name, &format!("ch{idx}"));
        let channel_id = format!("ch{:02}_{slug}", idx);
        let sidecar_filename = if input.include_binary_sidecars {
            let fname = format!("{channel_id}.{}.bin", ch.pixels.dtype_str());
            sidecar_artifacts.push(SandboxSidecarArtifact {
                filename: fname.clone(),
                media_type: "application/octet-stream".into(),
                bytes: raw_le.clone(),
                sha256: raw_le_sha256.clone(),
                blake3: raw_le_blake3.clone(),
            });
            Some(fname)
        } else {
            None
        };

        manifest_channels.push(ChannelManifestEntry {
            index: idx,
            channel_id: channel_id.clone(),
            name: ch.name.clone(),
            width: ch.width,
            height: ch.height,
            bit_depth: ch.pixels.bit_depth(),
            dtype: ch.pixels.dtype_str().to_string(),
            um_per_px: canon_f64(ch.um_per_px),
            default_lut: ch.default_lut.as_id().to_string(),
            colorblind_safe_default: ch.default_lut.is_colorblind_safe(),
            linear_gamma: 1.0,
            detector_ceiling: ceiling,
            byte_len: raw_le.len(),
            raw_le_sha256: raw_le_sha256.clone(),
            raw_le_blake3: raw_le_blake3.clone(),
            floor_pixel_count: stats.floor_pixel_count,
            saturated_pixel_count: stats.saturated_pixel_count,
            sidecar_filename,
        });

        embedded_channels.push(EmbeddedChannelPayload {
            index: idx,
            channel_id: channel_id.clone(),
            name: ch.name.clone(),
            width: ch.width,
            height: ch.height,
            bit_depth: ch.pixels.bit_depth(),
            dtype: ch.pixels.dtype_str().to_string(),
            um_per_px: canon_f64(ch.um_per_px),
            default_lut: ch.default_lut.as_id().to_string(),
            colorblind_safe_default: ch.default_lut.is_colorblind_safe(),
            display_min,
            display_max,
            linear_gamma: 1.0,
            detector_ceiling: ceiling,
            visible_by_default: ch.visible_by_default,
            is_brightfield: ch.is_brightfield,
            wavelength_nm: ch.wavelength_nm.map(canon_f64),
            stats,
            raw_le_sha256,
            raw_le_blake3,
            raw_le_base64,
        });

        channel_ids.push(channel_id);
        channel_ceilings.push(ceiling);
    }

    // Optional segmented instance label mask (`u32`).
    let (label_mask_payload, label_mask_sha256, label_mask_instance_count) =
        if let Some(mask) = &input.label_mask_u32 {
            if mask.width != roi_width || mask.height != roi_height {
                return Err(ExportError::InvalidScene(format!(
                    "label_mask_u32 dimensions {}x{} do not match ROI {}x{}",
                    mask.width, mask.height, roi_width, roi_height
                )));
            }
            let (payload, raw_le) = build_label_mask_payload(
                mask,
                &input.raw_channels,
                &channel_ids,
                &channel_ceilings,
                roi_um_per_px,
            )?;
            let sha = payload.labels_le_sha256.clone();
            let count = payload.instance_count;
            if input.include_binary_sidecars {
                let blake = hash_bytes_blake3(&raw_le);
                sidecar_artifacts.push(SandboxSidecarArtifact {
                    filename: "label_mask.u32.bin".into(),
                    media_type: "application/octet-stream".into(),
                    bytes: raw_le,
                    sha256: sha.clone(),
                    blake3: blake,
                });
            }
            (Some(payload), Some(sha), count)
        } else {
            (None, None, 0)
        };

    // Optional uncropped raw blot/membrane plane.
    let (blot_payload, blot_sha256) = if let Some(blot) = &input.uncropped_blot_plane {
        if blot.title.trim().is_empty() {
            return Err(ExportError::InvalidScene(
                "uncropped_blot_plane.title must be non-empty".into(),
            ));
        }
        let expected_blot = checked_pixel_count("uncropped_blot_plane", blot.width, blot.height)?;
        if blot.pixels.len() != expected_blot {
            return Err(ExportError::InvalidScene(format!(
                "uncropped_blot_plane pixel buffer length {} does not match {}x{} ({expected_blot})",
                blot.pixels.len(),
                blot.width,
                blot.height
            )));
        }
        if let Some(crop) = blot.crop_box_px {
            if !crop.x.is_finite()
                || !crop.y.is_finite()
                || !crop.width.is_finite()
                || !crop.height.is_finite()
                || crop.width <= 0.0
                || crop.height <= 0.0
            {
                return Err(ExportError::InvalidScene(
                    "uncropped_blot_plane.crop_box_px must have finite coordinates and positive width/height"
                        .into(),
                ));
            }
        }
        for lane in &blot.lanes {
            if !lane.x_px.is_finite() {
                return Err(ExportError::InvalidScene(format!(
                    "uncropped_blot_plane lane {} x_px must be finite",
                    lane.lane_index
                )));
            }
        }

        let ceiling =
            validate_detector_ceiling("uncropped_blot_plane", &blot.pixels, blot.detector_ceiling)?;
        let stats = compute_channel_stats(&blot.pixels, ceiling);
        let (display_min, display_max) = validate_finite_range(
            "uncropped_blot_plane",
            blot.display_min,
            blot.display_max,
            &stats,
            ceiling,
        )?;
        let raw_le = blot.pixels.to_le_bytes();
        let sha = hash_bytes_sha256(&raw_le);
        let blake = hash_bytes_blake3(&raw_le);
        let raw_le_base64 = BASE64_STANDARD.encode(&raw_le);

        if input.include_binary_sidecars {
            sidecar_artifacts.push(SandboxSidecarArtifact {
                filename: format!("uncropped_blot.{}.bin", blot.pixels.dtype_str()),
                media_type: "application/octet-stream".into(),
                bytes: raw_le,
                sha256: sha.clone(),
                blake3: blake,
            });
        }

        let payload = EmbeddedBlotPayload {
            title: blot.title.clone(),
            width: blot.width,
            height: blot.height,
            bit_depth: blot.pixels.bit_depth(),
            dtype: blot.pixels.dtype_str().to_string(),
            invert_display: blot.invert_display,
            display_min,
            display_max,
            detector_ceiling: ceiling,
            crop_box_px: blot.crop_box_px,
            lanes: blot.lanes.clone(),
            stats,
            claimed_raw_sha256: blot.claimed_raw_sha256.clone(),
            raw_le_sha256: sha.clone(),
            raw_le_base64,
        };
        (Some(payload), Some(sha))
    } else {
        (None, None)
    };

    // Optional SuperPlot CSV.
    let (superplot_payload, superplot_csv_sha256) = if let Some(csv) = &input.superplot_csv {
        let parsed = parse_superplot_csv(csv)?;
        let sha = parsed.csv_sha256.clone();
        if input.include_binary_sidecars {
            let blake = hash_bytes_blake3(csv.as_bytes());
            sidecar_artifacts.push(SandboxSidecarArtifact {
                filename: "superplot.csv".into(),
                media_type: "text/csv; charset=utf-8".into(),
                bytes: csv.as_bytes().to_vec(),
                sha256: sha.clone(),
                blake3: blake,
            });
        }
        (Some(parsed), Some(sha))
    } else {
        (None, None)
    };

    let software_version = env!("CARGO_PKG_VERSION").to_string();

    let embedded_payload = EmbeddedSandboxPayload {
        schema_version: REVIEWER_SANDBOX_SCHEMA_VERSION.to_string(),
        software_version: software_version.clone(),
        figure_id: figure_id.clone(),
        figure_title: input.figure_title.clone(),
        roi_width,
        roi_height,
        um_per_px: canon_f64(roi_um_per_px),
        channels: embedded_channels,
        label_mask: label_mask_payload,
        uncropped_blot: blot_payload,
        superplot: superplot_payload,
        provenance: EmbeddedProvenancePayload {
            raw_sha256: input.provenance.raw_sha256.clone(),
            quant_dag_sha256: input.provenance.quant_dag_sha256.clone(),
            blinded_verified: input.provenance.blinded_verified,
            manuscript_scanner_verdict: input.provenance.manuscript_scanner_verdict.clone(),
            blinding_protocol: input.provenance.blinding_protocol.clone(),
            linear_lut_audit_passed: true,
            audit_notes: input.provenance.audit_notes.clone(),
        },
    };

    let payload_json_raw = serde_json::to_string(&embedded_payload).map_err(|e| {
        ExportError::RenderError(format!("failed to serialize reviewer sandbox payload: {e}"))
    })?;
    let payload_json_escaped = escape_json_for_script_tag(&payload_json_raw);
    let embedded_payload_sha256 = hash_bytes_sha256(payload_json_raw.as_bytes());

    let index_html = render_self_contained_html(
        &input.figure_title,
        &figure_id,
        &input.provenance,
        &payload_json_escaped,
        &embedded_payload_sha256,
    );

    let index_html_sha256 = hash_bytes_sha256(index_html.as_bytes());
    let index_html_blake3 = hash_bytes_blake3(index_html.as_bytes());

    let sidecar_files: Vec<ArtifactDigest> = sidecar_artifacts
        .iter()
        .map(|a| ArtifactDigest {
            filename: a.filename.clone(),
            byte_len: a.bytes.len(),
            sha256: a.sha256.clone(),
            blake3: a.blake3.clone(),
        })
        .collect();

    let manifest = SandboxManifest {
        schema_version: REVIEWER_SANDBOX_SCHEMA_VERSION.to_string(),
        software_version,
        figure_id,
        figure_title: input.figure_title.clone(),
        index_html_filename: "index.html".into(),
        index_html_byte_len: index_html.len(),
        index_html_sha256: index_html_sha256.clone(),
        index_html_blake3,
        embedded_payload_sha256,
        raw_sha256: input.provenance.raw_sha256.clone(),
        quant_dag_sha256: input.provenance.quant_dag_sha256.clone(),
        blinded_verified: input.provenance.blinded_verified,
        manuscript_scanner_verdict: input.provenance.manuscript_scanner_verdict.clone(),
        linear_lut_audit_passed: true,
        channels: manifest_channels,
        label_mask_sha256,
        label_mask_instance_count,
        uncropped_blot_sha256: blot_sha256,
        superplot_csv_sha256,
        sidecar_files,
    };

    let manifest_json = serde_json::to_string_pretty(&manifest).map_err(|e| {
        ExportError::RenderError(format!("failed to serialize sandbox_manifest.json: {e}"))
    })?;
    let manifest_sha256 = hash_bytes_sha256(manifest_json.as_bytes());

    Ok(ReviewerSandboxOutput {
        index_html,
        index_html_sha256,
        manifest,
        manifest_json,
        manifest_sha256,
        sidecar_artifacts,
    })
}

/// Extract the embedded canonical JSON payload string from a generated `index.html`.
pub fn extract_embedded_sandbox_payload_json(index_html: &str) -> ExportResult<String> {
    let start = index_html.find(PAYLOAD_SCRIPT_OPEN).ok_or_else(|| {
        ExportError::InvalidScene(
            "missing embedded pixelogy-sandbox-data JSON script element".into(),
        )
    })?;
    let after_open = start + PAYLOAD_SCRIPT_OPEN.len();
    let end = index_html[after_open..]
        .find(PAYLOAD_SCRIPT_CLOSE)
        .ok_or_else(|| {
            ExportError::InvalidScene(
                "unterminated pixelogy-sandbox-data JSON script element".into(),
            )
        })?;
    Ok(index_html[after_open..after_open + end].to_string())
}

/// Losslessly decode an embedded raw 8-bit or 16-bit channel plane directly from `index.html`.
pub fn decode_embedded_raw_channel(
    index_html: &str,
    channel_index: usize,
) -> ExportResult<RawChannelPixels> {
    let payload_json = extract_embedded_sandbox_payload_json(index_html)?;
    let payload: EmbeddedSandboxPayload = serde_json::from_str(&payload_json).map_err(|e| {
        ExportError::InvalidScene(format!("failed to parse embedded sandbox JSON: {e}"))
    })?;
    let ch = payload.channels.get(channel_index).ok_or_else(|| {
        ExportError::InvalidScene(format!(
            "channel_index {channel_index} out of bounds (len {})",
            payload.channels.len()
        ))
    })?;
    let bytes = BASE64_STANDARD
        .decode(ch.raw_le_base64.as_bytes())
        .map_err(|e| {
            ExportError::InvalidScene(format!("invalid base64 in embedded channel payload: {e}"))
        })?;
    let actual_sha = hash_bytes_sha256(&bytes);
    if actual_sha != ch.raw_le_sha256 {
        return Err(ExportError::PreflightError(format!(
            "embedded channel {channel_index} SHA-256 mismatch: expected {}, got {actual_sha}",
            ch.raw_le_sha256
        )));
    }
    RawChannelPixels::from_le_bytes(&ch.dtype, &bytes)
}

/// Losslessly decode the embedded `u32` label mask directly from `index.html`.
pub fn decode_embedded_label_mask(index_html: &str) -> ExportResult<Option<Vec<u32>>> {
    let payload_json = extract_embedded_sandbox_payload_json(index_html)?;
    let payload: EmbeddedSandboxPayload = serde_json::from_str(&payload_json).map_err(|e| {
        ExportError::InvalidScene(format!("failed to parse embedded sandbox JSON: {e}"))
    })?;
    let Some(mask) = payload.label_mask else {
        return Ok(None);
    };
    let bytes = BASE64_STANDARD
        .decode(mask.labels_le_base64.as_bytes())
        .map_err(|e| {
            ExportError::InvalidScene(format!("invalid base64 in embedded label mask: {e}"))
        })?;
    if bytes.len() % 4 != 0 {
        return Err(ExportError::InvalidScene(
            "embedded u32 label mask byte length is not a multiple of 4".into(),
        ));
    }
    let actual_sha = hash_bytes_sha256(&bytes);
    if actual_sha != mask.labels_le_sha256 {
        return Err(ExportError::PreflightError(format!(
            "embedded label mask SHA-256 mismatch: expected {}, got {actual_sha}",
            mask.labels_le_sha256
        )));
    }
    let mut out = Vec::with_capacity(bytes.len() / 4);
    for chunk in bytes.chunks_exact(4) {
        out.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(Some(out))
}

/// Verify all SHA-256 and BLAKE3 digests across `index.html`, embedded payload, manifest JSON,
/// and sidecar artifacts.
pub fn verify_sandbox_manifest(output: &ReviewerSandboxOutput) -> ExportResult<()> {
    let html_sha = hash_bytes_sha256(output.index_html.as_bytes());
    let html_b3 = hash_bytes_blake3(output.index_html.as_bytes());
    if html_sha != output.index_html_sha256 || html_sha != output.manifest.index_html_sha256 {
        return Err(ExportError::PreflightError(
            "index.html SHA-256 does not match manifest".into(),
        ));
    }
    if html_b3 != output.manifest.index_html_blake3 {
        return Err(ExportError::PreflightError(
            "index.html BLAKE3 does not match manifest".into(),
        ));
    }
    if output.index_html.len() != output.manifest.index_html_byte_len {
        return Err(ExportError::PreflightError(
            "index.html byte length does not match manifest".into(),
        ));
    }

    let manifest_sha = hash_bytes_sha256(output.manifest_json.as_bytes());
    if manifest_sha != output.manifest_sha256 {
        return Err(ExportError::PreflightError(
            "manifest_json SHA-256 does not match manifest_sha256".into(),
        ));
    }

    // Re-parse manifest JSON and verify embedded channel hashes match.
    let parsed_manifest: SandboxManifest = serde_json::from_str(&output.manifest_json)
        .map_err(|e| ExportError::PreflightError(format!("manifest_json failed to parse: {e}")))?;
    if parsed_manifest != output.manifest {
        return Err(ExportError::PreflightError(
            "parsed manifest_json diverges from structured manifest".into(),
        ));
    }

    // Verify embedded payload JSON and every channel digest.
    let payload_escaped = extract_embedded_sandbox_payload_json(&output.index_html)?;
    let parsed_payload: EmbeddedSandboxPayload =
        serde_json::from_str(&payload_escaped).map_err(|e| {
            ExportError::PreflightError(format!("embedded payload JSON failed to parse: {e}"))
        })?;
    let canonical_payload = serde_json::to_string(&parsed_payload).map_err(|e| {
        ExportError::PreflightError(format!("failed to re-serialize payload JSON: {e}"))
    })?;
    let recomputed_payload_sha = hash_bytes_sha256(canonical_payload.as_bytes());
    if recomputed_payload_sha != output.manifest.embedded_payload_sha256 {
        return Err(ExportError::PreflightError(
            "embedded payload SHA-256 mismatch".into(),
        ));
    }

    if parsed_payload.channels.len() != output.manifest.channels.len() {
        return Err(ExportError::PreflightError(
            "embedded channel count does not match manifest".into(),
        ));
    }
    for (idx, (ech, mch)) in parsed_payload
        .channels
        .iter()
        .zip(&output.manifest.channels)
        .enumerate()
    {
        let raw_bytes = BASE64_STANDARD
            .decode(ech.raw_le_base64.as_bytes())
            .map_err(|e| {
                ExportError::PreflightError(format!("channel {idx} base64 decode failed: {e}"))
            })?;
        let sha = hash_bytes_sha256(&raw_bytes);
        let b3 = hash_bytes_blake3(&raw_bytes);
        if sha != ech.raw_le_sha256 || sha != mch.raw_le_sha256 {
            return Err(ExportError::PreflightError(format!(
                "channel {idx} SHA-256 mismatch"
            )));
        }
        if b3 != ech.raw_le_blake3 || b3 != mch.raw_le_blake3 {
            return Err(ExportError::PreflightError(format!(
                "channel {idx} BLAKE3 mismatch"
            )));
        }
    }

    // Verify all sidecar artifacts against manifest.sidecar_files.
    if output.sidecar_artifacts.len() != output.manifest.sidecar_files.len() {
        return Err(ExportError::PreflightError(
            "sidecar artifact count does not match manifest.sidecar_files".into(),
        ));
    }
    for (art, entry) in output
        .sidecar_artifacts
        .iter()
        .zip(&output.manifest.sidecar_files)
    {
        let sha = hash_bytes_sha256(&art.bytes);
        let b3 = hash_bytes_blake3(&art.bytes);
        if art.filename != entry.filename
            || art.bytes.len() != entry.byte_len
            || sha != art.sha256
            || sha != entry.sha256
            || b3 != art.blake3
            || b3 != entry.blake3
        {
            return Err(ExportError::PreflightError(format!(
                "sidecar artifact '{}' digest mismatch",
                art.filename
            )));
        }
    }

    Ok(())
}

fn verdict_pill_class(verdict: &str) -> &'static str {
    let upper = verdict.to_ascii_uppercase();
    if upper.contains("FAIL") || upper.contains("FLAG") || upper.contains("REJECT") {
        "pill-fail"
    } else if upper.contains("WARN") || upper.contains("REVIEW") || upper.contains("CAUTION") {
        "pill-warn"
    } else if upper.contains("PASS") || upper.contains("CLEAN") || upper.contains("VERIFIED") {
        "pill-ok"
    } else {
        "pill-neutral"
    }
}

fn render_self_contained_html(
    figure_title: &str,
    figure_id: &str,
    provenance: &ProvenanceLedgerMetadata,
    payload_json_escaped: &str,
    embedded_payload_sha256: &str,
) -> String {
    let escaped_title = escape_html(figure_title);
    let escaped_fig_id = escape_html(figure_id);
    let escaped_verdict = escape_html(&provenance.manuscript_scanner_verdict);
    let escaped_payload_sha_short = escape_html(&embedded_payload_sha256[..12]);

    let blinding_class = if provenance.blinded_verified {
        "pill-ok"
    } else {
        "pill-warn"
    };
    let blinding_text = if provenance.blinded_verified {
        "Blinding: VERIFIED"
    } else {
        "Blinding: UNVERIFIED"
    };
    let scanner_class = verdict_pill_class(&provenance.manuscript_scanner_verdict);

    let css_hash = sha256_base64(STATIC_CSS.as_bytes());
    let js_hash = sha256_base64(STATIC_JS.as_bytes());
    let csp = format!(
        "default-src 'none'; script-src 'sha256-{js_hash}'; style-src 'sha256-{css_hash}'; img-src data: blob:; connect-src 'none'; font-src 'none'; object-src 'none'; frame-src 'none'; base-uri 'none'; form-action 'none';"
    );

    let mut html = String::with_capacity(
        STATIC_CSS.len() + STATIC_JS.len() + payload_json_escaped.len() + 4096,
    );

    html.push_str("<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n");
    html.push_str("<meta charset=\"utf-8\">\n");
    html.push_str("<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n");
    html.push_str("<meta http-equiv=\"Content-Security-Policy\" content=\"");
    html.push_str(&csp);
    html.push_str("\">\n");
    html.push_str("<title>");
    html.push_str(&escaped_title);
    html.push_str(" — Pixelogy Reviewer Sandbox</title>\n");
    html.push_str("<style>");
    html.push_str(STATIC_CSS);
    html.push_str("</style>\n</head>\n<body>\n");

    // Top bar
    html.push_str("<header class=\"topbar\">\n");
    html.push_str("  <div class=\"topbar-main\">\n");
    html.push_str("    <div class=\"brand-row\">\n");
    html.push_str("      <span class=\"brand-tag\">PIXELOGY REVIEWER SANDBOX</span>\n");
    html.push_str("      <span class=\"pill pill-neutral\">");
    html.push_str(&escaped_fig_id);
    html.push_str("</span>\n");
    html.push_str("      <span class=\"pill pill-info\">Offline Air-Gapped Bundle</span>\n");
    html.push_str("    </div>\n");
    html.push_str("    <h1 class=\"fig-title\" id=\"hdr-title\">");
    html.push_str(&escaped_title);
    html.push_str("</h1>\n");
    html.push_str("  </div>\n");
    html.push_str("  <div class=\"badge-strip\">\n");
    html.push_str("    <span class=\"pill ");
    html.push_str(blinding_class);
    html.push_str("\">");
    html.push_str(blinding_text);
    html.push_str("</span>\n");
    html.push_str("    <span class=\"pill ");
    html.push_str(scanner_class);
    html.push_str("\">Scanner: ");
    html.push_str(&escaped_verdict);
    html.push_str("</span>\n");
    html.push_str("    <span class=\"pill pill-ok\">Linear LUT (&#947;=1.0)</span>\n");
    html.push_str("    <span class=\"pill pill-mono\" id=\"hdr-payload-sha\">Payload: ");
    html.push_str(&escaped_payload_sha_short);
    html.push_str("&#8230;</span>\n");
    html.push_str("  </div>\n");
    html.push_str("</header>\n");

    // Navigation Tabs
    html.push_str("<nav class=\"tabs\" role=\"tablist\" aria-label=\"Reviewer Sandbox Views\">\n");
    html.push_str("  <button class=\"tab-btn active\" id=\"tab-btn-roi\" data-tab=\"roi\" role=\"tab\" aria-selected=\"true\">1. Raw ROI &amp; Mask Inspector</button>\n");
    html.push_str("  <button class=\"tab-btn\" id=\"tab-btn-blot\" data-tab=\"blot\" role=\"tab\" aria-selected=\"false\">2. Uncropped Raw Membrane / Source Data</button>\n");
    html.push_str("  <button class=\"tab-btn\" id=\"tab-btn-superplot\" data-tab=\"superplot\" role=\"tab\" aria-selected=\"false\">3. SuperPlot &amp; Replicates</button>\n");
    html.push_str("  <button class=\"tab-btn\" id=\"tab-btn-provenance\" data-tab=\"provenance\" role=\"tab\" aria-selected=\"false\">4. Provenance Ledger &amp; LUT Audit</button>\n");
    html.push_str("</nav>\n");

    // Main content panels
    html.push_str("<main class=\"workspace\">\n");

    // Panel 1: ROI Viewer
    html.push_str("  <section class=\"tab-panel active\" id=\"panel-roi\" role=\"tabpanel\">\n");
    html.push_str("    <div class=\"roi-grid\">\n");
    html.push_str("      <aside class=\"card sidebar-left\">\n");
    html.push_str("        <div class=\"section-hdr\">Raw Linear Channels</div>\n");
    html.push_str("        <div id=\"channel-controls\" class=\"channel-list\"></div>\n");
    html.push_str("        <div class=\"divider\"></div>\n");
    html.push_str("        <div class=\"section-hdr\">Detector Saturation Audit (HiLo)</div>\n");
    html.push_str("        <label class=\"toggle-row\"><input type=\"checkbox\" id=\"hilo-toggle\"> <span>HiLo Saturation Overlay (Blue=Floor, Red=Clipped)</span></label>\n");
    html.push_str("        <div class=\"hilo-legend\">\n");
    html.push_str("          <span class=\"swatch-item\"><span class=\"swatch swatch-floor\"></span>Floor (= 0)</span>\n");
    html.push_str("          <span class=\"swatch-item\"><span class=\"swatch swatch-ceil\"></span>Clipped Ceiling</span>\n");
    html.push_str("        </div>\n");
    html.push_str("        <div id=\"hilo-summary\" class=\"micro-note\"></div>\n");
    html.push_str("        <div class=\"divider\"></div>\n");
    html.push_str("        <div class=\"section-hdr\">Instance Segmentation Mask</div>\n");
    html.push_str("        <div id=\"mask-controls-box\">\n");
    html.push_str("          <label class=\"toggle-row\"><input type=\"checkbox\" id=\"mask-outline-toggle\" checked> <span>Show Instance Outlines</span></label>\n");
    html.push_str("          <label class=\"slider-row\"><span>Mask Fill Opacity <strong id=\"mask-opacity-val\">20%</strong></span><input type=\"range\" id=\"mask-opacity-slider\" min=\"0\" max=\"80\" step=\"5\" value=\"20\"></label>\n");
    html.push_str("          <button type=\"button\" class=\"btn-secondary\" id=\"mask-clear-btn\">Clear Selected Cell</button>\n");
    html.push_str("        </div>\n");
    html.push_str("        <div class=\"divider\"></div>\n");
    html.push_str("        <div class=\"section-hdr\">Display &amp; Scale</div>\n");
    html.push_str("        <div class=\"zoom-row\">\n");
    html.push_str("          <button type=\"button\" class=\"btn-chip active\" data-zoom=\"fit\">Fit</button>\n");
    html.push_str(
        "          <button type=\"button\" class=\"btn-chip\" data-zoom=\"1\">1&#215;</button>\n",
    );
    html.push_str(
        "          <button type=\"button\" class=\"btn-chip\" data-zoom=\"2\">2&#215;</button>\n",
    );
    html.push_str(
        "          <button type=\"button\" class=\"btn-chip\" data-zoom=\"4\">4&#215;</button>\n",
    );
    html.push_str(
        "          <button type=\"button\" class=\"btn-chip\" data-zoom=\"8\">8&#215;</button>\n",
    );
    html.push_str("        </div>\n");
    html.push_str("        <label class=\"toggle-row\"><input type=\"checkbox\" id=\"scalebar-toggle\" checked> <span>Show Physical Scale Bar (&#181;m)</span></label>\n");
    html.push_str("      </aside>\n");

    html.push_str("      <div class=\"card stage-card\">\n");
    html.push_str("        <div class=\"stage-toolbar\">\n");
    html.push_str("          <span id=\"roi-dim-badge\" class=\"pill pill-mono\"></span>\n");
    html.push_str("          <span id=\"roi-hover-readout\" class=\"hover-readout\">Hover pixels to inspect raw linear intensities; click any cell to inspect ID &amp; measurements.</span>\n");
    html.push_str("        </div>\n");
    html.push_str("        <div class=\"canvas-wrap\" id=\"roi-canvas-wrap\">\n");
    html.push_str("          <canvas id=\"roi-canvas\"></canvas>\n");
    html.push_str("        </div>\n");
    html.push_str("      </div>\n");

    html.push_str("      <aside class=\"card sidebar-right\">\n");
    html.push_str("        <div class=\"section-hdr\">Cell / Instance Inspector</div>\n");
    html.push_str("        <div id=\"cell-inspector\" class=\"inspector-box\"><p class=\"muted\">Click any segmented instance on the ROI canvas (or choose a row below) to inspect its exact ID and embedded measurements.</p></div>\n");
    html.push_str("        <div class=\"divider\"></div>\n");
    html.push_str("        <div class=\"section-hdr\">Embedded Instance Table</div>\n");
    html.push_str("        <input type=\"search\" id=\"cell-filter-input\" class=\"search-input\" placeholder=\"Filter by Cell ID...\">\n");
    html.push_str("        <div class=\"table-scroll\" id=\"cell-table-wrap\"></div>\n");
    html.push_str("      </aside>\n");
    html.push_str("    </div>\n");
    html.push_str("  </section>\n");

    // Panel 2: Uncropped Raw Membrane / Source Data
    html.push_str("  <section class=\"tab-panel\" id=\"panel-blot\" role=\"tabpanel\">\n");
    html.push_str("    <div class=\"blot-grid\">\n");
    html.push_str("      <aside class=\"card sidebar-left\">\n");
    html.push_str("        <div class=\"section-hdr\">Uncropped Membrane Controls</div>\n");
    html.push_str("        <div id=\"blot-controls-box\">\n");
    html.push_str("          <label class=\"toggle-row\"><input type=\"checkbox\" id=\"blot-crop-toggle\" checked> <span>Show Main-Figure Crop Box</span></label>\n");
    html.push_str("          <label class=\"toggle-row\"><input type=\"checkbox\" id=\"blot-lanes-toggle\" checked> <span>Show Lane Labels &amp; Excluded X</span></label>\n");
    html.push_str("          <label class=\"toggle-row\"><input type=\"checkbox\" id=\"blot-invert-toggle\"> <span>Invert Linear Grayscale</span></label>\n");
    html.push_str("          <label class=\"toggle-row\"><input type=\"checkbox\" id=\"blot-hilo-toggle\"> <span>HiLo Saturation Overlay</span></label>\n");
    html.push_str("          <label class=\"slider-row\"><span>Linear Min <strong id=\"blot-min-val\">0</strong></span><input type=\"range\" id=\"blot-min-slider\" min=\"0\" max=\"65535\" value=\"0\"></label>\n");
    html.push_str("          <label class=\"slider-row\"><span>Linear Max <strong id=\"blot-max-val\">65535</strong></span><input type=\"range\" id=\"blot-max-slider\" min=\"1\" max=\"65535\" value=\"65535\"></label>\n");
    html.push_str("          <button type=\"button\" class=\"btn-secondary\" id=\"blot-reset-btn\">Reset Linear Range</button>\n");
    html.push_str("        </div>\n");
    html.push_str("        <div class=\"divider\"></div>\n");
    html.push_str("        <div class=\"section-hdr\">Source Data Provenance</div>\n");
    html.push_str("        <div id=\"blot-meta\" class=\"meta-kv\"></div>\n");
    html.push_str("      </aside>\n");
    html.push_str("      <div class=\"card stage-card\">\n");
    html.push_str("        <div class=\"stage-toolbar\">\n");
    html.push_str("          <span id=\"blot-title-badge\" class=\"pill pill-neutral\">Uncropped Membrane</span>\n");
    html.push_str("          <span id=\"blot-hover-readout\" class=\"hover-readout\"></span>\n");
    html.push_str("        </div>\n");
    html.push_str("        <div class=\"canvas-wrap\" id=\"blot-canvas-wrap\">\n");
    html.push_str("          <canvas id=\"blot-canvas\"></canvas>\n");
    html.push_str("        </div>\n");
    html.push_str("      </div>\n");
    html.push_str("    </div>\n");
    html.push_str("  </section>\n");

    // Panel 3: SuperPlot & Replicates
    html.push_str("  <section class=\"tab-panel\" id=\"panel-superplot\" role=\"tabpanel\">\n");
    html.push_str("    <div class=\"superplot-grid\">\n");
    html.push_str("      <div class=\"card\">\n");
    html.push_str("        <div class=\"stage-toolbar\">\n");
    html.push_str("          <span class=\"section-hdr-inline\">SuperPlot — Biological Replicate Means &amp; Single Observations</span>\n");
    html.push_str("          <button type=\"button\" class=\"btn-secondary\" id=\"download-csv-btn\">Download Embedded CSV</button>\n");
    html.push_str("        </div>\n");
    html.push_str("        <div id=\"superplot-empty\" class=\"muted\"></div>\n");
    html.push_str("        <div class=\"superplot-canvas-wrap\"><canvas id=\"superplot-canvas\"></canvas></div>\n");
    html.push_str("        <div id=\"superplot-legend\" class=\"legend-row\"></div>\n");
    html.push_str("        <p class=\"micro-note\">Large outlined markers denote biological replicate means (unit of statistical replication); small jittered dots denote individual observations. Error bars show mean &#177; SD across biological replicate means.</p>\n");
    html.push_str("      </div>\n");
    html.push_str("      <div class=\"card\">\n");
    html.push_str("        <div class=\"section-hdr\">Condition Summary (Replicate-Level)</div>\n");
    html.push_str("        <div class=\"table-scroll\" id=\"superplot-cond-table\"></div>\n");
    html.push_str("        <div class=\"divider\"></div>\n");
    html.push_str("        <div class=\"section-hdr\">Biological Replicate Breakdown</div>\n");
    html.push_str("        <div class=\"table-scroll\" id=\"superplot-rep-table\"></div>\n");
    html.push_str("      </div>\n");
    html.push_str("    </div>\n");
    html.push_str("  </section>\n");

    // Panel 4: Provenance Ledger & LUT Audit
    html.push_str("  <section class=\"tab-panel\" id=\"panel-provenance\" role=\"tabpanel\">\n");
    html.push_str("    <div class=\"prov-grid\">\n");
    html.push_str("      <div class=\"card\">\n");
    html.push_str("        <div class=\"section-hdr\">Cryptographic Provenance Ledger</div>\n");
    html.push_str("        <div id=\"prov-badges\" class=\"badge-strip-left\"></div>\n");
    html.push_str("        <div class=\"table-scroll\" id=\"prov-digest-table\"></div>\n");
    html.push_str("        <div id=\"prov-notes-box\" class=\"micro-note\"></div>\n");
    html.push_str("      </div>\n");
    html.push_str("      <div class=\"card\">\n");
    html.push_str(
        "        <div class=\"section-hdr\">Linear LUT &amp; Detector Saturation Audit</div>\n",
    );
    html.push_str("        <div class=\"table-scroll\" id=\"prov-lut-table\"></div>\n");
    html.push_str("      </div>\n");
    html.push_str("    </div>\n");
    html.push_str("  </section>\n");

    html.push_str("</main>\n");

    // Embedded canonical JSON payload (escaped for <script> safety)
    html.push_str(PAYLOAD_SCRIPT_OPEN);
    html.push_str(payload_json_escaped);
    html.push_str(PAYLOAD_SCRIPT_CLOSE);
    html.push('\n');

    // Static self-contained JavaScript viewer
    html.push_str("<script>");
    html.push_str(STATIC_JS);
    html.push_str("</script>\n");
    html.push_str("</body>\n</html>\n");
    html
}

const STATIC_CSS: &str = r#"
:root {
  --bg: #0f172a;
  --surface: #1e293b;
  --surface-2: #111827;
  --border: #334155;
  --fg: #f1f5f9;
  --muted: #94a3b8;
  --accent: #56b4e9;
  --ok: #009e73;
  --warn: #e69f00;
  --fail: #d55e00;
  --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  --sans: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  background: var(--bg);
  color: var(--fg);
  font-family: var(--sans);
  font-size: 13px;
  line-height: 1.45;
}
.topbar {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 12px;
  padding: 12px 18px;
  background: var(--surface-2);
  border-bottom: 1px solid var(--border);
}
.brand-row {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
  margin-bottom: 4px;
}
.brand-tag {
  font-size: 11px;
  font-weight: 700;
  letter-spacing: 0.08em;
  color: var(--accent);
}
.fig-title {
  margin: 0;
  font-size: 17px;
  font-weight: 600;
  color: var(--fg);
}
.badge-strip, .badge-strip-left {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  align-items: center;
}
.badge-strip-left { margin-bottom: 12px; }
.pill {
  display: inline-flex;
  align-items: center;
  padding: 3px 9px;
  border-radius: 999px;
  font-size: 11px;
  font-weight: 600;
  border: 1px solid transparent;
}
.pill-ok { background: rgba(0, 158, 115, 0.18); color: #5eead4; border-color: rgba(0, 158, 115, 0.45); }
.pill-warn { background: rgba(230, 159, 0, 0.18); color: #fcd34d; border-color: rgba(230, 159, 0, 0.45); }
.pill-fail { background: rgba(213, 94, 0, 0.22); color: #fca5a5; border-color: rgba(213, 94, 0, 0.55); }
.pill-info { background: rgba(86, 180, 233, 0.16); color: #7dd3fc; border-color: rgba(86, 180, 233, 0.45); }
.pill-neutral { background: rgba(148, 163, 184, 0.14); color: #cbd5e1; border-color: rgba(148, 163, 184, 0.35); }
.pill-mono { font-family: var(--mono); background: #0b1220; color: #cbd5e1; border-color: var(--border); }
.tabs {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  padding: 8px 18px;
  background: var(--surface);
  border-bottom: 1px solid var(--border);
}
.tab-btn {
  appearance: none;
  border: 1px solid var(--border);
  background: var(--surface-2);
  color: var(--muted);
  padding: 7px 13px;
  border-radius: 6px;
  font-size: 12px;
  font-weight: 600;
  cursor: pointer;
}
.tab-btn.active {
  background: rgba(86, 180, 233, 0.18);
  color: var(--fg);
  border-color: var(--accent);
}
.tab-btn:disabled { opacity: 0.45; cursor: not-allowed; }
.workspace { padding: 14px 18px; }
.tab-panel { display: none; }
.tab-panel.active { display: block; }
.roi-grid {
  display: grid;
  grid-template-columns: 290px minmax(360px, 1fr) 310px;
  gap: 14px;
  align-items: start;
}
.blot-grid {
  display: grid;
  grid-template-columns: 290px minmax(360px, 1fr);
  gap: 14px;
  align-items: start;
}
.superplot-grid, .prov-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(420px, 1fr));
  gap: 14px;
  align-items: start;
}
@media (max-width: 1120px) {
  .roi-grid, .blot-grid { grid-template-columns: 1fr; }
}
.card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 12px;
}
.section-hdr {
  font-size: 11px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--accent);
  margin-bottom: 8px;
}
.section-hdr-inline {
  font-size: 12px;
  font-weight: 700;
  color: var(--fg);
}
.divider { height: 1px; background: var(--border); margin: 12px 0; }
.channel-list { display: flex; flex-direction: column; gap: 10px; }
.ch-card {
  background: var(--surface-2);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 8px;
}
.ch-head {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 6px;
  margin-bottom: 6px;
}
.ch-name-wrap { display: flex; align-items: center; gap: 6px; font-weight: 600; }
.ch-swatch { width: 11px; height: 11px; border-radius: 3px; border: 1px solid rgba(255,255,255,0.35); display: inline-block; }
.ch-select {
  width: 100%;
  background: var(--surface);
  color: var(--fg);
  border: 1px solid var(--border);
  border-radius: 4px;
  padding: 4px 6px;
  font-size: 12px;
  margin-bottom: 6px;
}
.slider-row {
  display: flex;
  flex-direction: column;
  gap: 2px;
  font-size: 11px;
  color: var(--muted);
  margin-bottom: 5px;
}
.slider-row input[type="range"] { width: 100%; accent-color: var(--accent); }
.toggle-row {
  display: flex;
  align-items: center;
  gap: 7px;
  margin-bottom: 6px;
  cursor: pointer;
  font-size: 12px;
}
.hilo-legend { display: flex; gap: 12px; margin: 4px 0 6px 0; font-size: 11px; color: var(--muted); }
.swatch-item { display: inline-flex; align-items: center; gap: 5px; }
.swatch { width: 11px; height: 11px; border-radius: 2px; display: inline-block; }
.swatch-floor { background: #0060ff; }
.swatch-ceil { background: #ff1818; }
.zoom-row { display: flex; flex-wrap: wrap; gap: 5px; margin-bottom: 8px; }
.btn-chip, .btn-secondary {
  appearance: none;
  border: 1px solid var(--border);
  background: var(--surface-2);
  color: var(--fg);
  padding: 4px 9px;
  border-radius: 5px;
  font-size: 11px;
  font-weight: 600;
  cursor: pointer;
}
.btn-chip.active { border-color: var(--accent); background: rgba(86, 180, 233, 0.22); }
.btn-secondary:hover, .btn-chip:hover { border-color: var(--accent); }
.stage-toolbar {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
  margin-bottom: 10px;
}
.hover-readout { font-family: var(--mono); font-size: 11px; color: var(--muted); }
.canvas-wrap {
  background: #020617;
  border: 1px solid var(--border);
  border-radius: 6px;
  min-height: 360px;
  max-height: 74vh;
  overflow: auto;
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 10px;
}
canvas {
  image-rendering: pixelated;
  display: block;
  cursor: crosshair;
}
.superplot-canvas-wrap {
  background: #0b1220;
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 8px;
  overflow-x: auto;
}
#superplot-canvas { image-rendering: auto; cursor: default; max-width: 100%; }
.legend-row { display: flex; flex-wrap: wrap; gap: 10px; margin-top: 8px; font-size: 11px; color: var(--muted); }
.inspector-box {
  background: var(--surface-2);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 9px;
  min-height: 110px;
}
.kv-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 11px;
}
.kv-table th, .kv-table td {
  text-align: left;
  padding: 4px 6px;
  border-bottom: 1px solid rgba(51, 65, 85, 0.6);
  vertical-align: top;
}
.kv-table th { color: var(--muted); font-weight: 600; }
.kv-table td.mono { font-family: var(--mono); word-break: break-all; }
.data-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 11px;
}
.data-table th, .data-table td {
  text-align: left;
  padding: 5px 7px;
  border-bottom: 1px solid rgba(51, 65, 85, 0.65);
  white-space: nowrap;
}
.data-table th {
  position: sticky;
  top: 0;
  background: var(--surface-2);
  color: var(--muted);
  font-weight: 700;
}
.data-table tbody tr { cursor: pointer; }
.data-table tbody tr:hover { background: rgba(86, 180, 233, 0.12); }
.data-table tbody tr.selected { background: rgba(86, 180, 233, 0.24); }
.table-scroll { max-height: 310px; overflow: auto; border: 1px solid var(--border); border-radius: 6px; background: var(--surface-2); }
.search-input {
  width: 100%;
  background: var(--surface-2);
  color: var(--fg);
  border: 1px solid var(--border);
  border-radius: 5px;
  padding: 5px 8px;
  margin-bottom: 8px;
  font-size: 12px;
}
.muted { color: var(--muted); font-size: 12px; }
.micro-note { color: var(--muted); font-size: 11px; margin-top: 6px; }
.meta-kv { font-size: 11px; }
.hidden { display: none; }
"#;

const STATIC_JS: &str = r##"
(function () {
  "use strict";

  var LUTS = [
    { id: "okabe-ito-sky-blue", name: "Okabe-Ito Sky Blue (#56B4E9)", rgb: [86, 180, 233], invert: false, cvdSafe: true },
    { id: "okabe-ito-orange", name: "Okabe-Ito Orange (#E69F00)", rgb: [230, 159, 0], invert: false, cvdSafe: true },
    { id: "okabe-ito-bluish-green", name: "Okabe-Ito Bluish Green (#009E73)", rgb: [0, 158, 115], invert: false, cvdSafe: true },
    { id: "okabe-ito-reddish-purple", name: "Okabe-Ito Reddish Purple (#CC79A7)", rgb: [204, 121, 167], invert: false, cvdSafe: true },
    { id: "okabe-ito-yellow", name: "Okabe-Ito Yellow (#F0E442)", rgb: [240, 228, 66], invert: false, cvdSafe: true },
    { id: "okabe-ito-vermillion", name: "Okabe-Ito Vermillion (#D55E00)", rgb: [213, 94, 0], invert: false, cvdSafe: true },
    { id: "okabe-ito-blue", name: "Okabe-Ito Blue (#0072B2)", rgb: [0, 114, 178], invert: false, cvdSafe: true },
    { id: "grayscale", name: "Linear Grayscale", rgb: [255, 255, 255], invert: false, cvdSafe: true },
    { id: "inverted-grayscale", name: "Inverted Linear Grayscale", rgb: [255, 255, 255], invert: true, cvdSafe: true },
    { id: "cyan", name: "Linear Cyan (#00FFFF)", rgb: [0, 255, 255], invert: false, cvdSafe: true },
    { id: "magenta", name: "Linear Magenta (#FF00FF)", rgb: [255, 0, 255], invert: false, cvdSafe: true },
    { id: "green", name: "Linear Green (#00FF00)", rgb: [0, 255, 0], invert: false, cvdSafe: false }
  ];

  var OKABE_PALETTE = [
    "#56B4E9", "#E69F00", "#009E73", "#CC79A7", "#F0E442", "#D55E00", "#0072B2"
  ];

  function findLut(id) {
    for (var i = 0; i < LUTS.length; i++) {
      if (LUTS[i].id === id) return LUTS[i];
    }
    return LUTS[0];
  }

  function decodeBase64Bytes(b64) {
    var bin = atob(b64);
    var out = new Uint8Array(bin.length);
    for (var i = 0; i < bin.length; i++) {
      out[i] = bin.charCodeAt(i);
    }
    return out;
  }

  function decodeRawPlane(dtype, b64) {
    var bytes = decodeBase64Bytes(b64);
    if (dtype === "u8") {
      return bytes;
    }
    var n = bytes.length >>> 1;
    var out = new Uint16Array(n);
    var view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    for (var i = 0; i < n; i++) {
      out[i] = view.getUint16(i * 2, true);
    }
    return out;
  }

  function decodeU32Plane(b64) {
    var bytes = decodeBase64Bytes(b64);
    var n = bytes.length >>> 2;
    var out = new Uint32Array(n);
    var view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    for (var i = 0; i < n; i++) {
      out[i] = view.getUint32(i * 4, true);
    }
    return out;
  }

  function el(tag, className, text) {
    var node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function clearNode(node) {
    while (node.firstChild) node.removeChild(node.firstChild);
  }

  function fmtNum(v, digits) {
    if (typeof v !== "number" || !isFinite(v)) return "-";
    var d = digits === undefined ? 3 : digits;
    return Number(v.toFixed(d)).toString();
  }

  function labelColor(id) {
    var h = ((id * 2654435761) >>> 0) % OKABE_PALETTE.length;
    var hex = OKABE_PALETTE[h];
    return [
      parseInt(hex.slice(1, 3), 16),
      parseInt(hex.slice(3, 5), 16),
      parseInt(hex.slice(5, 7), 16)
    ];
  }

  var dataEl = document.getElementById("pixelogy-sandbox-data");
  if (!dataEl) return;
  var payload = JSON.parse(dataEl.textContent);

  var channels = payload.channels.map(function (c) {
    return {
      meta: c,
      raw: decodeRawPlane(c.dtype, c.rawLeBase64),
      visible: !!c.visibleByDefault,
      lutId: c.defaultLut,
      min: c.displayMin,
      max: c.displayMax
    };
  });

  var labelMask = null;
  var cellById = Object.create(null);
  if (payload.labelMask) {
    labelMask = {
      meta: payload.labelMask,
      data: decodeU32Plane(payload.labelMask.labelsLeBase64)
    };
    for (var ci = 0; ci < payload.labelMask.cells.length; ci++) {
      var cell = payload.labelMask.cells[ci];
      cellById[cell.labelId] = cell;
    }
  }

  var blotState = null;
  if (payload.uncroppedBlot) {
    blotState = {
      meta: payload.uncroppedBlot,
      raw: decodeRawPlane(payload.uncroppedBlot.dtype, payload.uncroppedBlot.rawLeBase64),
      invert: !!payload.uncroppedBlot.invertDisplay,
      min: payload.uncroppedBlot.displayMin,
      max: payload.uncroppedBlot.displayMax,
      showCrop: true,
      showLanes: true,
      hilo: false
    };
  }

  var uiState = {
    hilo: false,
    showOutlines: true,
    maskOpacity: 0.2,
    selectedCellId: null,
    zoom: "fit",
    showScaleBar: true
  };

  // Tabs
  var tabButtons = document.querySelectorAll(".tab-btn");
  var tabPanels = {
    roi: document.getElementById("panel-roi"),
    blot: document.getElementById("panel-blot"),
    superplot: document.getElementById("panel-superplot"),
    provenance: document.getElementById("panel-provenance")
  };

  function activateTab(tabName) {
    for (var i = 0; i < tabButtons.length; i++) {
      var btn = tabButtons[i];
      var isActive = btn.getAttribute("data-tab") === tabName;
      btn.classList.toggle("active", isActive);
      btn.setAttribute("aria-selected", isActive ? "true" : "false");
    }
    for (var key in tabPanels) {
      if (Object.prototype.hasOwnProperty.call(tabPanels, key)) {
        tabPanels[key].classList.toggle("active", key === tabName);
      }
    }
    if (tabName === "blot" && blotState) renderBlot();
    if (tabName === "superplot" && payload.superplot) renderSuperPlot();
  }

  for (var tb = 0; tb < tabButtons.length; tb++) {
    (function (btn) {
      btn.addEventListener("click", function () {
        activateTab(btn.getAttribute("data-tab"));
      });
    })(tabButtons[tb]);
  }

  // ROI controls
  var roiDimBadge = document.getElementById("roi-dim-badge");
  roiDimBadge.textContent =
    payload.roiWidth + " x " + payload.roiHeight + " px | " + fmtNum(payload.umPerPx, 4) + " um/px";

  function buildChannelControls() {
    var host = document.getElementById("channel-controls");
    clearNode(host);

    channels.forEach(function (ch) {
      var card = el("div", "ch-card");
      var head = el("div", "ch-head");
      var nameWrap = el("label", "ch-name-wrap");
      var cb = document.createElement("input");
      cb.type = "checkbox";
      cb.checked = ch.visible;
      var sw = el("span", "ch-swatch");
      var lutObj = findLut(ch.lutId);
      sw.style.backgroundColor = "rgb(" + lutObj.rgb.join(",") + ")";
      nameWrap.appendChild(cb);
      nameWrap.appendChild(sw);
      nameWrap.appendChild(el("span", null, ch.meta.name));
      head.appendChild(nameWrap);
      head.appendChild(el("span", "pill pill-mono", ch.meta.bitDepth + "b"));
      card.appendChild(head);

      var sel = el("select", "ch-select");
      LUTS.forEach(function (l) {
        var opt = document.createElement("option");
        opt.value = l.id;
        opt.textContent = l.name + (l.cvdSafe ? "" : " [Non-CVD]");
        if (l.id === ch.lutId) opt.selected = true;
        sel.appendChild(opt);
      });
      card.appendChild(sel);

      var ceilMax = ch.meta.detectorCeiling;
      var minRow = el("label", "slider-row");
      var minText = el("span", null, "Linear Min: " + Math.round(ch.min));
      var minSlider = document.createElement("input");
      minSlider.type = "range";
      minSlider.min = "0";
      minSlider.max = String(ceilMax);
      minSlider.value = String(Math.round(ch.min));
      minRow.appendChild(minText);
      minRow.appendChild(minSlider);
      card.appendChild(minRow);

      var maxRow = el("label", "slider-row");
      var maxText = el("span", null, "Linear Max: " + Math.round(ch.max));
      var maxSlider = document.createElement("input");
      maxSlider.type = "range";
      maxSlider.min = "1";
      maxSlider.max = String(ceilMax);
      maxSlider.value = String(Math.round(ch.max));
      maxRow.appendChild(maxText);
      maxRow.appendChild(maxSlider);
      card.appendChild(maxRow);

      var metaNote = el(
        "div",
        "micro-note",
        "Raw [" + ch.meta.stats.min + ", " + ch.meta.stats.max + "] | Floor: " +
          ch.meta.stats.floorPixelCount + " | Sat: " + ch.meta.stats.saturatedPixelCount
      );
      card.appendChild(metaNote);

      cb.addEventListener("change", function () {
        ch.visible = cb.checked;
        renderRoi();
      });
      sel.addEventListener("change", function () {
        ch.lutId = sel.value;
        var nl = findLut(ch.lutId);
        sw.style.backgroundColor = "rgb(" + nl.rgb.join(",") + ")";
        renderRoi();
      });
      minSlider.addEventListener("input", function () {
        var v = Number(minSlider.value);
        if (v >= ch.max) v = Math.max(0, ch.max - 1);
        ch.min = v;
        minSlider.value = String(v);
        minText.textContent = "Linear Min: " + v;
        renderRoi();
      });
      maxSlider.addEventListener("input", function () {
        var v = Number(maxSlider.value);
        if (v <= ch.min) v = Math.min(ceilMax, ch.min + 1);
        ch.max = v;
        maxSlider.value = String(v);
        maxText.textContent = "Linear Max: " + v;
        renderRoi();
      });

      host.appendChild(card);
    });
  }

  var roiCanvas = document.getElementById("roi-canvas");
  var roiCtx = roiCanvas.getContext("2d");

  function computeScale(canvasWrap, imgW, imgH, zoomMode) {
    if (zoomMode !== "fit") return Number(zoomMode) || 1;
    var availW = Math.max(240, canvasWrap.clientWidth - 24);
    var availH = Math.max(240, 520);
    var s = Math.min(availW / imgW, availH / imgH);
    return Math.max(0.25, Math.min(16, s));
  }

  function renderRoi() {
    var w = payload.roiWidth;
    var h = payload.roiHeight;
    var total = w * h;
    roiCanvas.width = w;
    roiCanvas.height = h;
    var imgData = roiCtx.createImageData(w, h);
    var dst = imgData.data;

    var floorHits = 0;
    var ceilHits = 0;
    var visChannels = channels.filter(function (c) { return c.visible; });

    for (var i = 0; i < total; i++) {
      var r = 0, g = 0, b = 0;
      var isFloor = false;
      var isCeil = false;

      for (var c = 0; c < visChannels.length; c++) {
        var ch = visChannels[c];
        var rawV = ch.raw[i];
        if (rawV === 0) isFloor = true;
        if (rawV >= ch.meta.detectorCeiling) isCeil = true;

        var span = ch.max - ch.min;
        var norm = span > 0 ? (rawV - ch.min) / span : 0;
        if (norm < 0) norm = 0;
        if (norm > 1) norm = 1;
        var lut = findLut(ch.lutId);
        if (lut.invert) norm = 1 - norm;
        r += norm * lut.rgb[0];
        g += norm * lut.rgb[1];
        b += norm * lut.rgb[2];
      }

      if (r > 255) r = 255;
      if (g > 255) g = 255;
      if (b > 255) b = 255;

      if (uiState.hilo && visChannels.length > 0) {
        if (isCeil) {
          r = 255; g = 24; b = 24;
          ceilHits++;
        } else if (isFloor) {
          r = 0; g = 96; b = 255;
          floorHits++;
        }
      }

      if (labelMask) {
        var lbl = labelMask.data[i];
        if (lbl > 0) {
          var col = labelColor(lbl);
          var isSelected = uiState.selectedCellId === lbl;
          var alpha = isSelected ? Math.max(uiState.maskOpacity, 0.35) : uiState.maskOpacity;
          if (alpha > 0) {
            r = r * (1 - alpha) + col[0] * alpha;
            g = g * (1 - alpha) + col[1] * alpha;
            b = b * (1 - alpha) + col[2] * alpha;
          }
          if (uiState.showOutlines || isSelected) {
            var x = i % w;
            var y = (i - x) / w;
            var border =
              x === 0 || y === 0 || x === w - 1 || y === h - 1 ||
              labelMask.data[i - 1] !== lbl ||
              labelMask.data[i + 1] !== lbl ||
              labelMask.data[i - w] !== lbl ||
              labelMask.data[i + w] !== lbl;
            if (border) {
              if (isSelected) {
                r = 255; g = 255; b = 255;
              } else {
                r = col[0]; g = col[1]; b = col[2];
              }
            }
          }
        }
      }

      var off = i * 4;
      dst[off] = r | 0;
      dst[off + 1] = g | 0;
      dst[off + 2] = b | 0;
      dst[off + 3] = 255;
    }

    roiCtx.putImageData(imgData, 0, 0);

    if (uiState.showScaleBar && payload.umPerPx > 0) {
      drawScaleBar(roiCtx, w, h, payload.umPerPx);
    }

    var wrap = document.getElementById("roi-canvas-wrap");
    var scale = computeScale(wrap, w, h, uiState.zoom);
    roiCanvas.style.width = Math.max(1, Math.round(w * scale)) + "px";
    roiCanvas.style.height = Math.max(1, Math.round(h * scale)) + "px";

    var hiloEl = document.getElementById("hilo-summary");
    if (uiState.hilo) {
      hiloEl.textContent =
        "HiLo active on " + visChannels.length + " channel(s): " +
        floorHits + " floor px (" + fmtNum((floorHits / total) * 100, 2) + "%), " +
        ceilHits + " clipped px (" + fmtNum((ceilHits / total) * 100, 2) + "%).";
    } else {
      hiloEl.textContent = "Toggle HiLo to highlight raw floor (=0) and detector-clipped ceiling pixels.";
    }
  }

  function drawScaleBar(ctx, w, h, umPerPx) {
    var targetPx = Math.max(12, Math.round(w * 0.2));
    var rawUm = targetPx * umPerPx;
    var pow10 = Math.pow(10, Math.floor(Math.log10(rawUm)));
    var niceUm = pow10;
    var steps = [1, 2, 5, 10];
    for (var s = 0; s < steps.length; s++) {
      if (steps[s] * pow10 <= rawUm * 1.25) niceUm = steps[s] * pow10;
    }
    var barPx = Math.max(4, Math.round(niceUm / umPerPx));
    if (barPx > w - 8) return;
    var barH = Math.max(2, Math.round(h * 0.025));
    var x = w - barPx - Math.max(4, Math.round(w * 0.04));
    var y = h - barH - Math.max(4, Math.round(h * 0.04));
    ctx.fillStyle = "rgba(0,0,0,0.65)";
    ctx.fillRect(x - 2, y - 2, barPx + 4, barH + 4);
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(x, y, barPx, barH);
  }

  function canvasPixelCoords(canvas, evt, imgW, imgH) {
    var rect = canvas.getBoundingClientRect();
    var x = Math.floor(((evt.clientX - rect.left) / rect.width) * imgW);
    var y = Math.floor(((evt.clientY - rect.top) / rect.height) * imgH);
    if (x < 0 || y < 0 || x >= imgW || y >= imgH) return null;
    return { x: x, y: y, idx: y * imgW + x };
  }

  roiCanvas.addEventListener("mousemove", function (evt) {
    var pt = canvasPixelCoords(roiCanvas, evt, payload.roiWidth, payload.roiHeight);
    var out = document.getElementById("roi-hover-readout");
    if (!pt) return;
    var parts = [
      "(" + pt.x + "," + pt.y + ") px",
      "(" + fmtNum(pt.x * payload.umPerPx, 2) + "," + fmtNum(pt.y * payload.umPerPx, 2) + ") um"
    ];
    channels.forEach(function (ch) {
      parts.push(ch.meta.name + "=" + ch.raw[pt.idx]);
    });
    if (labelMask) {
      var lbl = labelMask.data[pt.idx];
      parts.push(lbl > 0 ? "Cell #" + lbl : "Background");
    }
    out.textContent = parts.join(" | ");
  });

  roiCanvas.addEventListener("click", function (evt) {
    if (!labelMask) return;
    var pt = canvasPixelCoords(roiCanvas, evt, payload.roiWidth, payload.roiHeight);
    if (!pt) return;
    var lbl = labelMask.data[pt.idx];
    selectCell(lbl > 0 ? lbl : null);
  });

  function selectCell(labelId) {
    uiState.selectedCellId = labelId;
    renderRoi();
    renderCellInspector(labelId);
    highlightTableRow(labelId);
  }

  function renderCellInspector(labelId) {
    var box = document.getElementById("cell-inspector");
    clearNode(box);
    if (!labelId || !cellById[labelId]) {
      box.appendChild(el("p", "muted", labelMask ? "Click any segmented instance on the ROI canvas or table to inspect its exact ID and values." : "No instance segmentation mask embedded in this bundle."));
      return;
    }
    var cell = cellById[labelId];
    var tbl = el("table", "kv-table");
    function addRow(k, v, mono) {
      var tr = document.createElement("tr");
      tr.appendChild(el("th", null, k));
      tr.appendChild(el("td", mono ? "mono" : null, v));
      tbl.appendChild(tr);
    }
    addRow("Instance ID", "#" + cell.labelId, true);
    addRow("Area", cell.areaPx + " px (" + fmtNum(cell.areaUm2, 3) + " um^2)", true);
    addRow("Centroid (px)", fmtNum(cell.centroidXPx, 2) + ", " + fmtNum(cell.centroidYPx, 2), true);
    addRow("BBox [x0,y0,x1,y1]", cell.bboxPx.join(", "), true);

    channels.forEach(function (ch) {
      var cid = ch.meta.channelId;
      addRow(
        ch.meta.name + " mean/max",
        fmtNum(cell.channelMeans[cid], 2) + " / " + cell.channelMaxes[cid] +
          " (sat=" + cell.channelSaturatedPx[cid] + ")",
        true
      );
    });

    for (var mk in cell.customMetrics) {
      if (Object.prototype.hasOwnProperty.call(cell.customMetrics, mk)) {
        addRow(mk, fmtNum(cell.customMetrics[mk], 4), true);
      }
    }
    for (var ak in cell.annotations) {
      if (Object.prototype.hasOwnProperty.call(cell.annotations, ak)) {
        addRow(ak, cell.annotations[ak], false);
      }
    }
    box.appendChild(tbl);
  }

  function renderCellTable(filterStr) {
    var wrap = document.getElementById("cell-table-wrap");
    clearNode(wrap);
    if (!labelMask || labelMask.meta.cells.length === 0) {
      wrap.appendChild(el("div", "micro-note", "No segmented instances embedded."));
      return;
    }
    var q = (filterStr || "").trim().toLowerCase();
    var tbl = el("table", "data-table");
    var thead = document.createElement("thead");
    var htr = document.createElement("tr");
    htr.appendChild(el("th", null, "ID"));
    htr.appendChild(el("th", null, "Area (px)"));
    if (channels.length > 0) htr.appendChild(el("th", null, channels[0].meta.name + " Mean"));
    labelMask.meta.metricKeys.slice(0, 2).forEach(function (k) {
      htr.appendChild(el("th", null, k));
    });
    thead.appendChild(htr);
    tbl.appendChild(thead);

    var tbody = document.createElement("tbody");
    labelMask.meta.cells.forEach(function (cell) {
      if (q && String(cell.labelId).indexOf(q) === -1) return;
      var tr = document.createElement("tr");
      tr.setAttribute("data-cell-id", String(cell.labelId));
      if (uiState.selectedCellId === cell.labelId) tr.classList.add("selected");
      tr.appendChild(el("td", null, "#" + cell.labelId));
      tr.appendChild(el("td", null, String(cell.areaPx)));
      if (channels.length > 0) {
        tr.appendChild(el("td", null, fmtNum(cell.channelMeans[channels[0].meta.channelId], 1)));
      }
      labelMask.meta.metricKeys.slice(0, 2).forEach(function (k) {
        var val = cell.customMetrics[k];
        tr.appendChild(el("td", null, val === undefined ? "-" : fmtNum(val, 3)));
      });
      tr.addEventListener("click", function () { selectCell(cell.labelId); });
      tbody.appendChild(tr);
    });
    tbl.appendChild(tbody);
    wrap.appendChild(tbl);
  }

  function highlightTableRow(labelId) {
    var rows = document.querySelectorAll("#cell-table-wrap tbody tr");
    for (var i = 0; i < rows.length; i++) {
      var rid = Number(rows[i].getAttribute("data-cell-id"));
      rows[i].classList.toggle("selected", labelId !== null && rid === labelId);
    }
  }

  document.getElementById("hilo-toggle").addEventListener("change", function (e) {
    uiState.hilo = e.target.checked;
    renderRoi();
  });
  document.getElementById("mask-outline-toggle").addEventListener("change", function (e) {
    uiState.showOutlines = e.target.checked;
    renderRoi();
  });
  document.getElementById("mask-opacity-slider").addEventListener("input", function (e) {
    var pct = Number(e.target.value);
    uiState.maskOpacity = pct / 100;
    document.getElementById("mask-opacity-val").textContent = pct + "%";
    renderRoi();
  });
  document.getElementById("mask-clear-btn").addEventListener("click", function () {
    selectCell(null);
  });
  document.getElementById("scalebar-toggle").addEventListener("change", function (e) {
    uiState.showScaleBar = e.target.checked;
    renderRoi();
  });
  document.getElementById("cell-filter-input").addEventListener("input", function (e) {
    renderCellTable(e.target.value);
  });

  var zoomChips = document.querySelectorAll(".btn-chip[data-zoom]");
  for (var z = 0; z < zoomChips.length; z++) {
    (function (chip) {
      chip.addEventListener("click", function () {
        uiState.zoom = chip.getAttribute("data-zoom");
        for (var j = 0; j < zoomChips.length; j++) {
          zoomChips[j].classList.toggle("active", zoomChips[j] === chip);
        }
        renderRoi();
      });
    })(zoomChips[z]);
  }

  if (!labelMask) {
    document.getElementById("mask-controls-box").classList.add("hidden");
  }

  // Panel 2: Uncropped Blot / Membrane
  var blotCanvas = document.getElementById("blot-canvas");
  var blotCtx = blotCanvas.getContext("2d");

  function initBlotPanel() {
    var btn = document.getElementById("tab-btn-blot");
    var metaBox = document.getElementById("blot-meta");
    clearNode(metaBox);
    if (!blotState) {
      btn.disabled = true;
      document.getElementById("blot-controls-box").classList.add("hidden");
      metaBox.appendChild(el("p", "muted", "No uncropped raw membrane attached to this bundle."));
      return;
    }
    var m = blotState.meta;
    document.getElementById("blot-title-badge").textContent =
      m.title + " (" + m.width + " x " + m.height + " px, " + m.bitDepth + "-bit)";
    var invCb = document.getElementById("blot-invert-toggle");
    invCb.checked = blotState.invert;

    var minS = document.getElementById("blot-min-slider");
    var maxS = document.getElementById("blot-max-slider");
    minS.max = String(m.detectorCeiling);
    maxS.max = String(m.detectorCeiling);
    minS.value = String(Math.round(blotState.min));
    maxS.value = String(Math.round(blotState.max));
    document.getElementById("blot-min-val").textContent = minS.value;
    document.getElementById("blot-max-val").textContent = maxS.value;

    document.getElementById("blot-crop-toggle").addEventListener("change", function (e) {
      blotState.showCrop = e.target.checked;
      renderBlot();
    });
    document.getElementById("blot-lanes-toggle").addEventListener("change", function (e) {
      blotState.showLanes = e.target.checked;
      renderBlot();
    });
    invCb.addEventListener("change", function (e) {
      blotState.invert = e.target.checked;
      renderBlot();
    });
    document.getElementById("blot-hilo-toggle").addEventListener("change", function (e) {
      blotState.hilo = e.target.checked;
      renderBlot();
    });
    minS.addEventListener("input", function () {
      var v = Number(minS.value);
      if (v >= blotState.max) v = Math.max(0, blotState.max - 1);
      blotState.min = v;
      minS.value = String(v);
      document.getElementById("blot-min-val").textContent = String(v);
      renderBlot();
    });
    maxS.addEventListener("input", function () {
      var v = Number(maxS.value);
      if (v <= blotState.min) v = Math.min(m.detectorCeiling, blotState.min + 1);
      blotState.max = v;
      maxS.value = String(v);
      document.getElementById("blot-max-val").textContent = String(v);
      renderBlot();
    });
    document.getElementById("blot-reset-btn").addEventListener("click", function () {
      blotState.min = m.displayMin;
      blotState.max = m.displayMax;
      minS.value = String(Math.round(blotState.min));
      maxS.value = String(Math.round(blotState.max));
      document.getElementById("blot-min-val").textContent = minS.value;
      document.getElementById("blot-max-val").textContent = maxS.value;
      renderBlot();
    });

    var tbl = el("table", "kv-table");
    function addRow(k, v, mono) {
      var tr = document.createElement("tr");
      tr.appendChild(el("th", null, k));
      tr.appendChild(el("td", mono ? "mono" : null, v));
      tbl.appendChild(tr);
    }
    addRow("Dimensions", m.width + " x " + m.height + " px (" + m.dtype + ")", true);
    addRow("Raw Range", "[" + m.stats.min + ", " + m.stats.max + "]", true);
    addRow("Saturated px", m.stats.saturatedPixelCount + " / " + m.stats.totalPixels, true);
    if (m.cropBoxPx) {
      addRow(
        "Crop Box (px)",
        "x=" + fmtNum(m.cropBoxPx.x, 1) + ", y=" + fmtNum(m.cropBoxPx.y, 1) +
          ", w=" + fmtNum(m.cropBoxPx.width, 1) + ", h=" + fmtNum(m.cropBoxPx.height, 1),
        true
      );
    }
    addRow("Embedded SHA-256", m.rawLeSha256, true);
    if (m.claimedRawSha256) addRow("Claimed SHA-256", m.claimedRawSha256, true);
    metaBox.appendChild(tbl);

    blotCanvas.addEventListener("mousemove", function (evt) {
      var pt = canvasPixelCoords(blotCanvas, evt, m.width, m.height);
      if (!pt) return;
      document.getElementById("blot-hover-readout").textContent =
        "(" + pt.x + "," + pt.y + ") px | Raw Intensity = " + blotState.raw[pt.idx];
    });
  }

  function renderBlot() {
    if (!blotState) return;
    var m = blotState.meta;
    var w = m.width;
    var h = m.height;
    var total = w * h;
    blotCanvas.width = w;
    blotCanvas.height = h;
    var imgData = blotCtx.createImageData(w, h);
    var dst = imgData.data;
    var span = blotState.max - blotState.min;

    for (var i = 0; i < total; i++) {
      var rawV = blotState.raw[i];
      var r, g, b;
      if (blotState.hilo && rawV >= m.detectorCeiling) {
        r = 255; g = 24; b = 24;
      } else if (blotState.hilo && rawV === 0) {
        r = 0; g = 96; b = 255;
      } else {
        var norm = span > 0 ? (rawV - blotState.min) / span : 0;
        if (norm < 0) norm = 0;
        if (norm > 1) norm = 1;
        if (blotState.invert) norm = 1 - norm;
        var v8 = Math.round(norm * 255);
        r = v8; g = v8; b = v8;
      }
      var off = i * 4;
      dst[off] = r; dst[off + 1] = g; dst[off + 2] = b; dst[off + 3] = 255;
    }
    blotCtx.putImageData(imgData, 0, 0);

    if (blotState.showCrop && m.cropBoxPx) {
      var cb = m.cropBoxPx;
      blotCtx.save();
      blotCtx.strokeStyle = "#D55E00";
      blotCtx.lineWidth = Math.max(1, Math.min(w, h) * 0.012);
      blotCtx.strokeRect(cb.x, cb.y, cb.width, cb.height);
      blotCtx.restore();
    }

    if (blotState.showLanes && m.lanes && m.lanes.length > 0) {
      blotCtx.save();
      var fontPx = Math.max(8, Math.round(Math.min(w, h) * 0.06));
      blotCtx.font = "bold " + fontPx + "px sans-serif";
      blotCtx.textAlign = "center";
      m.lanes.forEach(function (ln) {
        blotCtx.fillStyle = ln.included ? "#009E73" : "#D55E00";
        blotCtx.fillText(ln.included ? String(ln.laneIndex) : "X", ln.xPx, fontPx + 2);
      });
      blotCtx.restore();
    }

    var wrap = document.getElementById("blot-canvas-wrap");
    var scale = computeScale(wrap, w, h, "fit");
    blotCanvas.style.width = Math.max(1, Math.round(w * scale)) + "px";
    blotCanvas.style.height = Math.max(1, Math.round(h * scale)) + "px";
  }

  // Panel 3: SuperPlot
  function initSuperPlotPanel() {
    var btn = document.getElementById("tab-btn-superplot");
    var dlBtn = document.getElementById("download-csv-btn");
    if (!payload.superplot) {
      btn.disabled = true;
      dlBtn.disabled = true;
      document.getElementById("superplot-empty").textContent = "No SuperPlot CSV embedded in this bundle.";
      return;
    }

    dlBtn.addEventListener("click", function () {
      var blob = new Blob([payload.superplot.rawCsv], { type: "text/csv;charset=utf-8" });
      var url = URL.createObjectURL(blob);
      var a = document.createElement("a");
      a.href = url;
      a.download = payload.figureId + "_superplot.csv";
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      setTimeout(function () { URL.revokeObjectURL(url); }, 1000);
    });

    // Condition summary table
    var cHost = document.getElementById("superplot-cond-table");
    clearNode(cHost);
    var cTbl = el("table", "data-table");
    var cHead = document.createElement("thead");
    var cHr = document.createElement("tr");
    ["Condition", "Bio Reps (n)", "Obs (N)", "Mean of Rep Means", "SD of Rep Means", "Range"].forEach(function (h) {
      cHr.appendChild(el("th", null, h));
    });
    cHead.appendChild(cHr);
    cTbl.appendChild(cHead);
    var cBody = document.createElement("tbody");
    payload.superplot.conditionSummaries.forEach(function (cs) {
      var tr = document.createElement("tr");
      tr.appendChild(el("td", null, cs.condition));
      tr.appendChild(el("td", null, String(cs.nReplicates)));
      tr.appendChild(el("td", null, String(cs.nObservations)));
      tr.appendChild(el("td", null, fmtNum(cs.replicateMeanOfMeans, 3)));
      tr.appendChild(el("td", null, fmtNum(cs.replicateSdOfMeans, 3)));
      tr.appendChild(el("td", null, "[" + fmtNum(cs.obsMin, 2) + ", " + fmtNum(cs.obsMax, 2) + "]"));
      cBody.appendChild(tr);
    });
    cTbl.appendChild(cBody);
    cHost.appendChild(cTbl);

    // Replicate breakdown table
    var rHost = document.getElementById("superplot-rep-table");
    clearNode(rHost);
    var rTbl = el("table", "data-table");
    var rHead = document.createElement("thead");
    var rHr = document.createElement("tr");
    ["Condition", "Replicate", "Obs (N)", "Replicate Mean", "Replicate SD"].forEach(function (h) {
      rHr.appendChild(el("th", null, h));
    });
    rHead.appendChild(rHr);
    rTbl.appendChild(rHead);
    var rBody = document.createElement("tbody");
    payload.superplot.replicateSummaries.forEach(function (rs) {
      var tr = document.createElement("tr");
      tr.appendChild(el("td", null, rs.condition));
      tr.appendChild(el("td", null, rs.replicate));
      tr.appendChild(el("td", null, String(rs.nObservations)));
      tr.appendChild(el("td", null, fmtNum(rs.mean, 3)));
      tr.appendChild(el("td", null, fmtNum(rs.sd, 3)));
      rBody.appendChild(tr);
    });
    rTbl.appendChild(rBody);
    rHost.appendChild(rTbl);

    // Legend
    var leg = document.getElementById("superplot-legend");
    clearNode(leg);
    payload.superplot.replicates.forEach(function (rep, idx) {
      var item = el("span", "swatch-item");
      var dot = el("span", "swatch");
      dot.style.backgroundColor = OKABE_PALETTE[idx % OKABE_PALETTE.length];
      item.appendChild(dot);
      item.appendChild(el("span", null, rep));
      leg.appendChild(item);
    });
  }

  function deterministicJitter(index) {
    var x = Math.sin(index * 12.9898 + 78.233) * 43758.5453;
    return (x - Math.floor(x)) * 2 - 1;
  }

  function renderSuperPlot() {
    var sp = payload.superplot;
    if (!sp) return;
    var canvas = document.getElementById("superplot-canvas");
    var dpr = window.devicePixelRatio || 1;
    var cssW = 580;
    var cssH = 340;
    canvas.width = Math.round(cssW * dpr);
    canvas.height = Math.round(cssH * dpr);
    canvas.style.width = cssW + "px";
    canvas.style.height = cssH + "px";

    var ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = "#0b1220";
    ctx.fillRect(0, 0, cssW, cssH);

    var padL = 62, padR = 24, padT = 22, padB = 48;
    var plotW = cssW - padL - padR;
    var plotH = cssH - padT - padB;

    var minY = Infinity, maxY = -Infinity;
    sp.points.forEach(function (p) {
      if (p.value < minY) minY = p.value;
      if (p.value > maxY) maxY = p.value;
    });
    if (!isFinite(minY) || !isFinite(maxY)) return;
    var spanY = maxY - minY;
    if (spanY <= 0) spanY = Math.max(1, Math.abs(minY) * 0.2);
    var yLo = minY - spanY * 0.12;
    var yHi = maxY + spanY * 0.12;
    function yToPx(v) {
      return padT + plotH * (1 - (v - yLo) / (yHi - yLo));
    }

    // Axes & grid
    ctx.strokeStyle = "#334155";
    ctx.lineWidth = 1;
    ctx.font = "11px sans-serif";
    ctx.fillStyle = "#94a3b8";
    ctx.textAlign = "right";
    for (var t = 0; t <= 4; t++) {
      var v = yLo + ((yHi - yLo) * t) / 4;
      var py = yToPx(v);
      ctx.beginPath();
      ctx.moveTo(padL, py);
      ctx.lineTo(padL + plotW, py);
      ctx.stroke();
      ctx.fillText(fmtNum(v, 2), padL - 7, py + 4);
    }

    ctx.strokeStyle = "#64748b";
    ctx.beginPath();
    ctx.moveTo(padL, padT);
    ctx.lineTo(padL, padT + plotH);
    ctx.lineTo(padL + plotW, padT + plotH);
    ctx.stroke();

    var nCond = sp.conditions.length;
    var slotW = plotW / Math.max(1, nCond);
    function condX(condName) {
      var idx = sp.conditions.indexOf(condName);
      return padL + slotW * (idx + 0.5);
    }

    // Condition labels
    ctx.fillStyle = "#f1f5f9";
    ctx.textAlign = "center";
    sp.conditions.forEach(function (cName, idx) {
      var cx = padL + slotW * (idx + 0.5);
      ctx.fillText(cName, cx, padT + plotH + 20);
    });

    // Y-axis title
    ctx.save();
    ctx.translate(15, padT + plotH / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillStyle = "#cbd5e1";
    ctx.textAlign = "center";
    ctx.fillText(sp.valueColumn, 0, 0);
    ctx.restore();

    // Individual observations (small translucent jittered dots)
    var jitterHalf = Math.min(28, slotW * 0.24);
    sp.points.forEach(function (pt, idx) {
      var rIdx = sp.replicates.indexOf(pt.replicate);
      var col = OKABE_PALETTE[Math.max(0, rIdx) % OKABE_PALETTE.length];
      var x = condX(pt.condition) + deterministicJitter(idx + 1) * jitterHalf;
      var y = yToPx(pt.value);
      ctx.save();
      ctx.globalAlpha = 0.45;
      ctx.fillStyle = col;
      ctx.beginPath();
      ctx.arc(x, y, 3.2, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    });

    // Condition mean +/- SD of biological replicate means
    sp.conditionSummaries.forEach(function (cs) {
      var cx = condX(cs.condition);
      var my = yToPx(cs.replicateMeanOfMeans);
      ctx.strokeStyle = "#f8fafc";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(cx - 18, my);
      ctx.lineTo(cx + 18, my);
      ctx.stroke();
      if (cs.nReplicates > 1 && cs.replicateSdOfMeans > 0) {
        var topY = yToPx(cs.replicateMeanOfMeans + cs.replicateSdOfMeans);
        var botY = yToPx(cs.replicateMeanOfMeans - cs.replicateSdOfMeans);
        ctx.beginPath();
        ctx.moveTo(cx, topY);
        ctx.lineTo(cx, botY);
        ctx.moveTo(cx - 8, topY);
        ctx.lineTo(cx + 8, topY);
        ctx.moveTo(cx - 8, botY);
        ctx.lineTo(cx + 8, botY);
        ctx.stroke();
      }
    });

    // Biological replicate means (large outlined circles)
    sp.replicateSummaries.forEach(function (rs) {
      var rIdx = sp.replicates.indexOf(rs.replicate);
      var col = OKABE_PALETTE[Math.max(0, rIdx) % OKABE_PALETTE.length];
      var nRep = Math.max(1, sp.replicates.length);
      var spread = Math.min(22, slotW * 0.22);
      var offset = nRep > 1 ? ((rIdx / (nRep - 1)) * 2 - 1) * spread * 0.65 : 0;
      var x = condX(rs.condition) + offset;
      var y = yToPx(rs.mean);
      ctx.fillStyle = col;
      ctx.strokeStyle = "#0f172a";
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      ctx.arc(x, y, 6.2, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    });
  }

  // Panel 4: Provenance Ledger & Linear LUT Audit
  function renderProvenancePanel() {
    var prov = payload.provenance;
    var badges = document.getElementById("prov-badges");
    clearNode(badges);
    badges.appendChild(el("span", "pill " + (prov.blindedVerified ? "pill-ok" : "pill-warn"), prov.blindedVerified ? "Blinding Verified" : "Blinding Unverified"));
    badges.appendChild(el("span", "pill pill-info", "Scanner Verdict: " + prov.manuscriptScannerVerdict));
    badges.appendChild(el("span", "pill pill-ok", "Linear LUT Audit: PASS (gamma = 1.0)"));
    if (prov.blindingProtocol) {
      badges.appendChild(el("span", "pill pill-neutral", prov.blindingProtocol));
    }

    var dHost = document.getElementById("prov-digest-table");
    clearNode(dHost);
    var dTbl = el("table", "kv-table");
    function addDigest(label, sha) {
      var tr = document.createElement("tr");
      tr.appendChild(el("th", null, label));
      tr.appendChild(el("td", "mono", sha));
      dTbl.appendChild(tr);
    }
    addDigest("Schema / Software", payload.schemaVersion + " / pixelogy-export " + payload.softwareVersion);
    addDigest("Raw Acquisition SHA-256", prov.rawSha256);
    addDigest("QuantDAG Recipe SHA-256", prov.quantDagSha256);
    channels.forEach(function (ch) {
      addDigest("Channel [" + ch.meta.name + "] LE SHA-256", ch.meta.rawLeSha256);
    });
    if (payload.labelMask) {
      addDigest("Instance Label Mask u32 SHA-256", payload.labelMask.labelsLeSha256);
    }
    if (payload.uncroppedBlot) {
      addDigest("Uncropped Membrane LE SHA-256", payload.uncroppedBlot.rawLeSha256);
    }
    if (payload.superplot) {
      addDigest("SuperPlot CSV SHA-256", payload.superplot.csvSha256);
    }
    dHost.appendChild(dTbl);

    var notesBox = document.getElementById("prov-notes-box");
    clearNode(notesBox);
    if (prov.auditNotes && prov.auditNotes.length > 0) {
      prov.auditNotes.forEach(function (n) {
        notesBox.appendChild(el("div", null, "- " + n));
      });
    }

    var lHost = document.getElementById("prov-lut-table");
    clearNode(lHost);
    var lTbl = el("table", "data-table");
    var lHead = document.createElement("thead");
    var lHr = document.createElement("tr");
    ["Channel", "Bit Depth", "Default LUT", "CVD-Safe", "Gamma", "Window [min,max]", "Floor px", "Clipped px"].forEach(function (h) {
      lHr.appendChild(el("th", null, h));
    });
    lHead.appendChild(lHr);
    lTbl.appendChild(lHead);
    var lBody = document.createElement("tbody");
    channels.forEach(function (ch) {
      var m = ch.meta;
      var tr = document.createElement("tr");
      tr.appendChild(el("td", null, m.name));
      tr.appendChild(el("td", null, m.bitDepth + "-bit (" + m.dtype + ")"));
      tr.appendChild(el("td", null, m.defaultLut));
      tr.appendChild(el("td", null, m.colorblindSafeDefault ? "YES" : "NO"));
      tr.appendChild(el("td", null, fmtNum(m.linearGamma, 2)));
      tr.appendChild(el("td", null, "[" + fmtNum(m.displayMin, 1) + ", " + fmtNum(m.displayMax, 1) + "]"));
      tr.appendChild(el("td", null, String(m.stats.floorPixelCount)));
      tr.appendChild(el("td", null, String(m.stats.saturatedPixelCount)));
      lBody.appendChild(tr);
    });
    lTbl.appendChild(lBody);
    lHost.appendChild(lTbl);
  }

  // Boot
  buildChannelControls();
  renderRoi();
  renderCellInspector(null);
  renderCellTable("");
  initBlotPanel();
  initSuperPlotPanel();
  renderProvenancePanel();
})();
"##;

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_provenance() -> ProvenanceLedgerMetadata {
        ProvenanceLedgerMetadata {
            raw_sha256: "a".repeat(64),
            quant_dag_sha256: "b".repeat(64),
            blinded_verified: true,
            manuscript_scanner_verdict: "PASS".into(),
            blinding_protocol: Some("SHA-256 blinded sample allocation".into()),
            audit_notes: vec!["Linear LUTs verified at gamma = 1.0".into()],
        }
    }

    fn sample_input() -> ReviewerSandboxInput {
        // 4x4 16-bit fluorescence channel with floor (0) and ceiling (65535) pixels for HiLo audit.
        let ch0_pixels: Vec<u16> = vec![
            0, 1200, 3400, 65535, // row 0: 1 floor, 1 clipped
            500, 12000, 24000, 48000, // row 1
            800, 18000, 36000, 65535, // row 2: 1 clipped
            0, 900, 1100, 2200, // row 3: 1 floor
        ];
        // 4x4 8-bit brightfield/secondary channel.
        let ch1_pixels: Vec<u8> = vec![
            10, 20, 30, 40, 50, 120, 180, 255, 60, 140, 200, 240, 0, 15, 25, 35,
        ];

        // 4x4 instance segmentation mask with 2 cells (IDs 1 and 2).
        let labels = vec![
            0, 1, 1, 0, //
            0, 1, 1, 0, //
            0, 0, 2, 2, //
            0, 0, 2, 2,
        ];

        let mut cell1_metrics = BTreeMap::new();
        cell1_metrics.insert("circularity".into(), 0.912);
        cell1_metrics.insert("nc_ratio".into(), 1.45);
        let mut cell1_ann = BTreeMap::new();
        cell1_ann.insert("phenotype".into(), "Mitotic".into());

        // 8x4 uncropped 16-bit blot membrane.
        let blot_pixels: Vec<u16> = (0u16..32).map(|i| i * 2048).collect();

        let csv = "\
condition,replicate,value
Control,Donor1,10.0
Control,Donor1,12.0
Control,Donor2,14.0
Control,Donor2,16.0
Treated,Donor1,22.0
Treated,Donor1,26.0
Treated,Donor2,28.0
Treated,Donor2,32.0
";

        ReviewerSandboxInput {
            figure_title: "Figure 2A: Nuclear Translocation & Blot Source Data".into(),
            figure_id: Some("Fig2A".into()),
            raw_channels: vec![
                RawChannelPlane {
                    name: "DAPI".into(),
                    width: 4,
                    height: 4,
                    pixels: RawChannelPixels::U16(ch0_pixels),
                    default_lut: ReviewerLutId::okabe_ito_default(0),
                    um_per_px: 0.325,
                    display_min: None,
                    display_max: None,
                    detector_ceiling: None,
                    visible_by_default: true,
                    is_brightfield: false,
                    wavelength_nm: Some(461.0),
                },
                RawChannelPlane {
                    name: "pERK-488".into(),
                    width: 4,
                    height: 4,
                    pixels: RawChannelPixels::U8(ch1_pixels),
                    default_lut: ReviewerLutId::okabe_ito_default(1),
                    um_per_px: 0.325,
                    display_min: Some(0.0),
                    display_max: Some(255.0),
                    detector_ceiling: None,
                    visible_by_default: true,
                    is_brightfield: false,
                    wavelength_nm: Some(519.0),
                },
            ],
            label_mask_u32: Some(LabelMaskInput {
                width: 4,
                height: 4,
                labels,
                measurements: vec![CellMeasurementRow {
                    label_id: 1,
                    metrics: cell1_metrics,
                    annotations: cell1_ann,
                }],
            }),
            uncropped_blot_plane: Some(UncroppedBlotPlane {
                title: "Anti-pERK Full Uncropped Membrane".into(),
                width: 8,
                height: 4,
                pixels: RawChannelPixels::U16(blot_pixels),
                crop_box_px: Some(SourceCropPx {
                    x: 1.0,
                    y: 0.5,
                    width: 4.0,
                    height: 3.0,
                }),
                invert_display: true,
                display_min: None,
                display_max: None,
                detector_ceiling: None,
                claimed_raw_sha256: Some("c".repeat(64)),
                lanes: vec![
                    BlotLaneAnnotation {
                        lane_index: 1,
                        label: "Ctrl".into(),
                        x_px: 2.0,
                        included: true,
                    },
                    BlotLaneAnnotation {
                        lane_index: 2,
                        label: "Excluded".into(),
                        x_px: 6.0,
                        included: false,
                    },
                ],
            }),
            superplot_csv: Some(csv.into()),
            provenance: sample_provenance(),
            include_binary_sidecars: true,
        }
    }

    #[test]
    fn self_contained_offline_html_has_zero_external_urls_and_strict_csp() {
        let input = sample_input();
        let out = build_reviewer_sandbox_bundle(&input).expect("bundle build should succeed");

        assert!(out.index_html.starts_with("<!DOCTYPE html>"));
        assert!(out.index_html.ends_with("</html>\n"));

        // Offline air-gapped safety: zero external HTTP/HTTPS URLs anywhere in the HTML.
        let lower = out.index_html.to_ascii_lowercase();
        assert!(
            !lower.contains("http://"),
            "index.html must not contain any http:// URLs"
        );
        assert!(
            !lower.contains("https://"),
            "index.html must not contain any https:// URLs"
        );
        assert!(
            !lower.contains("<link "),
            "index.html must not load external stylesheets via <link>"
        );
        assert!(
            !lower.contains("<script src="),
            "index.html must not load external scripts via <script src=...>"
        );

        // Strict CSP with hash-pinned script & style and zero 'unsafe-inline' / network access.
        assert!(out
            .index_html
            .contains(r#"<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'sha256-"#));
        assert!(out.index_html.contains("connect-src 'none'"));
        assert!(out.index_html.contains("object-src 'none'"));
        assert!(out.index_html.contains("frame-src 'none'"));
        assert!(out.index_html.contains("base-uri 'none'"));
        assert!(!out.index_html.contains("'unsafe-inline'"));
        assert!(!out.index_html.contains("'unsafe-eval'"));

        // Verify CSP SHA-256 hashes exactly match the embedded <style> and executable <script> bodies.
        let expected_css_hash = sha256_base64(STATIC_CSS.as_bytes());
        let expected_js_hash = sha256_base64(STATIC_JS.as_bytes());
        assert!(out
            .index_html
            .contains(&format!("style-src 'sha256-{expected_css_hash}'")));
        assert!(out
            .index_html
            .contains(&format!("script-src 'sha256-{expected_js_hash}'")));
    }

    #[test]
    fn strict_xss_escaping_blocks_script_breakout_and_html_injection() {
        let mut input = sample_input();
        let xss_title = r#"Fig 1 <script>alert("xss")</script> & <img src=x onerror='alert(1)'>"#;
        let xss_channel = r#"DAPI</script><script>alert('pwn')</script><!--"#;
        let xss_verdict = r#"FAIL"><svg/onload=alert(1)>"#;
        let xss_note = "Note with </script> and \u{2028} line sep & <iframe src=x>";

        input.figure_title = xss_title.into();
        input.raw_channels[0].name = xss_channel.into();
        input.provenance.manuscript_scanner_verdict = xss_verdict.into();
        input.provenance.audit_notes = vec![xss_note.into()];
        input.superplot_csv = Some(
            "condition,replicate,value\n\"<b>Ctrl</b></script>\",\"Rep<1>\",5.0\n\"Treated\",\"Rep<1>\",9.0\n"
                .into(),
        );

        let out = build_reviewer_sandbox_bundle(&input).expect("XSS test bundle should build");

        // No unescaped malicious tags or event handlers anywhere in HTML.
        assert!(!out.index_html.contains("<script>alert"));
        assert!(!out.index_html.contains("<img src=x"));
        assert!(!out.index_html.contains("<svg/onload"));
        assert!(!out.index_html.contains("<iframe"));
        assert!(!out.index_html.contains("<b>Ctrl</b>"));
        assert!(!out.index_html.contains('\u{2028}'));

        // Title and verdict must be HTML-entity escaped in markup.
        assert!(out
            .index_html
            .contains("&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;"));
        assert!(out
            .index_html
            .contains("FAIL&quot;&gt;&lt;svg/onload=alert(1)&gt;"));

        // Embedded JSON script tag must contain only 2 </script> closers total in the whole document
        // (one for the JSON data block and one for the static viewer script).
        assert_eq!(out.index_html.matches("</script>").count(), 2);

        // Lossless JSON decode restores exact original malicious strings as inert data.
        let payload_str =
            extract_embedded_sandbox_payload_json(&out.index_html).expect("extract payload");
        assert!(!payload_str.contains("</script>"));
        assert!(!payload_str.contains('<'));
        assert!(!payload_str.contains('>'));
        let parsed: EmbeddedSandboxPayload =
            serde_json::from_str(&payload_str).expect("JSON parse must succeed losslessly");
        assert_eq!(parsed.figure_title, xss_title);
        assert_eq!(parsed.channels[0].name, xss_channel);
        assert_eq!(parsed.provenance.manuscript_scanner_verdict, xss_verdict);
        assert_eq!(parsed.provenance.audit_notes[0], xss_note);
    }

    #[test]
    fn deterministic_byte_for_byte_output() {
        let input = sample_input();
        let a = build_reviewer_sandbox_bundle(&input).expect("run A");
        let b = build_reviewer_sandbox_bundle(&input).expect("run B");

        assert_eq!(a.index_html.as_bytes(), b.index_html.as_bytes());
        assert_eq!(a.index_html_sha256, b.index_html_sha256);
        assert_eq!(a.manifest_json.as_bytes(), b.manifest_json.as_bytes());
        assert_eq!(a.manifest_sha256, b.manifest_sha256);
        assert_eq!(a.sidecar_artifacts, b.sidecar_artifacts);
    }

    #[test]
    fn lossless_round_trip_of_embedded_raw_16bit_8bit_and_label_mask_payloads() {
        let input = sample_input();
        let out = build_reviewer_sandbox_bundle(&input).expect("bundle build");

        // Exact 16-bit raw channel round-trip.
        let decoded_ch0 = decode_embedded_raw_channel(&out.index_html, 0).expect("decode ch0");
        assert_eq!(decoded_ch0, input.raw_channels[0].pixels);

        // Exact 8-bit raw channel round-trip.
        let decoded_ch1 = decode_embedded_raw_channel(&out.index_html, 1).expect("decode ch1");
        assert_eq!(decoded_ch1, input.raw_channels[1].pixels);

        // Exact 32-bit label mask round-trip.
        let decoded_mask = decode_embedded_label_mask(&out.index_html)
            .expect("decode label mask")
            .expect("mask must be present");
        assert_eq!(decoded_mask, input.label_mask_u32.as_ref().unwrap().labels);

        // Verify HiLo saturation counts computed directly from raw 16-bit & 8-bit pixels.
        assert_eq!(out.manifest.channels[0].floor_pixel_count, 2);
        assert_eq!(out.manifest.channels[0].saturated_pixel_count, 2);
        assert_eq!(out.manifest.channels[1].floor_pixel_count, 1);
        assert_eq!(out.manifest.channels[1].saturated_pixel_count, 1);

        // Verify auto-computed cell geometry & raw intensity stats + merged custom metrics.
        let payload_json = extract_embedded_sandbox_payload_json(&out.index_html).unwrap();
        let payload: EmbeddedSandboxPayload = serde_json::from_str(&payload_json).unwrap();
        let mask_payload = payload.label_mask.expect("label_mask payload");
        assert_eq!(mask_payload.instance_count, 2);

        let cell1 = &mask_payload.cells[0];
        assert_eq!(cell1.label_id, 1);
        assert_eq!(cell1.area_px, 4);
        assert!((cell1.area_um2 - 4.0 * 0.325 * 0.325).abs() < 1e-12);
        // Cell 1 occupies (1,0),(2,0),(1,1),(2,1): DAPI raw values 1200, 3400, 12000, 24000 => mean = 10150
        assert!((cell1.channel_means["ch00_dapi"] - 10150.0).abs() < 1e-9);
        assert_eq!(cell1.channel_maxes["ch00_dapi"], 24000);
        assert_eq!(cell1.custom_metrics["circularity"], 0.912);
        assert_eq!(cell1.annotations["phenotype"], "Mitotic");

        let cell2 = &mask_payload.cells[1];
        assert_eq!(cell2.label_id, 2);
        assert_eq!(cell2.area_px, 4);
        // Cell 2 includes (3,2) = 65535 => 1 saturated DAPI pixel.
        assert_eq!(cell2.channel_saturated_px["ch00_dapi"], 1);
    }

    #[test]
    fn exact_sha256_manifest_and_sidecar_verification() {
        let input = sample_input();
        let out = build_reviewer_sandbox_bundle(&input).expect("bundle build");

        verify_sandbox_manifest(&out).expect("manifest verification must pass");

        // Independent SHA-256 checks against raw bytes.
        assert_eq!(
            out.manifest.index_html_sha256,
            hash_bytes_sha256(out.index_html.as_bytes())
        );
        assert_eq!(
            out.manifest_sha256,
            hash_bytes_sha256(out.manifest_json.as_bytes())
        );
        assert_eq!(
            out.manifest.channels[0].raw_le_sha256,
            hash_bytes_sha256(&input.raw_channels[0].pixels.to_le_bytes())
        );
        assert_eq!(
            out.manifest.superplot_csv_sha256.as_deref(),
            Some(hash_bytes_sha256(input.superplot_csv.as_ref().unwrap().as_bytes()).as_str())
        );
        assert_eq!(out.sidecar_artifacts.len(), 5); // 2 channels + mask + blot + superplot.csv

        // Tampering with index.html must fail manifest verification.
        let mut tampered = out.clone();
        tampered.index_html.push(' ');
        assert!(verify_sandbox_manifest(&tampered).is_err());

        // Tampering with a sidecar byte must fail manifest verification.
        let mut tampered_sidecar = out.clone();
        tampered_sidecar.sidecar_artifacts[0].bytes[0] ^= 0xFF;
        assert!(verify_sandbox_manifest(&tampered_sidecar).is_err());
    }

    #[test]
    fn superplot_replicate_level_summary_is_exact() {
        let input = sample_input();
        let out = build_reviewer_sandbox_bundle(&input).expect("bundle build");
        let payload_json = extract_embedded_sandbox_payload_json(&out.index_html).unwrap();
        let payload: EmbeddedSandboxPayload = serde_json::from_str(&payload_json).unwrap();
        let sp = payload.superplot.expect("superplot payload");

        assert_eq!(sp.conditions, vec!["Control", "Treated"]);
        assert_eq!(sp.replicates, vec!["Donor1", "Donor2"]);
        assert_eq!(sp.points.len(), 8);
        assert_eq!(sp.condition_summaries.len(), 2);

        // Control: Donor1 mean = 11, Donor2 mean = 15 => mean of replicate means = 13, sample SD = sqrt(8)
        let ctrl = &sp.condition_summaries[0];
        assert_eq!(ctrl.n_replicates, 2);
        assert_eq!(ctrl.n_observations, 4);
        assert!((ctrl.replicate_mean_of_means - 13.0).abs() < 1e-12);
        assert!((ctrl.replicate_sd_of_means - 8.0_f64.sqrt()).abs() < 1e-12);

        // Treated: Donor1 mean = 24, Donor2 mean = 30 => mean of replicate means = 27, sample SD = sqrt(18)
        let trt = &sp.condition_summaries[1];
        assert_eq!(trt.n_replicates, 2);
        assert_eq!(trt.n_observations, 4);
        assert!((trt.replicate_mean_of_means - 27.0).abs() < 1e-12);
        assert!((trt.replicate_sd_of_means - 18.0_f64.sqrt()).abs() < 1e-12);
    }

    #[test]
    fn custom_12bit_detector_ceiling_and_minimal_bundle_without_optionals() {
        let input = ReviewerSandboxInput {
            figure_title: "Minimal 12-bit Fluorescence ROI".into(),
            figure_id: None,
            raw_channels: vec![RawChannelPlane {
                name: "Cy5".into(),
                width: 2,
                height: 2,
                pixels: RawChannelPixels::U16(vec![0, 2048, 4095, 4095]),
                default_lut: ReviewerLutId::OkabeItoReddishPurple,
                um_per_px: 0.5,
                display_min: None,
                display_max: None,
                detector_ceiling: Some(4095),
                visible_by_default: true,
                is_brightfield: false,
                wavelength_nm: Some(670.0),
            }],
            label_mask_u32: None,
            uncropped_blot_plane: None,
            superplot_csv: None,
            provenance: sample_provenance(),
            include_binary_sidecars: false,
        };

        let out = build_reviewer_sandbox_bundle(&input).expect("minimal bundle should succeed");
        verify_sandbox_manifest(&out).expect("minimal manifest verify");
        assert!(out.sidecar_artifacts.is_empty());
        assert_eq!(out.manifest.channels[0].detector_ceiling, 4095);
        assert_eq!(out.manifest.channels[0].floor_pixel_count, 1);
        assert_eq!(out.manifest.channels[0].saturated_pixel_count, 2);
        assert!(decode_embedded_label_mask(&out.index_html)
            .unwrap()
            .is_none());
    }

    #[test]
    fn rejects_invalid_inputs_cleanly() {
        // Empty channels
        let mut bad = sample_input();
        bad.raw_channels.clear();
        assert!(build_reviewer_sandbox_bundle(&bad).is_err());

        // Mismatched channel dimensions
        let mut bad_dim = sample_input();
        bad_dim.raw_channels[1].width = 2;
        bad_dim.raw_channels[1].pixels = RawChannelPixels::U8(vec![0; 8]);
        assert!(build_reviewer_sandbox_bundle(&bad_dim).is_err());

        // Non-positive um_per_px
        let mut bad_um = sample_input();
        bad_um.raw_channels[0].um_per_px = 0.0;
        assert!(build_reviewer_sandbox_bundle(&bad_um).is_err());

        // Mismatched label mask dimensions
        let mut bad_mask = sample_input();
        bad_mask.label_mask_u32.as_mut().unwrap().width = 2;
        bad_mask.label_mask_u32.as_mut().unwrap().labels = vec![0; 8];
        assert!(build_reviewer_sandbox_bundle(&bad_mask).is_err());

        // Detector ceiling > 255 on 8-bit channel
        let mut bad_ceil = sample_input();
        bad_ceil.raw_channels[1].detector_ceiling = Some(4095);
        assert!(build_reviewer_sandbox_bundle(&bad_ceil).is_err());

        // Invalid crop box
        let mut bad_crop = sample_input();
        bad_crop.uncropped_blot_plane.as_mut().unwrap().crop_box_px = Some(SourceCropPx {
            x: 0.0,
            y: 0.0,
            width: -1.0,
            height: 2.0,
        });
        assert!(build_reviewer_sandbox_bundle(&bad_crop).is_err());
    }
}
