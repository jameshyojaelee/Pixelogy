//! Core schema types for the Pixelogy Verified Figure Protocol (`C2PA-for-Science`).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// Canonical schema version identifier for `VerifiedFigureReceipt`.
pub const VERIFIED_FIGURE_SCHEMA_VERSION: &str = "pixelogy-verified-figure-v1";

fn default_gamma() -> f64 {
    1.0
}

/// Paired SHA-256 and BLAKE3 cryptographic digests for a raw scientific input asset.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct RawDigestPair {
    pub sha256: String,
    pub blake3: String,
}

/// Linear lookup-table display bounds recorded for an image channel.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LinearLutBound {
    pub channel: String,
    pub min: f64,
    pub max: f64,
    #[serde(default = "default_gamma")]
    pub gamma: f64,
}

/// Pixel-space crop rectangle applied to a panel relative to its raw source image.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct CropRegionPx {
    pub panel_id: String,
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

/// High-level integrity verdict emitted by the Pixelogy manuscript scanner.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ManuscriptScannerStatus {
    Pass,
    Warn,
    Fail,
    NotRun,
}

impl ManuscriptScannerStatus {
    #[inline]
    pub const fn as_canonical_str(self) -> &'static str {
        match self {
            Self::Pass => "pass",
            Self::Warn => "warn",
            Self::Fail => "fail",
            Self::NotRun => "not_run",
        }
    }
}

/// Summary verdict from the manuscript integrity / duplication / splice-seam scanner.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManuscriptScannerVerdict {
    pub status: ManuscriptScannerStatus,
    pub scanner_version: String,
    pub findings_count: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary: Option<String>,
}

impl ManuscriptScannerVerdict {
    /// Convenience constructor for a clean passing scanner run.
    pub fn pass(scanner_version: impl Into<String>) -> Self {
        Self {
            status: ManuscriptScannerStatus::Pass,
            scanner_version: scanner_version.into(),
            findings_count: 0,
            summary: None,
        }
    }

    /// Convenience constructor when the manuscript scanner was not executed.
    pub fn not_run() -> Self {
        Self {
            status: ManuscriptScannerStatus::NotRun,
            scanner_version: String::new(),
            findings_count: 0,
            summary: None,
        }
    }
}

/// Cryptographically signable scientific provenance receipt embedded losslessly into
/// publication figures (`PNG`, `SVG`, `PDF`) or distributed as standalone JSON.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VerifiedFigureReceipt {
    pub schema_version: String,
    pub figure_id: String,
    pub software_version: String,
    pub raw_asset_hashes: BTreeMap<String, RawDigestPair>,
    pub quant_dag_sha256: String,
    pub display_dag_sha256: String,
    pub linear_lut_bounds: Vec<LinearLutBound>,
    pub crop_regions_px: Vec<CropRegionPx>,
    pub blinded_analysis: bool,
    pub representative_rank_percentile: Option<f64>,
    pub manuscript_scanner_verdict: ManuscriptScannerVerdict,
    pub pixel_payload_sha256: String,
    #[serde(default)]
    pub signer_pubkey_hex: Option<String>,
    #[serde(default)]
    pub signature_hex: Option<String>,
}

impl VerifiedFigureReceipt {
    /// Create a new unsigned `VerifiedFigureReceipt` pre-populated with
    /// `schema_version = "pixelogy-verified-figure-v1"`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        figure_id: impl Into<String>,
        software_version: impl Into<String>,
        raw_asset_hashes: BTreeMap<String, RawDigestPair>,
        quant_dag_sha256: impl Into<String>,
        display_dag_sha256: impl Into<String>,
        linear_lut_bounds: Vec<LinearLutBound>,
        crop_regions_px: Vec<CropRegionPx>,
        blinded_analysis: bool,
        representative_rank_percentile: Option<f64>,
        manuscript_scanner_verdict: ManuscriptScannerVerdict,
        pixel_payload_sha256: impl Into<String>,
    ) -> Self {
        Self {
            schema_version: VERIFIED_FIGURE_SCHEMA_VERSION.to_string(),
            figure_id: figure_id.into(),
            software_version: software_version.into(),
            raw_asset_hashes,
            quant_dag_sha256: quant_dag_sha256.into(),
            display_dag_sha256: display_dag_sha256.into(),
            linear_lut_bounds,
            crop_regions_px,
            blinded_analysis,
            representative_rank_percentile,
            manuscript_scanner_verdict,
            pixel_payload_sha256: pixel_payload_sha256.into(),
            signer_pubkey_hex: None,
            signature_hex: None,
        }
    }
}

/// Detected container format of an artifact inspected by `verify_artifact_bytes`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArtifactFormat {
    Png,
    Svg,
    Pdf,
    JsonReceipt,
}

/// High-level cryptographic & pixel-integrity verification outcome.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VerificationStatus {
    /// Embedded receipt present, Ed25519 signature valid, and pixel/payload hash matches.
    Verified,
    /// Embedded receipt present and pixel/payload hash matches, but receipt is unsigned.
    UnsignedProvenanceOnly,
    /// Pixel/artwork payload bytes do not match the receipt's `pixel_payload_sha256` (or container integrity failed).
    TamperedPixelMismatch,
    /// Receipt signature is invalid, malformed, incomplete, or receipt metadata was tampered with.
    InvalidSignature,
    /// Artifact does not contain a Pixelogy Verified Figure receipt (or format unrecognized).
    MissingReceipt,
}

/// Single granular audit step within a `VerificationVerdict`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerificationCheck {
    pub name: String,
    pub passed: bool,
    pub detail: String,
}

impl VerificationCheck {
    pub fn pass(name: impl Into<String>, detail: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            passed: true,
            detail: detail.into(),
        }
    }

    pub fn fail(name: impl Into<String>, detail: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            passed: false,
            detail: detail.into(),
        }
    }
}

/// Structured verification verdict returned by `verify_receipt` and `verify_artifact_bytes`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VerificationVerdict {
    pub status: VerificationStatus,
    pub checks: Vec<VerificationCheck>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detected_format: Option<ArtifactFormat>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub receipt: Option<VerifiedFigureReceipt>,
}
