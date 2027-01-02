//! # `pixelogy-verify` — Verified Figure Protocol (`C2PA-for-Science`)
//!
//! Pure-Rust, `#![forbid(unsafe_code)]`, 100% permissively licensed cryptographic signing,
//! verification, and lossless multi-format receipt embedding & extraction for scientific figures.
//!
//! ## Supported Formats (Zero Pixel Alteration)
//! - **PNG**: Lossless `iTXt` chunk (`pixelogy.verified.v1`) with exact IEEE 802.3 CRC-32 and
//!   concatenated `IDAT` SHA-256 verification.
//! - **SVG**: Lossless `<metadata id="pixelogy-verified-v1">...</metadata>` inside `<svg>` with
//!   canonical content SHA-256 verification (excluding the metadata tag).
//! - **PDF**: Lossless `%%PIXELOGY_VERIFIED_V1:` comment/metadata block immediately before
//!   `startxref` (preserving all `xref`/`startxref` byte offsets) with exact pre-trailer payload
//!   SHA-256 verification.
//! - **JSON**: Standalone `VerifiedFigureReceipt` verification.

#![forbid(unsafe_code)]

pub mod crypto;
pub mod error;
pub mod pdf_embed;
pub mod png_embed;
pub mod receipt;
pub mod svg_embed;

pub use ed25519_dalek::{SigningKey, VerifyingKey};

pub use crate::crypto::{
    bytes_to_hex, canonical_signing_payload, hash_bytes_blake3, hash_bytes_sha256, hash_raw_asset,
    hex_to_bytes, sign_receipt, signing_key_from_hex, signing_key_from_seed, verify_receipt,
    verifying_key_from_hex, verifying_key_to_hex,
};
pub use crate::error::{VerifyError, VerifyResult};
pub use crate::pdf_embed::{
    embed_pdf_receipt, extract_pdf_receipt, pdf_pre_trailer_sha256, sign_and_embed_pdf,
    PDF_METADATA_MARKER,
};
pub use crate::png_embed::{
    crc32_ieee, embed_png_receipt, extract_png_receipt, png_pixel_payload_sha256,
    sign_and_embed_png, PNG_ITXT_KEYWORD, PNG_SIGNATURE,
};
pub use crate::receipt::{
    ArtifactFormat, CropRegionPx, LinearLutBound, ManuscriptScannerStatus,
    ManuscriptScannerVerdict, RawDigestPair, VerificationCheck, VerificationStatus,
    VerificationVerdict, VerifiedFigureReceipt, VERIFIED_FIGURE_SCHEMA_VERSION,
};
pub use crate::svg_embed::{
    embed_svg_receipt, extract_svg_receipt, sign_and_embed_svg, svg_canonical_payload_sha256,
    SVG_METADATA_ID,
};

/// Auto-detect artifact format from magic bytes first, falling back to `filename_hint`.
pub fn detect_artifact_format(bytes: &[u8], filename_hint: Option<&str>) -> Option<ArtifactFormat> {
    if bytes.starts_with(&PNG_SIGNATURE) {
        return Some(ArtifactFormat::Png);
    }
    if bytes.starts_with(b"%PDF-") {
        return Some(ArtifactFormat::Pdf);
    }

    if let Ok(text) = std::str::from_utf8(bytes) {
        let trimmed = text.trim_start_matches('\u{FEFF}').trim_start();
        if trimmed.starts_with('{') {
            return Some(ArtifactFormat::JsonReceipt);
        }
        if trimmed.starts_with('<') && (trimmed.starts_with("<svg") || trimmed.contains("<svg")) {
            return Some(ArtifactFormat::Svg);
        }
    }

    if let Some(hint) = filename_hint {
        let lower = hint.trim().to_ascii_lowercase();
        if lower.ends_with(".png") {
            return Some(ArtifactFormat::Png);
        }
        if lower.ends_with(".svg") {
            return Some(ArtifactFormat::Svg);
        }
        if lower.ends_with(".pdf") {
            return Some(ArtifactFormat::Pdf);
        }
        if lower.ends_with(".json") {
            return Some(ArtifactFormat::JsonReceipt);
        }
    }

    None
}

fn verify_json_receipt_bytes(bytes: &[u8]) -> VerificationVerdict {
    let text = match std::str::from_utf8(bytes) {
        Ok(s) => s.trim_start_matches('\u{FEFF}').trim(),
        Err(err) => {
            return VerificationVerdict {
                status: VerificationStatus::MissingReceipt,
                checks: vec![VerificationCheck::fail(
                    "json_receipt_parse",
                    format!("JSON receipt is not valid UTF-8: {err}"),
                )],
                detected_format: Some(ArtifactFormat::JsonReceipt),
                receipt: None,
            };
        }
    };

    match serde_json::from_str::<VerifiedFigureReceipt>(text) {
        Ok(receipt) => {
            let mut verdict = verify_receipt(&receipt, None);
            verdict.checks.insert(
                0,
                VerificationCheck::pass(
                    "json_receipt_parse",
                    "parsed standalone VerifiedFigureReceipt JSON",
                ),
            );
            verdict.detected_format = Some(ArtifactFormat::JsonReceipt);
            verdict
        }
        Err(err) => {
            // Distinguish a tampered receipt JSON from an unrelated JSON file.
            let looks_like_receipt = text.contains(VERIFIED_FIGURE_SCHEMA_VERSION)
                || text.contains("\"pixel_payload_sha256\"")
                || text.contains("\"signature_hex\"");
            let status = if looks_like_receipt {
                VerificationStatus::InvalidSignature
            } else {
                VerificationStatus::MissingReceipt
            };
            VerificationVerdict {
                status,
                checks: vec![VerificationCheck::fail(
                    "json_receipt_parse",
                    format!("failed to parse VerifiedFigureReceipt JSON: {err}"),
                )],
                detected_format: Some(ArtifactFormat::JsonReceipt),
                receipt: None,
            }
        }
    }
}

/// Auto-detect artifact format (`PNG`, `SVG`, `PDF`, or standalone `JSON` receipt) and run
/// full-chain provenance, payload digest, and strict Ed25519 signature verification.
pub fn verify_artifact_bytes(bytes: &[u8], filename_hint: Option<&str>) -> VerificationVerdict {
    match detect_artifact_format(bytes, filename_hint) {
        Some(ArtifactFormat::Png) => png_embed::verify_png_bytes(bytes),
        Some(ArtifactFormat::Svg) => svg_embed::verify_svg_bytes(bytes),
        Some(ArtifactFormat::Pdf) => pdf_embed::verify_pdf_bytes(bytes),
        Some(ArtifactFormat::JsonReceipt) => verify_json_receipt_bytes(bytes),
        None => VerificationVerdict {
            status: VerificationStatus::MissingReceipt,
            checks: vec![VerificationCheck::fail(
                "format_detection",
                "unrecognized artifact format (expected PNG, SVG, PDF, or JSON receipt)",
            )],
            detected_format: None,
            receipt: None,
        },
    }
}
