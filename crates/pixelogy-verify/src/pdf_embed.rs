//! Lossless PDF `%%PIXELOGY_VERIFIED_V1:` comment/metadata block embedding, extraction,
//! and exact pre-trailer payload digest verification.
//!
//! Inserts the single-line PDF comment block `%%PIXELOGY_VERIFIED_V1:<json>` immediately before
//! `startxref` so that ZERO indirect object byte offsets (`xref`) and ZERO `startxref` offsets
//! are shifted, keeping both classic `xref`/`trailer` PDFs and PDF 1.5+ cross-reference-stream
//! PDFs (such as `krilla` output) 100% lossless and valid.

use ed25519_dalek::SigningKey;

use crate::crypto::{hash_bytes_sha256, sign_receipt, verify_receipt};
use crate::error::{VerifyError, VerifyResult};
use crate::receipt::{
    ArtifactFormat, VerificationCheck, VerificationStatus, VerificationVerdict,
    VerifiedFigureReceipt,
};

/// PDF comment metadata marker prefix for embedded Pixelogy Verified Figure receipts.
pub const PDF_METADATA_MARKER: &str = "%%PIXELOGY_VERIFIED_V1:";

const PDF_HEADER_PREFIX: &[u8] = b"%PDF-";

#[inline]
fn is_pdf_eol(b: u8) -> bool {
    b == b'\n' || b == b'\r'
}

#[inline]
fn is_pdf_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\r' | b'\n' | 0x00 | 0x0C)
}

fn validate_pdf_header(bytes: &[u8]) -> VerifyResult<()> {
    if !bytes.starts_with(PDF_HEADER_PREFIX) {
        return Err(VerifyError::InvalidFormat {
            format: "PDF",
            detail: "missing `%PDF-` header".into(),
        });
    }
    Ok(())
}

/// Locate the byte offset of the final `startxref` keyword followed by a byte offset and `%%EOF`.
fn find_pdf_startxref(bytes: &[u8]) -> VerifyResult<usize> {
    const NEEDLE: &[u8] = b"startxref";
    if bytes.len() < NEEDLE.len() {
        return Err(VerifyError::InvalidFormat {
            format: "PDF",
            detail: "PDF too short to contain startxref".into(),
        });
    }

    let mut pos = bytes.len() - NEEDLE.len();
    loop {
        if &bytes[pos..pos + NEEDLE.len()] == NEEDLE {
            let preceded_ok = pos == 0 || is_pdf_eol(bytes[pos - 1]);
            let after_start = pos + NEEDLE.len();
            if preceded_ok && after_start < bytes.len() && is_pdf_ws(bytes[after_start]) {
                // Verify digits + %%EOF follow
                let mut i = after_start;
                while i < bytes.len() && is_pdf_ws(bytes[i]) {
                    i += 1;
                }
                let digits_start = i;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
                if i > digits_start {
                    while i < bytes.len() && is_pdf_ws(bytes[i]) {
                        i += 1;
                    }
                    if bytes[i..].starts_with(b"%%EOF") {
                        return Ok(pos);
                    }
                }
            }
        }
        if pos == 0 {
            break;
        }
        pos -= 1;
    }

    Err(VerifyError::InvalidFormat {
        format: "PDF",
        detail: "missing valid `startxref <offset> %%EOF` footer".into(),
    })
}

/// Locate all line-aligned `%%PIXELOGY_VERIFIED_V1:<json>` comment lines in a PDF.
///
/// Returns `(line_start, line_end_exclusive_with_eol, json_payload_slice)`.
#[derive(Debug, Clone)]
struct PdfMarkerMatch {
    /// Start of the marker line (byte offset of first `%`).
    line_start: usize,
    /// End of the marker line including its trailing EOL (`\r\n`, `\n`, or `\r`), if any.
    line_end_with_eol: usize,
    /// Raw bytes after `%%PIXELOGY_VERIFIED_V1:` up to EOL.
    payload: Vec<u8>,
}

fn find_pdf_marker_lines(bytes: &[u8]) -> Vec<PdfMarkerMatch> {
    let marker = PDF_METADATA_MARKER.as_bytes();
    let mut matches = Vec::new();
    let mut pos = 0usize;

    while pos < bytes.len() {
        let line_start = pos;
        let mut line_end = pos;
        while line_end < bytes.len() && !is_pdf_eol(bytes[line_end]) {
            line_end += 1;
        }
        let mut next_pos = line_end;
        if next_pos < bytes.len() {
            if bytes[next_pos] == b'\r'
                && next_pos + 1 < bytes.len()
                && bytes[next_pos + 1] == b'\n'
            {
                next_pos += 2;
            } else {
                next_pos += 1;
            }
        }

        let line = &bytes[line_start..line_end];
        if let Some(payload) = line.strip_prefix(marker) {
            matches.push(PdfMarkerMatch {
                line_start,
                line_end_with_eol: next_pos,
                payload: payload.to_vec(),
            });
        }

        pos = next_pos;
    }

    matches
}

/// Remove the `%%PIXELOGY_VERIFIED_V1:...` line (if present) from PDF bytes, rejecting duplicates.
fn strip_pdf_marker(bytes: &[u8]) -> VerifyResult<(Vec<u8>, Option<Vec<u8>>)> {
    validate_pdf_header(bytes)?;
    let matches = find_pdf_marker_lines(bytes);
    match matches.len() {
        0 => Ok((bytes.to_vec(), None)),
        1 => {
            let m = &matches[0];
            let mut out = Vec::with_capacity(bytes.len() - (m.line_end_with_eol - m.line_start));
            out.extend_from_slice(&bytes[..m.line_start]);
            out.extend_from_slice(&bytes[m.line_end_with_eol..]);
            Ok((out, Some(m.payload.clone())))
        }
        n => Err(VerifyError::InvalidFormat {
            format: "PDF",
            detail: format!("found {n} duplicate `{PDF_METADATA_MARKER}` metadata blocks"),
        }),
    }
}

/// Find the last `trailer` keyword followed by whitespace + `<<` inside `slice` (which ends at
/// `startxref`), verifying it appears after the last `endobj`/`xref` marker so binary streams
/// cannot produce false positives.
fn find_classic_trailer_offset(slice: &[u8]) -> Option<usize> {
    const TRAILER: &[u8] = b"trailer";
    if slice.len() < TRAILER.len() {
        return None;
    }

    let mut pos = slice.len() - TRAILER.len();
    loop {
        if &slice[pos..pos + TRAILER.len()] == TRAILER {
            let preceded_ok = pos == 0 || is_pdf_eol(slice[pos - 1]);
            let after = pos + TRAILER.len();
            if preceded_ok && after < slice.len() && is_pdf_ws(slice[after]) {
                let mut i = after;
                while i < slice.len() && is_pdf_ws(slice[i]) {
                    i += 1;
                }
                if slice[i..].starts_with(b"<<") {
                    // Confirm there is no `endobj` after this `trailer` (classic trailer follows xref).
                    let tail = &slice[i..];
                    if !tail.windows(6).any(|w| w == b"endobj") {
                        return Some(pos);
                    }
                }
            }
        }
        if pos == 0 {
            break;
        }
        pos -= 1;
    }
    None
}

/// Compute the pre-trailer byte slice boundary on marker-stripped PDF bytes.
fn pre_trailer_slice(stripped_pdf: &[u8]) -> VerifyResult<&[u8]> {
    let startxref_pos = find_pdf_startxref(stripped_pdf)?;
    let boundary =
        find_classic_trailer_offset(&stripped_pdf[..startxref_pos]).unwrap_or(startxref_pos);
    // Trim trailing CR/LF right at the boundary so insertion/removal of the comment line
    // is strictly invariant across LF and CRLF PDFs.
    let mut end = boundary;
    while end > 0 && is_pdf_eol(stripped_pdf[end - 1]) {
        end -= 1;
    }
    Ok(&stripped_pdf[..end])
}

/// Compute the lowercase hex SHA-256 digest of the immutable pre-trailer PDF payload
/// (everything before `trailer` in classic xref PDFs, or before `startxref` in PDF 1.5+
/// cross-reference-stream PDFs, excluding any `%%PIXELOGY_VERIFIED_V1:` comment line).
pub fn pdf_pre_trailer_sha256(pdf_bytes: &[u8]) -> VerifyResult<String> {
    let (stripped, _) = strip_pdf_marker(pdf_bytes)?;
    let payload = pre_trailer_slice(&stripped)?;
    Ok(hash_bytes_sha256(payload))
}

/// Losslessly embed `%%PIXELOGY_VERIFIED_V1:<json>` immediately before `startxref` in a PDF,
/// preserving every indirect object, FlateDecode image stream, and `xref`/`startxref` byte offset.
pub fn embed_pdf_receipt(
    pdf_bytes: &[u8],
    receipt: &VerifiedFigureReceipt,
) -> VerifyResult<Vec<u8>> {
    let (stripped, _) = strip_pdf_marker(pdf_bytes)?;
    let startxref_pos = find_pdf_startxref(&stripped)?;

    let receipt_json = serde_json::to_string(receipt)?;
    if receipt_json.contains('\n') || receipt_json.contains('\r') {
        return Err(VerifyError::InvalidFormat {
            format: "PDF",
            detail: "serialized receipt JSON unexpectedly contains a raw newline".into(),
        });
    }

    let before = &stripped[..startxref_pos];
    let after = &stripped[startxref_pos..];
    let needs_leading_nl = !before.is_empty() && !is_pdf_eol(*before.last().unwrap());

    let mut out =
        Vec::with_capacity(stripped.len() + PDF_METADATA_MARKER.len() + receipt_json.len() + 2);
    out.extend_from_slice(before);
    if needs_leading_nl {
        out.push(b'\n');
    }
    out.extend_from_slice(PDF_METADATA_MARKER.as_bytes());
    out.extend_from_slice(receipt_json.as_bytes());
    out.push(b'\n');
    out.extend_from_slice(after);
    Ok(out)
}

/// Extract the embedded `%%PIXELOGY_VERIFIED_V1:` receipt from PDF bytes, if present.
pub fn extract_pdf_receipt(pdf_bytes: &[u8]) -> VerifyResult<Option<VerifiedFigureReceipt>> {
    let (_, raw_payload) = strip_pdf_marker(pdf_bytes)?;
    match raw_payload {
        None => Ok(None),
        Some(bytes) => {
            let json = std::str::from_utf8(&bytes).map_err(|e| VerifyError::InvalidFormat {
                format: "PDF",
                detail: format!("`{PDF_METADATA_MARKER}` receipt is not valid UTF-8: {e}"),
            })?;
            let receipt: VerifiedFigureReceipt = serde_json::from_str(json.trim())?;
            Ok(Some(receipt))
        }
    }
}

/// Compute pre-trailer PDF SHA-256, sign `receipt` with `signing_key`, and losslessly embed it.
pub fn sign_and_embed_pdf(
    pdf_bytes: &[u8],
    receipt: &mut VerifiedFigureReceipt,
    signing_key: &SigningKey,
) -> VerifyResult<Vec<u8>> {
    receipt.pixel_payload_sha256 = pdf_pre_trailer_sha256(pdf_bytes)?;
    sign_receipt(receipt, signing_key)?;
    embed_pdf_receipt(pdf_bytes, receipt)
}

/// Full-chain PDF verification used by `verify_artifact_bytes`.
pub(crate) fn verify_pdf_bytes(pdf_bytes: &[u8]) -> VerificationVerdict {
    if let Err(err) = validate_pdf_header(pdf_bytes) {
        return VerificationVerdict {
            status: VerificationStatus::MissingReceipt,
            checks: vec![VerificationCheck::fail("pdf_structure", err.to_string())],
            detected_format: Some(ArtifactFormat::Pdf),
            receipt: None,
        };
    }

    if let Err(err) = find_pdf_startxref(pdf_bytes) {
        return VerificationVerdict {
            status: VerificationStatus::MissingReceipt,
            checks: vec![VerificationCheck::fail("pdf_structure", err.to_string())],
            detected_format: Some(ArtifactFormat::Pdf),
            receipt: None,
        };
    }

    let mut prefix_checks = vec![VerificationCheck::pass(
        "pdf_structure",
        "valid %PDF- header and startxref/%%EOF footer",
    )];

    let matches = find_pdf_marker_lines(pdf_bytes);
    if matches.is_empty() {
        prefix_checks.push(VerificationCheck::fail(
            "pdf_receipt_extraction",
            format!("no `{PDF_METADATA_MARKER}` metadata block present"),
        ));
        return VerificationVerdict {
            status: VerificationStatus::MissingReceipt,
            checks: prefix_checks,
            detected_format: Some(ArtifactFormat::Pdf),
            receipt: None,
        };
    }
    if matches.len() > 1 {
        prefix_checks.push(VerificationCheck::fail(
            "pdf_receipt_extraction",
            format!(
                "ambiguous artifact: {} `{PDF_METADATA_MARKER}` blocks present",
                matches.len()
            ),
        ));
        return VerificationVerdict {
            status: VerificationStatus::InvalidSignature,
            checks: prefix_checks,
            detected_format: Some(ArtifactFormat::Pdf),
            receipt: None,
        };
    }

    let m = &matches[0];
    let receipt = match std::str::from_utf8(&m.payload)
        .map_err(|e| VerifyError::InvalidFormat {
            format: "PDF",
            detail: format!("PDF receipt metadata is not valid UTF-8: {e}"),
        })
        .and_then(|s| serde_json::from_str::<VerifiedFigureReceipt>(s.trim()).map_err(Into::into))
    {
        Ok(r) => {
            prefix_checks.push(VerificationCheck::pass(
                "pdf_receipt_extraction",
                format!("extracted `{PDF_METADATA_MARKER}` receipt"),
            ));
            r
        }
        Err(err) => {
            prefix_checks.push(VerificationCheck::fail(
                "pdf_receipt_extraction",
                format!("corrupted `{PDF_METADATA_MARKER}` receipt payload: {err}"),
            ));
            return VerificationVerdict {
                status: VerificationStatus::InvalidSignature,
                checks: prefix_checks,
                detected_format: Some(ArtifactFormat::Pdf),
                receipt: None,
            };
        }
    };

    let mut stripped = Vec::with_capacity(pdf_bytes.len() - (m.line_end_with_eol - m.line_start));
    stripped.extend_from_slice(&pdf_bytes[..m.line_start]);
    stripped.extend_from_slice(&pdf_bytes[m.line_end_with_eol..]);

    let pre_trailer_sha256 = match pre_trailer_slice(&stripped) {
        Ok(slice) => hash_bytes_sha256(slice),
        Err(err) => {
            prefix_checks.push(VerificationCheck::fail(
                "pdf_pre_trailer_hash",
                err.to_string(),
            ));
            return VerificationVerdict {
                status: VerificationStatus::TamperedPixelMismatch,
                checks: prefix_checks,
                detected_format: Some(ArtifactFormat::Pdf),
                receipt: Some(receipt),
            };
        }
    };

    let mut verdict = verify_receipt(&receipt, Some(&pre_trailer_sha256));
    prefix_checks.append(&mut verdict.checks);
    verdict.checks = prefix_checks;
    verdict.detected_format = Some(ArtifactFormat::Pdf);
    verdict
}
