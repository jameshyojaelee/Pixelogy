//! Cryptographic primitives: SHA-256, BLAKE3, canonical deterministic signing payload,
//! and strict Ed25519 signing & verification (`ed25519-dalek`).

use ed25519_dalek::{Signature, Signer, SigningKey, VerifyingKey};
use sha2::{Digest, Sha256};

use crate::error::{VerifyError, VerifyResult};
use crate::receipt::{
    RawDigestPair, VerificationCheck, VerificationStatus, VerificationVerdict,
    VerifiedFigureReceipt, VERIFIED_FIGURE_SCHEMA_VERSION,
};

/// Domain separation prefix for canonical Ed25519 signing payloads.
const CANONICAL_DOMAIN_PREFIX: &[u8] = b"PIXELOGY_VERIFIED_FIGURE_V1\0";

/// Encode bytes as lowercase hexadecimal.
pub fn bytes_to_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

/// Decode a hexadecimal string into raw bytes.
pub fn hex_to_bytes(hex: &str, field: &'static str) -> VerifyResult<Vec<u8>> {
    if hex.len() % 2 != 0 {
        return Err(VerifyError::InvalidHex {
            field,
            detail: format!("odd hex length {}", hex.len()),
        });
    }
    let mut out = Vec::with_capacity(hex.len() / 2);
    let raw = hex.as_bytes();
    let mut i = 0;
    while i < raw.len() {
        let hi = decode_nibble(raw[i]).ok_or_else(|| VerifyError::InvalidHex {
            field,
            detail: format!("invalid hex byte 0x{:02x} at offset {}", raw[i], i),
        })?;
        let lo = decode_nibble(raw[i + 1]).ok_or_else(|| VerifyError::InvalidHex {
            field,
            detail: format!("invalid hex byte 0x{:02x} at offset {}", raw[i + 1], i + 1),
        })?;
        out.push((hi << 4) | lo);
        i += 2;
    }
    Ok(out)
}

#[inline]
fn decode_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Decode a fixed 32-byte (64-hex-character) digest.
pub(crate) fn decode_hex_32(hex: &str, field: &'static str) -> VerifyResult<[u8; 32]> {
    let bytes = hex_to_bytes(hex, field)?;
    if bytes.len() != 32 {
        return Err(VerifyError::InvalidHex {
            field,
            detail: format!(
                "expected 32 bytes (64 hex chars), got {} bytes",
                bytes.len()
            ),
        });
    }
    let mut arr = [0u8; 32];
    arr.copy_from_slice(&bytes);
    Ok(arr)
}

/// Constant-time equality comparison for 32-byte digests.
#[inline]
pub(crate) fn constant_time_eq_32(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff = 0u8;
    for i in 0..32 {
        diff |= a[i] ^ b[i];
    }
    diff == 0
}

/// Compute lowercase hexadecimal SHA-256 digest of `bytes`.
pub fn hash_bytes_sha256(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    bytes_to_hex(digest.as_slice())
}

/// Compute lowercase hexadecimal BLAKE3 digest of `bytes`.
pub fn hash_bytes_blake3(bytes: &[u8]) -> String {
    let digest = blake3::hash(bytes);
    bytes_to_hex(digest.as_bytes())
}

/// Compute paired SHA-256 + BLAKE3 digests for raw scientific input asset bytes.
pub fn hash_raw_asset(bytes: &[u8]) -> RawDigestPair {
    RawDigestPair {
        sha256: hash_bytes_sha256(bytes),
        blake3: hash_bytes_blake3(bytes),
    }
}

/// Construct an Ed25519 `SigningKey` from a 32-byte secret seed.
pub fn signing_key_from_seed(seed: [u8; 32]) -> SigningKey {
    SigningKey::from_bytes(&seed)
}

/// Parse an Ed25519 `SigningKey` from a 64-character hex seed string.
pub fn signing_key_from_hex(hex: &str) -> VerifyResult<SigningKey> {
    let bytes = hex_to_bytes(hex, "signing_key_hex")?;
    if bytes.len() != 32 {
        return Err(VerifyError::InvalidKeyLength {
            expected: 32,
            actual: bytes.len(),
        });
    }
    let mut arr = [0u8; 32];
    arr.copy_from_slice(&bytes);
    Ok(SigningKey::from_bytes(&arr))
}

/// Serialize an Ed25519 `VerifyingKey` as a 64-character lowercase hex string.
pub fn verifying_key_to_hex(key: &VerifyingKey) -> String {
    bytes_to_hex(key.as_bytes())
}

/// Parse an Ed25519 `VerifyingKey` from a 64-character hex string.
pub fn verifying_key_from_hex(hex: &str) -> VerifyResult<VerifyingKey> {
    let bytes = hex_to_bytes(hex, "signer_pubkey_hex")?;
    if bytes.len() != 32 {
        return Err(VerifyError::InvalidKeyLength {
            expected: 32,
            actual: bytes.len(),
        });
    }
    let mut arr = [0u8; 32];
    arr.copy_from_slice(&bytes);
    VerifyingKey::from_bytes(&arr).map_err(|e| VerifyError::CryptoError(e.to_string()))
}

#[inline]
fn push_len_prefixed(out: &mut Vec<u8>, bytes: &[u8]) {
    out.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(bytes);
}

#[inline]
fn push_str(out: &mut Vec<u8>, s: &str) {
    push_len_prefixed(out, s.as_bytes());
}

fn push_finite_f64(out: &mut Vec<u8>, val: f64, field: &'static str) -> VerifyResult<()> {
    if !val.is_finite() {
        return Err(VerifyError::NonFiniteFloat { field });
    }
    // Canonicalize -0.0 to +0.0 for deterministic cross-platform IEEE-754 representation.
    let canon = if val == 0.0 { 0.0_f64 } else { val };
    out.extend_from_slice(&canon.to_bits().to_le_bytes());
    Ok(())
}

/// Serialize `receipt` (excluding `signer_pubkey_hex` and `signature_hex`, since Ed25519
/// RFC 8032 inherently binds the signer's public key into the Schnorr challenge) into
/// canonical, domain-separated, length-prefixed little-endian signing bytes.
///
/// Guarantees:
/// - 100% deterministic across platforms and JSON formatting/whitespace variations
/// - Length-prefixed framing eliminates concatenation ambiguity
/// - Sorted `BTreeMap` iteration over `raw_asset_hashes`
/// - Rejects non-finite (`NaN`/`±Inf`) floating-point values
pub fn canonical_signing_payload(receipt: &VerifiedFigureReceipt) -> VerifyResult<Vec<u8>> {
    let mut out = Vec::with_capacity(512);
    out.extend_from_slice(CANONICAL_DOMAIN_PREFIX);

    push_str(&mut out, &receipt.schema_version);
    push_str(&mut out, &receipt.figure_id);
    push_str(&mut out, &receipt.software_version);

    out.extend_from_slice(&(receipt.raw_asset_hashes.len() as u64).to_le_bytes());
    for (asset_name, digest_pair) in &receipt.raw_asset_hashes {
        push_str(&mut out, asset_name);
        push_str(&mut out, &digest_pair.sha256);
        push_str(&mut out, &digest_pair.blake3);
    }

    push_str(&mut out, &receipt.quant_dag_sha256);
    push_str(&mut out, &receipt.display_dag_sha256);

    out.extend_from_slice(&(receipt.linear_lut_bounds.len() as u64).to_le_bytes());
    for lut in &receipt.linear_lut_bounds {
        push_str(&mut out, &lut.channel);
        push_finite_f64(&mut out, lut.min, "linear_lut_bounds.min")?;
        push_finite_f64(&mut out, lut.max, "linear_lut_bounds.max")?;
        push_finite_f64(&mut out, lut.gamma, "linear_lut_bounds.gamma")?;
    }

    out.extend_from_slice(&(receipt.crop_regions_px.len() as u64).to_le_bytes());
    for crop in &receipt.crop_regions_px {
        push_str(&mut out, &crop.panel_id);
        out.extend_from_slice(&crop.x.to_le_bytes());
        out.extend_from_slice(&crop.y.to_le_bytes());
        out.extend_from_slice(&crop.width.to_le_bytes());
        out.extend_from_slice(&crop.height.to_le_bytes());
    }

    out.push(u8::from(receipt.blinded_analysis));

    match receipt.representative_rank_percentile {
        None => out.push(0u8),
        Some(pct) => {
            out.push(1u8);
            push_finite_f64(&mut out, pct, "representative_rank_percentile")?;
        }
    }

    push_str(
        &mut out,
        receipt.manuscript_scanner_verdict.status.as_canonical_str(),
    );
    push_str(
        &mut out,
        &receipt.manuscript_scanner_verdict.scanner_version,
    );
    out.extend_from_slice(
        &(receipt.manuscript_scanner_verdict.findings_count as u64).to_le_bytes(),
    );
    match &receipt.manuscript_scanner_verdict.summary {
        None => out.push(0u8),
        Some(summary) => {
            out.push(1u8);
            push_str(&mut out, summary);
        }
    }

    push_str(&mut out, &receipt.pixel_payload_sha256);

    Ok(out)
}

/// Sign `receipt` in place using an Ed25519 `SigningKey`.
///
/// Validates the schema version and canonical payload, computes the Ed25519 signature over
/// `canonical_signing_payload(receipt)`, and populates `signer_pubkey_hex` and `signature_hex`.
pub fn sign_receipt(
    receipt: &mut VerifiedFigureReceipt,
    signing_key: &SigningKey,
) -> VerifyResult<()> {
    if receipt.schema_version != VERIFIED_FIGURE_SCHEMA_VERSION {
        return Err(VerifyError::InvalidSchemaVersion {
            expected: VERIFIED_FIGURE_SCHEMA_VERSION.to_string(),
            actual: receipt.schema_version.clone(),
        });
    }
    let payload = canonical_signing_payload(receipt)?;
    let signature = signing_key.sign(&payload);
    receipt.signer_pubkey_hex = Some(verifying_key_to_hex(&signing_key.verifying_key()));
    receipt.signature_hex = Some(bytes_to_hex(&signature.to_bytes()));
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SignatureState {
    Valid,
    Unsigned,
    Invalid,
}

/// Verify a `VerifiedFigureReceipt` against an optional expected pixel/payload SHA-256 hex digest.
///
/// Uses strict Ed25519 verification (`VerifyingKey::verify_strict`) to reject malleable or
/// small-order signatures, constant-time 32-byte digest comparison, and structured per-check reporting.
pub fn verify_receipt(
    receipt: &VerifiedFigureReceipt,
    expected_pixel_sha256: Option<&str>,
) -> VerificationVerdict {
    let mut checks = Vec::with_capacity(8);

    // 1. Schema version check
    let schema_valid = receipt.schema_version == VERIFIED_FIGURE_SCHEMA_VERSION;
    if schema_valid {
        checks.push(VerificationCheck::pass(
            "schema_version",
            format!("matched `{VERIFIED_FIGURE_SCHEMA_VERSION}`"),
        ));
    } else {
        checks.push(VerificationCheck::fail(
            "schema_version",
            format!(
                "expected `{VERIFIED_FIGURE_SCHEMA_VERSION}`, got `{}`",
                receipt.schema_version
            ),
        ));
    }

    // 2. Canonical signing payload construction (checks finite floats)
    let canonical_payload = match canonical_signing_payload(receipt) {
        Ok(bytes) => {
            checks.push(VerificationCheck::pass(
                "canonical_payload",
                format!("serialized {} canonical bytes", bytes.len()),
            ));
            Some(bytes)
        }
        Err(err) => {
            checks.push(VerificationCheck::fail(
                "canonical_payload",
                err.to_string(),
            ));
            None
        }
    };

    // 3. Pixel payload SHA-256 format & match check
    let mut pixel_mismatch = false;
    match decode_hex_32(&receipt.pixel_payload_sha256, "pixel_payload_sha256") {
        Ok(receipt_digest) => {
            checks.push(VerificationCheck::pass(
                "pixel_payload_sha256_format",
                "valid 32-byte SHA-256 hex digest",
            ));
            if let Some(expected_hex) = expected_pixel_sha256 {
                match decode_hex_32(expected_hex, "expected_pixel_sha256") {
                    Ok(expected_digest) => {
                        if constant_time_eq_32(&receipt_digest, &expected_digest) {
                            checks.push(VerificationCheck::pass(
                                "pixel_payload_sha256_match",
                                "artifact payload digest matches receipt",
                            ));
                        } else {
                            pixel_mismatch = true;
                            checks.push(VerificationCheck::fail(
                                "pixel_payload_sha256_match",
                                format!(
                                    "digest mismatch: expected {}, receipt has {}",
                                    expected_hex.to_ascii_lowercase(),
                                    receipt.pixel_payload_sha256
                                ),
                            ));
                        }
                    }
                    Err(err) => {
                        pixel_mismatch = true;
                        checks.push(VerificationCheck::fail(
                            "pixel_payload_sha256_match",
                            format!("invalid expected pixel digest: {err}"),
                        ));
                    }
                }
            }
        }
        Err(err) => {
            checks.push(VerificationCheck::fail(
                "pixel_payload_sha256_format",
                err.to_string(),
            ));
            if expected_pixel_sha256.is_some() {
                pixel_mismatch = true;
                checks.push(VerificationCheck::fail(
                    "pixel_payload_sha256_match",
                    "cannot match malformed receipt pixel_payload_sha256",
                ));
            }
        }
    }

    // 4. Provenance metadata format checks (raw asset hashes, DAG hashes, percentile range)
    let mut raw_hashes_ok = true;
    for (asset_key, pair) in &receipt.raw_asset_hashes {
        if decode_hex_32(&pair.sha256, "raw_asset_hashes.sha256").is_err()
            || decode_hex_32(&pair.blake3, "raw_asset_hashes.blake3").is_err()
        {
            raw_hashes_ok = false;
            checks.push(VerificationCheck::fail(
                "raw_asset_hashes_format",
                format!("asset `{asset_key}` has malformed SHA-256 or BLAKE3 hex digest"),
            ));
            break;
        }
    }
    if raw_hashes_ok {
        checks.push(VerificationCheck::pass(
            "raw_asset_hashes_format",
            format!(
                "{} raw asset digest pair(s) valid",
                receipt.raw_asset_hashes.len()
            ),
        ));
    }

    let dag_hashes_ok = decode_hex_32(&receipt.quant_dag_sha256, "quant_dag_sha256").is_ok()
        && decode_hex_32(&receipt.display_dag_sha256, "display_dag_sha256").is_ok();
    if dag_hashes_ok {
        checks.push(VerificationCheck::pass(
            "dag_hashes_format",
            "quant_dag_sha256 and display_dag_sha256 are valid 32-byte digests",
        ));
    } else {
        checks.push(VerificationCheck::fail(
            "dag_hashes_format",
            "quant_dag_sha256 or display_dag_sha256 is not a valid 64-char hex digest",
        ));
    }

    if let Some(pct) = receipt.representative_rank_percentile {
        if pct.is_finite() && (0.0..=100.0).contains(&pct) {
            checks.push(VerificationCheck::pass(
                "representative_rank_percentile",
                format!("percentile {pct:.2} within [0, 100]"),
            ));
        } else {
            checks.push(VerificationCheck::fail(
                "representative_rank_percentile",
                format!("percentile {pct} out of [0, 100] range"),
            ));
        }
    }

    // 5. Strict Ed25519 signature verification
    let sig_state = match (&receipt.signer_pubkey_hex, &receipt.signature_hex) {
        (None, None) => {
            checks.push(VerificationCheck::pass(
                "ed25519_signature",
                "receipt is unsigned (provenance-only mode)",
            ));
            SignatureState::Unsigned
        }
        (Some(_), None) | (None, Some(_)) => {
            checks.push(VerificationCheck::fail(
                "ed25519_signature",
                "incomplete signature metadata: both signer_pubkey_hex and signature_hex are required",
            ));
            SignatureState::Invalid
        }
        (Some(pk_hex), Some(sig_hex)) => {
            let pk_res = verifying_key_from_hex(pk_hex);
            let sig_res = hex_to_bytes(sig_hex, "signature_hex").and_then(|b| {
                if b.len() != 64 {
                    return Err(VerifyError::InvalidSignatureLength {
                        expected: 64,
                        actual: b.len(),
                    });
                }
                let mut arr = [0u8; 64];
                arr.copy_from_slice(&b);
                Ok(Signature::from_bytes(&arr))
            });
            match (pk_res, sig_res, &canonical_payload) {
                (Ok(verifying_key), Ok(signature), Some(payload)) => {
                    match verifying_key.verify_strict(payload, &signature) {
                        Ok(()) => {
                            checks.push(VerificationCheck::pass(
                                "ed25519_signature",
                                format!("valid strict Ed25519 signature by {pk_hex}"),
                            ));
                            SignatureState::Valid
                        }
                        Err(err) => {
                            checks.push(VerificationCheck::fail(
                                "ed25519_signature",
                                format!("Ed25519 signature verification failed: {err}"),
                            ));
                            SignatureState::Invalid
                        }
                    }
                }
                (Err(err), _, _) => {
                    checks.push(VerificationCheck::fail(
                        "ed25519_signature",
                        format!("invalid signer public key: {err}"),
                    ));
                    SignatureState::Invalid
                }
                (_, Err(err), _) => {
                    checks.push(VerificationCheck::fail(
                        "ed25519_signature",
                        format!("invalid Ed25519 signature encoding: {err}"),
                    ));
                    SignatureState::Invalid
                }
                (_, _, None) => {
                    checks.push(VerificationCheck::fail(
                        "ed25519_signature",
                        "cannot verify signature without valid canonical payload",
                    ));
                    SignatureState::Invalid
                }
            }
        }
    };

    // Determine final status with strict security precedence:
    // 1. Tampered/invalid signature always yields InvalidSignature (even if pixel_payload_sha256
    //    was the character modified inside the receipt).
    // 2. Otherwise, if artifact pixel/payload bytes do not match receipt -> TamperedPixelMismatch.
    // 3. Otherwise, invalid schema or non-finite canonical payload -> InvalidSignature.
    // 4. Otherwise, Unsigned -> UnsignedProvenanceOnly.
    // 5. Otherwise -> Verified.
    let status = if sig_state == SignatureState::Invalid {
        VerificationStatus::InvalidSignature
    } else if pixel_mismatch {
        VerificationStatus::TamperedPixelMismatch
    } else if !schema_valid || canonical_payload.is_none() {
        VerificationStatus::InvalidSignature
    } else if sig_state == SignatureState::Unsigned {
        VerificationStatus::UnsignedProvenanceOnly
    } else {
        VerificationStatus::Verified
    };

    VerificationVerdict {
        status,
        checks,
        detected_format: None,
        receipt: Some(receipt.clone()),
    }
}
