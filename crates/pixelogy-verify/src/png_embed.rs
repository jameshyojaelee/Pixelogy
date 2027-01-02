//! Lossless PNG `iTXt` receipt embedding, extraction, CRC-32 verification, and `IDAT` hashing.
//!
//! Guarantees ZERO pixel alteration: every existing chunk (`IHDR`, `PLTE`, `pHYs`, `iCCP`,
//! `IDAT`, etc.) is preserved byte-for-byte; only the `pixelogy.verified.v1` `iTXt` chunk is
//! inserted immediately before `IEND` with an exact IEEE 802.3 CRC-32 checksum.

use std::io::Read;

use ed25519_dalek::SigningKey;
use flate2::read::ZlibDecoder;
use sha2::{Digest, Sha256};

use crate::crypto::{bytes_to_hex, sign_receipt, verify_receipt};
use crate::error::{VerifyError, VerifyResult};
use crate::receipt::{
    ArtifactFormat, VerificationCheck, VerificationStatus, VerificationVerdict,
    VerifiedFigureReceipt,
};

/// Standard 8-byte PNG file signature (`\x89PNG\r\n\x1a\n`).
pub const PNG_SIGNATURE: [u8; 8] = [137, 80, 78, 71, 13, 10, 26, 10];

/// PNG `iTXt` keyword for Pixelogy Verified Figure receipts.
pub const PNG_ITXT_KEYWORD: &str = "pixelogy.verified.v1";

/// Maximum decompressed size (16 MiB) for zlib-compressed `iTXt` chunks to prevent zip bombs.
const MAX_ITXT_DECOMPRESSED_BYTES: usize = 16 * 1024 * 1024;

/// Compile-time IEEE 802.3 CRC-32 lookup table (polynomial `0xEDB8_8320`, per PNG spec §5.5).
const CRC32_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut n = 0usize;
    while n < 256 {
        let mut c = n as u32;
        let mut k = 0;
        while k < 8 {
            if (c & 1) != 0 {
                c = 0xEDB8_8320 ^ (c >> 1);
            } else {
                c >>= 1;
            }
            k += 1;
        }
        table[n] = c;
        n += 1;
    }
    table
};

/// Compute exact IEEE 802.3 CRC-32 (PNG chunk CRC) across one or more byte slices.
pub fn crc32_ieee(slices: &[&[u8]]) -> u32 {
    let mut crc = 0xFFFF_FFFF_u32;
    for slice in slices {
        for &b in *slice {
            let idx = ((crc ^ u32::from(b)) & 0xFF) as usize;
            crc = CRC32_TABLE[idx] ^ (crc >> 8);
        }
    }
    crc ^ 0xFFFF_FFFF
}

#[derive(Debug, Clone, Copy)]
struct PngChunk<'a> {
    chunk_type: [u8; 4],
    data: &'a [u8],
    stored_crc: u32,
    computed_crc: u32,
}

impl<'a> PngChunk<'a> {
    #[inline]
    fn crc_valid(&self) -> bool {
        self.stored_crc == self.computed_crc
    }

    #[inline]
    fn is_pixelogy_itxt(&self) -> bool {
        if self.chunk_type != *b"iTXt" {
            return false;
        }
        let kw = PNG_ITXT_KEYWORD.as_bytes();
        self.data.len() > kw.len() && self.data.starts_with(kw) && self.data[kw.len()] == 0
    }
}

fn parse_png_chunks(bytes: &[u8]) -> VerifyResult<Vec<PngChunk<'_>>> {
    if bytes.len() < PNG_SIGNATURE.len() || bytes[..8] != PNG_SIGNATURE {
        return Err(VerifyError::InvalidFormat {
            format: "PNG",
            detail: "missing 8-byte PNG signature".into(),
        });
    }

    let mut chunks = Vec::new();
    let mut pos = 8usize;
    let mut saw_ihdr = false;
    let mut saw_iend = false;

    while pos < bytes.len() {
        let header_end = pos
            .checked_add(8)
            .ok_or_else(|| VerifyError::InvalidFormat {
                format: "PNG",
                detail: "chunk header offset overflow".into(),
            })?;
        if header_end > bytes.len() {
            return Err(VerifyError::InvalidFormat {
                format: "PNG",
                detail: format!("truncated chunk header at byte offset {pos}"),
            });
        }

        let len = u32::from_be_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]])
            as usize;
        let chunk_type = [
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ];
        let data_start = header_end;
        let data_end = data_start
            .checked_add(len)
            .ok_or_else(|| VerifyError::InvalidFormat {
                format: "PNG",
                detail: "chunk length overflow".into(),
            })?;
        let crc_end = data_end
            .checked_add(4)
            .ok_or_else(|| VerifyError::InvalidFormat {
                format: "PNG",
                detail: "chunk CRC offset overflow".into(),
            })?;
        if crc_end > bytes.len() {
            return Err(VerifyError::InvalidFormat {
                format: "PNG",
                detail: format!(
                    "truncated chunk {:?} at offset {pos} (expected {len} data bytes + 4 CRC bytes)",
                    String::from_utf8_lossy(&chunk_type)
                ),
            });
        }

        let data = &bytes[data_start..data_end];
        let stored_crc = u32::from_be_bytes([
            bytes[data_end],
            bytes[data_end + 1],
            bytes[data_end + 2],
            bytes[data_end + 3],
        ]);
        let computed_crc = crc32_ieee(&[&chunk_type, data]);

        if chunks.is_empty() {
            if chunk_type != *b"IHDR" {
                return Err(VerifyError::InvalidFormat {
                    format: "PNG",
                    detail: "first PNG chunk must be IHDR".into(),
                });
            }
            saw_ihdr = true;
        }

        let is_iend = chunk_type == *b"IEND";
        chunks.push(PngChunk {
            chunk_type,
            data,
            stored_crc,
            computed_crc,
        });
        pos = crc_end;

        if is_iend {
            saw_iend = true;
            if pos != bytes.len() {
                return Err(VerifyError::InvalidFormat {
                    format: "PNG",
                    detail: format!(
                        "{} unexpected trailing byte(s) after IEND",
                        bytes.len() - pos
                    ),
                });
            }
            break;
        }
    }

    if !saw_ihdr {
        return Err(VerifyError::InvalidFormat {
            format: "PNG",
            detail: "missing IHDR chunk".into(),
        });
    }
    if !saw_iend {
        return Err(VerifyError::InvalidFormat {
            format: "PNG",
            detail: "missing IEND chunk".into(),
        });
    }

    Ok(chunks)
}

fn decode_itxt_text(data: &[u8]) -> VerifyResult<String> {
    let kw = PNG_ITXT_KEYWORD.as_bytes();
    if data.len() < kw.len() + 5 || !data.starts_with(kw) || data[kw.len()] != 0 {
        return Err(VerifyError::InvalidFormat {
            format: "PNG",
            detail: "malformed pixelogy.verified.v1 iTXt chunk header".into(),
        });
    }

    let compression_flag = data[kw.len() + 1];
    let compression_method = data[kw.len() + 2];
    if compression_method != 0 {
        return Err(VerifyError::InvalidFormat {
            format: "PNG",
            detail: format!("unsupported PNG iTXt compression method {compression_method}"),
        });
    }

    let rest = &data[kw.len() + 3..];
    // Language tag terminated by NUL
    let lang_nul = rest
        .iter()
        .position(|&b| b == 0)
        .ok_or_else(|| VerifyError::InvalidFormat {
            format: "PNG",
            detail: "unterminated iTXt language tag".into(),
        })?;
    let after_lang = &rest[lang_nul + 1..];
    // Translated keyword terminated by NUL
    let trans_nul =
        after_lang
            .iter()
            .position(|&b| b == 0)
            .ok_or_else(|| VerifyError::InvalidFormat {
                format: "PNG",
                detail: "unterminated iTXt translated keyword".into(),
            })?;
    let text_bytes = &after_lang[trans_nul + 1..];

    let utf8_bytes = match compression_flag {
        0 => text_bytes.to_vec(),
        1 => {
            let mut decoder = ZlibDecoder::new(text_bytes);
            let mut limited = decoder
                .by_ref()
                .take((MAX_ITXT_DECOMPRESSED_BYTES + 1) as u64);
            let mut out = Vec::new();
            limited.read_to_end(&mut out)?;
            if out.len() > MAX_ITXT_DECOMPRESSED_BYTES {
                return Err(VerifyError::InvalidFormat {
                    format: "PNG",
                    detail: "decompressed iTXt receipt exceeds 16 MiB safety limit".into(),
                });
            }
            out
        }
        other => {
            return Err(VerifyError::InvalidFormat {
                format: "PNG",
                detail: format!("invalid PNG iTXt compression flag {other}"),
            });
        }
    };

    String::from_utf8(utf8_bytes).map_err(|e| VerifyError::InvalidFormat {
        format: "PNG",
        detail: format!("iTXt receipt is not valid UTF-8: {e}"),
    })
}

fn append_chunk(out: &mut Vec<u8>, chunk_type: [u8; 4], data: &[u8]) -> VerifyResult<()> {
    let len = u32::try_from(data.len()).map_err(|_| VerifyError::InvalidFormat {
        format: "PNG",
        detail: "PNG chunk payload exceeds 4 GiB limit".into(),
    })?;
    let crc = crc32_ieee(&[&chunk_type, data]);
    out.extend_from_slice(&len.to_be_bytes());
    out.extend_from_slice(&chunk_type);
    out.extend_from_slice(data);
    out.extend_from_slice(&crc.to_be_bytes());
    Ok(())
}

fn compute_idat_sha256_from_chunks(chunks: &[PngChunk<'_>]) -> VerifyResult<String> {
    let mut hasher = Sha256::new();
    let mut idat_count = 0usize;
    for chunk in chunks {
        if chunk.chunk_type == *b"IDAT" {
            hasher.update(chunk.data);
            idat_count += 1;
        }
    }
    if idat_count == 0 {
        return Err(VerifyError::InvalidFormat {
            format: "PNG",
            detail: "PNG contains zero IDAT pixel chunks".into(),
        });
    }
    Ok(bytes_to_hex(hasher.finalize().as_slice()))
}

/// Compute the lowercase hex SHA-256 digest of all concatenated PNG `IDAT` pixel chunk payloads.
pub fn png_pixel_payload_sha256(png_bytes: &[u8]) -> VerifyResult<String> {
    let chunks = parse_png_chunks(png_bytes)?;
    for chunk in &chunks {
        if !chunk.crc_valid() {
            return Err(VerifyError::InvalidFormat {
                format: "PNG",
                detail: format!(
                    "CRC-32 mismatch in chunk {:?}: stored 0x{:08x}, computed 0x{:08x}",
                    String::from_utf8_lossy(&chunk.chunk_type),
                    chunk.stored_crc,
                    chunk.computed_crc
                ),
            });
        }
    }
    compute_idat_sha256_from_chunks(&chunks)
}

/// Losslessly embed a `VerifiedFigureReceipt` into a PNG as an uncompressed UTF-8 `iTXt`
/// chunk with keyword `pixelogy.verified.v1` and exact IEEE 802.3 CRC-32 immediately before `IEND`.
///
/// Any existing `pixelogy.verified.v1` `iTXt` chunk is replaced; all other chunks (`IHDR`,
/// `IDAT`, color profiles, physical DPI, etc.) are copied byte-for-byte without touching pixels.
pub fn embed_png_receipt(
    png_bytes: &[u8],
    receipt: &VerifiedFigureReceipt,
) -> VerifyResult<Vec<u8>> {
    let chunks = parse_png_chunks(png_bytes)?;
    for chunk in &chunks {
        if !chunk.crc_valid() {
            return Err(VerifyError::InvalidFormat {
                format: "PNG",
                detail: format!(
                    "refusing to embed into corrupt PNG: CRC-32 mismatch in chunk {:?}",
                    String::from_utf8_lossy(&chunk.chunk_type)
                ),
            });
        }
    }

    let receipt_json = serde_json::to_string(receipt)?;
    let kw = PNG_ITXT_KEYWORD.as_bytes();
    let mut itxt_data = Vec::with_capacity(kw.len() + 5 + receipt_json.len());
    itxt_data.extend_from_slice(kw);
    itxt_data.push(0); // NUL after keyword
    itxt_data.push(0); // compression_flag = 0 (uncompressed UTF-8)
    itxt_data.push(0); // compression_method = 0
    itxt_data.push(0); // empty language tag + NUL
    itxt_data.push(0); // empty translated keyword + NUL
    itxt_data.extend_from_slice(receipt_json.as_bytes());

    let mut out = Vec::with_capacity(png_bytes.len() + itxt_data.len() + 12);
    out.extend_from_slice(&PNG_SIGNATURE);

    for chunk in &chunks {
        if chunk.is_pixelogy_itxt() {
            continue;
        }
        if chunk.chunk_type == *b"IEND" {
            append_chunk(&mut out, *b"iTXt", &itxt_data)?;
        }
        append_chunk(&mut out, chunk.chunk_type, chunk.data)?;
    }

    Ok(out)
}

/// Extract the embedded `pixelogy.verified.v1` `iTXt` receipt from PNG bytes, if present.
pub fn extract_png_receipt(png_bytes: &[u8]) -> VerifyResult<Option<VerifiedFigureReceipt>> {
    let chunks = parse_png_chunks(png_bytes)?;
    let matches: Vec<&PngChunk<'_>> = chunks.iter().filter(|c| c.is_pixelogy_itxt()).collect();
    match matches.len() {
        0 => Ok(None),
        1 => {
            let json = decode_itxt_text(matches[0].data)?;
            let receipt: VerifiedFigureReceipt = serde_json::from_str(&json)?;
            Ok(Some(receipt))
        }
        n => Err(VerifyError::InvalidFormat {
            format: "PNG",
            detail: format!("found {n} duplicate `{PNG_ITXT_KEYWORD}` iTXt chunks"),
        }),
    }
}

/// Compute `IDAT` SHA-256, sign `receipt` with `signing_key`, and losslessly embed it into PNG bytes.
pub fn sign_and_embed_png(
    png_bytes: &[u8],
    receipt: &mut VerifiedFigureReceipt,
    signing_key: &SigningKey,
) -> VerifyResult<Vec<u8>> {
    receipt.pixel_payload_sha256 = png_pixel_payload_sha256(png_bytes)?;
    sign_receipt(receipt, signing_key)?;
    embed_png_receipt(png_bytes, receipt)
}

/// Full-chain PNG verification used by `verify_artifact_bytes`.
pub(crate) fn verify_png_bytes(png_bytes: &[u8]) -> VerificationVerdict {
    let chunks = match parse_png_chunks(png_bytes) {
        Ok(c) => c,
        Err(err) => {
            return VerificationVerdict {
                status: VerificationStatus::MissingReceipt,
                checks: vec![VerificationCheck::fail("png_structure", err.to_string())],
                detected_format: Some(ArtifactFormat::Png),
                receipt: None,
            };
        }
    };

    let mut prefix_checks = vec![VerificationCheck::pass(
        "png_structure",
        format!("parsed {} PNG chunks (IHDR..IEND)", chunks.len()),
    )];

    let mut itxt_crc_failed = false;
    let mut non_itxt_crc_failed = false;
    let mut crc_errors = Vec::new();
    for chunk in &chunks {
        if !chunk.crc_valid() {
            let name = String::from_utf8_lossy(&chunk.chunk_type).into_owned();
            crc_errors.push(format!(
                "{name} (stored 0x{:08x} != computed 0x{:08x})",
                chunk.stored_crc, chunk.computed_crc
            ));
            if chunk.is_pixelogy_itxt() {
                itxt_crc_failed = true;
            } else {
                non_itxt_crc_failed = true;
            }
        }
    }

    if crc_errors.is_empty() {
        prefix_checks.push(VerificationCheck::pass(
            "png_chunk_crc32",
            "all PNG chunk IEEE CRC-32 checksums valid",
        ));
    } else {
        prefix_checks.push(VerificationCheck::fail(
            "png_chunk_crc32",
            format!("CRC-32 mismatch in: {}", crc_errors.join(", ")),
        ));
    }

    let itxt_chunks: Vec<&PngChunk<'_>> = chunks.iter().filter(|c| c.is_pixelogy_itxt()).collect();
    if itxt_chunks.is_empty() {
        prefix_checks.push(VerificationCheck::fail(
            "png_receipt_extraction",
            format!("no `{PNG_ITXT_KEYWORD}` iTXt chunk present"),
        ));
        return VerificationVerdict {
            status: VerificationStatus::MissingReceipt,
            checks: prefix_checks,
            detected_format: Some(ArtifactFormat::Png),
            receipt: None,
        };
    }
    if itxt_chunks.len() > 1 {
        prefix_checks.push(VerificationCheck::fail(
            "png_receipt_extraction",
            format!(
                "ambiguous artifact: {} `{PNG_ITXT_KEYWORD}` iTXt chunks present",
                itxt_chunks.len()
            ),
        ));
        return VerificationVerdict {
            status: VerificationStatus::InvalidSignature,
            checks: prefix_checks,
            detected_format: Some(ArtifactFormat::Png),
            receipt: None,
        };
    }

    let receipt = match decode_itxt_text(itxt_chunks[0].data)
        .and_then(|json| serde_json::from_str::<VerifiedFigureReceipt>(&json).map_err(Into::into))
    {
        Ok(r) => {
            prefix_checks.push(VerificationCheck::pass(
                "png_receipt_extraction",
                format!("extracted `{PNG_ITXT_KEYWORD}` iTXt receipt"),
            ));
            r
        }
        Err(err) => {
            prefix_checks.push(VerificationCheck::fail(
                "png_receipt_extraction",
                format!("corrupted `{PNG_ITXT_KEYWORD}` receipt payload: {err}"),
            ));
            return VerificationVerdict {
                status: VerificationStatus::InvalidSignature,
                checks: prefix_checks,
                detected_format: Some(ArtifactFormat::Png),
                receipt: None,
            };
        }
    };

    let idat_sha256 = match compute_idat_sha256_from_chunks(&chunks) {
        Ok(h) => h,
        Err(err) => {
            prefix_checks.push(VerificationCheck::fail("png_idat_hash", err.to_string()));
            return VerificationVerdict {
                status: VerificationStatus::TamperedPixelMismatch,
                checks: prefix_checks,
                detected_format: Some(ArtifactFormat::Png),
                receipt: Some(receipt),
            };
        }
    };

    let mut verdict = verify_receipt(&receipt, Some(&idat_sha256));
    prefix_checks.append(&mut verdict.checks);
    verdict.checks = prefix_checks;
    verdict.detected_format = Some(ArtifactFormat::Png);

    // If receipt & IDAT bytes appeared valid but a chunk CRC-32 was corrupted (e.g., flipped bit
    // in IHDR, CRC field itself, or iTXt CRC), downgrade accordingly.
    if matches!(
        verdict.status,
        VerificationStatus::Verified | VerificationStatus::UnsignedProvenanceOnly
    ) {
        if itxt_crc_failed {
            verdict.status = VerificationStatus::InvalidSignature;
        } else if non_itxt_crc_failed {
            verdict.status = VerificationStatus::TamperedPixelMismatch;
        }
    }

    verdict
}
