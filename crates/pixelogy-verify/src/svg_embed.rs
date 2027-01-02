//! Lossless SVG `<metadata id="pixelogy-verified-v1">...</metadata>` embedding, extraction,
//! and canonical content hashing (excluding the receipt metadata tag).

use ed25519_dalek::SigningKey;

use crate::crypto::{hash_bytes_sha256, sign_receipt, verify_receipt};
use crate::error::{VerifyError, VerifyResult};
use crate::receipt::{
    ArtifactFormat, VerificationCheck, VerificationStatus, VerificationVerdict,
    VerifiedFigureReceipt,
};

/// Element `id` attribute for the embedded SVG receipt `<metadata>` element.
pub const SVG_METADATA_ID: &str = "pixelogy-verified-v1";

fn escape_xml_text(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            _ => out.push(ch),
        }
    }
    out
}

fn unescape_xml_text(input: &str) -> VerifyResult<String> {
    let trimmed = input.trim();
    if let Some(rest) = trimmed.strip_prefix("<![CDATA[") {
        if let Some(inner) = rest.strip_suffix("]]>") {
            return Ok(inner.to_string());
        }
    }

    let mut out = String::with_capacity(trimmed.len());
    let mut rest = trimmed;
    while let Some(amp) = rest.find('&') {
        out.push_str(&rest[..amp]);
        let after_amp = &rest[amp + 1..];
        let semi = after_amp
            .find(';')
            .ok_or_else(|| VerifyError::InvalidFormat {
                format: "SVG",
                detail: "unterminated XML entity inside receipt <metadata>".into(),
            })?;
        let entity = &after_amp[..semi];
        match entity {
            "amp" => out.push('&'),
            "lt" => out.push('<'),
            "gt" => out.push('>'),
            "quot" => out.push('"'),
            "apos" => out.push('\''),
            _ if entity.starts_with("#x") || entity.starts_with("#X") => {
                let code = u32::from_str_radix(&entity[2..], 16).map_err(|_| {
                    VerifyError::InvalidFormat {
                        format: "SVG",
                        detail: format!("invalid hex XML character entity `&{entity};`"),
                    }
                })?;
                let ch = char::from_u32(code).ok_or_else(|| VerifyError::InvalidFormat {
                    format: "SVG",
                    detail: format!("invalid Unicode scalar value in `&{entity};`"),
                })?;
                out.push(ch);
            }
            _ if entity.starts_with('#') => {
                let code = entity[1..]
                    .parse::<u32>()
                    .map_err(|_| VerifyError::InvalidFormat {
                        format: "SVG",
                        detail: format!("invalid decimal XML character entity `&{entity};`"),
                    })?;
                let ch = char::from_u32(code).ok_or_else(|| VerifyError::InvalidFormat {
                    format: "SVG",
                    detail: format!("invalid Unicode scalar value in `&{entity};`"),
                })?;
                out.push(ch);
            }
            _ => {
                return Err(VerifyError::InvalidFormat {
                    format: "SVG",
                    detail: format!("unsupported XML entity `&{entity};` in receipt <metadata>"),
                });
            }
        }
        rest = &after_amp[semi + 1..];
    }
    out.push_str(rest);
    Ok(out)
}

/// Find the closing `>` of an XML tag starting at `tag_start` (which points to `<`),
/// properly skipping single- and double-quoted attribute values.
fn find_tag_close(s: &str, tag_start: usize) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut i = tag_start + 1;
    let mut quote: Option<u8> = None;
    while i < bytes.len() {
        let b = bytes[i];
        match quote {
            Some(q) => {
                if b == q {
                    quote = None;
                }
            }
            None => match b {
                b'"' | b'\'' => quote = Some(b),
                b'>' => return Some(i),
                _ => {}
            },
        }
        i += 1;
    }
    None
}

/// Find the byte index right after the opening `<svg ...>` tag's closing `>`.
fn find_svg_open_tag_end(svg: &str) -> VerifyResult<usize> {
    let bytes = svg.as_bytes();
    let mut i = 0usize;
    // Skip optional UTF-8 BOM
    if svg.starts_with('\u{FEFF}') {
        i = '\u{FEFF}'.len_utf8();
    }

    while i < bytes.len() {
        // Skip whitespace
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        if bytes[i] != b'<' {
            return Err(VerifyError::InvalidFormat {
                format: "SVG",
                detail: "unexpected character before <svg> root element".into(),
            });
        }

        let rest = &svg[i..];
        if rest.starts_with("<?") {
            let end = rest.find("?>").ok_or_else(|| VerifyError::InvalidFormat {
                format: "SVG",
                detail: "unterminated XML processing instruction".into(),
            })?;
            i += end + 2;
            continue;
        }
        if rest.starts_with("<!--") {
            let end = rest.find("-->").ok_or_else(|| VerifyError::InvalidFormat {
                format: "SVG",
                detail: "unterminated XML comment".into(),
            })?;
            i += end + 3;
            continue;
        }
        if rest.starts_with("<!DOCTYPE") || rest.starts_with("<!doctype") {
            let close = find_tag_close(svg, i).ok_or_else(|| VerifyError::InvalidFormat {
                format: "SVG",
                detail: "unterminated DOCTYPE declaration".into(),
            })?;
            i = close + 1;
            continue;
        }

        // Check if this is `<svg` followed by whitespace or `>`
        if rest.starts_with("<svg") {
            let next_byte = rest.as_bytes().get(4).copied();
            if matches!(next_byte, Some(b' ' | b'\t' | b'\r' | b'\n' | b'>' | b'/')) {
                let close = find_tag_close(svg, i).ok_or_else(|| VerifyError::InvalidFormat {
                    format: "SVG",
                    detail: "unterminated <svg> opening tag".into(),
                })?;
                if close > i && bytes[close - 1] == b'/' {
                    return Err(VerifyError::InvalidFormat {
                        format: "SVG",
                        detail: "self-closing <svg/> element cannot embed <metadata> losslessly"
                            .into(),
                    });
                }
                return Ok(close + 1);
            }
        }

        return Err(VerifyError::InvalidFormat {
            format: "SVG",
            detail: "root element is not <svg>".into(),
        });
    }

    Err(VerifyError::InvalidFormat {
        format: "SVG",
        detail: "missing <svg> root element".into(),
    })
}

/// Check whether an opening `<metadata ...>` tag header contains `id="pixelogy-verified-v1"`
/// or `id='pixelogy-verified-v1'`.
fn metadata_tag_has_pixelogy_id(open_tag: &str) -> bool {
    let bytes = open_tag.as_bytes();
    // Skip "<metadata"
    let mut i = "<metadata".len();
    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() || bytes[i] == b'>' || bytes[i] == b'/' {
            break;
        }
        let name_start = i;
        while i < bytes.len()
            && !bytes[i].is_ascii_whitespace()
            && bytes[i] != b'='
            && bytes[i] != b'>'
            && bytes[i] != b'/'
        {
            i += 1;
        }
        let attr_name = &open_tag[name_start..i];
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i < bytes.len() && bytes[i] == b'=' {
            i += 1;
            while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            if i < bytes.len() && (bytes[i] == b'"' || bytes[i] == b'\'') {
                let quote = bytes[i];
                i += 1;
                let val_start = i;
                while i < bytes.len() && bytes[i] != quote {
                    i += 1;
                }
                let attr_val = &open_tag[val_start..i];
                if i < bytes.len() {
                    i += 1;
                }
                if attr_name == "id" && attr_val == SVG_METADATA_ID {
                    return true;
                }
            }
        }
    }
    false
}

#[derive(Debug, Clone)]
struct MetadataSpan {
    start: usize,
    end: usize,
    inner_raw: String,
}

fn find_pixelogy_metadata_spans(svg: &str) -> VerifyResult<Vec<MetadataSpan>> {
    let bytes = svg.as_bytes();
    let mut spans = Vec::new();
    let mut i = 0usize;

    while i < bytes.len() {
        let Some(rel_lt) = svg[i..].find('<') else {
            break;
        };
        let pos = i + rel_lt;
        let rest = &svg[pos..];

        if rest.starts_with("<!--") {
            let Some(end) = rest.find("-->") else {
                return Err(VerifyError::InvalidFormat {
                    format: "SVG",
                    detail: "unterminated XML comment".into(),
                });
            };
            i = pos + end + 3;
            continue;
        }
        if rest.starts_with("<![CDATA[") {
            let Some(end) = rest.find("]]>") else {
                return Err(VerifyError::InvalidFormat {
                    format: "SVG",
                    detail: "unterminated CDATA section".into(),
                });
            };
            i = pos + end + 3;
            continue;
        }

        if rest.starts_with("<metadata") {
            let next_b = rest.as_bytes().get("<metadata".len()).copied();
            if matches!(next_b, Some(b' ' | b'\t' | b'\r' | b'\n' | b'>' | b'/')) {
                let open_close =
                    find_tag_close(svg, pos).ok_or_else(|| VerifyError::InvalidFormat {
                        format: "SVG",
                        detail: "unterminated <metadata> opening tag".into(),
                    })?;
                let open_tag = &svg[pos..=open_close];
                if metadata_tag_has_pixelogy_id(open_tag) {
                    if bytes[open_close - 1] == b'/' {
                        return Err(VerifyError::InvalidFormat {
                            format: "SVG",
                            detail: "self-closing <metadata id=\"pixelogy-verified-v1\"/> contains no receipt"
                                .into(),
                        });
                    }
                    let inner_start = open_close + 1;
                    let close_rel = svg[inner_start..].find("</metadata>").ok_or_else(|| {
                        VerifyError::InvalidFormat {
                            format: "SVG",
                            detail: "unterminated <metadata id=\"pixelogy-verified-v1\"> element"
                                .into(),
                        }
                    })?;
                    let inner_end = inner_start + close_rel;
                    let full_end = inner_end + "</metadata>".len();
                    spans.push(MetadataSpan {
                        start: pos,
                        end: full_end,
                        inner_raw: svg[inner_start..inner_end].to_string(),
                    });
                    i = full_end;
                    continue;
                }
                i = open_close + 1;
                continue;
            }
        }

        i = pos + 1;
    }

    Ok(spans)
}

fn canonicalize_xml_newlines(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\r' {
            if chars.peek() == Some(&'\n') {
                chars.next();
            }
            out.push('\n');
        } else {
            out.push(ch);
        }
    }
    out
}

fn strip_svg_metadata(svg: &str) -> VerifyResult<(String, Option<String>)> {
    let _ = find_svg_open_tag_end(svg)?;
    let spans = find_pixelogy_metadata_spans(svg)?;
    match spans.len() {
        0 => Ok((svg.to_string(), None)),
        1 => {
            let span = &spans[0];
            let mut stripped = String::with_capacity(svg.len() - (span.end - span.start));
            stripped.push_str(&svg[..span.start]);
            stripped.push_str(&svg[span.end..]);
            Ok((stripped, Some(span.inner_raw.clone())))
        }
        n => Err(VerifyError::InvalidFormat {
            format: "SVG",
            detail: format!("found {n} duplicate <metadata id=\"{SVG_METADATA_ID}\"> elements"),
        }),
    }
}

/// Compute the canonical SHA-256 hex digest of an SVG excluding any
/// `<metadata id="pixelogy-verified-v1">...</metadata>` receipt block (with XML 1.0
/// `\r\n`/`\r` -> `\n` line-ending normalization).
pub fn svg_canonical_payload_sha256(svg_bytes: &[u8]) -> VerifyResult<String> {
    let svg = std::str::from_utf8(svg_bytes).map_err(|e| VerifyError::InvalidFormat {
        format: "SVG",
        detail: format!("SVG is not valid UTF-8: {e}"),
    })?;
    let (stripped, _) = strip_svg_metadata(svg)?;
    let canonical = canonicalize_xml_newlines(&stripped);
    Ok(hash_bytes_sha256(canonical.as_bytes()))
}

/// Losslessly embed `<metadata id="pixelogy-verified-v1">...</metadata>` immediately after
/// the opening `<svg ...>` tag, replacing any previous receipt element without altering any
/// artwork, coordinates, embedded images, or text.
pub fn embed_svg_receipt(
    svg_bytes: &[u8],
    receipt: &VerifiedFigureReceipt,
) -> VerifyResult<Vec<u8>> {
    let svg = std::str::from_utf8(svg_bytes).map_err(|e| VerifyError::InvalidFormat {
        format: "SVG",
        detail: format!("SVG is not valid UTF-8: {e}"),
    })?;
    let (stripped, _) = strip_svg_metadata(svg)?;
    let insert_pos = find_svg_open_tag_end(&stripped)?;

    let receipt_json = serde_json::to_string(receipt)?;
    let escaped_json = escape_xml_text(&receipt_json);
    let tag = format!(r#"<metadata id="{SVG_METADATA_ID}">{escaped_json}</metadata>"#);

    let mut out = String::with_capacity(stripped.len() + tag.len());
    out.push_str(&stripped[..insert_pos]);
    out.push_str(&tag);
    out.push_str(&stripped[insert_pos..]);
    Ok(out.into_bytes())
}

/// Extract the embedded `<metadata id="pixelogy-verified-v1">...</metadata>` receipt from SVG bytes.
pub fn extract_svg_receipt(svg_bytes: &[u8]) -> VerifyResult<Option<VerifiedFigureReceipt>> {
    let svg = std::str::from_utf8(svg_bytes).map_err(|e| VerifyError::InvalidFormat {
        format: "SVG",
        detail: format!("SVG is not valid UTF-8: {e}"),
    })?;
    let (_, raw_meta) = strip_svg_metadata(svg)?;
    match raw_meta {
        None => Ok(None),
        Some(inner) => {
            let unescaped = unescape_xml_text(&inner)?;
            let receipt: VerifiedFigureReceipt = serde_json::from_str(&unescaped)?;
            Ok(Some(receipt))
        }
    }
}

/// Compute canonical SVG content SHA-256, sign `receipt` with `signing_key`, and losslessly
/// embed it inside `<svg>`.
pub fn sign_and_embed_svg(
    svg_bytes: &[u8],
    receipt: &mut VerifiedFigureReceipt,
    signing_key: &SigningKey,
) -> VerifyResult<Vec<u8>> {
    receipt.pixel_payload_sha256 = svg_canonical_payload_sha256(svg_bytes)?;
    sign_receipt(receipt, signing_key)?;
    embed_svg_receipt(svg_bytes, receipt)
}

/// Full-chain SVG verification used by `verify_artifact_bytes`.
pub(crate) fn verify_svg_bytes(svg_bytes: &[u8]) -> VerificationVerdict {
    let svg = match std::str::from_utf8(svg_bytes) {
        Ok(s) => s,
        Err(err) => {
            return VerificationVerdict {
                status: VerificationStatus::MissingReceipt,
                checks: vec![VerificationCheck::fail(
                    "svg_structure",
                    format!("SVG is not valid UTF-8: {err}"),
                )],
                detected_format: Some(ArtifactFormat::Svg),
                receipt: None,
            };
        }
    };

    if let Err(err) = find_svg_open_tag_end(svg) {
        return VerificationVerdict {
            status: VerificationStatus::MissingReceipt,
            checks: vec![VerificationCheck::fail("svg_structure", err.to_string())],
            detected_format: Some(ArtifactFormat::Svg),
            receipt: None,
        };
    }

    let mut prefix_checks = vec![VerificationCheck::pass(
        "svg_structure",
        "valid UTF-8 SVG document with <svg> root element",
    )];

    let spans = match find_pixelogy_metadata_spans(svg) {
        Ok(s) => s,
        Err(err) => {
            prefix_checks.push(VerificationCheck::fail(
                "svg_receipt_extraction",
                err.to_string(),
            ));
            return VerificationVerdict {
                status: VerificationStatus::InvalidSignature,
                checks: prefix_checks,
                detected_format: Some(ArtifactFormat::Svg),
                receipt: None,
            };
        }
    };

    if spans.is_empty() {
        prefix_checks.push(VerificationCheck::fail(
            "svg_receipt_extraction",
            format!("no <metadata id=\"{SVG_METADATA_ID}\"> element present"),
        ));
        return VerificationVerdict {
            status: VerificationStatus::MissingReceipt,
            checks: prefix_checks,
            detected_format: Some(ArtifactFormat::Svg),
            receipt: None,
        };
    }
    if spans.len() > 1 {
        prefix_checks.push(VerificationCheck::fail(
            "svg_receipt_extraction",
            format!(
                "ambiguous artifact: {} <metadata id=\"{SVG_METADATA_ID}\"> elements present",
                spans.len()
            ),
        ));
        return VerificationVerdict {
            status: VerificationStatus::InvalidSignature,
            checks: prefix_checks,
            detected_format: Some(ArtifactFormat::Svg),
            receipt: None,
        };
    }

    let span = &spans[0];
    let receipt = match unescape_xml_text(&span.inner_raw)
        .and_then(|json| serde_json::from_str::<VerifiedFigureReceipt>(&json).map_err(Into::into))
    {
        Ok(r) => {
            prefix_checks.push(VerificationCheck::pass(
                "svg_receipt_extraction",
                format!("extracted <metadata id=\"{SVG_METADATA_ID}\"> receipt"),
            ));
            r
        }
        Err(err) => {
            prefix_checks.push(VerificationCheck::fail(
                "svg_receipt_extraction",
                format!("corrupted SVG receipt metadata: {err}"),
            ));
            return VerificationVerdict {
                status: VerificationStatus::InvalidSignature,
                checks: prefix_checks,
                detected_format: Some(ArtifactFormat::Svg),
                receipt: None,
            };
        }
    };

    let mut stripped = String::with_capacity(svg.len() - (span.end - span.start));
    stripped.push_str(&svg[..span.start]);
    stripped.push_str(&svg[span.end..]);
    let canonical = canonicalize_xml_newlines(&stripped);
    let canonical_sha256 = hash_bytes_sha256(canonical.as_bytes());

    let mut verdict = verify_receipt(&receipt, Some(&canonical_sha256));
    prefix_checks.append(&mut verdict.checks);
    verdict.checks = prefix_checks;
    verdict.detected_format = Some(ArtifactFormat::Svg);
    verdict
}
