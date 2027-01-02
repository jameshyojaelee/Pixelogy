//! Pure-Rust, zero-unsafe local ONNX runtime (`tract-onnx` on native), mandatory
//! SPDX + constant-time SHA-256 model firewall, StarDist 2D & micro-SAM decoders,
//! and overlap-tile instance stitching (native + `wasm32` 0-bit parity).

use crate::error::{EngineError, EngineResult};
use crate::provenance::hash_bytes_sha256;
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap, VecDeque};

// ---------------------------------------------------------------------------
// 1. Mandatory License & Constant-Time SHA-256 Gate
// ---------------------------------------------------------------------------

/// Strictly permissive commercial-safe SPDX license allowlist for opt-in ONNX models.
pub const ALLOWED_MODEL_SPDX_IDS: &[&str] = &[
    "MIT",
    "BSD-3-Clause",
    "BSD-2-Clause",
    "Apache-2.0",
    "ISC",
    "CC0-1.0",
    "0BSD",
];

/// Legacy synthetic placeholder SHA-256 digests that must never pass validation or execution.
pub const SYNTHETIC_PLACEHOLDER_MODEL_SHA256S: &[&str] = &[
    "4b9c3e2f7a1d8056c2e4198b0f7d3a5e6c9120ab4f8e7d6c5b4a3928171605f4",
    "9a7e5c3b1f0d8e6a4c2b9018f7e6d5c4b3a291807f6e5d4c3b2a1908f7e6d5c4",
    "1c3e5a7b9d0f2a4c6e8b1d3f5a7c9e0b2d4f6a8c0e1b3d5f7a9c1e3b5d7f9a0c",
    "8d1f6a3c9e2b4075f1a82d6c3e9b5047a2f1e8d7c6b5a4938271605f4e3d2c1b",
    "c7e2a94b6f1d3850e4c9b2a7d6f50183b4e9c8d7a6f5e4d3c2b1a0987654321f",
];

/// Maximum model identifier length allowed for safe storage and manifest validation.
pub const MAX_MODEL_ID_LEN: usize = 128;

/// Maximum target segmentation mask pixel count (`target_height * target_width`) allowed in ONNX decoders.
pub const MAX_ONNX_TARGET_PIXELS: usize = 64_000_000;

/// Maximum 3D spatial voxel count (`depth * height * width`) allowed in 5D ONNX execution & 3D decoders.
pub const MAX_ONNX_3D_VOXELS: usize = 33_554_432;

/// Metadata manifest for an opt-in local ONNX model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OnnxModelManifest {
    pub id: String,
    pub name: String,
    pub version: String,
    pub license: String,
    #[serde(alias = "spdxId")]
    pub spdx_id: String,
    #[serde(alias = "commercialSafe")]
    pub commercial_safe: bool,
    #[serde(default, alias = "expectedSha256")]
    pub expected_sha256: Option<String>,
    #[serde(default, alias = "sizeMb")]
    pub size_mb: f64,
    #[serde(default)]
    pub tasks: Vec<String>,
    #[serde(default, alias = "trainingDatasets")]
    pub training_datasets: Vec<String>,
    #[serde(default)]
    pub citation: String,
    #[serde(default, alias = "sourceUrl")]
    pub source_url: String,
    #[serde(default)]
    pub notes: Option<String>,
}

/// Result of validating an `OnnxModelManifest` against Pixelogy's license & provenance policy.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManifestValidationReport {
    pub valid: bool,
    pub reasons: Vec<String>,
}

/// Verified cryptographic & license seal produced before executing any ONNX graph.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerifiedModelDigest {
    pub model_id: String,
    pub spdx_id: String,
    pub sha256: String,
    pub byte_len: usize,
}

/// Validate a model ID so it cannot perform path traversal (`..`, `/`, `\`, leading `.`).
pub fn is_safe_model_id(id: &str) -> bool {
    if id.is_empty() || id.len() > MAX_MODEL_ID_LEN {
        return false;
    }
    if id == "." || id == ".." || id.starts_with('.') || id.contains("..") {
        return false;
    }
    id.bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
}

fn is_valid_sha256_hex(hex: &str) -> bool {
    hex.len() == 64 && hex.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Constant-time comparison of two equal-length byte slices (no early exit).
pub fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff: u8 = 0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn is_ascii_word_char(b: u8) -> bool {
    b.is_ascii_alphanumeric()
}

fn map_confusable_homoglyph(ch: char) -> Option<char> {
    match ch {
        // Cyrillic uppercase & lowercase Latin lookalikes (UTS #39)
        'А' | 'а' | 'Ӑ' | 'ӑ' | 'Ӓ' | 'ӓ' => Some('a'),
        'В' | 'в' => Some('b'),
        'С' | 'с' | 'Ҫ' | 'ҫ' => Some('c'),
        'Ԁ' | 'ԁ' => Some('d'),
        'Е' | 'е' | 'Ё' | 'ё' | 'Є' | 'є' | 'Ӗ' | 'ӗ' => Some('e'),
        'Ғ' | 'ғ' => Some('f'),
        'Ԍ' | 'ԍ' => Some('g'),
        'Н' | 'н' | 'Һ' | 'һ' => Some('h'),
        'І' | 'і' | 'Ї' | 'ї' => Some('i'),
        'Ј' | 'ј' => Some('j'),
        'К' | 'к' | 'Қ' | 'қ' => Some('k'),
        'Ӏ' | 'ӏ' => Some('l'),
        'М' | 'м' => Some('m'),
        'О' | 'о' | 'Ӧ' | 'ӧ' => Some('o'),
        'Р' | 'р' => Some('p'),
        'Ԛ' | 'ԛ' => Some('q'),
        'Ѕ' | 'ѕ' => Some('s'),
        'Т' | 'т' => Some('t'),
        'Ѵ' | 'ѵ' => Some('v'),
        'Ԝ' | 'ԝ' => Some('w'),
        'Х' | 'х' => Some('x'),
        'У' | 'у' | 'Ү' | 'ү' => Some('y'),
        // Greek uppercase & lowercase Latin lookalikes
        'Α' | 'α' => Some('a'),
        'Β' | 'β' => Some('b'),
        'Ε' | 'ε' => Some('e'),
        'Ζ' => Some('z'),
        'Η' => Some('h'),
        'Ι' | 'ι' => Some('i'),
        'Κ' | 'κ' => Some('k'),
        'Μ' => Some('m'),
        'Ν' => Some('n'),
        'Ο' | 'ο' => Some('o'),
        'Ρ' | 'ρ' => Some('p'),
        'Τ' | 'τ' => Some('t'),
        'Υ' | 'υ' => Some('y'),
        'Χ' | 'χ' => Some('x'),
        'ν' => Some('v'),
        // Common Latin diacritics
        'À'..='Å' | 'à'..='å' => Some('a'),
        'Ç' | 'ç' => Some('c'),
        'È'..='Ë' | 'è'..='ë' => Some('e'),
        'Ì'..='Ï' | 'ì'..='ï' => Some('i'),
        'Ñ' | 'ñ' => Some('n'),
        'Ò'..='Ö' | 'ò'..='ö' => Some('o'),
        'Ù'..='Ü' | 'ù'..='ü' => Some('u'),
        'Ý' | 'ý' | 'ÿ' => Some('y'),
        _ => None,
    }
}

fn normalize_audit_unicode(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        // Strip zero-width, invisible formatting, and combining diacritical marks (includes U+034F).
        if matches!(
            ch,
            '\u{00AD}'
                | '\u{0300}'..='\u{036F}'
                | '\u{061C}'
                | '\u{180E}'
                | '\u{200B}'..='\u{200F}'
                | '\u{202A}'..='\u{202E}'
                | '\u{2060}'..='\u{206F}'
                | '\u{FEFF}'
        ) {
            continue;
        }
        // Normalize fullwidth ASCII (U+FF01..=U+FF5E) and ideographic space (U+3000).
        if ('\u{FF01}'..='\u{FF5E}').contains(&ch) {
            if let Some(ascii) = char::from_u32((ch as u32) - 0xFEE0) {
                out.push(ascii.to_ascii_lowercase());
            }
            continue;
        }
        if ch == '\u{3000}' {
            out.push(' ');
            continue;
        }
        // Normalize Unicode dashes to ASCII '-'.
        if matches!(
            ch,
            '\u{2010}'..='\u{2015}' | '\u{2212}' | '\u{FE58}' | '\u{FE63}' | '\u{FF0D}'
        ) {
            out.push('-');
            continue;
        }
        // Normalize Unicode whitespace to ASCII space.
        if ch.is_whitespace()
            || matches!(
                ch,
                '\u{00A0}' | '\u{2000}'..='\u{200A}' | '\u{202F}' | '\u{205F}'
            )
        {
            out.push(' ');
            continue;
        }
        if let Some(mapped) = map_confusable_homoglyph(ch) {
            out.push(mapped);
            continue;
        }
        out.push(ch.to_ascii_lowercase());
    }
    out
}

fn separator_normalized_spaced(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_space = true;
    for ch in s.chars() {
        let mapped = match ch {
            '_' | '-' | '/' | '.' | ':' | '|' | ',' | ';' | '(' | ')' | '[' | ']' => ' ',
            other => other,
        };
        if mapped == ' ' {
            if !prev_space {
                out.push(' ');
                prev_space = true;
            }
        } else {
            out.push(mapped);
            prev_space = false;
        }
    }
    if out.ends_with(' ') {
        out.pop();
    }
    out
}

fn strip_token_separators(s: &str) -> String {
    s.split_whitespace()
        .map(|tok| {
            tok.chars()
                .filter(|c| c.is_ascii_alphanumeric())
                .collect::<String>()
        })
        .filter(|tok| !tok.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

fn strip_all_non_alnum(s: &str) -> String {
    s.chars().filter(|c| c.is_ascii_alphanumeric()).collect()
}

/// Case-insensitive word-bounded ASCII phrase matcher.
fn contains_forbidden_phrase(haystack_lower: &str, phrase_lower: &str) -> bool {
    let hb = haystack_lower.as_bytes();
    let pb = phrase_lower.as_bytes();
    if pb.is_empty() || pb.len() > hb.len() {
        return false;
    }
    let mut start = 0usize;
    while start + pb.len() <= hb.len() {
        if let Some(rel) = haystack_lower[start..].find(phrase_lower) {
            let idx = start + rel;
            let end = idx + pb.len();
            let left_ok = idx == 0 || !is_ascii_word_char(hb[idx - 1]);
            let right_ok = end == hb.len() || !is_ascii_word_char(hb[end]);
            if left_ok && right_ok {
                return true;
            }
            start = idx + 1;
        } else {
            break;
        }
    }
    false
}

/// Case-insensitive prefix-token matcher for versioned license tags and restricted datasets
/// (e.g. `gpl-3.0`, `gplv3`, `lgplv2.1`, `cc-by-nc-4.0`, `monuseg2018`, `tissuenet_v1`).
fn contains_forbidden_prefix_token(haystack_lower: &str, prefix_lower: &str) -> bool {
    let hb = haystack_lower.as_bytes();
    let pb = prefix_lower.as_bytes();
    if pb.is_empty() || pb.len() > hb.len() {
        return false;
    }
    let mut start = 0usize;
    while start + pb.len() <= hb.len() {
        if let Some(rel) = haystack_lower[start..].find(prefix_lower) {
            let idx = start + rel;
            let end = idx + pb.len();
            let left_ok = idx == 0 || !is_ascii_word_char(hb[idx - 1]);
            let version_suffix_ok =
                end + 1 < hb.len() && hb[end] == b'v' && hb[end + 1].is_ascii_digit();
            let right_ok = end == hb.len()
                || !hb[end].is_ascii_alphabetic()
                || hb[end] == b'-'
                || hb[end] == b'.'
                || version_suffix_ok;
            if left_ok && right_ok {
                return true;
            }
            start = idx + 1;
        } else {
            break;
        }
    }
    false
}

/// Case-insensitive left-word-bounded prefix matcher allowing arbitrary alphanumeric suffixes
/// for unmistakable restricted dataset/model stems (e.g. `cellposecyto`, `tissuenetdata`).
fn contains_unmistakable_stem(haystack_lower: &str, stem_lower: &str) -> bool {
    let hb = haystack_lower.as_bytes();
    let sb = stem_lower.as_bytes();
    if sb.is_empty() || sb.len() > hb.len() {
        return false;
    }
    let mut start = 0usize;
    while start + sb.len() <= hb.len() {
        if let Some(rel) = haystack_lower[start..].find(stem_lower) {
            let idx = start + rel;
            let left_ok = idx == 0 || !is_ascii_word_char(hb[idx - 1]);
            if left_ok {
                return true;
            }
            start = idx + 1;
        } else {
            break;
        }
    }
    false
}

/// Validate an ONNX model manifest against Pixelogy's strict permissive SPDX allowlist
/// and non-commercial / copyleft dataset firewall.
pub fn validate_model_manifest(manifest: &OnnxModelManifest) -> ManifestValidationReport {
    let mut reasons = Vec::new();

    if !is_safe_model_id(&manifest.id) {
        reasons.push(format!(
            "Model ID '{}' is invalid (must be 1..={} ASCII [A-Za-z0-9._-], no path traversal)",
            manifest.id, MAX_MODEL_ID_LEN
        ));
    }

    if !manifest.commercial_safe {
        reasons.push("Model is not marked commercial_safe=true".to_string());
    }

    if manifest.license.trim().is_empty() {
        reasons.push("license must not be empty".to_string());
    }

    let spdx = manifest.spdx_id.trim();
    if !ALLOWED_MODEL_SPDX_IDS.contains(&spdx) {
        reasons.push(format!(
            "SPDX license '{}' is not in the permissive allowlist ({})",
            spdx,
            ALLOWED_MODEL_SPDX_IDS.join(", ")
        ));
    }

    if !manifest.size_mb.is_finite() || manifest.size_mb <= 0.0 {
        reasons.push(format!(
            "size_mb must be finite and > 0 (got {})",
            manifest.size_mb
        ));
    }

    if manifest.training_datasets.is_empty()
        || manifest
            .training_datasets
            .iter()
            .all(|ds| ds.trim().is_empty())
    {
        reasons.push("training_datasets must not be empty".to_string());
    } else {
        const PLACEHOLDER_DATASET_EXACT: &[&str] = &[
            "todo", "tbd", "unknown", "none", "na", "n/a", "dummy", "changeme", "fixme",
        ];
        const PLACEHOLDER_DATASET_SUBSTRS: &[&str] = &[
            "verifyupstreamprovenance",
            "placeholder",
            "replaceme",
            "replacewithverified",
            "unverified",
            "changeme",
        ];
        for ds in &manifest.training_datasets {
            let trimmed = ds.trim();
            if trimmed.is_empty() {
                reasons.push("training_datasets contains an empty entry".to_string());
                continue;
            }
            let norm = normalize_audit_unicode(trimmed);
            let compact = strip_all_non_alnum(&norm);
            let is_template_angle = trimmed.contains('<') && trimmed.contains('>');
            let is_exact_ph = PLACEHOLDER_DATASET_EXACT
                .iter()
                .any(|&p| norm.trim() == p || compact == p);
            let is_substr_ph = PLACEHOLDER_DATASET_SUBSTRS
                .iter()
                .any(|&p| compact.contains(p));
            if is_template_angle || is_exact_ph || is_substr_ph {
                reasons.push(format!(
                    "training_datasets contains unverified placeholder entry '{trimmed}'"
                ));
            }
        }
    }

    if let Some(ref raw_sha) = manifest.expected_sha256 {
        let expected_hex = raw_sha.trim();
        if !is_valid_sha256_hex(expected_hex) {
            reasons.push(
                "expected_sha256 must be a valid 64-character hex SHA-256 digest".to_string(),
            );
        } else {
            let expected_lower = expected_hex.to_ascii_lowercase();
            let all_zero = expected_lower.bytes().all(|b| b == b'0');
            let all_ff = expected_lower.bytes().all(|b| b == b'f');
            if all_zero
                || all_ff
                || SYNTHETIC_PLACEHOLDER_MODEL_SHA256S
                    .iter()
                    .any(|p| constant_time_eq(expected_lower.as_bytes(), p.as_bytes()))
            {
                reasons.push(
                    "expected_sha256 matches a rejected synthetic placeholder digest".to_string(),
                );
            }
        }
    }

    let src = manifest.source_url.trim();
    if !src.is_empty() && !src.starts_with("https://") {
        reasons.push("source_url must use HTTPS when specified".to_string());
    }

    let mut audit_parts = vec![
        manifest.id.as_str(),
        manifest.name.as_str(),
        manifest.license.as_str(),
        manifest.spdx_id.as_str(),
        manifest.citation.as_str(),
        manifest.source_url.as_str(),
    ];
    if let Some(ref notes) = manifest.notes {
        audit_parts.push(notes.as_str());
    }
    for task in &manifest.tasks {
        audit_parts.push(task.as_str());
    }
    for ds in &manifest.training_datasets {
        audit_parts.push(ds.as_str());
    }

    let unicode_fields: Vec<String> = audit_parts
        .iter()
        .map(|part| normalize_audit_unicode(part))
        .collect();
    let audit_spaced = unicode_fields
        .iter()
        .map(|f| separator_normalized_spaced(f))
        .collect::<Vec<_>>()
        .join(" | ");
    let audit_token_stripped = unicode_fields
        .iter()
        .map(|f| strip_token_separators(f))
        .collect::<Vec<_>>()
        .join(" ");
    let audit_field_stripped = unicode_fields
        .iter()
        .map(|f| strip_all_non_alnum(f))
        .collect::<Vec<_>>()
        .join(" ");

    // Unmistakable restricted dataset/model stems: match prefix with arbitrary alphabetic suffixes
    // (e.g. `cellposecyto`, `tissuenetdata`) and against separator-stripped alphanumeric text.
    const UNMISTAKABLE_RESTRICTED_STEMS: &[(&str, &str)] = &[
        ("tissuenet", "Restricted TissueNet dataset provenance"),
        (
            "livecell",
            "Restricted LIVECell non-commercial dataset provenance",
        ),
        ("pannuke", "Restricted PanNuke dataset provenance"),
        ("monuseg", "Restricted MoNuSeg dataset provenance"),
        (
            "cellpose",
            "Restricted Cellpose non-commercial / restricted weight provenance",
        ),
        ("deepcell", "Restricted DeepCell non-commercial provenance"),
        (
            "dynamicnuclearnet",
            "Restricted DynamicNuclearNet non-commercial dataset provenance",
        ),
        (
            "embedseg",
            "Restricted EmbedSeg dataset / license provenance",
        ),
        ("laminar", "Restricted Laminar-B dataset provenance"),
    ];
    for &(stem, label) in UNMISTAKABLE_RESTRICTED_STEMS {
        if contains_unmistakable_stem(&audit_spaced, stem)
            || contains_unmistakable_stem(&audit_token_stripped, stem)
            || audit_field_stripped.contains(stem)
        {
            reasons.push(format!("Blocked provenance/license match: {label}"));
        }
    }

    const FORBIDDEN_PREFIX_TOKENS: &[(&str, &str, bool)] = &[
        ("gpl", "GPL copyleft license", false),
        ("lgpl", "LGPL copyleft license", false),
        ("agpl", "AGPL copyleft license", false),
        ("cc by nc", "Non-Commercial (CC-BY-NC) license", true),
        (
            "cc by nc nd",
            "Non-Commercial NoDerivatives (CC-BY-NC-ND) license",
            true,
        ),
        ("cc by sa", "ShareAlike (CC-BY-SA) copyleft license", true),
        ("by nc", "Non-Commercial (BY-NC) license", false),
        ("by sa", "ShareAlike (BY-SA) copyleft license", false),
        (
            "neurips cellseg",
            "Restricted NeurIPS CellSeg challenge dataset provenance",
            true,
        ),
        ("mesmer", "Restricted DeepCell Mesmer provenance", true),
        ("cyto2", "Restricted Cellpose cyto2 weight provenance", true),
        ("cyto3", "Restricted Cellpose cyto3 weight provenance", true),
        ("cpsam", "Restricted Cellpose-SAM weight provenance", true),
        ("consep", "Restricted CoNSeP dataset provenance", true),
        ("cpm17", "Restricted CPM-17 dataset provenance", true),
        ("lizard", "Restricted Lizard dataset provenance", true),
        ("sharealike", "ShareAlike copyleft license", true),
        ("copyleft", "Copyleft license restriction", true),
    ];
    for &(tok, label, match_field_stripped) in FORBIDDEN_PREFIX_TOKENS {
        let tok_compact = strip_all_non_alnum(tok);
        let matched = contains_forbidden_prefix_token(&audit_spaced, tok)
            || contains_forbidden_prefix_token(&audit_token_stripped, &tok_compact)
            || (match_field_stripped && audit_field_stripped.contains(&tok_compact));
        if matched {
            reasons.push(format!("Blocked provenance/license match: {label}"));
        }
    }

    const FORBIDDEN_PHRASES: &[(&str, &str)] = &[
        ("gnu general public", "GNU General Public License"),
        (
            "gnu lesser general public",
            "GNU Lesser General Public License",
        ),
        (
            "gnu affero general public",
            "GNU Affero General Public License",
        ),
        ("non commercial", "Non-commercial restriction"),
        ("noncommercial", "Non-commercial restriction"),
        ("academic only", "Academic-only restriction"),
        ("research use only", "Research-use-only restriction"),
        (
            "commons clause",
            "Commons Clause non-permissive restriction",
        ),
        ("commonsclause", "Commons Clause non-permissive restriction"),
        ("all rights reserved", "All-rights-reserved restriction"),
    ];
    for &(phrase, label) in FORBIDDEN_PHRASES {
        let phrase_compact = strip_all_non_alnum(phrase);
        if contains_forbidden_phrase(&audit_spaced, phrase)
            || contains_forbidden_phrase(&audit_token_stripped, &phrase_compact)
            || audit_field_stripped.contains(&phrase_compact)
        {
            reasons.push(format!("Blocked provenance/license match: {label}"));
        }
    }

    ManifestValidationReport {
        valid: reasons.is_empty(),
        reasons,
    }
}

/// Mandatory pre-execution security & license gate: validates permissive SPDX allowlist,
/// rejects forbidden licenses/datasets, and verifies constant-time SHA-256 of the ONNX bytes.
pub fn verify_model_manifest_and_bytes(
    manifest: &OnnxModelManifest,
    model_bytes: &[u8],
) -> EngineResult<VerifiedModelDigest> {
    if model_bytes.is_empty() {
        return Err(EngineError::EmptyData(
            "ONNX model bytes cannot be empty".to_string(),
        ));
    }

    let report = validate_model_manifest(manifest);
    if !report.valid {
        return Err(EngineError::ForbiddenOperation(format!(
            "ONNX model '{}' failed license/provenance gate: {}",
            manifest.id,
            report.reasons.join("; ")
        )));
    }

    let Some(ref raw_sha) = manifest.expected_sha256 else {
        return Err(EngineError::ForbiddenOperation(format!(
            "ONNX model '{}' requires a pinned 64-character expected_sha256 digest before execution",
            manifest.id
        )));
    };
    let expected_lower = raw_sha.trim().to_ascii_lowercase();
    if !is_valid_sha256_hex(&expected_lower) {
        return Err(EngineError::ForbiddenOperation(format!(
            "ONNX model '{}' expected_sha256 must be a valid 64-character hex SHA-256 digest",
            manifest.id
        )));
    }
    let actual_lower = hash_bytes_sha256(model_bytes);
    if !constant_time_eq(actual_lower.as_bytes(), expected_lower.as_bytes()) {
        return Err(EngineError::InvalidInput(format!(
            "ONNX model '{}' SHA-256 verification failed (expected {expected_lower}, got {actual_lower})",
            manifest.id
        )));
    }

    Ok(VerifiedModelDigest {
        model_id: manifest.id.clone(),
        spdx_id: manifest.spdx_id.trim().to_string(),
        sha256: actual_lower,
        byte_len: model_bytes.len(),
    })
}

// ---------------------------------------------------------------------------
// 2. Pure-Rust StarDist 2D Post-Processor (Native + WASM 0-bit parity)
// ---------------------------------------------------------------------------

/// Configuration parameters for `decode_stardist_2d`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StarDist2DParams {
    #[serde(default = "default_prob_thresh")]
    pub prob_thresh: f32,
    #[serde(default = "default_nms_thresh")]
    pub nms_thresh: f32,
    #[serde(default = "default_min_area_px")]
    pub min_area_px: usize,
    #[serde(default = "default_max_instances")]
    pub max_instances: usize,
    #[serde(default = "default_grid_stride")]
    pub grid_y: usize,
    #[serde(default = "default_grid_stride")]
    pub grid_x: usize,
}

fn default_prob_thresh() -> f32 {
    0.5
}
fn default_nms_thresh() -> f32 {
    0.4
}
fn default_min_area_px() -> usize {
    4
}
fn default_max_instances() -> usize {
    10_000
}
fn default_grid_stride() -> usize {
    1
}

impl Default for StarDist2DParams {
    fn default() -> Self {
        Self {
            prob_thresh: default_prob_thresh(),
            nms_thresh: default_nms_thresh(),
            min_area_px: default_min_area_px(),
            max_instances: default_max_instances(),
            grid_y: default_grid_stride(),
            grid_x: default_grid_stride(),
        }
    }
}

/// Single decoded StarDist 2D star-convex instance.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StarDist2DInstance {
    pub id: u32,
    pub prob: f32,
    pub center_x: f64,
    pub center_y: f64,
    pub centroid_x: f64,
    pub centroid_y: f64,
    pub area_px: usize,
    /// Ordered `[x, y]` polygon vertices along `n_rays` equally spaced angles.
    pub polygon: Vec<[f64; 2]>,
}

/// Complete output of `decode_stardist_2d`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StarDist2DResult {
    pub width: usize,
    pub height: usize,
    pub n_rays: usize,
    /// Non-overlapping instance label mask (`0` = background, `1..=object_count`).
    pub labels: Vec<u32>,
    pub instances: Vec<StarDist2DInstance>,
    pub object_count: u32,
}

#[derive(Debug, Clone, Copy)]
struct Aabb2D {
    min_x: f64,
    min_y: f64,
    max_x: f64,
    max_y: f64,
}

impl Aabb2D {
    fn overlaps(&self, other: &Self) -> bool {
        self.min_x < other.max_x
            && other.min_x < self.max_x
            && self.min_y < other.max_y
            && other.min_y < self.max_y
    }
}

#[derive(Debug, Clone)]
struct StarCandidate {
    prob: f32,
    grid_y_idx: usize,
    grid_x_idx: usize,
    cx: f64,
    cy: f64,
    polygon: Vec<[f64; 2]>,
    tri_aabbs: Vec<Aabb2D>,
    aabb: Aabb2D,
    poly_area: f64,
}

fn polygon_signed_area(verts: &[[f64; 2]]) -> f64 {
    if verts.len() < 3 {
        return 0.0;
    }
    let mut sum = 0.0;
    for i in 0..verts.len() {
        let a = verts[i];
        let b = verts[(i + 1) % verts.len()];
        sum += a[0] * b[1] - b[0] * a[1];
    }
    0.5 * sum
}

fn tri_aabb(p0: [f64; 2], p1: [f64; 2], p2: [f64; 2]) -> Aabb2D {
    Aabb2D {
        min_x: p0[0].min(p1[0]).min(p2[0]),
        min_y: p0[1].min(p1[1]).min(p2[1]),
        max_x: p0[0].max(p1[0]).max(p2[0]),
        max_y: p0[1].max(p1[1]).max(p2[1]),
    }
}

/// Clip a convex polygon `subject` against the left half-plane of directed edge `edge_a -> edge_b`
/// (assumes counter-clockwise clip triangle orientation).
fn clip_polygon_half_plane(
    subject: &[[f64; 2]],
    edge_a: [f64; 2],
    edge_b: [f64; 2],
    out: &mut Vec<[f64; 2]>,
) {
    out.clear();
    if subject.is_empty() {
        return;
    }
    let ex = edge_b[0] - edge_a[0];
    let ey = edge_b[1] - edge_a[1];
    let side = |p: [f64; 2]| -> f64 { ex * (p[1] - edge_a[1]) - ey * (p[0] - edge_a[0]) };

    let mut prev = *subject.last().unwrap();
    let mut prev_s = side(prev);
    for &curr in subject {
        let curr_s = side(curr);
        let prev_in = prev_s >= -1e-12;
        let curr_in = curr_s >= -1e-12;

        if curr_in {
            if !prev_in {
                let denom = prev_s - curr_s;
                if denom.abs() > 1e-15 {
                    let t = (prev_s / denom).clamp(0.0, 1.0);
                    out.push([
                        prev[0] + t * (curr[0] - prev[0]),
                        prev[1] + t * (curr[1] - prev[1]),
                    ]);
                }
            }
            out.push(curr);
        } else if prev_in {
            let denom = prev_s - curr_s;
            if denom.abs() > 1e-15 {
                let t = (prev_s / denom).clamp(0.0, 1.0);
                out.push([
                    prev[0] + t * (curr[0] - prev[0]),
                    prev[1] + t * (curr[1] - prev[1]),
                ]);
            }
        }
        prev = curr;
        prev_s = curr_s;
    }
}

/// Exact intersection area of two counter-clockwise triangles via Sutherland–Hodgman clipping.
fn triangle_intersection_area(
    tri_a: [[f64; 2]; 3],
    tri_b: [[f64; 2]; 3],
    buf_a: &mut Vec<[f64; 2]>,
    buf_b: &mut Vec<[f64; 2]>,
) -> f64 {
    buf_a.clear();
    buf_a.extend_from_slice(&tri_a);
    for e in 0..3 {
        let ea = tri_b[e];
        let eb = tri_b[(e + 1) % 3];
        clip_polygon_half_plane(buf_a, ea, eb, buf_b);
        if buf_b.len() < 3 {
            return 0.0;
        }
        std::mem::swap(buf_a, buf_b);
    }
    polygon_signed_area(buf_a).abs()
}

/// Exact star-convex polygon IoU by decomposing each polygon into `N_rays` fan triangles
/// centered at `(cx, cy)` and summing pairwise triangle intersections with AABB pruning.
fn star_polygon_iou(a: &StarCandidate, b: &StarCandidate) -> f64 {
    if !a.aabb.overlaps(&b.aabb) || a.poly_area <= 1e-12 || b.poly_area <= 1e-12 {
        return 0.0;
    }
    let na = a.polygon.len();
    let nb = b.polygon.len();
    let ca = [a.cx, a.cy];
    let cb = [b.cx, b.cy];

    let mut inter = 0.0;
    let mut buf_a = Vec::with_capacity(8);
    let mut buf_b = Vec::with_capacity(8);

    for i in 0..na {
        let ta_bb = a.tri_aabbs[i];
        if !ta_bb.overlaps(&b.aabb) {
            continue;
        }
        let va0 = a.polygon[i];
        let va1 = a.polygon[(i + 1) % na];
        let tri_a = [ca, va0, va1];
        if polygon_signed_area(&tri_a) <= 1e-12 {
            continue;
        }
        for j in 0..nb {
            if !ta_bb.overlaps(&b.tri_aabbs[j]) {
                continue;
            }
            let vb0 = b.polygon[j];
            let vb1 = b.polygon[(j + 1) % nb];
            let tri_b = [cb, vb0, vb1];
            if polygon_signed_area(&tri_b) <= 1e-12 {
                continue;
            }
            inter += triangle_intersection_area(tri_a, tri_b, &mut buf_a, &mut buf_b);
        }
    }

    let union = a.poly_area + b.poly_area - inter;
    if union <= 1e-12 {
        0.0
    } else {
        (inter / union).clamp(0.0, 1.0)
    }
}

/// Standard even-odd ray-casting point-in-polygon test.
fn point_in_polygon(px: f64, py: f64, poly: &[[f64; 2]]) -> bool {
    let n = poly.len();
    if n < 3 {
        return false;
    }
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let xi = poly[i][0];
        let yi = poly[i][1];
        let xj = poly[j][0];
        let yj = poly[j][1];
        let crosses = (yi > py) != (yj > py);
        if crosses {
            let x_int = (xj - xi) * (py - yi) / (yj - yi) + xi;
            if px < x_int {
                inside = !inside;
            }
        }
        j = i;
    }
    inside
}

/// Decode StarDist 2D probability map `(H, W)` and radial distance map `(N_rays, H, W)`
/// into non-overlapping star-convex polygon instances via exact polygon-IoU NMS.
pub fn decode_stardist_2d(
    prob: &[f32],
    dist: &[f32],
    height: usize,
    width: usize,
    n_rays: usize,
    params: &StarDist2DParams,
) -> EngineResult<StarDist2DResult> {
    if height == 0 || width == 0 {
        return Err(EngineError::InvalidInput(
            "StarDist 2D height and width must be > 0".to_string(),
        ));
    }
    if n_rays < 3 {
        return Err(EngineError::InvalidInput(format!(
            "StarDist 2D requires n_rays >= 3, got {n_rays}"
        )));
    }
    if !params.prob_thresh.is_finite() || !(0.0..=1.0).contains(&params.prob_thresh) {
        return Err(EngineError::InvalidInput(format!(
            "prob_thresh must be finite in [0, 1], got {}",
            params.prob_thresh
        )));
    }
    if !params.nms_thresh.is_finite() || !(0.0..=1.0).contains(&params.nms_thresh) {
        return Err(EngineError::InvalidInput(format!(
            "nms_thresh must be finite in [0, 1], got {}",
            params.nms_thresh
        )));
    }
    if params.grid_y == 0 || params.grid_x == 0 {
        return Err(EngineError::InvalidInput(
            "grid_y and grid_x must be >= 1".to_string(),
        ));
    }

    let hw = height
        .checked_mul(width)
        .ok_or_else(|| EngineError::InvalidInput("StarDist 2D grid size overflow".to_string()))?;
    if prob.len() != hw {
        return Err(EngineError::DimensionMismatch {
            expected: format!("{height}x{width} ({hw})"),
            actual: prob.len().to_string(),
        });
    }
    let expected_dist = n_rays.checked_mul(hw).ok_or_else(|| {
        EngineError::InvalidInput("StarDist 2D distance map size overflow".to_string())
    })?;
    if dist.len() != expected_dist {
        return Err(EngineError::DimensionMismatch {
            expected: format!("{n_rays}x{height}x{width} ({expected_dist})"),
            actual: dist.len().to_string(),
        });
    }

    let out_height = height.checked_mul(params.grid_y).ok_or_else(|| {
        EngineError::InvalidInput("StarDist 2D output height overflow".to_string())
    })?;
    let out_width = width.checked_mul(params.grid_x).ok_or_else(|| {
        EngineError::InvalidInput("StarDist 2D output width overflow".to_string())
    })?;
    let out_hw = out_height
        .checked_mul(out_width)
        .ok_or_else(|| EngineError::InvalidInput("StarDist 2D output size overflow".to_string()))?;
    if out_hw > MAX_ONNX_TARGET_PIXELS {
        return Err(EngineError::InvalidInput(format!(
            "StarDist 2D output pixel count {out_height}x{out_width} ({out_hw}) exceeds maximum {MAX_ONNX_TARGET_PIXELS}"
        )));
    }

    // Precompute ray unit vectors deterministically via `libm`.
    let mut cos_rays = Vec::with_capacity(n_rays);
    let mut sin_rays = Vec::with_capacity(n_rays);
    let step = (2.0 * std::f64::consts::PI) / (n_rays as f64);
    for k in 0..n_rays {
        let theta = (k as f64) * step;
        cos_rays.push(libm::cos(theta));
        sin_rays.push(libm::sin(theta));
    }

    let mut candidates = Vec::new();
    for y in 0..height {
        let row_off = y * width;
        let cy = (y * params.grid_y) as f64;
        for x in 0..width {
            let p = prob[row_off + x];
            if !p.is_finite() || p < params.prob_thresh {
                continue;
            }
            let cx = (x * params.grid_x) as f64;
            let mut polygon = Vec::with_capacity(n_rays);
            let mut min_x = cx;
            let mut min_y = cy;
            let mut max_x = cx;
            let mut max_y = cy;

            for k in 0..n_rays {
                let raw_r = dist[k * hw + row_off + x];
                let r = if raw_r.is_finite() && raw_r > 0.0 {
                    f64::from(raw_r)
                } else {
                    0.0
                };
                let vx = cx + r * cos_rays[k];
                let vy = cy + r * sin_rays[k];
                min_x = min_x.min(vx);
                min_y = min_y.min(vy);
                max_x = max_x.max(vx);
                max_y = max_y.max(vy);
                polygon.push([vx, vy]);
            }

            let poly_area = polygon_signed_area(&polygon).abs();
            // Pre-filter degenerate and sub-min_area_px polygons BEFORE sorting/NMS so tiny noise
            // spikes never suppress valid neighbors, consume max_instances slots, or steal pixels.
            if params.min_area_px > 0 {
                if poly_area <= 1e-12 {
                    continue;
                }
                let x_lo = libm::floor(min_x) as isize;
                let x_hi = libm::ceil(max_x) as isize;
                let y_lo = libm::floor(min_y) as isize;
                let y_hi = libm::ceil(max_y) as isize;
                let max_x_i = (out_width as isize) - 1;
                let max_y_i = (out_height as isize) - 1;
                if x_hi < 0 || y_hi < 0 || x_lo > max_x_i || y_lo > max_y_i {
                    continue;
                }
                let xs = x_lo.clamp(0, max_x_i) as usize;
                let xe = x_hi.clamp(0, max_x_i) as usize;
                let ys = y_lo.clamp(0, max_y_i) as usize;
                let ye = y_hi.clamp(0, max_y_i) as usize;
                let aabb_px = (xe - xs + 1).saturating_mul(ye - ys + 1);
                if aabb_px < params.min_area_px {
                    continue;
                }
                if poly_area < (params.min_area_px as f64) {
                    let mut perim = 0.0;
                    for k in 0..n_rays {
                        let a = polygon[k];
                        let b = polygon[(k + 1) % n_rays];
                        perim += libm::hypot(b[0] - a[0], b[1] - a[1]);
                    }
                    if poly_area + 0.5 * perim + 1.0 < (params.min_area_px as f64) {
                        continue;
                    }
                    // Borderline small candidate: verify exact standalone rasterized pixel count.
                    let mut exact_px = 0usize;
                    for py in ys..=ye {
                        let fy = py as f64;
                        for px in xs..=xe {
                            if point_in_polygon(px as f64, fy, &polygon) {
                                exact_px += 1;
                            }
                        }
                    }
                    if exact_px == 0 {
                        exact_px = 1; // center fallback pixel
                    }
                    if exact_px < params.min_area_px {
                        continue;
                    }
                }
            }

            let mut tri_aabbs = Vec::with_capacity(n_rays);
            let center = [cx, cy];
            for k in 0..n_rays {
                tri_aabbs.push(tri_aabb(center, polygon[k], polygon[(k + 1) % n_rays]));
            }

            candidates.push(StarCandidate {
                prob: p,
                grid_y_idx: y,
                grid_x_idx: x,
                cx,
                cy,
                polygon,
                tri_aabbs,
                aabb: Aabb2D {
                    min_x,
                    min_y,
                    max_x,
                    max_y,
                },
                poly_area,
            });
        }
    }

    // Deterministic sort: highest probability first, tie-broken by (y, x).
    candidates.sort_by(|a, b| {
        b.prob
            .total_cmp(&a.prob)
            .then_with(|| a.grid_y_idx.cmp(&b.grid_y_idx))
            .then_with(|| a.grid_x_idx.cmp(&b.grid_x_idx))
    });

    // Exact polygon-IoU NMS.
    let mut kept: Vec<StarCandidate> = Vec::new();
    for cand in candidates {
        if kept.len() >= params.max_instances {
            break;
        }
        let mut suppressed = false;
        for existing in &kept {
            if star_polygon_iou(&cand, existing) > f64::from(params.nms_thresh) {
                suppressed = true;
                break;
            }
        }
        if !suppressed {
            kept.push(cand);
        }
    }

    // Rasterize accepted polygons in decreasing probability order without overwriting
    // pixels already claimed by a higher-probability instance.
    let mut labels = vec![0u32; out_hw];
    let mut provisional_stats: Vec<(usize, f64, f64)> = vec![(0, 0.0, 0.0); kept.len()];

    for (idx, cand) in kept.iter().enumerate() {
        let provisional_id = (idx + 1) as u32;
        let x_start =
            (libm::floor(cand.aabb.min_x) as isize).clamp(0, (out_width as isize) - 1) as usize;
        let x_end =
            (libm::ceil(cand.aabb.max_x) as isize).clamp(0, (out_width as isize) - 1) as usize;
        let y_start =
            (libm::floor(cand.aabb.min_y) as isize).clamp(0, (out_height as isize) - 1) as usize;
        let y_end =
            (libm::ceil(cand.aabb.max_y) as isize).clamp(0, (out_height as isize) - 1) as usize;

        let mut area = 0usize;
        let mut sum_x = 0.0;
        let mut sum_y = 0.0;

        for py in y_start..=y_end {
            let row = py * out_width;
            let fy = py as f64;
            for px in x_start..=x_end {
                let offset = row + px;
                if labels[offset] != 0 {
                    continue;
                }
                let fx = px as f64;
                if point_in_polygon(fx, fy, &cand.polygon) {
                    labels[offset] = provisional_id;
                    area += 1;
                    sum_x += fx;
                    sum_y += fy;
                }
            }
        }

        // Guarantee center pixel is painted if unclaimed and polygon has positive area.
        if area == 0 && cand.poly_area > 0.0 {
            let cy_px =
                (libm::round(cand.cy) as isize).clamp(0, (out_height as isize) - 1) as usize;
            let cx_px = (libm::round(cand.cx) as isize).clamp(0, (out_width as isize) - 1) as usize;
            let offset = cy_px * out_width + cx_px;
            if labels[offset] == 0 {
                labels[offset] = provisional_id;
                area = 1;
                sum_x = cx_px as f64;
                sum_y = cy_px as f64;
            }
        }

        provisional_stats[idx] = (area, sum_x, sum_y);
    }

    // Filter by min_area_px and compact IDs cleanly to 1..=object_count.
    let mut remap = vec![0u32; kept.len() + 1];
    let mut instances = Vec::new();
    let mut next_id = 1u32;

    for (idx, cand) in kept.into_iter().enumerate() {
        let (area, sum_x, sum_y) = provisional_stats[idx];
        if area < params.min_area_px || area == 0 {
            continue;
        }
        let final_id = next_id;
        next_id = next_id.saturating_add(1);
        remap[idx + 1] = final_id;
        instances.push(StarDist2DInstance {
            id: final_id,
            prob: cand.prob,
            center_x: cand.cx,
            center_y: cand.cy,
            centroid_x: sum_x / (area as f64),
            centroid_y: sum_y / (area as f64),
            area_px: area,
            polygon: cand.polygon,
        });
    }

    for px in &mut labels {
        let old = *px as usize;
        if old < remap.len() {
            *px = remap[old];
        } else {
            *px = 0;
        }
    }

    let object_count = instances.len() as u32;
    Ok(StarDist2DResult {
        width: out_width,
        height: out_height,
        n_rays,
        labels,
        instances,
        object_count,
    })
}

// ---------------------------------------------------------------------------
// 3. Pure-Rust micro-SAM Mask Post-Processor (Native + WASM 0-bit parity)
// ---------------------------------------------------------------------------

/// Positive or negative click prompt in target image coordinates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MicroSamPointPrompt {
    pub x: f64,
    pub y: f64,
    pub positive: bool,
}

/// Axis-aligned box prompt `[x0, y0, x1, y1]` in target image coordinates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MicroSamBoxPrompt {
    pub x0: f64,
    pub y0: f64,
    pub x1: f64,
    pub y1: f64,
}

/// Configuration parameters for `decode_microsam_mask`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MicroSamParams {
    #[serde(default)]
    pub mask_threshold: f32,
    #[serde(default = "default_positive_radius")]
    pub positive_prompt_radius_px: f64,
    #[serde(default = "default_negative_radius")]
    pub negative_suppression_radius_px: f64,
    #[serde(default = "default_true")]
    pub clip_to_box: bool,
    #[serde(default = "default_microsam_min_area")]
    pub min_area_px: usize,
    #[serde(default = "default_true")]
    pub select_prompted_components: bool,
    #[serde(default)]
    pub points: Vec<MicroSamPointPrompt>,
    #[serde(default)]
    pub box_prompt: Option<MicroSamBoxPrompt>,
}

fn default_positive_radius() -> f64 {
    4.0
}
fn default_negative_radius() -> f64 {
    2.5
}
fn default_true() -> bool {
    true
}
fn default_microsam_min_area() -> usize {
    1
}

impl Default for MicroSamParams {
    fn default() -> Self {
        Self {
            mask_threshold: 0.0,
            positive_prompt_radius_px: default_positive_radius(),
            negative_suppression_radius_px: default_negative_radius(),
            clip_to_box: true,
            min_area_px: default_microsam_min_area(),
            select_prompted_components: true,
            points: Vec::new(),
            box_prompt: None,
        }
    }
}

/// Clean binary + instance-labeled mask output of `decode_microsam_mask`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MicroSamMaskResult {
    pub width: usize,
    pub height: usize,
    /// Binary mask (`0` = background, `1` = foreground).
    pub mask: Vec<u8>,
    /// Connected-component instance labels (`0` = background, `1..=object_count`).
    pub labels: Vec<u32>,
    pub object_count: u32,
    pub area_px: usize,
    pub centroid_x: f64,
    pub centroid_y: f64,
    /// `[min_x, min_y, max_x_excl, max_y_excl]` when `area_px > 0`.
    pub bbox: Option<[usize; 4]>,
    pub iou_confidence: f32,
}

fn bilinear_upsample_logits(
    logits: &[f32],
    src_h: usize,
    src_w: usize,
    dst_h: usize,
    dst_w: usize,
) -> Vec<f32> {
    if src_h == dst_h && src_w == dst_w {
        return logits
            .iter()
            .map(|&v| if v.is_finite() { v } else { f32::NEG_INFINITY })
            .collect();
    }

    let mut out = vec![0.0f32; dst_h * dst_w];
    let scale_y = (src_h as f64) / (dst_h as f64);
    let scale_x = (src_w as f64) / (dst_w as f64);
    let max_sy = (src_h - 1) as f64;
    let max_sx = (src_w - 1) as f64;

    let sample = |y: usize, x: usize| -> f64 {
        let v = logits[y * src_w + x];
        if v.is_finite() {
            f64::from(v)
        } else {
            -1e6
        }
    };

    for dy in 0..dst_h {
        let sy = (((dy as f64) + 0.5) * scale_y - 0.5).clamp(0.0, max_sy);
        let y0 = libm::floor(sy) as usize;
        let y1 = (y0 + 1).min(src_h - 1);
        let wy = sy - (y0 as f64);
        let row_out = dy * dst_w;

        for dx in 0..dst_w {
            let sx = (((dx as f64) + 0.5) * scale_x - 0.5).clamp(0.0, max_sx);
            let x0 = libm::floor(sx) as usize;
            let x1 = (x0 + 1).min(src_w - 1);
            let wx = sx - (x0 as f64);

            let v00 = sample(y0, x0);
            let v01 = sample(y0, x1);
            let v10 = sample(y1, x0);
            let v11 = sample(y1, x1);

            let top = v00 * (1.0 - wx) + v01 * wx;
            let bot = v10 * (1.0 - wx) + v11 * wx;
            out[row_out + dx] = (top * (1.0 - wy) + bot * wy) as f32;
        }
    }
    out
}

/// Decode micro-SAM mask logits via bilinear upsampling, positive/negative point & box prompts,
/// thresholding, and deterministic connected-component selection.
pub fn decode_microsam_mask(
    logits: &[f32],
    logit_height: usize,
    logit_width: usize,
    target_height: usize,
    target_width: usize,
    predicted_iou: Option<f32>,
    params: &MicroSamParams,
) -> EngineResult<MicroSamMaskResult> {
    if logit_height == 0 || logit_width == 0 || target_height == 0 || target_width == 0 {
        return Err(EngineError::InvalidInput(
            "micro-SAM logit and target dimensions must be > 0".to_string(),
        ));
    }
    if !params.mask_threshold.is_finite() {
        return Err(EngineError::InvalidInput(
            "mask_threshold must be finite".to_string(),
        ));
    }
    if !params.positive_prompt_radius_px.is_finite() || params.positive_prompt_radius_px < 0.0 {
        return Err(EngineError::InvalidInput(format!(
            "positive_prompt_radius_px must be finite and >= 0, got {}",
            params.positive_prompt_radius_px
        )));
    }
    if !params.negative_suppression_radius_px.is_finite()
        || params.negative_suppression_radius_px < 0.0
    {
        return Err(EngineError::InvalidInput(format!(
            "negative_suppression_radius_px must be finite and >= 0, got {}",
            params.negative_suppression_radius_px
        )));
    }
    if let Some(ref b) = params.box_prompt {
        if !b.x0.is_finite() || !b.y0.is_finite() || !b.x1.is_finite() || !b.y1.is_finite() {
            return Err(EngineError::InvalidInput(
                "micro-SAM box_prompt coordinates must all be finite".to_string(),
            ));
        }
    }
    let expected_logits = logit_height.checked_mul(logit_width).ok_or_else(|| {
        EngineError::InvalidInput("micro-SAM logit dimension overflow".to_string())
    })?;
    if logits.len() != expected_logits {
        return Err(EngineError::DimensionMismatch {
            expected: format!("{logit_height}x{logit_width} ({expected_logits})"),
            actual: logits.len().to_string(),
        });
    }
    let target_hw = target_height.checked_mul(target_width).ok_or_else(|| {
        EngineError::InvalidInput("micro-SAM target dimension overflow".to_string())
    })?;
    if target_hw > MAX_ONNX_TARGET_PIXELS {
        return Err(EngineError::InvalidInput(format!(
            "micro-SAM target pixel count {target_height}x{target_width} ({target_hw}) exceeds maximum {MAX_ONNX_TARGET_PIXELS}"
        )));
    }

    let upsampled = bilinear_upsample_logits(
        logits,
        logit_height,
        logit_width,
        target_height,
        target_width,
    );

    // Optional box bounds normalized to (min_x, min_y, max_x, max_y).
    let box_bounds = params.box_prompt.as_ref().map(|b| {
        (
            b.x0.min(b.x1),
            b.y0.min(b.y1),
            b.x0.max(b.x1),
            b.y0.max(b.y1),
        )
    });

    let pos_points: Vec<&MicroSamPointPrompt> = params
        .points
        .iter()
        .filter(|p| p.positive && p.x.is_finite() && p.y.is_finite())
        .collect();
    let neg_points: Vec<&MicroSamPointPrompt> = params
        .points
        .iter()
        .filter(|p| !p.positive && p.x.is_finite() && p.y.is_finite())
        .collect();
    let neg_r2 = params.negative_suppression_radius_px.max(0.0).powi(2);

    // Threshold + box clip + negative-point local carving.
    let mut initial = vec![0u8; target_hw];
    for y in 0..target_height {
        let fy = y as f64;
        let row = y * target_width;
        for x in 0..target_width {
            let fx = x as f64;
            if upsampled[row + x] <= params.mask_threshold {
                continue;
            }
            if params.clip_to_box {
                if let Some((bx0, by0, bx1, by1)) = box_bounds {
                    if fx < bx0 || fx > bx1 || fy < by0 || fy > by1 {
                        continue;
                    }
                }
            }
            let suppressed_by_neg = neg_points.iter().any(|np| {
                let dx = fx - np.x;
                let dy = fy - np.y;
                dx * dx + dy * dy <= neg_r2
            });
            if !suppressed_by_neg {
                initial[row + x] = 1;
            }
        }
    }

    // 4-connected component labeling via deterministic BFS.
    let mut comp_labels = vec![0u32; target_hw];
    let mut comp_areas: Vec<usize> = vec![0]; // 1-indexed
    let mut comp_has_pos: Vec<bool> = vec![false];
    let mut comp_has_neg: Vec<bool> = vec![false];
    let mut comp_min_pos_d2: Vec<f64> = vec![f64::INFINITY];
    let mut queue = VecDeque::new();
    let mut current_comp = 0u32;

    for y in 0..target_height {
        for x in 0..target_width {
            let start_idx = y * target_width + x;
            if initial[start_idx] == 0 || comp_labels[start_idx] != 0 {
                continue;
            }
            current_comp += 1;
            comp_labels[start_idx] = current_comp;
            queue.push_back((y, x));

            let mut area = 0usize;
            let mut min_pos_d2 = f64::INFINITY;
            let mut has_pos = false;
            let mut has_neg = false;
            let pos_r2 = params.positive_prompt_radius_px.max(0.0).powi(2);

            while let Some((cy, cx)) = queue.pop_front() {
                area += 1;
                let fx = cx as f64;
                let fy = cy as f64;
                for pp in &pos_points {
                    let dx = fx - pp.x;
                    let dy = fy - pp.y;
                    let d2 = dx * dx + dy * dy;
                    if d2 < min_pos_d2 {
                        min_pos_d2 = d2;
                    }
                    if d2 <= pos_r2 {
                        has_pos = true;
                    }
                }
                for np in &neg_points {
                    let dx = fx - np.x;
                    let dy = fy - np.y;
                    // Check slightly outside the carved negative radius to detect components
                    // whose body was clicked as negative.
                    let check_r = params.negative_suppression_radius_px.max(0.0) + 1.5;
                    if dx * dx + dy * dy <= check_r * check_r {
                        has_neg = true;
                    }
                }

                let neighbors = [
                    (cy.wrapping_sub(1), cx, cy > 0),
                    (cy + 1, cx, cy + 1 < target_height),
                    (cy, cx.wrapping_sub(1), cx > 0),
                    (cy, cx + 1, cx + 1 < target_width),
                ];
                for (ny, nx, ok) in neighbors {
                    if !ok {
                        continue;
                    }
                    let nidx = ny * target_width + nx;
                    if initial[nidx] != 0 && comp_labels[nidx] == 0 {
                        comp_labels[nidx] = current_comp;
                        queue.push_back((ny, nx));
                    }
                }
            }

            comp_areas.push(area);
            comp_has_pos.push(has_pos);
            comp_has_neg.push(has_neg);
            comp_min_pos_d2.push(min_pos_d2);
        }
    }

    // Decide which components to keep.
    let num_comps = current_comp as usize;
    let mut keep_comp = vec![false; num_comps + 1];

    if params.select_prompted_components && !pos_points.is_empty() {
        let mut any_hit = false;
        for c in 1..=num_comps {
            if comp_areas[c] >= params.min_area_px && comp_has_pos[c] {
                keep_comp[c] = true;
                any_hit = true;
            }
        }
        // If no component overlapped within `positive_prompt_radius_px`, pick closest
        // component within 2x radius (as long as it wasn't explicitly marked negative).
        if !any_hit {
            let fallback_r2 = (params.positive_prompt_radius_px.max(1.0) * 2.0).powi(2);
            let mut best_c = 0usize;
            let mut best_d2 = fallback_r2;
            for c in 1..=num_comps {
                if comp_areas[c] >= params.min_area_px
                    && !comp_has_neg[c]
                    && comp_min_pos_d2[c] <= best_d2
                {
                    best_d2 = comp_min_pos_d2[c];
                    best_c = c;
                }
            }
            if best_c > 0 {
                keep_comp[best_c] = true;
            }
        }
    } else {
        for c in 1..=num_comps {
            if comp_areas[c] < params.min_area_px {
                continue;
            }
            if !neg_points.is_empty() && comp_has_neg[c] && !comp_has_pos[c] {
                continue;
            }
            keep_comp[c] = true;
        }
    }

    // Compact kept component labels to 1..=K and gather summary statistics.
    let mut remap = vec![0u32; num_comps + 1];
    let mut next_id = 1u32;
    for c in 1..=num_comps {
        if keep_comp[c] {
            remap[c] = next_id;
            next_id += 1;
        }
    }
    let object_count = next_id - 1;

    let mut mask = vec![0u8; target_hw];
    let mut labels = vec![0u32; target_hw];
    let mut area_px = 0usize;
    let mut sum_x = 0.0;
    let mut sum_y = 0.0;
    let mut sum_prob = 0.0;
    let mut min_x = target_width;
    let mut min_y = target_height;
    let mut max_x = 0usize;
    let mut max_y = 0usize;

    for y in 0..target_height {
        let row = y * target_width;
        for x in 0..target_width {
            let idx = row + x;
            let new_id = remap[comp_labels[idx] as usize];
            if new_id != 0 {
                labels[idx] = new_id;
                mask[idx] = 1;
                area_px += 1;
                sum_x += x as f64;
                sum_y += y as f64;
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x + 1);
                max_y = max_y.max(y + 1);
                let delta = f64::from(upsampled[idx] - params.mask_threshold).clamp(-40.0, 40.0);
                sum_prob += 1.0 / (1.0 + libm::exp(-delta));
            }
        }
    }

    let (centroid_x, centroid_y, bbox, iou_confidence) = if area_px > 0 {
        let mean_prob = (sum_prob / (area_px as f64)).clamp(0.0, 1.0) as f32;
        let conf = match predicted_iou {
            Some(p) if p.is_finite() => p.clamp(0.0, 1.0),
            _ => mean_prob,
        };
        (
            sum_x / (area_px as f64),
            sum_y / (area_px as f64),
            Some([min_x, min_y, max_x, max_y]),
            conf,
        )
    } else {
        (0.0, 0.0, None, 0.0)
    };

    Ok(MicroSamMaskResult {
        width: target_width,
        height: target_height,
        mask,
        labels,
        object_count,
        area_px,
        centroid_x,
        centroid_y,
        bbox,
        iou_confidence,
    })
}

// ---------------------------------------------------------------------------
// 4. Overlap-Tile Inference Coordinator (Native + WASM 0-bit parity)
// ---------------------------------------------------------------------------

/// Specification for one overlapping tile and its disjoint stitched core region.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OverlapTileSpec {
    pub tile_index: usize,
    pub row: usize,
    pub col: usize,
    pub y0: usize,
    pub x0: usize,
    pub height: usize,
    pub width: usize,
    pub core_y0: usize,
    pub core_x0: usize,
    pub core_y1: usize,
    pub core_x1: usize,
}

/// Per-tile instance segmentation label map paired with its `OverlapTileSpec`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TileInstanceLabels {
    pub tile: OverlapTileSpec,
    pub labels: Vec<u32>,
}

/// Full-resolution stitched instance label map produced by `stitch_tile_instances`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StitchedInstancesResult {
    pub height: usize,
    pub width: usize,
    pub labels: Vec<u32>,
    pub object_count: u32,
    pub merged_pair_count: usize,
}

fn plan_axis_intervals(length: usize, tile_size: usize, overlap: usize) -> Vec<(usize, usize)> {
    if length <= tile_size {
        return vec![(0, length)];
    }
    let step = tile_size - overlap;
    let mut intervals = Vec::new();
    let mut start = 0usize;
    loop {
        let end = (start + tile_size).min(length);
        let adj_start = if end == length {
            length.saturating_sub(tile_size)
        } else {
            start
        };
        if intervals
            .last()
            .is_none_or(|&(ps, pe)| ps != adj_start || pe != end)
        {
            intervals.push((adj_start, end));
        }
        if end == length {
            break;
        }
        start = start.saturating_add(step);
    }
    intervals
}

fn axis_core_bounds(intervals: &[(usize, usize)], length: usize) -> Vec<(usize, usize)> {
    let n = intervals.len();
    let mut cores = Vec::with_capacity(n);
    for i in 0..n {
        let c0 = if i == 0 {
            0
        } else {
            let prev_end = intervals[i - 1].1;
            let cur_start = intervals[i].0;
            (cur_start + prev_end) / 2
        };
        let c1 = if i + 1 == n {
            length
        } else {
            let cur_end = intervals[i].1;
            let next_start = intervals[i + 1].0;
            (next_start + cur_end) / 2
        };
        cores.push((c0, c1));
    }
    cores
}

/// Deterministically plan overlapping tiles covering `(image_height, image_width)` with
/// disjoint core partitions for seamless instance-ID stitching.
pub fn plan_overlap_tiles(
    image_height: usize,
    image_width: usize,
    tile_size: usize,
    overlap: usize,
) -> EngineResult<Vec<OverlapTileSpec>> {
    if image_height == 0 || image_width == 0 {
        return Err(EngineError::InvalidInput(
            "image_height and image_width must be > 0".to_string(),
        ));
    }
    if tile_size == 0 {
        return Err(EngineError::InvalidInput(
            "tile_size must be > 0".to_string(),
        ));
    }
    if overlap >= tile_size {
        return Err(EngineError::InvalidInput(format!(
            "overlap ({overlap}) must be strictly less than tile_size ({tile_size})"
        )));
    }

    let y_intervals = plan_axis_intervals(image_height, tile_size, overlap);
    let x_intervals = plan_axis_intervals(image_width, tile_size, overlap);
    let y_cores = axis_core_bounds(&y_intervals, image_height);
    let x_cores = axis_core_bounds(&x_intervals, image_width);

    let mut specs = Vec::with_capacity(y_intervals.len() * x_intervals.len());
    let mut tile_index = 0usize;
    for (row, (&(y0, y1), &(core_y0, core_y1))) in y_intervals.iter().zip(&y_cores).enumerate() {
        for (col, (&(x0, x1), &(core_x0, core_x1))) in x_intervals.iter().zip(&x_cores).enumerate()
        {
            specs.push(OverlapTileSpec {
                tile_index,
                row,
                col,
                y0,
                x0,
                height: y1 - y0,
                width: x1 - x0,
                core_y0,
                core_x0,
                core_y1,
                core_x1,
            });
            tile_index += 1;
        }
    }
    Ok(specs)
}

struct DisjointSet {
    parent: Vec<usize>,
}

impl DisjointSet {
    fn new(len: usize) -> Self {
        Self {
            parent: (0..len).collect(),
        }
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            let p = self.parent[x];
            self.parent[x] = self.parent[p];
            x = p;
        }
        x
    }

    fn union(&mut self, a: usize, b: usize) -> bool {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            return false;
        }
        if ra < rb {
            self.parent[rb] = ra;
        } else {
            self.parent[ra] = rb;
        }
        true
    }
}

/// Stitch overlapping per-tile instance label maps into a single full-image instance mask
/// by matching instances across overlap zones via IoU and unifying their global IDs.
pub fn stitch_tile_instances(
    image_height: usize,
    image_width: usize,
    tiles: &[TileInstanceLabels],
    iou_match_thresh: f64,
) -> EngineResult<StitchedInstancesResult> {
    if image_height == 0 || image_width == 0 {
        return Err(EngineError::InvalidInput(
            "image_height and image_width must be > 0".to_string(),
        ));
    }
    if !iou_match_thresh.is_finite() || iou_match_thresh <= 0.0 || iou_match_thresh > 1.0 {
        return Err(EngineError::InvalidInput(format!(
            "iou_match_thresh must be finite in (0, 1], got {iou_match_thresh}"
        )));
    }
    let full_hw = image_height.checked_mul(image_width).ok_or_else(|| {
        EngineError::InvalidInput("Full stitched image size overflow".to_string())
    })?;
    if full_hw > MAX_ONNX_TARGET_PIXELS {
        return Err(EngineError::InvalidInput(format!(
            "Full stitched image pixel count {image_height}x{image_width} ({full_hw}) exceeds maximum {MAX_ONNX_TARGET_PIXELS}"
        )));
    }

    // Validate all tile bounds, assign provisional global IDs to each (tile_idx, local_label),
    // and collect per-instance border-clipping and core-membership statistics so cells crossing
    // tile seams merge cleanly and complete across unclaimed seam pixels without guillotining.
    let mut local_to_global: Vec<BTreeMap<u32, usize>> = Vec::with_capacity(tiles.len());
    let mut next_gid = 1usize; // 0 reserved for background
    let mut gid_tile_local: Vec<(usize, u32)> = vec![(0, 0)];
    let mut gid_full_area: Vec<usize> = vec![0];
    let mut gid_core_area: Vec<usize> = vec![0];
    let mut gid_touches_interior_border: Vec<bool> = vec![false];
    let mut gid_min_interior_margin: Vec<usize> = vec![usize::MAX];

    for (tile_idx, t) in tiles.iter().enumerate() {
        let spec = &t.tile;
        let expected_len = spec
            .height
            .checked_mul(spec.width)
            .ok_or_else(|| EngineError::InvalidInput("Tile dimension overflow".to_string()))?;
        if t.labels.len() != expected_len {
            return Err(EngineError::DimensionMismatch {
                expected: format!("{}x{} ({expected_len})", spec.height, spec.width),
                actual: t.labels.len().to_string(),
            });
        }
        let y1 = spec
            .y0
            .checked_add(spec.height)
            .ok_or_else(|| EngineError::InvalidInput("Tile y1 overflow".to_string()))?;
        let x1 = spec
            .x0
            .checked_add(spec.width)
            .ok_or_else(|| EngineError::InvalidInput("Tile x1 overflow".to_string()))?;
        if y1 > image_height || x1 > image_width {
            return Err(EngineError::InvalidInput(format!(
                "Tile {} bounds ({}..{}, {}..{}) exceed image {}x{}",
                spec.tile_index, spec.y0, y1, spec.x0, x1, image_height, image_width
            )));
        }
        if spec.core_y0 < spec.y0
            || spec.core_y1 > y1
            || spec.core_x0 < spec.x0
            || spec.core_x1 > x1
            || spec.core_y0 > spec.core_y1
            || spec.core_x0 > spec.core_x1
        {
            return Err(EngineError::InvalidInput(format!(
                "Tile {} core bounds fall outside tile extent",
                spec.tile_index
            )));
        }

        let has_top_int = spec.y0 > 0;
        let has_bot_int = y1 < image_height;
        let has_left_int = spec.x0 > 0;
        let has_right_int = x1 < image_width;

        let mut map = BTreeMap::new();
        for ly in 0..spec.height {
            let gy = spec.y0 + ly;
            let row = ly * spec.width;
            let in_core_y = gy >= spec.core_y0 && gy < spec.core_y1;
            for lx in 0..spec.width {
                let lbl = t.labels[row + lx];
                if lbl == 0 {
                    continue;
                }
                let gid = *map.entry(lbl).or_insert_with(|| {
                    let g = next_gid;
                    next_gid += 1;
                    gid_tile_local.push((tile_idx, lbl));
                    gid_full_area.push(0);
                    gid_core_area.push(0);
                    gid_touches_interior_border.push(false);
                    gid_min_interior_margin.push(usize::MAX);
                    g
                });
                let gx = spec.x0 + lx;
                gid_full_area[gid] += 1;
                if in_core_y && gx >= spec.core_x0 && gx < spec.core_x1 {
                    gid_core_area[gid] += 1;
                }
                if (has_top_int && ly == 0)
                    || (has_bot_int && ly + 1 == spec.height)
                    || (has_left_int && lx == 0)
                    || (has_right_int && lx + 1 == spec.width)
                {
                    gid_touches_interior_border[gid] = true;
                }
                let mut m = gid_min_interior_margin[gid];
                if has_top_int {
                    m = m.min(ly);
                }
                if has_bot_int {
                    m = m.min(spec.height - 1 - ly);
                }
                if has_left_int {
                    m = m.min(lx);
                }
                if has_right_int {
                    m = m.min(spec.width - 1 - lx);
                }
                gid_min_interior_margin[gid] = m;
            }
        }
        local_to_global.push(map);
    }

    let mut dsu = DisjointSet::new(next_gid);
    let mut merged_pair_count = 0usize;

    // Pairwise overlap matching across all overlapping tiles (IoU + border-clipped containment).
    for i in 0..tiles.len() {
        let ti = &tiles[i];
        let si = &ti.tile;
        let yi1 = si.y0 + si.height;
        let xi1 = si.x0 + si.width;

        for j in (i + 1)..tiles.len() {
            let tj = &tiles[j];
            let sj = &tj.tile;
            let yj1 = sj.y0 + sj.height;
            let xj1 = sj.x0 + sj.width;

            let oy0 = si.y0.max(sj.y0);
            let oy1 = yi1.min(yj1);
            let ox0 = si.x0.max(sj.x0);
            let ox1 = xi1.min(xj1);
            if oy0 >= oy1 || ox0 >= ox1 {
                continue;
            }

            let mut area_a: BTreeMap<usize, usize> = BTreeMap::new();
            let mut area_b: BTreeMap<usize, usize> = BTreeMap::new();
            let mut inter: BTreeMap<(usize, usize), usize> = BTreeMap::new();

            for y in oy0..oy1 {
                let row_i = (y - si.y0) * si.width;
                let row_j = (y - sj.y0) * sj.width;
                for x in ox0..ox1 {
                    let li = ti.labels[row_i + (x - si.x0)];
                    let lj = tj.labels[row_j + (x - sj.x0)];
                    let gi = if li != 0 { local_to_global[i][&li] } else { 0 };
                    let gj = if lj != 0 { local_to_global[j][&lj] } else { 0 };
                    if gi != 0 {
                        *area_a.entry(gi).or_insert(0) += 1;
                    }
                    if gj != 0 {
                        *area_b.entry(gj).or_insert(0) += 1;
                    }
                    if gi != 0 && gj != 0 {
                        *inter.entry((gi, gj)).or_insert(0) += 1;
                    }
                }
            }

            let mut candidates: Vec<(f64, f64, usize, usize)> = Vec::new();
            for ((gi, gj), ov) in inter {
                let aa = area_a[&gi];
                let ab = area_b[&gj];
                let union = aa + ab - ov;
                let min_ab = aa.min(ab);
                if union > 0 && min_ab > 0 {
                    let iou = (ov as f64) / (union as f64);
                    let containment = (ov as f64) / (min_ab as f64);
                    let border_clipped =
                        gid_touches_interior_border[gi] || gid_touches_interior_border[gj];
                    let matched = iou >= iou_match_thresh
                        || (border_clipped
                            && containment >= 0.60
                            && ov >= 2
                            && iou >= iou_match_thresh * 0.4)
                        || (containment >= 0.75 && ov >= 4 && iou >= iou_match_thresh * 0.5);
                    if matched {
                        candidates.push((iou, containment, gi, gj));
                    }
                }
            }
            candidates.sort_by(|a, b| {
                b.0.total_cmp(&a.0)
                    .then_with(|| b.1.total_cmp(&a.1))
                    .then_with(|| a.2.cmp(&b.2))
                    .then_with(|| a.3.cmp(&b.3))
            });

            let mut matched_a = BTreeMap::new();
            let mut matched_b = BTreeMap::new();
            for (_iou, _cont, gi, gj) in candidates {
                if matched_a.contains_key(&gi) || matched_b.contains_key(&gj) {
                    continue;
                }
                if dsu.union(gi, gj) {
                    merged_pair_count += 1;
                }
                matched_a.insert(gi, true);
                matched_b.insert(gj, true);
            }
        }
    }

    // Pass 1: Write tile core regions into the full-resolution canvas using unified DSU roots.
    let mut raw_canvas = vec![0usize; full_hw];
    for (idx, t) in tiles.iter().enumerate() {
        let spec = &t.tile;
        for y in spec.core_y0..spec.core_y1 {
            let local_row = (y - spec.y0) * spec.width;
            let full_row = y * image_width;
            for x in spec.core_x0..spec.core_x1 {
                let local_lbl = t.labels[local_row + (x - spec.x0)];
                if local_lbl != 0 {
                    let gid = local_to_global[idx][&local_lbl];
                    raw_canvas[full_row + x] = dsu.find(gid);
                }
            }
        }
    }

    // Pass 2: Seam-completion for instances that cross a tile core seam into unclaimed background
    // (prevents guillotining a cell when the neighboring tile missed its edge-clipped half).
    let mut seam_crossers: Vec<usize> = (1..next_gid)
        .filter(|&gid| gid_core_area[gid] > 0 && gid_full_area[gid] > gid_core_area[gid])
        .collect();
    seam_crossers.sort_by(|&a, &b| {
        gid_touches_interior_border[a]
            .cmp(&gid_touches_interior_border[b])
            .then_with(|| gid_min_interior_margin[b].cmp(&gid_min_interior_margin[a]))
            .then_with(|| gid_full_area[b].cmp(&gid_full_area[a]))
            .then_with(|| gid_tile_local[a].cmp(&gid_tile_local[b]))
    });

    if !seam_crossers.is_empty() {
        let mut queue = VecDeque::new();
        for gid in seam_crossers {
            let (tile_idx, local_lbl) = gid_tile_local[gid];
            let t = &tiles[tile_idx];
            let spec = &t.tile;
            let root = dsu.find(gid);
            let tile_hw = spec.height * spec.width;
            let mut visited = vec![false; tile_hw];
            queue.clear();

            // Seed BFS from all pixels of this instance already painted inside this tile's core.
            for gy in spec.core_y0..spec.core_y1 {
                let ly = gy - spec.y0;
                let lrow = ly * spec.width;
                for gx in spec.core_x0..spec.core_x1 {
                    let lx = gx - spec.x0;
                    if t.labels[lrow + lx] == local_lbl {
                        let lidx = lrow + lx;
                        visited[lidx] = true;
                        queue.push_back((ly, lx));
                    }
                }
            }

            while let Some((ly, lx)) = queue.pop_front() {
                let nbrs = [
                    (ly.wrapping_sub(1), lx, ly > 0),
                    (ly + 1, lx, ly + 1 < spec.height),
                    (ly, lx.wrapping_sub(1), lx > 0),
                    (ly, lx + 1, lx + 1 < spec.width),
                ];
                for (ny, nx, ok) in nbrs {
                    if !ok {
                        continue;
                    }
                    let nidx = ny * spec.width + nx;
                    if visited[nidx] || t.labels[nidx] != local_lbl {
                        continue;
                    }
                    visited[nidx] = true;
                    let gy = spec.y0 + ny;
                    let gx = spec.x0 + nx;
                    let canvas_idx = gy * image_width + gx;
                    if raw_canvas[canvas_idx] == 0 {
                        raw_canvas[canvas_idx] = root;
                        queue.push_back((ny, nx));
                    } else if raw_canvas[canvas_idx] == root {
                        queue.push_back((ny, nx));
                    }
                }
            }
        }
    }

    // Deterministically compact non-zero roots in scanline order to 1..=object_count.
    let mut root_remap: BTreeMap<usize, u32> = BTreeMap::new();
    let mut labels = vec![0u32; full_hw];
    let mut next_final = 1u32;
    for (i, &root) in raw_canvas.iter().enumerate() {
        if root != 0 {
            let id = *root_remap.entry(root).or_insert_with(|| {
                let assigned = next_final;
                next_final = next_final.saturating_add(1);
                assigned
            });
            labels[i] = id;
        }
    }

    Ok(StitchedInstancesResult {
        height: image_height,
        width: image_width,
        labels,
        object_count: next_final - 1,
        merged_pair_count,
    })
}

// ---------------------------------------------------------------------------
// 5. Live Native ONNX Runtime (`tract-onnx`, zero C++ dependencies)
// ---------------------------------------------------------------------------

/// Single `f32` output tensor emitted by `run_onnx_f32_nchw`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OnnxTensorOutput {
    pub name: String,
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

/// Verified raw ONNX execution output.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OnnxExecutionReport {
    pub verified: VerifiedModelDigest,
    pub input_shape: Vec<usize>,
    pub outputs: Vec<OnnxTensorOutput>,
}

/// Verified StarDist 2D end-to-end ONNX segmentation output.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StarDist2DOnnxOutput {
    pub verified: VerifiedModelDigest,
    pub segmentation: StarDist2DResult,
}

/// Verified micro-SAM end-to-end ONNX segmentation output.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MicroSamOnnxOutput {
    pub verified: VerifiedModelDigest,
    pub segmentation: MicroSamMaskResult,
}

/// Maximum batch * channel product (`N * C`) allowed for a single `run_onnx_f32_nchw` call.
pub const MAX_ONNX_BATCH_CHANNELS: usize = 64;

#[cfg(all(not(target_arch = "wasm32"), not(target_os = "ios")))]
mod native_runtime {
    use super::*;
    use std::borrow::Cow;
    use std::io::Cursor;
    use std::panic::{catch_unwind, AssertUnwindSafe};
    use tract_onnx::prelude::*;
    use tract_onnx::tract_hir::infer::Factoid;

    type TractRunnablePlan = std::sync::Arc<TypedRunnableModel>;

    /// Pure-Rust, `#![forbid(unsafe_code)]` compiled single-shape `tract-onnx` NCHW execution
    /// plan. Verifies SPDX + constant-time SHA-256 and parses/optimizes the ONNX graph ONCE
    /// in [`CompiledTractNchwPlan::compile`], enabling fast repeated tile / Z-slice inference
    /// without redundant hashing or graph re-compilation.
    pub struct CompiledTractNchwPlan {
        verified: VerifiedModelDigest,
        shape: [usize; 4],
        output_names: Vec<String>,
        runnable: TractRunnablePlan,
    }

    impl std::fmt::Debug for CompiledTractNchwPlan {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("CompiledTractNchwPlan")
                .field("verified", &self.verified)
                .field("shape", &self.shape)
                .field("output_names", &self.output_names)
                .finish()
        }
    }

    impl CompiledTractNchwPlan {
        /// Verify model manifest + constant-time SHA-256 ONCE and compile/optimize a single-shape
        /// `tract-onnx` runnable plan for NCHW `shape = [N, C, H, W]`.
        pub fn compile(
            model_bytes: &[u8],
            manifest: &OnnxModelManifest,
            shape: [usize; 4],
        ) -> EngineResult<Self> {
            let verified = verify_model_manifest_and_bytes(manifest, model_bytes)?;
            let [n, c, h, w] = shape;
            if n == 0 || c == 0 || h == 0 || w == 0 {
                return Err(EngineError::InvalidInput(format!(
                    "ONNX input shape must have all dimensions > 0, got {:?}",
                    shape
                )));
            }
            let nc = n.checked_mul(c).ok_or_else(|| {
                EngineError::InvalidInput("ONNX batch*channels shape overflow".to_string())
            })?;
            if nc > MAX_ONNX_BATCH_CHANNELS {
                return Err(EngineError::InvalidInput(format!(
                    "ONNX batch*channels n*c={nc} exceeds maximum {MAX_ONNX_BATCH_CHANNELS}"
                )));
            }
            let spatial_hw = h.checked_mul(w).ok_or_else(|| {
                EngineError::InvalidInput("ONNX spatial shape overflow".to_string())
            })?;
            if spatial_hw > MAX_ONNX_TARGET_PIXELS {
                return Err(EngineError::InvalidInput(format!(
                    "ONNX spatial pixel count {spatial_hw} exceeds maximum {MAX_ONNX_TARGET_PIXELS}"
                )));
            }
            let _expected_len = nc.checked_mul(spatial_hw).ok_or_else(|| {
                EngineError::InvalidInput("ONNX input shape overflow".to_string())
            })?;

            let compile_res = catch_unwind(AssertUnwindSafe(
                || -> EngineResult<(Vec<String>, TractRunnablePlan)> {
                    let mut cursor = Cursor::new(model_bytes);
                    let parsed = tract_onnx::onnx()
                        .model_for_read(&mut cursor)
                        .map_err(|e| {
                            EngineError::InvalidInput(format!("Failed to parse ONNX graph: {e}"))
                        })?;

                    if parsed.inputs.len() != 1 {
                        return Err(EngineError::InvalidInput(format!(
                            "ONNX graph must declare exactly 1 input tensor, found {}",
                            parsed.inputs.len()
                        )));
                    }
                    if parsed.outputs.is_empty() {
                        return Err(EngineError::InvalidInput(
                            "ONNX graph declares 0 output tensors".to_string(),
                        ));
                    }

                    let output_names: Vec<String> = parsed
                        .outputs
                        .iter()
                        .enumerate()
                        .map(|(i, outlet)| {
                            let name = parsed.node(outlet.node).name.clone();
                            if name.is_empty() {
                                format!("output_{i}")
                            } else {
                                name
                            }
                        })
                        .collect();

                    let runnable = parsed
                        .with_input_fact(
                            0,
                            InferenceFact::dt_shape(f32::datum_type(), tvec!(n, c, h, w)),
                        )
                        .map_err(|e| {
                            EngineError::InvalidInput(format!("ONNX input fact error: {e}"))
                        })?
                        .into_optimized()
                        .map_err(|e| {
                            EngineError::NumericalError(format!(
                                "ONNX graph optimization failed: {e}"
                            ))
                        })?
                        .into_runnable()
                        .map_err(|e| {
                            EngineError::NumericalError(format!(
                                "ONNX runnable creation failed: {e}"
                            ))
                        })?;

                    Ok((output_names, runnable))
                },
            ));

            let (output_names, runnable) = match compile_res {
                Ok(inner) => inner?,
                Err(payload) => {
                    return Err(EngineError::NumericalError(format!(
                        "ONNX plan compilation trapped internal panic: {}",
                        panic_payload_message(payload)
                    )));
                }
            };

            Ok(Self {
                verified,
                shape,
                output_names,
                runnable,
            })
        }

        /// Cryptographic and SPDX verification seal produced at compile time.
        pub fn verified(&self) -> &VerifiedModelDigest {
            &self.verified
        }

        /// Fixed NCHW input shape `[N, C, H, W]` compiled into this plan.
        pub fn shape(&self) -> [usize; 4] {
            self.shape
        }

        /// Execute the pre-compiled plan on an exact-shape `f32` NCHW tensor (`catch_unwind` guarded).
        pub fn run(&self, input_nchw: &[f32]) -> EngineResult<OnnxExecutionReport> {
            let [n, c, h, w] = self.shape;
            let expected_len = n
                .checked_mul(c)
                .and_then(|v| v.checked_mul(h))
                .and_then(|v| v.checked_mul(w))
                .ok_or_else(|| {
                    EngineError::InvalidInput("ONNX input shape overflow".to_string())
                })?;
            if input_nchw.len() != expected_len {
                return Err(EngineError::DimensionMismatch {
                    expected: format!("{n}x{c}x{h}x{w} ({expected_len})"),
                    actual: input_nchw.len().to_string(),
                });
            }

            let exec_res = catch_unwind(AssertUnwindSafe(
                || -> EngineResult<Vec<OnnxTensorOutput>> {
                    let input_tensor =
                        Tensor::from_shape(&self.shape, input_nchw).map_err(|e| {
                            EngineError::InvalidInput(format!(
                                "Failed to construct input tensor: {e}"
                            ))
                        })?;
                    let raw_outputs =
                        self.runnable.run(tvec!(input_tensor.into())).map_err(|e| {
                            EngineError::NumericalError(format!("ONNX inference failed: {e}"))
                        })?;

                    let mut outputs = Vec::with_capacity(raw_outputs.len());
                    for (idx, tv) in raw_outputs.into_iter().enumerate() {
                        let f32_tensor = tv.cast_to::<f32>().map_err(|e| {
                            EngineError::NumericalError(format!(
                                "Failed to cast ONNX output tensor {idx} to f32: {e}"
                            ))
                        })?;
                        let out_shape = f32_tensor.shape().to_vec();
                        let plain = f32_tensor.try_as_plain_ram().map_err(|e| {
                            EngineError::NumericalError(format!(
                                "Failed to materialize ONNX output tensor {idx} in RAM: {e}"
                            ))
                        })?;
                        let data = plain
                            .as_slice::<f32>()
                            .map_err(|e| {
                                EngineError::NumericalError(format!(
                                    "Failed to read ONNX output tensor {idx} slice: {e}"
                                ))
                            })?
                            .to_vec();
                        let name = self
                            .output_names
                            .get(idx)
                            .cloned()
                            .unwrap_or_else(|| format!("output_{idx}"));
                        outputs.push(OnnxTensorOutput {
                            name,
                            shape: out_shape,
                            data,
                        });
                    }
                    Ok(outputs)
                },
            ));

            let outputs = match exec_res {
                Ok(inner) => inner?,
                Err(payload) => {
                    return Err(EngineError::NumericalError(format!(
                        "ONNX runtime trapped internal panic: {}",
                        panic_payload_message(payload)
                    )));
                }
            };

            Ok(OnnxExecutionReport {
                verified: self.verified.clone(),
                input_shape: self.shape.to_vec(),
                outputs,
            })
        }

        /// Execute the pre-compiled plan on an input whose spatial dimensions `(h, w)` are
        /// `<= (plan_h, plan_w)`: reflect-pads smaller border tiles to `self.shape`, runs the
        /// cached plan, and crops spatial output tensors back to `(h, w)`.
        pub fn run_padded_and_crop(
            &self,
            input_nchw: &[f32],
            actual_shape: [usize; 4],
        ) -> EngineResult<OnnxExecutionReport> {
            if actual_shape == self.shape {
                return self.run(input_nchw);
            }
            let [an, ac, ah, aw] = actual_shape;
            let [pn, pc, ph, pw] = self.shape;
            if an != pn || ac != pc || ah == 0 || aw == 0 || ah > ph || aw > pw {
                return Err(EngineError::DimensionMismatch {
                    expected: format!("<= {pn}x{pc}x{ph}x{pw} with matching N,C"),
                    actual: format!("{an}x{ac}x{ah}x{aw}"),
                });
            }
            let padded = reflect_pad_nchw_2d(input_nchw, actual_shape, ph, pw)?;
            let exec = self.run(&padded)?;
            let cropped = crop_onnx_outputs_2d(exec.outputs, ah, aw, ph, pw, false);
            Ok(OnnxExecutionReport {
                verified: exec.verified,
                input_shape: actual_shape.to_vec(),
                outputs: cropped,
            })
        }
    }

    fn panic_payload_message(payload: Box<dyn std::any::Any + Send>) -> String {
        if let Some(s) = payload.downcast_ref::<&str>() {
            (*s).to_string()
        } else if let Some(s) = payload.downcast_ref::<String>() {
            s.clone()
        } else {
            "unknown internal panic".to_string()
        }
    }

    /// Execute a verified ONNX graph on a single 4D `f32` tensor (`raw_shape` may be NCHW or NHWC)
    /// with strict pre-execution OOM bounds, single-input / non-empty-output validation, and
    /// `catch_unwind` panic trapping.
    fn execute_onnx_f32_4d_guarded(
        model_bytes: &[u8],
        verified: VerifiedModelDigest,
        input_data: &[f32],
        raw_shape: [usize; 4],
        nc: usize,
        spatial_hw: usize,
    ) -> EngineResult<OnnxExecutionReport> {
        let [d0, d1, d2, d3] = raw_shape;
        if d0 == 0 || d1 == 0 || d2 == 0 || d3 == 0 {
            return Err(EngineError::InvalidInput(format!(
                "ONNX input shape must have all dimensions > 0, got {:?}",
                raw_shape
            )));
        }
        if nc > MAX_ONNX_BATCH_CHANNELS {
            return Err(EngineError::InvalidInput(format!(
                "ONNX batch*channels n*c={nc} exceeds maximum {MAX_ONNX_BATCH_CHANNELS}"
            )));
        }
        if spatial_hw > MAX_ONNX_TARGET_PIXELS {
            return Err(EngineError::InvalidInput(format!(
                "ONNX spatial pixel count {spatial_hw} exceeds maximum {MAX_ONNX_TARGET_PIXELS}"
            )));
        }
        let expected_len = d0
            .checked_mul(d1)
            .and_then(|v| v.checked_mul(d2))
            .and_then(|v| v.checked_mul(d3))
            .ok_or_else(|| EngineError::InvalidInput("ONNX input shape overflow".to_string()))?;
        if input_data.len() != expected_len {
            return Err(EngineError::DimensionMismatch {
                expected: format!("{d0}x{d1}x{d2}x{d3} ({expected_len})"),
                actual: input_data.len().to_string(),
            });
        }

        let exec_res = catch_unwind(AssertUnwindSafe(
            || -> EngineResult<Vec<OnnxTensorOutput>> {
                let mut cursor = Cursor::new(model_bytes);
                let parsed = tract_onnx::onnx()
                    .model_for_read(&mut cursor)
                    .map_err(|e| {
                        EngineError::InvalidInput(format!("Failed to parse ONNX graph: {e}"))
                    })?;

                if parsed.inputs.len() != 1 {
                    return Err(EngineError::InvalidInput(format!(
                        "ONNX graph must declare exactly 1 input tensor, found {}",
                        parsed.inputs.len()
                    )));
                }
                if parsed.outputs.is_empty() {
                    return Err(EngineError::InvalidInput(
                        "ONNX graph declares 0 output tensors".to_string(),
                    ));
                }

                let output_names: Vec<String> = parsed
                    .outputs
                    .iter()
                    .enumerate()
                    .map(|(i, outlet)| {
                        let name = parsed.node(outlet.node).name.clone();
                        if name.is_empty() {
                            format!("output_{i}")
                        } else {
                            name
                        }
                    })
                    .collect();

                let runnable = parsed
                    .with_input_fact(
                        0,
                        InferenceFact::dt_shape(f32::datum_type(), tvec!(d0, d1, d2, d3)),
                    )
                    .map_err(|e| EngineError::InvalidInput(format!("ONNX input fact error: {e}")))?
                    .into_optimized()
                    .map_err(|e| {
                        EngineError::NumericalError(format!("ONNX graph optimization failed: {e}"))
                    })?
                    .into_runnable()
                    .map_err(|e| {
                        EngineError::NumericalError(format!("ONNX runnable creation failed: {e}"))
                    })?;

                let input_tensor = Tensor::from_shape(&raw_shape, input_data).map_err(|e| {
                    EngineError::InvalidInput(format!("Failed to construct input tensor: {e}"))
                })?;
                let raw_outputs = runnable.run(tvec!(input_tensor.into())).map_err(|e| {
                    EngineError::NumericalError(format!("ONNX inference failed: {e}"))
                })?;

                let mut outputs = Vec::with_capacity(raw_outputs.len());
                for (idx, tv) in raw_outputs.into_iter().enumerate() {
                    let f32_tensor = tv.cast_to::<f32>().map_err(|e| {
                        EngineError::NumericalError(format!(
                            "Failed to cast ONNX output tensor {idx} to f32: {e}"
                        ))
                    })?;
                    let out_shape = f32_tensor.shape().to_vec();
                    let plain = f32_tensor.try_as_plain_ram().map_err(|e| {
                        EngineError::NumericalError(format!(
                            "Failed to materialize ONNX output tensor {idx} in RAM: {e}"
                        ))
                    })?;
                    let data = plain
                        .as_slice::<f32>()
                        .map_err(|e| {
                            EngineError::NumericalError(format!(
                                "Failed to read ONNX output tensor {idx} slice: {e}"
                            ))
                        })?
                        .to_vec();
                    let name = output_names
                        .get(idx)
                        .cloned()
                        .unwrap_or_else(|| format!("output_{idx}"));
                    outputs.push(OnnxTensorOutput {
                        name,
                        shape: out_shape,
                        data,
                    });
                }
                Ok(outputs)
            },
        ));

        let outputs = match exec_res {
            Ok(inner) => inner?,
            Err(payload) => {
                return Err(EngineError::NumericalError(format!(
                    "ONNX runtime trapped internal panic: {}",
                    panic_payload_message(payload)
                )));
            }
        };

        Ok(OnnxExecutionReport {
            verified,
            input_shape: raw_shape.to_vec(),
            outputs,
        })
    }

    /// Execute a verified ONNX model on a single `f32` NCHW input tensor via pure-Rust `tract-onnx`.
    /// Enforces mandatory SPDX allowlist + constant-time SHA-256 verification, OOM caps
    /// (`h * w <= MAX_ONNX_TARGET_PIXELS`, `n * c <= 64`), single-input / non-empty-output
    /// graph checks, and `catch_unwind` panic safety BEFORE executing `tract_onnx`.
    pub fn run_onnx_f32_nchw(
        model_bytes: &[u8],
        manifest: &OnnxModelManifest,
        input_nchw: &[f32],
        shape: [usize; 4],
    ) -> EngineResult<OnnxExecutionReport> {
        let verified = verify_model_manifest_and_bytes(manifest, model_bytes)?;
        let [n, c, h, w] = shape;
        let nc = n.checked_mul(c).ok_or_else(|| {
            EngineError::InvalidInput("ONNX batch*channels shape overflow".to_string())
        })?;
        let spatial_hw = h
            .checked_mul(w)
            .ok_or_else(|| EngineError::InvalidInput("ONNX spatial shape overflow".to_string()))?;
        execute_onnx_f32_4d_guarded(model_bytes, verified, input_nchw, shape, nc, spatial_hw)
    }

    /// Execute a verified ONNX graph on a single 5D `f32` tensor (`NCDHW`) with strict
    /// pre-execution OOM bounds (`D * H * W <= MAX_ONNX_3D_VOXELS`, `N * C <= MAX_ONNX_BATCH_CHANNELS`),
    /// single-input / non-empty-output validation, and `catch_unwind` panic trapping.
    pub(super) fn execute_onnx_f32_5d_guarded(
        model_bytes: &[u8],
        verified: VerifiedModelDigest,
        input_data: &[f32],
        raw_shape: [usize; 5],
        nc: usize,
        spatial_dhw: usize,
    ) -> EngineResult<OnnxExecutionReport> {
        let [d0, d1, d2, d3, d4] = raw_shape;
        if d0 == 0 || d1 == 0 || d2 == 0 || d3 == 0 || d4 == 0 {
            return Err(EngineError::InvalidInput(format!(
                "ONNX 5D input shape must have all dimensions > 0, got {:?}",
                raw_shape
            )));
        }
        if nc > MAX_ONNX_BATCH_CHANNELS {
            return Err(EngineError::InvalidInput(format!(
                "ONNX 5D batch*channels n*c={nc} exceeds maximum {MAX_ONNX_BATCH_CHANNELS}"
            )));
        }
        if spatial_dhw > MAX_ONNX_3D_VOXELS {
            return Err(EngineError::InvalidInput(format!(
                "ONNX 5D spatial voxel count {spatial_dhw} exceeds maximum {MAX_ONNX_3D_VOXELS}"
            )));
        }
        let expected_len = d0
            .checked_mul(d1)
            .and_then(|v| v.checked_mul(d2))
            .and_then(|v| v.checked_mul(d3))
            .and_then(|v| v.checked_mul(d4))
            .ok_or_else(|| EngineError::InvalidInput("ONNX 5D input shape overflow".to_string()))?;
        if input_data.len() != expected_len {
            return Err(EngineError::DimensionMismatch {
                expected: format!("{d0}x{d1}x{d2}x{d3}x{d4} ({expected_len})"),
                actual: input_data.len().to_string(),
            });
        }

        let exec_res = catch_unwind(AssertUnwindSafe(
            || -> EngineResult<Vec<OnnxTensorOutput>> {
                let mut cursor = Cursor::new(model_bytes);
                let parsed = tract_onnx::onnx()
                    .model_for_read(&mut cursor)
                    .map_err(|e| {
                        EngineError::InvalidInput(format!("Failed to parse 5D ONNX graph: {e}"))
                    })?;

                if parsed.inputs.len() != 1 {
                    return Err(EngineError::InvalidInput(format!(
                        "ONNX 5D graph must declare exactly 1 input tensor, found {}",
                        parsed.inputs.len()
                    )));
                }
                if parsed.outputs.is_empty() {
                    return Err(EngineError::InvalidInput(
                        "ONNX 5D graph declares 0 output tensors".to_string(),
                    ));
                }

                let output_names: Vec<String> = parsed
                    .outputs
                    .iter()
                    .enumerate()
                    .map(|(i, outlet)| {
                        let name = parsed.node(outlet.node).name.clone();
                        if name.is_empty() {
                            format!("output_{i}")
                        } else {
                            name
                        }
                    })
                    .collect();

                let runnable = parsed
                    .with_input_fact(
                        0,
                        InferenceFact::dt_shape(f32::datum_type(), tvec!(d0, d1, d2, d3, d4)),
                    )
                    .map_err(|e| {
                        EngineError::InvalidInput(format!("ONNX 5D input fact error: {e}"))
                    })?
                    .into_optimized()
                    .map_err(|e| {
                        EngineError::NumericalError(format!(
                            "ONNX 5D graph optimization failed: {e}"
                        ))
                    })?
                    .into_runnable()
                    .map_err(|e| {
                        EngineError::NumericalError(format!(
                            "ONNX 5D runnable creation failed: {e}"
                        ))
                    })?;

                let input_tensor = Tensor::from_shape(&raw_shape, input_data).map_err(|e| {
                    EngineError::InvalidInput(format!("Failed to construct 5D input tensor: {e}"))
                })?;
                let raw_outputs = runnable.run(tvec!(input_tensor.into())).map_err(|e| {
                    EngineError::NumericalError(format!("ONNX 5D inference failed: {e}"))
                })?;

                let mut outputs = Vec::with_capacity(raw_outputs.len());
                for (idx, tv) in raw_outputs.into_iter().enumerate() {
                    let f32_tensor = tv.cast_to::<f32>().map_err(|e| {
                        EngineError::NumericalError(format!(
                            "Failed to cast 5D ONNX output tensor {idx} to f32: {e}"
                        ))
                    })?;
                    let out_shape = f32_tensor.shape().to_vec();
                    let plain = f32_tensor.try_as_plain_ram().map_err(|e| {
                        EngineError::NumericalError(format!(
                            "Failed to materialize 5D ONNX output tensor {idx} in RAM: {e}"
                        ))
                    })?;
                    let data = plain
                        .as_slice::<f32>()
                        .map_err(|e| {
                            EngineError::NumericalError(format!(
                                "Failed to read 5D ONNX output tensor {idx} slice: {e}"
                            ))
                        })?
                        .to_vec();
                    let name = output_names
                        .get(idx)
                        .cloned()
                        .unwrap_or_else(|| format!("output_{idx}"));
                    outputs.push(OnnxTensorOutput {
                        name,
                        shape: out_shape,
                        data,
                    });
                }
                Ok(outputs)
            },
        ));

        let outputs = match exec_res {
            Ok(inner) => inner?,
            Err(payload) => {
                return Err(EngineError::NumericalError(format!(
                    "ONNX 5D runtime trapped internal panic: {}",
                    panic_payload_message(payload)
                )));
            }
        };

        Ok(OnnxExecutionReport {
            verified,
            input_shape: raw_shape.to_vec(),
            outputs,
        })
    }

    /// Execute a verified ONNX model on a single 5D `f32` `NCDHW` input tensor via pure-Rust
    /// `tract-onnx`. Enforces mandatory SPDX allowlist + constant-time SHA-256 verification,
    /// OOM caps (`d * h * w <= MAX_ONNX_3D_VOXELS`, `n * c <= MAX_ONNX_BATCH_CHANNELS`),
    /// single-input / non-empty-output graph checks, and `catch_unwind` panic safety.
    pub fn run_onnx_f32_ncdhw(
        model_bytes: &[u8],
        manifest: &OnnxModelManifest,
        input_ncdhw: &[f32],
        shape: [usize; 5],
    ) -> EngineResult<OnnxExecutionReport> {
        let verified = verify_model_manifest_and_bytes(manifest, model_bytes)?;
        let [n, c, d, h, w] = shape;
        let nc = n.checked_mul(c).ok_or_else(|| {
            EngineError::InvalidInput("ONNX 5D batch*channels shape overflow".to_string())
        })?;
        let spatial_dhw = d
            .checked_mul(h)
            .and_then(|v| v.checked_mul(w))
            .ok_or_else(|| {
                EngineError::InvalidInput("ONNX 5D spatial shape overflow".to_string())
            })?;
        execute_onnx_f32_5d_guarded(model_bytes, verified, input_ncdhw, shape, nc, spatial_dhw)
    }

    /// Inspect whether a parsed ONNX graph declares a 4D NHWC input `[N, H, W, C]` where the
    /// channel dimension `C` is fixed on axis 3 while axis 1 is dynamic or != `C`.
    fn graph_input_prefers_nhwc(model_bytes: &[u8], channels: usize) -> bool {
        let res = catch_unwind(AssertUnwindSafe(|| {
            let mut cursor = Cursor::new(model_bytes);
            let Ok(parsed) = tract_onnx::onnx().model_for_read(&mut cursor) else {
                return false;
            };
            if parsed.inputs.len() != 1 {
                return false;
            }
            let Ok(fact) = parsed.input_fact(0) else {
                return false;
            };
            if fact.shape.rank().concretize() != Some(4) {
                return false;
            }
            let d1 = fact
                .shape
                .dim(1)
                .and_then(|d| d.concretize())
                .and_then(|v| v.to_i64().ok());
            let d3 = fact
                .shape
                .dim(3)
                .and_then(|d| d.concretize())
                .and_then(|v| v.to_i64().ok());
            let ch_i = channels as i64;
            d3 == Some(ch_i) && d1 != Some(ch_i)
        }));
        res.unwrap_or(false)
    }

    fn transpose_nchw_to_nhwc(input_nchw: &[f32], shape: [usize; 4]) -> Vec<f32> {
        let [n, c, h, w] = shape;
        let hw = h * w;
        let mut out = vec![0.0_f32; n * h * w * c];
        for b in 0..n {
            for ch in 0..c {
                let src_base = (b * c + ch) * hw;
                let dst_batch = b * hw * c;
                for spatial in 0..hw {
                    out[dst_batch + spatial * c + ch] = input_nchw[src_base + spatial];
                }
            }
        }
        out
    }

    /// Auto-apply per-channel percentile normalization (`normalize_percentile_channel`) when raw
    /// non-negative 8-bit/16-bit image intensities (`min >= 0 && max > 1.0`) are passed directly
    /// into a segmentation model, while leaving already-normalized `[0, 1]` images, negative
    /// logits/z-scores, and synthetic multi-channel passthrough tensors untouched.
    pub fn maybe_normalize_nchw_input<'a>(
        input_nchw: &'a [f32],
        shape: [usize; 4],
        p_low: f32,
        p_high: f32,
        max_auto_channels: usize,
    ) -> EngineResult<Cow<'a, [f32]>> {
        let [n, c, h, w] = shape;
        if n == 0 || c == 0 || h == 0 || w == 0 || c > max_auto_channels {
            return Ok(Cow::Borrowed(input_nchw));
        }
        let expected_len = n
            .checked_mul(c)
            .and_then(|v| v.checked_mul(h))
            .and_then(|v| v.checked_mul(w))
            .ok_or_else(|| EngineError::InvalidInput("ONNX input shape overflow".to_string()))?;
        if input_nchw.len() != expected_len {
            return Ok(Cow::Borrowed(input_nchw));
        }
        let mut min_v = f32::INFINITY;
        let mut max_v = f32::NEG_INFINITY;
        for &v in input_nchw {
            if v.is_finite() {
                if v < min_v {
                    min_v = v;
                }
                if v > max_v {
                    max_v = v;
                }
            }
        }
        if min_v.is_finite() && max_v.is_finite() && min_v >= 0.0 && max_v > 1.0 {
            let norm = normalize_nchw_percentile(input_nchw, shape, p_low, p_high)?;
            Ok(Cow::Owned(norm))
        } else {
            Ok(Cow::Borrowed(input_nchw))
        }
    }

    /// Mirror/edge index helper for symmetric reflect padding along one spatial axis.
    #[inline]
    fn reflect_pad_index(idx: usize, len: usize) -> usize {
        if idx < len {
            idx
        } else if len <= 1 {
            0
        } else {
            let period = 2 * len - 2;
            let r = idx % period;
            if r < len {
                r
            } else {
                period - r
            }
        }
    }

    /// Reflect/edge-pad an NCHW `f32` tensor `[n, c, h, w]` to `[n, c, pad_h, pad_w]`.
    pub fn reflect_pad_nchw_2d(
        input_nchw: &[f32],
        shape: [usize; 4],
        pad_h: usize,
        pad_w: usize,
    ) -> EngineResult<Vec<f32>> {
        let [n, c, h, w] = shape;
        let nc = n.checked_mul(c).ok_or_else(|| {
            EngineError::InvalidInput("ONNX batch*channels shape overflow".to_string())
        })?;
        if nc > MAX_ONNX_BATCH_CHANNELS {
            return Err(EngineError::InvalidInput(format!(
                "ONNX batch*channels n*c={nc} exceeds maximum {MAX_ONNX_BATCH_CHANNELS}"
            )));
        }
        let pad_hw = pad_h.checked_mul(pad_w).ok_or_else(|| {
            EngineError::InvalidInput("ONNX padded spatial shape overflow".to_string())
        })?;
        if pad_hw > MAX_ONNX_TARGET_PIXELS {
            return Err(EngineError::InvalidInput(format!(
                "ONNX padded spatial pixel count {pad_h}x{pad_w} ({pad_hw}) exceeds maximum {MAX_ONNX_TARGET_PIXELS}"
            )));
        }
        let expected_len = nc
            .checked_mul(h)
            .and_then(|v| v.checked_mul(w))
            .ok_or_else(|| EngineError::InvalidInput("ONNX input shape overflow".to_string()))?;
        if input_nchw.len() != expected_len {
            return Err(EngineError::DimensionMismatch {
                expected: format!("{n}x{c}x{h}x{w} ({expected_len})"),
                actual: input_nchw.len().to_string(),
            });
        }
        let out_len = nc.checked_mul(pad_hw).ok_or_else(|| {
            EngineError::InvalidInput("ONNX padded input shape overflow".to_string())
        })?;
        let mut padded = vec![0.0f32; out_len];
        let src_hw = h * w;
        let dst_hw = pad_hw;
        for b in 0..n {
            for ch in 0..c {
                let src_base = (b * c + ch) * src_hw;
                let dst_base = (b * c + ch) * dst_hw;
                for y in 0..pad_h {
                    let sy = reflect_pad_index(y, h);
                    let src_row = src_base + sy * w;
                    let dst_row = dst_base + y * pad_w;
                    padded[dst_row..dst_row + w].copy_from_slice(&input_nchw[src_row..src_row + w]);
                    for x in w..pad_w {
                        let sx = reflect_pad_index(x, w);
                        padded[dst_row + x] = input_nchw[src_row + sx];
                    }
                }
            }
        }
        Ok(padded)
    }

    #[inline]
    fn spatial_stride_match(pad_dim: usize, out_dim: usize) -> Option<usize> {
        if out_dim == 0 || pad_dim % out_dim != 0 {
            return None;
        }
        let stride = pad_dim / out_dim;
        if (1..=8).contains(&stride) && (stride == 1 || out_dim >= 2) {
            Some(stride)
        } else {
            None
        }
    }

    /// Crop spatial 2D output tensors matching `(pad_h / sy, pad_w / sx)` (including strided
    /// `grid=(2,2)` models and ambiguous `32x32` NHWC vs NCHW tensors) back to
    /// `(ceil(orig_h / sy), ceil(orig_w / sx))`.
    pub fn crop_onnx_outputs_2d(
        outputs: Vec<OnnxTensorOutput>,
        orig_h: usize,
        orig_w: usize,
        pad_h: usize,
        pad_w: usize,
        hint_nhwc: bool,
    ) -> Vec<OnnxTensorOutput> {
        // Infer layout across sibling outputs so ambiguous `[1, 32, 32, 32]` tensors follow
        // unambiguous companion tensors such as NHWC prob `[1, 32, 32, 1]` vs NCHW `[1, 1, 32, 32]`.
        let mut any_unambig_nhwc = false;
        let mut any_unambig_nchw = false;
        for o in &outputs {
            if let [_, d1, d2, d3] = o.shape.as_slice() {
                let nchw_ok = matches!(
                    (
                        spatial_stride_match(pad_h, *d2),
                        spatial_stride_match(pad_w, *d3)
                    ),
                    (Some(sy), Some(sx)) if sy == sx
                );
                let nhwc_ok = matches!(
                    (
                        spatial_stride_match(pad_h, *d1),
                        spatial_stride_match(pad_w, *d2)
                    ),
                    (Some(sy), Some(sx)) if sy == sx
                );
                if nhwc_ok && !nchw_ok {
                    any_unambig_nhwc = true;
                } else if nchw_ok && !nhwc_ok {
                    any_unambig_nchw = true;
                }
            }
        }
        let prefer_nhwc = if any_unambig_nhwc && !any_unambig_nchw {
            true
        } else if any_unambig_nchw && !any_unambig_nhwc {
            false
        } else {
            hint_nhwc
        };

        outputs
            .into_iter()
            .map(|o| match o.shape.as_slice() {
                [n, d1, d2, d3] => {
                    let nchw_stride = match (
                        spatial_stride_match(pad_h, *d2),
                        spatial_stride_match(pad_w, *d3),
                    ) {
                        (Some(sy), Some(sx)) if sy == sx => Some((sy, sx)),
                        _ => None,
                    };
                    let nhwc_stride = match (
                        spatial_stride_match(pad_h, *d1),
                        spatial_stride_match(pad_w, *d2),
                    ) {
                        (Some(sy), Some(sx)) if sy == sx => Some((sy, sx)),
                        _ => None,
                    };
                    let use_nhwc = match (nchw_stride.is_some(), nhwc_stride.is_some()) {
                        (false, true) => true,
                        (true, false) => false,
                        (true, true) => prefer_nhwc,
                        (false, false) => return o,
                    };

                    if use_nhwc {
                        let (sy, sx) = nhwc_stride.unwrap();
                        let (oh, ow, c) = (*d1, *d2, *d3);
                        let crop_h = orig_h.div_ceil(sy).min(oh);
                        let crop_w = orig_w.div_ceil(sx).min(ow);
                        if crop_h == oh && crop_w == ow {
                            return o;
                        }
                        let mut cropped = Vec::with_capacity(n * crop_h * crop_w * c);
                        let plane_stride = oh * ow * c;
                        let row_stride = ow * c;
                        let keep_row = crop_w * c;
                        for b in 0..*n {
                            let base = b * plane_stride;
                            for y in 0..crop_h {
                                let row = base + y * row_stride;
                                cropped.extend_from_slice(&o.data[row..row + keep_row]);
                            }
                        }
                        OnnxTensorOutput {
                            name: o.name,
                            shape: vec![*n, crop_h, crop_w, c],
                            data: cropped,
                        }
                    } else {
                        let (sy, sx) = nchw_stride.unwrap();
                        let (c, oh, ow) = (*d1, *d2, *d3);
                        let crop_h = orig_h.div_ceil(sy).min(oh);
                        let crop_w = orig_w.div_ceil(sx).min(ow);
                        if crop_h == oh && crop_w == ow {
                            return o;
                        }
                        let nc = n.saturating_mul(c);
                        let src_hw = oh * ow;
                        let mut cropped = Vec::with_capacity(nc * crop_h * crop_w);
                        for p in 0..nc {
                            let base = p * src_hw;
                            for y in 0..crop_h {
                                let row = base + y * ow;
                                cropped.extend_from_slice(&o.data[row..row + crop_w]);
                            }
                        }
                        OnnxTensorOutput {
                            name: o.name,
                            shape: vec![*n, c, crop_h, crop_w],
                            data: cropped,
                        }
                    }
                }
                // NHW: [n, oh, ow]
                [n, oh, ow] => {
                    let Some(sy) = spatial_stride_match(pad_h, *oh) else {
                        return o;
                    };
                    let Some(sx) = spatial_stride_match(pad_w, *ow) else {
                        return o;
                    };
                    if sy != sx {
                        return o;
                    }
                    let crop_h = orig_h.div_ceil(sy).min(*oh);
                    let crop_w = orig_w.div_ceil(sx).min(*ow);
                    if crop_h == *oh && crop_w == *ow {
                        return o;
                    }
                    let src_hw = (*oh) * (*ow);
                    let mut cropped = Vec::with_capacity(n * crop_h * crop_w);
                    for b in 0..*n {
                        let base = b * src_hw;
                        for y in 0..crop_h {
                            let row = base + y * (*ow);
                            cropped.extend_from_slice(&o.data[row..row + crop_w]);
                        }
                    }
                    OnnxTensorOutput {
                        name: o.name,
                        shape: vec![*n, crop_h, crop_w],
                        data: cropped,
                    }
                }
                // HW: [oh, ow]
                [oh, ow] => {
                    let Some(sy) = spatial_stride_match(pad_h, *oh) else {
                        return o;
                    };
                    let Some(sx) = spatial_stride_match(pad_w, *ow) else {
                        return o;
                    };
                    if sy != sx {
                        return o;
                    }
                    let crop_h = orig_h.div_ceil(sy).min(*oh);
                    let crop_w = orig_w.div_ceil(sx).min(*ow);
                    if crop_h == *oh && crop_w == *ow {
                        return o;
                    }
                    let mut cropped = Vec::with_capacity(crop_h * crop_w);
                    for y in 0..crop_h {
                        let row = y * (*ow);
                        cropped.extend_from_slice(&o.data[row..row + crop_w]);
                    }
                    OnnxTensorOutput {
                        name: o.name,
                        shape: vec![crop_h, crop_w],
                        data: cropped,
                    }
                }
                _ => o,
            })
            .collect()
    }

    /// Execute a spatial 2D UNet/CNN ONNX model with automatic reflect/edge padding to
    /// multiples of 16 when `(H, W)` is not 16-aligned, cropping every spatial output tensor
    /// (including strided `grid=(2,2)` and NHWC tensors) back to `(H, W)`.
    pub fn run_onnx_f32_nchw_auto_pad16(
        model_bytes: &[u8],
        manifest: &OnnxModelManifest,
        input_nchw: &[f32],
        shape: [usize; 4],
    ) -> EngineResult<OnnxExecutionReport> {
        let [n, c, h, w] = shape;
        if h == 0 || w == 0 || (h % 16 == 0 && w % 16 == 0) {
            return run_onnx_f32_nchw(model_bytes, manifest, input_nchw, shape);
        }
        let pad_h = h.div_ceil(16) * 16;
        let pad_w = w.div_ceil(16) * 16;
        let padded = reflect_pad_nchw_2d(input_nchw, shape, pad_h, pad_w)?;
        match run_onnx_f32_nchw(model_bytes, manifest, &padded, [n, c, pad_h, pad_w]) {
            Ok(exec) => {
                let cropped = crop_onnx_outputs_2d(exec.outputs, h, w, pad_h, pad_w, false);
                Ok(OnnxExecutionReport {
                    verified: exec.verified,
                    input_shape: shape.to_vec(),
                    outputs: cropped,
                })
            }
            Err(_) => run_onnx_f32_nchw(model_bytes, manifest, input_nchw, shape),
        }
    }

    /// Execute a 2D ONNX model that expects NHWC `[N, H, W, C]` input (e.g. legacy tf2onnx StarDist
    /// exports), transposing caller NCHW input -> NHWC and handling reflect padding to multiples of 16.
    fn run_onnx_f32_nhwc_auto_pad16(
        model_bytes: &[u8],
        manifest: &OnnxModelManifest,
        input_nchw: &[f32],
        shape: [usize; 4],
    ) -> EngineResult<OnnxExecutionReport> {
        let verified = verify_model_manifest_and_bytes(manifest, model_bytes)?;
        let [n, c, h, w] = shape;
        let nc = n.checked_mul(c).ok_or_else(|| {
            EngineError::InvalidInput("ONNX batch*channels shape overflow".to_string())
        })?;
        if h == 0 || w == 0 || (h % 16 == 0 && w % 16 == 0) {
            let hw = h.checked_mul(w).ok_or_else(|| {
                EngineError::InvalidInput("ONNX spatial shape overflow".to_string())
            })?;
            let nhwc = transpose_nchw_to_nhwc(input_nchw, shape);
            return execute_onnx_f32_4d_guarded(model_bytes, verified, &nhwc, [n, h, w, c], nc, hw);
        }
        let pad_h = h.div_ceil(16) * 16;
        let pad_w = w.div_ceil(16) * 16;
        let padded_nchw = reflect_pad_nchw_2d(input_nchw, shape, pad_h, pad_w)?;
        let padded_nhwc = transpose_nchw_to_nhwc(&padded_nchw, [n, c, pad_h, pad_w]);
        match execute_onnx_f32_4d_guarded(
            model_bytes,
            verified.clone(),
            &padded_nhwc,
            [n, pad_h, pad_w, c],
            nc,
            pad_h * pad_w,
        ) {
            Ok(exec) => {
                let cropped = crop_onnx_outputs_2d(exec.outputs, h, w, pad_h, pad_w, true);
                Ok(OnnxExecutionReport {
                    verified: exec.verified,
                    input_shape: shape.to_vec(),
                    outputs: cropped,
                })
            }
            Err(_) => {
                let hw = h.checked_mul(w).ok_or_else(|| {
                    EngineError::InvalidInput("ONNX spatial shape overflow".to_string())
                })?;
                let nhwc = transpose_nchw_to_nhwc(input_nchw, shape);
                execute_onnx_f32_4d_guarded(model_bytes, verified, &nhwc, [n, h, w, c], nc, hw)
            }
        }
    }

    pub(super) struct ExtractedStarDistTensors {
        pub(super) prob: Vec<f32>,
        pub(super) dist: Vec<f32>,
        pub(super) height: usize,
        pub(super) width: usize,
        pub(super) n_rays: usize,
    }

    fn transpose_nhwc_to_nchw_1(data: &[f32], h: usize, w: usize, c: usize) -> Vec<f32> {
        let hw = h * w;
        let mut transposed = vec![0.0f32; c * hw];
        for y in 0..h {
            for x in 0..w {
                let spatial = y * w + x;
                let src_base = spatial * c;
                for r in 0..c {
                    transposed[r * hw + spatial] = data[src_base + r];
                }
            }
        }
        transposed
    }

    fn is_single_channel_prob_shape(shape: &[usize]) -> bool {
        matches!(shape, [1, 1, _, _] | [1, _, _, 1] | [1, _, _] | [_, _])
    }

    pub(super) fn extract_stardist_tensors(
        outputs: &[OnnxTensorOutput],
        hint_nhwc: bool,
    ) -> EngineResult<ExtractedStarDistTensors> {
        if outputs.is_empty() {
            return Err(EngineError::InvalidInput(
                "StarDist ONNX model produced 0 output tensors".to_string(),
            ));
        }

        // Case A: Single concatenated output `[1, 1 + N_rays, H, W]` or NHWC `[1, H, W, 1 + N_rays]`
        if outputs.len() == 1 {
            let out = &outputs[0];
            if let [1, d1, d2, d3] = out.shape.as_slice() {
                let nchw_ok = *d1 >= 4 && *d2 >= 1 && *d3 >= 1;
                let nhwc_ok = *d3 >= 4 && *d1 >= 1 && *d2 >= 1;
                let use_nhwc = match (nchw_ok, nhwc_ok) {
                    (false, true) => true,
                    (true, false) => false,
                    (true, true) => hint_nhwc,
                    (false, false) => false,
                };
                if use_nhwc {
                    let h = *d1;
                    let w = *d2;
                    let c = *d3;
                    let n_rays = c - 1;
                    let hw = h * w;
                    let nchw = transpose_nhwc_to_nchw_1(&out.data, h, w, c);
                    return Ok(ExtractedStarDistTensors {
                        prob: nchw[0..hw].to_vec(),
                        dist: nchw[hw..hw * c].to_vec(),
                        height: h,
                        width: w,
                        n_rays,
                    });
                }
                if nchw_ok {
                    let n_rays = *d1 - 1;
                    let h = *d2;
                    let w = *d3;
                    let hw = h * w;
                    let prob = out.data[0..hw].to_vec();
                    let dist = out.data[hw..hw * (1 + n_rays)].to_vec();
                    return Ok(ExtractedStarDistTensors {
                        prob,
                        dist,
                        height: h,
                        width: w,
                        n_rays,
                    });
                }
            }
            return Err(EngineError::InvalidInput(format!(
                "Single-output StarDist ONNX tensor must have shape [1, 1+N_rays, H, W] or [1, H, W, 1+N_rays], got {:?}",
                out.shape
            )));
        }

        // Case B: Two outputs: `(prob, dist)` in either order.
        let (prob_out, dist_out) = if !is_single_channel_prob_shape(&outputs[0].shape)
            && is_single_channel_prob_shape(&outputs[1].shape)
        {
            (&outputs[1], &outputs[0])
        } else {
            (&outputs[0], &outputs[1])
        };

        let (prob_h, prob_w, prob_is_nhwc) = match prob_out.shape.as_slice() {
            [1, 1, h, w] if *h > 1 || *w > 1 => (*h, *w, false),
            [1, h, w, 1] if *h > 1 || *w > 1 => (*h, *w, true),
            [1, 1, 1, 1] => (1, 1, hint_nhwc),
            [1, h, w] | [h, w] => (*h, *w, hint_nhwc),
            other => {
                return Err(EngineError::InvalidInput(format!(
                    "Unsupported StarDist prob output shape {:?}",
                    other
                )));
            }
        };

        // Respect `prob_is_nhwc` BEFORE matching ambiguous `[1, 32, 32, 32]` (e.g. 32x32 grid with
        // 32 rays), so NHWC outputs are always transposed to NCHW instead of silently scrambled!
        let (dist_nchw, n_rays) = if prob_is_nhwc {
            match dist_out.shape.as_slice() {
                [1, h, w, nr] if *h == prob_h && *w == prob_w && *nr >= 3 => (
                    transpose_nhwc_to_nchw_1(&dist_out.data, prob_h, prob_w, *nr),
                    *nr,
                ),
                [1, nr, h, w] if *h == prob_h && *w == prob_w && *nr >= 3 => {
                    (dist_out.data.clone(), *nr)
                }
                other => {
                    return Err(EngineError::InvalidInput(format!(
                        "Unsupported StarDist dist output shape {:?} (prob is {}x{} NHWC)",
                        other, prob_h, prob_w
                    )));
                }
            }
        } else {
            match dist_out.shape.as_slice() {
                [1, nr, h, w] if *h == prob_h && *w == prob_w && *nr >= 3 => {
                    (dist_out.data.clone(), *nr)
                }
                [1, h, w, nr] if *h == prob_h && *w == prob_w && *nr >= 3 => (
                    transpose_nhwc_to_nchw_1(&dist_out.data, prob_h, prob_w, *nr),
                    *nr,
                ),
                other => {
                    return Err(EngineError::InvalidInput(format!(
                        "Unsupported StarDist dist output shape {:?} (prob is {}x{} NCHW)",
                        other, prob_h, prob_w
                    )));
                }
            }
        };

        Ok(ExtractedStarDistTensors {
            prob: prob_out.data.clone(),
            dist: dist_nchw,
            height: prob_h,
            width: prob_w,
            n_rays,
        })
    }

    fn crop_stardist_result(
        mut seg: StarDist2DResult,
        target_h: usize,
        target_w: usize,
    ) -> StarDist2DResult {
        if seg.height <= target_h && seg.width <= target_w {
            return seg;
        }
        let crop_h = target_h.min(seg.height);
        let crop_w = target_w.min(seg.width);
        let mut new_labels = vec![0u32; crop_h * crop_w];
        for y in 0..crop_h {
            let src = y * seg.width;
            let dst = y * crop_w;
            new_labels[dst..dst + crop_w].copy_from_slice(&seg.labels[src..src + crop_w]);
        }
        seg.labels = new_labels;
        seg.height = crop_h;
        seg.width = crop_w;
        seg
    }

    /// Execute a verified StarDist 2D ONNX model via `tract-onnx` and decode star-convex instances.
    /// Automatically applies per-channel `(1.0, 99.8)` percentile normalization on raw non-negative
    /// 8-bit/16-bit images, supports both NCHW and legacy NHWC StarDist graphs, and handles
    /// strided `grid=(2, 2)` outputs cleanly.
    pub fn run_stardist_2d_onnx(
        model_bytes: &[u8],
        manifest: &OnnxModelManifest,
        input_nchw: &[f32],
        shape: [usize; 4],
        params: &StarDist2DParams,
    ) -> EngineResult<StarDist2DOnnxOutput> {
        let prepared = maybe_normalize_nchw_input(input_nchw, shape, 1.0, 99.8, 3)?;
        let use_nhwc_input = graph_input_prefers_nhwc(model_bytes, shape[1]);
        let exec = if use_nhwc_input {
            run_onnx_f32_nhwc_auto_pad16(model_bytes, manifest, &prepared, shape)?
        } else {
            run_onnx_f32_nchw_auto_pad16(model_bytes, manifest, &prepared, shape)?
        };
        let extracted = extract_stardist_tensors(&exec.outputs, use_nhwc_input)?;

        let mut eff_params = params.clone();
        if eff_params.grid_y == 1
            && eff_params.grid_x == 1
            && extracted.height > 0
            && extracted.width > 0
            && extracted.height < shape[2]
            && extracted.width < shape[3]
        {
            let sy = shape[2].div_ceil(extracted.height);
            let sx = shape[3].div_ceil(extracted.width);
            if sy == sx && (2..=8).contains(&sy) {
                eff_params.grid_y = sy;
                eff_params.grid_x = sx;
            }
        }

        let seg = decode_stardist_2d(
            &extracted.prob,
            &extracted.dist,
            extracted.height,
            extracted.width,
            extracted.n_rays,
            &eff_params,
        )?;
        let segmentation = if eff_params.grid_y > 1 || eff_params.grid_x > 1 {
            crop_stardist_result(seg, shape[2], shape[3])
        } else {
            seg
        };
        Ok(StarDist2DOnnxOutput {
            verified: exec.verified,
            segmentation,
        })
    }

    /// Execute a verified micro-SAM ONNX model via `tract-onnx` and decode prompted masks.
    pub fn run_microsam_onnx(
        model_bytes: &[u8],
        manifest: &OnnxModelManifest,
        input_nchw: &[f32],
        shape: [usize; 4],
        target_height: usize,
        target_width: usize,
        params: &MicroSamParams,
    ) -> EngineResult<MicroSamOnnxOutput> {
        let target_hw = target_height.checked_mul(target_width).ok_or_else(|| {
            EngineError::InvalidInput("micro-SAM target dimension overflow".to_string())
        })?;
        if target_height == 0 || target_width == 0 || target_hw > MAX_ONNX_TARGET_PIXELS {
            return Err(EngineError::InvalidInput(format!(
                "micro-SAM target dimensions {target_height}x{target_width} must be non-zero and <= {MAX_ONNX_TARGET_PIXELS} pixels"
            )));
        }
        let exec = run_onnx_f32_nchw(model_bytes, manifest, input_nchw, shape)?;
        if exec.outputs.is_empty() {
            return Err(EngineError::InvalidInput(
                "micro-SAM ONNX model produced 0 output tensors".to_string(),
            ));
        }

        let mask_out = &exec.outputs[0];
        let iou_scores: Option<&[f32]> = exec.outputs.get(1).map(|o| o.data.as_slice());

        let (logits_2d, logit_h, logit_w, predicted_iou) = match mask_out.shape.as_slice() {
            [1, 1, h, w] | [1, h, w] | [h, w] => {
                let pred_iou = iou_scores.and_then(|s| s.first().copied());
                (mask_out.data.as_slice(), *h, *w, pred_iou)
            }
            [1, m, h, w] if *m >= 1 => {
                // Choose the mask channel with highest finite predicted IoU (or channel 0).
                let best_idx = iou_scores
                    .and_then(|scores| {
                        scores
                            .iter()
                            .take(*m)
                            .enumerate()
                            .filter(|(_, s)| s.is_finite())
                            .max_by(|a, b| a.1.total_cmp(b.1))
                            .map(|(i, _)| i)
                    })
                    .unwrap_or(0);
                let hw = *h * *w;
                let pred_iou = iou_scores.and_then(|s| s.get(best_idx).copied());
                (
                    &mask_out.data[best_idx * hw..(best_idx + 1) * hw],
                    *h,
                    *w,
                    pred_iou,
                )
            }
            other => {
                return Err(EngineError::InvalidInput(format!(
                    "Unsupported micro-SAM logit output shape {:?}",
                    other
                )));
            }
        };

        let segmentation = decode_microsam_mask(
            logits_2d,
            logit_h,
            logit_w,
            target_height,
            target_width,
            predicted_iou,
            params,
        )?;

        Ok(MicroSamOnnxOutput {
            verified: exec.verified,
            segmentation,
        })
    }

    pub(super) struct InstanSegHeadSlices<'a> {
        pub(super) seed: &'a [f32],
        pub(super) offset_y: &'a [f32],
        pub(super) offset_x: &'a [f32],
        pub(super) sigma: &'a [f32],
    }

    pub(super) struct ExtractedInstanSegTensors<'a> {
        pub(super) nuclei: InstanSegHeadSlices<'a>,
        pub(super) cell_head: Option<InstanSegHeadSlices<'a>>,
        pub(super) height: usize,
        pub(super) width: usize,
    }

    fn extract_2d_plane_slice(out: &OnnxTensorOutput) -> EngineResult<(&[f32], usize, usize)> {
        match out.shape.as_slice() {
            [1, 1, h, w] | [1, h, w, 1] | [1, h, w] | [h, w] => Ok((out.data.as_slice(), *h, *w)),
            other => Err(EngineError::InvalidInput(format!(
                "Expected 2D spatial ONNX tensor shape [1,1,H,W]/[1,H,W]/[H,W], got {other:?}"
            ))),
        }
    }

    pub(super) fn extract_instanseg_tensors(
        outputs: &[OnnxTensorOutput],
    ) -> EngineResult<ExtractedInstanSegTensors<'_>> {
        if outputs.is_empty() {
            return Err(EngineError::InvalidInput(
                "InstanSeg 2D ONNX model produced 0 output tensors".to_string(),
            ));
        }

        if outputs.len() == 1 {
            let out = &outputs[0];
            match out.shape.as_slice() {
                [1, 4, h, w] => {
                    let hw = h.checked_mul(*w).ok_or_else(|| {
                        EngineError::InvalidInput("InstanSeg output size overflow".to_string())
                    })?;
                    let expected = hw.checked_mul(4).ok_or_else(|| {
                        EngineError::InvalidInput("InstanSeg output size overflow".to_string())
                    })?;
                    if out.data.len() < expected {
                        return Err(EngineError::DimensionMismatch {
                            expected: format!("1x4x{h}x{w} ({expected})"),
                            actual: out.data.len().to_string(),
                        });
                    }
                    return Ok(ExtractedInstanSegTensors {
                        nuclei: InstanSegHeadSlices {
                            seed: &out.data[0..hw],
                            offset_y: &out.data[hw..2 * hw],
                            offset_x: &out.data[2 * hw..3 * hw],
                            sigma: &out.data[3 * hw..4 * hw],
                        },
                        cell_head: None,
                        height: *h,
                        width: *w,
                    });
                }
                [1, 8, h, w] => {
                    let hw = h.checked_mul(*w).ok_or_else(|| {
                        EngineError::InvalidInput("InstanSeg output size overflow".to_string())
                    })?;
                    let expected = hw.checked_mul(8).ok_or_else(|| {
                        EngineError::InvalidInput("InstanSeg output size overflow".to_string())
                    })?;
                    if out.data.len() < expected {
                        return Err(EngineError::DimensionMismatch {
                            expected: format!("1x8x{h}x{w} ({expected})"),
                            actual: out.data.len().to_string(),
                        });
                    }
                    return Ok(ExtractedInstanSegTensors {
                        nuclei: InstanSegHeadSlices {
                            seed: &out.data[0..hw],
                            offset_y: &out.data[hw..2 * hw],
                            offset_x: &out.data[2 * hw..3 * hw],
                            sigma: &out.data[3 * hw..4 * hw],
                        },
                        cell_head: Some(InstanSegHeadSlices {
                            seed: &out.data[4 * hw..5 * hw],
                            offset_y: &out.data[5 * hw..6 * hw],
                            offset_x: &out.data[6 * hw..7 * hw],
                            sigma: &out.data[7 * hw..8 * hw],
                        }),
                        height: *h,
                        width: *w,
                    });
                }
                other => {
                    return Err(EngineError::InvalidInput(format!(
                        "Single-output InstanSeg 2D tensor must have shape [1, 4, H, W] or [1, 8, H, W], got {other:?}"
                    )));
                }
            }
        }

        if outputs.len() == 2 {
            match (outputs[0].shape.as_slice(), outputs[1].shape.as_slice()) {
                ([1, 4, h, w], [1, 4, h2, w2]) => {
                    if (h2, w2) != (h, w) {
                        return Err(EngineError::DimensionMismatch {
                            expected: format!("{h}x{w}"),
                            actual: format!("{h2}x{w2}"),
                        });
                    }
                    let hw = h.checked_mul(*w).ok_or_else(|| {
                        EngineError::InvalidInput("InstanSeg output size overflow".to_string())
                    })?;
                    let expected = hw.checked_mul(4).ok_or_else(|| {
                        EngineError::InvalidInput("InstanSeg output size overflow".to_string())
                    })?;
                    if outputs[0].data.len() < expected || outputs[1].data.len() < expected {
                        return Err(EngineError::DimensionMismatch {
                            expected: format!("2 x 1x4x{h}x{w} ({expected})"),
                            actual: format!(
                                "{} and {}",
                                outputs[0].data.len(),
                                outputs[1].data.len()
                            ),
                        });
                    }
                    return Ok(ExtractedInstanSegTensors {
                        nuclei: InstanSegHeadSlices {
                            seed: &outputs[0].data[0..hw],
                            offset_y: &outputs[0].data[hw..2 * hw],
                            offset_x: &outputs[0].data[2 * hw..3 * hw],
                            sigma: &outputs[0].data[3 * hw..4 * hw],
                        },
                        cell_head: Some(InstanSegHeadSlices {
                            seed: &outputs[1].data[0..hw],
                            offset_y: &outputs[1].data[hw..2 * hw],
                            offset_x: &outputs[1].data[2 * hw..3 * hw],
                            sigma: &outputs[1].data[3 * hw..4 * hw],
                        }),
                        height: *h,
                        width: *w,
                    });
                }
                (s0, s1) => {
                    return Err(EngineError::InvalidInput(format!(
                        "Two-output InstanSeg 2D tensors must both have shape [1, 4, H, W], got {s0:?} and {s1:?}"
                    )));
                }
            }
        }

        if outputs.len() == 4 {
            let (seed, h, w) = extract_2d_plane_slice(&outputs[0])?;
            let (oy, h1, w1) = extract_2d_plane_slice(&outputs[1])?;
            let (ox, h2, w2) = extract_2d_plane_slice(&outputs[2])?;
            let (sig, h3, w3) = extract_2d_plane_slice(&outputs[3])?;
            if (h1, w1) != (h, w) || (h2, w2) != (h, w) || (h3, w3) != (h, w) {
                return Err(EngineError::DimensionMismatch {
                    expected: format!("{h}x{w}"),
                    actual: format!("{h1}x{w1}, {h2}x{w2}, {h3}x{w3}"),
                });
            }
            return Ok(ExtractedInstanSegTensors {
                nuclei: InstanSegHeadSlices {
                    seed,
                    offset_y: oy,
                    offset_x: ox,
                    sigma: sig,
                },
                cell_head: None,
                height: h,
                width: w,
            });
        }

        if outputs.len() == 8 {
            let (n_seed, h, w) = extract_2d_plane_slice(&outputs[0])?;
            let (n_oy, h1, w1) = extract_2d_plane_slice(&outputs[1])?;
            let (n_ox, h2, w2) = extract_2d_plane_slice(&outputs[2])?;
            let (n_sig, h3, w3) = extract_2d_plane_slice(&outputs[3])?;
            let (c_seed, h4, w4) = extract_2d_plane_slice(&outputs[4])?;
            let (c_oy, h5, w5) = extract_2d_plane_slice(&outputs[5])?;
            let (c_ox, h6, w6) = extract_2d_plane_slice(&outputs[6])?;
            let (c_sig, h7, w7) = extract_2d_plane_slice(&outputs[7])?;
            for (hi, wi) in [
                (h1, w1),
                (h2, w2),
                (h3, w3),
                (h4, w4),
                (h5, w5),
                (h6, w6),
                (h7, w7),
            ] {
                if (hi, wi) != (h, w) {
                    return Err(EngineError::DimensionMismatch {
                        expected: format!("{h}x{w}"),
                        actual: format!("{hi}x{wi}"),
                    });
                }
            }
            return Ok(ExtractedInstanSegTensors {
                nuclei: InstanSegHeadSlices {
                    seed: n_seed,
                    offset_y: n_oy,
                    offset_x: n_ox,
                    sigma: n_sig,
                },
                cell_head: Some(InstanSegHeadSlices {
                    seed: c_seed,
                    offset_y: c_oy,
                    offset_x: c_ox,
                    sigma: c_sig,
                }),
                height: h,
                width: w,
            });
        }

        Err(EngineError::InvalidInput(format!(
            "Unsupported InstanSeg 2D output tensor count {} (expected 1 [1,4|8,H,W], 2 [1,4,H,W], 4 separate maps, or 8 separate maps)",
            outputs.len()
        )))
    }

    /// Execute a verified InstanSeg 2D ONNX model via `tract-onnx` and decode 1-head or 2-head instances.
    /// Automatically applies per-channel `(0.1, 99.9)` percentile normalization on raw non-negative
    /// 8-bit/16-bit images (1-ch fluorescence, 3-ch brightfield, or multiplex IF).
    pub fn run_instanseg_2d_onnx(
        model_bytes: &[u8],
        manifest: &OnnxModelManifest,
        input_nchw: &[f32],
        shape: [usize; 4],
        params: &InstanSeg2DParams,
    ) -> EngineResult<InstanSeg2DOnnxOutput> {
        let prepared =
            maybe_normalize_nchw_input(input_nchw, shape, 0.1, 99.9, MAX_ONNX_BATCH_CHANNELS)?;
        let exec = run_onnx_f32_nchw_auto_pad16(model_bytes, manifest, &prepared, shape)?;
        let ext = extract_instanseg_tensors(&exec.outputs)?;
        let effective_params = params.resolve_for_manifest(manifest);
        let segmentation = if let Some(cell) = ext.cell_head {
            decode_instanseg_2d_dual_head(
                ext.nuclei.seed,
                ext.nuclei.offset_y,
                ext.nuclei.offset_x,
                ext.nuclei.sigma,
                cell.seed,
                cell.offset_y,
                cell.offset_x,
                cell.sigma,
                ext.height,
                ext.width,
                &effective_params,
            )?
        } else {
            decode_instanseg_2d(
                ext.nuclei.seed,
                ext.nuclei.offset_y,
                ext.nuclei.offset_x,
                ext.nuclei.sigma,
                ext.height,
                ext.width,
                &effective_params,
            )?
        };
        Ok(InstanSeg2DOnnxOutput {
            verified: exec.verified,
            segmentation,
        })
    }

    struct ExtractedSpotiflowTensors<'a> {
        prob: &'a [f32],
        s0: &'a [f32],
        s1: &'a [f32],
        s2: &'a [f32],
        height: usize,
        width: usize,
    }

    fn extract_spotiflow_tensors(
        outputs: &[OnnxTensorOutput],
    ) -> EngineResult<ExtractedSpotiflowTensors<'_>> {
        if outputs.is_empty() {
            return Err(EngineError::InvalidInput(
                "Spotiflow 2D ONNX model produced 0 output tensors".to_string(),
            ));
        }

        if outputs.len() == 1 {
            let out = &outputs[0];
            if let [1, 4, h, w] = out.shape.as_slice() {
                let hw = h.checked_mul(*w).ok_or_else(|| {
                    EngineError::InvalidInput("Spotiflow output size overflow".to_string())
                })?;
                return Ok(ExtractedSpotiflowTensors {
                    prob: &out.data[0..hw],
                    s0: &out.data[hw..2 * hw],
                    s1: &out.data[2 * hw..3 * hw],
                    s2: &out.data[3 * hw..4 * hw],
                    height: *h,
                    width: *w,
                });
            }
            return Err(EngineError::InvalidInput(format!(
                "Single-output Spotiflow 2D tensor must have shape [1, 4, H, W], got {:?}",
                out.shape
            )));
        }

        if outputs.len() == 2 {
            let (prob, h, w) = extract_2d_plane_slice(&outputs[0])?;
            let flow = &outputs[1];
            if let [1, 3, fh, fw] = flow.shape.as_slice() {
                if *fh != h || *fw != w {
                    return Err(EngineError::DimensionMismatch {
                        expected: format!("{h}x{w}"),
                        actual: format!("{fh}x{fw}"),
                    });
                }
                let hw = h * w;
                return Ok(ExtractedSpotiflowTensors {
                    prob,
                    s0: &flow.data[0..hw],
                    s1: &flow.data[hw..2 * hw],
                    s2: &flow.data[2 * hw..3 * hw],
                    height: h,
                    width: w,
                });
            }
            return Err(EngineError::InvalidInput(format!(
                "Spotiflow 2D flow output tensor must have shape [1, 3, H, W], got {:?}",
                flow.shape
            )));
        }

        if outputs.len() == 4 {
            let (prob, h, w) = extract_2d_plane_slice(&outputs[0])?;
            let (s0, h1, w1) = extract_2d_plane_slice(&outputs[1])?;
            let (s1, h2, w2) = extract_2d_plane_slice(&outputs[2])?;
            let (s2, h3, w3) = extract_2d_plane_slice(&outputs[3])?;
            if (h1, w1) != (h, w) || (h2, w2) != (h, w) || (h3, w3) != (h, w) {
                return Err(EngineError::DimensionMismatch {
                    expected: format!("{h}x{w}"),
                    actual: format!("{h1}x{w1}, {h2}x{w2}, {h3}x{w3}"),
                });
            }
            return Ok(ExtractedSpotiflowTensors {
                prob,
                s0,
                s1,
                s2,
                height: h,
                width: w,
            });
        }

        Err(EngineError::InvalidInput(format!(
            "Unsupported Spotiflow 2D output tensor count {} (expected 1 [1,4,H,W], 2 [prob, flow], or 4)",
            outputs.len()
        )))
    }

    /// Execute a verified Spotiflow 2D ONNX model via `tract-onnx` and decode subpixel spots.
    /// Automatically applies per-channel `(1.0, 99.8)` percentile normalization on raw non-negative
    /// 8-bit/16-bit images.
    pub fn run_spotiflow_2d_onnx(
        model_bytes: &[u8],
        manifest: &OnnxModelManifest,
        input_nchw: &[f32],
        shape: [usize; 4],
        params: &Spotiflow2DParams,
    ) -> EngineResult<Spotiflow2DOnnxOutput> {
        let prepared = maybe_normalize_nchw_input(input_nchw, shape, 1.0, 99.8, 3)?;
        let exec = run_onnx_f32_nchw_auto_pad16(model_bytes, manifest, &prepared, shape)?;
        let ext = extract_spotiflow_tensors(&exec.outputs)?;
        let detection = decode_spotiflow_2d_with_params(
            ext.prob, ext.s0, ext.s1, ext.s2, ext.height, ext.width, params,
        )?;
        Ok(Spotiflow2DOnnxOutput {
            verified: exec.verified,
            detection,
        })
    }

    /// Execute a verified Image-to-Image 2D restoration/denoising ONNX model (e.g. CAREamics N2V2)
    /// via `tract-onnx` and report the restored plane + deterministic SNR delta in dB.
    pub fn run_image_to_image_2d_onnx(
        model_bytes: &[u8],
        manifest: &OnnxModelManifest,
        input_nchw: &[f32],
        shape: [usize; 4],
    ) -> EngineResult<ImageToImage2DOnnxOutput> {
        let exec = run_onnx_f32_nchw_auto_pad16(model_bytes, manifest, input_nchw, shape)?;
        if exec.outputs.is_empty() {
            return Err(EngineError::InvalidInput(
                "Image-to-Image 2D ONNX model produced 0 output tensors".to_string(),
            ));
        }
        let out = &exec.outputs[0];
        let (restored, height, width) = match out.shape.as_slice() {
            [1, 1, h, w] | [1, h, w, 1] | [1, h, w] | [h, w] => (out.data.to_vec(), *h, *w),
            [1, c, h, w] => {
                return Err(EngineError::InvalidInput(format!(
                    "Image-to-Image 2D requires single-channel output (c == 1), got shape [1, {c}, {h}, {w}]"
                )));
            }
            other => {
                return Err(EngineError::InvalidInput(format!(
                    "Unsupported Image-to-Image 2D output shape {other:?}"
                )));
            }
        };

        let input_hw = shape[2].saturating_mul(shape[3]);
        let snr_delta_db = if shape[1] == 1
            && height == shape[2]
            && width == shape[3]
            && input_nchw.len() == input_hw
        {
            estimate_snr_delta_db(input_nchw, &restored, height, width)
        } else {
            0.0
        };

        Ok(ImageToImage2DOnnxOutput {
            verified: exec.verified,
            width,
            height,
            restored_plane: restored,
            restored_snr_delta_db: snr_delta_db,
        })
    }

    struct ExtractedBoundaryWatershedTensors {
        fg: Vec<f32>,
        interior: Vec<f32>,
        boundary: Vec<f32>,
        height: usize,
        width: usize,
    }

    fn extract_boundary_watershed_tensors(
        outputs: &[OnnxTensorOutput],
    ) -> EngineResult<ExtractedBoundaryWatershedTensors> {
        if outputs.is_empty() {
            return Err(EngineError::InvalidInput(
                "BoundaryWatershed 2D ONNX model produced 0 output tensors".to_string(),
            ));
        }
        if outputs.len() == 1 {
            let out = &outputs[0];
            match out.shape.as_slice() {
                [1, 2, h, w] => {
                    let hw = h.checked_mul(*w).ok_or_else(|| {
                        EngineError::InvalidInput(
                            "BoundaryWatershed output size overflow".to_string(),
                        )
                    })?;
                    let fg = out.data[0..hw].to_vec();
                    let boundary = out.data[hw..2 * hw].to_vec();
                    return Ok(ExtractedBoundaryWatershedTensors {
                        interior: fg.clone(),
                        fg,
                        boundary,
                        height: *h,
                        width: *w,
                    });
                }
                [1, 3, h, w] => {
                    // 3-class [background, interior, boundary]
                    let hw = h.checked_mul(*w).ok_or_else(|| {
                        EngineError::InvalidInput(
                            "BoundaryWatershed output size overflow".to_string(),
                        )
                    })?;
                    let interior = out.data[hw..2 * hw].to_vec();
                    let boundary = out.data[2 * hw..3 * hw].to_vec();
                    let mut fg = Vec::with_capacity(hw);
                    for i in 0..hw {
                        let iv = if interior[i].is_finite() {
                            interior[i]
                        } else {
                            0.0
                        };
                        let bv = if boundary[i].is_finite() {
                            boundary[i]
                        } else {
                            0.0
                        };
                        fg.push((iv + bv).clamp(0.0, 1.0));
                    }
                    return Ok(ExtractedBoundaryWatershedTensors {
                        fg,
                        interior,
                        boundary,
                        height: *h,
                        width: *w,
                    });
                }
                other => {
                    return Err(EngineError::InvalidInput(format!(
                        "Single-output BoundaryWatershed 2D tensor must have shape [1, 2, H, W] or [1, 3, H, W], got {other:?}"
                    )));
                }
            }
        }
        if outputs.len() >= 2 {
            let (fg, h, w) = extract_2d_plane_slice(&outputs[0])?;
            let (bd, h1, w1) = extract_2d_plane_slice(&outputs[1])?;
            if (h1, w1) != (h, w) {
                return Err(EngineError::DimensionMismatch {
                    expected: format!("{h}x{w}"),
                    actual: format!("{h1}x{w1}"),
                });
            }
            let fg_vec = fg.to_vec();
            return Ok(ExtractedBoundaryWatershedTensors {
                interior: fg_vec.clone(),
                fg: fg_vec,
                boundary: bd.to_vec(),
                height: h,
                width: w,
            });
        }
        Err(EngineError::InvalidInput(
            "Unable to extract BoundaryWatershed foreground and boundary tensors".to_string(),
        ))
    }

    /// Execute a verified Boundary-Watershed 2D ONNX model (e.g. PanSeg 2D) via `tract-onnx`.
    /// Automatically applies per-channel `(0.1, 99.9)` percentile normalization on raw non-negative
    /// 8-bit/16-bit images.
    pub fn run_boundary_watershed_2d_onnx(
        model_bytes: &[u8],
        manifest: &OnnxModelManifest,
        input_nchw: &[f32],
        shape: [usize; 4],
        params: &BoundaryWatershed2DParams,
    ) -> EngineResult<BoundaryWatershed2DOnnxOutput> {
        let prepared = maybe_normalize_nchw_input(input_nchw, shape, 0.1, 99.9, 3)?;
        let exec = run_onnx_f32_nchw_auto_pad16(model_bytes, manifest, &prepared, shape)?;
        let ext = extract_boundary_watershed_tensors(&exec.outputs)?;
        let segmentation = decode_boundary_watershed_2d_with_interior(
            &ext.fg,
            &ext.interior,
            &ext.boundary,
            ext.height,
            ext.width,
            params,
        )?;
        Ok(BoundaryWatershed2DOnnxOutput {
            verified: exec.verified,
            segmentation,
        })
    }

    /// Unified verified native ONNX execution entrypoint for all 6 Tier A 2D tasks
    /// (`StarDist2d`, `MicroSamMask`, `InstanSeg2d`, `Spotiflow2d`, `ImageToImage2d`,
    /// `BoundaryWatershed2d`) via pure-Rust `tract-onnx`.
    pub fn run_onnx_segmentation_from_bytes(
        model_bytes: &[u8],
        manifest: &OnnxModelManifest,
        task: OnnxSegmentationTask,
        input_nchw: &[f32],
        shape: [usize; 4],
        params: &OnnxSegmentationParams,
    ) -> EngineResult<OnnxSegmentationResult> {
        match task {
            OnnxSegmentationTask::StarDist2d => {
                let p = params.stardist.clone().unwrap_or_default();
                let out = run_stardist_2d_onnx(model_bytes, manifest, input_nchw, shape, &p)?;
                Ok(OnnxSegmentationResult {
                    task,
                    verified: out.verified,
                    width: out.segmentation.width,
                    height: out.segmentation.height,
                    object_count: out.segmentation.object_count,
                    label_map: out.segmentation.labels.clone(),
                    spots: Vec::new(),
                    restored_plane: None,
                    restored_snr_delta_db: None,
                    stardist: Some(out.segmentation),
                    microsam: None,
                    instanseg: None,
                    boundary_watershed: None,
                })
            }
            OnnxSegmentationTask::MicroSamMask => {
                let p = params.microsam.clone().unwrap_or_default();
                let target_h = params.target_height.unwrap_or(shape[2]);
                let target_w = params.target_width.unwrap_or(shape[3]);
                let out = run_microsam_onnx(
                    model_bytes,
                    manifest,
                    input_nchw,
                    shape,
                    target_h,
                    target_w,
                    &p,
                )?;
                Ok(OnnxSegmentationResult {
                    task,
                    verified: out.verified,
                    width: out.segmentation.width,
                    height: out.segmentation.height,
                    object_count: out.segmentation.object_count,
                    label_map: out.segmentation.labels.clone(),
                    spots: Vec::new(),
                    restored_plane: None,
                    restored_snr_delta_db: None,
                    stardist: None,
                    microsam: Some(out.segmentation),
                    instanseg: None,
                    boundary_watershed: None,
                })
            }
            OnnxSegmentationTask::InstanSeg2d => {
                let p = params.instanseg.clone().unwrap_or_default();
                let out = run_instanseg_2d_onnx(model_bytes, manifest, input_nchw, shape, &p)?;
                Ok(OnnxSegmentationResult {
                    task,
                    verified: out.verified,
                    width: out.segmentation.width,
                    height: out.segmentation.height,
                    object_count: out.segmentation.object_count,
                    label_map: out.segmentation.labels.clone(),
                    spots: Vec::new(),
                    restored_plane: None,
                    restored_snr_delta_db: None,
                    stardist: None,
                    microsam: None,
                    instanseg: Some(out.segmentation),
                    boundary_watershed: None,
                })
            }
            OnnxSegmentationTask::Spotiflow2d => {
                let p = params.spotiflow.clone().unwrap_or_default();
                let out = run_spotiflow_2d_onnx(model_bytes, manifest, input_nchw, shape, &p)?;
                Ok(OnnxSegmentationResult {
                    task,
                    verified: out.verified,
                    width: out.detection.width,
                    height: out.detection.height,
                    object_count: out.detection.spot_count,
                    label_map: out.detection.labels,
                    spots: out.detection.spots,
                    restored_plane: None,
                    restored_snr_delta_db: None,
                    stardist: None,
                    microsam: None,
                    instanseg: None,
                    boundary_watershed: None,
                })
            }
            OnnxSegmentationTask::ImageToImage2d => {
                let out = run_image_to_image_2d_onnx(model_bytes, manifest, input_nchw, shape)?;
                Ok(OnnxSegmentationResult {
                    task,
                    verified: out.verified,
                    width: out.width,
                    height: out.height,
                    object_count: 0,
                    label_map: Vec::new(),
                    spots: Vec::new(),
                    restored_plane: Some(out.restored_plane),
                    restored_snr_delta_db: Some(out.restored_snr_delta_db),
                    stardist: None,
                    microsam: None,
                    instanseg: None,
                    boundary_watershed: None,
                })
            }
            OnnxSegmentationTask::BoundaryWatershed2d => {
                let p = params.boundary_watershed.clone().unwrap_or_default();
                let out =
                    run_boundary_watershed_2d_onnx(model_bytes, manifest, input_nchw, shape, &p)?;
                Ok(OnnxSegmentationResult {
                    task,
                    verified: out.verified,
                    width: out.segmentation.width,
                    height: out.segmentation.height,
                    object_count: out.segmentation.object_count,
                    label_map: out.segmentation.labels.clone(),
                    spots: Vec::new(),
                    restored_plane: None,
                    restored_snr_delta_db: None,
                    stardist: None,
                    microsam: None,
                    instanseg: None,
                    boundary_watershed: Some(out.segmentation),
                })
            }
            OnnxSegmentationTask::Nuclei25dOrthoStitch
            | OnnxSegmentationTask::Nuclei3dBoundaryOffset
            | OnnxSegmentationTask::Spotiflow3d
            | OnnxSegmentationTask::ImageToImage3d => Err(EngineError::InvalidInput(format!(
                "Task {:?} requires 5D/3D volume execution via run_onnx_f32_ncdhw and its dedicated 3D decoder",
                task
            ))),
            OnnxSegmentationTask::Sam2InteractivePrompt => Err(EngineError::InvalidInput(
                "Task Sam2InteractivePrompt requires multi-input cached-embedding execution via pixelogy-ort and decode_sam2_prompt".to_string(),
            )),
            OnnxSegmentationTask::TrackastraLink => Err(EngineError::InvalidInput(
                "Task TrackastraLink requires multi-input graph execution via pixelogy-ort".to_string(),
            )),
            OnnxSegmentationTask::GelBands2d
            | OnnxSegmentationTask::ScratchWound2d
            | OnnxSegmentationTask::VirtualStain2d => Err(EngineError::InvalidInput(format!(
                "Task {:?} uses dedicated raw ONNX tensor execution via run_onnx_f32_nchw or pixelogy-ort",
                task
            ))),
        }
    }
}

#[cfg(all(not(target_arch = "wasm32"), not(target_os = "ios")))]
pub use native_runtime::{
    crop_onnx_outputs_2d, maybe_normalize_nchw_input, reflect_pad_nchw_2d,
    run_boundary_watershed_2d_onnx, run_image_to_image_2d_onnx, run_instanseg_2d_onnx,
    run_microsam_onnx, run_onnx_f32_ncdhw, run_onnx_f32_nchw, run_onnx_f32_nchw_auto_pad16,
    run_onnx_segmentation_from_bytes, run_spotiflow_2d_onnx, run_stardist_2d_onnx,
    CompiledTractNchwPlan,
};

// ---------------------------------------------------------------------------
// 6. Pure-Rust InstanSeg 2D Decoder (Native + WASM 0-bit parity)
// ---------------------------------------------------------------------------

/// Deterministic per-channel percentile normalization (defaults in InstanSeg: `p_low = 0.1`, `p_high = 99.9`).
pub fn normalize_percentile_channel(
    plane: &[f32],
    p_low: f32,
    p_high: f32,
) -> EngineResult<Vec<f32>> {
    if plane.is_empty() {
        return Err(EngineError::EmptyData(
            "normalize_percentile_channel input plane cannot be empty".to_string(),
        ));
    }
    if !p_low.is_finite()
        || !p_high.is_finite()
        || !(0.0..=100.0).contains(&p_low)
        || !(0.0..=100.0).contains(&p_high)
        || p_low >= p_high
    {
        return Err(EngineError::InvalidInput(format!(
            "Invalid percentiles p_low={p_low}, p_high={p_high} (require 0 <= p_low < p_high <= 100)"
        )));
    }

    let mut finite_vals: Vec<f32> = plane.iter().copied().filter(|v| v.is_finite()).collect();
    if finite_vals.is_empty() {
        return Ok(vec![0.0f32; plane.len()]);
    }
    finite_vals.sort_by(f32::total_cmp);

    let quantile = |pct: f32| -> f64 {
        let n = finite_vals.len();
        if n == 1 {
            return f64::from(finite_vals[0]);
        }
        let pos = (f64::from(pct) / 100.0) * ((n - 1) as f64);
        let lo = libm::floor(pos) as usize;
        let hi = (lo + 1).min(n - 1);
        let frac = pos - (lo as f64);
        let a = f64::from(finite_vals[lo]);
        let b = f64::from(finite_vals[hi]);
        a + frac * (b - a)
    };

    let mut lo = quantile(p_low);
    let mut hi = quantile(p_high);
    let mut span = hi - lo;
    if span <= 1e-12 {
        // Fallback for ultra-sparse fields (e.g. diffraction-limited spots occupying < 0.1% of
        // pixels where p_high == p_low) while keeping truly constant planes at 0.0.
        let raw_lo = f64::from(finite_vals[0]);
        let raw_hi = f64::from(finite_vals[finite_vals.len() - 1]);
        if raw_hi - raw_lo <= 1e-12 {
            return Ok(vec![0.0f32; plane.len()]);
        }
        lo = raw_lo;
        hi = raw_hi;
        span = hi - lo;
    }

    Ok(plane
        .iter()
        .map(|&v| {
            if v.is_finite() {
                (((f64::from(v) - lo) / span).clamp(0.0, 1.0)) as f32
            } else {
                0.0
            }
        })
        .collect())
}

/// Apply `normalize_percentile_channel` independently to every `(n, c)` 2D plane of an NCHW tensor.
pub fn normalize_nchw_percentile(
    input_nchw: &[f32],
    shape: [usize; 4],
    p_low: f32,
    p_high: f32,
) -> EngineResult<Vec<f32>> {
    let [n, c, h, w] = shape;
    if n == 0 || c == 0 || h == 0 || w == 0 {
        return Err(EngineError::InvalidInput(format!(
            "normalize_nchw_percentile: shape dimensions must be > 0, got {:?}",
            shape
        )));
    }
    let hw = h.checked_mul(w).ok_or_else(|| {
        EngineError::InvalidInput("normalize_nchw_percentile: spatial size overflow".to_string())
    })?;
    let nc = n.checked_mul(c).ok_or_else(|| {
        EngineError::InvalidInput(
            "normalize_nchw_percentile: batch*channel size overflow".to_string(),
        )
    })?;
    let total = nc.checked_mul(hw).ok_or_else(|| {
        EngineError::InvalidInput("normalize_nchw_percentile: tensor size overflow".to_string())
    })?;
    if input_nchw.len() != total {
        return Err(EngineError::DimensionMismatch {
            expected: format!("{n}x{c}x{h}x{w} ({total})"),
            actual: input_nchw.len().to_string(),
        });
    }
    let mut out = Vec::with_capacity(total);
    for p in 0..nc {
        let slice = &input_nchw[p * hw..(p + 1) * hw];
        let norm_plane = normalize_percentile_channel(slice, p_low, p_high)?;
        out.extend_from_slice(&norm_plane);
    }
    Ok(out)
}

/// Decoding coordinate/channel convention for `decode_instanseg_2d`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum InstanSegDecodeMode {
    /// Automatically resolve convention from model manifest when invoked via
    /// `run_instanseg_2d_onnx` (upstream Track B `instanseg-2d-*` models from
    /// `github.com/instanseg/instanseg` -> `UpstreamInstanSeg`; first-party `pixelogy-*`
    /// and generic models -> `NativePixelogy`). When passed directly to `decode_instanseg_2d`
    /// without a manifest, behaves 0-bit identically to `NativePixelogy`.
    #[default]
    Auto,
    /// First-party Pixelogy convention: `[seed, offset_y, offset_x, sigma]` in direct pixel
    /// units (`coord_scale = 1.0`, `sigma_scale = 1.0`, no seed foreground gate).
    #[serde(alias = "native", alias = "pixelogy", alias = "pixelogy_native")]
    NativePixelogy,
    /// Upstream InstanSeg Track B ONNX convention (`github.com/instanseg/instanseg`):
    /// exported channel order `[seed, offset_x, offset_y, sigma]`, linear coordinate grid step
    /// `coord_scale = 0.25` (`64/256` units per pixel, equivalent to 4x pixel offset scaling),
    /// bandwidth scale `sigma_scale = 2.0`, and foreground seed gating (`0.02`).
    #[serde(
        rename = "upstream_instanseg",
        alias = "upstream_instan_seg",
        alias = "upstream",
        alias = "instanseg_upstream",
        alias = "upstream_instanseg_2d",
        alias = "track_b"
    )]
    UpstreamInstanSeg,
}

/// Channel layout of a 4-channel InstanSeg 2D head `[C0, C1, C2, C3]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum InstanSegChannelOrder {
    /// First-party Pixelogy layout: `[seed, offset_y, offset_x, sigma]`.
    #[default]
    #[serde(rename = "seed_offset_y_offset_x_sigma", alias = "syxs")]
    SeedOffsetYOffsetXSigma,
    /// Upstream InstanSeg Track B exported layout: `[seed, offset_x, offset_y, sigma]`.
    #[serde(rename = "seed_offset_x_offset_y_sigma", alias = "sxys")]
    SeedOffsetXOffsetYSigma,
    /// Raw upstream layout before export reordering: `[offset_x, offset_y, sigma, seed]`.
    #[serde(rename = "offset_x_offset_y_sigma_seed", alias = "xyss")]
    OffsetXOffsetYSigmaSeed,
    /// Alternative raw layout: `[offset_y, offset_x, sigma, seed]`.
    #[serde(rename = "offset_y_offset_x_sigma_seed", alias = "yxss")]
    OffsetYOffsetXSigmaSeed,
}

/// Configuration parameters for `decode_instanseg_2d`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InstanSeg2DParams {
    #[serde(default = "default_instanseg_seed_threshold", alias = "seed_thresh")]
    pub seed_threshold: f32,
    #[serde(default = "default_instanseg_cluster_threshold")]
    pub cluster_threshold: f32,
    #[serde(default = "default_min_area_px")]
    pub min_area_px: usize,
    #[serde(default = "default_instanseg_max_cluster_radius")]
    pub max_cluster_radius_px: usize,
    #[serde(default = "default_instanseg_min_sigma", alias = "sigma_px")]
    pub min_sigma: f32,
    #[serde(default = "default_max_instances")]
    pub max_instances: usize,
    /// Set to true if the network predicts `log(sigma)` rather than direct positive `sigma`.
    #[serde(default)]
    pub sigma_is_log: bool,
    /// Decoding preset mode (`auto`, `native_pixelogy`, or `upstream_instanseg`).
    #[serde(default)]
    pub decode_mode: InstanSegDecodeMode,
    /// Spatial coordinate grid step per pixel (`1.0` for direct pixel-unit offsets;
    /// `0.25` = `64/256` for upstream InstanSeg linear coordinate maps).
    /// When `None`, defaults to `0.25` under `UpstreamInstanSeg` and `1.0` otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coord_scale: Option<f32>,
    /// Multiplicative bandwidth factor applied to predicted `sigma` in embedding units.
    /// When `None`, defaults to `2.0` under `UpstreamInstanSeg` and `1.0` otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sigma_scale: Option<f32>,
    /// Channel ordering of the 4 channels passed to `decode_instanseg_2d`.
    /// When `None`, defaults to `SeedOffsetXOffsetYSigma` under `UpstreamInstanSeg` and
    /// `SeedOffsetYOffsetXSigma` otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub channel_order: Option<InstanSegChannelOrder>,
    /// Optional minimum seed/foreground score required for a pixel to join a cluster
    /// (`0.0` disables foreground gating). When `None`, defaults to `0.02` under
    /// `UpstreamInstanSeg` and `0.0` otherwise.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub foreground_seed_threshold: Option<f32>,
}

fn default_instanseg_seed_threshold() -> f32 {
    0.5
}
fn default_instanseg_cluster_threshold() -> f32 {
    0.5
}
fn default_instanseg_max_cluster_radius() -> usize {
    32
}
fn default_instanseg_min_sigma() -> f32 {
    0.5
}

const UPSTREAM_INSTANSEG_COORD_SCALE: f32 = 0.25;
const UPSTREAM_INSTANSEG_SIGMA_SCALE: f32 = 2.0;
const UPSTREAM_INSTANSEG_FG_SEED_THRESHOLD: f32 = 0.02;

impl Default for InstanSeg2DParams {
    fn default() -> Self {
        Self {
            seed_threshold: default_instanseg_seed_threshold(),
            cluster_threshold: default_instanseg_cluster_threshold(),
            min_area_px: default_min_area_px(),
            max_cluster_radius_px: default_instanseg_max_cluster_radius(),
            min_sigma: default_instanseg_min_sigma(),
            max_instances: default_max_instances(),
            sigma_is_log: false,
            decode_mode: InstanSegDecodeMode::Auto,
            coord_scale: None,
            sigma_scale: None,
            channel_order: None,
            foreground_seed_threshold: None,
        }
    }
}

impl InstanSeg2DParams {
    /// Preset for first-party MIT Pixelogy 2D InstanSeg models (`pixelogy-nuclei-2d-*`,
    /// `pixelogy-cells-2d-dual`). Produces 0-bit identical masks to legacy `Default::default()`.
    pub fn native_pixelogy() -> Self {
        Self {
            decode_mode: InstanSegDecodeMode::NativePixelogy,
            ..Self::default()
        }
    }

    /// Preset for upstream Apache-2.0 Track B InstanSeg ONNX packs
    /// (`instanseg-2d-single-channel-nuclei-onnx`, `instanseg-2d-brightfield-nuclei-onnx`,
    /// `instanseg-2d-multiplex-if-cells-onnx`).
    pub fn upstream_instanseg() -> Self {
        Self {
            decode_mode: InstanSegDecodeMode::UpstreamInstanSeg,
            ..Self::default()
        }
    }

    /// Resolve `InstanSegDecodeMode::Auto` against a verified ONNX model manifest.
    /// Explicit `NativePixelogy` or `UpstreamInstanSeg` modes are preserved untouched.
    pub fn resolve_for_manifest(&self, manifest: &OnnxModelManifest) -> Self {
        let mut resolved = self.clone();
        if resolved.decode_mode == InstanSegDecodeMode::Auto {
            let id_low = manifest.id.to_ascii_lowercase();
            let src_low = manifest.source_url.to_ascii_lowercase();
            let is_upstream_track_b = src_low.contains("github.com/instanseg/instanseg")
                && id_low.starts_with("instanseg-2d-");
            resolved.decode_mode = if is_upstream_track_b {
                InstanSegDecodeMode::UpstreamInstanSeg
            } else {
                InstanSegDecodeMode::NativePixelogy
            };
        }
        resolved
    }

    /// Effective 4-channel layout after applying `decode_mode` defaults and explicit overrides.
    pub fn effective_channel_order(&self) -> InstanSegChannelOrder {
        self.channel_order.unwrap_or(match self.decode_mode {
            InstanSegDecodeMode::UpstreamInstanSeg => {
                InstanSegChannelOrder::SeedOffsetXOffsetYSigma
            }
            InstanSegDecodeMode::Auto | InstanSegDecodeMode::NativePixelogy => {
                InstanSegChannelOrder::SeedOffsetYOffsetXSigma
            }
        })
    }

    /// Effective coordinate grid step per pixel (`0.25` for upstream InstanSeg, `1.0` for Pixelogy).
    pub fn effective_coord_scale(&self) -> f32 {
        self.coord_scale.unwrap_or(match self.decode_mode {
            InstanSegDecodeMode::UpstreamInstanSeg => UPSTREAM_INSTANSEG_COORD_SCALE,
            InstanSegDecodeMode::Auto | InstanSegDecodeMode::NativePixelogy => 1.0,
        })
    }

    /// Effective embedding bandwidth multiplier (`2.0` for upstream InstanSeg, `1.0` for Pixelogy).
    pub fn effective_sigma_scale(&self) -> f32 {
        self.sigma_scale.unwrap_or(match self.decode_mode {
            InstanSegDecodeMode::UpstreamInstanSeg => UPSTREAM_INSTANSEG_SIGMA_SCALE,
            InstanSegDecodeMode::Auto | InstanSegDecodeMode::NativePixelogy => 1.0,
        })
    }

    /// Effective minimum foreground seed score (`0.02` for upstream InstanSeg, `0.0` disabled for Pixelogy).
    pub fn effective_foreground_seed_threshold(&self) -> f32 {
        self.foreground_seed_threshold
            .unwrap_or(match self.decode_mode {
                InstanSegDecodeMode::UpstreamInstanSeg => UPSTREAM_INSTANSEG_FG_SEED_THRESHOLD,
                InstanSegDecodeMode::Auto | InstanSegDecodeMode::NativePixelogy => 0.0,
            })
    }
}

/// Single decoded InstanSeg 2D instance.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InstanSeg2DInstance {
    pub id: u32,
    pub seed_y: usize,
    pub seed_x: usize,
    pub seed_score: f32,
    pub sigma: f32,
    pub centroid_x: f64,
    pub centroid_y: f64,
    pub area_px: usize,
}

/// Complete output of `decode_instanseg_2d` (1-head nuclei or 2-head nuclei + whole-cell).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InstanSeg2DResult {
    pub width: usize,
    pub height: usize,
    /// Primary instance label map (`0` = background, `1..=object_count`).
    pub labels: Vec<u32>,
    pub instances: Vec<InstanSeg2DInstance>,
    pub object_count: u32,
    /// Optional secondary whole-cell label map for 2-head (nuclei + cell) InstanSeg models.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cell_labels: Option<Vec<u32>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cell_object_count: Option<u32>,
    /// Optional per-instance metadata for the whole-cell head in 2-head InstanSeg models,
    /// with IDs aligned to `cell_labels` (`1..=P` paired with `instances`, `P+1..=M` unpaired).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cell_instances: Option<Vec<InstanSeg2DInstance>>,
}

/// Verified InstanSeg 2D end-to-end ONNX segmentation output.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InstanSeg2DOnnxOutput {
    pub verified: VerifiedModelDigest,
    pub segmentation: InstanSeg2DResult,
}

fn find_3x3_local_maxima(
    map: &[f32],
    height: usize,
    width: usize,
    thresh: f32,
) -> Vec<(usize, usize, f32)> {
    let mut peaks = Vec::new();
    for y in 0..height {
        let y0 = y.saturating_sub(1);
        let y1 = (y + 1).min(height - 1);
        for x in 0..width {
            let val = map[y * width + x];
            if !val.is_finite() || val < thresh {
                continue;
            }
            let x0 = x.saturating_sub(1);
            let x1 = (x + 1).min(width - 1);
            let mut is_max = true;
            'nbr: for ny in y0..=y1 {
                let row = ny * width;
                for nx in x0..=x1 {
                    if ny == y && nx == x {
                        continue;
                    }
                    let nv = map[row + nx];
                    if !nv.is_finite() {
                        continue;
                    }
                    if nv > val || (nv == val && (ny, nx) < (y, x)) {
                        is_max = false;
                        break 'nbr;
                    }
                }
            }
            if is_max {
                peaks.push((y, x, val));
            }
        }
    }
    peaks
}

/// Pure-Rust InstanSeg 2D post-processor:
/// remaps `(ch0, ch1, ch2, ch3)` according to `params.effective_channel_order()`,
/// finds 3x3 local maxima in `seed_map` above `seed_threshold`, scales offsets and bandwidths
/// by `coord_scale` / `sigma_scale` (preserving 0-bit parity at `coord_scale = 1.0, sigma_scale = 1.0`),
/// clusters pixels whose shifted coordinates achieve Gaussian affinity
/// `exp(-dist^2 / (2 * sigma^2)) >= cluster_threshold` within a bounded O(N) radius,
/// enforces 4-connected instance masks, and compacts instance IDs to `1..=object_count`.
pub fn decode_instanseg_2d(
    ch0: &[f32],
    ch1: &[f32],
    ch2: &[f32],
    ch3: &[f32],
    height: usize,
    width: usize,
    params: &InstanSeg2DParams,
) -> EngineResult<InstanSeg2DResult> {
    if height == 0 || width == 0 {
        return Err(EngineError::InvalidInput(
            "InstanSeg 2D height and width must be > 0".to_string(),
        ));
    }
    let hw = height
        .checked_mul(width)
        .ok_or_else(|| EngineError::InvalidInput("InstanSeg 2D grid size overflow".to_string()))?;
    if hw > MAX_ONNX_TARGET_PIXELS {
        return Err(EngineError::InvalidInput(format!(
            "InstanSeg 2D pixel count {height}x{width} ({hw}) exceeds maximum {MAX_ONNX_TARGET_PIXELS}"
        )));
    }
    let (seed_map, offset_y, offset_x, sigma_map) = match params.effective_channel_order() {
        InstanSegChannelOrder::SeedOffsetYOffsetXSigma => (ch0, ch1, ch2, ch3),
        InstanSegChannelOrder::SeedOffsetXOffsetYSigma => (ch0, ch2, ch1, ch3),
        InstanSegChannelOrder::OffsetXOffsetYSigmaSeed => (ch3, ch1, ch0, ch2),
        InstanSegChannelOrder::OffsetYOffsetXSigmaSeed => (ch3, ch0, ch1, ch2),
    };
    for (name, slice) in [
        ("seed_map", seed_map),
        ("offset_y", offset_y),
        ("offset_x", offset_x),
        ("sigma_map", sigma_map),
    ] {
        if slice.len() != hw {
            return Err(EngineError::DimensionMismatch {
                expected: format!("{name}: {height}x{width} ({hw})"),
                actual: slice.len().to_string(),
            });
        }
    }
    if !params.seed_threshold.is_finite() || !(0.0..=1.0).contains(&params.seed_threshold) {
        return Err(EngineError::InvalidInput(format!(
            "seed_threshold must be finite in [0, 1], got {}",
            params.seed_threshold
        )));
    }
    if !params.cluster_threshold.is_finite()
        || params.cluster_threshold <= 0.0
        || params.cluster_threshold > 1.0
    {
        return Err(EngineError::InvalidInput(format!(
            "cluster_threshold must be finite in (0, 1], got {}",
            params.cluster_threshold
        )));
    }
    if !params.min_sigma.is_finite() || params.min_sigma <= 0.0 {
        return Err(EngineError::InvalidInput(format!(
            "min_sigma must be finite and > 0, got {}",
            params.min_sigma
        )));
    }
    let coord_scale = params.effective_coord_scale();
    if !coord_scale.is_finite() || coord_scale <= 0.0 {
        return Err(EngineError::InvalidInput(format!(
            "coord_scale must be finite and > 0, got {coord_scale}"
        )));
    }
    let sigma_scale = params.effective_sigma_scale();
    if !sigma_scale.is_finite() || sigma_scale <= 0.0 {
        return Err(EngineError::InvalidInput(format!(
            "sigma_scale must be finite and > 0, got {sigma_scale}"
        )));
    }
    let fg_seed_thresh = params.effective_foreground_seed_threshold();
    if !fg_seed_thresh.is_finite() || !(0.0..=1.0).contains(&fg_seed_thresh) {
        return Err(EngineError::InvalidInput(format!(
            "foreground_seed_threshold must be finite in [0, 1], got {fg_seed_thresh}"
        )));
    }

    let unit_coord_scale = coord_scale == 1.0;
    let inv_coord_scale = if unit_coord_scale {
        1.0
    } else {
        1.0 / f64::from(coord_scale)
    };
    let sigma_scale_f64 = f64::from(sigma_scale);
    let unit_sigma_factor = unit_coord_scale && sigma_scale == 1.0;
    let sigma_to_px_factor = if unit_sigma_factor {
        1.0
    } else {
        sigma_scale_f64 * inv_coord_scale
    };

    let mut raw_seeds = find_3x3_local_maxima(seed_map, height, width, params.seed_threshold);
    raw_seeds.sort_by(|a, b| {
        b.2.total_cmp(&a.2)
            .then_with(|| a.0.cmp(&b.0))
            .then_with(|| a.1.cmp(&b.1))
    });

    let radius = params.max_cluster_radius_px.max(1);
    let min_sigma = f64::from(params.min_sigma);
    if min_sigma > (radius as f64) {
        return Err(EngineError::InvalidInput(format!(
            "min_sigma ({min_sigma}) must be <= max_cluster_radius_px ({radius})"
        )));
    }
    let max_sigma = (radius as f64).max(min_sigma);
    let cluster_thresh = f64::from(params.cluster_threshold);
    let gauss_mult = libm::sqrt((-2.0 * libm::log(cluster_thresh.min(0.999_999))).max(0.0));

    // Peak NMS: suppress duplicate local maxima that sit within spatial NMS distance
    // (`max(2.0, 0.5 * sigma)`) OR converge to the same shifted seed embedding basin.
    struct KeptSeed {
        sy: usize,
        sx: usize,
        score: f32,
        sigma: f64,
        ey: f64,
        ex: f64,
        scale_radius: usize,
    }
    let mut seeds: Vec<KeptSeed> = Vec::new();
    for (sy, sx, score) in raw_seeds {
        if seeds.len() >= params.max_instances {
            break;
        }
        let seed_flat = sy * width + sx;
        let raw_s = sigma_map[seed_flat];
        let sigma = if raw_s.is_finite() {
            let base = if params.sigma_is_log {
                libm::exp(f64::from(raw_s).clamp(-10.0, 6.0))
            } else {
                f64::from(raw_s)
            };
            let val = if unit_sigma_factor {
                base
            } else {
                base * sigma_to_px_factor
            };
            val.clamp(min_sigma, max_sigma)
        } else {
            min_sigma
        };
        let seed_oy = offset_y[seed_flat];
        let seed_ox = offset_x[seed_flat];
        let clean_oy = if seed_oy.is_finite() {
            if unit_coord_scale {
                f64::from(seed_oy)
            } else {
                f64::from(seed_oy) * inv_coord_scale
            }
        } else {
            0.0
        };
        let clean_ox = if seed_ox.is_finite() {
            if unit_coord_scale {
                f64::from(seed_ox)
            } else {
                f64::from(seed_ox) * inv_coord_scale
            }
        } else {
            0.0
        };
        let ey = (sy as f64) + clean_oy;
        let ex = (sx as f64) + clean_ox;

        let suppressed = seeds.iter().any(|kept| {
            let dsy = (sy as f64) - (kept.sy as f64);
            let dsx = (sx as f64) - (kept.sx as f64);
            let spatial_r = (2.0_f64).max(0.5 * kept.sigma);
            if dsy * dsy + dsx * dsx <= spatial_r * spatial_r {
                return true;
            }
            let dey = ey - kept.ey;
            let dex = ex - kept.ex;
            let d_emb2 = dey * dey + dex * dex;
            let aff = libm::exp(-d_emb2 / (2.0 * kept.sigma * kept.sigma));
            aff >= cluster_thresh
        });
        if suppressed {
            continue;
        }

        // Scale-aware cluster radius: scales with predicted sigma, cluster threshold, and
        // seed offset magnitude while remaining strictly bounded by `max_cluster_radius_px`.
        let shift_pad = libm::ceil(clean_oy.abs().max(clean_ox.abs()));
        let dynamic_r = libm::ceil((4.0 * sigma).max(2.0 * sigma * gauss_mult) + shift_pad);
        let scale_radius = (dynamic_r as usize).clamp(4.min(radius), radius);

        seeds.push(KeptSeed {
            sy,
            sx,
            score,
            sigma,
            ey,
            ex,
            scale_radius,
        });
    }

    let mut best_seed = vec![0usize; hw];
    let mut best_affinity = vec![0.0f64; hw];
    let use_fg_gate = fg_seed_thresh > 0.0;

    for (s_idx, kept) in seeds.iter().enumerate() {
        let sid = s_idx + 1;
        let inv_2sigma2 = 1.0 / (2.0 * kept.sigma * kept.sigma);
        let sr = kept.scale_radius;
        let y_min = kept.sy.saturating_sub(sr);
        let y_max = (kept.sy + sr).min(height - 1);
        let x_min = kept.sx.saturating_sub(sr);
        let x_max = (kept.sx + sr).min(width - 1);

        for py in y_min..=y_max {
            let row = py * width;
            let py_f = py as f64;
            for px in x_min..=x_max {
                let idx = row + px;
                if use_fg_gate {
                    let sv = seed_map[idx];
                    if !sv.is_finite() || sv < fg_seed_thresh {
                        continue;
                    }
                }
                let dy = offset_y[idx];
                let dx = offset_x[idx];
                if !dy.is_finite() || !dx.is_finite() {
                    continue;
                }
                let dy_px = if unit_coord_scale {
                    f64::from(dy)
                } else {
                    f64::from(dy) * inv_coord_scale
                };
                let dx_px = if unit_coord_scale {
                    f64::from(dx)
                } else {
                    f64::from(dx) * inv_coord_scale
                };
                let ey = py_f + dy_px;
                let ex = (px as f64) + dx_px;
                let d2 = (ey - kept.ey) * (ey - kept.ey) + (ex - kept.ex) * (ex - kept.ex);
                let affinity = libm::exp(-d2 * inv_2sigma2);
                if affinity >= cluster_thresh && affinity > best_affinity[idx] {
                    best_affinity[idx] = affinity;
                    best_seed[idx] = sid;
                }
            }
        }
    }

    // Extract 4-connected instance masks per seed and filter by min_area_px.
    let mut labels = vec![0u32; hw];
    let mut instances = Vec::new();
    let mut next_id = 1u32;
    let mut visited = vec![false; hw];
    let mut queue = VecDeque::new();
    let mut member_pixels = Vec::new();

    for (s_idx, kept) in seeds.iter().enumerate() {
        let sid = s_idx + 1;
        let sy = kept.sy;
        let sx = kept.sx;
        let score = kept.score;
        let sr = kept.scale_radius;
        member_pixels.clear();

        let seed_flat = sy * width + sx;
        let start_pixel = if best_seed[seed_flat] == sid && !visited[seed_flat] {
            Some((sy, sx, seed_flat))
        } else {
            let y_min = sy.saturating_sub(sr);
            let y_max = (sy + sr).min(height - 1);
            let x_min = sx.saturating_sub(sr);
            let x_max = (sx + sr).min(width - 1);
            let mut best_fallback: Option<(usize, usize, usize, f64)> = None;
            for py in y_min..=y_max {
                let row = py * width;
                for px in x_min..=x_max {
                    let idx = row + px;
                    if best_seed[idx] == sid && !visited[idx] {
                        let aff = best_affinity[idx];
                        let better = match best_fallback {
                            None => true,
                            Some((_, _, _, prev_aff)) => aff > prev_aff,
                        };
                        if better {
                            best_fallback = Some((py, px, idx, aff));
                        }
                    }
                }
            }
            best_fallback.map(|(py, px, idx, _)| (py, px, idx))
        };

        if let Some((start_y, start_x, start_idx)) = start_pixel {
            visited[start_idx] = true;
            queue.push_back((start_y, start_x));
            while let Some((cy, cx)) = queue.pop_front() {
                let cidx = cy * width + cx;
                member_pixels.push((cy, cx, cidx));
                let nbrs = [
                    (cy.wrapping_sub(1), cx, cy > 0),
                    (cy + 1, cx, cy + 1 < height),
                    (cy, cx.wrapping_sub(1), cx > 0),
                    (cy, cx + 1, cx + 1 < width),
                ];
                for (ny, nx, ok) in nbrs {
                    if !ok {
                        continue;
                    }
                    let nidx = ny * width + nx;
                    if !visited[nidx] && best_seed[nidx] == sid {
                        visited[nidx] = true;
                        queue.push_back((ny, nx));
                    }
                }
            }
        }

        let area = member_pixels.len();
        if area < params.min_area_px || area == 0 {
            continue;
        }
        let assigned_id = next_id;
        next_id = next_id.saturating_add(1);
        let mut sum_x = 0.0;
        let mut sum_y = 0.0;
        for &(py, px, idx) in &member_pixels {
            labels[idx] = assigned_id;
            sum_x += px as f64;
            sum_y += py as f64;
        }
        instances.push(InstanSeg2DInstance {
            id: assigned_id,
            seed_y: sy,
            seed_x: sx,
            seed_score: score,
            sigma: kept.sigma as f32,
            centroid_x: sum_x / (area as f64),
            centroid_y: sum_y / (area as f64),
            area_px: area,
        });
    }

    let object_count = instances.len() as u32;
    Ok(InstanSeg2DResult {
        width,
        height,
        labels,
        instances,
        object_count,
        cell_labels: None,
        cell_object_count: None,
        cell_instances: None,
    })
}

/// Decode a 2-head (nuclei + whole-cell) InstanSeg 2D output deterministically.
/// Guarantees BOTH paired IDs (`1..=P` refer to the same biological cell across `labels` and
/// `cell_labels`, as well as `instances` and `cell_instances`) AND strictly contiguous IDs
/// (`1..=object_count` in `labels`, `1..=cell_object_count` in `cell_labels`) even when some
/// nuclei or cells are unpaired. Both heads respect `params.decode_mode`, `channel_order`,
/// `coord_scale`, `sigma_scale`, and `foreground_seed_threshold`.
#[allow(clippy::too_many_arguments)]
pub fn decode_instanseg_2d_dual_head(
    nuc_ch0: &[f32],
    nuc_ch1: &[f32],
    nuc_ch2: &[f32],
    nuc_ch3: &[f32],
    cell_ch0: &[f32],
    cell_ch1: &[f32],
    cell_ch2: &[f32],
    cell_ch3: &[f32],
    height: usize,
    width: usize,
    params: &InstanSeg2DParams,
) -> EngineResult<InstanSeg2DResult> {
    let mut nuclei =
        decode_instanseg_2d(nuc_ch0, nuc_ch1, nuc_ch2, nuc_ch3, height, width, params)?;
    let mut cells = decode_instanseg_2d(
        cell_ch0, cell_ch1, cell_ch2, cell_ch3, height, width, params,
    )?;

    // Pair decoded whole-cell instances to nuclei by maximum spatial overlap.
    let mut overlap: BTreeMap<(u32, u32), usize> = BTreeMap::new();
    for (&nid, &cid) in nuclei.labels.iter().zip(cells.labels.iter()) {
        if nid != 0 && cid != 0 {
            *overlap.entry((nid, cid)).or_insert(0) += 1;
        }
    }
    let mut pairs: Vec<(usize, u32, u32)> = overlap
        .into_iter()
        .map(|((nid, cid), ov)| (ov, nid, cid))
        .collect();
    pairs.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });

    let num_cells = cells.object_count as usize;
    let num_nuclei = nuclei.object_count as usize;
    let mut nuc_matched = vec![false; num_nuclei + 1];
    let mut cell_matched = vec![false; num_cells + 1];
    let mut matched_pairs: Vec<(u32, u32)> = Vec::new();

    for (_ov, nid, cid) in pairs {
        let ni = nid as usize;
        let ci = cid as usize;
        if ni <= num_nuclei && ci <= num_cells && !nuc_matched[ni] && !cell_matched[ci] {
            nuc_matched[ni] = true;
            cell_matched[ci] = true;
            matched_pairs.push((nid, cid));
        }
    }
    // Preserve original nucleus ordering among paired objects so fully-paired scenes keep exact IDs.
    matched_pairs.sort_by_key(|&(nid, _)| nid);

    // Assign paired IDs 1..=P to BOTH nuclei and cells, then unpaired nuclei P+1..=N and
    // unpaired cells P+1..=M so both masks are strictly contiguous without ID gaps.
    let mut nuc_remap = vec![0u32; num_nuclei + 1];
    let mut cell_remap = vec![0u32; num_cells + 1];
    let mut next_paired = 1u32;
    for (old_nid, old_cid) in matched_pairs {
        nuc_remap[old_nid as usize] = next_paired;
        cell_remap[old_cid as usize] = next_paired;
        next_paired = next_paired.saturating_add(1);
    }

    let mut next_unpaired_nuc = next_paired;
    for slot in nuc_remap.iter_mut().skip(1) {
        if *slot == 0 {
            *slot = next_unpaired_nuc;
            next_unpaired_nuc = next_unpaired_nuc.saturating_add(1);
        }
    }

    let mut next_unpaired_cell = next_paired;
    for slot in cell_remap.iter_mut().skip(1) {
        if *slot == 0 {
            *slot = next_unpaired_cell;
            next_unpaired_cell = next_unpaired_cell.saturating_add(1);
        }
    }

    for nid in &mut nuclei.labels {
        let ni = *nid as usize;
        *nid = if ni < nuc_remap.len() {
            nuc_remap[ni]
        } else {
            0
        };
    }
    for inst in &mut nuclei.instances {
        let ni = inst.id as usize;
        if ni < nuc_remap.len() {
            inst.id = nuc_remap[ni];
        }
    }
    nuclei.instances.sort_by_key(|inst| inst.id);

    let paired_cell_labels: Vec<u32> = cells
        .labels
        .into_iter()
        .map(|cid| {
            let ci = cid as usize;
            if ci < cell_remap.len() {
                cell_remap[ci]
            } else {
                0
            }
        })
        .collect();

    for inst in &mut cells.instances {
        let ci = inst.id as usize;
        if ci < cell_remap.len() {
            inst.id = cell_remap[ci];
        }
    }
    cells.instances.sort_by_key(|inst| inst.id);

    nuclei.cell_object_count = Some(cells.object_count);
    nuclei.cell_labels = Some(paired_cell_labels);
    nuclei.cell_instances = Some(cells.instances);
    Ok(nuclei)
}

// ---------------------------------------------------------------------------
// 7. Pure-Rust Spotiflow 2D Decoder (Native + WASM 0-bit parity)
// ---------------------------------------------------------------------------

/// Single subpixel diffraction-limited spot detected by Spotiflow 2D.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpotiflowSpot {
    pub y: f64,
    pub x: f64,
    pub probability: f64,
}

/// Configuration parameters for Spotiflow 2D ONNX execution.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Spotiflow2DParams {
    #[serde(default = "default_prob_thresh")]
    pub prob_thresh: f32,
    #[serde(default = "default_spotiflow_min_distance")]
    pub min_distance_px: usize,
    #[serde(default = "default_spotiflow_flow_sigma")]
    pub flow_sigma: f64,
    #[serde(default = "default_spotiflow_max_spots")]
    pub max_spots: usize,
}

fn default_spotiflow_min_distance() -> usize {
    2
}
fn default_spotiflow_flow_sigma() -> f64 {
    1.0
}
fn default_spotiflow_max_spots() -> usize {
    8192
}

impl Default for Spotiflow2DParams {
    fn default() -> Self {
        Self {
            prob_thresh: default_prob_thresh(),
            min_distance_px: default_spotiflow_min_distance(),
            flow_sigma: default_spotiflow_flow_sigma(),
            max_spots: default_spotiflow_max_spots(),
        }
    }
}

/// Complete output of `decode_spotiflow_2d`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Spotiflow2DResult {
    pub width: usize,
    pub height: usize,
    /// Deterministic circular spot label map (`0` = background, `1..=spot_count`).
    pub labels: Vec<u32>,
    pub spots: Vec<SpotiflowSpot>,
    pub spot_count: u32,
}

/// Verified Spotiflow 2D end-to-end ONNX output.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Spotiflow2DOnnxOutput {
    pub verified: VerifiedModelDigest,
    pub detection: Spotiflow2DResult,
}

/// Inverse stereographic projection from unit-sphere flow `(s0, s1, s2)` to 2D vector `(dy, dx)`:
/// normalizes `(s0, s1, s2)` onto the unit sphere $S^2$ first, then computes
/// `v = (u1, u2) / (1 + u0)`, clamped safely to `(0.0, 0.0)` near the south-pole singularity
/// (`norm <= 1e-12` or `1 + u0 <= 1e-6`).
pub fn flow_to_vector(s0: f32, s1: f32, s2: f32) -> (f64, f64) {
    if !s0.is_finite() || !s1.is_finite() || !s2.is_finite() {
        return (0.0, 0.0);
    }
    let f0 = f64::from(s0);
    let f1 = f64::from(s1);
    let f2 = f64::from(s2);
    let norm = libm::sqrt(f0 * f0 + f1 * f1 + f2 * f2);
    if !norm.is_finite() || norm <= 1e-12 {
        return (0.0, 0.0);
    }
    let u0 = f0 / norm;
    let u1 = f1 / norm;
    let u2 = f2 / norm;
    let denom = 1.0 + u0;
    if denom <= 1e-6 {
        return (0.0, 0.0);
    }
    (u1 / denom, u2 / denom)
}

/// Deterministic Euclidean NMS deduplication of spots sorted by descending probability.
pub fn deduplicate_spotiflow_spots(
    candidates: &[SpotiflowSpot],
    min_distance_px: f64,
) -> Vec<SpotiflowSpot> {
    let mut sorted: Vec<SpotiflowSpot> = candidates
        .iter()
        .filter(|s| s.y.is_finite() && s.x.is_finite() && s.probability.is_finite())
        .cloned()
        .collect();
    sorted.sort_by(|a, b| {
        b.probability
            .total_cmp(&a.probability)
            .then_with(|| a.y.total_cmp(&b.y))
            .then_with(|| a.x.total_cmp(&b.x))
    });

    if !min_distance_px.is_finite() || min_distance_px <= 0.0 {
        return sorted;
    }
    let min_d2 = min_distance_px * min_distance_px;
    let mut kept: Vec<SpotiflowSpot> = Vec::new();
    for cand in sorted {
        let suppressed = kept.iter().any(|k| {
            let dy = cand.y - k.y;
            let dx = cand.x - k.x;
            dy * dy + dx * dx < min_d2
        });
        if !suppressed {
            kept.push(cand);
        }
    }
    kept
}

fn render_spot_label_map(
    spots: &[SpotiflowSpot],
    height: usize,
    width: usize,
    radius_px: f64,
) -> Vec<u32> {
    let mut labels = vec![0u32; height * width];
    let r = radius_px.max(0.5);
    let r2 = r * r;
    let r_ceil = libm::ceil(r) as isize;
    let max_y = (height - 1) as isize;
    let max_x = (width - 1) as isize;

    for (idx, spot) in spots.iter().enumerate() {
        let id = (idx + 1) as u32;
        let cy = libm::round(spot.y) as isize;
        let cx = libm::round(spot.x) as isize;
        let y0 = (cy - r_ceil).clamp(0, max_y) as usize;
        let y1 = (cy + r_ceil).clamp(0, max_y) as usize;
        let x0 = (cx - r_ceil).clamp(0, max_x) as usize;
        let x1 = (cx + r_ceil).clamp(0, max_x) as usize;

        let mut painted = false;
        for py in y0..=y1 {
            let dy = (py as f64) - spot.y;
            let row = py * width;
            for px in x0..=x1 {
                let dx = (px as f64) - spot.x;
                if dy * dy + dx * dx <= r2 && labels[row + px] == 0 {
                    labels[row + px] = id;
                    painted = true;
                }
            }
        }
        if !painted {
            let ry = cy.clamp(0, max_y) as usize;
            let rx = cx.clamp(0, max_x) as usize;
            if labels[ry * width + rx] == 0 {
                labels[ry * width + rx] = id;
            }
        }
    }
    labels
}

/// Pure-Rust Spotiflow 2D post-processor:
/// finds 2D local maxima above `prob_thresh`, refines subpixel coordinates via unit-sphere
/// inverse stereographic flow projection `flow_to_vector(s0, s1, s2)` scaled by `flow_sigma`
/// and clamped to `[-1.5, 1.5]` px, applies Euclidean NMS with `min_distance_px`, and renders
/// a deterministic circular spot label map.
#[allow(clippy::too_many_arguments)]
pub fn decode_spotiflow_2d(
    prob_map: &[f32],
    flow_s0: &[f32],
    flow_s1: &[f32],
    flow_s2: &[f32],
    height: usize,
    width: usize,
    prob_thresh: f32,
    min_distance_px: usize,
) -> EngineResult<Spotiflow2DResult> {
    decode_spotiflow_2d_with_params(
        prob_map,
        flow_s0,
        flow_s1,
        flow_s2,
        height,
        width,
        &Spotiflow2DParams {
            prob_thresh,
            min_distance_px,
            ..Spotiflow2DParams::default()
        },
    )
}

/// Pure-Rust Spotiflow 2D post-processor accepting full `Spotiflow2DParams`
/// (`prob_thresh`, `min_distance_px`, `flow_sigma`, `max_spots`).
#[allow(clippy::too_many_arguments)]
pub fn decode_spotiflow_2d_with_params(
    prob_map: &[f32],
    flow_s0: &[f32],
    flow_s1: &[f32],
    flow_s2: &[f32],
    height: usize,
    width: usize,
    params: &Spotiflow2DParams,
) -> EngineResult<Spotiflow2DResult> {
    if height == 0 || width == 0 {
        return Err(EngineError::InvalidInput(
            "Spotiflow 2D height and width must be > 0".to_string(),
        ));
    }
    let hw = height
        .checked_mul(width)
        .ok_or_else(|| EngineError::InvalidInput("Spotiflow 2D grid size overflow".to_string()))?;
    if hw > MAX_ONNX_TARGET_PIXELS {
        return Err(EngineError::InvalidInput(format!(
            "Spotiflow 2D pixel count {height}x{width} ({hw}) exceeds maximum {MAX_ONNX_TARGET_PIXELS}"
        )));
    }
    for (name, slice) in [
        ("prob_map", prob_map),
        ("flow_s0", flow_s0),
        ("flow_s1", flow_s1),
        ("flow_s2", flow_s2),
    ] {
        if slice.len() != hw {
            return Err(EngineError::DimensionMismatch {
                expected: format!("{name}: {height}x{width} ({hw})"),
                actual: slice.len().to_string(),
            });
        }
    }
    if !params.prob_thresh.is_finite() || !(0.0..=1.0).contains(&params.prob_thresh) {
        return Err(EngineError::InvalidInput(format!(
            "prob_thresh must be finite in [0, 1], got {}",
            params.prob_thresh
        )));
    }
    if !params.flow_sigma.is_finite() || params.flow_sigma < 0.0 {
        return Err(EngineError::InvalidInput(format!(
            "flow_sigma must be finite and >= 0, got {}",
            params.flow_sigma
        )));
    }

    let raw_peaks = find_3x3_local_maxima(prob_map, height, width, params.prob_thresh);
    let max_y = (height - 1) as f64;
    let max_x = (width - 1) as f64;

    let mut refined = Vec::with_capacity(raw_peaks.len());
    for (y, x, p) in raw_peaks {
        let idx = y * width + x;
        let (raw_dy, raw_dx) = flow_to_vector(flow_s0[idx], flow_s1[idx], flow_s2[idx]);
        let dy = (raw_dy * params.flow_sigma).clamp(-1.5, 1.5);
        let dx = (raw_dx * params.flow_sigma).clamp(-1.5, 1.5);
        let ry = ((y as f64) + dy).clamp(0.0, max_y);
        let rx = ((x as f64) + dx).clamp(0.0, max_x);
        refined.push(SpotiflowSpot {
            y: ry,
            x: rx,
            probability: f64::from(p),
        });
    }

    let mut spots = deduplicate_spotiflow_spots(&refined, params.min_distance_px as f64);
    if spots.len() > params.max_spots {
        spots.truncate(params.max_spots);
    }
    let render_radius = if params.min_distance_px >= 2 {
        1.5
    } else {
        1.0
    };
    let labels = render_spot_label_map(&spots, height, width, render_radius);
    let spot_count = spots.len() as u32;

    Ok(Spotiflow2DResult {
        width,
        height,
        labels,
        spots,
        spot_count,
    })
}

/// Deduplicate per-tile Spotiflow detections across overlapping tiles via global Euclidean NMS
/// and render a full-resolution circular spot label map.
pub fn stitch_spotiflow_tiles(
    image_height: usize,
    image_width: usize,
    tile_spots: &[(OverlapTileSpec, Vec<SpotiflowSpot>)],
    min_distance_px: f64,
) -> EngineResult<Spotiflow2DResult> {
    if image_height == 0 || image_width == 0 {
        return Err(EngineError::InvalidInput(
            "Spotiflow stitched image dimensions must be > 0".to_string(),
        ));
    }
    let hw = image_height
        .checked_mul(image_width)
        .ok_or_else(|| EngineError::InvalidInput("Spotiflow stitched size overflow".to_string()))?;
    if hw > MAX_ONNX_TARGET_PIXELS {
        return Err(EngineError::InvalidInput(format!(
            "Spotiflow stitched pixel count {image_height}x{image_width} ({hw}) exceeds maximum {MAX_ONNX_TARGET_PIXELS}"
        )));
    }
    let max_y = (image_height - 1) as f64;
    let max_x = (image_width - 1) as f64;

    let mut global_spots = Vec::new();
    for (spec, local_spots) in tile_spots {
        for s in local_spots {
            if !s.y.is_finite() || !s.x.is_finite() || !s.probability.is_finite() {
                continue;
            }
            global_spots.push(SpotiflowSpot {
                y: ((spec.y0 as f64) + s.y).clamp(0.0, max_y),
                x: ((spec.x0 as f64) + s.x).clamp(0.0, max_x),
                probability: s.probability,
            });
        }
    }

    let spots = deduplicate_spotiflow_spots(&global_spots, min_distance_px);
    let render_radius = if min_distance_px >= 2.0 { 1.5 } else { 1.0 };
    let labels = render_spot_label_map(&spots, image_height, image_width, render_radius);
    let spot_count = spots.len() as u32;

    Ok(Spotiflow2DResult {
        width: image_width,
        height: image_height,
        labels,
        spots,
        spot_count,
    })
}

// ---------------------------------------------------------------------------
// 8. Pure-Rust Image-to-Image 2D Hann-Window Tile Blending (CAREamics N2V2)
// ---------------------------------------------------------------------------

/// Per-tile float32 restored plane paired with its `OverlapTileSpec`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ImageToImageTile {
    pub tile: OverlapTileSpec,
    pub plane: Vec<f32>,
}

/// Verified Image-to-Image 2D end-to-end ONNX output.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ImageToImage2DOnnxOutput {
    pub verified: VerifiedModelDigest,
    pub width: usize,
    pub height: usize,
    pub restored_plane: Vec<f32>,
    pub restored_snr_delta_db: f64,
}

/// C1-continuous 1D raised-cosine Hann weight along one tile axis (`> 0` everywhere, flat `1.0`
/// on outer image borders that do not overlap another tile).
fn hann_axis_weights(start: usize, len: usize, full_len: usize) -> Vec<f64> {
    if len <= 1 {
        return vec![1.0; len];
    }
    let at_low_border = start == 0;
    let at_high_border = start + len == full_len;
    let mut weights = Vec::with_capacity(len);
    for i in 0..len {
        let u = ((i as f64) + 0.5) / (len as f64);
        let w = if (at_low_border && at_high_border)
            || (at_low_border && u <= 0.5)
            || (at_high_border && u >= 0.5)
        {
            1.0
        } else {
            0.5 * (1.0 - libm::cos(2.0 * std::f64::consts::PI * u))
        };
        weights.push(w.max(1e-6));
    }
    weights
}

/// Deterministically blend overlapping float32 image-to-image tiles into a seamless full-resolution
/// plane using 2D raised-cosine Hann window weights.
pub fn blend_image_to_image_tiles(
    tiles: &[ImageToImageTile],
    full_h: usize,
    full_w: usize,
) -> EngineResult<Vec<f32>> {
    if full_h == 0 || full_w == 0 {
        return Err(EngineError::InvalidInput(
            "blend_image_to_image_tiles full_h and full_w must be > 0".to_string(),
        ));
    }
    let full_hw = full_h.checked_mul(full_w).ok_or_else(|| {
        EngineError::InvalidInput("blend_image_to_image_tiles output size overflow".to_string())
    })?;
    if full_hw > MAX_ONNX_TARGET_PIXELS {
        return Err(EngineError::InvalidInput(format!(
            "blend_image_to_image_tiles pixel count {full_h}x{full_w} ({full_hw}) exceeds maximum {MAX_ONNX_TARGET_PIXELS}"
        )));
    }
    if tiles.is_empty() {
        return Err(EngineError::EmptyData(
            "blend_image_to_image_tiles requires at least one tile".to_string(),
        ));
    }

    let mut val_sum = vec![0.0f64; full_hw];
    let mut w_sum = vec![0.0f64; full_hw];

    for t in tiles {
        let spec = &t.tile;
        if spec.height == 0 || spec.width == 0 {
            return Err(EngineError::InvalidInput(format!(
                "Tile {} has zero dimension {}x{}",
                spec.tile_index, spec.height, spec.width
            )));
        }
        let expected_len = spec
            .height
            .checked_mul(spec.width)
            .ok_or_else(|| EngineError::InvalidInput("Tile dimension overflow".to_string()))?;
        if t.plane.len() != expected_len {
            return Err(EngineError::DimensionMismatch {
                expected: format!("{}x{} ({expected_len})", spec.height, spec.width),
                actual: t.plane.len().to_string(),
            });
        }
        let y1 = spec
            .y0
            .checked_add(spec.height)
            .ok_or_else(|| EngineError::InvalidInput("Tile y1 overflow".to_string()))?;
        let x1 = spec
            .x0
            .checked_add(spec.width)
            .ok_or_else(|| EngineError::InvalidInput("Tile x1 overflow".to_string()))?;
        if y1 > full_h || x1 > full_w {
            return Err(EngineError::InvalidInput(format!(
                "Tile {} bounds ({}..{}, {}..{}) exceed canvas {}x{}",
                spec.tile_index, spec.y0, y1, spec.x0, x1, full_h, full_w
            )));
        }

        let wy = hann_axis_weights(spec.y0, spec.height, full_h);
        let wx = hann_axis_weights(spec.x0, spec.width, full_w);

        for (ly, &wy_val) in wy.iter().enumerate() {
            let gy = spec.y0 + ly;
            let full_row = gy * full_w;
            let local_row = ly * spec.width;
            for (lx, &wx_val) in wx.iter().enumerate() {
                let v = t.plane[local_row + lx];
                if !v.is_finite() {
                    continue;
                }
                let weight = wy_val * wx_val;
                let dst = full_row + spec.x0 + lx;
                val_sum[dst] += weight * f64::from(v);
                w_sum[dst] += weight;
            }
        }
    }

    let mut out = vec![0.0f32; full_hw];
    for i in 0..full_hw {
        if w_sum[i] > 0.0 {
            out[i] = (val_sum[i] / w_sum[i]) as f32;
        }
    }
    Ok(out)
}

/// Deterministic Immerkaer 2D Laplacian noise estimator + SNR delta (dB) between input and restored planes.
pub fn estimate_snr_delta_db(input: &[f32], restored: &[f32], height: usize, width: usize) -> f64 {
    let hw = height.saturating_mul(width);
    if height < 3 || width < 3 || input.len() < hw || restored.len() < hw {
        return 0.0;
    }

    let snr_db = |plane: &[f32]| -> Option<f64> {
        let mut sum = 0.0;
        let mut sum_sq = 0.0;
        let mut count = 0usize;
        for &v in &plane[0..hw] {
            if v.is_finite() {
                let d = f64::from(v);
                sum += d;
                sum_sq += d * d;
                count += 1;
            }
        }
        if count == 0 {
            return None;
        }
        let mean = sum / (count as f64);
        let var = (sum_sq / (count as f64) - mean * mean).max(0.0);
        let signal_rms = libm::sqrt(var).max(1e-9);

        // Immerkaer 3x3 high-pass noise kernel [[1,-2,1],[-2,4,-2],[1,-2,1]]
        let mut abs_lap_sum = 0.0;
        let mut valid_interior = 0usize;
        for y in 1..(height - 1) {
            let r_prev = (y - 1) * width;
            let r_curr = y * width;
            let r_next = (y + 1) * width;
            for x in 1..(width - 1) {
                let lap = f64::from(plane[r_prev + x - 1]) - 2.0 * f64::from(plane[r_prev + x])
                    + f64::from(plane[r_prev + x + 1])
                    - 2.0 * f64::from(plane[r_curr + x - 1])
                    + 4.0 * f64::from(plane[r_curr + x])
                    - 2.0 * f64::from(plane[r_curr + x + 1])
                    + f64::from(plane[r_next + x - 1])
                    - 2.0 * f64::from(plane[r_next + x])
                    + f64::from(plane[r_next + x + 1]);
                if lap.is_finite() {
                    abs_lap_sum += lap.abs();
                    valid_interior += 1;
                }
            }
        }
        if valid_interior == 0 {
            return None;
        }
        let sigma_noise = libm::sqrt(std::f64::consts::FRAC_PI_2)
            * (abs_lap_sum / (6.0 * (valid_interior as f64)));
        Some(20.0 * libm::log10(signal_rms / sigma_noise.max(1e-9)))
    };

    match (snr_db(input), snr_db(restored)) {
        (Some(in_db), Some(out_db)) if in_db.is_finite() && out_db.is_finite() => out_db - in_db,
        _ => 0.0,
    }
}

// ---------------------------------------------------------------------------
// 9. Pure-Rust Boundary-Watershed 2D Decoder (PanSeg 2D, Native + WASM parity)
// ---------------------------------------------------------------------------

/// Configuration parameters for Boundary-Watershed 2D ONNX execution.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BoundaryWatershed2DParams {
    #[serde(default = "default_prob_thresh", alias = "foreground_thresh")]
    pub fg_thresh: f32,
    #[serde(default = "default_boundary_thresh")]
    pub boundary_thresh: f64,
    #[serde(default = "default_min_area_px")]
    pub min_area_px: usize,
    #[serde(default = "default_boundary_max_instances")]
    pub max_instances: usize,
}

fn default_boundary_thresh() -> f64 {
    0.5
}
fn default_boundary_max_instances() -> usize {
    4096
}

impl Default for BoundaryWatershed2DParams {
    fn default() -> Self {
        Self {
            fg_thresh: default_prob_thresh(),
            boundary_thresh: default_boundary_thresh(),
            min_area_px: default_min_area_px(),
            max_instances: default_boundary_max_instances(),
        }
    }
}

/// Single decoded Boundary-Watershed 2D instance.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BoundaryWatershed2DInstance {
    pub id: u32,
    pub area_px: usize,
    pub centroid_x: f64,
    pub centroid_y: f64,
    /// `[min_x, min_y, max_x_excl, max_y_excl]`
    pub bbox: [usize; 4],
}

/// Complete output of `decode_boundary_watershed_2d`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BoundaryWatershed2DResult {
    pub width: usize,
    pub height: usize,
    pub labels: Vec<u32>,
    pub instances: Vec<BoundaryWatershed2DInstance>,
    pub object_count: u32,
}

/// Verified Boundary-Watershed 2D end-to-end ONNX output.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BoundaryWatershed2DOnnxOutput {
    pub verified: VerifiedModelDigest,
    pub segmentation: BoundaryWatershed2DResult,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct WatershedNode {
    boundary_cost: u64,
    fg_cost: u64,
    dist: u32,
    order: u64,
    idx: usize,
    label: u32,
}

impl Ord for WatershedNode {
    fn cmp(&self, other: &Self) -> Ordering {
        // Reverse ordering so BinaryHeap acts as a deterministic min-heap.
        other
            .boundary_cost
            .cmp(&self.boundary_cost)
            .then_with(|| other.fg_cost.cmp(&self.fg_cost))
            .then_with(|| other.dist.cmp(&self.dist))
            .then_with(|| other.order.cmp(&self.order))
            .then_with(|| other.idx.cmp(&self.idx))
            .then_with(|| other.label.cmp(&self.label))
    }
}

impl PartialOrd for WatershedNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Pure-Rust Boundary-Watershed 2D post-processor:
/// builds interior seeds (`foreground_prob >= fg_thresh && boundary_prob < 0.5`),
/// preserves thin foreground components lacking an interior seed via peak-interior fallback,
/// executes a deterministic Dijkstra-relaxed priority-queue seeded watershed respecting
/// `boundary_prob` ridges, filters fragments smaller than `min_area_px`, and compacts IDs
/// to `1..=object_count`.
pub fn decode_boundary_watershed_2d(
    foreground_prob: &[f32],
    boundary_prob: &[f32],
    height: usize,
    width: usize,
    fg_thresh: f32,
    min_area_px: usize,
) -> EngineResult<BoundaryWatershed2DResult> {
    decode_boundary_watershed_2d_with_interior(
        foreground_prob,
        foreground_prob,
        boundary_prob,
        height,
        width,
        &BoundaryWatershed2DParams {
            fg_thresh,
            min_area_px,
            ..BoundaryWatershed2DParams::default()
        },
    )
}

/// Boundary-Watershed 2D post-processor accepting distinct `foreground_prob` and
/// `interior_prob` planes (used by 3-class `[bg, interior, boundary]` models) and full
/// `BoundaryWatershed2DParams`.
pub fn decode_boundary_watershed_2d_with_interior(
    foreground_prob: &[f32],
    interior_prob: &[f32],
    boundary_prob: &[f32],
    height: usize,
    width: usize,
    params: &BoundaryWatershed2DParams,
) -> EngineResult<BoundaryWatershed2DResult> {
    if height == 0 || width == 0 {
        return Err(EngineError::InvalidInput(
            "BoundaryWatershed 2D height and width must be > 0".to_string(),
        ));
    }
    let hw = height.checked_mul(width).ok_or_else(|| {
        EngineError::InvalidInput("BoundaryWatershed 2D grid size overflow".to_string())
    })?;
    if hw > MAX_ONNX_TARGET_PIXELS {
        return Err(EngineError::InvalidInput(format!(
            "BoundaryWatershed 2D pixel count {height}x{width} ({hw}) exceeds maximum {MAX_ONNX_TARGET_PIXELS}"
        )));
    }
    if foreground_prob.len() != hw {
        return Err(EngineError::DimensionMismatch {
            expected: format!("foreground_prob: {height}x{width} ({hw})"),
            actual: foreground_prob.len().to_string(),
        });
    }
    if interior_prob.len() != hw {
        return Err(EngineError::DimensionMismatch {
            expected: format!("interior_prob: {height}x{width} ({hw})"),
            actual: interior_prob.len().to_string(),
        });
    }
    if boundary_prob.len() != hw {
        return Err(EngineError::DimensionMismatch {
            expected: format!("boundary_prob: {height}x{width} ({hw})"),
            actual: boundary_prob.len().to_string(),
        });
    }
    if !params.fg_thresh.is_finite() || !(0.0..=1.0).contains(&params.fg_thresh) {
        return Err(EngineError::InvalidInput(format!(
            "fg_thresh must be finite in [0, 1], got {}",
            params.fg_thresh
        )));
    }
    if !params.boundary_thresh.is_finite() || !(0.0..=1.0).contains(&params.boundary_thresh) {
        return Err(EngineError::InvalidInput(format!(
            "boundary_thresh must be finite in [0, 1], got {}",
            params.boundary_thresh
        )));
    }

    let mut fg_mask = vec![false; hw];
    let mut seed_mask = vec![false; hw];
    for i in 0..hw {
        let fp = foreground_prob[i];
        if fp.is_finite() && fp >= params.fg_thresh {
            fg_mask[i] = true;
            let ip = interior_prob[i];
            let bp = boundary_prob[i];
            if ip.is_finite()
                && ip >= params.fg_thresh
                && bp.is_finite()
                && f64::from(bp) < params.boundary_thresh
            {
                seed_mask[i] = true;
            }
        }
    }

    // 1. 4-connected interior seed labeling.
    let mut labels = vec![0u32; hw];
    let mut next_seed = 0u32;
    let mut bfs = VecDeque::new();
    for y in 0..height {
        for x in 0..width {
            let start = y * width + x;
            if !seed_mask[start] || labels[start] != 0 {
                continue;
            }
            next_seed = next_seed.saturating_add(1);
            labels[start] = next_seed;
            bfs.push_back((y, x));
            while let Some((cy, cx)) = bfs.pop_front() {
                let nbrs = [
                    (cy.wrapping_sub(1), cx, cy > 0),
                    (cy + 1, cx, cy + 1 < height),
                    (cy, cx.wrapping_sub(1), cx > 0),
                    (cy, cx + 1, cx + 1 < width),
                ];
                for (ny, nx, ok) in nbrs {
                    if !ok {
                        continue;
                    }
                    let nidx = ny * width + nx;
                    if seed_mask[nidx] && labels[nidx] == 0 {
                        labels[nidx] = next_seed;
                        bfs.push_back((ny, nx));
                    }
                }
            }
        }
    }

    // 1b. Preserve small/thin foreground components lacking an interior seed by placing
    //     a fallback seed at the component's highest-interior (tie-broken lowest-boundary) pixel.
    let mut fg_visited = vec![false; hw];
    for y in 0..height {
        for x in 0..width {
            let start = y * width + x;
            if !fg_mask[start] || fg_visited[start] {
                continue;
            }
            fg_visited[start] = true;
            bfs.push_back((y, x));
            let mut has_seed = false;
            let mut best_idx = start;
            let mut best_interior = f64::NEG_INFINITY;
            let mut best_boundary = f64::INFINITY;

            while let Some((cy, cx)) = bfs.pop_front() {
                let cidx = cy * width + cx;
                if labels[cidx] != 0 {
                    has_seed = true;
                }
                let ip = if interior_prob[cidx].is_finite() {
                    f64::from(interior_prob[cidx])
                } else {
                    f64::NEG_INFINITY
                };
                let bp = if boundary_prob[cidx].is_finite() {
                    f64::from(boundary_prob[cidx])
                } else {
                    f64::INFINITY
                };
                if ip > best_interior
                    || (ip == best_interior
                        && (bp < best_boundary || (bp == best_boundary && cidx < best_idx)))
                {
                    best_interior = ip;
                    best_boundary = bp;
                    best_idx = cidx;
                }

                let nbrs = [
                    (cy.wrapping_sub(1), cx, cy > 0),
                    (cy + 1, cx, cy + 1 < height),
                    (cy, cx.wrapping_sub(1), cx > 0),
                    (cy, cx + 1, cx + 1 < width),
                ];
                for (ny, nx, ok) in nbrs {
                    if !ok {
                        continue;
                    }
                    let nidx = ny * width + nx;
                    if fg_mask[nidx] && !fg_visited[nidx] {
                        fg_visited[nidx] = true;
                        bfs.push_back((ny, nx));
                    }
                }
            }

            if !has_seed {
                next_seed = next_seed.saturating_add(1);
                labels[best_idx] = next_seed;
            }
        }
    }

    // 2. Deterministic Dijkstra-relaxed priority-queue seeded watershed respecting boundary ridges.
    let mut heap = BinaryHeap::new();
    let mut best_dist = vec![u32::MAX; hw];
    let mut order_counter = 0u64;

    let cost_for = |idx: usize| -> (u64, u64) {
        let bp = if boundary_prob[idx].is_finite() {
            f64::from(boundary_prob[idx]).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let fp = if foreground_prob[idx].is_finite() {
            f64::from(foreground_prob[idx]).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let b_cost = libm::round(bp * 1_000_000.0) as u64;
        let f_cost = libm::round((1.0 - fp) * 1_000_000.0) as u64;
        (b_cost, f_cost)
    };

    for y in 0..height {
        for x in 0..width {
            let idx = y * width + x;
            let lbl = labels[idx];
            if lbl == 0 {
                continue;
            }
            best_dist[idx] = 0;
            let nbrs = [
                (y.wrapping_sub(1), x, y > 0),
                (y + 1, x, y + 1 < height),
                (y, x.wrapping_sub(1), x > 0),
                (y, x + 1, x + 1 < width),
            ];
            for (ny, nx, ok) in nbrs {
                if !ok {
                    continue;
                }
                let nidx = ny * width + nx;
                if fg_mask[nidx] && labels[nidx] == 0 && 1 < best_dist[nidx] {
                    best_dist[nidx] = 1;
                    let (boundary_cost, fg_cost) = cost_for(nidx);
                    order_counter += 1;
                    heap.push(WatershedNode {
                        boundary_cost,
                        fg_cost,
                        dist: 1,
                        order: order_counter,
                        idx: nidx,
                        label: lbl,
                    });
                }
            }
        }
    }

    while let Some(node) = heap.pop() {
        if labels[node.idx] != 0 {
            continue;
        }
        labels[node.idx] = node.label;
        let cy = node.idx / width;
        let cx = node.idx % width;
        let next_dist = node.dist.saturating_add(1);
        let nbrs = [
            (cy.wrapping_sub(1), cx, cy > 0),
            (cy + 1, cx, cy + 1 < height),
            (cy, cx.wrapping_sub(1), cx > 0),
            (cy, cx + 1, cx + 1 < width),
        ];
        for (ny, nx, ok) in nbrs {
            if !ok {
                continue;
            }
            let nidx = ny * width + nx;
            if fg_mask[nidx] && labels[nidx] == 0 && next_dist < best_dist[nidx] {
                best_dist[nidx] = next_dist;
                let (boundary_cost, fg_cost) = cost_for(nidx);
                order_counter += 1;
                heap.push(WatershedNode {
                    boundary_cost,
                    fg_cost,
                    dist: next_dist,
                    order: order_counter,
                    idx: nidx,
                    label: node.label,
                });
            }
        }
    }

    // 3. Measure areas, filter tiny fragments, enforce max_instances, and compact IDs.
    let num_raw = next_seed as usize;
    let mut areas = vec![0usize; num_raw + 1];
    let mut sum_x = vec![0.0f64; num_raw + 1];
    let mut sum_y = vec![0.0f64; num_raw + 1];
    let mut min_x = vec![width; num_raw + 1];
    let mut min_y = vec![height; num_raw + 1];
    let mut max_x = vec![0usize; num_raw + 1];
    let mut max_y = vec![0usize; num_raw + 1];

    for y in 0..height {
        let row = y * width;
        for x in 0..width {
            let lbl = labels[row + x] as usize;
            if lbl != 0 && lbl <= num_raw {
                areas[lbl] += 1;
                sum_x[lbl] += x as f64;
                sum_y[lbl] += y as f64;
                min_x[lbl] = min_x[lbl].min(x);
                min_y[lbl] = min_y[lbl].min(y);
                max_x[lbl] = max_x[lbl].max(x + 1);
                max_y[lbl] = max_y[lbl].max(y + 1);
            }
        }
    }

    let mut remap = vec![0u32; num_raw + 1];
    let mut instances = Vec::new();
    let mut next_final = 1u32;
    for raw_id in 1..=num_raw {
        if instances.len() >= params.max_instances {
            break;
        }
        if areas[raw_id] < params.min_area_px || areas[raw_id] == 0 {
            continue;
        }
        let fid = next_final;
        next_final = next_final.saturating_add(1);
        remap[raw_id] = fid;
        let area = areas[raw_id];
        instances.push(BoundaryWatershed2DInstance {
            id: fid,
            area_px: area,
            centroid_x: sum_x[raw_id] / (area as f64),
            centroid_y: sum_y[raw_id] / (area as f64),
            bbox: [min_x[raw_id], min_y[raw_id], max_x[raw_id], max_y[raw_id]],
        });
    }

    for px in &mut labels {
        let old = *px as usize;
        *px = if old < remap.len() { remap[old] } else { 0 };
    }

    let object_count = instances.len() as u32;
    Ok(BoundaryWatershed2DResult {
        width,
        height,
        labels,
        instances,
        object_count,
    })
}

// ---------------------------------------------------------------------------
// 10. Unified Tier A ONNX Segmentation Task & Result Contracts
// ---------------------------------------------------------------------------

/// Supported ONNX segmentation, restoration, promptable, and linking tasks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OnnxSegmentationTask {
    #[serde(rename = "stardist_2d", alias = "stardist2d")]
    StarDist2d,
    #[serde(rename = "microsam", alias = "microsam_mask", alias = "micro_sam_mask")]
    MicroSamMask,
    #[serde(rename = "instanseg_2d", alias = "instanseg2d")]
    InstanSeg2d,
    #[serde(rename = "spotiflow_2d", alias = "spotiflow2d")]
    Spotiflow2d,
    #[serde(rename = "image_to_image_2d", alias = "careamics_2d")]
    ImageToImage2d,
    #[serde(rename = "boundary_watershed_2d", alias = "panseg_2d")]
    BoundaryWatershed2d,
    #[serde(rename = "nuclei_25d_ortho_stitch", alias = "nuclei25d_ortho_stitch")]
    Nuclei25dOrthoStitch,
    #[serde(
        rename = "nuclei_3d_boundary_offset",
        alias = "nuclei3d_boundary_offset"
    )]
    Nuclei3dBoundaryOffset,
    #[serde(rename = "spotiflow_3d", alias = "spotiflow3d")]
    Spotiflow3d,
    #[serde(rename = "image_to_image_3d", alias = "careamics_3d")]
    ImageToImage3d,
    #[serde(rename = "sam2_interactive_prompt", alias = "sam2")]
    Sam2InteractivePrompt,
    #[serde(rename = "gel_bands_2d", alias = "gel_bands")]
    GelBands2d,
    #[serde(rename = "scratch_wound_2d", alias = "scratch_wound")]
    ScratchWound2d,
    #[serde(rename = "virtual_stain_2d", alias = "virtual_stain")]
    VirtualStain2d,
    #[serde(rename = "trackastra_link", alias = "trackastra")]
    TrackastraLink,
}

/// Unified optional task parameter bundle for `run_onnx_segmentation_from_bytes`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct OnnxSegmentationParams {
    #[serde(default)]
    pub target_height: Option<usize>,
    #[serde(default)]
    pub target_width: Option<usize>,
    #[serde(default)]
    pub stardist: Option<StarDist2DParams>,
    #[serde(default)]
    pub microsam: Option<MicroSamParams>,
    #[serde(default)]
    pub instanseg: Option<InstanSeg2DParams>,
    #[serde(default)]
    pub spotiflow: Option<Spotiflow2DParams>,
    #[serde(default)]
    pub boundary_watershed: Option<BoundaryWatershed2DParams>,
}

/// Unified output returned by `run_onnx_segmentation_from_bytes` across 2D ONNX tasks.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OnnxSegmentationResult {
    pub task: OnnxSegmentationTask,
    pub verified: VerifiedModelDigest,
    pub width: usize,
    pub height: usize,
    pub object_count: u32,
    /// Primary instance label map (`0` = background, `1..=object_count`; empty for `ImageToImage2d`).
    pub label_map: Vec<u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub spots: Vec<SpotiflowSpot>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub restored_plane: Option<Vec<f32>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub restored_snr_delta_db: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stardist: Option<StarDist2DResult>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub microsam: Option<MicroSamMaskResult>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instanseg: Option<InstanSeg2DResult>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub boundary_watershed: Option<BoundaryWatershed2DResult>,
}

// ---------------------------------------------------------------------------
// 11. 3D Overlap-Tile Planning, 3D Instance Stitching & 3D Hann Blending
// ---------------------------------------------------------------------------

/// Specification for one overlapping 3D tile (`[D, H, W]`) and its disjoint stitched core region.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OverlapTileSpec3d {
    pub tile_index: usize,
    pub tile_z: usize,
    pub tile_y: usize,
    pub tile_x: usize,
    pub z0: usize,
    pub y0: usize,
    pub x0: usize,
    pub depth: usize,
    pub height: usize,
    pub width: usize,
    pub core_z0: usize,
    pub core_y0: usize,
    pub core_x0: usize,
    pub core_z1: usize,
    pub core_y1: usize,
    pub core_x1: usize,
}

/// Per-tile 3D instance segmentation label volume paired with its `OverlapTileSpec3d`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TileInstanceLabels3d {
    pub tile: OverlapTileSpec3d,
    pub labels: Vec<u32>,
}

/// Full-resolution stitched 3D instance label volume produced by `stitch_tile_instances_3d`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StitchedInstances3dResult {
    pub depth: usize,
    pub height: usize,
    pub width: usize,
    pub labels: Vec<u32>,
    pub object_count: u32,
    pub merged_pair_count: usize,
}

/// Per-tile float32 restored 3D volume paired with its `OverlapTileSpec3d`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ImageToImageTile3d {
    pub tile: OverlapTileSpec3d,
    pub volume: Vec<f32>,
}

/// Deterministically plan overlapping 3D tiles covering `(depth, height, width)` with
/// disjoint 3D core partitions for seamless instance-ID stitching and 3D Hann blending.
pub fn plan_overlap_tiles_3d(
    depth: usize,
    height: usize,
    width: usize,
    tile_zyx: [usize; 3],
    overlap_zyx: [usize; 3],
) -> EngineResult<Vec<OverlapTileSpec3d>> {
    if depth == 0 || height == 0 || width == 0 {
        return Err(EngineError::InvalidInput(
            "3D tile planning requires depth, height, and width > 0".to_string(),
        ));
    }
    for (axis_name, (&t, &ov)) in ["z", "y", "x"]
        .iter()
        .zip(tile_zyx.iter().zip(overlap_zyx.iter()))
    {
        if t == 0 {
            return Err(EngineError::InvalidInput(format!(
                "tile_zyx[{axis_name}] must be > 0"
            )));
        }
        if ov >= t {
            return Err(EngineError::InvalidInput(format!(
                "overlap_zyx[{axis_name}] ({ov}) must be strictly less than tile_zyx[{axis_name}] ({t})"
            )));
        }
    }

    let z_intervals = plan_axis_intervals(depth, tile_zyx[0], overlap_zyx[0]);
    let y_intervals = plan_axis_intervals(height, tile_zyx[1], overlap_zyx[1]);
    let x_intervals = plan_axis_intervals(width, tile_zyx[2], overlap_zyx[2]);

    let z_cores = axis_core_bounds(&z_intervals, depth);
    let y_cores = axis_core_bounds(&y_intervals, height);
    let x_cores = axis_core_bounds(&x_intervals, width);

    let total_tiles = z_intervals
        .len()
        .checked_mul(y_intervals.len())
        .and_then(|v| v.checked_mul(x_intervals.len()))
        .ok_or_else(|| EngineError::InvalidInput("3D tile count overflow".to_string()))?;

    let mut specs = Vec::with_capacity(total_tiles);
    let mut tile_index = 0usize;
    for (tile_z, (&(z0, z1), &(core_z0, core_z1))) in z_intervals.iter().zip(&z_cores).enumerate() {
        for (tile_y, (&(y0, y1), &(core_y0, core_y1))) in
            y_intervals.iter().zip(&y_cores).enumerate()
        {
            for (tile_x, (&(x0, x1), &(core_x0, core_x1))) in
                x_intervals.iter().zip(&x_cores).enumerate()
            {
                specs.push(OverlapTileSpec3d {
                    tile_index,
                    tile_z,
                    tile_y,
                    tile_x,
                    z0,
                    y0,
                    x0,
                    depth: z1 - z0,
                    height: y1 - y0,
                    width: x1 - x0,
                    core_z0,
                    core_y0,
                    core_x0,
                    core_z1,
                    core_y1,
                    core_x1,
                });
                tile_index += 1;
            }
        }
    }
    Ok(specs)
}

/// Stitch overlapping per-tile 3D instance label volumes into a single full-resolution volume
/// via deterministic 3D border-IoU + centroid-inclusion label linking and 6-connected seam completion.
pub fn stitch_tile_instances_3d(
    depth: usize,
    height: usize,
    width: usize,
    tiles: &[TileInstanceLabels3d],
    iou_match_thresh: f64,
) -> EngineResult<StitchedInstances3dResult> {
    if depth == 0 || height == 0 || width == 0 {
        return Err(EngineError::InvalidInput(
            "3D stitching requires depth, height, and width > 0".to_string(),
        ));
    }
    if !iou_match_thresh.is_finite() || iou_match_thresh <= 0.0 || iou_match_thresh > 1.0 {
        return Err(EngineError::InvalidInput(format!(
            "iou_match_thresh must be finite in (0, 1], got {iou_match_thresh}"
        )));
    }
    let full_hw = height.checked_mul(width).ok_or_else(|| {
        EngineError::InvalidInput("Full stitched 3D slice size overflow".to_string())
    })?;
    let full_dhw = depth.checked_mul(full_hw).ok_or_else(|| {
        EngineError::InvalidInput("Full stitched 3D volume size overflow".to_string())
    })?;
    if full_dhw > MAX_ONNX_3D_VOXELS {
        return Err(EngineError::InvalidInput(format!(
            "Full stitched 3D volume {depth}x{height}x{width} ({full_dhw} voxels) exceeds maximum {MAX_ONNX_3D_VOXELS}"
        )));
    }

    let mut local_to_global: Vec<BTreeMap<u32, usize>> = Vec::with_capacity(tiles.len());
    let mut next_gid = 1usize;
    let mut gid_tile_local: Vec<(usize, u32)> = vec![(0, 0)];
    let mut gid_full_vol: Vec<usize> = vec![0];
    let mut gid_core_vol: Vec<usize> = vec![0];
    let mut gid_touches_interior_border: Vec<bool> = vec![false];
    let mut gid_min_interior_margin: Vec<usize> = vec![usize::MAX];
    let mut gid_sum_zyx: Vec<[f64; 3]> = vec![[0.0; 3]];

    for (tile_idx, t) in tiles.iter().enumerate() {
        let spec = &t.tile;
        let tile_hw = spec
            .height
            .checked_mul(spec.width)
            .ok_or_else(|| EngineError::InvalidInput("3D tile slice overflow".to_string()))?;
        let expected_len = spec
            .depth
            .checked_mul(tile_hw)
            .ok_or_else(|| EngineError::InvalidInput("3D tile volume overflow".to_string()))?;
        if t.labels.len() != expected_len {
            return Err(EngineError::DimensionMismatch {
                expected: format!(
                    "{}x{}x{} ({expected_len})",
                    spec.depth, spec.height, spec.width
                ),
                actual: t.labels.len().to_string(),
            });
        }
        let z1 = spec
            .z0
            .checked_add(spec.depth)
            .ok_or_else(|| EngineError::InvalidInput("3D tile z1 overflow".to_string()))?;
        let y1 = spec
            .y0
            .checked_add(spec.height)
            .ok_or_else(|| EngineError::InvalidInput("3D tile y1 overflow".to_string()))?;
        let x1 = spec
            .x0
            .checked_add(spec.width)
            .ok_or_else(|| EngineError::InvalidInput("3D tile x1 overflow".to_string()))?;
        if z1 > depth || y1 > height || x1 > width {
            return Err(EngineError::InvalidInput(format!(
                "3D tile {} bounds ({}..{}, {}..{}, {}..{}) exceed volume {}x{}x{}",
                spec.tile_index, spec.z0, z1, spec.y0, y1, spec.x0, x1, depth, height, width
            )));
        }
        if spec.core_z0 < spec.z0
            || spec.core_z1 > z1
            || spec.core_y0 < spec.y0
            || spec.core_y1 > y1
            || spec.core_x0 < spec.x0
            || spec.core_x1 > x1
            || spec.core_z0 > spec.core_z1
            || spec.core_y0 > spec.core_y1
            || spec.core_x0 > spec.core_x1
        {
            return Err(EngineError::InvalidInput(format!(
                "3D tile {} core bounds fall outside tile extent",
                spec.tile_index
            )));
        }

        let has_z_lo = spec.z0 > 0;
        let has_z_hi = z1 < depth;
        let has_y_lo = spec.y0 > 0;
        let has_y_hi = y1 < height;
        let has_x_lo = spec.x0 > 0;
        let has_x_hi = x1 < width;

        let mut map = BTreeMap::new();
        for lz in 0..spec.depth {
            let gz = spec.z0 + lz;
            let in_core_z = gz >= spec.core_z0 && gz < spec.core_z1;
            let z_off = lz * tile_hw;
            for ly in 0..spec.height {
                let gy = spec.y0 + ly;
                let in_core_zy = in_core_z && gy >= spec.core_y0 && gy < spec.core_y1;
                let row = z_off + ly * spec.width;
                for lx in 0..spec.width {
                    let lbl = t.labels[row + lx];
                    if lbl == 0 {
                        continue;
                    }
                    let gid = *map.entry(lbl).or_insert_with(|| {
                        let g = next_gid;
                        next_gid += 1;
                        gid_tile_local.push((tile_idx, lbl));
                        gid_full_vol.push(0);
                        gid_core_vol.push(0);
                        gid_touches_interior_border.push(false);
                        gid_min_interior_margin.push(usize::MAX);
                        gid_sum_zyx.push([0.0; 3]);
                        g
                    });
                    let gx = spec.x0 + lx;
                    gid_full_vol[gid] += 1;
                    gid_sum_zyx[gid][0] += gz as f64;
                    gid_sum_zyx[gid][1] += gy as f64;
                    gid_sum_zyx[gid][2] += gx as f64;
                    if in_core_zy && gx >= spec.core_x0 && gx < spec.core_x1 {
                        gid_core_vol[gid] += 1;
                    }
                    if (has_z_lo && lz == 0)
                        || (has_z_hi && lz + 1 == spec.depth)
                        || (has_y_lo && ly == 0)
                        || (has_y_hi && ly + 1 == spec.height)
                        || (has_x_lo && lx == 0)
                        || (has_x_hi && lx + 1 == spec.width)
                    {
                        gid_touches_interior_border[gid] = true;
                    }
                    let mut m = gid_min_interior_margin[gid];
                    if has_z_lo {
                        m = m.min(lz);
                    }
                    if has_z_hi {
                        m = m.min(spec.depth - 1 - lz);
                    }
                    if has_y_lo {
                        m = m.min(ly);
                    }
                    if has_y_hi {
                        m = m.min(spec.height - 1 - ly);
                    }
                    if has_x_lo {
                        m = m.min(lx);
                    }
                    if has_x_hi {
                        m = m.min(spec.width - 1 - lx);
                    }
                    gid_min_interior_margin[gid] = m;
                }
            }
        }
        local_to_global.push(map);
    }

    let gid_centroid: Vec<[usize; 3]> = (0..next_gid)
        .map(|g| {
            let vol = gid_full_vol[g];
            if vol == 0 {
                [0, 0, 0]
            } else {
                let vf = vol as f64;
                [
                    (libm::round(gid_sum_zyx[g][0] / vf) as isize).clamp(0, (depth - 1) as isize)
                        as usize,
                    (libm::round(gid_sum_zyx[g][1] / vf) as isize).clamp(0, (height - 1) as isize)
                        as usize,
                    (libm::round(gid_sum_zyx[g][2] / vf) as isize).clamp(0, (width - 1) as isize)
                        as usize,
                ]
            }
        })
        .collect();

    let mut dsu = DisjointSet::new(next_gid);
    let mut merged_pair_count = 0usize;

    // Pairwise 3D overlap matching: border-IoU + containment + centroid-inclusion.
    for i in 0..tiles.len() {
        let ti = &tiles[i];
        let si = &ti.tile;
        let zi1 = si.z0 + si.depth;
        let yi1 = si.y0 + si.height;
        let xi1 = si.x0 + si.width;
        let hw_i = si.height * si.width;

        for j in (i + 1)..tiles.len() {
            let tj = &tiles[j];
            let sj = &tj.tile;
            let zj1 = sj.z0 + sj.depth;
            let yj1 = sj.y0 + sj.height;
            let xj1 = sj.x0 + sj.width;
            let hw_j = sj.height * sj.width;

            let oz0 = si.z0.max(sj.z0);
            let oz1 = zi1.min(zj1);
            let oy0 = si.y0.max(sj.y0);
            let oy1 = yi1.min(yj1);
            let ox0 = si.x0.max(sj.x0);
            let ox1 = xi1.min(xj1);
            if oz0 >= oz1 || oy0 >= oy1 || ox0 >= ox1 {
                continue;
            }

            let mut vol_a: BTreeMap<usize, usize> = BTreeMap::new();
            let mut vol_b: BTreeMap<usize, usize> = BTreeMap::new();
            let mut inter: BTreeMap<(usize, usize), usize> = BTreeMap::new();

            for z in oz0..oz1 {
                let zi_off = (z - si.z0) * hw_i;
                let zj_off = (z - sj.z0) * hw_j;
                for y in oy0..oy1 {
                    let row_i = zi_off + (y - si.y0) * si.width;
                    let row_j = zj_off + (y - sj.y0) * sj.width;
                    for x in ox0..ox1 {
                        let li = ti.labels[row_i + (x - si.x0)];
                        let lj = tj.labels[row_j + (x - sj.x0)];
                        let gi = if li != 0 { local_to_global[i][&li] } else { 0 };
                        let gj = if lj != 0 { local_to_global[j][&lj] } else { 0 };
                        if gi != 0 {
                            *vol_a.entry(gi).or_insert(0) += 1;
                        }
                        if gj != 0 {
                            *vol_b.entry(gj).or_insert(0) += 1;
                        }
                        if gi != 0 && gj != 0 {
                            *inter.entry((gi, gj)).or_insert(0) += 1;
                        }
                    }
                }
            }

            let mut candidates: Vec<(f64, f64, usize, usize)> = Vec::new();
            for ((gi, gj), ov) in inter {
                let va = vol_a[&gi];
                let vb = vol_b[&gj];
                let union = va + vb - ov;
                let min_ab = va.min(vb);
                if union == 0 || min_ab == 0 {
                    continue;
                }
                let iou = (ov as f64) / (union as f64);
                let containment = (ov as f64) / (min_ab as f64);
                let border_clipped =
                    gid_touches_interior_border[gi] || gid_touches_interior_border[gj];

                // Centroid-inclusion check inside the overlap box.
                let ca = gid_centroid[gi];
                let cb = gid_centroid[gj];
                let ca_in_b = ca[0] >= sj.z0
                    && ca[0] < zj1
                    && ca[1] >= sj.y0
                    && ca[1] < yj1
                    && ca[2] >= sj.x0
                    && ca[2] < xj1
                    && {
                        let lbl = tj.labels
                            [(ca[0] - sj.z0) * hw_j + (ca[1] - sj.y0) * sj.width + (ca[2] - sj.x0)];
                        lbl != 0 && local_to_global[j].get(&lbl) == Some(&gj)
                    };
                let cb_in_a = cb[0] >= si.z0
                    && cb[0] < zi1
                    && cb[1] >= si.y0
                    && cb[1] < yi1
                    && cb[2] >= si.x0
                    && cb[2] < xi1
                    && {
                        let lbl = ti.labels
                            [(cb[0] - si.z0) * hw_i + (cb[1] - si.y0) * si.width + (cb[2] - si.x0)];
                        lbl != 0 && local_to_global[i].get(&lbl) == Some(&gi)
                    };
                let centroid_linked = (ca_in_b || cb_in_a) && ov >= 2 && containment >= 0.45;

                let matched = iou >= iou_match_thresh
                    || (border_clipped
                        && containment >= 0.55
                        && ov >= 2
                        && iou >= iou_match_thresh * 0.4)
                    || (containment >= 0.75 && ov >= 4 && iou >= iou_match_thresh * 0.5)
                    || centroid_linked;

                if matched {
                    candidates.push((iou, containment, gi, gj));
                }
            }

            candidates.sort_by(|a, b| {
                b.0.total_cmp(&a.0)
                    .then_with(|| b.1.total_cmp(&a.1))
                    .then_with(|| a.2.cmp(&b.2))
                    .then_with(|| a.3.cmp(&b.3))
            });

            let mut matched_a = BTreeMap::new();
            let mut matched_b = BTreeMap::new();
            for (_iou, _cont, gi, gj) in candidates {
                if matched_a.contains_key(&gi) || matched_b.contains_key(&gj) {
                    continue;
                }
                if dsu.union(gi, gj) {
                    merged_pair_count += 1;
                }
                matched_a.insert(gi, true);
                matched_b.insert(gj, true);
            }
        }
    }

    // Pass 1: Paint disjoint tile core regions using unified DSU roots.
    let mut raw_canvas = vec![0usize; full_dhw];
    for (idx, t) in tiles.iter().enumerate() {
        let spec = &t.tile;
        let tile_hw = spec.height * spec.width;
        for z in spec.core_z0..spec.core_z1 {
            let lz_off = (z - spec.z0) * tile_hw;
            let gz_off = z * full_hw;
            for y in spec.core_y0..spec.core_y1 {
                let local_row = lz_off + (y - spec.y0) * spec.width;
                let full_row = gz_off + y * width;
                for x in spec.core_x0..spec.core_x1 {
                    let local_lbl = t.labels[local_row + (x - spec.x0)];
                    if local_lbl != 0 {
                        let gid = local_to_global[idx][&local_lbl];
                        raw_canvas[full_row + x] = dsu.find(gid);
                    }
                }
            }
        }
    }

    // Pass 2: 6-connected 3D seam completion for seam-crossing instances into unclaimed background.
    let mut seam_crossers: Vec<usize> = (1..next_gid)
        .filter(|&gid| gid_core_vol[gid] > 0 && gid_full_vol[gid] > gid_core_vol[gid])
        .collect();
    seam_crossers.sort_by(|&a, &b| {
        gid_touches_interior_border[a]
            .cmp(&gid_touches_interior_border[b])
            .then_with(|| gid_min_interior_margin[b].cmp(&gid_min_interior_margin[a]))
            .then_with(|| gid_full_vol[b].cmp(&gid_full_vol[a]))
            .then_with(|| gid_tile_local[a].cmp(&gid_tile_local[b]))
    });

    if !seam_crossers.is_empty() {
        let mut queue = VecDeque::new();
        for gid in seam_crossers {
            let (tile_idx, local_lbl) = gid_tile_local[gid];
            let t = &tiles[tile_idx];
            let spec = &t.tile;
            let root = dsu.find(gid);
            let tile_hw = spec.height * spec.width;
            let tile_dhw = spec.depth * tile_hw;
            let mut visited = vec![false; tile_dhw];
            queue.clear();

            for gz in spec.core_z0..spec.core_z1 {
                let lz = gz - spec.z0;
                let lz_off = lz * tile_hw;
                for gy in spec.core_y0..spec.core_y1 {
                    let ly = gy - spec.y0;
                    let lrow = lz_off + ly * spec.width;
                    for gx in spec.core_x0..spec.core_x1 {
                        let lx = gx - spec.x0;
                        let lidx = lrow + lx;
                        if t.labels[lidx] == local_lbl {
                            visited[lidx] = true;
                            queue.push_back((lz, ly, lx));
                        }
                    }
                }
            }

            while let Some((lz, ly, lx)) = queue.pop_front() {
                let nbrs = [
                    (lz.wrapping_sub(1), ly, lx, lz > 0),
                    (lz + 1, ly, lx, lz + 1 < spec.depth),
                    (lz, ly.wrapping_sub(1), lx, ly > 0),
                    (lz, ly + 1, lx, ly + 1 < spec.height),
                    (lz, ly, lx.wrapping_sub(1), lx > 0),
                    (lz, ly, lx + 1, lx + 1 < spec.width),
                ];
                for (nz, ny, nx, ok) in nbrs {
                    if !ok {
                        continue;
                    }
                    let nidx = nz * tile_hw + ny * spec.width + nx;
                    if visited[nidx] || t.labels[nidx] != local_lbl {
                        continue;
                    }
                    visited[nidx] = true;
                    let gz = spec.z0 + nz;
                    let gy = spec.y0 + ny;
                    let gx = spec.x0 + nx;
                    let canvas_idx = gz * full_hw + gy * width + gx;
                    if raw_canvas[canvas_idx] == 0 {
                        raw_canvas[canvas_idx] = root;
                        queue.push_back((nz, ny, nx));
                    } else if raw_canvas[canvas_idx] == root {
                        queue.push_back((nz, ny, nx));
                    }
                }
            }
        }
    }

    // Compact non-zero roots deterministically in (z, y, x) scanline order to 1..=object_count.
    let mut root_remap: BTreeMap<usize, u32> = BTreeMap::new();
    let mut labels = vec![0u32; full_dhw];
    let mut next_final = 1u32;
    for (i, &root) in raw_canvas.iter().enumerate() {
        if root != 0 {
            let id = *root_remap.entry(root).or_insert_with(|| {
                let assigned = next_final;
                next_final = next_final.saturating_add(1);
                assigned
            });
            labels[i] = id;
        }
    }

    Ok(StitchedInstances3dResult {
        depth,
        height,
        width,
        labels,
        object_count: next_final - 1,
        merged_pair_count,
    })
}

/// Deterministically blend overlapping float32 3D image-to-image tiles into a seamless
/// full-resolution volume using separable 3D raised-cosine Hann window weights.
pub fn blend_image_to_image_tiles_3d(
    tiles: &[ImageToImageTile3d],
    full_d: usize,
    full_h: usize,
    full_w: usize,
) -> EngineResult<Vec<f32>> {
    if full_d == 0 || full_h == 0 || full_w == 0 {
        return Err(EngineError::InvalidInput(
            "blend_image_to_image_tiles_3d requires full_d, full_h, and full_w > 0".to_string(),
        ));
    }
    let full_hw = full_h.checked_mul(full_w).ok_or_else(|| {
        EngineError::InvalidInput("blend_image_to_image_tiles_3d slice size overflow".to_string())
    })?;
    let full_dhw = full_d.checked_mul(full_hw).ok_or_else(|| {
        EngineError::InvalidInput("blend_image_to_image_tiles_3d volume size overflow".to_string())
    })?;
    if full_dhw > MAX_ONNX_3D_VOXELS {
        return Err(EngineError::InvalidInput(format!(
            "blend_image_to_image_tiles_3d voxel count {full_d}x{full_h}x{full_w} ({full_dhw}) exceeds maximum {MAX_ONNX_3D_VOXELS}"
        )));
    }
    if tiles.is_empty() {
        return Err(EngineError::EmptyData(
            "blend_image_to_image_tiles_3d requires at least one tile".to_string(),
        ));
    }

    let mut val_sum = vec![0.0f64; full_dhw];
    let mut w_sum = vec![0.0f64; full_dhw];

    for t in tiles {
        let spec = &t.tile;
        if spec.depth == 0 || spec.height == 0 || spec.width == 0 {
            return Err(EngineError::InvalidInput(format!(
                "3D tile {} has zero dimension {}x{}x{}",
                spec.tile_index, spec.depth, spec.height, spec.width
            )));
        }
        let tile_hw = spec
            .height
            .checked_mul(spec.width)
            .ok_or_else(|| EngineError::InvalidInput("3D tile slice overflow".to_string()))?;
        let expected_len = spec
            .depth
            .checked_mul(tile_hw)
            .ok_or_else(|| EngineError::InvalidInput("3D tile volume overflow".to_string()))?;
        if t.volume.len() != expected_len {
            return Err(EngineError::DimensionMismatch {
                expected: format!(
                    "{}x{}x{} ({expected_len})",
                    spec.depth, spec.height, spec.width
                ),
                actual: t.volume.len().to_string(),
            });
        }
        let z1 = spec
            .z0
            .checked_add(spec.depth)
            .ok_or_else(|| EngineError::InvalidInput("3D tile z1 overflow".to_string()))?;
        let y1 = spec
            .y0
            .checked_add(spec.height)
            .ok_or_else(|| EngineError::InvalidInput("3D tile y1 overflow".to_string()))?;
        let x1 = spec
            .x0
            .checked_add(spec.width)
            .ok_or_else(|| EngineError::InvalidInput("3D tile x1 overflow".to_string()))?;
        if z1 > full_d || y1 > full_h || x1 > full_w {
            return Err(EngineError::InvalidInput(format!(
                "3D tile {} bounds ({}..{}, {}..{}, {}..{}) exceed volume {}x{}x{}",
                spec.tile_index, spec.z0, z1, spec.y0, y1, spec.x0, x1, full_d, full_h, full_w
            )));
        }

        let wz = hann_axis_weights(spec.z0, spec.depth, full_d);
        let wy = hann_axis_weights(spec.y0, spec.height, full_h);
        let wx = hann_axis_weights(spec.x0, spec.width, full_w);

        for (lz, &wz_val) in wz.iter().enumerate() {
            let gz_off = (spec.z0 + lz) * full_hw;
            let lz_off = lz * tile_hw;
            for (ly, &wy_val) in wy.iter().enumerate() {
                let wzy = wz_val * wy_val;
                let full_row = gz_off + (spec.y0 + ly) * full_w;
                let local_row = lz_off + ly * spec.width;
                for (lx, &wx_val) in wx.iter().enumerate() {
                    let v = t.volume[local_row + lx];
                    if !v.is_finite() {
                        continue;
                    }
                    let weight = wzy * wx_val;
                    let dst = full_row + spec.x0 + lx;
                    val_sum[dst] += weight * f64::from(v);
                    w_sum[dst] += weight;
                }
            }
        }
    }

    let mut out = vec![0.0f32; full_dhw];
    for i in 0..full_dhw {
        if w_sum[i] > 0.0 {
            out[i] = (val_sum[i] / w_sum[i]) as f32;
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// 12. 2.5D Ortho-Plane / Z-Stack Stitcher & Probability Fusion
// ---------------------------------------------------------------------------

/// Configuration parameters for `segment_3d_25d_ortho_stitch`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OrthoStitchParams {
    #[serde(default = "default_ortho_iou_thresh")]
    pub iou_thresh: f64,
    #[serde(default = "default_ortho_containment_thresh")]
    pub containment_thresh: f64,
    #[serde(default = "default_ortho_min_z_slices")]
    pub min_z_slices: usize,
    #[serde(default = "default_ortho_min_voxel_count")]
    pub min_voxel_count: usize,
    #[serde(default = "default_ortho_prob_weight")]
    pub ortho_prob_weight: f64,
    #[serde(default = "default_ortho_prob_min_support")]
    pub ortho_prob_min_support: f64,
}

fn default_ortho_iou_thresh() -> f64 {
    0.35
}
fn default_ortho_containment_thresh() -> f64 {
    0.55
}
fn default_ortho_min_z_slices() -> usize {
    2
}
fn default_ortho_min_voxel_count() -> usize {
    4
}
fn default_ortho_prob_weight() -> f64 {
    0.25
}
fn default_ortho_prob_min_support() -> f64 {
    0.25
}

impl Default for OrthoStitchParams {
    fn default() -> Self {
        Self {
            iou_thresh: default_ortho_iou_thresh(),
            containment_thresh: default_ortho_containment_thresh(),
            min_z_slices: default_ortho_min_z_slices(),
            min_voxel_count: default_ortho_min_voxel_count(),
            ortho_prob_weight: default_ortho_prob_weight(),
            ortho_prob_min_support: default_ortho_prob_min_support(),
        }
    }
}

/// Complete output of `segment_3d_25d_ortho_stitch`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OrthoStitchResult {
    pub depth: usize,
    pub height: usize,
    pub width: usize,
    pub labels: Vec<u32>,
    pub object_count: u32,
    pub stitched_links: usize,
    pub rejected_short_z_objects: usize,
}

/// Fuse XY foreground probabilities with optional XZ and YZ ortho-plane foreground probabilities
/// (all in canonical `[D, H, W]` voxel order) using deterministic weighted averaging.
pub fn fuse_ortho_probabilities_3d(
    xy_prob: &[f32],
    xz_prob: Option<&[f32]>,
    yz_prob: Option<&[f32]>,
    depth: usize,
    height: usize,
    width: usize,
    weights_xy_xz_yz: [f64; 3],
) -> EngineResult<Vec<f32>> {
    if depth == 0 || height == 0 || width == 0 {
        return Err(EngineError::InvalidInput(
            "fuse_ortho_probabilities_3d requires depth, height, and width > 0".to_string(),
        ));
    }
    let dhw = depth
        .checked_mul(height)
        .and_then(|v| v.checked_mul(width))
        .ok_or_else(|| {
            EngineError::InvalidInput("fuse_ortho_probabilities_3d size overflow".to_string())
        })?;
    if dhw > MAX_ONNX_3D_VOXELS {
        return Err(EngineError::InvalidInput(format!(
            "fuse_ortho_probabilities_3d voxel count {dhw} exceeds maximum {MAX_ONNX_3D_VOXELS}"
        )));
    }
    if xy_prob.len() != dhw {
        return Err(EngineError::DimensionMismatch {
            expected: format!("xy_prob: {depth}x{height}x{width} ({dhw})"),
            actual: xy_prob.len().to_string(),
        });
    }
    if let Some(xz) = xz_prob {
        if xz.len() != dhw {
            return Err(EngineError::DimensionMismatch {
                expected: format!("xz_prob: {depth}x{height}x{width} ({dhw})"),
                actual: xz.len().to_string(),
            });
        }
    }
    if let Some(yz) = yz_prob {
        if yz.len() != dhw {
            return Err(EngineError::DimensionMismatch {
                expected: format!("yz_prob: {depth}x{height}x{width} ({dhw})"),
                actual: yz.len().to_string(),
            });
        }
    }
    for &w in &weights_xy_xz_yz {
        if !w.is_finite() || w < 0.0 {
            return Err(EngineError::InvalidInput(format!(
                "fuse_ortho_probabilities_3d weights must be finite and >= 0, got {weights_xy_xz_yz:?}"
            )));
        }
    }

    let w_xy = weights_xy_xz_yz[0];
    let w_xz = if xz_prob.is_some() {
        weights_xy_xz_yz[1]
    } else {
        0.0
    };
    let w_yz = if yz_prob.is_some() {
        weights_xy_xz_yz[2]
    } else {
        0.0
    };
    let w_total = w_xy + w_xz + w_yz;
    if w_total <= 0.0 {
        return Err(EngineError::InvalidInput(
            "fuse_ortho_probabilities_3d active weight sum must be > 0".to_string(),
        ));
    }

    let clean = |v: f32| -> f64 {
        if v.is_finite() {
            f64::from(v).clamp(0.0, 1.0)
        } else {
            0.0
        }
    };

    let mut out = vec![0.0f32; dhw];
    for i in 0..dhw {
        let mut acc = w_xy * clean(xy_prob[i]);
        if let Some(xz) = xz_prob {
            acc += w_xz * clean(xz[i]);
        }
        if let Some(yz) = yz_prob {
            acc += w_yz * clean(yz[i]);
        }
        out[i] = ((acc / w_total).clamp(0.0, 1.0)) as f32;
    }
    Ok(out)
}

/// Exact deterministic Kuhn–Munkres (Hungarian) maximum-weight 1-to-1 bipartite matching
/// on a rectangular weight matrix `weights` (`n_rows x n_cols`, non-negative weights; `0.0` = no edge).
/// Returns matched `(row, col)` pairs with strictly positive weight.
fn hungarian_max_weight_matching(
    n_rows: usize,
    n_cols: usize,
    weights: &[f64],
) -> Vec<(usize, usize)> {
    if n_rows == 0 || n_cols == 0 {
        return Vec::new();
    }
    let k = n_rows.max(n_cols);
    let mut max_w = 0.0f64;
    for &w in weights {
        if w.is_finite() && w > max_w {
            max_w = w;
        }
    }
    if max_w <= 0.0 {
        return Vec::new();
    }

    // 1-indexed Kuhn–Munkres potentials minimizing cost = max_w - weight.
    let mut u = vec![0.0f64; k + 1];
    let mut v = vec![0.0f64; k + 1];
    let mut p = vec![0usize; k + 1];
    let mut way = vec![0usize; k + 1];

    let cost = |r: usize, c: usize| -> f64 {
        if r < n_rows && c < n_cols {
            let w = weights[r * n_cols + c];
            if w.is_finite() && w > 0.0 {
                max_w - w
            } else {
                max_w
            }
        } else {
            max_w
        }
    };

    for i in 1..=k {
        p[0] = i;
        let mut j0 = 0usize;
        let mut minv = vec![f64::INFINITY; k + 1];
        let mut used = vec![false; k + 1];
        loop {
            used[j0] = true;
            let i0 = p[j0];
            let mut delta = f64::INFINITY;
            let mut j1 = 0usize;
            for j in 1..=k {
                if !used[j] {
                    let cur = cost(i0 - 1, j - 1) - u[i0] - v[j];
                    if cur < minv[j] - 1e-12 {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if minv[j] < delta - 1e-12 {
                        delta = minv[j];
                        j1 = j;
                    }
                }
            }
            for j in 0..=k {
                if used[j] {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
            if p[j0] == 0 {
                break;
            }
        }
        loop {
            let j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
            if j0 == 0 {
                break;
            }
        }
    }

    let mut matches = Vec::new();
    for (j, &i) in p.iter().enumerate().take(k + 1).skip(1) {
        if i >= 1 && i <= n_rows && j <= n_cols {
            let r = i - 1;
            let c = j - 1;
            if weights[r * n_cols + c] > 0.0 {
                matches.push((r, c));
            }
        }
    }
    matches.sort_unstable();
    matches
}

/// Deterministic 2.5D ortho-plane / Z-stack instance stitcher:
/// takes per-Z-slice 2D instance labels `[D, H, W]` plus optional XZ/YZ ortho probability volumes,
/// performs exact Hungarian optimal 1-to-1 matching across consecutive Z slices
/// (`IoU >= iou_thresh` or containment `>= containment_thresh`, rejecting Z-merges across splits
/// or XZ/YZ probability gaps), filters by `min_z_slices` and `min_voxel_count`, and deterministically
/// relabels surviving 3D objects to `1..=object_count`.
pub fn segment_3d_25d_ortho_stitch(
    xy_slice_labels: &[u32],
    xz_prob_opt: Option<&[f32]>,
    yz_prob_opt: Option<&[f32]>,
    depth: usize,
    height: usize,
    width: usize,
    params: &OrthoStitchParams,
) -> EngineResult<OrthoStitchResult> {
    if depth == 0 || height == 0 || width == 0 {
        return Err(EngineError::InvalidInput(
            "segment_3d_25d_ortho_stitch requires depth, height, and width > 0".to_string(),
        ));
    }
    if !params.iou_thresh.is_finite() || params.iou_thresh <= 0.0 || params.iou_thresh > 1.0 {
        return Err(EngineError::InvalidInput(format!(
            "iou_thresh must be finite in (0, 1], got {}",
            params.iou_thresh
        )));
    }
    if !params.containment_thresh.is_finite()
        || params.containment_thresh <= 0.0
        || params.containment_thresh > 1.0
    {
        return Err(EngineError::InvalidInput(format!(
            "containment_thresh must be finite in (0, 1], got {}",
            params.containment_thresh
        )));
    }
    if !params.ortho_prob_weight.is_finite() || params.ortho_prob_weight < 0.0 {
        return Err(EngineError::InvalidInput(format!(
            "ortho_prob_weight must be finite and >= 0, got {}",
            params.ortho_prob_weight
        )));
    }
    if !params.ortho_prob_min_support.is_finite()
        || !(0.0..=1.0).contains(&params.ortho_prob_min_support)
    {
        return Err(EngineError::InvalidInput(format!(
            "ortho_prob_min_support must be finite in [0, 1], got {}",
            params.ortho_prob_min_support
        )));
    }
    let hw = height
        .checked_mul(width)
        .ok_or_else(|| EngineError::InvalidInput("2.5D stitch slice size overflow".to_string()))?;
    let dhw = depth
        .checked_mul(hw)
        .ok_or_else(|| EngineError::InvalidInput("2.5D stitch volume size overflow".to_string()))?;
    if dhw > MAX_ONNX_3D_VOXELS {
        return Err(EngineError::InvalidInput(format!(
            "2.5D stitch volume {depth}x{height}x{width} ({dhw} voxels) exceeds maximum {MAX_ONNX_3D_VOXELS}"
        )));
    }
    if xy_slice_labels.len() != dhw {
        return Err(EngineError::DimensionMismatch {
            expected: format!("xy_slice_labels: {depth}x{height}x{width} ({dhw})"),
            actual: xy_slice_labels.len().to_string(),
        });
    }
    if let Some(xz) = xz_prob_opt {
        if xz.len() != dhw {
            return Err(EngineError::DimensionMismatch {
                expected: format!("xz_prob: {depth}x{height}x{width} ({dhw})"),
                actual: xz.len().to_string(),
            });
        }
    }
    if let Some(yz) = yz_prob_opt {
        if yz.len() != dhw {
            return Err(EngineError::DimensionMismatch {
                expected: format!("yz_prob: {depth}x{height}x{width} ({dhw})"),
                actual: yz.len().to_string(),
            });
        }
    }

    // Assign a global node ID to every distinct (z, local_2d_label) present in the stack.
    let mut slice_maps: Vec<BTreeMap<u32, usize>> = Vec::with_capacity(depth);
    let mut node_area: Vec<usize> = vec![0];
    let mut node_z: Vec<usize> = vec![0];
    let mut next_node = 1usize;

    for z in 0..depth {
        let mut map = BTreeMap::new();
        let slice = &xy_slice_labels[z * hw..(z + 1) * hw];
        for &lbl in slice {
            if lbl == 0 {
                continue;
            }
            let nid = *map.entry(lbl).or_insert_with(|| {
                let id = next_node;
                next_node += 1;
                node_area.push(0);
                node_z.push(z);
                id
            });
            node_area[nid] += 1;
        }
        slice_maps.push(map);
    }

    let mut dsu = DisjointSet::new(next_node);
    let mut stitched_links = 0usize;
    let has_ortho = xz_prob_opt.is_some() || yz_prob_opt.is_some();

    let ortho_interface_prob = |z: usize, p_idx: usize| -> f64 {
        let idx0 = z * hw + p_idx;
        let idx1 = (z + 1) * hw + p_idx;
        let mut sum = 0.0;
        let mut cnt = 0.0;
        if let Some(xz) = xz_prob_opt {
            let a = if xz[idx0].is_finite() {
                f64::from(xz[idx0]).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let b = if xz[idx1].is_finite() {
                f64::from(xz[idx1]).clamp(0.0, 1.0)
            } else {
                0.0
            };
            sum += 0.5 * (a + b);
            cnt += 1.0;
        }
        if let Some(yz) = yz_prob_opt {
            let a = if yz[idx0].is_finite() {
                f64::from(yz[idx0]).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let b = if yz[idx1].is_finite() {
                f64::from(yz[idx1]).clamp(0.0, 1.0)
            } else {
                0.0
            };
            sum += 0.5 * (a + b);
            cnt += 1.0;
        }
        if cnt > 0.0 {
            sum / cnt
        } else {
            1.0
        }
    };

    for z in 0..depth.saturating_sub(1) {
        let s0 = &xy_slice_labels[z * hw..(z + 1) * hw];
        let s1 = &xy_slice_labels[(z + 1) * hw..(z + 2) * hw];

        let mut inter_cnt: BTreeMap<(usize, usize), usize> = BTreeMap::new();
        let mut inter_ortho_sum: BTreeMap<(usize, usize), f64> = BTreeMap::new();

        for p_idx in 0..hw {
            let l0 = s0[p_idx];
            let l1 = s1[p_idx];
            if l0 == 0 || l1 == 0 {
                continue;
            }
            let n0 = slice_maps[z][&l0];
            let n1 = slice_maps[z + 1][&l1];
            *inter_cnt.entry((n0, n1)).or_insert(0) += 1;
            if has_ortho {
                *inter_ortho_sum.entry((n0, n1)).or_insert(0.0) += ortho_interface_prob(z, p_idx);
            }
        }

        // Collect eligible bipartite edges between slice z and slice z+1.
        let mut edges: Vec<(usize, usize, f64)> = Vec::new();
        for ((n0, n1), ov) in inter_cnt {
            let a0 = node_area[n0];
            let a1 = node_area[n1];
            let union = a0 + a1 - ov;
            let min_a = a0.min(a1);
            if union == 0 || min_a == 0 {
                continue;
            }
            let iou = (ov as f64) / (union as f64);
            let containment = (ov as f64) / (min_a as f64);
            let ortho_mean = if has_ortho {
                inter_ortho_sum.get(&(n0, n1)).copied().unwrap_or(0.0) / (ov as f64)
            } else {
                1.0
            };

            if has_ortho && ortho_mean < params.ortho_prob_min_support {
                continue;
            }

            let eligible =
                iou >= params.iou_thresh || (containment >= params.containment_thresh && ov >= 2);
            if !eligible {
                continue;
            }

            // Combined deterministic weight favoring high IoU, containment, and ortho agreement.
            let base_score = iou + 0.25 * containment;
            let score = if has_ortho {
                base_score * (1.0 + params.ortho_prob_weight * ortho_mean)
            } else {
                base_score
            };
            edges.push((n0, n1, score));
        }

        if edges.is_empty() {
            continue;
        }

        // Decompose into connected bipartite components so exact Hungarian runs in O(k^3)
        // on tiny local neighborhoods even for dense tissue slices.
        let mut adj_l: BTreeMap<usize, Vec<(usize, f64)>> = BTreeMap::new();
        let mut adj_r: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for &(l, r, w) in &edges {
            adj_l.entry(l).or_default().push((r, w));
            adj_r.entry(r).or_default().push(l);
        }

        let mut visited_l: BTreeMap<usize, bool> = BTreeMap::new();
        let mut visited_r: BTreeMap<usize, bool> = BTreeMap::new();
        let all_left: Vec<usize> = adj_l.keys().copied().collect();

        for start_l in all_left {
            if visited_l.contains_key(&start_l) {
                continue;
            }
            let mut comp_l = Vec::new();
            let mut comp_r = Vec::new();
            let mut q_l = VecDeque::new();
            let mut q_r = VecDeque::new();
            visited_l.insert(start_l, true);
            q_l.push_back(start_l);

            while !q_l.is_empty() || !q_r.is_empty() {
                while let Some(l) = q_l.pop_front() {
                    comp_l.push(l);
                    if let Some(nbrs) = adj_l.get(&l) {
                        for &(r, _) in nbrs {
                            if let std::collections::btree_map::Entry::Vacant(e) =
                                visited_r.entry(r)
                            {
                                e.insert(true);
                                q_r.push_back(r);
                            }
                        }
                    }
                }
                while let Some(r) = q_r.pop_front() {
                    comp_r.push(r);
                    if let Some(nbrs) = adj_r.get(&r) {
                        for &l in nbrs {
                            if let std::collections::btree_map::Entry::Vacant(e) =
                                visited_l.entry(l)
                            {
                                e.insert(true);
                                q_l.push_back(l);
                            }
                        }
                    }
                }
            }

            comp_l.sort_unstable();
            comp_r.sort_unstable();

            if comp_l.len().max(comp_r.len()) <= 256 {
                let mut r_idx_map = BTreeMap::new();
                for (ci, &r) in comp_r.iter().enumerate() {
                    r_idx_map.insert(r, ci);
                }
                let mut mat = vec![0.0f64; comp_l.len() * comp_r.len()];
                for (ri, &l) in comp_l.iter().enumerate() {
                    if let Some(nbrs) = adj_l.get(&l) {
                        for &(r, w) in nbrs {
                            let ci = r_idx_map[&r];
                            mat[ri * comp_r.len() + ci] = w;
                        }
                    }
                }
                for (ri, ci) in hungarian_max_weight_matching(comp_l.len(), comp_r.len(), &mat) {
                    if dsu.union(comp_l[ri], comp_r[ci]) {
                        stitched_links += 1;
                    }
                }
            } else {
                // Deterministic greedy fallback for unusually giant single components.
                let mut comp_edges = Vec::new();
                for &l in &comp_l {
                    if let Some(nbrs) = adj_l.get(&l) {
                        for &(r, w) in nbrs {
                            comp_edges.push((w, l, r));
                        }
                    }
                }
                comp_edges.sort_by(|a, b| {
                    b.0.total_cmp(&a.0)
                        .then_with(|| a.1.cmp(&b.1))
                        .then_with(|| a.2.cmp(&b.2))
                });
                let mut used_l = BTreeMap::new();
                let mut used_r = BTreeMap::new();
                for (_w, l, r) in comp_edges {
                    if used_l.contains_key(&l) || used_r.contains_key(&r) {
                        continue;
                    }
                    used_l.insert(l, true);
                    used_r.insert(r, true);
                    if dsu.union(l, r) {
                        stitched_links += 1;
                    }
                }
            }
        }
    }

    // Aggregate Z-slice persistence & voxel counts per unified 3D root.
    let mut root_voxels: BTreeMap<usize, usize> = BTreeMap::new();
    let mut root_z_min: BTreeMap<usize, usize> = BTreeMap::new();
    let mut root_z_max: BTreeMap<usize, usize> = BTreeMap::new();
    let mut root_z_count: BTreeMap<usize, usize> = BTreeMap::new();
    let mut root_z_seen: BTreeMap<(usize, usize), bool> = BTreeMap::new();

    for nid in 1..next_node {
        let root = dsu.find(nid);
        *root_voxels.entry(root).or_insert(0) += node_area[nid];
        let z = node_z[nid];
        root_z_min
            .entry(root)
            .and_modify(|v| *v = (*v).min(z))
            .or_insert(z);
        root_z_max
            .entry(root)
            .and_modify(|v| *v = (*v).max(z))
            .or_insert(z);
        if root_z_seen.insert((root, z), true).is_none() {
            *root_z_count.entry(root).or_insert(0) += 1;
        }
    }

    let mut keep_root: BTreeMap<usize, bool> = BTreeMap::new();
    let mut rejected_short_z_objects = 0usize;
    for (&root, &vox) in &root_voxels {
        let z_slices = root_z_count.get(&root).copied().unwrap_or(0);
        if z_slices < params.min_z_slices {
            rejected_short_z_objects += 1;
            continue;
        }
        if vox < params.min_voxel_count {
            continue;
        }
        keep_root.insert(root, true);
    }

    // Deterministically relabel surviving 3D objects in (z, y, x) scanline order to 1..=object_count.
    let mut final_remap: BTreeMap<usize, u32> = BTreeMap::new();
    let mut labels = vec![0u32; dhw];
    let mut next_final = 1u32;

    for (z, slice_map) in slice_maps.iter().enumerate().take(depth) {
        let z_off = z * hw;
        for p in 0..hw {
            let local = xy_slice_labels[z_off + p];
            if local == 0 {
                continue;
            }
            let nid = slice_map[&local];
            let root = dsu.find(nid);
            if keep_root.contains_key(&root) {
                let fid = *final_remap.entry(root).or_insert_with(|| {
                    let assigned = next_final;
                    next_final = next_final.saturating_add(1);
                    assigned
                });
                labels[z_off + p] = fid;
            }
        }
    }

    Ok(OrthoStitchResult {
        depth,
        height,
        width,
        labels,
        object_count: next_final - 1,
        stitched_links,
        rejected_short_z_objects,
    })
}

// ---------------------------------------------------------------------------
// 13. True 3D Dense-Nuclei Boundary / Offset Decoder (2-ch & 5-ch NCDHW)
// ---------------------------------------------------------------------------

/// Configuration parameters for `decode_nuclei_3d_boundary_offset`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Nuclei3dBoundaryOffsetParams {
    #[serde(default = "default_prob_thresh")]
    pub fg_thresh: f32,
    #[serde(default = "default_boundary_thresh_f32")]
    pub boundary_thresh: f32,
    #[serde(default = "default_nuclei3d_min_voxels")]
    pub min_voxels: usize,
    #[serde(default = "default_nuclei3d_max_instances")]
    pub max_instances: usize,
    #[serde(default = "default_nuclei3d_seed_prominence")]
    pub seed_prominence: f64,
    #[serde(default = "default_nuclei3d_offset_vote_weight")]
    pub offset_vote_weight: f64,
    #[serde(default = "default_nuclei3d_min_seed_distance_um")]
    pub min_seed_distance_um: f64,
    #[serde(default)]
    pub connectivity: crate::objects3d::Connectivity3d,
}

fn default_boundary_thresh_f32() -> f32 {
    0.5
}
fn default_nuclei3d_min_voxels() -> usize {
    8
}
fn default_nuclei3d_max_instances() -> usize {
    8192
}
fn default_nuclei3d_seed_prominence() -> f64 {
    0.15
}
fn default_nuclei3d_offset_vote_weight() -> f64 {
    0.5
}
fn default_nuclei3d_min_seed_distance_um() -> f64 {
    1.0
}

impl Default for Nuclei3dBoundaryOffsetParams {
    fn default() -> Self {
        Self {
            fg_thresh: default_prob_thresh(),
            boundary_thresh: default_boundary_thresh_f32(),
            min_voxels: default_nuclei3d_min_voxels(),
            max_instances: default_nuclei3d_max_instances(),
            seed_prominence: default_nuclei3d_seed_prominence(),
            offset_vote_weight: default_nuclei3d_offset_vote_weight(),
            min_seed_distance_um: default_nuclei3d_min_seed_distance_um(),
            connectivity: crate::objects3d::Connectivity3d::TwentySix,
        }
    }
}

/// Single decoded 3D nucleus instance.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Nuclei3dInstance {
    pub id: u32,
    pub voxel_count: usize,
    pub volume_um3: f64,
    pub centroid_zyx_vox: [f64; 3],
    pub centroid_zyx_um: [f64; 3],
    /// `[min_z, min_y, min_x, max_z_excl, max_y_excl, max_x_excl]`
    pub bbox_zyx: [usize; 6],
    pub mean_fg_prob: f32,
}

/// Complete output of `decode_nuclei_3d_boundary_offset`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Nuclei3dResult {
    pub depth: usize,
    pub height: usize,
    pub width: usize,
    /// Physical voxel spacing `[dx_um, dy_um, dz_um]` matching `crate::objects3d`.
    pub voxel_size_um: [f64; 3],
    pub labels: Vec<u32>,
    pub instances: Vec<Nuclei3dInstance>,
    pub object_count: u32,
}

/// Decode dense 3D nuclei from an `[1, 5, D, H, W]` (`[fg_prob, boundary_prob, dz, dy, dx]`)
/// OR `[1, 2, D, H, W]` (`[fg_prob, boundary_prob]`) ONNX output volume via anisotropic 3D EDT
/// seed prominence, optional 5-channel offset-convergence voting, anisotropic seed NMS, and
/// deterministic 3D Meyer watershed from `crate::objects3d::watershed_3d`.
///
/// `voxel_size_um` uses `[dx_um, dy_um, dz_um]` (matching `crate::objects3d`).
pub fn decode_nuclei_3d_boundary_offset(
    output_ncdhw: &[f32],
    channels: usize,
    depth: usize,
    height: usize,
    width: usize,
    voxel_size_um: [f64; 3],
    params: &Nuclei3dBoundaryOffsetParams,
) -> EngineResult<Nuclei3dResult> {
    if channels != 2 && channels != 5 {
        return Err(EngineError::InvalidInput(format!(
            "decode_nuclei_3d_boundary_offset supports channels == 2 or 5, got {channels}"
        )));
    }
    if depth == 0 || height == 0 || width == 0 {
        return Err(EngineError::InvalidInput(
            "decode_nuclei_3d_boundary_offset requires depth, height, and width > 0".to_string(),
        ));
    }
    for &sp in &voxel_size_um {
        if !sp.is_finite() || sp <= 0.0 {
            return Err(EngineError::CalibrationError(format!(
                "voxel_size_um must be finite and > 0, got {voxel_size_um:?}"
            )));
        }
    }
    if !params.fg_thresh.is_finite() || !(0.0..=1.0).contains(&params.fg_thresh) {
        return Err(EngineError::InvalidInput(format!(
            "fg_thresh must be finite in [0, 1], got {}",
            params.fg_thresh
        )));
    }
    if !params.boundary_thresh.is_finite() || !(0.0..=1.0).contains(&params.boundary_thresh) {
        return Err(EngineError::InvalidInput(format!(
            "boundary_thresh must be finite in [0, 1], got {}",
            params.boundary_thresh
        )));
    }
    if !params.seed_prominence.is_finite() || !(0.0..=1.0).contains(&params.seed_prominence) {
        return Err(EngineError::InvalidInput(format!(
            "seed_prominence must be finite in [0, 1], got {}",
            params.seed_prominence
        )));
    }
    if !params.offset_vote_weight.is_finite() || !(0.0..=1.0).contains(&params.offset_vote_weight) {
        return Err(EngineError::InvalidInput(format!(
            "offset_vote_weight must be finite in [0, 1], got {}",
            params.offset_vote_weight
        )));
    }
    if !params.min_seed_distance_um.is_finite() || params.min_seed_distance_um < 0.0 {
        return Err(EngineError::InvalidInput(format!(
            "min_seed_distance_um must be finite and >= 0, got {}",
            params.min_seed_distance_um
        )));
    }

    let hw = height
        .checked_mul(width)
        .ok_or_else(|| EngineError::InvalidInput("3D nuclei slice size overflow".to_string()))?;
    let dhw = depth
        .checked_mul(hw)
        .ok_or_else(|| EngineError::InvalidInput("3D nuclei volume size overflow".to_string()))?;
    if dhw > MAX_ONNX_3D_VOXELS {
        return Err(EngineError::InvalidInput(format!(
            "3D nuclei voxel count {depth}x{height}x{width} ({dhw}) exceeds maximum {MAX_ONNX_3D_VOXELS}"
        )));
    }
    let expected_len = channels.checked_mul(dhw).ok_or_else(|| {
        EngineError::InvalidInput("3D nuclei tensor total size overflow".to_string())
    })?;
    if output_ncdhw.len() != expected_len {
        return Err(EngineError::DimensionMismatch {
            expected: format!("[1, {channels}, {depth}, {height}, {width}] ({expected_len})"),
            actual: output_ncdhw.len().to_string(),
        });
    }

    let fg_prob = &output_ncdhw[0..dhw];
    let boundary_prob = &output_ncdhw[dhw..2 * dhw];
    let offsets_opt = if channels == 5 {
        Some((
            &output_ncdhw[2 * dhw..3 * dhw],
            &output_ncdhw[3 * dhw..4 * dhw],
            &output_ncdhw[4 * dhw..5 * dhw],
        ))
    } else {
        None
    };

    let mut fg_mask = vec![false; dhw];
    let mut interior_mask = vec![false; dhw];
    let mut any_fg = false;
    let mut any_interior = false;
    for i in 0..dhw {
        let fp = fg_prob[i];
        if fp.is_finite() && fp >= params.fg_thresh {
            fg_mask[i] = true;
            any_fg = true;
            let bp = boundary_prob[i];
            if bp.is_finite() && bp < params.boundary_thresh {
                interior_mask[i] = true;
                any_interior = true;
            }
        }
    }

    if !any_fg {
        return Ok(Nuclei3dResult {
            depth,
            height,
            width,
            voxel_size_um,
            labels: vec![0u32; dhw],
            instances: Vec::new(),
            object_count: 0,
        });
    }

    // 1. Anisotropic 3D EDT on interior_mask (or fg_mask if interior_mask is empty).
    let edt_source = if any_interior {
        &interior_mask
    } else {
        &fg_mask
    };
    let edt = crate::objects3d::euclidean_distance_transform_3d(
        edt_source,
        width,
        height,
        depth,
        voxel_size_um,
    )?;
    let max_edt = edt.iter().copied().fold(0.0f64, f64::max).max(1e-9);
    let edt_norm: Vec<f64> = edt.iter().map(|&d| (d / max_edt).clamp(0.0, 1.0)).collect();

    // 2. Optional 5-channel offset-convergence voting with deterministic trilinear splatting.
    let mut vote_norm = vec![0.0f64; dhw];
    if let Some((dz_slice, dy_slice, dx_slice)) = offsets_opt {
        let mut votes = vec![0.0f64; dhw];
        let max_z = (depth - 1) as f64;
        let max_y = (height - 1) as f64;
        let max_x = (width - 1) as f64;

        for z in 0..depth {
            let z_off = z * hw;
            for y in 0..height {
                let row = z_off + y * width;
                for x in 0..width {
                    let idx = row + x;
                    if !fg_mask[idx] {
                        continue;
                    }
                    let dz = dz_slice[idx];
                    let dy = dy_slice[idx];
                    let dx = dx_slice[idx];
                    if !dz.is_finite() || !dy.is_finite() || !dx.is_finite() {
                        continue;
                    }
                    let tz = ((z as f64) + f64::from(dz)).clamp(0.0, max_z);
                    let ty = ((y as f64) + f64::from(dy)).clamp(0.0, max_y);
                    let tx = ((x as f64) + f64::from(dx)).clamp(0.0, max_x);

                    let fp = f64::from(fg_prob[idx]).clamp(0.0, 1.0);
                    let bp = if boundary_prob[idx].is_finite() {
                        f64::from(boundary_prob[idx]).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let weight = fp * (1.0 - 0.8 * bp);

                    let z0 = libm::floor(tz) as usize;
                    let y0 = libm::floor(ty) as usize;
                    let x0 = libm::floor(tx) as usize;
                    let z1 = (z0 + 1).min(depth - 1);
                    let y1 = (y0 + 1).min(height - 1);
                    let x1 = (x0 + 1).min(width - 1);
                    let fz = tz - (z0 as f64);
                    let fy = ty - (y0 as f64);
                    let fx = tx - (x0 as f64);

                    for &(cz, wz) in &[(z0, 1.0 - fz), (z1, fz)] {
                        if wz <= 0.0 {
                            continue;
                        }
                        let cz_off = cz * hw;
                        for &(cy, wy) in &[(y0, 1.0 - fy), (y1, fy)] {
                            if wy <= 0.0 {
                                continue;
                            }
                            let cy_off = cz_off + cy * width;
                            for &(cx, wx) in &[(x0, 1.0 - fx), (x1, fx)] {
                                if wx <= 0.0 {
                                    continue;
                                }
                                votes[cy_off + cx] += weight * wz * wy * wx;
                            }
                        }
                    }
                }
            }
        }

        // Light 3x3x3 box smoothing of votes so off-grid centers form clean unimodal peaks.
        let mut smoothed = vec![0.0f64; dhw];
        let mut max_vote = 0.0f64;
        for z in 0..depth {
            let z_lo = z.saturating_sub(1);
            let z_hi = (z + 1).min(depth - 1);
            for y in 0..height {
                let y_lo = y.saturating_sub(1);
                let y_hi = (y + 1).min(height - 1);
                for x in 0..width {
                    let idx = z * hw + y * width + x;
                    if !fg_mask[idx] {
                        continue;
                    }
                    let x_lo = x.saturating_sub(1);
                    let x_hi = (x + 1).min(width - 1);
                    let mut sum = 0.0;
                    for nz in z_lo..=z_hi {
                        let nz_off = nz * hw;
                        for ny in y_lo..=y_hi {
                            let ny_off = nz_off + ny * width;
                            for nx in x_lo..=x_hi {
                                let w = if nz == z && ny == y && nx == x {
                                    4.0
                                } else {
                                    1.0
                                };
                                sum += w * votes[ny_off + nx];
                            }
                        }
                    }
                    smoothed[idx] = sum;
                    if sum > max_vote {
                        max_vote = sum;
                    }
                }
            }
        }
        if max_vote > 1e-12 {
            for i in 0..dhw {
                vote_norm[i] = (smoothed[i] / max_vote).clamp(0.0, 1.0);
            }
        }
    }

    // 3. Combined seed prominence score map.
    let w_vote = if offsets_opt.is_some() {
        params.offset_vote_weight
    } else {
        0.0
    };
    let mut seed_score = vec![0.0f64; dhw];
    for i in 0..dhw {
        if !fg_mask[i] {
            continue;
        }
        let bp = if boundary_prob[i].is_finite() {
            f64::from(boundary_prob[i]).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let edt_term = edt_norm[i] * (1.0 - bp);
        seed_score[i] = (1.0 - w_vote) * edt_term + w_vote * vote_norm[i];
    }

    // 4. Find 26-connected local maxima of seed_score inside active seed domain.
    let mut peaks: Vec<(usize, usize, usize, f64)> = Vec::new();
    for z in 0..depth {
        let z_lo = z.saturating_sub(1);
        let z_hi = (z + 1).min(depth - 1);
        for y in 0..height {
            let y_lo = y.saturating_sub(1);
            let y_hi = (y + 1).min(height - 1);
            for x in 0..width {
                let idx = z * hw + y * width + x;
                let eligible = if offsets_opt.is_some() {
                    fg_mask[idx]
                } else {
                    edt_source[idx]
                };
                if !eligible {
                    continue;
                }
                let val = seed_score[idx];
                if val < params.seed_prominence {
                    continue;
                }
                let x_lo = x.saturating_sub(1);
                let x_hi = (x + 1).min(width - 1);
                let mut is_max = true;
                'nbr3d: for nz in z_lo..=z_hi {
                    let nz_off = nz * hw;
                    for ny in y_lo..=y_hi {
                        let ny_off = nz_off + ny * width;
                        for nx in x_lo..=x_hi {
                            if nz == z && ny == y && nx == x {
                                continue;
                            }
                            let nv = seed_score[ny_off + nx];
                            if nv > val || (nv == val && (nz, ny, nx) < (z, y, x)) {
                                is_max = false;
                                break 'nbr3d;
                            }
                        }
                    }
                }
                if is_max {
                    peaks.push((z, y, x, val));
                }
            }
        }
    }

    peaks.sort_by(|a, b| {
        b.3.total_cmp(&a.3)
            .then_with(|| a.0.cmp(&b.0))
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });

    // Anisotropic physical distance NMS across peaks (`voxel_size_um = [dx, dy, dz]`).
    let min_d2 = params.min_seed_distance_um * params.min_seed_distance_um;
    let [vx_um, vy_um, vz_um] = voxel_size_um;
    let mut kept_seeds: Vec<(usize, usize, usize)> = Vec::new();
    for (pz, py, px, _score) in peaks {
        if kept_seeds.len() >= params.max_instances {
            break;
        }
        let suppressed = kept_seeds.iter().any(|&(kz, ky, kx)| {
            let dz_um = ((pz as f64) - (kz as f64)) * vz_um;
            let dy_um = ((py as f64) - (ky as f64)) * vy_um;
            let dx_um = ((px as f64) - (kx as f64)) * vx_um;
            dz_um * dz_um + dy_um * dy_um + dx_um * dx_um < min_d2
        });
        if !suppressed {
            kept_seeds.push((pz, py, px));
        }
    }

    let mut markers = vec![0u32; dhw];
    let mut next_marker = 0u32;
    for &(sz, sy, sx) in &kept_seeds {
        next_marker = next_marker.saturating_add(1);
        markers[sz * hw + sy * width + sx] = next_marker;
    }

    // 4b. Guarantee every interior component (and any remaining unseeded foreground component)
    // receives at least one marker at its peak score / foreground voxel.
    for comp_mask in [edt_source, &fg_mask] {
        let (comp_labels, comp_count) = crate::objects3d::connected_components_3d(
            comp_mask,
            width,
            height,
            depth,
            params.connectivity,
        )?;
        let cc = comp_count as usize;
        if cc == 0 {
            continue;
        }
        let mut comp_has_marker = vec![false; cc + 1];
        let mut comp_best_idx = vec![usize::MAX; cc + 1];
        let mut comp_best_score = vec![f64::NEG_INFINITY; cc + 1];
        for i in 0..dhw {
            let cid = comp_labels[i] as usize;
            if cid == 0 {
                continue;
            }
            if markers[i] != 0 {
                comp_has_marker[cid] = true;
            }
            let sc = seed_score[i] + 1e-4 * f64::from(fg_prob[i]);
            if sc > comp_best_score[cid] || (sc == comp_best_score[cid] && i < comp_best_idx[cid]) {
                comp_best_score[cid] = sc;
                comp_best_idx[cid] = i;
            }
        }
        for cid in 1..=cc {
            if !comp_has_marker[cid]
                && comp_best_idx[cid] != usize::MAX
                && (next_marker as usize) < params.max_instances
            {
                next_marker = next_marker.saturating_add(1);
                markers[comp_best_idx[cid]] = next_marker;
            }
        }
    }

    // 5. Build watershed elevation surface (high on boundary walls, low at centers) and run
    // deterministic 3D Meyer priority-queue watershed via `crate::objects3d::watershed_3d`.
    let mut elevation = vec![0.0f64; dhw];
    for i in 0..dhw {
        if !fg_mask[i] {
            elevation[i] = 10.0;
            continue;
        }
        let bp = if boundary_prob[i].is_finite() {
            f64::from(boundary_prob[i]).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let fp = f64::from(fg_prob[i]).clamp(0.0, 1.0);
        elevation[i] = 2.0 * bp + (1.0 - fp) - 0.5 * edt_norm[i] - 0.5 * w_vote * vote_norm[i];
    }

    let mut raw_labels = crate::objects3d::watershed_3d(
        &elevation,
        &markers,
        &fg_mask,
        width,
        height,
        depth,
        params.connectivity,
    )?;

    // 6. Measure instances, filter by min_voxels & max_instances, and compact IDs to 1..=K.
    let num_raw = next_marker as usize;
    let mut vox_counts = vec![0usize; num_raw + 1];
    let mut sum_z = vec![0.0f64; num_raw + 1];
    let mut sum_y = vec![0.0f64; num_raw + 1];
    let mut sum_x = vec![0.0f64; num_raw + 1];
    let mut sum_fg = vec![0.0f64; num_raw + 1];
    let mut min_z = vec![depth; num_raw + 1];
    let mut min_y = vec![height; num_raw + 1];
    let mut min_x = vec![width; num_raw + 1];
    let mut max_z = vec![0usize; num_raw + 1];
    let mut max_y = vec![0usize; num_raw + 1];
    let mut max_x = vec![0usize; num_raw + 1];

    for z in 0..depth {
        let z_off = z * hw;
        for y in 0..height {
            let row = z_off + y * width;
            for x in 0..width {
                let idx = row + x;
                let lbl = raw_labels[idx] as usize;
                if lbl != 0 && lbl <= num_raw {
                    vox_counts[lbl] += 1;
                    sum_z[lbl] += z as f64;
                    sum_y[lbl] += y as f64;
                    sum_x[lbl] += x as f64;
                    sum_fg[lbl] += f64::from(fg_prob[idx]);
                    min_z[lbl] = min_z[lbl].min(z);
                    min_y[lbl] = min_y[lbl].min(y);
                    min_x[lbl] = min_x[lbl].min(x);
                    max_z[lbl] = max_z[lbl].max(z + 1);
                    max_y[lbl] = max_y[lbl].max(y + 1);
                    max_x[lbl] = max_x[lbl].max(x + 1);
                }
            }
        }
    }

    let voxel_vol_um3 = vx_um * vy_um * vz_um;
    let mut remap = vec![0u32; num_raw + 1];
    let mut instances = Vec::new();
    let mut next_final = 1u32;

    for raw_id in 1..=num_raw {
        if instances.len() >= params.max_instances {
            break;
        }
        let vc = vox_counts[raw_id];
        if vc < params.min_voxels || vc == 0 {
            continue;
        }
        let fid = next_final;
        next_final = next_final.saturating_add(1);
        remap[raw_id] = fid;
        let vf = vc as f64;
        let cz = sum_z[raw_id] / vf;
        let cy = sum_y[raw_id] / vf;
        let cx = sum_x[raw_id] / vf;
        instances.push(Nuclei3dInstance {
            id: fid,
            voxel_count: vc,
            volume_um3: vf * voxel_vol_um3,
            centroid_zyx_vox: [cz, cy, cx],
            centroid_zyx_um: [cz * vz_um, cy * vy_um, cx * vx_um],
            bbox_zyx: [
                min_z[raw_id],
                min_y[raw_id],
                min_x[raw_id],
                max_z[raw_id],
                max_y[raw_id],
                max_x[raw_id],
            ],
            mean_fg_prob: (sum_fg[raw_id] / vf) as f32,
        });
    }

    for lbl in &mut raw_labels {
        let old = *lbl as usize;
        *lbl = if old < remap.len() { remap[old] } else { 0 };
    }

    let object_count = instances.len() as u32;
    Ok(Nuclei3dResult {
        depth,
        height,
        width,
        voxel_size_um,
        labels: raw_labels,
        instances,
        object_count,
    })
}

// ---------------------------------------------------------------------------
// 14. Pure-Rust 3D Spotiflow Decoder (Stereographic S^3 -> R^3 + 3D NMS)
// ---------------------------------------------------------------------------

/// Configuration parameters for `decode_spotiflow_3d`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Spotiflow3dParams {
    #[serde(default = "default_prob_thresh")]
    pub prob_thresh: f32,
    /// Minimum anisotropic separation `[dz, dy, dx]` in voxels for 3D ellipsoidal NMS.
    #[serde(default = "default_spotiflow3d_min_distance_zyx")]
    pub min_distance_zyx: [f64; 3],
    #[serde(default = "default_spotiflow_flow_sigma")]
    pub flow_sigma: f64,
    #[serde(default = "default_spotiflow_max_spots")]
    pub max_spots: usize,
}

fn default_spotiflow3d_min_distance_zyx() -> [f64; 3] {
    [1.5, 2.0, 2.0]
}

impl Default for Spotiflow3dParams {
    fn default() -> Self {
        Self {
            prob_thresh: default_prob_thresh(),
            min_distance_zyx: default_spotiflow3d_min_distance_zyx(),
            flow_sigma: default_spotiflow_flow_sigma(),
            max_spots: default_spotiflow_max_spots(),
        }
    }
}

/// Single sub-voxel 3D spot detected by `decode_spotiflow_3d`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpotiflowSpot3d {
    pub z: f64,
    pub y: f64,
    pub x: f64,
    pub probability: f64,
}

/// Complete output of `decode_spotiflow_3d`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Spotiflow3dResult {
    pub depth: usize,
    pub height: usize,
    pub width: usize,
    pub spots: Vec<SpotiflowSpot3d>,
    pub spot_count: u32,
}

/// Inverse stereographic projection from unit 3-sphere flow `(s0, s1, s2, s3)` to 3D offset
/// `(dz, dy, dx)`: normalizes `(s0, s1, s2, s3)` onto $S^3$, then computes
/// `(u1, u2, u3) / (1 + u0)`, safely returning `(0.0, 0.0, 0.0)` near the south pole.
pub fn flow_to_vector_3d(s0: f32, s1: f32, s2: f32, s3: f32) -> (f64, f64, f64) {
    if !s0.is_finite() || !s1.is_finite() || !s2.is_finite() || !s3.is_finite() {
        return (0.0, 0.0, 0.0);
    }
    let f0 = f64::from(s0);
    let f1 = f64::from(s1);
    let f2 = f64::from(s2);
    let f3 = f64::from(s3);
    let norm = libm::sqrt(f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3);
    if !norm.is_finite() || norm <= 1e-12 {
        return (0.0, 0.0, 0.0);
    }
    let u0 = f0 / norm;
    let denom = 1.0 + u0;
    if denom <= 1e-6 {
        return (0.0, 0.0, 0.0);
    }
    let inv = 1.0 / (norm * denom);
    (f1 * inv, f2 * inv, f3 * inv)
}

/// Pure-Rust 3D Spotiflow post-processor:
/// finds 3x3x3 local maxima in `prob` `[D, H, W]` above `prob_thresh`, refines sub-voxel
/// `(z, y, x)` via stereographic 4-channel flow `flow` `[4, D, H, W]` (`s0, s1, s2, s3`)
/// scaled by `flow_sigma` and clamped to `[-1.5, 1.5]` voxels per axis, and deduplicates via
/// deterministic anisotropic ellipsoidal 3D NMS.
pub fn decode_spotiflow_3d(
    prob: &[f32],
    flow: &[f32],
    depth: usize,
    height: usize,
    width: usize,
    params: &Spotiflow3dParams,
) -> EngineResult<Spotiflow3dResult> {
    if depth == 0 || height == 0 || width == 0 {
        return Err(EngineError::InvalidInput(
            "decode_spotiflow_3d requires depth, height, and width > 0".to_string(),
        ));
    }
    let hw = height
        .checked_mul(width)
        .ok_or_else(|| EngineError::InvalidInput("Spotiflow 3D slice size overflow".to_string()))?;
    let dhw = depth.checked_mul(hw).ok_or_else(|| {
        EngineError::InvalidInput("Spotiflow 3D volume size overflow".to_string())
    })?;
    if dhw > MAX_ONNX_3D_VOXELS {
        return Err(EngineError::InvalidInput(format!(
            "Spotiflow 3D voxel count {depth}x{height}x{width} ({dhw}) exceeds maximum {MAX_ONNX_3D_VOXELS}"
        )));
    }
    if prob.len() != dhw {
        return Err(EngineError::DimensionMismatch {
            expected: format!("prob: {depth}x{height}x{width} ({dhw})"),
            actual: prob.len().to_string(),
        });
    }
    let expected_flow = dhw.checked_mul(4).ok_or_else(|| {
        EngineError::InvalidInput("Spotiflow 3D flow tensor size overflow".to_string())
    })?;
    if flow.len() != expected_flow {
        return Err(EngineError::DimensionMismatch {
            expected: format!("flow: 4x{depth}x{height}x{width} ({expected_flow})"),
            actual: flow.len().to_string(),
        });
    }
    if !params.prob_thresh.is_finite() || !(0.0..=1.0).contains(&params.prob_thresh) {
        return Err(EngineError::InvalidInput(format!(
            "prob_thresh must be finite in [0, 1], got {}",
            params.prob_thresh
        )));
    }
    if !params.flow_sigma.is_finite() || params.flow_sigma < 0.0 {
        return Err(EngineError::InvalidInput(format!(
            "flow_sigma must be finite and >= 0, got {}",
            params.flow_sigma
        )));
    }
    for &d in &params.min_distance_zyx {
        if !d.is_finite() || d < 0.0 {
            return Err(EngineError::InvalidInput(format!(
                "min_distance_zyx entries must be finite and >= 0, got {:?}",
                params.min_distance_zyx
            )));
        }
    }

    let s0 = &flow[0..dhw];
    let s1 = &flow[dhw..2 * dhw];
    let s2 = &flow[2 * dhw..3 * dhw];
    let s3 = &flow[3 * dhw..4 * dhw];

    let max_z = (depth - 1) as f64;
    let max_y = (height - 1) as f64;
    let max_x = (width - 1) as f64;

    let mut candidates = Vec::new();
    for z in 0..depth {
        let z_lo = z.saturating_sub(1);
        let z_hi = (z + 1).min(depth - 1);
        for y in 0..height {
            let y_lo = y.saturating_sub(1);
            let y_hi = (y + 1).min(height - 1);
            for x in 0..width {
                let idx = z * hw + y * width + x;
                let val = prob[idx];
                if !val.is_finite() || val < params.prob_thresh {
                    continue;
                }
                let x_lo = x.saturating_sub(1);
                let x_hi = (x + 1).min(width - 1);
                let mut is_max = true;
                'nbr: for nz in z_lo..=z_hi {
                    let nz_off = nz * hw;
                    for ny in y_lo..=y_hi {
                        let ny_off = nz_off + ny * width;
                        for nx in x_lo..=x_hi {
                            if nz == z && ny == y && nx == x {
                                continue;
                            }
                            let nv = prob[ny_off + nx];
                            if !nv.is_finite() {
                                continue;
                            }
                            if nv > val || (nv == val && (nz, ny, nx) < (z, y, x)) {
                                is_max = false;
                                break 'nbr;
                            }
                        }
                    }
                }
                if is_max {
                    let (raw_dz, raw_dy, raw_dx) =
                        flow_to_vector_3d(s0[idx], s1[idx], s2[idx], s3[idx]);
                    let dz = (raw_dz * params.flow_sigma).clamp(-1.5, 1.5);
                    let dy = (raw_dy * params.flow_sigma).clamp(-1.5, 1.5);
                    let dx = (raw_dx * params.flow_sigma).clamp(-1.5, 1.5);
                    candidates.push(SpotiflowSpot3d {
                        z: ((z as f64) + dz).clamp(0.0, max_z),
                        y: ((y as f64) + dy).clamp(0.0, max_y),
                        x: ((x as f64) + dx).clamp(0.0, max_x),
                        probability: f64::from(val),
                    });
                }
            }
        }
    }

    candidates.sort_by(|a, b| {
        b.probability
            .total_cmp(&a.probability)
            .then_with(|| a.z.total_cmp(&b.z))
            .then_with(|| a.y.total_cmp(&b.y))
            .then_with(|| a.x.total_cmp(&b.x))
    });

    let [mdz, mdy, mdx] = params.min_distance_zyx;
    let use_nms = mdz > 0.0 || mdy > 0.0 || mdx > 0.0;
    let mut kept: Vec<SpotiflowSpot3d> = Vec::new();
    for cand in candidates {
        if kept.len() >= params.max_spots {
            break;
        }
        let suppressed = use_nms
            && kept.iter().any(|k| {
                let nz = if mdz > 0.0 { (cand.z - k.z) / mdz } else { 0.0 };
                let ny = if mdy > 0.0 { (cand.y - k.y) / mdy } else { 0.0 };
                let nx = if mdx > 0.0 { (cand.x - k.x) / mdx } else { 0.0 };
                nz * nz + ny * ny + nx * nx < 1.0
            });
        if !suppressed {
            kept.push(cand);
        }
    }

    let spot_count = kept.len() as u32;
    Ok(Spotiflow3dResult {
        depth,
        height,
        width,
        spots: kept,
        spot_count,
    })
}

// ---------------------------------------------------------------------------
// 15. Interactive Cached-Embedding SAM2 Prompt Decoder (< 5 ms target)
// ---------------------------------------------------------------------------

/// Positive or negative click prompt in target image coordinates for SAM2 decoding.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Sam2PromptPoint {
    pub x: f64,
    pub y: f64,
    pub positive: bool,
}

/// Axis-aligned bounding box prompt `[x0, y0, x1, y1]` in target image coordinates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Sam2PromptBox {
    pub x0: f64,
    pub y0: f64,
    pub x1: f64,
    pub y1: f64,
}

/// Configuration parameters for `decode_sam2_prompt`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Sam2PromptParams {
    #[serde(default)]
    pub mask_threshold: f32,
    #[serde(default = "default_sam2_min_area_px")]
    pub min_area_px: usize,
    #[serde(default = "default_true")]
    pub clip_to_box: bool,
    #[serde(default = "default_true")]
    pub keep_prompted_or_largest_component: bool,
    /// Optional Ramer–Douglas–Peucker polygon simplification tolerance in pixels (`0.0` = exact).
    #[serde(default)]
    pub contour_simplify_eps: f64,
    #[serde(default)]
    pub points: Vec<Sam2PromptPoint>,
    #[serde(default)]
    pub box_prompt: Option<Sam2PromptBox>,
}

fn default_sam2_min_area_px() -> usize {
    1
}

impl Default for Sam2PromptParams {
    fn default() -> Self {
        Self {
            mask_threshold: 0.0,
            min_area_px: default_sam2_min_area_px(),
            clip_to_box: true,
            keep_prompted_or_largest_component: true,
            contour_simplify_eps: 0.0,
            points: Vec::new(),
            box_prompt: None,
        }
    }
}

/// Decoded interactive SAM2 mask + extracted outer polygon contours.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Sam2MaskResult {
    pub width: usize,
    pub height: usize,
    pub selected_mask_index: usize,
    pub selected_iou: f32,
    /// Binary mask (`0` = background, `1` = foreground).
    pub mask: Vec<u8>,
    pub area_px: usize,
    pub centroid_x: f64,
    pub centroid_y: f64,
    /// `[min_x, min_y, max_x_excl, max_y_excl]` when `area_px > 0`.
    pub bbox: Option<[usize; 4]>,
    /// Outer polygon contours in target pixel coordinates (each polygon is ordered `[x, y]` vertices).
    pub contours: Vec<Vec<[f64; 2]>>,
}

#[inline]
fn sample_logit_bilinear(
    plane: &[f32],
    logit_h: usize,
    logit_w: usize,
    target_h: usize,
    target_w: usize,
    tx: f64,
    ty: f64,
) -> f32 {
    let sx =
        ((tx + 0.5) * (logit_w as f64) / (target_w as f64) - 0.5).clamp(0.0, (logit_w - 1) as f64);
    let sy =
        ((ty + 0.5) * (logit_h as f64) / (target_h as f64) - 0.5).clamp(0.0, (logit_h - 1) as f64);
    let x0 = libm::floor(sx) as usize;
    let y0 = libm::floor(sy) as usize;
    let x1 = (x0 + 1).min(logit_w - 1);
    let y1 = (y0 + 1).min(logit_h - 1);
    let wx = (sx - (x0 as f64)) as f32;
    let wy = (sy - (y0 as f64)) as f32;

    let clean = |v: f32| if v.is_finite() { v } else { -1e6 };
    let v00 = clean(plane[y0 * logit_w + x0]);
    let v01 = clean(plane[y0 * logit_w + x1]);
    let v10 = clean(plane[y1 * logit_w + x0]);
    let v11 = clean(plane[y1 * logit_w + x1]);
    let top = v00 + wx * (v01 - v00);
    let bot = v10 + wx * (v11 - v10);
    top + wy * (bot - top)
}

fn rdp_simplify_open(pts: &[[f64; 2]], eps2: f64, out: &mut Vec<[f64; 2]>) {
    if pts.len() <= 2 {
        out.extend_from_slice(pts);
        return;
    }
    let a = pts[0];
    let b = pts[pts.len() - 1];
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let len2 = dx * dx + dy * dy;

    let mut max_d2 = -1.0f64;
    let mut split_idx = 0usize;
    for (i, &p) in pts.iter().enumerate().skip(1).take(pts.len() - 2) {
        let d2 = if len2 <= 1e-18 {
            let ex = p[0] - a[0];
            let ey = p[1] - a[1];
            ex * ex + ey * ey
        } else {
            let cross = (p[0] - a[0]) * dy - (p[1] - a[1]) * dx;
            (cross * cross) / len2
        };
        if d2 > max_d2 {
            max_d2 = d2;
            split_idx = i;
        }
    }

    if max_d2 > eps2 && split_idx > 0 && split_idx + 1 < pts.len() {
        let mut left = Vec::new();
        rdp_simplify_open(&pts[..=split_idx], eps2, &mut left);
        let mut right = Vec::new();
        rdp_simplify_open(&pts[split_idx..], eps2, &mut right);
        out.extend_from_slice(&left[..left.len().saturating_sub(1)]);
        out.extend_from_slice(&right);
    } else {
        out.push(a);
        out.push(b);
    }
}

fn rdp_simplify_closed(poly: Vec<[f64; 2]>, eps: f64) -> Vec<[f64; 2]> {
    if eps <= 0.0 || poly.len() <= 4 {
        return poly;
    }
    let mut closed = Vec::with_capacity(poly.len() + 1);
    closed.extend_from_slice(&poly);
    closed.push(poly[0]);
    let mut simplified = Vec::new();
    rdp_simplify_open(&closed, eps * eps, &mut simplified);
    if simplified.len() > 1 && simplified.first() == simplified.last() {
        simplified.pop();
    }
    if simplified.len() >= 3 {
        simplified
    } else {
        poly
    }
}

/// Fast O(bbox) marching-contour outer boundary extraction on a binary mask using a compact
/// 4-bit-per-vertex outgoing-edge grid (`0`=E, `1`=S, `2`=W, `3`=N). Collapses collinear runs
/// inline and returns outer contours sorted by descending enclosed area.
#[allow(clippy::too_many_arguments)]
fn extract_marching_contours_bbox(
    mask: &[u8],
    width: usize,
    height: usize,
    min_x: usize,
    min_y: usize,
    max_x: usize,
    max_y: usize,
    simplify_eps: f64,
) -> Vec<Vec<[f64; 2]>> {
    if min_x >= max_x || min_y >= max_y {
        return Vec::new();
    }
    let bw = max_x - min_x;
    let bh = max_y - min_y;
    let vw = bw + 1;
    let vh = bh + 1;
    let mut out_dirs = vec![0u8; vw * vh];

    // Direction bit encoding on pixel-corner grid (image coordinates: x right, y down):
    // bit 0: East (+1, 0), bit 1: South (0, +1), bit 2: West (-1, 0), bit 3: North (0, -1)
    for y in min_y..max_y {
        let ly = y - min_y;
        let row = y * width;
        let vrow = ly * vw;
        let vrow_next = (ly + 1) * vw;
        for x in min_x..max_x {
            if mask[row + x] == 0 {
                continue;
            }
            let lx = x - min_x;
            // Top exposed: (lx, ly) -> (lx+1, ly) East
            if y == 0 || mask[(y - 1) * width + x] == 0 {
                out_dirs[vrow + lx] |= 1 << 0;
            }
            // Right exposed: (lx+1, ly) -> (lx+1, ly+1) South
            if x + 1 == width || mask[row + x + 1] == 0 {
                out_dirs[vrow + lx + 1] |= 1 << 1;
            }
            // Bottom exposed: (lx+1, ly+1) -> (lx, ly+1) West
            if y + 1 == height || mask[(y + 1) * width + x] == 0 {
                out_dirs[vrow_next + lx + 1] |= 1 << 2;
            }
            // Left exposed: (lx, ly+1) -> (lx, ly) North
            if x == 0 || mask[row + x - 1] == 0 {
                out_dirs[vrow_next + lx] |= 1 << 3;
            }
        }
    }

    const DIRS: [(isize, isize); 4] = [(1, 0), (0, 1), (-1, 0), (0, -1)];
    let mut contours_with_area: Vec<(f64, Vec<[f64; 2]>)> = Vec::new();
    let max_steps = vw * vh * 4 + 4;

    for sy in 0..vh {
        for sx in 0..vw {
            let start_idx = sy * vw + sx;
            while out_dirs[start_idx] != 0 {
                let first_dir = out_dirs[start_idx].trailing_zeros() as usize;
                out_dirs[start_idx] &= !(1u8 << first_dir);

                let mut poly: Vec<[f64; 2]> = Vec::with_capacity(64);
                poly.push([(min_x + sx) as f64, (min_y + sy) as f64]);

                let mut vx = (sx as isize + DIRS[first_dir].0) as usize;
                let mut vy = (sy as isize + DIRS[first_dir].1) as usize;
                let mut prev_dir = first_dir;
                let mut steps = 0usize;

                while (vx != sx || vy != sy) && steps < max_steps {
                    steps += 1;
                    let vidx = vy * vw + vx;
                    let bits = out_dirs[vidx];
                    if bits == 0 {
                        break;
                    }
                    // Turn preference (right, straight, left, reverse) cleanly decouples
                    // diagonally touching pixel corners into simple non-crossing polygons.
                    let candidates = [
                        (prev_dir + 1) & 3,
                        prev_dir,
                        (prev_dir + 3) & 3,
                        (prev_dir + 2) & 3,
                    ];
                    let next_dir = candidates
                        .into_iter()
                        .find(|&d| (bits & (1u8 << d)) != 0)
                        .unwrap_or(0);
                    out_dirs[vidx] &= !(1u8 << next_dir);
                    if next_dir != prev_dir {
                        poly.push([(min_x + vx) as f64, (min_y + vy) as f64]);
                    }
                    vx = (vx as isize + DIRS[next_dir].0) as usize;
                    vy = (vy as isize + DIRS[next_dir].1) as usize;
                    prev_dir = next_dir;
                }

                // If the closing segment continues the initial direction, drop redundant start vertex.
                if poly.len() > 3 && prev_dir == first_dir {
                    poly.remove(0);
                }

                if poly.len() >= 3 {
                    let signed = polygon_signed_area(&poly);
                    if signed > 0.0 {
                        let final_poly = rdp_simplify_closed(poly, simplify_eps);
                        contours_with_area.push((signed, final_poly));
                    }
                }
            }
        }
    }

    contours_with_area.sort_by(|a, b| b.0.total_cmp(&a.0));
    contours_with_area.into_iter().map(|(_, p)| p).collect()
}

/// Interactive cached-embedding SAM2 prompt decoder:
/// selects the highest-IoU mask satisfying positive/negative point prompts directly on low-res
/// logits, performs single-pass LUT-accelerated bilinear upsampling + thresholding + box clipping,
/// cleans connected components inside the tight bounding box, and extracts closed marching-contour
/// polygons (`< 5 ms` target on `256x256 -> 1024x1024`).
#[allow(clippy::too_many_arguments)]
pub fn decode_sam2_prompt(
    multi_mask_logits: &[f32],
    iou_preds: &[f32],
    n_masks: usize,
    logit_h: usize,
    logit_w: usize,
    target_h: usize,
    target_w: usize,
    params: &Sam2PromptParams,
) -> EngineResult<Sam2MaskResult> {
    if n_masks == 0 || logit_h == 0 || logit_w == 0 || target_h == 0 || target_w == 0 {
        return Err(EngineError::InvalidInput(
            "decode_sam2_prompt requires n_masks, logit_h, logit_w, target_h, and target_w > 0"
                .to_string(),
        ));
    }
    if !params.mask_threshold.is_finite() {
        return Err(EngineError::InvalidInput(
            "mask_threshold must be finite".to_string(),
        ));
    }
    if !params.contour_simplify_eps.is_finite() || params.contour_simplify_eps < 0.0 {
        return Err(EngineError::InvalidInput(format!(
            "contour_simplify_eps must be finite and >= 0, got {}",
            params.contour_simplify_eps
        )));
    }
    if let Some(ref b) = params.box_prompt {
        if !b.x0.is_finite() || !b.y0.is_finite() || !b.x1.is_finite() || !b.y1.is_finite() {
            return Err(EngineError::InvalidInput(
                "SAM2 box_prompt coordinates must be finite".to_string(),
            ));
        }
    }
    let logit_hw = logit_h
        .checked_mul(logit_w)
        .ok_or_else(|| EngineError::InvalidInput("SAM2 logit spatial overflow".to_string()))?;
    let expected_logits = n_masks
        .checked_mul(logit_hw)
        .ok_or_else(|| EngineError::InvalidInput("SAM2 multi-mask size overflow".to_string()))?;
    if multi_mask_logits.len() != expected_logits {
        return Err(EngineError::DimensionMismatch {
            expected: format!("{n_masks}x{logit_h}x{logit_w} ({expected_logits})"),
            actual: multi_mask_logits.len().to_string(),
        });
    }
    if iou_preds.len() != n_masks {
        return Err(EngineError::DimensionMismatch {
            expected: format!("iou_preds len {n_masks}"),
            actual: iou_preds.len().to_string(),
        });
    }
    let target_hw = target_h
        .checked_mul(target_w)
        .ok_or_else(|| EngineError::InvalidInput("SAM2 target spatial overflow".to_string()))?;
    if target_hw > MAX_ONNX_TARGET_PIXELS {
        return Err(EngineError::InvalidInput(format!(
            "SAM2 target pixel count {target_h}x{target_w} ({target_hw}) exceeds maximum {MAX_ONNX_TARGET_PIXELS}"
        )));
    }

    let pos_points: Vec<&Sam2PromptPoint> = params
        .points
        .iter()
        .filter(|p| p.positive && p.x.is_finite() && p.y.is_finite())
        .collect();
    let neg_points: Vec<&Sam2PromptPoint> = params
        .points
        .iter()
        .filter(|p| !p.positive && p.x.is_finite() && p.y.is_finite())
        .collect();

    // 1. Select best mask on low-res logits: maximize prompt satisfaction first, then highest IoU.
    let mut best_mask_idx = 0usize;
    let mut best_prompt_hits = 0usize;
    let mut best_iou = f32::NEG_INFINITY;
    let mut initialized = false;

    for m in 0..n_masks {
        let plane = &multi_mask_logits[m * logit_hw..(m + 1) * logit_hw];
        let mut hits = 0usize;
        for pp in &pos_points {
            if sample_logit_bilinear(plane, logit_h, logit_w, target_h, target_w, pp.x, pp.y)
                > params.mask_threshold
            {
                hits += 1;
            }
        }
        for np in &neg_points {
            if sample_logit_bilinear(plane, logit_h, logit_w, target_h, target_w, np.x, np.y)
                <= params.mask_threshold
            {
                hits += 1;
            }
        }
        let iou = if iou_preds[m].is_finite() {
            iou_preds[m]
        } else {
            f32::NEG_INFINITY
        };
        let better =
            !initialized || hits > best_prompt_hits || (hits == best_prompt_hits && iou > best_iou);
        if better {
            initialized = true;
            best_mask_idx = m;
            best_prompt_hits = hits;
            best_iou = iou;
        }
    }

    let selected_plane =
        &multi_mask_logits[best_mask_idx * logit_hw..(best_mask_idx + 1) * logit_hw];
    let selected_iou = if best_iou.is_finite() {
        best_iou.clamp(0.0, 1.0)
    } else {
        0.0
    };

    // 2. Single-pass LUT-accelerated bilinear upsampling + thresholding + optional box clip.
    let (y_start, y_end, x_start, x_end) = if params.clip_to_box {
        if let Some(ref b) = params.box_prompt {
            let bx0 = (libm::ceil(b.x0.min(b.x1)) as isize).clamp(0, target_w as isize) as usize;
            let bx1 =
                ((libm::floor(b.x0.max(b.x1)) as isize) + 1).clamp(0, target_w as isize) as usize;
            let by0 = (libm::ceil(b.y0.min(b.y1)) as isize).clamp(0, target_h as isize) as usize;
            let by1 =
                ((libm::floor(b.y0.max(b.y1)) as isize) + 1).clamp(0, target_h as isize) as usize;
            (by0, by1.max(by0), bx0, bx1.max(bx0))
        } else {
            (0, target_h, 0, target_w)
        }
    } else {
        (0, target_h, 0, target_w)
    };

    let mut mask = vec![0u8; target_hw];
    let mut min_x = target_w;
    let mut min_y = target_h;
    let mut max_x = 0usize;
    let mut max_y = 0usize;

    let thresh = params.mask_threshold;
    if y_start < y_end && x_start < x_end {
        if logit_h == target_h && logit_w == target_w {
            for dy in y_start..y_end {
                let row = dy * target_w;
                let mut row_min_x = target_w;
                let mut row_max_x = 0usize;
                for dx in x_start..x_end {
                    let v = selected_plane[row + dx];
                    if v.is_finite() && v > thresh {
                        mask[row + dx] = 1;
                        if row_min_x == target_w {
                            row_min_x = dx;
                        }
                        row_max_x = dx + 1;
                    }
                }
                if row_min_x < target_w {
                    min_x = min_x.min(row_min_x);
                    max_x = max_x.max(row_max_x);
                    min_y = min_y.min(dy);
                    max_y = max_y.max(dy + 1);
                }
            }
        } else {
            let scale_x = (logit_w as f64) / (target_w as f64);
            let scale_y = (logit_h as f64) / (target_h as f64);
            let max_sx = (logit_w - 1) as f64;
            let max_sy = (logit_h - 1) as f64;
            let span_x = x_end - x_start;

            let mut x0_lut = Vec::with_capacity(span_x);
            let mut x1_lut = Vec::with_capacity(span_x);
            let mut wx_lut = Vec::with_capacity(span_x);
            for dx in x_start..x_end {
                let sx = (((dx as f64) + 0.5) * scale_x - 0.5).clamp(0.0, max_sx);
                let x0 = libm::floor(sx) as usize;
                let x1 = (x0 + 1).min(logit_w - 1);
                x0_lut.push(x0);
                x1_lut.push(x1);
                wx_lut.push((sx - (x0 as f64)) as f32);
            }

            for dy in y_start..y_end {
                let sy = (((dy as f64) + 0.5) * scale_y - 0.5).clamp(0.0, max_sy);
                let y0 = libm::floor(sy) as usize;
                let y1 = (y0 + 1).min(logit_h - 1);
                let wy = (sy - (y0 as f64)) as f32;
                let wy_inv = 1.0f32 - wy;
                let src0 = &selected_plane[y0 * logit_w..(y0 + 1) * logit_w];
                let src1 = &selected_plane[y1 * logit_w..(y1 + 1) * logit_w];
                let dst_row = &mut mask[dy * target_w..dy * target_w + target_w];

                let mut row_min_x = target_w;
                let mut row_max_x = 0usize;
                for i in 0..span_x {
                    let x0 = x0_lut[i];
                    let x1 = x1_lut[i];
                    let wx = wx_lut[i];
                    let v00 = src0[x0];
                    let v01 = src0[x1];
                    let v10 = src1[x0];
                    let v11 = src1[x1];
                    let top = v00 + wx * (v01 - v00);
                    let bot = v10 + wx * (v11 - v10);
                    let val = top * wy_inv + bot * wy;
                    if val > thresh {
                        let dx = x_start + i;
                        dst_row[dx] = 1;
                        if row_min_x == target_w {
                            row_min_x = dx;
                        }
                        row_max_x = dx + 1;
                    }
                }
                if row_min_x < target_w {
                    min_x = min_x.min(row_min_x);
                    max_x = max_x.max(row_max_x);
                    min_y = min_y.min(dy);
                    max_y = max_y.max(dy + 1);
                }
            }
        }
    }

    if min_x >= max_x || min_y >= max_y {
        return Ok(Sam2MaskResult {
            width: target_w,
            height: target_h,
            selected_mask_index: best_mask_idx,
            selected_iou,
            mask,
            area_px: 0,
            centroid_x: 0.0,
            centroid_y: 0.0,
            bbox: None,
            contours: Vec::new(),
        });
    }

    // 3. Connected-component cleanup tightly scoped to the foreground bounding box.
    let bw = max_x - min_x;
    let bh = max_y - min_y;
    let mut comp_id = vec![0u32; bw * bh];
    let mut comp_area: Vec<usize> = vec![0];
    let mut comp_has_pos: Vec<bool> = vec![false];
    let mut comp_has_neg: Vec<bool> = vec![false];
    let mut stack: Vec<usize> = Vec::with_capacity(1024);

    let pos_px: Vec<(usize, usize)> = pos_points
        .iter()
        .filter_map(|p| {
            let rx = libm::round(p.x) as isize;
            let ry = libm::round(p.y) as isize;
            if rx >= (min_x as isize)
                && rx < (max_x as isize)
                && ry >= (min_y as isize)
                && ry < (max_y as isize)
            {
                Some((rx as usize - min_x, ry as usize - min_y))
            } else {
                None
            }
        })
        .collect();
    let neg_px: Vec<(usize, usize)> = neg_points
        .iter()
        .filter_map(|p| {
            let rx = libm::round(p.x) as isize;
            let ry = libm::round(p.y) as isize;
            if rx >= (min_x as isize)
                && rx < (max_x as isize)
                && ry >= (min_y as isize)
                && ry < (max_y as isize)
            {
                Some((rx as usize - min_x, ry as usize - min_y))
            } else {
                None
            }
        })
        .collect();

    let mut num_comps = 0u32;
    for ly in 0..bh {
        let m_row = (min_y + ly) * target_w + min_x;
        let b_row = ly * bw;
        for lx in 0..bw {
            let bidx = b_row + lx;
            if mask[m_row + lx] == 0 || comp_id[bidx] != 0 {
                continue;
            }
            num_comps = num_comps.saturating_add(1);
            comp_id[bidx] = num_comps;
            stack.push(bidx);
            let mut area = 0usize;
            while let Some(cur) = stack.pop() {
                area += 1;
                let cy = cur / bw;
                let cx = cur - cy * bw;
                if cy > 0 {
                    let ni = cur - bw;
                    if comp_id[ni] == 0 && mask[(min_y + cy - 1) * target_w + (min_x + cx)] != 0 {
                        comp_id[ni] = num_comps;
                        stack.push(ni);
                    }
                }
                if cy + 1 < bh {
                    let ni = cur + bw;
                    if comp_id[ni] == 0 && mask[(min_y + cy + 1) * target_w + (min_x + cx)] != 0 {
                        comp_id[ni] = num_comps;
                        stack.push(ni);
                    }
                }
                if cx > 0 {
                    let ni = cur - 1;
                    if comp_id[ni] == 0 && mask[(min_y + cy) * target_w + (min_x + cx - 1)] != 0 {
                        comp_id[ni] = num_comps;
                        stack.push(ni);
                    }
                }
                if cx + 1 < bw {
                    let ni = cur + 1;
                    if comp_id[ni] == 0 && mask[(min_y + cy) * target_w + (min_x + cx + 1)] != 0 {
                        comp_id[ni] = num_comps;
                        stack.push(ni);
                    }
                }
            }
            comp_area.push(area);
            comp_has_pos.push(false);
            comp_has_neg.push(false);
        }
    }

    for &(px, py) in &pos_px {
        let cid = comp_id[py * bw + px] as usize;
        if cid != 0 {
            comp_has_pos[cid] = true;
        }
    }
    for &(px, py) in &neg_px {
        let cid = comp_id[py * bw + px] as usize;
        if cid != 0 {
            comp_has_neg[cid] = true;
        }
    }

    let nc = num_comps as usize;
    let mut keep = vec![false; nc + 1];
    if params.keep_prompted_or_largest_component {
        let mut any_prompt_hit = false;
        if !pos_points.is_empty() {
            for c in 1..=nc {
                if comp_area[c] >= params.min_area_px && comp_has_pos[c] {
                    keep[c] = true;
                    any_prompt_hit = true;
                }
            }
        }
        if !any_prompt_hit {
            let mut best_c = 0usize;
            let mut best_a = 0usize;
            for c in 1..=nc {
                if comp_area[c] >= params.min_area_px
                    && (!comp_has_neg[c] || comp_has_pos[c])
                    && comp_area[c] > best_a
                {
                    best_a = comp_area[c];
                    best_c = c;
                }
            }
            if best_c != 0 {
                keep[best_c] = true;
            }
        }
    } else {
        for c in 1..=nc {
            if comp_area[c] >= params.min_area_px && (!comp_has_neg[c] || comp_has_pos[c]) {
                keep[c] = true;
            }
        }
    }

    // Apply kept mask filter and recompute exact area, centroid, and tight bbox.
    let mut area_px = 0usize;
    let mut sum_x = 0.0f64;
    let mut sum_y = 0.0f64;
    let mut f_min_x = target_w;
    let mut f_min_y = target_h;
    let mut f_max_x = 0usize;
    let mut f_max_y = 0usize;

    for ly in 0..bh {
        let gy = min_y + ly;
        let m_row = gy * target_w + min_x;
        let b_row = ly * bw;
        for lx in 0..bw {
            let cid = comp_id[b_row + lx] as usize;
            if cid != 0 {
                if keep[cid] {
                    let gx = min_x + lx;
                    area_px += 1;
                    sum_x += gx as f64;
                    sum_y += gy as f64;
                    f_min_x = f_min_x.min(gx);
                    f_max_x = f_max_x.max(gx + 1);
                    f_min_y = f_min_y.min(gy);
                    f_max_y = f_max_y.max(gy + 1);
                } else {
                    mask[m_row + lx] = 0;
                }
            }
        }
    }

    let (centroid_x, centroid_y, bbox, contours) = if area_px > 0 {
        let contours = extract_marching_contours_bbox(
            &mask,
            target_w,
            target_h,
            f_min_x,
            f_min_y,
            f_max_x,
            f_max_y,
            params.contour_simplify_eps,
        );
        (
            sum_x / (area_px as f64),
            sum_y / (area_px as f64),
            Some([f_min_x, f_min_y, f_max_x, f_max_y]),
            contours,
        )
    } else {
        (0.0, 0.0, None, Vec::new())
    };

    Ok(Sam2MaskResult {
        width: target_w,
        height: target_h,
        selected_mask_index: best_mask_idx,
        selected_iou,
        mask,
        area_px,
        centroid_x,
        centroid_y,
        bbox,
        contours,
    })
}

// ---------------------------------------------------------------------------
// 16. Clean-Room BioImage.IO `rdf.yaml` Validator (Zero External YAML Deps)
// ---------------------------------------------------------------------------

/// Input or output tensor metadata extracted from a BioImage.IO `rdf.yaml`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BioImageIoTensorSpec {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub axes: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub preprocessing: Vec<String>,
}

/// Validated summary of a BioImage.IO `rdf.yaml` model descriptor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BioImageIoRdfSummary {
    pub id: String,
    pub name: String,
    pub license: String,
    pub inputs: Vec<BioImageIoTensorSpec>,
    pub outputs: Vec<BioImageIoTensorSpec>,
    pub onnx_source: String,
    pub onnx_sha256: String,
    pub preprocessing: Vec<String>,
    pub test_inputs: Vec<String>,
    pub test_outputs: Vec<String>,
    pub provenance_tier: String,
    pub manifest: OnnxModelManifest,
    pub validation: ManifestValidationReport,
}

#[derive(Debug, Clone)]
enum SimpleYaml {
    Null,
    Scalar(String),
    Seq(Vec<SimpleYaml>),
    Map(BTreeMap<String, SimpleYaml>),
}

impl SimpleYaml {
    fn as_str(&self) -> Option<&str> {
        match self {
            SimpleYaml::Scalar(s) => Some(s.as_str()),
            _ => None,
        }
    }

    fn as_map(&self) -> Option<&BTreeMap<String, SimpleYaml>> {
        match self {
            SimpleYaml::Map(m) => Some(m),
            _ => None,
        }
    }

    fn as_seq(&self) -> Option<&[SimpleYaml]> {
        match self {
            SimpleYaml::Seq(s) => Some(s.as_slice()),
            _ => None,
        }
    }

    fn get(&self, key: &str) -> Option<&SimpleYaml> {
        self.as_map().and_then(|m| m.get(key))
    }
}

fn strip_yaml_comment(line: &str) -> &str {
    let mut in_single = false;
    let mut in_double = false;
    let mut prev_ws = true;
    let bytes = line.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\\' && in_double {
            i += 2;
            prev_ws = false;
            continue;
        }
        if b == b'\'' && !in_double {
            in_single = !in_single;
            prev_ws = false;
        } else if b == b'"' && !in_single {
            in_double = !in_double;
            prev_ws = false;
        } else if b == b'#' && !in_single && !in_double && prev_ws {
            return line[..i].trim_end();
        } else {
            prev_ws = b == b' ' || b == b'\t';
        }
        i += 1;
    }
    line.trim_end()
}

fn unquote_yaml_scalar(raw: &str) -> String {
    let s = raw.trim();
    if s.len() >= 2 && s.starts_with('"') && s.ends_with('"') {
        let inner = &s[1..s.len() - 1];
        let mut out = String::with_capacity(inner.len());
        let mut chars = inner.chars();
        while let Some(c) = chars.next() {
            if c == '\\' {
                match chars.next() {
                    Some('n') => out.push('\n'),
                    Some('t') => out.push('\t'),
                    Some('"') => out.push('"'),
                    Some('\\') => out.push('\\'),
                    Some(other) => {
                        out.push('\\');
                        out.push(other);
                    }
                    None => out.push('\\'),
                }
            } else {
                out.push(c);
            }
        }
        out
    } else if s.len() >= 2 && s.starts_with('\'') && s.ends_with('\'') {
        s[1..s.len() - 1].replace("''", "'")
    } else {
        s.to_string()
    }
}

fn split_yaml_flow_items(inner: &str) -> Vec<String> {
    let mut items = Vec::new();
    let mut cur = String::new();
    let mut in_single = false;
    let mut in_double = false;
    let mut depth = 0usize;
    let mut prev_escape = false;
    for ch in inner.chars() {
        if prev_escape {
            cur.push(ch);
            prev_escape = false;
            continue;
        }
        if ch == '\\' && in_double {
            cur.push(ch);
            prev_escape = true;
            continue;
        }
        if ch == '\'' && !in_double {
            in_single = !in_single;
            cur.push(ch);
        } else if ch == '"' && !in_single {
            in_double = !in_double;
            cur.push(ch);
        } else if !in_single && !in_double {
            match ch {
                '[' | '{' => {
                    depth += 1;
                    cur.push(ch);
                }
                ']' | '}' => {
                    depth = depth.saturating_sub(1);
                    cur.push(ch);
                }
                ',' if depth == 0 => {
                    let t = cur.trim().to_string();
                    if !t.is_empty() {
                        items.push(t);
                    }
                    cur.clear();
                }
                _ => cur.push(ch),
            }
        } else {
            cur.push(ch);
        }
    }
    let t = cur.trim().to_string();
    if !t.is_empty() {
        items.push(t);
    }
    items
}

fn split_yaml_key_val(s: &str) -> Option<(String, String)> {
    let mut in_single = false;
    let mut in_double = false;
    let bytes = s.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\\' && in_double {
            i += 2;
            continue;
        }
        if b == b'\'' && !in_double {
            in_single = !in_single;
        } else if b == b'"' && !in_single {
            in_double = !in_double;
        } else if b == b':' && !in_single && !in_double {
            let next_is_sep = i + 1 == bytes.len() || bytes[i + 1] == b' ' || bytes[i + 1] == b'\t';
            if next_is_sep {
                let key = unquote_yaml_scalar(s[..i].trim());
                let val = s[i + 1..].trim().to_string();
                if !key.is_empty() {
                    return Some((key, val));
                }
            }
        }
        i += 1;
    }
    None
}

fn parse_yaml_inline_value(raw: &str) -> SimpleYaml {
    let s = raw.trim();
    if s.is_empty() || s == "null" || s == "~" {
        return SimpleYaml::Null;
    }
    if s.starts_with('[') && s.ends_with(']') {
        let inner = &s[1..s.len() - 1];
        let items = split_yaml_flow_items(inner)
            .into_iter()
            .map(|it| parse_yaml_inline_value(&it))
            .collect();
        return SimpleYaml::Seq(items);
    }
    if s.starts_with('{') && s.ends_with('}') {
        let inner = &s[1..s.len() - 1];
        let mut map = BTreeMap::new();
        for item in split_yaml_flow_items(inner) {
            if let Some((k, v)) = split_yaml_key_val(&item) {
                map.insert(k, parse_yaml_inline_value(&v));
            }
        }
        return SimpleYaml::Map(map);
    }
    SimpleYaml::Scalar(unquote_yaml_scalar(s))
}

struct YamlLine {
    indent: usize,
    content: String,
    raw_after_indent: String,
}

fn parse_yaml_block(lines: &[YamlLine], pos: &mut usize, min_indent: usize) -> SimpleYaml {
    if *pos >= lines.len() || lines[*pos].indent < min_indent {
        return SimpleYaml::Null;
    }
    let base_indent = lines[*pos].indent;
    if lines[*pos].content == "-" || lines[*pos].content.starts_with("- ") {
        let mut seq = Vec::new();
        while *pos < lines.len() && lines[*pos].indent == base_indent {
            let content = lines[*pos].content.clone();
            if content != "-" && !content.starts_with("- ") {
                break;
            }
            let rest = if content.len() > 2 {
                content[2..].trim().to_string()
            } else {
                String::new()
            };
            *pos += 1;

            if rest.is_empty() {
                if *pos < lines.len() && lines[*pos].indent > base_indent {
                    seq.push(parse_yaml_block(lines, pos, base_indent + 1));
                } else {
                    seq.push(SimpleYaml::Null);
                }
            } else if let Some((k, v)) = split_yaml_key_val(&rest) {
                let mut map = BTreeMap::new();
                let item_indent = base_indent + 2;
                let first_val = if v.is_empty() {
                    if *pos < lines.len() && lines[*pos].indent > item_indent {
                        parse_yaml_block(lines, pos, item_indent + 1)
                    } else {
                        SimpleYaml::Null
                    }
                } else if v == "|" || v == ">" || v == "|-" || v == ">-" {
                    parse_yaml_block_scalar(lines, pos, item_indent + 1)
                } else {
                    parse_yaml_inline_value(&v)
                };
                map.insert(k, first_val);
                while *pos < lines.len() && lines[*pos].indent >= item_indent {
                    if lines[*pos].indent > item_indent {
                        *pos += 1;
                        continue;
                    }
                    let line_c = lines[*pos].content.clone();
                    if line_c == "-" || line_c.starts_with("- ") {
                        break;
                    }
                    if let Some((mk, mv)) = split_yaml_key_val(&line_c) {
                        *pos += 1;
                        let mval = if mv.is_empty() {
                            if *pos < lines.len() && lines[*pos].indent > item_indent {
                                parse_yaml_block(lines, pos, item_indent + 1)
                            } else {
                                SimpleYaml::Null
                            }
                        } else if mv == "|" || mv == ">" || mv == "|-" || mv == ">-" {
                            parse_yaml_block_scalar(lines, pos, item_indent + 1)
                        } else {
                            parse_yaml_inline_value(&mv)
                        };
                        map.insert(mk, mval);
                    } else {
                        *pos += 1;
                    }
                }
                seq.push(SimpleYaml::Map(map));
            } else {
                seq.push(parse_yaml_inline_value(&rest));
            }
        }
        SimpleYaml::Seq(seq)
    } else {
        let mut map = BTreeMap::new();
        while *pos < lines.len() && lines[*pos].indent == base_indent {
            let line_c = lines[*pos].content.clone();
            if line_c == "-" || line_c.starts_with("- ") {
                break;
            }
            if let Some((k, v)) = split_yaml_key_val(&line_c) {
                *pos += 1;
                let val = if v.is_empty() {
                    if *pos < lines.len() && lines[*pos].indent > base_indent {
                        parse_yaml_block(lines, pos, base_indent + 1)
                    } else {
                        SimpleYaml::Null
                    }
                } else if v == "|" || v == ">" || v == "|-" || v == ">-" {
                    parse_yaml_block_scalar(lines, pos, base_indent + 1)
                } else {
                    parse_yaml_inline_value(&v)
                };
                map.insert(k, val);
            } else {
                *pos += 1;
            }
        }
        SimpleYaml::Map(map)
    }
}

fn parse_yaml_block_scalar(lines: &[YamlLine], pos: &mut usize, min_indent: usize) -> SimpleYaml {
    let mut parts = Vec::new();
    while *pos < lines.len() && lines[*pos].indent >= min_indent {
        parts.push(lines[*pos].raw_after_indent.clone());
        *pos += 1;
    }
    SimpleYaml::Scalar(parts.join(" "))
}

fn parse_simple_yaml(yaml_str: &str) -> EngineResult<SimpleYaml> {
    if yaml_str.trim().is_empty() {
        return Err(EngineError::EmptyData(
            "BioImage.IO rdf.yaml input cannot be empty".to_string(),
        ));
    }
    let mut lines = Vec::new();
    for raw_line in yaml_str.lines() {
        let stripped = strip_yaml_comment(raw_line);
        let trimmed = stripped.trim();
        if trimmed.is_empty() || trimmed == "---" || trimmed == "..." {
            continue;
        }
        let indent = raw_line
            .bytes()
            .take_while(|&b| b == b' ' || b == b'\t')
            .count();
        lines.push(YamlLine {
            indent,
            content: trimmed.to_string(),
            raw_after_indent: raw_line.trim().to_string(),
        });
    }
    if lines.is_empty() {
        return Err(EngineError::EmptyData(
            "BioImage.IO rdf.yaml contains no YAML entries".to_string(),
        ));
    }
    let mut pos = 0usize;
    Ok(parse_yaml_block(&lines, &mut pos, 0))
}

fn slugify_bioimageio_id(raw: &str) -> String {
    let mut out = String::new();
    let mut prev_dash = false;
    for ch in raw.chars() {
        let low = ch.to_ascii_lowercase();
        if low.is_ascii_alphanumeric() || low == '_' || low == '.' {
            out.push(low);
            prev_dash = false;
        } else if !prev_dash && !out.is_empty() {
            out.push('-');
            prev_dash = true;
        }
        if out.len() >= MAX_MODEL_ID_LEN {
            break;
        }
    }
    let trimmed = out.trim_matches(|c| c == '-' || c == '.').to_string();
    if trimmed.is_empty() {
        "bioimageio-model".to_string()
    } else {
        trimmed.replace("..", "-")
    }
}

fn collect_yaml_strings(val: &SimpleYaml, out: &mut Vec<String>) {
    match val {
        SimpleYaml::Null => {}
        SimpleYaml::Scalar(s) => {
            let t = s.trim();
            if !t.is_empty() {
                out.push(t.to_string());
            }
        }
        SimpleYaml::Seq(seq) => {
            for item in seq {
                collect_yaml_strings(item, out);
            }
        }
        SimpleYaml::Map(map) => {
            for v in map.values() {
                collect_yaml_strings(v, out);
            }
        }
    }
}

fn extract_bioimageio_tensors(
    node: Option<&SimpleYaml>,
    all_preprocessing: &mut Vec<String>,
    test_tensors: &mut Vec<String>,
) -> Vec<BioImageIoTensorSpec> {
    let mut specs = Vec::new();
    let Some(seq) = node.and_then(|v| v.as_seq()) else {
        return specs;
    };
    for (idx, item) in seq.iter().enumerate() {
        let name = item
            .get("name")
            .or_else(|| item.get("id"))
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
            .unwrap_or_else(|| format!("tensor_{idx}"));
        let axes = item.get("axes").and_then(|v| match v {
            SimpleYaml::Scalar(s) => Some(s.trim().to_string()),
            SimpleYaml::Seq(ax_seq) => {
                let mut parts = Vec::new();
                for a in ax_seq {
                    if let Some(s) = a.as_str() {
                        parts.push(s.to_string());
                    } else if let Some(t) = a
                        .get("type")
                        .or_else(|| a.get("id"))
                        .and_then(|x| x.as_str())
                    {
                        parts.push(t.to_string());
                    }
                }
                if parts.is_empty() {
                    None
                } else {
                    Some(parts.join(","))
                }
            }
            _ => None,
        });
        let mut preproc = Vec::new();
        if let Some(p_seq) = item.get("preprocessing").and_then(|v| v.as_seq()) {
            for p_item in p_seq {
                let pname = p_item
                    .get("id")
                    .or_else(|| p_item.get("name"))
                    .and_then(|v| v.as_str())
                    .or_else(|| p_item.as_str())
                    .map(str::trim)
                    .filter(|s| !s.is_empty());
                if let Some(p) = pname {
                    preproc.push(p.to_string());
                    all_preprocessing.push(p.to_string());
                }
            }
        }
        if let Some(tt) = item
            .get("test_tensor")
            .and_then(|t| t.get("source"))
            .and_then(|v| v.as_str())
        {
            let t = tt.trim();
            if !t.is_empty() {
                test_tensors.push(t.to_string());
            }
        }
        specs.push(BioImageIoTensorSpec {
            name,
            axes,
            preprocessing: preproc,
        });
    }
    specs
}

fn is_reason_copyleft_or_structural(reason: &str) -> bool {
    let low = reason.to_ascii_lowercase();
    low.contains("gpl")
        || low.contains("lgpl")
        || low.contains("agpl")
        || low.contains("sharealike")
        || low.contains("copyleft")
        || low.contains("expected_sha256")
        || low.contains("model id")
        || low.contains("source_url")
        || low.contains("size_mb")
        || low.contains("license must not be empty")
        || low.contains("training_datasets must not be empty")
        || low.contains("placeholder")
}

/// Validate that a local BioImage.IO `weights.onnx.source` path consists strictly of relative
/// `Component::Normal(_)` segments (no leading `/`, `\`, drive prefixes like `C:`, `..`, `.`,
/// or NUL/control characters).
pub fn validate_bioimageio_relative_onnx_source(source: &str) -> EngineResult<()> {
    if source.is_empty()
        || source.bytes().any(|b| b < 0x20 || b == 0x7f || b == b'\\')
        || source.starts_with('/')
        || source.contains(':')
        || source.contains("..")
    {
        return Err(EngineError::InvalidInput(format!(
            "BioImage.IO weights.onnx.source '{source}' must be an https:// URL or a safe relative path"
        )));
    }
    let path = std::path::Path::new(source);
    if path.is_absolute() {
        return Err(EngineError::InvalidInput(format!(
            "BioImage.IO weights.onnx.source '{source}' must not be an absolute path"
        )));
    }
    let mut has_normal = false;
    for comp in path.components() {
        match comp {
            std::path::Component::Normal(seg) => {
                let Some(s) = seg.to_str() else {
                    return Err(EngineError::InvalidInput(
                        "BioImage.IO weights.onnx.source must be valid UTF-8".to_string(),
                    ));
                };
                if s.is_empty() || s == "." || s == ".." || s.contains('\\') || s.contains(':') {
                    return Err(EngineError::InvalidInput(format!(
                        "BioImage.IO weights.onnx.source '{source}' contains an unsafe path segment"
                    )));
                }
                has_normal = true;
            }
            std::path::Component::Prefix(_)
            | std::path::Component::RootDir
            | std::path::Component::ParentDir
            | std::path::Component::CurDir => {
                return Err(EngineError::InvalidInput(format!(
                    "BioImage.IO weights.onnx.source '{source}' must consist strictly of relative normal path segments"
                )));
            }
        }
    }
    if !has_normal {
        return Err(EngineError::InvalidInput(
            "BioImage.IO weights.onnx.source must not be empty".to_string(),
        ));
    }
    Ok(())
}

/// Clean-room BioImage.IO `rdf.yaml` parser and provenance validator:
/// extracts `name`, `license`, `inputs`, `outputs`, `weights.onnx.source`, `weights.onnx.sha256`,
/// `preprocessing`, `test_inputs`, and `test_outputs`, and routes them through
/// `validate_model_manifest`.
///
/// - When `allow_research_only_noncommercial == false` (default): enforces Pixelogy's strict
///   commercial-permissive SPDX allowlist and restricted dataset firewall (blocking GPL/LGPL/AGPL,
///   CC-BY-NC, TissueNet, LIVECell, PanNuke, etc.) and stamps
///   `provenance_tier = "commercial_permissive_verified"`.
/// - When `allow_research_only_noncommercial == true`: still unconditionally blocks copyleft
///   (GPL/LGPL/AGPL/CC-BY-SA/ShareAlike) and invalid/placeholder SHA-256 digests, while permitting
///   non-commercial licenses (e.g. `CC-BY-NC-4.0`) and research-only training datasets (e.g.
///   TissueNet) with `provenance_tier = "community_noncommercial_byo"` and `commercial_safe = false`.
pub fn parse_bioimageio_rdf_yaml(
    yaml_str: &str,
    allow_research_only_noncommercial: bool,
) -> EngineResult<BioImageIoRdfSummary> {
    let doc = parse_simple_yaml(yaml_str)?;
    let root = doc.as_map().ok_or_else(|| {
        EngineError::InvalidInput("BioImage.IO rdf.yaml root must be a YAML mapping".to_string())
    })?;

    let name = root
        .get("name")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            EngineError::InvalidInput(
                "BioImage.IO rdf.yaml missing required 'name' field".to_string(),
            )
        })?
        .to_string();

    let raw_id = root
        .get("id")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(&name);
    let model_id = if is_safe_model_id(raw_id) {
        raw_id.to_string()
    } else {
        slugify_bioimageio_id(raw_id)
    };

    let license = root
        .get("license")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            EngineError::InvalidInput(
                "BioImage.IO rdf.yaml missing required 'license' field".to_string(),
            )
        })?
        .to_string();

    let onnx_weights = root
        .get("weights")
        .and_then(|w| w.get("onnx"))
        .ok_or_else(|| {
            EngineError::InvalidInput(
                "BioImage.IO rdf.yaml missing required 'weights.onnx' section".to_string(),
            )
        })?;

    let onnx_source = onnx_weights
        .get("source")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            EngineError::InvalidInput(
                "BioImage.IO rdf.yaml missing required 'weights.onnx.source' field".to_string(),
            )
        })?
        .to_string();

    if !onnx_source.starts_with("https://") {
        validate_bioimageio_relative_onnx_source(&onnx_source)?;
    }

    let onnx_sha256 = onnx_weights
        .get("sha256")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            EngineError::InvalidInput(
                "BioImage.IO rdf.yaml missing required 'weights.onnx.sha256' field".to_string(),
            )
        })?
        .to_ascii_lowercase();

    let mut preprocessing = Vec::new();
    let mut test_inputs = Vec::new();
    let mut test_outputs = Vec::new();

    if let Some(ti) = root.get("test_inputs") {
        collect_yaml_strings(ti, &mut test_inputs);
    }
    if let Some(to) = root.get("test_outputs") {
        collect_yaml_strings(to, &mut test_outputs);
    }

    let inputs =
        extract_bioimageio_tensors(root.get("inputs"), &mut preprocessing, &mut test_inputs);
    let outputs =
        extract_bioimageio_tensors(root.get("outputs"), &mut Vec::new(), &mut test_outputs);

    if inputs.is_empty() {
        return Err(EngineError::InvalidInput(
            "BioImage.IO rdf.yaml must declare at least one input tensor".to_string(),
        ));
    }
    if outputs.is_empty() {
        return Err(EngineError::InvalidInput(
            "BioImage.IO rdf.yaml must declare at least one output tensor".to_string(),
        ));
    }

    // Collect provenance text across training_data, tags, description, cite, and documentation
    // so `validate_model_manifest` audits the full BioImage.IO descriptor.
    let mut training_datasets = Vec::new();
    if let Some(td) = root.get("training_data") {
        collect_yaml_strings(td, &mut training_datasets);
    }
    if let Some(ds) = root.get("training_datasets") {
        collect_yaml_strings(ds, &mut training_datasets);
    }
    if training_datasets.is_empty() {
        training_datasets.push("bioimageio-declared-upstream".to_string());
    }

    let mut cite_parts = Vec::new();
    if let Some(cite) = root.get("cite") {
        collect_yaml_strings(cite, &mut cite_parts);
    }
    let citation = cite_parts.join(" | ");

    let mut notes_parts = Vec::new();
    for key in ["description", "tags", "documentation", "git_repo"] {
        if let Some(v) = root.get(key) {
            collect_yaml_strings(v, &mut notes_parts);
        }
    }
    let notes = if notes_parts.is_empty() {
        None
    } else {
        Some(notes_parts.join(" | "))
    };

    let version = root
        .get("version")
        .or_else(|| root.get("format_version"))
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("0.5.0")
        .to_string();

    let source_url = if onnx_source.starts_with("http://") || onnx_source.starts_with("https://") {
        onnx_source.clone()
    } else {
        String::new()
    };

    let mut manifest = OnnxModelManifest {
        id: model_id.clone(),
        name: name.clone(),
        version,
        license: license.clone(),
        spdx_id: license.clone(),
        commercial_safe: true,
        expected_sha256: Some(onnx_sha256.clone()),
        size_mb: 1.0,
        tasks: vec!["bioimageio_onnx".to_string()],
        training_datasets,
        citation,
        source_url,
        notes,
    };

    let report = validate_model_manifest(&manifest);
    if report.valid {
        return Ok(BioImageIoRdfSummary {
            id: model_id,
            name,
            license,
            inputs,
            outputs,
            onnx_source,
            onnx_sha256,
            preprocessing,
            test_inputs,
            test_outputs,
            provenance_tier: "commercial_permissive_verified".to_string(),
            manifest,
            validation: report,
        });
    }

    if !allow_research_only_noncommercial {
        return Err(EngineError::ForbiddenOperation(format!(
            "BioImage.IO model '{}' rejected by commercial-safe provenance firewall: {}",
            name,
            report.reasons.join("; ")
        )));
    }

    // Even under explicit non-commercial opt-in, never permit copyleft (GPL/LGPL/AGPL/ShareAlike)
    // or structural / SHA-256 / HTTPS violations.
    let hard_blocks: Vec<String> = report
        .reasons
        .iter()
        .filter(|r| is_reason_copyleft_or_structural(r))
        .cloned()
        .collect();
    if !hard_blocks.is_empty() {
        return Err(EngineError::ForbiddenOperation(format!(
            "BioImage.IO model '{}' rejected even with research-only opt-in (copyleft or integrity failure): {}",
            name,
            hard_blocks.join("; ")
        )));
    }

    // Check that the SPDX/license itself isn't an unknown copyleft tag (only allow either an
    // allowlisted permissive SPDX or an explicit non-commercial CC-BY-NC / research-only license).
    let lic_norm = normalize_audit_unicode(&license);
    let lic_compact = strip_all_non_alnum(&lic_norm);
    let is_permissive_or_nc = ALLOWED_MODEL_SPDX_IDS.contains(&license.as_str())
        || lic_compact.starts_with("ccbync")
        || lic_compact.starts_with("ccby4")
        || lic_compact == "ccby"
        || lic_compact.contains("noncommercial")
        || lic_compact.contains("researchuseonly")
        || lic_compact.contains("academiconly");
    if !is_permissive_or_nc {
        return Err(EngineError::ForbiddenOperation(format!(
            "BioImage.IO model '{}' license '{}' is neither permissive nor recognized non-commercial",
            name, license
        )));
    }

    manifest.commercial_safe = false;
    Ok(BioImageIoRdfSummary {
        id: model_id,
        name,
        license,
        inputs,
        outputs,
        onnx_source,
        onnx_sha256,
        preprocessing,
        test_inputs,
        test_outputs,
        provenance_tier: "community_noncommercial_byo".to_string(),
        manifest,
        validation: report,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_manifest(id: &str, source_url: &str) -> OnnxModelManifest {
        OnnxModelManifest {
            id: id.to_string(),
            name: id.to_string(),
            version: "1.0.0".to_string(),
            license: "Apache License 2.0".to_string(),
            spdx_id: "Apache-2.0".to_string(),
            commercial_safe: true,
            expected_sha256: None,
            size_mb: 10.0,
            tasks: vec!["nuclei_segmentation_fluo".to_string()],
            training_datasets: vec!["Broad_BBBC039_CC0".to_string()],
            citation: "Test".to_string(),
            source_url: source_url.to_string(),
            notes: None,
        }
    }

    /// Synthesize a 4-channel head in upstream InstanSeg exported layout:
    /// `[seed, offset_x * coord_scale, offset_y * coord_scale, sigma_emb]`
    /// with realistic upstream background (`seed ~= 0.001`, small offsets).
    fn synth_upstream_instanseg_head(
        h: usize,
        w: usize,
        centers: &[(f64, f64, f64)],
        coord_scale: f64,
        sigma_emb: f32,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
        let hw = h * w;
        let mut ch0_seed = vec![0.001f32; hw];
        let mut ch1_ox = vec![0.0f32; hw];
        let mut ch2_oy = vec![0.0f32; hw];
        let mut ch3_sigma = vec![sigma_emb; hw];
        for y in 0..h {
            for x in 0..w {
                let idx = y * w + x;
                let mut best: Option<(f64, f64, f64, f64)> = None;
                for &(cy, cx, r) in centers {
                    let d = ((y as f64 - cy).powi(2) + (x as f64 - cx).powi(2)).sqrt();
                    if d <= r && best.is_none_or(|b| d < b.0) {
                        best = Some((d, cy, cx, r));
                    }
                }
                if let Some((d, cy, cx, r)) = best {
                    ch0_seed[idx] = (0.92 - 0.80 * (d / (r + 0.5))).clamp(0.05, 0.95) as f32;
                    // Upstream order: ch1 = dx * coord_scale, ch2 = dy * coord_scale
                    ch1_ox[idx] = ((cx - x as f64) * coord_scale) as f32;
                    ch2_oy[idx] = ((cy - y as f64) * coord_scale) as f32;
                    ch3_sigma[idx] = sigma_emb;
                } else {
                    // Upstream InstanSeg background has bounded offsets rather than 100px repulsion
                    ch1_ox[idx] = -0.3;
                    ch2_oy[idx] = -1.5;
                }
            }
        }
        (ch0_seed, ch1_ox, ch2_oy, ch3_sigma)
    }

    #[test]
    fn instanseg_params_serde_backwards_compatible_and_overrides() {
        // Legacy empty JSON deserializes cleanly to Auto -> NativePixelogy defaults
        let legacy: InstanSeg2DParams = serde_json::from_str("{}").unwrap();
        assert_eq!(legacy, InstanSeg2DParams::default());
        assert_eq!(legacy.decode_mode, InstanSegDecodeMode::Auto);
        assert_eq!(
            legacy.effective_channel_order(),
            InstanSegChannelOrder::SeedOffsetYOffsetXSigma
        );
        assert_eq!(legacy.effective_coord_scale(), 1.0);
        assert_eq!(legacy.effective_sigma_scale(), 1.0);
        assert_eq!(legacy.effective_foreground_seed_threshold(), 0.0);

        // Upstream preset via mode string
        let upstream: InstanSeg2DParams =
            serde_json::from_str(r#"{"decode_mode":"upstream_instanseg"}"#).unwrap();
        assert_eq!(upstream.decode_mode, InstanSegDecodeMode::UpstreamInstanSeg);
        assert_eq!(
            upstream.effective_channel_order(),
            InstanSegChannelOrder::SeedOffsetXOffsetYSigma
        );
        assert!((upstream.effective_coord_scale() - 0.25).abs() < 1e-6);
        assert!((upstream.effective_sigma_scale() - 2.0).abs() < 1e-6);
        assert!((upstream.effective_foreground_seed_threshold() - 0.02).abs() < 1e-6);

        // Explicit field overrides win over mode defaults
        let custom: InstanSeg2DParams = serde_json::from_str(
            r#"{"decode_mode":"upstream","coord_scale":0.5,"sigma_scale":1.5,"channel_order":"xyss","foreground_seed_threshold":0.05}"#,
        )
        .unwrap();
        assert_eq!(custom.decode_mode, InstanSegDecodeMode::UpstreamInstanSeg);
        assert_eq!(
            custom.effective_channel_order(),
            InstanSegChannelOrder::OffsetXOffsetYSigmaSeed
        );
        assert!((custom.effective_coord_scale() - 0.5).abs() < 1e-6);
        assert!((custom.effective_sigma_scale() - 1.5).abs() < 1e-6);
        assert!((custom.effective_foreground_seed_threshold() - 0.05).abs() < 1e-6);
    }

    #[test]
    fn instanseg_manifest_resolution_preserves_first_party_and_detects_upstream() {
        let fluo_up = test_manifest(
            "instanseg-2d-single-channel-nuclei-onnx",
            "https://github.com/instanseg/instanseg",
        );
        let bf_up = test_manifest(
            "instanseg-2d-brightfield-nuclei-onnx",
            "https://github.com/instanseg/instanseg",
        );
        let pix_fluo = test_manifest(
            "pixelogy-nuclei-2d-fluo",
            "https://huggingface.co/jameshyojaelee/pixelogy-models",
        );
        let pix_dual = test_manifest(
            "pixelogy-cells-2d-dual",
            "https://huggingface.co/jameshyojaelee/pixelogy-models",
        );
        let synth_dual = test_manifest("instanseg-2d-dual", "https://example.org/models");

        let auto = InstanSeg2DParams::default();
        assert_eq!(
            auto.resolve_for_manifest(&fluo_up).decode_mode,
            InstanSegDecodeMode::UpstreamInstanSeg
        );
        assert_eq!(
            auto.resolve_for_manifest(&bf_up).decode_mode,
            InstanSegDecodeMode::UpstreamInstanSeg
        );
        assert_eq!(
            auto.resolve_for_manifest(&pix_fluo).decode_mode,
            InstanSegDecodeMode::NativePixelogy
        );
        assert_eq!(
            auto.resolve_for_manifest(&pix_dual).decode_mode,
            InstanSegDecodeMode::NativePixelogy
        );
        assert_eq!(
            auto.resolve_for_manifest(&synth_dual).decode_mode,
            InstanSegDecodeMode::NativePixelogy
        );

        // Explicit NativePixelogy is never overridden even for upstream manifest
        let explicit_native = InstanSeg2DParams::native_pixelogy();
        assert_eq!(
            explicit_native.resolve_for_manifest(&fluo_up).decode_mode,
            InstanSegDecodeMode::NativePixelogy
        );
    }

    #[test]
    fn instanseg_upstream_mode_recovers_full_masks_where_legacy_native_collapses() {
        let (h, w) = (64usize, 64usize);
        let centers = [(20.0, 20.0, 10.0), (44.0, 42.0, 9.0)];
        let (c0, c1, c2, c3) = synth_upstream_instanseg_head(h, w, &centers, 0.25, 0.9);

        // Expected ground-truth disk pixel count
        let mut gt_fg = 0usize;
        for y in 0..h {
            for x in 0..w {
                if centers.iter().any(|&(cy, cx, r)| {
                    ((y as f64 - cy).powi(2) + (x as f64 - cx).powi(2)).sqrt() <= r
                }) {
                    gt_fg += 1;
                }
            }
        }

        // Legacy native mode collapses because X/Y offsets are swapped and 4x under-scaled
        let legacy_res = decode_instanseg_2d(
            &c0,
            &c1,
            &c2,
            &c3,
            h,
            w,
            &InstanSeg2DParams::native_pixelogy(),
        )
        .unwrap();
        let legacy_fg = legacy_res.labels.iter().filter(|&&v| v > 0).count();
        assert!(
            legacy_fg * 5 < gt_fg,
            "expected legacy native mode to severely under-segment upstream tensor (got {legacy_fg} vs gt {gt_fg})"
        );

        // UpstreamInstanSeg mode recovers both full disks accurately with zero background bleed
        let up_res = decode_instanseg_2d(
            &c0,
            &c1,
            &c2,
            &c3,
            h,
            w,
            &InstanSeg2DParams::upstream_instanseg(),
        )
        .unwrap();
        assert_eq!(up_res.object_count, 2);
        let up_fg = up_res.labels.iter().filter(|&&v| v > 0).count();
        let iou = (up_fg.min(gt_fg) as f64) / (up_fg.max(gt_fg) as f64);
        assert!(
            iou > 0.95,
            "upstream mode should recover full disks (up_fg={up_fg}, gt_fg={gt_fg}, iou={iou:.3})"
        );

        // Verify raw [offset_x, offset_y, sigma, seed] channel order produces 0-bit identical result
        let raw_params = InstanSeg2DParams {
            decode_mode: InstanSegDecodeMode::UpstreamInstanSeg,
            channel_order: Some(InstanSegChannelOrder::OffsetXOffsetYSigmaSeed),
            ..InstanSeg2DParams::default()
        };
        let raw_res = decode_instanseg_2d(&c1, &c2, &c3, &c0, h, w, &raw_params).unwrap();
        assert_eq!(raw_res.labels, up_res.labels);
        assert_eq!(raw_res.object_count, up_res.object_count);
    }

    #[test]
    fn instanseg_native_pixelogy_is_zero_bit_identical_to_default() {
        let (h, w) = (32usize, 32usize);
        let hw = h * w;
        let mut seed = vec![0.0f32; hw];
        let mut oy = vec![100.0f32; hw];
        let mut ox = vec![100.0f32; hw];
        let sigma = vec![2.25f32; hw];
        for y in 10..=20 {
            for x in 10..=20 {
                let d = (((y as f64) - 15.0).powi(2) + ((x as f64) - 15.0).powi(2)).sqrt();
                if d <= 5.0 {
                    let idx = y * w + x;
                    seed[idx] = (0.95 - 0.1 * d) as f32;
                    oy[idx] = 15.0 - (y as f32);
                    ox[idx] = 15.0 - (x as f32);
                }
            }
        }
        let r_def =
            decode_instanseg_2d(&seed, &oy, &ox, &sigma, h, w, &InstanSeg2DParams::default())
                .unwrap();
        let r_nat = decode_instanseg_2d(
            &seed,
            &oy,
            &ox,
            &sigma,
            h,
            w,
            &InstanSeg2DParams::native_pixelogy(),
        )
        .unwrap();
        assert_eq!(r_def, r_nat);
        assert_eq!(r_def.object_count, 1);
    }

    #[test]
    fn instanseg_dual_head_upstream_pairing_and_cell_instances() {
        let (h, w) = (64usize, 64usize);
        let (ns, nox, noy, nsig) =
            synth_upstream_instanseg_head(h, w, &[(18.0, 18.0, 5.0), (46.0, 44.0, 5.0)], 0.25, 0.9);
        // Whole cells: two paired with the two nuclei + one unpaired whole cell at (18, 46)
        let (cs, cox, coy, csig) = synth_upstream_instanseg_head(
            h,
            w,
            &[(18.0, 18.0, 9.0), (46.0, 44.0, 9.0), (18.0, 46.0, 8.0)],
            0.25,
            1.1,
        );

        let dual = decode_instanseg_2d_dual_head(
            &ns,
            &nox,
            &noy,
            &nsig,
            &cs,
            &cox,
            &coy,
            &csig,
            h,
            w,
            &InstanSeg2DParams::upstream_instanseg(),
        )
        .unwrap();
        assert_eq!(dual.object_count, 2);
        assert_eq!(dual.cell_object_count, Some(3));
        let cell_labels = dual.cell_labels.as_ref().unwrap();
        let cell_instances = dual.cell_instances.as_ref().unwrap();
        assert_eq!(cell_instances.len(), 3);
        assert_eq!(
            cell_instances.iter().map(|i| i.id).collect::<Vec<_>>(),
            vec![1, 2, 3]
        );
        // Paired nuclei and whole cells share identical IDs 1 and 2
        assert_eq!(dual.labels[18 * w + 18], cell_labels[18 * w + 18]);
        assert_eq!(dual.labels[46 * w + 44], cell_labels[46 * w + 44]);
        assert!(dual.labels[18 * w + 18] > 0 && dual.labels[46 * w + 44] > 0);
        // Unpaired whole cell gets contiguous ID 3
        assert_eq!(dual.labels[18 * w + 46], 0);
        assert_eq!(cell_labels[18 * w + 46], 3);
        // Whole-cell area > paired nucleus area
        assert!(cell_instances[0].area_px > dual.instances[0].area_px);
        assert!(cell_instances[1].area_px > dual.instances[1].area_px);
    }

    #[test]
    fn instanseg_invalid_scale_and_fg_threshold_rejected() {
        let z = vec![0.0f32; 16];
        for bad in [
            InstanSeg2DParams {
                coord_scale: Some(0.0),
                ..InstanSeg2DParams::default()
            },
            InstanSeg2DParams {
                coord_scale: Some(-0.25),
                ..InstanSeg2DParams::default()
            },
            InstanSeg2DParams {
                sigma_scale: Some(f32::NAN),
                ..InstanSeg2DParams::default()
            },
            InstanSeg2DParams {
                foreground_seed_threshold: Some(1.5),
                ..InstanSeg2DParams::default()
            },
        ] {
            assert!(decode_instanseg_2d(&z, &z, &z, &z, 4, 4, &bad).is_err());
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn instanseg_extract_two_four_channel_dual_head_tensors() {
        let (h, w) = (4usize, 4usize);
        let hw = h * w;
        let t_nuc = OnnxTensorOutput {
            name: "nuclei".to_string(),
            shape: vec![1, 4, h, w],
            data: vec![0.0f32; 4 * hw],
        };
        let t_cell = OnnxTensorOutput {
            name: "cells".to_string(),
            shape: vec![1, 4, h, w],
            data: vec![1.0f32; 4 * hw],
        };
        let outputs = [t_nuc, t_cell];
        let ext = native_runtime::extract_instanseg_tensors(&outputs).unwrap();
        assert_eq!((ext.height, ext.width), (h, w));
        assert!(ext.cell_head.is_some());
        assert_eq!(ext.nuclei.seed[0], 0.0);
        assert_eq!(ext.cell_head.unwrap().seed[0], 1.0);
    }
}
