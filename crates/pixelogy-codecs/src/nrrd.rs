//! Clean-room pure-Rust, `#![forbid(unsafe_code)]` NRRD (`NRRD0001`..`NRRD0005`) decoder.
//!
//! Supports:
//! - Encodings: `raw`, `gzip`/`gz`, `txt`/`text`/`ascii`, `hex`
//! - Types: `u8`, `i8`, `u16`, `i16`, `u32`, `i32`, `f32`, `f64`
//! - Little- and big-endian binary streams
//! - Detached `data file:` / `datafile:` headers (strictly same-directory regular files;
//!   refuses path traversal `..`, `/`, `\`, and symlinks)
//! - Physical calibration via `space directions`, `spacings`, and `space units`
//! - Axis semantics via `kinds` (`RGB-color`, `RGBA-color`, `vector`, `list`, `space`, `time`)

use crate::error::CodecError;
use crate::tiff_io::{MAX_CHANNELS, MAX_DECODED_IMAGE_BYTES, MAX_PLANES};
use crate::types::{
    ChannelMeta, DecodedImage, DetectedFormat, ImagePlane, PhysicalCalibration, PixelBuffer,
    PixelType,
};
use flate2::read::GzDecoder;
use std::collections::BTreeMap;
use std::io::{Cursor, Read};

/// Returns `true` if `bytes` begins with an NRRD magic header (`NRRD0001`..`NRRD0005`).
pub fn is_nrrd_magic(bytes: &[u8]) -> bool {
    if bytes.len() < 8 {
        return false;
    }
    if &bytes[0..7] != b"NRRD000" {
        return false;
    }
    if !matches!(bytes[7], b'1'..=b'5') {
        return false;
    }
    bytes.len() == 8 || matches!(bytes[8], b'\n' | b'\r')
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NrrdDataType {
    U8,
    I8,
    U16,
    I16,
    U32,
    I32,
    F32,
    F64,
}

impl NrrdDataType {
    fn parse(s: &str) -> Result<Self, CodecError> {
        let norm: String = s
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .to_ascii_lowercase();
        match norm.as_str() {
            "unsigned char" | "uchar" | "uint8" | "uint8_t" => Ok(Self::U8),
            "signed char" | "int8" | "int8_t" => Ok(Self::I8),
            "unsigned short" | "unsigned short int" | "ushort" | "uint16" | "uint16_t" => {
                Ok(Self::U16)
            }
            "short" | "short int" | "signed short" | "signed short int" | "int16" | "int16_t" => {
                Ok(Self::I16)
            }
            "unsigned int" | "uint" | "uint32" | "uint32_t" => Ok(Self::U32),
            "int" | "signed int" | "int32" | "int32_t" => Ok(Self::I32),
            "float" => Ok(Self::F32),
            "double" => Ok(Self::F64),
            _ => Err(CodecError::UnsupportedFormat(format!(
                "Unsupported NRRD data type: '{s}'"
            ))),
        }
    }

    fn byte_size(self) -> usize {
        match self {
            Self::U8 | Self::I8 => 1,
            Self::U16 | Self::I16 => 2,
            Self::U32 | Self::I32 | Self::F32 => 4,
            Self::F64 => 8,
        }
    }

    fn to_pixel_type(self) -> (PixelType, u8) {
        match self {
            Self::U8 => (PixelType::U8, 8),
            Self::I8 => (PixelType::I16, 8),
            Self::U16 => (PixelType::U16, 16),
            Self::I16 => (PixelType::I16, 16),
            Self::U32 | Self::I32 | Self::F32 => (PixelType::F32, 32),
            Self::F64 => (PixelType::F64, 64),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NrrdEncoding {
    Raw,
    Gzip,
    Text,
    Hex,
}

impl NrrdEncoding {
    fn parse(s: &str) -> Result<Self, CodecError> {
        match s.trim().to_ascii_lowercase().as_str() {
            "raw" => Ok(Self::Raw),
            "gzip" | "gz" => Ok(Self::Gzip),
            "txt" | "text" | "ascii" => Ok(Self::Text),
            "hex" => Ok(Self::Hex),
            other => Err(CodecError::UnsupportedFormat(format!(
                "Unsupported NRRD encoding: '{other}'"
            ))),
        }
    }
}

#[derive(Debug, Clone)]
struct NrrdHeader {
    version: u8,
    dtype: NrrdDataType,
    dimension: usize,
    sizes: Vec<usize>,
    encoding: NrrdEncoding,
    little_endian: bool,
    data_file: Option<String>,
    line_skip: usize,
    byte_skip: i64,
    spacings: Vec<Option<f64>>,
    space_directions: Vec<Option<f64>>,
    space_units: Vec<String>,
    kinds: Vec<String>,
    kv: BTreeMap<String, String>,
    data_offset: Option<usize>,
}

fn find_header_end(bytes: &[u8]) -> (usize, Option<usize>) {
    // Header terminates at first blank line ("\n\n" or "\r\n\r\n" or "\n\r\n")
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'\n' {
            if i + 1 < bytes.len() && bytes[i + 1] == b'\n' {
                return (i, Some(i + 2));
            }
            if i + 2 < bytes.len() && bytes[i + 1] == b'\r' && bytes[i + 2] == b'\n' {
                return (i, Some(i + 3));
            }
        }
        i += 1;
    }
    (bytes.len(), None)
}

fn parse_space_directions(val: &str) -> Vec<Option<f64>> {
    let mut out = Vec::new();
    let chars: Vec<char> = val.chars().collect();
    let mut i = 0usize;
    while i < chars.len() {
        while i < chars.len() && chars[i].is_whitespace() {
            i += 1;
        }
        if i >= chars.len() {
            break;
        }
        if chars[i] == '(' {
            i += 1;
            let start = i;
            while i < chars.len() && chars[i] != ')' {
                i += 1;
            }
            let inner: String = chars[start..i].iter().collect();
            if i < chars.len() && chars[i] == ')' {
                i += 1;
            }
            let comps: Vec<f64> = inner
                .split(',')
                .filter_map(|t| t.trim().parse::<f64>().ok())
                .filter(|v| v.is_finite())
                .collect();
            if comps.is_empty() {
                out.push(None);
            } else {
                let norm = comps.iter().map(|v| v * v).sum::<f64>().sqrt();
                out.push((norm.is_finite() && norm > 0.0).then_some(norm));
            }
        } else {
            let start = i;
            while i < chars.len() && !chars[i].is_whitespace() {
                i += 1;
            }
            let tok: String = chars[start..i].iter().collect();
            if tok.eq_ignore_ascii_case("none") || tok.eq_ignore_ascii_case("nan") {
                out.push(None);
            } else if let Ok(v) = tok.parse::<f64>() {
                out.push((v.is_finite() && v > 0.0).then_some(v));
            } else {
                out.push(None);
            }
        }
    }
    out
}

fn parse_space_units(val: &str) -> Vec<String> {
    let mut out = Vec::new();
    let chars: Vec<char> = val.chars().collect();
    let mut i = 0usize;
    while i < chars.len() {
        while i < chars.len() && chars[i].is_whitespace() {
            i += 1;
        }
        if i >= chars.len() {
            break;
        }
        if chars[i] == '"' {
            i += 1;
            let mut cur = String::new();
            while i < chars.len() && chars[i] != '"' {
                if chars[i] == '\\' && i + 1 < chars.len() {
                    i += 1;
                }
                cur.push(chars[i]);
                i += 1;
            }
            if i < chars.len() && chars[i] == '"' {
                i += 1;
            }
            out.push(cur);
        } else {
            let start = i;
            while i < chars.len() && !chars[i].is_whitespace() {
                i += 1;
            }
            out.push(chars[start..i].iter().collect());
        }
    }
    out
}

fn nrrd_unit_to_um_factor(unit: &str) -> Option<f64> {
    match unit.trim().to_ascii_lowercase().as_str() {
        "um" | "µm" | "μm" | "micron" | "microns" | "micrometer" | "micrometers" => Some(1.0),
        "nm" | "nanometer" | "nanometers" => Some(1e-3),
        "mm" | "millimeter" | "millimeters" => Some(1e3),
        "cm" | "centimeter" | "centimeters" => Some(1e4),
        "m" | "meter" | "meters" => Some(1e6),
        _ => None,
    }
}

fn parse_nrrd_header(bytes: &[u8]) -> Result<NrrdHeader, CodecError> {
    if !is_nrrd_magic(bytes) {
        return Err(CodecError::InvalidMagic);
    }
    let version = bytes[7] - b'0';
    let (hdr_end, data_offset) = find_header_end(bytes);
    let header_str = std::str::from_utf8(&bytes[..hdr_end]).map_err(|_| {
        CodecError::MalformedHeader("NRRD header contains invalid UTF-8".to_string())
    })?;

    let mut dtype: Option<NrrdDataType> = None;
    let mut dimension: Option<usize> = None;
    let mut sizes: Option<Vec<usize>> = None;
    let mut encoding: Option<NrrdEncoding> = None;
    let mut little_endian: Option<bool> = None;
    let mut data_file: Option<String> = None;
    let mut line_skip = 0usize;
    let mut byte_skip = 0i64;
    let mut spacings = Vec::new();
    let mut space_directions = Vec::new();
    let mut space_units = Vec::new();
    let mut kinds = Vec::new();
    let mut kv = BTreeMap::new();

    for (line_idx, raw_line) in header_str.lines().enumerate() {
        let line = raw_line.trim_end_matches('\r');
        if line_idx == 0 {
            continue; // Magic line already validated
        }
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some((k, v)) = line.split_once(":=") {
            kv.insert(format!("nrrd.kv.{}", k.trim()), v.trim().to_string());
            continue;
        }
        let Some((field, value)) = line.split_once(':') else {
            continue;
        };
        let field_l = field.trim().to_ascii_lowercase();
        let val = value.trim();
        match field_l.as_str() {
            "type" => dtype = Some(NrrdDataType::parse(val)?),
            "dimension" => {
                let d = val.parse::<usize>().map_err(|_| {
                    CodecError::MalformedHeader(format!("Invalid NRRD dimension: '{val}'"))
                })?;
                if d == 0 || d > 5 {
                    return Err(CodecError::MalformedHeader(format!(
                        "Unsupported NRRD dimension {d}"
                    )));
                }
                dimension = Some(d);
            }
            "sizes" => {
                let parsed: Result<Vec<usize>, _> =
                    val.split_whitespace().map(|t| t.parse::<usize>()).collect();
                let s = parsed.map_err(|_| {
                    CodecError::MalformedHeader(format!("Invalid NRRD sizes: '{val}'"))
                })?;
                sizes = Some(s);
            }
            "encoding" => encoding = Some(NrrdEncoding::parse(val)?),
            "endian" => match val.to_ascii_lowercase().as_str() {
                "little" => little_endian = Some(true),
                "big" => little_endian = Some(false),
                _ => {
                    return Err(CodecError::MalformedHeader(format!(
                        "Invalid NRRD endianness: '{val}'"
                    )));
                }
            },
            "data file" | "datafile" => {
                data_file = Some(val.to_string());
            }
            "line skip" | "lineskip" => {
                line_skip = val.parse::<usize>().map_err(|_| {
                    CodecError::MalformedHeader(format!("Invalid NRRD line skip: '{val}'"))
                })?;
            }
            "byte skip" | "byteskip" => {
                byte_skip = val.parse::<i64>().map_err(|_| {
                    CodecError::MalformedHeader(format!("Invalid NRRD byte skip: '{val}'"))
                })?;
            }
            "spacings" => {
                spacings = val
                    .split_whitespace()
                    .map(|t| t.parse::<f64>().ok().filter(|v| v.is_finite() && *v > 0.0))
                    .collect();
            }
            "space directions" => {
                space_directions = parse_space_directions(val);
            }
            "space units" => {
                space_units = parse_space_units(val);
            }
            "kinds" => {
                kinds = val.split_whitespace().map(|t| t.to_string()).collect();
            }
            "space" | "space origin" | "content" | "measurement frame" => {
                kv.insert(format!("nrrd.{field_l}"), val.to_string());
            }
            _ => {}
        }
    }

    let dtype = dtype.ok_or_else(|| {
        CodecError::MalformedHeader("NRRD header missing required 'type' field".to_string())
    })?;
    let dimension = dimension.ok_or_else(|| {
        CodecError::MalformedHeader("NRRD header missing required 'dimension' field".to_string())
    })?;
    let sizes = sizes.ok_or_else(|| {
        CodecError::MalformedHeader("NRRD header missing required 'sizes' field".to_string())
    })?;
    if sizes.len() != dimension || sizes.contains(&0) {
        return Err(CodecError::MalformedHeader(
            "NRRD sizes length must match dimension and be non-zero".to_string(),
        ));
    }
    let encoding = encoding.ok_or_else(|| {
        CodecError::MalformedHeader("NRRD header missing required 'encoding' field".to_string())
    })?;

    if dtype.byte_size() > 1
        && matches!(
            encoding,
            NrrdEncoding::Raw | NrrdEncoding::Gzip | NrrdEncoding::Hex
        )
        && little_endian.is_none()
    {
        return Err(CodecError::MalformedHeader(
            "NRRD multi-byte binary data requires 'endian' field".to_string(),
        ));
    }

    Ok(NrrdHeader {
        version,
        dtype,
        dimension,
        sizes,
        encoding,
        little_endian: little_endian.unwrap_or(true),
        data_file,
        line_skip,
        byte_skip,
        spacings,
        space_directions,
        space_units,
        kinds,
        kv,
        data_offset,
    })
}

/// Validate a detached NRRD `data file:` name strictly: must be a bare same-directory filename
/// with zero path separators, zero `..`, and zero control characters.
pub fn validate_detached_nrrd_filename(raw: &str) -> Result<&str, CodecError> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed == "."
        || trimmed == ".."
        || trimmed.contains("..")
        || trimmed.contains('/')
        || trimmed.contains('\\')
        || trimmed.contains('\0')
        || trimmed.contains('\r')
        || trimmed.contains('\n')
        || trimmed.contains(':')
    {
        return Err(CodecError::MalformedHeader(format!(
            "Refusing unsafe detached NRRD data file path: '{trimmed}'"
        )));
    }
    // Reject NRRD multi-file LIST/sprintf syntax or whitespace-separated paths that could escape
    if trimmed.eq_ignore_ascii_case("LIST") || trimmed.contains('%') {
        return Err(CodecError::UnsupportedFormat(format!(
            "Unsupported multi-file NRRD data file specification: '{trimmed}'"
        )));
    }
    let mut comps = std::path::Path::new(trimmed).components();
    match (comps.next(), comps.next()) {
        (Some(std::path::Component::Normal(_)), None) => Ok(trimmed),
        _ => Err(CodecError::MalformedHeader(format!(
            "Refusing non-local detached NRRD data file: '{trimmed}'"
        ))),
    }
}

fn apply_skips(
    mut payload: &[u8],
    line_skip: usize,
    byte_skip: i64,
    expected_raw_bytes: usize,
    encoding: NrrdEncoding,
) -> Result<&[u8], CodecError> {
    for _ in 0..line_skip {
        if let Some(pos) = payload.iter().position(|&b| b == b'\n') {
            payload = &payload[pos + 1..];
        } else {
            return Err(CodecError::OutOfBounds);
        }
    }
    if byte_skip > 0 {
        let skip = usize::try_from(byte_skip).map_err(|_| CodecError::OutOfBounds)?;
        payload = payload.get(skip..).ok_or(CodecError::OutOfBounds)?;
    } else if byte_skip == -1 && encoding == NrrdEncoding::Raw {
        if payload.len() < expected_raw_bytes {
            return Err(CodecError::OutOfBounds);
        }
        payload = &payload[payload.len() - expected_raw_bytes..];
    } else if byte_skip < -1 {
        return Err(CodecError::MalformedHeader(format!(
            "Invalid NRRD byte skip {byte_skip}"
        )));
    }
    Ok(payload)
}

fn decode_nrrd_payload(
    hdr: &NrrdHeader,
    payload: &[u8],
    total_elements: usize,
) -> Result<Vec<u8>, CodecError> {
    let elem_bytes = hdr.dtype.byte_size();
    let expected_bytes = total_elements
        .checked_mul(elem_bytes)
        .ok_or(CodecError::OutOfBounds)?;
    if expected_bytes > MAX_DECODED_IMAGE_BYTES {
        return Err(CodecError::OutOfBounds);
    }

    let skipped = apply_skips(
        payload,
        hdr.line_skip,
        hdr.byte_skip,
        expected_bytes,
        hdr.encoding,
    )?;

    match hdr.encoding {
        NrrdEncoding::Raw => {
            if skipped.len() < expected_bytes {
                return Err(CodecError::OutOfBounds);
            }
            Ok(skipped[..expected_bytes].to_vec())
        }
        NrrdEncoding::Gzip => {
            let mut dec = GzDecoder::new(Cursor::new(skipped));
            let mut out = Vec::with_capacity(expected_bytes.min(1024 * 1024));
            let mut limited = (&mut dec).take((expected_bytes as u64).saturating_add(1));
            limited.read_to_end(&mut out).map_err(|e| {
                CodecError::MalformedHeader(format!("NRRD gzip decompression failed: {e}"))
            })?;
            if out.len() > expected_bytes {
                return Err(CodecError::OutOfBounds);
            }
            if out.len() < expected_bytes {
                return Err(CodecError::OutOfBounds);
            }
            Ok(out)
        }
        NrrdEncoding::Hex => {
            let mut out = Vec::with_capacity(expected_bytes.min(1024 * 1024));
            let mut hi: Option<u8> = None;
            for &b in skipped {
                if b.is_ascii_whitespace() {
                    continue;
                }
                let nib = match b {
                    b'0'..=b'9' => b - b'0',
                    b'a'..=b'f' => b - b'a' + 10,
                    b'A'..=b'F' => b - b'A' + 10,
                    _ => {
                        return Err(CodecError::MalformedHeader(
                            "Invalid hex character in NRRD payload".to_string(),
                        ));
                    }
                };
                if let Some(h) = hi.take() {
                    out.push((h << 4) | nib);
                    if out.len() >= expected_bytes {
                        break;
                    }
                } else {
                    hi = Some(nib);
                }
            }
            if out.len() < expected_bytes {
                return Err(CodecError::OutOfBounds);
            }
            Ok(out)
        }
        NrrdEncoding::Text => {
            let text = std::str::from_utf8(skipped).map_err(|_| {
                CodecError::MalformedHeader("NRRD ASCII payload contains invalid UTF-8".to_string())
            })?;
            let mut out = Vec::with_capacity(expected_bytes.min(1024 * 1024));
            let mut count = 0usize;
            for tok in text.split_whitespace() {
                if count >= total_elements {
                    break;
                }
                match hdr.dtype {
                    NrrdDataType::U8 => {
                        let v: u8 = tok.parse().map_err(|_| {
                            CodecError::MalformedHeader(format!("Invalid u8 token '{tok}'"))
                        })?;
                        out.push(v);
                    }
                    NrrdDataType::I8 => {
                        let v: i8 = tok.parse().map_err(|_| {
                            CodecError::MalformedHeader(format!("Invalid i8 token '{tok}'"))
                        })?;
                        out.push(v as u8);
                    }
                    NrrdDataType::U16 => {
                        let v: u16 = tok.parse().map_err(|_| {
                            CodecError::MalformedHeader(format!("Invalid u16 token '{tok}'"))
                        })?;
                        out.extend_from_slice(&if hdr.little_endian {
                            v.to_le_bytes()
                        } else {
                            v.to_be_bytes()
                        });
                    }
                    NrrdDataType::I16 => {
                        let v: i16 = tok.parse().map_err(|_| {
                            CodecError::MalformedHeader(format!("Invalid i16 token '{tok}'"))
                        })?;
                        out.extend_from_slice(&if hdr.little_endian {
                            v.to_le_bytes()
                        } else {
                            v.to_be_bytes()
                        });
                    }
                    NrrdDataType::U32 => {
                        let v: u32 = tok.parse().map_err(|_| {
                            CodecError::MalformedHeader(format!("Invalid u32 token '{tok}'"))
                        })?;
                        out.extend_from_slice(&if hdr.little_endian {
                            v.to_le_bytes()
                        } else {
                            v.to_be_bytes()
                        });
                    }
                    NrrdDataType::I32 => {
                        let v: i32 = tok.parse().map_err(|_| {
                            CodecError::MalformedHeader(format!("Invalid i32 token '{tok}'"))
                        })?;
                        out.extend_from_slice(&if hdr.little_endian {
                            v.to_le_bytes()
                        } else {
                            v.to_be_bytes()
                        });
                    }
                    NrrdDataType::F32 => {
                        let v: f32 = tok.parse().map_err(|_| {
                            CodecError::MalformedHeader(format!("Invalid f32 token '{tok}'"))
                        })?;
                        out.extend_from_slice(&if hdr.little_endian {
                            v.to_le_bytes()
                        } else {
                            v.to_be_bytes()
                        });
                    }
                    NrrdDataType::F64 => {
                        let v: f64 = tok.parse().map_err(|_| {
                            CodecError::MalformedHeader(format!("Invalid f64 token '{tok}'"))
                        })?;
                        out.extend_from_slice(&if hdr.little_endian {
                            v.to_le_bytes()
                        } else {
                            v.to_be_bytes()
                        });
                    }
                }
                count += 1;
            }
            if count < total_elements {
                return Err(CodecError::OutOfBounds);
            }
            Ok(out)
        }
    }
}

fn convert_nrrd_slice_to_buffer(
    raw: &[u8],
    dtype: NrrdDataType,
    little_endian: bool,
    sample_count: usize,
) -> Result<PixelBuffer, CodecError> {
    match dtype {
        NrrdDataType::U8 => {
            if raw.len() < sample_count {
                return Err(CodecError::OutOfBounds);
            }
            Ok(PixelBuffer::U8(raw[..sample_count].to_vec()))
        }
        NrrdDataType::I8 => {
            if raw.len() < sample_count {
                return Err(CodecError::OutOfBounds);
            }
            Ok(PixelBuffer::I16(
                raw[..sample_count]
                    .iter()
                    .map(|&b| i16::from(b as i8))
                    .collect(),
            ))
        }
        NrrdDataType::U16 => {
            let need = sample_count.checked_mul(2).ok_or(CodecError::OutOfBounds)?;
            if raw.len() < need {
                return Err(CodecError::OutOfBounds);
            }
            let mut out = Vec::with_capacity(sample_count);
            for c in raw[..need].chunks_exact(2) {
                out.push(if little_endian {
                    u16::from_le_bytes([c[0], c[1]])
                } else {
                    u16::from_be_bytes([c[0], c[1]])
                });
            }
            Ok(PixelBuffer::U16(out))
        }
        NrrdDataType::I16 => {
            let need = sample_count.checked_mul(2).ok_or(CodecError::OutOfBounds)?;
            if raw.len() < need {
                return Err(CodecError::OutOfBounds);
            }
            let mut out = Vec::with_capacity(sample_count);
            for c in raw[..need].chunks_exact(2) {
                out.push(if little_endian {
                    i16::from_le_bytes([c[0], c[1]])
                } else {
                    i16::from_be_bytes([c[0], c[1]])
                });
            }
            Ok(PixelBuffer::I16(out))
        }
        NrrdDataType::U32 => {
            let need = sample_count.checked_mul(4).ok_or(CodecError::OutOfBounds)?;
            if raw.len() < need {
                return Err(CodecError::OutOfBounds);
            }
            let mut out = Vec::with_capacity(sample_count);
            for c in raw[..need].chunks_exact(4) {
                let v = if little_endian {
                    u32::from_le_bytes([c[0], c[1], c[2], c[3]])
                } else {
                    u32::from_be_bytes([c[0], c[1], c[2], c[3]])
                };
                out.push(v as f32);
            }
            Ok(PixelBuffer::F32(out))
        }
        NrrdDataType::I32 => {
            let need = sample_count.checked_mul(4).ok_or(CodecError::OutOfBounds)?;
            if raw.len() < need {
                return Err(CodecError::OutOfBounds);
            }
            let mut out = Vec::with_capacity(sample_count);
            for c in raw[..need].chunks_exact(4) {
                let v = if little_endian {
                    i32::from_le_bytes([c[0], c[1], c[2], c[3]])
                } else {
                    i32::from_be_bytes([c[0], c[1], c[2], c[3]])
                };
                out.push(v as f32);
            }
            Ok(PixelBuffer::F32(out))
        }
        NrrdDataType::F32 => {
            let need = sample_count.checked_mul(4).ok_or(CodecError::OutOfBounds)?;
            if raw.len() < need {
                return Err(CodecError::OutOfBounds);
            }
            let mut out = Vec::with_capacity(sample_count);
            for c in raw[..need].chunks_exact(4) {
                out.push(if little_endian {
                    f32::from_le_bytes([c[0], c[1], c[2], c[3]])
                } else {
                    f32::from_be_bytes([c[0], c[1], c[2], c[3]])
                });
            }
            Ok(PixelBuffer::F32(out))
        }
        NrrdDataType::F64 => {
            let need = sample_count.checked_mul(8).ok_or(CodecError::OutOfBounds)?;
            if raw.len() < need {
                return Err(CodecError::OutOfBounds);
            }
            let mut out = Vec::with_capacity(sample_count);
            for c in raw[..need].chunks_exact(8) {
                let v = if little_endian {
                    f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]])
                } else {
                    f64::from_be_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]])
                };
                out.push(v as f32);
            }
            Ok(PixelBuffer::F32(out))
        }
    }
}

fn build_decoded_nrrd(
    hdr: NrrdHeader,
    raw_bytes: &[u8],
    name: &str,
) -> Result<DecodedImage, CodecError> {
    let first_kind_lower = hdr
        .kinds
        .first()
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    let leading_color_axis = hdr.dimension >= 3
        && matches!(
            first_kind_lower.as_str(),
            "rgb-color" | "rgba-color" | "3-color" | "4-color" | "vector" | "list"
        )
        && hdr.sizes[0] <= 4;

    let (samples_per_pixel, spatial_start) = if leading_color_axis {
        (hdr.sizes[0] as u16, 1usize)
    } else {
        (1u16, 0usize)
    };

    let spatial_sizes = &hdr.sizes[spatial_start..];
    let (size_x_us, size_y_us, size_z, size_t) = match spatial_sizes.len() {
        1 => (spatial_sizes[0], 1, 1, 1),
        2 => (spatial_sizes[0], spatial_sizes[1], 1, 1),
        3 => (spatial_sizes[0], spatial_sizes[1], spatial_sizes[2], 1),
        4 => (
            spatial_sizes[0],
            spatial_sizes[1],
            spatial_sizes[2],
            spatial_sizes[3],
        ),
        _ => {
            return Err(CodecError::UnsupportedFormat(format!(
                "Unsupported NRRD spatial axis count {}",
                spatial_sizes.len()
            )));
        }
    };

    let size_x = u32::try_from(size_x_us).map_err(|_| CodecError::OutOfBounds)?;
    let size_y = u32::try_from(size_y_us).map_err(|_| CodecError::OutOfBounds)?;
    let total_planes = size_z.checked_mul(size_t).ok_or(CodecError::OutOfBounds)?;
    if total_planes > MAX_PLANES || usize::from(samples_per_pixel) > MAX_CHANNELS {
        return Err(CodecError::OutOfBounds);
    }

    let (source_pixel_type, effective_bit_depth) = hdr.dtype.to_pixel_type();
    let samples_per_plane = size_x_us
        .checked_mul(size_y_us)
        .and_then(|v| v.checked_mul(usize::from(samples_per_pixel)))
        .ok_or(CodecError::OutOfBounds)?;
    let bytes_per_plane = samples_per_plane
        .checked_mul(hdr.dtype.byte_size())
        .ok_or(CodecError::OutOfBounds)?;

    let mut planes = Vec::with_capacity(total_planes);
    let mut cumulative_bytes = 0usize;
    for t in 0..size_t {
        for z in 0..size_z {
            let plane_idx = t * size_z + z;
            let off = plane_idx
                .checked_mul(bytes_per_plane)
                .ok_or(CodecError::OutOfBounds)?;
            let end = off
                .checked_add(bytes_per_plane)
                .ok_or(CodecError::OutOfBounds)?;
            let slice = raw_bytes.get(off..end).ok_or(CodecError::OutOfBounds)?;
            let pixels = convert_nrrd_slice_to_buffer(
                slice,
                hdr.dtype,
                hdr.little_endian,
                samples_per_plane,
            )?;
            cumulative_bytes = cumulative_bytes
                .checked_add(pixels.byte_len())
                .ok_or(CodecError::OutOfBounds)?;
            if cumulative_bytes > MAX_DECODED_IMAGE_BYTES {
                return Err(CodecError::OutOfBounds);
            }
            planes.push(ImagePlane {
                c: 0,
                z,
                t,
                width: size_x,
                height: size_y,
                samples_per_pixel,
                source_pixel_type,
                effective_bit_depth,
                pixels,
                label: None,
            });
        }
    }

    // Extract physical voxel calibration from space_directions (preferred) or spacings
    let axis_spacing = |spatial_idx: usize| -> Option<f64> {
        let axis = spatial_start + spatial_idx;
        let raw = hdr
            .space_directions
            .get(axis)
            .copied()
            .flatten()
            .or_else(|| hdr.spacings.get(axis).copied().flatten())?;
        let unit = hdr
            .space_units
            .get(spatial_idx)
            .or_else(|| hdr.space_units.first())
            .map(String::as_str)
            .unwrap_or("");
        let factor = nrrd_unit_to_um_factor(unit).unwrap_or(1.0);
        Some(raw * factor)
    };

    let cal_x = axis_spacing(0);
    let cal_y = axis_spacing(1);
    let cal_z = if size_z > 1 { axis_spacing(2) } else { None };
    let unit_str = if cal_x.is_some() || cal_y.is_some() || cal_z.is_some() {
        let first_unit = hdr.space_units.first().map(String::as_str).unwrap_or("");
        if first_unit.is_empty() || nrrd_unit_to_um_factor(first_unit).is_some() {
            "µm".to_string()
        } else {
            first_unit.to_string()
        }
    } else {
        "px".to_string()
    };

    let calibration = PhysicalCalibration {
        size_x: cal_x,
        size_y: cal_y.or(cal_x),
        size_z: cal_z,
        unit: unit_str,
        time_increment_s: None,
        source: if cal_x.is_some() || cal_y.is_some() || cal_z.is_some() {
            "nrrd_header".to_string()
        } else {
            "uncalibrated".to_string()
        },
    };

    let channels = vec![ChannelMeta {
        index: 0,
        id: "NRRD:Channel:0".to_string(),
        name: if samples_per_pixel == 3 {
            "RGB".to_string()
        } else if samples_per_pixel == 4 {
            "RGBA".to_string()
        } else {
            "Intensity".to_string()
        },
        color_hex: None,
        excitation_nm: None,
        emission_nm: None,
        fluorophore: None,
        exposure_ms: None,
        display_min: None,
        display_max: None,
    }];

    let mut metadata = hdr.kv;
    metadata.insert(
        "nrrd.version".to_string(),
        format!("NRRD000{}", hdr.version),
    );
    metadata.insert("nrrd.dimension".to_string(), hdr.dimension.to_string());
    if !hdr.kinds.is_empty() {
        metadata.insert("nrrd.kinds".to_string(), hdr.kinds.join(" "));
    }

    Ok(DecodedImage {
        format: DetectedFormat::Nrrd,
        name: name.to_string(),
        size_x,
        size_y,
        size_z,
        size_c: 1,
        size_t,
        dimension_order: "XYZCT".to_string(),
        source_pixel_type,
        effective_bit_depth,
        calibration,
        channels,
        pyramid_levels: Vec::new(),
        planes,
        linearization_applied: None,
        metadata,
        embedded_rois: Vec::new(),
    })
}

/// Decode an in-memory NRRD (`NRRD0001`..`NRRD0005`) file.
///
/// Detached headers (`data file:` / `datafile:`) require `decode_nrrd_path` on native targets.
pub fn decode_nrrd(bytes: &[u8], name: &str) -> Result<DecodedImage, CodecError> {
    let hdr = parse_nrrd_header(bytes)?;
    if let Some(df) = &hdr.data_file {
        // Always validate detached filename even when called via bytes API
        let _ = validate_detached_nrrd_filename(df)?;
        return Err(CodecError::UnsupportedFormat(format!(
            "Detached NRRD data file '{df}' requires `decode_path` / `decode_nrrd_path`"
        )));
    }
    let data_off = hdr.data_offset.ok_or_else(|| {
        CodecError::MalformedHeader("NRRD file missing blank-line header separator".to_string())
    })?;
    let total_elems = hdr
        .sizes
        .iter()
        .try_fold(1usize, |acc, &s| acc.checked_mul(s))
        .ok_or(CodecError::OutOfBounds)?;
    let raw = decode_nrrd_payload(&hdr, &bytes[data_off..], total_elems)?;
    build_decoded_nrrd(hdr, &raw, name)
}

/// Decode an NRRD or detached `.nhdr` file from disk on native platforms.
///
/// Enforces strict same-directory regular-file validation for `data file:` / `datafile:`:
/// refuses `..`, `/`, `\`, and symlinks.
#[cfg(not(target_arch = "wasm32"))]
pub fn decode_nrrd_path(path: &std::path::Path) -> Result<DecodedImage, CodecError> {
    let (file, file_len) = crate::ome::open_regular_file_no_follow(path)?;
    let bytes = crate::ome::read_bounded_open_file(file, file_len, MAX_DECODED_IMAGE_BYTES)?;
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("untitled.nrrd");
    let hdr = parse_nrrd_header(&bytes)?;
    let total_elems = hdr
        .sizes
        .iter()
        .try_fold(1usize, |acc, &s| acc.checked_mul(s))
        .ok_or(CodecError::OutOfBounds)?;

    let payload_owned: Vec<u8>;
    let payload_slice: &[u8] = if let Some(ref df) = hdr.data_file {
        let safe_name = validate_detached_nrrd_filename(df)?;
        let parent = path.parent().ok_or_else(|| {
            CodecError::MalformedHeader("Detached NRRD header has no parent directory".to_string())
        })?;
        let data_path = parent.join(safe_name);
        let sym_meta = std::fs::symlink_metadata(&data_path)?;
        if sym_meta.file_type().is_symlink() || !sym_meta.file_type().is_file() {
            return Err(CodecError::MalformedHeader(format!(
                "Refusing symlink or non-regular detached NRRD data file: '{safe_name}'"
            )));
        }
        let (data_file, data_len) = crate::ome::open_regular_file_no_follow(&data_path)?;
        payload_owned =
            crate::ome::read_bounded_open_file(data_file, data_len, MAX_DECODED_IMAGE_BYTES)?;
        &payload_owned
    } else {
        let data_off = hdr.data_offset.ok_or_else(|| {
            CodecError::MalformedHeader("NRRD file missing blank-line header separator".to_string())
        })?;
        &bytes[data_off..]
    };

    let raw = decode_nrrd_payload(&hdr, payload_slice, total_elems)?;
    build_decoded_nrrd(hdr, &raw, name)
}
