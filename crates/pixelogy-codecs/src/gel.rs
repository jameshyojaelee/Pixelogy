use crate::error::CodecError;
use crate::tiff_io::{
    decode_ifd_plane, estimate_ifd_decoded_bytes, TiffDocument, MAX_DECODED_IMAGE_BYTES,
    MAX_PLANES, TAG_MD_FILE_TAG, TAG_MD_FILE_UNITS, TAG_MD_LAB_NAME, TAG_MD_PREP_DATE,
    TAG_MD_PREP_TIME, TAG_MD_SAMPLE_INFO, TAG_MD_SCALE_PIXEL,
};
use crate::types::{ChannelMeta, DecodedImage, DetectedFormat, PixelBuffer, PixelType};
use std::collections::BTreeMap;

pub const MD_FILE_TAG_SQRT: u64 = 2;
pub const MD_FILE_TAG_LINEAR: u64 = 128;

fn linearize_buffer(buf: &PixelBuffer, sqrt_encoded: bool, scale: f64) -> PixelBuffer {
    let transform = |raw: f64| -> f32 {
        if sqrt_encoded {
            (raw * raw * scale) as f32
        } else {
            (raw * scale) as f32
        }
    };
    match buf {
        PixelBuffer::U8(v) => {
            PixelBuffer::F32(v.iter().map(|&x| transform(f64::from(x))).collect())
        }
        PixelBuffer::U16(v) => {
            PixelBuffer::F32(v.iter().map(|&x| transform(f64::from(x))).collect())
        }
        PixelBuffer::I16(v) => {
            PixelBuffer::F32(v.iter().map(|&x| transform(f64::from(x))).collect())
        }
        PixelBuffer::F32(v) => {
            PixelBuffer::F32(v.iter().map(|&x| transform(f64::from(x))).collect())
        }
    }
}

/// Decode a Cytiva / Molecular Dynamics `.gel` TIFF, reading tags `33445` (`MD_FileTag`) and
/// `33446` (`MD_ScalePixel`) per IFD (falling back to IFD0), skipping reduced-resolution overview
/// IFDs, and automatically linearizing square-root encoded intensities (`I = raw^2 * scale`).
pub fn decode_gel(bytes: &[u8], name: &str) -> Result<DecodedImage, CodecError> {
    let doc = TiffDocument::parse(bytes)?;
    let ifd0 = &doc.ifds[0];

    let default_md_file_tag = ifd0
        .tag_u64(bytes, TAG_MD_FILE_TAG)
        .unwrap_or(MD_FILE_TAG_LINEAR);
    let default_scale_rat = ifd0
        .tag_rational(bytes, TAG_MD_SCALE_PIXEL)
        .unwrap_or((1, 1));

    let resolve_scale = |(num, den): (u32, u32)| -> f64 {
        if num == 0 || den == 0 {
            1.0
        } else {
            f64::from(num) / f64::from(den)
        }
    };

    let full_res_indices: Vec<usize> = doc
        .ifds
        .iter()
        .enumerate()
        .filter(|&(idx, ifd)| idx == 0 || (ifd.new_subfile_type & 1) == 0)
        .map(|(idx, _)| idx)
        .collect();
    if full_res_indices.len() > MAX_PLANES {
        return Err(CodecError::OutOfBounds);
    }

    let mut planes = Vec::with_capacity(full_res_indices.len());
    let mut linearization_notes = Vec::new();
    let mut cumulative_bytes = 0usize;

    for (c_idx, &ifd_idx) in full_res_indices.iter().enumerate() {
        let ifd = &doc.ifds[ifd_idx];
        let md_file_tag = ifd
            .tag_u64(bytes, TAG_MD_FILE_TAG)
            .unwrap_or(default_md_file_tag);
        let (scale_num, scale_den) = ifd
            .tag_rational(bytes, TAG_MD_SCALE_PIXEL)
            .unwrap_or(default_scale_rat);
        let scale = resolve_scale((scale_num, scale_den));
        let sqrt_encoded = md_file_tag == MD_FILE_TAG_SQRT;
        let should_scale = sqrt_encoded || (scale - 1.0).abs() > f64::EPSILON;

        let raw_est = estimate_ifd_decoded_bytes(ifd).ok_or(CodecError::OutOfBounds)?;
        let final_est = if should_scale {
            // `linearize_buffer` widens any sample dtype (including u8) to f32 (4 bytes/sample).
            usize::try_from(ifd.width)
                .ok()
                .and_then(|w| w.checked_mul(usize::try_from(ifd.height).ok()?))
                .and_then(|px| px.checked_mul(usize::from(ifd.samples_per_pixel.max(1))))
                .and_then(|samples| samples.checked_mul(4))
                .ok_or(CodecError::OutOfBounds)?
        } else {
            raw_est
        };
        if cumulative_bytes
            .checked_add(final_est.max(raw_est))
            .is_none_or(|tot| tot > MAX_DECODED_IMAGE_BYTES)
        {
            return Err(CodecError::OutOfBounds);
        }

        let mut plane =
            decode_ifd_plane(bytes, ifd, c_idx, 0, 0, Some(format!("Gel Plane {c_idx}")))?;
        if should_scale {
            plane.pixels = linearize_buffer(&plane.pixels, sqrt_encoded, scale);
            let note = if sqrt_encoded {
                format!(
                    "Molecular Dynamics sqrt linearization applied: I = raw^2 * ({scale_num}/{scale_den})"
                )
            } else {
                format!(
                    "Molecular Dynamics linear scale applied: I = raw * ({scale_num}/{scale_den})"
                )
            };
            if !linearization_notes.contains(&note) {
                linearization_notes.push(note);
            }
        }
        cumulative_bytes = cumulative_bytes
            .checked_add(plane.pixels.byte_len())
            .ok_or(CodecError::OutOfBounds)?;
        if cumulative_bytes > MAX_DECODED_IMAGE_BYTES {
            return Err(CodecError::OutOfBounds);
        }
        planes.push(plane);
    }

    let linearization_applied = if linearization_notes.is_empty() {
        None
    } else {
        Some(linearization_notes.join("; "))
    };

    let source_pixel_type = planes
        .first()
        .map(|p| p.source_pixel_type)
        .unwrap_or(PixelType::U16);
    let effective_bit_depth = source_pixel_type.default_effective_bit_depth();

    let (scale_num0, scale_den0) = default_scale_rat;
    let scale0 = resolve_scale(default_scale_rat);
    let mut metadata = BTreeMap::new();
    metadata.insert("md_file_tag".to_string(), default_md_file_tag.to_string());
    metadata.insert(
        "md_encoding".to_string(),
        if default_md_file_tag == MD_FILE_TAG_SQRT {
            "square_root".to_string()
        } else {
            "linear".to_string()
        },
    );
    metadata.insert(
        "md_scale_pixel".to_string(),
        format!("{scale_num0}/{scale_den0}"),
    );
    metadata.insert("md_scale_value".to_string(), format!("{scale0:.12}"));
    for (tag_id, key) in [
        (TAG_MD_LAB_NAME, "md_lab_name"),
        (TAG_MD_SAMPLE_INFO, "md_sample_info"),
        (TAG_MD_PREP_DATE, "md_prep_date"),
        (TAG_MD_PREP_TIME, "md_prep_time"),
        (TAG_MD_FILE_UNITS, "md_file_units"),
    ] {
        if let Some(val) = ifd0.tag_ascii(bytes, tag_id) {
            if !val.is_empty() {
                metadata.insert(key.to_string(), val);
            }
        }
    }

    let channels = (0..planes.len())
        .map(|i| ChannelMeta {
            index: i,
            id: format!("GEL:Channel:{i}"),
            name: if planes.len() == 1 {
                "Phosphor / Fluorescence".to_string()
            } else {
                format!("Channel {}", i + 1)
            },
            color_hex: Some("#FFFFFF".to_string()),
            excitation_nm: None,
            emission_nm: None,
            fluorophore: None,
            exposure_ms: None,
            display_min: None,
            display_max: None,
        })
        .collect();

    Ok(DecodedImage {
        format: DetectedFormat::CytivaGel,
        name: name.to_string(),
        size_x: ifd0.width,
        size_y: ifd0.height,
        size_z: 1,
        size_c: planes.len(),
        size_t: 1,
        dimension_order: "XYCZT".to_string(),
        source_pixel_type,
        effective_bit_depth,
        calibration: ifd0.calibration_from_resolution(bytes),
        channels,
        pyramid_levels: doc.inspect_pyramid_levels(),
        planes,
        linearization_applied,
        metadata,
        embedded_rois: Vec::new(),
    })
}
