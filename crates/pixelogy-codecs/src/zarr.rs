use crate::error::CodecError;
use crate::tiff_io::{MAX_CHANNELS, MAX_DECODED_IMAGE_BYTES, MAX_PLANES};
use crate::types::{
    ChannelMeta, DecodedImage, DetectedFormat, ImagePlane, PhysicalCalibration, PixelBuffer,
    PixelType, PyramidLevelMeta,
};
use ome_zarr_metadata::v0_4::{
    Axis, AxisType, AxisUnit, AxisUnitSpace, AxisUnitTime, CoordinateTransform,
    CoordinateTransformScale, MultiscaleImageDataset, Omero,
};
use ome_zarr_metadata::AnyOmeFields;
use std::collections::BTreeMap;
use std::sync::Arc;
use zarrs::array::{data_type, Array, ArraySubset};
use zarrs::group::Group;
use zarrs_storage::store::MemoryStore;
use zarrs_storage::{ReadableStorageTraits, StoreKey, WritableStorageTraits};

fn space_unit_to_um_factor(unit: &Option<AxisUnit>) -> (f64, String) {
    match unit {
        Some(AxisUnit::Space(u)) => match u {
            AxisUnitSpace::Micrometer => (1.0, "µm".to_string()),
            AxisUnitSpace::Nanometer => (1e-3, "µm".to_string()),
            AxisUnitSpace::Millimeter => (1e3, "µm".to_string()),
            AxisUnitSpace::Centimeter => (1e4, "µm".to_string()),
            AxisUnitSpace::Meter => (1e6, "µm".to_string()),
            AxisUnitSpace::Angstrom => (1e-4, "µm".to_string()),
            _ => (1.0, "µm".to_string()),
        },
        Some(AxisUnit::Custom(s)) => (1.0, s.clone()),
        _ => (1.0, "µm".to_string()),
    }
}

fn time_unit_to_s_factor(unit: &Option<AxisUnit>) -> f64 {
    match unit {
        Some(AxisUnit::Time(u)) => match u {
            AxisUnitTime::Second => 1.0,
            AxisUnitTime::Millisecond => 1e-3,
            AxisUnitTime::Microsecond => 1e-6,
            AxisUnitTime::Nanosecond => 1e-9,
            AxisUnitTime::Minute => 60.0,
            AxisUnitTime::Hour => 3_600.0,
            AxisUnitTime::Day => 86_400.0,
            _ => 1.0,
        },
        _ => 1.0,
    }
}

fn extract_scale_vec(transforms: &[CoordinateTransform]) -> Option<Vec<f64>> {
    for ct in transforms {
        if let CoordinateTransform::Scale(CoordinateTransformScale::List { scale }) = ct {
            return Some(scale.iter().map(|&v| f64::from(v)).collect());
        }
    }
    None
}

fn normalize_dataset_path(path: &str) -> Result<String, CodecError> {
    if path.is_empty() || path.contains('\\') || path.contains(':') || path.contains('\0') {
        return Err(CodecError::Zarr(format!(
            "Invalid OME-Zarr dataset path: {path:?}"
        )));
    }
    let trimmed = path.strip_prefix('/').unwrap_or(path);
    if trimmed.is_empty() {
        return Err(CodecError::Zarr(format!(
            "Invalid OME-Zarr dataset path: {path:?}"
        )));
    }
    let mut segments = Vec::new();
    for seg in trimmed.split('/') {
        if seg.is_empty() || seg == "." || seg == ".." {
            return Err(CodecError::Zarr(format!(
                "Invalid OME-Zarr dataset path segment: {path:?}"
            )));
        }
        let mut comps = std::path::Path::new(seg).components();
        match (comps.next(), comps.next()) {
            (Some(std::path::Component::Normal(_)), None) => segments.push(seg),
            _ => {
                return Err(CodecError::Zarr(format!(
                    "Invalid OME-Zarr dataset path component: {path:?}"
                )));
            }
        }
    }
    Ok(format!("/{}", segments.join("/")))
}

fn detect_array_pixel_type<T: ?Sized + ReadableStorageTraits + 'static>(
    array: &Array<T>,
) -> Result<PixelType, CodecError> {
    let dt = array.data_type();
    if *dt == data_type::uint8() {
        Ok(PixelType::U8)
    } else if *dt == data_type::uint16() {
        Ok(PixelType::U16)
    } else if *dt == data_type::int16() {
        Ok(PixelType::I16)
    } else if *dt == data_type::float16() {
        Ok(PixelType::F16)
    } else if *dt == data_type::float32() {
        Ok(PixelType::F32)
    } else if *dt == data_type::float64() {
        Ok(PixelType::F64)
    } else {
        Err(CodecError::Zarr(format!(
            "Unsupported OME-Zarr array data type: {dt}"
        )))
    }
}

fn read_plane_subset<T: ?Sized + ReadableStorageTraits + 'static>(
    array: &Array<T>,
    subset: &ArraySubset,
    pixel_type: PixelType,
) -> Result<PixelBuffer, CodecError> {
    match pixel_type {
        PixelType::U8 => {
            let v: Vec<u8> = array
                .retrieve_array_subset(subset)
                .map_err(|e| CodecError::Zarr(e.to_string()))?;
            Ok(PixelBuffer::U8(v))
        }
        PixelType::U12 | PixelType::U16 => {
            let v: Vec<u16> = array
                .retrieve_array_subset(subset)
                .map_err(|e| CodecError::Zarr(e.to_string()))?;
            Ok(PixelBuffer::U16(v))
        }
        PixelType::I16 => {
            let v: Vec<i16> = array
                .retrieve_array_subset(subset)
                .map_err(|e| CodecError::Zarr(e.to_string()))?;
            Ok(PixelBuffer::I16(v))
        }
        PixelType::F16 => {
            let v: Vec<half::f16> = array
                .retrieve_array_subset(subset)
                .map_err(|e| CodecError::Zarr(e.to_string()))?;
            Ok(PixelBuffer::F32(
                v.into_iter().map(|h| h.to_f32()).collect(),
            ))
        }
        PixelType::F32 => {
            let v: Vec<f32> = array
                .retrieve_array_subset(subset)
                .map_err(|e| CodecError::Zarr(e.to_string()))?;
            Ok(PixelBuffer::F32(v))
        }
        PixelType::F64 => {
            let v: Vec<f64> = array
                .retrieve_array_subset(subset)
                .map_err(|e| CodecError::Zarr(e.to_string()))?;
            Ok(PixelBuffer::F32(v.into_iter().map(|x| x as f32).collect()))
        }
    }
}

/// Decode an OME-Zarr NGFF v0.4 (Zarr v2) or v0.5 (Zarr v3 + sharding) store.
/// Works identically on native platforms and `wasm32-unknown-unknown`.
pub fn decode_ome_zarr_store<S>(store: Arc<S>, name: &str) -> Result<DecodedImage, CodecError>
where
    S: ReadableStorageTraits + 'static,
{
    let root_group = Group::open(store.clone(), "/")
        .map_err(|e| CodecError::Zarr(format!("Failed to open OME-Zarr root group: {e}")))?;

    let attrs_value = serde_json::Value::Object(root_group.attributes().clone());
    let ome_fields: AnyOmeFields = serde_json::from_value(attrs_value)
        .map_err(|e| CodecError::Zarr(format!("Invalid OME-Zarr NGFF metadata: {e}")))?;

    struct ParsedOmeGroup {
        format: DetectedFormat,
        ome_version: String,
        ms_name: Option<String>,
        axes: Vec<Axis>,
        datasets: Vec<MultiscaleImageDataset>,
        global_ct: Option<Vec<CoordinateTransform>>,
        omero: Option<Omero>,
    }

    let ParsedOmeGroup {
        format,
        ome_version,
        ms_name,
        axes,
        datasets,
        global_ct,
        omero,
    } = match ome_fields {
        AnyOmeFields::V0_4(attrs) => {
            let ome_version = attrs.version();
            let ms = attrs
                .multiscales
                .and_then(|mut m| (!m.is_empty()).then(|| m.remove(0)))
                .ok_or_else(|| {
                    CodecError::Zarr("OME-Zarr v0.4 group missing multiscales".to_string())
                })?;
            ParsedOmeGroup {
                format: DetectedFormat::OmeZarrV04,
                ome_version,
                ms_name: ms.name,
                axes: ms.axes,
                datasets: ms.datasets,
                global_ct: ms.coordinate_transformations,
                omero: attrs.omero,
            }
        }
        AnyOmeFields::V0_5(fields) => {
            let ome_version = fields.version.to_string();
            let ms = fields
                .multiscales
                .and_then(|mut m| (!m.is_empty()).then(|| m.remove(0)))
                .ok_or_else(|| {
                    CodecError::Zarr("OME-Zarr v0.5 group missing multiscales".to_string())
                })?;
            ParsedOmeGroup {
                format: DetectedFormat::OmeZarrV05,
                ome_version,
                ms_name: ms.name,
                axes: ms.axes,
                datasets: ms.datasets,
                global_ct: ms.coordinate_transformations,
                omero: fields.omero,
            }
        }
    };

    if datasets.is_empty() {
        return Err(CodecError::Zarr(
            "OME-Zarr multiscales has zero datasets".to_string(),
        ));
    }

    // Locate axis indices for (t, c, z, y, x)
    let mut axis_t: Option<usize> = None;
    let mut axis_c: Option<usize> = None;
    let mut axis_z: Option<usize> = None;
    let mut axis_y: Option<usize> = None;
    let mut axis_x: Option<usize> = None;

    for (idx, ax) in axes.iter().enumerate() {
        let lower = ax.name.to_ascii_lowercase();
        match ax.r#type {
            Some(AxisType::Time) => axis_t = Some(idx),
            Some(AxisType::Channel) => axis_c = Some(idx),
            Some(AxisType::Space) => match lower.as_str() {
                "z" => axis_z = Some(idx),
                "y" => axis_y = Some(idx),
                "x" => axis_x = Some(idx),
                _ => {
                    if axis_y.is_none() {
                        axis_y = Some(idx);
                    } else if axis_x.is_none() {
                        axis_x = Some(idx);
                    }
                }
            },
            _ => match lower.as_str() {
                "t" => axis_t = Some(idx),
                "c" => axis_c = Some(idx),
                "z" => axis_z = Some(idx),
                "y" => axis_y = Some(idx),
                "x" => axis_x = Some(idx),
                _ => {}
            },
        }
    }

    let y_idx = axis_y.ok_or_else(|| CodecError::Zarr("OME-Zarr missing Y axis".to_string()))?;
    let x_idx = axis_x.ok_or_else(|| CodecError::Zarr("OME-Zarr missing X axis".to_string()))?;

    // Inspect all multiscale pyramid levels
    let mut pyramid_levels = Vec::with_capacity(datasets.len());
    for (level, ds) in datasets.iter().enumerate() {
        let arr_path = normalize_dataset_path(&ds.path)?;
        if let Ok(arr) = Array::open(store.clone(), &arr_path) {
            let shape = arr.shape();
            let w = shape.get(x_idx).copied().unwrap_or(0) as u32;
            let h = shape.get(y_idx).copied().unwrap_or(0) as u32;
            let chunk_shape = arr.chunk_shape(&vec![0u64; shape.len()]).ok();
            let tile_w = chunk_shape
                .as_ref()
                .and_then(|cs| cs.get(x_idx))
                .map(|v| v.get() as u32);
            let tile_h = chunk_shape
                .as_ref()
                .and_then(|cs| cs.get(y_idx))
                .map(|v| v.get() as u32);
            pyramid_levels.push(PyramidLevelMeta {
                level,
                width: w,
                height: h,
                tile_width: tile_w,
                tile_height: tile_h,
                ifd_index: None,
            });
        }
    }

    // Open level 0 array
    let level0_path = normalize_dataset_path(&datasets[0].path)?;
    let array0 = Array::open(store.clone(), &level0_path).map_err(|e| {
        CodecError::Zarr(format!(
            "Failed to open OME-Zarr level 0 ({level0_path}): {e}"
        ))
    })?;

    let shape = array0.shape().to_vec();
    if shape.len() != axes.len() {
        return Err(CodecError::Zarr(format!(
            "OME-Zarr shape ndim ({}) != axes len ({})",
            shape.len(),
            axes.len()
        )));
    }

    let size_x = u32::try_from(shape[x_idx]).map_err(|_| CodecError::OutOfBounds)?;
    let size_y = u32::try_from(shape[y_idx]).map_err(|_| CodecError::OutOfBounds)?;
    if size_x == 0 || size_y == 0 {
        return Err(CodecError::Zarr(
            "OME-Zarr level 0 has zero X or Y extent".to_string(),
        ));
    }
    let size_z = match axis_z {
        Some(i) => {
            let v = usize::try_from(shape[i]).map_err(|_| CodecError::OutOfBounds)?;
            if v == 0 {
                return Err(CodecError::Zarr(
                    "OME-Zarr Z axis has zero extent".to_string(),
                ));
            }
            v
        }
        None => 1,
    };
    let size_c = match axis_c {
        Some(i) => {
            let v = usize::try_from(shape[i]).map_err(|_| CodecError::OutOfBounds)?;
            if v == 0 {
                return Err(CodecError::Zarr(
                    "OME-Zarr C axis has zero extent".to_string(),
                ));
            }
            v
        }
        None => 1,
    };
    let size_t = match axis_t {
        Some(i) => {
            let v = usize::try_from(shape[i]).map_err(|_| CodecError::OutOfBounds)?;
            if v == 0 {
                return Err(CodecError::Zarr(
                    "OME-Zarr T axis has zero extent".to_string(),
                ));
            }
            v
        }
        None => 1,
    };

    if size_c > MAX_CHANNELS {
        return Err(CodecError::OutOfBounds);
    }
    let total_planes = size_t
        .checked_mul(size_z)
        .and_then(|tz| tz.checked_mul(size_c))
        .ok_or(CodecError::OutOfBounds)?;
    if total_planes > MAX_PLANES {
        return Err(CodecError::OutOfBounds);
    }

    let pixel_type = detect_array_pixel_type(&array0)?;
    let effective_bit_depth = pixel_type.default_effective_bit_depth();
    let worst_bytes_per_sample = match pixel_type {
        PixelType::U8 => 1usize,
        PixelType::U12 | PixelType::U16 | PixelType::I16 => 2usize,
        PixelType::F16 | PixelType::F32 => 4usize,
        PixelType::F64 => 8usize,
    };
    let total_bytes = (size_x as usize)
        .checked_mul(size_y as usize)
        .and_then(|px| px.checked_mul(worst_bytes_per_sample))
        .and_then(|pb| pb.checked_mul(total_planes))
        .ok_or(CodecError::OutOfBounds)?;
    if total_bytes > MAX_DECODED_IMAGE_BYTES {
        return Err(CodecError::OutOfBounds);
    }

    // Guard against Zarr chunk_shape OOM bombs where chunk_shape exceeds array shape
    let chunk_shape = array0
        .chunk_shape(&vec![0u64; shape.len()])
        .map_err(|e| CodecError::Zarr(format!("Invalid OME-Zarr chunk shape: {e}")))?;
    let chunk_elems = chunk_shape
        .iter()
        .try_fold(1usize, |acc, dim| {
            let d = usize::try_from(dim.get()).ok()?;
            acc.checked_mul(d)
        })
        .ok_or(CodecError::OutOfBounds)?;
    let chunk_bytes = chunk_elems
        .checked_mul(worst_bytes_per_sample)
        .ok_or(CodecError::OutOfBounds)?;
    if chunk_bytes > MAX_DECODED_IMAGE_BYTES {
        return Err(CodecError::OutOfBounds);
    }

    // Physical calibration from dataset[0] scale * global multiscale scale
    let mut scale = extract_scale_vec(&datasets[0].coordinate_transformations)
        .unwrap_or_else(|| vec![1.0; axes.len()]);
    if let Some(gct) = &global_ct {
        if let Some(gscale) = extract_scale_vec(gct) {
            for (s, gs) in scale.iter_mut().zip(gscale.iter()) {
                *s *= *gs;
            }
        }
    }

    let (x_factor, unit_str) = space_unit_to_um_factor(&axes[x_idx].unit);
    let (y_factor, _) = space_unit_to_um_factor(&axes[y_idx].unit);
    let size_x_phys = scale.get(x_idx).map(|&v| v * x_factor);
    let size_y_phys = scale.get(y_idx).map(|&v| v * y_factor);
    let size_z_phys = axis_z.and_then(|zi| {
        let (zf, _) = space_unit_to_um_factor(&axes[zi].unit);
        scale.get(zi).map(|&v| v * zf)
    });
    let time_inc_s = axis_t.and_then(|ti| {
        let tf = time_unit_to_s_factor(&axes[ti].unit);
        scale.get(ti).map(|&v| v * tf)
    });

    let calibration = PhysicalCalibration {
        size_x: size_x_phys,
        size_y: size_y_phys,
        size_z: size_z_phys,
        unit: unit_str,
        time_increment_s: time_inc_s,
        source: format!("ome_zarr_v{ome_version}"),
    };

    // Channel metadata from OMERO block when available
    let mut channels = Vec::with_capacity(size_c);
    if let Some(omero_md) = omero {
        for (i, ch) in omero_md.channels.into_iter().enumerate() {
            let label = ch
                .other
                .get("label")
                .and_then(|v| v.as_str())
                .map(ToString::to_string)
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| format!("Channel {i}"));
            let color_clean = ch.color.to_string();
            channels.push(ChannelMeta {
                index: i,
                id: format!("ZARR:Channel:{i}"),
                name: label,
                color_hex: Some(format!("#{}", color_clean.trim_start_matches('#'))),
                excitation_nm: None,
                emission_nm: None,
                fluorophore: None,
                exposure_ms: None,
                display_min: Some(ch.window.start),
                display_max: Some(ch.window.end),
            });
        }
    }
    while channels.len() < size_c {
        let i = channels.len();
        channels.push(ChannelMeta {
            index: i,
            id: format!("ZARR:Channel:{i}"),
            name: format!("Channel {i}"),
            color_hex: None,
            excitation_nm: None,
            emission_nm: None,
            fluorophore: None,
            exposure_ms: None,
            display_min: None,
            display_max: None,
        });
    }

    // Read all (t, z, c) 2D planes from level 0
    let mut planes = Vec::with_capacity(total_planes);

    for t in 0..size_t {
        for z in 0..size_z {
            for c in 0..size_c {
                let mut ranges = vec![0u64..1u64; shape.len()];
                if let Some(ti) = axis_t {
                    ranges[ti] = (t as u64)..((t as u64) + 1);
                }
                if let Some(ci) = axis_c {
                    ranges[ci] = (c as u64)..((c as u64) + 1);
                }
                if let Some(zi) = axis_z {
                    ranges[zi] = (z as u64)..((z as u64) + 1);
                }
                ranges[y_idx] = 0..(size_y as u64);
                ranges[x_idx] = 0..(size_x as u64);
                let subset = ArraySubset::new_with_ranges(&ranges);
                let mut pixels = read_plane_subset(&array0, &subset, pixel_type)?;

                // If array stores X before Y (rare), transpose to row-major (Y, X)
                if x_idx < y_idx {
                    pixels = transpose_2d_buffer(pixels, size_x as usize, size_y as usize);
                }

                let label = channels.get(c).map(|ch| ch.name.clone());
                planes.push(ImagePlane {
                    c,
                    z,
                    t,
                    width: size_x,
                    height: size_y,
                    samples_per_pixel: 1,
                    source_pixel_type: pixel_type,
                    effective_bit_depth,
                    pixels,
                    label,
                });
            }
        }
    }

    let dim_order: String = axes
        .iter()
        .rev()
        .map(|a| a.name.to_ascii_uppercase())
        .collect();
    let mut metadata = BTreeMap::new();
    metadata.insert("ome_zarr.version".to_string(), ome_version);
    metadata.insert(
        "ome_zarr.axes".to_string(),
        axes.iter()
            .map(|a| a.name.as_str())
            .collect::<Vec<_>>()
            .join(","),
    );
    metadata.insert(
        "ome_zarr.dataset_count".to_string(),
        datasets.len().to_string(),
    );
    metadata.insert(
        "ome_zarr.zarr_format".to_string(),
        match format {
            DetectedFormat::OmeZarrV05 => "3".to_string(),
            _ => "2".to_string(),
        },
    );

    Ok(DecodedImage {
        format,
        name: ms_name.unwrap_or_else(|| name.to_string()),
        size_x,
        size_y,
        size_z,
        size_c,
        size_t,
        dimension_order: dim_order,
        source_pixel_type: pixel_type,
        effective_bit_depth,
        calibration,
        channels,
        pyramid_levels,
        planes,
        linearization_applied: None,
        metadata,
        embedded_rois: Vec::new(),
    })
}

fn transpose_2d_buffer(buf: PixelBuffer, width: usize, height: usize) -> PixelBuffer {
    match buf {
        PixelBuffer::U8(v) => {
            let mut out = vec![0u8; v.len()];
            for x in 0..width {
                for y in 0..height {
                    out[y * width + x] = v[x * height + y];
                }
            }
            PixelBuffer::U8(out)
        }
        PixelBuffer::U16(v) => {
            let mut out = vec![0u16; v.len()];
            for x in 0..width {
                for y in 0..height {
                    out[y * width + x] = v[x * height + y];
                }
            }
            PixelBuffer::U16(out)
        }
        PixelBuffer::I16(v) => {
            let mut out = vec![0i16; v.len()];
            for x in 0..width {
                for y in 0..height {
                    out[y * width + x] = v[x * height + y];
                }
            }
            PixelBuffer::I16(out)
        }
        PixelBuffer::F32(v) => {
            let mut out = vec![0.0f32; v.len()];
            for x in 0..width {
                for y in 0..height {
                    out[y * width + x] = v[x * height + y];
                }
            }
            PixelBuffer::F32(out)
        }
    }
}

/// Decode an in-memory OME-Zarr store populated from `(key, bytes)` pairs (native + `wasm32`).
pub fn decode_ome_zarr_memory(
    entries: &[(String, Vec<u8>)],
    name: &str,
) -> Result<DecodedImage, CodecError> {
    let store = Arc::new(MemoryStore::new());
    for (key_str, value) in entries {
        let key = StoreKey::new(key_str)
            .map_err(|e| CodecError::Zarr(format!("Invalid store key '{key_str}': {e}")))?;
        store
            .set(&key, value.clone().into())
            .map_err(|e| CodecError::Zarr(e.to_string()))?;
    }
    decode_ome_zarr_store(store, name)
}

/// Decode an OME-Zarr v0.4 or v0.5 directory store from the local filesystem (native only).
#[cfg(not(target_arch = "wasm32"))]
pub fn decode_ome_zarr_path(path: &std::path::Path) -> Result<DecodedImage, CodecError> {
    let store = Arc::new(
        zarrs::filesystem::FilesystemStore::new(path)
            .map_err(|e| CodecError::Zarr(format!("Failed to open filesystem store: {e}")))?,
    );
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("ome.zarr");
    decode_ome_zarr_store(store, name)
}
