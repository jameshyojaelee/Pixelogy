use crate::error::CodecError;
use crate::tiff_io::{MAX_CHANNELS, MAX_DECODED_IMAGE_BYTES, MAX_PLANES};
use crate::types::{
    ChannelMeta, DecodedImage, DetectedFormat, ImagePlane, PhysicalCalibration, PixelBuffer,
    PixelType, PyramidLevelMeta,
};
use ome_zarr_metadata::v0_4::{
    Axis, AxisType, AxisUnit, AxisUnitSpace, AxisUnitTime, CoordinateTransform,
    CoordinateTransformScale, MultiscaleImageDataset,
};
use ome_zarr_metadata::AnyOmeFields;
use std::collections::{BTreeMap, HashMap};
use std::ops::Range;
use std::sync::{Arc, Mutex, RwLock};
use zarrs::array::{data_type, Array, ArraySubset};
use zarrs::group::Group;
use zarrs_storage::store::MemoryStore;
use zarrs_storage::{ReadableStorageTraits, StoreKey, WritableStorageTraits};

fn space_unit_to_um_factor(unit: &Option<AxisUnit>) -> Option<f64> {
    match unit {
        Some(AxisUnit::Space(u)) => match u {
            AxisUnitSpace::Micrometer => Some(1.0),
            AxisUnitSpace::Nanometer => Some(1e-3),
            AxisUnitSpace::Millimeter => Some(1e3),
            AxisUnitSpace::Centimeter => Some(1e4),
            AxisUnitSpace::Meter => Some(1e6),
            AxisUnitSpace::Angstrom => Some(1e-4),
            AxisUnitSpace::Picometer => Some(1e-6),
            AxisUnitSpace::Femtometer => Some(1e-9),
            AxisUnitSpace::Decimeter => Some(1e5),
            AxisUnitSpace::Kilometer => Some(1e9),
            AxisUnitSpace::Inch => Some(25_400.0),
            AxisUnitSpace::Foot => Some(304_800.0),
            AxisUnitSpace::Yard => Some(914_400.0),
            AxisUnitSpace::Mile => Some(1_609_344_000.0),
            _ => None,
        },
        Some(AxisUnit::Custom(s)) => match s.trim().to_ascii_lowercase().as_str() {
            "µm" | "μm" | "um" | "micron" | "microns" | "micrometer" | "micrometers"
            | "micrometre" | "micrometres" | "µ" | "μ" => Some(1.0),
            "nm" | "nanometer" | "nanometers" | "nanometre" | "nanometres" => Some(1e-3),
            "mm" | "millimeter" | "millimeters" | "millimetre" | "millimetres" => Some(1e3),
            "cm" | "centimeter" | "centimeters" | "centimetre" | "centimetres" => Some(1e4),
            "dm" | "decimeter" | "decimeters" | "decimetre" | "decimetres" => Some(1e5),
            "m" | "meter" | "meters" | "metre" | "metres" => Some(1e6),
            "km" | "kilometer" | "kilometers" | "kilometre" | "kilometres" => Some(1e9),
            "pm" | "picometer" | "picometers" | "picometre" | "picometres" => Some(1e-6),
            "fm" | "femtometer" | "femtometers" | "femtometre" | "femtometres" => Some(1e-9),
            "in" | "inch" | "inches" => Some(25_400.0),
            "å" | "angstrom" | "angstroms" => Some(1e-4),
            _ => None,
        },
        _ => None,
    }
}

fn time_unit_to_s_factor(unit: &Option<AxisUnit>) -> Option<f64> {
    match unit {
        Some(AxisUnit::Time(u)) => match u {
            AxisUnitTime::Second => Some(1.0),
            AxisUnitTime::Millisecond => Some(1e-3),
            AxisUnitTime::Microsecond => Some(1e-6),
            AxisUnitTime::Nanosecond => Some(1e-9),
            AxisUnitTime::Minute => Some(60.0),
            AxisUnitTime::Hour => Some(3_600.0),
            AxisUnitTime::Day => Some(86_400.0),
            _ => None,
        },
        Some(AxisUnit::Custom(s)) => match s.trim().to_ascii_lowercase().as_str() {
            "s" | "sec" | "second" | "seconds" => Some(1.0),
            "ms" | "millisecond" | "milliseconds" => Some(1e-3),
            "µs" | "μs" | "us" | "microsecond" | "microseconds" => Some(1e-6),
            "ns" | "nanosecond" | "nanoseconds" => Some(1e-9),
            "min" | "minute" | "minutes" => Some(60.0),
            "h" | "hr" | "hour" | "hours" => Some(3_600.0),
            _ => None,
        },
        _ => None,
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

fn join_group_path(group_prefix: &str, rel_path: &str) -> Result<String, CodecError> {
    let rel = normalize_dataset_path(rel_path)?;
    if group_prefix == "/" || group_prefix.is_empty() {
        Ok(rel)
    } else {
        Ok(format!("{}{}", group_prefix.trim_end_matches('/'), rel))
    }
}

fn extract_ome_subobj<'a>(
    attrs: &'a serde_json::Value,
    key: &str,
) -> Option<&'a serde_json::Value> {
    attrs
        .get(key)
        .or_else(|| attrs.get("ome").and_then(|ome| ome.get(key)))
}

fn has_multiscales(attrs: &serde_json::Value) -> bool {
    extract_ome_subobj(attrs, "multiscales")
        .and_then(|v| v.as_array())
        .is_some_and(|arr| !arr.is_empty())
}

struct ResolvedOmeTarget<S: ReadableStorageTraits + 'static> {
    group: Group<S>,
    group_path: String,
    plate_well: Option<String>,
    plate_field: Option<String>,
}

fn is_security_storage_error(err: &impl std::fmt::Display) -> bool {
    let msg = err.to_string();
    msg.contains("SYMLINK_REFUSED")
        || msg.contains("PATH_ESCAPE")
        || msg.contains("NON_REGULAR_FILE")
        || msg.contains("AIRGAPPED_MODE_BLOCKED")
        || msg.contains("HOST_NOT_ALLOWED")
}

fn parse_tolerant_omero_channels(raw_omero: &serde_json::Value) -> Vec<ChannelMeta> {
    let Some(ch_arr) = raw_omero.get("channels").and_then(|v| v.as_array()) else {
        return Vec::new();
    };
    let mut channels = Vec::with_capacity(ch_arr.len().min(MAX_CHANNELS));
    for (i, ch) in ch_arr.iter().take(MAX_CHANNELS).enumerate() {
        let label = ch
            .get("label")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
            .unwrap_or_else(|| format!("Channel {i}"));
        let color_hex = ch.get("color").and_then(|v| v.as_str()).and_then(|raw| {
            let clean = raw.trim().trim_start_matches('#');
            if clean.len() == 6 && clean.bytes().all(|b| b.is_ascii_hexdigit()) {
                Some(format!("#{}", clean.to_ascii_uppercase()))
            } else {
                None
            }
        });
        let window = ch.get("window").and_then(|v| v.as_object());
        let display_min = window
            .and_then(|w| w.get("start"))
            .and_then(|v| v.as_f64())
            .filter(|v| v.is_finite());
        let display_max = window
            .and_then(|w| w.get("end"))
            .and_then(|v| v.as_f64())
            .filter(|v| v.is_finite());
        channels.push(ChannelMeta {
            index: i,
            id: format!("ZARR:Channel:{i}"),
            name: label,
            color_hex,
            excitation_nm: None,
            emission_nm: None,
            fluorophore: None,
            exposure_ms: None,
            display_min,
            display_max,
        });
    }
    channels
}

fn strip_omero_field(
    mut attrs: serde_json::Value,
) -> (serde_json::Value, Option<serde_json::Value>) {
    let mut extracted = None;
    if let Some(obj) = attrs.as_object_mut() {
        if let Some(top_omero) = obj.remove("omero") {
            extracted = Some(top_omero);
        }
        if let Some(ome_obj) = obj.get_mut("ome").and_then(|v| v.as_object_mut()) {
            if let Some(v05_omero) = ome_obj.remove("omero") {
                if extracted.is_none() {
                    extracted = Some(v05_omero);
                }
            }
        }
    }
    (attrs, extracted)
}

fn resolve_ome_target_group<S>(
    store: Arc<S>,
    root_group: Group<S>,
) -> Result<ResolvedOmeTarget<S>, CodecError>
where
    S: ReadableStorageTraits + 'static,
{
    let root_attrs = serde_json::Value::Object(root_group.attributes().clone());
    if has_multiscales(&root_attrs) {
        return Ok(ResolvedOmeTarget {
            group: root_group,
            group_path: "/".to_string(),
            plate_well: None,
            plate_field: None,
        });
    }

    if let Some(plate) = extract_ome_subobj(&root_attrs, "plate") {
        let wells = plate
            .get("wells")
            .and_then(|w| w.as_array())
            .ok_or_else(|| {
                CodecError::Zarr("OME-Zarr HCS plate metadata missing wells array".to_string())
            })?;
        for well_entry in wells {
            let Some(well_rel) = well_entry
                .get("path")
                .and_then(|p| p.as_str())
                .filter(|s| !s.is_empty())
            else {
                continue;
            };
            let Ok(well_path) = join_group_path("/", well_rel) else {
                continue;
            };
            let well_group = match Group::open(store.clone(), &well_path) {
                Ok(g) => g,
                Err(e) if is_security_storage_error(&e) => {
                    return Err(CodecError::Zarr(e.to_string()));
                }
                Err(_) => continue,
            };
            let well_attrs = serde_json::Value::Object(well_group.attributes().clone());
            if let Some(well_meta) = extract_ome_subobj(&well_attrs, "well") {
                if let Some(images) = well_meta.get("images").and_then(|v| v.as_array()) {
                    for img_entry in images {
                        let Some(field_rel) = img_entry
                            .get("path")
                            .and_then(|p| p.as_str())
                            .filter(|s| !s.is_empty())
                        else {
                            continue;
                        };
                        let Ok(field_path) = join_group_path(&well_path, field_rel) else {
                            continue;
                        };
                        let field_group = match Group::open(store.clone(), &field_path) {
                            Ok(g) => g,
                            Err(e) if is_security_storage_error(&e) => {
                                return Err(CodecError::Zarr(e.to_string()));
                            }
                            Err(_) => continue,
                        };
                        let field_attrs =
                            serde_json::Value::Object(field_group.attributes().clone());
                        if has_multiscales(&field_attrs) {
                            return Ok(ResolvedOmeTarget {
                                group: field_group,
                                group_path: field_path,
                                plate_well: Some(well_rel.to_string()),
                                plate_field: Some(field_rel.to_string()),
                            });
                        }
                    }
                }
            }
            if has_multiscales(&well_attrs) {
                return Ok(ResolvedOmeTarget {
                    group: well_group,
                    group_path: well_path,
                    plate_well: Some(well_rel.to_string()),
                    plate_field: None,
                });
            }
        }
        return Err(CodecError::Zarr(
            "OME-Zarr HCS plate contains no readable well/field multiscale image".to_string(),
        ));
    }

    if let Some(well_meta) = extract_ome_subobj(&root_attrs, "well") {
        if let Some(images) = well_meta.get("images").and_then(|v| v.as_array()) {
            for img_entry in images {
                let Some(field_rel) = img_entry
                    .get("path")
                    .and_then(|p| p.as_str())
                    .filter(|s| !s.is_empty())
                else {
                    continue;
                };
                let Ok(field_path) = join_group_path("/", field_rel) else {
                    continue;
                };
                let field_group = match Group::open(store.clone(), &field_path) {
                    Ok(g) => g,
                    Err(e) if is_security_storage_error(&e) => {
                        return Err(CodecError::Zarr(e.to_string()));
                    }
                    Err(_) => continue,
                };
                let field_attrs = serde_json::Value::Object(field_group.attributes().clone());
                if has_multiscales(&field_attrs) {
                    return Ok(ResolvedOmeTarget {
                        group: field_group,
                        group_path: field_path,
                        plate_well: None,
                        plate_field: Some(field_rel.to_string()),
                    });
                }
            }
        }
        return Err(CodecError::Zarr(
            "OME-Zarr HCS well contains no readable field multiscale image".to_string(),
        ));
    }

    Ok(ResolvedOmeTarget {
        group: root_group,
        group_path: "/".to_string(),
        plate_well: None,
        plate_field: None,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ZarrArrayDtype {
    U8,
    U16,
    I16,
    U32,
    I32,
    F16,
    F32,
    F64,
}

impl ZarrArrayDtype {
    fn pixel_type(self) -> PixelType {
        match self {
            Self::U8 => PixelType::U8,
            Self::U16 => PixelType::U16,
            Self::I16 => PixelType::I16,
            Self::U32 | Self::I32 | Self::F32 => PixelType::F32,
            Self::F16 => PixelType::F16,
            Self::F64 => PixelType::F64,
        }
    }

    fn source_dtype_label(self) -> Option<&'static str> {
        match self {
            Self::U32 => Some("uint32"),
            Self::I32 => Some("int32"),
            _ => None,
        }
    }

    fn worst_bytes_per_sample(self) -> usize {
        match self {
            Self::U8 => 1,
            Self::U16 | Self::I16 => 2,
            Self::U32 | Self::I32 | Self::F16 | Self::F32 => 4,
            Self::F64 => 8,
        }
    }
}

fn detect_array_dtype<T: ?Sized + ReadableStorageTraits + 'static>(
    array: &Array<T>,
) -> Result<ZarrArrayDtype, CodecError> {
    let dt = array.data_type();
    if *dt == data_type::uint8() {
        Ok(ZarrArrayDtype::U8)
    } else if *dt == data_type::uint16() {
        Ok(ZarrArrayDtype::U16)
    } else if *dt == data_type::int16() {
        Ok(ZarrArrayDtype::I16)
    } else if *dt == data_type::uint32() {
        Ok(ZarrArrayDtype::U32)
    } else if *dt == data_type::int32() {
        Ok(ZarrArrayDtype::I32)
    } else if *dt == data_type::float16() {
        Ok(ZarrArrayDtype::F16)
    } else if *dt == data_type::float32() {
        Ok(ZarrArrayDtype::F32)
    } else if *dt == data_type::float64() {
        Ok(ZarrArrayDtype::F64)
    } else {
        Err(CodecError::Zarr(format!(
            "Unsupported OME-Zarr array data type: {dt}"
        )))
    }
}

fn read_plane_subset<T: ?Sized + ReadableStorageTraits + 'static>(
    array: &Array<T>,
    subset: &ArraySubset,
    array_dtype: ZarrArrayDtype,
) -> Result<PixelBuffer, CodecError> {
    match array_dtype {
        ZarrArrayDtype::U8 => {
            let v: Vec<u8> = array
                .retrieve_array_subset(subset)
                .map_err(|e| CodecError::Zarr(e.to_string()))?;
            Ok(PixelBuffer::U8(v))
        }
        ZarrArrayDtype::U16 => {
            let v: Vec<u16> = array
                .retrieve_array_subset(subset)
                .map_err(|e| CodecError::Zarr(e.to_string()))?;
            Ok(PixelBuffer::U16(v))
        }
        ZarrArrayDtype::I16 => {
            let v: Vec<i16> = array
                .retrieve_array_subset(subset)
                .map_err(|e| CodecError::Zarr(e.to_string()))?;
            Ok(PixelBuffer::I16(v))
        }
        ZarrArrayDtype::U32 => {
            let v: Vec<u32> = array
                .retrieve_array_subset(subset)
                .map_err(|e| CodecError::Zarr(e.to_string()))?;
            Ok(PixelBuffer::F32(v.into_iter().map(|x| x as f32).collect()))
        }
        ZarrArrayDtype::I32 => {
            let v: Vec<i32> = array
                .retrieve_array_subset(subset)
                .map_err(|e| CodecError::Zarr(e.to_string()))?;
            Ok(PixelBuffer::F32(v.into_iter().map(|x| x as f32).collect()))
        }
        ZarrArrayDtype::F16 => {
            let v: Vec<half::f16> = array
                .retrieve_array_subset(subset)
                .map_err(|e| CodecError::Zarr(e.to_string()))?;
            Ok(PixelBuffer::F32(
                v.into_iter().map(|h| h.to_f32()).collect(),
            ))
        }
        ZarrArrayDtype::F32 => {
            let v: Vec<f32> = array
                .retrieve_array_subset(subset)
                .map_err(|e| CodecError::Zarr(e.to_string()))?;
            Ok(PixelBuffer::F32(v))
        }
        ZarrArrayDtype::F64 => {
            let v: Vec<f64> = array
                .retrieve_array_subset(subset)
                .map_err(|e| CodecError::Zarr(e.to_string()))?;
            Ok(PixelBuffer::F32(v.into_iter().map(|x| x as f32).collect()))
        }
    }
}

struct ParsedOmeMultiscales {
    format: DetectedFormat,
    ome_version: String,
    target_group_path: String,
    plate_well: Option<String>,
    plate_field: Option<String>,
    ms_name: Option<String>,
    axes: Vec<Axis>,
    datasets: Vec<MultiscaleImageDataset>,
    global_ct: Option<Vec<CoordinateTransform>>,
    raw_omero: Option<serde_json::Value>,
    axis_t: Option<usize>,
    axis_c: Option<usize>,
    axis_z: Option<usize>,
    axis_y: usize,
    axis_x: usize,
}

fn open_ome_multiscales<S>(store: Arc<S>) -> Result<ParsedOmeMultiscales, CodecError>
where
    S: ReadableStorageTraits + 'static,
{
    let root_group = Group::open(store.clone(), "/")
        .map_err(|e| CodecError::Zarr(format!("Failed to open OME-Zarr root group: {e}")))?;
    let ResolvedOmeTarget {
        group: target_group,
        group_path: target_group_path,
        plate_well,
        plate_field,
    } = resolve_ome_target_group(store, root_group)?;

    let attrs_value = serde_json::Value::Object(target_group.attributes().clone());
    // Strip `omero` before strict `AnyOmeFields` deserialization so real-world OMERO quirks
    // (e.g. leading `#` in hex color or omitted `window`) never reject valid multiscale images.
    let (attrs_for_ome, raw_omero) = strip_omero_field(attrs_value);
    let ome_fields: AnyOmeFields = serde_json::from_value(attrs_for_ome)
        .map_err(|e| CodecError::Zarr(format!("Invalid OME-Zarr NGFF metadata: {e}")))?;

    let (format, ome_version, ms_name, axes, datasets, global_ct) = match ome_fields {
        AnyOmeFields::V0_4(attrs) => {
            let ome_version = attrs.version();
            let ms = attrs
                .multiscales
                .and_then(|mut m| (!m.is_empty()).then(|| m.remove(0)))
                .ok_or_else(|| {
                    CodecError::Zarr("OME-Zarr v0.4 group missing multiscales".to_string())
                })?;
            (
                DetectedFormat::OmeZarrV04,
                ome_version,
                ms.name,
                ms.axes,
                ms.datasets,
                ms.coordinate_transformations,
            )
        }
        AnyOmeFields::V0_5(fields) => {
            let ome_version = fields.version.to_string();
            let ms = fields
                .multiscales
                .and_then(|mut m| (!m.is_empty()).then(|| m.remove(0)))
                .ok_or_else(|| {
                    CodecError::Zarr("OME-Zarr v0.5 group missing multiscales".to_string())
                })?;
            (
                DetectedFormat::OmeZarrV05,
                ome_version,
                ms.name,
                ms.axes,
                ms.datasets,
                ms.coordinate_transformations,
            )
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

    let axis_y = axis_y.ok_or_else(|| CodecError::Zarr("OME-Zarr missing Y axis".to_string()))?;
    let axis_x = axis_x.ok_or_else(|| CodecError::Zarr("OME-Zarr missing X axis".to_string()))?;

    Ok(ParsedOmeMultiscales {
        format,
        ome_version,
        target_group_path,
        plate_well,
        plate_field,
        ms_name,
        axes,
        datasets,
        global_ct,
        raw_omero,
        axis_t,
        axis_c,
        axis_z,
        axis_y,
        axis_x,
    })
}

fn build_level_calibration(
    meta: &ParsedOmeMultiscales,
    dataset: &MultiscaleImageDataset,
) -> PhysicalCalibration {
    let ds_scale = extract_scale_vec(&dataset.coordinate_transformations);
    let global_scale = meta
        .global_ct
        .as_ref()
        .and_then(|gct| extract_scale_vec(gct));
    let scale: Option<Vec<f64>> = match (ds_scale, global_scale) {
        (Some(mut ds), Some(gs)) => {
            for (s, g) in ds.iter_mut().zip(gs.iter()) {
                *s *= *g;
            }
            Some(ds)
        }
        (Some(ds), None) => Some(ds),
        (None, Some(gs)) => Some(gs),
        (None, None) => None,
    };

    let valid_scaled = |idx: usize, factor: Option<f64>| -> Option<f64> {
        let f = factor?;
        let raw = scale.as_ref().and_then(|sc| sc.get(idx).copied())?;
        let phys = raw * f;
        (raw.is_finite() && raw > 0.0 && phys.is_finite() && phys > 0.0).then_some(phys)
    };

    let size_x_phys = valid_scaled(
        meta.axis_x,
        space_unit_to_um_factor(&meta.axes[meta.axis_x].unit),
    );
    let size_y_phys = valid_scaled(
        meta.axis_y,
        space_unit_to_um_factor(&meta.axes[meta.axis_y].unit),
    );
    let size_z_phys = meta
        .axis_z
        .and_then(|zi| valid_scaled(zi, space_unit_to_um_factor(&meta.axes[zi].unit)));
    let time_inc_s = meta
        .axis_t
        .and_then(|ti| valid_scaled(ti, time_unit_to_s_factor(&meta.axes[ti].unit)));
    let is_calibrated = size_x_phys.is_some() || size_y_phys.is_some();

    PhysicalCalibration {
        size_x: size_x_phys,
        size_y: size_y_phys,
        size_z: size_z_phys,
        unit: "µm".to_string(),
        time_increment_s: time_inc_s,
        source: if is_calibrated {
            format!("ome_zarr_v{}", meta.ome_version)
        } else {
            "uncalibrated".to_string()
        },
    }
}

/// Decode an OME-Zarr NGFF v0.4 (Zarr v2) or v0.5 (Zarr v3 + sharding) store.
/// Works identically on native platforms and `wasm32-unknown-unknown`.
pub fn decode_ome_zarr_store<S>(store: Arc<S>, name: &str) -> Result<DecodedImage, CodecError>
where
    S: ReadableStorageTraits + 'static,
{
    let meta = open_ome_multiscales(store.clone())?;
    let y_idx = meta.axis_y;
    let x_idx = meta.axis_x;
    let axis_t = meta.axis_t;
    let axis_c = meta.axis_c;
    let axis_z = meta.axis_z;

    // Inspect all multiscale pyramid levels
    let mut pyramid_levels = Vec::with_capacity(meta.datasets.len());
    for (level, ds) in meta.datasets.iter().enumerate() {
        let arr_path = join_group_path(&meta.target_group_path, &ds.path)?;
        match Array::open(store.clone(), &arr_path) {
            Ok(arr) => {
                let shape = arr.shape();
                let w = u32::try_from(shape.get(x_idx).copied().unwrap_or(0))
                    .map_err(|_| CodecError::OutOfBounds)?;
                let h = u32::try_from(shape.get(y_idx).copied().unwrap_or(0))
                    .map_err(|_| CodecError::OutOfBounds)?;
                let chunk_shape = arr.chunk_shape(&vec![0u64; shape.len()]).ok();
                let tile_w = chunk_shape
                    .as_ref()
                    .and_then(|cs| cs.get(x_idx))
                    .and_then(|v| u32::try_from(v.get()).ok());
                let tile_h = chunk_shape
                    .as_ref()
                    .and_then(|cs| cs.get(y_idx))
                    .and_then(|v| u32::try_from(v.get()).ok());
                pyramid_levels.push(PyramidLevelMeta {
                    level,
                    width: w,
                    height: h,
                    tile_width: tile_w,
                    tile_height: tile_h,
                    ifd_index: None,
                });
            }
            Err(e) if is_security_storage_error(&e) => {
                return Err(CodecError::Zarr(e.to_string()));
            }
            Err(_) => {}
        }
    }

    // Open level 0 array
    let level0_path = join_group_path(&meta.target_group_path, &meta.datasets[0].path)?;
    let array0 = Array::open(store, &level0_path).map_err(|e| {
        CodecError::Zarr(format!(
            "Failed to open OME-Zarr level 0 ({level0_path}): {e}"
        ))
    })?;

    let shape = array0.shape().to_vec();
    if shape.len() != meta.axes.len() {
        return Err(CodecError::Zarr(format!(
            "OME-Zarr shape ndim ({}) != axes len ({})",
            shape.len(),
            meta.axes.len()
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

    let array_dtype = detect_array_dtype(&array0)?;
    let pixel_type = array_dtype.pixel_type();
    let effective_bit_depth = pixel_type.default_effective_bit_depth();
    let worst_bytes_per_sample = array_dtype.worst_bytes_per_sample();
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

    let calibration = build_level_calibration(&meta, &meta.datasets[0]);

    // Channel metadata from OMERO block when available (parsed tolerantly)
    let mut channels = meta
        .raw_omero
        .as_ref()
        .map(parse_tolerant_omero_channels)
        .unwrap_or_default();
    let format = meta.format;
    let ome_version = meta.ome_version;
    let ms_name = meta.ms_name;
    let axes = meta.axes;
    let datasets = meta.datasets;
    let plate_well = meta.plate_well;
    let plate_field = meta.plate_field;
    channels.truncate(size_c);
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
                    let t64 = u64::try_from(t).map_err(|_| CodecError::OutOfBounds)?;
                    let t_end = t64.checked_add(1).ok_or(CodecError::OutOfBounds)?;
                    ranges[ti] = t64..t_end;
                }
                if let Some(ci) = axis_c {
                    let c64 = u64::try_from(c).map_err(|_| CodecError::OutOfBounds)?;
                    let c_end = c64.checked_add(1).ok_or(CodecError::OutOfBounds)?;
                    ranges[ci] = c64..c_end;
                }
                if let Some(zi) = axis_z {
                    let z64 = u64::try_from(z).map_err(|_| CodecError::OutOfBounds)?;
                    let z_end = z64.checked_add(1).ok_or(CodecError::OutOfBounds)?;
                    ranges[zi] = z64..z_end;
                }
                ranges[y_idx] = 0..(size_y as u64);
                ranges[x_idx] = 0..(size_x as u64);
                let subset = ArraySubset::new_with_ranges(&ranges);
                let mut pixels = read_plane_subset(&array0, &subset, array_dtype)?;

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
    if let Some(source_dtype) = array_dtype.source_dtype_label() {
        metadata.insert(
            "ome_zarr.source_dtype".to_string(),
            source_dtype.to_string(),
        );
    }
    if let Some(well) = plate_well {
        metadata.insert("ome_zarr.plate_well".to_string(), well);
    }
    if let Some(field) = plate_field {
        metadata.insert("ome_zarr.plate_field".to_string(), field);
    }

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

/// Validate and normalize a Zarr store key (strips optional leading `/`, rejects traversal,
/// backslashes, NUL bytes, and empty segments).
fn normalize_store_key(key: &str) -> Result<String, CodecError> {
    let rel = key.strip_prefix('/').unwrap_or(key);
    if rel.is_empty() || rel.contains('\\') || rel.contains('\0') {
        return Err(CodecError::Zarr(format!(
            "PATH_ESCAPE: Invalid OME-Zarr store key: {key:?}"
        )));
    }
    let mut segments = Vec::new();
    for seg in rel.split('/') {
        if seg.is_empty() || seg == "." || seg == ".." {
            return Err(CodecError::Zarr(format!(
                "PATH_ESCAPE: Invalid OME-Zarr store key segment: {key:?}"
            )));
        }
        let mut comps = std::path::Path::new(seg).components();
        match (comps.next(), comps.next()) {
            (Some(std::path::Component::Normal(_)), None) => segments.push(seg),
            _ => {
                return Err(CodecError::Zarr(format!(
                    "PATH_ESCAPE: Invalid OME-Zarr store key component: {key:?}"
                )));
            }
        }
    }
    Ok(segments.join("/"))
}

fn codec_err_to_storage_err(err: CodecError) -> zarrs_storage::StorageError {
    match err {
        CodecError::Io(io_err) => io_err.into(),
        other => zarrs_storage::StorageError::Other(other.to_string()),
    }
}

/// Byte-level key-value store abstraction for OME-Zarr v0.4/v0.5 reading with byte-range support.
///
/// Works identically on native platforms and `wasm32-unknown-unknown`.
pub trait ZarrByteStore: Send + Sync {
    /// Read the complete object at `key`, or `Ok(None)` if the key does not exist.
    fn get_bytes(&self, key: &str) -> Result<Option<Vec<u8>>, CodecError>;

    /// Read the byte range `[start, start + len)` from `key`, or `Ok(None)` if missing.
    ///
    /// Returns `Err(CodecError::OutOfBounds)` if `start + len` exceeds the object length.
    fn get_byte_range(
        &self,
        key: &str,
        start: u64,
        len: u64,
    ) -> Result<Option<Vec<u8>>, CodecError>;

    /// Return the total byte size of `key`, or `Ok(None)` if missing.
    fn byte_len(&self, key: &str) -> Result<Option<u64>, CodecError> {
        Ok(self.get_bytes(key)?.map(|b| b.len() as u64))
    }

    /// Read the last `len` bytes of `key` (used for Zarr v3 `sharding_indexed` tail indices).
    fn get_suffix(&self, key: &str, len: u64) -> Result<Option<Vec<u8>>, CodecError> {
        let Some(total) = self.byte_len(key)? else {
            return Ok(None);
        };
        if len > total {
            return Err(CodecError::OutOfBounds);
        }
        self.get_byte_range(key, total - len, len)
    }
}

impl<S: ZarrByteStore + ?Sized> ZarrByteStore for Arc<S> {
    fn get_bytes(&self, key: &str) -> Result<Option<Vec<u8>>, CodecError> {
        (**self).get_bytes(key)
    }

    fn get_byte_range(
        &self,
        key: &str,
        start: u64,
        len: u64,
    ) -> Result<Option<Vec<u8>>, CodecError> {
        (**self).get_byte_range(key, start, len)
    }

    fn byte_len(&self, key: &str) -> Result<Option<u64>, CodecError> {
        (**self).byte_len(key)
    }

    fn get_suffix(&self, key: &str, len: u64) -> Result<Option<Vec<u8>>, CodecError> {
        (**self).get_suffix(key, len)
    }
}

fn zarr_byte_store_get_partial_many<'a, S: ZarrByteStore + ?Sized>(
    store: &'a S,
    key: &StoreKey,
    byte_ranges: zarrs_storage::byte_range::ByteRangeIterator<'a>,
) -> Result<zarrs_storage::MaybeBytesIterator<'a>, zarrs_storage::StorageError> {
    use zarrs_storage::byte_range::ByteRange;

    let key_str = key.as_str();
    let ranges: Vec<ByteRange> = byte_ranges.collect();
    if ranges.is_empty() {
        let exists = store.byte_len(key_str).map_err(codec_err_to_storage_err)?;
        return if exists.is_some() {
            Ok(Some(Box::new(std::iter::empty())))
        } else {
            Ok(None)
        };
    }

    let mut results: Vec<Result<zarrs_storage::Bytes, zarrs_storage::StorageError>> =
        Vec::with_capacity(ranges.len());
    for range in ranges {
        let fetched = match range {
            ByteRange::FromStart(0, None) => {
                store.get_bytes(key_str).map_err(codec_err_to_storage_err)?
            }
            ByteRange::FromStart(offset, None) => {
                let Some(total) = store.byte_len(key_str).map_err(codec_err_to_storage_err)? else {
                    return Ok(None);
                };
                if offset > total {
                    return Err(zarrs_storage::byte_range::InvalidByteRangeError::new(
                        range, total,
                    )
                    .into());
                }
                store
                    .get_byte_range(key_str, offset, total - offset)
                    .map_err(codec_err_to_storage_err)?
            }
            ByteRange::FromStart(offset, Some(len)) => store
                .get_byte_range(key_str, offset, len)
                .map_err(codec_err_to_storage_err)?,
            ByteRange::Suffix(len) => store
                .get_suffix(key_str, len)
                .map_err(codec_err_to_storage_err)?,
        };
        let Some(bytes) = fetched else {
            return Ok(None);
        };
        results.push(Ok(bytes.into()));
    }
    Ok(Some(Box::new(results.into_iter())))
}

/// Adapter bridging any [`ZarrByteStore`] into `zarrs_storage::ReadableStorageTraits`.
pub struct ZarrByteStoreAdapter<S: ZarrByteStore + 'static> {
    inner: Arc<S>,
}

impl<S: ZarrByteStore + 'static> ZarrByteStoreAdapter<S> {
    pub fn new(inner: Arc<S>) -> Self {
        Self { inner }
    }

    pub fn inner(&self) -> &Arc<S> {
        &self.inner
    }
}

impl<S: ZarrByteStore + 'static> ReadableStorageTraits for ZarrByteStoreAdapter<S> {
    fn get(
        &self,
        key: &StoreKey,
    ) -> Result<zarrs_storage::MaybeBytes, zarrs_storage::StorageError> {
        self.inner
            .get_bytes(key.as_str())
            .map(|opt| opt.map(Into::into))
            .map_err(codec_err_to_storage_err)
    }

    fn get_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        byte_ranges: zarrs_storage::byte_range::ByteRangeIterator<'a>,
    ) -> Result<zarrs_storage::MaybeBytesIterator<'a>, zarrs_storage::StorageError> {
        zarr_byte_store_get_partial_many(self.inner.as_ref(), key, byte_ranges)
    }

    fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, zarrs_storage::StorageError> {
        self.inner
            .byte_len(key.as_str())
            .map_err(codec_err_to_storage_err)
    }

    fn supports_get_partial(&self) -> bool {
        true
    }
}

/// In-memory [`ZarrByteStore`] suitable for `wasm32-unknown-unknown` and deterministic tests.
#[derive(Debug, Default)]
pub struct InMemoryZarrStore {
    entries: RwLock<BTreeMap<String, Vec<u8>>>,
}

impl InMemoryZarrStore {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn from_entries(
        entries: impl IntoIterator<Item = (String, Vec<u8>)>,
    ) -> Result<Self, CodecError> {
        let mut map = BTreeMap::new();
        for (key, value) in entries {
            let norm = normalize_store_key(&key)?;
            map.insert(norm, value);
        }
        Ok(Self {
            entries: RwLock::new(map),
        })
    }

    pub fn insert(&self, key: impl AsRef<str>, bytes: Vec<u8>) -> Result<(), CodecError> {
        let norm = normalize_store_key(key.as_ref())?;
        let mut guard = self
            .entries
            .write()
            .map_err(|_| CodecError::Zarr("InMemoryZarrStore lock poisoned".to_string()))?;
        guard.insert(norm, bytes);
        Ok(())
    }

    pub fn remove(&self, key: &str) -> Result<Option<Vec<u8>>, CodecError> {
        let norm = normalize_store_key(key)?;
        let mut guard = self
            .entries
            .write()
            .map_err(|_| CodecError::Zarr("InMemoryZarrStore lock poisoned".to_string()))?;
        Ok(guard.remove(&norm))
    }

    pub fn len(&self) -> usize {
        self.entries.read().map(|g| g.len()).unwrap_or(0)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl ZarrByteStore for InMemoryZarrStore {
    fn get_bytes(&self, key: &str) -> Result<Option<Vec<u8>>, CodecError> {
        let norm = normalize_store_key(key)?;
        let guard = self
            .entries
            .read()
            .map_err(|_| CodecError::Zarr("InMemoryZarrStore lock poisoned".to_string()))?;
        let Some(data) = guard.get(&norm) else {
            return Ok(None);
        };
        if data.len() > MAX_DECODED_IMAGE_BYTES {
            return Err(CodecError::Zarr(
                "OME-Zarr store entry exceeds 512 MiB read limit".to_string(),
            ));
        }
        Ok(Some(data.clone()))
    }

    fn get_byte_range(
        &self,
        key: &str,
        start: u64,
        len: u64,
    ) -> Result<Option<Vec<u8>>, CodecError> {
        let norm = normalize_store_key(key)?;
        if len > MAX_DECODED_IMAGE_BYTES as u64 {
            return Err(CodecError::Zarr(
                "OME-Zarr store entry exceeds 512 MiB read limit".to_string(),
            ));
        }
        let guard = self
            .entries
            .read()
            .map_err(|_| CodecError::Zarr("InMemoryZarrStore lock poisoned".to_string()))?;
        let Some(data) = guard.get(&norm) else {
            return Ok(None);
        };
        let end = start.checked_add(len).ok_or(CodecError::OutOfBounds)?;
        if end > data.len() as u64 {
            return Err(CodecError::OutOfBounds);
        }
        let start_usize = usize::try_from(start).map_err(|_| CodecError::OutOfBounds)?;
        let end_usize = usize::try_from(end).map_err(|_| CodecError::OutOfBounds)?;
        Ok(Some(data[start_usize..end_usize].to_vec()))
    }

    fn byte_len(&self, key: &str) -> Result<Option<u64>, CodecError> {
        let norm = normalize_store_key(key)?;
        let guard = self
            .entries
            .read()
            .map_err(|_| CodecError::Zarr("InMemoryZarrStore lock poisoned".to_string()))?;
        Ok(guard.get(&norm).map(|v| v.len() as u64))
    }

    fn get_suffix(&self, key: &str, len: u64) -> Result<Option<Vec<u8>>, CodecError> {
        let norm = normalize_store_key(key)?;
        if len > MAX_DECODED_IMAGE_BYTES as u64 {
            return Err(CodecError::Zarr(
                "OME-Zarr store entry exceeds 512 MiB read limit".to_string(),
            ));
        }
        let guard = self
            .entries
            .read()
            .map_err(|_| CodecError::Zarr("InMemoryZarrStore lock poisoned".to_string()))?;
        let Some(data) = guard.get(&norm) else {
            return Ok(None);
        };
        let total = data.len() as u64;
        if len > total {
            return Err(CodecError::OutOfBounds);
        }
        let start = usize::try_from(total - len).map_err(|_| CodecError::OutOfBounds)?;
        Ok(Some(data[start..].to_vec()))
    }
}

impl ReadableStorageTraits for InMemoryZarrStore {
    fn get(
        &self,
        key: &StoreKey,
    ) -> Result<zarrs_storage::MaybeBytes, zarrs_storage::StorageError> {
        self.get_bytes(key.as_str())
            .map(|opt| opt.map(Into::into))
            .map_err(codec_err_to_storage_err)
    }

    fn get_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        byte_ranges: zarrs_storage::byte_range::ByteRangeIterator<'a>,
    ) -> Result<zarrs_storage::MaybeBytesIterator<'a>, zarrs_storage::StorageError> {
        zarr_byte_store_get_partial_many(self, key, byte_ranges)
    }

    fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, zarrs_storage::StorageError> {
        self.byte_len(key.as_str())
            .map_err(codec_err_to_storage_err)
    }

    fn supports_get_partial(&self) -> bool {
        true
    }
}

/// Read-only filesystem [`ZarrByteStore`] confined strictly inside a canonicalized OME-Zarr root.
///
/// Rejects any symlink component (directory or leaf, including broken symlinks), any path
/// escaping `root_canon`, and any non-regular file (FIFOs, devices, sockets) using
/// `symlink_metadata` + canonical containment + `O_NOFOLLOW | O_NONBLOCK`.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, Clone)]
pub struct LocalFsZarrStore {
    root_canon: std::path::PathBuf,
}

#[cfg(not(target_arch = "wasm32"))]
impl LocalFsZarrStore {
    pub fn new(root: &std::path::Path) -> Result<Self, CodecError> {
        let root_canon = std::fs::canonicalize(root)?;
        if !root_canon.is_dir() {
            return Err(CodecError::Zarr(format!(
                "OME-Zarr store root is not a directory: {}",
                root.display()
            )));
        }
        Ok(Self { root_canon })
    }

    pub fn root(&self) -> &std::path::Path {
        &self.root_canon
    }

    fn resolve_key_file(&self, raw: &str) -> Result<Option<(std::fs::File, u64)>, CodecError> {
        let rel = normalize_store_key(raw)?;

        let mut cur = self.root_canon.clone();
        for seg in rel.split('/') {
            cur.push(seg);
            match std::fs::symlink_metadata(&cur) {
                Ok(meta) => {
                    if meta.file_type().is_symlink() {
                        return Err(CodecError::Zarr(format!(
                            "SYMLINK_REFUSED: OME-Zarr store entry is a symlink: {raw}"
                        )));
                    }
                }
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                    return Ok(None);
                }
                Err(err) => return Err(CodecError::Io(err)),
            }
        }

        let canon = match std::fs::canonicalize(&cur) {
            Ok(p) => p,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(err) => return Err(CodecError::Io(err)),
        };
        if !canon.starts_with(&self.root_canon) {
            return Err(CodecError::Zarr(format!(
                "PATH_ESCAPE: OME-Zarr store entry escapes root: {raw}"
            )));
        }

        match crate::ome::open_regular_file_no_follow(&cur) {
            Ok(opened) => Ok(Some(opened)),
            Err(CodecError::Io(err)) if err.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(err) => Err(CodecError::Zarr(format!("NON_REGULAR_FILE: {err}"))),
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl ZarrByteStore for LocalFsZarrStore {
    fn get_bytes(&self, key: &str) -> Result<Option<Vec<u8>>, CodecError> {
        use std::io::Read;

        let Some((mut file, file_len)) = self.resolve_key_file(key)? else {
            return Ok(None);
        };
        if file_len > MAX_DECODED_IMAGE_BYTES as u64 {
            return Err(CodecError::Zarr(
                "OME-Zarr store entry exceeds 512 MiB read limit".to_string(),
            ));
        }
        let len = usize::try_from(file_len).map_err(|_| CodecError::OutOfBounds)?;
        let mut buf = vec![0u8; len];
        if len > 0 {
            file.read_exact(&mut buf)?;
        }
        Ok(Some(buf))
    }

    fn get_byte_range(
        &self,
        key: &str,
        start: u64,
        len: u64,
    ) -> Result<Option<Vec<u8>>, CodecError> {
        use std::io::{Read, Seek, SeekFrom};

        let Some((mut file, file_len)) = self.resolve_key_file(key)? else {
            return Ok(None);
        };
        let end = start.checked_add(len).ok_or(CodecError::OutOfBounds)?;
        if end > file_len {
            return Err(CodecError::OutOfBounds);
        }
        if len > MAX_DECODED_IMAGE_BYTES as u64 {
            return Err(CodecError::Zarr(
                "OME-Zarr store entry exceeds 512 MiB read limit".to_string(),
            ));
        }
        let len_usize = usize::try_from(len).map_err(|_| CodecError::OutOfBounds)?;
        let mut buf = vec![0u8; len_usize];
        if len_usize > 0 {
            file.seek(SeekFrom::Start(start))?;
            file.read_exact(&mut buf)?;
        }
        Ok(Some(buf))
    }

    fn byte_len(&self, key: &str) -> Result<Option<u64>, CodecError> {
        Ok(self.resolve_key_file(key)?.map(|(_, len)| len))
    }

    fn get_suffix(&self, key: &str, len: u64) -> Result<Option<Vec<u8>>, CodecError> {
        use std::io::{Read, Seek, SeekFrom};

        let Some((mut file, file_len)) = self.resolve_key_file(key)? else {
            return Ok(None);
        };
        if len > file_len {
            return Err(CodecError::OutOfBounds);
        }
        if len > MAX_DECODED_IMAGE_BYTES as u64 {
            return Err(CodecError::Zarr(
                "OME-Zarr store entry exceeds 512 MiB read limit".to_string(),
            ));
        }
        let len_usize = usize::try_from(len).map_err(|_| CodecError::OutOfBounds)?;
        let mut buf = vec![0u8; len_usize];
        if len_usize > 0 {
            file.seek(SeekFrom::Start(file_len - len))?;
            file.read_exact(&mut buf)?;
        }
        Ok(Some(buf))
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl ReadableStorageTraits for LocalFsZarrStore {
    fn get(
        &self,
        key: &StoreKey,
    ) -> Result<zarrs_storage::MaybeBytes, zarrs_storage::StorageError> {
        self.get_bytes(key.as_str())
            .map(|opt| opt.map(Into::into))
            .map_err(codec_err_to_storage_err)
    }

    fn get_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        byte_ranges: zarrs_storage::byte_range::ByteRangeIterator<'a>,
    ) -> Result<zarrs_storage::MaybeBytesIterator<'a>, zarrs_storage::StorageError> {
        use std::io::{Read, Seek, SeekFrom};
        use zarrs_storage::byte_range::{ByteRange, InvalidByteRangeError};

        let Some((mut file, file_len)) = self
            .resolve_key_file(key.as_str())
            .map_err(codec_err_to_storage_err)?
        else {
            return Ok(None);
        };
        let mut results: Vec<Result<zarrs_storage::Bytes, zarrs_storage::StorageError>> =
            Vec::new();
        for range in byte_ranges {
            let (start, len_u64) = match range {
                ByteRange::FromStart(offset, None) => {
                    if offset > file_len {
                        return Err(InvalidByteRangeError::new(range, file_len).into());
                    }
                    (offset, file_len - offset)
                }
                ByteRange::FromStart(offset, Some(len)) => {
                    let Some(end) = offset.checked_add(len) else {
                        return Err(InvalidByteRangeError::new(range, file_len).into());
                    };
                    if end > file_len {
                        return Err(InvalidByteRangeError::new(range, file_len).into());
                    }
                    (offset, len)
                }
                ByteRange::Suffix(len) => {
                    if len > file_len {
                        return Err(InvalidByteRangeError::new(range, file_len).into());
                    }
                    (file_len - len, len)
                }
            };
            if len_u64 > MAX_DECODED_IMAGE_BYTES as u64 {
                return Err(zarrs_storage::StorageError::Other(
                    "OME-Zarr store entry exceeds 512 MiB read limit".to_string(),
                ));
            }
            let len = usize::try_from(len_u64)
                .map_err(|_| zarrs_storage::StorageError::Other("Read length overflow".into()))?;
            let mut buf = vec![0u8; len];
            if len > 0 {
                file.seek(SeekFrom::Start(start))?;
                file.read_exact(&mut buf)?;
            }
            results.push(Ok(buf.into()));
        }
        Ok(Some(Box::new(results.into_iter())))
    }

    fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, zarrs_storage::StorageError> {
        self.byte_len(key.as_str())
            .map_err(codec_err_to_storage_err)
    }

    fn supports_get_partial(&self) -> bool {
        true
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum LruCacheKey {
    Full(String),
    Range { key: String, start: u64, len: u64 },
    Suffix { key: String, len: u64 },
}

const MAX_SIZE_CACHE_ENTRIES: usize = 4096;

struct LruCacheState {
    max_bytes: usize,
    current_bytes: usize,
    tick: u64,
    entries: HashMap<LruCacheKey, (Vec<u8>, u64)>,
    order: BTreeMap<u64, LruCacheKey>,
    sizes: HashMap<String, u64>,
    hits: u64,
    misses: u64,
    evictions: u64,
}

impl LruCacheState {
    fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            current_bytes: 0,
            tick: 0,
            entries: HashMap::new(),
            order: BTreeMap::new(),
            sizes: HashMap::new(),
            hits: 0,
            misses: 0,
            evictions: 0,
        }
    }

    fn next_tick(&mut self) -> u64 {
        self.tick = self.tick.wrapping_add(1);
        self.tick
    }

    fn get_hit(&mut self, key: &LruCacheKey) -> Option<Vec<u8>> {
        let old_tick = self.entries.get(key)?.1;
        let new_tick = self.next_tick();
        self.order.remove(&old_tick);
        self.order.insert(new_tick, key.clone());
        let entry = self.entries.get_mut(key)?;
        entry.1 = new_tick;
        self.hits = self.hits.saturating_add(1);
        Some(entry.0.clone())
    }

    fn get_range_from_full(
        &mut self,
        norm_key: &str,
        start: u64,
        len: u64,
    ) -> Result<Option<Vec<u8>>, CodecError> {
        let full_key = LruCacheKey::Full(norm_key.to_string());
        let Some(old_tick) = self.entries.get(&full_key).map(|(_, t)| *t) else {
            return Ok(None);
        };
        let end = start.checked_add(len).ok_or(CodecError::OutOfBounds)?;
        let (start_usize, end_usize) = {
            let Some((data, _)) = self.entries.get(&full_key) else {
                return Ok(None);
            };
            if end > data.len() as u64 {
                return Err(CodecError::OutOfBounds);
            }
            (
                usize::try_from(start).map_err(|_| CodecError::OutOfBounds)?,
                usize::try_from(end).map_err(|_| CodecError::OutOfBounds)?,
            )
        };
        let new_tick = self.next_tick();
        self.order.remove(&old_tick);
        self.order.insert(new_tick, full_key.clone());
        if let Some((data, tick)) = self.entries.get_mut(&full_key) {
            *tick = new_tick;
            self.hits = self.hits.saturating_add(1);
            return Ok(Some(data[start_usize..end_usize].to_vec()));
        }
        Ok(None)
    }

    fn get_suffix_from_full(
        &mut self,
        norm_key: &str,
        len: u64,
    ) -> Result<Option<Vec<u8>>, CodecError> {
        let full_key = LruCacheKey::Full(norm_key.to_string());
        let Some(old_tick) = self.entries.get(&full_key).map(|(_, t)| *t) else {
            return Ok(None);
        };
        let start_usize = {
            let Some((data, _)) = self.entries.get(&full_key) else {
                return Ok(None);
            };
            let total = data.len() as u64;
            if len > total {
                return Err(CodecError::OutOfBounds);
            }
            usize::try_from(total - len).map_err(|_| CodecError::OutOfBounds)?
        };
        let new_tick = self.next_tick();
        self.order.remove(&old_tick);
        self.order.insert(new_tick, full_key.clone());
        if let Some((data, tick)) = self.entries.get_mut(&full_key) {
            *tick = new_tick;
            self.hits = self.hits.saturating_add(1);
            return Ok(Some(data[start_usize..].to_vec()));
        }
        Ok(None)
    }

    fn insert(&mut self, key: LruCacheKey, value: Vec<u8>) {
        let value_len = value.len();
        // Never cache an entry that individually exceeds the strict RAM budget.
        if value_len > self.max_bytes {
            return;
        }
        if let Some((old_val, old_tick)) = self.entries.remove(&key) {
            self.order.remove(&old_tick);
            self.current_bytes = self.current_bytes.saturating_sub(old_val.len());
        }
        while self.current_bytes.saturating_add(value_len) > self.max_bytes {
            let Some((&oldest_tick, _)) = self.order.iter().next() else {
                break;
            };
            if let Some(evicted_key) = self.order.remove(&oldest_tick) {
                if let Some((evicted_val, _)) = self.entries.remove(&evicted_key) {
                    self.current_bytes = self.current_bytes.saturating_sub(evicted_val.len());
                    self.evictions = self.evictions.saturating_add(1);
                }
            }
        }
        if self.current_bytes.saturating_add(value_len) <= self.max_bytes {
            let tick = self.next_tick();
            self.current_bytes = self.current_bytes.saturating_add(value_len);
            self.entries.insert(key.clone(), (value, tick));
            self.order.insert(tick, key);
        }
    }

    fn record_size(&mut self, norm_key: String, size: u64) {
        if self.sizes.len() >= MAX_SIZE_CACHE_ENTRIES && !self.sizes.contains_key(&norm_key) {
            self.sizes.clear();
        }
        self.sizes.insert(norm_key, size);
    }
}

/// Bounded-RAM LRU caching wrapper around any [`ZarrByteStore`].
///
/// Guarantees that total cached chunk bytes never exceed `max_bytes`, enabling bounded-memory
/// streaming over multi-gigabyte OME-Zarr volumes on native and `wasm32` targets.
pub struct LruCachedZarrStore<S: ZarrByteStore> {
    inner: S,
    cache: Mutex<LruCacheState>,
}

impl<S: ZarrByteStore> LruCachedZarrStore<S> {
    /// Wrap `inner` with a strict `max_bytes` payload byte budget.
    pub fn new(inner: S, max_bytes: usize) -> Self {
        Self {
            inner,
            cache: Mutex::new(LruCacheState::new(max_bytes)),
        }
    }

    pub fn inner(&self) -> &S {
        &self.inner
    }

    pub fn max_bytes(&self) -> usize {
        self.cache.lock().map(|g| g.max_bytes).unwrap_or(0)
    }

    pub fn cached_bytes(&self) -> usize {
        self.cache.lock().map(|g| g.current_bytes).unwrap_or(0)
    }

    pub fn entry_count(&self) -> usize {
        self.cache.lock().map(|g| g.entries.len()).unwrap_or(0)
    }

    pub fn hits(&self) -> u64 {
        self.cache.lock().map(|g| g.hits).unwrap_or(0)
    }

    pub fn misses(&self) -> u64 {
        self.cache.lock().map(|g| g.misses).unwrap_or(0)
    }

    pub fn evictions(&self) -> u64 {
        self.cache.lock().map(|g| g.evictions).unwrap_or(0)
    }

    pub fn clear(&self) {
        if let Ok(mut guard) = self.cache.lock() {
            guard.entries.clear();
            guard.order.clear();
            guard.sizes.clear();
            guard.current_bytes = 0;
        }
    }
}

impl<S: ZarrByteStore> ZarrByteStore for LruCachedZarrStore<S> {
    fn get_bytes(&self, key: &str) -> Result<Option<Vec<u8>>, CodecError> {
        let norm = normalize_store_key(key)?;
        let cache_key = LruCacheKey::Full(norm.clone());
        {
            let mut guard = self
                .cache
                .lock()
                .map_err(|_| CodecError::Zarr("LruCachedZarrStore lock poisoned".to_string()))?;
            if let Some(hit) = guard.get_hit(&cache_key) {
                return Ok(Some(hit));
            }
            guard.misses = guard.misses.saturating_add(1);
        }

        let fetched = self.inner.get_bytes(&norm)?;
        if let Some(bytes) = fetched {
            let mut guard = self
                .cache
                .lock()
                .map_err(|_| CodecError::Zarr("LruCachedZarrStore lock poisoned".to_string()))?;
            guard.record_size(norm, bytes.len() as u64);
            guard.insert(cache_key, bytes.clone());
            Ok(Some(bytes))
        } else {
            Ok(None)
        }
    }

    fn get_byte_range(
        &self,
        key: &str,
        start: u64,
        len: u64,
    ) -> Result<Option<Vec<u8>>, CodecError> {
        let norm = normalize_store_key(key)?;
        let range_key = LruCacheKey::Range {
            key: norm.clone(),
            start,
            len,
        };
        {
            let mut guard = self
                .cache
                .lock()
                .map_err(|_| CodecError::Zarr("LruCachedZarrStore lock poisoned".to_string()))?;
            if let Some(sliced) = guard.get_range_from_full(&norm, start, len)? {
                return Ok(Some(sliced));
            }
            if let Some(hit) = guard.get_hit(&range_key) {
                return Ok(Some(hit));
            }
            guard.misses = guard.misses.saturating_add(1);
        }

        let fetched = self.inner.get_byte_range(&norm, start, len)?;
        if let Some(bytes) = fetched {
            let mut guard = self
                .cache
                .lock()
                .map_err(|_| CodecError::Zarr("LruCachedZarrStore lock poisoned".to_string()))?;
            guard.insert(range_key, bytes.clone());
            Ok(Some(bytes))
        } else {
            Ok(None)
        }
    }

    fn byte_len(&self, key: &str) -> Result<Option<u64>, CodecError> {
        let norm = normalize_store_key(key)?;
        {
            let guard = self
                .cache
                .lock()
                .map_err(|_| CodecError::Zarr("LruCachedZarrStore lock poisoned".to_string()))?;
            if let Some(&sz) = guard.sizes.get(&norm) {
                return Ok(Some(sz));
            }
            if let Some((data, _)) = guard.entries.get(&LruCacheKey::Full(norm.clone())) {
                return Ok(Some(data.len() as u64));
            }
        }
        let fetched = self.inner.byte_len(&norm)?;
        if let Some(sz) = fetched {
            let mut guard = self
                .cache
                .lock()
                .map_err(|_| CodecError::Zarr("LruCachedZarrStore lock poisoned".to_string()))?;
            guard.record_size(norm, sz);
        }
        Ok(fetched)
    }

    fn get_suffix(&self, key: &str, len: u64) -> Result<Option<Vec<u8>>, CodecError> {
        let norm = normalize_store_key(key)?;
        let suffix_key = LruCacheKey::Suffix {
            key: norm.clone(),
            len,
        };
        {
            let mut guard = self
                .cache
                .lock()
                .map_err(|_| CodecError::Zarr("LruCachedZarrStore lock poisoned".to_string()))?;
            if let Some(sliced) = guard.get_suffix_from_full(&norm, len)? {
                return Ok(Some(sliced));
            }
            if let Some(hit) = guard.get_hit(&suffix_key) {
                return Ok(Some(hit));
            }
            guard.misses = guard.misses.saturating_add(1);
        }

        let fetched = self.inner.get_suffix(&norm, len)?;
        if let Some(bytes) = fetched {
            let mut guard = self
                .cache
                .lock()
                .map_err(|_| CodecError::Zarr("LruCachedZarrStore lock poisoned".to_string()))?;
            guard.insert(suffix_key, bytes.clone());
            Ok(Some(bytes))
        } else {
            Ok(None)
        }
    }
}

impl<S: ZarrByteStore + 'static> ReadableStorageTraits for LruCachedZarrStore<S> {
    fn get(
        &self,
        key: &StoreKey,
    ) -> Result<zarrs_storage::MaybeBytes, zarrs_storage::StorageError> {
        self.get_bytes(key.as_str())
            .map(|opt| opt.map(Into::into))
            .map_err(codec_err_to_storage_err)
    }

    fn get_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        byte_ranges: zarrs_storage::byte_range::ByteRangeIterator<'a>,
    ) -> Result<zarrs_storage::MaybeBytesIterator<'a>, zarrs_storage::StorageError> {
        zarr_byte_store_get_partial_many(self, key, byte_ranges)
    }

    fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, zarrs_storage::StorageError> {
        self.byte_len(key.as_str())
            .map_err(codec_err_to_storage_err)
    }

    fn supports_get_partial(&self) -> bool {
        true
    }
}

// ============================================================================
// Network Access Policy & Native HTTP/S3 Range-Request Zarr Store
// ============================================================================

/// Security policy governing opt-in remote HTTP(S)/S3 OME-Zarr streaming.
///
/// Defaults to fail-closed Air-Gapped mode (`airgapped: true`, empty `allowed_hosts`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NetworkAccessPolicy {
    /// When `true`, ALL remote requests are hard-refused before opening any socket.
    pub airgapped: bool,
    /// Allowlisted hosts (case-insensitive hostname, `host:port`, `*.domain.tld`, or `"*"`).
    /// An empty list denies all hosts even when `airgapped == false`.
    pub allowed_hosts: Vec<String>,
}

impl Default for NetworkAccessPolicy {
    fn default() -> Self {
        Self::airgapped()
    }
}

impl NetworkAccessPolicy {
    /// Fail-closed Air-Gapped policy refusing every remote request.
    pub fn airgapped() -> Self {
        Self {
            airgapped: true,
            allowed_hosts: Vec::new(),
        }
    }

    /// Opt-in policy permitting only explicitly allowlisted hosts.
    pub fn allow_hosts<I, S>(hosts: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self {
            airgapped: false,
            allowed_hosts: hosts.into_iter().map(Into::into).collect(),
        }
    }

    /// Validate that `host` (and optional `port`) is authorized under this policy.
    pub fn check_host(&self, host: &str, port: Option<u16>) -> Result<(), CodecError> {
        if self.airgapped {
            return Err(CodecError::Zarr(
                "AIRGAPPED_MODE_BLOCKED: Remote OME-Zarr HTTP/S3 streaming is strictly refused under Air-Gapped policy"
                    .to_string(),
            ));
        }
        let norm_host = host
            .trim()
            .trim_start_matches('[')
            .trim_end_matches(']')
            .to_ascii_lowercase();
        let host_with_port = port.map(|p| format!("{norm_host}:{p}"));

        let allowed = self.allowed_hosts.iter().any(|pattern| {
            let pat = pattern
                .trim()
                .trim_start_matches('[')
                .trim_end_matches(']')
                .to_ascii_lowercase();
            if pat.is_empty() {
                return false;
            }
            if pat == "*" || pat == norm_host {
                return true;
            }
            if let Some(hp) = &host_with_port {
                if pat == *hp {
                    return true;
                }
            }
            if let Some(suffix) = pat.strip_prefix("*.") {
                return norm_host.len() > suffix.len() + 1
                    && norm_host.ends_with(suffix)
                    && norm_host.as_bytes()[norm_host.len() - suffix.len() - 1] == b'.';
            }
            false
        });

        if !allowed {
            return Err(CodecError::Zarr(format!(
                "HOST_NOT_ALLOWED: Remote OME-Zarr host '{host}' is not permitted by NetworkAccessPolicy"
            )));
        }
        Ok(())
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HttpScheme {
    Http,
    Https,
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, Clone, PartialEq, Eq)]
struct ParsedHttpUrl {
    scheme: HttpScheme,
    host: String,
    port: u16,
    base_path: String,
}

#[cfg(not(target_arch = "wasm32"))]
impl ParsedHttpUrl {
    fn parse(raw: &str) -> Result<Self, CodecError> {
        let trimmed = raw.trim();
        if trimmed.is_empty()
            || trimmed.contains('\r')
            || trimmed.contains('\n')
            || trimmed.contains('\0')
        {
            return Err(CodecError::Zarr(format!(
                "Invalid remote OME-Zarr URL: {raw:?}"
            )));
        }

        // Translate `s3://bucket/prefix` into virtual-hosted-style HTTPS URL.
        if let Some(rest) = trimmed.strip_prefix("s3://") {
            let (bucket, prefix) = match rest.split_once('/') {
                Some((b, p)) => (b, p.trim_matches('/')),
                None => (rest, ""),
            };
            if bucket.is_empty()
                || !bucket
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'.')
            {
                return Err(CodecError::Zarr(format!(
                    "Invalid S3 bucket in URL: {raw:?}"
                )));
            }
            let base_path = if prefix.is_empty() {
                String::new()
            } else {
                format!("/{prefix}")
            };
            return Ok(Self {
                scheme: HttpScheme::Https,
                host: format!("{bucket}.s3.amazonaws.com"),
                port: 443,
                base_path,
            });
        }

        let (scheme, rest, default_port) = if let Some(r) = trimmed.strip_prefix("http://") {
            (HttpScheme::Http, r, 80u16)
        } else if let Some(r) = trimmed.strip_prefix("https://") {
            (HttpScheme::Https, r, 443u16)
        } else {
            return Err(CodecError::Zarr(format!(
                "Unsupported remote OME-Zarr URL scheme (expected http://, https://, or s3://): {raw:?}"
            )));
        };

        let (authority, path_part) = match rest.split_once('/') {
            Some((auth, p)) => (auth, format!("/{}", p.trim_end_matches('/'))),
            None => (rest, String::new()),
        };
        if authority.is_empty() || authority.contains('@') {
            return Err(CodecError::Zarr(format!(
                "Invalid authority in remote OME-Zarr URL: {raw:?}"
            )));
        }

        let (host, port) = if let Some(after_bracket) = authority.strip_prefix('[') {
            let (ipv6, tail) = after_bracket
                .split_once(']')
                .ok_or_else(|| CodecError::Zarr(format!("Malformed IPv6 host in URL: {raw:?}")))?;
            let port = if let Some(p_str) = tail.strip_prefix(':') {
                p_str
                    .parse::<u16>()
                    .map_err(|_| CodecError::Zarr(format!("Invalid port in URL: {raw:?}")))?
            } else if tail.is_empty() {
                default_port
            } else {
                return Err(CodecError::Zarr(format!(
                    "Malformed IPv6 authority in URL: {raw:?}"
                )));
            };
            (ipv6.to_string(), port)
        } else if let Some((h, p_str)) = authority.rsplit_once(':') {
            let port = p_str
                .parse::<u16>()
                .map_err(|_| CodecError::Zarr(format!("Invalid port in URL: {raw:?}")))?;
            (h.to_string(), port)
        } else {
            (authority.to_string(), default_port)
        };

        if host.is_empty() || host.chars().any(char::is_whitespace) {
            return Err(CodecError::Zarr(format!(
                "Invalid host in remote OME-Zarr URL: {raw:?}"
            )));
        }

        let base_path = if path_part == "/" {
            String::new()
        } else {
            path_part
        };

        Ok(Self {
            scheme,
            host,
            port,
            base_path,
        })
    }

    fn host_header(&self) -> String {
        let is_default = matches!(
            (self.scheme, self.port),
            (HttpScheme::Http, 80) | (HttpScheme::Https, 443)
        );
        let host_fmt = if self.host.contains(':') {
            format!("[{}]", self.host)
        } else {
            self.host.clone()
        };
        if is_default {
            host_fmt
        } else {
            format!("{host_fmt}:{}", self.port)
        }
    }

    fn path_for_key(&self, norm_key: &str) -> String {
        if self.base_path.is_empty() {
            format!("/{norm_key}")
        } else {
            format!("{}/{norm_key}", self.base_path.trim_end_matches('/'))
        }
    }

    fn full_url_for_path(&self, req_path: &str) -> String {
        let scheme_str = match self.scheme {
            HttpScheme::Http => "http",
            HttpScheme::Https => "https",
        };
        format!("{scheme_str}://{}{req_path}", self.host_header())
    }

    fn resolve_redirect(&self, location: &str) -> Result<(Self, String), CodecError> {
        let loc = location.trim();
        if loc.starts_with("http://") || loc.starts_with("https://") {
            let parsed = Self::parse(loc)?;
            let req_path = if parsed.base_path.is_empty() {
                "/".to_string()
            } else {
                parsed.base_path.clone()
            };
            Ok((
                Self {
                    scheme: parsed.scheme,
                    host: parsed.host,
                    port: parsed.port,
                    base_path: String::new(),
                },
                req_path,
            ))
        } else if loc.starts_with('/') {
            Ok((self.clone(), loc.to_string()))
        } else {
            Err(CodecError::Zarr(format!(
                "Unsupported HTTP redirect location: {location:?}"
            )))
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
const MAX_HTTP_HEADER_BYTES: usize = 64 * 1024;
#[cfg(not(target_arch = "wasm32"))]
const MAX_HTTP_REDIRECTS: usize = 5;

#[cfg(not(target_arch = "wasm32"))]
struct HttpRawResponse {
    status: u16,
    headers: HashMap<String, String>,
    body: Vec<u8>,
}

/// Native-only HTTP(S)/S3 range-request [`ZarrByteStore`], strictly gated by [`NetworkAccessPolicy`].
///
/// Uses synchronous pure-Rust HTTP/1.1 over `std::net::TcpStream` for `http://` (zero async
/// runtime bloat) and system TLS (`curl --proto =https --tlsv1.2 --max-redirs 0`) for `https://`
/// and `s3://` URLs. Any request under `policy.airgapped == true` is hard-refused before opening
/// a socket or spawning a process.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, Clone)]
pub struct HttpRangeZarrStore {
    base: ParsedHttpUrl,
    policy: NetworkAccessPolicy,
    timeout: std::time::Duration,
}

#[cfg(not(target_arch = "wasm32"))]
impl HttpRangeZarrStore {
    /// Create a remote range-request store for an `http://`, `https://`, or `s3://` base URL.
    pub fn new(base_url: &str, policy: NetworkAccessPolicy) -> Result<Self, CodecError> {
        let base = ParsedHttpUrl::parse(base_url)?;
        Ok(Self {
            base,
            policy,
            timeout: std::time::Duration::from_secs(30),
        })
    }

    /// Create an S3-compatible store targeting a custom path-style endpoint
    /// (e.g. `s3://bucket/dataset.zarr` via `http://127.0.0.1:9000`).
    pub fn with_s3_endpoint(
        s3_url: &str,
        endpoint_url: &str,
        policy: NetworkAccessPolicy,
    ) -> Result<Self, CodecError> {
        let rest = s3_url
            .trim()
            .strip_prefix("s3://")
            .ok_or_else(|| CodecError::Zarr(format!("Expected s3:// URL, got {s3_url:?}")))?;
        let (bucket, prefix) = match rest.split_once('/') {
            Some((b, p)) => (b, p.trim_matches('/')),
            None => (rest, ""),
        };
        if bucket.is_empty()
            || !bucket
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'.')
        {
            return Err(CodecError::Zarr(format!(
                "Invalid S3 bucket in URL: {s3_url:?}"
            )));
        }
        let mut endpoint = ParsedHttpUrl::parse(endpoint_url)?;
        let mut joined = endpoint.base_path.trim_end_matches('/').to_string();
        joined.push('/');
        joined.push_str(bucket);
        if !prefix.is_empty() {
            joined.push('/');
            joined.push_str(prefix);
        }
        endpoint.base_path = joined;
        Ok(Self {
            base: endpoint,
            policy,
            timeout: std::time::Duration::from_secs(30),
        })
    }

    /// Configure the per-request TCP/HTTP timeout.
    pub fn with_timeout(mut self, timeout: std::time::Duration) -> Self {
        self.timeout = timeout;
        self
    }

    pub fn policy(&self) -> &NetworkAccessPolicy {
        &self.policy
    }

    pub fn resolved_host(&self) -> &str {
        &self.base.host
    }

    fn execute_request(
        &self,
        method: &str,
        norm_key: &str,
        range_header: Option<&str>,
    ) -> Result<HttpRawResponse, CodecError> {
        let mut target = self.base.clone();
        let mut req_path = target.path_for_key(norm_key);

        for _hop in 0..=MAX_HTTP_REDIRECTS {
            // Hard policy gate BEFORE any DNS resolution, TCP connect, or subprocess.
            self.policy.check_host(&target.host, Some(target.port))?;

            let resp = match target.scheme {
                HttpScheme::Http => {
                    self.http11_tcp_request(&target, method, &req_path, range_header)?
                }
                HttpScheme::Https => {
                    self.https_curl_request(&target, method, &req_path, range_header)?
                }
            };

            if matches!(resp.status, 301 | 302 | 303 | 307 | 308) {
                let Some(loc) = resp.headers.get("location") else {
                    return Err(CodecError::Zarr(format!(
                        "HTTP {} redirect missing Location header",
                        resp.status
                    )));
                };
                let (next_target, next_path) = target.resolve_redirect(loc)?;
                target = next_target;
                req_path = next_path;
                continue;
            }
            return Ok(resp);
        }

        Err(CodecError::Zarr(format!(
            "Exceeded maximum HTTP redirect hops ({MAX_HTTP_REDIRECTS})"
        )))
    }

    fn http11_tcp_request(
        &self,
        target: &ParsedHttpUrl,
        method: &str,
        req_path: &str,
        range_header: Option<&str>,
    ) -> Result<HttpRawResponse, CodecError> {
        use std::io::{Read, Write};
        use std::net::{TcpStream, ToSocketAddrs};

        if req_path.contains('\r') || req_path.contains('\n') || req_path.contains('\0') {
            return Err(CodecError::Zarr("Invalid HTTP request path".to_string()));
        }

        let addr = (target.host.as_str(), target.port)
            .to_socket_addrs()
            .map_err(|e| {
                CodecError::Zarr(format!(
                    "Failed to resolve remote Zarr host '{}:{}': {e}",
                    target.host, target.port
                ))
            })?
            .next()
            .ok_or_else(|| {
                CodecError::Zarr(format!(
                    "Remote Zarr host '{}:{}' resolved to no addresses",
                    target.host, target.port
                ))
            })?;

        let mut stream = TcpStream::connect_timeout(&addr, self.timeout).map_err(|e| {
            CodecError::Zarr(format!(
                "Failed to connect to remote Zarr host '{}:{}': {e}",
                target.host, target.port
            ))
        })?;
        let _ = stream.set_read_timeout(Some(self.timeout));
        let _ = stream.set_write_timeout(Some(self.timeout));

        let mut req = format!(
            "{method} {req_path} HTTP/1.1\r\nHost: {}\r\nUser-Agent: Pixelogy-Zarr/0.3\r\nAccept-Encoding: identity\r\nConnection: close\r\n",
            target.host_header()
        );
        if let Some(range) = range_header {
            req.push_str(&format!("Range: {range}\r\n"));
        }
        req.push_str("\r\n");
        stream.write_all(req.as_bytes())?;
        stream.flush()?;

        // Read response headers with a strict cap to prevent header-flood OOM.
        let mut raw = Vec::with_capacity(4096);
        let mut tmp = [0u8; 4096];
        let header_end;
        loop {
            if let Some(pos) = find_crlf_crlf(&raw) {
                header_end = pos;
                break;
            }
            if raw.len() >= MAX_HTTP_HEADER_BYTES {
                return Err(CodecError::Zarr(
                    "HTTP response headers exceeded 64 KiB limit".to_string(),
                ));
            }
            let n = stream.read(&mut tmp)?;
            if n == 0 {
                return Err(CodecError::Zarr(
                    "Unexpected EOF while reading HTTP response headers".to_string(),
                ));
            }
            raw.extend_from_slice(&tmp[..n]);
        }

        let (status, headers) = parse_http_headers(&raw[..header_end])?;
        let mut body_prefix = raw[(header_end + 4)..].to_vec();

        if method == "HEAD" || status == 204 || status == 304 {
            return Ok(HttpRawResponse {
                status,
                headers,
                body: Vec::new(),
            });
        }

        let is_chunked = headers
            .get("transfer-encoding")
            .is_some_and(|v| v.to_ascii_lowercase().contains("chunked"));

        let body = if is_chunked {
            let mut combined = body_prefix;
            let mut remaining = stream.take((MAX_DECODED_IMAGE_BYTES as u64).saturating_add(65536));
            remaining.read_to_end(&mut combined)?;
            decode_http_chunked_body(&combined)?
        } else if let Some(cl_str) = headers.get("content-length") {
            let content_len: u64 = cl_str.trim().parse().map_err(|_| {
                CodecError::Zarr(format!("Invalid HTTP Content-Length header: {cl_str:?}"))
            })?;
            if content_len > MAX_DECODED_IMAGE_BYTES as u64 {
                return Err(CodecError::Zarr(
                    "Remote OME-Zarr response exceeds 512 MiB read limit".to_string(),
                ));
            }
            let target_len = usize::try_from(content_len).map_err(|_| CodecError::OutOfBounds)?;
            if body_prefix.len() > target_len {
                body_prefix.truncate(target_len);
            } else if body_prefix.len() < target_len {
                let old_len = body_prefix.len();
                body_prefix.resize(target_len, 0);
                stream.read_exact(&mut body_prefix[old_len..target_len])?;
            }
            body_prefix
        } else {
            let limit = MAX_DECODED_IMAGE_BYTES.saturating_sub(body_prefix.len());
            let mut rest = Vec::new();
            stream
                .take((limit as u64).saturating_add(1))
                .read_to_end(&mut rest)?;
            if body_prefix.len().saturating_add(rest.len()) > MAX_DECODED_IMAGE_BYTES {
                return Err(CodecError::Zarr(
                    "Remote OME-Zarr response exceeds 512 MiB read limit".to_string(),
                ));
            }
            body_prefix.extend_from_slice(&rest);
            body_prefix
        };

        Ok(HttpRawResponse {
            status,
            headers,
            body,
        })
    }

    fn https_curl_request(
        &self,
        target: &ParsedHttpUrl,
        method: &str,
        req_path: &str,
        range_header: Option<&str>,
    ) -> Result<HttpRawResponse, CodecError> {
        use std::process::Command;

        let url = target.full_url_for_path(req_path);
        let timeout_secs = self.timeout.as_secs().max(1).to_string();

        let mut cmd = Command::new("curl");
        cmd.arg("-sS")
            .arg("--proto")
            .arg("=https")
            .arg("--tlsv1.2")
            .arg("--max-redirs")
            .arg("0")
            .arg("--connect-timeout")
            .arg(&timeout_secs)
            .arg("--max-time")
            .arg(&timeout_secs)
            .arg("--max-filesize")
            .arg(MAX_DECODED_IMAGE_BYTES.to_string())
            .arg("-i");

        if method == "HEAD" {
            cmd.arg("-I");
        }
        if let Some(range) = range_header {
            cmd.arg("-H").arg(format!("Range: {range}"));
        }
        cmd.arg("--").arg(&url);

        let output = cmd.output().map_err(|e| {
            CodecError::Zarr(format!(
                "HTTPS OME-Zarr transport requires system `curl` with TLS 1.2+: {e}"
            ))
        })?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            return Err(CodecError::Zarr(format!(
                "HTTPS request failed for '{url}': {}",
                stderr.trim()
            )));
        }
        let raw = output.stdout;
        let header_end = find_crlf_crlf(&raw).ok_or_else(|| {
            CodecError::Zarr("Malformed HTTPS response headers from transport".to_string())
        })?;
        let (status, headers) = parse_http_headers(&raw[..header_end])?;
        let body = if method == "HEAD" {
            Vec::new()
        } else {
            let b = raw[(header_end + 4)..].to_vec();
            if b.len() > MAX_DECODED_IMAGE_BYTES {
                return Err(CodecError::Zarr(
                    "Remote OME-Zarr response exceeds 512 MiB read limit".to_string(),
                ));
            }
            b
        };
        Ok(HttpRawResponse {
            status,
            headers,
            body,
        })
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn find_crlf_crlf(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n")
}

#[cfg(not(target_arch = "wasm32"))]
fn parse_http_headers(header_bytes: &[u8]) -> Result<(u16, HashMap<String, String>), CodecError> {
    let text = std::str::from_utf8(header_bytes)
        .map_err(|_| CodecError::Zarr("Non-UTF8 HTTP response headers".to_string()))?;
    let mut lines = text.split("\r\n");
    let status_line = lines
        .next()
        .ok_or_else(|| CodecError::Zarr("Empty HTTP status line".to_string()))?;
    let mut parts = status_line.split_whitespace();
    let proto = parts.next().unwrap_or("");
    if !proto.starts_with("HTTP/") {
        return Err(CodecError::Zarr(format!(
            "Invalid HTTP status line: {status_line:?}"
        )));
    }
    let status: u16 = parts
        .next()
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| CodecError::Zarr(format!("Invalid HTTP status code: {status_line:?}")))?;

    let mut headers = HashMap::new();
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }
    Ok((status, headers))
}

#[cfg(not(target_arch = "wasm32"))]
fn decode_http_chunked_body(raw: &[u8]) -> Result<Vec<u8>, CodecError> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    loop {
        let Some(rel_crlf) = raw[pos..].windows(2).position(|w| w == b"\r\n") else {
            return Err(CodecError::Zarr(
                "Malformed HTTP chunked transfer encoding".to_string(),
            ));
        };
        let size_line = std::str::from_utf8(&raw[pos..pos + rel_crlf])
            .map_err(|_| CodecError::Zarr("Invalid chunk size line".to_string()))?;
        let size_hex = size_line.split(';').next().unwrap_or("").trim();
        let chunk_len = usize::from_str_radix(size_hex, 16)
            .map_err(|_| CodecError::Zarr(format!("Invalid HTTP chunk length: {size_hex:?}")))?;
        pos += rel_crlf + 2;
        if chunk_len == 0 {
            break;
        }
        if out.len().saturating_add(chunk_len) > MAX_DECODED_IMAGE_BYTES {
            return Err(CodecError::Zarr(
                "Chunked HTTP response exceeds 512 MiB read limit".to_string(),
            ));
        }
        let end = pos.checked_add(chunk_len).ok_or(CodecError::OutOfBounds)?;
        if end + 2 > raw.len() || &raw[end..end + 2] != b"\r\n" {
            return Err(CodecError::Zarr(
                "Truncated HTTP chunked body payload".to_string(),
            ));
        }
        out.extend_from_slice(&raw[pos..end]);
        pos = end + 2;
    }
    Ok(out)
}

#[cfg(not(target_arch = "wasm32"))]
impl ZarrByteStore for HttpRangeZarrStore {
    fn get_bytes(&self, key: &str) -> Result<Option<Vec<u8>>, CodecError> {
        let norm = normalize_store_key(key)?;
        let resp = self.execute_request("GET", &norm, None)?;
        match resp.status {
            200 => Ok(Some(resp.body)),
            404 => Ok(None),
            code => Err(CodecError::Zarr(format!(
                "Remote OME-Zarr GET '{norm}' failed with HTTP {code}"
            ))),
        }
    }

    fn get_byte_range(
        &self,
        key: &str,
        start: u64,
        len: u64,
    ) -> Result<Option<Vec<u8>>, CodecError> {
        let norm = normalize_store_key(key)?;
        if len > MAX_DECODED_IMAGE_BYTES as u64 {
            return Err(CodecError::Zarr(
                "OME-Zarr byte range exceeds 512 MiB read limit".to_string(),
            ));
        }
        if len == 0 {
            let Some(total) = self.byte_len(&norm)? else {
                return Ok(None);
            };
            if start > total {
                return Err(CodecError::OutOfBounds);
            }
            return Ok(Some(Vec::new()));
        }
        let end_inclusive = start
            .checked_add(len)
            .and_then(|e| e.checked_sub(1))
            .ok_or(CodecError::OutOfBounds)?;
        let range_hdr = format!("bytes={start}-{end_inclusive}");
        let resp = self.execute_request("GET", &norm, Some(&range_hdr))?;
        match resp.status {
            206 => {
                if resp.body.len() as u64 != len {
                    return Err(CodecError::Zarr(format!(
                        "Remote OME-Zarr HTTP 206 range length mismatch for '{norm}': expected {len}, got {}",
                        resp.body.len()
                    )));
                }
                Ok(Some(resp.body))
            }
            200 => {
                let end = start.checked_add(len).ok_or(CodecError::OutOfBounds)?;
                if end > resp.body.len() as u64 {
                    return Err(CodecError::OutOfBounds);
                }
                let s = usize::try_from(start).map_err(|_| CodecError::OutOfBounds)?;
                let e = usize::try_from(end).map_err(|_| CodecError::OutOfBounds)?;
                Ok(Some(resp.body[s..e].to_vec()))
            }
            404 => Ok(None),
            416 => Err(CodecError::OutOfBounds),
            code => Err(CodecError::Zarr(format!(
                "Remote OME-Zarr Range GET '{norm}' failed with HTTP {code}"
            ))),
        }
    }

    fn byte_len(&self, key: &str) -> Result<Option<u64>, CodecError> {
        let norm = normalize_store_key(key)?;
        let resp = self.execute_request("HEAD", &norm, None)?;
        match resp.status {
            200 | 206 => {
                let cl = resp.headers.get("content-length").ok_or_else(|| {
                    CodecError::Zarr(format!(
                        "Remote OME-Zarr HEAD '{norm}' response missing Content-Length"
                    ))
                })?;
                let len = cl.trim().parse::<u64>().map_err(|_| {
                    CodecError::Zarr(format!("Invalid Content-Length '{cl}' for '{norm}'"))
                })?;
                Ok(Some(len))
            }
            404 => Ok(None),
            code => Err(CodecError::Zarr(format!(
                "Remote OME-Zarr HEAD '{norm}' failed with HTTP {code}"
            ))),
        }
    }

    fn get_suffix(&self, key: &str, len: u64) -> Result<Option<Vec<u8>>, CodecError> {
        let norm = normalize_store_key(key)?;
        if len > MAX_DECODED_IMAGE_BYTES as u64 {
            return Err(CodecError::Zarr(
                "OME-Zarr suffix range exceeds 512 MiB read limit".to_string(),
            ));
        }
        if len == 0 {
            return Ok(self.byte_len(&norm)?.map(|_| Vec::new()));
        }
        let range_hdr = format!("bytes=-{len}");
        let resp = self.execute_request("GET", &norm, Some(&range_hdr))?;
        match resp.status {
            206 => {
                if resp.body.len() as u64 != len {
                    return Err(CodecError::OutOfBounds);
                }
                Ok(Some(resp.body))
            }
            200 => {
                if len > resp.body.len() as u64 {
                    return Err(CodecError::OutOfBounds);
                }
                let start = usize::try_from(resp.body.len() as u64 - len)
                    .map_err(|_| CodecError::OutOfBounds)?;
                Ok(Some(resp.body[start..].to_vec()))
            }
            404 => Ok(None),
            416 => Err(CodecError::OutOfBounds),
            code => Err(CodecError::Zarr(format!(
                "Remote OME-Zarr suffix GET '{norm}' failed with HTTP {code}"
            ))),
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl ReadableStorageTraits for HttpRangeZarrStore {
    fn get(
        &self,
        key: &StoreKey,
    ) -> Result<zarrs_storage::MaybeBytes, zarrs_storage::StorageError> {
        self.get_bytes(key.as_str())
            .map(|opt| opt.map(Into::into))
            .map_err(codec_err_to_storage_err)
    }

    fn get_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        byte_ranges: zarrs_storage::byte_range::ByteRangeIterator<'a>,
    ) -> Result<zarrs_storage::MaybeBytesIterator<'a>, zarrs_storage::StorageError> {
        zarr_byte_store_get_partial_many(self, key, byte_ranges)
    }

    fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, zarrs_storage::StorageError> {
        self.byte_len(key.as_str())
            .map_err(codec_err_to_storage_err)
    }

    fn supports_get_partial(&self) -> bool {
        true
    }
}

// ============================================================================
// Zarr v3 `sharding_indexed` Codec Support (Pure-Rust CRC32C + Range Decoding)
// ============================================================================

const fn make_crc32c_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u32;
        let mut bit = 0;
        while bit < 8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0x82F6_3B78;
            } else {
                crc >>= 1;
            }
            bit += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
}

const CRC32C_TABLE: [u32; 256] = make_crc32c_table();

/// Pure-Rust Castagnoli CRC-32C checksum (RFC 3720 / Zarr v3 `crc32c` codec).
///
/// Works identically on native platforms and `wasm32-unknown-unknown` with zero `unsafe`.
pub fn crc32c(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in data {
        let idx = ((crc ^ u32::from(byte)) & 0xFF) as usize;
        crc = (crc >> 8) ^ CRC32C_TABLE[idx];
    }
    !crc
}

/// Location of the inner chunk index table inside a Zarr v3 `sharding_indexed` shard.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ShardIndexLocation {
    Start,
    #[default]
    End,
}

/// One `(offset, nbytes)` entry in a Zarr v3 `sharding_indexed` shard index table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShardIndexEntry {
    pub offset: u64,
    pub nbytes: u64,
}

impl ShardIndexEntry {
    /// Sentinel value marking an absent/empty inner chunk in Zarr v3 `sharding_indexed`.
    pub const EMPTY_SENTINEL: u64 = u64::MAX;

    pub fn is_empty(self) -> bool {
        self.offset == Self::EMPTY_SENTINEL && self.nbytes == Self::EMPTY_SENTINEL
    }
}

/// Parsed Zarr v3 `sharding_indexed` inner-chunk index table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShardIndex {
    pub chunks_per_shard: Vec<u64>,
    pub entries: Vec<ShardIndexEntry>,
}

impl ShardIndex {
    /// Compute the exact serialized byte length of the shard index table.
    pub fn expected_byte_len(
        chunks_per_shard: &[u64],
        has_crc32c: bool,
    ) -> Result<u64, CodecError> {
        if chunks_per_shard.is_empty() {
            return Err(CodecError::Zarr(
                "Zarr v3 shard chunks_per_shard cannot be empty".to_string(),
            ));
        }
        let mut count = 1u64;
        for &d in chunks_per_shard {
            if d == 0 {
                return Err(CodecError::Zarr(
                    "Zarr v3 shard chunks_per_shard contains zero dimension".to_string(),
                ));
            }
            count = count.checked_mul(d).ok_or(CodecError::OutOfBounds)?;
        }
        let table_bytes = count.checked_mul(16).ok_or(CodecError::OutOfBounds)?;
        let total = if has_crc32c {
            table_bytes.checked_add(4).ok_or(CodecError::OutOfBounds)?
        } else {
            table_bytes
        };
        if total > MAX_DECODED_IMAGE_BYTES as u64 {
            return Err(CodecError::OutOfBounds);
        }
        Ok(total)
    }

    /// Parse a serialized shard index (little-endian `(offset: u64, nbytes: u64)` pairs + optional
    /// trailing little-endian CRC32C checksum).
    pub fn parse(
        bytes: &[u8],
        chunks_per_shard: &[u64],
        verify_crc32c: bool,
    ) -> Result<Self, CodecError> {
        let expected = Self::expected_byte_len(chunks_per_shard, verify_crc32c)?;
        if bytes.len() as u64 != expected {
            return Err(CodecError::Zarr(format!(
                "Zarr v3 shard index length mismatch: expected {expected} bytes, got {}",
                bytes.len()
            )));
        }
        let payload = if verify_crc32c {
            let split = bytes.len() - 4;
            let data = &bytes[..split];
            let stored = u32::from_le_bytes([
                bytes[split],
                bytes[split + 1],
                bytes[split + 2],
                bytes[split + 3],
            ]);
            let computed = crc32c(data);
            if stored != computed {
                return Err(CodecError::Zarr(format!(
                    "Zarr v3 shard index CRC32C mismatch: stored 0x{stored:08X} != computed 0x{computed:08X}"
                )));
            }
            data
        } else {
            bytes
        };

        let mut entries = Vec::with_capacity(payload.len() / 16);
        for chunk in payload.chunks_exact(16) {
            let offset = u64::from_le_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]);
            let nbytes = u64::from_le_bytes([
                chunk[8], chunk[9], chunk[10], chunk[11], chunk[12], chunk[13], chunk[14],
                chunk[15],
            ]);
            entries.push(ShardIndexEntry { offset, nbytes });
        }

        Ok(Self {
            chunks_per_shard: chunks_per_shard.to_vec(),
            entries,
        })
    }

    /// Look up the `(offset, nbytes)` byte range for `inner_coords` in C-order.
    ///
    /// Returns `Ok(None)` when the inner chunk is marked empty (`u64::MAX, u64::MAX`).
    pub fn entry(&self, inner_coords: &[u64]) -> Result<Option<ShardIndexEntry>, CodecError> {
        if inner_coords.len() != self.chunks_per_shard.len() {
            return Err(CodecError::OutOfBounds);
        }
        let mut flat = 0usize;
        for (&coord, &dim) in inner_coords.iter().zip(self.chunks_per_shard.iter()) {
            if coord >= dim {
                return Err(CodecError::OutOfBounds);
            }
            let dim_usize = usize::try_from(dim).map_err(|_| CodecError::OutOfBounds)?;
            let coord_usize = usize::try_from(coord).map_err(|_| CodecError::OutOfBounds)?;
            flat = flat
                .checked_mul(dim_usize)
                .and_then(|v| v.checked_add(coord_usize))
                .ok_or(CodecError::OutOfBounds)?;
        }
        let entry = *self.entries.get(flat).ok_or(CodecError::OutOfBounds)?;
        if entry.is_empty() {
            Ok(None)
        } else {
            Ok(Some(entry))
        }
    }
}

/// Configuration for a Zarr v3 `sharding_indexed` codec parsed from `zarr.json`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShardingIndexedConfig {
    pub shard_shape: Vec<u64>,
    pub inner_chunk_shape: Vec<u64>,
    pub index_location: ShardIndexLocation,
    pub index_crc32c: bool,
    pub inner_bytes_codecs: Vec<String>,
}

impl ShardingIndexedConfig {
    /// Parse `sharding_indexed` configuration from a Zarr v3 array `zarr.json` document.
    ///
    /// Returns `Ok(None)` if the array does not use the `sharding_indexed` codec.
    pub fn from_zarr_v3_metadata(
        zarr_json: &serde_json::Value,
    ) -> Result<Option<Self>, CodecError> {
        let Some(codecs) = zarr_json.get("codecs").and_then(|v| v.as_array()) else {
            return Ok(None);
        };
        let Some(sharding_codec) = codecs
            .iter()
            .find(|c| c.get("name").and_then(|n| n.as_str()) == Some("sharding_indexed"))
        else {
            return Ok(None);
        };

        let shard_shape: Vec<u64> = zarr_json
            .get("chunk_grid")
            .and_then(|cg| cg.get("configuration"))
            .and_then(|cfg| cfg.get("chunk_shape"))
            .and_then(|arr| arr.as_array())
            .ok_or_else(|| {
                CodecError::Zarr(
                    "Zarr v3 metadata missing chunk_grid.configuration.chunk_shape".to_string(),
                )
            })?
            .iter()
            .map(|v| {
                v.as_u64().ok_or_else(|| {
                    CodecError::Zarr("Invalid non-u64 shard_shape dimension".to_string())
                })
            })
            .collect::<Result<_, _>>()?;

        let cfg = sharding_codec.get("configuration").ok_or_else(|| {
            CodecError::Zarr("sharding_indexed missing configuration".to_string())
        })?;

        let inner_chunk_shape: Vec<u64> = cfg
            .get("chunk_shape")
            .and_then(|v| v.as_array())
            .ok_or_else(|| {
                CodecError::Zarr("sharding_indexed missing configuration.chunk_shape".to_string())
            })?
            .iter()
            .map(|v| {
                v.as_u64().ok_or_else(|| {
                    CodecError::Zarr("Invalid non-u64 inner chunk_shape dimension".to_string())
                })
            })
            .collect::<Result<_, _>>()?;

        let index_location = match cfg.get("index_location").and_then(|v| v.as_str()) {
            None | Some("end") => ShardIndexLocation::End,
            Some("start") => ShardIndexLocation::Start,
            Some(other) => {
                return Err(CodecError::Zarr(format!(
                    "Unsupported sharding_indexed index_location: {other:?}"
                )));
            }
        };

        let mut index_crc32c = false;
        if let Some(index_codecs) = cfg.get("index_codecs").and_then(|v| v.as_array()) {
            for ic in index_codecs {
                match ic.get("name").and_then(|n| n.as_str()) {
                    Some("crc32c") => index_crc32c = true,
                    Some("bytes") => {
                        if let Some(endian) = ic
                            .get("configuration")
                            .and_then(|c| c.get("endian"))
                            .and_then(|e| e.as_str())
                        {
                            if endian != "little" {
                                return Err(CodecError::Zarr(format!(
                                    "Unsupported sharding_indexed index endianness: {endian:?}"
                                )));
                            }
                        }
                    }
                    Some(other) => {
                        return Err(CodecError::Zarr(format!(
                            "Unsupported sharding_indexed index codec: {other:?}"
                        )));
                    }
                    None => {}
                }
            }
        } else {
            index_crc32c = true;
        }

        let mut inner_bytes_codecs = Vec::new();
        if let Some(inner_codecs) = cfg.get("codecs").and_then(|v| v.as_array()) {
            for c in inner_codecs {
                if let Some(name) = c.get("name").and_then(|n| n.as_str()) {
                    if matches!(name, "gzip" | "zlib" | "zstd" | "crc32c") {
                        inner_bytes_codecs.push(name.to_string());
                    }
                }
            }
        }

        let config = Self {
            shard_shape,
            inner_chunk_shape,
            index_location,
            index_crc32c,
            inner_bytes_codecs,
        };
        let _ = config.chunks_per_shard()?;
        Ok(Some(config))
    }

    /// Number of inner chunks along each axis within one shard.
    pub fn chunks_per_shard(&self) -> Result<Vec<u64>, CodecError> {
        if self.shard_shape.is_empty() || self.shard_shape.len() != self.inner_chunk_shape.len() {
            return Err(CodecError::Zarr(
                "Zarr v3 shard_shape and inner_chunk_shape rank mismatch".to_string(),
            ));
        }
        let mut grid = Vec::with_capacity(self.shard_shape.len());
        for (&s, &c) in self.shard_shape.iter().zip(self.inner_chunk_shape.iter()) {
            if s == 0 || c == 0 || s % c != 0 {
                return Err(CodecError::Zarr(format!(
                    "Zarr v3 shard dimension {s} is not a positive multiple of inner chunk dimension {c}"
                )));
            }
            grid.push(s / c);
        }
        Ok(grid)
    }

    /// Serialized byte size of the shard index table (including trailing CRC32C when enabled).
    pub fn index_byte_len(&self) -> Result<u64, CodecError> {
        let grid = self.chunks_per_shard()?;
        ShardIndex::expected_byte_len(&grid, self.index_crc32c)
    }
}

/// Read ONLY the requested inner chunk byte range from a Zarr v3 `sharding_indexed` shard.
///
/// Fetches the index table from the shard tail (or head when `ShardIndexLocation::Start`),
/// verifies its CRC32C checksum, and issues a single `store.get_byte_range` for the requested
/// inner chunk without ever fetching the full shard blob.
pub fn read_sharded_inner_chunk_bytes<S: ZarrByteStore + ?Sized>(
    store: &S,
    shard_key: &str,
    config: &ShardingIndexedConfig,
    inner_coords: &[u64],
) -> Result<Option<Vec<u8>>, CodecError> {
    let chunks_per_shard = config.chunks_per_shard()?;
    let index_len = ShardIndex::expected_byte_len(&chunks_per_shard, config.index_crc32c)?;

    let index_bytes = match config.index_location {
        ShardIndexLocation::End => store.get_suffix(shard_key, index_len)?,
        ShardIndexLocation::Start => store.get_byte_range(shard_key, 0, index_len)?,
    };
    let Some(index_bytes) = index_bytes else {
        return Ok(None);
    };

    let index = ShardIndex::parse(&index_bytes, &chunks_per_shard, config.index_crc32c)?;
    let Some(entry) = index.entry(inner_coords)? else {
        return Ok(None);
    };
    if entry.nbytes > MAX_DECODED_IMAGE_BYTES as u64 {
        return Err(CodecError::OutOfBounds);
    }
    let _ = entry
        .offset
        .checked_add(entry.nbytes)
        .ok_or(CodecError::OutOfBounds)?;

    store.get_byte_range(shard_key, entry.offset, entry.nbytes)
}

/// Read and bytes-to-bytes decode (`gzip`/`zlib`/`zstd`/`crc32c`) a single inner chunk from a
/// Zarr v3 `sharding_indexed` shard using only partial byte-range requests.
pub fn decode_sharded_inner_chunk_bytes<S: ZarrByteStore + ?Sized>(
    store: &S,
    shard_key: &str,
    config: &ShardingIndexedConfig,
    inner_coords: &[u64],
) -> Result<Option<Vec<u8>>, CodecError> {
    use std::io::Read;

    let Some(mut data) = read_sharded_inner_chunk_bytes(store, shard_key, config, inner_coords)?
    else {
        return Ok(None);
    };

    // Bytes-to-bytes codecs are applied in reverse order during decoding.
    for codec_name in config.inner_bytes_codecs.iter().rev() {
        data = match codec_name.as_str() {
            "crc32c" => {
                if data.len() < 4 {
                    return Err(CodecError::Zarr(
                        "Inner chunk truncated before CRC32C trailer".to_string(),
                    ));
                }
                let split = data.len() - 4;
                let stored = u32::from_le_bytes([
                    data[split],
                    data[split + 1],
                    data[split + 2],
                    data[split + 3],
                ]);
                let computed = crc32c(&data[..split]);
                if stored != computed {
                    return Err(CodecError::Zarr(format!(
                        "Inner chunk CRC32C mismatch: stored 0x{stored:08X} != computed 0x{computed:08X}"
                    )));
                }
                data[..split].to_vec()
            }
            "gzip" => {
                let mut dec = flate2::read::GzDecoder::new(data.as_slice());
                let mut out = Vec::new();
                dec.by_ref()
                    .take((MAX_DECODED_IMAGE_BYTES as u64).saturating_add(1))
                    .read_to_end(&mut out)?;
                if out.len() > MAX_DECODED_IMAGE_BYTES {
                    return Err(CodecError::OutOfBounds);
                }
                out
            }
            "zlib" => miniz_oxide::inflate::decompress_to_vec_zlib_with_limit(
                &data,
                MAX_DECODED_IMAGE_BYTES,
            )
            .map_err(|e| CodecError::Zarr(format!("Zlib inner chunk decode failed: {e:?}")))?,
            "zstd" => {
                let mut dec = ruzstd::decoding::StreamingDecoder::new(data.as_slice())
                    .map_err(|e| CodecError::Zarr(format!("Zstd inner chunk init failed: {e}")))?;
                let mut out = Vec::new();
                dec.by_ref()
                    .take((MAX_DECODED_IMAGE_BYTES as u64).saturating_add(1))
                    .read_to_end(&mut out)?;
                if out.len() > MAX_DECODED_IMAGE_BYTES {
                    return Err(CodecError::OutOfBounds);
                }
                out
            }
            other => {
                return Err(CodecError::Zarr(format!(
                    "Unsupported inner bytes-to-bytes codec: {other:?}"
                )));
            }
        };
    }

    Ok(Some(data))
}

// ============================================================================
// Bounded Region / Brick Reader (`read_ome_zarr_region`)
// ============================================================================

/// 5D region-of-interest / brick request for bounded OME-Zarr multiscale decoding.
///
/// Decodes an arbitrary `(t, c, z0..z1, y0..y1, x0..x1)` sub-volume from any multiscale pyramid
/// level without fetching or decoding unrelated chunks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OmeZarrRegionRequest {
    /// Multiscale pyramid level index (`0` = highest resolution).
    pub level: usize,
    /// Timepoint index `t` (must be `0` when the array has no `t` axis).
    pub t: usize,
    /// Channel index `c` (must be `0` when the array has no `c` axis).
    pub c: usize,
    /// Half-open Z slice range `z0..z1` (must be `0..1` when the array has no `z` axis).
    pub z: Range<usize>,
    /// Half-open Y range `y0..y1`.
    pub y: Range<usize>,
    /// Half-open X range `x0..x1`.
    pub x: Range<usize>,
}

impl OmeZarrRegionRequest {
    pub fn new(
        level: usize,
        t: usize,
        c: usize,
        z: Range<usize>,
        y: Range<usize>,
        x: Range<usize>,
    ) -> Self {
        Self {
            level,
            t,
            c,
            z,
            y,
            x,
        }
    }

    /// Construct a cubic `size x size x size` brick request starting at `(z0, y0, x0)`.
    pub fn brick(
        level: usize,
        t: usize,
        c: usize,
        z0: usize,
        y0: usize,
        x0: usize,
        size: usize,
    ) -> Self {
        Self {
            level,
            t,
            c,
            z: z0..z0.saturating_add(size),
            y: y0..y0.saturating_add(size),
            x: x0..x0.saturating_add(size),
        }
    }

    /// Construct a `64 x 64 x 64` cubic brick request starting at `(z0, y0, x0)`.
    pub fn brick_64(level: usize, t: usize, c: usize, z0: usize, y0: usize, x0: usize) -> Self {
        Self::brick(level, t, c, z0, y0, x0, 64)
    }

    /// Construct a 2D ROI / tile request (`z = 0..1`) over `(y, x)`.
    pub fn tile_2d(level: usize, t: usize, c: usize, y: Range<usize>, x: Range<usize>) -> Self {
        Self {
            level,
            t,
            c,
            z: 0..1,
            y,
            x,
        }
    }
}

/// Decoded 3D sub-volume / 2D ROI brick returned by [`read_ome_zarr_region`].
///
/// Pixels are laid out in canonical `(Z, Y, X)` C-order (`(z * size_y + y) * size_x + x`),
/// regardless of the underlying Zarr axis order.
#[derive(Debug, Clone, PartialEq)]
pub struct OmeZarrRegion {
    pub format: DetectedFormat,
    pub level: usize,
    pub t: usize,
    pub c: usize,
    pub z_range: Range<usize>,
    pub y_range: Range<usize>,
    pub x_range: Range<usize>,
    pub size_z: usize,
    pub size_y: u32,
    pub size_x: u32,
    pub source_pixel_type: PixelType,
    pub effective_bit_depth: u8,
    pub pixels: PixelBuffer,
    pub calibration: PhysicalCalibration,
}

fn permute_3d_slice<T: Copy + Default>(
    src: &[T],
    src_roles: &[(u8, usize)],
    nz: usize,
    ny: usize,
    nx: usize,
) -> Vec<T> {
    let mut out = vec![T::default(); nz * ny * nx];
    let mut src_strides = [0usize; 3];
    let mut stride = 1usize;
    for i in (0..src_roles.len()).rev() {
        let (role, ext) = src_roles[i];
        src_strides[role as usize] = stride;
        stride *= ext;
    }
    for z in 0..nz {
        for y in 0..ny {
            for x in 0..nx {
                let src_idx = z * src_strides[0] + y * src_strides[1] + x * src_strides[2];
                let dst_idx = (z * ny + y) * nx + x;
                out[dst_idx] = src[src_idx];
            }
        }
    }
    out
}

fn permute_3d_buffer_to_zyx(
    buf: PixelBuffer,
    axis_z: Option<usize>,
    axis_y: usize,
    axis_x: usize,
    nz: usize,
    ny: usize,
    nx: usize,
) -> PixelBuffer {
    let mut ordered: Vec<(usize, u8, usize)> = Vec::with_capacity(3);
    if let Some(zi) = axis_z {
        ordered.push((zi, 0, nz));
    }
    ordered.push((axis_y, 1, ny));
    ordered.push((axis_x, 2, nx));
    ordered.sort_by_key(|&(axis_idx, _, _)| axis_idx);

    let already_canonical = ordered.windows(2).all(|w| w[0].1 < w[1].1);
    if already_canonical {
        return buf;
    }
    let src_roles: Vec<(u8, usize)> = ordered.into_iter().map(|(_, r, e)| (r, e)).collect();
    match buf {
        PixelBuffer::U8(v) => PixelBuffer::U8(permute_3d_slice(&v, &src_roles, nz, ny, nx)),
        PixelBuffer::U16(v) => PixelBuffer::U16(permute_3d_slice(&v, &src_roles, nz, ny, nx)),
        PixelBuffer::I16(v) => PixelBuffer::I16(permute_3d_slice(&v, &src_roles, nz, ny, nx)),
        PixelBuffer::F32(v) => PixelBuffer::F32(permute_3d_slice(&v, &src_roles, nz, ny, nx)),
    }
}

/// Decode an arbitrary `(t, c, z0..z1, y0..y1, x0..x1)` ROI or `64^3` brick from any multiscale
/// pyramid level of a [`ZarrByteStore`] without decoding unrelated chunks.
pub fn read_ome_zarr_region<S>(
    store: Arc<S>,
    request: &OmeZarrRegionRequest,
) -> Result<OmeZarrRegion, CodecError>
where
    S: ZarrByteStore + 'static,
{
    let adapter = Arc::new(ZarrByteStoreAdapter::new(store));
    read_ome_zarr_region_storage(adapter, request)
}

/// Decode an arbitrary `(t, c, z0..z1, y0..y1, x0..x1)` ROI or `64^3` brick from any
/// `zarrs_storage::ReadableStorageTraits` store without decoding unrelated chunks.
pub fn read_ome_zarr_region_storage<S>(
    store: Arc<S>,
    request: &OmeZarrRegionRequest,
) -> Result<OmeZarrRegion, CodecError>
where
    S: ReadableStorageTraits + 'static,
{
    let meta = open_ome_multiscales(store.clone())?;
    let ds = meta
        .datasets
        .get(request.level)
        .ok_or(CodecError::OutOfBounds)?;
    let arr_path = join_group_path(&meta.target_group_path, &ds.path)?;
    let array = Array::open(store, &arr_path).map_err(|e| {
        CodecError::Zarr(format!(
            "Failed to open OME-Zarr level {} ({arr_path}): {e}",
            request.level
        ))
    })?;

    let shape = array.shape().to_vec();
    if shape.len() != meta.axes.len() {
        return Err(CodecError::Zarr(format!(
            "OME-Zarr shape ndim ({}) != axes len ({})",
            shape.len(),
            meta.axes.len()
        )));
    }

    let dim_t = match meta.axis_t {
        Some(i) => usize::try_from(shape[i]).map_err(|_| CodecError::OutOfBounds)?,
        None => 1,
    };
    let dim_c = match meta.axis_c {
        Some(i) => usize::try_from(shape[i]).map_err(|_| CodecError::OutOfBounds)?,
        None => 1,
    };
    let dim_z = match meta.axis_z {
        Some(i) => usize::try_from(shape[i]).map_err(|_| CodecError::OutOfBounds)?,
        None => 1,
    };
    let dim_y = usize::try_from(shape[meta.axis_y]).map_err(|_| CodecError::OutOfBounds)?;
    let dim_x = usize::try_from(shape[meta.axis_x]).map_err(|_| CodecError::OutOfBounds)?;

    if request.t >= dim_t
        || request.c >= dim_c
        || request.z.start >= request.z.end
        || request.z.end > dim_z
        || request.y.start >= request.y.end
        || request.y.end > dim_y
        || request.x.start >= request.x.end
        || request.x.end > dim_x
    {
        return Err(CodecError::OutOfBounds);
    }

    let size_z = request.z.end - request.z.start;
    let size_y_usize = request.y.end - request.y.start;
    let size_x_usize = request.x.end - request.x.start;
    let size_y = u32::try_from(size_y_usize).map_err(|_| CodecError::OutOfBounds)?;
    let size_x = u32::try_from(size_x_usize).map_err(|_| CodecError::OutOfBounds)?;

    let array_dtype = detect_array_dtype(&array)?;
    let pixel_type = array_dtype.pixel_type();
    let effective_bit_depth = pixel_type.default_effective_bit_depth();
    let worst_bytes_per_sample = array_dtype.worst_bytes_per_sample();

    let roi_bytes = size_z
        .checked_mul(size_y_usize)
        .and_then(|v| v.checked_mul(size_x_usize))
        .and_then(|v| v.checked_mul(worst_bytes_per_sample))
        .ok_or(CodecError::OutOfBounds)?;
    if roi_bytes > MAX_DECODED_IMAGE_BYTES {
        return Err(CodecError::OutOfBounds);
    }

    // Guard against Zarr chunk_shape OOM bombs without rejecting multi-GB total volumes.
    let chunk_shape = array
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

    let mut ranges = vec![0u64..1u64; shape.len()];
    if let Some(ti) = meta.axis_t {
        let t64 = u64::try_from(request.t).map_err(|_| CodecError::OutOfBounds)?;
        ranges[ti] = t64..(t64.checked_add(1).ok_or(CodecError::OutOfBounds)?);
    }
    if let Some(ci) = meta.axis_c {
        let c64 = u64::try_from(request.c).map_err(|_| CodecError::OutOfBounds)?;
        ranges[ci] = c64..(c64.checked_add(1).ok_or(CodecError::OutOfBounds)?);
    }
    if let Some(zi) = meta.axis_z {
        let z0 = u64::try_from(request.z.start).map_err(|_| CodecError::OutOfBounds)?;
        let z1 = u64::try_from(request.z.end).map_err(|_| CodecError::OutOfBounds)?;
        ranges[zi] = z0..z1;
    }
    ranges[meta.axis_y] = (u64::try_from(request.y.start).map_err(|_| CodecError::OutOfBounds)?)
        ..(u64::try_from(request.y.end).map_err(|_| CodecError::OutOfBounds)?);
    ranges[meta.axis_x] = (u64::try_from(request.x.start).map_err(|_| CodecError::OutOfBounds)?)
        ..(u64::try_from(request.x.end).map_err(|_| CodecError::OutOfBounds)?);

    let subset = ArraySubset::new_with_ranges(&ranges);
    let raw_pixels = read_plane_subset(&array, &subset, array_dtype)?;
    let pixels = permute_3d_buffer_to_zyx(
        raw_pixels,
        meta.axis_z,
        meta.axis_y,
        meta.axis_x,
        size_z,
        size_y_usize,
        size_x_usize,
    );
    let calibration = build_level_calibration(&meta, ds);

    Ok(OmeZarrRegion {
        format: meta.format,
        level: request.level,
        t: request.t,
        c: request.c,
        z_range: request.z.clone(),
        y_range: request.y.clone(),
        x_range: request.x.clone(),
        size_z,
        size_y,
        size_x,
        source_pixel_type: pixel_type,
        effective_bit_depth,
        pixels,
        calibration,
    })
}

/// Decode an OME-Zarr NGFF v0.4/v0.5 store backed by any [`ZarrByteStore`].
pub fn decode_ome_zarr_byte_store<S>(store: Arc<S>, name: &str) -> Result<DecodedImage, CodecError>
where
    S: ZarrByteStore + 'static,
{
    decode_ome_zarr_store(Arc::new(ZarrByteStoreAdapter::new(store)), name)
}

/// Decode an OME-Zarr v0.4 or v0.5 directory store from the local filesystem (native only).
#[cfg(not(target_arch = "wasm32"))]
pub fn decode_ome_zarr_path(path: &std::path::Path) -> Result<DecodedImage, CodecError> {
    let store = Arc::new(LocalFsZarrStore::new(path)?);
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("ome.zarr");
    decode_ome_zarr_store(store, name)
}

/// Decode a bounded ROI or `64^3` brick from a local filesystem OME-Zarr v0.4/v0.5 store.
#[cfg(not(target_arch = "wasm32"))]
pub fn read_ome_zarr_region_path(
    path: &std::path::Path,
    request: &OmeZarrRegionRequest,
) -> Result<OmeZarrRegion, CodecError> {
    let store = Arc::new(LocalFsZarrStore::new(path)?);
    read_ome_zarr_region(store, request)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct CountingZarrStore<S: ZarrByteStore> {
        inner: S,
        full_gets: Mutex<Vec<String>>,
        range_gets: Mutex<Vec<(String, u64, u64)>>,
        suffix_gets: Mutex<Vec<(String, u64)>>,
        bytes_returned: AtomicUsize,
    }

    impl<S: ZarrByteStore> CountingZarrStore<S> {
        fn new(inner: S) -> Self {
            Self {
                inner,
                full_gets: Mutex::new(Vec::new()),
                range_gets: Mutex::new(Vec::new()),
                suffix_gets: Mutex::new(Vec::new()),
                bytes_returned: AtomicUsize::new(0),
            }
        }

        fn full_gets(&self) -> Vec<String> {
            self.full_gets.lock().unwrap().clone()
        }

        fn range_gets(&self) -> Vec<(String, u64, u64)> {
            self.range_gets.lock().unwrap().clone()
        }

        fn suffix_gets(&self) -> Vec<(String, u64)> {
            self.suffix_gets.lock().unwrap().clone()
        }

        fn bytes_returned(&self) -> usize {
            self.bytes_returned.load(Ordering::SeqCst)
        }
    }

    impl<S: ZarrByteStore> ZarrByteStore for CountingZarrStore<S> {
        fn get_bytes(&self, key: &str) -> Result<Option<Vec<u8>>, CodecError> {
            let norm = normalize_store_key(key)?;
            self.full_gets.lock().unwrap().push(norm.clone());
            let res = self.inner.get_bytes(&norm)?;
            if let Some(ref b) = res {
                self.bytes_returned.fetch_add(b.len(), Ordering::SeqCst);
            }
            Ok(res)
        }

        fn get_byte_range(
            &self,
            key: &str,
            start: u64,
            len: u64,
        ) -> Result<Option<Vec<u8>>, CodecError> {
            let norm = normalize_store_key(key)?;
            self.range_gets
                .lock()
                .unwrap()
                .push((norm.clone(), start, len));
            let res = self.inner.get_byte_range(&norm, start, len)?;
            if let Some(ref b) = res {
                self.bytes_returned.fetch_add(b.len(), Ordering::SeqCst);
            }
            Ok(res)
        }

        fn byte_len(&self, key: &str) -> Result<Option<u64>, CodecError> {
            self.inner.byte_len(key)
        }

        fn get_suffix(&self, key: &str, len: u64) -> Result<Option<Vec<u8>>, CodecError> {
            let norm = normalize_store_key(key)?;
            self.suffix_gets.lock().unwrap().push((norm.clone(), len));
            let res = self.inner.get_suffix(&norm, len)?;
            if let Some(ref b) = res {
                self.bytes_returned.fetch_add(b.len(), Ordering::SeqCst);
            }
            Ok(res)
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    struct TempDirGuard(std::path::PathBuf);

    #[cfg(not(target_arch = "wasm32"))]
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn fresh_temp_dir(tag: &str) -> TempDirGuard {
        static SEQ: AtomicUsize = AtomicUsize::new(0);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "pixelogy_zarr_3c3_{tag}_{}_{id}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        TempDirGuard(dir)
    }

    #[test]
    fn test_crc32c_known_vectors() {
        assert_eq!(crc32c(b""), 0x0000_0000);
        assert_eq!(crc32c(b"123456789"), 0xE306_9283);
        let zeros = [0u8; 32];
        assert_eq!(crc32c(&zeros), 0x8A91_36AA);
    }

    #[test]
    fn test_lru_cached_zarr_store_strict_byte_cap_and_eviction() {
        let mem = InMemoryZarrStore::new();
        for i in 0..4u8 {
            mem.insert(format!("chunk/{i}"), vec![i + 10; 24]).unwrap();
        }
        mem.insert("chunk/oversized", vec![99u8; 100]).unwrap();

        let counting = CountingZarrStore::new(mem);
        // Cap at 64 bytes: fits at most two 24-byte chunks (48B), never three (72B).
        let cached = LruCachedZarrStore::new(counting, 64);

        assert_eq!(
            cached.get_bytes("chunk/0").unwrap().unwrap(),
            vec![10u8; 24]
        );
        assert_eq!(cached.cached_bytes(), 24);
        assert_eq!(cached.misses(), 1);
        assert_eq!(cached.hits(), 0);

        assert_eq!(
            cached.get_bytes("chunk/1").unwrap().unwrap(),
            vec![11u8; 24]
        );
        assert_eq!(cached.cached_bytes(), 48);
        assert_eq!(cached.misses(), 2);

        // Touch chunk/0 -> cache hit, makes chunk/0 MRU and chunk/1 LRU.
        assert_eq!(
            cached.get_bytes("chunk/0").unwrap().unwrap(),
            vec![10u8; 24]
        );
        assert_eq!(cached.hits(), 1);
        assert_eq!(cached.cached_bytes(), 48);

        // Range read from already-cached full chunk/0 must serve from cache with 0 inner reads.
        assert_eq!(
            cached.get_byte_range("chunk/0", 4, 8).unwrap().unwrap(),
            vec![10u8; 8]
        );
        assert_eq!(cached.hits(), 2);
        assert!(cached.inner().range_gets().is_empty());

        // Fetch chunk/2 (24B) -> would be 72B > 64B -> must evict LRU chunk/1.
        assert_eq!(
            cached.get_bytes("chunk/2").unwrap().unwrap(),
            vec![12u8; 24]
        );
        assert!(cached.cached_bytes() <= 64);
        assert_eq!(cached.cached_bytes(), 48);
        assert_eq!(cached.evictions(), 1);

        // chunk/0 is still cached (hit), chunk/1 was evicted (miss).
        let hits_before = cached.hits();
        assert_eq!(
            cached.get_bytes("chunk/0").unwrap().unwrap(),
            vec![10u8; 24]
        );
        assert_eq!(cached.hits(), hits_before + 1);

        let misses_before = cached.misses();
        assert_eq!(
            cached.get_bytes("chunk/1").unwrap().unwrap(),
            vec![11u8; 24]
        );
        assert_eq!(cached.misses(), misses_before + 1);
        assert!(cached.cached_bytes() <= 64);
        assert!(cached.evictions() >= 2);

        // Oversized entry (100B > 64B cap) must return intact without breaching RAM cap.
        assert_eq!(
            cached.get_bytes("chunk/oversized").unwrap().unwrap(),
            vec![99u8; 100]
        );
        assert!(cached.cached_bytes() <= 64);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn test_local_fs_zarr_v04_region_reads_avoid_unrelated_chunks() {
        let guard = fresh_temp_dir("v04_region");
        let root = &guard.0;

        let zgroup = r#"{"zarr_format": 2}"#;
        let zattrs = r#"{
          "multiscales": [{
            "version": "0.4",
            "name": "multi_chunk_v04",
            "axes": [
              {"name": "c", "type": "channel"},
              {"name": "z", "type": "space", "unit": "micrometer"},
              {"name": "y", "type": "space", "unit": "micrometer"},
              {"name": "x", "type": "space", "unit": "micrometer"}
            ],
            "datasets": [
              {"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [1.0, 1.0, 0.5, 0.5]}]},
              {"path": "1", "coordinateTransformations": [{"type": "scale", "scale": [1.0, 2.0, 1.0, 1.0]}]}
            ]
          }]
        }"#;

        // Level 0: shape [C=2, Z=4, Y=8, X=8], chunks [1, 2, 4, 4] -> 2*2*2*2 = 16 chunks
        let zarray0 = r#"{
          "zarr_format": 2,
          "shape": [2, 4, 8, 8],
          "chunks": [1, 2, 4, 4],
          "dtype": "<u2",
          "compressor": null,
          "fill_value": 0,
          "order": "C",
          "filters": null,
          "dimension_separator": "/"
        }"#;
        // Level 1: shape [C=2, Z=2, Y=4, X=4], chunks [1, 2, 2, 2]
        let zarray1 = r#"{
          "zarr_format": 2,
          "shape": [2, 2, 4, 4],
          "chunks": [1, 2, 2, 2],
          "dtype": "<u2",
          "compressor": null,
          "fill_value": 0,
          "order": "C",
          "filters": null,
          "dimension_separator": "/"
        }"#;

        std::fs::create_dir_all(root.join("0")).unwrap();
        std::fs::create_dir_all(root.join("1")).unwrap();
        std::fs::write(root.join(".zgroup"), zgroup).unwrap();
        std::fs::write(root.join(".zattrs"), zattrs).unwrap();
        std::fs::write(root.join("0/.zarray"), zarray0).unwrap();
        std::fs::write(root.join("1/.zarray"), zarray1).unwrap();

        let voxel_val = |c: usize, z: usize, y: usize, x: usize| -> u16 {
            (c as u16) * 10000 + (z as u16) * 1000 + (y as u16) * 100 + (x as u16)
        };

        for c in 0..2 {
            for cz in 0..2 {
                for cy in 0..2 {
                    for cx in 0..2 {
                        let mut bytes = Vec::with_capacity(2 * 4 * 4 * 2);
                        for dz in 0..2 {
                            for dy in 0..4 {
                                for dx in 0..4 {
                                    let v = voxel_val(c, cz * 2 + dz, cy * 4 + dy, cx * 4 + dx);
                                    bytes.extend_from_slice(&v.to_le_bytes());
                                }
                            }
                        }
                        let chunk_path = root.join(format!("0/{c}/{cz}/{cy}/{cx}"));
                        std::fs::create_dir_all(chunk_path.parent().unwrap()).unwrap();
                        std::fs::write(chunk_path, bytes).unwrap();
                    }
                }
            }
        }

        // Write level 1 chunk (c=1, cz=0, cy=1, cx=1) covering z=0..2, y=2..4, x=2..4
        {
            let mut bytes = Vec::new();
            for z in 0..2 {
                for y in 2..4 {
                    for x in 2..4 {
                        let v = 5000 + (z as u16) * 100 + (y as u16) * 10 + (x as u16);
                        bytes.extend_from_slice(&v.to_le_bytes());
                    }
                }
            }
            let p = root.join("1/1/0/1/1");
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, bytes).unwrap();
        }

        let local_fs = LocalFsZarrStore::new(root).unwrap();
        let counting = Arc::new(CountingZarrStore::new(local_fs));

        // Request ROI strictly inside single chunk (c=1, cz=1, cy=1, cx=1): z=2..4, y=5..8, x=4..7
        let req0 = OmeZarrRegionRequest::new(0, 0, 1, 2..4, 5..8, 4..7);
        let roi0 = read_ome_zarr_region(counting.clone(), &req0).unwrap();
        assert_eq!(roi0.format, DetectedFormat::OmeZarrV04);
        assert_eq!((roi0.size_z, roi0.size_y, roi0.size_x), (2, 3, 3));
        assert!((roi0.calibration.size_x.unwrap() - 0.5).abs() < 1e-6);

        let mut expected = Vec::new();
        for z in 2..4 {
            for y in 5..8 {
                for x in 4..7 {
                    expected.push(voxel_val(1, z, y, x));
                }
            }
        }
        assert_eq!(roi0.pixels, PixelBuffer::U16(expected));

        // Verify ONLY chunk 0/1/1/1/1 was touched — none of the other 15 chunks!
        let accessed_chunks: std::collections::BTreeSet<String> = counting
            .full_gets()
            .into_iter()
            .chain(counting.range_gets().into_iter().map(|(k, _, _)| k))
            .filter(|k| {
                k.starts_with("0/")
                    && !k.ends_with(".zarray")
                    && !k.ends_with(".zattrs")
                    && !k.ends_with("zarr.json")
            })
            .collect();
        assert_eq!(
            accessed_chunks,
            std::collections::BTreeSet::from(["0/1/1/1/1".to_string()])
        );

        // Out-of-bounds requests must fail with CodecError::OutOfBounds.
        assert!(matches!(
            read_ome_zarr_region(
                counting.clone(),
                &OmeZarrRegionRequest::new(9, 0, 0, 0..1, 0..1, 0..1)
            ),
            Err(CodecError::OutOfBounds)
        ));
        assert!(matches!(
            read_ome_zarr_region(
                counting.clone(),
                &OmeZarrRegionRequest::new(0, 0, 0, 0..1, 4..4, 0..2)
            ),
            Err(CodecError::OutOfBounds)
        ));
        assert!(matches!(
            read_ome_zarr_region(
                counting,
                &OmeZarrRegionRequest::new(0, 0, 0, 0..1, 0..9, 0..2)
            ),
            Err(CodecError::OutOfBounds)
        ));

        // Also read pyramid level 1 ROI directly via path helper
        let req1 = OmeZarrRegionRequest::new(1, 0, 1, 0..2, 2..4, 2..4);
        let roi1 = read_ome_zarr_region_path(root, &req1).unwrap();
        assert_eq!(roi1.level, 1);
        assert!((roi1.calibration.size_x.unwrap() - 1.0).abs() < 1e-6);
        assert!((roi1.calibration.size_z.unwrap() - 2.0).abs() < 1e-6);
        let PixelBuffer::U16(vals1) = roi1.pixels else {
            panic!("expected U16 pixels");
        };
        assert_eq!(vals1, vec![5022, 5023, 5032, 5033, 5122, 5123, 5132, 5133]);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn test_local_fs_zarr_v05_64_cubed_brick_on_huge_logical_volume_bounded_ram() {
        let guard = fresh_temp_dir("v05_64cube");
        let root = &guard.0;

        let ome_attrs = serde_json::json!({
            "ome": {
                "version": "0.5",
                "multiscales": [{
                    "name": "whole_brain_50gb_virtual",
                    "axes": [
                        {"name": "t", "type": "time", "unit": "second"},
                        {"name": "c", "type": "channel"},
                        {"name": "z", "type": "space", "unit": "micrometer"},
                        {"name": "y", "type": "space", "unit": "micrometer"},
                        {"name": "x", "type": "space", "unit": "micrometer"}
                    ],
                    "datasets": [{
                        "path": "0",
                        "coordinateTransformations": [{"type": "scale", "scale": [1.0, 1.0, 2.0, 0.5, 0.5]}]
                    }]
                }]
            }
        });

        let fs_store = Arc::new(zarrs::filesystem::FilesystemStore::new(root).unwrap());
        zarrs::group::GroupBuilder::new()
            .attributes(ome_attrs.as_object().unwrap().clone())
            .build(fs_store.clone(), "/")
            .unwrap()
            .store_metadata()
            .unwrap();

        // Logical shape: 1 x 2 x 512 x 4096 x 4096 uint16 = 34.36 GiB (> 512 MiB full-decode cap!)
        let arr0 = zarrs::array::ArrayBuilder::new(
            vec![1, 2, 512, 4096, 4096],
            vec![1, 1, 64, 64, 64],
            zarrs::array::data_type::uint16(),
            0u16,
        )
        .bytes_to_bytes_codecs(vec![Arc::new(
            zarrs::array::codec::GzipCodec::new(3).unwrap(),
        )])
        .build(fs_store, "/0")
        .unwrap();
        arr0.store_metadata().unwrap();

        // Populate ONLY brick chunk (t=0, c=1, cz=1, cy=2, cx=3) => z=64..128, y=128..192, x=192..256
        let brick_data: Vec<u16> = (0..(64 * 64 * 64))
            .map(|i| ((i * 37 + 13) % 65535) as u16)
            .collect();
        arr0.store_chunk(&[0, 1, 1, 2, 3], brick_data.as_slice())
            .unwrap();

        // Full decode MUST fail bounded-RAM guard, while 64^3 brick decode succeeds under 2 MiB LRU cap!
        let local_fs = LocalFsZarrStore::new(root).unwrap();
        let lru = Arc::new(LruCachedZarrStore::new(local_fs, 2 * 1024 * 1024));
        assert!(decode_ome_zarr_byte_store(lru.clone(), "huge.zarr").is_err());

        let req = OmeZarrRegionRequest::brick_64(0, 0, 1, 64, 128, 192);
        let brick = read_ome_zarr_region(lru.clone(), &req).unwrap();
        assert_eq!(brick.format, DetectedFormat::OmeZarrV05);
        assert_eq!((brick.size_z, brick.size_y, brick.size_x), (64, 64, 64));
        assert_eq!(brick.pixels, PixelBuffer::U16(brick_data));
        assert!(lru.cached_bytes() <= 2 * 1024 * 1024);
    }

    fn build_sharded_v05_memory_store() -> (InMemoryZarrStore, Vec<u16>) {
        let zarrs_mem = Arc::new(zarrs_storage::store::MemoryStore::new());
        let ome_attrs = serde_json::json!({
            "ome": {
                "version": "0.5",
                "multiscales": [{
                    "name": "sharded_test_v05",
                    "axes": [
                        {"name": "c", "type": "channel"},
                        {"name": "y", "type": "space", "unit": "micrometer"},
                        {"name": "x", "type": "space", "unit": "micrometer"}
                    ],
                    "datasets": [{
                        "path": "0",
                        "coordinateTransformations": [{"type": "scale", "scale": [1.0, 0.25, 0.25]}]
                    }]
                }]
            }
        });

        zarrs::group::GroupBuilder::new()
            .attributes(ome_attrs.as_object().unwrap().clone())
            .build(zarrs_mem.clone(), "/")
            .unwrap()
            .store_metadata()
            .unwrap();

        // Shard shape [2, 4, 4] with 8 inner subchunks of shape [1, 2, 2] + gzip
        let arr0 = zarrs::array::ArrayBuilder::new(
            vec![2, 4, 4],
            vec![2, 4, 4],
            zarrs::array::data_type::uint16(),
            0u16,
        )
        .subchunk_shape(vec![1, 2, 2])
        .bytes_to_bytes_codecs(vec![Arc::new(
            zarrs::array::codec::GzipCodec::new(5).unwrap(),
        )])
        .build(zarrs_mem.clone(), "/0")
        .unwrap();
        arr0.store_metadata().unwrap();

        let data: Vec<u16> = (0..32).map(|i| 1000 + i * 17).collect();
        arr0.store_chunk(&[0, 0, 0], data.as_slice()).unwrap();

        let out = InMemoryZarrStore::new();
        for key in ["zarr.json", "0/zarr.json", "0/c/0/0/0"] {
            let sk = StoreKey::new(key).unwrap();
            let bytes = zarrs_mem.get(&sk).unwrap().unwrap().to_vec();
            out.insert(key, bytes).unwrap();
        }
        (out, data)
    }

    #[test]
    fn test_zarr_v3_sharding_indexed_inner_chunk_range_decoding_and_crc32c() {
        let (mem, data) = build_sharded_v05_memory_store();
        let shard_len = mem.byte_len("0/c/0/0/0").unwrap().unwrap();
        let arr_meta_bytes = mem.get_bytes("0/zarr.json").unwrap().unwrap();
        let arr_meta: serde_json::Value = serde_json::from_slice(&arr_meta_bytes).unwrap();

        let config = ShardingIndexedConfig::from_zarr_v3_metadata(&arr_meta)
            .unwrap()
            .expect("expected sharding_indexed config");
        assert_eq!(config.shard_shape, vec![2, 4, 4]);
        assert_eq!(config.inner_chunk_shape, vec![1, 2, 2]);
        assert_eq!(config.index_location, ShardIndexLocation::End);
        assert!(config.index_crc32c);
        assert_eq!(config.chunks_per_shard().unwrap(), vec![2, 2, 2]);
        // 8 inner chunks * 16 bytes + 4 bytes CRC32C = 132 bytes
        assert_eq!(config.index_byte_len().unwrap(), 132);

        // 1) Direct range-based inner chunk decoding for inner coords (c=1, cy=1, cx=0)
        //    covering c=1, y=2..4, x=0..2 -> indices 16 + [8, 9, 12, 13] = [24, 25, 28, 29]
        let counting = CountingZarrStore::new(mem);
        let decoded_bytes =
            decode_sharded_inner_chunk_bytes(&counting, "0/c/0/0/0", &config, &[1, 1, 0])
                .unwrap()
                .expect("inner chunk should be present");
        let vals: Vec<u16> = decoded_bytes
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        assert_eq!(vals, vec![data[24], data[25], data[28], data[29]]);

        // Full shard was NEVER downloaded; only tail index + single inner chunk range were read!
        assert!(counting.full_gets().is_empty());
        assert_eq!(counting.suffix_gets(), vec![("0/c/0/0/0".to_string(), 132)]);
        assert_eq!(counting.range_gets().len(), 1);
        assert!(
            (counting.bytes_returned() as u64) < shard_len,
            "range reads ({}) must be strictly smaller than full shard ({shard_len})",
            counting.bytes_returned()
        );

        // 2) Corrupt one byte in the shard index -> CRC32C verification MUST reject!
        let mut corrupted_shard = counting.inner.get_bytes("0/c/0/0/0").unwrap().unwrap();
        let corrupt_pos = corrupted_shard.len() - 10;
        corrupted_shard[corrupt_pos] ^= 0xFF;
        let bad_store = InMemoryZarrStore::new();
        bad_store.insert("0/c/0/0/0", corrupted_shard).unwrap();
        let err = read_sharded_inner_chunk_bytes(&bad_store, "0/c/0/0/0", &config, &[1, 1, 0])
            .unwrap_err();
        assert!(
            err.to_string().contains("CRC32C mismatch"),
            "unexpected error: {err}"
        );

        // 3) Empty inner-chunk sentinel (u64::MAX, u64::MAX) returns Ok(None)
        let mut empty_index = Vec::with_capacity(132);
        for _ in 0..8 {
            empty_index.extend_from_slice(&u64::MAX.to_le_bytes());
            empty_index.extend_from_slice(&u64::MAX.to_le_bytes());
        }
        let csum = crc32c(&empty_index);
        empty_index.extend_from_slice(&csum.to_le_bytes());
        let empty_store = InMemoryZarrStore::new();
        empty_store.insert("0/c/0/0/0", empty_index).unwrap();
        assert!(
            read_sharded_inner_chunk_bytes(&empty_store, "0/c/0/0/0", &config, &[0, 0, 0])
                .unwrap()
                .is_none()
        );

        // 4) `read_ome_zarr_region` through CountingZarrStore reads shard via range requests only!
        let (mem2, data2) = build_sharded_v05_memory_store();
        let counting2 = Arc::new(CountingZarrStore::new(mem2));
        let req = OmeZarrRegionRequest::tile_2d(0, 0, 1, 2..4, 2..4);
        let roi = read_ome_zarr_region(counting2.clone(), &req).unwrap();
        assert_eq!(
            roi.pixels,
            PixelBuffer::U16(vec![data2[26], data2[27], data2[30], data2[31]])
        );
        assert!(
            !counting2.full_gets().iter().any(|k| k == "0/c/0/0/0"),
            "read_ome_zarr_region must never full-fetch a sharded chunk"
        );
        assert!(
            !counting2.range_gets().is_empty(),
            "expected partial range read for sharded inner chunk"
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn test_http_range_zarr_store_airgapped_hard_refusal_and_host_allowlist() {
        use std::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let addr = listener.local_addr().unwrap();
        let accepted = Arc::new(AtomicUsize::new(0));
        let accepted_bg = accepted.clone();
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let stop_bg = stop.clone();

        let server = std::thread::spawn(move || {
            while !stop_bg.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok(_) => {
                        accepted_bg.fetch_add(1, Ordering::SeqCst);
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(std::time::Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
        });

        let url = format!("http://{addr}/dataset.zarr");

        // Even when host is listed in allowed_hosts, `airgapped: true` MUST hard-refuse!
        let airgapped_policy = NetworkAccessPolicy {
            airgapped: true,
            allowed_hosts: vec!["127.0.0.1".to_string()],
        };
        let airgapped_store = Arc::new(HttpRangeZarrStore::new(&url, airgapped_policy).unwrap());
        for err in [
            airgapped_store.get_bytes("zarr.json").unwrap_err(),
            airgapped_store
                .get_byte_range("0/c/0/0/0", 0, 16)
                .unwrap_err(),
            airgapped_store.get_suffix("0/c/0/0/0", 16).unwrap_err(),
            airgapped_store.byte_len("zarr.json").unwrap_err(),
            read_ome_zarr_region(
                airgapped_store.clone(),
                &OmeZarrRegionRequest::tile_2d(0, 0, 0, 0..2, 0..2),
            )
            .unwrap_err(),
        ] {
            assert!(
                err.to_string().contains("AIRGAPPED_MODE_BLOCKED"),
                "expected AIRGAPPED_MODE_BLOCKED, got: {err}"
            );
        }

        // S3 URL also hard-refuses under default (airgapped) policy.
        let s3_store = HttpRangeZarrStore::new(
            "s3://my-bio-bucket/organoid.zarr",
            NetworkAccessPolicy::default(),
        )
        .unwrap();
        assert_eq!(s3_store.resolved_host(), "my-bio-bucket.s3.amazonaws.com");
        assert!(s3_store
            .get_bytes("zarr.json")
            .unwrap_err()
            .to_string()
            .contains("AIRGAPPED_MODE_BLOCKED"));

        // Non-airgapped policy without `127.0.0.1` in `allowed_hosts` MUST refuse with HOST_NOT_ALLOWED.
        let restricted_policy = NetworkAccessPolicy::allow_hosts(["s3.example.org"]);
        let restricted_store = HttpRangeZarrStore::new(&url, restricted_policy).unwrap();
        assert!(restricted_store
            .get_byte_range("0/c/0/0/0", 0, 8)
            .unwrap_err()
            .to_string()
            .contains("HOST_NOT_ALLOWED"));

        stop.store(true, Ordering::Relaxed);
        server.join().unwrap();
        assert_eq!(
            accepted.load(Ordering::SeqCst),
            0,
            "Air-Gapped and host-allowlist refusals must never open a TCP connection"
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn test_http_range_zarr_store_loopback_tcp_range_and_sharded_region_read() {
        use std::io::{Read, Write};
        use std::net::TcpListener;

        let (mem, data) = build_sharded_v05_memory_store();
        let mut backing: HashMap<String, Vec<u8>> = HashMap::new();
        for key in ["zarr.json", "0/zarr.json", "0/c/0/0/0"] {
            backing.insert(
                format!("/bucket/sample.zarr/{key}"),
                mem.get_bytes(key).unwrap().unwrap(),
            );
        }
        let backing = Arc::new(backing);
        type RequestLog = Arc<Mutex<Vec<(String, String, Option<String>)>>>;
        let request_log: RequestLog = Arc::new(Mutex::new(Vec::new()));

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let addr = listener.local_addr().unwrap();
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let stop_bg = stop.clone();
        let backing_bg = backing.clone();
        let log_bg = request_log.clone();

        let server = std::thread::spawn(move || {
            while !stop_bg.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(5)));
                        let mut buf = Vec::new();
                        let mut tmp = [0u8; 2048];
                        loop {
                            match stream.read(&mut tmp) {
                                Ok(0) => break,
                                Ok(n) => {
                                    buf.extend_from_slice(&tmp[..n]);
                                    if find_crlf_crlf(&buf).is_some() {
                                        break;
                                    }
                                }
                                Err(_) => break,
                            }
                        }
                        let req_str = String::from_utf8_lossy(&buf);
                        let mut lines = req_str.split("\r\n");
                        let first = lines.next().unwrap_or("");
                        let mut parts = first.split_whitespace();
                        let method = parts.next().unwrap_or("GET").to_string();
                        let path = parts.next().unwrap_or("/").to_string();
                        let mut range_hdr: Option<String> = None;
                        for line in lines {
                            if let Some((k, v)) = line.split_once(':') {
                                if k.eq_ignore_ascii_case("range") {
                                    range_hdr = Some(v.trim().to_string());
                                }
                            }
                        }
                        log_bg.lock().unwrap().push((
                            method.clone(),
                            path.clone(),
                            range_hdr.clone(),
                        ));

                        if let Some(blob) = backing_bg.get(&path) {
                            if method == "HEAD" {
                                let resp = format!(
                                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nAccept-Ranges: bytes\r\nConnection: close\r\n\r\n",
                                    blob.len()
                                );
                                let _ = stream.write_all(resp.as_bytes());
                            } else if let Some(ref rh) = range_hdr {
                                let spec = rh.strip_prefix("bytes=").unwrap_or("");
                                let slice_res = if let Some(suf) = spec.strip_prefix('-') {
                                    let n: usize = suf.parse().unwrap_or(0);
                                    if n <= blob.len() {
                                        let start = blob.len() - n;
                                        Ok((start, blob.len() - 1, &blob[start..]))
                                    } else {
                                        Err(())
                                    }
                                } else if let Some((s, e)) = spec.split_once('-') {
                                    let start: usize = s.parse().unwrap_or(0);
                                    let end: usize = e.parse().unwrap_or(0);
                                    if start <= end && end < blob.len() {
                                        Ok((start, end, &blob[start..=end]))
                                    } else {
                                        Err(())
                                    }
                                } else {
                                    Err(())
                                };
                                match slice_res {
                                    Ok((s, e, slice)) => {
                                        let hdr = format!(
                                            "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {s}-{e}/{}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                            blob.len(),
                                            slice.len()
                                        );
                                        let _ = stream.write_all(hdr.as_bytes());
                                        let _ = stream.write_all(slice);
                                    }
                                    Err(()) => {
                                        let resp = "HTTP/1.1 416 Range Not Satisfiable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                                        let _ = stream.write_all(resp.as_bytes());
                                    }
                                }
                            } else {
                                let hdr = format!(
                                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nAccept-Ranges: bytes\r\nConnection: close\r\n\r\n",
                                    blob.len()
                                );
                                let _ = stream.write_all(hdr.as_bytes());
                                let _ = stream.write_all(blob);
                            }
                        } else {
                            let resp = "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                            let _ = stream.write_all(resp.as_bytes());
                        }
                        let _ = stream.flush();
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(std::time::Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
        });

        let policy = NetworkAccessPolicy::allow_hosts(["127.0.0.1"]);
        // Test S3-compatible URL routed to our local HTTP loopback endpoint!
        let http_store = HttpRangeZarrStore::with_s3_endpoint(
            "s3://bucket/sample.zarr",
            &format!("http://{addr}"),
            policy,
        )
        .unwrap();
        let cached_store = Arc::new(LruCachedZarrStore::new(http_store, 1024 * 1024));

        // 1) Bounded region read over HTTP range requests on a Zarr v3 sharded array
        let req = OmeZarrRegionRequest::tile_2d(0, 0, 1, 2..4, 0..2);
        let roi = read_ome_zarr_region(cached_store.clone(), &req).unwrap();
        assert_eq!(roi.format, DetectedFormat::OmeZarrV05);
        assert_eq!(
            roi.pixels,
            PixelBuffer::U16(vec![data[24], data[25], data[28], data[29]])
        );

        let log_after_first = request_log.lock().unwrap().clone();
        // Verify the shard was NEVER fetched in full — only via HTTP Range requests!
        let shard_reqs: Vec<_> = log_after_first
            .iter()
            .filter(|(_, p, _)| p == "/bucket/sample.zarr/0/c/0/0/0")
            .collect();
        assert!(
            !shard_reqs.is_empty(),
            "expected HTTP range requests against shard"
        );
        assert!(
            shard_reqs.iter().all(|(_, _, r)| r.is_some()),
            "shard must NEVER be fetched without an HTTP Range header: {shard_reqs:?}"
        );
        assert!(
            shard_reqs
                .iter()
                .any(|(_, _, r)| r.as_deref().is_some_and(|s| s.starts_with("bytes=-"))),
            "expected suffix Range request for shard index tail: {shard_reqs:?}"
        );

        // 2) Second identical ROI read MUST be served 100% from LruCachedZarrStore (0 new HTTP calls!)
        let count_before_repeat = request_log.lock().unwrap().len();
        let roi_repeat = read_ome_zarr_region(cached_store.clone(), &req).unwrap();
        assert_eq!(roi_repeat.pixels, roi.pixels);
        assert_eq!(
            request_log.lock().unwrap().len(),
            count_before_repeat,
            "repeated ROI read should be served entirely from LRU cache"
        );

        // 3) Direct `read_sharded_inner_chunk_bytes` over HTTP Range for a DIFFERENT inner chunk
        //    (c=0, cy=0, cx=1) hits cached shard index tail and issues only 1 inner-chunk Range GET!
        let arr_meta: serde_json::Value =
            serde_json::from_slice(&cached_store.get_bytes("0/zarr.json").unwrap().unwrap())
                .unwrap();
        let sharding_cfg = ShardingIndexedConfig::from_zarr_v3_metadata(&arr_meta)
            .unwrap()
            .unwrap();
        let count_before_inner = request_log.lock().unwrap().len();
        let raw_inner = decode_sharded_inner_chunk_bytes(
            cached_store.as_ref(),
            "0/c/0/0/0",
            &sharding_cfg,
            &[0, 0, 1],
        )
        .unwrap()
        .unwrap();
        let inner_u16: Vec<u16> = raw_inner
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        assert_eq!(inner_u16, vec![data[2], data[3], data[6], data[7]]);
        assert_eq!(
            request_log.lock().unwrap().len() - count_before_inner,
            1,
            "cached shard index should require exactly 1 HTTP Range GET for a sibling inner chunk"
        );

        stop.store(true, Ordering::Relaxed);
        server.join().unwrap();
    }

    #[cfg(all(unix, not(target_arch = "wasm32")))]
    #[test]
    fn test_local_fs_zarr_store_rejects_traversal_and_symlinks_on_range_reads() {
        use std::os::unix::fs::symlink;

        let guard = fresh_temp_dir("fs_sec");
        let root = guard.0.join("store.zarr");
        let outside = guard.0.join("secret.txt");
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(&outside, b"top-secret-data").unwrap();
        symlink(&outside, root.join("link.bin")).unwrap();

        let store = LocalFsZarrStore::new(&root).unwrap();
        assert!(store
            .get_bytes("../secret.txt")
            .unwrap_err()
            .to_string()
            .contains("PATH_ESCAPE"));
        assert!(store
            .get_byte_range("../secret.txt", 0, 4)
            .unwrap_err()
            .to_string()
            .contains("PATH_ESCAPE"));
        assert!(store
            .get_bytes("link.bin")
            .unwrap_err()
            .to_string()
            .contains("SYMLINK_REFUSED"));
        assert!(store
            .get_byte_range("link.bin", 0, 4)
            .unwrap_err()
            .to_string()
            .contains("SYMLINK_REFUSED"));
    }
}
