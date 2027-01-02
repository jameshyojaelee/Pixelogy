//! `_pixelogy_native`: PyO3 + Maturin zero-copy NumPy bindings for Pixelogy.
//!
//! Exposes Pixelogy's pure-Rust, zero-JVM bio-imaging codecs (36 formats), multi-resolution
//! pyramid reader, deterministic 2D/3D segmentation, 3D FFT Richardson–Lucy deconvolution,
//! local manuscript forensics scanner, and `.pixelogy-study` cryptographic bundle builder.

use std::collections::BTreeMap;
use std::path::Path;

use numpy::ndarray::{Array2, Array3, ArrayD, IxDyn};
use numpy::{
    IntoPyArray, PyArray2, PyArray3, PyReadonlyArray2, PyReadonlyArray3, PyReadonlyArrayDyn,
    PyUntypedArrayMethods,
};
use pixelogy_codecs::{
    decode_path, encode_tiff_f32, encode_tiff_u16, encode_tiff_u8, inspect_pyramid_levels_path,
    read_pyramid_tile_path, sniff_path, ChannelMeta, DecodedImage, DetectedFormat,
    PhysicalCalibration, PixelBuffer, PyramidLevelInfo, PyramidLevelMeta,
};
use pixelogy_engine::deconv::{
    generate_gaussian_psf_3d, richardson_lucy_3d, BoundaryMode, DeconvParams,
};
use pixelogy_engine::manuscript_scanner::{
    scan_manuscript_panels, ManuscriptPanelInput, ManuscriptScanParams,
};
use pixelogy_engine::microscopy::{
    auto_threshold, connected_components_2d, segment_nuclei_watershed, voronoi_cytoplasmic_rings,
    NucleiWatershedParams, ThresholdMethod,
};
use pixelogy_engine::objects3d::{hash_u32_labels_sha256, segment_and_measure_3d, Objects3dParams};
use pixelogy_engine::provenance::{hash_bytes_blake3, hash_bytes_sha256, hash_decoded_image};
use pixelogy_engine::study::{
    save_study_atomic, verify_study_integrity, StudyBundle, StudyCalibration, StudyManifest,
    StudyMaskPayload, StudyMaskPixels, StudySourceRef,
};
use pyo3::exceptions::{PyIOError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use serde::Serialize;

/// All 36 bio-imaging formats recognized by `pixelogy-codecs` (zero JVM).
const SUPPORTED_FORMATS: [&str; 36] = [
    "tiff",
    "big_tiff",
    "ome_tiff",
    "ome_zarr_v04",
    "ome_zarr_v05",
    "image_j_tiff",
    "image_j_roi",
    "image_j_roi_zip",
    "cytiva_gel",
    "licor_tiff",
    "licor_zip",
    "akoya_qp_tiff",
    "aperio_svs",
    "hamamatsu_ndpi",
    "mirax_mrxs",
    "zeiss_czi",
    "zeiss_lsm",
    "png",
    "jpeg",
    "gif",
    "bmp",
    "dicom",
    "nifti",
    "avi",
    "bio_rad_scn",
    "leica_scn",
    "nikon_nd2",
    "leica_lif",
    "olympus_vsi",
    "olympus_oib",
    "olympus_oir",
    "imaris_ims",
    "nrrd",
    "ann_data_h5ad",
    "spatial_data_zarr",
    "visium_cyt_assist",
];

/// Max file size (32 MiB) for full metadata decode inside `sniff_path_json`.
/// Larger files use lightweight header / pyramid inspection without loading full pixels.
const SNIFF_FULL_DECODE_LIMIT_BYTES: u64 = 32 * 1024 * 1024;

fn map_codec_err(err: pixelogy_codecs::CodecError) -> PyErr {
    match err {
        pixelogy_codecs::CodecError::Io(e) => PyIOError::new_err(e.to_string()),
        other => PyValueError::new_err(other.to_string()),
    }
}

fn map_engine_err(err: pixelogy_engine::EngineError) -> PyErr {
    PyValueError::new_err(err.to_string())
}

fn map_json_err(err: serde_json::Error) -> PyErr {
    PyRuntimeError::new_err(format!("JSON serialization error: {err}"))
}

fn unit_to_um_factor(unit: &str) -> Option<f64> {
    match unit.trim().to_ascii_lowercase().as_str() {
        "um" | "µm" | "μm" | "micrometer" | "micrometers" | "micrometre" | "micrometres"
        | "micron" | "microns" => Some(1.0),
        "nm" | "nanometer" | "nanometers" | "nanometre" | "nanometres" => Some(1e-3),
        "mm" | "millimeter" | "millimeters" | "millimetre" | "millimetres" => Some(1e3),
        "cm" | "centimeter" | "centimeters" => Some(1e4),
        "m" | "meter" | "meters" | "metre" | "metres" => Some(1e6),
        _ => None,
    }
}

#[derive(Debug, Clone, Serialize)]
struct NormalizedCalibration {
    size_x: Option<f64>,
    size_y: Option<f64>,
    size_z: Option<f64>,
    unit: String,
    time_increment_s: Option<f64>,
    source: String,
    um_per_px: Option<f64>,
    voxel_size_um: Option<[f64; 3]>,
    calibrated: bool,
}

fn normalize_calibration(cal: &PhysicalCalibration) -> NormalizedCalibration {
    let factor = unit_to_um_factor(&cal.unit);
    let sx = cal
        .size_x
        .filter(|v| v.is_finite() && *v > 0.0)
        .and_then(|v| factor.map(|f| v * f));
    let sy = cal
        .size_y
        .filter(|v| v.is_finite() && *v > 0.0)
        .and_then(|v| factor.map(|f| v * f));
    let sz = cal
        .size_z
        .filter(|v| v.is_finite() && *v > 0.0)
        .and_then(|v| factor.map(|f| v * f));
    let um_per_px = sx.or(sy);
    let voxel_size_um = um_per_px.map(|dx| [dx, sy.unwrap_or(dx), sz.unwrap_or(dx)]);
    NormalizedCalibration {
        size_x: cal.size_x,
        size_y: cal.size_y,
        size_z: cal.size_z,
        unit: cal.unit.clone(),
        time_increment_s: cal.time_increment_s,
        source: cal.source.clone(),
        um_per_px,
        voxel_size_um,
        calibrated: um_per_px.is_some(),
    }
}

#[derive(Debug, Serialize)]
struct DimensionsInfo {
    t: usize,
    c: usize,
    z: usize,
    y: u32,
    x: u32,
    dimension_order: String,
}

#[derive(Debug, Serialize)]
struct SniffPayload {
    path: String,
    format: DetectedFormat,
    tier: String,
    description: String,
    requires_external_bridge: bool,
    bridge_recommendation: Option<String>,
    dimensions: Option<DimensionsInfo>,
    calibration: Option<NormalizedCalibration>,
    dtype: Option<String>,
    effective_bit_depth: Option<u8>,
    source_pixel_type: Option<pixelogy_codecs::PixelType>,
    channels: Vec<ChannelMeta>,
    pyramid_levels: Vec<PyramidLevelMeta>,
    metadata: BTreeMap<String, String>,
}

#[derive(Debug, Serialize)]
struct ReadImageMetaPayload {
    path: String,
    format: DetectedFormat,
    name: String,
    shape: [usize; 5],
    axes: String,
    dimension_order: String,
    dtype: String,
    source_pixel_type: pixelogy_codecs::PixelType,
    effective_bit_depth: u8,
    um_per_px: Option<f64>,
    voxel_size_um: Option<[f64; 3]>,
    calibration: NormalizedCalibration,
    sha256: String,
    blake3: String,
    provenance: pixelogy_engine::provenance::RawProvenance,
    channels: Vec<ChannelMeta>,
    pyramid_levels: Vec<PyramidLevelMeta>,
    linearization_applied: Option<String>,
    metadata: BTreeMap<String, String>,
    embedded_roi_count: usize,
}

#[derive(Debug, Serialize)]
struct TileMetaPayload {
    level: usize,
    tile_x: u32,
    tile_y: u32,
    width: u32,
    height: u32,
    downsample: f64,
    samples_per_pixel: u16,
    source_pixel_type: pixelogy_codecs::PixelType,
    effective_bit_depth: u8,
    dtype: String,
}

#[derive(Debug, Serialize)]
struct CellMetrics2D {
    label_id: u32,
    area_px: u64,
    area_um2: Option<f64>,
    centroid_x: f64,
    centroid_y: f64,
    centroid_x_um: Option<f64>,
    centroid_y_um: Option<f64>,
    bbox_x: usize,
    bbox_y: usize,
    bbox_w: usize,
    bbox_h: usize,
    perimeter_px: f64,
    circularity: f64,
    equiv_diameter_px: f64,
    equiv_diameter_um: Option<f64>,
    mean_intensity: f64,
    max_intensity: f64,
    min_intensity: f64,
    integrated_intensity: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    ring_area_px: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    ring_mean_intensity: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    nc_ratio: Option<f64>,
}

#[derive(Debug, Serialize)]
struct Segment2dPayload {
    mode: String,
    width: usize,
    height: usize,
    object_count: u32,
    labels_sha256: String,
    um_per_px: Option<f64>,
    metrics: Vec<CellMetrics2D>,
}

#[derive(Debug, Serialize)]
struct Segment3dPayload {
    mode: String,
    width: usize,
    height: usize,
    depth: usize,
    voxel_size_um: [f64; 3],
    threshold_used: f64,
    object_count: u32,
    labels_sha256: String,
    metrics: Vec<pixelogy_engine::objects3d::Object3dMetrics>,
}

#[derive(Debug, Serialize)]
struct DeconvMetricsPayload {
    width: usize,
    height: usize,
    depth: usize,
    iterations_run: usize,
    flux_input: f64,
    flux_output: f64,
    flux_relative_error: f64,
    initial_peak: f64,
    final_peak: f64,
    sharpening_ratio: f64,
    history: Vec<pixelogy_engine::deconv::DeconvIterationMetric>,
}

/// Convert a `DecodedImage` into a C-contiguous `(T, C, Z, Y, X)` NumPy array with minimal/zero copies.
fn decoded_image_to_numpy(
    py: Python<'_>,
    mut img: DecodedImage,
) -> PyResult<(Py<PyAny>, [usize; 5], &'static str)> {
    let width = img.size_x as usize;
    let height = img.size_y as usize;
    let mut size_t = img.size_t.max(1);
    let mut size_c = img.size_c.max(1);
    let mut size_z = img.size_z.max(1);

    for p in &img.planes {
        size_t = size_t.max(p.t + 1);
        let spp = usize::from(p.samples_per_pixel.max(1));
        size_c = size_c.max(p.c + spp);
        size_z = size_z.max(p.z + 1);
    }

    let shape = [size_t, size_c, size_z, height, width];
    let plane_stride = width
        .checked_mul(height)
        .ok_or_else(|| PyValueError::new_err("Image dimensions overflow usize"))?;
    let total_elems = size_t
        .checked_mul(size_c)
        .and_then(|v| v.checked_mul(size_z))
        .and_then(|v| v.checked_mul(plane_stride))
        .ok_or_else(|| PyValueError::new_err("Image 5D tensor size overflows usize"))?;

    // Fast zero-copy path for single-plane grayscale images: move the Vec<T> directly into NumPy.
    if size_t == 1
        && size_c == 1
        && size_z == 1
        && img.planes.len() == 1
        && img.planes[0].samples_per_pixel <= 1
        && img.planes[0].width as usize == width
        && img.planes[0].height as usize == height
        && img.planes[0].pixels.len() == total_elems
    {
        let plane = img.planes.remove(0);
        let dyn_shape = IxDyn(&shape);
        let (arr, dtype_name): (Py<PyAny>, &'static str) = match plane.pixels {
            PixelBuffer::U8(vec) => {
                let a = ArrayD::from_shape_vec(dyn_shape, vec)
                    .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
                (a.into_pyarray(py).into_any().unbind(), "uint8")
            }
            PixelBuffer::U16(vec) => {
                let a = ArrayD::from_shape_vec(dyn_shape, vec)
                    .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
                (a.into_pyarray(py).into_any().unbind(), "uint16")
            }
            PixelBuffer::I16(vec) => {
                let a = ArrayD::from_shape_vec(dyn_shape, vec)
                    .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
                (a.into_pyarray(py).into_any().unbind(), "int16")
            }
            PixelBuffer::F32(vec) => {
                let a = ArrayD::from_shape_vec(dyn_shape, vec)
                    .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
                (a.into_pyarray(py).into_any().unbind(), "float32")
            }
        };
        return Ok((arr, shape, dtype_name));
    }

    // Determine common buffer dtype (promote mixed dtypes to float32).
    let uniform_dtype = if img.planes.is_empty() {
        "uint8"
    } else {
        let first = img.planes[0].pixels.dtype_name();
        if img.planes.iter().all(|p| p.pixels.dtype_name() == first) {
            first
        } else {
            "float32"
        }
    };

    let dyn_shape = IxDyn(&shape);

    macro_rules! assemble_typed {
        ($ty:ty, $variant:path, $dtype_str:expr) => {{
            let mut out: Vec<$ty> = vec![0 as $ty; total_elems];
            for plane in &img.planes {
                let pw = plane.width as usize;
                let ph = plane.height as usize;
                let copy_w = pw.min(width);
                let copy_h = ph.min(height);
                let spp = usize::from(plane.samples_per_pixel.max(1));
                if let $variant(src) = &plane.pixels {
                    if spp == 1 {
                        let base = ((plane.t * size_c + plane.c) * size_z + plane.z) * plane_stride;
                        if copy_w == width
                            && copy_w == pw
                            && copy_h == height
                            && src.len() >= plane_stride
                        {
                            out[base..base + plane_stride].copy_from_slice(&src[..plane_stride]);
                        } else {
                            for y in 0..copy_h {
                                let s0 = y * pw;
                                let d0 = base + y * width;
                                if s0 + copy_w <= src.len() {
                                    out[d0..d0 + copy_w].copy_from_slice(&src[s0..s0 + copy_w]);
                                }
                            }
                        }
                    } else {
                        for s in 0..spp {
                            let c_idx = plane.c + s;
                            if c_idx >= size_c {
                                continue;
                            }
                            let base =
                                ((plane.t * size_c + c_idx) * size_z + plane.z) * plane_stride;
                            for y in 0..copy_h {
                                let d_row = base + y * width;
                                let s_row = y * pw * spp;
                                for x in 0..copy_w {
                                    let si = s_row + x * spp + s;
                                    if si < src.len() {
                                        out[d_row + x] = src[si];
                                    }
                                }
                            }
                        }
                    }
                }
            }
            let a = ArrayD::from_shape_vec(dyn_shape, out)
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
            (a.into_pyarray(py).into_any().unbind(), $dtype_str)
        }};
    }

    let (arr, dtype_name): (Py<PyAny>, &'static str) = match uniform_dtype {
        "uint8" => assemble_typed!(u8, PixelBuffer::U8, "uint8"),
        "uint16" => assemble_typed!(u16, PixelBuffer::U16, "uint16"),
        "int16" => assemble_typed!(i16, PixelBuffer::I16, "int16"),
        _ => {
            // float32 (either native f32 or mixed-plane promotion)
            let mut out = vec![0.0f32; total_elems];
            for plane in &img.planes {
                let pw = plane.width as usize;
                let ph = plane.height as usize;
                let copy_w = pw.min(width);
                let copy_h = ph.min(height);
                let spp = usize::from(plane.samples_per_pixel.max(1));
                let get_f32 = |idx: usize| -> f32 {
                    match &plane.pixels {
                        PixelBuffer::U8(v) => v.get(idx).copied().unwrap_or(0) as f32,
                        PixelBuffer::U16(v) => v.get(idx).copied().unwrap_or(0) as f32,
                        PixelBuffer::I16(v) => v.get(idx).copied().unwrap_or(0) as f32,
                        PixelBuffer::F32(v) => v.get(idx).copied().unwrap_or(0.0),
                    }
                };
                for s in 0..spp {
                    let c_idx = plane.c + s;
                    if c_idx >= size_c {
                        continue;
                    }
                    let base = ((plane.t * size_c + c_idx) * size_z + plane.z) * plane_stride;
                    for y in 0..copy_h {
                        let d_row = base + y * width;
                        let s_row = y * pw * spp;
                        for x in 0..copy_w {
                            out[d_row + x] = get_f32(s_row + x * spp + s);
                        }
                    }
                }
            }
            let a = ArrayD::from_shape_vec(dyn_shape, out)
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
            (a.into_pyarray(py).into_any().unbind(), "float32")
        }
    };

    Ok((arr, shape, dtype_name))
}

/// Convert a `DecodedImage` into a 2D grayscale `Vec<f64>` luminance plane for manuscript forensics.
fn decoded_image_to_gray_f64(img: &DecodedImage) -> Result<(usize, usize, Vec<f64>), PyErr> {
    let w = img.size_x as usize;
    let h = img.size_y as usize;
    if w == 0 || h == 0 || img.planes.is_empty() {
        return Err(PyValueError::new_err(format!(
            "Image '{}' has empty dimensions or zero planes",
            img.name
        )));
    }
    let plane = &img.planes[0];
    let pw = plane.width as usize;
    let ph = plane.height as usize;
    let spp = usize::from(plane.samples_per_pixel.max(1));
    let n = pw * ph;
    let mut gray = vec![0.0f64; n];

    let read_val = |idx: usize| -> f64 {
        match &plane.pixels {
            PixelBuffer::U8(v) => v.get(idx).copied().unwrap_or(0) as f64,
            PixelBuffer::U16(v) => v.get(idx).copied().unwrap_or(0) as f64,
            PixelBuffer::I16(v) => v.get(idx).copied().unwrap_or(0) as f64,
            PixelBuffer::F32(v) => v.get(idx).copied().unwrap_or(0.0) as f64,
        }
    };

    if spp >= 3 {
        // Rec. 709 luminance from interleaved RGB(A)
        for i in 0..n {
            let base = i * spp;
            gray[i] =
                0.2126 * read_val(base) + 0.7152 * read_val(base + 1) + 0.0722 * read_val(base + 2);
        }
    } else if spp == 1
        && img.planes.len() >= 3
        && img.size_c >= 3
        && img.size_z == 1
        && img.size_t == 1
    {
        // Multi-plane RGB fallback if planes 0,1,2 correspond to channels 0,1,2
        let p0 = &img.planes[0].pixels;
        let p1 = &img.planes[1].pixels;
        let p2 = &img.planes[2].pixels;
        let read_p = |buf: &PixelBuffer, idx: usize| -> f64 {
            match buf {
                PixelBuffer::U8(v) => v.get(idx).copied().unwrap_or(0) as f64,
                PixelBuffer::U16(v) => v.get(idx).copied().unwrap_or(0) as f64,
                PixelBuffer::I16(v) => v.get(idx).copied().unwrap_or(0) as f64,
                PixelBuffer::F32(v) => v.get(idx).copied().unwrap_or(0.0) as f64,
            }
        };
        for i in 0..n {
            gray[i] = 0.2126 * read_p(p0, i) + 0.7152 * read_p(p1, i) + 0.0722 * read_p(p2, i);
        }
    } else {
        for i in 0..n {
            gray[i] = read_val(i * spp);
        }
    }
    Ok((pw, ph, gray))
}

fn parse_threshold_method(name: &str) -> PyResult<ThresholdMethod> {
    match name.trim().to_ascii_lowercase().as_str() {
        "otsu" => Ok(ThresholdMethod::Otsu),
        "yen" => Ok(ThresholdMethod::Yen),
        "triangle" => Ok(ThresholdMethod::Triangle),
        "li" => Ok(ThresholdMethod::Li),
        other => Err(PyValueError::new_err(format!(
            "Unsupported threshold_method '{other}' (expected one of: otsu, yen, triangle, li)"
        ))),
    }
}

fn parse_boundary_mode(name: &str) -> PyResult<BoundaryMode> {
    match name.trim().to_ascii_lowercase().as_str() {
        "reflective" | "reflect" => Ok(BoundaryMode::Reflective),
        "reflective_taper" | "taper" => Ok(BoundaryMode::ReflectiveTaper),
        "zero" | "zero_pad" | "zeropad" => Ok(BoundaryMode::ZeroPad),
        "periodic" | "wrap" => Ok(BoundaryMode::Periodic),
        other => Err(PyValueError::new_err(format!(
            "Unsupported boundary mode '{other}' (expected: reflective, reflective_taper, zero_pad, periodic)"
        ))),
    }
}

/// Compute deterministic per-object 2D morphometrics and intensity statistics.
fn compute_cell_metrics_2d(
    image: &[f64],
    labels: &[u32],
    ring_labels: Option<&[u32]>,
    width: usize,
    height: usize,
    max_label: u32,
    um_per_px: Option<f64>,
) -> Vec<CellMetrics2D> {
    let n_labels = max_label as usize;
    if n_labels == 0 {
        return Vec::new();
    }

    let mut area = vec![0u64; n_labels + 1];
    let mut sum_x = vec![0.0f64; n_labels + 1];
    let mut sum_y = vec![0.0f64; n_labels + 1];
    let mut min_x = vec![usize::MAX; n_labels + 1];
    let mut max_x = vec![0usize; n_labels + 1];
    let mut min_y = vec![usize::MAX; n_labels + 1];
    let mut max_y = vec![0usize; n_labels + 1];
    let mut sum_int = vec![0.0f64; n_labels + 1];
    let mut min_int = vec![f64::INFINITY; n_labels + 1];
    let mut max_int = vec![f64::NEG_INFINITY; n_labels + 1];
    let mut boundary_edges = vec![0u64; n_labels + 1];

    let mut ring_area = vec![0u64; n_labels + 1];
    let mut ring_sum_int = vec![0.0f64; n_labels + 1];

    for y in 0..height {
        let row = y * width;
        for x in 0..width {
            let idx = row + x;
            let lbl = labels[idx] as usize;
            let val = image[idx];
            if lbl > 0 && lbl <= n_labels {
                area[lbl] += 1;
                sum_x[lbl] += x as f64;
                sum_y[lbl] += y as f64;
                if x < min_x[lbl] {
                    min_x[lbl] = x;
                }
                if x > max_x[lbl] {
                    max_x[lbl] = x;
                }
                if y < min_y[lbl] {
                    min_y[lbl] = y;
                }
                if y > max_y[lbl] {
                    max_y[lbl] = y;
                }
                sum_int[lbl] += val;
                if val < min_int[lbl] {
                    min_int[lbl] = val;
                }
                if val > max_int[lbl] {
                    max_int[lbl] = val;
                }

                // 4-neighbor perimeter edge count
                let l_u32 = lbl as u32;
                let left_diff = x == 0 || labels[idx - 1] != l_u32;
                let right_diff = x + 1 == width || labels[idx + 1] != l_u32;
                let up_diff = y == 0 || labels[idx - width] != l_u32;
                let down_diff = y + 1 == height || labels[idx + width] != l_u32;
                boundary_edges[lbl] += (left_diff as u64)
                    + (right_diff as u64)
                    + (up_diff as u64)
                    + (down_diff as u64);
            }

            if let Some(rings) = ring_labels {
                let rlbl = rings[idx] as usize;
                if rlbl > 0 && rlbl <= n_labels {
                    ring_area[rlbl] += 1;
                    ring_sum_int[rlbl] += val;
                }
            }
        }
    }

    let mut out = Vec::with_capacity(n_labels);
    let um2 = um_per_px.map(|u| u * u);
    for lbl in 1..=n_labels {
        let a = area[lbl];
        if a == 0 {
            continue;
        }
        let af = a as f64;
        let cx = sum_x[lbl] / af;
        let cy = sum_y[lbl] / af;
        let perim = boundary_edges[lbl] as f64;
        let circularity = if perim > 0.0 {
            (4.0 * std::f64::consts::PI * af / (perim * perim)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let equiv_d = (4.0 * af / std::f64::consts::PI).sqrt();
        let mean_int = sum_int[lbl] / af;

        let (r_area, r_mean, nc_ratio) = if ring_labels.is_some() {
            let ra = ring_area[lbl];
            let rm = if ra > 0 {
                ring_sum_int[lbl] / (ra as f64)
            } else {
                0.0
            };
            let ratio = if rm.abs() > 1e-12 {
                Some(mean_int / rm)
            } else {
                None
            };
            (Some(ra), Some(rm), ratio)
        } else {
            (None, None, None)
        };

        out.push(CellMetrics2D {
            label_id: lbl as u32,
            area_px: a,
            area_um2: um2.map(|u2| af * u2),
            centroid_x: cx,
            centroid_y: cy,
            centroid_x_um: um_per_px.map(|u| cx * u),
            centroid_y_um: um_per_px.map(|u| cy * u),
            bbox_x: min_x[lbl],
            bbox_y: min_y[lbl],
            bbox_w: max_x[lbl] - min_x[lbl] + 1,
            bbox_h: max_y[lbl] - min_y[lbl] + 1,
            perimeter_px: perim,
            circularity,
            equiv_diameter_px: equiv_d,
            equiv_diameter_um: um_per_px.map(|u| equiv_d * u),
            mean_intensity: mean_int,
            max_intensity: max_int[lbl],
            min_intensity: min_int[lbl],
            integrated_intensity: sum_int[lbl],
            ring_area_px: r_area,
            ring_mean_intensity: r_mean,
            nc_ratio,
        });
    }
    out
}

/// Return the list of all 36 supported bio-imaging format identifiers.
#[pyfunction]
fn supported_formats() -> Vec<String> {
    SUPPORTED_FORMATS.iter().map(|s| (*s).to_string()).collect()
}

/// Sniff bio-imaging format, dimensions, and physical calibration metadata without JVM.
#[pyfunction]
#[pyo3(signature = (path, inspect_metadata = true))]
fn sniff_path_json(py: Python<'_>, path: &str, inspect_metadata: bool) -> PyResult<String> {
    let path_owned = path.to_string();
    let payload = py.detach(move || -> PyResult<SniffPayload> {
        let p = Path::new(&path_owned);
        let sniff = sniff_path(p).map_err(map_codec_err)?;

        let mut payload = SniffPayload {
            path: path_owned.clone(),
            format: sniff.format,
            tier: sniff.tier,
            description: sniff.description,
            requires_external_bridge: sniff.requires_external_bridge,
            bridge_recommendation: sniff.bridge_recommendation,
            dimensions: None,
            calibration: None,
            dtype: None,
            effective_bit_depth: None,
            source_pixel_type: None,
            channels: Vec::new(),
            pyramid_levels: Vec::new(),
            metadata: BTreeMap::new(),
        };

        if inspect_metadata
            && !payload.requires_external_bridge
            && payload.format != DetectedFormat::Unknown
        {
            let file_size = std::fs::metadata(p).map(|m| m.len()).unwrap_or(0);
            let is_dir = p.is_dir();

            // Prefer lightweight pyramid inspection for very large regular files.
            if !is_dir && file_size > SNIFF_FULL_DECODE_LIMIT_BYTES {
                if let Ok(levels) = inspect_pyramid_levels_path(p) {
                    if let Some(base) = levels.first() {
                        payload.dimensions = Some(DimensionsInfo {
                            t: 1,
                            c: usize::from(base.samples_per_pixel.max(1)),
                            z: 1,
                            y: base.height,
                            x: base.width,
                            dimension_order: "XYCZT".to_string(),
                        });
                        payload.effective_bit_depth = Some(base.effective_bit_depth);
                        payload.source_pixel_type = Some(base.source_pixel_type);
                        payload.pyramid_levels = levels
                            .iter()
                            .map(|l| PyramidLevelMeta {
                                level: l.level,
                                width: l.width,
                                height: l.height,
                                tile_width: Some(l.tile_width),
                                tile_height: Some(l.tile_height),
                                ifd_index: l.ifd_index,
                            })
                            .collect();
                    }
                }
            } else if let Ok(decoded) = decode_path(p) {
                let summary = decoded.summary();
                payload.dimensions = Some(DimensionsInfo {
                    t: summary.size_t.max(1),
                    c: summary.size_c.max(1),
                    z: summary.size_z.max(1),
                    y: summary.size_y,
                    x: summary.size_x,
                    dimension_order: summary.dimension_order,
                });
                payload.calibration = Some(normalize_calibration(&summary.calibration));
                payload.dtype = Some(summary.buffer_dtype);
                payload.effective_bit_depth = Some(summary.effective_bit_depth);
                payload.source_pixel_type = Some(summary.source_pixel_type);
                payload.channels = summary.channels;
                payload.pyramid_levels = summary.pyramid_levels;
                payload.metadata = summary.metadata;
            }
        }

        Ok(payload)
    })?;

    serde_json::to_string(&payload).map_err(map_json_err)
}

/// Decode a bio-imaging file/store into a contiguous `(T, C, Z, Y, X)` NumPy array + JSON metadata
/// with physical calibration and cryptographic `sha256` / `blake3` raw pixel digests.
#[pyfunction]
fn read_image(py: Python<'_>, path: &str) -> PyResult<(Py<PyAny>, String)> {
    let path_owned = path.to_string();
    let (decoded, provenance) = py.detach(move || {
        let img = decode_path(Path::new(&path_owned)).map_err(map_codec_err)?;
        let prov = hash_decoded_image(&img);
        Ok::<_, PyErr>((img, prov))
    })?;

    let summary = decoded.summary();
    let norm_cal = normalize_calibration(&summary.calibration);
    let (arr, shape, dtype_name) = decoded_image_to_numpy(py, decoded)?;

    let meta = ReadImageMetaPayload {
        path: path.to_string(),
        format: summary.format,
        name: summary.name,
        shape,
        axes: "TCZYX".to_string(),
        dimension_order: summary.dimension_order,
        dtype: dtype_name.to_string(),
        source_pixel_type: summary.source_pixel_type,
        effective_bit_depth: summary.effective_bit_depth,
        um_per_px: norm_cal.um_per_px,
        voxel_size_um: norm_cal.voxel_size_um,
        calibration: norm_cal,
        sha256: provenance.sha256.clone(),
        blake3: provenance.blake3.clone(),
        provenance,
        channels: summary.channels,
        pyramid_levels: summary.pyramid_levels,
        linearization_applied: summary.linearization_applied,
        metadata: summary.metadata,
        embedded_roi_count: summary.embedded_roi_count,
    };
    let meta_json = serde_json::to_string(&meta).map_err(map_json_err)?;
    Ok((arr, meta_json))
}

/// Inspect available pyramid resolution levels for a TIFF/SVS/NDPI/QPTIFF/IMS/image file.
#[pyfunction]
fn inspect_pyramid_json(py: Python<'_>, path: &str) -> PyResult<String> {
    let path_owned = path.to_string();
    let levels: Vec<PyramidLevelInfo> = py.detach(move || {
        inspect_pyramid_levels_path(Path::new(&path_owned)).map_err(map_codec_err)
    })?;
    serde_json::to_string(&levels).map_err(map_json_err)
}

/// Read a single bounded pyramid tile `(level, tx, ty, tile_size)` as a zero-copy NumPy array.
#[pyfunction]
#[pyo3(signature = (path, level, tx, ty, tile_size = 512))]
fn read_pyramid_tile(
    py: Python<'_>,
    path: &str,
    level: usize,
    tx: u32,
    ty: u32,
    tile_size: u32,
) -> PyResult<(Py<PyAny>, String)> {
    let path_owned = path.to_string();
    let tile = py.detach(move || {
        read_pyramid_tile_path(Path::new(&path_owned), level, tx, ty, tile_size)
            .map_err(map_codec_err)
    })?;

    let h = tile.height as usize;
    let w = tile.width as usize;
    let spp = usize::from(tile.samples_per_pixel.max(1));
    let dtype_name = tile.pixels.dtype_name().to_string();
    let dyn_shape = if spp == 1 {
        IxDyn(&[h, w])
    } else {
        IxDyn(&[h, w, spp])
    };

    let arr: Py<PyAny> = match tile.pixels {
        PixelBuffer::U8(vec) => ArrayD::from_shape_vec(dyn_shape, vec)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
            .into_pyarray(py)
            .into_any()
            .unbind(),
        PixelBuffer::U16(vec) => ArrayD::from_shape_vec(dyn_shape, vec)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
            .into_pyarray(py)
            .into_any()
            .unbind(),
        PixelBuffer::I16(vec) => ArrayD::from_shape_vec(dyn_shape, vec)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
            .into_pyarray(py)
            .into_any()
            .unbind(),
        PixelBuffer::F32(vec) => ArrayD::from_shape_vec(dyn_shape, vec)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
            .into_pyarray(py)
            .into_any()
            .unbind(),
    };

    let meta = TileMetaPayload {
        level: tile.level,
        tile_x: tile.tile_x,
        tile_y: tile.tile_y,
        width: tile.width,
        height: tile.height,
        downsample: tile.downsample,
        samples_per_pixel: tile.samples_per_pixel,
        source_pixel_type: tile.source_pixel_type,
        effective_bit_depth: tile.effective_bit_depth,
        dtype: dtype_name,
    };
    let meta_json = serde_json::to_string(&meta).map_err(map_json_err)?;
    Ok((arr, meta_json))
}

/// Deterministic 2D segmentation (`nuclei_classical`, `cytoplasm_rings`, `threshold_cc`).
#[pyfunction]
#[pyo3(signature = (
    image,
    mode = "nuclei_classical",
    threshold_method = "otsu",
    manual_threshold = None,
    h_maxima_h = 1.5,
    edt_smooth_sigma = 1.0,
    min_area_px = 12,
    ring_gap_px = 0.0,
    ring_width_px = 5.0,
    um_per_px = None
))]
#[allow(clippy::too_many_arguments)]
fn segment_2d(
    py: Python<'_>,
    image: PyReadonlyArray2<'_, f64>,
    mode: &str,
    threshold_method: &str,
    manual_threshold: Option<f64>,
    h_maxima_h: f64,
    edt_smooth_sigma: f64,
    min_area_px: usize,
    ring_gap_px: f64,
    ring_width_px: f64,
    um_per_px: Option<f64>,
) -> PyResult<(Py<PyArray2<u32>>, String)> {
    let shape = image.shape();
    let height = shape[0];
    let width = shape[1];
    let t_method = parse_threshold_method(threshold_method)?;
    let mode_norm = mode.trim().to_ascii_lowercase();

    // Zero-copy borrow when C-contiguous; copy only for strided/F-order inputs.
    let owned_buf: Option<Vec<f64>> = if image.as_slice().is_ok() {
        None
    } else {
        Some(image.as_array().iter().copied().collect())
    };
    let slice: &[f64] = match &owned_buf {
        Some(v) => v.as_slice(),
        None => image
            .as_slice()
            .map_err(|e| PyValueError::new_err(e.to_string()))?,
    };

    let (labels, count, metrics) = match mode_norm.as_str() {
        "nuclei_classical" | "nuclei" | "watershed" => {
            let params = NucleiWatershedParams {
                threshold_method: t_method,
                manual_threshold,
                h_maxima_h,
                edt_smooth_sigma,
                min_area_px,
            };
            let (lbls, cnt) =
                segment_nuclei_watershed(slice, width, height, &params).map_err(map_engine_err)?;
            let m = compute_cell_metrics_2d(slice, &lbls, None, width, height, cnt, um_per_px);
            (lbls, cnt, m)
        }
        "cytoplasm_rings" | "cell_rings" => {
            let params = NucleiWatershedParams {
                threshold_method: t_method,
                manual_threshold,
                h_maxima_h,
                edt_smooth_sigma,
                min_area_px,
            };
            let (nuc_lbls, cnt) =
                segment_nuclei_watershed(slice, width, height, &params).map_err(map_engine_err)?;
            let px_um = um_per_px.unwrap_or(1.0);
            let (whole_cell, rings) = voronoi_cytoplasmic_rings(
                &nuc_lbls,
                width,
                height,
                px_um,
                ring_gap_px * px_um,
                ring_width_px.max(1.0) * px_um,
                None,
            )
            .map_err(map_engine_err)?;
            let m = compute_cell_metrics_2d(
                slice,
                &nuc_lbls,
                Some(&rings),
                width,
                height,
                cnt,
                um_per_px,
            );
            (whole_cell, cnt, m)
        }
        "threshold_cc" | "connected_components" => {
            let thresh = match manual_threshold {
                Some(t) => t,
                None => auto_threshold(slice, t_method).map_err(map_engine_err)?,
            };
            let mask: Vec<bool> = slice.iter().map(|&v| v > thresh).collect();
            let (raw_lbls, raw_cnt) = connected_components_2d(&mask, width, height);
            let mut areas = vec![0usize; (raw_cnt as usize) + 1];
            for &l in &raw_lbls {
                if l > 0 {
                    areas[l as usize] += 1;
                }
            }
            let mut remap = vec![0u32; (raw_cnt as usize) + 1];
            let mut next_id = 0u32;
            for old_id in 1..=(raw_cnt as usize) {
                if areas[old_id] >= min_area_px {
                    next_id += 1;
                    remap[old_id] = next_id;
                }
            }
            let lbls: Vec<u32> = raw_lbls.iter().map(|&l| remap[l as usize]).collect();
            let m = compute_cell_metrics_2d(slice, &lbls, None, width, height, next_id, um_per_px);
            (lbls, next_id, m)
        }
        other => {
            return Err(PyValueError::new_err(format!(
                "Unsupported 2D segmentation mode '{other}' (expected: nuclei_classical, cytoplasm_rings, threshold_cc)"
            )));
        }
    };

    let labels_sha256 = hash_u32_labels_sha256(&labels);
    let payload = Segment2dPayload {
        mode: mode_norm,
        width,
        height,
        object_count: count,
        labels_sha256,
        um_per_px,
        metrics,
    };
    let meta_json = serde_json::to_string(&payload).map_err(map_json_err)?;
    let arr = Array2::from_shape_vec((height, width), labels)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
        .into_pyarray(py)
        .unbind();
    Ok((arr, meta_json))
}

/// Deterministic 3D EDT H-maxima watershed segmentation + MorphoLibJ 3D morphometry.
#[pyfunction]
#[pyo3(signature = (
    volume,
    voxel_size_um = [1.0, 1.0, 1.0],
    threshold_method = "otsu",
    manual_threshold = None,
    use_watershed = true,
    h_maxima_h_um = 1.0,
    edt_smooth_sigma_vox = 0.75,
    min_voxel_count = 8,
    pre_smooth_sigma_vox = 0.0
))]
#[allow(clippy::too_many_arguments)]
fn segment_3d(
    py: Python<'_>,
    volume: PyReadonlyArray3<'_, f64>,
    voxel_size_um: [f64; 3],
    threshold_method: &str,
    manual_threshold: Option<f64>,
    use_watershed: bool,
    h_maxima_h_um: f64,
    edt_smooth_sigma_vox: f64,
    min_voxel_count: usize,
    pre_smooth_sigma_vox: f64,
) -> PyResult<(Py<PyArray3<u32>>, String)> {
    let shape = volume.shape();
    let depth = shape[0];
    let height = shape[1];
    let width = shape[2];
    let t_method = parse_threshold_method(threshold_method)?;

    let params = Objects3dParams {
        voxel_size_um,
        threshold_method: t_method,
        manual_threshold,
        use_watershed,
        h_maxima_h_um,
        edt_smooth_sigma_vox,
        min_voxel_count,
        pre_smooth_sigma_vox,
        ..Objects3dParams::default()
    };

    let vol_vec: Vec<f64> = match volume.as_slice() {
        Ok(s) => s.to_vec(),
        Err(_) => volume.as_array().iter().copied().collect(),
    };

    let res = py.detach(move || {
        segment_and_measure_3d(&vol_vec, width, height, depth, &params).map_err(map_engine_err)
    })?;

    let labels_sha256 = hash_u32_labels_sha256(&res.labels);
    let payload = Segment3dPayload {
        mode: "objects_3d".to_string(),
        width: res.width,
        height: res.height,
        depth: res.depth,
        voxel_size_um: res.voxel_size_um,
        threshold_used: res.threshold_used,
        object_count: res.object_count,
        labels_sha256,
        metrics: res.objects,
    };
    let meta_json = serde_json::to_string(&payload).map_err(map_json_err)?;
    let arr = Array3::from_shape_vec((depth, height, width), res.labels)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
        .into_pyarray(py)
        .unbind();
    Ok((arr, meta_json))
}

/// Pure-Rust 3D FFT Richardson–Lucy deconvolution (optional TV regularization).
#[pyfunction]
#[pyo3(signature = (
    volume,
    psf,
    iterations = 10,
    tv_lambda = 0.0,
    tv_eps = 1e-6,
    epsilon = 1e-12,
    boundary = "reflective",
    voxel_size_um = [1.0, 1.0, 1.0],
    stop_rel_tol = 0.0
))]
#[allow(clippy::too_many_arguments)]
fn deconv_3d(
    py: Python<'_>,
    volume: PyReadonlyArray3<'_, f64>,
    psf: PyReadonlyArray3<'_, f64>,
    iterations: usize,
    tv_lambda: f64,
    tv_eps: f64,
    epsilon: f64,
    boundary: &str,
    voxel_size_um: [f64; 3],
    stop_rel_tol: f64,
) -> PyResult<(Py<PyArray3<f64>>, String)> {
    let vshape = volume.shape();
    let depth = vshape[0];
    let height = vshape[1];
    let width = vshape[2];

    let pshape = psf.shape();
    let psf_d = pshape[0];
    let psf_h = pshape[1];
    let psf_w = pshape[2];

    let boundary_mode = parse_boundary_mode(boundary)?;
    let params = DeconvParams {
        iterations,
        tv_lambda,
        tv_eps,
        epsilon,
        boundary: boundary_mode,
        voxel_size_um,
        stop_rel_tol,
    };

    let vol_vec: Vec<f64> = match volume.as_slice() {
        Ok(s) => s.to_vec(),
        Err(_) => volume.as_array().iter().copied().collect(),
    };
    let psf_vec: Vec<f64> = match psf.as_slice() {
        Ok(s) => s.to_vec(),
        Err(_) => psf.as_array().iter().copied().collect(),
    };

    let res = py.detach(move || {
        richardson_lucy_3d(
            &vol_vec, width, height, depth, &psf_vec, psf_w, psf_h, psf_d, &params,
        )
        .map_err(map_engine_err)
    })?;

    let meta = DeconvMetricsPayload {
        width: res.width,
        height: res.height,
        depth: res.depth,
        iterations_run: res.iterations_run,
        flux_input: res.flux_input,
        flux_output: res.flux_output,
        flux_relative_error: res.flux_relative_error,
        initial_peak: res.initial_peak,
        final_peak: res.final_peak,
        sharpening_ratio: res.sharpening_ratio,
        history: res.history,
    };
    let meta_json = serde_json::to_string(&meta).map_err(map_json_err)?;
    let arr = Array3::from_shape_vec((depth, height, width), res.restored)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
        .into_pyarray(py)
        .unbind();
    Ok((arr, meta_json))
}

/// Generate a unit-sum 3D Gaussian PSF `(Z, Y, X)` in pure Rust.
#[pyfunction]
#[pyo3(signature = (size_z, size_y, size_x, sigma_xy, sigma_z))]
fn generate_gaussian_psf_3d_py(
    py: Python<'_>,
    size_z: usize,
    size_y: usize,
    size_x: usize,
    sigma_xy: f64,
    sigma_z: f64,
) -> PyResult<Py<PyArray3<f64>>> {
    let psf = generate_gaussian_psf_3d(size_x, size_y, size_z, sigma_xy, sigma_xy, sigma_z)
        .map_err(map_engine_err)?;
    let arr = Array3::from_shape_vec((size_z, size_y, size_x), psf)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
        .into_pyarray(py)
        .unbind();
    Ok(arr)
}

/// Scan local manuscript image files for dihedral duplications and Western blot splice seams.
#[pyfunction]
#[pyo3(signature = (
    paths,
    folder_groups = None,
    min_ncc = None,
    tile_sizes = None,
    check_splice_seams = true,
    check_intra_panel = true
))]
fn scan_manuscript_paths(
    py: Python<'_>,
    paths: Vec<String>,
    folder_groups: Option<Vec<Option<String>>>,
    min_ncc: Option<f64>,
    tile_sizes: Option<Vec<usize>>,
    check_splice_seams: bool,
    check_intra_panel: bool,
) -> PyResult<String> {
    let report = py.detach(move || -> PyResult<String> {
        let mut panels = Vec::with_capacity(paths.len());
        for (idx, path_str) in paths.iter().enumerate() {
            let decoded = decode_path(Path::new(path_str)).map_err(map_codec_err)?;
            let (w, h, gray) = decoded_image_to_gray_f64(&decoded)?;
            let mut panel = ManuscriptPanelInput::new(path_str.clone(), w, h, gray)
                .with_splice_check(check_splice_seams);
            if let Some(ref groups) = folder_groups {
                if let Some(Some(g)) = groups.get(idx) {
                    panel = panel.with_folder(g.clone());
                }
            }
            panels.push(panel);
        }

        let mut params = ManuscriptScanParams::default();
        if let Some(ncc) = min_ncc {
            params.min_ncc = ncc;
        }
        if let Some(ts) = tile_sizes {
            if !ts.is_empty() {
                params.tile_sizes = ts;
            }
        }
        params.detect_splice_seams = check_splice_seams;
        params.detect_intra_panel = check_intra_panel;

        let report = scan_manuscript_panels(&panels, &params).map_err(map_engine_err)?;
        serde_json::to_string(&report).map_err(map_json_err)
    })?;
    Ok(report)
}

/// Scan in-memory 2D NumPy panel arrays `(panel_id, array_2d, folder_group)` for duplications & splice seams.
#[pyfunction]
#[pyo3(signature = (
    panels,
    min_ncc = None,
    tile_sizes = None,
    check_splice_seams = true,
    check_intra_panel = true
))]
fn scan_manuscript_arrays(
    py: Python<'_>,
    panels: Vec<(String, PyReadonlyArray2<'_, f64>, Option<String>)>,
    min_ncc: Option<f64>,
    tile_sizes: Option<Vec<usize>>,
    check_splice_seams: bool,
    check_intra_panel: bool,
) -> PyResult<String> {
    let mut rust_panels = Vec::with_capacity(panels.len());
    for (panel_id, arr, folder) in panels {
        let shape = arr.shape();
        let h = shape[0];
        let w = shape[1];
        let pixels: Vec<f64> = match arr.as_slice() {
            Ok(s) => s.to_vec(),
            Err(_) => arr.as_array().iter().copied().collect(),
        };
        let mut p =
            ManuscriptPanelInput::new(panel_id, w, h, pixels).with_splice_check(check_splice_seams);
        if let Some(f) = folder {
            p = p.with_folder(f);
        }
        rust_panels.push(p);
    }

    py.detach(move || {
        let mut params = ManuscriptScanParams::default();
        if let Some(ncc) = min_ncc {
            params.min_ncc = ncc;
        }
        if let Some(ts) = tile_sizes {
            if !ts.is_empty() {
                params.tile_sizes = ts;
            }
        }
        params.detect_splice_seams = check_splice_seams;
        params.detect_intra_panel = check_intra_panel;

        let report = scan_manuscript_panels(&rust_panels, &params).map_err(map_engine_err)?;
        serde_json::to_string(&report).map_err(map_json_err)
    })
}

/// Write a 2D `(H, W)` or 3D `(H, W, S)` uint8 NumPy array to a pure-Rust TIFF file.
#[pyfunction]
#[pyo3(signature = (path, data, description = None))]
fn write_tiff_u8(
    path: &str,
    data: PyReadonlyArrayDyn<'_, u8>,
    description: Option<&str>,
) -> PyResult<()> {
    let shape = data.shape();
    let (h, w, spp) = match shape.len() {
        2 => (shape[0], shape[1], 1usize),
        3 => (shape[0], shape[1], shape[2]),
        n => {
            return Err(PyValueError::new_err(format!(
                "write_tiff_u8 expects 2D (H,W) or 3D (H,W,S) array, got {n}D"
            )));
        }
    };
    let buf: Vec<u8> = match data.as_slice() {
        Ok(s) => s.to_vec(),
        Err(_) => data.as_array().iter().copied().collect(),
    };
    let bytes =
        encode_tiff_u8(w as u32, h as u32, spp as u16, &buf, description).map_err(map_codec_err)?;
    std::fs::write(path, bytes).map_err(|e| PyIOError::new_err(e.to_string()))?;
    Ok(())
}

/// Write a 2D `(H, W)` or 3D `(H, W, S)` uint16 NumPy array to a pure-Rust TIFF file.
#[pyfunction]
#[pyo3(signature = (path, data, description = None))]
fn write_tiff_u16(
    path: &str,
    data: PyReadonlyArrayDyn<'_, u16>,
    description: Option<&str>,
) -> PyResult<()> {
    let shape = data.shape();
    let (h, w, spp) = match shape.len() {
        2 => (shape[0], shape[1], 1usize),
        3 => (shape[0], shape[1], shape[2]),
        n => {
            return Err(PyValueError::new_err(format!(
                "write_tiff_u16 expects 2D (H,W) or 3D (H,W,S) array, got {n}D"
            )));
        }
    };
    let buf: Vec<u16> = match data.as_slice() {
        Ok(s) => s.to_vec(),
        Err(_) => data.as_array().iter().copied().collect(),
    };
    let bytes = encode_tiff_u16(w as u32, h as u32, spp as u16, &buf, description)
        .map_err(map_codec_err)?;
    std::fs::write(path, bytes).map_err(|e| PyIOError::new_err(e.to_string()))?;
    Ok(())
}

/// Write a 2D `(H, W)` or 3D `(H, W, S)` float32 NumPy array to a pure-Rust TIFF file.
#[pyfunction]
#[pyo3(signature = (path, data, description = None))]
fn write_tiff_f32(
    path: &str,
    data: PyReadonlyArrayDyn<'_, f32>,
    description: Option<&str>,
) -> PyResult<()> {
    let shape = data.shape();
    let (h, w, spp) = match shape.len() {
        2 => (shape[0], shape[1], 1usize),
        3 => (shape[0], shape[1], shape[2]),
        n => {
            return Err(PyValueError::new_err(format!(
                "write_tiff_f32 expects 2D (H,W) or 3D (H,W,S) array, got {n}D"
            )));
        }
    };
    let buf: Vec<f32> = match data.as_slice() {
        Ok(s) => s.to_vec(),
        Err(_) => data.as_array().iter().copied().collect(),
    };
    let bytes = encode_tiff_f32(w as u32, h as u32, spp as u16, &buf, description)
        .map_err(map_codec_err)?;
    std::fs::write(path, bytes).map_err(|e| PyIOError::new_err(e.to_string()))?;
    Ok(())
}

/// Atomically create a cryptographically sealed `.pixelogy-study` (`pixelogy-study-v1`) workspace.
#[pyfunction]
#[pyo3(signature = (
    dir,
    study_id,
    title,
    created_utc,
    source_path = None,
    mask_u16 = None,
    mask_id = None,
    description = None
))]
#[allow(clippy::too_many_arguments)]
fn create_study_bundle(
    dir: &str,
    study_id: &str,
    title: &str,
    created_utc: &str,
    source_path: Option<&str>,
    mask_u16: Option<PyReadonlyArray2<'_, u16>>,
    mask_id: Option<&str>,
    description: Option<&str>,
) -> PyResult<String> {
    let mut manifest = StudyManifest::new(study_id, title, created_utc).map_err(map_engine_err)?;
    if let Some(desc) = description {
        manifest.description = desc.to_string();
    }

    let mut source_id = "source_0".to_string();
    if let Some(sp) = source_path {
        let p = Path::new(sp);
        let raw_bytes = std::fs::read(p).map_err(|e| PyIOError::new_err(e.to_string()))?;
        let sha256 = hash_bytes_sha256(&raw_bytes);
        let blake3 = hash_bytes_blake3(&raw_bytes);
        let byte_len = raw_bytes.len() as u64;
        let sniff = sniff_path(p).map_err(map_codec_err)?;
        let (dims, cal) = match decode_path(p) {
            Ok(img) => {
                let nc = normalize_calibration(&img.calibration);
                (
                    [
                        img.size_x as usize,
                        img.size_y as usize,
                        img.size_z.max(1),
                        img.size_t.max(1),
                        img.size_c.max(1),
                    ],
                    StudyCalibration {
                        um_per_px: nc.um_per_px,
                        voxel_size_um: nc.voxel_size_um,
                        calibrated: nc.calibrated,
                    },
                )
            }
            Err(_) => (
                [0, 0, 1, 1, 1],
                StudyCalibration {
                    um_per_px: None,
                    voxel_size_um: None,
                    calibrated: false,
                },
            ),
        };
        let format_str = serde_json::to_value(sniff.format)
            .ok()
            .and_then(|v| v.as_str().map(str::to_string))
            .unwrap_or_else(|| "unknown".to_string());
        source_id = "source_0".to_string();
        manifest.sources.push(StudySourceRef {
            source_id: source_id.clone(),
            path: sp.to_string(),
            format: format_str,
            sha256,
            blake3,
            byte_len,
            dimensions_xyztc: dims,
            calibration: cal,
            read_only: true,
        });
    }

    let mut masks = Vec::new();
    if let Some(m) = mask_u16 {
        let shape = m.shape();
        let h = shape[0] as u32;
        let w = shape[1] as u32;
        let pixels: Vec<u16> = match m.as_slice() {
            Ok(s) => s.to_vec(),
            Err(_) => m.as_array().iter().copied().collect(),
        };
        masks.push(StudyMaskPayload {
            mask_id: mask_id.unwrap_or("labels_0").to_string(),
            source_id,
            pixels: StudyMaskPixels::U16 {
                width: w,
                height: h,
                pixels,
            },
        });
    }

    let bundle = StudyBundle {
        manifest,
        masks,
        tables: Vec::new(),
        exports: Vec::new(),
    };
    let saved = save_study_atomic(Path::new(dir), &bundle).map_err(map_engine_err)?;
    serde_json::to_string(&saved).map_err(map_json_err)
}

/// Cryptographically verify a `.pixelogy-study` directory using the Rust kernel.
#[pyfunction]
fn verify_study_dir(dir: &str) -> PyResult<String> {
    let report = verify_study_integrity(Path::new(dir)).map_err(map_engine_err)?;
    serde_json::to_string(&report).map_err(map_json_err)
}

/// Compute canonical SHA-256 and BLAKE3 hashes of raw bytes (used by study bridges).
#[pyfunction]
fn hash_bytes_hex(data: &[u8]) -> (String, String) {
    (hash_bytes_sha256(data), hash_bytes_blake3(data))
}

#[pymodule]
fn _pixelogy_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_function(wrap_pyfunction!(supported_formats, m)?)?;
    m.add_function(wrap_pyfunction!(sniff_path_json, m)?)?;
    m.add_function(wrap_pyfunction!(read_image, m)?)?;
    m.add_function(wrap_pyfunction!(inspect_pyramid_json, m)?)?;
    m.add_function(wrap_pyfunction!(read_pyramid_tile, m)?)?;
    m.add_function(wrap_pyfunction!(segment_2d, m)?)?;
    m.add_function(wrap_pyfunction!(segment_3d, m)?)?;
    m.add_function(wrap_pyfunction!(deconv_3d, m)?)?;
    m.add_function(wrap_pyfunction!(generate_gaussian_psf_3d_py, m)?)?;
    m.add_function(wrap_pyfunction!(scan_manuscript_paths, m)?)?;
    m.add_function(wrap_pyfunction!(scan_manuscript_arrays, m)?)?;
    m.add_function(wrap_pyfunction!(write_tiff_u8, m)?)?;
    m.add_function(wrap_pyfunction!(write_tiff_u16, m)?)?;
    m.add_function(wrap_pyfunction!(write_tiff_f32, m)?)?;
    m.add_function(wrap_pyfunction!(create_study_bundle, m)?)?;
    m.add_function(wrap_pyfunction!(verify_study_dir, m)?)?;
    m.add_function(wrap_pyfunction!(hash_bytes_hex, m)?)?;
    Ok(())
}
