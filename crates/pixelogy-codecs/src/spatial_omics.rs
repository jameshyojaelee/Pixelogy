//! Clean-room, pure-Rust, `#![forbid(unsafe_code)]` spatial omics loaders:
//! - **10x Visium CytAssist (Space Ranger 2)**: `tissue_positions.csv` / `tissue_positions_list.csv`,
//!   `scalefactors_json.json`, `filtered_feature_bc_matrix.h5` (via `crate::hdf5`) or Matrix Market
//!   (`.mtx` / `.mtx.gz` + `features.tsv[.gz]` + `barcodes.tsv[.gz]`)
//! - **AnnData `.h5ad`**: CSR/CSC sparse or dense `X`, `raw/X`, distinct `layers/*`, `obs`, `var`,
//!   `obsm/spatial`, `uns/spatial` scale factors & embedded tissue images
//! - **SpatialData `.zarr` / 10x Xenium**: `zarrs` metadata, tables, coordinates, and polygon shapes
//!
//! Raw UMI counts are always kept strictly distinct from normalized expression layers.

use crate::error::CodecError;
use crate::hdf5::{self, Hdf5File};
use crate::tiff_io::MAX_DECODED_IMAGE_BYTES;
use crate::types::{
    ChannelMeta, DecodedImage, DetectedFormat, ImagePlane, PhysicalCalibration, PixelBuffer,
    PixelType,
};
use flate2::read::GzDecoder;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::io::{Cursor, Read};
use std::sync::Arc;
use zarrs::array::Array;
use zarrs::group::Group;
use zarrs_storage::ReadableStorageTraits;

const MAX_SPATIAL_OBS: usize = 2_000_000;
const MAX_SPATIAL_VARS: usize = 500_000;
const MAX_SPATIAL_NNZ: usize = 50_000_000;

// ============================================================================
// Public Data Model (JSON-Serializable for CLI / MCP / Web Studio)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpatialModality {
    VisiumCytAssist,
    AnnDataH5ad,
    SpatialDataZarr,
    Xenium,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MatrixStorageKind {
    Csr,
    Csc,
    Dense,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpatialExpressionMatrix {
    pub name: String,
    pub n_obs: usize,
    pub n_vars: usize,
    pub storage: MatrixStorageKind,
    /// Explicitly distinguishes integer raw UMI counts from normalized/log-transformed values.
    pub is_raw_counts: bool,
    pub data: Vec<f64>,
    pub indices: Vec<u32>,
    pub indptr: Vec<u64>,
}

impl SpatialExpressionMatrix {
    /// Extract column `var_idx` across all `n_obs` observations.
    pub fn column_values(&self, var_idx: usize) -> Result<Vec<f64>, CodecError> {
        if var_idx >= self.n_vars {
            return Err(CodecError::OutOfBounds);
        }
        let mut out = vec![0.0f64; self.n_obs];
        match self.storage {
            MatrixStorageKind::Dense => {
                for (obs_i, slot) in out.iter_mut().enumerate() {
                    let idx = obs_i
                        .checked_mul(self.n_vars)
                        .and_then(|v| v.checked_add(var_idx))
                        .ok_or(CodecError::OutOfBounds)?;
                    *slot = *self.data.get(idx).ok_or(CodecError::OutOfBounds)?;
                }
            }
            MatrixStorageKind::Csc => {
                let start =
                    usize::try_from(*self.indptr.get(var_idx).ok_or(CodecError::OutOfBounds)?)
                        .map_err(|_| CodecError::OutOfBounds)?;
                let end = usize::try_from(
                    *self
                        .indptr
                        .get(var_idx + 1)
                        .ok_or(CodecError::OutOfBounds)?,
                )
                .map_err(|_| CodecError::OutOfBounds)?;
                if end > self.indices.len() || end > self.data.len() || start > end {
                    return Err(CodecError::OutOfBounds);
                }
                for k in start..end {
                    let obs_i = self.indices[k] as usize;
                    if obs_i < self.n_obs {
                        out[obs_i] = self.data[k];
                    }
                }
            }
            MatrixStorageKind::Csr => {
                for (obs_i, slot) in out.iter_mut().enumerate() {
                    let start =
                        usize::try_from(*self.indptr.get(obs_i).ok_or(CodecError::OutOfBounds)?)
                            .map_err(|_| CodecError::OutOfBounds)?;
                    let end = usize::try_from(
                        *self.indptr.get(obs_i + 1).ok_or(CodecError::OutOfBounds)?,
                    )
                    .map_err(|_| CodecError::OutOfBounds)?;
                    if end > self.indices.len() || end > self.data.len() || start > end {
                        return Err(CodecError::OutOfBounds);
                    }
                    // Scan row (indices may or may not be sorted)
                    for k in start..end {
                        if self.indices[k] as usize == var_idx {
                            *slot = self.data[k];
                            break;
                        }
                    }
                }
            }
        }
        Ok(out)
    }

    /// Number of stored non-zero (or dense) values.
    pub fn nnz(&self) -> usize {
        self.data.len()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpatialSpot {
    pub barcode: String,
    pub x: f64,
    pub y: f64,
    pub z: Option<f64>,
    pub in_tissue: Option<bool>,
    pub array_row: Option<i64>,
    pub array_col: Option<i64>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SpatialScaleFactors {
    pub spot_diameter_fullres: Option<f64>,
    pub tissue_hires_scalef: Option<f64>,
    pub tissue_lowres_scalef: Option<f64>,
    pub fiducial_diameter_fullres: Option<f64>,
    pub regist_target_img_scalef: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpatialPolygon {
    pub id: String,
    pub centroid: [f64; 2],
    pub radius: Option<f64>,
    pub vertices: Vec<[f64; 2]>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpatialOmicsDataset {
    pub name: String,
    pub modality: SpatialModality,
    pub n_obs: usize,
    pub n_vars: usize,
    pub barcodes: Vec<String>,
    pub var_names: Vec<String>,
    pub var_ids: Vec<String>,
    pub spots: Vec<SpatialSpot>,
    pub scale_factors: Option<SpatialScaleFactors>,
    /// Primary matrix `X` (e.g. AnnData `X` or Visium counts).
    pub primary_matrix: Option<SpatialExpressionMatrix>,
    /// Explicitly separated raw UMI counts (Visium raw/filtered counts, AnnData `raw/X`, or `layers/counts`).
    pub raw_counts: Option<SpatialExpressionMatrix>,
    /// Strictly separate named expression layers (e.g. `layers/log1p`, `layers/normalized`).
    pub layers: BTreeMap<String, SpatialExpressionMatrix>,
    pub obs_columns: BTreeMap<String, Vec<String>>,
    pub polygons: Vec<SpatialPolygon>,
    pub metadata: BTreeMap<String, String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpatialGeneVector {
    pub gene_name: String,
    pub gene_id: Option<String>,
    pub var_index: usize,
    pub layer_name: String,
    pub is_raw_counts: bool,
    pub barcodes: Vec<String>,
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub values: Vec<f64>,
    pub min: f64,
    pub max: f64,
    pub mean: f64,
    pub nonzero_count: usize,
}

/// Query expression values for `gene_name` across all observations/spots in `dataset`.
///
/// Layer selection:
/// - `None`: prefers `primary_matrix`, falling back to `raw_counts`.
/// - `Some("raw")` / `Some("raw_counts")`: selects `raw_counts` exclusively.
/// - `Some("X")`: selects `primary_matrix` exclusively.
/// - `Some(layer_name)`: selects `layers[layer_name]` exclusively.
pub fn query_gene_expression(
    dataset: &SpatialOmicsDataset,
    gene_name: &str,
    layer: Option<&str>,
) -> Result<SpatialGeneVector, CodecError> {
    let target = gene_name.trim();
    if target.is_empty() {
        return Err(CodecError::MalformedHeader(
            "Gene name cannot be empty".to_string(),
        ));
    }

    let var_index = dataset
        .var_names
        .iter()
        .position(|g| g == target)
        .or_else(|| dataset.var_ids.iter().position(|id| id == target))
        .or_else(|| {
            dataset
                .var_names
                .iter()
                .position(|g| g.eq_ignore_ascii_case(target))
        })
        .or_else(|| {
            dataset
                .var_ids
                .iter()
                .position(|id| id.eq_ignore_ascii_case(target))
        })
        .ok_or_else(|| {
            CodecError::MalformedHeader(format!("Gene '{target}' not found in spatial dataset"))
        })?;

    let matrix = match layer {
        None => dataset
            .primary_matrix
            .as_ref()
            .or(dataset.raw_counts.as_ref())
            .ok_or_else(|| {
                CodecError::MalformedHeader(
                    "Spatial dataset contains no expression matrix".to_string(),
                )
            })?,
        Some("raw") | Some("raw_counts") => dataset.raw_counts.as_ref().ok_or_else(|| {
            CodecError::MalformedHeader("Spatial dataset has no raw_counts matrix".to_string())
        })?,
        Some("X") => dataset.primary_matrix.as_ref().ok_or_else(|| {
            CodecError::MalformedHeader("Spatial dataset has no primary X matrix".to_string())
        })?,
        Some(other) => dataset.layers.get(other).ok_or_else(|| {
            CodecError::MalformedHeader(format!("Spatial dataset layer '{other}' not found"))
        })?,
    };

    let values = matrix.column_values(var_index)?;
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    let mut sum = 0.0f64;
    let mut nonzero_count = 0usize;
    for &v in &values {
        if v.is_finite() {
            if v < min_v {
                min_v = v;
            }
            if v > max_v {
                max_v = v;
            }
            sum += v;
            if v != 0.0 {
                nonzero_count += 1;
            }
        }
    }
    if !min_v.is_finite() {
        min_v = 0.0;
        max_v = 0.0;
    }
    let mean = if values.is_empty() {
        0.0
    } else {
        sum / (values.len() as f64)
    };

    let (barcodes, x, y) = if dataset.spots.len() == values.len() {
        (
            dataset.spots.iter().map(|s| s.barcode.clone()).collect(),
            dataset.spots.iter().map(|s| s.x).collect(),
            dataset.spots.iter().map(|s| s.y).collect(),
        )
    } else {
        let spot_map: HashMap<&str, (f64, f64)> = dataset
            .spots
            .iter()
            .map(|s| (s.barcode.as_str(), (s.x, s.y)))
            .collect();
        let mut xs = Vec::with_capacity(dataset.barcodes.len());
        let mut ys = Vec::with_capacity(dataset.barcodes.len());
        for bc in &dataset.barcodes {
            let (sx, sy) = spot_map
                .get(bc.as_str())
                .copied()
                .unwrap_or((f64::NAN, f64::NAN));
            xs.push(sx);
            ys.push(sy);
        }
        (dataset.barcodes.clone(), xs, ys)
    };

    Ok(SpatialGeneVector {
        gene_name: dataset
            .var_names
            .get(var_index)
            .cloned()
            .unwrap_or_else(|| target.to_string()),
        gene_id: dataset.var_ids.get(var_index).cloned(),
        var_index,
        layer_name: matrix.name.clone(),
        is_raw_counts: matrix.is_raw_counts,
        barcodes,
        x,
        y,
        values,
        min: min_v,
        max: max_v,
        mean,
        nonzero_count,
    })
}

// ============================================================================
// Sniffing Helpers
// ============================================================================

/// Returns `true` if `bytes` is an HDF5 AnnData `.h5ad` file (root contains `X` and `obs`/`var`).
pub fn is_h5ad_hdf5(bytes: &[u8]) -> bool {
    if !hdf5::is_hdf5_magic(bytes) {
        return false;
    }
    let Ok(h5) = Hdf5File::open(bytes) else {
        return false;
    };
    let Ok(children) = h5.list_children("/") else {
        return false;
    };
    let has_obs_or_var = children.iter().any(|c| c == "obs" || c == "var");
    let has_x = children.iter().any(|c| c == "X");
    let is_anndata_attr = h5
        .read_attr_string("/", "encoding-type")
        .ok()
        .flatten()
        .is_some_and(|s| s.eq_ignore_ascii_case("anndata"));
    is_anndata_attr || (has_x && has_obs_or_var)
}

/// Returns `true` if `bytes` is a 10x Genomics feature-barcode HDF5 matrix (`matrix/barcodes` + `matrix/features`).
pub fn is_10x_feature_h5(bytes: &[u8]) -> bool {
    if !hdf5::is_hdf5_magic(bytes) {
        return false;
    }
    let Ok(h5) = Hdf5File::open(bytes) else {
        return false;
    };
    h5.exists("/matrix/barcodes") && h5.exists("/matrix/data") && h5.exists("/matrix/indptr")
}

#[cfg(not(target_arch = "wasm32"))]
pub fn is_visium_cytassist_dir(path: &std::path::Path) -> bool {
    if !path.is_dir() {
        return false;
    }
    let spatial = path.join("spatial");
    spatial.join("tissue_positions.csv").is_file()
        || spatial.join("tissue_positions_list.csv").is_file()
        || spatial.join("scalefactors_json.json").is_file()
        || (path.join("tissue_positions.csv").is_file()
            && path.join("scalefactors_json.json").is_file())
}

#[cfg(not(target_arch = "wasm32"))]
pub fn is_spatialdata_zarr_dir(path: &std::path::Path) -> bool {
    if !path.is_dir() {
        return false;
    }
    let has_zarr_root = path.join("zarr.json").is_file()
        || path.join(".zattrs").is_file()
        || path.join(".zgroup").is_file();
    if !has_zarr_root {
        return false;
    }
    for meta_name in ["zarr.json", ".zattrs"] {
        let p = path.join(meta_name);
        if p.is_file() {
            if let Ok(txt) = std::fs::read_to_string(&p) {
                if txt.contains("spatialdata_attrs") {
                    return true;
                }
            }
        }
    }
    (path.join("tables").is_dir() || path.join("shapes").is_dir() || path.join("points").is_dir())
        && !path.join("0").is_dir()
}

// ============================================================================
// 1. AnnData `.h5ad` Loader (via `crate::hdf5`)
// ============================================================================

fn infer_raw_counts_flag(name: &str, data: &[f64]) -> bool {
    let lower = name.to_ascii_lowercase();
    if lower.contains("log")
        || lower.contains("norm")
        || lower.contains("scale")
        || lower.contains("sct")
    {
        return false;
    }
    if lower == "counts" || lower == "raw" || lower == "raw_counts" || lower == "raw/x" {
        return true;
    }
    if data.is_empty() {
        return false;
    }
    let sample_n = data.len().min(4096);
    data[..sample_n]
        .iter()
        .all(|&v| v.is_finite() && v >= 0.0 && (v - v.round()).abs() < 1e-9)
}

fn read_h5_matrix(
    h5: &Hdf5File<'_>,
    path: &str,
    label: &str,
    force_raw_flag: Option<bool>,
) -> Result<SpatialExpressionMatrix, CodecError> {
    if h5.is_dataset(path) {
        let (shape, data) = h5.read_dataset_f64(path)?;
        if shape.len() != 2 {
            return Err(CodecError::MalformedHeader(format!(
                "Expected 2D matrix at '{path}', got shape {shape:?}"
            )));
        }
        let n_obs = usize::try_from(shape[0]).map_err(|_| CodecError::OutOfBounds)?;
        let n_vars = usize::try_from(shape[1]).map_err(|_| CodecError::OutOfBounds)?;
        if n_obs > MAX_SPATIAL_OBS || n_vars > MAX_SPATIAL_VARS {
            return Err(CodecError::OutOfBounds);
        }
        let is_raw = force_raw_flag.unwrap_or_else(|| infer_raw_counts_flag(label, &data));
        return Ok(SpatialExpressionMatrix {
            name: label.to_string(),
            n_obs,
            n_vars,
            storage: MatrixStorageKind::Dense,
            is_raw_counts: is_raw,
            data,
            indices: Vec::new(),
            indptr: Vec::new(),
        });
    }

    // Sparse group (`csr_matrix` or `csc_matrix`)
    let enc_type = h5
        .read_attr_string(path, "encoding-type")
        .ok()
        .flatten()
        .unwrap_or_default()
        .to_ascii_lowercase();

    let (_dshape, data) = h5.read_dataset_f64(&format!("{path}/data"))?;
    let (_ishape, indices_i64) = h5.read_dataset_i64(&format!("{path}/indices"))?;
    let (_pshape, indptr_i64) = h5.read_dataset_i64(&format!("{path}/indptr"))?;

    if data.len() > MAX_SPATIAL_NNZ || indices_i64.len() != data.len() {
        return Err(CodecError::OutOfBounds);
    }

    let indices: Vec<u32> = indices_i64
        .into_iter()
        .map(|v| u32::try_from(v).map_err(|_| CodecError::OutOfBounds))
        .collect::<Result<_, _>>()?;
    let indptr: Vec<u64> = indptr_i64
        .into_iter()
        .map(|v| u64::try_from(v).map_err(|_| CodecError::OutOfBounds))
        .collect::<Result<_, _>>()?;

    let shape_str = h5
        .read_attr_string(path, "shape")
        .ok()
        .flatten()
        .unwrap_or_default();
    let shape_vals: Vec<usize> = shape_str
        .split([',', ' '])
        .filter_map(|t| t.trim().parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v >= 0.0)
        .map(|v| v.round() as usize)
        .collect();

    let storage = if enc_type.contains("csc") {
        MatrixStorageKind::Csc
    } else {
        MatrixStorageKind::Csr
    };

    let (n_obs, n_vars) = if shape_vals.len() >= 2 {
        (shape_vals[0], shape_vals[1])
    } else {
        let major = indptr.len().saturating_sub(1);
        let max_minor = indices
            .iter()
            .copied()
            .max()
            .map(|m| m as usize + 1)
            .unwrap_or(0);
        if storage == MatrixStorageKind::Csc {
            (max_minor, major)
        } else {
            (major, max_minor)
        }
    };

    if n_obs > MAX_SPATIAL_OBS || n_vars > MAX_SPATIAL_VARS {
        return Err(CodecError::OutOfBounds);
    }
    let is_raw = force_raw_flag.unwrap_or_else(|| infer_raw_counts_flag(label, &data));

    Ok(SpatialExpressionMatrix {
        name: label.to_string(),
        n_obs,
        n_vars,
        storage,
        is_raw_counts: is_raw,
        data,
        indices,
        indptr,
    })
}

fn read_h5_string_or_categorical(h5: &Hdf5File<'_>, path: &str) -> Result<Vec<String>, CodecError> {
    if h5.is_dataset(path) {
        if let Ok(strs) = h5.read_dataset_strings(path) {
            return Ok(strs);
        }
        let (_, vals) = h5.read_dataset_f64(path)?;
        return Ok(vals.into_iter().map(|v| format!("{v}")).collect());
    }
    // AnnData categorical group: `categories` + `codes`
    let cats_path = format!("{path}/categories");
    let codes_path = format!("{path}/codes");
    if h5.is_dataset(&cats_path) && h5.is_dataset(&codes_path) {
        let cats = h5.read_dataset_strings(&cats_path)?;
        let (_, codes) = h5.read_dataset_i64(&codes_path)?;
        let mut out = Vec::with_capacity(codes.len());
        for c in codes {
            if c < 0 {
                out.push(String::new());
            } else {
                out.push(cats.get(c as usize).cloned().unwrap_or_default());
            }
        }
        return Ok(out);
    }
    Err(CodecError::MalformedHeader(format!(
        "Cannot read AnnData column at '{path}'"
    )))
}

fn read_anndata_df_index(h5: &Hdf5File<'_>, group_path: &str) -> Vec<String> {
    let idx_col = h5
        .read_attr_string(group_path, "_index")
        .ok()
        .flatten()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "_index".to_string());
    for candidate in [idx_col.as_str(), "_index", "index"] {
        let full = format!("{group_path}/{candidate}");
        if let Ok(v) = read_h5_string_or_categorical(h5, &full) {
            return v;
        }
    }
    Vec::new()
}

/// Load an AnnData `.h5ad` dataset from in-memory bytes (works on native and `wasm32`).
pub fn load_h5ad_bytes(bytes: &[u8], name: &str) -> Result<SpatialOmicsDataset, CodecError> {
    let h5 = Hdf5File::open(bytes)?;

    let primary_matrix = if h5.exists("/X") {
        Some(read_h5_matrix(&h5, "/X", "X", None)?)
    } else {
        None
    };

    let mut raw_counts = if h5.exists("/raw/X") {
        Some(read_h5_matrix(&h5, "/raw/X", "raw/X", Some(true))?)
    } else {
        None
    };

    let mut layers = BTreeMap::new();
    if h5.is_group("/layers") {
        for layer_name in h5.list_children("/layers")? {
            let lpath = format!("/layers/{layer_name}");
            if let Ok(mat) = read_h5_matrix(&h5, &lpath, &layer_name, None) {
                if raw_counts.is_none() && mat.is_raw_counts && layer_name == "counts" {
                    raw_counts = Some(mat.clone());
                }
                layers.insert(layer_name, mat);
            }
        }
    }

    if raw_counts.is_none() {
        if let Some(ref pm) = primary_matrix {
            if pm.is_raw_counts {
                raw_counts = Some(pm.clone());
            }
        }
    }

    let barcodes = if h5.exists("/obs") {
        read_anndata_df_index(&h5, "/obs")
    } else {
        Vec::new()
    };

    let mut var_names = if h5.exists("/var") {
        read_anndata_df_index(&h5, "/var")
    } else {
        Vec::new()
    };
    let mut var_ids = var_names.clone();

    if h5.is_group("/var") {
        if let Ok(var_children) = h5.list_children("/var") {
            for sym_col in ["gene_symbols", "feature_name", "gene_name"] {
                if var_children.iter().any(|c| c == sym_col) {
                    if let Ok(syms) = read_h5_string_or_categorical(&h5, &format!("/var/{sym_col}"))
                    {
                        if syms.len() == var_names.len() || var_names.is_empty() {
                            var_names = syms;
                        }
                    }
                    break;
                }
            }
            for id_col in ["gene_ids", "ensembl_id", "feature_id"] {
                if var_children.iter().any(|c| c == id_col) {
                    if let Ok(ids) = read_h5_string_or_categorical(&h5, &format!("/var/{id_col}")) {
                        if ids.len() == var_names.len() {
                            var_ids = ids;
                        }
                    }
                    break;
                }
            }
        }
    }

    let mut obs_columns = BTreeMap::new();
    if h5.is_group("/obs") {
        let idx_name = h5
            .read_attr_string("/obs", "_index")
            .ok()
            .flatten()
            .unwrap_or_else(|| "_index".to_string());
        if let Ok(obs_children) = h5.list_children("/obs") {
            for col in obs_children.into_iter().take(64) {
                if col == idx_name || col == "_index" || col == "__categories" {
                    continue;
                }
                if let Ok(vals) = read_h5_string_or_categorical(&h5, &format!("/obs/{col}")) {
                    obs_columns.insert(col, vals);
                }
            }
        }
    }

    let n_obs = primary_matrix
        .as_ref()
        .map(|m| m.n_obs)
        .or_else(|| raw_counts.as_ref().map(|m| m.n_obs))
        .unwrap_or(barcodes.len());
    let n_vars = primary_matrix
        .as_ref()
        .map(|m| m.n_vars)
        .or_else(|| raw_counts.as_ref().map(|m| m.n_vars))
        .unwrap_or(var_names.len());

    let barcodes_final = if barcodes.len() == n_obs {
        barcodes
    } else {
        (0..n_obs).map(|i| format!("obs_{i}")).collect()
    };
    let var_names_final = if var_names.len() == n_vars {
        var_names
    } else {
        (0..n_vars).map(|i| format!("var_{i}")).collect()
    };
    let var_ids_final = if var_ids.len() == n_vars {
        var_ids
    } else {
        var_names_final.clone()
    };

    // Spatial coordinates from `obsm/spatial`
    let mut spots = Vec::with_capacity(n_obs);
    if h5.is_dataset("/obsm/spatial") {
        let (shape, coords) = h5.read_dataset_f64("/obsm/spatial")?;
        if shape.len() == 2 && shape[0] as usize == n_obs && shape[1] >= 2 {
            let dim = shape[1] as usize;
            for i in 0..n_obs {
                let x = coords[i * dim];
                let y = coords[i * dim + 1];
                let z = (dim >= 3).then(|| coords[i * dim + 2]);
                spots.push(SpatialSpot {
                    barcode: barcodes_final[i].clone(),
                    x,
                    y,
                    z,
                    in_tissue: None,
                    array_row: None,
                    array_col: None,
                });
            }
        }
    }

    // Scale factors & embedded image metadata from `uns/spatial/<lib_id>`
    let mut scale_factors = None;
    let mut metadata = BTreeMap::new();
    if h5.is_group("/uns/spatial") {
        if let Ok(libs) = h5.list_children("/uns/spatial") {
            if let Some(lib_id) = libs.first() {
                metadata.insert("spatial.library_id".to_string(), lib_id.clone());
                let sf_path = format!("/uns/spatial/{lib_id}/scalefactors");
                if h5.is_group(&sf_path) {
                    let read_sf = |key: &str| -> Option<f64> {
                        h5.read_dataset_f64(&format!("{sf_path}/{key}"))
                            .ok()
                            .and_then(|(_, v)| v.into_iter().next())
                            .filter(|v| v.is_finite())
                    };
                    scale_factors = Some(SpatialScaleFactors {
                        spot_diameter_fullres: read_sf("spot_diameter_fullres"),
                        tissue_hires_scalef: read_sf("tissue_hires_scalef"),
                        tissue_lowres_scalef: read_sf("tissue_lowres_scalef"),
                        fiducial_diameter_fullres: read_sf("fiducial_diameter_fullres"),
                        regist_target_img_scalef: read_sf("regist_target_img_scalef"),
                    });
                }
                let imgs_path = format!("/uns/spatial/{lib_id}/images");
                if h5.is_group(&imgs_path) {
                    if let Ok(img_names) = h5.list_children(&imgs_path) {
                        metadata.insert("spatial.embedded_images".to_string(), img_names.join(","));
                    }
                }
            }
        }
    }

    metadata.insert("spatial.n_obs".to_string(), n_obs.to_string());
    metadata.insert("spatial.n_vars".to_string(), n_vars.to_string());
    metadata.insert("spatial.layer_count".to_string(), layers.len().to_string());

    Ok(SpatialOmicsDataset {
        name: name.to_string(),
        modality: SpatialModality::AnnDataH5ad,
        n_obs,
        n_vars,
        barcodes: barcodes_final,
        var_names: var_names_final,
        var_ids: var_ids_final,
        spots,
        scale_factors,
        primary_matrix,
        raw_counts,
        layers,
        obs_columns,
        polygons: Vec::new(),
        metadata,
    })
}

#[cfg(not(target_arch = "wasm32"))]
pub fn load_h5ad_path(path: &std::path::Path) -> Result<SpatialOmicsDataset, CodecError> {
    let (file, file_len) = crate::ome::open_regular_file_no_follow(path)?;
    let bytes = crate::ome::read_bounded_open_file(file, file_len, MAX_DECODED_IMAGE_BYTES)?;
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("dataset.h5ad");
    load_h5ad_bytes(&bytes, name)
}

/// Decode an embedded Visium/spatial tissue image inside an AnnData `.h5ad`
/// (`uns/spatial/<lib>/images/hires` or `lowres`) into a `DecodedImage`.
pub fn decode_h5ad_embedded_image(bytes: &[u8], name: &str) -> Result<DecodedImage, CodecError> {
    let h5 = Hdf5File::open(bytes)?;
    if h5.is_group("/uns/spatial") {
        for lib_id in h5.list_children("/uns/spatial")? {
            let imgs_path = format!("/uns/spatial/{lib_id}/images");
            if !h5.is_group(&imgs_path) {
                continue;
            }
            let img_names = h5.list_children(&imgs_path)?;
            for pref in ["hires", "lowres"] {
                if img_names.iter().any(|n| n == pref) {
                    let ds_path = format!("{imgs_path}/{pref}");
                    let (shape, _dt, raw) = h5.read_dataset_raw(&ds_path)?;
                    if shape.len() == 2 || shape.len() == 3 {
                        let h = u32::try_from(shape[0]).map_err(|_| CodecError::OutOfBounds)?;
                        let w = u32::try_from(shape[1]).map_err(|_| CodecError::OutOfBounds)?;
                        let spp = if shape.len() == 3 {
                            u16::try_from(shape[2]).map_err(|_| CodecError::OutOfBounds)?
                        } else {
                            1
                        };
                        let n_samples = (w as usize)
                            .checked_mul(h as usize)
                            .and_then(|v| v.checked_mul(usize::from(spp)))
                            .ok_or(CodecError::OutOfBounds)?;
                        let (source_pixel_type, effective_bit_depth, pixels) = if raw.len()
                            == n_samples
                        {
                            (PixelType::U8, 8, PixelBuffer::U8(raw))
                        } else {
                            let (_, vals) = h5.read_dataset_f64(&ds_path)?;
                            let max_v = vals.iter().copied().fold(0.0f64, f64::max);
                            if max_v <= 1.0 + 1e-6 {
                                (
                                    PixelType::U8,
                                    8,
                                    PixelBuffer::U8(
                                        vals.into_iter()
                                            .map(|v| (v * 255.0).round().clamp(0.0, 255.0) as u8)
                                            .collect(),
                                    ),
                                )
                            } else {
                                (
                                    PixelType::F32,
                                    32,
                                    PixelBuffer::F32(vals.into_iter().map(|v| v as f32).collect()),
                                )
                            }
                        };
                        let mut metadata = BTreeMap::new();
                        metadata.insert("spatial.library_id".to_string(), lib_id);
                        metadata.insert("spatial.image_key".to_string(), pref.to_string());
                        return Ok(DecodedImage {
                            format: DetectedFormat::AnnDataH5ad,
                            name: name.to_string(),
                            size_x: w,
                            size_y: h,
                            size_z: 1,
                            size_c: 1,
                            size_t: 1,
                            dimension_order: "XYCZT".to_string(),
                            source_pixel_type,
                            effective_bit_depth,
                            calibration: PhysicalCalibration {
                                size_x: None,
                                size_y: None,
                                size_z: None,
                                unit: "px".to_string(),
                                time_increment_s: None,
                                source: "anndata_uns_spatial".to_string(),
                            },
                            channels: vec![ChannelMeta {
                                index: 0,
                                id: "H5AD:Image:0".to_string(),
                                name: if spp >= 3 {
                                    "Tissue RGB".to_string()
                                } else {
                                    "Tissue".to_string()
                                },
                                color_hex: None,
                                excitation_nm: None,
                                emission_nm: None,
                                fluorophore: None,
                                exposure_ms: None,
                                display_min: None,
                                display_max: None,
                            }],
                            pyramid_levels: Vec::new(),
                            planes: vec![ImagePlane {
                                c: 0,
                                z: 0,
                                t: 0,
                                width: w,
                                height: h,
                                samples_per_pixel: spp,
                                source_pixel_type,
                                effective_bit_depth,
                                pixels,
                                label: Some(pref.to_string()),
                            }],
                            linearization_applied: None,
                            metadata,
                            embedded_rois: Vec::new(),
                        });
                    }
                }
            }
        }
    }
    Err(CodecError::UnsupportedFormat(
        "AnnData .h5ad contains no embedded tissue raster image; use `spatial_omics::load_h5ad_bytes` for expression matrices"
            .to_string(),
    ))
}

// ============================================================================
// 2. 10x Visium CytAssist (Space Ranger 2) Loader
// ============================================================================

/// Load a 10x Genomics feature-barcode HDF5 matrix (`filtered_feature_bc_matrix.h5`) from bytes.
///
/// 10x stores CSC with shape `(n_genes, n_barcodes)`, which is byte-identical to CSR with shape
/// `(n_barcodes, n_genes)` (`n_obs` rows x `n_vars` cols). Raw UMI counts are placed in `raw_counts`.
pub fn load_10x_h5_bytes(bytes: &[u8], name: &str) -> Result<SpatialOmicsDataset, CodecError> {
    let h5 = Hdf5File::open(bytes)?;

    let root_group = if h5.is_group("/matrix") {
        "/matrix".to_string()
    } else {
        let children = h5.list_children("/")?;
        let first = children.into_iter().next().ok_or_else(|| {
            CodecError::MalformedHeader("10x HDF5 file has no root matrix group".to_string())
        })?;
        format!("/{first}")
    };

    let barcodes = h5.read_dataset_strings(&format!("{root_group}/barcodes"))?;
    let (var_ids, var_names) = if h5.is_group(&format!("{root_group}/features")) {
        let ids = h5
            .read_dataset_strings(&format!("{root_group}/features/id"))
            .unwrap_or_default();
        let names = h5
            .read_dataset_strings(&format!("{root_group}/features/name"))
            .unwrap_or_else(|_| ids.clone());
        (ids, names)
    } else {
        let ids = h5
            .read_dataset_strings(&format!("{root_group}/genes"))
            .unwrap_or_default();
        let names = h5
            .read_dataset_strings(&format!("{root_group}/gene_names"))
            .unwrap_or_else(|_| ids.clone());
        (ids, names)
    };

    let (_, shape_vals) = h5.read_dataset_i64(&format!("{root_group}/shape"))?;
    if shape_vals.len() != 2 {
        return Err(CodecError::MalformedHeader(
            "10x HDF5 matrix/shape must have 2 elements".to_string(),
        ));
    }
    let n_vars = usize::try_from(shape_vals[0]).map_err(|_| CodecError::OutOfBounds)?;
    let n_obs = usize::try_from(shape_vals[1]).map_err(|_| CodecError::OutOfBounds)?;
    if n_obs > MAX_SPATIAL_OBS || n_vars > MAX_SPATIAL_VARS {
        return Err(CodecError::OutOfBounds);
    }

    let (_, data) = h5.read_dataset_f64(&format!("{root_group}/data"))?;
    let (_, indices_i64) = h5.read_dataset_i64(&format!("{root_group}/indices"))?;
    let (_, indptr_i64) = h5.read_dataset_i64(&format!("{root_group}/indptr"))?;
    if data.len() > MAX_SPATIAL_NNZ || indices_i64.len() != data.len() {
        return Err(CodecError::OutOfBounds);
    }
    if indptr_i64.len() != n_obs + 1 {
        return Err(CodecError::MalformedHeader(format!(
            "10x HDF5 indptr length {} does not match n_barcodes + 1 ({})",
            indptr_i64.len(),
            n_obs + 1
        )));
    }

    let indices: Vec<u32> = indices_i64
        .into_iter()
        .map(|v| u32::try_from(v).map_err(|_| CodecError::OutOfBounds))
        .collect::<Result<_, _>>()?;
    let indptr: Vec<u64> = indptr_i64
        .into_iter()
        .map(|v| u64::try_from(v).map_err(|_| CodecError::OutOfBounds))
        .collect::<Result<_, _>>()?;

    // 10x CSC (n_genes, n_barcodes) == CSR (n_barcodes, n_genes) with zero data copy!
    let raw_mat = SpatialExpressionMatrix {
        name: "raw_counts".to_string(),
        n_obs,
        n_vars,
        storage: MatrixStorageKind::Csr,
        is_raw_counts: true,
        data,
        indices,
        indptr,
    };

    let mut metadata = BTreeMap::new();
    metadata.insert("visium.source".to_string(), "10x_feature_bc_h5".to_string());
    metadata.insert("spatial.n_obs".to_string(), n_obs.to_string());
    metadata.insert("spatial.n_vars".to_string(), n_vars.to_string());

    Ok(SpatialOmicsDataset {
        name: name.to_string(),
        modality: SpatialModality::VisiumCytAssist,
        n_obs,
        n_vars,
        barcodes,
        var_names,
        var_ids,
        spots: Vec::new(),
        scale_factors: None,
        primary_matrix: Some(raw_mat.clone()),
        raw_counts: Some(raw_mat),
        layers: BTreeMap::new(),
        obs_columns: BTreeMap::new(),
        polygons: Vec::new(),
        metadata,
    })
}

/// Parse Space Ranger 2 `tissue_positions.csv` (headered) or Space Ranger 1
/// `tissue_positions_list.csv` (headerless) into `Vec<SpatialSpot>`.
pub fn parse_visium_tissue_positions_csv(csv_text: &str) -> Result<Vec<SpatialSpot>, CodecError> {
    let mut spots = Vec::new();
    for (idx, raw_line) in csv_text.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let cols: Vec<&str> = line.split(',').map(str::trim).collect();
        if cols.len() < 6 {
            continue;
        }
        if idx == 0 && cols[0].eq_ignore_ascii_case("barcode") {
            continue;
        }
        let barcode = cols[0].trim_matches('"').to_string();
        let in_tissue = cols[1].parse::<i64>().ok().map(|v| v != 0);
        let array_row = cols[2].parse::<i64>().ok();
        let array_col = cols[3].parse::<i64>().ok();
        // Visium convention: pxl_row_in_fullres is Y, pxl_col_in_fullres is X
        let pxl_row = cols[4].parse::<f64>().map_err(|_| {
            CodecError::MalformedHeader(format!("Invalid Visium pxl_row on line {}", idx + 1))
        })?;
        let pxl_col = cols[5].parse::<f64>().map_err(|_| {
            CodecError::MalformedHeader(format!("Invalid Visium pxl_col on line {}", idx + 1))
        })?;
        spots.push(SpatialSpot {
            barcode,
            x: pxl_col,
            y: pxl_row,
            z: None,
            in_tissue,
            array_row,
            array_col,
        });
    }
    Ok(spots)
}

/// Parse `scalefactors_json.json`.
pub fn parse_visium_scalefactors_json(json_text: &str) -> Result<SpatialScaleFactors, CodecError> {
    let val: serde_json::Value = serde_json::from_str(json_text).map_err(|e| {
        CodecError::MalformedHeader(format!("Invalid Visium scalefactors JSON: {e}"))
    })?;
    Ok(SpatialScaleFactors {
        spot_diameter_fullres: val.get("spot_diameter_fullres").and_then(|v| v.as_f64()),
        tissue_hires_scalef: val.get("tissue_hires_scalef").and_then(|v| v.as_f64()),
        tissue_lowres_scalef: val.get("tissue_lowres_scalef").and_then(|v| v.as_f64()),
        fiducial_diameter_fullres: val
            .get("fiducial_diameter_fullres")
            .and_then(|v| v.as_f64()),
        regist_target_img_scalef: val.get("regist_target_img_scalef").and_then(|v| v.as_f64()),
    })
}

/// Parse Matrix Market (`.mtx` or `.mtx.gz`, 1-based `(gene_row, barcode_col, value)` COO)
/// into a CSR `(n_obs, n_vars)` `SpatialExpressionMatrix`.
pub fn parse_matrix_market_bytes(
    bytes: &[u8],
    is_gzip: bool,
) -> Result<SpatialExpressionMatrix, CodecError> {
    let text = if is_gzip || (bytes.len() >= 2 && bytes[0] == 0x1F && bytes[1] == 0x8B) {
        let mut dec = GzDecoder::new(Cursor::new(bytes));
        let mut raw = Vec::new();
        (&mut dec)
            .take((MAX_DECODED_IMAGE_BYTES as u64).saturating_add(1))
            .read_to_end(&mut raw)
            .map_err(|e| CodecError::MalformedHeader(format!("MTX gzip decode failed: {e}")))?;
        if raw.len() > MAX_DECODED_IMAGE_BYTES {
            return Err(CodecError::OutOfBounds);
        }
        String::from_utf8(raw).map_err(|_| {
            CodecError::MalformedHeader("MTX file contains invalid UTF-8".to_string())
        })?
    } else {
        std::str::from_utf8(bytes)
            .map_err(|_| {
                CodecError::MalformedHeader("MTX file contains invalid UTF-8".to_string())
            })?
            .to_string()
    };

    let mut lines = text.lines();
    let header_line = lines
        .next()
        .ok_or_else(|| CodecError::MalformedHeader("Empty Matrix Market file".to_string()))?;
    if !header_line.starts_with("%%MatrixMarket") {
        return Err(CodecError::MalformedHeader(
            "Missing %%MatrixMarket header".to_string(),
        ));
    }

    let mut dims_line: Option<&str> = None;
    for l in lines.by_ref() {
        let t = l.trim();
        if t.is_empty() || t.starts_with('%') {
            continue;
        }
        dims_line = Some(t);
        break;
    }
    let dims_str = dims_line.ok_or_else(|| {
        CodecError::MalformedHeader("Matrix Market missing dimensions line".to_string())
    })?;
    let dims: Vec<usize> = dims_str
        .split_whitespace()
        .map(|t| t.parse::<usize>())
        .collect::<Result<_, _>>()
        .map_err(|_| CodecError::MalformedHeader("Invalid Matrix Market dimensions".to_string()))?;
    if dims.len() < 3 {
        return Err(CodecError::MalformedHeader(
            "Matrix Market dimensions require rows cols nnz".to_string(),
        ));
    }
    let (n_vars, n_obs, nnz) = (dims[0], dims[1], dims[2]);
    if n_obs > MAX_SPATIAL_OBS || n_vars > MAX_SPATIAL_VARS || nnz > MAX_SPATIAL_NNZ {
        return Err(CodecError::OutOfBounds);
    }

    let mut rows_entries: Vec<Vec<(u32, f64)>> = vec![Vec::new(); n_obs];
    for l in lines {
        let t = l.trim();
        if t.is_empty() || t.starts_with('%') {
            continue;
        }
        let mut parts = t.split_whitespace();
        let r1: usize = parts
            .next()
            .and_then(|s| s.parse().ok())
            .ok_or_else(|| CodecError::MalformedHeader("Invalid MTX row index".to_string()))?;
        let c1: usize = parts
            .next()
            .and_then(|s| s.parse().ok())
            .ok_or_else(|| CodecError::MalformedHeader("Invalid MTX col index".to_string()))?;
        let val: f64 = parts.next().and_then(|s| s.parse().ok()).unwrap_or(1.0);
        if r1 == 0 || c1 == 0 || r1 > n_vars || c1 > n_obs {
            return Err(CodecError::OutOfBounds);
        }
        rows_entries[c1 - 1].push(((r1 - 1) as u32, val));
    }

    let mut indptr = Vec::with_capacity(n_obs + 1);
    let mut indices = Vec::with_capacity(nnz);
    let mut data = Vec::with_capacity(nnz);
    indptr.push(0u64);
    for mut row in rows_entries {
        row.sort_by_key(|(v, _)| *v);
        for (v, val) in row {
            indices.push(v);
            data.push(val);
        }
        indptr.push(indices.len() as u64);
    }

    let is_raw = infer_raw_counts_flag("raw_counts", &data);
    Ok(SpatialExpressionMatrix {
        name: "raw_counts".to_string(),
        n_obs,
        n_vars,
        storage: MatrixStorageKind::Csr,
        is_raw_counts: is_raw,
        data,
        indices,
        indptr,
    })
}

#[cfg(not(target_arch = "wasm32"))]
fn read_text_or_gz(path: &std::path::Path) -> Result<String, CodecError> {
    let (file, file_len) = crate::ome::open_regular_file_no_follow(path)?;
    let raw = crate::ome::read_bounded_open_file(file, file_len, MAX_DECODED_IMAGE_BYTES)?;
    if raw.len() >= 2 && raw[0] == 0x1F && raw[1] == 0x8B {
        let mut dec = GzDecoder::new(Cursor::new(&raw));
        let mut out = Vec::new();
        (&mut dec)
            .take((MAX_DECODED_IMAGE_BYTES as u64).saturating_add(1))
            .read_to_end(&mut out)
            .map_err(|e| CodecError::MalformedHeader(format!("Gzip text decode failed: {e}")))?;
        if out.len() > MAX_DECODED_IMAGE_BYTES {
            return Err(CodecError::OutOfBounds);
        }
        String::from_utf8(out).map_err(|_| {
            CodecError::MalformedHeader("Invalid UTF-8 in gzipped TSV/CSV".to_string())
        })
    } else {
        String::from_utf8(raw)
            .map_err(|_| CodecError::MalformedHeader("Invalid UTF-8 in TSV/CSV".to_string()))
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn reject_symlink_dir(path: &std::path::Path) -> Result<(), CodecError> {
    match std::fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_symlink() => Err(CodecError::MalformedHeader(format!(
            "Refusing symlinked directory '{}'",
            path.display()
        ))),
        _ => Ok(()),
    }
}

/// Load a 10x Visium CytAssist (Space Ranger 2) output directory on native platforms.
#[cfg(not(target_arch = "wasm32"))]
pub fn load_visium_cytassist_path(
    dir: &std::path::Path,
) -> Result<SpatialOmicsDataset, CodecError> {
    reject_symlink_dir(dir)?;
    reject_symlink_dir(&dir.join("spatial"))?;
    reject_symlink_dir(&dir.join("filtered_feature_bc_matrix"))?;
    reject_symlink_dir(&dir.join("raw_feature_bc_matrix"))?;

    let name = dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("visium_cytassist");

    // 1. Load expression matrix: prefer filtered_feature_bc_matrix.h5, then raw, then MTX directory
    let mut dataset = if let Some(h5_path) = [
        dir.join("filtered_feature_bc_matrix.h5"),
        dir.join("raw_feature_bc_matrix.h5"),
        dir.join("cell_feature_matrix.h5"),
    ]
    .into_iter()
    .find(|p| p.is_file())
    {
        let (file, file_len) = crate::ome::open_regular_file_no_follow(&h5_path)?;
        let bytes = crate::ome::read_bounded_open_file(file, file_len, MAX_DECODED_IMAGE_BYTES)?;
        load_10x_h5_bytes(&bytes, name)?
    } else {
        // Matrix Market directory
        let mtx_dir = [
            dir.join("filtered_feature_bc_matrix"),
            dir.join("raw_feature_bc_matrix"),
            dir.to_path_buf(),
        ]
        .into_iter()
        .find(|d| d.join("matrix.mtx.gz").is_file() || d.join("matrix.mtx").is_file())
        .ok_or_else(|| {
            CodecError::MalformedHeader(
                "Visium directory missing feature-barcode .h5 or matrix.mtx[.gz]".to_string(),
            )
        })?;

        let mtx_path = if mtx_dir.join("matrix.mtx.gz").is_file() {
            mtx_dir.join("matrix.mtx.gz")
        } else {
            mtx_dir.join("matrix.mtx")
        };
        let (mfile, mlen) = crate::ome::open_regular_file_no_follow(&mtx_path)?;
        let mbytes = crate::ome::read_bounded_open_file(mfile, mlen, MAX_DECODED_IMAGE_BYTES)?;
        let raw_mat = parse_matrix_market_bytes(
            &mbytes,
            mtx_path.extension().and_then(|e| e.to_str()) == Some("gz"),
        )?;

        let bc_path = if mtx_dir.join("barcodes.tsv.gz").is_file() {
            mtx_dir.join("barcodes.tsv.gz")
        } else {
            mtx_dir.join("barcodes.tsv")
        };
        let barcodes: Vec<String> = read_text_or_gz(&bc_path)?
            .lines()
            .map(|l| l.trim().to_string())
            .filter(|l| !l.is_empty())
            .collect();

        let feat_path = [
            mtx_dir.join("features.tsv.gz"),
            mtx_dir.join("features.tsv"),
            mtx_dir.join("genes.tsv.gz"),
            mtx_dir.join("genes.tsv"),
        ]
        .into_iter()
        .find(|p| p.is_file())
        .ok_or_else(|| {
            CodecError::MalformedHeader(
                "Visium MTX directory missing features.tsv[.gz]".to_string(),
            )
        })?;

        let mut var_ids = Vec::new();
        let mut var_names = Vec::new();
        for line in read_text_or_gz(&feat_path)?.lines() {
            let t = line.trim();
            if t.is_empty() {
                continue;
            }
            let cols: Vec<&str> = t.split('\t').collect();
            let id = cols.first().copied().unwrap_or("").to_string();
            let gname = cols.get(1).copied().unwrap_or(&id).to_string();
            var_ids.push(id);
            var_names.push(gname);
        }

        let mut metadata = BTreeMap::new();
        metadata.insert("visium.source".to_string(), "10x_matrix_market".to_string());
        metadata.insert("spatial.n_obs".to_string(), raw_mat.n_obs.to_string());
        metadata.insert("spatial.n_vars".to_string(), raw_mat.n_vars.to_string());

        SpatialOmicsDataset {
            name: name.to_string(),
            modality: SpatialModality::VisiumCytAssist,
            n_obs: raw_mat.n_obs,
            n_vars: raw_mat.n_vars,
            barcodes,
            var_names,
            var_ids,
            spots: Vec::new(),
            scale_factors: None,
            primary_matrix: Some(raw_mat.clone()),
            raw_counts: Some(raw_mat),
            layers: BTreeMap::new(),
            obs_columns: BTreeMap::new(),
            polygons: Vec::new(),
            metadata,
        }
    };

    // 2. Attach tissue_positions.csv (Space Ranger 2) or tissue_positions_list.csv (Space Ranger 1)
    let spatial_dir = if dir.join("spatial").is_dir() {
        dir.join("spatial")
    } else {
        dir.to_path_buf()
    };
    if let Some(pos_path) = [
        spatial_dir.join("tissue_positions.csv"),
        spatial_dir.join("tissue_positions_list.csv"),
    ]
    .into_iter()
    .find(|p| p.is_file())
    {
        let csv_text = read_text_or_gz(&pos_path)?;
        let all_spots = parse_visium_tissue_positions_csv(&csv_text)?;
        let by_bc: HashMap<String, SpatialSpot> = all_spots
            .into_iter()
            .map(|s| (s.barcode.clone(), s))
            .collect();
        let mut aligned = Vec::with_capacity(dataset.barcodes.len());
        for bc in &dataset.barcodes {
            if let Some(s) = by_bc.get(bc) {
                aligned.push(s.clone());
            } else {
                aligned.push(SpatialSpot {
                    barcode: bc.clone(),
                    x: f64::NAN,
                    y: f64::NAN,
                    z: None,
                    in_tissue: None,
                    array_row: None,
                    array_col: None,
                });
            }
        }
        dataset.spots = aligned;
    }

    // 3. Attach scalefactors_json.json
    let sf_path = spatial_dir.join("scalefactors_json.json");
    if sf_path.is_file() {
        let sf_text = read_text_or_gz(&sf_path)?;
        dataset.scale_factors = Some(parse_visium_scalefactors_json(&sf_text)?);
    }

    Ok(dataset)
}

// ============================================================================
// 3. SpatialData `.zarr` / 10x Xenium Reader Helpers (via `zarrs`)
// ============================================================================

fn read_zarr_array_f64<S: ReadableStorageTraits + 'static>(
    store: &Arc<S>,
    path: &str,
) -> Result<(Vec<u64>, Vec<f64>), CodecError> {
    let array = Array::open(store.clone(), path)
        .map_err(|e| CodecError::Zarr(format!("Failed to open Zarr array '{path}': {e}")))?;
    let shape = array.shape().to_vec();
    let subset = array.subset_all();
    let total_elems: u64 = shape
        .iter()
        .try_fold(1u64, |a, &b| a.checked_mul(b))
        .ok_or(CodecError::OutOfBounds)?;
    if total_elems.saturating_mul(8) > MAX_DECODED_IMAGE_BYTES as u64 {
        return Err(CodecError::OutOfBounds);
    }
    if let Ok(v) = array.retrieve_array_subset::<Vec<f64>>(&subset) {
        return Ok((shape, v));
    }
    if let Ok(v) = array.retrieve_array_subset::<Vec<f32>>(&subset) {
        return Ok((shape, v.into_iter().map(f64::from).collect()));
    }
    if let Ok(v) = array.retrieve_array_subset::<Vec<i64>>(&subset) {
        return Ok((shape, v.into_iter().map(|x| x as f64).collect()));
    }
    if let Ok(v) = array.retrieve_array_subset::<Vec<i32>>(&subset) {
        return Ok((shape, v.into_iter().map(f64::from).collect()));
    }
    if let Ok(v) = array.retrieve_array_subset::<Vec<u32>>(&subset) {
        return Ok((shape, v.into_iter().map(f64::from).collect()));
    }
    if let Ok(v) = array.retrieve_array_subset::<Vec<u16>>(&subset) {
        return Ok((shape, v.into_iter().map(f64::from).collect()));
    }
    if let Ok(v) = array.retrieve_array_subset::<Vec<u8>>(&subset) {
        return Ok((shape, v.into_iter().map(f64::from).collect()));
    }
    Err(CodecError::Zarr(format!(
        "Unsupported Zarr numeric data type at '{path}'"
    )))
}

fn read_zarr_array_strings<S: ReadableStorageTraits + 'static>(
    store: &Arc<S>,
    path: &str,
) -> Result<Vec<String>, CodecError> {
    let array = Array::open(store.clone(), path)
        .map_err(|e| CodecError::Zarr(format!("Failed to open Zarr string array '{path}': {e}")))?;
    let total_elems = array
        .shape()
        .iter()
        .try_fold(1u64, |acc, &d| acc.checked_mul(d))
        .ok_or(CodecError::OutOfBounds)?;
    let elem_est = array.data_type().fixed_size().unwrap_or(16).max(1) as u64;
    if total_elems.saturating_mul(elem_est) > MAX_DECODED_IMAGE_BYTES as u64 {
        return Err(CodecError::OutOfBounds);
    }
    let subset = array.subset_all();
    if let Ok(v) = array.retrieve_array_subset::<Vec<String>>(&subset) {
        let total_bytes: usize = v.iter().fold(0usize, |acc, s| acc.saturating_add(s.len()));
        if total_bytes > MAX_DECODED_IMAGE_BYTES {
            return Err(CodecError::OutOfBounds);
        }
        return Ok(v);
    }
    // Fallback for fixed-length UTF-32 / ASCII byte arrays or variable-length byte arrays
    let raw_bytes = array
        .retrieve_array_subset::<zarrs::array::ArrayBytes<'_>>(&subset)
        .map_err(|e| {
            CodecError::Zarr(format!("Failed to read Zarr string bytes at '{path}': {e}"))
        })?;
    let shape = array.shape();
    let n = shape.first().copied().unwrap_or(0) as usize;
    if n == 0 {
        return Ok(Vec::new());
    }
    match raw_bytes {
        zarrs::array::ArrayBytes::Fixed(raw) => {
            if raw.len() > MAX_DECODED_IMAGE_BYTES {
                return Err(CodecError::OutOfBounds);
            }
            if raw.is_empty() {
                return Ok(Vec::new());
            }
            let elem_len = raw.len() / n;
            if elem_len == 0 {
                return Ok(Vec::new());
            }
            let dt_name = array.data_type().to_string();
            if dt_name.contains("utf32") && elem_len % 4 == 0 {
                Ok(raw
                    .chunks_exact(elem_len)
                    .map(|c| {
                        let mut s = String::new();
                        for q in c.chunks_exact(4) {
                            let cp = u32::from_le_bytes([q[0], q[1], q[2], q[3]]);
                            if cp == 0 {
                                break;
                            }
                            if let Some(ch) = char::from_u32(cp) {
                                s.push(ch);
                            }
                        }
                        s
                    })
                    .collect())
            } else {
                Ok(raw
                    .chunks_exact(elem_len)
                    .map(|c| {
                        let end = c.iter().position(|&b| b == 0).unwrap_or(c.len());
                        String::from_utf8_lossy(&c[..end]).to_string()
                    })
                    .collect())
            }
        }
        zarrs::array::ArrayBytes::Variable(vbytes) => {
            let (raw, offsets) = vbytes.into_parts();
            if raw.len() > MAX_DECODED_IMAGE_BYTES {
                return Err(CodecError::OutOfBounds);
            }
            let mut out = Vec::with_capacity(n.min(1024 * 1024));
            for w in offsets.windows(2) {
                let start = w[0];
                let end = w[1];
                let slice = raw.get(start..end).unwrap_or_default();
                out.push(String::from_utf8_lossy(slice).to_string());
            }
            Ok(out)
        }
        _ => Err(CodecError::Zarr(format!(
            "Unsupported Zarr string buffer layout at '{path}'"
        ))),
    }
}

fn read_zarr_matrix<S: ReadableStorageTraits + 'static>(
    store: &Arc<S>,
    path: &str,
    label: &str,
) -> Result<SpatialExpressionMatrix, CodecError> {
    if let Ok((shape, data)) = read_zarr_array_f64(store, path) {
        if shape.len() == 2 {
            let n_obs = usize::try_from(shape[0]).map_err(|_| CodecError::OutOfBounds)?;
            let n_vars = usize::try_from(shape[1]).map_err(|_| CodecError::OutOfBounds)?;
            let is_raw = infer_raw_counts_flag(label, &data);
            return Ok(SpatialExpressionMatrix {
                name: label.to_string(),
                n_obs,
                n_vars,
                storage: MatrixStorageKind::Dense,
                is_raw_counts: is_raw,
                data,
                indices: Vec::new(),
                indptr: Vec::new(),
            });
        }
    }

    let grp = Group::open(store.clone(), path)
        .map_err(|e| CodecError::Zarr(format!("Failed to open Zarr matrix group '{path}': {e}")))?;
    let attrs = grp.attributes();
    let enc_type = attrs
        .get("encoding-type")
        .and_then(|v| v.as_str())
        .unwrap_or("csr_matrix")
        .to_ascii_lowercase();
    let shape_arr: Vec<usize> = attrs
        .get("shape")
        .and_then(|v| v.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|x| x.as_u64().and_then(|u| usize::try_from(u).ok()))
                .collect()
        })
        .unwrap_or_default();

    let (_, data) = read_zarr_array_f64(store, &format!("{path}/data"))?;
    let (_, idx_f64) = read_zarr_array_f64(store, &format!("{path}/indices"))?;
    let (_, ptr_f64) = read_zarr_array_f64(store, &format!("{path}/indptr"))?;
    let indices: Vec<u32> = idx_f64
        .into_iter()
        .map(|v| v.round().max(0.0) as u32)
        .collect();
    let indptr: Vec<u64> = ptr_f64
        .into_iter()
        .map(|v| v.round().max(0.0) as u64)
        .collect();

    let storage = if enc_type.contains("csc") {
        MatrixStorageKind::Csc
    } else {
        MatrixStorageKind::Csr
    };
    let (n_obs, n_vars) = if shape_arr.len() >= 2 {
        (shape_arr[0], shape_arr[1])
    } else {
        let major = indptr.len().saturating_sub(1);
        let minor = indices
            .iter()
            .copied()
            .max()
            .map(|m| m as usize + 1)
            .unwrap_or(0);
        if storage == MatrixStorageKind::Csc {
            (minor, major)
        } else {
            (major, minor)
        }
    };
    let is_raw = infer_raw_counts_flag(label, &data);

    Ok(SpatialExpressionMatrix {
        name: label.to_string(),
        n_obs,
        n_vars,
        storage,
        is_raw_counts: is_raw,
        data,
        indices,
        indptr,
    })
}

/// Load a SpatialData `.zarr` (or 10x Xenium Zarr) store via `zarrs` (works on native & `wasm32`).
pub fn load_spatialdata_zarr_store<S: ReadableStorageTraits + 'static>(
    store: Arc<S>,
    name: &str,
    table_name: Option<&str>,
    shape_name: Option<&str>,
) -> Result<SpatialOmicsDataset, CodecError> {
    let root = Group::open(store.clone(), "/")
        .map_err(|e| CodecError::Zarr(format!("Failed to open SpatialData Zarr root: {e}")))?;

    let mut metadata = BTreeMap::new();
    if let Some(sd_attrs) = root.attributes().get("spatialdata_attrs") {
        metadata.insert("spatialdata.attrs".to_string(), sd_attrs.to_string());
    }

    let tname = table_name.unwrap_or("table");
    let table_path = format!("/tables/{tname}");

    let primary_matrix = read_zarr_matrix(&store, &format!("{table_path}/X"), "X").ok();
    let raw_counts = read_zarr_matrix(&store, &format!("{table_path}/raw/X"), "raw/X")
        .ok()
        .or_else(|| primary_matrix.as_ref().filter(|m| m.is_raw_counts).cloned());

    let barcodes = read_zarr_array_strings(&store, &format!("{table_path}/obs/_index"))
        .or_else(|_| read_zarr_array_strings(&store, &format!("{table_path}/obs/index")))
        .unwrap_or_default();
    let var_names = read_zarr_array_strings(&store, &format!("{table_path}/var/_index"))
        .or_else(|_| read_zarr_array_strings(&store, &format!("{table_path}/var/index")))
        .unwrap_or_default();

    let n_obs = primary_matrix
        .as_ref()
        .map(|m| m.n_obs)
        .unwrap_or(barcodes.len());
    let n_vars = primary_matrix
        .as_ref()
        .map(|m| m.n_vars)
        .unwrap_or(var_names.len());

    let barcodes_final = if barcodes.len() == n_obs {
        barcodes
    } else {
        (0..n_obs).map(|i| format!("cell_{i}")).collect()
    };
    let var_names_final = if var_names.len() == n_vars {
        var_names
    } else {
        (0..n_vars).map(|i| format!("gene_{i}")).collect()
    };

    let mut spots = Vec::new();
    if let Ok((shape, coords)) = read_zarr_array_f64(&store, &format!("{table_path}/obsm/spatial"))
    {
        if shape.len() == 2 && shape[1] >= 2 {
            let rows = shape[0] as usize;
            let cols = shape[1] as usize;
            for i in 0..rows {
                let bc = barcodes_final
                    .get(i)
                    .cloned()
                    .unwrap_or_else(|| format!("cell_{i}"));
                spots.push(SpatialSpot {
                    barcode: bc,
                    x: coords[i * cols],
                    y: coords[i * cols + 1],
                    z: (cols >= 3).then(|| coords[i * cols + 2]),
                    in_tissue: None,
                    array_row: None,
                    array_col: None,
                });
            }
        }
    }

    // Optional shapes/polygons extraction (`shapes/<name>/centroids` + `radii` or `vertices`)
    let mut polygons = Vec::new();
    let sname = shape_name.unwrap_or("cell_circles");
    let shape_base = format!("/shapes/{sname}");
    if let Ok((c_shape, c_vals)) = read_zarr_array_f64(&store, &format!("{shape_base}/centroids")) {
        if c_shape.len() == 2 && c_shape[1] >= 2 {
            let n_poly = c_shape[0] as usize;
            let dim = c_shape[1] as usize;
            let radii = read_zarr_array_f64(&store, &format!("{shape_base}/radius"))
                .map(|(_, v)| v)
                .ok();
            let poly_ids = read_zarr_array_strings(&store, &format!("{shape_base}/ids")).ok();
            for i in 0..n_poly {
                let id = poly_ids
                    .as_ref()
                    .and_then(|ids| ids.get(i).cloned())
                    .or_else(|| barcodes_final.get(i).cloned())
                    .unwrap_or_else(|| format!("shape_{i}"));
                polygons.push(SpatialPolygon {
                    id,
                    centroid: [c_vals[i * dim], c_vals[i * dim + 1]],
                    radius: radii.as_ref().and_then(|r| r.get(i).copied()),
                    vertices: Vec::new(),
                });
            }
        }
    } else if let Ok((v_shape, v_vals)) =
        read_zarr_array_f64(&store, &format!("{shape_base}/vertices"))
    {
        // Fixed-vertex polygon tensor `(N, K, 2)`
        if v_shape.len() == 3 && v_shape[2] == 2 {
            let n_poly = v_shape[0] as usize;
            let k_vert = v_shape[1] as usize;
            let poly_ids = read_zarr_array_strings(&store, &format!("{shape_base}/ids")).ok();
            for i in 0..n_poly {
                let mut verts = Vec::with_capacity(k_vert);
                let mut cx = 0.0;
                let mut cy = 0.0;
                for v in 0..k_vert {
                    let base = (i * k_vert + v) * 2;
                    let px = v_vals[base];
                    let py = v_vals[base + 1];
                    cx += px;
                    cy += py;
                    verts.push([px, py]);
                }
                let denom = (k_vert.max(1)) as f64;
                let id = poly_ids
                    .as_ref()
                    .and_then(|ids| ids.get(i).cloned())
                    .unwrap_or_else(|| format!("poly_{i}"));
                polygons.push(SpatialPolygon {
                    id,
                    centroid: [cx / denom, cy / denom],
                    radius: None,
                    vertices: verts,
                });
            }
        }
    }

    metadata.insert("spatial.n_obs".to_string(), n_obs.to_string());
    metadata.insert("spatial.n_vars".to_string(), n_vars.to_string());
    metadata.insert(
        "spatial.polygon_count".to_string(),
        polygons.len().to_string(),
    );

    Ok(SpatialOmicsDataset {
        name: name.to_string(),
        modality: SpatialModality::SpatialDataZarr,
        n_obs,
        n_vars,
        barcodes: barcodes_final,
        var_names: var_names_final.clone(),
        var_ids: var_names_final,
        spots,
        scale_factors: None,
        primary_matrix,
        raw_counts,
        layers: BTreeMap::new(),
        obs_columns: BTreeMap::new(),
        polygons,
        metadata,
    })
}

/// Load a SpatialData `.zarr` directory store from disk on native platforms.
#[cfg(not(target_arch = "wasm32"))]
pub fn load_spatialdata_zarr_path(
    path: &std::path::Path,
) -> Result<SpatialOmicsDataset, CodecError> {
    let store = Arc::new(
        zarrs::filesystem::FilesystemStore::new(path)
            .map_err(|e| CodecError::Zarr(format!("Failed to open SpatialData store: {e}")))?,
    );
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("spatialdata.zarr");
    // Auto-discover first table and shape group names if present
    let table_name = std::fs::read_dir(path.join("tables"))
        .ok()
        .and_then(|mut rd| {
            rd.find_map(|e| {
                let e = e.ok()?;
                e.file_type()
                    .ok()?
                    .is_dir()
                    .then(|| e.file_name().to_string_lossy().into_owned())
            })
        });
    let shape_name = std::fs::read_dir(path.join("shapes"))
        .ok()
        .and_then(|mut rd| {
            rd.find_map(|e| {
                let e = e.ok()?;
                e.file_type()
                    .ok()?
                    .is_dir()
                    .then(|| e.file_name().to_string_lossy().into_owned())
            })
        });
    load_spatialdata_zarr_store(store, name, table_name.as_deref(), shape_name.as_deref())
}
