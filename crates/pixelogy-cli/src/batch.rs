//! Parallel Rayon Slurm-sharded cohort batch processor with deterministic canonical
//! output ordering and SHA-256 cohort manifest generation.

use crate::exit_codes::{
    CliError, EXIT_BRIDGE_UNAVAILABLE, EXIT_FORMAT_OR_IO, EXIT_INTEGRITY_BLOCKER, EXIT_OK,
    EXIT_USAGE_OR_SCHEMA,
};
use crate::quantify::{
    run_quantification_and_optional_audit, validate_um_per_px, QuantMode, QuantifyOptions,
    StainOption,
};
use crate::slurm::{build_bounded_rayon_pool, partition_shard, SlurmResources};
use pixelogy_codecs::tiff_io::{inspect_tiff_ifd0_reader, TiffDocument};
use pixelogy_engine::provenance::hash_bytes_sha256;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{Condvar, Mutex};

/// Conservative per-worker working-set assumption used to throttle concurrency under tight RAM caps.
const ESTIMATED_WORKER_WORKING_SET_MB: u64 = 64;

/// Cooperative byte-budget gate enforcing `SlurmResources.memory_limit_mb` across parallel workers.
struct MemoryBudgetGate {
    limit_bytes: u64,
    in_flight: Mutex<u64>,
    cv: Condvar,
}

impl MemoryBudgetGate {
    fn new(limit_mb: u64) -> Self {
        Self {
            limit_bytes: limit_mb.saturating_mul(1024 * 1024),
            in_flight: Mutex::new(0),
            cv: Condvar::new(),
        }
    }

    fn acquire(&self, bytes: u64) -> Result<MemoryBudgetPermit<'_>, CliError> {
        if bytes > self.limit_bytes {
            return Err(CliError::FormatOrIo(format!(
                "Item working set ({} MiB) exceeds configured --max-memory-mb / Slurm ceiling ({} MiB)",
                bytes.div_ceil(1024 * 1024),
                self.limit_bytes / (1024 * 1024)
            )));
        }
        let mut guard = self
            .in_flight
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        while *guard > 0 && guard.saturating_add(bytes) > self.limit_bytes {
            guard = self
                .cv
                .wait(guard)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
        *guard = guard.saturating_add(bytes);
        Ok(MemoryBudgetPermit { gate: self, bytes })
    }
}

struct MemoryBudgetPermit<'a> {
    gate: &'a MemoryBudgetGate,
    bytes: u64,
}

impl Drop for MemoryBudgetPermit<'_> {
    fn drop(&mut self) {
        let mut guard = self
            .gate
            .in_flight
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *guard = guard.saturating_sub(self.bytes);
        self.gate.cv.notify_all();
    }
}

/// Inspect PNG/TIFF header dimensions without decoding full pixel buffers.
/// Returns `(plane0_pixels, total_decoded_bytes, file_size_bytes)` when recognized.
fn inspect_input_geometry(path: &Path) -> Option<(u64, u64, u64)> {
    let meta = fs::metadata(path).ok()?;
    if !meta.is_file() {
        return None;
    }
    let file_size = meta.len();

    // 1. Inspect PNG IHDR header without reading full file into memory
    if let Ok(mut file) = File::open(path) {
        let mut head = [0u8; 26];
        if let Ok(n) = file.read(&mut head) {
            if n >= 26
                && head[0..8] == [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]
                && &head[12..16] == b"IHDR"
            {
                let w = u64::from(u32::from_be_bytes([head[16], head[17], head[18], head[19]]));
                let h = u64::from(u32::from_be_bytes([head[20], head[21], head[22], head[23]]));
                let bit_depth = head[24];
                let color_type = head[25];
                let spp: u64 = match color_type {
                    0 | 3 => 1,
                    2 => 3,
                    4 => 2,
                    6 => 4,
                    _ => 3,
                };
                let bps: u64 = if bit_depth > 8 { 2 } else { 1 };
                let pixels = w.saturating_mul(h);
                let decoded = pixels.saturating_mul(spp).saturating_mul(bps);
                if pixels > 0 && decoded > 0 {
                    return Some((pixels, decoded, file_size));
                }
            }
        }
    }

    // 2. Inspect multi-page TIFF / BigTIFF IFD chain so 3D/5D stacks account for all IFDs
    if let Ok(mut file) = File::open(path) {
        if let Ok((doc, _)) = TiffDocument::parse_reader(&mut file) {
            let plane0_pixels = doc
                .ifds
                .first()
                .map(|ifd| u64::from(ifd.width).saturating_mul(u64::from(ifd.height)))
                .unwrap_or(0);
            let total_decoded: u64 = doc.ifds.iter().fold(0u64, |acc, ifd| {
                let bps_bits = ifd.bits_per_sample.first().copied().unwrap_or(8).max(8);
                let bps = u64::from(bps_bits.div_ceil(8));
                let spp = u64::from(ifd.samples_per_pixel.max(1));
                let plane_bytes = u64::from(ifd.width)
                    .saturating_mul(u64::from(ifd.height))
                    .saturating_mul(spp)
                    .saturating_mul(bps);
                acc.saturating_add(plane_bytes)
            });
            if total_decoded > 0 {
                return Some((plane0_pixels, total_decoded, file_size));
            }
        }
    }

    // 3. Fallback to IFD0-only header inspection (e.g. truncated/partial TIFF)
    if let Ok(mut file) = File::open(path) {
        if let Ok(info) = inspect_tiff_ifd0_reader(&mut file) {
            let bps = u64::from(info.bits_per_sample.max(8).div_ceil(8));
            let spp = u64::from(info.samples_per_pixel.max(1));
            let pixels = u64::from(info.width).saturating_mul(u64::from(info.height));
            let decoded = pixels.saturating_mul(spp).saturating_mul(bps);
            if pixels > 0 && decoded > 0 {
                return Some((pixels, decoded, file_size));
            }
        }
    }

    None
}

/// Estimate decoded + analysis working-set RAM bytes from image header dimensions
/// (`width * height * spp * bytes_per_sample * 4`) so compressed TIFFs/PNGs cannot blow past
/// `--max-memory-mb` or Slurm RAM limits.
pub fn estimate_item_bytes(input: &str) -> u64 {
    let path = Path::new(input);
    if let Some((_, total_decoded, file_size)) = inspect_input_geometry(path) {
        let est = total_decoded
            .saturating_mul(4)
            .max(file_size.saturating_mul(4));
        if est > 0 {
            return est.max(1024 * 1024);
        }
    }
    if let Ok(meta) = fs::metadata(path) {
        if meta.is_file() {
            return meta.len().saturating_mul(4).max(1024 * 1024);
        }
    }
    // Synthetic fixtures are ~1-16 MiB
    4 * 1024 * 1024
}

/// Estimate mode-aware working-set RAM bytes, accounting for 2D watershed buffers
/// (`~60 bytes/pixel + 32 MiB` overhead for `segment`, `histology`, and `spatial`).
pub fn estimate_item_bytes_for_mode(input: &str, mode: QuantMode) -> u64 {
    let base = estimate_item_bytes(input);
    if matches!(
        mode,
        QuantMode::Segment | QuantMode::Histology | QuantMode::Spatial
    ) {
        if let Some((plane0_pixels, _, _)) = inspect_input_geometry(Path::new(input)) {
            if plane0_pixels > 0 {
                let watershed_est = plane0_pixels
                    .saturating_mul(60)
                    .saturating_add(32 * 1024 * 1024);
                return base.max(watershed_est);
            }
        }
    }
    base
}

#[derive(Debug, Clone, Default)]
pub struct BatchRunOptions {
    pub stain: Option<StainOption>,
    pub recipe_path: Option<PathBuf>,
    pub allow_flagged: bool,
    pub um_per_px: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchManifestItem {
    pub id: String,
    pub input: String,
    pub mode: QuantMode,
    #[serde(default)]
    pub run_audit: bool,
    #[serde(default)]
    pub stain: Option<String>,
    #[serde(default)]
    pub recipe: Option<String>,
    #[serde(default)]
    pub um_per_px: Option<f64>,
    #[serde(default)]
    pub sample_id: Option<String>,
    #[serde(default)]
    pub biological_replicate_id: Option<String>,
    #[serde(default)]
    pub technical_replicate_id: Option<String>,
    #[serde(default)]
    pub condition: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchManifest {
    pub cohort_id: String,
    pub items: Vec<BatchManifestItem>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchItemResult {
    pub global_index: usize,
    pub id: String,
    pub input: String,
    pub mode: QuantMode,
    pub status: String,
    pub exit_code: i32,
    pub output_file: Option<String>,
    pub output_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label_mask_file: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label_mask_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub overlay_png_file: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub overlay_png_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sample_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub biological_replicate_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub technical_replicate_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub condition: Option<String>,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchCohortSummary {
    pub cohort_id: String,
    pub slurm: SlurmResources,
    pub total_manifest_items: usize,
    pub shard_item_count: usize,
    pub succeeded: usize,
    pub flagged_integrity: usize,
    pub failed_io: usize,
    pub exit_code: i32,
    pub manifest_sha256: String,
    pub results: Vec<BatchItemResult>,
}

/// Execute a Slurm-sharded batch cohort manifest in parallel using a bounded Rayon pool,
/// sorting outputs in canonical ascending `global_index` order for 0-bit determinism.
pub fn run_batch_cohort(
    manifest_path: &Path,
    out_dir: &Path,
    resources: &SlurmResources,
    allow_flagged: bool,
) -> Result<(BatchCohortSummary, i32), CliError> {
    run_batch_cohort_with_options(
        manifest_path,
        out_dir,
        resources,
        &BatchRunOptions {
            allow_flagged,
            ..BatchRunOptions::default()
        },
    )
}

/// Execute a Slurm-sharded batch cohort manifest with explicit recipe & stain configuration.
pub fn run_batch_cohort_with_options(
    manifest_path: &Path,
    out_dir: &Path,
    resources: &SlurmResources,
    options: &BatchRunOptions,
) -> Result<(BatchCohortSummary, i32), CliError> {
    let raw_manifest = fs::read_to_string(manifest_path)?;
    let manifest: BatchManifest = serde_json::from_str(&raw_manifest)?;
    let assigned = partition_shard(
        &manifest.items,
        resources.shard_index,
        resources.shard_count,
    )?;

    if let Some(um) = options.um_per_px {
        validate_um_per_px(um)?;
    }

    // Pre-validate CLI recipe, calibration & stain conflicts against manifest items before spawning workers.
    for (_, item) in &assigned {
        if let Some(um) = item.um_per_px {
            validate_um_per_px(um)?;
        }
        if let (Some(cli_stain), Some(item_stain_raw)) = (options.stain, item.stain.as_deref()) {
            let item_stain = StainOption::parse_str(item_stain_raw)?;
            if cli_stain != item_stain {
                return Err(CliError::UsageOrSchema(format!(
                    "Stain conflict on item '{}': CLI --stain {:?} conflicts with manifest item stain {:?}",
                    item.id, cli_stain, item_stain
                )));
            }
        }
    }
    if let Some(recipe_path) = &options.recipe_path {
        let mut probe = QuantifyOptions {
            stain: options.stain,
            ..QuantifyOptions::default()
        };
        let _ = crate::quantify::apply_recipe_file(recipe_path, &mut probe)?;
    }

    fs::create_dir_all(out_dir)?;
    let items_dir = out_dir.join("items");
    fs::create_dir_all(&items_dir)?;

    let effective_threads = match resources.memory_limit_mb {
        Some(limit_mb) => {
            let mem_threads = (limit_mb / ESTIMATED_WORKER_WORKING_SET_MB).max(1) as usize;
            resources.cpus_allocated.min(mem_threads).max(1)
        }
        None => resources.cpus_allocated,
    };
    let memory_gate = resources.memory_limit_mb.map(MemoryBudgetGate::new);
    let pool = build_bounded_rayon_pool(effective_threads)?;

    let mut results: Vec<BatchItemResult> = pool.install(|| {
        assigned
            .par_iter()
            .map(|(global_index, item)| {
                process_single_item(
                    *global_index,
                    item,
                    &items_dir,
                    memory_gate.as_ref(),
                    options,
                )
            })
            .collect()
    });

    // Enforce canonical global index ordering regardless of parallel Rayon execution order
    results.sort_by_key(|r| r.global_index);

    let succeeded = results.iter().filter(|r| r.exit_code == EXIT_OK).count();
    let flagged_integrity = results
        .iter()
        .filter(|r| r.exit_code == EXIT_INTEGRITY_BLOCKER)
        .count();
    let failed_io = results
        .iter()
        .filter(|r| r.exit_code != EXIT_OK && r.exit_code != EXIT_INTEGRITY_BLOCKER)
        .count();

    let exit_code = if results.iter().any(|r| r.exit_code == EXIT_FORMAT_OR_IO) {
        EXIT_FORMAT_OR_IO
    } else if results.iter().any(|r| r.exit_code == EXIT_USAGE_OR_SCHEMA) {
        EXIT_USAGE_OR_SCHEMA
    } else if results
        .iter()
        .any(|r| r.exit_code == EXIT_BRIDGE_UNAVAILABLE)
    {
        EXIT_BRIDGE_UNAVAILABLE
    } else if failed_io > 0 {
        results
            .iter()
            .find(|r| r.exit_code != EXIT_OK && r.exit_code != EXIT_INTEGRITY_BLOCKER)
            .map(|r| r.exit_code)
            .unwrap_or(EXIT_FORMAT_OR_IO)
    } else if flagged_integrity > 0 && !options.allow_flagged {
        EXIT_INTEGRITY_BLOCKER
    } else {
        EXIT_OK
    };

    let manifest_sha256 = hash_bytes_sha256(raw_manifest.as_bytes());
    let summary = BatchCohortSummary {
        cohort_id: manifest.cohort_id,
        slurm: resources.clone(),
        total_manifest_items: manifest.items.len(),
        shard_item_count: results.len(),
        succeeded,
        flagged_integrity,
        failed_io,
        exit_code,
        manifest_sha256,
        results,
    };

    let summary_filename = format!(
        "cohort_manifest_shard_{}_of_{}.json",
        resources.shard_index, resources.shard_count
    );
    let summary_bytes = serde_json::to_vec_pretty(&summary)?;
    fs::write(out_dir.join(summary_filename), &summary_bytes)?;

    Ok((summary, exit_code))
}

fn make_error_result(
    global_index: usize,
    item: &BatchManifestItem,
    e: CliError,
) -> BatchItemResult {
    BatchItemResult {
        global_index,
        id: item.id.clone(),
        input: item.input.clone(),
        mode: item.mode,
        status: "error".to_string(),
        exit_code: e.exit_code(),
        output_file: None,
        output_sha256: None,
        label_mask_file: None,
        label_mask_sha256: None,
        overlay_png_file: None,
        overlay_png_sha256: None,
        sample_id: item.sample_id.clone(),
        biological_replicate_id: item.biological_replicate_id.clone(),
        technical_replicate_id: item.technical_replicate_id.clone(),
        condition: item.condition.clone(),
        error: Some(e.to_string()),
    }
}

fn process_single_item(
    global_index: usize,
    item: &BatchManifestItem,
    items_dir: &Path,
    memory_gate: Option<&MemoryBudgetGate>,
    options: &BatchRunOptions,
) -> BatchItemResult {
    let _permit = if let Some(gate) = memory_gate {
        match gate.acquire(estimate_item_bytes_for_mode(&item.input, item.mode)) {
            Ok(p) => Some(p),
            Err(e) => return make_error_result(global_index, item, e),
        }
    } else {
        None
    };

    let safe_id: String = item
        .id
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let item_prefix = items_dir.join(format!("{global_index:05}_{safe_id}"));

    let item_stain = match item.stain.as_deref() {
        Some(raw) => match StainOption::parse_str(raw) {
            Ok(s) => Some(s),
            Err(e) => return make_error_result(global_index, item, e),
        },
        None => options.stain,
    };
    let item_recipe = item
        .recipe
        .as_deref()
        .map(PathBuf::from)
        .or_else(|| options.recipe_path.clone());

    let quant_opts = QuantifyOptions {
        stain: item_stain,
        recipe_path: item_recipe,
        um_per_px: item.um_per_px.or(options.um_per_px),
        mask_output_prefix: if matches!(
            item.mode,
            QuantMode::Segment | QuantMode::Spatial | QuantMode::Histology
        ) {
            Some(item_prefix.clone())
        } else {
            None
        },
        ..QuantifyOptions::default()
    };

    // Single decode + single SHA-256 hash even when `item.run_audit` is enabled.
    match run_quantification_and_optional_audit(&item.input, item.mode, &quant_opts, item.run_audit)
    {
        Ok((quant_out, audit_opt)) => {
            let (item_exit, audit_json) = match audit_opt {
                Some((audit_out, code)) => (code, serde_json::to_value(audit_out).ok()),
                None => (EXIT_OK, None),
            };

            let mask_arts = quant_out.mask_artifacts.clone().unwrap_or_default();
            let payload = serde_json::json!({
                "global_index": global_index,
                "id": item.id,
                "sample_id": item.sample_id,
                "biological_replicate_id": item.biological_replicate_id,
                "technical_replicate_id": item.technical_replicate_id,
                "condition": item.condition,
                "quantification": quant_out,
                "audit": audit_json,
            });
            let filename = format!("{global_index:05}_{safe_id}.json");
            let out_path = items_dir.join(&filename);
            match serde_json::to_vec_pretty(&payload)
                .map_err(CliError::from)
                .and_then(|bytes| {
                    fs::write(&out_path, &bytes)?;
                    Ok(hash_bytes_sha256(&bytes))
                }) {
                Ok(sha) => BatchItemResult {
                    global_index,
                    id: item.id.clone(),
                    input: item.input.clone(),
                    mode: item.mode,
                    status: if item_exit == EXIT_OK {
                        "ok".to_string()
                    } else {
                        "flagged".to_string()
                    },
                    exit_code: item_exit,
                    output_file: Some(out_path.to_string_lossy().to_string()),
                    output_sha256: Some(sha),
                    label_mask_file: mask_arts.label_mask_file,
                    label_mask_sha256: mask_arts.label_mask_sha256,
                    overlay_png_file: mask_arts.overlay_png_file,
                    overlay_png_sha256: mask_arts.overlay_png_sha256,
                    sample_id: item.sample_id.clone(),
                    biological_replicate_id: item.biological_replicate_id.clone(),
                    technical_replicate_id: item.technical_replicate_id.clone(),
                    condition: item.condition.clone(),
                    error: None,
                },
                Err(e) => make_error_result(global_index, item, e),
            }
        }
        Err(e) => make_error_result(global_index, item, e),
    }
}
