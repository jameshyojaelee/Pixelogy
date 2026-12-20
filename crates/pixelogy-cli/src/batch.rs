//! Parallel Rayon Slurm-sharded cohort batch processor with deterministic canonical
//! output ordering and SHA-256 cohort manifest generation.

use crate::exit_codes::{
    CliError, EXIT_BRIDGE_UNAVAILABLE, EXIT_FORMAT_OR_IO, EXIT_INTEGRITY_BLOCKER, EXIT_OK,
    EXIT_USAGE_OR_SCHEMA,
};
use crate::quantify::{run_audit_command, run_quantification, QuantMode};
use crate::slurm::{build_bounded_rayon_pool, partition_shard, SlurmResources};
use pixelogy_engine::provenance::hash_bytes_sha256;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;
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

fn estimate_item_bytes(input: &str) -> u64 {
    let path = Path::new(input);
    if let Ok(meta) = fs::metadata(path) {
        if meta.is_file() {
            // Estimate decoded working set as 2x on-disk size (min 1 MiB)
            return meta.len().saturating_mul(2).max(1024 * 1024);
        }
    }
    // Synthetic fixtures are ~1-16 MiB
    4 * 1024 * 1024
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchManifestItem {
    pub id: String,
    pub input: String,
    pub mode: QuantMode,
    #[serde(default)]
    pub run_audit: bool,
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
    let raw_manifest = fs::read_to_string(manifest_path)?;
    let manifest: BatchManifest = serde_json::from_str(&raw_manifest)?;
    let assigned = partition_shard(
        &manifest.items,
        resources.shard_index,
        resources.shard_count,
    )?;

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
                process_single_item(*global_index, item, &items_dir, memory_gate.as_ref())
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
    } else if flagged_integrity > 0 && !allow_flagged {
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

fn process_single_item(
    global_index: usize,
    item: &BatchManifestItem,
    items_dir: &Path,
    memory_gate: Option<&MemoryBudgetGate>,
) -> BatchItemResult {
    let _permit = if let Some(gate) = memory_gate {
        match gate.acquire(estimate_item_bytes(&item.input)) {
            Ok(p) => Some(p),
            Err(e) => {
                return BatchItemResult {
                    global_index,
                    id: item.id.clone(),
                    input: item.input.clone(),
                    mode: item.mode,
                    status: "error".to_string(),
                    exit_code: e.exit_code(),
                    output_file: None,
                    output_sha256: None,
                    error: Some(e.to_string()),
                };
            }
        }
    } else {
        None
    };

    match run_quantification(&item.input, item.mode) {
        Ok(quant_out) => {
            let mut item_exit = EXIT_OK;
            let mut audit_json = None;
            if item.run_audit {
                // Always evaluate audit strictly so item status and `flagged_integrity`
                // accurately record blockers; `--allow-flagged` only overrides the cohort exit code.
                match run_audit_command(&item.input, false) {
                    Ok((audit_out, code)) => {
                        item_exit = code;
                        audit_json = serde_json::to_value(audit_out).ok();
                    }
                    Err(e) => {
                        return BatchItemResult {
                            global_index,
                            id: item.id.clone(),
                            input: item.input.clone(),
                            mode: item.mode,
                            status: "error".to_string(),
                            exit_code: e.exit_code(),
                            output_file: None,
                            output_sha256: None,
                            error: Some(e.to_string()),
                        };
                    }
                }
            }

            let payload = serde_json::json!({
                "global_index": global_index,
                "id": item.id,
                "quantification": quant_out,
                "audit": audit_json,
            });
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
                    error: None,
                },
                Err(e) => BatchItemResult {
                    global_index,
                    id: item.id.clone(),
                    input: item.input.clone(),
                    mode: item.mode,
                    status: "error".to_string(),
                    exit_code: e.exit_code(),
                    output_file: None,
                    output_sha256: None,
                    error: Some(e.to_string()),
                },
            }
        }
        Err(e) => BatchItemResult {
            global_index,
            id: item.id.clone(),
            input: item.input.clone(),
            mode: item.mode,
            status: "error".to_string(),
            exit_code: e.exit_code(),
            output_file: None,
            output_sha256: None,
            error: Some(e.to_string()),
        },
    }
}
