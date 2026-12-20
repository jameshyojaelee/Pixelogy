//! Automatic Slurm / HPC resource introspection (CPU thread cap, 0.80x RAM cap,
//! and deterministic Slurm array job sharding).

use crate::exit_codes::CliError;
use serde::{Deserialize, Serialize};

/// Resolved HPC runtime execution budget.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SlurmResources {
    pub cpus_allocated: usize,
    pub memory_limit_mb: Option<u64>,
    pub raw_slurm_mem_mb: Option<u64>,
    pub slurm_job_id: Option<String>,
    pub shard_index: usize,
    pub shard_count: usize,
    pub source: String,
}

/// Detect Slurm / HPC thread, memory (`0.80 × SLURM_MEM_PER_NODE`), and array-shard limits
/// from environment variables and explicit CLI overrides.
pub fn detect_slurm_resources<F>(
    env_get: F,
    threads_override: Option<usize>,
    max_memory_mb_override: Option<u64>,
    shard_index_override: Option<usize>,
    shard_count_override: Option<usize>,
) -> Result<SlurmResources, CliError>
where
    F: Fn(&str) -> Option<String>,
{
    let slurm_job_id = env_get("SLURM_JOB_ID").filter(|s| !s.trim().is_empty());

    let (cpus_allocated, cpu_source) = if let Some(t) = threads_override {
        if t == 0 {
            return Err(CliError::UsageOrSchema(
                "--threads must be >= 1".to_string(),
            ));
        }
        (t, "cli_override")
    } else if let Some(slurm_cpus) = env_get("SLURM_CPUS_PER_TASK")
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&n| n > 0)
    {
        (slurm_cpus, "slurm_cpus_per_task")
    } else {
        let host = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        (host, "host_parallelism")
    };

    // Slurm reports SLURM_MEM_PER_NODE or SLURM_MEM_PER_CPU in megabytes
    // (sometimes suffixed with K/KB/M/MB/G/GB/T/TB).
    let parse_mb = |raw: &str| -> Option<u64> {
        let s = raw.trim().to_ascii_uppercase();
        if let Some(tb) = s.strip_suffix("TB").or_else(|| s.strip_suffix('T')) {
            tb.trim()
                .parse::<u64>()
                .ok()
                .map(|v| v.saturating_mul(1024 * 1024))
        } else if let Some(gb) = s.strip_suffix("GB").or_else(|| s.strip_suffix('G')) {
            gb.trim()
                .parse::<u64>()
                .ok()
                .map(|v| v.saturating_mul(1024))
        } else if let Some(mb) = s.strip_suffix("MB").or_else(|| s.strip_suffix('M')) {
            mb.trim().parse::<u64>().ok()
        } else if let Some(kb) = s.strip_suffix("KB").or_else(|| s.strip_suffix('K')) {
            kb.trim()
                .parse::<u64>()
                .ok()
                .map(|v| if v == 0 { 0 } else { v.div_ceil(1024) })
        } else {
            s.parse::<u64>().ok()
        }
    };

    let raw_slurm_mem_mb = env_get("SLURM_MEM_PER_NODE")
        .and_then(|s| parse_mb(&s))
        .filter(|&m| m > 0)
        .or_else(|| {
            env_get("SLURM_MEM_PER_CPU")
                .and_then(|s| parse_mb(&s))
                .filter(|&m| m > 0)
                .map(|per_cpu| per_cpu.saturating_mul(cpus_allocated as u64))
        });

    // Enforce conservative 80% memory ceiling when running under Slurm cgroups to avoid OOMKilled.
    let memory_limit_mb = if let Some(explicit) = max_memory_mb_override {
        if explicit == 0 {
            return Err(CliError::UsageOrSchema(
                "--max-memory-mb must be >= 1".to_string(),
            ));
        }
        Some(explicit)
    } else {
        raw_slurm_mem_mb.map(|raw| (raw.saturating_mul(80) / 100).max(1))
    };

    let shard_count = match shard_count_override {
        Some(n) => n,
        None => env_get("SLURM_ARRAY_TASK_COUNT")
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(1),
    };
    if shard_count == 0 {
        return Err(CliError::UsageOrSchema(
            "--shard-count must be >= 1".to_string(),
        ));
    }

    let shard_index = match shard_index_override {
        Some(i) => i,
        None => {
            if let Some(task_id_raw) =
                env_get("SLURM_ARRAY_TASK_ID").filter(|s| !s.trim().is_empty())
            {
                let task_id = task_id_raw.trim().parse::<usize>().map_err(|_| {
                    CliError::UsageOrSchema(format!("Invalid SLURM_ARRAY_TASK_ID '{task_id_raw}'"))
                })?;
                let min_id = match env_get("SLURM_ARRAY_TASK_MIN").filter(|s| !s.trim().is_empty())
                {
                    Some(raw) => raw.trim().parse::<usize>().map_err(|_| {
                        CliError::UsageOrSchema(format!("Invalid SLURM_ARRAY_TASK_MIN '{raw}'"))
                    })?,
                    None => 0,
                };
                let step = match env_get("SLURM_ARRAY_TASK_STEP").filter(|s| !s.trim().is_empty()) {
                    Some(raw) => {
                        let parsed = raw.trim().parse::<usize>().map_err(|_| {
                            CliError::UsageOrSchema(format!(
                                "Invalid SLURM_ARRAY_TASK_STEP '{raw}'"
                            ))
                        })?;
                        if parsed == 0 {
                            return Err(CliError::UsageOrSchema(
                                "SLURM_ARRAY_TASK_STEP must be >= 1".to_string(),
                            ));
                        }
                        parsed
                    }
                    None => 1,
                };
                if task_id < min_id {
                    return Err(CliError::UsageOrSchema(format!(
                        "SLURM_ARRAY_TASK_ID ({task_id}) must be >= SLURM_ARRAY_TASK_MIN ({min_id})"
                    )));
                }
                let delta = task_id - min_id;
                if delta % step != 0 {
                    return Err(CliError::UsageOrSchema(format!(
                        "SLURM_ARRAY_TASK_ID ({task_id}) is not aligned with SLURM_ARRAY_TASK_MIN ({min_id}) and SLURM_ARRAY_TASK_STEP ({step})"
                    )));
                }
                delta / step
            } else {
                0
            }
        }
    };

    if shard_index >= shard_count {
        return Err(CliError::UsageOrSchema(format!(
            "shard_index ({shard_index}) must be < shard_count ({shard_count})"
        )));
    }

    Ok(SlurmResources {
        cpus_allocated,
        memory_limit_mb,
        raw_slurm_mem_mb,
        slurm_job_id,
        shard_index,
        shard_count,
        source: cpu_source.to_string(),
    })
}

/// Detect Slurm / HPC resources from the active process environment.
pub fn detect_process_slurm_resources(
    threads_override: Option<usize>,
    max_memory_mb_override: Option<u64>,
    shard_index_override: Option<usize>,
    shard_count_override: Option<usize>,
) -> Result<SlurmResources, CliError> {
    detect_slurm_resources(
        |key| std::env::var(key).ok(),
        threads_override,
        max_memory_mb_override,
        shard_index_override,
        shard_count_override,
    )
}

/// Construct a bounded Rayon thread pool honoring `SLURM_CPUS_PER_TASK` / `--threads`.
pub fn build_bounded_rayon_pool(threads: usize) -> Result<rayon::ThreadPool, CliError> {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads.max(1))
        .build()
        .map_err(|e| CliError::FormatOrIo(format!("Failed to build Rayon thread pool: {e}")))
}

/// Deterministically partition a slice of work items across `shard_count` Slurm array tasks,
/// returning `(global_index, cloned_item)` pairs for `shard_index`.
///
/// Guarantees:
/// - Disjoint contiguous blocks covering `0..items.len()` completely across `0..shard_count`
/// - Balanced sizes differing by at most 1 item per shard
/// - Canonical ascending `global_index` order
pub fn partition_shard<T: Clone>(
    items: &[T],
    shard_index: usize,
    shard_count: usize,
) -> Result<Vec<(usize, T)>, CliError> {
    if shard_count == 0 || shard_index >= shard_count {
        return Err(CliError::UsageOrSchema(format!(
            "Invalid shard ({shard_index}/{shard_count})"
        )));
    }
    let n = items.len();
    let base = n / shard_count;
    let rem = n % shard_count;
    let start = shard_index * base + shard_index.min(rem);
    let len = base + usize::from(shard_index < rem);
    let end = start + len;
    Ok((start..end).map(|i| (i, items[i].clone())).collect())
}
