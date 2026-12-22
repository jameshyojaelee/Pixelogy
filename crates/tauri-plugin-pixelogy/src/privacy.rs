use crate::error::PluginError;
use serde::{Deserialize, Serialize};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

static POLICY_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PrivacyTier {
    OpenLocalDefault,
    MetricsOnlyRedaction,
    AirgappedLocalOnly,
}

impl PrivacyTier {
    pub fn strictness_rank(self) -> u8 {
        match self {
            Self::OpenLocalDefault => 0,
            Self::MetricsOnlyRedaction => 1,
            Self::AirgappedLocalOnly => 2,
        }
    }

    pub fn strictest(a: Self, b: Self) -> Self {
        if a.strictness_rank() >= b.strictness_rank() {
            a
        } else {
            b
        }
    }

    pub fn from_env_fail_closed() -> Self {
        let mut strictest = Self::OpenLocalDefault;
        for var in [
            "PIXELOGY_PRIVACY_TIER",
            "PIXELOGY_PRIVACY_MODE",
            "BIOIMG_PRIVACY_MODE",
        ] {
            let Ok(val) = std::env::var(var) else {
                continue;
            };
            let norm = val.trim().to_ascii_lowercase().replace('-', "_");
            if norm.is_empty() {
                continue;
            }
            let parsed = match norm.as_str() {
                "open_local_default" | "open_local" | "open" => Self::OpenLocalDefault,
                "metrics_only_redaction" | "metrics_only" | "metrics" => Self::MetricsOnlyRedaction,
                "airgapped_local_only" | "airgapped_local" | "airgapped" | "airgap" => {
                    Self::AirgappedLocalOnly
                }
                _ => Self::MetricsOnlyRedaction,
            };
            strictest = Self::strictest(strictest, parsed);
        }
        strictest
    }
}

fn load_persisted_privacy_tier(runtime_dir: &Path) -> Option<PrivacyTier> {
    let policy_path = runtime_dir.join("privacy-policy.json");
    let meta = fs::symlink_metadata(&policy_path).ok()?;
    if meta.file_type().is_symlink() || !meta.is_file() {
        return Some(PrivacyTier::MetricsOnlyRedaction);
    }
    let Ok(raw) = fs::read_to_string(&policy_path) else {
        return Some(PrivacyTier::MetricsOnlyRedaction);
    };
    let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) else {
        return Some(PrivacyTier::MetricsOnlyRedaction);
    };
    let Some(tier_str) = val.get("tier").and_then(|v| v.as_str()) else {
        return Some(PrivacyTier::MetricsOnlyRedaction);
    };
    let norm = tier_str.trim().to_ascii_lowercase().replace('-', "_");
    match norm.as_str() {
        "open_local_default" | "open_local" | "open" => Some(PrivacyTier::OpenLocalDefault),
        "metrics_only_redaction" | "metrics_only" | "metrics" => {
            Some(PrivacyTier::MetricsOnlyRedaction)
        }
        "airgapped_local_only" | "airgapped_local" | "airgapped" | "airgap" => {
            Some(PrivacyTier::AirgappedLocalOnly)
        }
        _ => Some(PrivacyTier::MetricsOnlyRedaction),
    }
}

fn write_atomic_policy(path: &Path, bytes: &[u8]) -> Result<(), PluginError> {
    let parent = path
        .parent()
        .ok_or_else(|| PluginError::BadRequest("Policy path has no parent directory".into()))?;
    fs::create_dir_all(parent)?;
    let seq = POLICY_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = parent.join(format!(
        ".pixelogy-policy-{}-{seq}.tmp",
        std::process::id()
    ));
    let mut file = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&tmp_path)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = file.set_permissions(fs::Permissions::from_mode(0o600));
    }
    if let Err(err) = file.write_all(bytes).and_then(|_| file.sync_all()) {
        let _ = fs::remove_file(&tmp_path);
        return Err(PluginError::Io(err));
    }
    drop(file);
    if let Err(err) = fs::rename(&tmp_path, path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(PluginError::Io(err));
    }
    Ok(())
}

fn persist_privacy_policy(runtime_dir: &Path, tier: PrivacyTier) -> Result<(), PluginError> {
    let policy_path = runtime_dir.join("privacy-policy.json");
    if let Ok(meta) = fs::symlink_metadata(&policy_path) {
        if meta.file_type().is_symlink() {
            return Err(PluginError::BadRequest(format!(
                "Refusing to write symlinked privacy-policy.json at {}",
                policy_path.display()
            )));
        }
    }
    let doc = serde_json::json!({
        "tier": tier,
        "telemetryEnabled": false,
        "scrubPhiMetadata": tier != PrivacyTier::OpenLocalDefault,
        "allowPixelBlocksToCloud": tier == PrivacyTier::OpenLocalDefault,
        "allowExternalHandoffUrls": tier != PrivacyTier::AirgappedLocalOnly,
    });
    let json = serde_json::to_vec_pretty(&doc)?;
    write_atomic_policy(&policy_path, &json)
}

/// Authoritative server-side Privacy Shield policy managed inside `tauri-plugin-pixelogy`.
#[derive(Debug, Clone)]
pub struct PrivacyState {
    tier: Arc<RwLock<PrivacyTier>>,
    env_floor: PrivacyTier,
    runtime_dir: Option<PathBuf>,
}

impl Default for PrivacyState {
    fn default() -> Self {
        Self::new(PrivacyTier::from_env_fail_closed())
    }
}

impl PrivacyState {
    pub fn new(env_floor: PrivacyTier) -> Self {
        Self {
            tier: Arc::new(RwLock::new(env_floor)),
            env_floor,
            runtime_dir: None,
        }
    }

    pub fn with_optional_dir(mut self, runtime_dir: Option<PathBuf>) -> Self {
        if let Some(dir) = runtime_dir {
            if let Some(persisted) = load_persisted_privacy_tier(&dir) {
                let effective = PrivacyTier::strictest(self.env_floor, persisted);
                if let Ok(mut guard) = self.tier.write() {
                    *guard = effective;
                }
            }
            self.runtime_dir = Some(dir);
        }
        self
    }

    pub fn get(&self) -> Result<PrivacyTier, PluginError> {
        let guard = self
            .tier
            .read()
            .map_err(|_| PluginError::ToolError("PrivacyState lock poisoned".into()))?;
        Ok(PrivacyTier::strictest(self.env_floor, *guard))
    }

    pub fn set(&self, requested: PrivacyTier) -> Result<PrivacyTier, PluginError> {
        let effective = PrivacyTier::strictest(self.env_floor, requested);
        if let Some(ref dir) = self.runtime_dir {
            persist_privacy_policy(dir, effective)?;
        }
        let mut guard = self
            .tier
            .write()
            .map_err(|_| PluginError::ToolError("PrivacyState lock poisoned".into()))?;
        *guard = effective;
        Ok(effective)
    }
}
