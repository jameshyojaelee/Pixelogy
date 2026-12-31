use crate::error::PluginError;
use serde::{Deserialize, Serialize};
use std::fs::{self, OpenOptions};
use std::io::{ErrorKind, Read, Write};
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

    /// Parse a privacy tier from environment variables (`PIXELOGY_PRIVACY_TIER`,
    /// `PIXELOGY_PRIVACY_MODE`, `BIOIMG_PRIVACY_MODE`), taking the strictest value.
    /// Defaults to `MetricsOnlyRedaction` when no privacy env var is set, and fails
    /// CLOSED to `MetricsOnlyRedaction` if any non-empty unrecognized value is supplied.
    pub fn from_env_fail_closed() -> Self {
        let mut found_any = false;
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
            found_any = true;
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
        if found_any {
            strictest
        } else {
            Self::MetricsOnlyRedaction
        }
    }
}

pub(crate) fn open_regular_file_nofollow(path: &Path) -> std::io::Result<fs::File> {
    let mut opts = OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        #[cfg(any(
            target_os = "macos",
            target_os = "ios",
            target_os = "freebsd",
            target_os = "dragonfly",
            target_os = "openbsd",
            target_os = "netbsd"
        ))]
        const NOFOLLOW_NONBLOCK: i32 = 0x0100 | 0x0004;
        #[cfg(all(
            target_os = "linux",
            not(any(target_arch = "arm", target_arch = "aarch64"))
        ))]
        const NOFOLLOW_NONBLOCK: i32 = 0x20000 | 0x0800;
        #[cfg(all(target_os = "linux", any(target_arch = "arm", target_arch = "aarch64")))]
        const NOFOLLOW_NONBLOCK: i32 = 0x10000 | 0x0800;
        #[cfg(not(any(
            target_os = "macos",
            target_os = "ios",
            target_os = "freebsd",
            target_os = "dragonfly",
            target_os = "openbsd",
            target_os = "netbsd",
            target_os = "linux"
        )))]
        const NOFOLLOW_NONBLOCK: i32 = 0;
        opts.custom_flags(NOFOLLOW_NONBLOCK);
    }
    opts.open(path)
}

fn load_persisted_privacy_tier(runtime_dir: &Path) -> Option<PrivacyTier> {
    let policy_path = runtime_dir.join("privacy-policy.json");
    let meta = match fs::symlink_metadata(&policy_path) {
        Ok(m) => m,
        Err(err) if err.kind() == ErrorKind::NotFound => return None,
        Err(_) => return Some(PrivacyTier::AirgappedLocalOnly),
    };
    if meta.file_type().is_symlink() || !meta.is_file() || meta.len() > 65_536 {
        return Some(PrivacyTier::AirgappedLocalOnly);
    }
    let Ok(file) = open_regular_file_nofollow(&policy_path) else {
        return Some(PrivacyTier::AirgappedLocalOnly);
    };
    let Ok(fd_meta) = file.metadata() else {
        return Some(PrivacyTier::AirgappedLocalOnly);
    };
    if !fd_meta.is_file() || fd_meta.len() > 65_536 {
        return Some(PrivacyTier::AirgappedLocalOnly);
    }
    let mut raw = String::new();
    if file.take(65_537).read_to_string(&mut raw).is_err() || raw.len() > 65_536 {
        return Some(PrivacyTier::AirgappedLocalOnly);
    }
    let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) else {
        return Some(PrivacyTier::AirgappedLocalOnly);
    };
    let Some(tier_str) = val.get("tier").and_then(|v| v.as_str()) else {
        return Some(PrivacyTier::AirgappedLocalOnly);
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
        _ => Some(PrivacyTier::AirgappedLocalOnly),
    }
}

fn write_atomic_policy(path: &Path, bytes: &[u8]) -> Result<(), PluginError> {
    let parent = path
        .parent()
        .ok_or_else(|| PluginError::BadRequest("Policy path has no parent directory".into()))?;
    fs::create_dir_all(parent)?;
    let seq = POLICY_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = parent.join(format!(".pixelogy-policy-{}-{seq}.tmp", std::process::id()));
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
                self.env_floor = effective;
                if let Ok(mut guard) = self.tier.write() {
                    *guard = PrivacyTier::strictest(*guard, effective);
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
        let persisted = self
            .runtime_dir
            .as_deref()
            .and_then(load_persisted_privacy_tier);
        let floor = persisted
            .map(|p| PrivacyTier::strictest(self.env_floor, p))
            .unwrap_or(self.env_floor);
        Ok(PrivacyTier::strictest(floor, *guard))
    }

    pub fn set(&self, requested: PrivacyTier) -> Result<PrivacyTier, PluginError> {
        let mut guard = self
            .tier
            .write()
            .map_err(|_| PluginError::ToolError("PrivacyState lock poisoned".into()))?;
        let persisted = self
            .runtime_dir
            .as_deref()
            .and_then(load_persisted_privacy_tier);
        let locked_airgapped = *guard == PrivacyTier::AirgappedLocalOnly
            || persisted == Some(PrivacyTier::AirgappedLocalOnly)
            || self.env_floor == PrivacyTier::AirgappedLocalOnly;
        if locked_airgapped && requested != PrivacyTier::AirgappedLocalOnly {
            return Err(PluginError::PrivacyBlocked(
                "PRIVACY_DOWNGRADE_BLOCKED: Cannot downgrade a persisted or active AirgappedLocalOnly policy via WebView IPC."
                    .into(),
            ));
        }
        let floor = persisted
            .map(|p| PrivacyTier::strictest(self.env_floor, p))
            .unwrap_or(self.env_floor);
        let effective = PrivacyTier::strictest(floor, requested);
        if let Some(ref dir) = self.runtime_dir {
            persist_privacy_policy(dir, effective)?;
        }
        *guard = effective;
        Ok(effective)
    }
}
