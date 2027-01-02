use crate::error::DesktopError;
use base64::Engine as _;
use pixelogy_codecs::bridge::{detect_bioformats2raw, ExternalBridgeStatus};
use serde::{Deserialize, Serialize};
use std::fs::{self, DirBuilder, OpenOptions};
use std::io::{BufRead, BufReader, ErrorKind, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, RwLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub const PSTASH_BRIDGE_PORT: u16 = 47821;
pub const FLOWCYTO_BRIDGE_PORT: u16 = 47831;
pub const SIGCURVE_BRIDGE_PORT: u16 = 47841;
pub const DEFAULT_BRIDGE_PORT: u16 = 47851;
pub const FIGSMITH_BRIDGE_PORT: u16 = 47861;
pub const IOS_BRIDGE_PORT: u16 = 47881;

/// Maximum prompt size accepted by `run_personal_ai_cli` (1 MiB).
const MAX_AI_PROMPT_BYTES: usize = 1024 * 1024;
/// Maximum HTTP JSON request body accepted by loopback `/api/ai-cli` (2 MiB).
const MAX_HTTP_BODY_BYTES: usize = 2 * 1024 * 1024;
/// Maximum decoded export file size for `save_export_file` (256 MiB).
const MAX_EXPORT_FILE_BYTES: usize = 256 * 1024 * 1024;
/// Maximum standard base64 encoded length for `MAX_EXPORT_FILE_BYTES`.
const MAX_EXPORT_BASE64_LEN: usize = MAX_EXPORT_FILE_BYTES.div_ceil(3) * 4;
/// Maximum captured stdout/stderr bytes per subprocess invocation (2 MiB).
const MAX_CLI_OUTPUT_BYTES: usize = 2 * 1024 * 1024;
/// Maximum concurrent worker connections handled by the loopback bridge listener.
const MAX_BRIDGE_CONCURRENT_CONNS: usize = 16;
/// Strict overall wall-clock deadline for reading a complete HTTP request (blocks Slowloris).
const HTTP_READ_DEADLINE: Duration = Duration::from_secs(5);
const PROBE_TIMEOUT: Duration = Duration::from_millis(1_500);
const OLLAMA_LIST_TIMEOUT: Duration = Duration::from_secs(5);
const AI_CLI_TIMEOUT: Duration = Duration::from_secs(60);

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

    /// Return the stricter of two privacy tiers so an IPC caller can escalate
    /// privacy protection but can NEVER downgrade below server-enforced policy.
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

fn open_regular_file_nofollow(path: &Path) -> std::io::Result<fs::File> {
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

fn persist_privacy_policy(runtime_dir: &Path, tier: PrivacyTier) -> Result<(), DesktopError> {
    let policy_path = runtime_dir.join("privacy-policy.json");
    if let Ok(meta) = fs::symlink_metadata(&policy_path) {
        if meta.file_type().is_symlink() {
            return Err(DesktopError::BadRequest(format!(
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
    write_atomic_0600(&policy_path, &json)?;
    Ok(())
}

/// Authoritative server-side Privacy Shield policy managed in Tauri `State`.
/// Enforces startup `env_floor` + persisted `privacy-policy.json` monotonicity so IPC callers
/// can escalate protection but can NEVER downgrade below the startup floor.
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
    pub fn new(initial: PrivacyTier) -> Self {
        Self {
            tier: Arc::new(RwLock::new(initial)),
            env_floor: initial,
            runtime_dir: None,
        }
    }

    /// Attach a runtime directory, loading any persisted `~/.pixelogy/privacy-policy.json`
    /// monotonically as both initial tier and startup floor.
    pub fn with_runtime_dir(mut self, runtime_dir: PathBuf) -> Self {
        if let Some(persisted) = load_persisted_privacy_tier(&runtime_dir) {
            let effective = PrivacyTier::strictest(self.env_floor, persisted);
            self.env_floor = effective;
            if let Ok(mut guard) = self.tier.write() {
                *guard = PrivacyTier::strictest(*guard, effective);
            }
        }
        self.runtime_dir = Some(runtime_dir);
        self
    }

    pub fn env_floor(&self) -> PrivacyTier {
        self.env_floor
    }

    pub fn get(&self) -> Result<PrivacyTier, DesktopError> {
        self.tier
            .read()
            .map(|g| *g)
            .map_err(|_| DesktopError::ToolError("PrivacyState lock poisoned".to_string()))
    }

    pub fn set(&self, tier: PrivacyTier) -> Result<PrivacyTier, DesktopError> {
        self.set_with_runtime_dir(tier, self.runtime_dir.as_deref())
    }

    pub fn set_with_runtime_dir(
        &self,
        tier: PrivacyTier,
        runtime_dir: Option<&Path>,
    ) -> Result<PrivacyTier, DesktopError> {
        let mut guard = self
            .tier
            .write()
            .map_err(|_| DesktopError::ToolError("PrivacyState lock poisoned".to_string()))?;
        let previous = *guard;
        if tier.strictness_rank() < self.env_floor.strictness_rank() {
            if let Some(dir) = runtime_dir {
                append_privacy_tier_audit(dir, previous, tier, "blocked_below_env_floor");
            }
            return Err(DesktopError::PrivacyBlocked {
                code: "PRIVACY_DOWNGRADE_BLOCKED".to_string(),
                message: format!(
                    "Cannot downgrade privacy tier below startup floor ({:?} -> {:?} blocked; floor is {:?}).",
                    previous, tier, self.env_floor
                ),
            });
        }
        if let Some(dir) = runtime_dir {
            persist_privacy_policy(dir, tier)?;
        }
        *guard = tier;
        drop(guard);

        if let Some(dir) = runtime_dir {
            let _ = sync_runtime_file_privacy_mode(dir, tier);
            append_privacy_tier_audit(dir, previous, tier, "tier_updated");
        }
        Ok(tier)
    }
}

fn sync_runtime_file_privacy_mode(
    runtime_dir: &Path,
    tier: PrivacyTier,
) -> Result<(), DesktopError> {
    let runtime_file = runtime_dir.join("desktop-runtime.json");
    let Ok(raw) = fs::read_to_string(&runtime_file) else {
        return Ok(());
    };
    let Ok(mut parsed) = serde_json::from_str::<DesktopRuntimeFile>(&raw) else {
        return Ok(());
    };
    if parsed.pid == std::process::id() {
        parsed.privacy_mode = tier;
        let json = serde_json::to_vec_pretty(&parsed)?;
        write_atomic_0600(&runtime_file, &json)?;
    }
    Ok(())
}

fn append_privacy_tier_audit(
    audit_dir: &Path,
    previous: PrivacyTier,
    requested: PrivacyTier,
    status: &str,
) {
    let _ = create_dir_0700(audit_dir);
    let log_path = audit_dir.join("mcp-audit.jsonl");
    if fs::symlink_metadata(&log_path).is_ok_and(|m| m.file_type().is_symlink()) {
        return;
    }
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let entry = serde_json::json!({
        "ts_unix_s": ts,
        "source": "desktop_privacy_state",
        "previous_tier": previous,
        "requested_tier": requested,
        "status": status,
    });
    if let Ok(mut f) = open_file_0600_append(&log_path) {
        let _ = writeln!(f, "{entry}");
        let _ = set_file_mode_0600(&log_path);
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BioSuitePorts {
    pub pixelogy: u16,
    pub sigcurve: u16,
    pub flowcyto: u16,
}

fn default_bridge_mode() -> String {
    "mcp_http".to_string()
}

/// On-disk `~/.pixelogy/desktop-runtime.json`.
/// When only Desktop's local AI-CLI bridge is bound, `mcp_http_url` and `ws_url` are `None`
/// and `bridge_mode` is `"desktop_ai_cli_only"` so clients do not send `/mcp` JSON-RPC calls to a 404.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DesktopRuntimeFile {
    pub version: u32,
    pub app: String,
    pub app_version: String,
    pub pid: u32,
    pub started_at: String,
    #[serde(default)]
    pub ws_url: Option<String>,
    #[serde(default)]
    pub mcp_http_url: Option<String>,
    #[serde(default)]
    pub http_base_url: Option<String>,
    #[serde(default = "default_bridge_mode")]
    pub bridge_mode: String,
    pub handoff_token: String,
    pub privacy_mode: PrivacyTier,
    pub protocols: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DesktopRuntimeInfo {
    pub app: String,
    pub identifier: String,
    pub version: String,
    pub pid: u32,
    pub host: String,
    pub port: u16,
    pub bridge_mode: String,
    pub ws_url: Option<String>,
    pub mcp_url: Option<String>,
    pub http_base_url: String,
    pub token_path: String,
    pub runtime_file: String,
    pub protocol_scheme: String,
    pub biosuite_ports: BioSuitePorts,
    pub owned_runtime_file: bool,
}

/// Lifecycle guard for the bound loopback bridge server and `~/.pixelogy/desktop-runtime.json`.
pub struct DesktopRuntimeHandle {
    pub info: DesktopRuntimeInfo,
    runtime_file_path: PathBuf,
    owned_runtime_file: bool,
    shutdown: Arc<AtomicBool>,
    listener_port: Option<u16>,
    thread: Option<JoinHandle<()>>,
}

impl DesktopRuntimeHandle {
    /// Gracefully stop the loopback bridge listener and remove `desktop-runtime.json`
    /// ONLY when owned by this process and its PID still matches.
    pub fn shutdown_and_cleanup(&mut self) {
        self.shutdown.store(true, Ordering::SeqCst);
        if let Some(port) = self.listener_port.take() {
            let _ = TcpStream::connect_timeout(
                &SocketAddr::from(([127, 0, 0, 1], port)),
                Duration::from_millis(50),
            );
        }
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
        if self.owned_runtime_file {
            if let Ok(raw) = fs::read_to_string(&self.runtime_file_path) {
                if let Ok(parsed) = serde_json::from_str::<DesktopRuntimeFile>(&raw) {
                    if parsed.pid == std::process::id() {
                        let _ = fs::remove_file(&self.runtime_file_path);
                    }
                }
            }
            self.owned_runtime_file = false;
        }
    }
}

impl Drop for DesktopRuntimeHandle {
    fn drop(&mut self) {
        self.shutdown_and_cleanup();
    }
}

/// Detected personal AI subscription CLI status with fast credential/reachability hint.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExternalToolInfo {
    pub tool: String,
    pub available: bool,
    pub resolved_path: Option<String>,
    pub version: Option<String>,
    /// Fast metadata-only hint indicating local auth/config presence or reachable Ollama models.
    pub authenticated_hint: bool,
    /// `"likely_signed_in"` | `"needs_login"` | `"unknown"`.
    pub auth_hint: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExternalToolsReport {
    pub bioformats2raw: ExternalBridgeStatus,
    pub personal_ai_clis: Vec<ExternalToolInfo>,
}

fn default_request_privacy_tier() -> PrivacyTier {
    PrivacyTier::OpenLocalDefault
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PersonalAiCliAttachment {
    #[serde(rename = "type", alias = "attachment_type")]
    pub attachment_type: String,
    #[serde(default, alias = "mimeType")]
    pub mime_type: Option<String>,
    #[serde(default)]
    pub data: Option<String>,
    #[serde(default)]
    pub filename: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PersonalAiCliRequest {
    /// Allowed tools: `"claude"`, `"codex"`, `"gemini"`, `"ollama"`.
    #[serde(alias = "cli")]
    pub tool: String,
    /// Structured prompt text (never contains raw pixels under `metrics_only_redaction`).
    pub prompt: String,
    /// Optional scientific system prompt prepended safely on `stdin`.
    #[serde(default, alias = "systemPrompt")]
    pub system_prompt: Option<String>,
    /// Optional model name (validated alphanumeric-leading identifier).
    #[serde(default)]
    pub model: Option<String>,
    /// Optional allowlisted reasoning effort level (`low`..`max` for claude, `minimal`..`max` for codex).
    #[serde(default)]
    pub effort: Option<String>,
    /// Requested privacy tier (combined monotonically with authoritative server `PrivacyState`).
    #[serde(default = "default_request_privacy_tier", alias = "privacyTier")]
    pub privacy_tier: PrivacyTier,
    /// Explicit flag indicating whether image/pixel context is attached.
    #[serde(default, alias = "hasImageAttachment")]
    pub has_image_attachment: bool,
    /// Optional local image path attached to the prompt (supported for local `ollama` vision).
    #[serde(default, alias = "imagePath")]
    pub image_path: Option<String>,
    /// Optional structured attachments (image attachments are blocked under metrics_only / airgapped).
    #[serde(default)]
    pub attachments: Vec<PersonalAiCliAttachment>,
    /// Optional timeout override in milliseconds (clamped `5_000..=120_000`).
    #[serde(default, alias = "timeoutMs")]
    pub timeout_ms: Option<u64>,
    /// If true, validates privacy policy & command construction without executing the subprocess.
    #[serde(default, alias = "dryRun")]
    pub dry_run: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PersonalAiCliResponse {
    pub tool: String,
    pub resolved_binary: Option<String>,
    pub args: Vec<String>,
    pub privacy_tier: PrivacyTier,
    pub executed: bool,
    pub exit_code: Option<i32>,
    pub stdout: String,
    /// Wire-compatible alias of `stdout` read by `@pixelogy/core`'s `PixelogyAiClient`.
    pub text: String,
    pub stderr: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SaveExportResponse {
    pub path: String,
    pub byte_len: usize,
    pub sha256: String,
}

/// Resolve the default `~/.pixelogy` runtime directory without falling back to shared `/tmp/.pixelogy`.
pub fn default_pixelogy_dir() -> Result<PathBuf, DesktopError> {
    if let Some(home) = user_home_dir() {
        return Ok(home.join(".pixelogy"));
    }
    if let Some(state_home) = std::env::var_os("XDG_STATE_HOME")
        .filter(|s| !s.is_empty())
        .or_else(|| std::env::var_os("LOCALAPPDATA").filter(|s| !s.is_empty()))
    {
        return Ok(PathBuf::from(state_home).join("pixelogy"));
    }
    Err(DesktopError::ToolError(
        "Unable to determine private user directory: HOME / USERPROFILE / XDG_STATE_HOME are unset"
            .to_string(),
    ))
}

fn user_home_dir() -> Option<PathBuf> {
    std::env::var_os("HOME")
        .filter(|s| !s.is_empty())
        .or_else(|| std::env::var_os("USERPROFILE").filter(|s| !s.is_empty()))
        .map(PathBuf::from)
}

#[cfg(unix)]
fn set_file_mode_0600(path: &Path) -> Result<(), DesktopError> {
    use std::os::unix::fs::PermissionsExt;
    fs::set_permissions(path, fs::Permissions::from_mode(0o600))?;
    Ok(())
}

#[cfg(not(unix))]
fn set_file_mode_0600(_path: &Path) -> Result<(), DesktopError> {
    Ok(())
}

#[cfg(unix)]
fn set_dir_mode_0700(path: &Path) -> Result<(), DesktopError> {
    use std::os::unix::fs::PermissionsExt;
    fs::set_permissions(path, fs::Permissions::from_mode(0o700))?;
    Ok(())
}

#[cfg(not(unix))]
fn set_dir_mode_0700(_path: &Path) -> Result<(), DesktopError> {
    Ok(())
}

fn create_dir_0700(dir: &Path) -> Result<(), DesktopError> {
    let mut builder = DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    builder.create(dir)?;
    set_dir_mode_0700(dir)?;
    Ok(())
}

fn open_file_0600_create_new(path: &Path) -> std::io::Result<fs::File> {
    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    opts.open(path)
}

fn open_file_0600_append(path: &Path) -> std::io::Result<fs::File> {
    let mut opts = OpenOptions::new();
    opts.create(true).append(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    opts.open(path)
}

fn generate_random_hex(byte_len: usize) -> Result<String, DesktopError> {
    let mut raw = vec![0u8; byte_len];
    getrandom::fill(&mut raw)
        .map_err(|e| DesktopError::ToolError(format!("OS CSPRNG failed: {e}")))?;
    Ok(pixelogy_engine::provenance::bytes_to_hex(&raw))
}

pub(crate) fn reject_symlink_dir_chain(dir: &Path) -> Result<(), DesktopError> {
    let mut cur = PathBuf::new();
    for comp in dir.components() {
        cur.push(comp);
        if matches!(comp, Component::RootDir | Component::Prefix(_)) {
            continue;
        }
        #[cfg(target_os = "macos")]
        if matches!(cur.to_str(), Some("/var" | "/tmp" | "/etc")) {
            continue;
        }
        match fs::symlink_metadata(&cur) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    return Err(DesktopError::BadRequest(format!(
                        "Refusing symlinked parent directory component at {}",
                        cur.display()
                    )));
                }
                if !meta.is_dir() {
                    return Err(DesktopError::BadRequest(format!(
                        "Parent path component is not a directory: {}",
                        cur.display()
                    )));
                }
            }
            Err(err) if err.kind() == ErrorKind::NotFound => continue,
            Err(err) => return Err(err.into()),
        }
    }
    Ok(())
}

fn write_atomic_0600(path: &Path, content: &[u8]) -> Result<(), DesktopError> {
    let parent = path
        .parent()
        .ok_or_else(|| DesktopError::BadRequest("Path missing parent directory".to_string()))?;
    reject_symlink_dir_chain(parent)?;
    create_dir_0700(parent)?;
    if let Ok(meta) = fs::symlink_metadata(path) {
        if meta.file_type().is_symlink() || !meta.is_file() {
            return Err(DesktopError::BadRequest(format!(
                "Refusing to overwrite symlink or non-regular file at {}",
                path.display()
            )));
        }
    }

    let nonce = generate_random_hex(12)?;
    let tmp = parent.join(format!(
        ".{}.tmp.{}.{}",
        path.file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("pixelogy"),
        std::process::id(),
        nonce
    ));

    let write_res: Result<(), DesktopError> = (|| {
        let mut f = open_file_0600_create_new(&tmp)?;
        f.write_all(content)?;
        f.sync_all()?;
        Ok(())
    })();

    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp);
        return Err(err);
    }

    if let Ok(meta) = fs::symlink_metadata(path) {
        if meta.file_type().is_symlink() {
            let _ = fs::remove_file(&tmp);
            return Err(DesktopError::BadRequest(format!(
                "Refusing to overwrite symlink at {}",
                path.display()
            )));
        }
    }

    if let Err(err) = fs::rename(&tmp, path) {
        let _ = fs::remove_file(&tmp);
        return Err(err.into());
    }
    set_file_mode_0600(path)?;
    Ok(())
}

/// Ensure `~/.pixelogy/mcp-token` exists with a 256-bit bearer token and `0600` Unix permissions,
/// safe against concurrent first-launch races via write+sync to a `0600` temp file followed by
/// atomic `fs::hard_link` publication (never exposing a 0-byte `mcp-token`).
pub fn ensure_mcp_token(base_dir: &Path) -> Result<(PathBuf, String), DesktopError> {
    create_dir_0700(base_dir)?;
    let token_path = base_dir.join("mcp-token");

    if let Ok(meta) = fs::symlink_metadata(&token_path) {
        if meta.file_type().is_symlink() {
            return Err(DesktopError::BadRequest(format!(
                "Refusing to read or write symlinked mcp-token at {}",
                token_path.display()
            )));
        }
    }

    if let Ok(existing) = fs::read_to_string(&token_path) {
        let trimmed = existing.trim().to_string();
        if trimmed.len() >= 32 {
            set_file_mode_0600(&token_path)?;
            return Ok((token_path, trimmed));
        }
    }

    let token = generate_random_hex(32)?;
    let payload = format!("{token}\n");
    let nonce = generate_random_hex(12)?;
    let tmp_path = base_dir.join(format!(".mcp-token.tmp.{}.{nonce}", std::process::id()));

    let write_res: Result<(), DesktopError> = (|| {
        let mut f = open_file_0600_create_new(&tmp_path)?;
        f.write_all(payload.as_bytes())?;
        f.sync_all()?;
        Ok(())
    })();
    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }

    let link_res = fs::hard_link(&tmp_path, &token_path);
    let _ = fs::remove_file(&tmp_path);

    match link_res {
        Ok(()) => {
            set_file_mode_0600(&token_path)?;
            Ok((token_path, token))
        }
        Err(err) if err.kind() == ErrorKind::AlreadyExists => {
            if let Ok(meta) = fs::symlink_metadata(&token_path) {
                if meta.file_type().is_symlink() {
                    return Err(DesktopError::BadRequest(format!(
                        "Refusing to use symlinked mcp-token at {}",
                        token_path.display()
                    )));
                }
            }
            if let Ok(existing) = fs::read_to_string(&token_path) {
                let trimmed = existing.trim().to_string();
                if trimmed.len() >= 32 {
                    set_file_mode_0600(&token_path)?;
                    return Ok((token_path, trimmed));
                }
            }
            write_atomic_0600(&token_path, payload.as_bytes())?;
            Ok((token_path, token))
        }
        Err(err) => Err(err.into()),
    }
}

fn is_windows_reserved_device_name(name: &str) -> bool {
    let stem = name.split('.').next().unwrap_or(name).trim();
    if stem.is_empty() {
        return false;
    }
    let upper = stem.to_ascii_uppercase();
    matches!(
        upper.as_str(),
        "CON"
            | "PRN"
            | "AUX"
            | "NUL"
            | "COM1"
            | "COM2"
            | "COM3"
            | "COM4"
            | "COM5"
            | "COM6"
            | "COM7"
            | "COM8"
            | "COM9"
            | "LPT1"
            | "LPT2"
            | "LPT3"
            | "LPT4"
            | "LPT5"
            | "LPT6"
            | "LPT7"
            | "LPT8"
            | "LPT9"
    )
}

/// Sanitize a suggested export filename so it cannot contain path separators, control chars,
/// leading dots, Windows-invalid characters (`<>:"|?*`), or Windows reserved device names.
pub fn sanitize_export_filename(suggested_name: &str) -> String {
    let filtered: String = suggested_name
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or("pixelogy-export.bin")
        .chars()
        .filter(|c| {
            !c.is_control() && !matches!(c, '/' | '\\' | '<' | '>' | ':' | '"' | '|' | '?' | '*')
        })
        .collect();
    let trimmed = filtered
        .trim()
        .trim_start_matches('.')
        .trim_end_matches(['.', ' ']);
    if trimmed.is_empty()
        || trimmed == "."
        || trimmed == ".."
        || is_windows_reserved_device_name(trimmed)
    {
        "pixelogy-export.bin".to_string()
    } else {
        trimmed.to_string()
    }
}

/// Fast O(1) pre-decode length check on a base64 export payload so oversized strings are
/// rejected BEFORE base64 decoding or opening any native Save As dialog.
pub fn validate_export_base64_len(bytes_base64: &str) -> Result<(), DesktopError> {
    if bytes_base64.trim().len() > MAX_EXPORT_BASE64_LEN {
        return Err(DesktopError::BadRequest(
            "Export payload exceeds 256 MiB safety limit".to_string(),
        ));
    }
    Ok(())
}

fn decode_export_base64_bounded(bytes_base64: &str) -> Result<Vec<u8>, DesktopError> {
    validate_export_base64_len(bytes_base64)?;
    let raw_bytes = base64::engine::general_purpose::STANDARD
        .decode(bytes_base64.trim())
        .map_err(|e| DesktopError::BadRequest(format!("Invalid base64 export payload: {e}")))?;
    if raw_bytes.len() > MAX_EXPORT_FILE_BYTES {
        return Err(DesktopError::BadRequest(
            "Export payload exceeds 256 MiB safety limit".to_string(),
        ));
    }
    Ok(raw_bytes)
}

/// Write a base64-encoded export payload atomically to an explicit path chosen by the user
/// via the native OS Save As dialog (`rfd::AsyncFileDialog`).
pub fn write_export_bytes_to_picked_path(
    target_path: &Path,
    bytes_base64: &str,
) -> Result<SaveExportResponse, DesktopError> {
    let raw_bytes = decode_export_base64_bounded(bytes_base64)?;
    let parent = target_path.parent().ok_or_else(|| {
        DesktopError::BadRequest("Selected save path missing parent directory".to_string())
    })?;
    fs::create_dir_all(parent)?;
    let nonce = generate_random_hex(8)?;
    let tmp = parent.join(format!(
        ".pixelogy-export.tmp.{}.{nonce}",
        std::process::id()
    ));
    let write_res: Result<(), DesktopError> = (|| {
        let mut f = open_file_0600_create_new(&tmp)?;
        f.write_all(&raw_bytes)?;
        f.sync_all()?;
        Ok(())
    })();
    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp);
        return Err(err);
    }
    if let Err(err) = fs::rename(&tmp, target_path) {
        let _ = fs::remove_file(&tmp);
        return Err(err.into());
    }
    let sha256 = pixelogy_engine::provenance::hash_bytes_sha256(&raw_bytes);
    Ok(SaveExportResponse {
        path: target_path.to_string_lossy().to_string(),
        byte_len: raw_bytes.len(),
        sha256,
    })
}

/// Resolve a friendly default directory for native OS Save As dialogs (`Documents`, `Downloads`, or `HOME`).
pub fn default_export_dialog_dir() -> Option<PathBuf> {
    let home = user_home_dir()?;
    for sub in ["Documents", "Downloads"] {
        let candidate = home.join(sub);
        if candidate.is_dir() {
            return Some(candidate);
        }
    }
    Some(home)
}

fn validate_ancestor_within_allowed_roots(
    parent: &Path,
    allowed_roots: &[PathBuf],
) -> Result<(), DesktopError> {
    // Reject any `..` traversal in the requested parent path before touching the filesystem.
    if parent
        .components()
        .any(|c| matches!(c, Component::ParentDir))
    {
        return Err(DesktopError::BadRequest(
            "destination_path must not contain '..' parent traversal".to_string(),
        ));
    }

    let mut probe = parent;
    loop {
        if let Ok(meta) = fs::symlink_metadata(probe) {
            if meta.file_type().is_symlink() && !probe.exists() {
                return Err(DesktopError::BadRequest(
                    "destination_path traverses a broken symbolic link".to_string(),
                ));
            }
            if probe.exists() {
                let canon_ancestor = fs::canonicalize(probe)?;
                if !allowed_roots
                    .iter()
                    .any(|root| canon_ancestor.starts_with(root))
                {
                    return Err(DesktopError::BadRequest(
                        "Refusing to write export outside user home directory or temp directory"
                            .to_string(),
                    ));
                }
                return Ok(());
            }
        }
        let Some(next) = probe.parent() else {
            return Err(DesktopError::BadRequest(
                "Refusing to write export outside user home directory or temp directory"
                    .to_string(),
            ));
        };
        if next == probe || next.as_os_str().is_empty() {
            return Err(DesktopError::BadRequest(
                "Refusing to write export outside user home directory or temp directory"
                    .to_string(),
            ));
        }
        probe = next;
    }
}

/// Safely save a base64-encoded publication/quantification export file atomically under
/// `$HOME/Downloads`, `$HOME/Documents`, `$HOME/Desktop`, `$HOME`, or `temp_dir()`.
pub fn save_export_file(
    suggested_name: &str,
    bytes_base64: &str,
    destination_path: Option<&str>,
) -> Result<SaveExportResponse, DesktopError> {
    let raw_bytes = decode_export_base64_bounded(bytes_base64)?;
    let safe_name = sanitize_export_filename(suggested_name);

    let target_path = if let Some(dest) = destination_path.filter(|s| !s.trim().is_empty()) {
        if dest.contains('\0') || dest.contains('\n') || dest.contains('\r') {
            return Err(DesktopError::BadRequest(
                "Invalid destination_path containing control characters".to_string(),
            ));
        }
        let raw_candidate = PathBuf::from(dest.trim());
        let candidate = if raw_candidate.is_absolute() {
            raw_candidate
        } else {
            std::env::current_dir()?.join(raw_candidate)
        };
        let parent = candidate
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .ok_or_else(|| {
                DesktopError::BadRequest("destination_path missing parent directory".to_string())
            })?;

        let mut allowed_roots = Vec::new();
        if let Some(home) = user_home_dir() {
            if let Ok(ch) = fs::canonicalize(home) {
                allowed_roots.push(ch);
            }
        }
        if let Ok(ct) = fs::canonicalize(std::env::temp_dir()) {
            allowed_roots.push(ct);
        }

        // Validate deepest existing canonical ancestor BEFORE creating any directory on disk.
        validate_ancestor_within_allowed_roots(parent, &allowed_roots)?;

        fs::create_dir_all(parent)?;
        let canon_parent = fs::canonicalize(parent)?;
        if !allowed_roots
            .iter()
            .any(|root| canon_parent.starts_with(root))
        {
            return Err(DesktopError::BadRequest(
                "Refusing to write export outside user home directory or temp directory"
                    .to_string(),
            ));
        }
        let fname = candidate
            .file_name()
            .and_then(|s| s.to_str())
            .map(sanitize_export_filename)
            .unwrap_or(safe_name);
        canon_parent.join(fname)
    } else {
        let home = user_home_dir().ok_or_else(|| {
            DesktopError::ToolError("HOME/USERPROFILE unset for default Downloads save".to_string())
        })?;
        let downloads = home.join("Downloads");
        fs::create_dir_all(&downloads)?;
        downloads.join(&safe_name)
    };

    let parent = target_path.parent().unwrap_or_else(|| Path::new("."));
    let nonce = generate_random_hex(8)?;
    let tmp = parent.join(format!(
        ".pixelogy-export.tmp.{}.{nonce}",
        std::process::id()
    ));
    let write_res: Result<(), DesktopError> = (|| {
        let mut f = open_file_0600_create_new(&tmp)?;
        f.write_all(&raw_bytes)?;
        f.sync_all()?;
        Ok(())
    })();
    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp);
        return Err(err);
    }
    if let Err(err) = fs::rename(&tmp, &target_path) {
        let _ = fs::remove_file(&tmp);
        return Err(err.into());
    }

    let sha256 = pixelogy_engine::provenance::hash_bytes_sha256(&raw_bytes);
    Ok(SaveExportResponse {
        path: target_path.to_string_lossy().to_string(),
        byte_len: raw_bytes.len(),
        sha256,
    })
}

fn format_utc_iso8601(ts: SystemTime) -> String {
    let secs = ts
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let hour = rem / 3_600;
    let minute = (rem % 3_600) / 60;
    let second = rem % 60;
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(m <= 2);
    format!("{year:04}-{m:02}-{d:02}T{hour:02}:{minute:02}:{second:02}Z")
}

fn parse_loopback_port_from_url(url: &str) -> Option<u16> {
    let rest = url
        .strip_prefix("http://")
        .or_else(|| url.strip_prefix("ws://"))?;
    let host_port = rest.split('/').next()?;
    let (host, port_str) = host_port.rsplit_once(':')?;
    if host != "127.0.0.1" && host != "localhost" {
        return None;
    }
    port_str.parse::<u16>().ok()
}

/// Probe `GET http://127.0.0.1:<port>/health` to detect whether an existing Pixelogy
/// MCP/desktop server is alive (requiring HTTP 200 and JSON `"ok": true` + `"app": "pixelogy"`).
fn probe_loopback_health(port: u16) -> bool {
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    let Ok(mut stream) = TcpStream::connect_timeout(&addr, Duration::from_millis(200)) else {
        return false;
    };
    let _ = stream.set_read_timeout(Some(Duration::from_millis(250)));
    let _ = stream.set_write_timeout(Some(Duration::from_millis(250)));
    let req =
        format!("GET /health HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n");
    if stream.write_all(req.as_bytes()).is_err() {
        return false;
    }
    let mut buf = Vec::with_capacity(512);
    let _ = stream.take(4096).read_to_end(&mut buf);
    let raw = String::from_utf8_lossy(&buf);
    if !(raw.starts_with("HTTP/1.1 200") || raw.starts_with("HTTP/1.0 200")) {
        return false;
    }
    let Some((_, body)) = raw.split_once("\r\n\r\n") else {
        return false;
    };
    let Ok(val) = serde_json::from_str::<serde_json::Value>(body.trim()) else {
        return false;
    };
    val.get("ok").and_then(|v| v.as_bool()) == Some(true)
        && (val
            .get("app")
            .and_then(|v| v.as_str())
            .is_some_and(|a| a.eq_ignore_ascii_case("pixelogy"))
            || val
                .get("service")
                .and_then(|v| v.as_str())
                .is_some_and(|s| s.eq_ignore_ascii_case("pixelogy-mcp-http")))
}

/// Restrict loopback CORS `Origin`s strictly to Tauri/bioimg custom schemes and explicit
/// BioSuite (Pixelogy/SigCurve/FlowCyto/bound bridge) or debug-only Vite dev ports.
pub fn is_allowed_loopback_origin_for_port(origin: &str, bound_port: u16) -> bool {
    let lower = origin.trim().to_ascii_lowercase();
    if matches!(
        lower.as_str(),
        "tauri://localhost"
            | "http://tauri.localhost"
            | "https://tauri.localhost"
            | "bioimg://localhost"
            | "http://bioimg.localhost"
            | "https://bioimg.localhost"
    ) {
        return true;
    }
    for prefix in ["http://localhost:", "http://127.0.0.1:"] {
        if let Some(port_part) = lower.strip_prefix(prefix) {
            if let Ok(port) = port_part.parse::<u16>() {
                if port == DEFAULT_BRIDGE_PORT
                    || port == PSTASH_BRIDGE_PORT
                    || port == SIGCURVE_BRIDGE_PORT
                    || port == FLOWCYTO_BRIDGE_PORT
                    || port == FIGSMITH_BRIDGE_PORT
                    || port == IOS_BRIDGE_PORT
                    || port == bound_port
                {
                    return true;
                }
                #[cfg(debug_assertions)]
                if port == 5173 || port == 4173 {
                    return true;
                }
            }
        }
    }
    false
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= std::hint::black_box(x ^ y);
    }
    std::hint::black_box(diff) == 0
}

fn format_http_json_response(status_line: &str, body: &str, cors_origin: Option<&str>) -> String {
    let mut headers = format!(
        "HTTP/1.1 {status_line}\r\nContent-Type: application/json\r\nVary: Origin\r\nContent-Length: {}\r\nConnection: close\r\n",
        body.len()
    );
    if let Some(origin) = cors_origin {
        headers.push_str(&format!("Access-Control-Allow-Origin: {origin}\r\n"));
    }
    headers.push_str("\r\n");
    headers.push_str(body);
    headers
}

type ParsedHttpRequest = (String, Vec<(String, String)>, Vec<u8>);

fn read_http_request(stream: &mut TcpStream) -> Result<ParsedHttpRequest, &'static str> {
    let deadline = Instant::now() + HTTP_READ_DEADLINE;
    let mut raw = Vec::with_capacity(4096);
    let mut chunk = [0u8; 4096];
    let header_end;
    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err("read_timeout");
        }
        let _ = stream.set_read_timeout(Some(remaining.min(Duration::from_secs(2))));
        match stream.read(&mut chunk) {
            Ok(0) => return Err("empty"),
            Ok(n) => {
                raw.extend_from_slice(&chunk[..n]);
                if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                    header_end = pos + 4;
                    break;
                }
                if raw.len() > 32 * 1024 {
                    return Err("headers_too_large");
                }
            }
            Err(err) if matches!(err.kind(), ErrorKind::TimedOut | ErrorKind::WouldBlock) => {
                if Instant::now() >= deadline {
                    return Err("read_timeout");
                }
            }
            Err(_) => return Err("read_error"),
        }
    }

    let head_str = String::from_utf8_lossy(&raw[..header_end - 4]);
    let mut lines = head_str.split("\r\n");
    let request_line = lines.next().unwrap_or("").to_string();
    if request_line.trim().is_empty() {
        return Err("bad_request");
    }
    let mut headers = Vec::new();
    let mut content_length = 0usize;
    let mut seen_host = false;
    let mut seen_origin = false;
    let mut seen_auth = false;
    let mut seen_content_length = false;

    for line in lines {
        if line.is_empty() {
            continue;
        }
        let Some((k, v)) = line.split_once(':') else {
            return Err("bad_request");
        };
        let key = k.trim().to_ascii_lowercase();
        let val = v.trim().to_string();
        match key.as_str() {
            "transfer-encoding" => return Err("unsupported_transfer_encoding"),
            "host" => {
                if seen_host {
                    return Err("duplicate_header");
                }
                seen_host = true;
            }
            "origin" => {
                if seen_origin {
                    return Err("duplicate_header");
                }
                seen_origin = true;
            }
            "authorization" => {
                if seen_auth {
                    return Err("duplicate_header");
                }
                seen_auth = true;
            }
            "content-length" => {
                if seen_content_length {
                    return Err("duplicate_header");
                }
                seen_content_length = true;
                content_length = val.parse::<usize>().map_err(|_| "bad_content_length")?;
                if content_length > MAX_HTTP_BODY_BYTES {
                    return Err("payload_too_large");
                }
            }
            _ => {}
        }
        headers.push((key, val));
    }

    let mut body = raw[header_end..].to_vec();
    if body.len() > MAX_HTTP_BODY_BYTES {
        return Err("payload_too_large");
    }
    while body.len() < content_length {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err("read_timeout");
        }
        let _ = stream.set_read_timeout(Some(remaining.min(Duration::from_secs(2))));
        match stream.read(&mut chunk) {
            Ok(0) => return Err("incomplete_body"),
            Ok(n) => {
                body.extend_from_slice(&chunk[..n]);
                if body.len() > MAX_HTTP_BODY_BYTES {
                    return Err("payload_too_large");
                }
            }
            Err(err) if matches!(err.kind(), ErrorKind::TimedOut | ErrorKind::WouldBlock) => {
                if Instant::now() >= deadline {
                    return Err("read_timeout");
                }
            }
            Err(_) => return Err("read_error"),
        }
    }
    body.truncate(content_length);
    Ok((request_line, headers, body))
}

struct ActiveConnGuard {
    counter: Arc<AtomicUsize>,
}

impl Drop for ActiveConnGuard {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::AcqRel);
    }
}

fn try_acquire_bridge_conn(counter: &Arc<AtomicUsize>) -> Option<ActiveConnGuard> {
    let mut current = counter.load(Ordering::Acquire);
    loop {
        if current >= MAX_BRIDGE_CONCURRENT_CONNS {
            return None;
        }
        match counter.compare_exchange_weak(
            current,
            current + 1,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => {
                return Some(ActiveConnGuard {
                    counter: counter.clone(),
                });
            }
            Err(next) => current = next,
        }
    }
}

fn handle_bridge_connection(
    mut stream: TcpStream,
    port: u16,
    privacy_state: &PrivacyState,
    bearer_token: &str,
    audit_dir: &Path,
    osi_state: Option<&crate::osi_live_v2::OsiLiveV2BridgeState>,
) {
    let expected_hosts = [format!("127.0.0.1:{port}"), format!("localhost:{port}")];
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_write_timeout(Some(Duration::from_secs(2)));
    let (request_line, headers, body) = match read_http_request(&mut stream) {
        Ok(parsed) => parsed,
        Err("payload_too_large") => {
            let resp = format_http_json_response(
                "413 Payload Too Large",
                "{\"error\":\"request body exceeds 2 MiB limit\"}",
                None,
            );
            let _ = stream.write_all(resp.as_bytes());
            return;
        }
        Err("headers_too_large") => {
            let resp = format_http_json_response(
                "431 Request Header Fields Too Large",
                "{\"error\":\"request headers exceed 32 KiB limit\"}",
                None,
            );
            let _ = stream.write_all(resp.as_bytes());
            return;
        }
        Err("read_timeout") => {
            let resp = format_http_json_response(
                "408 Request Timeout",
                "{\"error\":\"request read timed out\"}",
                None,
            );
            let _ = stream.write_all(resp.as_bytes());
            return;
        }
        Err(
            "bad_request"
            | "bad_content_length"
            | "duplicate_header"
            | "unsupported_transfer_encoding"
            | "incomplete_body",
        ) => {
            let resp = format_http_json_response(
                "400 Bad Request",
                "{\"error\":\"malformed or disallowed HTTP request headers\"}",
                None,
            );
            let _ = stream.write_all(resp.as_bytes());
            return;
        }
        Err(_) => return,
    };

    let header_val = |name: &str| -> Option<&str> {
        headers
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| v.as_str())
    };

    let host_ok = header_val("host")
        .is_some_and(|h| expected_hosts.iter().any(|exp| h.eq_ignore_ascii_case(exp)));
    if !host_ok {
        let resp = format_http_json_response("403 Forbidden", "{\"error\":\"invalid host\"}", None);
        let _ = stream.write_all(resp.as_bytes());
        return;
    }

    let origin = header_val("origin");
    if let Some(orig) = origin {
        if !is_allowed_loopback_origin_for_port(orig, port) {
            let resp = format_http_json_response(
                "403 Forbidden",
                "{\"error\":\"origin not allowed\"}",
                None,
            );
            let _ = stream.write_all(resp.as_bytes());
            return;
        }
    }

    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or("");
    let raw_target = parts.next().unwrap_or("");
    let path_only = raw_target.split('?').next().unwrap_or(raw_target);

    if method == "OPTIONS" {
        let mut resp = String::from(
            "HTTP/1.1 204 No Content\r\nVary: Origin\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization, X-OSI-Protocol, X-OSI-Source-App, X-OSI-Timestamp, X-OSI-Nonce, X-OSI-Signature\r\nConnection: close\r\n",
        );
        if let Some(orig) = origin {
            resp.push_str(&format!("Access-Control-Allow-Origin: {orig}\r\n"));
        }
        resp.push_str("\r\n");
        let _ = stream.write_all(resp.as_bytes());
        return;
    }

    let live_tier = privacy_state
        .get()
        .unwrap_or(PrivacyTier::MetricsOnlyRedaction);

    if method == "GET" && path_only == "/health" {
        let body_json = serde_json::json!({
            "ok": true,
            "app": "pixelogy",
            "version": env!("CARGO_PKG_VERSION"),
            "pid": std::process::id(),
            "privacyMode": live_tier,
            "osiLiveV2": live_tier != PrivacyTier::AirgappedLocalOnly,
        })
        .to_string();
        let resp = format_http_json_response("200 OK", &body_json, origin);
        let _ = stream.write_all(resp.as_bytes());
        return;
    }

    // Loopback `osi-live-v2` HMAC-SHA256 bridge endpoints (`/osi-live-v2`, `/api/biosuite/osi-live-v2`,
    // and `/status`). Enforces Hard Air-Gapped mode refusal, peer allowlist, replay guard, and HMAC-SHA256.
    if crate::osi_live_v2::is_osi_live_v2_http_path(path_only) {
        let air_gapped = live_tier == PrivacyTier::AirgappedLocalOnly;
        let (status_line, body_json) = if let Some(state) = osi_state {
            crate::osi_live_v2::handle_osi_live_v2_http_request(
                method,
                path_only,
                &headers,
                &body,
                state,
                air_gapped,
                crate::osi_live_v2::now_epoch_ms(),
            )
        } else {
            (
                "503 Service Unavailable",
                r#"{"protocol":"osi-live-v2","kind":"osi.ack.v2","ok":false,"code":"OSI_WEAK_SECRET","error":"osi-live-v2 bridge secret unavailable"}"#
                    .to_string(),
            )
        };
        let resp = format_http_json_response(status_line, &body_json, origin);
        let _ = stream.write_all(resp.as_bytes());
        return;
    }

    // Protected local AI CLI endpoints require the 0600 bearer token
    if path_only == "/api/ai-cli/status" || path_only == "/api/ai-cli" {
        let auth_ok = header_val("authorization")
            .and_then(|v| {
                v.strip_prefix("Bearer ")
                    .or_else(|| v.strip_prefix("bearer "))
            })
            .is_some_and(|tok| constant_time_eq(tok.trim().as_bytes(), bearer_token.as_bytes()));
        if !auth_ok {
            let resp = format_http_json_response(
                "401 Unauthorized",
                "{\"error\":\"missing or invalid bearer token\"}",
                origin,
            );
            let _ = stream.write_all(resp.as_bytes());
            return;
        }

        if method == "GET" && path_only == "/api/ai-cli/status" {
            let report = detect_external_tools_for_tier(live_tier);
            let detected_clis: Vec<serde_json::Value> = report
                .personal_ai_clis
                .iter()
                .map(|t| {
                    let is_local = t.tool == "ollama";
                    let (allowed_under_privacy, blocked_reason) = match live_tier {
                        PrivacyTier::AirgappedLocalOnly if !is_local => (
                            false,
                            serde_json::Value::String(format!(
                                "Air-gapped local-only privacy mode blocks cloud CLI '{}'.",
                                t.tool
                            )),
                        ),
                        PrivacyTier::MetricsOnlyRedaction
                            if !is_local && t.tool != "claude" =>
                        {
                            (
                                false,
                                serde_json::Value::String(format!(
                                    "PRIVACY_CLOUD_CLI_TOOLS_BLOCKED: Metrics-only redaction blocks '{}' because it retains file-reading tools; only tool-free 'claude' or local 'ollama' is permitted.",
                                    t.tool
                                )),
                            )
                        }
                        _ => (true, serde_json::Value::Null),
                    };
                    let visible_path = t.resolved_path.clone();
                    serde_json::json!({
                        "cli": t.tool,
                        "installed": t.available,
                        "version": t.version,
                        "path": visible_path,
                        "binaryPath": visible_path,
                        "authenticatedHint": t.auth_hint,
                        "allowedUnderCurrentPrivacy": allowed_under_privacy,
                        "blockedReason": blocked_reason,
                    })
                })
                .collect();
            let body_json = serde_json::json!({
                "ok": true,
                "privacyTier": live_tier,
                "bioformats2raw": report.bioformats2raw,
                "tools": report.personal_ai_clis,
                "detectedClis": detected_clis,
            })
            .to_string();
            let resp = format_http_json_response("200 OK", &body_json, origin);
            let _ = stream.write_all(resp.as_bytes());
            return;
        }

        if method == "POST" && path_only == "/api/ai-cli" {
            let parsed_value = serde_json::from_slice::<serde_json::Value>(&body);
            let has_preview_b64 = parsed_value
                .as_ref()
                .ok()
                .and_then(|v| v.get("imagePreviewBase64"))
                .and_then(|v| v.as_str())
                .is_some_and(|s| !s.trim().is_empty());
            let sanitize_err = |msg: &str| -> String {
                let redacted = redact_cli_output_secrets(msg);
                if live_tier != PrivacyTier::OpenLocalDefault {
                    scrub_local_paths(&redacted)
                } else {
                    redacted
                }
            };

            match serde_json::from_slice::<PersonalAiCliRequest>(&body) {
                Ok(req) => {
                    let effective = PrivacyTier::strictest(live_tier, req.privacy_tier);
                    let tool_lower = req.tool.trim().to_ascii_lowercase();
                    let has_image_att = attachments_contain_pixels(&req.attachments);
                    if has_image_att
                        && matches!(
                            effective,
                            PrivacyTier::MetricsOnlyRedaction | PrivacyTier::AirgappedLocalOnly
                        )
                    {
                        append_audit_event(
                            audit_dir,
                            &tool_lower,
                            effective,
                            "blocked_pixel_redacted",
                        );
                        let body_json = serde_json::json!({
                            "error": format!(
                                "Privacy policy ({effective:?}) blocks image/pixel attachments on POST /api/ai-cli."
                            ),
                            "code": "PRIVACY_PIXEL_REDACTED",
                        })
                        .to_string();
                        let resp = format_http_json_response("403 Forbidden", &body_json, origin);
                        let _ = stream.write_all(resp.as_bytes());
                        return;
                    }
                    if has_preview_b64 {
                        if effective == PrivacyTier::MetricsOnlyRedaction {
                            append_audit_event(
                                audit_dir,
                                &tool_lower,
                                effective,
                                "blocked_pixel_redacted",
                            );
                            let body_json = serde_json::json!({
                                "error": "Metrics-only redaction policy blocks imagePreviewBase64 payloads.",
                                "code": "PRIVACY_PIXEL_REDACTED",
                            })
                            .to_string();
                            let resp =
                                format_http_json_response("403 Forbidden", &body_json, origin);
                            let _ = stream.write_all(resp.as_bytes());
                            return;
                        }
                        if effective == PrivacyTier::AirgappedLocalOnly && tool_lower != "ollama" {
                            append_audit_event(
                                audit_dir,
                                &tool_lower,
                                effective,
                                "blocked_airgapped",
                            );
                            let body_json = serde_json::json!({
                                "error": format!("Air-gapped local-only privacy mode blocks cloud CLI '{tool_lower}'."),
                                "code": "PRIVACY_AIRGAPPED_BLOCKED",
                            })
                            .to_string();
                            let resp =
                                format_http_json_response("403 Forbidden", &body_json, origin);
                            let _ = stream.write_all(resp.as_bytes());
                            return;
                        }
                        if effective == PrivacyTier::AirgappedLocalOnly {
                            append_audit_event(
                                audit_dir,
                                &tool_lower,
                                effective,
                                "blocked_pixel_redacted",
                            );
                            let body_json = serde_json::json!({
                                "error": "Air-gapped local-only policy blocks imagePreviewBase64 payloads on POST /api/ai-cli.",
                                "code": "PRIVACY_PIXEL_REDACTED",
                            })
                            .to_string();
                            let resp =
                                format_http_json_response("403 Forbidden", &body_json, origin);
                            let _ = stream.write_all(resp.as_bytes());
                            return;
                        }
                        let body_json = serde_json::json!({
                            "error": "imagePreviewBase64 is not supported on POST /api/ai-cli; pass a local image_path with local ollama or use MCP render_preview_png.",
                            "code": "UNSUPPORTED_IMAGE_PREVIEW_BASE64",
                        })
                        .to_string();
                        let resp = format_http_json_response("400 Bad Request", &body_json, origin);
                        let _ = stream.write_all(resp.as_bytes());
                        return;
                    }
                    match run_personal_ai_cli_with_policy(&req, live_tier, Some(audit_dir)) {
                        Ok(out) => {
                            let body_json =
                                serde_json::to_string(&out).unwrap_or_else(|_| "{}".to_string());
                            let resp = format_http_json_response("200 OK", &body_json, origin);
                            let _ = stream.write_all(resp.as_bytes());
                        }
                        Err(DesktopError::PrivacyBlocked { code, message }) => {
                            let body_json = serde_json::json!({
                                "error": sanitize_err(&message),
                                "code": code,
                            })
                            .to_string();
                            let resp =
                                format_http_json_response("403 Forbidden", &body_json, origin);
                            let _ = stream.write_all(resp.as_bytes());
                        }
                        Err(DesktopError::BadRequest(msg)) => {
                            let body_json =
                                serde_json::json!({ "error": sanitize_err(&msg) }).to_string();
                            let resp =
                                format_http_json_response("400 Bad Request", &body_json, origin);
                            let _ = stream.write_all(resp.as_bytes());
                        }
                        Err(err) => {
                            let body_json = serde_json::json!({
                                "error": sanitize_err(&err.to_string())
                            })
                            .to_string();
                            let resp =
                                format_http_json_response("502 Bad Gateway", &body_json, origin);
                            let _ = stream.write_all(resp.as_bytes());
                        }
                    }
                }
                Err(e) => {
                    let body_json = serde_json::json!({
                        "error": sanitize_err(&format!("Invalid JSON body: {e}"))
                    })
                    .to_string();
                    let resp = format_http_json_response("400 Bad Request", &body_json, origin);
                    let _ = stream.write_all(resp.as_bytes());
                }
            }
            return;
        }
    }

    let resp = format_http_json_response("404 Not Found", "{\"error\":\"not found\"}", origin);
    let _ = stream.write_all(resp.as_bytes());
}

fn spawn_loopback_bridge_listener(
    listener: TcpListener,
    port: u16,
    privacy_state: PrivacyState,
    bearer_token: String,
    audit_dir: PathBuf,
    shutdown: Arc<AtomicBool>,
) -> Result<JoinHandle<()>, DesktopError> {
    listener.set_nonblocking(true)?;
    let active_conns = Arc::new(AtomicUsize::new(0));

    let handle = thread::Builder::new()
        .name(format!("pixelogy-bridge-{port}"))
        .spawn(move || {
            let osi_state =
                crate::osi_live_v2::OsiLiveV2BridgeState::from_env_or_token(&bearer_token).ok();
            let bearer_token = Arc::new(bearer_token);
            let audit_dir = Arc::new(audit_dir);
            while !shutdown.load(Ordering::SeqCst) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        if shutdown.load(Ordering::SeqCst) {
                            break;
                        }
                        let Some(guard) = try_acquire_bridge_conn(&active_conns) else {
                            let _ = stream.set_nonblocking(false);
                            let _ = stream.set_write_timeout(Some(Duration::from_millis(500)));
                            let resp = format_http_json_response(
                                "503 Service Unavailable",
                                "{\"error\":\"loopback bridge busy\"}",
                                None,
                            );
                            let _ = stream.write_all(resp.as_bytes());
                            continue;
                        };
                        let privacy_clone = privacy_state.clone();
                        let token_clone = bearer_token.clone();
                        let audit_clone = audit_dir.clone();
                        let osi_clone = osi_state.clone();
                        let spawn_res = thread::Builder::new()
                            .name(format!("pixelogy-bridge-conn-{port}"))
                            .spawn(move || {
                                let _guard = guard;
                                handle_bridge_connection(
                                    stream,
                                    port,
                                    &privacy_clone,
                                    &token_clone,
                                    &audit_clone,
                                    osi_clone.as_ref(),
                                );
                            });
                        if spawn_res.is_err() {
                            // `guard` was moved into closure and dropped on Err, releasing slot.
                        }
                    }
                    Err(err) if err.kind() == ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(20));
                    }
                    Err(_) => break,
                }
            }
        })
        .map_err(|e| {
            DesktopError::ToolError(format!("Failed to spawn loopback bridge thread: {e}"))
        })?;

    Ok(handle)
}

/// Register desktop loopback runtime metadata (`~/.pixelogy/desktop-runtime.json`, `0600`)
/// backed by a live `PrivacyState` and serving `/health`, `/api/ai-cli/status`, and `/api/ai-cli`.
pub fn register_desktop_runtime_managed_with_privacy(
    base_dir: &Path,
    preferred_port: u16,
    privacy_state: PrivacyState,
) -> Result<DesktopRuntimeHandle, DesktopError> {
    let (token_path, token) = ensure_mcp_token(base_dir)?;
    let runtime_file = base_dir.join("desktop-runtime.json");

    // Preserve any already-live MCP / desktop server instead of clobbering its runtime file
    if let Ok(existing_raw) = fs::read_to_string(&runtime_file) {
        if let Ok(existing) = serde_json::from_str::<DesktopRuntimeFile>(&existing_raw) {
            let existing_port = existing
                .mcp_http_url
                .as_deref()
                .and_then(parse_loopback_port_from_url)
                .or_else(|| {
                    existing
                        .http_base_url
                        .as_deref()
                        .and_then(parse_loopback_port_from_url)
                })
                .or_else(|| {
                    existing
                        .ws_url
                        .as_deref()
                        .and_then(parse_loopback_port_from_url)
                });
            if let Some(existing_port) = existing_port {
                if probe_loopback_health(existing_port) {
                    let info = DesktopRuntimeInfo {
                        app: existing.app,
                        identifier: "org.pixelogy.desktop".to_string(),
                        version: existing.app_version,
                        pid: existing.pid,
                        host: "127.0.0.1".to_string(),
                        port: existing_port,
                        bridge_mode: existing.bridge_mode,
                        ws_url: existing.ws_url,
                        mcp_url: existing.mcp_http_url,
                        http_base_url: existing
                            .http_base_url
                            .unwrap_or_else(|| format!("http://127.0.0.1:{existing_port}")),
                        token_path: token_path.to_string_lossy().to_string(),
                        runtime_file: runtime_file.to_string_lossy().to_string(),
                        protocol_scheme: crate::protocol::BIOIMG_SCHEME.to_string(),
                        biosuite_ports: BioSuitePorts {
                            pixelogy: existing_port,
                            sigcurve: SIGCURVE_BRIDGE_PORT,
                            flowcyto: FLOWCYTO_BRIDGE_PORT,
                        },
                        owned_runtime_file: false,
                    };
                    return Ok(DesktopRuntimeHandle {
                        info,
                        runtime_file_path: runtime_file,
                        owned_runtime_file: false,
                        shutdown: Arc::new(AtomicBool::new(true)),
                        listener_port: None,
                        thread: None,
                    });
                }
            }
        }
    }

    let listener = match TcpListener::bind(("127.0.0.1", preferred_port)) {
        Ok(l) => l,
        Err(_) => TcpListener::bind(("127.0.0.1", 0))?,
    };
    let port = listener.local_addr()?.port();
    let privacy_mode = privacy_state
        .get()
        .unwrap_or(PrivacyTier::MetricsOnlyRedaction);
    let shutdown = Arc::new(AtomicBool::new(false));
    let thread = spawn_loopback_bridge_listener(
        listener,
        port,
        privacy_state,
        token.clone(),
        base_dir.to_path_buf(),
        shutdown.clone(),
    )?;

    let http_base_url = format!("http://127.0.0.1:{port}");
    let bridge_mode = "desktop_ai_cli_only".to_string();
    let schema_doc = DesktopRuntimeFile {
        version: 1,
        app: "pixelogy".to_string(),
        app_version: env!("CARGO_PKG_VERSION").to_string(),
        pid: std::process::id(),
        started_at: format_utc_iso8601(SystemTime::now()),
        ws_url: None,
        mcp_http_url: None,
        http_base_url: Some(http_base_url.clone()),
        bridge_mode: bridge_mode.clone(),
        handoff_token: token,
        privacy_mode,
        protocols: vec![
            crate::protocol::BIOIMG_SCHEME.to_string(),
            "desktop-ai-cli-v1".to_string(),
            "osi-live-v2".to_string(),
            "pixelogy-ort-v1".to_string(),
            "pixelogy-study-v1".to_string(),
            "pixelogy-spatial-omics-v1".to_string(),
        ],
    };
    let json = serde_json::to_vec_pretty(&schema_doc)?;
    write_atomic_0600(&runtime_file, &json)?;

    let info = DesktopRuntimeInfo {
        app: schema_doc.app,
        identifier: "org.pixelogy.desktop".to_string(),
        version: schema_doc.app_version,
        pid: schema_doc.pid,
        host: "127.0.0.1".to_string(),
        port,
        bridge_mode,
        ws_url: None,
        mcp_url: None,
        http_base_url,
        token_path: token_path.to_string_lossy().to_string(),
        runtime_file: runtime_file.to_string_lossy().to_string(),
        protocol_scheme: crate::protocol::BIOIMG_SCHEME.to_string(),
        biosuite_ports: BioSuitePorts {
            pixelogy: port,
            sigcurve: SIGCURVE_BRIDGE_PORT,
            flowcyto: FLOWCYTO_BRIDGE_PORT,
        },
        owned_runtime_file: true,
    };

    Ok(DesktopRuntimeHandle {
        info,
        runtime_file_path: runtime_file,
        owned_runtime_file: true,
        shutdown,
        listener_port: Some(port),
        thread: Some(thread),
    })
}

/// Register desktop loopback runtime metadata with a fixed initial `PrivacyTier`.
pub fn register_desktop_runtime_managed(
    base_dir: &Path,
    preferred_port: u16,
    privacy_mode: PrivacyTier,
) -> Result<DesktopRuntimeHandle, DesktopError> {
    register_desktop_runtime_managed_with_privacy(
        base_dir,
        preferred_port,
        PrivacyState::new(privacy_mode),
    )
}

/// Convenience wrapper for callers that only need `DesktopRuntimeInfo` without managing a live
/// server handle (writes schema-compliant `desktop-runtime.json` without leaving a background thread).
pub fn register_desktop_runtime(
    base_dir: &Path,
    preferred_port: u16,
) -> Result<DesktopRuntimeInfo, DesktopError> {
    let mut handle =
        register_desktop_runtime_managed(base_dir, preferred_port, PrivacyTier::OpenLocalDefault)?;
    let info = handle.info.clone();
    handle.owned_runtime_file = false;
    handle.shutdown_and_cleanup();
    Ok(info)
}

#[cfg(unix)]
fn is_executable_file(path: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt;
    fs::metadata(path)
        .map(|m| m.is_file() && (m.permissions().mode() & 0o111) != 0)
        .unwrap_or(false)
}

#[cfg(not(unix))]
fn is_executable_file(path: &Path) -> bool {
    path.is_file()
}

/// Curated deterministic search directories for macOS/Linux GUI `.app` launches where Finder
/// only supplies `/usr/bin:/bin:/usr/sbin:/sbin` (never invokes a user shell).
#[cfg(unix)]
fn curated_gui_search_dirs() -> Vec<PathBuf> {
    let mut dirs = vec![
        PathBuf::from("/opt/homebrew/bin"),
        PathBuf::from("/usr/local/bin"),
    ];
    if let Some(home) = user_home_dir() {
        dirs.push(home.join(".local/bin"));
        dirs.push(home.join(".claude/local"));
        dirs.push(home.join(".npm-global/bin"));
        dirs.push(home.join(".volta/bin"));
        dirs.push(home.join(".bun/bin"));
        // Pick latest sorted nvm node bin dir if present
        let nvm_versions = home.join(".nvm/versions/node");
        if let Ok(entries) = fs::read_dir(&nvm_versions) {
            let mut versions: Vec<PathBuf> = entries
                .flatten()
                .map(|e| e.path().join("bin"))
                .filter(|p| p.is_dir())
                .collect();
            versions.sort();
            if let Some(latest) = versions.pop() {
                dirs.push(latest);
            }
        }
    }
    dirs.push(PathBuf::from("/Applications/Ollama.app/Contents/Resources"));
    dirs
}

pub fn find_on_path(exe_name: &str) -> Option<PathBuf> {
    #[cfg(windows)]
    let pathext: Vec<String> = std::env::var("PATHEXT")
        .unwrap_or_else(|_| ".EXE;.CMD;.BAT".to_string())
        .split(';')
        .filter(|s| !s.trim().is_empty())
        .map(|s| s.trim().to_ascii_lowercase())
        .collect();

    if let Some(path_var) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_var) {
            #[cfg(windows)]
            {
                for ext in &pathext {
                    let candidate = dir.join(format!("{exe_name}{ext}"));
                    if is_executable_file(&candidate) {
                        return Some(candidate);
                    }
                }
            }
            #[cfg(unix)]
            {
                let full = dir.join(exe_name);
                if is_executable_file(&full) {
                    return Some(full);
                }
            }
        }
    }

    #[cfg(unix)]
    {
        for dir in curated_gui_search_dirs() {
            let full = dir.join(exe_name);
            if is_executable_file(&full) {
                return Some(full);
            }
        }
    }

    None
}

/// On Windows, resolve npm `.cmd`/`.bat` shims directly to `node.exe <script.js>` to avoid
/// `cmd.exe` `%ENV_VAR%` expansion and multiline-argument failures.
#[cfg(windows)]
fn resolve_command_for_spawn(bin: &Path) -> Result<(PathBuf, Vec<String>), DesktopError> {
    let ext = bin
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    if ext != "cmd" && ext != "bat" {
        return Ok((bin.to_path_buf(), Vec::new()));
    }
    let shim = fs::read_to_string(bin).map_err(|e| {
        DesktopError::ToolError(format!(
            "Failed to inspect Windows shim {}: {e}",
            bin.display()
        ))
    })?;
    let bin_dir = bin.parent().unwrap_or_else(|| Path::new("."));
    for line in shim.lines() {
        for token in line.split('"') {
            let trimmed = token.trim();
            if let Some(rel) = trimmed
                .strip_prefix("%dp0%\\")
                .or_else(|| trimmed.strip_prefix("%~dp0\\"))
                .or_else(|| trimmed.strip_prefix("%dp0%/"))
                .or_else(|| trimmed.strip_prefix("%~dp0/"))
            {
                let lower = rel.to_ascii_lowercase();
                if lower.ends_with(".js") || lower.ends_with(".mjs") || lower.ends_with(".cjs") {
                    let script_path = bin_dir.join(rel);
                    if script_path.is_file() {
                        let node_bin = find_on_path("node").ok_or_else(|| {
                            DesktopError::ToolError(
                                "Node.js binary 'node.exe' not found on PATH to execute npm CLI directly"
                                    .to_string(),
                            )
                        })?;
                        return Ok((node_bin, vec![script_path.to_string_lossy().to_string()]));
                    }
                }
            }
        }
    }
    Err(DesktopError::ToolError(format!(
        "Refusing to execute batch shim '{}' via cmd.exe; install a native executable or standard npm JS shim",
        bin.display()
    )))
}

#[cfg(not(windows))]
fn resolve_command_for_spawn(bin: &Path) -> Result<(PathBuf, Vec<String>), DesktopError> {
    Ok((bin.to_path_buf(), Vec::new()))
}

fn read_bounded_stream<R: Read + Send + 'static>(
    mut stream: R,
    max_bytes: usize,
) -> mpsc::Receiver<Vec<u8>> {
    let (tx, rx) = mpsc::channel();
    let _ = thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = stream
            .by_ref()
            .take((max_bytes as u64).saturating_add(1))
            .read_to_end(&mut buf);
        if buf.len() > max_bytes {
            buf.truncate(max_bytes);
        }
        let _ = tx.send(buf);
    });
    rx
}

fn run_command_bounded(
    cmd: &mut Command,
    stdin_payload: Option<&[u8]>,
    timeout: Duration,
    max_output_bytes: usize,
) -> Result<(Option<i32>, String, String), DesktopError> {
    cmd.stdin(if stdin_payload.is_some() {
        Stdio::piped()
    } else {
        Stdio::null()
    })
    .stdout(Stdio::piped())
    .stderr(Stdio::piped());

    let mut child = cmd.spawn()?;
    if let Some(data) = stdin_payload {
        let owned = data.to_vec();
        if let Some(mut stdin) = child.stdin.take() {
            let _ = thread::spawn(move || {
                let _ = stdin.write_all(&owned);
            });
        }
    }

    let stdout_rx = child
        .stdout
        .take()
        .map(|s| read_bounded_stream(s, max_output_bytes));
    let stderr_rx = child
        .stderr
        .take()
        .map(|s| read_bounded_stream(s, max_output_bytes));

    let start = Instant::now();
    let status = loop {
        match child.try_wait()? {
            Some(status) => break status,
            None if start.elapsed() >= timeout => {
                let _ = child.kill();
                let _ = child.wait();
                // Do NOT block indefinitely on `join()` — a surviving grandchild process may
                // still hold stdout/stderr pipe descriptors open after the direct child is killed.
                return Err(DesktopError::ToolError(format!(
                    "Subprocess timed out after {}s",
                    timeout.as_secs_f32()
                )));
            }
            None => thread::sleep(Duration::from_millis(10)),
        }
    };

    let pipe_grace = Duration::from_secs(2);
    let stdout_bytes = stdout_rx
        .and_then(|rx| rx.recv_timeout(pipe_grace).ok())
        .unwrap_or_default();
    let stderr_bytes = stderr_rx
        .and_then(|rx| rx.recv_timeout(pipe_grace).ok())
        .unwrap_or_default();

    Ok((
        status.code(),
        String::from_utf8_lossy(&stdout_bytes).into_owned(),
        String::from_utf8_lossy(&stderr_bytes).into_owned(),
    ))
}

fn probe_ollama_reachable_with_models() -> bool {
    let addr = SocketAddr::from(([127, 0, 0, 1], 11434));
    let Ok(mut stream) = TcpStream::connect_timeout(&addr, Duration::from_millis(150)) else {
        return false;
    };
    let _ = stream.set_read_timeout(Some(Duration::from_millis(200)));
    let _ = stream.set_write_timeout(Some(Duration::from_millis(200)));
    if stream
        .write_all(b"GET /api/tags HTTP/1.1\r\nHost: 127.0.0.1:11434\r\nConnection: close\r\n\r\n")
        .is_err()
    {
        return false;
    }
    let mut buf = vec![0u8; 4096];
    let n = stream.read(&mut buf).unwrap_or(0);
    let resp = String::from_utf8_lossy(&buf[..n]);
    (resp.starts_with("HTTP/1.1 200") || resp.starts_with("HTTP/1.0 200"))
        && resp.contains("\"models\"")
}

/// Fast local metadata-only authentication/readiness hint (never reads secrets!).
fn detect_auth_hint(tool: &str) -> (bool, &'static str) {
    let Some(home) = user_home_dir() else {
        return (false, "unknown");
    };
    match tool {
        "claude" => {
            let signed_in = home.join(".claude.json").is_file()
                || home.join(".claude/.credentials.json").is_file()
                || home.join(".claude/settings.json").is_file()
                || home.join(".claude").is_dir();
            if signed_in {
                (true, "likely_signed_in")
            } else {
                (false, "needs_login")
            }
        }
        "codex" => {
            let signed_in = home.join(".codex/auth.json").is_file()
                || home.join(".codex/config.toml").is_file();
            if signed_in {
                (true, "likely_signed_in")
            } else {
                (false, "needs_login")
            }
        }
        "gemini" => {
            let signed_in = home.join(".gemini/oauth_creds.json").is_file()
                || home.join(".gemini/google_accounts.json").is_file()
                || home.join(".gemini/settings.json").is_file();
            if signed_in {
                (true, "likely_signed_in")
            } else {
                (false, "needs_login")
            }
        }
        "ollama" => {
            if probe_ollama_reachable_with_models() {
                (true, "likely_signed_in")
            } else {
                (false, "needs_login")
            }
        }
        _ => (false, "unknown"),
    }
}

fn probe_cli_tool(name: &str) -> ExternalToolInfo {
    let Some(bin) = find_on_path(name) else {
        return ExternalToolInfo {
            tool: name.to_string(),
            available: false,
            resolved_path: None,
            version: None,
            authenticated_hint: false,
            auth_hint: "unknown".to_string(),
        };
    };

    let version = resolve_command_for_spawn(&bin)
        .ok()
        .and_then(|(exe, pre_args)| {
            let mut cmd = Command::new(&exe);
            cmd.args(&pre_args).arg("--version");
            run_command_bounded(&mut cmd, None, PROBE_TIMEOUT, 64 * 1024)
                .ok()
                .and_then(|(_code, stdout, stderr)| {
                    let s = stdout.trim();
                    if !s.is_empty() {
                        Some(s.lines().next().unwrap_or(s).to_string())
                    } else {
                        let e = stderr.trim();
                        (!e.is_empty()).then(|| e.lines().next().unwrap_or(e).to_string())
                    }
                })
        });
    let (authenticated_hint, auth_hint) = detect_auth_hint(name);

    ExternalToolInfo {
        tool: name.to_string(),
        available: true,
        resolved_path: Some(bin.to_string_lossy().to_string()),
        version,
        authenticated_hint,
        auth_hint: auth_hint.to_string(),
    }
}

/// Detect optional user-installed `bioformats2raw` and personal AI subscription CLIs
/// (`claude`, `codex`, `gemini`, `ollama`).
pub fn detect_external_tools() -> ExternalToolsReport {
    let bioformats2raw = detect_bioformats2raw(None);
    let personal_ai_clis = ["claude", "codex", "gemini", "ollama"]
        .iter()
        .map(|tool| probe_cli_tool(tool))
        .collect();
    ExternalToolsReport {
        bioformats2raw,
        personal_ai_clis,
    }
}

/// Detect external tools while redacting local filesystem paths whenever `tier != OpenLocalDefault`.
pub fn detect_external_tools_for_tier(tier: PrivacyTier) -> ExternalToolsReport {
    let mut report = detect_external_tools();
    if tier != PrivacyTier::OpenLocalDefault {
        report.bioformats2raw.resolved_path = None;
        for tool in &mut report.personal_ai_clis {
            tool.resolved_path = None;
        }
    }
    report
}

fn append_audit_event(audit_dir: &Path, tool: &str, privacy_tier: PrivacyTier, status: &str) {
    let _ = create_dir_0700(audit_dir);
    let log_path = audit_dir.join("mcp-audit.jsonl");
    if fs::symlink_metadata(&log_path).is_ok_and(|m| m.file_type().is_symlink()) {
        return;
    }
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let entry = serde_json::json!({
        "ts_unix_s": ts,
        "source": "desktop_personal_ai_cli",
        "tool": tool,
        "privacy_tier": privacy_tier,
        "status": status,
    });
    if let Ok(mut f) = open_file_0600_append(&log_path) {
        let _ = writeln!(f, "{entry}");
        let _ = set_file_mode_0600(&log_path);
    }
}

fn is_known_file_extension(token: &str) -> bool {
    let trimmed = token.trim_end_matches(['.', ':', '!', '?']);
    let Some(dot) = trimmed.rfind('.') else {
        return false;
    };
    if dot == 0 || dot + 1 >= trimmed.len() {
        return false;
    }
    let ext = &trimmed[dot + 1..];
    if ext.len() > 8 || !ext.bytes().all(|b| b.is_ascii_alphanumeric()) {
        return false;
    }
    matches!(
        ext.to_ascii_lowercase().as_str(),
        "tif"
            | "tiff"
            | "btf"
            | "svs"
            | "nd2"
            | "czi"
            | "ndpi"
            | "mrxs"
            | "qptiff"
            | "gel"
            | "png"
            | "jpg"
            | "jpeg"
            | "gif"
            | "webp"
            | "bmp"
            | "dcm"
            | "nii"
            | "gz"
            | "zarr"
            | "h5"
            | "hdf5"
            | "ome"
            | "onnx"
            | "json"
            | "jsonl"
            | "csv"
            | "tsv"
            | "txt"
            | "pdf"
            | "svg"
            | "fcs"
            | "pzfx"
            | "md"
            | "toml"
            | "yaml"
            | "yml"
            | "xml"
            | "log"
            | "py"
            | "js"
            | "ts"
            | "rs"
            | "sh"
            | "zip"
            | "tar"
            | "bin"
            | "dat"
            | "raw"
            | "env"
            | "key"
            | "pem"
    )
}

/// Extend an embedded path across internal spaces (e.g. `/Users/alice/My Clinical Scans/patient 01.tif`
/// or `C:\Users\Dr Alice\My Docs\blot 1.tif`) without gobbling trailing prose.
/// All byte indices and slices are strictly aligned to valid UTF-8 character boundaries.
fn advance_path_end(
    text: &str,
    start: usize,
    init_end: usize,
    sep: u8,
    enclosing_quote: Option<u8>,
) -> usize {
    let len = text.len();
    let floor_char_boundary = |mut idx: usize| -> usize {
        idx = idx.min(len);
        while idx > 0 && !text.is_char_boundary(idx) {
            idx -= 1;
        }
        idx
    };
    let ceil_char_boundary = |mut idx: usize| -> usize {
        idx = idx.min(len);
        while idx < len && !text.is_char_boundary(idx) {
            idx += 1;
        }
        idx
    };
    let is_hard_delim = |ch: char| {
        matches!(
            ch,
            '\n' | '\r' | '\t' | '\'' | '"' | ',' | ';' | ')' | '}' | ']' | '<' | '>'
        )
    };

    let start = floor_char_boundary(start);
    let init_end = ceil_char_boundary(init_end).max(start);

    if let Some(q) = enclosing_quote {
        let q_ch = char::from(q);
        for (rel, ch) in text[init_end..].char_indices() {
            if ch == q_ch || ch == '\n' || ch == '\r' {
                return init_end + rel;
            }
        }
        return len;
    }

    let mut end = len;
    for (rel, ch) in text[init_end..].char_indices() {
        if ch == ' ' || is_hard_delim(ch) {
            end = init_end + rel;
            break;
        }
    }

    let sep_ch = char::from(sep);
    // Repeatedly extend across single spaces if the current candidate does not yet end in a
    // known file extension and a bounded lookahead finds another path separator or file extension.
    loop {
        if end >= len || !text[end..].starts_with(' ') {
            break;
        }
        let current = &text[start..end];
        if is_known_file_extension(current) {
            break;
        }
        // Look ahead up to 128 bytes (clamped to a valid UTF-8 char boundary!) for another
        // path separator or known file extension.
        let look_limit = floor_char_boundary(len.min(end.saturating_add(128)));
        if look_limit <= end + 1 {
            break;
        }
        let mut next_end: Option<usize> = None;
        let mut words = 0usize;
        let mut scan_stop = look_limit;
        for (rel, ch) in text[end + 1..look_limit].char_indices() {
            let pos = end + 1 + rel;
            if is_hard_delim(ch) {
                scan_stop = pos;
                break;
            }
            if ch == ' ' {
                let word_start = text[..pos].rfind(' ').map(|p| p + 1).unwrap_or(end + 1);
                let word = &text[word_start..pos];
                if is_known_file_extension(word) {
                    next_end = Some(pos);
                    scan_stop = pos;
                    break;
                }
                words += 1;
                if words >= 4 {
                    scan_stop = pos;
                    break;
                }
                continue;
            }
            if ch == sep_ch {
                // Found another path separator after space(s): extend through this separator and its segment.
                let seg_start = pos + sep_ch.len_utf8();
                let mut seg_end = len;
                for (seg_rel, seg_ch) in text[seg_start..].char_indices() {
                    if seg_ch == ' ' || is_hard_delim(seg_ch) {
                        seg_end = seg_start + seg_rel;
                        break;
                    }
                }
                next_end = Some(seg_end);
                scan_stop = pos;
                break;
            }
        }
        if next_end.is_none() && scan_stop > end + 1 {
            let word_start = text[..scan_stop]
                .rfind(' ')
                .map(|p| p + 1)
                .unwrap_or(end + 1);
            let word = &text[word_start..scan_stop];
            if is_known_file_extension(word) {
                next_end = Some(scan_stop);
            }
        }
        match next_end {
            Some(advanced) if advanced > end => {
                end = floor_char_boundary(advanced);
            }
            _ => break,
        }
    }

    // Strip trailing sentence punctuation like `.` or `:` that follows a complete path token.
    while end > start + 1 {
        let Some(last_ch) = text[start..end].chars().next_back() else {
            break;
        };
        if last_ch == ':' || last_ch == '.' {
            if last_ch == '.' && is_known_file_extension(&text[start..end]) {
                break;
            }
            end -= last_ch.len_utf8();
        } else {
            break;
        }
    }
    floor_char_boundary(end)
}

/// Scrub embedded local filesystem paths (POSIX multi-segment paths, `~/...`, `file://...`,
/// Windows drive and UNC paths, including paths containing spaces) before sending prompts or
/// returning outputs under `MetricsOnlyRedaction` / `AirgappedLocalOnly`.
pub fn scrub_local_paths(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;

    let is_path_delim = |b: u8| {
        b.is_ascii_whitespace()
            || matches!(
                b,
                b'\'' | b'"' | b',' | b';' | b')' | b'}' | b']' | b'<' | b'>'
            )
    };

    while i < len {
        let prev_ok = i == 0
            || is_path_delim(bytes[i - 1])
            || matches!(bytes[i - 1], b'(' | b'[' | b'{' | b'=' | b':');
        let enclosing_quote = if i > 0 && matches!(bytes[i - 1], b'"' | b'\'') {
            Some(bytes[i - 1])
        } else {
            None
        };

        // 1. file:// URI
        if prev_ok
            && len - i >= 7
            && text[i..]
                .get(..7)
                .is_some_and(|p| p.eq_ignore_ascii_case("file://"))
        {
            let end = advance_path_end(text, i, i + 7, b'/', enclosing_quote);
            out.push_str("[REDACTED_PATH]");
            i = end;
            continue;
        }

        // 2. ~/... home-relative path
        if prev_ok && i + 2 < len && bytes[i] == b'~' && bytes[i + 1] == b'/' {
            let end = advance_path_end(text, i, i + 2, b'/', enclosing_quote);
            out.push_str("[REDACTED_PATH]");
            i = end;
            continue;
        }

        // 3. Windows drive path (e.g. C:\Users\...) or UNC path (\\server\share\...)
        if prev_ok
            && ((i + 3 < len
                && bytes[i].is_ascii_alphabetic()
                && bytes[i + 1] == b':'
                && bytes[i + 2] == b'\\')
                || (i + 3 < len && bytes[i] == b'\\' && bytes[i + 1] == b'\\'))
        {
            let end = advance_path_end(text, i, i + 2, b'\\', enclosing_quote);
            out.push_str("[REDACTED_PATH]");
            i = end;
            continue;
        }

        // 4. POSIX absolute multi-segment path (/seg1/seg2...)
        if prev_ok && bytes[i] == b'/' && (i == 0 || bytes[i - 1] != b'/') {
            let end = advance_path_end(text, i, i + 1, b'/', enclosing_quote);
            let candidate = &text[i..end];
            let slash_count = candidate.as_bytes()[1..]
                .iter()
                .filter(|&&b| b == b'/')
                .count();
            // Require at least 2 segments (e.g. /hospital/patient.tif or /Users/alice/blot.tif)
            if slash_count >= 1 && end > i + 3 && !candidate.starts_with("//") {
                out.push_str("[REDACTED_PATH]");
                i = end;
                continue;
            }
        }

        // Advance one UTF-8 char
        let ch = text[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn is_secret_token_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.' | b'~' | b'+' | b'/' | b'=')
}

/// Redact echoed API keys, Bearer tokens, and secret key=value assignments from captured
/// subprocess stdout, stderr, and error responses (parity with TS `redactCliOutputSecrets`).
pub fn redact_cli_output_secrets(text: &str) -> String {
    if text.is_empty() {
        return String::new();
    }
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut out = String::with_capacity(len);
    let mut i = 0usize;

    let is_word_boundary_before = |idx: usize| {
        idx == 0 || !(bytes[idx - 1].is_ascii_alphanumeric() || bytes[idx - 1] == b'_')
    };

    while i < len {
        let rest = &text[i..];

        // 1. `Bearer <token>`
        if is_word_boundary_before(i)
            && rest.len() > 7
            && rest
                .get(..6)
                .is_some_and(|p| p.eq_ignore_ascii_case("bearer"))
            && bytes[i + 6].is_ascii_whitespace()
        {
            let mut ws_end = i + 6;
            while ws_end < len && bytes[ws_end].is_ascii_whitespace() {
                ws_end += 1;
            }
            let mut tok_end = ws_end;
            while tok_end < len && is_secret_token_char(bytes[tok_end]) {
                tok_end += 1;
            }
            if tok_end - ws_end >= 6 {
                out.push_str(&text[i..i + 6]);
                out.push_str(" [REDACTED]");
                i = tok_end;
                continue;
            }
        }

        // 2. Header/env key assignments: `x-api-key`, `x-goog-api-key`, `*_api_key`, `api_key`, `apikey`, `access_token`
        if is_word_boundary_before(i) {
            let mut matched_key: Option<usize> = None;
            for key in [
                "x-goog-api-key",
                "x-api-key",
                "anthropic_api_key",
                "openrouter_api_key",
                "openai_api_key",
                "gemini_api_key",
                "google_api_key",
                "access_token",
                "api_key",
                "apikey",
            ] {
                if rest.len() > key.len()
                    && rest
                        .get(..key.len())
                        .is_some_and(|p| p.eq_ignore_ascii_case(key))
                {
                    let after_key = i + key.len();
                    if after_key < len
                        && !(bytes[after_key].is_ascii_alphanumeric() || bytes[after_key] == b'_')
                    {
                        matched_key = Some(key.len());
                        break;
                    }
                }
            }
            if let Some(klen) = matched_key {
                let mut sep = i + klen;
                while sep < len && (bytes[sep] == b' ' || bytes[sep] == b'\t') {
                    sep += 1;
                }
                if sep < len && (bytes[sep] == b':' || bytes[sep] == b'=') {
                    let sep_char = bytes[sep] as char;
                    let mut val_start = sep + 1;
                    while val_start < len && (bytes[val_start] == b' ' || bytes[val_start] == b'\t')
                    {
                        val_start += 1;
                    }
                    let mut val_end = val_start;
                    if val_start < len && (bytes[val_start] == b'"' || bytes[val_start] == b'\'') {
                        let q = bytes[val_start];
                        val_end = val_start + 1;
                        while val_end < len
                            && bytes[val_end] != q
                            && bytes[val_end] != b'\n'
                            && bytes[val_end] != b'\r'
                        {
                            val_end += 1;
                        }
                        if val_end < len && bytes[val_end] == q {
                            val_end += 1;
                        }
                    } else {
                        while val_end < len
                            && !bytes[val_end].is_ascii_whitespace()
                            && !matches!(bytes[val_end], b'"' | b'\'' | b',' | b';')
                        {
                            val_end += 1;
                        }
                    }
                    if val_end > val_start {
                        out.push_str(&text[i..i + klen]);
                        out.push(sep_char);
                        if sep_char == ':' {
                            out.push(' ');
                        }
                        out.push_str("[REDACTED]");
                        i = val_end;
                        continue;
                    }
                }
            }
        }

        // 3. Known high-entropy token prefixes (`sk-ant-`, `sk-proj-`, `sk-`, `AIza`, `ghp_`, `github_pat_`, `ntn_`, `secret_`, `xox[baprs]-`)
        if is_word_boundary_before(i) {
            let prefix_min_tail: Option<(usize, usize)> = if rest.starts_with("sk-ant-") {
                Some((7, 8))
            } else if rest.starts_with("sk-proj-") {
                Some((8, 8))
            } else if rest.starts_with("sk-") {
                Some((3, 16))
            } else if rest.starts_with("AIza") {
                Some((4, 20))
            } else if rest.starts_with("github_pat_") {
                Some((11, 10))
            } else if rest.starts_with("ghp_") || rest.starts_with("ntn_") {
                Some((4, 10))
            } else if rest.starts_with("secret_") {
                Some((7, 10))
            } else if rest.len() >= 5
                && rest.starts_with("xox")
                && matches!(bytes[i + 3], b'b' | b'a' | b'p' | b'r' | b's')
                && bytes[i + 4] == b'-'
            {
                Some((5, 10))
            } else {
                None
            };

            if let Some((plen, min_tail)) = prefix_min_tail {
                let mut end = i + plen;
                while end < len
                    && (bytes[end].is_ascii_alphanumeric()
                        || bytes[end] == b'_'
                        || bytes[end] == b'-')
                {
                    end += 1;
                }
                if end - (i + plen) >= min_tail {
                    out.push_str("[REDACTED]");
                    i = end;
                    continue;
                }
            }
        }

        let ch = rest.chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

pub fn attachments_contain_pixels(attachments: &[PersonalAiCliAttachment]) -> bool {
    attachments.iter().any(|att| {
        let kind = att.attachment_type.trim().to_ascii_lowercase();
        if kind == "image" || kind.starts_with("image/") {
            return true;
        }
        if att
            .mime_type
            .as_deref()
            .is_some_and(|m| m.trim().to_ascii_lowercase().starts_with("image/"))
        {
            return true;
        }
        if att
            .data
            .as_deref()
            .is_some_and(prompt_contains_embedded_pixels)
        {
            return true;
        }
        false
    })
}

struct EphemeralSandboxDir {
    path: PathBuf,
}

impl EphemeralSandboxDir {
    fn create() -> Result<Self, DesktopError> {
        let nonce = generate_random_hex(12)?;
        let dir =
            std::env::temp_dir().join(format!("pixelogy-cli-cwd-{}-{nonce}", std::process::id()));
        create_dir_0700(&dir)?;
        Ok(Self { path: dir })
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for EphemeralSandboxDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

/// Validate AI model identifier against `^[A-Za-z0-9][A-Za-z0-9._:/@-]{0,127}$` (blocks leading `-` flag injection).
pub fn validate_model_name(raw: &str) -> Result<String, DesktopError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > 128 {
        return Err(DesktopError::BadRequest(
            "AI model name must be 1..=128 characters".to_string(),
        ));
    }
    let mut chars = trimmed.chars();
    let first = chars.next().unwrap_or('\0');
    if !first.is_ascii_alphanumeric() {
        return Err(DesktopError::BadRequest(format!(
            "Invalid AI model name '{trimmed}': must start with an ASCII letter or digit"
        )));
    }
    if !chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | ':' | '/' | '@' | '-')) {
        return Err(DesktopError::BadRequest(format!(
            "Invalid AI model name '{trimmed}': contains disallowed characters"
        )));
    }
    Ok(trimmed.to_string())
}

/// Strictly validate optional CLI reasoning effort against per-tool allowlists.
pub fn validate_cli_effort(
    tool: &str,
    effort: Option<&str>,
) -> Result<Option<&'static str>, DesktopError> {
    let Some(raw) = effort.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(None);
    };
    let normalized = raw.to_ascii_lowercase();
    if normalized == "default" {
        return Ok(None);
    }
    match tool {
        "claude" => match normalized.as_str() {
            "low" => Ok(Some("low")),
            "medium" => Ok(Some("medium")),
            "high" => Ok(Some("high")),
            "xhigh" => Ok(Some("xhigh")),
            "max" => Ok(Some("max")),
            other => Err(DesktopError::BadRequest(format!(
                "Unsupported Claude CLI effort '{other}'. Allowed: low, medium, high, xhigh, max."
            ))),
        },
        "codex" => match normalized.as_str() {
            "minimal" => Ok(Some("minimal")),
            "low" => Ok(Some("low")),
            "medium" => Ok(Some("medium")),
            "high" => Ok(Some("high")),
            "xhigh" => Ok(Some("xhigh")),
            "max" => Ok(Some("max")),
            other => Err(DesktopError::BadRequest(format!(
                "Unsupported Codex CLI effort '{other}'. Allowed: minimal, low, medium, high, xhigh, max."
            ))),
        },
        "gemini" | "ollama" => Err(DesktopError::BadRequest(format!(
            "CLI '{tool}' does not support a reasoning effort flag. Leave effort on default."
        ))),
        other => Err(DesktopError::BadRequest(format!(
            "Unsupported AI CLI tool '{other}'. Allowed: claude, codex, gemini, ollama."
        ))),
    }
}

/// Detect embedded `data:image/...` URIs or large base64 image payloads in prompt text
/// so `metrics_only_redaction` cannot be bypassed by pasting encoded pixels into the prompt.
pub fn prompt_contains_embedded_pixels(prompt: &str) -> bool {
    let lower = prompt.to_ascii_lowercase();
    if lower.contains("data:image/") || lower.contains("data:application/octet-stream;base64,") {
        return true;
    }
    // Base64 magics (lowercased):
    // - PNG (`\x89PNG\r\n\x1a\n`): `iVBORw0KGgo`
    // - JPEG (`\xff\xd8\xff\xe*`): `/9j/4`
    // - Classic TIFF LE (`II*\0`): `SUkqA` (`sukqaa`..`sukqad`)
    // - Classic TIFF BE (`MM\0*`): `TU0AK` (`tu0akg`..`tu0akj`)
    // - BigTIFF LE (`II+\0`): `SUkrA` (`sukraa`..`sukrad`)
    // - BigTIFF BE (`MM\0+`): `TU0AKw`
    // - GIF87a / GIF89a: `R0lGODdh` / `R0lGODlh`
    // - WebP (`RIFF....WEBP`): `UklGR`
    // - Zeiss CZI (`ZISRAWFILE`): `WklTUkFXRklM`
    for magic in [
        "ivborw0kgg",
        "/9j/4",
        "sukqa",
        "tu0ak",
        "sukra",
        "tu0akw",
        "r0lgoddh",
        "r0lgodlh",
        "uklgr",
        "wkltukfxrklm",
    ] {
        if let Some(pos) = lower.find(magic) {
            let b64_run = lower[pos..]
                .chars()
                .take_while(|c| {
                    c.is_ascii_alphanumeric() || matches!(c, '+' | '/' | '=' | '\n' | '\r')
                })
                .count();
            if b64_run >= 64 {
                return true;
            }
        }
    }
    false
}

/// Unwrap Claude CLI `--output-format json` envelope (`{"type":"result","result":"..."}`)
/// cleanly into the plain assistant text while returning non-JSON stdout unchanged.
pub fn unwrap_claude_json_stdout(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.starts_with('{') && trimmed.ends_with('}') {
        if let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) {
            if let Some(res) = val.get("result").and_then(|v| v.as_str()) {
                return res.to_string();
            }
        }
    }
    raw.to_string()
}

fn has_supported_image_extension(path: &Path) -> bool {
    let Some(ext) = path.extension().and_then(|s| s.to_str()) else {
        return false;
    };
    matches!(
        ext.to_ascii_lowercase().as_str(),
        "png"
            | "jpg"
            | "jpeg"
            | "gif"
            | "webp"
            | "bmp"
            | "tif"
            | "tiff"
            | "btf"
            | "svs"
            | "ndpi"
            | "mrxs"
            | "qptiff"
            | "czi"
            | "gel"
            | "nd2"
            | "lif"
            | "scn"
            | "lsm"
            | "oir"
            | "vsi"
            | "oib"
            | "dcm"
            | "nii"
    )
}

fn has_recognized_image_header(head: &[u8]) -> bool {
    // TIFF / BigTIFF (LE & BE)
    if head.len() >= 4
        && matches!(
            &head[..4],
            [b'I', b'I', 42, 0] | [b'M', b'M', 0, 42] | [b'I', b'I', 43, 0] | [b'M', b'M', 0, 43]
        )
    {
        return true;
    }
    // PNG
    if head.len() >= 8 && &head[..8] == b"\x89PNG\r\n\x1a\n" {
        return true;
    }
    // JPEG
    if head.len() >= 3 && head[0] == 0xFF && head[1] == 0xD8 && head[2] == 0xFF {
        return true;
    }
    // GIF
    if head.len() >= 6 && (&head[..6] == b"GIF87a" || &head[..6] == b"GIF89a") {
        return true;
    }
    // WebP
    if head.len() >= 12 && &head[..4] == b"RIFF" && &head[8..12] == b"WEBP" {
        return true;
    }
    // BMP
    if head.len() >= 2 && &head[..2] == b"BM" {
        return true;
    }
    // Zeiss CZI
    if head.len() >= 10 && &head[..10] == b"ZISRAWFILE" {
        return true;
    }
    false
}

fn validate_local_image_path(raw: &str) -> Result<PathBuf, DesktopError> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.starts_with('-')
        || trimmed.contains('\0')
        || trimmed.contains('\n')
        || trimmed.contains('\r')
        || trimmed.contains('"')
    {
        return Err(DesktopError::BadRequest(
            "Invalid image_path: must be a single-line local image file path not starting with '-'"
                .to_string(),
        ));
    }
    let candidate = Path::new(trimmed);
    let meta = fs::metadata(candidate).map_err(|e| {
        DesktopError::BadRequest(format!("image_path '{trimmed}' is not accessible: {e}"))
    })?;
    if !meta.is_file() {
        return Err(DesktopError::BadRequest(format!(
            "image_path '{trimmed}' must point to a regular file"
        )));
    }
    let canonical = fs::canonicalize(candidate)?;
    let canon_str = canonical.to_string_lossy();
    if canon_str.starts_with('-')
        || canon_str.contains('\n')
        || canon_str.contains('\r')
        || canon_str.contains('"')
    {
        return Err(DesktopError::BadRequest(
            "Canonical image_path contains disallowed characters".to_string(),
        ));
    }
    if !has_supported_image_extension(&canonical) {
        return Err(DesktopError::BadRequest(format!(
            "image_path '{}' does not have a recognized bio-imaging or raster image extension",
            canonical.display()
        )));
    }
    let mut head = [0u8; 32];
    let mut file = fs::File::open(&canonical)?;
    let n = file.read(&mut head)?;
    let header_ok = has_recognized_image_header(&head[..n])
        || pixelogy_codecs::sniff_path(&canonical).is_ok_and(|res| {
            !matches!(
                res.format,
                pixelogy_codecs::types::DetectedFormat::Unknown
                    | pixelogy_codecs::types::DetectedFormat::ImageJRoi
                    | pixelogy_codecs::types::DetectedFormat::ImageJRoiZip
            )
        });
    if !header_ok {
        return Err(DesktopError::BadRequest(format!(
            "image_path '{}' does not have a valid image file header",
            canonical.display()
        )));
    }
    Ok(canonical)
}

/// Strictly validate an `OLLAMA_HOST` override so userinfo (`http://127.0.0.1:x@evil:11434`),
/// paths, queries, or non-loopback hosts are rejected. Allows only `http://127.0.0.1[:port]`
/// or `http://localhost[:port]` (or bare `127.0.0.1[:port]` / `localhost[:port]`) with a valid `u16` port.
pub fn validate_loopback_ollama_host(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.contains('@')
        || trimmed.contains('?')
        || trimmed.contains('#')
        || trimmed.contains('\\')
        || trimmed.chars().any(|c| c.is_whitespace() || c.is_control())
    {
        return None;
    }

    let without_scheme = if let Some((scheme, rest)) = trimmed.split_once("://") {
        if !scheme.eq_ignore_ascii_case("http") {
            return None;
        }
        rest
    } else {
        trimmed
    };

    let authority = without_scheme.strip_suffix('/').unwrap_or(without_scheme);
    if authority.is_empty() || authority.contains('/') {
        return None;
    }

    if let Some((host, port_str)) = authority.split_once(':') {
        if port_str.contains(':') || port_str.is_empty() {
            return None;
        }
        let host_lower = host.to_ascii_lowercase();
        if host_lower != "127.0.0.1" && host_lower != "localhost" {
            return None;
        }
        let port = port_str.parse::<u16>().ok()?;
        if port == 0 {
            return None;
        }
        Some(format!("http://{host_lower}:{port}"))
    } else {
        let host_lower = authority.to_ascii_lowercase();
        if host_lower != "127.0.0.1" && host_lower != "localhost" {
            return None;
        }
        Some(format!("http://{host_lower}:11434"))
    }
}

fn resolve_loopback_ollama_host() -> String {
    if let Ok(raw) = std::env::var("OLLAMA_HOST") {
        if let Some(valid) = validate_loopback_ollama_host(&raw) {
            return valid;
        }
    }
    "http://127.0.0.1:11434".to_string()
}

fn verify_ollama_model_cached_locally(
    ollama_bin: &Path,
    model: &str,
    ollama_host: &str,
) -> Result<(), DesktopError> {
    let (exe, pre_args) = resolve_command_for_spawn(ollama_bin)?;
    let mut cmd = Command::new(&exe);
    cmd.args(&pre_args)
        .arg("list")
        .env("OLLAMA_HOST", ollama_host);
    let (code, stdout, stderr) =
        run_command_bounded(&mut cmd, None, OLLAMA_LIST_TIMEOUT, 256 * 1024)?;
    if code != Some(0) {
        return Err(DesktopError::PrivacyBlocked {
            code: "PRIVACY_AIRGAPPED_OLLAMA_UNAVAILABLE".to_string(),
            message: format!(
                "Cannot verify locally cached Ollama models under air-gapped policy: {}",
                stderr.trim()
            ),
        });
    }
    let want_exact = model.to_ascii_lowercase();
    let want_latest = if want_exact.contains(':') {
        want_exact.clone()
    } else {
        format!("{want_exact}:latest")
    };
    let found = stdout.lines().skip(1).any(|line| {
        let Some(col0) = line.split_whitespace().next() else {
            return false;
        };
        let lower = col0.to_ascii_lowercase();
        lower == want_exact || lower == want_latest
    });
    if !found {
        return Err(DesktopError::PrivacyBlocked {
            code: "PRIVACY_AIRGAPPED_MODEL_NOT_LOCAL".to_string(),
            message: format!(
                "Ollama model '{model}' is not installed locally; refusing to auto-pull over network in air-gapped mode."
            ),
        });
    }
    Ok(())
}

/// Live streaming progress / token event emitted by `run_personal_ai_cli`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PersonalAiStreamEvent {
    pub request_id: String,
    /// `"status"` | `"tool_start"` | `"delta"` | `"done"` | `"error"`
    pub kind: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub phase: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
}

enum ClaudeStreamLine {
    TextDelta(String),
    ThinkingDelta,
    ToolUseStart(String),
    AssistantSnapshot(String),
    Result(String),
    Control,
    PlainText,
}

fn parse_claude_stream_line(raw_line: &str) -> ClaudeStreamLine {
    let trimmed = raw_line.trim();
    if trimmed.is_empty() || !trimmed.starts_with('{') {
        return ClaudeStreamLine::PlainText;
    }
    let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) else {
        return ClaudeStreamLine::PlainText;
    };
    let Some(frame_type) = val.get("type").and_then(|v| v.as_str()) else {
        return ClaudeStreamLine::PlainText;
    };
    match frame_type {
        "stream_event" => {
            let Some(event) = val.get("event") else {
                return ClaudeStreamLine::Control;
            };
            match event.get("type").and_then(|v| v.as_str()) {
                Some("content_block_delta") => {
                    let Some(delta) = event.get("delta") else {
                        return ClaudeStreamLine::Control;
                    };
                    match delta.get("type").and_then(|v| v.as_str()) {
                        Some("text_delta") => delta
                            .get("text")
                            .and_then(|v| v.as_str())
                            .filter(|s| !s.is_empty())
                            .map(|s| ClaudeStreamLine::TextDelta(s.to_string()))
                            .unwrap_or(ClaudeStreamLine::Control),
                        Some("thinking_delta") => ClaudeStreamLine::ThinkingDelta,
                        _ => ClaudeStreamLine::Control,
                    }
                }
                Some("content_block_start") => {
                    let Some(cb) = event.get("content_block") else {
                        return ClaudeStreamLine::Control;
                    };
                    if cb.get("type").and_then(|v| v.as_str()) == Some("tool_use") {
                        if let Some(name) = cb.get("name").and_then(|v| v.as_str()) {
                            if !name.is_empty() {
                                return ClaudeStreamLine::ToolUseStart(name.to_string());
                            }
                        }
                    }
                    ClaudeStreamLine::Control
                }
                _ => ClaudeStreamLine::Control,
            }
        }
        "assistant" => {
            if let Some(blocks) = val
                .get("message")
                .and_then(|m| m.get("content"))
                .and_then(|c| c.as_array())
            {
                let mut combined = String::new();
                for block in blocks {
                    if block.get("type").and_then(|v| v.as_str()) == Some("text") {
                        if let Some(text) = block.get("text").and_then(|v| v.as_str()) {
                            combined.push_str(text);
                        }
                    }
                }
                if !combined.is_empty() {
                    return ClaudeStreamLine::AssistantSnapshot(combined);
                }
            }
            ClaudeStreamLine::Control
        }
        "result" => ClaudeStreamLine::Result(
            val.get("result")
                .and_then(|v| v.as_str())
                .unwrap_or_default()
                .to_string(),
        ),
        "system" | "user" | "rate_limit_event" => ClaudeStreamLine::Control,
        _ => ClaudeStreamLine::PlainText,
    }
}

fn push_bounded_str(out: &mut String, piece: &str, max_bytes: usize) {
    if piece.is_empty() {
        return;
    }
    let remaining = max_bytes.saturating_sub(out.len());
    if remaining == 0 {
        return;
    }
    if piece.len() <= remaining {
        out.push_str(piece);
    } else {
        let mut end = remaining;
        while end > 0 && !piece.is_char_boundary(end) {
            end -= 1;
        }
        out.push_str(&piece[..end]);
    }
}

fn read_streaming_cli_stdout<R: Read + Send + 'static>(
    reader: R,
    max_bytes: usize,
    claude_ndjson: bool,
    scrub_paths: bool,
    request_id: String,
    on_event: Option<Arc<dyn Fn(PersonalAiStreamEvent) + Send + Sync>>,
) -> mpsc::Receiver<String> {
    let (tx, rx) = mpsc::channel();
    let _ = thread::spawn(move || {
        let mut buf_reader = BufReader::new(reader);
        let mut raw_line = String::new();
        let mut streamed = String::new();
        let mut plain = String::new();
        let mut saw_claude_frame = false;
        let mut saw_text_delta = false;
        let mut needs_turn_break = false;
        let mut in_thinking = false;
        let mut last_assistant: Option<String> = None;
        let mut final_result: Option<String> = None;

        let sanitize = |s: &str| -> String {
            let redacted = redact_cli_output_secrets(s);
            if scrub_paths {
                scrub_local_paths(&redacted)
            } else {
                redacted
            }
        };
        let emit = |ev: PersonalAiStreamEvent| {
            if let Some(cb) = &on_event {
                cb(ev);
            }
        };

        loop {
            raw_line.clear();
            match buf_reader.read_line(&mut raw_line) {
                Ok(0) => break,
                Ok(_) => {
                    if claude_ndjson {
                        match parse_claude_stream_line(&raw_line) {
                            ClaudeStreamLine::TextDelta(delta) => {
                                saw_claude_frame = true;
                                saw_text_delta = true;
                                in_thinking = false;
                                let safe = sanitize(&delta);
                                let mut emit_chunk = String::new();
                                if needs_turn_break
                                    && !streamed.is_empty()
                                    && !streamed.ends_with('\n')
                                {
                                    push_bounded_str(&mut streamed, "\n\n", max_bytes);
                                    emit_chunk.push_str("\n\n");
                                }
                                needs_turn_break = false;
                                push_bounded_str(&mut streamed, &safe, max_bytes);
                                emit_chunk.push_str(&safe);
                                if !emit_chunk.is_empty() {
                                    emit(PersonalAiStreamEvent {
                                        request_id: request_id.clone(),
                                        kind: "delta".to_string(),
                                        phase: Some("Responding…".to_string()),
                                        tool: None,
                                        text: Some(emit_chunk),
                                    });
                                }
                            }
                            ClaudeStreamLine::ThinkingDelta => {
                                saw_claude_frame = true;
                                if !in_thinking {
                                    in_thinking = true;
                                    emit(PersonalAiStreamEvent {
                                        request_id: request_id.clone(),
                                        kind: "status".to_string(),
                                        phase: Some("Reasoning…".to_string()),
                                        tool: None,
                                        text: None,
                                    });
                                }
                            }
                            ClaudeStreamLine::ToolUseStart(name) => {
                                saw_claude_frame = true;
                                in_thinking = false;
                                needs_turn_break = true;
                                let clean_name = name
                                    .strip_prefix("mcp__pixelogy__")
                                    .unwrap_or(&name)
                                    .to_string();
                                emit(PersonalAiStreamEvent {
                                    request_id: request_id.clone(),
                                    kind: "tool_start".to_string(),
                                    phase: Some(format!("Running {clean_name}…")),
                                    tool: Some(clean_name),
                                    text: None,
                                });
                            }
                            ClaudeStreamLine::AssistantSnapshot(text) => {
                                saw_claude_frame = true;
                                last_assistant = Some(sanitize(&text));
                            }
                            ClaudeStreamLine::Result(text) => {
                                saw_claude_frame = true;
                                if !text.is_empty() {
                                    final_result = Some(sanitize(&text));
                                }
                            }
                            ClaudeStreamLine::Control => {
                                saw_claude_frame = true;
                            }
                            ClaudeStreamLine::PlainText => {
                                let safe = sanitize(&raw_line);
                                push_bounded_str(&mut plain, &safe, max_bytes);
                                if !saw_claude_frame && !safe.is_empty() {
                                    emit(PersonalAiStreamEvent {
                                        request_id: request_id.clone(),
                                        kind: "delta".to_string(),
                                        phase: Some("Responding…".to_string()),
                                        tool: None,
                                        text: Some(safe),
                                    });
                                }
                            }
                        }
                    } else {
                        let safe = sanitize(&raw_line);
                        push_bounded_str(&mut plain, &safe, max_bytes);
                        if !safe.is_empty() {
                            emit(PersonalAiStreamEvent {
                                request_id: request_id.clone(),
                                kind: "delta".to_string(),
                                phase: Some("Responding…".to_string()),
                                tool: None,
                                text: Some(safe),
                            });
                        }
                    }
                }
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(_) => break,
            }
        }

        let assembled = if claude_ndjson && saw_claude_frame {
            if !saw_text_delta {
                if let Some(ref res) = final_result {
                    if !res.is_empty() {
                        emit(PersonalAiStreamEvent {
                            request_id: request_id.clone(),
                            kind: "delta".to_string(),
                            phase: Some("Responding…".to_string()),
                            tool: None,
                            text: Some(res.clone()),
                        });
                    }
                } else if let Some(ref snap) = last_assistant {
                    if !snap.is_empty() {
                        emit(PersonalAiStreamEvent {
                            request_id: request_id.clone(),
                            kind: "delta".to_string(),
                            phase: Some("Responding…".to_string()),
                            tool: None,
                            text: Some(snap.clone()),
                        });
                    }
                }
            }
            if !streamed.trim().is_empty() {
                streamed
            } else if let Some(res) = final_result.filter(|s| !s.trim().is_empty()) {
                res
            } else {
                last_assistant.unwrap_or_default()
            }
        } else {
            plain
        };
        let _ = tx.send(assembled);
    });
    rx
}

#[allow(clippy::too_many_arguments)]
fn run_command_streaming(
    cmd: &mut Command,
    stdin_bytes: Option<&[u8]>,
    timeout: Duration,
    max_output_bytes: usize,
    claude_ndjson: bool,
    scrub_paths: bool,
    request_id: &str,
    on_event: Option<Arc<dyn Fn(PersonalAiStreamEvent) + Send + Sync>>,
) -> Result<(Option<i32>, String, String), DesktopError> {
    cmd.stdin(if stdin_bytes.is_some() {
        Stdio::piped()
    } else {
        Stdio::null()
    })
    .stdout(Stdio::piped())
    .stderr(Stdio::piped());

    let mut child = cmd.spawn()?;
    if let Some(cb) = &on_event {
        cb(PersonalAiStreamEvent {
            request_id: request_id.to_string(),
            kind: "status".to_string(),
            phase: Some("Thinking…".to_string()),
            tool: None,
            text: None,
        });
    }

    if let Some(data) = stdin_bytes {
        let owned = data.to_vec();
        if let Some(mut stdin) = child.stdin.take() {
            let _ = thread::spawn(move || {
                let _ = stdin.write_all(&owned);
            });
        }
    }

    let req_id_owned = request_id.to_string();
    let stream_cb = on_event.clone();
    let stdout_rx = child.stdout.take().map(|s| {
        read_streaming_cli_stdout(
            s,
            max_output_bytes,
            claude_ndjson,
            scrub_paths,
            req_id_owned,
            stream_cb,
        )
    });
    let stderr_rx = child
        .stderr
        .take()
        .map(|s| read_bounded_stream(s, max_output_bytes));

    let start = Instant::now();
    let status = loop {
        match child.try_wait()? {
            Some(status) => break status,
            None if start.elapsed() >= timeout => {
                let _ = child.kill();
                let _ = child.wait();
                if let Some(cb) = &on_event {
                    cb(PersonalAiStreamEvent {
                        request_id: request_id.to_string(),
                        kind: "done".to_string(),
                        phase: None,
                        tool: None,
                        text: None,
                    });
                }
                return Err(DesktopError::ToolError(format!(
                    "Subprocess timed out after {}s",
                    timeout.as_secs_f32()
                )));
            }
            None => thread::sleep(Duration::from_millis(10)),
        }
    };

    let pipe_grace = Duration::from_secs(2);
    let stdout = stdout_rx
        .and_then(|rx| rx.recv_timeout(pipe_grace).ok())
        .unwrap_or_default();
    let stderr_bytes = stderr_rx
        .and_then(|rx| rx.recv_timeout(pipe_grace).ok())
        .unwrap_or_default();

    if let Some(cb) = &on_event {
        cb(PersonalAiStreamEvent {
            request_id: request_id.to_string(),
            kind: "done".to_string(),
            phase: None,
            tool: None,
            text: None,
        });
    }

    Ok((
        status.code(),
        stdout,
        String::from_utf8_lossy(&stderr_bytes).into_owned(),
    ))
}

/// Safely invoke a user's personal AI CLI while enforcing the authoritative server-side
/// `server_tier` monotonically combined with `req.privacy_tier` (`PrivacyTier::strictest`).
pub fn run_personal_ai_cli_with_policy(
    req: &PersonalAiCliRequest,
    server_tier: PrivacyTier,
    audit_dir: Option<&Path>,
) -> Result<PersonalAiCliResponse, DesktopError> {
    run_personal_ai_cli_with_policy_streaming(req, server_tier, audit_dir, None, None)
}

/// Streaming variant of [`run_personal_ai_cli_with_policy`] that uses Claude CLI's
/// `--output-format stream-json --verbose --include-partial-messages` and forwards live
/// thinking/tool/token events to `on_event` (honoring `MetricsOnlyRedaction` path scrubbing).
pub fn run_personal_ai_cli_with_policy_streaming(
    req: &PersonalAiCliRequest,
    server_tier: PrivacyTier,
    audit_dir: Option<&Path>,
    request_id: Option<&str>,
    on_event: Option<Arc<dyn Fn(PersonalAiStreamEvent) + Send + Sync>>,
) -> Result<PersonalAiCliResponse, DesktopError> {
    let tool = req.tool.trim().to_ascii_lowercase();
    let is_local_tool = tool == "ollama";
    if !matches!(tool.as_str(), "claude" | "codex" | "gemini" | "ollama") {
        return Err(DesktopError::BadRequest(format!(
            "Unsupported AI CLI tool '{tool}'. Allowed: claude, codex, gemini, ollama."
        )));
    }

    if req.prompt.trim().is_empty() {
        return Err(DesktopError::BadRequest(
            "AI CLI prompt must not be empty".to_string(),
        ));
    }
    if req.prompt.len() > MAX_AI_PROMPT_BYTES {
        return Err(DesktopError::BadRequest(
            "AI CLI prompt exceeds 1 MiB limit".to_string(),
        ));
    }
    if req.prompt.contains('\0') {
        return Err(DesktopError::BadRequest(
            "AI CLI prompt must not contain NUL bytes".to_string(),
        ));
    }

    let system_prompt = match &req.system_prompt {
        Some(sp) if !sp.trim().is_empty() => {
            if sp.len() > MAX_AI_PROMPT_BYTES {
                return Err(DesktopError::BadRequest(
                    "AI CLI system_prompt exceeds 1 MiB limit".to_string(),
                ));
            }
            if sp.contains('\0') {
                return Err(DesktopError::BadRequest(
                    "AI CLI system_prompt must not contain NUL bytes".to_string(),
                ));
            }
            Some(sp.as_str())
        }
        _ => None,
    };

    let validated_model = match &req.model {
        Some(m) if !m.trim().is_empty() => Some(validate_model_name(m)?),
        _ => None,
    };
    let validated_effort = validate_cli_effort(&tool, req.effort.as_deref())?;

    // Enforce monotonic strictest privacy tier (client can NEVER downgrade server policy)
    let effective_tier = PrivacyTier::strictest(server_tier, req.privacy_tier);
    let has_attachment_pixels = attachments_contain_pixels(&req.attachments);

    match effective_tier {
        PrivacyTier::AirgappedLocalOnly if has_attachment_pixels => {
            if let Some(dir) = audit_dir {
                append_audit_event(dir, &tool, effective_tier, "blocked_pixel_redacted");
            }
            return Err(DesktopError::PrivacyBlocked {
                code: "PRIVACY_PIXEL_REDACTED".to_string(),
                message: format!(
                    "Air-gapped local-only policy blocks image/pixel attachments on '{tool}'."
                ),
            });
        }
        PrivacyTier::AirgappedLocalOnly if !is_local_tool => {
            if let Some(dir) = audit_dir {
                append_audit_event(dir, &tool, effective_tier, "blocked_airgapped");
            }
            return Err(DesktopError::PrivacyBlocked {
                code: "PRIVACY_AIRGAPPED_BLOCKED".to_string(),
                message: format!(
                    "Air-gapped local-only privacy mode blocks cloud CLI '{tool}'. Use local 'ollama' instead."
                ),
            });
        }
        PrivacyTier::MetricsOnlyRedaction
            if req.has_image_attachment
                || req.image_path.is_some()
                || has_attachment_pixels
                || prompt_contains_embedded_pixels(&req.prompt)
                || system_prompt.is_some_and(prompt_contains_embedded_pixels) =>
        {
            if let Some(dir) = audit_dir {
                append_audit_event(dir, &tool, effective_tier, "blocked_pixel_redacted");
            }
            return Err(DesktopError::PrivacyBlocked {
                code: "PRIVACY_PIXEL_REDACTED".to_string(),
                message: format!(
                    "Metrics-only redaction policy blocks raw pixels/images or embedded image payloads on '{tool}'."
                ),
            });
        }
        PrivacyTier::MetricsOnlyRedaction if !is_local_tool && tool != "claude" => {
            if let Some(dir) = audit_dir {
                append_audit_event(dir, &tool, effective_tier, "blocked_cloud_cli_tools");
            }
            return Err(DesktopError::PrivacyBlocked {
                code: "PRIVACY_CLOUD_CLI_TOOLS_BLOCKED".to_string(),
                message: format!(
                    "Metrics-only redaction blocks cloud CLI '{tool}' because it retains file-reading tools; only tool-free 'claude' (--tools \"\") or local 'ollama' is permitted under metrics_only."
                ),
            });
        }
        _ => {}
    }

    // Validate optional local image attachment
    let validated_image_path = if let Some(ref raw_path) = req.image_path {
        if !is_local_tool {
            return Err(DesktopError::BadRequest(format!(
                "Cloud CLI '{tool}' runs in tool-restricted mode and does not accept direct local image_path attachments; use local 'ollama' for vision."
            )));
        }
        Some(validate_local_image_path(raw_path)?)
    } else {
        None
    };

    // Under air-gapped or metrics-only mode, reject remote `:cloud` Ollama model tags appropriately.
    let ollama_model = if is_local_tool {
        let model = validated_model
            .clone()
            .unwrap_or_else(|| "qwen2.5vl:7b".to_string());
        let lower = model.to_ascii_lowercase();
        let is_cloud_tag = lower.ends_with(":cloud") || lower.contains("-cloud");
        if effective_tier == PrivacyTier::AirgappedLocalOnly && is_cloud_tag {
            if let Some(dir) = audit_dir {
                append_audit_event(dir, &tool, effective_tier, "blocked_airgapped_cloud_tag");
            }
            return Err(DesktopError::PrivacyBlocked {
                code: "PRIVACY_AIRGAPPED_BLOCKED".to_string(),
                message: format!(
                    "Ollama remote cloud model tag '{model}' is blocked in air-gapped mode."
                ),
            });
        }
        if effective_tier == PrivacyTier::MetricsOnlyRedaction && is_cloud_tag {
            if let Some(dir) = audit_dir {
                append_audit_event(dir, &tool, effective_tier, "blocked_cloud_tag");
            }
            return Err(DesktopError::PrivacyBlocked {
                code: "PRIVACY_PIXEL_REDACTED".to_string(),
                message: format!(
                    "Metrics-only redaction policy blocks remote Ollama cloud model tag '{model}'."
                ),
            });
        }
        Some(model)
    } else {
        None
    };

    // Build hardened argv (NEVER placing raw user prompt or system_prompt in argv - delivered via stdin)
    let args: Vec<String> = match tool.as_str() {
        "claude" => {
            let mut a = vec![
                "-p".to_string(),
                "--output-format".to_string(),
                "json".to_string(),
                "--tools".to_string(),
                "".to_string(),
                "--permission-mode".to_string(),
                "plan".to_string(),
            ];
            if let Some(ref m) = validated_model {
                a.push("--model".to_string());
                a.push(m.clone());
            }
            if let Some(e) = validated_effort {
                a.push("--effort".to_string());
                a.push(e.to_string());
            }
            a
        }
        "codex" => {
            let mut a = vec![
                "exec".to_string(),
                "--sandbox".to_string(),
                "read-only".to_string(),
                "--skip-git-repo-check".to_string(),
            ];
            if let Some(ref m) = validated_model {
                a.push("--model".to_string());
                a.push(m.clone());
            }
            if let Some(e) = validated_effort {
                a.push("-c".to_string());
                a.push(format!("model_reasoning_effort=\"{e}\""));
            }
            a.push("-".to_string());
            a
        }
        "gemini" => {
            let mut a = vec![
                "--approval-mode".to_string(),
                "plan".to_string(),
                "-p".to_string(),
                "".to_string(),
            ];
            if let Some(ref m) = validated_model {
                a.push("--model".to_string());
                a.push(m.clone());
            }
            a
        }
        "ollama" => vec![
            "run".to_string(),
            ollama_model
                .clone()
                .unwrap_or_else(|| "qwen2.5vl:7b".to_string()),
        ],
        _ => unreachable!(),
    };

    let should_scrub_paths = !is_local_tool && effective_tier == PrivacyTier::MetricsOnlyRedaction;
    let mut stdin_prompt = String::new();
    if let Some(sp) = system_prompt {
        if should_scrub_paths {
            stdin_prompt.push_str(&scrub_local_paths(sp.trim()));
        } else {
            stdin_prompt.push_str(sp.trim());
        }
        stdin_prompt.push_str("\n\n");
    }
    if should_scrub_paths {
        stdin_prompt.push_str(&scrub_local_paths(&req.prompt));
    } else {
        stdin_prompt.push_str(&req.prompt);
    }
    stdin_prompt.push('\n');
    if let Some(ref img_path) = validated_image_path {
        let display = img_path.display().to_string();
        if display.contains(' ') {
            stdin_prompt.push('"');
            stdin_prompt.push_str(&display);
            stdin_prompt.push('"');
        } else {
            stdin_prompt.push_str(&display);
        }
        stdin_prompt.push('\n');
    }

    let resolved = find_on_path(&tool);
    let visible_binary = |p: &Path| -> Option<String> {
        if effective_tier == PrivacyTier::OpenLocalDefault {
            Some(p.to_string_lossy().to_string())
        } else {
            None
        }
    };

    if req.dry_run {
        if let Some(dir) = audit_dir {
            append_audit_event(dir, &tool, effective_tier, "dry_run_ok");
        }
        return Ok(PersonalAiCliResponse {
            tool,
            resolved_binary: resolved.as_deref().and_then(visible_binary),
            args,
            privacy_tier: effective_tier,
            executed: false,
            exit_code: None,
            stdout: String::new(),
            text: String::new(),
            stderr: String::new(),
        });
    }

    let bin = resolved.ok_or_else(|| {
        DesktopError::ToolError(format!(
            "Personal AI CLI '{tool}' was not found on PATH. Install and sign into '{tool}' first."
        ))
    })?;

    // Pin OLLAMA_HOST strictly to loopback under BOTH AirgappedLocalOnly and MetricsOnlyRedaction
    // so an inherited remote OLLAMA_HOST cannot exfiltrate raw images or data.
    let ollama_host = if is_local_tool
        && matches!(
            effective_tier,
            PrivacyTier::AirgappedLocalOnly | PrivacyTier::MetricsOnlyRedaction
        ) {
        let host = resolve_loopback_ollama_host();
        if effective_tier == PrivacyTier::AirgappedLocalOnly {
            verify_ollama_model_cached_locally(&bin, ollama_model.as_deref().unwrap_or(""), &host)?;
        }
        Some(host)
    } else {
        None
    };

    // Spawn ALL cloud CLI subprocesses inside a fresh empty 0700 temp directory (cleaned up on Drop)
    // so they never inherit `/` or a workspace root with user files.
    let _sandbox_cwd = if !is_local_tool {
        Some(EphemeralSandboxDir::create()?)
    } else {
        None
    };

    let mut exec_args = args.clone();
    if tool == "claude" {
        if let Some(pos) = exec_args
            .windows(2)
            .position(|w| w == ["--output-format", "json"])
        {
            exec_args[pos + 1] = "stream-json".to_string();
            exec_args.insert(pos + 2, "--verbose".to_string());
            exec_args.insert(pos + 3, "--include-partial-messages".to_string());
        }
    }

    let (exe, pre_args) = resolve_command_for_spawn(&bin)?;
    let mut cmd = Command::new(&exe);
    cmd.args(&pre_args).args(&exec_args);
    if let Some(ref cwd_guard) = _sandbox_cwd {
        cmd.current_dir(cwd_guard.path());
    }
    if let Some(host) = ollama_host {
        cmd.env("OLLAMA_HOST", host);
    }

    let timeout = req
        .timeout_ms
        .map(|ms| Duration::from_millis(ms.clamp(5_000, 120_000)))
        .unwrap_or(AI_CLI_TIMEOUT);

    let req_id_str = request_id
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("pixelogy-cli-stream");
    let should_scrub_output_paths = effective_tier != PrivacyTier::OpenLocalDefault;
    let (exit_code, raw_stdout, raw_stderr) = run_command_streaming(
        &mut cmd,
        Some(stdin_prompt.as_bytes()),
        timeout,
        MAX_CLI_OUTPUT_BYTES,
        tool == "claude",
        should_scrub_output_paths,
        req_id_str,
        on_event,
    )?;

    let unwrapped_stdout = if tool == "claude" {
        unwrap_claude_json_stdout(&raw_stdout)
    } else {
        raw_stdout
    };
    let stdout = {
        let redacted = redact_cli_output_secrets(&unwrapped_stdout);
        if should_scrub_output_paths {
            scrub_local_paths(&redacted)
        } else {
            redacted
        }
    };
    let stderr = {
        let redacted = redact_cli_output_secrets(&raw_stderr);
        if should_scrub_output_paths {
            scrub_local_paths(&redacted)
        } else {
            redacted
        }
    };

    let status_label = if exit_code == Some(0) {
        "executed_ok"
    } else {
        "executed_error"
    };
    if let Some(dir) = audit_dir {
        append_audit_event(dir, &tool, effective_tier, status_label);
    }

    Ok(PersonalAiCliResponse {
        tool,
        resolved_binary: visible_binary(&bin),
        args,
        privacy_tier: effective_tier,
        executed: true,
        exit_code,
        text: stdout.clone(),
        stdout,
        stderr,
    })
}

/// Convenience wrapper honoring `req.privacy_tier` directly for standalone Rust callers.
/// Tauri IPC commands MUST call `run_personal_ai_cli_with_policy` with authoritative `PrivacyState`.
pub fn run_personal_ai_cli(
    req: &PersonalAiCliRequest,
    audit_dir: Option<&Path>,
) -> Result<PersonalAiCliResponse, DesktopError> {
    run_personal_ai_cli_with_policy(req, req.privacy_tier, audit_dir)
}

#[cfg(test)]
mod stream_tests {
    use super::*;
    use std::sync::Mutex;

    #[test]
    fn claude_stream_json_emits_thinking_and_scrubs_paths_in_metrics_only() {
        let ndjson = concat!(
            "{\"type\":\"system\",\"subtype\":\"init\"}\n",
            "{\"type\":\"stream_event\",\"event\":{\"type\":\"content_block_delta\",\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"analyzing blot\"}}}\n",
            "{\"type\":\"stream_event\",\"event\":{\"type\":\"content_block_delta\",\"delta\":{\"type\":\"text_delta\",\"text\":\"Checked /Users/alice/patient_blot.tif cleanly.\"}}}\n",
            "{\"type\":\"result\",\"subtype\":\"success\",\"is_error\":false,\"result\":\"Checked /Users/alice/patient_blot.tif cleanly.\"}\n"
        );
        let events = Arc::new(Mutex::new(Vec::<PersonalAiStreamEvent>::new()));
        let sink = Arc::clone(&events);
        let rx = read_streaming_cli_stdout(
            std::io::Cursor::new(ndjson.as_bytes().to_vec()),
            MAX_CLI_OUTPUT_BYTES,
            true,
            true,
            "px-req-1".to_string(),
            Some(Arc::new(move |ev| {
                sink.lock().unwrap().push(ev);
            })),
        );
        let assembled = rx.recv_timeout(Duration::from_secs(2)).unwrap();
        assert_eq!(assembled, "Checked [REDACTED_PATH] cleanly.");
        assert!(!assembled.contains("patient_blot.tif"));

        let captured = events.lock().unwrap();
        assert!(captured.iter().all(|e| e.request_id == "px-req-1"));
        assert!(captured
            .iter()
            .any(|e| e.kind == "status" && e.phase.as_deref() == Some("Reasoning…")));
        assert!(captured
            .iter()
            .any(|e| e.kind == "delta"
                && e.text.as_deref() == Some("Checked [REDACTED_PATH] cleanly.")));
        assert!(captured.iter().all(|e| !e
            .text
            .as_deref()
            .unwrap_or("")
            .contains("patient_blot.tif")));
    }

    #[test]
    fn privacy_defaults_secret_redaction_space_paths_and_attachments_gate() {
        // load_persisted_privacy_tier fails closed to AirgappedLocalOnly on corrupt/symlinked files
        let dir = std::env::temp_dir().join(format!(
            "pixelogy-bridge-privacy-test-{}-{}",
            std::process::id(),
            generate_random_hex(6).unwrap()
        ));
        fs::create_dir_all(&dir).unwrap();
        assert_eq!(load_persisted_privacy_tier(&dir), None);

        let policy_path = dir.join("privacy-policy.json");
        fs::write(&policy_path, "{ not valid json").unwrap();
        assert_eq!(
            load_persisted_privacy_tier(&dir),
            Some(PrivacyTier::AirgappedLocalOnly)
        );

        #[cfg(unix)]
        {
            fs::remove_file(&policy_path).unwrap();
            let decoy = dir.join("decoy.json");
            fs::write(&decoy, r#"{"tier":"open_local_default"}"#).unwrap();
            std::os::unix::fs::symlink(&decoy, &policy_path).unwrap();
            assert_eq!(
                load_persisted_privacy_tier(&dir),
                Some(PrivacyTier::AirgappedLocalOnly)
            );
            fs::remove_file(&policy_path).unwrap();

            // write_atomic_0600 rejects symlinked parent directories
            let real_sub = dir.join("real_sub");
            fs::create_dir_all(&real_sub).unwrap();
            let sym_sub = dir.join("sym_sub");
            std::os::unix::fs::symlink(&real_sub, &sym_sub).unwrap();
            assert!(write_atomic_0600(&sym_sub.join("out.json"), b"{}").is_err());
        }

        // Secret redaction covers Bearer, API keys, and token prefixes
        let raw_secret = "Header Bearer abcdef123456 x-api-key: secret99 sk-ant-1234567890abcdef OPENAI_API_KEY=sk-proj-1234567890abcdef ghp_1234567890abcdef";
        let redacted = redact_cli_output_secrets(raw_secret);
        assert!(!redacted.contains("abcdef123456"));
        assert!(!redacted.contains("secret99"));
        assert!(!redacted.contains("sk-ant-"));
        assert!(!redacted.contains("sk-proj-"));
        assert!(!redacted.contains("ghp_"));

        // Space-containing embedded paths are scrubbed while trailing prose is preserved
        let spaced = "Loaded /Users/alice/My Clinical Scans/patient 01.tif cleanly.";
        let scrubbed = scrub_local_paths(spaced);
        assert_eq!(scrubbed, "Loaded [REDACTED_PATH] cleanly.");
        assert!(!scrubbed.contains("My Clinical Scans"));
        assert!(!scrubbed.contains("patient 01.tif"));

        let win_spaced = r"Opened C:\Users\Dr Alice\My Scans\blot 2.tif ok";
        let win_scrubbed = scrub_local_paths(win_spaced);
        assert_eq!(win_scrubbed, "Opened [REDACTED_PATH] ok");

        // UTF-8 multi-byte codepoints straddling the 128-byte lookahead boundary after `/path/seg `
        // MUST NEVER panic on non-char-boundary byte indices!
        for pad_len in 118..134 {
            let pad = "a".repeat(pad_len);
            for glyph in ["µm", "ΔF/F0", "—", "病理検査", "🧬"] {
                let probe = format!("Scan /Users/alice {pad}{glyph} finished (/µm) ΔF /F0");
                let out = scrub_local_paths(&probe);
                assert!(out.contains("[REDACTED_PATH]") || out.contains("(/µm)"));
            }
        }

        // Image attachments rejected with PRIVACY_PIXEL_REDACTED under metrics_only and airgapped
        let img_req = PersonalAiCliRequest {
            tool: "claude".to_string(),
            prompt: "Summarize".to_string(),
            system_prompt: None,
            model: None,
            effort: None,
            privacy_tier: PrivacyTier::OpenLocalDefault,
            has_image_attachment: false,
            image_path: None,
            attachments: vec![PersonalAiCliAttachment {
                attachment_type: "image".to_string(),
                mime_type: Some("image/png".to_string()),
                data: Some("iVBORw0KGgo=".to_string()),
                filename: Some("blot.png".to_string()),
            }],
            timeout_ms: None,
            dry_run: true,
        };
        let err_metrics = run_personal_ai_cli_with_policy(
            &img_req,
            PrivacyTier::MetricsOnlyRedaction,
            Some(&dir),
        );
        assert!(matches!(
            err_metrics,
            Err(DesktopError::PrivacyBlocked { ref code, .. }) if code == "PRIVACY_PIXEL_REDACTED"
        ));

        let err_airgap =
            run_personal_ai_cli_with_policy(&img_req, PrivacyTier::AirgappedLocalOnly, Some(&dir));
        assert!(matches!(
            err_airgap,
            Err(DesktopError::PrivacyBlocked { ref code, .. }) if code == "PRIVACY_PIXEL_REDACTED"
        ));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn bridge_listener_serves_osi_live_v2_and_enforces_replay_and_airgap_refusal() {
        let dir = std::env::temp_dir().join(format!(
            "pixelogy-bridge-osi-live-v2-test-{}-{}",
            std::process::id(),
            generate_random_hex(6).unwrap()
        ));
        fs::create_dir_all(&dir).unwrap();

        let privacy = PrivacyState::new(PrivacyTier::OpenLocalDefault);
        let mut handle =
            register_desktop_runtime_managed_with_privacy(&dir, 0, privacy.clone()).unwrap();
        let port = handle.info.port;
        let (_tok_path, token) = ensure_mcp_token(&dir).unwrap();
        let url = format!(
            "http://127.0.0.1:{port}{}",
            crate::osi_live_v2::OSI_LIVE_V2_HTTP_PATH
        );

        let signed = crate::osi_live_v2::sign_osi_envelope(
            crate::osi_live_v2::SignEnvelopeParams {
                source_app: "flowcyto".to_string(),
                target_app: "pixelogy".to_string(),
                payload: serde_json::json!({
                    "kind": "flowcyto.gate_selection.v2",
                    "gateId": "gate_bridge_e2e"
                }),
                envelope_id: None,
                sent_at_iso: None,
                nonce: None,
                seq: Some(1),
            },
            token.as_bytes(),
        )
        .unwrap();

        // 1. Valid signed envelope -> 200 OK
        let (status1, ack1) =
            crate::osi_live_v2::send_osi_live_v2_http(&url, &signed, false, None).unwrap();
        assert_eq!(status1, 200);
        assert!(ack1.ok);
        assert_eq!(ack1.source_app.as_deref(), Some("flowcyto"));

        // 2. Replayed envelope -> 409 OSI_REPLAY_DETECTED
        let (status2, ack2) =
            crate::osi_live_v2::send_osi_live_v2_http(&url, &signed, false, None).unwrap();
        assert_eq!(status2, 409);
        assert!(!ack2.ok);
        assert_eq!(ack2.code.as_deref(), Some("OSI_REPLAY_DETECTED"));

        // 3. Escalate live PrivacyState to AirgappedLocalOnly -> 403 OSI_AIRGAPPED_REFUSED
        privacy.set(PrivacyTier::AirgappedLocalOnly).unwrap();
        let signed2 = crate::osi_live_v2::sign_osi_envelope(
            crate::osi_live_v2::SignEnvelopeParams {
                source_app: "pstash".to_string(),
                target_app: "pixelogy".to_string(),
                payload: serde_json::json!({
                    "kind": "pstash.expected_digest.v2",
                    "assayId": "gel_airgap_check"
                }),
                envelope_id: None,
                sent_at_iso: None,
                nonce: None,
                seq: Some(2),
            },
            token.as_bytes(),
        )
        .unwrap();
        let (status3, ack3) =
            crate::osi_live_v2::send_osi_live_v2_http(&url, &signed2, false, None).unwrap();
        assert_eq!(status3, 403);
        assert!(!ack3.ok);
        assert_eq!(ack3.code.as_deref(), Some("OSI_AIRGAPPED_REFUSED"));

        handle.shutdown_and_cleanup();
        let _ = fs::remove_dir_all(&dir);
    }
}
