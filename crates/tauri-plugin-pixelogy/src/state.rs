use crate::error::PluginError;
use crate::privacy::open_regular_file_nofollow;
use pixelogy_codecs::pyramid::{
    inspect_pyramid_levels_path, read_pyramid_tile_path, PyramidLevelInfo, MAX_PYRAMID_TILE_SIZE,
};
use pixelogy_codecs::types::{
    DecodedImage, DecodedImageSummary, DetectedFormat, ImagePlane, PixelBuffer,
};
use pixelogy_codecs::CodecError;
use pixelogy_engine::fixtures::{generate_fixture, list_fixtures, FixtureDescriptor};
use pixelogy_engine::provenance::{hash_bytes_sha256, hash_decoded_image, RawProvenance};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, RwLock, RwLockReadGuard, RwLockWriteGuard};
use std::time::SystemTime;

/// Default maximum in-memory pixel byte budget for `AssetStore`.
/// Kept tight on iOS (128 MiB) to stay safely under iOS Jetsam limits.
#[cfg(target_os = "ios")]
pub const DEFAULT_ASSET_CACHE_MAX_BYTES: usize = 128 * 1024 * 1024;

/// Default maximum in-memory pixel byte budget for non-iOS hosts (512 MiB).
#[cfg(not(target_os = "ios"))]
pub const DEFAULT_ASSET_CACHE_MAX_BYTES: usize = 512 * 1024 * 1024;

/// Platform-correct base URL for Tauri v2's `bioimg` custom URI scheme:
/// iOS/macOS WKWebView and Linux WebKitGTK serve `bioimg://localhost`; Windows WebView2 serves
/// `http://bioimg.localhost`.
pub fn bioimg_base_url() -> &'static str {
    #[cfg(target_os = "windows")]
    {
        "http://bioimg.localhost"
    }
    #[cfg(not(target_os = "windows"))]
    {
        "bioimg://localhost"
    }
}

fn plane_url_template_for(asset_id: &str) -> String {
    format!(
        "{}/plane/{asset_id}?c={{c}}&z={{z}}&t={{t}}",
        bioimg_base_url()
    )
}

fn tile_url_template_for(asset_id: &str) -> String {
    format!(
        "{}/tile/{asset_id}?c={{c}}&z={{z}}&t={{t}}&tx={{tx}}&ty={{ty}}&size={{size}}",
        bioimg_base_url()
    )
}

fn image_byte_size(image: &DecodedImage) -> usize {
    image
        .planes
        .iter()
        .fold(0usize, |acc, p| acc.saturating_add(p.pixels.byte_len()))
}

fn is_tiff_pyramid_format(format: DetectedFormat) -> bool {
    matches!(
        format,
        DetectedFormat::Tiff
            | DetectedFormat::BigTiff
            | DetectedFormat::OmeTiff
            | DetectedFormat::ImageJTiff
            | DetectedFormat::CytivaGel
            | DetectedFormat::LicorTiff
            | DetectedFormat::AkoyaQpTiff
            | DetectedFormat::AperioSvs
            | DetectedFormat::ZeissLsm
    )
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct SourceFileIdentity {
    len: u64,
    modified: Option<SystemTime>,
    #[cfg(unix)]
    dev: u64,
    #[cfg(unix)]
    ino: u64,
}

fn capture_regular_file_identity(path: &Path) -> Option<SourceFileIdentity> {
    let meta = fs::symlink_metadata(path).ok()?;
    if meta.file_type().is_symlink() || !meta.is_file() {
        return None;
    }
    let file = open_regular_file_nofollow(path).ok()?;
    let fd_meta = file.metadata().ok()?;
    if !fd_meta.is_file() {
        return None;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if meta.dev() != fd_meta.dev() || meta.ino() != fd_meta.ino() {
            return None;
        }
        Some(SourceFileIdentity {
            len: fd_meta.len(),
            modified: fd_meta.modified().ok(),
            dev: fd_meta.dev(),
            ino: fd_meta.ino(),
        })
    }
    #[cfg(not(unix))]
    {
        Some(SourceFileIdentity {
            len: fd_meta.len(),
            modified: fd_meta.modified().ok(),
        })
    }
}

fn is_forbidden_system_path(canon: &Path) -> bool {
    if canon.parent().is_none() {
        return true;
    }
    let Some(s) = canon.to_str() else {
        return false;
    };
    if matches!(
        s,
        "/" | "/etc"
            | "/private"
            | "/private/etc"
            | "/var"
            | "/private/var"
            | "/proc"
            | "/sys"
            | "/dev"
            | "/usr"
            | "/bin"
            | "/sbin"
            | "/System"
            | "/Library"
    ) {
        return true;
    }
    for prefix in [
        "/etc/",
        "/private/etc/",
        "/proc/",
        "/sys/",
        "/dev/",
        "/System/",
    ] {
        if s.starts_with(prefix) {
            return true;
        }
    }
    let lower = s.to_ascii_lowercase();
    lower == r"c:\windows"
        || lower.starts_with(r"c:\windows\")
        || lower == r"c:\system32"
        || lower.starts_with(r"c:\system32\")
}

fn normalize_allowed_root(candidate: &Path) -> Option<PathBuf> {
    let canon = fs::canonicalize(candidate).ok()?;
    if !canon.is_dir() || is_forbidden_system_path(&canon) {
        return None;
    }
    Some(canon)
}

fn default_allowed_sandbox_roots() -> Vec<PathBuf> {
    let mut roots = Vec::new();
    let mut push_unique = |p: PathBuf| {
        if let Some(canon) = normalize_allowed_root(&p) {
            if !roots.contains(&canon) {
                roots.push(canon);
            }
        }
    };

    push_unique(std::env::temp_dir());
    if let Some(tmpdir) = std::env::var_os("TMPDIR") {
        push_unique(PathBuf::from(tmpdir));
    }
    if let Some(home) = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")) {
        let home_pb = PathBuf::from(&home);
        push_unique(home_pb.clone());
        // On iOS/iPadOS, HOME is `/var/mobile/Containers/Data/Application/<UUID>`;
        // ensure `/private/var/mobile/...` and standard subdirectories are included when present.
        for sub in ["Documents", "Library", "tmp"] {
            push_unique(home_pb.join(sub));
        }
    }
    if let Some(extra) = std::env::var_os("PIXELOGY_ALLOWED_ROOTS") {
        for p in std::env::split_paths(&extra) {
            if !p.as_os_str().is_empty() {
                push_unique(p);
            }
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        push_unique(cwd);
    }
    roots
}

fn is_allowed_os_root_symlink(ancestor: &Path) -> bool {
    cfg!(any(target_os = "macos", target_os = "ios"))
        && matches!(ancestor.to_str(), Some("/var" | "/tmp"))
}

/// Validate that a plugin file-loader path:
/// 1. Is non-empty, absolute, NUL/control-char-free, and contains no `..` traversal components.
/// 2. Points to a real regular file (verified via `O_NOFOLLOW | O_NONBLOCK`) or real directory
///    store (OME-Zarr / MRXS, with no symlinked or FIFO/device top-level entries), never a
///    symlink, FIFO, socket, or device node, and traverses no symlinked directory components.
/// 3. Resolves inside one of the plugin's configured sandbox roots (`allowed_roots`).
pub fn validate_confined_image_path(
    path: &Path,
    allowed_roots: &[PathBuf],
) -> Result<PathBuf, PluginError> {
    let raw_str = path.to_string_lossy();
    if path.as_os_str().is_empty() || raw_str.trim().is_empty() {
        return Err(PluginError::BadRequest(
            "Image path must not be empty".to_string(),
        ));
    }
    if raw_str.bytes().any(|b| b == 0 || (b < 0x20 && b != b'\t')) {
        return Err(PluginError::BadRequest(
            "Image path contains forbidden control characters".to_string(),
        ));
    }
    if !path.is_absolute() {
        return Err(PluginError::BadRequest(format!(
            "Refusing relative image path: {}",
            path.display()
        )));
    }
    for comp in path.components() {
        if matches!(comp, Component::ParentDir) {
            return Err(PluginError::BadRequest(format!(
                "Refusing parent-directory traversal ('..') in image path: {}",
                path.display()
            )));
        }
    }

    // Reject symlinked ancestor components before touching the leaf (allowing macOS/iOS `/var`, `/tmp` OS links).
    let mut prefix = PathBuf::new();
    let components: Vec<Component<'_>> = path.components().collect();
    if components.len() > 1 {
        for comp in &components[..components.len() - 1] {
            prefix.push(comp.as_os_str());
            if matches!(comp, Component::RootDir | Component::Prefix(_)) {
                continue;
            }
            if is_allowed_os_root_symlink(&prefix) {
                continue;
            }
            let anc_meta = fs::symlink_metadata(&prefix).map_err(|err| {
                if err.kind() == std::io::ErrorKind::NotFound {
                    PluginError::NotFound(format!("Image path not found: {}", path.display()))
                } else {
                    PluginError::Io(err)
                }
            })?;
            if anc_meta.file_type().is_symlink() {
                return Err(PluginError::BadRequest(format!(
                    "Refusing image path traversing symlinked directory '{}': {}",
                    prefix.display(),
                    path.display()
                )));
            }
        }
    }

    let meta = fs::symlink_metadata(path).map_err(|err| {
        if err.kind() == std::io::ErrorKind::NotFound {
            PluginError::NotFound(format!("Image path not found: {}", path.display()))
        } else {
            PluginError::Io(err)
        }
    })?;
    if meta.file_type().is_symlink() {
        return Err(PluginError::BadRequest(format!(
            "Refusing symlinked image path: {}",
            path.display()
        )));
    }
    if !(meta.is_file() || meta.is_dir()) {
        return Err(PluginError::BadRequest(format!(
            "Refusing non-regular image path (FIFO, socket, or device node): {}",
            path.display()
        )));
    }

    if meta.is_file() {
        let fd = open_regular_file_nofollow(path).map_err(|err| {
            PluginError::BadRequest(format!(
                "Refusing non-regular or symlinked image file '{}': {err}",
                path.display()
            ))
        })?;
        let fd_meta = fd.metadata().map_err(PluginError::Io)?;
        if !fd_meta.is_file() {
            return Err(PluginError::BadRequest(format!(
                "Refusing non-regular file descriptor (FIFO/socket/device): {}",
                path.display()
            )));
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            if meta.dev() != fd_meta.dev() || meta.ino() != fd_meta.ino() {
                return Err(PluginError::BadRequest(format!(
                    "Detected concurrent file replacement while validating '{}'",
                    path.display()
                )));
            }
        }
    } else if meta.is_dir() {
        let entries = fs::read_dir(path).map_err(PluginError::Io)?;
        for entry_res in entries.take(512) {
            let entry = entry_res.map_err(PluginError::Io)?;
            let ft = entry.file_type().map_err(PluginError::Io)?;
            if ft.is_symlink() || !(ft.is_file() || ft.is_dir()) {
                return Err(PluginError::BadRequest(format!(
                    "Refusing directory store '{}' containing symlink or special file '{}'",
                    path.display(),
                    entry.path().display()
                )));
            }
        }
    }

    let canon = fs::canonicalize(path).map_err(PluginError::Io)?;
    if is_forbidden_system_path(&canon) {
        return Err(PluginError::PrivacyBlocked(format!(
            "SANDBOX_PATH_DENIED: Refusing protected system path '{}'",
            path.display()
        )));
    }
    if allowed_roots.is_empty() || !allowed_roots.iter().any(|root| canon.starts_with(root)) {
        return Err(PluginError::PrivacyBlocked(format!(
            "SANDBOX_PATH_DENIED: Image path '{}' is outside allowed sandbox roots",
            path.display()
        )));
    }

    Ok(canon)
}

fn verify_regular_file_identity(
    path: &Path,
    expected: &SourceFileIdentity,
) -> Result<(), PluginError> {
    let Some(actual) = capture_regular_file_identity(path) else {
        return Err(PluginError::BadRequest(
            "Source pyramid file is no longer an accessible regular file; reload asset".to_string(),
        ));
    };
    if &actual != expected {
        return Err(PluginError::BadRequest(
            "Source pyramid file changed on disk since asset was loaded; reload asset".to_string(),
        ));
    }
    Ok(())
}

#[derive(Debug, Clone)]
pub struct LoadedAsset {
    pub asset_id: String,
    pub source_path: Option<String>,
    canonical_source_path: Option<PathBuf>,
    source_identity: Option<SourceFileIdentity>,
    pub fixture_id: Option<String>,
    pub image: DecodedImage,
    pub provenance: RawProvenance,
    pub ground_truth: Option<serde_json::Value>,
    pub byte_size: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoadedAssetResponse {
    pub asset_id: String,
    pub source_path: Option<String>,
    pub fixture_id: Option<String>,
    pub summary: DecodedImageSummary,
    pub provenance: RawProvenance,
    pub plane_url_template: String,
    pub tile_url_template: String,
    pub companion_asset_ids: Vec<String>,
    pub ground_truth: Option<serde_json::Value>,
}

/// Summary returned by `flush_caches` (and used under `osi:memory-warning` Jetsam pressure).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FlushCachesReport {
    pub evicted_assets: usize,
    pub freed_bytes: usize,
}

/// Snapshot of current cache occupancy for diagnostics & `get_runtime_info`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CacheStats {
    pub cached_assets: usize,
    pub cached_bytes: usize,
    pub max_cache_bytes: usize,
}

/// Extracted binary payload for zero-JSON `bioimg://` protocol streaming.
#[derive(Debug, Clone)]
pub struct BinaryPlaneSlice {
    pub asset_id: String,
    pub width: u32,
    pub height: u32,
    pub dtype: String,
    pub effective_bit_depth: u8,
    pub samples_per_pixel: u16,
    pub sha256: String,
    pub bytes: Vec<u8>,
    pub level: Option<usize>,
    pub downsample: Option<f64>,
}

#[derive(Debug)]
struct AssetCache {
    entries: HashMap<String, Arc<LoadedAsset>>,
    lru_order: VecDeque<String>,
    total_bytes: usize,
    max_cache_bytes: usize,
}

impl AssetCache {
    fn new(max_cache_bytes: usize) -> Self {
        Self {
            entries: HashMap::new(),
            lru_order: VecDeque::new(),
            total_bytes: 0,
            max_cache_bytes: max_cache_bytes.max(1),
        }
    }

    fn remove(&mut self, asset_id: &str) -> Option<Arc<LoadedAsset>> {
        let removed = self.entries.remove(asset_id)?;
        self.total_bytes = self.total_bytes.saturating_sub(removed.byte_size);
        self.lru_order.retain(|id| id != asset_id);
        Some(removed)
    }

    fn clear_all(&mut self) -> FlushCachesReport {
        let evicted_assets = self.entries.len();
        let freed_bytes = self.total_bytes;
        self.entries.clear();
        self.lru_order.clear();
        self.total_bytes = 0;
        FlushCachesReport {
            evicted_assets,
            freed_bytes,
        }
    }

    fn insert(&mut self, asset: Arc<LoadedAsset>) -> Vec<String> {
        let id = asset.asset_id.clone();
        if let Some(prev) = self.entries.remove(&id) {
            self.total_bytes = self.total_bytes.saturating_sub(prev.byte_size);
            self.lru_order.retain(|existing| existing != &id);
        }

        let mut evicted = Vec::new();
        while !self.entries.is_empty()
            && self.total_bytes.saturating_add(asset.byte_size) > self.max_cache_bytes
        {
            if let Some(oldest_id) = self.lru_order.pop_front() {
                if let Some(old) = self.entries.remove(&oldest_id) {
                    self.total_bytes = self.total_bytes.saturating_sub(old.byte_size);
                    evicted.push(oldest_id);
                }
            } else {
                break;
            }
        }

        self.total_bytes = self.total_bytes.saturating_add(asset.byte_size);
        self.lru_order.push_back(id.clone());
        self.entries.insert(id, asset);
        evicted
    }
}

/// Thread-safe bounded-RAM registry of decoded bio-imaging assets and cached synthetic fixtures.
#[derive(Debug, Clone)]
pub struct AssetStore {
    cache: Arc<RwLock<AssetCache>>,
    fixture_index: Arc<RwLock<BTreeMap<String, Vec<String>>>>,
    allowed_roots: Arc<RwLock<Vec<PathBuf>>>,
}

impl Default for AssetStore {
    fn default() -> Self {
        Self::new()
    }
}

impl AssetStore {
    pub fn new() -> Self {
        Self::with_max_cache_bytes(DEFAULT_ASSET_CACHE_MAX_BYTES)
    }

    pub fn with_max_cache_bytes(max_cache_bytes: usize) -> Self {
        Self {
            cache: Arc::new(RwLock::new(AssetCache::new(max_cache_bytes))),
            fixture_index: Arc::new(RwLock::new(BTreeMap::new())),
            allowed_roots: Arc::new(RwLock::new(default_allowed_sandbox_roots())),
        }
    }

    /// Extend the store's allowed sandbox roots with canonicalized host/app directories.
    pub fn with_allowed_roots(self, extra_roots: impl IntoIterator<Item = PathBuf>) -> Self {
        if let Ok(mut guard) = self.allowed_roots.write() {
            for candidate in extra_roots {
                if let Some(canon) = normalize_allowed_root(&candidate) {
                    if !guard.contains(&canon) {
                        guard.push(canon);
                    }
                }
            }
        }
        self
    }

    /// Replace the allowed sandbox roots explicitly (useful for strict vault confinement & tests).
    pub fn set_allowed_roots(&self, roots: Vec<PathBuf>) -> Result<(), PluginError> {
        let mut guard = self
            .allowed_roots
            .write()
            .map_err(|_| PluginError::ToolError("AssetStore allowed_roots lock poisoned".into()))?;
        guard.clear();
        for candidate in roots {
            if let Some(canon) = normalize_allowed_root(&candidate) {
                if !guard.contains(&canon) {
                    guard.push(canon);
                }
            }
        }
        Ok(())
    }

    /// Validate a candidate image or store path against symlink, FIFO/device, and sandbox confinement rules.
    pub fn validate_input_path(&self, path: &Path) -> Result<PathBuf, PluginError> {
        let roots = self
            .allowed_roots
            .read()
            .map_err(|_| PluginError::ToolError("AssetStore allowed_roots lock poisoned".into()))?;
        validate_confined_image_path(path, &roots)
    }

    fn read_cache(&self) -> Result<RwLockReadGuard<'_, AssetCache>, PluginError> {
        self.cache
            .read()
            .map_err(|_| PluginError::ToolError("AssetStore cache lock poisoned".to_string()))
    }

    fn write_cache(&self) -> Result<RwLockWriteGuard<'_, AssetCache>, PluginError> {
        self.cache
            .write()
            .map_err(|_| PluginError::ToolError("AssetStore cache lock poisoned".to_string()))
    }

    fn read_fixtures(
        &self,
    ) -> Result<RwLockReadGuard<'_, BTreeMap<String, Vec<String>>>, PluginError> {
        self.fixture_index.read().map_err(|_| {
            PluginError::ToolError("AssetStore fixture index lock poisoned".to_string())
        })
    }

    fn write_fixtures(
        &self,
    ) -> Result<RwLockWriteGuard<'_, BTreeMap<String, Vec<String>>>, PluginError> {
        self.fixture_index.write().map_err(|_| {
            PluginError::ToolError("AssetStore fixture index lock poisoned".to_string())
        })
    }

    fn prune_evicted_fixtures(&self, evicted_ids: &[String]) -> Result<(), PluginError> {
        if evicted_ids.is_empty() {
            return Ok(());
        }
        let mut idx_guard = self.write_fixtures()?;
        idx_guard.retain(|_, ids| !ids.iter().any(|id| evicted_ids.contains(id)));
        Ok(())
    }

    /// Evict all cached tile pyramids, planes, and synthetic fixtures cleanly under memory pressure.
    pub fn flush_all(&self) -> Result<FlushCachesReport, PluginError> {
        let report = {
            let mut guard = self.write_cache()?;
            guard.clear_all()
        };
        {
            let mut idx_guard = self.write_fixtures()?;
            idx_guard.clear();
        }
        Ok(report)
    }

    /// Return current occupancy statistics for diagnostics.
    pub fn cache_stats(&self) -> Result<CacheStats, PluginError> {
        let guard = self.read_cache()?;
        Ok(CacheStats {
            cached_assets: guard.entries.len(),
            cached_bytes: guard.total_bytes,
            max_cache_bytes: guard.max_cache_bytes,
        })
    }

    /// Decode a local file or OME-Zarr directory store, compute canonical SHA-256 + BLAKE3
    /// provenance, cache in RAM with LRU byte budgeting, and return JSON metadata +
    /// `bioimg://` binary URL templates.
    pub fn load_path(&self, path: &Path) -> Result<LoadedAssetResponse, PluginError> {
        let canon_path = self.validate_input_path(path)?;
        let image = pixelogy_codecs::decode_path(&canon_path)?;
        let provenance = hash_decoded_image(&image);
        let source_path_str = path.to_string_lossy().to_string();
        let canonical_source_path = Some(canon_path).filter(|p| p.is_file());
        let source_identity = canonical_source_path
            .as_deref()
            .and_then(capture_regular_file_identity);
        let id_digest =
            hash_bytes_sha256(format!("{}:{source_path_str}", provenance.sha256).as_bytes());
        let asset_id = format!("asset-{id_digest}");
        let source_path = Some(source_path_str);
        let byte_size = image_byte_size(&image);

        let loaded = Arc::new(LoadedAsset {
            asset_id: asset_id.clone(),
            source_path: source_path.clone(),
            canonical_source_path,
            source_identity,
            fixture_id: None,
            image,
            provenance: provenance.clone(),
            ground_truth: None,
            byte_size,
        });

        let summary = loaded.image.summary();
        let evicted = {
            let mut guard = self.write_cache()?;
            guard.insert(loaded)
        };
        self.prune_evicted_fixtures(&evicted)?;

        Ok(LoadedAssetResponse {
            plane_url_template: plane_url_template_for(&asset_id),
            tile_url_template: tile_url_template_for(&asset_id),
            asset_id,
            source_path,
            fixture_id: None,
            summary,
            provenance,
            companion_asset_ids: Vec::new(),
            ground_truth: None,
        })
    }

    /// Explicitly unload a cached asset from RAM and drop any fixture index reference to it.
    pub fn unload_asset(&self, asset_id: &str) -> Result<bool, PluginError> {
        let removed = {
            let mut guard = self.write_cache()?;
            guard.remove(asset_id).is_some()
        };
        if removed {
            let mut idx_guard = self.write_fixtures()?;
            idx_guard.retain(|_, ids| !ids.iter().any(|id| id == asset_id));
        }
        Ok(removed)
    }

    /// Return current total cached pixel bytes in `AssetStore`.
    pub fn cached_bytes(&self) -> Result<usize, PluginError> {
        Ok(self.read_cache()?.total_bytes)
    }

    /// List all built-in deterministic synthetic starter fixtures.
    pub fn list_fixtures(&self) -> Vec<FixtureDescriptor> {
        list_fixtures()
    }

    /// Deterministically generate (or return cached) synthetic fixture with provenance + ground truth.
    pub fn load_fixture(&self, fixture_id: &str) -> Result<LoadedAssetResponse, PluginError> {
        {
            let idx_guard = self.read_fixtures()?;
            if let Some(ids) = idx_guard.get(fixture_id) {
                if let Some(primary_id) = ids.first() {
                    let cache_guard = self.read_cache()?;
                    if let Some(loaded) = cache_guard.entries.get(primary_id) {
                        return Ok(LoadedAssetResponse {
                            plane_url_template: plane_url_template_for(primary_id),
                            tile_url_template: tile_url_template_for(primary_id),
                            asset_id: primary_id.clone(),
                            source_path: None,
                            fixture_id: Some(fixture_id.to_string()),
                            summary: loaded.image.summary(),
                            provenance: loaded.provenance.clone(),
                            companion_asset_ids: ids.iter().skip(1).cloned().collect(),
                            ground_truth: loaded.ground_truth.clone(),
                        });
                    }
                }
            }
        }

        let generated = generate_fixture(fixture_id)?;
        let primary_id = format!("fixture-{fixture_id}");
        let mut all_ids = vec![primary_id.clone()];
        let mut companion_ids = Vec::new();

        let primary_summary = generated.image.summary();
        let primary_prov = generated.provenance.clone();
        let ground_truth = Some(generated.ground_truth.clone());
        let primary_bytes = image_byte_size(&generated.image);

        let primary_loaded = Arc::new(LoadedAsset {
            asset_id: primary_id.clone(),
            source_path: None,
            canonical_source_path: None,
            source_identity: None,
            fixture_id: Some(fixture_id.to_string()),
            image: generated.image,
            provenance: primary_prov.clone(),
            ground_truth: ground_truth.clone(),
            byte_size: primary_bytes,
        });

        let mut evicted_all = Vec::new();
        {
            let mut guard = self.write_cache()?;
            evicted_all.extend(guard.insert(primary_loaded));
            for (idx, (comp_img, comp_prov)) in generated
                .companion_images
                .into_iter()
                .zip(generated.companion_provenances)
                .enumerate()
            {
                let cid = format!("fixture-{fixture_id}-companion-{idx}");
                let comp_bytes = image_byte_size(&comp_img);
                evicted_all.extend(guard.insert(Arc::new(LoadedAsset {
                    asset_id: cid.clone(),
                    source_path: None,
                    canonical_source_path: None,
                    source_identity: None,
                    fixture_id: Some(fixture_id.to_string()),
                    image: comp_img,
                    provenance: comp_prov,
                    ground_truth: ground_truth.clone(),
                    byte_size: comp_bytes,
                })));
                all_ids.push(cid.clone());
                companion_ids.push(cid);
            }
        }

        self.prune_evicted_fixtures(&evicted_all)?;
        {
            let mut idx_guard = self.write_fixtures()?;
            idx_guard.insert(fixture_id.to_string(), all_ids);
        }

        Ok(LoadedAssetResponse {
            plane_url_template: plane_url_template_for(&primary_id),
            tile_url_template: tile_url_template_for(&primary_id),
            asset_id: primary_id,
            source_path: None,
            fixture_id: Some(fixture_id.to_string()),
            summary: primary_summary,
            provenance: primary_prov,
            companion_asset_ids: companion_ids,
            ground_truth,
        })
    }

    pub fn get_asset(&self, asset_id: &str) -> Option<Arc<LoadedAsset>> {
        self.read_cache()
            .ok()
            .and_then(|guard| guard.entries.get(asset_id).cloned())
    }

    fn get_asset_checked(&self, asset_id: &str) -> Result<Arc<LoadedAsset>, PluginError> {
        let guard = self.read_cache()?;
        guard
            .entries
            .get(asset_id)
            .cloned()
            .ok_or_else(|| PluginError::NotFound(asset_id.to_string()))
    }

    /// Retrieve an entire plane as canonical little-endian raw bytes with exact `sha256(bytes)`.
    pub fn read_plane_binary(
        &self,
        asset_id: &str,
        c: usize,
        z: usize,
        t: usize,
    ) -> Result<BinaryPlaneSlice, PluginError> {
        let asset = self.get_asset_checked(asset_id)?;
        let plane = find_plane(&asset.image, c, z, t).ok_or_else(|| {
            PluginError::NotFound(format!(
                "Plane (c={c}, z={z}, t={t}) not found in asset '{asset_id}'"
            ))
        })?;
        let bytes = plane.pixels.to_le_bytes();
        let matching_hashes: Vec<&str> = asset
            .provenance
            .plane_hashes
            .iter()
            .filter(|p| {
                p.c == plane.c
                    && p.z == plane.z
                    && p.t == plane.t
                    && p.width == plane.width
                    && p.height == plane.height
                    && p.byte_len == bytes.len()
            })
            .map(|p| p.sha256.as_str())
            .collect();
        let sha256 = if matching_hashes.len() == 1 {
            matching_hashes[0].to_string()
        } else {
            hash_bytes_sha256(&bytes)
        };

        Ok(BinaryPlaneSlice {
            asset_id: asset.asset_id.clone(),
            width: plane.width,
            height: plane.height,
            dtype: plane.pixels.dtype_name().to_string(),
            effective_bit_depth: plane.effective_bit_depth,
            samples_per_pixel: plane.samples_per_pixel,
            sha256,
            bytes,
            level: None,
            downsample: None,
        })
    }

    /// Crop a single `(tx, ty)` tile of side `tile_size` from plane `(c, z, t)` into canonical
    /// little-endian raw bytes with exact per-tile SHA-256 digest.
    #[allow(clippy::too_many_arguments)]
    pub fn read_tile_binary(
        &self,
        asset_id: &str,
        c: usize,
        z: usize,
        t: usize,
        tx: u32,
        ty: u32,
        tile_size: u32,
    ) -> Result<BinaryPlaneSlice, PluginError> {
        if tile_size == 0 || tile_size > 4096 {
            return Err(PluginError::BadRequest(format!(
                "Invalid tile_size {tile_size} (must be 1..=4096)"
            )));
        }
        let asset = self.get_asset_checked(asset_id)?;
        let plane = find_plane(&asset.image, c, z, t).ok_or_else(|| {
            PluginError::NotFound(format!(
                "Plane (c={c}, z={z}, t={t}) not found in asset '{asset_id}'"
            ))
        })?;

        let x0 = tx
            .checked_mul(tile_size)
            .ok_or_else(|| PluginError::BadRequest("Tile X coordinate overflow".to_string()))?;
        let y0 = ty
            .checked_mul(tile_size)
            .ok_or_else(|| PluginError::BadRequest("Tile Y coordinate overflow".to_string()))?;
        if x0 >= plane.width || y0 >= plane.height {
            return Err(PluginError::NotFound(format!(
                "Tile ({tx}, {ty}) at size {tile_size} out of bounds for {}x{}",
                plane.width, plane.height
            )));
        }

        let tw = tile_size.min(plane.width - x0);
        let th = tile_size.min(plane.height - y0);
        let bytes = crop_plane_le_bytes(plane, x0, y0, tw, th)?;
        let sha256 = hash_bytes_sha256(&bytes);

        Ok(BinaryPlaneSlice {
            asset_id: asset.asset_id.clone(),
            width: tw,
            height: th,
            dtype: plane.pixels.dtype_name().to_string(),
            effective_bit_depth: plane.effective_bit_depth,
            samples_per_pixel: plane.samples_per_pixel,
            sha256,
            bytes,
            level: None,
            downsample: None,
        })
    }

    /// Inspect available multi-resolution pyramid levels for a loaded asset.
    pub fn get_pyramid_levels(&self, asset_id: &str) -> Result<Vec<PyramidLevelInfo>, PluginError> {
        let asset = self.get_asset_checked(asset_id)?;
        if is_tiff_pyramid_format(asset.image.format) {
            if let (Some(ref canon_path), Some(ref expected_id)) =
                (&asset.canonical_source_path, &asset.source_identity)
            {
                verify_regular_file_identity(canon_path, expected_id)?;
                return inspect_pyramid_levels_path(canon_path).map_err(PluginError::from);
            }
        }
        let plane =
            asset.image.planes.first().ok_or_else(|| {
                PluginError::NotFound(format!("Asset '{asset_id}' has no planes"))
            })?;
        Ok(vec![PyramidLevelInfo {
            level: 0,
            width: plane.width,
            height: plane.height,
            downsample: 1.0,
            tile_width: 512,
            tile_height: 512,
            tile_size: 512,
            samples_per_pixel: plane.samples_per_pixel.max(1),
            source_pixel_type: plane.source_pixel_type,
            effective_bit_depth: plane.effective_bit_depth,
            ifd_index: Some(0),
            sub_ifd_index: None,
        }])
    }

    /// Stream a single bounded `(tx, ty)` tile from pyramid `level` without allocating full Level 0.
    pub fn read_pyramid_tile_binary(
        &self,
        asset_id: &str,
        level: usize,
        tx: u32,
        ty: u32,
        tile_size: u32,
    ) -> Result<BinaryPlaneSlice, PluginError> {
        if tile_size == 0 || tile_size > MAX_PYRAMID_TILE_SIZE {
            return Err(PluginError::BadRequest(format!(
                "Invalid tile_size {tile_size} (must be 1..={MAX_PYRAMID_TILE_SIZE})"
            )));
        }
        let asset = self.get_asset_checked(asset_id)?;
        if is_tiff_pyramid_format(asset.image.format) {
            if let (Some(ref canon_path), Some(ref expected_id)) =
                (&asset.canonical_source_path, &asset.source_identity)
            {
                verify_regular_file_identity(canon_path, expected_id)?;
                let tile = read_pyramid_tile_path(canon_path, level, tx, ty, tile_size).map_err(
                    |err| match err {
                        CodecError::OutOfBounds => PluginError::NotFound(format!(
                            "Pyramid tile (level={level}, tx={tx}, ty={ty}, size={tile_size}) out of bounds"
                        )),
                        other => PluginError::from(other),
                    },
                )?;
                let bytes = tile.pixels.to_le_bytes();
                let sha256 = hash_bytes_sha256(&bytes);
                return Ok(BinaryPlaneSlice {
                    asset_id: asset.asset_id.clone(),
                    width: tile.width,
                    height: tile.height,
                    dtype: tile.pixels.dtype_name().to_string(),
                    effective_bit_depth: tile.effective_bit_depth,
                    samples_per_pixel: tile.samples_per_pixel,
                    sha256,
                    bytes,
                    level: Some(tile.level),
                    downsample: Some(tile.downsample),
                });
            }
        }

        if level != 0 {
            return Err(PluginError::NotFound(format!(
                "Pyramid level {level} not available for in-memory asset '{asset_id}'"
            )));
        }
        let mut slice = self.read_tile_binary(asset_id, 0, 0, 0, tx, ty, tile_size)?;
        slice.level = Some(0);
        slice.downsample = Some(1.0);
        Ok(slice)
    }
}

fn find_plane(image: &DecodedImage, c: usize, z: usize, t: usize) -> Option<&ImagePlane> {
    image
        .planes
        .iter()
        .find(|p| p.c == c && p.z == z && p.t == t)
}

/// Crop a rectangular tile from an `ImagePlane` into canonical little-endian bytes,
/// validating all index arithmetic and buffer bounds BEFORE allocating.
pub fn crop_plane_le_bytes(
    plane: &ImagePlane,
    x0: u32,
    y0: u32,
    tw: u32,
    th: u32,
) -> Result<Vec<u8>, PluginError> {
    if tw == 0 || th == 0 {
        return Ok(Vec::new());
    }
    let w = usize::try_from(plane.width)
        .map_err(|_| PluginError::BadRequest("Plane width overflow".into()))?;
    let spp = usize::from(plane.samples_per_pixel).max(1);
    let x0 = usize::try_from(x0).map_err(|_| PluginError::BadRequest("Tile x0 overflow".into()))?;
    let y0 = usize::try_from(y0).map_err(|_| PluginError::BadRequest("Tile y0 overflow".into()))?;
    let tw =
        usize::try_from(tw).map_err(|_| PluginError::BadRequest("Tile width overflow".into()))?;
    let th =
        usize::try_from(th).map_err(|_| PluginError::BadRequest("Tile height overflow".into()))?;

    let x_end = x0
        .checked_add(tw)
        .ok_or_else(|| PluginError::BadRequest("Tile X bounds overflow".into()))?;
    let y_end = y0
        .checked_add(th)
        .ok_or_else(|| PluginError::BadRequest("Tile Y bounds overflow".into()))?;
    if x_end > w || y_end > (plane.height as usize) {
        return Err(PluginError::BadRequest("Tile crop out of bounds".into()));
    }

    let row_elems = tw
        .checked_mul(spp)
        .ok_or_else(|| PluginError::BadRequest("Tile row stride overflow".into()))?;
    let total_elems = th
        .checked_mul(row_elems)
        .ok_or_else(|| PluginError::BadRequest("Tile element count overflow".into()))?;
    let last_row_start = (y_end - 1)
        .checked_mul(w)
        .and_then(|v| v.checked_add(x0))
        .and_then(|v| v.checked_mul(spp))
        .ok_or_else(|| PluginError::BadRequest("Tile buffer index overflow".into()))?;
    let max_needed_end = last_row_start
        .checked_add(row_elems)
        .ok_or_else(|| PluginError::BadRequest("Tile buffer end overflow".into()))?;

    let row_start = |r: usize| -> Result<(usize, usize), PluginError> {
        let start = y0
            .checked_add(r)
            .and_then(|y| y.checked_mul(w))
            .and_then(|v| v.checked_add(x0))
            .and_then(|v| v.checked_mul(spp))
            .ok_or_else(|| PluginError::BadRequest("Tile row index overflow".into()))?;
        let end = start
            .checked_add(row_elems)
            .ok_or_else(|| PluginError::BadRequest("Tile row end overflow".into()))?;
        Ok((start, end))
    };

    match &plane.pixels {
        PixelBuffer::U8(v) => {
            if max_needed_end > v.len() {
                return Err(PluginError::BadRequest("Tile crop out of bounds".into()));
            }
            let mut out = Vec::with_capacity(total_elems);
            for r in 0..th {
                let (start, end) = row_start(r)?;
                out.extend_from_slice(&v[start..end]);
            }
            Ok(out)
        }
        PixelBuffer::U16(v) => {
            if max_needed_end > v.len() {
                return Err(PluginError::BadRequest("Tile crop out of bounds".into()));
            }
            let out_bytes = total_elems
                .checked_mul(2)
                .ok_or_else(|| PluginError::BadRequest("Tile byte length overflow".into()))?;
            let mut out = Vec::with_capacity(out_bytes);
            for r in 0..th {
                let (start, end) = row_start(r)?;
                for &val in &v[start..end] {
                    out.extend_from_slice(&val.to_le_bytes());
                }
            }
            Ok(out)
        }
        PixelBuffer::I16(v) => {
            if max_needed_end > v.len() {
                return Err(PluginError::BadRequest("Tile crop out of bounds".into()));
            }
            let out_bytes = total_elems
                .checked_mul(2)
                .ok_or_else(|| PluginError::BadRequest("Tile byte length overflow".into()))?;
            let mut out = Vec::with_capacity(out_bytes);
            for r in 0..th {
                let (start, end) = row_start(r)?;
                for &val in &v[start..end] {
                    out.extend_from_slice(&val.to_le_bytes());
                }
            }
            Ok(out)
        }
        PixelBuffer::F32(v) => {
            if max_needed_end > v.len() {
                return Err(PluginError::BadRequest("Tile crop out of bounds".into()));
            }
            let out_bytes = total_elems
                .checked_mul(4)
                .ok_or_else(|| PluginError::BadRequest("Tile byte length overflow".into()))?;
            let mut out = Vec::with_capacity(out_bytes);
            for r in 0..th {
                let (start, end) = row_start(r)?;
                for &val in &v[start..end] {
                    out.extend_from_slice(&val.to_le_bytes());
                }
            }
            Ok(out)
        }
    }
}
