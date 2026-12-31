#![forbid(unsafe_code)]

//! Decoupled Tauri v2 Studio Plugin for **Pixelogy** (`plugin:pixelogy|*` + `bioimg://`).
//!
//! Designed for the unified Open Science Infra iOS/iPadOS host (`OpenScienceInfra-iOS`):
//! - 100% pure Rust (`pixelogy-codecs` + `pixelogy-engine`), zero desktop/C/GPL dependencies.
//! - Tight iOS Jetsam memory & concurrency caps (`MAX_CONCURRENT_BIOIMG_WORKERS = 3`,
//!   `MAX_CONCURRENT_BIOIMG_PLANES = 1`, 128 MiB cache budget on `target_os = "ios"`).
//! - Exposes `flush_caches` and listens to `osi:memory-warning` to evict cached tile pyramids
//!   cleanly under memory pressure.

pub mod error;
pub mod privacy;
pub mod protocol;
pub mod state;

use crate::error::PluginError;
use crate::privacy::{PrivacyState, PrivacyTier};
use crate::protocol::{
    build_service_unavailable_response, fallback_internal_error_response, handle_bioimg_request,
    is_full_plane_request, BioimgConcurrencyLimiter, BIOIMG_SCHEME, MAX_CONCURRENT_BIOIMG_PLANES,
    MAX_CONCURRENT_BIOIMG_WORKERS,
};
use crate::state::{bioimg_base_url, AssetStore, FlushCachesReport, LoadedAssetResponse};
use pixelogy_codecs::pyramid::PyramidLevelInfo;
use pixelogy_codecs::types::SniffResult;
use pixelogy_engine::fixtures::FixtureDescriptor;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use tauri::{Listener, Manager, Runtime, State};

pub const PLUGIN_NAME: &str = "pixelogy";

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PluginRuntimeInfo {
    pub plugin_name: String,
    pub version: String,
    pub os: String,
    pub arch: String,
    pub bioimg_scheme: String,
    pub bioimg_base_url: String,
    pub max_concurrent_bioimg_workers: usize,
    pub max_concurrent_bioimg_planes: usize,
    pub max_cache_bytes: usize,
    pub cached_assets: usize,
    pub cached_bytes: usize,
    pub privacy_tier: PrivacyTier,
    pub ios_mobile_budget: bool,
}

#[tauri::command]
async fn open_image_path(
    store: State<'_, AssetStore>,
    path: String,
) -> Result<LoadedAssetResponse, PluginError> {
    let store_handle = store.inner().clone();
    let path_buf = PathBuf::from(path);
    tauri::async_runtime::spawn_blocking(move || store_handle.load_path(&path_buf))
        .await
        .map_err(|e| PluginError::ToolError(format!("Worker join error: {e}")))?
}

#[tauri::command]
fn unload_asset(store: State<'_, AssetStore>, asset_id: String) -> Result<bool, PluginError> {
    store.unload_asset(&asset_id)
}

#[tauri::command]
async fn get_pyramid_levels(
    store: State<'_, AssetStore>,
    asset_id: String,
) -> Result<Vec<PyramidLevelInfo>, PluginError> {
    let store_handle = store.inner().clone();
    tauri::async_runtime::spawn_blocking(move || store_handle.get_pyramid_levels(&asset_id))
        .await
        .map_err(|e| PluginError::ToolError(format!("Worker join error: {e}")))?
}

#[tauri::command]
async fn sniff_image_path(
    store: State<'_, AssetStore>,
    path: String,
) -> Result<SniffResult, PluginError> {
    let store_handle = store.inner().clone();
    let path_buf = PathBuf::from(path);
    tauri::async_runtime::spawn_blocking(move || {
        let canon = store_handle.validate_input_path(&path_buf)?;
        pixelogy_codecs::sniff_path(&canon).map_err(PluginError::from)
    })
    .await
    .map_err(|e| PluginError::ToolError(format!("Worker join error: {e}")))?
}

#[tauri::command]
fn list_synthetic_fixtures(store: State<'_, AssetStore>) -> Vec<FixtureDescriptor> {
    store.list_fixtures()
}

#[tauri::command]
async fn load_synthetic_fixture(
    store: State<'_, AssetStore>,
    fixture_id: String,
) -> Result<LoadedAssetResponse, PluginError> {
    let store_handle = store.inner().clone();
    tauri::async_runtime::spawn_blocking(move || store_handle.load_fixture(&fixture_id))
        .await
        .map_err(|e| PluginError::ToolError(format!("Worker join error: {e}")))?
}

#[tauri::command]
fn get_privacy_tier(privacy: State<'_, PrivacyState>) -> Result<PrivacyTier, PluginError> {
    privacy.get()
}

#[tauri::command]
fn set_privacy_tier(
    privacy: State<'_, PrivacyState>,
    tier: PrivacyTier,
) -> Result<PrivacyTier, PluginError> {
    privacy.set(tier)
}

#[tauri::command]
fn flush_caches(store: State<'_, AssetStore>) -> Result<FlushCachesReport, PluginError> {
    store.flush_all()
}

#[tauri::command]
fn get_runtime_info(
    store: State<'_, AssetStore>,
    limiter: State<'_, BioimgConcurrencyLimiter>,
    privacy: State<'_, PrivacyState>,
) -> Result<PluginRuntimeInfo, PluginError> {
    let stats = store.cache_stats()?;
    let privacy_tier = privacy.get()?;
    Ok(PluginRuntimeInfo {
        plugin_name: PLUGIN_NAME.to_string(),
        version: env!("CARGO_PKG_VERSION").to_string(),
        os: std::env::consts::OS.to_string(),
        arch: std::env::consts::ARCH.to_string(),
        bioimg_scheme: BIOIMG_SCHEME.to_string(),
        bioimg_base_url: bioimg_base_url().to_string(),
        max_concurrent_bioimg_workers: limiter.max_workers(),
        max_concurrent_bioimg_planes: limiter.max_planes(),
        max_cache_bytes: stats.max_cache_bytes,
        cached_assets: stats.cached_assets,
        cached_bytes: stats.cached_bytes,
        privacy_tier,
        ios_mobile_budget: cfg!(target_os = "ios"),
    })
}

/// Initialize the decoupled Pixelogy Tauri v2 studio plugin (`plugin:pixelogy|*`).
///
/// Manages the shared `AssetStore`, `BioimgConcurrencyLimiter`, and `PrivacyState`, and
/// registers an `osi:memory-warning` listener to flush cached tile pyramids cleanly under
/// iOS Jetsam pressure.
pub fn init<R: Runtime>() -> tauri::plugin::TauriPlugin<R> {
    tauri::plugin::Builder::new(PLUGIN_NAME)
        .setup(|app, _api| {
            let resolver = app.path();
            let mut app_roots = Vec::new();
            for candidate in [
                resolver.app_data_dir(),
                resolver.app_cache_dir(),
                resolver.app_local_data_dir(),
                resolver.app_config_dir(),
                resolver.temp_dir(),
                resolver.document_dir(),
                resolver.download_dir(),
                resolver.desktop_dir(),
                resolver.picture_dir(),
                resolver.home_dir(),
            ] {
                if let Ok(dir) = candidate {
                    app_roots.push(dir);
                }
            }
            let store = AssetStore::new().with_allowed_roots(app_roots);
            let limiter = BioimgConcurrencyLimiter::new(
                MAX_CONCURRENT_BIOIMG_WORKERS,
                MAX_CONCURRENT_BIOIMG_PLANES,
                protocol::MAX_QUEUED_BIOIMG_REQUESTS,
            );
            let data_dir = resolver
                .app_data_dir()
                .ok()
                .map(|dir| dir.join(PLUGIN_NAME));
            let privacy = PrivacyState::default().with_optional_dir(data_dir);

            let memory_warning_store = store.clone();
            app.manage(store);
            app.manage(limiter);
            app.manage(privacy);

            app.listen("osi:memory-warning", move |_event| {
                let _ = memory_warning_store.flush_all();
            });

            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            open_image_path,
            unload_asset,
            get_pyramid_levels,
            sniff_image_path,
            list_synthetic_fixtures,
            load_synthetic_fixture,
            get_privacy_tier,
            set_privacy_tier,
            flush_caches,
            get_runtime_info,
        ])
        .build()
}

/// Attach Pixelogy's asynchronous `bioimg://` custom URI scheme protocol (`WKURLSchemeHandler`
/// on iOS/iPadOS) backed by the plugin's shared managed `AssetStore` and
/// `BioimgConcurrencyLimiter`.
pub fn register_protocol<R: Runtime>(builder: tauri::Builder<R>) -> tauri::Builder<R> {
    builder.register_asynchronous_uri_scheme_protocol(BIOIMG_SCHEME, move |ctx, req, responder| {
        let Some(store_state) = ctx.app_handle().try_state::<AssetStore>() else {
            responder.respond(fallback_internal_error_response());
            return;
        };
        let Some(limiter_state) = ctx.app_handle().try_state::<BioimgConcurrencyLimiter>() else {
            responder.respond(fallback_internal_error_response());
            return;
        };

        let store_handle = store_state.inner().clone();
        let limiter_handle = limiter_state.inner().clone();

        let Some(queue_permit) = limiter_handle.try_enqueue() else {
            responder.respond(build_service_unavailable_response(&req));
            return;
        };

        tauri::async_runtime::spawn(async move {
            let _queue_permit = queue_permit;
            let is_plane = is_full_plane_request(&req);
            let _plane_permit = if is_plane {
                let Some(p) = limiter_handle.acquire_plane_async().await else {
                    responder.respond(build_service_unavailable_response(&req));
                    return;
                };
                Some(p)
            } else {
                None
            };
            let Some(_worker_permit) = limiter_handle.acquire_worker_async().await else {
                responder.respond(build_service_unavailable_response(&req));
                return;
            };
            let response = tauri::async_runtime::spawn_blocking(move || {
                handle_bioimg_request(&store_handle, &req)
            })
            .await
            .unwrap_or_else(|_| fallback_internal_error_response());
            responder.respond(response);
        });
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use http::{header, Request, StatusCode};
    use tempfile::TempDir;

    #[test]
    fn concurrency_caps_match_target_platform() {
        let limiter = BioimgConcurrencyLimiter::default();
        #[cfg(target_os = "ios")]
        {
            assert_eq!(MAX_CONCURRENT_BIOIMG_WORKERS, 3);
            assert_eq!(MAX_CONCURRENT_BIOIMG_PLANES, 1);
            assert_eq!(limiter.max_workers(), 3);
            assert_eq!(limiter.max_planes(), 1);
        }
        #[cfg(not(target_os = "ios"))]
        {
            assert_eq!(MAX_CONCURRENT_BIOIMG_WORKERS, 8);
            assert_eq!(MAX_CONCURRENT_BIOIMG_PLANES, 2);
            assert_eq!(limiter.max_workers(), 8);
            assert_eq!(limiter.max_planes(), 2);
        }
    }

    #[test]
    fn asset_store_load_fixture_and_flush_caches() {
        let store = AssetStore::new();
        let fixtures = store.list_fixtures();
        assert!(fixtures.len() >= 5);

        let loaded = store.load_fixture("western_blot_dilution_v1").unwrap();
        assert!(loaded.asset_id.starts_with("fixture-"));
        assert!(loaded.plane_url_template.contains("bioimg"));
        assert!(store.cached_bytes().unwrap() > 0);

        let levels = store.get_pyramid_levels(&loaded.asset_id).unwrap();
        assert_eq!(levels.len(), 1);
        assert_eq!(levels[0].level, 0);

        let flushed = store.flush_all().unwrap();
        assert!(flushed.evicted_assets >= 1);
        assert!(flushed.freed_bytes > 0);
        assert_eq!(store.cached_bytes().unwrap(), 0);
        assert!(store.get_asset(&loaded.asset_id).is_none());
    }

    #[test]
    fn bioimg_protocol_serves_planes_tiles_and_enforces_cors() {
        let store = AssetStore::new();
        let loaded = store.load_fixture("western_blot_dilution_v1").unwrap();

        let plane_req = Request::builder()
            .method("GET")
            .uri(format!(
                "bioimg://localhost/plane/{}?c=0&z=0&t=0",
                loaded.asset_id
            ))
            .header(header::ORIGIN, "tauri://localhost")
            .body(Vec::new())
            .unwrap();
        let plane_resp = handle_bioimg_request(&store, &plane_req);
        assert_eq!(plane_resp.status(), StatusCode::OK);
        assert_eq!(
            plane_resp
                .headers()
                .get(header::ACCESS_CONTROL_ALLOW_ORIGIN)
                .and_then(|v| v.to_str().ok()),
            Some("tauri://localhost")
        );
        assert!(plane_resp.headers().get("X-Pixelogy-Sha256").is_some());
        assert!(!plane_resp.body().is_empty());

        let tile_req = Request::builder()
            .method("GET")
            .uri(format!(
                "bioimg://localhost/tile/{}?c=0&z=0&t=0&tx=0&ty=0&size=128",
                loaded.asset_id
            ))
            .body(Vec::new())
            .unwrap();
        let tile_resp = handle_bioimg_request(&store, &tile_req);
        assert_eq!(tile_resp.status(), StatusCode::OK);
        assert_eq!(
            tile_resp
                .headers()
                .get("X-Pixelogy-Width")
                .and_then(|v| v.to_str().ok()),
            Some("128")
        );

        let bad_origin = Request::builder()
            .method("GET")
            .uri(format!(
                "bioimg://localhost/plane/{}?c=0&z=0&t=0",
                loaded.asset_id
            ))
            .header(header::ORIGIN, "https://evil.example")
            .body(Vec::new())
            .unwrap();
        let bad_resp = handle_bioimg_request(&store, &bad_origin);
        assert_eq!(bad_resp.status(), StatusCode::FORBIDDEN);
    }

    #[test]
    fn privacy_state_persists_and_enforces_monotonic_floor() {
        let dir = TempDir::new().unwrap();
        let state = PrivacyState::new(PrivacyTier::MetricsOnlyRedaction)
            .with_optional_dir(Some(dir.path().to_path_buf()));

        assert_eq!(state.get().unwrap(), PrivacyTier::MetricsOnlyRedaction);
        // Attempted downgrade below startup floor clamps to floor
        assert_eq!(
            state.set(PrivacyTier::OpenLocalDefault).unwrap(),
            PrivacyTier::MetricsOnlyRedaction
        );
        // Escalation succeeds and persists
        assert_eq!(
            state.set(PrivacyTier::AirgappedLocalOnly).unwrap(),
            PrivacyTier::AirgappedLocalOnly
        );

        let reloaded = PrivacyState::new(PrivacyTier::OpenLocalDefault)
            .with_optional_dir(Some(dir.path().to_path_buf()));
        assert_eq!(reloaded.get().unwrap(), PrivacyTier::AirgappedLocalOnly);
        // WebView IPC MUST NOT be able to downgrade a persisted AirgappedLocalOnly policy!
        assert!(matches!(
            reloaded.set(PrivacyTier::OpenLocalDefault),
            Err(PluginError::PrivacyBlocked(_))
        ));
        assert!(matches!(
            reloaded.set(PrivacyTier::MetricsOnlyRedaction),
            Err(PluginError::PrivacyBlocked(_))
        ));
        assert_eq!(reloaded.get().unwrap(), PrivacyTier::AirgappedLocalOnly);
        assert!(matches!(
            state.set(PrivacyTier::OpenLocalDefault),
            Err(PluginError::PrivacyBlocked(_))
        ));
    }

    #[test]
    fn path_validation_blocks_symlinks_traversal_and_outside_sandbox_paths() {
        let sandbox = TempDir::new().unwrap();
        let outside = TempDir::new().unwrap();
        let store = AssetStore::new();
        store
            .set_allowed_roots(vec![sandbox.path().to_path_buf()])
            .unwrap();

        let pixels = vec![100u16; 16 * 16];
        let tiff_bytes =
            pixelogy_codecs::encode_tiff_u16(16, 16, 1, &pixels, Some("sandbox test")).unwrap();
        let ok_file = sandbox.path().join("valid.tif");
        std::fs::write(&ok_file, &tiff_bytes).unwrap();
        assert!(store.load_path(&ok_file).is_ok());

        // Traversal '..' rejected
        let trav = sandbox.path().join("sub").join("..").join("valid.tif");
        assert!(matches!(
            store.validate_input_path(&trav),
            Err(PluginError::BadRequest(_))
        ));

        // Outside-sandbox regular file rejected
        let out_file = outside.path().join("outside.tif");
        std::fs::write(&out_file, &tiff_bytes).unwrap();
        assert!(matches!(
            store.validate_input_path(&out_file),
            Err(PluginError::PrivacyBlocked(_))
        ));

        #[cfg(unix)]
        {
            // Symlink inside sandbox pointing outside rejected
            let sym_leaf = sandbox.path().join("escape_link.tif");
            std::os::unix::fs::symlink(&out_file, &sym_leaf).unwrap();
            assert!(matches!(
                store.validate_input_path(&sym_leaf),
                Err(PluginError::BadRequest(_))
            ));

            // Symlinked directory inside sandbox rejected
            let sym_dir = sandbox.path().join("escape_dir");
            std::os::unix::fs::symlink(outside.path(), &sym_dir).unwrap();
            assert!(matches!(
                store.validate_input_path(&sym_dir.join("outside.tif")),
                Err(PluginError::BadRequest(_))
            ));
        }
    }

    #[tokio::test]
    async fn ios_like_limiter_caps_plane_and_worker_concurrency() {
        let limiter = BioimgConcurrencyLimiter::new(3, 1, 4);
        let p1 = limiter.try_enqueue().unwrap();
        let p2 = limiter.try_enqueue().unwrap();
        let p3 = limiter.try_enqueue().unwrap();
        let p4 = limiter.try_enqueue().unwrap();
        assert!(limiter.try_enqueue().is_none());
        assert_eq!(limiter.queued_count(), 4);

        let _plane = limiter.acquire_plane_async().await.unwrap();
        let _w1 = limiter.acquire_worker_async().await.unwrap();
        let _w2 = limiter.acquire_worker_async().await.unwrap();
        assert_eq!(limiter.active_count(), 2);

        drop((p1, p2, p3, p4));
        assert_eq!(limiter.queued_count(), 0);
    }
}
