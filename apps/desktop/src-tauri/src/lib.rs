#![forbid(unsafe_code)]

pub mod bridge;
pub mod error;
pub mod models;
pub mod protocol;
pub mod state;

use crate::bridge::{
    default_export_dialog_dir, default_pixelogy_dir, register_desktop_runtime_managed_with_privacy,
    PrivacyState, DEFAULT_BRIDGE_PORT,
};
use crate::protocol::{
    build_service_unavailable_response, fallback_internal_error_response, handle_bioimg_request,
    is_full_plane_request, BioimgConcurrencyLimiter, BIOIMG_SCHEME,
};
use crate::state::AssetStore;
use std::path::PathBuf;
use std::sync::Mutex;
use tauri::menu::{MenuBuilder, MenuItemBuilder, PredefinedMenuItem, SubmenuBuilder};
use tauri::Emitter;

#[derive(Default)]
pub struct LastExportDir(Mutex<Option<PathBuf>>);

impl LastExportDir {
    pub fn get(&self) -> Option<PathBuf> {
        self.0
            .lock()
            .ok()
            .and_then(|guard| guard.clone())
            .filter(|p| p.is_dir())
            .or_else(default_export_dialog_dir)
    }

    pub fn set(&self, dir: PathBuf) {
        if let Ok(mut guard) = self.0.lock() {
            *guard = Some(dir);
        }
    }
}

pub mod commands {
    use crate::bridge::{
        default_pixelogy_dir, detect_external_tools_for_tier, ensure_mcp_token,
        run_personal_ai_cli_with_policy_streaming, sanitize_export_filename,
        validate_export_base64_len, write_export_bytes_to_picked_path, DesktopRuntimeInfo,
        ExternalToolsReport, PersonalAiCliRequest, PersonalAiCliResponse, PersonalAiStreamEvent,
        PrivacyState, PrivacyTier, SaveExportResponse,
    };
    use crate::error::DesktopError;
    use crate::models::{
        default_models_dir, default_runtimes_dir, encode_sam2_plane_in,
        import_bioimageio_package_in, inspect_spatial_omics_in, install_catalog_model_in,
        install_onnx_model_from_file_in, install_onnx_model_from_url_in, install_ort_runtime_in,
        list_installed_onnx_models_in, list_onnx_runtimes_in, open_pixelogy_study_in,
        predict_sam2_prompt_in, query_spatial_omics_gene_in, remove_onnx_model_in,
        run_onnx_3d_volume_in, run_onnx_segmentation_in, save_pixelogy_study_in,
        BioImageIoImportResponse, DownloadCancelRegistry, InstalledOnnxModel, Onnx3dVolumeResponse,
        OnnxDownloadProgressEvent, OnnxRuntimeDescriptor, OnnxSegmentationRequest,
        OnnxSegmentationResponse, OpenStudyResponse, OrtRuntimeInstallResponse, Sam2EncodeReply,
        ONNX_DOWNLOAD_PROGRESS_EVENT,
    };
    use crate::state::{AssetStore, LoadedAssetResponse};
    use crate::LastExportDir;
    use pixelogy_codecs::pyramid::PyramidLevelInfo;
    use pixelogy_codecs::spatial_omics::SpatialGeneVector;
    use pixelogy_codecs::types::SniffResult;
    use pixelogy_engine::fixtures::FixtureDescriptor;
    use pixelogy_engine::onnx::{
        OnnxModelManifest, Sam2MaskResult, Sam2PromptBox, Sam2PromptPoint,
    };
    use pixelogy_engine::study::StudyManifest;
    use pixelogy_ort::OrtSessionPool;
    use serde::Serialize;
    use std::io::Read;
    use std::path::PathBuf;
    use std::process::{Command, Stdio};
    use std::sync::Arc;
    use tauri::State;

    pub const OPENSCIENCEINFRA_UPDATES_URL: &str =
        "https://openscienceinfra.com/api/updates/pixelogy";
    pub const GITHUB_LATEST_RELEASE_URL: &str =
        "https://api.github.com/repos/jameshyojaelee/Pixelogy/releases/latest";
    pub const MAX_RELEASE_METADATA_BYTES: usize = 262_144;

    #[derive(Debug, Clone, Serialize, PartialEq, Eq)]
    pub struct DesktopReleasePayload {
        pub tag_name: String,
        pub html_url: Option<String>,
        pub published_at: Option<String>,
        pub body: Option<String>,
    }

    pub(crate) fn build_osi_update_check_url(current_version: &str) -> String {
        let os = if cfg!(target_os = "macos") {
            "macos"
        } else if cfg!(target_os = "windows") {
            "windows"
        } else {
            "linux"
        };
        let arch = if cfg!(target_arch = "aarch64") {
            "arm64"
        } else if cfg!(target_arch = "x86_64") {
            "x64"
        } else {
            "unknown"
        };
        format!(
            "{OPENSCIENCEINFRA_UPDATES_URL}?v={}&os={os}&arch={arch}",
            current_version.trim()
        )
    }

    pub(crate) fn enforce_update_check_privacy(tier: PrivacyTier) -> Result<(), DesktopError> {
        if tier == PrivacyTier::AirgappedLocalOnly {
            return Err(DesktopError::ToolError(
                "Blocked by Air-Gapped mode: outbound release checks are disabled.".to_string(),
            ));
        }
        Ok(())
    }

    pub(crate) fn parse_release_payload_bytes(bytes: &[u8]) -> Option<DesktopReleasePayload> {
        let json = serde_json::from_slice::<serde_json::Value>(bytes).ok()?;
        if json.get("draft").and_then(|v| v.as_bool()).unwrap_or(false)
            || json
                .get("prerelease")
                .and_then(|v| v.as_bool())
                .unwrap_or(false)
        {
            return None;
        }
        let tag_name = json
            .get("tag_name")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())?
            .to_string();
        let html_url = json
            .get("html_url")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);
        let published_at = json
            .get("published_at")
            .and_then(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);
        let body = json
            .get("body")
            .and_then(|v| v.as_str())
            .map(|s| s.chars().take(600).collect::<String>());
        Some(DesktopReleasePayload {
            tag_name,
            html_url,
            published_at,
            body,
        })
    }

    pub(crate) fn build_release_curl_args(user_agent: &str, endpoint: &str) -> Vec<String> {
        vec![
            "-fsSL".to_string(),
            "--proto".to_string(),
            "=https".to_string(),
            "--proto-redir".to_string(),
            "=https".to_string(),
            "--max-redirs".to_string(),
            "3".to_string(),
            "--max-filesize".to_string(),
            MAX_RELEASE_METADATA_BYTES.to_string(),
            "--max-time".to_string(),
            "5".to_string(),
            "-H".to_string(),
            "Accept: application/vnd.github+json".to_string(),
            "-H".to_string(),
            format!("User-Agent: {user_agent}"),
            endpoint.to_string(),
        ]
    }

    pub(crate) fn read_bounded_release_bytes<R: Read>(reader: R) -> Option<Vec<u8>> {
        let mut buf = Vec::new();
        reader
            .take((MAX_RELEASE_METADATA_BYTES as u64).saturating_add(1))
            .read_to_end(&mut buf)
            .ok()?;
        if buf.len() > MAX_RELEASE_METADATA_BYTES {
            return None;
        }
        Some(buf)
    }

    #[tauri::command]
    pub async fn check_latest_release(
        privacy: State<'_, PrivacyState>,
    ) -> Result<DesktopReleasePayload, DesktopError> {
        let live_tier = privacy.get()?;
        enforce_update_check_privacy(live_tier)?;

        tauri::async_runtime::spawn_blocking(move || {
            let current_version = env!("CARGO_PKG_VERSION");
            let user_agent = format!("Pixelogy/{current_version}");
            let osi_url = build_osi_update_check_url(current_version);

            let fetch_release = |endpoint: &str| -> Option<DesktopReleasePayload> {
                let mut cmd = Command::new("curl");
                cmd.args(build_release_curl_args(&user_agent, endpoint))
                    .stdout(Stdio::piped())
                    .stderr(Stdio::null());
                #[cfg(target_os = "windows")]
                {
                    use std::os::windows::process::CommandExt;
                    cmd.creation_flags(0x0800_0000);
                }
                let mut child = cmd.spawn().ok()?;
                let stdout_pipe = child.stdout.take()?;
                let bytes = match read_bounded_release_bytes(stdout_pipe) {
                    Some(b) => b,
                    None => {
                        let _ = child.kill();
                        let _ = child.wait();
                        return None;
                    }
                };
                let status = child.wait().ok()?;
                if !status.success() {
                    return None;
                }
                parse_release_payload_bytes(&bytes)
            };

            fetch_release(&osi_url)
                .or_else(|| fetch_release(GITHUB_LATEST_RELEASE_URL))
                .ok_or_else(|| {
                    DesktopError::ToolError("Unable to fetch latest release metadata.".to_string())
                })
        })
        .await
        .map_err(|e| DesktopError::ToolError(format!("Release check join error: {e}")))?
    }

    #[derive(Debug, Clone, Serialize)]
    #[serde(rename_all = "camelCase")]
    pub struct SignedUpdateProgress {
        pub phase: &'static str,
        pub downloaded_bytes: u64,
        pub total_bytes: Option<u64>,
    }

    /// 1-click Ed25519-signed in-app updater via `tauri-plugin-updater` + `tauri-plugin-process`.
    /// Strictly gated by Privacy Shield (`AirgappedLocalOnly` blocks before any socket opens).
    /// Returns `NO_SIGNED_MANIFEST:` on 404 so the UI falls back cleanly to browser download.
    #[tauri::command]
    pub async fn install_signed_update(
        app: tauri::AppHandle,
        privacy: State<'_, PrivacyState>,
    ) -> Result<(), DesktopError> {
        use std::sync::atomic::{AtomicU64, Ordering};
        use tauri::Emitter;
        use tauri_plugin_updater::UpdaterExt;

        let live_tier = privacy.get()?;
        enforce_update_check_privacy(live_tier)?;

        let updater = app
            .updater()
            .map_err(|e| DesktopError::ToolError(format!("Updater unavailable: {e}")))?;
        let maybe_update = updater.check().await.map_err(|e| {
            let msg = e.to_string();
            let lower = msg.to_ascii_lowercase();
            if lower.contains("404")
                || lower.contains("not found")
                || lower.contains("could not fetch a valid release json")
            {
                DesktopError::ToolError(format!("NO_SIGNED_MANIFEST: {msg}"))
            } else {
                DesktopError::ToolError(format!("Signed update check failed: {msg}"))
            }
        })?;
        let Some(update) = maybe_update else {
            return Err(DesktopError::ToolError(
                "UP_TO_DATE: Already running the latest signed release.".to_string(),
            ));
        };

        let _ = app.emit(
            "pixelogy:update-progress",
            SignedUpdateProgress {
                phase: "started",
                downloaded_bytes: 0,
                total_bytes: None,
            },
        );
        let downloaded = AtomicU64::new(0);
        let app_chunk = app.clone();
        let app_finish = app.clone();
        update
            .download_and_install(
                move |chunk_len, content_len| {
                    let total_so_far = downloaded.fetch_add(chunk_len as u64, Ordering::Relaxed)
                        + chunk_len as u64;
                    let _ = app_chunk.emit(
                        "pixelogy:update-progress",
                        SignedUpdateProgress {
                            phase: "progress",
                            downloaded_bytes: total_so_far,
                            total_bytes: content_len,
                        },
                    );
                },
                move || {
                    let _ = app_finish.emit(
                        "pixelogy:update-progress",
                        SignedUpdateProgress {
                            phase: "finished",
                            downloaded_bytes: 0,
                            total_bytes: None,
                        },
                    );
                },
            )
            .await
            .map_err(|e| DesktopError::ToolError(format!("Signed update install failed: {e}")))?;

        app.restart();
    }

    #[tauri::command]
    pub async fn open_image_path(
        store: State<'_, AssetStore>,
        path: String,
    ) -> Result<LoadedAssetResponse, DesktopError> {
        let store_handle = store.inner().clone();
        let path_buf = PathBuf::from(path);
        tauri::async_runtime::spawn_blocking(move || store_handle.load_path(&path_buf))
            .await
            .map_err(|e| DesktopError::ToolError(format!("Worker join error: {e}")))?
    }

    #[tauri::command]
    pub fn unload_asset(
        store: State<'_, AssetStore>,
        asset_id: String,
    ) -> Result<bool, DesktopError> {
        store.unload_asset(&asset_id)
    }

    #[tauri::command]
    pub async fn get_pyramid_levels(
        store: State<'_, AssetStore>,
        asset_id: String,
    ) -> Result<Vec<PyramidLevelInfo>, DesktopError> {
        let store_handle = store.inner().clone();
        tauri::async_runtime::spawn_blocking(move || store_handle.get_pyramid_levels(&asset_id))
            .await
            .map_err(|e| DesktopError::ToolError(format!("Worker join error: {e}")))?
    }

    #[tauri::command]
    pub async fn sniff_image_path(path: String) -> Result<SniffResult, DesktopError> {
        let path_buf = PathBuf::from(path);
        tauri::async_runtime::spawn_blocking(move || {
            crate::state::validate_safe_image_input_path(&path_buf)?;
            pixelogy_codecs::sniff_path(&path_buf).map_err(DesktopError::from)
        })
        .await
        .map_err(|e| DesktopError::ToolError(format!("Worker join error: {e}")))?
    }

    #[tauri::command]
    pub fn list_synthetic_fixtures(store: State<'_, AssetStore>) -> Vec<FixtureDescriptor> {
        store.list_fixtures()
    }

    #[tauri::command]
    pub async fn load_synthetic_fixture(
        store: State<'_, AssetStore>,
        fixture_id: String,
    ) -> Result<LoadedAssetResponse, DesktopError> {
        let store_handle = store.inner().clone();
        tauri::async_runtime::spawn_blocking(move || store_handle.load_fixture(&fixture_id))
            .await
            .map_err(|e| DesktopError::ToolError(format!("Worker join error: {e}")))?
    }

    #[tauri::command]
    pub async fn detect_external_tools(
        privacy: State<'_, PrivacyState>,
    ) -> Result<ExternalToolsReport, DesktopError> {
        let live_tier = privacy.get()?;
        tauri::async_runtime::spawn_blocking(move || detect_external_tools_for_tier(live_tier))
            .await
            .map_err(|e| DesktopError::ToolError(format!("Worker join error: {e}")))
    }

    #[tauri::command]
    pub fn get_privacy_tier(privacy: State<'_, PrivacyState>) -> Result<PrivacyTier, DesktopError> {
        privacy.get()
    }

    #[tauri::command]
    pub fn set_privacy_tier(
        privacy: State<'_, PrivacyState>,
        tier: PrivacyTier,
    ) -> Result<PrivacyTier, DesktopError> {
        privacy.set(tier)
    }

    #[tauri::command]
    pub async fn run_personal_ai_cli(
        window: tauri::WebviewWindow,
        privacy: State<'_, PrivacyState>,
        request: PersonalAiCliRequest,
        request_id: Option<String>,
    ) -> Result<PersonalAiCliResponse, DesktopError> {
        use std::sync::Arc;
        use tauri::Emitter as _;
        let server_tier = privacy.get()?;
        let audit_dir = default_pixelogy_dir()?;
        let stream_window = window.clone();
        let on_event: Arc<dyn Fn(PersonalAiStreamEvent) + Send + Sync> = Arc::new(move |ev| {
            let _ = stream_window.emit("pixelogy://ai-stream", ev);
        });
        tauri::async_runtime::spawn_blocking(move || {
            run_personal_ai_cli_with_policy_streaming(
                &request,
                server_tier,
                Some(&audit_dir),
                request_id.as_deref(),
                Some(on_event),
            )
        })
        .await
        .map_err(|e| DesktopError::ToolError(format!("Worker join error: {e}")))?
    }

    #[tauri::command]
    pub fn get_desktop_runtime_info(runtime: State<'_, DesktopRuntimeInfo>) -> DesktopRuntimeInfo {
        runtime.inner().clone()
    }

    #[tauri::command]
    pub fn get_local_mcp_token() -> Result<String, DesktopError> {
        let dir = default_pixelogy_dir()?;
        let (_path, token) = ensure_mcp_token(&dir)?;
        Ok(token)
    }

    fn export_dialog_filter(filename: &str) -> Option<(&'static str, &'static [&'static str])> {
        let lower = filename.to_ascii_lowercase();
        if lower.ends_with(".svg") {
            Some(("Scalable Vector Graphics", &["svg"]))
        } else if lower.ends_with(".png") {
            Some(("PNG Image", &["png"]))
        } else if lower.ends_with(".tif") || lower.ends_with(".tiff") {
            Some(("TIFF Image", &["tif", "tiff"]))
        } else if lower.ends_with(".pdf") {
            Some(("PDF Document", &["pdf"]))
        } else if lower.ends_with(".tsv") {
            Some(("Tab-Separated Values", &["tsv"]))
        } else if lower.ends_with(".csv") {
            Some(("Comma-Separated Values", &["csv"]))
        } else if lower.ends_with(".json") {
            Some(("JSON File", &["json"]))
        } else if lower.ends_with(".py") {
            Some(("Python Script", &["py"]))
        } else if lower.ends_with(".ijm") {
            Some(("ImageJ Macro", &["ijm"]))
        } else if lower.ends_with(".fcs") {
            Some(("Flow Cytometry Standard", &["fcs"]))
        } else if lower.ends_with(".pzfx") {
            Some(("GraphPad Prism XML", &["pzfx"]))
        } else if lower.ends_with(".md") {
            Some(("Markdown Document", &["md"]))
        } else {
            None
        }
    }

    #[tauri::command]
    pub async fn save_export_file(
        window: tauri::WebviewWindow,
        last_dir: State<'_, LastExportDir>,
        suggested_name: String,
        bytes_base64: String,
    ) -> Result<Option<SaveExportResponse>, DesktopError> {
        // Validate encoded payload length BEFORE opening any native OS Save As dialog or decoding.
        validate_export_base64_len(&bytes_base64)?;

        let safe_name = sanitize_export_filename(&suggested_name);
        let mut dialog = rfd::AsyncFileDialog::new()
            .set_parent(&window)
            .set_file_name(&safe_name);
        if let Some(dir) = last_dir.get() {
            dialog = dialog.set_directory(dir);
        }
        if let Some((label, exts)) = export_dialog_filter(&safe_name) {
            dialog = dialog.add_filter(label, exts);
        }

        let Some(handle) = dialog.save_file().await else {
            return Ok(None);
        };
        let target = handle.path().to_path_buf();
        let parent = target.parent().map(PathBuf::from);
        let res = tauri::async_runtime::spawn_blocking(move || {
            write_export_bytes_to_picked_path(&target, &bytes_base64)
        })
        .await
        .map_err(|e| DesktopError::ToolError(format!("Worker join error: {e}")))??;
        if let Some(dir) = parent {
            last_dir.set(dir);
        }
        Ok(Some(res))
    }

    #[tauri::command]
    pub async fn list_installed_onnx_models() -> Result<Vec<InstalledOnnxModel>, DesktopError> {
        let models_dir = default_models_dir()?;
        tauri::async_runtime::spawn_blocking(move || list_installed_onnx_models_in(&models_dir))
            .await
            .map_err(|e| DesktopError::ToolError(format!("Worker join error: {e}")))?
    }

    #[tauri::command]
    pub async fn list_onnx_runtimes() -> Result<Vec<OnnxRuntimeDescriptor>, DesktopError> {
        let runtimes_dir = default_runtimes_dir()?;
        tauri::async_runtime::spawn_blocking(move || list_onnx_runtimes_in(&runtimes_dir))
            .await
            .map_err(|e| DesktopError::ToolError(format!("Worker join error: {e}")))?
    }

    #[tauri::command]
    pub async fn install_onnx_model_from_file(
        source_path: String,
        manifest: OnnxModelManifest,
    ) -> Result<InstalledOnnxModel, DesktopError> {
        let models_dir = default_models_dir()?;
        let src = PathBuf::from(source_path);
        tauri::async_runtime::spawn_blocking(move || {
            install_onnx_model_from_file_in(&models_dir, &src, &manifest)
        })
        .await
        .map_err(|e| DesktopError::ToolError(format!("Worker join error: {e}")))?
    }

    #[tauri::command]
    pub async fn install_onnx_model_from_url(
        privacy: State<'_, PrivacyState>,
        url: String,
        manifest: OnnxModelManifest,
    ) -> Result<InstalledOnnxModel, DesktopError> {
        let server_tier = privacy.get()?;
        let models_dir = default_models_dir()?;
        tauri::async_runtime::spawn_blocking(move || {
            install_onnx_model_from_url_in(&models_dir, &url, &manifest, server_tier)
        })
        .await
        .map_err(|e| DesktopError::ToolError(format!("Worker join error: {e}")))?
    }

    #[tauri::command]
    pub async fn remove_onnx_model(model_id: String) -> Result<bool, DesktopError> {
        let models_dir = default_models_dir()?;
        tauri::async_runtime::spawn_blocking(move || remove_onnx_model_in(&models_dir, &model_id))
            .await
            .map_err(|e| DesktopError::ToolError(format!("Worker join error: {e}")))?
    }

    pub(crate) fn sanitize_guide_chapter(raw: Option<&str>) -> Option<String> {
        let trimmed = raw?.trim().trim_start_matches('#');
        if trimmed.is_empty() || trimmed.len() > 48 {
            return None;
        }
        if trimmed
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
        {
            Some(trimmed.to_string())
        } else {
            None
        }
    }

    #[tauri::command]
    pub fn open_guide_window(
        app: tauri::AppHandle,
        chapter: Option<String>,
    ) -> Result<(), DesktopError> {
        use tauri::Manager;
        let safe_chapter = sanitize_guide_chapter(chapter.as_deref());
        let rel_path = match &safe_chapter {
            Some(ch) => format!("guide/index.html#{ch}"),
            None => "guide/index.html".to_string(),
        };
        if let Some(existing) = app.get_webview_window("guide") {
            let _ = existing.unminimize();
            let _ = existing.show();
            let _ = existing.set_focus();
            if let Some(ch) = safe_chapter {
                let _ = existing.eval(format!("window.location.hash = '#{ch}';"));
            }
            return Ok(());
        }
        tauri::WebviewWindowBuilder::new(&app, "guide", tauri::WebviewUrl::App(rel_path.into()))
            .title("Pixelogy Guide Book")
            .inner_size(1280.0, 860.0)
            .min_inner_size(900.0, 640.0)
            .center()
            .build()
            .map_err(|e| DesktopError::ToolError(format!("Failed to open guide window: {e}")))?;
        Ok(())
    }

    #[tauri::command]
    pub async fn run_onnx_segmentation(
        request: OnnxSegmentationRequest,
    ) -> Result<OnnxSegmentationResponse, DesktopError> {
        let models_dir = default_models_dir()?;
        tauri::async_runtime::spawn_blocking(move || {
            run_onnx_segmentation_in(&models_dir, &request)
        })
        .await
        .map_err(|e| DesktopError::ToolError(format!("Worker join error: {e}")))?
    }

    #[tauri::command]
    pub async fn install_catalog_model(
        app: tauri::AppHandle,
        privacy: State<'_, PrivacyState>,
        cancels: State<'_, DownloadCancelRegistry>,
        model_id: String,
        url: String,
        expected_sha256: String,
        manifest_json: String,
    ) -> Result<InstalledOnnxModel, DesktopError> {
        use tauri::Emitter as _;
        let server_tier = privacy.get()?;
        let models_dir = default_models_dir()?;
        let cancel_reg = cancels.inner().clone();
        let cancel_flag = cancel_reg.register(&model_id);
        let download_key = model_id.clone();
        let app_handle = app.clone();
        let on_progress: Arc<dyn Fn(OnnxDownloadProgressEvent) + Send + Sync> =
            Arc::new(move |ev| {
                let _ = app_handle.emit(ONNX_DOWNLOAD_PROGRESS_EVENT, ev);
            });
        let res = tauri::async_runtime::spawn_blocking(move || {
            install_catalog_model_in(
                &models_dir,
                &model_id,
                &url,
                &expected_sha256,
                &manifest_json,
                server_tier,
                Some(on_progress.as_ref()),
                Some(cancel_flag.as_ref()),
            )
        })
        .await
        .map_err(|e| DesktopError::ToolError(format!("Worker join error: {e}")))?;
        cancel_reg.finish(&download_key);
        res
    }

    #[tauri::command]
    pub async fn remove_installed_model(model_id: String) -> Result<bool, DesktopError> {
        let models_dir = default_models_dir()?;
        tauri::async_runtime::spawn_blocking(move || remove_onnx_model_in(&models_dir, &model_id))
            .await
            .map_err(|e| DesktopError::ToolError(format!("Worker join error: {e}")))?
    }

    #[tauri::command]
    pub fn cancel_onnx_download(
        cancels: State<'_, DownloadCancelRegistry>,
        download_id: String,
    ) -> bool {
        cancels.cancel(&download_id)
    }

    #[tauri::command]
    pub async fn install_ort_runtime(
        app: tauri::AppHandle,
        privacy: State<'_, PrivacyState>,
        cancels: State<'_, DownloadCancelRegistry>,
        url: String,
        expected_sha256: String,
    ) -> Result<OrtRuntimeInstallResponse, DesktopError> {
        use tauri::Emitter as _;
        let server_tier = privacy.get()?;
        let runtimes_dir = default_runtimes_dir()?;
        let cancel_reg = cancels.inner().clone();
        let cancel_flag = cancel_reg.register("ort-runtime");
        let app_handle = app.clone();
        let on_progress: Arc<dyn Fn(OnnxDownloadProgressEvent) + Send + Sync> =
            Arc::new(move |ev| {
                let _ = app_handle.emit(ONNX_DOWNLOAD_PROGRESS_EVENT, ev);
            });
        let res = tauri::async_runtime::spawn_blocking(move || {
            install_ort_runtime_in(
                &runtimes_dir,
                &url,
                &expected_sha256,
                server_tier,
                Some(on_progress.as_ref()),
                Some(cancel_flag.as_ref()),
            )
        })
        .await
        .map_err(|e| DesktopError::ToolError(format!("Worker join error: {e}")))?;
        cancel_reg.finish("ort-runtime");
        res
    }

    #[tauri::command]
    pub async fn encode_sam2_plane(
        pool: State<'_, Arc<OrtSessionPool>>,
        model_id: String,
        plane_f32: Vec<f32>,
        height: usize,
        width: usize,
    ) -> Result<Sam2EncodeReply, DesktopError> {
        let models_dir = default_models_dir()?;
        let pool_ref = pool.inner().clone();
        tauri::async_runtime::spawn_blocking(move || {
            encode_sam2_plane_in(&models_dir, &pool_ref, &model_id, &plane_f32, height, width)
        })
        .await
        .map_err(|e| DesktopError::ToolError(format!("Worker join error: {e}")))?
    }

    #[tauri::command]
    #[allow(clippy::too_many_arguments)]
    pub async fn predict_sam2_prompt(
        pool: State<'_, Arc<OrtSessionPool>>,
        model_id: String,
        embedding_handle: String,
        points: Vec<Sam2PromptPoint>,
        box_prompt: Option<Sam2PromptBox>,
        target_height: usize,
        target_width: usize,
    ) -> Result<Sam2MaskResult, DesktopError> {
        let models_dir = default_models_dir()?;
        let pool_ref = pool.inner().clone();
        tauri::async_runtime::spawn_blocking(move || {
            predict_sam2_prompt_in(
                &models_dir,
                &pool_ref,
                &model_id,
                &embedding_handle,
                points,
                box_prompt,
                target_height,
                target_width,
            )
        })
        .await
        .map_err(|e| DesktopError::ToolError(format!("Worker join error: {e}")))?
    }

    #[tauri::command]
    #[allow(clippy::too_many_arguments)]
    pub async fn run_onnx_3d_volume(
        pool: State<'_, Arc<OrtSessionPool>>,
        model_id: String,
        task: String,
        volume_f32: Vec<f32>,
        depth: usize,
        height: usize,
        width: usize,
        voxel_size_um: [f64; 3],
        params_json: Option<String>,
    ) -> Result<Onnx3dVolumeResponse, DesktopError> {
        let models_dir = default_models_dir()?;
        let pool_ref = pool.inner().clone();
        tauri::async_runtime::spawn_blocking(move || {
            run_onnx_3d_volume_in(
                &models_dir,
                &pool_ref,
                &model_id,
                &task,
                &volume_f32,
                depth,
                height,
                width,
                voxel_size_um,
                params_json.as_deref(),
            )
        })
        .await
        .map_err(|e| DesktopError::ToolError(format!("Worker join error: {e}")))?
    }

    #[tauri::command]
    pub async fn import_bioimageio_package(
        path: String,
        allow_research_only: bool,
    ) -> Result<BioImageIoImportResponse, DesktopError> {
        let models_dir = default_models_dir()?;
        let path_buf = PathBuf::from(path);
        tauri::async_runtime::spawn_blocking(move || {
            import_bioimageio_package_in(&models_dir, &path_buf, allow_research_only)
        })
        .await
        .map_err(|e| DesktopError::ToolError(format!("Worker join error: {e}")))?
    }

    #[tauri::command]
    pub async fn save_pixelogy_study(
        dir_path: String,
        study_payload_json: String,
    ) -> Result<StudyManifest, DesktopError> {
        let dir = PathBuf::from(dir_path);
        tauri::async_runtime::spawn_blocking(move || {
            save_pixelogy_study_in(&dir, &study_payload_json)
        })
        .await
        .map_err(|e| DesktopError::ToolError(format!("Worker join error: {e}")))?
    }

    #[tauri::command]
    pub async fn open_pixelogy_study(dir_path: String) -> Result<OpenStudyResponse, DesktopError> {
        let dir = PathBuf::from(dir_path);
        tauri::async_runtime::spawn_blocking(move || open_pixelogy_study_in(&dir))
            .await
            .map_err(|e| DesktopError::ToolError(format!("Worker join error: {e}")))?
    }

    #[tauri::command]
    pub async fn inspect_spatial_omics(path: String) -> Result<serde_json::Value, DesktopError> {
        let path_buf = PathBuf::from(path);
        tauri::async_runtime::spawn_blocking(move || inspect_spatial_omics_in(&path_buf))
            .await
            .map_err(|e| DesktopError::ToolError(format!("Worker join error: {e}")))?
    }

    #[tauri::command]
    pub async fn query_spatial_omics_gene(
        path: String,
        gene: String,
        layer: Option<String>,
    ) -> Result<SpatialGeneVector, DesktopError> {
        let path_buf = PathBuf::from(path);
        tauri::async_runtime::spawn_blocking(move || {
            query_spatial_omics_gene_in(&path_buf, &gene, layer.as_deref())
        })
        .await
        .map_err(|e| DesktopError::ToolError(format!("Worker join error: {e}")))?
    }

    // -----------------------------------------------------------------------
    // Wave Alpha / v0.4 Desktop IPC Commands (zero breaking changes to v0.3)
    // -----------------------------------------------------------------------

    #[derive(Debug, Clone, serde::Deserialize)]
    #[serde(rename_all = "camelCase")]
    pub struct V4OmeZarrRegionRequest {
        pub store_path: String,
        pub level: usize,
        pub t: usize,
        pub c: usize,
        pub z0: usize,
        pub z1: usize,
        pub y0: usize,
        pub y1: usize,
        pub x0: usize,
        pub x1: usize,
    }

    fn v4_parse_opt_default<T>(raw: Option<&str>) -> Result<T, DesktopError>
    where
        T: serde::de::DeserializeOwned + Default,
    {
        match raw {
            Some(s) if !s.trim().is_empty() => Ok(serde_json::from_str(s)?),
            _ => Ok(T::default()),
        }
    }

    #[tauri::command]
    pub async fn v4_fit_predict_fewshot(
        payload_json: String,
    ) -> Result<serde_json::Value, DesktopError> {
        tauri::async_runtime::spawn_blocking(move || -> Result<serde_json::Value, DesktopError> {
            #[derive(serde::Deserialize)]
            struct Req {
                channels: usize,
                height: usize,
                width: usize,
                pixels_chw: Vec<f32>,
                labels: Vec<u32>,
                #[serde(default)]
                edited_roi_mask: Option<Vec<u8>>,
                #[serde(default)]
                feature_config: pixelogy_engine::fewshot_adapt::LightweightFeatureConfig,
                #[serde(default)]
                fit_config: pixelogy_engine::fewshot_adapt::FewShotFitConfig,
                #[serde(default)]
                predict_config: pixelogy_engine::fewshot_adapt::FewShotPredictConfig,
            }
            let req: Req = serde_json::from_str(&payload_json)?;
            let features = pixelogy_engine::fewshot_adapt::extract_lightweight_multiscale_features(
                req.channels,
                req.height,
                req.width,
                &req.pixels_chw,
                &req.feature_config,
            )?;
            let adapter = pixelogy_engine::fewshot_adapt::fit_fewshot_adapter(
                &features,
                &req.labels,
                req.height,
                req.width,
                req.edited_roi_mask.as_deref(),
                &req.fit_config,
            )?;
            let prediction = pixelogy_engine::fewshot_adapt::predict_fewshot_adapter(
                &adapter,
                &features,
                &req.predict_config,
            )?;
            Ok(serde_json::json!({
                "adapter_artifact": adapter.artifact,
                "prediction": prediction,
            }))
        })
        .await
        .map_err(|e| DesktopError::ToolError(format!("Worker join error: {e}")))?
    }

    #[tauri::command]
    pub async fn v4_build_triage_queue(
        payload_json: String,
    ) -> Result<serde_json::Value, DesktopError> {
        tauri::async_runtime::spawn_blocking(move || -> Result<serde_json::Value, DesktopError> {
            #[derive(serde::Deserialize)]
            struct Req {
                width: usize,
                height: usize,
                primary_labels: Vec<u32>,
                #[serde(default)]
                tta_views: Vec<Vec<u32>>,
                #[serde(default)]
                prob_map: Option<Vec<f32>>,
                #[serde(default)]
                config: pixelogy_engine::uncertainty::TriageConfig,
            }
            let req: Req = serde_json::from_str(&payload_json)?;
            let slices: Vec<&[u32]> = req.tta_views.iter().map(Vec::as_slice).collect();
            let res = pixelogy_engine::uncertainty::build_triage_queue(
                &req.primary_labels,
                &slices,
                req.prob_map.as_deref(),
                req.width,
                req.height,
                &req.config,
            )?;
            Ok(serde_json::to_value(&res)?)
        })
        .await
        .map_err(|e| DesktopError::ToolError(format!("Worker join error: {e}")))?
    }

    #[tauri::command]
    pub async fn v4_plan_tiled_grid(
        volume_shape_zyx: [usize; 3],
        config_json: Option<String>,
    ) -> Result<serde_json::Value, DesktopError> {
        tauri::async_runtime::spawn_blocking(move || -> Result<serde_json::Value, DesktopError> {
            let cfg: pixelogy_engine::tiled_executor::HaloTileConfig =
                v4_parse_opt_default(config_json.as_deref())?;
            let plan =
                pixelogy_engine::tiled_executor::TileGridPlan::plan(volume_shape_zyx, cfg)?;
            Ok(serde_json::json!({
                "volume_shape_zyx": plan.volume_shape_zyx(),
                "grid_shape_zyx": plan.grid_shape_zyx(),
                "tile_count": plan.num_tiles(),
                "estimated_single_tile_bytes": plan.estimated_single_tile_bytes(),
                "tiles": plan.tiles(),
            }))
        })
        .await
        .map_err(|e| DesktopError::ToolError(format!("Worker join error: {e}")))?
    }

    #[tauri::command]
    pub async fn v4_validate_dag_recipe(
        recipe_json: String,
    ) -> Result<serde_json::Value, DesktopError> {
        tauri::async_runtime::spawn_blocking(move || -> Result<serde_json::Value, DesktopError> {
            let recipe: pixelogy_engine::dag_runner::PipelineRecipeV1 =
                serde_json::from_str(&recipe_json)?;
            let validation = recipe.validate(None)?;
            let sha256 = recipe.compute_recipe_sha256()?;
            Ok(serde_json::json!({
                "recipe_name": recipe.name,
                "schema_version": recipe.schema_version,
                "recipe_sha256": sha256,
                "validation": validation,
            }))
        })
        .await
        .map_err(|e| DesktopError::ToolError(format!("Worker join error: {e}")))?
    }

    #[tauri::command]
    pub async fn v4_export_dag_workflow(
        recipe_json: String,
        target: String,
        config_json: Option<String>,
    ) -> Result<serde_json::Value, DesktopError> {
        tauri::async_runtime::spawn_blocking(move || -> Result<serde_json::Value, DesktopError> {
            let recipe: pixelogy_engine::dag_runner::PipelineRecipeV1 =
                serde_json::from_str(&recipe_json)?;
            let script = match target.trim().to_ascii_lowercase().as_str() {
                "slurm" => {
                    let cfg: pixelogy_engine::dag_runner::SlurmExportConfig =
                        v4_parse_opt_default(config_json.as_deref())?;
                    pixelogy_engine::dag_runner::export_slurm_array_script(&recipe, &cfg)?
                }
                "nextflow" => {
                    let cfg: pixelogy_engine::dag_runner::NextflowExportConfig =
                        v4_parse_opt_default(config_json.as_deref())?;
                    pixelogy_engine::dag_runner::export_nextflow_module(&recipe, &cfg)?
                }
                "snakemake" => {
                    let cfg: pixelogy_engine::dag_runner::SnakemakeExportConfig =
                        v4_parse_opt_default(config_json.as_deref())?;
                    pixelogy_engine::dag_runner::export_snakemake_rule(&recipe, &cfg)?
                }
                other => {
                    return Err(DesktopError::BadRequest(format!(
                        "unsupported workflow target '{other}' (expected slurm, nextflow, or snakemake)"
                    )));
                }
            };
            Ok(serde_json::json!({
                "target": target,
                "recipe_sha256": recipe.compute_recipe_sha256()?,
                "script": script,
            }))
        })
        .await
        .map_err(|e| DesktopError::ToolError(format!("Worker join error: {e}")))?
    }

    #[tauri::command]
    pub async fn v4_estimate_basic_shading(
        payload_json: String,
    ) -> Result<serde_json::Value, DesktopError> {
        tauri::async_runtime::spawn_blocking(move || -> Result<serde_json::Value, DesktopError> {
            #[derive(serde::Deserialize)]
            struct Req {
                width: usize,
                height: usize,
                tiles: Vec<Vec<f64>>,
                #[serde(default)]
                params: pixelogy_engine::stitching::BasicShadingParams,
            }
            let req: Req = serde_json::from_str(&payload_json)?;
            let refs: Vec<&[f64]> = req.tiles.iter().map(Vec::as_slice).collect();
            let model = pixelogy_engine::stitching::estimate_basic_shading(
                &refs,
                req.width,
                req.height,
                &req.params,
            )?;
            Ok(serde_json::to_value(&model)?)
        })
        .await
        .map_err(|e| DesktopError::ToolError(format!("Worker join error: {e}")))?
    }

    #[tauri::command]
    pub async fn v4_stitch_mosaic_grid(
        payload_json: String,
    ) -> Result<serde_json::Value, DesktopError> {
        tauri::async_runtime::spawn_blocking(move || -> Result<serde_json::Value, DesktopError> {
            #[derive(serde::Deserialize)]
            struct Req {
                tile_width: usize,
                tile_height: usize,
                grid_rows: usize,
                grid_cols: usize,
                overlap_frac: f64,
                tiles: Vec<Vec<f64>>,
                #[serde(default)]
                params: pixelogy_engine::stitching::MosaicStitchParams,
            }
            let req: Req = serde_json::from_str(&payload_json)?;
            let refs: Vec<&[f64]> = req.tiles.iter().map(Vec::as_slice).collect();
            let mosaic = pixelogy_engine::stitching::stitch_mosaic_grid(
                &refs,
                req.tile_width,
                req.tile_height,
                req.grid_rows,
                req.grid_cols,
                req.overlap_frac,
                &req.params,
            )?;
            Ok(serde_json::to_value(&mosaic)?)
        })
        .await
        .map_err(|e| DesktopError::ToolError(format!("Worker join error: {e}")))?
    }

    #[tauri::command]
    pub async fn v4_register_lightsheet_beads(
        payload_json: String,
    ) -> Result<serde_json::Value, DesktopError> {
        tauri::async_runtime::spawn_blocking(move || -> Result<serde_json::Value, DesktopError> {
            #[derive(serde::Deserialize)]
            struct Req {
                ref_beads: Vec<pixelogy_engine::lightsheet::BeadPoint3d>,
                mov_beads: Vec<pixelogy_engine::lightsheet::BeadPoint3d>,
                #[serde(default)]
                params: pixelogy_engine::lightsheet::BeadRegistrationParams,
            }
            let req: Req = serde_json::from_str(&payload_json)?;
            let res = pixelogy_engine::lightsheet::register_multiview_beads_3d(
                &req.ref_beads,
                &req.mov_beads,
                &req.params,
            )?;
            Ok(serde_json::to_value(&res)?)
        })
        .await
        .map_err(|e| DesktopError::ToolError(format!("Worker join error: {e}")))?
    }

    #[tauri::command]
    pub async fn v4_fuse_lightsheet_volumes(
        payload_json: String,
    ) -> Result<serde_json::Value, DesktopError> {
        tauri::async_runtime::spawn_blocking(move || -> Result<serde_json::Value, DesktopError> {
            #[derive(serde::Deserialize)]
            struct Req {
                volumes: Vec<pixelogy_engine::lightsheet::Volume3d>,
                transforms: Vec<pixelogy_engine::lightsheet::Transform3d>,
                #[serde(default)]
                mode: pixelogy_engine::lightsheet::FusionWeightMode,
                #[serde(default)]
                params: pixelogy_engine::lightsheet::FusionParams,
            }
            let req: Req = serde_json::from_str(&payload_json)?;
            let fused = pixelogy_engine::lightsheet::fuse_multiview_volumes_3d_with_params(
                &req.volumes,
                &req.transforms,
                req.mode,
                &req.params,
            )?;
            let sharpness =
                pixelogy_engine::lightsheet::compute_volume_sharpness_metric(&fused.volume)?;
            Ok(serde_json::json!({
                "fused": fused,
                "fused_sharpness_metric": sharpness,
            }))
        })
        .await
        .map_err(|e| DesktopError::ToolError(format!("Worker join error: {e}")))?
    }

    #[tauri::command]
    pub async fn v4_extract_surface_mesh_3d(
        payload_json: String,
    ) -> Result<serde_json::Value, DesktopError> {
        tauri::async_runtime::spawn_blocking(move || -> Result<serde_json::Value, DesktopError> {
            #[derive(serde::Deserialize)]
            struct Req {
                dims: [usize; 3],
                voxel_um: [f64; 3],
                #[serde(default)]
                field: Option<Vec<f32>>,
                #[serde(default)]
                iso_value: Option<f32>,
                #[serde(default)]
                labels: Option<Vec<u32>>,
                #[serde(default)]
                label_id: Option<u32>,
                #[serde(default)]
                smooth_iterations: usize,
                #[serde(default)]
                export_format: Option<String>,
            }
            let req: Req = serde_json::from_str(&payload_json)?;
            let mesh = if let Some(labels) = &req.labels {
                pixelogy_engine::surfaces3d::extract_label_surface_mesh_3d(
                    labels,
                    req.dims,
                    req.voxel_um,
                    req.label_id.unwrap_or(1),
                    req.smooth_iterations,
                )?
            } else if let Some(field) = &req.field {
                pixelogy_engine::surfaces3d::extract_surface_mesh_3d(
                    field,
                    req.dims,
                    req.voxel_um,
                    req.iso_value.unwrap_or(0.5),
                )?
            } else {
                return Err(DesktopError::BadRequest(
                    "extract_surface_mesh_3d requires `field` or `labels`".to_string(),
                ));
            };
            let exported_text = match req
                .export_format
                .as_deref()
                .map(str::to_ascii_lowercase)
                .as_deref()
            {
                Some("obj") => Some(pixelogy_engine::surfaces3d::export_mesh_obj(&mesh)),
                Some("gltf") => Some(pixelogy_engine::surfaces3d::export_mesh_gltf_json(&mesh)),
                _ => None,
            };
            Ok(serde_json::json!({
                "mesh": mesh,
                "exported_text": exported_text,
            }))
        })
        .await
        .map_err(|e| DesktopError::ToolError(format!("Worker join error: {e}")))?
    }

    #[tauri::command]
    pub async fn v4_trace_filaments_3d(
        payload_json: String,
    ) -> Result<serde_json::Value, DesktopError> {
        tauri::async_runtime::spawn_blocking(move || -> Result<serde_json::Value, DesktopError> {
            #[derive(serde::Deserialize)]
            struct Req {
                dims: [usize; 3],
                voxel_um: [f64; 3],
                volume: Vec<f32>,
                soma_seeds: Vec<[f64; 3]>,
                #[serde(default)]
                params: pixelogy_engine::filament3d::FilamentTraceParams,
            }
            let req: Req = serde_json::from_str(&payload_json)?;
            let tree = pixelogy_engine::filament3d::trace_filaments_3d(
                &req.volume,
                req.dims,
                req.voxel_um,
                &req.soma_seeds,
                &req.params,
            )?;
            Ok(serde_json::to_value(&tree)?)
        })
        .await
        .map_err(|e| DesktopError::ToolError(format!("Worker join error: {e}")))?
    }

    #[tauri::command]
    pub async fn v4_link_lineage_4d(
        payload_json: String,
    ) -> Result<serde_json::Value, DesktopError> {
        tauri::async_runtime::spawn_blocking(move || -> Result<serde_json::Value, DesktopError> {
            #[derive(serde::Deserialize)]
            struct Req {
                frames: Vec<Vec<pixelogy_engine::tracking::TrackDetection3D>>,
                #[serde(default)]
                params: pixelogy_engine::tracking::LineageTrackingParams,
                #[serde(default)]
                edge_scores: Option<pixelogy_engine::tracking::TrackastraEdgeScores>,
            }
            let req: Req = serde_json::from_str(&payload_json)?;
            let forest = pixelogy_engine::tracking::link_lineage_4d(
                &req.frames,
                &req.params,
                req.edge_scores.as_ref(),
            )?;
            Ok(serde_json::to_value(&forest)?)
        })
        .await
        .map_err(|e| DesktopError::ToolError(format!("Worker join error: {e}")))?
    }

    #[tauri::command]
    pub async fn v4_reassign_transcripts_baysor(
        payload_json: String,
    ) -> Result<serde_json::Value, DesktopError> {
        tauri::async_runtime::spawn_blocking(move || -> Result<serde_json::Value, DesktopError> {
            #[derive(serde::Deserialize)]
            struct Req {
                transcripts: Vec<pixelogy_engine::spatial_reassign::TranscriptObservation>,
                cells: Vec<pixelogy_engine::spatial_reassign::CellMorphologyPrior>,
                #[serde(default)]
                params: pixelogy_engine::spatial_reassign::BaysorReassignParams,
            }
            let req: Req = serde_json::from_str(&payload_json)?;
            let res = pixelogy_engine::spatial_reassign::reassign_transcripts_baysor_style(
                &req.transcripts,
                &req.cells,
                &req.params,
            )?;
            Ok(serde_json::to_value(&res)?)
        })
        .await
        .map_err(|e| DesktopError::ToolError(format!("Worker join error: {e}")))?
    }

    #[tauri::command]
    pub async fn v4_dearray_tma_slide(
        payload_json: String,
    ) -> Result<serde_json::Value, DesktopError> {
        tauri::async_runtime::spawn_blocking(move || -> Result<serde_json::Value, DesktopError> {
            #[derive(serde::Deserialize)]
            struct Req {
                width: usize,
                height: usize,
                um_per_px: f64,
                thumbnail_gray: Vec<f64>,
                #[serde(default)]
                params: pixelogy_engine::tma::TmaDearrayParams,
            }
            let req: Req = serde_json::from_str(&payload_json)?;
            let res = pixelogy_engine::tma::dearray_tma_slide(
                &req.thumbnail_gray,
                req.width,
                req.height,
                req.um_per_px,
                &req.params,
            )?;
            Ok(serde_json::to_value(&res)?)
        })
        .await
        .map_err(|e| DesktopError::ToolError(format!("Worker join error: {e}")))?
    }

    #[tauri::command]
    pub async fn v4_compute_clem_loocv_2d(
        payload_json: String,
    ) -> Result<serde_json::Value, DesktopError> {
        tauri::async_runtime::spawn_blocking(move || -> Result<serde_json::Value, DesktopError> {
            fn default_um() -> f64 {
                1.0
            }
            #[derive(serde::Deserialize)]
            struct Req {
                src_points: Vec<[f64; 2]>,
                dst_points: Vec<[f64; 2]>,
                #[serde(default)]
                regularization: f64,
                #[serde(default = "default_um")]
                um_per_unit: f64,
                #[serde(default)]
                query_points: Vec<[f64; 2]>,
                #[serde(default)]
                error_map_spec: Option<pixelogy_engine::clem::SpatialErrorMapSpec>,
            }
            let req: Req = serde_json::from_str(&payload_json)?;
            let report = pixelogy_engine::clem::compute_clem_loocv_uncertainty(
                &req.src_points,
                &req.dst_points,
                req.regularization,
                req.um_per_unit,
                &req.query_points,
                req.error_map_spec.as_ref(),
            )?;
            Ok(serde_json::to_value(&report)?)
        })
        .await
        .map_err(|e| DesktopError::ToolError(format!("Worker join error: {e}")))?
    }

    #[tauri::command]
    pub async fn v4_quantify_qpi_dry_mass(
        payload_json: String,
    ) -> Result<serde_json::Value, DesktopError> {
        tauri::async_runtime::spawn_blocking(move || -> Result<serde_json::Value, DesktopError> {
            #[derive(serde::Deserialize)]
            struct FrameOwned {
                time_hr: f64,
                phase_rad: Vec<f64>,
                labels: Vec<u32>,
            }
            #[derive(serde::Deserialize)]
            struct Req {
                width: usize,
                height: usize,
                config: pixelogy_engine::qpi::QpiDryMassConfig,
                frames: Vec<FrameOwned>,
            }
            let req: Req = serde_json::from_str(&payload_json)?;
            let borrowed: Vec<pixelogy_engine::qpi::QpiFrameInput<'_>> = req
                .frames
                .iter()
                .map(|f| pixelogy_engine::qpi::QpiFrameInput {
                    time_hr: f.time_hr,
                    phase_rad: &f.phase_rad,
                    labels: &f.labels,
                })
                .collect();
            let report = pixelogy_engine::qpi::quantify_qpi_dry_mass(
                &borrowed,
                req.width,
                req.height,
                &req.config,
            )?;
            Ok(serde_json::json!({
                "report": report,
                "ruo_notice": pixelogy_engine::qpi::QPI_RUO_NOTICE,
            }))
        })
        .await
        .map_err(|e| DesktopError::ToolError(format!("Worker join error: {e}")))?
    }

    #[tauri::command]
    pub async fn v4_compare_conditions_hierarchical(
        observations_json: String,
        control_condition: String,
        treatment_condition: String,
        seed: u64,
    ) -> Result<serde_json::Value, DesktopError> {
        tauri::async_runtime::spawn_blocking(move || -> Result<serde_json::Value, DesktopError> {
            let obs: Vec<pixelogy_engine::stats::HierarchicalObservation> =
                serde_json::from_str(&observations_json)?;
            let report = pixelogy_engine::stats::compare_conditions_hierarchical(
                &obs,
                &control_condition,
                &treatment_condition,
                seed,
            )?;
            Ok(serde_json::to_value(&report)?)
        })
        .await
        .map_err(|e| DesktopError::ToolError(format!("Worker join error: {e}")))?
    }

    #[tauri::command]
    pub async fn v4_audit_assay_sensitivity(
        spec_json: String,
    ) -> Result<serde_json::Value, DesktopError> {
        tauri::async_runtime::spawn_blocking(move || -> Result<serde_json::Value, DesktopError> {
            let spec: pixelogy_engine::simulator::AssaySensitivitySpec =
                serde_json::from_str(&spec_json)?;
            let report = pixelogy_engine::simulator::audit_assay_sensitivity(
                &spec,
                pixelogy_engine::simulator::baseline_threshold_evaluator,
            )?;
            Ok(serde_json::to_value(&report)?)
        })
        .await
        .map_err(|e| DesktopError::ToolError(format!("Worker join error: {e}")))?
    }

    #[tauri::command]
    pub async fn v4_audit_acquisition_qc(
        payload_json: String,
    ) -> Result<serde_json::Value, DesktopError> {
        tauri::async_runtime::spawn_blocking(move || -> Result<serde_json::Value, DesktopError> {
            #[derive(serde::Deserialize)]
            struct Req {
                channels: Vec<pixelogy_engine::calibration::AcquisitionChannelInput>,
                #[serde(default)]
                config: pixelogy_engine::calibration::AcquisitionQcConfig,
            }
            let req: Req = serde_json::from_str(&payload_json)?;
            let report =
                pixelogy_engine::calibration::audit_acquisition_qc(&req.channels, &req.config)?;
            Ok(serde_json::to_value(&report)?)
        })
        .await
        .map_err(|e| DesktopError::ToolError(format!("Worker join error: {e}")))?
    }

    #[tauri::command]
    pub async fn v4_blind_study(
        samples_json: String,
        passphrase: String,
        seed: u64,
    ) -> Result<serde_json::Value, DesktopError> {
        tauri::async_runtime::spawn_blocking(move || -> Result<serde_json::Value, DesktopError> {
            let samples: Vec<pixelogy_engine::study::BlindingSampleInput> =
                serde_json::from_str(&samples_json)?;
            let state = pixelogy_engine::study::blind_study(&samples, &passphrase, seed)?;
            Ok(serde_json::to_value(&state)?)
        })
        .await
        .map_err(|e| DesktopError::ToolError(format!("Worker join error: {e}")))?
    }

    #[tauri::command]
    pub async fn v4_unblind_study(
        state_json: String,
        passphrase: String,
    ) -> Result<serde_json::Value, DesktopError> {
        tauri::async_runtime::spawn_blocking(move || -> Result<serde_json::Value, DesktopError> {
            let state: pixelogy_engine::study::StudyBlindingState =
                serde_json::from_str(&state_json)?;
            let res = pixelogy_engine::study::unblind_study(&state, &passphrase)?;
            Ok(serde_json::to_value(&res)?)
        })
        .await
        .map_err(|e| DesktopError::ToolError(format!("Worker join error: {e}")))?
    }

    #[tauri::command]
    pub async fn v4_select_representative_fovs(
        cohort_json: String,
    ) -> Result<serde_json::Value, DesktopError> {
        tauri::async_runtime::spawn_blocking(move || -> Result<serde_json::Value, DesktopError> {
            let cohort: Vec<pixelogy_engine::study::FovMetricRecord> =
                serde_json::from_str(&cohort_json)?;
            let report = pixelogy_engine::study::select_objective_representative_fovs(&cohort)?;
            Ok(serde_json::to_value(&report)?)
        })
        .await
        .map_err(|e| DesktopError::ToolError(format!("Worker join error: {e}")))?
    }

    #[tauri::command]
    pub async fn v4_decode_gradient_flows_2d(
        payload_json: String,
    ) -> Result<serde_json::Value, DesktopError> {
        tauri::async_runtime::spawn_blocking(move || -> Result<serde_json::Value, DesktopError> {
            #[derive(serde::Deserialize)]
            struct Req {
                height: usize,
                width: usize,
                flow_y: Vec<f32>,
                flow_x: Vec<f32>,
                cellprob: Vec<f32>,
                #[serde(default)]
                params: pixelogy_engine::flows::GradientFlowParams,
            }
            let req: Req = serde_json::from_str(&payload_json)?;
            let res = pixelogy_engine::flows::decode_gradient_flows_2d(
                &req.flow_y,
                &req.flow_x,
                &req.cellprob,
                req.height,
                req.width,
                &req.params,
            )?;
            Ok(serde_json::to_value(&res)?)
        })
        .await
        .map_err(|e| DesktopError::ToolError(format!("Worker join error: {e}")))?
    }

    #[tauri::command]
    pub async fn v4_inspect_zarr_sharding(
        zarr_json: String,
    ) -> Result<serde_json::Value, DesktopError> {
        tauri::async_runtime::spawn_blocking(move || -> Result<serde_json::Value, DesktopError> {
            let meta: serde_json::Value = serde_json::from_str(&zarr_json)?;
            let cfg = pixelogy_codecs::zarr::ShardingIndexedConfig::from_zarr_v3_metadata(&meta)?;
            match cfg {
                Some(c) => {
                    let chunks_per_shard = c.chunks_per_shard()?;
                    let index_byte_len = c.index_byte_len()?;
                    Ok(serde_json::json!({
                        "sharded": true,
                        "shard_shape": c.shard_shape,
                        "inner_chunk_shape": c.inner_chunk_shape,
                        "chunks_per_shard": chunks_per_shard,
                        "index_location": format!("{:?}", c.index_location),
                        "index_crc32c": c.index_crc32c,
                        "index_byte_len": index_byte_len,
                        "inner_bytes_codecs": c.inner_bytes_codecs,
                    }))
                }
                None => Ok(serde_json::json!({
                    "sharded": false,
                    "shard_shape": serde_json::Value::Null,
                    "inner_chunk_shape": serde_json::Value::Null,
                    "chunks_per_shard": serde_json::Value::Null,
                    "index_location": serde_json::Value::Null,
                    "index_crc32c": serde_json::Value::Null,
                    "index_byte_len": serde_json::Value::Null,
                    "inner_bytes_codecs": serde_json::Value::Null,
                })),
            }
        })
        .await
        .map_err(|e| DesktopError::ToolError(format!("Worker join error: {e}")))?
    }

    #[tauri::command]
    pub async fn v4_read_ome_zarr_region(
        request: V4OmeZarrRegionRequest,
    ) -> Result<serde_json::Value, DesktopError> {
        tauri::async_runtime::spawn_blocking(move || -> Result<serde_json::Value, DesktopError> {
            let path = PathBuf::from(&request.store_path);
            let req = pixelogy_codecs::zarr::OmeZarrRegionRequest {
                level: request.level,
                t: request.t,
                c: request.c,
                z: request.z0..request.z1,
                y: request.y0..request.y1,
                x: request.x0..request.x1,
            };
            let region = pixelogy_codecs::zarr::read_ome_zarr_region_path(&path, &req)?;
            Ok(serde_json::json!({
                "format": format!("{:?}", region.format),
                "level": region.level,
                "t": region.t,
                "c": region.c,
                "size_z": region.size_z,
                "size_y": region.size_y,
                "size_x": region.size_x,
                "source_pixel_type": format!("{:?}", region.source_pixel_type),
                "effective_bit_depth": region.effective_bit_depth,
                "pixel_count": region.pixels.len(),
                "calibration": region.calibration,
            }))
        })
        .await
        .map_err(|e| DesktopError::ToolError(format!("Worker join error: {e}")))?
    }
}

fn build_app_menu(app: &tauri::AppHandle) -> tauri::Result<tauri::menu::Menu<tauri::Wry>> {
    let app_submenu = SubmenuBuilder::new(app, "Pixelogy")
        .item(&PredefinedMenuItem::about(
            app,
            Some("About Pixelogy"),
            None,
        )?)
        .separator()
        .item(
            &MenuItemBuilder::with_id("preferences", "Preferences…")
                .accelerator("CmdOrCtrl+,")
                .build(app)?,
        )
        .separator()
        .item(&PredefinedMenuItem::hide(app, None)?)
        .item(&PredefinedMenuItem::hide_others(app, None)?)
        .item(&PredefinedMenuItem::show_all(app, None)?)
        .separator()
        .item(&PredefinedMenuItem::quit(app, None)?)
        .build()?;

    let file_submenu = SubmenuBuilder::new(app, "File")
        .item(
            &MenuItemBuilder::with_id("open_image", "Open Image…")
                .accelerator("CmdOrCtrl+O")
                .build(app)?,
        )
        .item(
            &MenuItemBuilder::with_id("export_figure", "Export Publication Figure…")
                .accelerator("CmdOrCtrl+Shift+E")
                .build(app)?,
        )
        .item(&MenuItemBuilder::with_id("export_tsv", "Export Quantification TSV").build(app)?)
        .separator()
        .item(&PredefinedMenuItem::close_window(app, None)?)
        .build()?;

    // Native Edit submenu ensures Cmd+C / Cmd+V / Cmd+X / Cmd+A / Cmd+Z work natively in WKWebView
    let edit_submenu = SubmenuBuilder::new(app, "Edit")
        .item(&PredefinedMenuItem::undo(app, None)?)
        .item(&PredefinedMenuItem::redo(app, None)?)
        .separator()
        .item(&PredefinedMenuItem::cut(app, None)?)
        .item(&PredefinedMenuItem::copy(app, None)?)
        .item(&PredefinedMenuItem::paste(app, None)?)
        .item(&PredefinedMenuItem::select_all(app, None)?)
        .build()?;

    let view_submenu = SubmenuBuilder::new(app, "View")
        .item(
            &MenuItemBuilder::with_id("toggle_rail", "Toggle Project Rail")
                .accelerator("CmdOrCtrl+\\")
                .build(app)?,
        )
        .item(
            &MenuItemBuilder::with_id("split_channels", "Split Channels Grid")
                .accelerator("Shift+S")
                .build(app)?,
        )
        .item(
            &MenuItemBuilder::with_id("fit_view", "Fit to View")
                .accelerator("CmdOrCtrl+0")
                .build(app)?,
        )
        .item(
            &MenuItemBuilder::with_id("zoom_100", "Actual Size (100%)")
                .accelerator("CmdOrCtrl+1")
                .build(app)?,
        )
        .separator()
        .item(&PredefinedMenuItem::fullscreen(app, None)?)
        .build()?;

    let analysis_submenu = SubmenuBuilder::new(app, "Analysis")
        .item(&MenuItemBuilder::with_id("auto_lanes", "Auto-Detect Lanes & Bands").build(app)?)
        .item(&MenuItemBuilder::with_id("reviewer_audit", "Run Reviewer #2 Audit").build(app)?)
        .separator()
        .item(
            &MenuItemBuilder::with_id("command_palette", "Command Palette…")
                .accelerator("CmdOrCtrl+K")
                .build(app)?,
        )
        .item(
            &MenuItemBuilder::with_id("ai_copilot", "Open AI Copilot")
                .accelerator("CmdOrCtrl+J")
                .build(app)?,
        )
        .build()?;

    let window_submenu = SubmenuBuilder::new(app, "Window")
        .item(&PredefinedMenuItem::minimize(app, None)?)
        .item(&PredefinedMenuItem::maximize(app, None)?)
        .separator()
        .item(&PredefinedMenuItem::close_window(app, None)?)
        .build()?;

    MenuBuilder::new(app)
        .item(&app_submenu)
        .item(&file_submenu)
        .item(&edit_submenu)
        .item(&view_submenu)
        .item(&analysis_submenu)
        .item(&window_submenu)
        .build()
}

/// Launch the Pixelogy Tauri v2 desktop application.
pub fn run() {
    let store = AssetStore::new();
    let runtime_dir = default_pixelogy_dir()
        .expect("Failed to resolve private user runtime directory for Pixelogy");
    let privacy = PrivacyState::default().with_runtime_dir(runtime_dir.clone());
    let mut runtime_handle = register_desktop_runtime_managed_with_privacy(
        &runtime_dir,
        DEFAULT_BRIDGE_PORT,
        privacy.clone(),
    )
    .unwrap_or_else(|err| {
        panic!(
            "Failed to initialize Pixelogy desktop runtime at {}: {err}",
            runtime_dir.display()
        )
    });

    let runtime_info = runtime_handle.info.clone();
    let protocol_store = store.clone();
    let protocol_limiter = BioimgConcurrencyLimiter::default();
    let ort_pool = std::sync::Arc::new(pixelogy_ort::OrtSessionPool::default());
    let cancel_registry = crate::models::DownloadCancelRegistry::default();

    let app = tauri::Builder::default()
        .plugin(tauri_plugin_updater::Builder::new().build())
        .plugin(tauri_plugin_process::init())
        .manage(store)
        .manage(privacy)
        .manage(runtime_info)
        .manage(LastExportDir::default())
        .manage(ort_pool)
        .manage(cancel_registry)
        .setup(|app| {
            let menu = build_app_menu(app.handle())?;
            app.set_menu(menu)?;
            Ok(())
        })
        .on_menu_event(|app, event| {
            let _ = app.emit("pixelogy:menu", event.id().as_ref());
        })
        .register_asynchronous_uri_scheme_protocol(BIOIMG_SCHEME, move |_ctx, req, responder| {
            let Some(queue_permit) = protocol_limiter.try_enqueue() else {
                responder.respond(build_service_unavailable_response(&req));
                return;
            };
            let store_handle = protocol_store.clone();
            let limiter_handle = protocol_limiter.clone();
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
        .invoke_handler(tauri::generate_handler![
            commands::open_image_path,
            commands::unload_asset,
            commands::get_pyramid_levels,
            commands::sniff_image_path,
            commands::list_synthetic_fixtures,
            commands::load_synthetic_fixture,
            commands::detect_external_tools,
            commands::get_privacy_tier,
            commands::set_privacy_tier,
            commands::run_personal_ai_cli,
            commands::get_desktop_runtime_info,
            commands::get_local_mcp_token,
            commands::save_export_file,
            commands::list_installed_onnx_models,
            commands::list_onnx_runtimes,
            commands::install_onnx_model_from_file,
            commands::install_onnx_model_from_url,
            commands::remove_onnx_model,
            commands::remove_installed_model,
            commands::install_catalog_model,
            commands::cancel_onnx_download,
            commands::install_ort_runtime,
            commands::encode_sam2_plane,
            commands::predict_sam2_prompt,
            commands::run_onnx_3d_volume,
            commands::import_bioimageio_package,
            commands::save_pixelogy_study,
            commands::open_pixelogy_study,
            commands::inspect_spatial_omics,
            commands::query_spatial_omics_gene,
            commands::run_onnx_segmentation,
            commands::open_guide_window,
            commands::check_latest_release,
            commands::install_signed_update,
            commands::v4_fit_predict_fewshot,
            commands::v4_build_triage_queue,
            commands::v4_plan_tiled_grid,
            commands::v4_validate_dag_recipe,
            commands::v4_export_dag_workflow,
            commands::v4_estimate_basic_shading,
            commands::v4_stitch_mosaic_grid,
            commands::v4_register_lightsheet_beads,
            commands::v4_fuse_lightsheet_volumes,
            commands::v4_extract_surface_mesh_3d,
            commands::v4_trace_filaments_3d,
            commands::v4_link_lineage_4d,
            commands::v4_reassign_transcripts_baysor,
            commands::v4_dearray_tma_slide,
            commands::v4_compute_clem_loocv_2d,
            commands::v4_quantify_qpi_dry_mass,
            commands::v4_compare_conditions_hierarchical,
            commands::v4_audit_assay_sensitivity,
            commands::v4_audit_acquisition_qc,
            commands::v4_blind_study,
            commands::v4_unblind_study,
            commands::v4_select_representative_fovs,
            commands::v4_decode_gradient_flows_2d,
            commands::v4_inspect_zarr_sharding,
            commands::v4_read_ome_zarr_region,
        ])
        .build(tauri::generate_context!())
        .expect("error while building Pixelogy desktop application");

    app.run(move |app_handle, event| {
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        if let tauri::RunEvent::Opened { urls } = &event {
            let paths: Vec<String> = urls
                .iter()
                .filter_map(|u| u.to_file_path().ok())
                .map(|p| p.to_string_lossy().to_string())
                .collect();
            if !paths.is_empty() {
                let _ = app_handle.emit("pixelogy:open-file", paths);
            }
        }
        let _ = app_handle;
        if matches!(event, tauri::RunEvent::Exit) {
            runtime_handle.shutdown_and_cleanup();
        }
    });
}

#[cfg(test)]
mod guide_window_tests {
    use super::commands::{
        build_osi_update_check_url, build_release_curl_args, enforce_update_check_privacy,
        parse_release_payload_bytes, read_bounded_release_bytes, sanitize_guide_chapter,
        DesktopReleasePayload, MAX_RELEASE_METADATA_BYTES,
    };
    use crate::bridge::PrivacyTier;

    #[test]
    fn sanitize_guide_chapter_allows_clean_slugs_and_rejects_traversal_or_scripts() {
        assert_eq!(
            sanitize_guide_chapter(Some("blot-gel")),
            Some("blot-gel".to_string())
        );
        assert_eq!(
            sanitize_guide_chapter(Some("#integrity-rules")),
            Some("integrity-rules".to_string())
        );
        assert_eq!(sanitize_guide_chapter(Some("")), None);
        assert_eq!(sanitize_guide_chapter(Some("../secret")), None);
        assert_eq!(sanitize_guide_chapter(Some("foo';alert(1)//")), None);
        assert_eq!(sanitize_guide_chapter(Some("UPPERCASE")), None);
    }

    #[test]
    fn update_check_url_and_privacy_policy_are_strict() {
        let url = build_osi_update_check_url("0.2.1");
        assert!(url.starts_with("https://openscienceinfra.com/api/updates/pixelogy?v=0.2.1&os="));
        assert!(url.contains("&arch="));

        assert!(enforce_update_check_privacy(PrivacyTier::OpenLocalDefault).is_ok());
        assert!(enforce_update_check_privacy(PrivacyTier::MetricsOnlyRedaction).is_ok());
        assert!(enforce_update_check_privacy(PrivacyTier::AirgappedLocalOnly).is_err());

        let parsed = parse_release_payload_bytes(
            br#"{"tag_name":"v0.2.2","html_url":"https://github.com/jameshyojaelee/Pixelogy/releases/tag/v0.2.2","published_at":"2026-12-25T00:00:00Z","body":"Fixes"}"#,
        );
        assert_eq!(
            parsed,
            Some(DesktopReleasePayload {
                tag_name: "v0.2.2".to_string(),
                html_url: Some(
                    "https://github.com/jameshyojaelee/Pixelogy/releases/tag/v0.2.2".to_string()
                ),
                published_at: Some("2026-12-25T00:00:00Z".to_string()),
                body: Some("Fixes".to_string()),
            })
        );
        assert_eq!(
            parse_release_payload_bytes(br#"{"tag_name":"v0.3.0-rc.1","prerelease":true}"#),
            None
        );
        assert_eq!(
            parse_release_payload_bytes(br#"{"tag_name":"v0.3.0","draft":true}"#),
            None
        );

        // curl enforces HTTPS-only redirects, max-redirs 3, and 256 KiB filesize cap
        let args = build_release_curl_args(
            "Pixelogy/0.2.3",
            "https://openscienceinfra.com/api/updates/pixelogy",
        );
        assert!(args.windows(2).any(|w| w == ["--proto", "=https"]));
        assert!(args.windows(2).any(|w| w == ["--proto-redir", "=https"]));
        assert!(args.windows(2).any(|w| w == ["--max-redirs", "3"]));
        assert!(args.windows(2).any(|w| w == ["--max-filesize", "262144"]));

        // Bounded reader accepts <= 256 KiB and rejects > 256 KiB
        let ok_buf = vec![b'a'; MAX_RELEASE_METADATA_BYTES];
        assert_eq!(
            read_bounded_release_bytes(std::io::Cursor::new(ok_buf))
                .unwrap()
                .len(),
            MAX_RELEASE_METADATA_BYTES
        );
        let too_big = vec![b'a'; MAX_RELEASE_METADATA_BYTES + 1];
        assert!(read_bounded_release_bytes(std::io::Cursor::new(too_big)).is_none());
    }
}
