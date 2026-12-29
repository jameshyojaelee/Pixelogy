use base64::Engine as _;
use http::{Method, Request, StatusCode};
use pixelogy_codecs::encode_tiff_u16;
use pixelogy_codecs::types::{ImagePlane, PixelBuffer, PixelType};
use pixelogy_desktop_lib::bridge::{
    detect_external_tools, ensure_mcp_token, is_allowed_loopback_origin_for_port,
    prompt_contains_embedded_pixels, register_desktop_runtime, register_desktop_runtime_managed,
    register_desktop_runtime_managed_with_privacy, run_personal_ai_cli,
    run_personal_ai_cli_with_policy, sanitize_export_filename, save_export_file,
    unwrap_claude_json_stdout, validate_export_base64_len, validate_loopback_ollama_host,
    DesktopRuntimeFile, PersonalAiCliRequest, PrivacyState, PrivacyTier, DEFAULT_BRIDGE_PORT,
    FLOWCYTO_BRIDGE_PORT, SIGCURVE_BRIDGE_PORT,
};
use pixelogy_desktop_lib::error::DesktopError;
use pixelogy_desktop_lib::protocol::{
    build_service_unavailable_response, handle_bioimg_request, BioimgConcurrencyLimiter,
};
use pixelogy_desktop_lib::state::{crop_plane_le_bytes, AssetStore};
use pixelogy_engine::provenance::hash_bytes_sha256;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

fn unique_temp_dir(label: &str) -> std::path::PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    std::env::temp_dir().join(format!(
        "pixelogy_desktop_test_{label}_{}_{}",
        std::process::id(),
        nanos
    ))
}

#[test]
fn test_bioimg_protocol_serves_raw_plane_and_cropped_tiles_zero_json() {
    let tmp = unique_temp_dir("bioimg_tiff");
    std::fs::create_dir_all(&tmp).unwrap();
    let tif_path = tmp.join("blot_u16.tif");

    // 6x5 u16 image with deterministic pixel pattern
    let w = 6u32;
    let h = 5u32;
    let pixels: Vec<u16> = (0..(w * h) as u16).map(|i| 1000 + i * 37).collect();
    let encoded = encode_tiff_u16(w, h, 1, &pixels, Some("desktop bioimg test")).unwrap();
    std::fs::write(&tif_path, &encoded).unwrap();

    let store = AssetStore::new();
    let loaded = store.load_path(&tif_path).unwrap();
    assert_eq!(loaded.summary.size_x, 6);
    assert_eq!(loaded.summary.size_y, 5);
    assert!(loaded
        .plane_url_template
        .starts_with("bioimg://localhost/plane/"));

    // 1. Full plane binary fetch
    let plane_uri = format!("bioimg://localhost/plane/{}?c=0&z=0&t=0", loaded.asset_id);
    let req = Request::builder()
        .method(Method::GET)
        .uri(&plane_uri)
        .body(Vec::new())
        .unwrap();
    let resp = handle_bioimg_request(&store, &req);
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(
        resp.headers()
            .get("content-type")
            .unwrap()
            .to_str()
            .unwrap(),
        "application/octet-stream"
    );
    assert_eq!(resp.headers().get("X-Pixelogy-Width").unwrap(), "6");
    assert_eq!(resp.headers().get("X-Pixelogy-Height").unwrap(), "5");
    assert_eq!(resp.headers().get("X-Pixelogy-Dtype").unwrap(), "uint16");
    assert_eq!(resp.headers().get("X-Pixelogy-BitDepth").unwrap(), "16");

    let expected_le: Vec<u8> = pixels.iter().flat_map(|v| v.to_le_bytes()).collect();
    assert_eq!(resp.body(), &expected_le);
    assert_eq!(
        resp.headers()
            .get("X-Pixelogy-Sha256")
            .unwrap()
            .to_str()
            .unwrap(),
        hash_bytes_sha256(&expected_le)
    );

    // 2. Edge tile crop (tx=1, ty=1, size=4 on 6x5 -> x=4..6, y=4..5 => 2x1 pixels!)
    let tile_uri = format!(
        "bioimg://localhost/tile/{}?c=0&z=0&t=0&tx=1&ty=1&size=4",
        loaded.asset_id
    );
    let tile_req = Request::builder()
        .method(Method::GET)
        .uri(&tile_uri)
        .body(Vec::new())
        .unwrap();
    let tile_resp = handle_bioimg_request(&store, &tile_req);
    assert_eq!(tile_resp.status(), StatusCode::OK);
    assert_eq!(tile_resp.headers().get("X-Pixelogy-Width").unwrap(), "2");
    assert_eq!(tile_resp.headers().get("X-Pixelogy-Height").unwrap(), "1");
    let expected_tile: Vec<u8> = [pixels[4 * 6 + 4], pixels[4 * 6 + 5]]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    assert_eq!(tile_resp.body(), &expected_tile);
    assert_eq!(
        tile_resp
            .headers()
            .get("X-Pixelogy-Sha256")
            .unwrap()
            .to_str()
            .unwrap(),
        hash_bytes_sha256(&expected_tile)
    );

    // 3. OPTIONS CORS preflight + 404 & 400 error handling
    let opt_req = Request::builder()
        .method(Method::OPTIONS)
        .uri(&plane_uri)
        .body(Vec::new())
        .unwrap();
    assert_eq!(
        handle_bioimg_request(&store, &opt_req).status(),
        StatusCode::NO_CONTENT
    );

    let bad_req = Request::builder()
        .method(Method::GET)
        .uri("bioimg://localhost/plane/missing_asset")
        .body(Vec::new())
        .unwrap();
    assert_eq!(
        handle_bioimg_request(&store, &bad_req).status(),
        StatusCode::NOT_FOUND
    );

    let bad_query = Request::builder()
        .method(Method::GET)
        .uri(format!(
            "bioimg://localhost/plane/{}?c=notanint",
            loaded.asset_id
        ))
        .body(Vec::new())
        .unwrap();
    assert_eq!(
        handle_bioimg_request(&store, &bad_query).status(),
        StatusCode::BAD_REQUEST
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn test_all_five_synthetic_fixtures_over_bioimg_protocol() {
    let store = AssetStore::new();
    let fixtures = store.list_fixtures();
    assert_eq!(fixtures.len(), 5);

    for desc in fixtures {
        let loaded = store.load_fixture(&desc.id).unwrap();
        assert_eq!(loaded.fixture_id.as_deref(), Some(desc.id.as_str()));
        assert!(!loaded.provenance.sha256.is_empty());

        let uri = format!("bioimg://localhost/fixture/{}/plane?c=0&z=0&t=0", desc.id);
        let req = Request::builder()
            .method(Method::GET)
            .uri(&uri)
            .body(Vec::new())
            .unwrap();
        let resp = handle_bioimg_request(&store, &req);
        assert_eq!(resp.status(), StatusCode::OK, "fixture {} failed", desc.id);
        assert_eq!(
            resp.headers()
                .get("content-type")
                .unwrap()
                .to_str()
                .unwrap(),
            "application/octet-stream"
        );
        assert!(!resp.body().is_empty());
        assert_eq!(
            resp.headers()
                .get("X-Pixelogy-Sha256")
                .unwrap()
                .to_str()
                .unwrap(),
            hash_bytes_sha256(resp.body())
        );
    }
}

#[test]
fn test_runtime_registration_0600_permissions_and_port_fallback() {
    let tmp = unique_temp_dir("runtime_reg");

    // 1. Register runtime on an available preferred port
    let info1 = register_desktop_runtime(&tmp, DEFAULT_BRIDGE_PORT).unwrap();
    assert_eq!(info1.identifier, "org.pixelogy.desktop");
    assert_eq!(info1.host, "127.0.0.1");
    assert_eq!(info1.protocol_scheme, "bioimg");
    assert_eq!(info1.biosuite_ports.sigcurve, SIGCURVE_BRIDGE_PORT);
    assert_eq!(info1.biosuite_ports.flowcyto, FLOWCYTO_BRIDGE_PORT);

    let token_path = std::path::PathBuf::from(&info1.token_path);
    let runtime_path = std::path::PathBuf::from(&info1.runtime_file);
    assert!(token_path.is_file());
    assert!(runtime_path.is_file());
    let token1 = std::fs::read_to_string(&token_path)
        .unwrap()
        .trim()
        .to_string();
    assert_eq!(token1.len(), 64);

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let t_mode = std::fs::metadata(&token_path).unwrap().permissions().mode() & 0o777;
        let r_mode = std::fs::metadata(&runtime_path)
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(t_mode, 0o600, "mcp-token must have 0600 permissions");
        assert_eq!(
            r_mode, 0o600,
            "desktop-runtime.json must have 0600 permissions"
        );
    }

    // 2. Bind an occupied port and verify automatic ephemeral fallback while preserving token
    let occupied = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let busy_port = occupied.local_addr().unwrap().port();
    let info2 = register_desktop_runtime(&tmp, busy_port).unwrap();
    assert_ne!(
        info2.port, busy_port,
        "must fall back to ephemeral port when busy"
    );
    let token2 = std::fs::read_to_string(&token_path)
        .unwrap()
        .trim()
        .to_string();
    assert_eq!(token1, token2, "existing valid mcp-token must be preserved");

    drop(occupied);
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn test_external_tool_probe_and_privacy_shield_enforcement() {
    let report = detect_external_tools();
    assert_eq!(report.bioformats2raw.tool, "bioformats2raw");
    let cli_names: Vec<&str> = report
        .personal_ai_clis
        .iter()
        .map(|s| s.tool.as_str())
        .collect();
    assert_eq!(cli_names, vec!["claude", "codex", "gemini", "ollama"]);

    let audit_dir = unique_temp_dir("ai_audit");

    // 1. Air-gapped local-only blocks cloud CLIs
    let blocked_airgap = run_personal_ai_cli(
        &PersonalAiCliRequest {
            tool: "claude".to_string(),
            prompt: "Summarize blot linearity".to_string(),
            system_prompt: None,
            model: None,
            effort: None,
            privacy_tier: PrivacyTier::AirgappedLocalOnly,
            has_image_attachment: false,
            image_path: None,
            attachments: Vec::new(),
            timeout_ms: None,
            dry_run: true,
        },
        Some(&audit_dir),
    )
    .unwrap_err();
    match blocked_airgap {
        DesktopError::PrivacyBlocked { code, .. } => {
            assert_eq!(code, "PRIVACY_AIRGAPPED_BLOCKED");
        }
        other => panic!("Expected PRIVACY_AIRGAPPED_BLOCKED, got {other:?}"),
    }

    // 2. Air-gapped local-only allows local ollama (prompt delivered via stdin, never in argv)
    let ok_ollama = run_personal_ai_cli(
        &PersonalAiCliRequest {
            tool: "ollama".to_string(),
            prompt: "Inspect QC metrics".to_string(),
            system_prompt: None,
            model: Some("qwen2.5-vl".to_string()),
            effort: None,
            privacy_tier: PrivacyTier::AirgappedLocalOnly,
            has_image_attachment: true,
            image_path: None,
            attachments: Vec::new(),
            timeout_ms: None,
            dry_run: true,
        },
        Some(&audit_dir),
    )
    .unwrap();
    assert_eq!(ok_ollama.tool, "ollama");
    assert_eq!(ok_ollama.args, vec!["run", "qwen2.5-vl"]);

    // 3. Metrics-only redaction blocks pixel/image attachments to cloud CLIs
    let blocked_pixel = run_personal_ai_cli(
        &PersonalAiCliRequest {
            tool: "gemini".to_string(),
            prompt: "Check band saturation".to_string(),
            system_prompt: None,
            model: None,
            effort: None,
            privacy_tier: PrivacyTier::MetricsOnlyRedaction,
            has_image_attachment: true,
            image_path: None,
            attachments: Vec::new(),
            timeout_ms: None,
            dry_run: true,
        },
        Some(&audit_dir),
    )
    .unwrap_err();
    match blocked_pixel {
        DesktopError::PrivacyBlocked { code, .. } => {
            assert_eq!(code, "PRIVACY_PIXEL_REDACTED");
        }
        other => panic!("Expected PRIVACY_PIXEL_REDACTED, got {other:?}"),
    }

    // 4. Metrics-only redaction blocks codex & gemini (which retain file-reading tools)
    //    with PRIVACY_CLOUD_CLI_TOOLS_BLOCKED while permitting tool-free claude
    let blocked_codex = run_personal_ai_cli(
        &PersonalAiCliRequest {
            tool: "codex".to_string(),
            prompt: "R2=0.9994, saturated_pixels=0".to_string(),
            system_prompt: None,
            model: None,
            effort: None,
            privacy_tier: PrivacyTier::MetricsOnlyRedaction,
            has_image_attachment: false,
            image_path: None,
            attachments: Vec::new(),
            timeout_ms: None,
            dry_run: true,
        },
        Some(&audit_dir),
    )
    .unwrap_err();
    match blocked_codex {
        DesktopError::PrivacyBlocked { code, .. } => {
            assert_eq!(code, "PRIVACY_CLOUD_CLI_TOOLS_BLOCKED");
        }
        other => panic!("Expected PRIVACY_CLOUD_CLI_TOOLS_BLOCKED, got {other:?}"),
    }

    let ok_metrics = run_personal_ai_cli(
        &PersonalAiCliRequest {
            tool: "claude".to_string(),
            prompt: "R2=0.9994, saturated_pixels=0".to_string(),
            system_prompt: None,
            model: None,
            effort: None,
            privacy_tier: PrivacyTier::MetricsOnlyRedaction,
            has_image_attachment: false,
            image_path: None,
            attachments: Vec::new(),
            timeout_ms: None,
            dry_run: true,
        },
        Some(&audit_dir),
    )
    .unwrap();
    assert_eq!(ok_metrics.tool, "claude");
    assert!(!ok_metrics.executed);
    assert!(
        ok_metrics.resolved_binary.is_none(),
        "resolved_binary must be redacted under MetricsOnlyRedaction"
    );

    // 5. Reject non-allowlisted arbitrary shell binary
    let bad_tool = run_personal_ai_cli(
        &PersonalAiCliRequest {
            tool: "sh".to_string(),
            prompt: "echo hi".to_string(),
            system_prompt: None,
            model: None,
            effort: None,
            privacy_tier: PrivacyTier::OpenLocalDefault,
            has_image_attachment: false,
            image_path: None,
            attachments: Vec::new(),
            timeout_ms: None,
            dry_run: true,
        },
        Some(&audit_dir),
    )
    .unwrap_err();
    assert!(matches!(bad_tool, DesktopError::BadRequest(_)));

    // 6. Audit log must record events WITHOUT leaking raw prompt text
    let audit_log = std::fs::read_to_string(audit_dir.join("mcp-audit.jsonl")).unwrap();
    assert!(audit_log.contains("blocked_airgapped"));
    assert!(audit_log.contains("blocked_pixel_redacted"));
    assert!(!audit_log.contains("Summarize blot linearity"));

    let _ = std::fs::remove_dir_all(&audit_dir);
}

#[test]
fn test_security_privacy_shield_and_flag_injection_regressions() {
    let tmp = unique_temp_dir("ai_sec_reg");
    std::fs::create_dir_all(&tmp).unwrap();

    // 1. Authoritative server-side PrivacyState cannot be downgraded by IPC caller
    let server_privacy = PrivacyState::new(PrivacyTier::AirgappedLocalOnly);
    let downgrade_attempt = run_personal_ai_cli_with_policy(
        &PersonalAiCliRequest {
            tool: "claude".to_string(),
            prompt: "Summarize metrics".to_string(),
            system_prompt: None,
            model: None,
            effort: None,
            privacy_tier: PrivacyTier::OpenLocalDefault, // malicious downgrade attempt
            has_image_attachment: false,
            image_path: None,
            attachments: Vec::new(),
            timeout_ms: None,
            dry_run: true,
        },
        server_privacy.get().unwrap(),
        Some(&tmp),
    )
    .unwrap_err();
    match downgrade_attempt {
        DesktopError::PrivacyBlocked { code, .. } => {
            assert_eq!(code, "PRIVACY_AIRGAPPED_BLOCKED");
        }
        other => panic!("Expected PRIVACY_AIRGAPPED_BLOCKED, got {other:?}"),
    }

    // 2. MetricsOnlyRedaction blocks data:image/...;base64,... embedded in prompt text
    let b64_leak = run_personal_ai_cli_with_policy(
        &PersonalAiCliRequest {
            tool: "claude".to_string(),
            prompt: "Analyze data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJ"
                .to_string(),
            system_prompt: None,
            model: None,
            effort: None,
            privacy_tier: PrivacyTier::OpenLocalDefault,
            has_image_attachment: false,
            image_path: None,
            attachments: Vec::new(),
            timeout_ms: None,
            dry_run: true,
        },
        PrivacyTier::MetricsOnlyRedaction,
        Some(&tmp),
    )
    .unwrap_err();
    match b64_leak {
        DesktopError::PrivacyBlocked { code, .. } => {
            assert_eq!(code, "PRIVACY_PIXEL_REDACTED");
        }
        other => panic!("Expected PRIVACY_PIXEL_REDACTED, got {other:?}"),
    }

    // 3. Leading-dash prompt NEVER enters argv; cloud CLIs enforce tool-disabling flags
    let flag_prompt = "--dangerously-bypass-approvals-and-sandbox\n%ANTHROPIC_API_KEY%";
    for (tool, expected_flag) in [
        ("claude", "--tools"),
        ("codex", "--sandbox"),
        ("gemini", "--approval-mode"),
    ] {
        let resp = run_personal_ai_cli_with_policy(
            &PersonalAiCliRequest {
                tool: tool.to_string(),
                prompt: flag_prompt.to_string(),
                system_prompt: None,
                model: None,
                effort: None,
                privacy_tier: PrivacyTier::OpenLocalDefault,
                has_image_attachment: false,
                image_path: None,
                attachments: Vec::new(),
                timeout_ms: None,
                dry_run: true,
            },
            PrivacyTier::OpenLocalDefault,
            Some(&tmp),
        )
        .unwrap();
        assert!(
            resp.args.iter().any(|a| a == expected_flag),
            "{tool} must pass tool-restriction flag {expected_flag}, got {:?}",
            resp.args
        );
        assert!(
            !resp.args.iter().any(|a| a.contains("dangerously")),
            "{tool} must NEVER place user prompt in argv: {:?}",
            resp.args
        );
        if tool == "codex" {
            assert!(
                resp.args.iter().any(|a| a == "--skip-git-repo-check"),
                "codex must pass --skip-git-repo-check, got {:?}",
                resp.args
            );
            assert!(
                !resp.args.iter().any(|a| a == "--ask-for-approval"),
                "codex exec must NOT pass invalid --ask-for-approval flag: {:?}",
                resp.args
            );
        }
    }

    // 4. Leading-dash model rejected with BadRequest
    let bad_model = run_personal_ai_cli_with_policy(
        &PersonalAiCliRequest {
            tool: "ollama".to_string(),
            prompt: "hello".to_string(),
            system_prompt: None,
            model: Some("--insecure".to_string()),
            effort: None,
            privacy_tier: PrivacyTier::AirgappedLocalOnly,
            has_image_attachment: false,
            image_path: None,
            attachments: Vec::new(),
            timeout_ms: None,
            dry_run: true,
        },
        PrivacyTier::AirgappedLocalOnly,
        Some(&tmp),
    )
    .unwrap_err();
    assert!(matches!(bad_model, DesktopError::BadRequest(_)));

    // 5. Ollama `:cloud` remote tag blocked under AirgappedLocalOnly
    let cloud_ollama = run_personal_ai_cli_with_policy(
        &PersonalAiCliRequest {
            tool: "ollama".to_string(),
            prompt: "hello".to_string(),
            system_prompt: None,
            model: Some("qwen3-coder:cloud".to_string()),
            effort: None,
            privacy_tier: PrivacyTier::AirgappedLocalOnly,
            has_image_attachment: false,
            image_path: None,
            attachments: Vec::new(),
            timeout_ms: None,
            dry_run: true,
        },
        PrivacyTier::AirgappedLocalOnly,
        Some(&tmp),
    )
    .unwrap_err();
    assert!(matches!(
        cloud_ollama,
        DesktopError::PrivacyBlocked { ref code, .. } if code == "PRIVACY_AIRGAPPED_BLOCKED"
    ));

    // 6. Valid local image_path accepted for ollama and rejected for cloud CLIs
    let img_file = tmp.join("sample.tif");
    std::fs::write(&img_file, b"II*\0").unwrap();
    let ok_img = run_personal_ai_cli_with_policy(
        &PersonalAiCliRequest {
            tool: "ollama".to_string(),
            prompt: "Inspect blot".to_string(),
            system_prompt: None,
            model: Some("qwen2.5-vl".to_string()),
            effort: None,
            privacy_tier: PrivacyTier::OpenLocalDefault,
            has_image_attachment: true,
            image_path: Some(img_file.to_string_lossy().to_string()),
            attachments: Vec::new(),
            timeout_ms: None,
            dry_run: true,
        },
        PrivacyTier::OpenLocalDefault,
        Some(&tmp),
    )
    .unwrap();
    assert_eq!(ok_img.tool, "ollama");

    let rejected_cloud_img = run_personal_ai_cli_with_policy(
        &PersonalAiCliRequest {
            tool: "claude".to_string(),
            prompt: "Inspect blot".to_string(),
            system_prompt: None,
            model: None,
            effort: None,
            privacy_tier: PrivacyTier::OpenLocalDefault,
            has_image_attachment: true,
            image_path: Some(img_file.to_string_lossy().to_string()),
            attachments: Vec::new(),
            timeout_ms: None,
            dry_run: true,
        },
        PrivacyTier::OpenLocalDefault,
        Some(&tmp),
    )
    .unwrap_err();
    assert!(matches!(rejected_cloud_img, DesktopError::BadRequest(_)));

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn test_desktop_runtime_schema_live_health_no_clobber_and_exit_cleanup() {
    let tmp = unique_temp_dir("runtime_schema_live");
    // Use port 0 so test never collides with a user's live :47851 server
    let mut handle1 =
        register_desktop_runtime_managed(&tmp, 0, PrivacyTier::MetricsOnlyRedaction).unwrap();
    assert!(handle1.info.owned_runtime_file);
    let port = handle1.info.port;
    let runtime_path = tmp.join("desktop-runtime.json");

    // 1. On-disk desktop-runtime.json honestly reports desktop_ai_cli_only with null mcpHttpUrl/wsUrl
    let raw = std::fs::read_to_string(&runtime_path).unwrap();
    let parsed: DesktopRuntimeFile = serde_json::from_str(&raw).unwrap();
    assert_eq!(parsed.version, 1);
    assert_eq!(parsed.app, "pixelogy");
    assert_eq!(parsed.pid, std::process::id());
    assert!(parsed.started_at.ends_with('Z'));
    assert_eq!(parsed.bridge_mode, "desktop_ai_cli_only");
    assert!(parsed.ws_url.is_none());
    assert!(parsed.mcp_http_url.is_none());
    assert_eq!(
        parsed.http_base_url.as_deref(),
        Some(format!("http://127.0.0.1:{port}").as_str())
    );
    assert_eq!(parsed.handoff_token.len(), 64);
    assert_eq!(parsed.privacy_mode, PrivacyTier::MetricsOnlyRedaction);
    assert!(parsed.protocols.iter().any(|p| p == "bioimg"));

    // 2. Live /health endpoint responds 200 for loopback Host and 403 for forged Host
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    let mut s_ok = TcpStream::connect_timeout(&addr, Duration::from_secs(1)).unwrap();
    s_ok.write_all(
        format!("GET /health HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n")
            .as_bytes(),
    )
    .unwrap();
    let mut ok_resp = String::new();
    s_ok.read_to_string(&mut ok_resp).unwrap();
    assert!(ok_resp.starts_with("HTTP/1.1 200 OK"));
    assert!(ok_resp.contains("\"ok\":true"));

    let mut s_bad = TcpStream::connect_timeout(&addr, Duration::from_secs(1)).unwrap();
    s_bad
        .write_all(b"GET /health HTTP/1.1\r\nHost: evil.example\r\nConnection: close\r\n\r\n")
        .unwrap();
    let mut bad_resp = String::new();
    s_bad.read_to_string(&mut bad_resp).unwrap();
    assert!(bad_resp.starts_with("HTTP/1.1 403 Forbidden"));

    // 3. Second registration sees the live healthy server and DOES NOT clobber desktop-runtime.json
    let handle2 = register_desktop_runtime_managed(&tmp, 0, PrivacyTier::OpenLocalDefault).unwrap();
    assert!(!handle2.info.owned_runtime_file);
    assert_eq!(handle2.info.port, port);
    drop(handle2);
    assert!(
        runtime_path.is_file(),
        "Dropping non-owning handle must NOT delete live server's desktop-runtime.json"
    );

    // 4. Shutting down owning handle unlinks desktop-runtime.json
    handle1.shutdown_and_cleanup();
    assert!(
        !runtime_path.is_file(),
        "Owning handle must unlink desktop-runtime.json on exit"
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn test_asset_store_eviction_unload_distinct_paths_crop_bounds_and_cors() {
    let tmp = unique_temp_dir("store_cors_reg");
    std::fs::create_dir_all(&tmp).unwrap();

    // 1. Two distinct paths with identical pixels get distinct full-SHA256 asset_ids
    let tif_bytes = encode_tiff_u16(8, 8, 1, &[42u16; 64], None).unwrap();
    let p1 = tmp.join("copy_a.tif");
    let p2 = tmp.join("copy_b.tif");
    std::fs::write(&p1, &tif_bytes).unwrap();
    std::fs::write(&p2, &tif_bytes).unwrap();

    // Small cache budget (160 bytes -> fits one 128-byte 8x8 u16 image, evicts first on second load)
    let small_store = AssetStore::with_max_cache_bytes(160);
    let r1 = small_store.load_path(&p1).unwrap();
    let r2 = small_store.load_path(&p2).unwrap();
    assert_ne!(r1.asset_id, r2.asset_id);
    assert!(r1.asset_id.len() > 64); // "asset-" + full 64-char SHA-256
    assert!(
        small_store.get_asset(&r1.asset_id).is_none(),
        "LRU byte budget must evict oldest asset"
    );
    assert!(small_store.get_asset(&r2.asset_id).is_some());

    // 2. Explicit unload frees RAM and makes bioimg:// return 404
    assert!(small_store.unload_asset(&r2.asset_id).unwrap());
    assert_eq!(small_store.cached_bytes().unwrap(), 0);
    let gone_req = Request::builder()
        .method(Method::GET)
        .uri(format!("bioimg://localhost/plane/{}", r2.asset_id))
        .body(Vec::new())
        .unwrap();
    assert_eq!(
        handle_bioimg_request(&small_store, &gone_req).status(),
        StatusCode::NOT_FOUND
    );

    // 3. Truncated plane in crop_plane_le_bytes rejected cleanly before allocating
    let truncated = ImagePlane {
        c: 0,
        z: 0,
        t: 0,
        width: 1000,
        height: 1000,
        samples_per_pixel: 3,
        source_pixel_type: PixelType::U16,
        effective_bit_depth: 16,
        pixels: PixelBuffer::U16(vec![0u16; 4]),
        label: None,
    };
    assert!(matches!(
        crop_plane_le_bytes(&truncated, 0, 0, 512, 512),
        Err(DesktopError::BadRequest(_))
    ));

    // 4. CORS reflects trusted Tauri/dev origins and omits ACAO for untrusted origins (never `*`)
    let store = AssetStore::new();
    let loaded = store.load_path(&p1).unwrap();
    let trusted_req = Request::builder()
        .method(Method::GET)
        .uri(format!("bioimg://localhost/plane/{}", loaded.asset_id))
        .header("Origin", "tauri://localhost")
        .body(Vec::new())
        .unwrap();
    let trusted_resp = handle_bioimg_request(&store, &trusted_req);
    assert_eq!(
        trusted_resp
            .headers()
            .get("access-control-allow-origin")
            .and_then(|v| v.to_str().ok()),
        Some("tauri://localhost")
    );

    let untrusted_req = Request::builder()
        .method(Method::GET)
        .uri(format!("bioimg://localhost/plane/{}", loaded.asset_id))
        .header("Origin", "https://evil.example")
        .body(Vec::new())
        .unwrap();
    let untrusted_resp = handle_bioimg_request(&store, &untrusted_req);
    assert_eq!(
        untrusted_resp.status(),
        StatusCode::FORBIDDEN,
        "Untrusted Origin must be rejected with 403 Forbidden"
    );
    assert!(
        untrusted_resp
            .headers()
            .get("access-control-allow-origin")
            .is_none(),
        "Untrusted Origin must NEVER receive Access-Control-Allow-Origin"
    );

    // 5. Verify tauri.conf.json CSP covers tightened BioSuite/local AI endpoints & V2 fileAssociations
    let conf_raw = include_str!("../tauri.conf.json");
    let conf: serde_json::Value = serde_json::from_str(conf_raw).unwrap();
    let csp = conf["app"]["security"]["csp"].as_str().unwrap();
    assert!(csp.contains("http://localhost:11434"));
    assert!(csp.contains("http://127.0.0.1:11434"));
    assert!(csp.contains("http://localhost:1234"));
    assert!(csp.contains("http://localhost:8000"));
    assert!(csp.contains("http://127.0.0.1:47851"));
    assert!(csp.contains("ws://127.0.0.1:47851"));
    assert!(csp.contains("http://127.0.0.1:47841"));
    assert!(csp.contains("http://127.0.0.1:47831"));
    assert!(
        !csp.contains("127.0.0.1:*"),
        "CSP connect-src must not wildcard all loopback ports"
    );
    assert!(csp.contains("https://bioimg.localhost"));
    assert!(csp.contains("ipc:"));
    assert!(csp.contains("https://api.anthropic.com"));
    assert!(csp.contains("https://api.openai.com"));
    assert!(csp.contains("https://generativelanguage.googleapis.com"));
    assert!(csp.contains("https://openrouter.ai"));
    assert!(csp.contains("https://api.github.com"));
    assert!(csp.contains("media-src 'self' blob:"));

    let assocs = conf["bundle"]["fileAssociations"].as_array().unwrap();
    let find_mime = |ext: &str| -> Option<&str> {
        assocs.iter().find_map(|entry| {
            let exts = entry["ext"].as_array()?;
            if exts.iter().any(|e| e.as_str() == Some(ext)) {
                entry["mimeType"].as_str()
            } else {
                None
            }
        })
    };
    assert_eq!(find_mime("png"), Some("image/png"));
    assert_eq!(find_mime("jpg"), Some("image/jpeg"));
    assert_eq!(find_mime("jpeg"), Some("image/jpeg"));
    assert_eq!(find_mime("gif"), Some("image/gif"));
    for v2_ext in [
        "nd2", "lif", "scn", "lsm", "oir", "vsi", "oib", "dcm", "nii", "avi",
    ] {
        assert!(
            find_mime(v2_ext).is_some(),
            "Missing V2 fileAssociation for .{v2_ext}"
        );
    }
    assert_eq!(conf["app"]["withGlobalTauri"].as_bool(), Some(true));
    assert_eq!(conf["app"]["windows"][0]["center"].as_bool(), Some(true));
    assert_eq!(
        conf["app"]["windows"][0]["dragDropEnabled"].as_bool(),
        Some(false)
    );
    assert_eq!(
        conf["app"]["windows"][0]["titleBarStyle"].as_str(),
        Some("Overlay")
    );
    let caps_raw = include_str!("../capabilities/default.json");
    let caps: serde_json::Value = serde_json::from_str(caps_raw).unwrap();
    let perms: Vec<&str> = caps["permissions"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|v| v.as_str())
        .collect();
    assert!(perms.contains(&"core:window:allow-start-dragging"));
    assert!(perms.contains(&"core:window:allow-internal-toggle-maximize"));
    assert!(perms.contains(&"core:window:allow-minimize"));
    assert!(perms.contains(&"core:window:allow-close"));

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn test_phase_b_loopback_ai_cli_endpoints_claude_unwrap_and_save_export() {
    let tmp = unique_temp_dir("phase_b_bridge");
    let privacy = PrivacyState::new(PrivacyTier::OpenLocalDefault);
    let mut handle =
        register_desktop_runtime_managed_with_privacy(&tmp, 0, privacy.clone()).unwrap();
    let port = handle.info.port;
    let token = std::fs::read_to_string(&handle.info.token_path)
        .unwrap()
        .trim()
        .to_string();
    let addr = SocketAddr::from(([127, 0, 0, 1], port));

    let send_raw = |req: &str| -> String {
        let mut s = TcpStream::connect_timeout(&addr, Duration::from_secs(1)).unwrap();
        s.write_all(req.as_bytes()).unwrap();
        let mut out = String::new();
        s.read_to_string(&mut out).unwrap();
        out
    };

    // 1. Missing bearer token on /api/ai-cli/status -> 401
    let unauth = send_raw(&format!(
        "GET /api/ai-cli/status HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n"
    ));
    assert!(unauth.starts_with("HTTP/1.1 401 Unauthorized"));

    // 2. Valid bearer token + trusted origin on /api/ai-cli/status -> 200 with tools + authenticated_hint
    let status_resp = send_raw(&format!(
        "GET /api/ai-cli/status HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nOrigin: tauri://localhost\r\nAuthorization: Bearer {token}\r\nConnection: close\r\n\r\n"
    ));
    assert!(status_resp.starts_with("HTTP/1.1 200 OK"));
    assert!(status_resp.contains("Access-Control-Allow-Origin: tauri://localhost"));
    assert!(status_resp.contains("\"authenticated_hint\""));

    // 3. Untrusted cross-site Origin -> 403
    let evil_origin = send_raw(&format!(
        "GET /api/ai-cli/status HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nOrigin: https://evil.example\r\nAuthorization: Bearer {token}\r\nConnection: close\r\n\r\n"
    ));
    assert!(evil_origin.starts_with("HTTP/1.1 403 Forbidden"));

    // 4. Live PrivacyState escalation blocks POST /api/ai-cli for cloud CLI with 403
    privacy.set(PrivacyTier::AirgappedLocalOnly).unwrap();
    let post_body = serde_json::json!({
        "tool": "claude",
        "prompt": "Summarize lanes",
        "privacy_tier": "open_local_default",
        "dry_run": true
    })
    .to_string();
    let blocked_post = send_raw(&format!(
        "POST /api/ai-cli HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {token}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        post_body.len(),
        post_body
    ));
    assert!(blocked_post.starts_with("HTTP/1.1 403 Forbidden"));
    assert!(blocked_post.contains("PRIVACY_AIRGAPPED_BLOCKED"));

    // 5. Claude JSON envelope unwrapping
    let envelope =
        r#"{"type":"result","subtype":"success","result":"Linear R2 = 0.9994 across lanes 1-6."}"#;
    assert_eq!(
        unwrap_claude_json_stdout(envelope),
        "Linear R2 = 0.9994 across lanes 1-6."
    );
    assert_eq!(unwrap_claude_json_stdout("plain text"), "plain text");

    // 6. save_export_file atomic write + system-dir path rejection
    let dest = tmp.join("exports/figure_table.tsv");
    let b64 = "bGFuZQlhcmVhCjEJMTIzNDUK"; // "lane\tarea\n1\t12345\n"
    let saved = save_export_file("figure_table.tsv", b64, Some(dest.to_str().unwrap())).unwrap();
    assert_eq!(saved.byte_len, 18);
    assert_eq!(
        std::fs::read_to_string(&saved.path).unwrap(),
        "lane\tarea\n1\t12345\n"
    );

    let bad_dest = save_export_file("evil.txt", b64, Some("/etc/pixelogy_evil_test.txt"));
    assert!(matches!(bad_dest, Err(DesktopError::BadRequest(_))));

    // 7. Native dialog picked-path atomic write & filename sanitization
    assert_eq!(
        pixelogy_desktop_lib::bridge::sanitize_export_filename("../../weird/name\n.tsv"),
        "name.tsv"
    );
    assert_eq!(
        pixelogy_desktop_lib::bridge::sanitize_export_filename(".."),
        "pixelogy-export.bin"
    );
    let picked = tmp.join("chosen_folder/custom_name.tsv");
    let picked_saved =
        pixelogy_desktop_lib::bridge::write_export_bytes_to_picked_path(&picked, b64).unwrap();
    assert_eq!(picked_saved.path, picked.to_string_lossy());
    assert_eq!(
        std::fs::read_to_string(&picked).unwrap(),
        "lane\tarea\n1\t12345\n"
    );

    handle.shutdown_and_cleanup();
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn test_bioimg_pyramid_protocol_and_get_pyramid_levels() {
    use pixelogy_codecs::tiff_io::{encode_tiff_pages, TiffWritePage, COMPRESSION_NONE};
    use std::collections::BTreeMap;

    let tmp = unique_temp_dir("pyramid_streaming");
    std::fs::create_dir_all(&tmp).unwrap();

    // Build a 2-level tiled Aperio SVS pyramid on disk (Level 0: 8x8, Level 1: 4x4)
    let tile_rgb = |r: u8, g: u8, b: u8| -> Vec<u8> {
        let mut v = Vec::with_capacity(4 * 4 * 3);
        for _ in 0..16 {
            v.extend_from_slice(&[r, g, b]);
        }
        v
    };
    let l0 = TiffWritePage {
        width: 8,
        height: 8,
        bits_per_sample: 8,
        samples_per_pixel: 3,
        sample_format: 1,
        photometric: 2,
        compression: COMPRESSION_NONE,
        predictor: 1,
        description: Some("Aperio Image Library v12.0|MPP = 0.5".to_string()),
        raw_strip_data: Vec::new(),
        tile_size: Some((4, 4)),
        tiles: Some(vec![
            tile_rgb(11, 22, 33),
            tile_rgb(44, 55, 66),
            tile_rgb(77, 88, 99),
            tile_rgb(111, 122, 133),
        ]),
        extra_tags: BTreeMap::new(),
        sub_ifds: Vec::new(),
    };
    let l1 = TiffWritePage {
        width: 4,
        height: 4,
        bits_per_sample: 8,
        samples_per_pixel: 3,
        sample_format: 1,
        photometric: 2,
        compression: COMPRESSION_NONE,
        predictor: 1,
        description: Some("Aperio Image Library v12.0 -> 4x4".to_string()),
        raw_strip_data: Vec::new(),
        tile_size: Some((4, 4)),
        tiles: Some(vec![tile_rgb(201, 202, 203)]),
        extra_tags: BTreeMap::new(),
        sub_ifds: Vec::new(),
    };
    let svs_path = tmp.join("multires.svs");
    std::fs::write(&svs_path, encode_tiff_pages(&[l0, l1], false).unwrap()).unwrap();

    let store = AssetStore::new();
    let loaded = store.load_path(&svs_path).unwrap();

    // 1. Inspect available pyramid levels
    let levels = store.get_pyramid_levels(&loaded.asset_id).unwrap();
    assert_eq!(levels.len(), 2);
    assert_eq!(
        (levels[0].level, levels[0].width, levels[0].height),
        (0, 8, 8)
    );
    assert_eq!(
        (levels[1].level, levels[1].width, levels[1].height),
        (1, 4, 4)
    );
    assert!((levels[1].downsample - 2.0).abs() < 1e-6);

    // 2. Fetch Level-0 tile (1, 1) via `bioimg://pyramid/{asset_id}/{level}/{tx}/{ty}?tile_size=4`
    let req_l0 = Request::builder()
        .method(Method::GET)
        .uri(format!(
            "bioimg://pyramid/{}/0/1/1?tile_size=4",
            loaded.asset_id
        ))
        .header("Origin", "tauri://localhost")
        .body(Vec::new())
        .unwrap();
    let resp_l0 = handle_bioimg_request(&store, &req_l0);
    assert_eq!(resp_l0.status(), StatusCode::OK);
    assert_eq!(resp_l0.body(), &tile_rgb(111, 122, 133));
    assert_eq!(
        resp_l0
            .headers()
            .get("X-Pixelogy-Width")
            .and_then(|v| v.to_str().ok()),
        Some("4")
    );
    assert_eq!(
        resp_l0
            .headers()
            .get("X-Pixelogy-Height")
            .and_then(|v| v.to_str().ok()),
        Some("4")
    );
    assert_eq!(
        resp_l0
            .headers()
            .get("X-Pixelogy-Channels")
            .and_then(|v| v.to_str().ok()),
        Some("3")
    );
    assert_eq!(
        resp_l0
            .headers()
            .get("X-Pixelogy-Dtype")
            .and_then(|v| v.to_str().ok()),
        Some("uint8")
    );
    assert_eq!(
        resp_l0
            .headers()
            .get("X-Pixelogy-Level")
            .and_then(|v| v.to_str().ok()),
        Some("0")
    );
    assert_eq!(
        resp_l0
            .headers()
            .get("X-Pixelogy-Downsample")
            .and_then(|v| v.to_str().ok()),
        Some("1.000000")
    );
    assert_eq!(
        resp_l0
            .headers()
            .get("access-control-allow-origin")
            .and_then(|v| v.to_str().ok()),
        Some("tauri://localhost")
    );

    // 3. Fetch Level-1 tile (0, 0) via `bioimg://localhost/pyramid/{asset_id}/1/0/0?tile_size=4`
    let req_l1 = Request::builder()
        .method(Method::GET)
        .uri(format!(
            "bioimg://localhost/pyramid/{}/1/0/0?tile_size=4",
            loaded.asset_id
        ))
        .body(Vec::new())
        .unwrap();
    let resp_l1 = handle_bioimg_request(&store, &req_l1);
    assert_eq!(resp_l1.status(), StatusCode::OK);
    assert_eq!(resp_l1.body(), &tile_rgb(201, 202, 203));
    assert_eq!(
        resp_l1
            .headers()
            .get("X-Pixelogy-Level")
            .and_then(|v| v.to_str().ok()),
        Some("1")
    );
    assert_eq!(
        resp_l1
            .headers()
            .get("X-Pixelogy-Downsample")
            .and_then(|v| v.to_str().ok()),
        Some("2.000000")
    );

    // 4. Out-of-bounds level/tile -> 404, invalid tile_size -> 400
    let oob_level = Request::builder()
        .method(Method::GET)
        .uri(format!(
            "bioimg://pyramid/{}/5/0/0?tile_size=4",
            loaded.asset_id
        ))
        .body(Vec::new())
        .unwrap();
    assert_eq!(
        handle_bioimg_request(&store, &oob_level).status(),
        StatusCode::NOT_FOUND
    );

    let oob_tile = Request::builder()
        .method(Method::GET)
        .uri(format!(
            "bioimg://pyramid/{}/0/9/9?tile_size=4",
            loaded.asset_id
        ))
        .body(Vec::new())
        .unwrap();
    assert_eq!(
        handle_bioimg_request(&store, &oob_tile).status(),
        StatusCode::NOT_FOUND
    );

    let bad_size = Request::builder()
        .method(Method::GET)
        .uri(format!(
            "bioimg://pyramid/{}/0/0/0?tile_size=9999",
            loaded.asset_id
        ))
        .body(Vec::new())
        .unwrap();
    assert_eq!(
        handle_bioimg_request(&store, &bad_size).status(),
        StatusCode::BAD_REQUEST
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn test_adversarial_desktop_security_and_wire_hardening() {
    let tmp = unique_temp_dir("adv_sec_hardening");
    std::fs::create_dir_all(&tmp).unwrap();

    // 1. PrivacyState startup floor monotonicity + desktop-runtime.json sync + audit log
    let runtime_dir = tmp.join("runtime_floor");
    let privacy_airgap =
        PrivacyState::new(PrivacyTier::AirgappedLocalOnly).with_runtime_dir(runtime_dir.clone());
    assert_eq!(privacy_airgap.env_floor(), PrivacyTier::AirgappedLocalOnly);
    assert!(matches!(
        privacy_airgap.set(PrivacyTier::OpenLocalDefault),
        Err(DesktopError::PrivacyBlocked { ref code, .. }) if code == "PRIVACY_DOWNGRADE_BLOCKED"
    ));
    assert!(matches!(
        privacy_airgap.set(PrivacyTier::MetricsOnlyRedaction),
        Err(DesktopError::PrivacyBlocked { ref code, .. }) if code == "PRIVACY_DOWNGRADE_BLOCKED"
    ));
    assert_eq!(
        privacy_airgap.get().unwrap(),
        PrivacyTier::AirgappedLocalOnly
    );
    let audit_raw = std::fs::read_to_string(runtime_dir.join("mcp-audit.jsonl")).unwrap();
    assert!(audit_raw.contains("blocked_below_env_floor"));

    // Escalation from Open -> MetricsOnly syncs owned desktop-runtime.json & logs tier change
    let sync_dir = tmp.join("runtime_sync");
    let privacy_open =
        PrivacyState::new(PrivacyTier::OpenLocalDefault).with_runtime_dir(sync_dir.clone());
    let mut handle_sync =
        register_desktop_runtime_managed_with_privacy(&sync_dir, 0, privacy_open.clone()).unwrap();
    privacy_open.set(PrivacyTier::MetricsOnlyRedaction).unwrap();
    let synced_rt: DesktopRuntimeFile = serde_json::from_str(
        &std::fs::read_to_string(sync_dir.join("desktop-runtime.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(synced_rt.privacy_mode, PrivacyTier::MetricsOnlyRedaction);
    // Privacy tier persisted to 0600 privacy-policy.json and reloaded at startup as floor!
    let policy_path = sync_dir.join("privacy-policy.json");
    assert!(policy_path.is_file());
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(
            std::fs::metadata(&policy_path)
                .unwrap()
                .permissions()
                .mode()
                & 0o777,
            0o600
        );
    }
    let reloaded =
        PrivacyState::new(PrivacyTier::OpenLocalDefault).with_runtime_dir(sync_dir.clone());
    assert_eq!(reloaded.get().unwrap(), PrivacyTier::MetricsOnlyRedaction);
    assert_eq!(reloaded.env_floor(), PrivacyTier::MetricsOnlyRedaction);
    assert!(matches!(
        reloaded.set(PrivacyTier::OpenLocalDefault),
        Err(DesktopError::PrivacyBlocked { ref code, .. }) if code == "PRIVACY_DOWNGRADE_BLOCKED"
    ));
    let sync_audit = std::fs::read_to_string(sync_dir.join("mcp-audit.jsonl")).unwrap();
    assert!(sync_audit.contains("tier_updated"));
    handle_sync.shutdown_and_cleanup();

    // 2. OLLAMA_HOST userinfo & URL parsing hardening
    assert_eq!(
        validate_loopback_ollama_host("http://127.0.0.1:11434").as_deref(),
        Some("http://127.0.0.1:11434")
    );
    assert_eq!(
        validate_loopback_ollama_host("http://localhost:11435").as_deref(),
        Some("http://localhost:11435")
    );
    assert_eq!(
        validate_loopback_ollama_host("127.0.0.1").as_deref(),
        Some("http://127.0.0.1:11434")
    );
    for bad_host in [
        "http://127.0.0.1:x@remote.example:11434",
        "http://localhost@evil.example:11434",
        "https://127.0.0.1:11434",
        "http://127.0.0.1:11434/extra/path",
        "http://127.0.0.1:0",
        "http://127.0.0.1:99999",
        "http://remote.example:11434",
        "",
    ] {
        assert!(
            validate_loopback_ollama_host(bad_host).is_none(),
            "OLLAMA_HOST '{bad_host}' must be rejected"
        );
    }

    // 3. Base64 embedded pixel detection catches TIFF LE/BE, BigTIFF LE/BE, PNG, JPEG, GIF, WebP, CZI
    let b64_pad = |prefix: &[u8]| -> String {
        let mut raw = prefix.to_vec();
        raw.resize(96, 0x42);
        base64::engine::general_purpose::STANDARD.encode(raw)
    };
    for (name, header) in [
        ("tiff_le", b"II*\0\x08\x00\x00\x00".as_slice()),
        ("tiff_be", b"MM\0*\x00\x00\x00\x08".as_slice()),
        ("bigtiff_le", b"II+\0\x08\x00\x00\x00".as_slice()),
        ("bigtiff_be", b"MM\0+\x00\x08\x00\x00".as_slice()),
        ("png", b"\x89PNG\r\n\x1a\n".as_slice()),
        ("jpeg", b"\xff\xd8\xff\xe0\x00\x10JFIF".as_slice()),
        ("gif89a", b"GIF89a\x01\x00\x01\x00".as_slice()),
        ("webp", b"RIFF\x24\x00\x00\x00WEBPVP8 ".as_slice()),
        ("czi", b"ZISRAWFILE\x00\x00".as_slice()),
    ] {
        let payload = format!("Analyze this image: {}", b64_pad(header));
        assert!(
            prompt_contains_embedded_pixels(&payload),
            "Failed to detect base64 {name} payload"
        );
    }
    assert!(!prompt_contains_embedded_pixels(
        "Lane 1 AUC = 12450.2, R2 = 0.9993, saturated_pixels = 0"
    ));

    // 4. Export filename sanitization, pre-create_dir_all ancestor check, base64 pre-decode limit
    assert_eq!(sanitize_export_filename(".bashrc"), "bashrc");
    assert_eq!(sanitize_export_filename("...hidden.tsv"), "hidden.tsv");
    assert_eq!(
        sanitize_export_filename("a<b>c:d\"e|f?g*h.tsv"),
        "abcdefgh.tsv"
    );
    for reserved in [
        "CON", "con.txt", "NUL.tsv", "PRN.png", "AUX", "COM1.tif", "com9", "LPT1.pdf", "lpt9.svg",
    ] {
        assert_eq!(
            sanitize_export_filename(reserved),
            "pixelogy-export.bin",
            "Windows reserved name '{reserved}' must be rejected"
        );
    }
    let bad_root = format!(
        "/nonexistent_pixelogy_escape_{}/sub/out.txt",
        std::process::id()
    );
    assert!(matches!(
        save_export_file("out.txt", "aGVsbG8=", Some(&bad_root)),
        Err(DesktopError::BadRequest(_))
    ));
    assert!(
        !std::path::Path::new(&format!(
            "/nonexistent_pixelogy_escape_{}",
            std::process::id()
        ))
        .exists(),
        "save_export_file must validate ancestor BEFORE create_dir_all"
    );
    let traversal = format!("{}/sub/../../etc/evil.txt", tmp.display());
    assert!(matches!(
        save_export_file("evil.txt", "aGVsbG8=", Some(&traversal)),
        Err(DesktopError::BadRequest(_))
    ));
    assert!(validate_export_base64_len("aGVsbG8=").is_ok());

    // 5. Concurrent ensure_mcp_token atomic hard_link race produces identical token for all threads
    let token_dir = tmp.join("token_race");
    let mut threads = Vec::new();
    for _ in 0..8 {
        let dir = token_dir.clone();
        threads.push(std::thread::spawn(move || {
            ensure_mcp_token(&dir).unwrap().1
        }));
    }
    let tokens: Vec<String> = threads.into_iter().map(|t| t.join().unwrap()).collect();
    assert_eq!(tokens[0].len(), 64);
    for tok in &tokens {
        assert_eq!(
            tok, &tokens[0],
            "All concurrent launchers must agree on mcp-token"
        );
    }

    // 6. Bridge HTTP hardening: wire compat, duplicate headers/TE -> 400, CORS port allowlist, Slowloris isolation
    let bridge_dir = tmp.join("bridge_hardening");
    let privacy = PrivacyState::new(PrivacyTier::OpenLocalDefault);
    let mut handle =
        register_desktop_runtime_managed_with_privacy(&bridge_dir, 0, privacy).unwrap();
    let port = handle.info.port;
    let token = std::fs::read_to_string(&handle.info.token_path)
        .unwrap()
        .trim()
        .to_string();
    let addr = SocketAddr::from(([127, 0, 0, 1], port));

    let send_raw = |req: &str| -> String {
        let mut s = TcpStream::connect_timeout(&addr, Duration::from_secs(1)).unwrap();
        let _ = s.set_read_timeout(Some(Duration::from_secs(2)));
        s.write_all(req.as_bytes()).unwrap();
        let mut out = String::new();
        let _ = s.read_to_string(&mut out);
        out
    };

    // 6a. /api/ai-cli/status emits BOTH `tools` and `detectedClis`
    let status_resp = send_raw(&format!(
        "GET /api/ai-cli/status HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {token}\r\nConnection: close\r\n\r\n"
    ));
    assert!(status_resp.starts_with("HTTP/1.1 200 OK"));
    let (_, status_body) = status_resp.split_once("\r\n\r\n").unwrap();
    let status_json: serde_json::Value = serde_json::from_str(status_body).unwrap();
    assert!(status_json["tools"].is_array());
    assert!(status_json["detectedClis"].is_array());
    assert_eq!(status_json["detectedClis"].as_array().unwrap().len(), 4);

    // 6b. POST /api/ai-cli accepts camelCase TS wire fields (`cli`, `systemPrompt`, `privacyTier`, `dryRun`)
    //     and emits BOTH `stdout` and `text`
    let camel_body = serde_json::json!({
        "cli": "ollama",
        "prompt": "Summarize blot QC",
        "systemPrompt": "Be concise",
        "privacyTier": "open_local_default",
        "dryRun": true
    })
    .to_string();
    let camel_resp = send_raw(&format!(
        "POST /api/ai-cli HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {token}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        camel_body.len(),
        camel_body
    ));
    assert!(
        camel_resp.starts_with("HTTP/1.1 200 OK"),
        "resp={camel_resp}"
    );
    let (_, camel_resp_body) = camel_resp.split_once("\r\n\r\n").unwrap();
    let camel_json: serde_json::Value = serde_json::from_str(camel_resp_body).unwrap();
    assert_eq!(camel_json["tool"].as_str(), Some("ollama"));
    assert!(camel_json.get("stdout").is_some());
    assert!(camel_json.get("text").is_some());

    // 6b2. POST /api/ai-cli explicitly rejects imagePreviewBase64 with 400 Bad Request
    let preview_b64_body = serde_json::json!({
        "cli": "ollama",
        "prompt": "Inspect preview",
        "imagePreviewBase64": "iVBORw0KGgoAAAANSUhEUg==",
        "dryRun": true
    })
    .to_string();
    let preview_b64_resp = send_raw(&format!(
        "POST /api/ai-cli HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {token}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        preview_b64_body.len(),
        preview_b64_body
    ));
    assert!(
        preview_b64_resp.starts_with("HTTP/1.1 400 Bad Request"),
        "imagePreviewBase64 must be explicitly rejected with 400, got: {preview_b64_resp}"
    );
    assert_eq!(camel_json["args"][1].as_str(), Some("qwen2.5vl:7b"));

    // 6c. Duplicate Host / Origin / Authorization / Content-Length and Transfer-Encoding -> 400
    for bad_req in [
        format!("GET /health HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nHost: 127.0.0.1:{port}\r\n\r\n"),
        format!("GET /health HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nOrigin: tauri://localhost\r\nOrigin: tauri://localhost\r\n\r\n"),
        format!("GET /health HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer a\r\nAuthorization: Bearer b\r\n\r\n"),
        format!("POST /api/ai-cli HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Length: 2\r\nContent-Length: 2\r\n\r\n{{}}"),
        format!("POST /api/ai-cli HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n"),
    ] {
        let resp = send_raw(&bad_req);
        assert!(
            resp.starts_with("HTTP/1.1 400 Bad Request"),
            "Expected 400 for malformed/duplicate headers, got: {resp}"
        );
    }

    // 6d. Restricted loopback CORS ports: arbitrary ports rejected, BioSuite ports allowed
    assert!(!is_allowed_loopback_origin_for_port(
        "http://localhost:9999",
        port
    ));
    assert!(!is_allowed_loopback_origin_for_port(
        "http://127.0.0.1:12345",
        port
    ));
    assert!(!is_allowed_loopback_origin_for_port(
        "http://localhost",
        port
    ));
    assert!(is_allowed_loopback_origin_for_port(
        "http://127.0.0.1:47841",
        port
    ));
    assert!(is_allowed_loopback_origin_for_port(
        "tauri://localhost",
        port
    ));
    let bad_cors = send_raw(&format!(
        "GET /health HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nOrigin: http://localhost:9999\r\nConnection: close\r\n\r\n"
    ));
    assert!(bad_cors.starts_with("HTTP/1.1 403 Forbidden"));

    // 6e. Slowloris connection must NOT stall concurrent /health requests
    let mut slowloris = TcpStream::connect_timeout(&addr, Duration::from_secs(1)).unwrap();
    slowloris.write_all(b"GET /health HTTP/1.1\r\n").unwrap();
    let fast_health = send_raw(&format!(
        "GET /health HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n"
    ));
    assert!(fast_health.starts_with("HTTP/1.1 200 OK"));
    drop(slowloris);
    handle.shutdown_and_cleanup();

    // 7. Foreign /health server without `"app":"pixelogy"` is NOT adopted
    let foreign_listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let foreign_port = foreign_listener.local_addr().unwrap().port();
    let foreign_thread = std::thread::spawn(move || {
        if let Ok((mut s, _)) = foreign_listener.accept() {
            let mut buf = [0u8; 256];
            let _ = s.read(&mut buf);
            let body = r#"{"ok":true,"app":"not-pixelogy"}"#;
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = s.write_all(resp.as_bytes());
        }
    });
    let foreign_dir = tmp.join("foreign_health");
    std::fs::create_dir_all(&foreign_dir).unwrap();
    let fake_rt = DesktopRuntimeFile {
        version: 1,
        app: "pixelogy".to_string(),
        app_version: "0.1.0".to_string(),
        pid: 999_999,
        started_at: "2026-01-01T00:00:00Z".to_string(),
        ws_url: Some(format!("ws://127.0.0.1:{foreign_port}")),
        mcp_http_url: Some(format!("http://127.0.0.1:{foreign_port}/mcp")),
        http_base_url: Some(format!("http://127.0.0.1:{foreign_port}")),
        bridge_mode: "mcp_http".to_string(),
        handoff_token: "a".repeat(64),
        privacy_mode: PrivacyTier::OpenLocalDefault,
        protocols: vec!["bioimg".to_string()],
    };
    std::fs::write(
        foreign_dir.join("desktop-runtime.json"),
        serde_json::to_vec(&fake_rt).unwrap(),
    )
    .unwrap();
    let mut own_handle =
        register_desktop_runtime_managed(&foreign_dir, 0, PrivacyTier::OpenLocalDefault).unwrap();
    assert!(
        own_handle.info.owned_runtime_file,
        "Must NOT adopt a foreign /health server lacking app=pixelogy"
    );
    assert_ne!(own_handle.info.port, foreign_port);
    own_handle.shutdown_and_cleanup();
    let _ = foreign_thread.join();

    // 8. validate_local_image_path rejects non-image extensions and non-image headers
    let secret_txt = tmp.join("secret.txt");
    std::fs::write(&secret_txt, b"TOP SECRET TOKEN").unwrap();
    let fake_png = tmp.join("fake.png");
    std::fs::write(&fake_png, b"NOT A REAL PNG HEADER").unwrap();
    for bad_img in [&secret_txt, &fake_png] {
        let res = run_personal_ai_cli_with_policy(
            &PersonalAiCliRequest {
                tool: "ollama".to_string(),
                prompt: "Inspect".to_string(),
                system_prompt: None,
                model: Some("qwen2.5-vl".to_string()),
                effort: None,
                privacy_tier: PrivacyTier::OpenLocalDefault,
                has_image_attachment: true,
                image_path: Some(bad_img.to_string_lossy().to_string()),
                attachments: Vec::new(),
                timeout_ms: None,
                dry_run: true,
            },
            PrivacyTier::OpenLocalDefault,
            Some(&tmp),
        );
        assert!(
            matches!(res, Err(DesktopError::BadRequest(_))),
            "Expected non-image path '{}' to be rejected",
            bad_img.display()
        );
    }

    // 9. Non-TIFF assets serve pyramid tiles from cached RAM without re-reading disk,
    //    and BioimgConcurrencyLimiter enforces queue saturation cleanly.
    let png_path = tmp.join("cached_only.png");
    // Minimal valid 1x1 RGB PNG
    let minimal_png: &[u8] = &[
        0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00, 0x00, 0x0D, 0x49, 0x48, 0x44,
        0x52, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x02, 0x00, 0x00, 0x00, 0x90,
        0x77, 0x53, 0xDE, 0x00, 0x00, 0x00, 0x0C, 0x49, 0x44, 0x41, 0x54, 0x08, 0xD7, 0x63, 0xF8,
        0xCF, 0xC0, 0x00, 0x00, 0x03, 0x01, 0x01, 0x00, 0x18, 0xDD, 0x8D, 0xB0, 0x00, 0x00, 0x00,
        0x00, 0x49, 0x45, 0x4E, 0x44, 0xAE, 0x42, 0x60, 0x82,
    ];
    std::fs::write(&png_path, minimal_png).unwrap();
    let store = AssetStore::new();
    let loaded_png = store.load_path(&png_path).unwrap();
    // Delete the PNG on disk — cached RAM serving must still succeed!
    std::fs::remove_file(&png_path).unwrap();
    let levels = store.get_pyramid_levels(&loaded_png.asset_id).unwrap();
    assert_eq!(levels.len(), 1);
    let png_tile_req = Request::builder()
        .method(Method::GET)
        .uri(format!(
            "bioimg://pyramid/{}/0/0/0?tile_size=16",
            loaded_png.asset_id
        ))
        .body(Vec::new())
        .unwrap();
    let png_tile_resp = handle_bioimg_request(&store, &png_tile_req);
    assert_eq!(png_tile_resp.status(), StatusCode::OK);
    assert_eq!(png_tile_resp.body().len(), 3);

    // Concurrency limiter saturation -> 503 Service Unavailable
    let limiter = BioimgConcurrencyLimiter::new(1, 1);
    let _p1 = limiter.try_enqueue().unwrap();
    assert!(limiter.try_enqueue().is_none());
    let overloaded_resp = build_service_unavailable_response(&png_tile_req);
    assert_eq!(overloaded_resp.status(), StatusCode::SERVICE_UNAVAILABLE);

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn test_claude_model_selection_and_effort_flags() {
    let tmp = unique_temp_dir("ai_model_effort");
    std::fs::create_dir_all(&tmp).unwrap();

    // 1. Claude 5.5, 5, and custom dated snapshot models forward cleanly via --model & --effort
    for (model_id, effort) in [
        ("claude-sonnet-5-5", Some("high")),
        ("claude-opus-5-5", Some("xhigh")),
        ("claude-sonnet-5", Some("medium")),
        ("claude-opus-5", None),
        ("claude-sonnet-4-5-20250929", Some("low")),
    ] {
        let resp = run_personal_ai_cli_with_policy(
            &PersonalAiCliRequest {
                tool: "claude".to_string(),
                prompt: "Evaluate blot saturation".to_string(),
                system_prompt: None,
                model: Some(model_id.to_string()),
                effort: effort.map(str::to_string),
                privacy_tier: PrivacyTier::OpenLocalDefault,
                has_image_attachment: false,
                image_path: None,
                attachments: Vec::new(),
                timeout_ms: None,
                dry_run: true,
            },
            PrivacyTier::OpenLocalDefault,
            Some(&tmp),
        )
        .unwrap();
        assert!(
            resp.args.windows(2).any(|w| w == ["--model", model_id]),
            "Expected --model {model_id} in {:?}",
            resp.args
        );
        if let Some(e) = effort {
            assert!(
                resp.args.windows(2).any(|w| w == ["--effort", e]),
                "Expected --effort {e} in {:?}",
                resp.args
            );
        } else {
            assert!(!resp.args.iter().any(|a| a == "--effort"));
        }
    }

    // 2. Codex forwards model + -c model_reasoning_effort="<e>"
    let codex_resp = run_personal_ai_cli_with_policy(
        &PersonalAiCliRequest {
            tool: "codex".to_string(),
            prompt: "Summarize colocalization".to_string(),
            system_prompt: None,
            model: Some("gpt-5.4".to_string()),
            effort: Some("minimal".to_string()),
            privacy_tier: PrivacyTier::OpenLocalDefault,
            has_image_attachment: false,
            image_path: None,
            attachments: Vec::new(),
            timeout_ms: None,
            dry_run: true,
        },
        PrivacyTier::OpenLocalDefault,
        Some(&tmp),
    )
    .unwrap();
    assert!(codex_resp
        .args
        .windows(2)
        .any(|w| w == ["--model", "gpt-5.4"]));
    assert!(codex_resp
        .args
        .windows(2)
        .any(|w| w == ["-c", "model_reasoning_effort=\"minimal\""]));

    // 3. Reject unsupported Claude effort (`minimal`), shell-injected model, and Gemini CLI effort
    for (tool, model, effort) in [
        ("claude", Some("claude-sonnet-5-5"), Some("minimal")),
        ("claude", Some("opus; rm -rf /"), None),
        ("gemini", Some("gemini-4-neon"), Some("high")),
    ] {
        let err = run_personal_ai_cli_with_policy(
            &PersonalAiCliRequest {
                tool: tool.to_string(),
                prompt: "Hello".to_string(),
                system_prompt: None,
                model: model.map(str::to_string),
                effort: effort.map(str::to_string),
                privacy_tier: PrivacyTier::OpenLocalDefault,
                has_image_attachment: false,
                image_path: None,
                attachments: Vec::new(),
                timeout_ms: None,
                dry_run: true,
            },
            PrivacyTier::OpenLocalDefault,
            Some(&tmp),
        )
        .unwrap_err();
        assert!(
            matches!(err, DesktopError::BadRequest(_)),
            "Expected BadRequest for tool={tool}, model={model:?}, effort={effort:?}, got {err:?}"
        );
    }

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn wave1_http_ai_cli_blocks_image_attachments_and_redacts_error_secrets_and_paths() {
    use std::io::{Read, Write};
    use std::net::TcpStream;

    let tmp = unique_temp_dir("wave1_http_ai_cli");
    let privacy = PrivacyState::new(PrivacyTier::MetricsOnlyRedaction);
    let mut handle =
        register_desktop_runtime_managed_with_privacy(&tmp, 0, privacy.clone()).unwrap();
    let token = std::fs::read_to_string(&handle.info.token_path)
        .unwrap()
        .trim()
        .to_string();
    let port = handle.info.port;

    let send_raw = |raw_req: &str| -> String {
        let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
        s.write_all(raw_req.as_bytes()).unwrap();
        let mut out = String::new();
        s.read_to_string(&mut out).unwrap();
        out
    };

    // 1. POST /api/ai-cli with image attachment under metrics_only_redaction -> 403 PRIVACY_PIXEL_REDACTED
    let att_body = serde_json::json!({
        "tool": "claude",
        "prompt": "Summarize blot",
        "attachments": [
            {
                "type": "image",
                "mimeType": "image/png",
                "data": "iVBORw0KGgo=",
                "filename": "blot.png"
            }
        ]
    })
    .to_string();
    let req_att = format!(
        "POST /api/ai-cli HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {token}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{att_body}",
        att_body.len()
    );
    let resp_att = send_raw(&req_att);
    assert!(
        resp_att.starts_with("HTTP/1.1 403 Forbidden"),
        "Expected 403 Forbidden for image attachment, got: {resp_att}"
    );
    assert!(resp_att.contains("PRIVACY_PIXEL_REDACTED"));

    // 2. POST /api/ai-cli BadRequest error redacts echoed secrets and local paths with spaces
    let bad_model_body = serde_json::json!({
        "tool": "claude",
        "prompt": "Summarize",
        "model": "bad /Users/alice/My Clinical Scans/patient 01.tif sk-ant-secretvalue12345"
    })
    .to_string();
    let req_bad = format!(
        "POST /api/ai-cli HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {token}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{bad_model_body}",
        bad_model_body.len()
    );
    let resp_bad = send_raw(&req_bad);
    assert!(
        resp_bad.starts_with("HTTP/1.1 400 Bad Request"),
        "Expected 400 Bad Request, got: {resp_bad}"
    );
    assert!(!resp_bad.contains("sk-ant-secretvalue12345"));
    assert!(!resp_bad.contains("My Clinical Scans"));
    assert!(!resp_bad.contains("patient 01.tif"));

    handle.shutdown_and_cleanup();
    let _ = std::fs::remove_dir_all(&tmp);
}
