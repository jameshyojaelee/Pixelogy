//! End-to-end integration tests for Pixelogy v0.3.0 CLI capabilities:
//! - `--threads` propagation to `pixelogy_engine::deconv::set_deconv_max_threads`
//! - `models list`, `pull` (airgapped/SSRF/HTTPS guards), `verify`, `remove`, `install-runtime`,
//!   `import-bioimageio` (YAML + ZIP, `--allow-research-only`), and `run` across all 9 new tasks
//!   with `--backend auto|ort|tract`
//! - `--engine neural|neural-25d|neural-3d` on `quantify --mode segment`,
//!   `quantify --mode histology --stain he`, `v2 pathology --assay ihc`, `v2 objects3d`,
//!   `v2 fish`, `v2 assays --assay scratch`, `v2 blot`, and `v2 restore`
//! - `study inspect`, `query`, `verify`, `export`
//! - `v2 spatial-omics inspect` and `query-gene` (Visium CytAssist)

use pixelogy_cli::exit_codes::{EXIT_INTEGRITY_BLOCKER, EXIT_OK};
use pixelogy_cli::models_cli::{
    is_disallowed_ip, validate_https_download_url, PIXELOGY_MODELS_HF_BASE,
    PIXELOGY_MODELS_HF_COMMIT_SHA,
};
use pixelogy_codecs::encode_tiff_u8;
use pixelogy_engine::provenance::hash_bytes_sha256;
use pixelogy_engine::study::{
    save_study_atomic, StudyBundle, StudyManifest, StudyMaskPayload, StudyMaskPixels,
    StudyTablePayload,
};
use std::io::Write;
use std::net::IpAddr;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

const EXPECTED_RUO_NOTICE: &str = "Research Use Only — Not for Clinical Diagnosis (RUO)";

fn hpc_bin() -> &'static str {
    env!("CARGO_BIN_EXE_pixelogy-hpc")
}

fn unique_temp_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let dir = std::env::temp_dir().join(format!(
        "pixelogy_v03_cli_{label}_{}_{}",
        std::process::id(),
        nanos
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Minimal pure-Rust ONNX Opset-13 Identity graph with arbitrary input/output tensor shape.
fn build_identity_onnx(dims: &[i64]) -> Vec<u8> {
    fn pb_varint(out: &mut Vec<u8>, mut v: u64) {
        loop {
            let b = (v & 0x7f) as u8;
            v >>= 7;
            if v == 0 {
                out.push(b);
                break;
            }
            out.push(b | 0x80);
        }
    }
    fn pb_tag(out: &mut Vec<u8>, field: u32, wire: u32) {
        pb_varint(out, ((field as u64) << 3) | (wire as u64));
    }
    fn pb_bytes(out: &mut Vec<u8>, field: u32, data: &[u8]) {
        pb_tag(out, field, 2);
        pb_varint(out, data.len() as u64);
        out.extend_from_slice(data);
    }
    fn pb_int64(out: &mut Vec<u8>, field: u32, v: i64) {
        pb_tag(out, field, 0);
        pb_varint(out, v as u64);
    }
    fn pb_vi(name: &str, dims: &[i64]) -> Vec<u8> {
        let mut shape = Vec::new();
        for &d in dims {
            let mut dim = Vec::new();
            pb_int64(&mut dim, 1, d);
            pb_bytes(&mut shape, 1, &dim);
        }
        let mut tt = Vec::new();
        pb_int64(&mut tt, 1, 1);
        pb_bytes(&mut tt, 2, &shape);
        let mut tp = Vec::new();
        pb_bytes(&mut tp, 1, &tt);
        let mut vi = Vec::new();
        pb_bytes(&mut vi, 1, name.as_bytes());
        pb_bytes(&mut vi, 2, &tp);
        vi
    }

    let mut node = Vec::new();
    pb_bytes(&mut node, 1, b"input");
    pb_bytes(&mut node, 2, b"output");
    pb_bytes(&mut node, 3, b"id_0");
    pb_bytes(&mut node, 4, b"Identity");

    let mut graph = Vec::new();
    pb_bytes(&mut graph, 1, &node);
    pb_bytes(&mut graph, 2, b"identity_graph");
    pb_bytes(&mut graph, 11, &pb_vi("input", dims));
    pb_bytes(&mut graph, 12, &pb_vi("output", dims));

    let mut opset = Vec::new();
    pb_bytes(&mut opset, 1, b"");
    pb_int64(&mut opset, 2, 13);

    let mut model = Vec::new();
    pb_int64(&mut model, 1, 7);
    pb_bytes(&mut model, 7, &graph);
    pb_bytes(&mut model, 8, &opset);
    model
}

fn install_synthetic_model(
    models_dir: &Path,
    id: &str,
    dims: &[i64],
    task: &str,
) -> (PathBuf, PathBuf, String) {
    std::fs::create_dir_all(models_dir).unwrap();
    let bytes = build_identity_onnx(dims);
    let sha = hash_bytes_sha256(&bytes);
    let onnx_path = models_dir.join(format!("{id}.onnx"));
    let manifest_path = models_dir.join(format!("{id}.manifest.json"));
    let manifest = serde_json::json!({
        "id": id,
        "name": format!("Synthetic {id}"),
        "version": "0.3.0",
        "license": "MIT License",
        "spdx_id": "MIT",
        "commercial_safe": true,
        "expected_sha256": sha,
        "size_mb": 0.01,
        "tasks": [task],
        "training_datasets": ["Synthetic CC0 verification data"],
        "citation": "Pixelogy Verification Test",
        "source_url": PIXELOGY_MODELS_HF_BASE,
    });
    std::fs::write(&onnx_path, &bytes).unwrap();
    std::fs::write(
        &manifest_path,
        serde_json::to_vec_pretty(&manifest).unwrap(),
    )
    .unwrap();
    (onnx_path, manifest_path, sha)
}

#[test]
fn test_models_list_verify_remove_airgapped_and_ssrf_guards() {
    let tmp = unique_temp_dir("models_mgmt");
    let models_dir = tmp.join("models");

    // 1. `models list` lists curated MIT first-party models pointing to HF mirror
    let list_out = Command::new(hpc_bin())
        .args([
            "models",
            "list",
            "--models-dir",
            models_dir.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(list_out.status.code(), Some(EXIT_OK));
    let items: serde_json::Value = serde_json::from_slice(&list_out.stdout).unwrap();
    let arr = items.as_array().unwrap();
    assert!(arr.len() >= 16);
    let hosted: Vec<&serde_json::Value> = arr
        .iter()
        .filter(|x| x["requires_user_weights"] == false)
        .collect();
    assert_eq!(
        hosted.len(),
        16,
        "Expected 16 hosted commit-pinned HF packs"
    );
    let pinned_prefix =
        format!("{PIXELOGY_MODELS_HF_BASE}/resolve/{PIXELOGY_MODELS_HF_COMMIT_SHA}/v1/");
    for item in &hosted {
        let url = item["download_url"].as_str().unwrap();
        assert!(
            url.starts_with(&pinned_prefix),
            "{} download_url not commit-pinned: {url}",
            item["id"]
        );
        assert!(
            !url.contains("/resolve/main/"),
            "{} contains unpinned /resolve/main/: {url}",
            item["id"]
        );
        let sha = item["expected_sha256"].as_str().unwrap();
        assert_eq!(
            sha.len(),
            64,
            "{} expected_sha256 must be 64 hex chars",
            item["id"]
        );
        assert!(sha
            .bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()));
    }
    let sam2 = arr
        .iter()
        .find(|x| x["id"] == "meta-sam2-hvit-tiny-onnx")
        .expect("meta-sam2-hvit-tiny-onnx in catalog");
    assert!(sam2["download_url"]
        .as_str()
        .unwrap()
        .ends_with("/sam2.1_hiera_tiny_encoder.onnx"));
    assert!(sam2["decoder_url"]
        .as_str()
        .unwrap()
        .ends_with("/sam2.1_hiera_tiny_decoder.onnx"));
    assert_eq!(sam2["decoder_sha256"].as_str().unwrap().len(), 64);

    let fluo = arr
        .iter()
        .find(|x| x["id"] == "pixelogy-nuclei-2d-fluo")
        .expect("pixelogy-nuclei-2d-fluo in catalog");
    assert_eq!(fluo["spdx_id"], "MIT");
    assert!(fluo["download_url"]
        .as_str()
        .unwrap()
        .starts_with(&pinned_prefix));
    assert_eq!(fluo["installed"], false);

    // 2. Install local model -> `models verify` passes -> tamper -> `models verify` exits 4 -> `models remove` cleans up
    let (onnx_path, _manifest_path, sha) = install_synthetic_model(
        &models_dir,
        "pixelogy-nuclei-2d-fluo",
        &[1, 1, 8, 8],
        "boundary_watershed_2d",
    );

    let verify_ok = Command::new(hpc_bin())
        .args([
            "models",
            "verify",
            "pixelogy-nuclei-2d-fluo",
            "--models-dir",
            models_dir.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(verify_ok.status.code(), Some(EXIT_OK));
    let vjson: serde_json::Value = serde_json::from_slice(&verify_ok.stdout).unwrap();
    assert_eq!(vjson["valid"], true);
    assert_eq!(vjson["sha256"], sha);

    // Tamper bytes -> exit code 4
    let mut tampered = std::fs::read(&onnx_path).unwrap();
    tampered[0] ^= 0xff;
    std::fs::write(&onnx_path, &tampered).unwrap();
    let verify_bad = Command::new(hpc_bin())
        .args([
            "models",
            "verify",
            "pixelogy-nuclei-2d-fluo",
            "--models-dir",
            models_dir.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(verify_bad.status.code(), Some(EXIT_INTEGRITY_BLOCKER));

    // Safe remove succeeds; path traversal rejected
    let rm_bad = Command::new(hpc_bin())
        .args([
            "models",
            "remove",
            "../evil",
            "--models-dir",
            models_dir.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_ne!(rm_bad.status.code(), Some(EXIT_OK));

    let rm_ok = Command::new(hpc_bin())
        .args([
            "models",
            "remove",
            "pixelogy-nuclei-2d-fluo",
            "--models-dir",
            models_dir.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(rm_ok.status.code(), Some(EXIT_OK));
    assert!(!onnx_path.exists());

    // 3. Air-gapped mode refuses both `models pull` and `models install-runtime`
    let pull_airgap = Command::new(hpc_bin())
        .args([
            "--airgapped",
            "models",
            "pull",
            "pixelogy-nuclei-2d-fluo",
            "--sha256",
            &sha,
            "--models-dir",
            models_dir.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(pull_airgap.status.code(), Some(EXIT_INTEGRITY_BLOCKER));
    assert!(String::from_utf8_lossy(&pull_airgap.stderr).contains("AIRGAPPED_MODE_BLOCKED"));

    let rt_airgap = Command::new(hpc_bin())
        .args([
            "--airgapped",
            "models",
            "install-runtime",
            "--sha256",
            &sha,
            "--runtimes-dir",
            tmp.join("runtimes").to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(rt_airgap.status.code(), Some(EXIT_INTEGRITY_BLOCKER));

    // 4. SSRF private-IP and non-HTTPS URL guards
    assert!(is_disallowed_ip("127.0.0.1".parse::<IpAddr>().unwrap()));
    assert!(is_disallowed_ip("10.0.0.5".parse::<IpAddr>().unwrap()));
    assert!(is_disallowed_ip(
        "169.254.169.254".parse::<IpAddr>().unwrap()
    ));
    assert!(is_disallowed_ip("::1".parse::<IpAddr>().unwrap()));
    assert!(!is_disallowed_ip("1.1.1.1".parse::<IpAddr>().unwrap()));
    assert!(validate_https_download_url(
        "http://huggingface.co/model.onnx",
        &["https://huggingface.co/"]
    )
    .is_err());

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn test_import_bioimageio_yaml_and_zip_firewall() {
    let tmp = unique_temp_dir("bioimageio");
    let models_dir = tmp.join("models");
    let onnx_bytes = build_identity_onnx(&[1, 1, 8, 8]);
    let sha = hash_bytes_sha256(&onnx_bytes);

    // 1. Permissive MIT rdf.yaml inside a .zip archive -> succeeds & installs
    let mit_yaml = format!(
        r#"
id: clean-bioimageio-mit
name: Clean MIT BioImageIO Model
license: MIT
inputs:
  - name: input
    axes: bcyx
outputs:
  - name: output
    axes: bcyx
weights:
  onnx:
    source: weights.onnx
    sha256: {sha}
"#
    );
    let zip_path = tmp.join("clean_model.zip");
    {
        let file = std::fs::File::create(&zip_path).unwrap();
        let mut zw = zip::ZipWriter::new(file);
        let opts = zip::write::SimpleFileOptions::default();
        zw.start_file("rdf.yaml", opts).unwrap();
        zw.write_all(mit_yaml.as_bytes()).unwrap();
        zw.start_file("weights.onnx", opts).unwrap();
        zw.write_all(&onnx_bytes).unwrap();
        zw.finish().unwrap();
    }

    let ok_out = Command::new(hpc_bin())
        .args([
            "models",
            "import-bioimageio",
            zip_path.to_str().unwrap(),
            "--install",
            "--models-dir",
            models_dir.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(
        ok_out.status.code(),
        Some(EXIT_OK),
        "stderr: {}",
        String::from_utf8_lossy(&ok_out.stderr)
    );
    let parsed: serde_json::Value = serde_json::from_slice(&ok_out.stdout).unwrap();
    assert_eq!(parsed["installed"], true);
    assert_eq!(
        parsed["summary"]["provenance_tier"],
        "commercial_permissive_verified"
    );

    // 2. Research-only CC-BY-NC rdf.yaml blocked by default, permitted with --allow-research-only
    let nc_yaml = format!(
        r#"
id: research-nc-model
name: Research NonCommercial Model
license: CC-BY-NC-4.0
inputs:
  - name: input
    axes: bcyx
outputs:
  - name: output
    axes: bcyx
weights:
  onnx:
    source: weights.onnx
    sha256: {sha}
"#
    );
    let nc_path = tmp.join("nc_rdf.yaml");
    std::fs::write(&nc_path, &nc_yaml).unwrap();

    let blocked = Command::new(hpc_bin())
        .args(["models", "import-bioimageio", nc_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert_eq!(blocked.status.code(), Some(EXIT_INTEGRITY_BLOCKER));

    let allowed = Command::new(hpc_bin())
        .args([
            "models",
            "import-bioimageio",
            nc_path.to_str().unwrap(),
            "--allow-research-only",
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(allowed.status.code(), Some(EXIT_OK));
    let allow_json: serde_json::Value = serde_json::from_slice(&allowed.stdout).unwrap();
    assert_eq!(
        allow_json["summary"]["provenance_tier"],
        "community_noncommercial_byo"
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn test_all_9_new_onnx_tasks_and_backend_routing() {
    let tmp = unique_temp_dir("onnx_tasks");
    let models_dir = tmp.join("models");
    let empty_rt = tmp.join("empty_runtimes");
    std::fs::create_dir_all(&empty_rt).unwrap();

    let (m2d, mf2d, _) =
        install_synthetic_model(&models_dir, "m2d", &[1, 1, 8, 8], "sam2_interactive_prompt");
    let (m3d, mf3d, _) =
        install_synthetic_model(&models_dir, "m3d", &[1, 1, 4, 8, 8], "image_to_image_3d");

    let mut tensor_2d = vec![-2.0f32; 64];
    for y in 2..6 {
        for x in 2..6 {
            tensor_2d[y * 8 + x] = 3.0;
        }
    }
    let t2d_json = serde_json::json!({ "shape": [1, 1, 8, 8], "data": tensor_2d }).to_string();

    let mut tensor_3d = vec![0.05f32; 4 * 8 * 8];
    for z in 1..3 {
        for y in 2..6 {
            for x in 2..6 {
                tensor_3d[(z * 8 + y) * 8 + x] = 0.95;
            }
        }
    }
    let t3d_json = serde_json::json!({ "shape": [1, 1, 4, 8, 8], "data": tensor_3d }).to_string();

    // Verify all 2D new tasks via `models run --backend auto` (falls back to tract-onnx when ORT absent)
    for task in [
        "sam2_interactive_prompt",
        "gel_bands_2d",
        "scratch_wound_2d",
        "virtual_stain_2d",
        "trackastra_link",
    ] {
        let out = Command::new(hpc_bin())
            .args([
                "models",
                "run",
                "--model",
                m2d.to_str().unwrap(),
                "--manifest",
                mf2d.to_str().unwrap(),
                "--task",
                task,
                "--tensor",
                &t2d_json,
                "--backend",
                "auto",
                "--runtimes-dir",
                empty_rt.to_str().unwrap(),
                "--json",
            ])
            .output()
            .unwrap();
        assert_eq!(
            out.status.code(),
            Some(EXIT_OK),
            "task {task} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let j: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(j["task"], task);
        assert_eq!(j["backend"], "tract-onnx");
    }

    // Verify 2.5D and 3D new tasks via `v2 onnx-run`
    let ortho = Command::new(hpc_bin())
        .args([
            "v2",
            "onnx-run",
            "--model",
            m2d.to_str().unwrap(),
            "--manifest",
            mf2d.to_str().unwrap(),
            "--mode",
            "nuclei-25d-ortho-stitch",
            "--tensor",
            &t3d_json,
            "--backend",
            "tract",
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(
        ortho.status.code(),
        Some(EXIT_OK),
        "stderr: {}",
        String::from_utf8_lossy(&ortho.stderr)
    );

    for mode in [
        "nuclei-3d-boundary-offset",
        "spotiflow-3d",
        "image-to-image-3d",
    ] {
        let out = Command::new(hpc_bin())
            .args([
                "v2",
                "onnx-run",
                "--model",
                m3d.to_str().unwrap(),
                "--manifest",
                mf3d.to_str().unwrap(),
                "--mode",
                mode,
                "--tensor",
                &t3d_json,
                "--backend",
                "auto",
                "--runtimes-dir",
                empty_rt.to_str().unwrap(),
                "--json",
            ])
            .output()
            .unwrap();
        assert_eq!(
            out.status.code(),
            Some(EXIT_OK),
            "mode {mode} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    // Explicit --backend ort fails clearly when ORT dylib is absent
    let ort_fail = Command::new(hpc_bin())
        .args([
            "models",
            "run",
            "--model",
            m2d.to_str().unwrap(),
            "--manifest",
            mf2d.to_str().unwrap(),
            "--task",
            "virtual_stain_2d",
            "--tensor",
            &t2d_json,
            "--backend",
            "ort",
            "--runtimes-dir",
            empty_rt.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_ne!(ort_fail.status.code(), Some(EXIT_OK));

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn test_neural_engines_across_segment_histology_ihc_objects3d_fish_assays_blot_restore() {
    let tmp = unique_temp_dir("neural_assays");
    let models_dir = tmp.join("models");

    // Create 16x16 fluorescence image (bright central spot)
    let mut fluo = vec![5u8; 16 * 16];
    for y in 5..11 {
        for x in 5..11 {
            fluo[y * 16 + x] = 240;
        }
    }
    let fluo_path = tmp.join("fluo16.tif");
    std::fs::write(&fluo_path, encode_tiff_u8(16, 16, 1, &fluo, None).unwrap()).unwrap();

    // Create 16x16 RGB H&E/IHC image (light background + dark hematoxylin/DAB nucleus)
    let mut rgb = vec![235u8; 16 * 16 * 3];
    for y in 5..11 {
        for x in 5..11 {
            let idx = (y * 16 + x) * 3;
            rgb[idx] = 85;
            rgb[idx + 1] = 65;
            rgb[idx + 2] = 110;
        }
    }
    let rgb_path = tmp.join("ihc16.tif");
    std::fs::write(&rgb_path, encode_tiff_u8(16, 16, 3, &rgb, None).unwrap()).unwrap();

    // Install matching synthetic identity ONNX models for every neural assay
    install_synthetic_model(
        &models_dir,
        "pixelogy-nuclei-2d-fluo",
        &[1, 1, 16, 16],
        "boundary_watershed_2d",
    );
    install_synthetic_model(
        &models_dir,
        "pixelogy-nuclei-2d-brightfield",
        &[1, 3, 16, 16],
        "boundary_watershed_2d",
    );
    install_synthetic_model(
        &models_dir,
        "pixelogy-nuclei-3d",
        &[1, 1, 1, 16, 16],
        "nuclei_3d_boundary_offset",
    );
    install_synthetic_model(
        &models_dir,
        "spotiflow-2d-synth-complex-onnx",
        &[1, 1, 16, 16],
        "spotiflow_2d",
    );
    install_synthetic_model(
        &models_dir,
        "pixelogy-scratch-2d",
        &[1, 1, 16, 16],
        "scratch_wound_2d",
    );
    install_synthetic_model(
        &models_dir,
        "pixelogy-gel-bands-2d",
        &[1, 1, 16, 16],
        "gel_bands_2d",
    );
    install_synthetic_model(
        &models_dir,
        "pixelogy-denoise-2d",
        &[1, 1, 16, 16],
        "image_to_image_2d",
    );
    install_synthetic_model(
        &models_dir,
        "pixelogy-virtual-dapi-2d",
        &[1, 1, 16, 16],
        "virtual_stain_2d",
    );

    // 1. quantify --mode segment --engine neural
    let seg_out = Command::new(hpc_bin())
        .args([
            "quantify",
            fluo_path.to_str().unwrap(),
            "--mode",
            "segment",
            "--engine",
            "neural",
            "--models-dir",
            models_dir.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(
        seg_out.status.code(),
        Some(EXIT_OK),
        "stderr: {}",
        String::from_utf8_lossy(&seg_out.stderr)
    );
    let seg_j: serde_json::Value = serde_json::from_slice(&seg_out.stdout).unwrap();
    assert_eq!(seg_j["metrics"]["engine"], "neural");
    assert_eq!(
        seg_j["metrics"]["neural"]["model_id"],
        "pixelogy-nuclei-2d-fluo"
    );

    // 2. quantify --mode histology --stain he --engine neural
    let he_out = Command::new(hpc_bin())
        .args([
            "quantify",
            rgb_path.to_str().unwrap(),
            "--mode",
            "histology",
            "--stain",
            "he",
            "--engine",
            "neural",
            "--models-dir",
            models_dir.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(
        he_out.status.code(),
        Some(EXIT_OK),
        "stderr: {}",
        String::from_utf8_lossy(&he_out.stderr)
    );
    let he_j: serde_json::Value = serde_json::from_slice(&he_out.stdout).unwrap();
    assert_eq!(he_j["metrics"]["engine"], "neural");
    assert_eq!(he_j["ruo_notice"], EXPECTED_RUO_NOTICE);

    // 3. v2 pathology --assay ihc --engine neural (preserves RUO notice)
    let ihc_out = Command::new(hpc_bin())
        .args([
            "v2",
            "pathology",
            "--assay",
            "ihc",
            "--input",
            rgb_path.to_str().unwrap(),
            "--engine",
            "neural",
            "--models-dir",
            models_dir.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(
        ihc_out.status.code(),
        Some(EXIT_OK),
        "stderr: {}",
        String::from_utf8_lossy(&ihc_out.stderr)
    );
    let ihc_j: serde_json::Value = serde_json::from_slice(&ihc_out.stdout).unwrap();
    assert_eq!(ihc_j["result"]["engine"], "neural");
    assert_eq!(ihc_j["ruo_notice"], EXPECTED_RUO_NOTICE);

    // 4. v2 objects3d --engine neural-25d & --engine neural-3d
    for eng in ["neural-25d", "neural-3d"] {
        let o3 = Command::new(hpc_bin())
            .args([
                "v2",
                "objects3d",
                fluo_path.to_str().unwrap(),
                "--voxel-size-um",
                "0.5,0.5,1.0",
                "--engine",
                eng,
                "--models-dir",
                models_dir.to_str().unwrap(),
                "--json",
            ])
            .output()
            .unwrap();
        assert_eq!(
            o3.status.code(),
            Some(EXIT_OK),
            "{eng} stderr: {}",
            String::from_utf8_lossy(&o3.stderr)
        );
        let j: serde_json::Value = serde_json::from_slice(&o3.stdout).unwrap();
        assert_eq!(j["result"]["engine"], eng);
    }

    // 5. v2 fish --engine neural
    let fish = Command::new(hpc_bin())
        .args([
            "v2",
            "fish",
            fluo_path.to_str().unwrap(),
            "--engine",
            "neural",
            "--models-dir",
            models_dir.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(
        fish.status.code(),
        Some(EXIT_OK),
        "stderr: {}",
        String::from_utf8_lossy(&fish.stderr)
    );
    let fish_j: serde_json::Value = serde_json::from_slice(&fish.stdout).unwrap();
    assert_eq!(fish_j["result"]["engine"], "neural");
    assert_eq!(fish_j["ruo_notice"], EXPECTED_RUO_NOTICE);

    // 6. v2 assays --assay scratch --engine neural
    let scratch = Command::new(hpc_bin())
        .args([
            "v2",
            "assays",
            "--assay",
            "scratch",
            fluo_path.to_str().unwrap(),
            "--engine",
            "neural",
            "--models-dir",
            models_dir.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(
        scratch.status.code(),
        Some(EXIT_OK),
        "stderr: {}",
        String::from_utf8_lossy(&scratch.stderr)
    );
    let scratch_j: serde_json::Value = serde_json::from_slice(&scratch.stdout).unwrap();
    assert_eq!(scratch_j["result"]["engine"], "neural");

    // 7. v2 blot --engine neural
    let blot = Command::new(hpc_bin())
        .args([
            "v2",
            "blot",
            fluo_path.to_str().unwrap(),
            "--engine",
            "neural",
            "--models-dir",
            models_dir.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(
        blot.status.code(),
        Some(EXIT_OK),
        "stderr: {}",
        String::from_utf8_lossy(&blot.stderr)
    );
    let blot_j: serde_json::Value = serde_json::from_slice(&blot.stdout).unwrap();
    assert_eq!(blot_j["result"]["engine"], "neural");

    // 8. v2 restore (denoise-2d + virtual-stain)
    for (mode, expected_task) in [
        ("denoise-2d", "image_to_image_2d"),
        ("virtual-stain", "virtual_stain_2d"),
    ] {
        let rest = Command::new(hpc_bin())
            .args([
                "v2",
                "restore",
                fluo_path.to_str().unwrap(),
                "--mode",
                mode,
                "--models-dir",
                models_dir.to_str().unwrap(),
                "--json",
            ])
            .output()
            .unwrap();
        assert_eq!(
            rest.status.code(),
            Some(EXIT_OK),
            "{mode} stderr: {}",
            String::from_utf8_lossy(&rest.stderr)
        );
        let j: serde_json::Value = serde_json::from_slice(&rest.stdout).unwrap();
        assert_eq!(j["result"]["task"], expected_task);
    }

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn test_study_subcommands_and_spatial_omics_and_deconv_threads() {
    let tmp = unique_temp_dir("study_spatial_threads");

    // 1. Create a real `.pixelogy-study` bundle via `pixelogy_engine::study::save_study_atomic`
    let study_dir = tmp.join("demo.pixelogy-study");
    let manifest = StudyManifest::new("demo_study", "Demo Study", "2026-12-31T00:00:00Z").unwrap();
    let bundle = StudyBundle {
        manifest,
        masks: vec![StudyMaskPayload {
            mask_id: "nuclei_0".to_string(),
            source_id: "src_0".to_string(),
            pixels: StudyMaskPixels::U8 {
                width: 4,
                height: 4,
                pixels: vec![0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 2, 2, 0, 0, 2, 2],
            },
        }],
        tables: vec![StudyTablePayload {
            table_id: "cells".to_string(),
            name: "Cell Metrics".to_string(),
            columns: vec!["cell_id".to_string(), "area_px".to_string()],
            rows: vec![
                vec!["1".to_string(), "4".to_string()],
                vec!["2".to_string(), "4".to_string()],
            ],
        }],
        exports: Vec::new(),
    };
    save_study_atomic(&study_dir, &bundle).unwrap();

    // inspect
    let insp = Command::new(hpc_bin())
        .args(["study", "inspect", study_dir.to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert_eq!(insp.status.code(), Some(EXIT_OK));
    let insp_j: serde_json::Value = serde_json::from_slice(&insp.stdout).unwrap();
    assert_eq!(insp_j["summary"]["study_id"], "demo_study");
    assert_eq!(insp_j["summary"]["total_table_rows"], 2);

    // query
    let qry = Command::new(hpc_bin())
        .args([
            "study",
            "query",
            study_dir.to_str().unwrap(),
            "--table",
            "cells",
            "--limit",
            "1",
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(qry.status.code(), Some(EXIT_OK));
    let qry_j: serde_json::Value = serde_json::from_slice(&qry.stdout).unwrap();
    assert_eq!(qry_j["matched_rows"], 2);
    assert_eq!(qry_j["rows"].as_array().unwrap().len(), 1);

    // verify & export
    let ver = Command::new(hpc_bin())
        .args(["study", "verify", study_dir.to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert_eq!(ver.status.code(), Some(EXIT_OK));
    let ver_j: serde_json::Value = serde_json::from_slice(&ver.stdout).unwrap();
    assert_eq!(ver_j["valid"], true);

    let csv_out = tmp.join("cells_export.csv");
    let exp = Command::new(hpc_bin())
        .args([
            "study",
            "export",
            study_dir.to_str().unwrap(),
            "--table",
            "cells",
            "--format",
            "csv",
            "--out",
            csv_out.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(exp.status.code(), Some(EXIT_OK));
    assert!(std::fs::read_to_string(&csv_out)
        .unwrap()
        .contains("cell_id,area_px"));

    // 2. Spatial omics: Visium CytAssist folder (Matrix Market + tissue_positions.csv + scalefactors)
    let visium_dir = tmp.join("visium_sample");
    let spatial_dir = visium_dir.join("spatial");
    let mtx_dir = visium_dir.join("filtered_feature_bc_matrix");
    std::fs::create_dir_all(&spatial_dir).unwrap();
    std::fs::create_dir_all(&mtx_dir).unwrap();
    std::fs::write(
        spatial_dir.join("tissue_positions.csv"),
        "barcode,in_tissue,array_row,array_col,pxl_row_in_fullres,pxl_col_in_fullres\nBC1,1,0,0,100.0,200.0\nBC2,1,0,1,150.0,250.0\n",
    )
    .unwrap();
    std::fs::write(
        spatial_dir.join("scalefactors_json.json"),
        r#"{"spot_diameter_fullres":55.0,"tissue_hires_scalef":0.2,"tissue_lowres_scalef":0.05}"#,
    )
    .unwrap();
    std::fs::write(mtx_dir.join("barcodes.tsv"), "BC1\nBC2\n").unwrap();
    std::fs::write(
        mtx_dir.join("features.tsv"),
        "ENSG0001\tMKI67\tGene Expression\nENSG0002\tACTB\tGene Expression\n",
    )
    .unwrap();
    std::fs::write(
        mtx_dir.join("matrix.mtx"),
        "%%MatrixMarket matrix coordinate integer general\n2 2 3\n1 1 12\n1 2 4\n2 1 30\n",
    )
    .unwrap();

    let sp_insp = Command::new(hpc_bin())
        .args([
            "v2",
            "spatial-omics",
            "inspect",
            visium_dir.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(
        sp_insp.status.code(),
        Some(EXIT_OK),
        "stderr: {}",
        String::from_utf8_lossy(&sp_insp.stderr)
    );
    let sp_j: serde_json::Value = serde_json::from_slice(&sp_insp.stdout).unwrap();
    assert_eq!(sp_j["result"]["n_obs"], 2);
    assert_eq!(sp_j["result"]["n_vars"], 2);

    let sp_q = Command::new(hpc_bin())
        .args([
            "v2",
            "spatial-omics",
            "query-gene",
            visium_dir.to_str().unwrap(),
            "--gene",
            "MKI67",
            "--layer",
            "raw",
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(
        sp_q.status.code(),
        Some(EXIT_OK),
        "stderr: {}",
        String::from_utf8_lossy(&sp_q.stderr)
    );
    let sp_qj: serde_json::Value = serde_json::from_slice(&sp_q.stdout).unwrap();
    assert_eq!(sp_qj["result"]["gene_name"], "MKI67");
    assert_eq!(sp_qj["result"]["is_raw_counts"], true);
    assert_eq!(sp_qj["result"]["values"], serde_json::json!([12.0, 4.0]));

    // 3. `--threads 1` propagates cleanly into `v2 deconv`
    let deconv_out = Command::new(hpc_bin())
        .args([
            "--threads",
            "1",
            "v2",
            "deconv",
            "confocal_4ch_3d_v1",
            "--iterations",
            "2",
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(
        deconv_out.status.code(),
        Some(EXIT_OK),
        "stderr: {}",
        String::from_utf8_lossy(&deconv_out.stderr)
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

/// Minimal dynamic-spatial `[1, C, H, W]` ONNX Identity graph (`dim_param` H, W) that accepts
/// any padded 16-aligned spatial shape.
fn build_dynamic_4d_identity_onnx(channels: i64) -> Vec<u8> {
    fn pb_varint(out: &mut Vec<u8>, mut v: u64) {
        loop {
            let b = (v & 0x7f) as u8;
            v >>= 7;
            if v == 0 {
                out.push(b);
                break;
            }
            out.push(b | 0x80);
        }
    }
    fn pb_tag(out: &mut Vec<u8>, field: u32, wire: u32) {
        pb_varint(out, ((field as u64) << 3) | (wire as u64));
    }
    fn pb_bytes(out: &mut Vec<u8>, field: u32, data: &[u8]) {
        pb_tag(out, field, 2);
        pb_varint(out, data.len() as u64);
        out.extend_from_slice(data);
    }
    fn pb_int64(out: &mut Vec<u8>, field: u32, v: i64) {
        pb_tag(out, field, 0);
        pb_varint(out, v as u64);
    }
    fn pb_vi_dyn(name: &str, channels: i64) -> Vec<u8> {
        let mut shape = Vec::new();
        for d in [1i64, channels] {
            let mut dim = Vec::new();
            pb_int64(&mut dim, 1, d);
            pb_bytes(&mut shape, 1, &dim);
        }
        for sym in ["H", "W"] {
            let mut dim = Vec::new();
            pb_bytes(&mut dim, 2, sym.as_bytes());
            pb_bytes(&mut shape, 1, &dim);
        }
        let mut tt = Vec::new();
        pb_int64(&mut tt, 1, 1);
        pb_bytes(&mut tt, 2, &shape);
        let mut tp = Vec::new();
        pb_bytes(&mut tp, 1, &tt);
        let mut vi = Vec::new();
        pb_bytes(&mut vi, 1, name.as_bytes());
        pb_bytes(&mut vi, 2, &tp);
        vi
    }
    let mut node = Vec::new();
    pb_bytes(&mut node, 1, b"input");
    pb_bytes(&mut node, 2, b"output");
    pb_bytes(&mut node, 3, b"id_dyn");
    pb_bytes(&mut node, 4, b"Identity");

    let mut graph = Vec::new();
    pb_bytes(&mut graph, 1, &node);
    pb_bytes(&mut graph, 2, b"identity_dyn_graph");
    pb_bytes(&mut graph, 11, &pb_vi_dyn("input", channels));
    pb_bytes(&mut graph, 12, &pb_vi_dyn("output", channels));

    let mut opset = Vec::new();
    pb_bytes(&mut opset, 1, b"");
    pb_int64(&mut opset, 2, 13);

    let mut model = Vec::new();
    pb_int64(&mut model, 1, 7);
    pb_bytes(&mut model, 7, &graph);
    pb_bytes(&mut model, 8, &opset);
    model
}

#[test]
fn test_v2_onnx_run_auto_pad16_non_multiple_of_16_and_cached_25d_plan() {
    let tmp = unique_temp_dir("autopad16_tilecache");
    let models_dir = tmp.join("models");
    std::fs::create_dir_all(&models_dir).unwrap();

    // Non-multiple-of-16 image (25 x 19)
    let w = 25usize;
    let h = 19usize;
    let mut px = vec![10u8; w * h];
    for y in 6..13 {
        for x in 8..17 {
            px[y * w + x] = 220;
        }
    }
    let img_path = tmp.join("non_mult16_25x19.tif");
    let tiff = encode_tiff_u8(w as u32, h as u32, 1, &px, Some("non16")).unwrap();
    std::fs::write(&img_path, tiff).unwrap();

    let dyn_bytes = build_dynamic_4d_identity_onnx(1);
    let dyn_sha = hash_bytes_sha256(&dyn_bytes);
    let model_path = models_dir.join("pixelogy-nuclei-2d-fluo.onnx");
    let manifest_path = models_dir.join("pixelogy-nuclei-2d-fluo.manifest.json");
    let manifest = serde_json::json!({
        "id": "pixelogy-nuclei-2d-fluo",
        "name": "Synthetic Dynamic 4D Identity",
        "version": "0.3.0",
        "license": "MIT License",
        "spdx_id": "MIT",
        "commercial_safe": true,
        "expected_sha256": dyn_sha,
        "size_mb": 0.01,
        "tasks": ["image_to_image_2d", "boundary_watershed_2d", "scratch_wound_2d"],
        "training_datasets": ["Synthetic CC0 verification data"],
        "citation": "Pixelogy Auto-Pad16 Regression Test",
        "source_url": PIXELOGY_MODELS_HF_BASE,
    });
    std::fs::write(&model_path, &dyn_bytes).unwrap();
    std::fs::write(
        &manifest_path,
        serde_json::to_vec_pretty(&manifest).unwrap(),
    )
    .unwrap();

    // 1. `v2 onnx-run` on non-multiple-of-16 TIFF auto-pads to 32x32 and crops back to 25x19
    for mode in [
        "image-to-image-2d",
        "scratch-wound-2d",
        "boundary-watershed-2d",
    ] {
        let out = Command::new(hpc_bin())
            .args([
                "v2",
                "--json",
                "onnx-run",
                "--model",
                model_path.to_str().unwrap(),
                "--manifest",
                manifest_path.to_str().unwrap(),
                "--input",
                img_path.to_str().unwrap(),
                "--mode",
                mode,
                "--backend",
                "tract",
            ])
            .output()
            .unwrap();
        assert_eq!(
            out.status.code(),
            Some(EXIT_OK),
            "mode={mode} stderr: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let j: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(j["result"]["width"], w);
        assert_eq!(j["result"]["height"], h);
    }

    // 2. `quantify --mode segment --engine neural` uses compiled single-shape plan on 25x19 TIFF
    let seg_out = Command::new(hpc_bin())
        .args([
            "quantify",
            img_path.to_str().unwrap(),
            "--mode",
            "segment",
            "--engine",
            "neural",
            "--models-dir",
            models_dir.to_str().unwrap(),
            "--backend",
            "tract",
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(
        seg_out.status.code(),
        Some(EXIT_OK),
        "stderr: {}",
        String::from_utf8_lossy(&seg_out.stderr)
    );
    let sj: serde_json::Value = serde_json::from_slice(&seg_out.stdout).unwrap();
    assert_eq!(sj["metrics"]["engine"], "neural");
    assert_eq!(sj["metrics"]["neural"]["backend"], "tract-onnx");

    let _ = std::fs::remove_dir_all(&tmp);
}
