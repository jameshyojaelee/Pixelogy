use pixelogy_cli::exit_codes::{
    EXIT_FORMAT_OR_IO, EXIT_INTEGRITY_BLOCKER, EXIT_OK, EXIT_USAGE_OR_SCHEMA,
};
use pixelogy_cli::slurm::{detect_slurm_resources, partition_shard};
use std::collections::{BTreeMap, BTreeSet};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

fn unique_temp_dir(label: &str) -> std::path::PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    std::env::temp_dir().join(format!(
        "pixelogy_hpc_test_{label}_{}_{}",
        std::process::id(),
        nanos
    ))
}

fn hpc_bin() -> &'static str {
    env!("CARGO_BIN_EXE_pixelogy-hpc")
}

#[test]
fn test_slurm_environment_introspection_and_memory_cap() {
    let mut env = BTreeMap::new();
    env.insert("SLURM_JOB_ID", "987654");
    env.insert("SLURM_CPUS_PER_TASK", "16");
    env.insert("SLURM_MEM_PER_NODE", "64000");
    env.insert("SLURM_ARRAY_TASK_ID", "2");
    env.insert("SLURM_ARRAY_TASK_COUNT", "8");

    let res = detect_slurm_resources(
        |k| env.get(k).map(|v| (*v).to_string()),
        None,
        None,
        None,
        None,
    )
    .unwrap();
    assert_eq!(res.cpus_allocated, 16);
    assert_eq!(res.raw_slurm_mem_mb, Some(64_000));
    assert_eq!(res.memory_limit_mb, Some(51_200)); // 0.80 x 64000 MB
    assert_eq!(res.slurm_job_id.as_deref(), Some("987654"));
    assert_eq!(res.shard_index, 2);
    assert_eq!(res.shard_count, 8);
    assert_eq!(res.source, "slurm_cpus_per_task");

    // Fallback to SLURM_MEM_PER_CPU * cpus when SLURM_MEM_PER_NODE is absent
    let mut env_cpu = BTreeMap::new();
    env_cpu.insert("SLURM_CPUS_PER_TASK", "4");
    env_cpu.insert("SLURM_MEM_PER_CPU", "4000");
    let res_cpu = detect_slurm_resources(
        |k| env_cpu.get(k).map(|v| (*v).to_string()),
        None,
        None,
        None,
        None,
    )
    .unwrap();
    assert_eq!(res_cpu.raw_slurm_mem_mb, Some(16_000));
    assert_eq!(res_cpu.memory_limit_mb, Some(12_800));

    // Invalid shard_index >= shard_count -> exit code 2
    let bad = detect_slurm_resources(|_| None, None, None, Some(3), Some(3)).unwrap_err();
    assert_eq!(bad.exit_code(), EXIT_USAGE_OR_SCHEMA);
}

#[test]
fn test_deterministic_slurm_sharding_partition_completeness() {
    let items: Vec<String> = (0..10).map(|i| format!("slide_{i:02}")).collect();
    for shard_count in 1..=7 {
        let mut seen = BTreeSet::new();
        let mut sizes = Vec::new();
        for shard_idx in 0..shard_count {
            let part = partition_shard(&items, shard_idx, shard_count).unwrap();
            sizes.push(part.len());
            for (global_idx, val) in part {
                assert_eq!(val, items[global_idx]);
                assert!(seen.insert(global_idx), "duplicate item across shards");
            }
        }
        assert_eq!(seen.len(), items.len(), "missing item across shards");
        let min_sz = *sizes.iter().min().unwrap();
        let max_sz = *sizes.iter().max().unwrap();
        assert!(max_sz - min_sz <= 1, "unbalanced shard sizes: {sizes:?}");
    }
}

#[test]
fn test_cli_fixtures_sniff_quantify_and_exit_codes() {
    let tmp = unique_temp_dir("cli_e2e");
    std::fs::create_dir_all(&tmp).unwrap();

    // 1. `fixtures list --json` -> exit 0
    let list_out = Command::new(hpc_bin())
        .args(["fixtures", "list", "--json"])
        .output()
        .unwrap();
    assert_eq!(list_out.status.code(), Some(EXIT_OK));
    let fixtures: serde_json::Value = serde_json::from_slice(&list_out.stdout).unwrap();
    assert_eq!(fixtures.as_array().unwrap().len(), 5);

    // 2. `fixtures generate dna_gel_digest_v1 --out <dir> --json` + `sniff`
    let gen_dir = tmp.join("gel_fx");
    let gen_out = Command::new(hpc_bin())
        .args([
            "fixtures",
            "generate",
            "dna_gel_digest_v1",
            "--out",
            gen_dir.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(gen_out.status.code(), Some(EXIT_OK));
    let gen_json: serde_json::Value = serde_json::from_slice(&gen_out.stdout).unwrap();
    let plane0_path = gen_json["written_tiff_files"][0].as_str().unwrap();

    let sniff_out = Command::new(hpc_bin())
        .args(["sniff", plane0_path, "--json"])
        .output()
        .unwrap();
    assert_eq!(sniff_out.status.code(), Some(EXIT_OK));
    let sniff_json: serde_json::Value = serde_json::from_slice(&sniff_out.stdout).unwrap();
    assert_eq!(sniff_json["format"].as_str(), Some("tiff"));

    // 3. `quantify western_blot_dilution_v1 --mode blot --json` -> exit 0
    let quant_out = Command::new(hpc_bin())
        .args([
            "quantify",
            "western_blot_dilution_v1",
            "--mode",
            "blot",
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(quant_out.status.code(), Some(EXIT_OK));
    let quant_json: serde_json::Value = serde_json::from_slice(&quant_out.stdout).unwrap();
    assert!(quant_json["metrics"]["lane_count"].as_u64().unwrap() >= 6);
    assert!(
        quant_json["plane0_saturation"]["saturated_pixel_count"]
            .as_u64()
            .unwrap()
            > 0
    );

    // 4. `audit western_blot_dilution_v1 --json` -> exit 4 (Lane 7 saturation blocker!)
    let audit_blocked = Command::new(hpc_bin())
        .args(["audit", "western_blot_dilution_v1", "--json"])
        .output()
        .unwrap();
    assert_eq!(audit_blocked.status.code(), Some(EXIT_INTEGRITY_BLOCKER));
    let audit_json: serde_json::Value = serde_json::from_slice(&audit_blocked.stdout).unwrap();
    assert_eq!(audit_json["exit_code"].as_i64(), Some(4));
    assert!(audit_json["report"]["error_count"].as_u64().unwrap() >= 1);

    // 5. `audit western_blot_dilution_v1 --allow-flagged --json` -> exit 0 override!
    let audit_allowed = Command::new(hpc_bin())
        .args([
            "audit",
            "western_blot_dilution_v1",
            "--allow-flagged",
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(audit_allowed.status.code(), Some(EXIT_OK));

    // 6. Missing file -> exit 3 (Format/IO error)
    let missing = Command::new(hpc_bin())
        .args([
            "quantify",
            "/nonexistent/pixelogy_missing.tif",
            "--mode",
            "blot",
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(missing.status.code(), Some(EXIT_FORMAT_OR_IO));

    // 7. Invalid CLI flag -> exit 2 (Usage/Schema error)
    let bad_arg = Command::new(hpc_bin())
        .args(["--definitely-not-a-valid-flag"])
        .output()
        .unwrap();
    assert_eq!(bad_arg.status.code(), Some(EXIT_USAGE_OR_SCHEMA));

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn test_cli_parallel_sharded_batch_and_figure_export() {
    let tmp = unique_temp_dir("cli_batch");
    std::fs::create_dir_all(&tmp).unwrap();

    let manifest_path = tmp.join("cohort.json");
    let manifest = serde_json::json!({
        "cohort_id": "slurm_test_cohort_v1",
        "items": [
            { "id": "gel_a", "input": "dna_gel_digest_v1", "mode": "blot", "run_audit": false },
            { "id": "confocal_b", "input": "confocal_4ch_3d_v1", "mode": "coloc", "run_audit": false },
            { "id": "blot_c", "input": "western_blot_dilution_v1", "mode": "blot", "run_audit": true }
        ]
    });
    std::fs::write(
        &manifest_path,
        serde_json::to_vec_pretty(&manifest).unwrap(),
    )
    .unwrap();

    // Run Shard 0 of 2 (gets items 0 and 1, both clean -> exit 0)
    let out_dir = tmp.join("out");
    let shard0 = Command::new(hpc_bin())
        .args([
            "--threads",
            "2",
            "batch",
            "--manifest",
            manifest_path.to_str().unwrap(),
            "--shard-index",
            "0",
            "--shard-count",
            "2",
            "--out",
            out_dir.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(shard0.status.code(), Some(EXIT_OK));
    let s0_json: serde_json::Value = serde_json::from_slice(&shard0.stdout).unwrap();
    assert_eq!(s0_json["shard_item_count"].as_u64(), Some(2));
    assert_eq!(s0_json["results"][0]["global_index"].as_u64(), Some(0));
    assert_eq!(s0_json["results"][1]["global_index"].as_u64(), Some(1));
    assert!(out_dir.join("cohort_manifest_shard_0_of_2.json").is_file());

    // Run Shard 1 of 2 (gets item 2: saturated blot with run_audit=true -> exit 4 without --allow-flagged)
    let shard1 = Command::new(hpc_bin())
        .args([
            "--threads",
            "2",
            "batch",
            "--manifest",
            manifest_path.to_str().unwrap(),
            "--shard-index",
            "1",
            "--shard-count",
            "2",
            "--out",
            out_dir.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(shard1.status.code(), Some(EXIT_INTEGRITY_BLOCKER));

    // Export FigureSceneIR JSON -> SVG, zero-JPEG PDF, and PLOS-PACE LZW TIFF via `pixelogy-export`
    let scene_path = tmp.join("figure.json");
    let scene_json = serde_json::json!({
        "schemaVersion": "figure-scene-ir-v1",
        "figureId": "hpc_fig1",
        "title": "HPC Cohort Verification Figure",
        "journalPreset": "nature",
        "widthMm": 89.0,
        "heightMm": 60.0,
        "targetDpi": 300,
        "backgroundColorHex": "#FFFFFF",
        "colorProfile": "sRGB_IEC61966_2_1",
        "editableText": true,
        "losslessOnly": true,
        "panels": [{
            "panelId": "p1",
            "label": "a",
            "kind": "micrograph",
            "boundsMm": { "xMm": 6.0, "yMm": 6.0, "widthMm": 40.0, "heightMm": 30.0 },
            "sourceCropPx": { "x": 0.0, "y": 0.0, "width": 512.0, "height": 384.0 },
            "channelIndices": [0],
            "zIndex": 0,
            "tIndex": 0,
            "interpolation": "nearest",
            "effectiveDpi": 300.0,
            "scaleBar": {
                "physicalLength": 10.0,
                "unit": "um",
                "physicalSizeUmPerPx": 0.1,
                "position": "bottom_right",
                "barHeightMm": 0.8,
                "colorHex": "#FFFFFF",
                "showLabel": true,
                "fontPt": 7.0
            },
            "spliceMarkers": [],
            "kdaTicks": [],
            "layerGroup": "panels"
        }],
        "annotations": [],
        "uncroppedSourceDataAttached": true
    });
    std::fs::write(&scene_path, serde_json::to_vec_pretty(&scene_json).unwrap()).unwrap();

    let svg_out = tmp.join("figure.svg");
    let exp_svg = Command::new(hpc_bin())
        .args([
            "export-figure",
            scene_path.to_str().unwrap(),
            "--format",
            "svg",
            "--out",
            svg_out.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(exp_svg.status.code(), Some(EXIT_OK));
    assert!(std::fs::read_to_string(&svg_out).unwrap().contains("<svg"));

    let pdf_out = tmp.join("figure.pdf");
    let exp_pdf = Command::new(hpc_bin())
        .args([
            "export-figure",
            scene_path.to_str().unwrap(),
            "--format",
            "pdf",
            "--out",
            pdf_out.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(exp_pdf.status.code(), Some(EXIT_OK));
    let pdf_bytes = std::fs::read(&pdf_out).unwrap();
    assert!(pdf_bytes.starts_with(b"%PDF-"));
    assert!(
        !pdf_bytes.windows(10).any(|w| w == b"/DCTDecode"),
        "Publication PDF must never contain lossy JPEG /DCTDecode streams"
    );

    let tiff_out = tmp.join("figure.tif");
    let exp_tiff = Command::new(hpc_bin())
        .args([
            "export-figure",
            scene_path.to_str().unwrap(),
            "--format",
            "tiff",
            "--out",
            tiff_out.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(exp_tiff.status.code(), Some(EXIT_OK));
    let decoded_fig = pixelogy_codecs::decode_path(&tiff_out).unwrap();
    assert_eq!(
        decoded_fig.size_c, 3,
        "PLOS-PACE TIFF must have no alpha channel"
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn test_slurm_strided_array_step_and_memory_suffixes() {
    // Strided array 0-10:2 (MIN=0, STEP=2, COUNT=6): TASK_ID=6 -> shard 3, TASK_ID=10 -> shard 5
    for (task_id, expected_shard) in [("0", 0), ("2", 1), ("6", 3), ("10", 5)] {
        let mut env = BTreeMap::new();
        env.insert("SLURM_ARRAY_TASK_MIN", "0");
        env.insert("SLURM_ARRAY_TASK_STEP", "2");
        env.insert("SLURM_ARRAY_TASK_COUNT", "6");
        env.insert("SLURM_ARRAY_TASK_ID", task_id);
        let res = detect_slurm_resources(
            |k| env.get(k).map(|v| (*v).to_string()),
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(res.shard_index, expected_shard);
        assert_eq!(res.shard_count, 6);
    }

    // Unaligned TASK_ID=3 with STEP=2 -> error (exit 2)
    let mut env_unaligned = BTreeMap::new();
    env_unaligned.insert("SLURM_ARRAY_TASK_MIN", "0");
    env_unaligned.insert("SLURM_ARRAY_TASK_STEP", "2");
    env_unaligned.insert("SLURM_ARRAY_TASK_COUNT", "6");
    env_unaligned.insert("SLURM_ARRAY_TASK_ID", "3");
    assert_eq!(
        detect_slurm_resources(
            |k| env_unaligned.get(k).map(|v| (*v).to_string()),
            None,
            None,
            None,
            None,
        )
        .unwrap_err()
        .exit_code(),
        EXIT_USAGE_OR_SCHEMA
    );

    // TASK_ID < TASK_MIN -> error (exit 2), never clamped to 0
    let mut env_lt = BTreeMap::new();
    env_lt.insert("SLURM_ARRAY_TASK_MIN", "5");
    env_lt.insert("SLURM_ARRAY_TASK_COUNT", "4");
    env_lt.insert("SLURM_ARRAY_TASK_ID", "3");
    assert_eq!(
        detect_slurm_resources(
            |k| env_lt.get(k).map(|v| (*v).to_string()),
            None,
            None,
            None,
            None,
        )
        .unwrap_err()
        .exit_code(),
        EXIT_USAGE_OR_SCHEMA
    );

    // Memory suffixes: K / KB / M / MB / G / GB / T / TB
    for (raw, expected_raw_mb) in [
        ("64GB", 65_536u64),
        ("1T", 1_048_576u64),
        ("2TB", 2_097_152u64),
        ("64000MB", 64_000u64),
        ("2048K", 2u64),
        ("512KB", 1u64),
    ] {
        let mut env_mem = BTreeMap::new();
        env_mem.insert("SLURM_MEM_PER_NODE", raw);
        let res = detect_slurm_resources(
            |k| env_mem.get(k).map(|v| (*v).to_string()),
            None,
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(
            res.raw_slurm_mem_mb,
            Some(expected_raw_mb),
            "Failed parsing SLURM_MEM_PER_NODE={raw}"
        );
    }
}

#[test]
fn test_cli_bugfix_regressions_colony_allow_flagged_coloc_rgb_preflight_and_global_flags() {
    let tmp = unique_temp_dir("cli_regressions");
    std::fs::create_dir_all(&tmp).unwrap();

    // 1) Global --threads 0 / --max-memory-mb 0 rejected outside `batch` with exit 2
    for flag in ["--threads", "--max-memory-mb"] {
        let out = Command::new(hpc_bin())
            .args([flag, "0", "fixtures", "list", "--json"])
            .output()
            .unwrap();
        assert_eq!(
            out.status.code(),
            Some(EXIT_USAGE_OR_SCHEMA),
            "Expected exit 2 for {flag} 0"
        );
    }

    // 2) `quantify assays_colony_wound_v1 --mode colony` quantifies the 900x600 6-well plate
    let colony = Command::new(hpc_bin())
        .args([
            "quantify",
            "assays_colony_wound_v1",
            "--mode",
            "colony",
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(colony.status.code(), Some(EXIT_OK));
    let colony_json: serde_json::Value = serde_json::from_slice(&colony.stdout).unwrap();
    assert_eq!(
        colony_json["metrics"]["wells"].as_array().map(Vec::len),
        Some(6),
        "Colony mode must pick the 6-well plate companion image"
    );

    // 3) `batch --allow-flagged` returns exit 0 while preserving flagged_integrity == 1 & status == "flagged"
    let flagged_manifest = tmp.join("flagged_cohort.json");
    std::fs::write(
        &flagged_manifest,
        serde_json::to_vec_pretty(&serde_json::json!({
            "cohort_id": "flagged_audit_cohort",
            "items": [
                { "id": "blot_flagged", "input": "western_blot_dilution_v1", "mode": "blot", "run_audit": true }
            ]
        }))
        .unwrap(),
    )
    .unwrap();
    let flagged_out = tmp.join("out_flagged");
    let batch_allowed = Command::new(hpc_bin())
        .args([
            "batch",
            "--manifest",
            flagged_manifest.to_str().unwrap(),
            "--out",
            flagged_out.to_str().unwrap(),
            "--allow-flagged",
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(batch_allowed.status.code(), Some(EXIT_OK));
    let b_json: serde_json::Value = serde_json::from_slice(&batch_allowed.stdout).unwrap();
    assert_eq!(b_json["flagged_integrity"].as_u64(), Some(1));
    assert_eq!(b_json["succeeded"].as_u64(), Some(0));
    assert_eq!(b_json["results"][0]["status"].as_str(), Some("flagged"));
    assert_eq!(b_json["results"][0]["exit_code"].as_i64(), Some(4));

    // 4) 1-channel 2-slice Z-stack in `coloc` mode must fail with exit 2 (no self-coloc r=1.0),
    // and inside `batch` must preserve cohort exit code 2 (not collapse to 3).
    let zstack_path = tmp.join("single_ch_2z.ome.tif");
    let ome_xml = r#"<OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06">
      <Image ID="Image:0"><Pixels ID="Pixels:0" DimensionOrder="XYZCT" Type="uint16"
        SizeX="8" SizeY="8" SizeZ="2" SizeC="1" SizeT="1">
        <Channel ID="Channel:0:0" Name="DAPI"/>
        <TiffData FirstC="0" FirstZ="0" FirstT="0" IFD="0" PlaneCount="2"/>
      </Pixels></Image></OME>"#;
    let p0 =
        pixelogy_codecs::tiff_io::TiffWritePage::from_u16(8, 8, 1, &[100u16; 64], Some(ome_xml))
            .unwrap();
    let p1 =
        pixelogy_codecs::tiff_io::TiffWritePage::from_u16(8, 8, 1, &[200u16; 64], None).unwrap();
    let zstack_bytes = pixelogy_codecs::tiff_io::encode_tiff_pages(&[p0, p1], false).unwrap();
    std::fs::write(&zstack_path, &zstack_bytes).unwrap();

    let coloc_1ch = Command::new(hpc_bin())
        .args([
            "quantify",
            zstack_path.to_str().unwrap(),
            "--mode",
            "coloc",
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(coloc_1ch.status.code(), Some(EXIT_USAGE_OR_SCHEMA));

    let usage_manifest = tmp.join("usage_cohort.json");
    std::fs::write(
        &usage_manifest,
        serde_json::to_vec_pretty(&serde_json::json!({
            "cohort_id": "usage_err_cohort",
            "items": [
                { "id": "bad_coloc", "input": zstack_path.to_str().unwrap(), "mode": "coloc", "run_audit": false }
            ]
        }))
        .unwrap(),
    )
    .unwrap();
    let usage_out = tmp.join("out_usage");
    let batch_usage = Command::new(hpc_bin())
        .args([
            "batch",
            "--manifest",
            usage_manifest.to_str().unwrap(),
            "--out",
            usage_out.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(batch_usage.status.code(), Some(EXIT_USAGE_OR_SCHEMA));

    // 5) Multi-sample RGB u16 plane detects flat-top saturation plateau AND audits cleanly
    let rgb_path = tmp.join("rgb_saturated.tif");
    let mut rgb_px = vec![1000u16; 32 * 32 * 3];
    for y in 4..8 {
        for x in 4..8 {
            let idx = (y * 32 + x) * 3;
            rgb_px[idx] = 65535; // 4x4 = 16-pixel (1.56%) contiguous saturated plateau on Red channel
        }
    }
    let rgb_bytes = pixelogy_codecs::encode_tiff_u16(32, 32, 3, &rgb_px, None).unwrap();
    std::fs::write(&rgb_path, &rgb_bytes).unwrap();

    let rgb_q = Command::new(hpc_bin())
        .args([
            "quantify",
            rgb_path.to_str().unwrap(),
            "--mode",
            "segment",
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(
        rgb_q.status.code(),
        Some(EXIT_OK),
        "stderr: {}",
        String::from_utf8_lossy(&rgb_q.stderr)
    );
    let rgb_json: serde_json::Value = serde_json::from_slice(&rgb_q.stdout).unwrap();
    assert_eq!(
        rgb_json["plane0_saturation"]["saturated_pixel_count"].as_u64(),
        Some(16)
    );
    assert_eq!(
        rgb_json["plane0_saturation"]["max_contiguous_plateau"].as_u64(),
        Some(16)
    );
    assert_eq!(
        rgb_json["plane0_saturation"]["flat_top_plateau_detected"].as_bool(),
        Some(true)
    );

    let rgb_audit = Command::new(hpc_bin())
        .args(["audit", rgb_path.to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert_eq!(rgb_audit.status.code(), Some(EXIT_INTEGRITY_BLOCKER));
    let rgb_audit_json: serde_json::Value = serde_json::from_slice(&rgb_audit.stdout).unwrap();
    assert!(rgb_audit_json["report"]["error_count"].as_u64().unwrap() >= 1);

    // 6) `export-figure` enforces journal preflight by default (PLOS 150 DPI -> exit 4),
    // and allows `--no-preflight` override (exit 0)
    let bad_plos_scene = tmp.join("bad_plos.json");
    std::fs::write(
        &bad_plos_scene,
        serde_json::to_vec_pretty(&serde_json::json!({
            "schemaVersion": "figure-scene-ir-v1",
            "figureId": "low_dpi_plos",
            "title": "Low DPI PLOS Test",
            "journalPreset": "plos",
            "widthMm": 89.0,
            "heightMm": 60.0,
            "targetDpi": 150,
            "backgroundColorHex": "#FFFFFF",
            "colorProfile": "sRGB_IEC61966_2_1",
            "editableText": true,
            "losslessOnly": true,
            "panels": [{
                "panelId": "p1",
                "label": "A",
                "kind": "micrograph",
                "boundsMm": { "xMm": 6.0, "yMm": 6.0, "widthMm": 40.0, "heightMm": 30.0 },
                "channelIndices": [0],
                "zIndex": 0,
                "tIndex": 0,
                "interpolation": "nearest",
                "effectiveDpi": 150.0,
                "spliceMarkers": [],
                "kdaTicks": [],
                "layerGroup": "panels"
            }],
            "annotations": []
        }))
        .unwrap(),
    )
    .unwrap();
    let plos_tiff = tmp.join("low_dpi_plos.tif");
    let preflight_fail = Command::new(hpc_bin())
        .args([
            "export-figure",
            bad_plos_scene.to_str().unwrap(),
            "--format",
            "tiff",
            "--out",
            plos_tiff.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(preflight_fail.status.code(), Some(EXIT_INTEGRITY_BLOCKER));

    let preflight_skip = Command::new(hpc_bin())
        .args([
            "export-figure",
            bad_plos_scene.to_str().unwrap(),
            "--format",
            "tiff",
            "--out",
            plos_tiff.to_str().unwrap(),
            "--no-preflight",
        ])
        .output()
        .unwrap();
    assert_eq!(preflight_skip.status.code(), Some(EXIT_OK));

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn test_phase_b_cli_histology_interleaved_rgb_coloc_auto_contrast_wound_5d_and_real_data() {
    let tmp = unique_temp_dir("cli_phase_b");
    std::fs::create_dir_all(&tmp).unwrap();

    // 1) Synthetic 3-channel interleaved RGB TIFF -> coloc (unpacked!) + histology + auto-contrast (1..99%)
    let rgb_path = tmp.join("interleaved_rgb.tif");
    let mut rgb_px = Vec::with_capacity(32 * 32 * 3);
    for y in 0..32u32 {
        for x in 0..32u32 {
            // Mix neutral bright glass background and stained tissue patch
            if (8..24).contains(&x) && (8..24).contains(&y) {
                rgb_px.push(140u8); // R
                rgb_px.push(95u8); // G
                rgb_px.push(70u8); // B (brownish DAB)
            } else {
                rgb_px.push(240u8);
                rgb_px.push(240u8);
                rgb_px.push(240u8);
            }
        }
    }
    std::fs::write(
        &rgb_path,
        pixelogy_codecs::encode_tiff_u8(32, 32, 3, &rgb_px, None).unwrap(),
    )
    .unwrap();

    let coloc_rgb = Command::new(hpc_bin())
        .args([
            "quantify",
            rgb_path.to_str().unwrap(),
            "--mode",
            "coloc",
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(
        coloc_rgb.status.code(),
        Some(EXIT_OK),
        "stderr: {}",
        String::from_utf8_lossy(&coloc_rgb.stderr)
    );
    let coloc_json: serde_json::Value = serde_json::from_slice(&coloc_rgb.stdout).unwrap();
    // Auto-contrast percentiles must be (1.0, 99.0), NOT (0.01, 0.99) -> upper bound must be >= 200
    assert!(
        coloc_json["plane0_auto_contrast"]["max"].as_f64().unwrap() >= 200.0,
        "Expected 99th percentile >= 200, got {:?}",
        coloc_json["plane0_auto_contrast"]
    );

    let hist_out = Command::new(hpc_bin())
        .args([
            "quantify",
            rgb_path.to_str().unwrap(),
            "--mode",
            "histology",
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(
        hist_out.status.code(),
        Some(EXIT_OK),
        "stderr: {}",
        String::from_utf8_lossy(&hist_out.stderr)
    );
    let hist_json: serde_json::Value = serde_json::from_slice(&hist_out.stdout).unwrap();
    assert!(hist_json["metrics"]["tissue_area_px"].as_u64().unwrap() > 0);
    assert!(hist_json["metrics"]["pixel_h_score"]
        .as_f64()
        .unwrap()
        .is_finite());

    // 2) Live real-world dataset verification when `/tmp/pixelogy-real-data/` is available
    let gel_path = std::path::Path::new("/tmp/pixelogy-real-data/blot/gel.tif");
    if gel_path.is_file() {
        let gel_out = Command::new(hpc_bin())
            .args([
                "quantify",
                gel_path.to_str().unwrap(),
                "--mode",
                "blot",
                "--json",
            ])
            .output()
            .unwrap();
        assert_eq!(
            gel_out.status.code(),
            Some(EXIT_OK),
            "gel.tif stderr: {}",
            String::from_utf8_lossy(&gel_out.stderr)
        );
        let j: serde_json::Value = serde_json::from_slice(&gel_out.stdout).unwrap();
        assert_eq!(j["metrics"]["light_background"].as_bool(), Some(true));
        let lanes = j["metrics"]["lane_count"].as_u64().unwrap();
        assert!(
            (4..=6).contains(&lanes),
            "NIH gel.tif must detect all vertical dilution lanes (4-5), got {lanes}"
        );
    }

    let ihc_png = std::path::Path::new("/tmp/pixelogy-real-data/histology/ihc_hdab.png");
    if ihc_png.is_file() {
        let out = Command::new(hpc_bin())
            .args([
                "quantify",
                ihc_png.to_str().unwrap(),
                "--mode",
                "histology",
                "--json",
            ])
            .output()
            .unwrap();
        assert_eq!(
            out.status.code(),
            Some(EXIT_OK),
            "ihc_hdab.png stderr: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let j: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
        assert!(j["metrics"]["positive_area_pct"].as_f64().unwrap() > 1.0);
        assert!(j["metrics"]["pixel_h_score"].as_f64().unwrap() > 1.0);
    }

    let svs_path = std::path::Path::new("/tmp/pixelogy-real-data/histology/CMU-1-Small-Region.svs");
    if svs_path.is_file() {
        let audit_svs = Command::new(hpc_bin())
            .args(["audit", svs_path.to_str().unwrap(), "--json"])
            .output()
            .unwrap();
        assert_eq!(
            audit_svs.status.code(),
            Some(EXIT_OK),
            "Brightfield CMU-1 SVS must not trigger false INT-001 saturation blocker: {}",
            String::from_utf8_lossy(&audit_svs.stdout)
        );
    }

    let ome_comp =
        std::path::Path::new("/tmp/pixelogy-real-data/fluorescence/tubhiswt_C0_TP0.ome.tif");
    if ome_comp.is_file() {
        let coloc_ome = Command::new(hpc_bin())
            .args([
                "quantify",
                ome_comp.to_str().unwrap(),
                "--mode",
                "coloc",
                "--json",
            ])
            .output()
            .unwrap();
        assert_eq!(
            coloc_ome.status.code(),
            Some(EXIT_OK),
            "tubhiswt companion OME-TIFF coloc stderr: {}",
            String::from_utf8_lossy(&coloc_ome.stderr)
        );
        let j: serde_json::Value = serde_json::from_slice(&coloc_ome.stdout).unwrap();
        assert!(j["metrics"]["pearson_r"].as_f64().unwrap().is_finite());
    }

    let mitosis = std::path::Path::new("/tmp/pixelogy-real-data/fluorescence/mitosis.tif");
    if mitosis.is_file() {
        let wound_5d = Command::new(hpc_bin())
            .args([
                "quantify",
                mitosis.to_str().unwrap(),
                "--mode",
                "wound",
                "--json",
            ])
            .output()
            .unwrap();
        assert_eq!(wound_5d.status.code(), Some(EXIT_OK));
        let j: serde_json::Value = serde_json::from_slice(&wound_5d.stdout).unwrap();
        assert_eq!(
            j["metrics"]["timepoints"].as_array().map(Vec::len),
            Some(51),
            "5D mitosis.tif wound mode must select exactly 51 T-frames (not 510 C*Z*T planes)"
        );
    }

    // 3) Uncalibrated single-dish colony regression (must succeed with calibrated=false, NOT exit 2)
    let colony_uncal = Command::new(hpc_bin())
        .args([
            "quantify",
            rgb_path.to_str().unwrap(),
            "--mode",
            "colony",
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(
        colony_uncal.status.code(),
        Some(EXIT_OK),
        "Uncalibrated colony stderr: {}",
        String::from_utf8_lossy(&colony_uncal.stderr)
    );
    let colony_u_json: serde_json::Value = serde_json::from_slice(&colony_uncal.stdout).unwrap();
    assert_eq!(
        colony_u_json["metrics"]["calibrated"].as_bool(),
        Some(false)
    );

    for real_colony in [
        "/tmp/pixelogy-real-data/assays/Cell_Colony.jpg",
        "/tmp/pixelogy-real-data/assays/blobs.gif",
    ] {
        let p = std::path::Path::new(real_colony);
        if p.is_file() {
            let out = Command::new(hpc_bin())
                .args(["quantify", real_colony, "--mode", "colony", "--json"])
                .output()
                .unwrap();
            assert_eq!(
                out.status.code(),
                Some(EXIT_OK),
                "{real_colony} colony stderr: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            let j: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
            assert_eq!(j["metrics"]["calibrated"].as_bool(), Some(false));
            assert!(
                j["metrics"]["wells"][0]["colony_count"].as_u64().unwrap() > 10,
                "{real_colony} should detect real colonies/blobs"
            );
        }
    }

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn test_calibration_honesty_stain_default_recipe_and_batch_overlays() {
    let tmp = unique_temp_dir("calibration_regressions");
    std::fs::create_dir_all(&tmp).unwrap();

    // 1. Uncalibrated TIFF must keep um_per_px = null and refuse physical area units
    let w = 48u32;
    let h = 48u32;
    let mut rgb = vec![245u8; (w * h * 3) as usize];
    for y in 12..36 {
        for x in 12..36 {
            let idx = ((y * w + x) * 3) as usize;
            rgb[idx] = 150;
            rgb[idx + 1] = 110;
            rgb[idx + 2] = 175;
        }
    }
    let uncal_tif = tmp.join("uncal_slide.tif");
    let tif_bytes = pixelogy_codecs::encode_tiff_u8(w, h, 3, &rgb, None).unwrap();
    std::fs::write(&uncal_tif, &tif_bytes).unwrap();

    // Default histology preset aligns with GUI (`he`, NOT `hdab`!) when no `--stain` or filename hint is set
    let hist_default = Command::new(hpc_bin())
        .args([
            "quantify",
            uncal_tif.to_str().unwrap(),
            "--mode",
            "histology",
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(hist_default.status.code(), Some(EXIT_OK));
    let hist_json: serde_json::Value = serde_json::from_slice(&hist_default.stdout).unwrap();
    assert!(hist_json["um_per_px"].is_null());
    assert_eq!(
        hist_json["calibration_source"].as_str(),
        Some("uncalibrated")
    );
    assert_eq!(
        hist_json["metrics"]["preset"]["preset"].as_str(),
        Some("he")
    );
    assert!(hist_json["metrics"]["tissue_area_mm2"].is_null());
    assert!(hist_json["metrics"]["nuclei_per_mm2"].is_null());

    // Explicit `--stain hdab` overrides default cleanly
    let hist_hdab = Command::new(hpc_bin())
        .args([
            "quantify",
            uncal_tif.to_str().unwrap(),
            "--mode",
            "histology",
            "--stain",
            "hdab",
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(hist_hdab.status.code(), Some(EXIT_OK));
    let hist_hdab_json: serde_json::Value = serde_json::from_slice(&hist_hdab.stdout).unwrap();
    assert_eq!(
        hist_hdab_json["metrics"]["preset"]["preset"].as_str(),
        Some("hdab")
    );

    // Brightfield RGB slide passed to `--mode segment` refuses with exit 2 unless explicitly allowed;
    // with `--allow-brightfield-segment`, uncalibrated segment mode refuses physical units cleanly.
    let seg_bf_refused = Command::new(hpc_bin())
        .args([
            "quantify",
            uncal_tif.to_str().unwrap(),
            "--mode",
            "segment",
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(seg_bf_refused.status.code(), Some(EXIT_USAGE_OR_SCHEMA));

    let seg_uncal = Command::new(hpc_bin())
        .args([
            "quantify",
            uncal_tif.to_str().unwrap(),
            "--mode",
            "segment",
            "--allow-brightfield-segment",
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(seg_uncal.status.code(), Some(EXIT_OK));
    let seg_json: serde_json::Value = serde_json::from_slice(&seg_uncal.stdout).unwrap();
    assert!(seg_json["um_per_px"].is_null());
    assert_eq!(
        seg_json["metrics"]["physical_metrics"]["status"].as_str(),
        Some("refused")
    );

    // 2. Header-driven `estimate_item_bytes` reflects decoded dimensions
    let large_w = 1024u32;
    let large_h = 1024u32;
    let zeros = vec![0u8; (large_w * large_h * 3) as usize];
    let large_tif = tmp.join("large_blank.tif");
    std::fs::write(
        &large_tif,
        pixelogy_codecs::encode_tiff_u8(large_w, large_h, 3, &zeros, None).unwrap(),
    )
    .unwrap();
    let est = pixelogy_cli::batch::estimate_item_bytes(large_tif.to_str().unwrap());
    assert!(
        est >= (large_w as u64) * (large_h as u64) * 3 * 4,
        "header estimate ({est}) must cover width*height*spp*bps*4"
    );

    // 3. Recipe support & unsupported op rejection
    let bad_recipe = tmp.join("bad_recipe.json");
    std::fs::write(
        &bad_recipe,
        serde_json::to_vec_pretty(&serde_json::json!({
            "schema_version": "pixelogy-recipe-v1",
            "steps": [{ "step_id": "s1", "op": "nonexistent.magicOp", "params": {} }]
        }))
        .unwrap(),
    )
    .unwrap();
    let bad_rec_out = Command::new(hpc_bin())
        .args([
            "quantify",
            "western_blot_dilution_v1",
            "--mode",
            "blot",
            "--recipe",
            bad_recipe.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(bad_rec_out.status.code(), Some(EXIT_USAGE_OR_SCHEMA));

    let good_recipe = tmp.join("blot_2lanes_recipe.json");
    std::fs::write(
        &good_recipe,
        serde_json::to_vec_pretty(&serde_json::json!({
            "schema_version": "pixelogy-recipe-v1",
            "steps": [{ "step_id": "s1", "op": "blot.detectLanes", "params": { "expectedLanes": 2 } }]
        }))
        .unwrap(),
    )
    .unwrap();
    let good_rec_out = Command::new(hpc_bin())
        .args([
            "quantify",
            "western_blot_dilution_v1",
            "--mode",
            "blot",
            "--recipe",
            good_recipe.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(good_rec_out.status.code(), Some(EXIT_OK));
    let good_rec_json: serde_json::Value = serde_json::from_slice(&good_rec_out.stdout).unwrap();
    assert_eq!(good_rec_json["metrics"]["lane_count"].as_u64(), Some(2));

    // 4. Batch emits Okabe-Ito overlay PNG + label mask + OSI Design metadata & rejects stain conflict
    let batch_manifest = tmp.join("batch_design.json");
    std::fs::write(
        &batch_manifest,
        serde_json::to_vec_pretty(&serde_json::json!({
            "cohort_id": "osi_design_batch",
            "items": [{
                "id": "fov_1",
                "input": uncal_tif.to_str().unwrap(),
                "mode": "histology",
                "stain": "he",
                "sample_id": "S01",
                "biological_replicate_id": "mouse_1",
                "technical_replicate_id": "fov_1",
                "condition": "treated"
            }]
        }))
        .unwrap(),
    )
    .unwrap();

    // Conflicting `--stain hdab` vs manifest `"stain": "he"` must fail exit 2
    let conflict_out = Command::new(hpc_bin())
        .args([
            "batch",
            "--manifest",
            batch_manifest.to_str().unwrap(),
            "--stain",
            "hdab",
            "--out",
            tmp.join("batch_conflict").to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(conflict_out.status.code(), Some(EXIT_USAGE_OR_SCHEMA));

    // Valid batch produces uint32 label mask + lossless PNG overlay + OSI Design fields
    let batch_out_dir = tmp.join("batch_ok");
    let batch_ok = Command::new(hpc_bin())
        .args([
            "batch",
            "--manifest",
            batch_manifest.to_str().unwrap(),
            "--stain",
            "he",
            "--out",
            batch_out_dir.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(batch_ok.status.code(), Some(EXIT_OK));
    let batch_json: serde_json::Value = serde_json::from_slice(&batch_ok.stdout).unwrap();
    let item0 = &batch_json["results"][0];
    assert_eq!(item0["biological_replicate_id"].as_str(), Some("mouse_1"));
    assert_eq!(item0["technical_replicate_id"].as_str(), Some("fov_1"));
    assert_eq!(item0["condition"].as_str(), Some("treated"));
    let overlay_path = item0["overlay_png_file"].as_str().unwrap();
    let overlay_bytes = std::fs::read(overlay_path).unwrap();
    assert_eq!(
        &overlay_bytes[0..8],
        &[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A],
        "batch must emit valid lossless PNG overlay"
    );
    let mask_path = item0["label_mask_file"].as_str().unwrap();
    assert!(std::path::Path::new(mask_path).is_file());

    let _ = std::fs::remove_dir_all(&tmp);
}
