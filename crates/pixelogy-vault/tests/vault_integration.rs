#![forbid(unsafe_code)]

use pixelogy_codecs::types::DetectedFormat;
use pixelogy_codecs::{encode_tiff_u16, encode_tiff_u8};
use pixelogy_engine::manuscript_scanner::{apply_dihedral_transform, DihedralTransform};
use pixelogy_vault::{
    compute_morphology_embedding_from_plane, DraftFigureInput, DuplicationGuardOptions,
    MetadataQuery, VaultIndex, VAULT_BIN_FILENAME, VAULT_JSON_FILENAME,
};
use std::fs;
use std::path::Path;
use std::time::Instant;
use tempfile::TempDir;

/// Deterministic rich microscopy-like synthetic 2D field (distinct cells/puncta + filaments)
/// seeded by `seed` so independent experiments are genuinely uncorrelated.
fn synth_microscopy_field(w: usize, h: usize, seed: u64) -> Vec<f64> {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA076_1D64_78BD_642F;
    let mut next_u64 = || -> u64 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut next_f64 = || -> f64 { ((next_u64() >> 11) as f64) / ((1u64 << 53) as f64) };

    let mut img = vec![0.04_f64; w * h];
    // Place 45 synthetic Gaussian "nuclei / puncta" with distinct positions, sizes, amplitudes.
    for _ in 0..45 {
        let cx = next_f64() * (w as f64);
        let cy = next_f64() * (h as f64);
        let sigma = 2.0 + next_f64() * 5.5;
        let amp = 0.25 + next_f64() * 0.65;
        let inv2s2 = 1.0 / (2.0 * sigma * sigma);
        let r = (sigma * 3.5).ceil() as isize;
        let y0 = (cy as isize - r).max(0) as usize;
        let y1 = (cy as isize + r + 1).min(h as isize) as usize;
        let x0 = (cx as isize - r).max(0) as usize;
        let x1 = (cx as isize + r + 1).min(w as isize) as usize;
        for y in y0..y1 {
            let dy = (y as f64) - cy;
            for x in x0..x1 {
                let dx = (x as f64) - cx;
                img[y * w + x] += amp * (-(dx * dx + dy * dy) * inv2s2).exp();
            }
        }
    }
    // Add subtle deterministic sensor texture and soft-compress bright overlaps (avoiding flat-top clipping).
    let max_v = img.iter().copied().fold(1.0_f64, f64::max);
    for v in &mut img {
        let noise = (next_f64() - 0.5) * 0.04;
        *v = ((*v / max_v) + noise).clamp(0.01, 0.99);
    }
    img
}

/// Synthetic striated filamentous image (clearly distinct morphology from sparse puncta).
fn synth_filament_field(w: usize, h: usize, phase: f64, horizontal: bool) -> Vec<f64> {
    let mut img = vec![0.0_f64; w * h];
    for y in 0..h {
        for x in 0..w {
            let coord = if horizontal { y as f64 } else { x as f64 };
            let cross = if horizontal { x as f64 } else { y as f64 };
            let v = 0.5
                + 0.35 * (coord * 0.55 + phase).sin()
                + 0.12 * (cross * 0.08 + coord * 0.2).cos();
            img[y * w + x] = v.clamp(0.0, 1.0);
        }
    }
    img
}

fn write_u16_tiff(path: &Path, w: usize, h: usize, field: &[f64], saturate_patch: bool) {
    if let Some(p) = path.parent() {
        fs::create_dir_all(p).unwrap();
    }
    let mut px: Vec<u16> = field
        .iter()
        .map(|&v| (v.clamp(0.0, 1.0) * 50000.0).round() as u16)
        .collect();
    if saturate_patch {
        // Inject a clear 10x10 saturated detector ceiling plateau at 65535.
        for y in 4..14 {
            for x in 4..14 {
                px[y * w + x] = 65535;
            }
        }
    }
    let bytes = encode_tiff_u16(w as u32, h as u32, 1, &px, None).expect("encode u16 tiff");
    fs::write(path, bytes).unwrap();
}

fn write_u8_tiff(path: &Path, w: usize, h: usize, field: &[f64]) {
    if let Some(p) = path.parent() {
        fs::create_dir_all(p).unwrap();
    }
    let px: Vec<u8> = field
        .iter()
        .map(|&v| (v.clamp(0.0, 1.0) * 220.0).round() as u8)
        .collect();
    let bytes = encode_tiff_u8(w as u32, h as u32, 1, &px, None).expect("encode u8 tiff");
    fs::write(path, bytes).unwrap();
}

#[test]
fn integration_vault_indexing_persistence_metadata_similarity_and_duplication_shield() {
    let tmp = TempDir::new().unwrap();
    let lab_root = tmp.path().join("lab_archive");
    let store_dir = tmp.path().join("vault_store");
    fs::create_dir_all(&lab_root).unwrap();

    // Create historical lab folders across prior papers/experiments.
    let exp_2024 = lab_root.join("paper_2024_nature");
    let exp_2025 = lab_root.join("paper_2025_cell");
    let exp_2026 = lab_root.join("exp_2026_screen");

    // Rich unique microscopy fields for prior lab files
    let prior_target_field = synth_microscopy_field(144, 144, 1001);
    let prior_other_1 = synth_microscopy_field(128, 128, 2002);
    let prior_other_2 = synth_microscopy_field(128, 128, 3003);
    let prior_other_3 = synth_microscopy_field(128, 128, 4004);
    let filament_h = synth_filament_field(96, 96, 0.0, true);
    let filament_v = synth_filament_field(96, 96, 0.0, false);

    write_u16_tiff(
        &exp_2024.join("fig2_wt_cortex_dapi.tif"),
        144,
        144,
        &prior_target_field,
        false,
    );
    write_u16_tiff(
        &exp_2024.join("fig3_ko_saturated_gfp.tif"),
        128,
        128,
        &prior_other_1,
        true,
    );
    write_u8_tiff(
        &exp_2025.join("ctrl_liver_panel_a.tif"),
        128,
        128,
        &prior_other_2,
    );
    write_u16_tiff(
        &exp_2025.join("treated_liver_panel_b.tif"),
        128,
        128,
        &prior_other_3,
        false,
    );
    write_u8_tiff(
        &exp_2026.join("actin_horizontal_fibers.tif"),
        96,
        96,
        &filament_h,
    );
    write_u8_tiff(
        &exp_2026.join("actin_vertical_fibers.tif"),
        96,
        96,
        &filament_v,
    );

    // 1. Incremental indexing + persistence round-trip (`vault.json` + `vault.bin`).
    let mut vault = VaultIndex::open(&store_dir).expect("open fresh vault");
    let first_report = vault
        .index_directory(&lab_root)
        .expect("index lab archive");
    assert_eq!(first_report.indexed_new, 6);
    assert_eq!(first_report.skipped_unchanged, 0);
    assert_eq!(first_report.failed_files, 0);
    assert_eq!(vault.len(), 6);

    vault.save(&store_dir).expect("save vault store");
    assert!(store_dir.join(VAULT_JSON_FILENAME).is_file());
    assert!(store_dir.join(VAULT_BIN_FILENAME).is_file());

    // Reload from disk and verify incremental re-index skips all 6 unchanged files!
    let mut reloaded = VaultIndex::open(&store_dir).expect("reload vault from disk");
    assert_eq!(reloaded.len(), 6);
    let second_report = reloaded
        .index_directory(&lab_root)
        .expect("incremental re-index");
    assert_eq!(second_report.indexed_new, 0);
    assert_eq!(second_report.reindexed_modified, 0);
    assert_eq!(second_report.skipped_unchanged, 6);

    // Verify cryptographic hashes (SHA-256 + BLAKE3) and saturation metrics are populated.
    for entry in reloaded.entries() {
        assert_eq!(entry.file_sha256.len(), 64);
        assert_eq!(entry.file_blake3.len(), 64);
        assert_eq!(entry.pixel_sha256.len(), 64);
        assert_eq!(entry.pixel_blake3.len(), 64);
        assert!(entry.tile_fingerprint_count > 0);
    }

    // 2. Structured Spotlight metadata search (`search_metadata`).
    let sat_hits = reloaded
        .search_metadata(&MetadataQuery {
            min_saturation_fraction: Some(0.005),
            ..MetadataQuery::default()
        })
        .expect("saturation search");
    assert_eq!(sat_hits.len(), 1);
    assert_eq!(sat_hits[0].filename, "fig3_ko_saturated_gfp.tif");
    assert!(sat_hits[0].is_saturated);

    let dim_regex_hits = reloaded
        .search_metadata(&MetadataQuery {
            formats: Some(vec![DetectedFormat::Tiff]),
            min_width: Some(128),
            max_width: Some(144),
            filename_regex: Some(r"(?i)cortex|liver".to_string()),
            ..MetadataQuery::default()
        })
        .expect("dimension + regex search");
    assert_eq!(dim_regex_hits.len(), 3);
    assert!(dim_regex_hits
        .iter()
        .any(|e| e.filename == "fig2_wt_cortex_dapi.tif"));

    // Invalid regex returns clean VaultError::InvalidQuery.
    assert!(reloaded
        .search_metadata(&MetadataQuery {
            filename_regex: Some("[unclosed".to_string()),
            ..MetadataQuery::default()
        })
        .is_err());

    // 3. Visual similarity retrieval (`search_similar_patches` in < 20 ms).
    let query_filament = synth_filament_field(96, 96, 0.35, true);
    let query_emb = compute_morphology_embedding_from_plane(&query_filament, 96, 96);
    let sim_t0 = Instant::now();
    let sim_hits = reloaded
        .search_similar_patches(&query_emb, 3)
        .expect("similarity search");
    let sim_ms = sim_t0.elapsed().as_secs_f64() * 1000.0;
    assert!(
        sim_ms < 20.0,
        "visual similarity search took {sim_ms:.2} ms (budget < 20 ms)"
    );
    assert_eq!(sim_hits.len(), 3);
    assert_eq!(
        sim_hits[0].relative_path,
        "exp_2026_screen/actin_horizontal_fibers.tif",
        "top visual match must be horizontal filament image, got {:?}",
        sim_hits[0]
    );
    assert!(sim_hits[0].cosine_similarity > 0.90);

    // 4. Pre-Submission Lab-Wide Cross-Paper Duplication Guard (`check_draft_against_vault`).
    // Create a draft manuscript with TWO panels:
    //   - `Draft_Fig1A_Clean`: brand-new independent experiment (must produce 0 false positives!)
    //   - `Draft_Fig1B_InjectedCropRot90`: a 72x72 crop taken from arbitrary offset (31, 43) of
    //     `paper_2024_nature/fig2_wt_cortex_dapi.tif`, rotated 90 degrees (`Rot90`), AND linearly
    //     contrast-stretched (`1.18 * v + 0.05`)!
    let clean_draft_field = synth_microscopy_field(96, 96, 9999);

    let crop_x = 31usize;
    let crop_y = 43usize;
    let crop_w = 72usize;
    let crop_h = 72usize;
    let mut cropped = Vec::with_capacity(crop_w * crop_h);
    for y in crop_y..(crop_y + crop_h) {
        for x in crop_x..(crop_x + crop_w) {
            cropped.push(prior_target_field[y * 144 + x]);
        }
    }
    let (rotated, rw, rh) =
        apply_dihedral_transform(&cropped, crop_w, crop_h, DihedralTransform::Rot90)
            .expect("apply Rot90");
    // Apply mild linear brightness/contrast adjustment to simulate real manuscript figure export.
    let adjusted_rotated: Vec<f64> = rotated
        .into_iter()
        .map(|v| (v * 1.18 + 0.05).clamp(0.0, 1.0))
        .collect();

    let draft_clean = DraftFigureInput::from_grayscale(
        "Draft_Fig1A_Clean",
        96,
        96,
        clean_draft_field,
    )
    .unwrap();
    let draft_injected = DraftFigureInput::from_grayscale(
        "Draft_Fig1B_InjectedCropRot90",
        rw,
        rh,
        adjusted_rotated,
    )
    .unwrap();

    let guard_report = reloaded
        .check_draft_against_vault(
            &[draft_clean, draft_injected],
            &DuplicationGuardOptions::default(),
        )
        .expect("run duplication guard");

    assert!(!guard_report.clean);
    assert_eq!(guard_report.draft_figure_count, 2);
    assert_eq!(guard_report.vault_entries_screened, 6);

    // Zero false positives on the clean independent draft panel!
    assert!(
        guard_report
            .findings
            .iter()
            .all(|f| f.draft_panel_id != "Draft_Fig1A_Clean"),
        "clean independent draft panel produced false positive(s): {:?}",
        guard_report.findings
    );

    // Must catch the cropped & rotated duplicate from `paper_2024_nature`!
    let caught: Vec<_> = guard_report
        .findings
        .iter()
        .filter(|f| f.draft_panel_id == "Draft_Fig1B_InjectedCropRot90")
        .collect();
    assert!(
        !caught.is_empty(),
        "duplication guard failed to catch injected cropped+Rot90 duplicate!"
    );
    let top = caught[0];
    assert_eq!(top.vault_relative_path, "paper_2024_nature/fig2_wt_cortex_dapi.tif");
    assert_eq!(top.vault_folder_group, "paper_2024_nature");
    assert_eq!(top.transform, DihedralTransform::Rot90);
    assert!(top.ncc >= 0.92, "expected high NCC, got {}", top.ncc);
    // Verify no false hits against unrelated vault files for the injected panel either.
    assert!(
        caught
            .iter()
            .all(|f| f.vault_relative_path == "paper_2024_nature/fig2_wt_cortex_dapi.tif"),
        "unexpected match against unrelated vault file: {caught:?}"
    );
}
