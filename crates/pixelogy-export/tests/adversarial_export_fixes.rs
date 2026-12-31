//! Focused adversarial regression tests covering all findings in `pixelogy-export`
//! from `adv-quant-core` (#129).

use std::collections::BTreeMap;

use pixelogy_export::package::{
    assemble_publication_package, build_uncropped_source_sheet, PublicationPackageInput,
    RawMembraneSheetInput,
};
use pixelogy_export::scene::{
    validate_scene, ExportAssets, ExportOptions, FigureAnnotation, FigurePanel, FigurePanelKind,
    FigureSceneIR, InterpolationMode, JournalPresetId, KdaTickSpec, KdaUnit, PanelRasterBuffer,
    RectMm, ScaleBarPosition, ScaleBarSpec, ScaleBarUnit, SourceCropPx,
};
use pixelogy_export::svg::export_svg;
use pixelogy_export::tiff_pace::export_tiff_archival_16bit;

fn base_micrograph_scene(preset: JournalPresetId) -> (FigureSceneIR, ExportAssets) {
    let mut assets = ExportAssets::new();
    assets.insert(
        "p_micro",
        PanelRasterBuffer::Rgb16 {
            width: 32,
            height: 32,
            data: vec![65535u16; 32 * 32 * 3],
        },
    );
    let scene = FigureSceneIR {
        schema_version: "figure-scene-ir-v1".into(),
        figure_id: "adv_fig".into(),
        title: "Adversarial Export Test".into(),
        journal_preset: preset,
        width_mm: 90.0,
        height_mm: 60.0,
        target_dpi: 300,
        background_color_hex: "#FFFFFF".into(),
        color_profile: "sRGB_IEC61966_2_1".into(),
        editable_text: true,
        lossless_only: true,
        panels: vec![FigurePanel {
            panel_id: "p_micro".into(),
            label: "A".into(),
            kind: FigurePanelKind::Micrograph,
            bounds_mm: RectMm {
                x_mm: 8.0,
                y_mm: 8.0,
                width_mm: 30.0,
                height_mm: 30.0,
            },
            source_asset_id: None,
            display_group_id: None,
            source_crop_px: None,
            channel_indices: vec![0],
            z_index: 0,
            t_index: 0,
            interpolation: InterpolationMode::Nearest,
            effective_dpi: 300.0,
            inset_parent_id: None,
            scale_bar: None,
            splice_markers: Vec::new(),
            kda_ticks: Vec::new(),
            layer_group: "panels".into(),
        }],
        annotations: Vec::new(),
        inset_callouts: Vec::new(),
        legend_draft: None,
    };
    (scene, assets)
}

#[test]
fn adv_export_methods_does_not_claim_unverified_cvd_or_hardcoded_tpn() {
    let (scene, assets) = base_micrograph_scene(JournalPresetId::Nature);
    let pkg = assemble_publication_package(
        &PublicationPackageInput {
            main_scene: scene,
            source_data_sheets: Vec::new(),
            raw_membranes: Vec::new(),
            raw_provenance_hashes: BTreeMap::new(),
            methods_input: None,
        },
        &assets,
        &ExportOptions {
            dpi_override: Some(300),
            bit_depth_16: false,
            enforce_journal_preflight: true,
            ..ExportOptions::default()
        },
    )
    .unwrap();

    assert!(
        !pkg.methods_boilerplate.contains("CIEDE2000"),
        "methods_input: None must not emit unverified CVD verification claim: {}",
        pkg.methods_boilerplate
    );
    assert!(
        !pkg.methods_boilerplate
            .contains("Total Protein Normalization"),
        "micrograph-only scene must not hardcode WesternBlot TPN claim: {}",
        pkg.methods_boilerplate
    );
}

#[test]
fn adv_export_plos_excluded_x_clears_cut_disclosure_and_centers_lane_labels() {
    let mem = RawMembraneSheetInput {
        asset_id: "blot_plos".into(),
        raw_sha256: "0123456789abcdef0123456789abcdef".into(),
        width_px: 600,
        height_px: 300,
        target_name: "ERK".into(),
        main_panel_label: "A".into(),
        crop_box_px: SourceCropPx {
            x: 50.0,
            y: 80.0,
            width: 400.0,
            height: 120.0,
        },
        all_lanes: vec![
            (1, "Ctrl".into(), 100.0),
            (2, "Drop".into(), 250.0),
            (3, "Drug".into(), 400.0),
        ],
        included_lanes: vec![1, 3],
        cut_prior_to_hybridization: true,
        display_min: 0.0,
        display_max: 65535.0,
        saturated_pixels: 0,
    };

    let sheet = build_uncropped_source_sheet("fig1", 0, JournalPresetId::Plos, &mem, false)
        .expect("valid membrane");
    let cut_y = sheet
        .annotations
        .iter()
        .find_map(|a| match a {
            FigureAnnotation::Text { id, y_mm, .. } if id.starts_with("sd_cut_") => Some(*y_mm),
            _ => None,
        })
        .expect("cut disclosure annotation missing");

    let (excl_y, excl_pt) = sheet
        .annotations
        .iter()
        .find_map(|a| match a {
            FigureAnnotation::ExcludedLaneX { y_mm, font_pt, .. } => Some((*y_mm, *font_pt)),
            _ => None,
        })
        .expect("PLOS ExcludedLaneX missing");

    let excl_cap_mm = excl_pt * 25.4 / 72.0;
    let excl_top_mm = excl_y - excl_cap_mm;
    assert!(
        excl_top_mm > cut_y + 2.0,
        "PLOS ExcludedLaneX top ({excl_top_mm:.2} mm) collides with cut disclosure ({cut_y:.2} mm)"
    );

    let svg = export_svg(&sheet, &ExportAssets::new(), &ExportOptions::default()).unwrap();
    assert!(
        svg.contains(r#"id="sd_lane_0_2""#) && svg.contains(r#"text-anchor="middle""#),
        "lane labels must use middle text-anchor to align with ExcludedLaneX"
    );
}

#[test]
fn adv_export_external_below_scale_bar_label_sits_below_bar() {
    let (mut scene, assets) = base_micrograph_scene(JournalPresetId::Nature);
    let sb = ScaleBarSpec {
        physical_length: 20.0,
        unit: ScaleBarUnit::Um,
        // 32 px * 2.0 um/px = 64 um FOV -> 20 um bar is exact 9.375 mm (fits cleanly in 30 mm panel!)
        physical_size_um_per_px: Some(2.0),
        bar_height_mm: 0.8,
        position: ScaleBarPosition::ExternalBelow,
        color_hex: "#000000".into(),
        pill_background_hex: Some("#FFFFFF".into()),
        show_label: true,
        font_pt: 7.0,
    };
    scene.panels[0].scale_bar = Some(sb);
    let svg = export_svg(&scene, &assets, &ExportOptions::default()).unwrap();
    // Panel bottom is y = 8 + 30 = 38.0 mm; bar sits at y = 39.2..40.0 mm;
    // ExternalBelow label baseline must sit strictly below 40.0 mm (around 43.07 mm).
    let marker = ">20 \u{00B5}m</text>";
    let end_pos = svg
        .find(marker)
        .expect("scale bar label text missing from SVG");
    let tag_start = svg[..end_pos]
        .rfind("<text ")
        .expect("text tag start missing");
    let text_tag = &svg[tag_start..end_pos];
    let y_attr = text_tag.split(" y=\"").nth(1).expect("y attribute missing");
    let label_y: f64 = y_attr.split('"').next().unwrap().parse().unwrap();
    assert!(
        label_y > 40.0,
        "ExternalBelow label_y ({label_y:.2} mm) must sit below bar bottom (40.0 mm)"
    );
}

#[test]
fn adv_export_validate_scene_rejects_nan_and_crop_safe() {
    let (mut scene, _) = base_micrograph_scene(JournalPresetId::Nature);
    scene.panels[0].bounds_mm.x_mm = f64::NAN;
    assert!(validate_scene(&scene).is_err());

    let (mut scene2, _) = base_micrograph_scene(JournalPresetId::Nature);
    scene2.annotations.push(FigureAnnotation::Text {
        id: "bad_txt".into(),
        x_mm: f64::INFINITY,
        y_mm: 10.0,
        text: "Oops".into(),
        font_family: "Arial".into(),
        font_pt: 8.0,
        bold: false,
        color_hex: "#000000".into(),
        layer_group: "annotations".into(),
    });
    assert!(validate_scene(&scene2).is_err());

    let buf = PanelRasterBuffer::Rgb8 {
        width: 4,
        height: 4,
        data: vec![128u8; 4 * 4 * 3],
    };
    let cropped = buf.crop(SourceCropPx {
        x: f64::NAN,
        y: 0.0,
        width: 2.0,
        height: 2.0,
    });
    assert_eq!(cropped.dimensions(), (4, 4));
}

#[test]
fn adv_export_16bit_tiff_preserves_auto_panel_label_and_kda_ticks() {
    let (mut scene, mut assets) = base_micrograph_scene(JournalPresetId::Nature);
    scene.width_mm = 30.0;
    scene.height_mm = 20.0;
    // Panel 0 sits at x_mm = 1.0 (< 4.0) so auto-emitted panel label "a" overlaps panel 0!
    scene.panels[0].bounds_mm = RectMm {
        x_mm: 1.0,
        y_mm: 2.0,
        width_mm: 12.0,
        height_mm: 14.0,
    };
    // Panel 1 sits immediately right of Panel 0 and has kDa ticks extending left into Panel 0!
    assets.insert(
        "p_blot",
        PanelRasterBuffer::Rgb16 {
            width: 16,
            height: 16,
            data: vec![65535u16; 16 * 16 * 3],
        },
    );
    scene.panels.push(FigurePanel {
        panel_id: "p_blot".into(),
        label: "B".into(),
        kind: FigurePanelKind::WesternBlot,
        bounds_mm: RectMm {
            x_mm: 14.0,
            y_mm: 2.0,
            width_mm: 12.0,
            height_mm: 14.0,
        },
        source_asset_id: None,
        display_group_id: None,
        source_crop_px: None,
        channel_indices: vec![0],
        z_index: 0,
        t_index: 0,
        interpolation: InterpolationMode::Bilinear,
        effective_dpi: 300.0,
        inset_parent_id: None,
        scale_bar: None,
        splice_markers: Vec::new(),
        kda_ticks: vec![KdaTickSpec {
            value: 50.0,
            unit: KdaUnit::KDa,
            y_offset_mm: 7.0,
        }],
        layer_group: "panels".into(),
    });

    let tiff_bytes = export_tiff_archival_16bit(&scene, &assets, 150).unwrap();
    let mut dec = tiff::decoder::Decoder::new(std::io::Cursor::new(&tiff_bytes)).unwrap();
    let tiff::decoder::DecodingResult::U16(vals) = dec.read_image().unwrap() else {
        panic!("expected 16-bit TIFF");
    };
    // Dark pixels from auto-label and kDa tick must still be present (not erased by pure-white 16-bit panel)
    let dark_pixels = vals.chunks_exact(3).filter(|px| px[0] < 30_000).count();
    assert!(
        dark_pixels > 20,
        "16-bit TIFF must preserve overlapping auto-label & kDa tick text (got {dark_pixels} dark pixels)"
    );
}

#[test]
fn adv_export_zero_dim_membrane_pkg_version_and_tiff_64m_cap_without_preflight() {
    use pixelogy_export::{export_lzw_tiff, ExportError};

    // 1. build_uncropped_source_sheet rejects width_px == 0 || height_px == 0 with InvalidScene
    let zero_mem = RawMembraneSheetInput {
        asset_id: "blot_zero".into(),
        raw_sha256: "a".repeat(64),
        width_px: 0,
        height_px: 100,
        target_name: "Actin".into(),
        main_panel_label: "A".into(),
        crop_box_px: SourceCropPx {
            x: 0.0,
            y: 0.0,
            width: 10.0,
            height: 10.0,
        },
        all_lanes: vec![],
        included_lanes: vec![],
        cut_prior_to_hybridization: false,
        display_min: 0.0,
        display_max: 65535.0,
        saturated_pixels: 0,
    };
    let err =
        build_uncropped_source_sheet("fig_zero", 0, JournalPresetId::Nature, &zero_mem, false)
            .expect_err("zero-dimension raw membrane must return ExportError::InvalidScene");
    assert!(matches!(err, ExportError::InvalidScene(_)));

    // 2. assemble_publication_package stamps CARGO_PKG_VERSION (not hardcoded "0.1.0")
    let (scene, assets) = base_micrograph_scene(JournalPresetId::Nature);
    let pkg = assemble_publication_package(
        &PublicationPackageInput {
            main_scene: scene,
            source_data_sheets: vec![],
            raw_membranes: vec![],
            raw_provenance_hashes: BTreeMap::new(),
            methods_input: None,
        },
        &assets,
        &ExportOptions {
            enforce_journal_preflight: false,
            dpi_override: Some(150),
            ..ExportOptions::default()
        },
    )
    .unwrap();
    assert_eq!(pkg.manifest.software_version, env!("CARGO_PKG_VERSION"));
    assert!(pkg.methods_boilerplate.contains(env!("CARGO_PKG_VERSION")));

    // 3. export_lzw_tiff enforces <= 64_000_000 px cap even when enforce_journal_preflight == false
    let (mut huge_scene, huge_assets) = base_micrograph_scene(JournalPresetId::Nature);
    huge_scene.width_mm = 254.0; // 10 inches
    huge_scene.height_mm = 254.0; // 10 inches
    let oom_err = export_lzw_tiff(
        &huge_scene,
        &huge_assets,
        &ExportOptions {
            enforce_journal_preflight: false,
            dpi_override: Some(1000), // 10_000 x 10_000 = 100M px > 64M cap!
            ..ExportOptions::default()
        },
    )
    .expect_err("100M px raster must be capped even with enforce_journal_preflight=false");
    assert!(oom_err.to_string().contains("64000000"));
}

#[test]
fn tiff_8bit_and_16bit_render_real_pixels_and_preserve_16bit_with_scalebar_and_splice() {
    use pixelogy_export::scene::{SpliceMarkerSpec, SpliceMarkerStyle};
    use pixelogy_export::{build_srgb_icc_profile, export_tiff_pace_8bit};
    use std::collections::BTreeSet;

    // Construct a 64x64 16-bit ramp with 4096 distinct levels (0..65520 step 16)
    let w = 64u32;
    let h = 64u32;
    let gray16: Vec<u16> = (0..(w * h)).map(|i| (i * 16).min(65535) as u16).collect();
    let mut rgb16 = Vec::with_capacity((w * h * 3) as usize);
    for &v in &gray16 {
        rgb16.push(v);
        rgb16.push(v / 2);
        rgb16.push(65535 - v);
    }
    let gray8: Vec<u8> = (0..(w * h))
        .map(|i| ((i * 255) / (w * h - 1)) as u8)
        .collect();

    let make_scene_with_panel = |with_overlays: bool| FigureSceneIR {
        schema_version: "figure-scene-ir-v1".into(),
        figure_id: "tiff_pixel_preservation".into(),
        title: "Pixel Verification".into(),
        journal_preset: JournalPresetId::Plos,
        width_mm: 25.4, // 300x300 px @ 300 DPI
        height_mm: 25.4,
        target_dpi: 300,
        background_color_hex: "#000000".into(),
        color_profile: "sRGB_IEC61966_2_1".into(),
        editable_text: true,
        lossless_only: true,
        panels: vec![FigurePanel {
            panel_id: "p_ramp".into(),
            label: "A".into(),
            kind: FigurePanelKind::Micrograph,
            bounds_mm: RectMm {
                x_mm: 2.0,
                y_mm: 2.0,
                width_mm: 21.4,
                height_mm: 21.4,
            },
            source_asset_id: None,
            display_group_id: None,
            source_crop_px: None,
            channel_indices: vec![0],
            z_index: 0,
            t_index: 0,
            interpolation: InterpolationMode::Bilinear,
            effective_dpi: 300.0,
            inset_parent_id: None,
            scale_bar: if with_overlays {
                Some(ScaleBarSpec {
                    physical_length: 10.0,
                    unit: ScaleBarUnit::Um,
                    physical_size_um_per_px: Some(0.5), // 64 px * 0.5 = 32 um FOV -> 10 um = 6.688 mm
                    bar_height_mm: 0.9,
                    position: ScaleBarPosition::BottomRight,
                    color_hex: "#FFFFFF".into(),
                    pill_background_hex: None,
                    show_label: true,
                    font_pt: 7.0,
                })
            } else {
                None
            },
            splice_markers: if with_overlays {
                vec![SpliceMarkerSpec {
                    after_lane_index: 2,
                    x_offset_mm: 10.0,
                    style: SpliceMarkerStyle::WhiteGap2pt,
                    cross_gel: false,
                }]
            } else {
                Vec::new()
            },
            kda_ticks: Vec::new(),
            layer_group: "panels".into(),
        }],
        annotations: if with_overlays {
            vec![FigureAnnotation::Text {
                id: "ann_over".into(),
                x_mm: 4.0,
                y_mm: 6.0,
                text: "GFP".into(),
                font_family: "Arial".into(),
                font_pt: 8.0,
                bold: true,
                color_hex: "#FFFFFF".into(),
                layer_group: "annotations".into(),
            }]
        } else {
            Vec::new()
        },
        inset_callouts: Vec::new(),
        legend_draft: None,
    };

    // 1. PLOS-PACE 8-bit LZW TIFF MUST render non-blank pixels for Gray16, Rgb16, AND Gray8!
    for (name, buf) in [
        (
            "Gray16",
            PanelRasterBuffer::Gray16 {
                width: w,
                height: h,
                data: gray16.clone(),
            },
        ),
        (
            "Rgb16",
            PanelRasterBuffer::Rgb16 {
                width: w,
                height: h,
                data: rgb16.clone(),
            },
        ),
        (
            "Gray8",
            PanelRasterBuffer::Gray8 {
                width: w,
                height: h,
                data: gray8,
            },
        ),
    ] {
        let mut assets = ExportAssets::new();
        assets.insert("p_ramp", buf);
        let scene = make_scene_with_panel(false);
        let tif8 = export_tiff_pace_8bit(&scene, &assets, 300).unwrap();
        let mut dec = tiff::decoder::Decoder::new(std::io::Cursor::new(&tif8)).unwrap();
        let tiff::decoder::DecodingResult::U8(vals) = dec.read_image().unwrap() else {
            panic!("{name}: expected U8 TIFF");
        };
        let nonzero_px = vals
            .chunks_exact(3)
            .filter(|px| px[0] > 0 || px[1] > 0 || px[2] > 0)
            .count();
        let unique_r: BTreeSet<u8> = vals.chunks_exact(3).map(|px| px[0]).collect();
        assert!(
            nonzero_px > 40_000,
            "{name} PLOS-PACE 8-bit TIFF rendered blank panel! nonzero_px={nonzero_px}"
        );
        assert!(
            unique_r.len() >= 200,
            "{name} PLOS-PACE 8-bit TIFF missing gradient levels! unique_R={}",
            unique_r.len()
        );
    }

    // 2. Archival 16-bit TIFF WITH scale bar + splice marker + overlapping annotation MUST:
    //    (a) retain native 16-bit dynamic range (unique_R >= 3000, non_257_px > 0)
    //    (b) ALSO composite the crisp white scale bar and splice marker on top!
    let mut assets16 = ExportAssets::new();
    assets16.insert(
        "p_ramp",
        PanelRasterBuffer::Gray16 {
            width: w,
            height: h,
            data: gray16,
        },
    );
    let scene16 = make_scene_with_panel(true);
    let tif16 = export_tiff_archival_16bit(&scene16, &assets16, 300).unwrap();
    let mut dec16 = tiff::decoder::Decoder::new(std::io::Cursor::new(&tif16)).unwrap();
    let tiff::decoder::DecodingResult::U16(vals16) = dec16.read_image().unwrap() else {
        panic!("expected U16 TIFF");
    };
    let nonzero_px16 = vals16
        .chunks_exact(3)
        .filter(|px| px[0] > 0 || px[1] > 0 || px[2] > 0)
        .count();
    let unique_r16: BTreeSet<u16> = vals16.chunks_exact(3).map(|px| px[0]).collect();
    let non_257_px = vals16.chunks_exact(3).filter(|px| px[0] % 257 != 0).count();
    let pure_white_px = vals16
        .chunks_exact(3)
        .filter(|px| px[0] == 65535 && px[1] == 65535 && px[2] == 65535)
        .count();
    assert!(nonzero_px16 > 40_000, "16-bit TIFF panel blank!");
    assert!(
        unique_r16.len() >= 3000,
        "16-bit TIFF with scale bar lost 16-bit dynamic range! unique_R={}",
        unique_r16.len()
    );
    assert!(
        non_257_px > 30_000,
        "16-bit TIFF with scale bar was quantized to 8-bit! non_257_px={non_257_px}"
    );
    assert!(
        pure_white_px > 500,
        "16-bit TIFF missing white vector scale bar/splice overlay! pure_white_px={pure_white_px}"
    );

    // 3. sRGB ICC profile uses 1024-entry piecewise IEC 61966-2.1 TRC + Bradford `chad` tag
    let icc = build_srgb_icc_profile();
    assert!(
        icc.len() > 2000,
        "ICC profile must contain 1024-entry piecewise TRC"
    );
    assert!(
        icc.windows(4).any(|w| w == b"chad"),
        "ICC profile must include Bradford chad chromatic adaptation tag"
    );
}

#[test]
fn scale_bar_refuses_uncalibrated_and_never_clamps_without_updating_label() {
    use pixelogy_export::{export_pdf, ExportError};

    let (mut scene, assets) = base_micrograph_scene(JournalPresetId::Nature);
    scene.width_mm = 100.0;
    scene.height_mm = 60.0;
    scene.panels[0].bounds_mm = RectMm {
        x_mm: 10.0,
        y_mm: 10.0,
        width_mm: 80.0,
        height_mm: 40.0,
    };

    // 1. Uncalibrated panel (`physical_size_um_per_px: None`) MUST return PreflightError (never 18% bar)
    scene.panels[0].scale_bar = Some(ScaleBarSpec {
        physical_length: 50.0,
        unit: ScaleBarUnit::Um,
        physical_size_um_per_px: None,
        bar_height_mm: 0.8,
        position: ScaleBarPosition::BottomRight,
        color_hex: "#FFFFFF".into(),
        pill_background_hex: None,
        show_label: true,
        font_pt: 7.0,
    });
    assert!(matches!(
        export_svg(&scene, &assets, &ExportOptions::default()),
        Err(ExportError::PreflightError(_))
    ));
    assert!(matches!(
        export_pdf(&scene, &assets, &ExportOptions::default()),
        Err(ExportError::PreflightError(_))
    ));

    // 2. Missing FOV pixel width (no raster attached AND no source_crop_px) MUST also return PreflightError
    scene.panels[0]
        .scale_bar
        .as_mut()
        .unwrap()
        .physical_size_um_per_px = Some(0.5);
    assert!(matches!(
        export_svg(&scene, &ExportAssets::new(), &ExportOptions::default()),
        Err(ExportError::PreflightError(_))
    ));

    // 3. 62.5x silent clamping lie repro: 1000 px * 10 um/px = 10,000 um FOV on 80 mm panel,
    //    requested 1 um -> raw_w = 0.008 mm (< 0.5 mm). Must auto-select exact 100 um (0.800 mm)
    //    and update printed label to "100 µm" — NEVER emit width="0.500" labeled "1 µm"!
    scene.panels[0].source_crop_px = Some(SourceCropPx {
        x: 0.0,
        y: 0.0,
        width: 1000.0,
        height: 500.0,
    });
    scene.panels[0].scale_bar = Some(ScaleBarSpec {
        physical_length: 1.0,
        unit: ScaleBarUnit::Um,
        physical_size_um_per_px: Some(10.0),
        bar_height_mm: 0.8,
        position: ScaleBarPosition::BottomRight,
        color_hex: "#FFFFFF".into(),
        pill_background_hex: None,
        show_label: true,
        font_pt: 7.0,
    });
    // Use a vector-only layout so the 1000 px crop supplies the field of view.
    let svg = export_svg(&scene, &ExportAssets::new(), &ExportOptions::default()).unwrap();
    assert!(
        svg.contains(r#"width="0.800""#),
        "expected exact 0.800 mm bar for 100 um on 10,000 um / 80 mm panel, got:\n{svg}"
    );
    assert!(
        svg.contains(">100 \u{00B5}m</text>"),
        "expected updated 100 µm label matching 0.800 mm bar"
    );
    assert!(
        !svg.contains(">1 \u{00B5}m</text>") && !svg.contains(r#"width="0.500""#),
        "must never emit clamped 0.500 mm bar labeled 1 µm"
    );
}

#[test]
fn methods_input_none_never_fabricates_instrument_bit_depth_or_tpn() {
    let (mut scene, mut assets) = base_micrograph_scene(JournalPresetId::Plos);
    scene.panels[0].kind = FigurePanelKind::WesternBlot;
    scene.panels[0].source_asset_id = Some("raw_blot_1".into());
    scene.legend_draft = Some("Lanes 1-3 shown from single gel.".into());
    assets.insert(
        "raw_blot_1",
        PanelRasterBuffer::Gray8 {
            width: 32,
            height: 24,
            data: vec![120u8; 32 * 24],
        },
    );

    let sha = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    let pkg = assemble_publication_package(
        &PublicationPackageInput {
            main_scene: scene,
            source_data_sheets: Vec::new(),
            raw_membranes: vec![RawMembraneSheetInput {
                asset_id: "raw_blot_1".into(),
                raw_sha256: sha.into(),
                width_px: 32,
                height_px: 24,
                target_name: "p-ERK".into(),
                main_panel_label: "A".into(),
                crop_box_px: SourceCropPx {
                    x: 4.0,
                    y: 4.0,
                    width: 20.0,
                    height: 16.0,
                },
                all_lanes: vec![(1, "Ctrl".into(), 10.0), (2, "Drug".into(), 22.0)],
                included_lanes: vec![1, 2],
                cut_prior_to_hybridization: false,
                display_min: 0.0,
                display_max: 255.0,
                saturated_pixels: 0,
            }],
            raw_provenance_hashes: BTreeMap::new(),
            methods_input: None,
        },
        &assets,
        &ExportOptions {
            dpi_override: Some(300),
            enforce_journal_preflight: true,
            ..ExportOptions::default()
        },
    )
    .unwrap();

    let text = &pkg.methods_boilerplate;
    assert!(text.contains("Pixelogy"));
    assert!(text.contains(env!("CARGO_PKG_VERSION")));
    assert!(text.contains("methodsInput = None"));
    assert!(text.contains("raw_blot_1=0123456789abcdef"));
    assert!(text.contains("Lanes 1-3 shown from single gel"));
    for fabricated in [
        "Calibrated 16-bit Bio-Imager",
        "16-bit",
        "Total Protein Normalization",
        "linear physical-intensity quantification",
        "gamma = 1.0",
        "CIEDE2000",
    ] {
        assert!(
            !text.contains(fabricated),
            "methods_input: None fabricated claim '{fabricated}': {text}"
        );
    }
}

#[test]
fn package_requires_assets_reconciles_hashes_and_digests_all_outputs() {
    use pixelogy_engine::provenance::{hash_bytes_blake3, hash_bytes_sha256};
    use pixelogy_export::ExportError;

    let (mut scene, assets) = base_micrograph_scene(JournalPresetId::Nature);
    scene.panels[0].source_asset_id = Some("missing_main_asset".into());
    scene.panels[0].panel_id = "unattached_panel".into();

    // 1. Missing main figure asset must fail instead of rendering a placeholder.
    let err_main = assemble_publication_package(
        &PublicationPackageInput {
            main_scene: scene.clone(),
            source_data_sheets: Vec::new(),
            raw_membranes: Vec::new(),
            raw_provenance_hashes: BTreeMap::new(),
            methods_input: None,
        },
        &assets,
        &ExportOptions::default(),
    )
    .unwrap_err();
    assert!(matches!(err_main, ExportError::PreflightError(_)));

    // 2. Missing raw membrane asset must fail instead of rendering a placeholder labeled as uncropped source data.
    let (ok_scene, mut ok_assets) = base_micrograph_scene(JournalPresetId::Plos);
    let mem = RawMembraneSheetInput {
        asset_id: "missing_membrane".into(),
        raw_sha256: "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa".into(),
        width_px: 32,
        height_px: 24,
        target_name: "Actin".into(),
        main_panel_label: "A".into(),
        crop_box_px: SourceCropPx {
            x: 2.0,
            y: 2.0,
            width: 20.0,
            height: 16.0,
        },
        all_lanes: vec![(1, "Ctrl".into(), 12.0)],
        included_lanes: vec![1],
        cut_prior_to_hybridization: false,
        display_min: 0.0,
        display_max: 255.0,
        saturated_pixels: 0,
    };
    let err_mem = assemble_publication_package(
        &PublicationPackageInput {
            main_scene: ok_scene.clone(),
            source_data_sheets: Vec::new(),
            raw_membranes: vec![mem.clone()],
            raw_provenance_hashes: BTreeMap::new(),
            methods_input: None,
        },
        &ok_assets,
        &ExportOptions::default(),
    )
    .unwrap_err();
    assert!(matches!(err_mem, ExportError::PreflightError(_)));

    // 3. Conflicting raw SHA-256 hash between raw_provenance_hashes and raw_membranes must fail.
    ok_assets.insert(
        "missing_membrane",
        PanelRasterBuffer::Gray8 {
            width: 32,
            height: 24,
            data: vec![100u8; 32 * 24],
        },
    );
    let mut bad_hashes = BTreeMap::new();
    bad_hashes.insert(
        "missing_membrane".into(),
        "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb".into(),
    );
    let err_hash = assemble_publication_package(
        &PublicationPackageInput {
            main_scene: ok_scene.clone(),
            source_data_sheets: Vec::new(),
            raw_membranes: vec![mem.clone()],
            raw_provenance_hashes: bad_hashes,
            methods_input: None,
        },
        &ok_assets,
        &ExportOptions::default(),
    )
    .unwrap_err();
    assert!(
        matches!(&err_hash, ExportError::PreflightError(m) if m.contains("conflicting raw SHA-256")),
        "expected conflicting hash error, got {err_hash:?}"
    );

    // 4. Valid package reconciles membrane hashes into manifest and hashes all returned outputs
    //    (main SVG/PDF/TIFF, source data SVGs, source data PDF, and Methods text).
    let pkg = assemble_publication_package(
        &PublicationPackageInput {
            main_scene: ok_scene,
            source_data_sheets: Vec::new(),
            raw_membranes: vec![mem],
            raw_provenance_hashes: BTreeMap::new(),
            methods_input: None,
        },
        &ok_assets,
        &ExportOptions {
            dpi_override: Some(300),
            enforce_journal_preflight: true,
            ..ExportOptions::default()
        },
    )
    .unwrap();

    assert_eq!(
        pkg.manifest
            .raw_asset_sha256
            .get("missing_membrane")
            .map(String::as_str),
        Some("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa")
    );

    let find_digest = |name: &str| {
        pkg.manifest
            .artifacts
            .iter()
            .find(|a| a.filename == name)
            .unwrap_or_else(|| panic!("missing artifact digest for {name}"))
    };
    let sd_svg_name = format!("{}.svg", pkg.source_data_sheets[0].figure_id);
    let sd_svg_digest = find_digest(&sd_svg_name);
    assert_eq!(sd_svg_digest.byte_len, pkg.source_data_svgs[0].len());
    assert_eq!(
        sd_svg_digest.sha256,
        hash_bytes_sha256(pkg.source_data_svgs[0].as_bytes())
    );
    assert_eq!(
        sd_svg_digest.blake3,
        hash_bytes_blake3(pkg.source_data_svgs[0].as_bytes())
    );

    let methods_name = format!("{}_methods.md", pkg.manifest.figure_id);
    let methods_digest = find_digest(&methods_name);
    assert_eq!(methods_digest.byte_len, pkg.methods_boilerplate.len());
    assert_eq!(
        methods_digest.sha256,
        hash_bytes_sha256(pkg.methods_boilerplate.as_bytes())
    );
    assert_eq!(
        methods_digest.blake3,
        hash_bytes_blake3(pkg.methods_boilerplate.as_bytes())
    );

    // Total digests: main svg + main pdf + main tif + 1 source svg + source pdf + methods md = 6
    assert_eq!(pkg.manifest.artifacts.len(), 6);
}

/// Rewrite all ASCII `"DejaVu Sans"` and UTF-16BE `"DejaVu Sans"` occurrences inside a subsetted
/// TTF's `name` table to an arbitrary same-length custom family `"LabSansX999"` (11 chars) so we
/// can prove `export_lzw_tiff`, `export_svg`, and `export_pdf` register and render arbitrary
/// caller-supplied custom `regular_font_bytes` whose family name is NOT in any preset list.
fn build_renamed_custom_ttf_11chars() -> Vec<u8> {
    let src = include_bytes!("../assets/DejaVuSans-Subset.ttf");
    let mut out = src.to_vec();
    let old_ascii = b"DejaVu Sans";
    let new_ascii = b"LabSansX999";
    assert_eq!(old_ascii.len(), new_ascii.len());

    let mut i = 0usize;
    while i + old_ascii.len() <= out.len() {
        if &out[i..i + old_ascii.len()] == old_ascii {
            out[i..i + new_ascii.len()].copy_from_slice(new_ascii);
            i += new_ascii.len();
        } else {
            i += 1;
        }
    }

    let old_utf16: Vec<u8> = "DejaVu Sans"
        .encode_utf16()
        .flat_map(u16::to_be_bytes)
        .collect();
    let new_utf16: Vec<u8> = "LabSansX999"
        .encode_utf16()
        .flat_map(u16::to_be_bytes)
        .collect();
    assert_eq!(old_utf16.len(), new_utf16.len());

    let mut j = 0usize;
    while j + old_utf16.len() <= out.len() {
        if out[j..j + old_utf16.len()] == old_utf16[..] {
            out[j..j + new_utf16.len()].copy_from_slice(&new_utf16);
            j += new_utf16.len();
        } else {
            j += 1;
        }
    }
    out
}

#[test]
fn headless_linux_and_custom_font_8bit_and_16bit_tiff_render_crisp_text() {
    use pixelogy_export::{export_lzw_tiff, export_pdf, export_tiff_pace_8bit};

    let (mut scene, assets) = base_micrograph_scene(JournalPresetId::Plos);
    scene.width_mm = 68.0;
    scene.height_mm = 30.0;
    scene.panels[0].bounds_mm = RectMm {
        x_mm: 6.0,
        y_mm: 4.0,
        width_mm: 22.0,
        height_mm: 22.0,
    };
    scene.annotations.push(FigureAnnotation::Text {
        id: "ann_linux_txt".into(),
        x_mm: 32.0,
        y_mm: 16.0,
        text: "p-ERK 20 \u{00B5}m".into(),
        font_family: "Arial".into(),
        font_pt: 10.0,
        bold: true,
        color_hex: "#000000".into(),
        layer_group: "annotations".into(),
    });

    // 1. Default bundled font renders crisp dark text in 8-bit PLOS-PACE TIFF on headless Linux
    let tif8 = export_tiff_pace_8bit(&scene, &assets, 300).unwrap();
    let mut dec8 = tiff::decoder::Decoder::new(std::io::Cursor::new(&tif8)).unwrap();
    let tiff::decoder::DecodingResult::U8(px8) = dec8.read_image().unwrap() else {
        panic!("expected U8 TIFF");
    };
    let dark8 = px8.chunks_exact(3).filter(|p| p[0] < 120).count();
    assert!(
        dark8 > 200,
        "8-bit LZW TIFF dropped text on headless Linux! dark8={dark8}"
    );

    // 2. Arbitrary custom font family ("LabSansX999") renders in SVG, PDF, 8-bit TIFF, and 16-bit TIFF
    let custom_ttf = build_renamed_custom_ttf_11chars();
    let custom_opts_8 = ExportOptions {
        regular_font_bytes: Some(custom_ttf.clone()),
        bold_font_bytes: Some(custom_ttf.clone()),
        dpi_override: Some(300),
        bit_depth_16: false,
        enforce_journal_preflight: true,
    };
    let svg = export_svg(&scene, &assets, &custom_opts_8).unwrap();
    assert!(
        svg.contains("LabSansX999"),
        "SVG must prepend custom loaded font family name: {svg}"
    );
    let pdf = export_pdf(&scene, &assets, &custom_opts_8).unwrap();
    assert!(pdf.starts_with(b"%PDF-"));

    let custom_tif8 = export_lzw_tiff(&scene, &assets, &custom_opts_8).unwrap();
    let mut cdec8 = tiff::decoder::Decoder::new(std::io::Cursor::new(&custom_tif8)).unwrap();
    let tiff::decoder::DecodingResult::U8(cpx8) = cdec8.read_image().unwrap() else {
        panic!("expected U8 TIFF");
    };
    let custom_dark8 = cpx8.chunks_exact(3).filter(|p| p[0] < 120).count();
    assert!(
        custom_dark8 > 200,
        "custom font 8-bit TIFF silently dropped text! custom_dark8={custom_dark8}"
    );

    let mut scene16 = scene;
    scene16.journal_preset = JournalPresetId::Nature;
    let custom_tif16 = export_lzw_tiff(
        &scene16,
        &assets,
        &ExportOptions {
            bit_depth_16: true,
            ..custom_opts_8
        },
    )
    .unwrap();
    let mut cdec16 = tiff::decoder::Decoder::new(std::io::Cursor::new(&custom_tif16)).unwrap();
    let tiff::decoder::DecodingResult::U16(cpx16) = cdec16.read_image().unwrap() else {
        panic!("expected U16 TIFF");
    };
    let custom_dark16 = cpx16.chunks_exact(3).filter(|p| p[0] < 30_000).count();
    assert!(
        custom_dark16 > 200,
        "custom font 16-bit TIFF silently dropped text! custom_dark16={custom_dark16}"
    );
}

#[test]
fn package_rejects_zip_slip_traversal_and_loop_deduplicates_manifest_collisions() {
    use pixelogy_export::ExportError;
    use std::collections::BTreeSet;

    let (base_scene, assets) = base_micrograph_scene(JournalPresetId::Nature);

    // 1. Zip-Slip, absolute paths, backslashes, drive prefixes, and control characters MUST fail
    for unsafe_id in [
        "../evil",
        "foo/../bar",
        "/etc/passwd",
        "sub/fig1",
        "win\\fig1",
        "C:fig1",
        "nul\0fig",
        "ctrl\u{0007}fig",
        ".hidden",
        "..",
        " padded ",
    ] {
        let mut bad_main = base_scene.clone();
        bad_main.figure_id = unsafe_id.into();
        let err = assemble_publication_package(
            &PublicationPackageInput {
                main_scene: bad_main,
                source_data_sheets: Vec::new(),
                raw_membranes: Vec::new(),
                raw_provenance_hashes: BTreeMap::new(),
                methods_input: None,
            },
            &assets,
            &ExportOptions::default(),
        )
        .expect_err(&format!("unsafe main figure_id '{unsafe_id}' must fail"));
        assert!(matches!(err, ExportError::InvalidScene(_)));

        let mut bad_sheet = base_scene.clone();
        bad_sheet.figure_id = unsafe_id.into();
        let err_sheet = assemble_publication_package(
            &PublicationPackageInput {
                main_scene: base_scene.clone(),
                source_data_sheets: vec![bad_sheet],
                raw_membranes: Vec::new(),
                raw_provenance_hashes: BTreeMap::new(),
                methods_input: None,
            },
            &assets,
            &ExportOptions::default(),
        )
        .expect_err(&format!("unsafe sheet figure_id '{unsafe_id}' must fail"));
        assert!(matches!(err_sheet, ExportError::InvalidScene(_)));
    }

    // 2. Multi-way filename collision loop deduplication (including PLOS S1_raw_images.pdf collision!)
    let (mut plos_main, plos_assets) = base_micrograph_scene(JournalPresetId::Plos);
    plos_main.figure_id = "S1_raw_images".into();
    let mut sheet_a = plos_main.clone();
    sheet_a.figure_id = "S1_raw_images_2".into();
    let mut sheet_b = plos_main.clone();
    sheet_b.figure_id = "S1_raw_images".into(); // collides with main AND _2 collides with sheet_a -> must become _3!
    let mut sheet_c = plos_main.clone();
    sheet_c.figure_id = "s1_raw_images".into(); // case-insensitive collision -> must become _4!

    let pkg = assemble_publication_package(
        &PublicationPackageInput {
            main_scene: plos_main,
            source_data_sheets: vec![sheet_a, sheet_b, sheet_c],
            raw_membranes: Vec::new(),
            raw_provenance_hashes: BTreeMap::new(),
            methods_input: None,
        },
        &plos_assets,
        &ExportOptions {
            dpi_override: Some(300),
            enforce_journal_preflight: true,
            ..ExportOptions::default()
        },
    )
    .unwrap();

    let names_lower: BTreeSet<String> = pkg
        .manifest
        .artifacts
        .iter()
        .map(|a| a.filename.to_ascii_lowercase())
        .collect();
    assert_eq!(
        names_lower.len(),
        pkg.manifest.artifacts.len(),
        "manifest contains duplicate filenames: {:?}",
        pkg.manifest.artifacts
    );
    assert_eq!(pkg.source_data_filename, "S1_raw_images_2.pdf");
}

#[test]
fn scale_bar_never_emits_zero_guards_i64_overflow_rejects_oob_crop_and_anisotropy() {
    use pixelogy_export::{export_lzw_tiff, export_pdf, ExportError};

    // 1. Sub-0.01 mm length (0.0002 mm = 200 nm) normalizes cleanly instead of emitting "" or "0 mm"
    let (mut scene, assets) = base_micrograph_scene(JournalPresetId::Nature);
    scene.panels[0].scale_bar = Some(ScaleBarSpec {
        physical_length: 0.0002,
        unit: ScaleBarUnit::Mm,
        physical_size_um_per_px: Some(0.02), // 32 px * 0.02 = 0.64 um FOV -> 0.2 um bar = 9.375 mm
        bar_height_mm: 0.8,
        position: ScaleBarPosition::BottomRight,
        color_hex: "#000000".into(),
        pill_background_hex: None,
        show_label: true,
        font_pt: 7.0,
    });
    let svg_sub = export_svg(&scene, &assets, &ExportOptions::default()).unwrap();
    assert!(
        svg_sub.contains(">200 nm</text>"),
        "0.0002 mm must normalize to 200 nm, got:\n{svg_sub}"
    );
    assert!(!svg_sub.contains(">0 mm</text>") && !svg_sub.contains("> mm</text>"));

    // Sub-picometer bar (1e-5 nm) uses scientific notation and never prints "0 nm"
    scene.panels[0].scale_bar = Some(ScaleBarSpec {
        physical_length: 1e-5,
        unit: ScaleBarUnit::Nm,
        physical_size_um_per_px: Some(1e-9), // 32e-9 um = 3.2e-5 nm FOV -> 1e-5 nm = 9.375 mm
        bar_height_mm: 0.8,
        position: ScaleBarPosition::BottomRight,
        color_hex: "#000000".into(),
        pill_background_hex: None,
        show_label: true,
        font_pt: 7.0,
    });
    let svg_tiny = export_svg(&scene, &assets, &ExportOptions::default()).unwrap();
    assert!(
        svg_tiny.contains(">1e-5 nm</text>"),
        "expected scientific 1e-5 nm label, got:\n{svg_tiny}"
    );
    assert!(!svg_tiny.contains(">0 nm</text>"));

    // 2. Huge kDa tick (1e30 kDa) must NOT saturate `as i64` to 9223372036854775807
    let (mut huge_tick_scene, tick_assets) = base_micrograph_scene(JournalPresetId::Nature);
    huge_tick_scene.panels[0].kind = FigurePanelKind::WesternBlot;
    huge_tick_scene.panels[0].kda_ticks = vec![KdaTickSpec {
        value: 1e30,
        unit: KdaUnit::KDa,
        y_offset_mm: 10.0,
    }];
    let svg_huge = export_svg(&huge_tick_scene, &tick_assets, &ExportOptions::default()).unwrap();
    assert!(
        !svg_huge.contains("9223372036854775807"),
        "kDa tick saturated to i64::MAX: {svg_huge}"
    );
    assert!(svg_huge.contains(">1e30 kDa</text>"));
    let pdf_huge = export_pdf(&huge_tick_scene, &tick_assets, &ExportOptions::default()).unwrap();
    assert!(pdf_huge.starts_with(b"%PDF-"));

    // 3. Out-of-bounds sourceCropPx on 32x32 asset is rejected across SVG, PDF, and TIFF
    for oob_crop in [
        SourceCropPx {
            x: 100.0,
            y: 100.0,
            width: 32.0,
            height: 32.0,
        },
        SourceCropPx {
            x: 31.0,
            y: 31.0,
            width: 32.0,
            height: 32.0,
        },
        SourceCropPx {
            x: -1.0,
            y: 0.0,
            width: 16.0,
            height: 16.0,
        },
    ] {
        let (mut oob_scene, oob_assets) = base_micrograph_scene(JournalPresetId::Nature);
        oob_scene.panels[0].source_crop_px = Some(oob_crop);
        oob_scene.panels[0].scale_bar = Some(ScaleBarSpec {
            physical_length: 10.0,
            unit: ScaleBarUnit::Um,
            physical_size_um_per_px: Some(1.0),
            bar_height_mm: 0.8,
            position: ScaleBarPosition::BottomRight,
            color_hex: "#FFFFFF".into(),
            pill_background_hex: None,
            show_label: true,
            font_pt: 7.0,
        });
        assert!(matches!(
            export_svg(&oob_scene, &oob_assets, &ExportOptions::default()),
            Err(ExportError::InvalidScene(_))
        ));
        assert!(matches!(
            export_pdf(&oob_scene, &oob_assets, &ExportOptions::default()),
            Err(ExportError::InvalidScene(_))
        ));
        assert!(matches!(
            export_lzw_tiff(&oob_scene, &oob_assets, &ExportOptions::default()),
            Err(ExportError::InvalidScene(_))
        ));
    }

    // 4. Anisotropic aspect stretching (32x32 square image stretched 3:1 into 60x20 mm with scale bar) is refused
    let (mut aniso_scene, aniso_assets) = base_micrograph_scene(JournalPresetId::Nature);
    aniso_scene.panels[0].bounds_mm = RectMm {
        x_mm: 5.0,
        y_mm: 5.0,
        width_mm: 60.0,
        height_mm: 20.0,
    };
    aniso_scene.panels[0].scale_bar = Some(ScaleBarSpec {
        physical_length: 10.0,
        unit: ScaleBarUnit::Um,
        physical_size_um_per_px: Some(1.0),
        bar_height_mm: 0.8,
        position: ScaleBarPosition::BottomRight,
        color_hex: "#FFFFFF".into(),
        pill_background_hex: None,
        show_label: true,
        font_pt: 7.0,
    });
    assert!(matches!(
        export_svg(&aniso_scene, &aniso_assets, &ExportOptions::default()),
        Err(ExportError::PreflightError(_))
    ));
}

#[test]
fn truncated_buffers_and_nan_planes_return_export_error_without_panic() {
    use pixelogy_codecs::types::{ImagePlane, PixelBuffer, PixelType};
    use pixelogy_export::{export_pdf, export_tiff_pace_8bit};

    let malformed_buffers = [
        PanelRasterBuffer::Rgb16 {
            width: 32,
            height: 32,
            data: vec![1000u16; 10],
        },
        PanelRasterBuffer::Rgb8 {
            width: 32,
            height: 32,
            data: vec![100u8; 10],
        },
        PanelRasterBuffer::Gray16 {
            width: 32,
            height: 32,
            data: vec![1000u16; 10],
        },
        PanelRasterBuffer::Gray8 {
            width: 32,
            height: 32,
            data: vec![100u8; 10],
        },
        PanelRasterBuffer::Rgb16 {
            width: u32::MAX,
            height: u32::MAX,
            data: Vec::new(),
        },
    ];

    for bad_buf in malformed_buffers {
        assert!(bad_buf.validate().is_err());
        assert!(bad_buf.to_lossless_png().is_err());
        assert_eq!(bad_buf.to_rgb16(), (0, 0, Vec::new()));

        let (scene, _) = base_micrograph_scene(JournalPresetId::Plos);
        let mut bad_assets = ExportAssets::new();
        bad_assets.insert("p_micro", bad_buf);
        assert!(export_svg(&scene, &bad_assets, &ExportOptions::default()).is_err());
        assert!(export_pdf(&scene, &bad_assets, &ExportOptions::default()).is_err());
        assert!(export_tiff_pace_8bit(&scene, &bad_assets, 300).is_err());
        assert!(export_tiff_archival_16bit(&scene, &bad_assets, 150).is_err());
    }

    // F32 ImagePlane with NaN / truncated samples & NaN display bounds
    let nan_plane = ImagePlane {
        c: 0,
        z: 0,
        t: 0,
        width: 4,
        height: 4,
        samples_per_pixel: 1,
        source_pixel_type: PixelType::F32,
        effective_bit_depth: 32,
        pixels: PixelBuffer::F32(vec![f32::NAN, f32::INFINITY, 0.5]), // truncated AND NaN/Inf
        label: None,
    };
    assert!(PanelRasterBuffer::try_from_decoded_plane(
        &nan_plane,
        0.0,
        1.0,
        false,
        [1.0, 1.0, 1.0],
        true
    )
    .is_err());
    let sanitized = PanelRasterBuffer::from_decoded_plane(
        &nan_plane,
        f64::NAN,
        f64::INFINITY,
        false,
        [f64::NAN, 1.0, 1.0],
        true,
    );
    assert!(sanitized.validate().is_ok());
}

#[test]
fn preflight_hash_reconciliation_source_sheet_rgba8_svg_tiff_ascii_and_science_preset() {
    use pixelogy_export::scene::{journal_preset_spec, SpliceMarkerSpec, SpliceMarkerStyle};
    use pixelogy_export::{export_lzw_tiff, export_pdf, ExportError};
    use tiff::tags::Tag;

    // 1. Science (AAAS) preset updated to 57.0 mm single-column & requires_editable_vector_text = true
    let sci = journal_preset_spec(JournalPresetId::Science);
    assert!((sci.single_col_mm - 57.0).abs() < 1e-9);
    assert!(sci.requires_editable_vector_text);

    // 2. Duplicate panel_id & duplicate annotation.id rejected by validate_scene
    let (mut dup_panel_scene, _) = base_micrograph_scene(JournalPresetId::Nature);
    let cloned_p = dup_panel_scene.panels[0].clone();
    dup_panel_scene.panels.push(cloned_p);
    assert!(matches!(
        validate_scene(&dup_panel_scene),
        Err(ExportError::InvalidScene(_))
    ));

    let (mut dup_ann_scene, _) = base_micrograph_scene(JournalPresetId::Nature);
    let ann = FigureAnnotation::Text {
        id: "dup_id".into(),
        x_mm: 5.0,
        y_mm: 5.0,
        text: "A".into(),
        font_family: "Arial".into(),
        font_pt: 7.0,
        bold: false,
        color_hex: "#000000".into(),
        layer_group: "annotations".into(),
    };
    dup_ann_scene.annotations.push(ann.clone());
    dup_ann_scene.annotations.push(ann);
    assert!(matches!(
        validate_scene(&dup_ann_scene),
        Err(ExportError::InvalidScene(_))
    ));

    // 3. Strengthened enforce_journal_preflight across SVG/PDF/TIFF:
    //    dimensions, font size, editable_text, panel effective_dpi, and blot splice disclosure
    let pf_opts = ExportOptions {
        dpi_override: Some(300),
        enforce_journal_preflight: true,
        ..ExportOptions::default()
    };

    // (a) Oversized width (> 184 mm on Science)
    let (mut wide_scene, assets) = base_micrograph_scene(JournalPresetId::Science);
    wide_scene.width_mm = 210.0;
    assert!(matches!(
        export_svg(&wide_scene, &assets, &pf_opts),
        Err(ExportError::PreflightError(_))
    ));

    // (b) editable_text = false on Science (now requires editable vector text!)
    let (mut non_edit_sci, _) = base_micrograph_scene(JournalPresetId::Science);
    non_edit_sci.editable_text = false;
    assert!(matches!(
        export_pdf(&non_edit_sci, &assets, &pf_opts),
        Err(ExportError::PreflightError(_))
    ));

    // (c) Font size below journal minimum (4.0 pt < 6.0 pt on Science)
    let (mut tiny_font_scene, _) = base_micrograph_scene(JournalPresetId::Science);
    tiny_font_scene.annotations.push(FigureAnnotation::Text {
        id: "tiny".into(),
        x_mm: 10.0,
        y_mm: 50.0,
        text: "Too small".into(),
        font_family: "Helvetica".into(),
        font_pt: 4.0,
        bold: false,
        color_hex: "#000000".into(),
        layer_group: "annotations".into(),
    });
    assert!(matches!(
        export_svg(&tiny_font_scene, &assets, &pf_opts),
        Err(ExportError::PreflightError(_))
    ));

    // (d) Panel effective_dpi < 300
    let (mut low_dpi_panel, _) = base_micrograph_scene(JournalPresetId::Nature);
    low_dpi_panel.panels[0].effective_dpi = 150.0;
    assert!(matches!(
        export_pdf(&low_dpi_panel, &assets, &pf_opts),
        Err(ExportError::PreflightError(_))
    ));

    // (e) Undisclosed blot splice markers (legend_draft = None)
    let (mut undisclosed_splice, _) = base_micrograph_scene(JournalPresetId::Nature);
    undisclosed_splice.panels[0].kind = FigurePanelKind::WesternBlot;
    undisclosed_splice.panels[0]
        .splice_markers
        .push(SpliceMarkerSpec {
            after_lane_index: 1,
            x_offset_mm: 10.0,
            style: SpliceMarkerStyle::WhiteGap2pt,
            cross_gel: false,
        });
    undisclosed_splice.legend_draft = None;
    assert!(matches!(
        export_svg(&undisclosed_splice, &assets, &pf_opts),
        Err(ExportError::PreflightError(_))
    ));

    // 4. reconcile_source_hashes rejects whitespace-padded keys and non-hex/short SHA-256 bypasses
    let (ok_scene, ok_assets) = base_micrograph_scene(JournalPresetId::Nature);
    for (bad_key, bad_sha) in [
        (
            "p_micro ",
            "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
        ),
        ("p_micro", "not_a_hex_sha256_at_all"),
        (
            "p_micro",
            "0123456789abcdef 123456789abcdef0123456789abcdef0123456789abcdef",
        ),
        ("p_micro", "deadbeef"),
    ] {
        let mut h = BTreeMap::new();
        h.insert(bad_key.into(), bad_sha.into());
        assert!(matches!(
            assemble_publication_package(
                &PublicationPackageInput {
                    main_scene: ok_scene.clone(),
                    source_data_sheets: Vec::new(),
                    raw_membranes: Vec::new(),
                    raw_provenance_hashes: h,
                    methods_input: None,
                },
                &ok_assets,
                &ExportOptions::default(),
            ),
            Err(ExportError::PreflightError(_))
        ));
    }

    // 5. build_uncropped_source_sheet rejects NaN/Inf geometry, OOB crop_box_px, and duplicate lane_num XML IDs
    let valid_mem = RawMembraneSheetInput {
        asset_id: "blot_ok".into(),
        raw_sha256: "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef".into(),
        width_px: 200,
        height_px: 100,
        target_name: "Actin".into(),
        main_panel_label: "A".into(),
        crop_box_px: SourceCropPx {
            x: 10.0,
            y: 10.0,
            width: 80.0,
            height: 40.0,
        },
        all_lanes: vec![(1, "L1".into(), 40.0), (2, "L2".into(), 90.0)],
        included_lanes: vec![1],
        cut_prior_to_hybridization: false,
        display_min: 0.0,
        display_max: 65535.0,
        saturated_pixels: 0,
    };
    let mut nan_lane_mem = valid_mem.clone();
    nan_lane_mem.all_lanes[0].2 = f64::NAN;
    assert!(
        build_uncropped_source_sheet("f1", 0, JournalPresetId::Plos, &nan_lane_mem, false).is_err()
    );

    let mut dup_lane_mem = valid_mem.clone();
    dup_lane_mem.all_lanes = vec![(1, "L1".into(), 40.0), (1, "L1_dup".into(), 90.0)];
    assert!(
        build_uncropped_source_sheet("f1", 0, JournalPresetId::Plos, &dup_lane_mem, false).is_err()
    );

    let mut nan_disp_mem = valid_mem;
    nan_disp_mem.display_max = f64::INFINITY;
    assert!(
        build_uncropped_source_sheet("f1", 0, JournalPresetId::Plos, &nan_disp_mem, false).is_err()
    );

    // 6. 8-digit #RRGGBBAA normalized to 6-digit #RRGGBB + fill-opacity/stroke-opacity in SVG 1.1,
    //    and TIFF Tag::ImageDescription stripped to pure 7-bit printable ASCII
    let (mut rgba_scene, rgba_assets) = base_micrograph_scene(JournalPresetId::Nature);
    rgba_scene.figure_id = "fig_\u{00B5}m_\u{0007}_\u{03B1}".into();
    rgba_scene.annotations.push(FigureAnnotation::Rect {
        id: "semi_rect".into(),
        bounds_mm: RectMm {
            x_mm: 10.0,
            y_mm: 10.0,
            width_mm: 15.0,
            height_mm: 10.0,
        },
        stroke_pt: 1.0,
        stroke_hex: "#FF000080".into(),
        fill_hex: Some("#00FF0040".into()),
        dashed: false,
        layer_group: "annotations".into(),
    });
    let rgba_svg = export_svg(&rgba_scene, &rgba_assets, &ExportOptions::default()).unwrap();
    assert!(!rgba_svg.contains("#FF000080") && !rgba_svg.contains("#00FF0040"));
    assert!(
        rgba_svg.contains(r##"fill="#00FF00" fill-opacity="0.251""##),
        "missing SVG 1.1 fill-opacity: {rgba_svg}"
    );
    assert!(
        rgba_svg.contains(r##"stroke="#FF0000" stroke-opacity="0.502""##),
        "missing SVG 1.1 stroke-opacity: {rgba_svg}"
    );

    let tif_ascii = export_lzw_tiff(
        &rgba_scene,
        &rgba_assets,
        &ExportOptions {
            dpi_override: Some(150),
            ..ExportOptions::default()
        },
    )
    .unwrap();
    let mut tdec = tiff::decoder::Decoder::new(std::io::Cursor::new(&tif_ascii)).unwrap();
    let desc_str = tdec.get_tag_ascii_string(Tag::ImageDescription).unwrap();
    assert!(
        desc_str.chars().all(|c| (' '..='~').contains(&c)),
        "TIFF ImageDescription must be pure printable ASCII, got: {desc_str:?}"
    );
    assert!(desc_str.contains("id=fig_um___"));
}
