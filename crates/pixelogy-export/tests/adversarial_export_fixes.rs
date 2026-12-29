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
fn loop11_p0_tiff_8bit_and_16bit_render_real_pixels_and_preserve_16bit_with_scalebar_and_splice() {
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
        figure_id: "loop11_tiff_pixels".into(),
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
fn loop11_p0_scale_bar_refuses_uncalibrated_and_never_clamps_without_updating_label() {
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
fn d2_10_methods_input_none_never_fabricates_instrument_bit_depth_or_tpn() {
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
fn d2_11_package_requires_assets_reconciles_hashes_and_digests_all_outputs() {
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
