//! Comprehensive publication export verification tests:
//! - Valid editable SVG XML with physical mm dimensions, lossless PNG embedding, splice lines & PLOS "X"
//! - Valid PDF (`%PDF-`) with ZERO `/DCTDecode` JPEG streams
//! - Valid PLOS-PACE flattened 300/600 DPI 8-bit & 16-bit LZW TIFF decoding back via `pixelogy-codecs`
//!   with verified DPI tags, zero alpha (`samples_per_pixel == 3`), Predictor=2, and sRGB ICC profile (tag 34675)
//! - 1-click journal publication package + Supplementary Uncropped Source Data `S1_raw_images.pdf`

use std::collections::BTreeMap;
use std::io::Cursor;

use pixelogy_codecs::types::{ImagePlane, PixelType};
use pixelogy_codecs::{decode_bytes, PixelBuffer};
use pixelogy_engine::fixtures::generate_western_blot_dilution_v1;
use pixelogy_export::{
    assemble_publication_package, build_srgb_icc_profile, build_uncropped_source_sheet,
    export_lzw_tiff, export_pdf, export_svg, export_tiff_archival_16bit, export_tiff_pace_8bit,
    parse_figure_scene_json, parse_hex_rgba, ExportAssets, ExportError, ExportOptions,
    FigureAnnotation, FigurePanel, FigurePanelKind, FigureSceneIR, InterpolationMode,
    JournalPresetId, KdaTickSpec, KdaUnit, PanelRasterBuffer, PublicationPackageInput,
    RawMembraneSheetInput, RectMm, ScaleBarPosition, ScaleBarSpec, ScaleBarUnit, SourceCropPx,
    SpliceMarkerSpec, SpliceMarkerStyle,
};
use tiff::decoder::Decoder as TiffDecoder;
use tiff::tags::Tag;

fn make_sample_scene(preset: JournalPresetId) -> (FigureSceneIR, ExportAssets) {
    let wb = generate_western_blot_dilution_v1();
    let mut assets = ExportAssets::new();
    // Map 16-bit Western blot target plane linearly into 8-bit & 16-bit lossless rasters
    let blot_rgb8 = PanelRasterBuffer::from_decoded_plane(
        &wb.image.planes[0],
        350.0,
        35_000.0,
        true,
        [1.0, 1.0, 1.0],
        false,
    );
    let blot_rgb16 = PanelRasterBuffer::from_decoded_plane(
        &wb.image.planes[0],
        350.0,
        35_000.0,
        true,
        [1.0, 1.0, 1.0],
        true,
    );
    assets.insert("raw_blot_target", blot_rgb8);
    assets.insert("panel_blot_16", blot_rgb16);

    let label_a = if preset == JournalPresetId::Nature {
        "a"
    } else {
        "A"
    };
    let label_b = if preset == JournalPresetId::Nature {
        "b"
    } else {
        "B"
    };

    let scene = FigureSceneIR {
        schema_version: "figure-scene-ir-v1".into(),
        figure_id: "fig1_blot_demo".into(),
        title: "Quantitative Western Blot & Microscopy Scale Demo".into(),
        journal_preset: preset,
        width_mm: 85.0,
        height_mm: 55.0,
        target_dpi: 300,
        background_color_hex: "#FFFFFF".into(),
        color_profile: "sRGB_IEC61966_2_1".into(),
        editable_text: true,
        lossless_only: true,
        panels: vec![
            FigurePanel {
                panel_id: "panel_blot".into(),
                label: label_a.into(),
                kind: FigurePanelKind::WesternBlot,
                bounds_mm: RectMm {
                    x_mm: 12.0,
                    y_mm: 8.0,
                    width_mm: 32.0,
                    height_mm: 24.0,
                },
                source_asset_id: Some("raw_blot_target".into()),
                display_group_id: Some("dg_blot".into()),
                source_crop_px: Some(SourceCropPx {
                    x: 160.0,
                    y: 200.0,
                    width: 480.0,
                    height: 360.0,
                }),
                channel_indices: vec![0],
                z_index: 0,
                t_index: 0,
                interpolation: InterpolationMode::Nearest,
                effective_dpi: 300.0,
                inset_parent_id: None,
                scale_bar: None,
                splice_markers: vec![SpliceMarkerSpec {
                    after_lane_index: 3,
                    x_offset_mm: 16.0,
                    style: SpliceMarkerStyle::WhiteGap2pt,
                    cross_gel: false,
                }],
                kda_ticks: vec![
                    KdaTickSpec {
                        value: 75.0,
                        unit: KdaUnit::KDa,
                        y_offset_mm: 6.0,
                    },
                    KdaTickSpec {
                        value: 50.0,
                        unit: KdaUnit::KDa,
                        y_offset_mm: 16.0,
                    },
                ],
                layer_group: "blot_panels".into(),
            },
            FigurePanel {
                panel_id: "panel_blot_16".into(),
                label: label_b.into(),
                kind: FigurePanelKind::Micrograph,
                bounds_mm: RectMm {
                    x_mm: 49.0,
                    y_mm: 8.0,
                    width_mm: 30.0,
                    height_mm: 24.0,
                },
                source_asset_id: Some("raw_blot_target".into()),
                display_group_id: None,
                source_crop_px: Some(SourceCropPx {
                    x: 200.0,
                    y: 250.0,
                    width: 240.0,
                    height: 192.0,
                }),
                channel_indices: vec![0],
                z_index: 0,
                t_index: 0,
                interpolation: InterpolationMode::Bilinear,
                effective_dpi: 300.0,
                inset_parent_id: None,
                scale_bar: Some(ScaleBarSpec {
                    physical_length: 20.0,
                    unit: ScaleBarUnit::Um,
                    physical_size_um_per_px: Some(0.25),
                    bar_height_mm: 0.9,
                    position: ScaleBarPosition::BottomRight,
                    color_hex: "#FFFFFF".into(),
                    pill_background_hex: Some("#000000".into()),
                    show_label: true,
                    font_pt: if preset == JournalPresetId::Plos {
                        8.0
                    } else {
                        7.0
                    },
                }),
                splice_markers: Vec::new(),
                kda_ticks: Vec::new(),
                layer_group: "panels".into(),
            },
        ],
        annotations: vec![
            FigureAnnotation::Text {
                id: "ann_caption".into(),
                x_mm: 12.0,
                y_mm: 40.0,
                text: "Target 62 kDa (2-fold serial dilution)".into(),
                font_family: "Arial".into(),
                font_pt: 8.0,
                bold: false,
                color_hex: "#000000".into(),
                layer_group: "annotations".into(),
            },
            FigureAnnotation::Rect {
                id: "ann_okabe_box".into(),
                bounds_mm: RectMm {
                    x_mm: 14.0,
                    y_mm: 10.0,
                    width_mm: 10.0,
                    height_mm: 8.0,
                },
                stroke_pt: 0.75,
                stroke_hex: "#E69F00".into(),
                fill_hex: None,
                dashed: true,
                layer_group: "annotations".into(),
            },
        ],
        inset_callouts: Vec::new(),
        legend_draft: Some("Lane 4 omitted; vertical white splice divider inserted.".into()),
    };

    (scene, assets)
}

#[test]
fn test_figure_scene_ir_json_roundtrip_matches_ts_camel_case() {
    let (scene, _) = make_sample_scene(JournalPresetId::Nature);
    let json = serde_json::to_string_pretty(&scene).unwrap();
    assert!(json.contains("\"schemaVersion\": \"figure-scene-ir-v1\""));
    assert!(json.contains("\"journalPreset\": \"nature\""));
    assert!(json.contains("\"spliceMarkers\""));
    let parsed = parse_figure_scene_json(&json).unwrap();
    assert_eq!(parsed, scene);
}

#[test]
fn test_svg_editable_text_splice_markers_and_lossless_png() {
    let (scene, assets) = make_sample_scene(JournalPresetId::Nature);
    let svg = export_svg(&scene, &assets, &ExportOptions::default()).unwrap();
    assert!(svg.starts_with("<?xml version=\"1.0\" encoding=\"UTF-8\"?>"));
    assert!(svg.contains(r#"width="85.000mm" height="55.000mm""#));
    assert!(svg.contains("data:image/png;base64,"));
    assert!(!svg.contains("data:image/jpeg"));
    assert!(svg.contains("splice-markers-panel_blot"));
    assert!(svg.contains("mw-ticks-panel_blot"));
    assert!(svg.contains("scale-bar-panel_blot_16"));
    assert!(svg.contains("75 kDa"));
    assert!(svg.contains("20 \u{00B5}m"));
    // Nature lowercase bold panel labels
    assert!(svg.contains(">a</text>"));
    assert!(svg.contains(">b</text>"));
}

#[test]
fn test_pdf_valid_header_and_strictly_zero_jpeg_dctdecode() {
    let (scene, assets) = make_sample_scene(JournalPresetId::Nature);
    let pdf = export_pdf(&scene, &assets, &ExportOptions::default()).unwrap();
    assert!(
        pdf.starts_with(b"%PDF-"),
        "PDF must start with %PDF- header"
    );
    assert!(
        pdf.len() > 2000,
        "PDF should contain embedded raster + vectors"
    );

    // Forensic zero-JPEG verification: `/DCTDecode` MUST NEVER appear anywhere in exported PDF bytes!
    let has_dct = pdf.windows(b"/DCTDecode".len()).any(|w| w == b"/DCTDecode");
    assert!(
        !has_dct,
        "Exported publication PDF must NEVER contain /DCTDecode (JPEG)!"
    );

    // Lossless FlateDecode stream MUST be present
    let has_flate = pdf
        .windows(b"/FlateDecode".len())
        .any(|w| w == b"/FlateDecode");
    assert!(
        has_flate,
        "Exported publication PDF must use /FlateDecode lossless streams"
    );
}

#[test]
fn test_plos_pace_lzw_tiff_8bit_and_16bit_decode_via_pixelogy_codecs() {
    let (mut scene, assets) = make_sample_scene(JournalPresetId::Plos);
    // Use compact physical dimensions so 300 & 600 DPI decode test runs super fast
    scene.width_mm = 25.4; // exact 1 inch -> 300 px @ 300 DPI, 600 px @ 600 DPI
    scene.height_mm = 25.4;
    scene.panels[0].bounds_mm = RectMm {
        x_mm: 3.0,
        y_mm: 4.0,
        width_mm: 10.0,
        height_mm: 8.0,
    };
    scene.panels[1].bounds_mm = RectMm {
        x_mm: 14.0,
        y_mm: 4.0,
        width_mm: 9.0,
        height_mm: 7.2,
    };

    // 1. PLOS PACE 300 DPI flattened 8-bit LZW TIFF
    let tif300 = export_tiff_pace_8bit(&scene, &assets, 300).unwrap();
    let decoded = decode_bytes(&tif300, Some("fig1_plos_300dpi.tif")).unwrap();
    assert_eq!(decoded.size_x, 300);
    assert_eq!(decoded.size_y, 300);
    assert_eq!(
        decoded.planes[0].samples_per_pixel, 3,
        "PLOS PACE forbids alpha channel!"
    );
    assert!(matches!(decoded.planes[0].pixels, PixelBuffer::U8(_)));

    // Inspect exact TIFF tags (Compression=5 LZW, Predictor=2 Horizontal, DPI=300/1 Inch, ICC Tag 34675)
    let mut dec = TiffDecoder::new(Cursor::new(&tif300)).unwrap();
    assert_eq!(dec.get_tag_u32(Tag::Compression).unwrap(), 5);
    assert_eq!(dec.get_tag_u32(Tag::Predictor).unwrap(), 2);
    assert_eq!(dec.get_tag_u32(Tag::ResolutionUnit).unwrap(), 2);
    assert_eq!(dec.get_tag_u32_vec(Tag::XResolution).unwrap(), vec![300, 1]);
    assert_eq!(dec.get_tag_u32_vec(Tag::YResolution).unwrap(), vec![300, 1]);
    let icc_tag = dec.get_tag_u8_vec(Tag::IccProfile).unwrap();
    assert_eq!(icc_tag, build_srgb_icc_profile());
    assert_eq!(&icc_tag[36..40], b"acsp");

    // 2. PLOS PACE rejects DPI > 600 when preflight enforced
    let too_high = export_tiff_pace_8bit(&scene, &assets, 900);
    assert!(too_high.is_err());

    // 3. 600 DPI check
    let tif600 = export_tiff_pace_8bit(&scene, &assets, 600).unwrap();
    let dec600 = decode_bytes(&tif600, Some("fig1_plos_600dpi.tif")).unwrap();
    assert_eq!(dec600.size_x, 600);
    assert_eq!(dec600.size_y, 600);

    // 4. Archival 16-bit flattened LZW TIFF
    let tif16 = export_tiff_archival_16bit(&scene, &assets, 300).unwrap();
    let dec16 = decode_bytes(&tif16, Some("fig1_archival_16bit.tif")).unwrap();
    assert_eq!(dec16.size_x, 300);
    assert_eq!(dec16.size_y, 300);
    assert_eq!(dec16.planes[0].samples_per_pixel, 3);
    assert!(matches!(dec16.planes[0].pixels, PixelBuffer::U16(_)));
}

#[test]
fn test_1click_plos_publication_package_with_excluded_lane_x_markers() {
    let (mut scene, assets) = make_sample_scene(JournalPresetId::Plos);
    scene.width_mm = 30.0;
    scene.height_mm = 20.0;
    scene.panels.truncate(1);
    scene.panels[0].bounds_mm = RectMm {
        x_mm: 5.0,
        y_mm: 4.0,
        width_mm: 20.0,
        height_mm: 12.0,
    };

    let mut raw_hashes = BTreeMap::new();
    raw_hashes.insert(
        "raw_blot_target".into(),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855".into(),
    );

    let pkg = assemble_publication_package(
        &PublicationPackageInput {
            main_scene: scene,
            source_data_sheets: Vec::new(),
            raw_membranes: vec![RawMembraneSheetInput {
                asset_id: "raw_blot_target".into(),
                raw_sha256: "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
                    .into(),
                width_px: 1024,
                height_px: 768,
                target_name: "p-AKT (62 kDa)".into(),
                main_panel_label: "A".into(),
                crop_box_px: SourceCropPx {
                    x: 160.0,
                    y: 200.0,
                    width: 480.0,
                    height: 360.0,
                },
                all_lanes: vec![
                    (1, "Ladder".into(), 110.0),
                    (2, "Ctrl".into(), 224.0),
                    (3, "Treat1".into(), 338.0),
                    (4, "Excluded_Rep".into(), 452.0),
                    (5, "Treat2".into(), 566.0),
                ],
                included_lanes: vec![1, 2, 3, 5], // Lane 4 omitted -> must get PLOS "X"!
                cut_prior_to_hybridization: true,
                display_min: 350.0,
                display_max: 35_000.0,
                saturated_pixels: 0,
            }],
            raw_provenance_hashes: raw_hashes,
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

    assert_eq!(pkg.source_data_filename, "S1_raw_images.pdf");
    assert!(pkg.manifest.plos_excluded_lane_x_enforced);
    assert_eq!(pkg.source_data_sheets.len(), 1);

    // Verify excluded lane 4 got an explicit ExcludedLaneX annotation & SVG marker
    let sheet_svg = &pkg.source_data_svgs[0];
    assert!(sheet_svg.contains(r#"data-marker="plos-excluded-lane-x""#));
    assert!(sheet_svg.contains(r#"data-lane-index="4""#));
    assert!(sheet_svg.contains(">X</text>"));
    assert!(sheet_svg.contains("cut horizontally prior to primary antibody hybridization"));

    // Verify S1_raw_images.pdf is a valid zero-JPEG PDF
    let sd_pdf = pkg.source_data_pdf.as_ref().unwrap();
    assert!(sd_pdf.starts_with(b"%PDF-"));
    assert!(!sd_pdf
        .windows(b"/DCTDecode".len())
        .any(|w| w == b"/DCTDecode"));

    // Verify manifest JSON & methods boilerplate
    assert!(pkg.manifest_json.contains("S1_raw_images.pdf"));
    assert!(pkg.methods_boilerplate.contains("Pixelogy"));
}

#[test]
fn scale_bar_uses_the_width_of_the_exported_crop() {
    let (mut scene, assets) = make_sample_scene(JournalPresetId::Nature);
    let panel = &mut scene.panels[1];
    let full_width = assets.rasters[&panel.panel_id].dimensions().0;
    panel.scale_bar.as_mut().unwrap().pill_background_hex = None;

    // Exact right-edge crop and rounding a fractional width both yield 120 px.
    for (x, width) in [(f64::from(full_width - 120), 120.0), (0.0, 120.4)] {
        scene.panels[1].source_crop_px = Some(SourceCropPx {
            x,
            y: 0.0,
            width,
            height: 96.0,
        });
        let crop = assets.resolve_for_panel(&scene.panels[1]).unwrap();
        assert_eq!(crop.dimensions().0, 120);

        // 120 px at 0.25 µm/px spans 30 µm across 30 mm. A 20 µm bar must be 20 mm.
        let svg = export_svg(&scene, &assets, &ExportOptions::default()).unwrap();
        let (_, group) = svg
            .split_once(r#"<g id="scale-bar-panel_blot_16">"#)
            .unwrap();
        let (bar, _) = group.split_once("</g>").unwrap();
        assert!(bar.contains(r#"width="20.000""#), "{bar}");
        assert!(bar.contains(">20 µm</text>"), "{bar}");
    }

    // Out-of-bounds right-edge overrun must be rejected rather than silently clipped/smeared.
    scene.panels[1].source_crop_px = Some(SourceCropPx {
        x: f64::from(full_width - 120),
        y: 0.0,
        width: 240.0,
        height: 96.0,
    });
    assert!(matches!(
        export_svg(&scene, &assets, &ExportOptions::default()),
        Err(ExportError::InvalidScene(_))
    ));
}

#[test]
fn reg_export_p0_non_ascii_hex_sha_and_narrow_scale_bar_no_panic() {
    // 1. Non-ASCII hex color strings (6 or 8 bytes UTF-8) must never panic
    assert_eq!(parse_hex_rgba("#ééé"), [0, 0, 0, 255]);
    assert_eq!(parse_hex_rgba("#🔥🔥"), [0, 0, 0, 255]);

    // 2. Non-ASCII SHA-256 string in build_uncropped_source_sheet & assemble_publication_package
    let mem = RawMembraneSheetInput {
        asset_id: "blot_utf8".into(),
        raw_sha256: "αβγδεζηθικλμνξοπρσ".into(),
        width_px: 100,
        height_px: 80,
        target_name: "Actin".into(),
        main_panel_label: "A".into(),
        crop_box_px: SourceCropPx {
            x: 10.0,
            y: 10.0,
            width: 50.0,
            height: 40.0,
        },
        all_lanes: vec![(1, "Ctrl".into(), 30.0)],
        included_lanes: vec![1],
        cut_prior_to_hybridization: false,
        display_min: 0.0,
        display_max: 65535.0,
        saturated_pixels: 0,
    };
    let sheet = build_uncropped_source_sheet("fig_utf8", 0, JournalPresetId::Nature, &mem, false)
        .expect("valid membrane");
    assert!(!sheet.annotations.is_empty());

    // 3. Uncalibrated scale bar (physical_size_um_per_px: None) MUST be refused (never fabricated 18%),
    //    and narrow 3mm panel with calibrated scale bar must not panic and must preserve exact 1:1 metrology
    let (mut scene, assets) = make_sample_scene(JournalPresetId::Nature);
    scene.panels[1].bounds_mm = RectMm {
        x_mm: 49.0,
        y_mm: 8.0,
        width_mm: 3.0, // < 6.67 mm previously panicked clamp(3.0, width*0.45)
        height_mm: 2.4,
    };
    scene.panels[1].scale_bar = Some(ScaleBarSpec {
        physical_length: 20.0,
        unit: ScaleBarUnit::Um,
        physical_size_um_per_px: None,
        bar_height_mm: 0.9,
        position: ScaleBarPosition::BottomRight,
        color_hex: "#FFFFFF".into(),
        pill_background_hex: None,
        show_label: true,
        font_pt: 7.0,
    });
    assert!(
        matches!(
            export_svg(&scene, &assets, &ExportOptions::default()),
            Err(ExportError::PreflightError(_))
        ),
        "uncalibrated scale bar must be refused, never fabricated at 18%"
    );
    assert!(
        matches!(
            export_pdf(&scene, &assets, &ExportOptions::default()),
            Err(ExportError::PreflightError(_))
        ),
        "PDF exporter must also refuse uncalibrated scale bar"
    );
    // Calibrated narrow 3mm panel (240 px * 0.25 um/px = 60 um FOV; 20 um bar = exact 1.000 mm in [0.5, 2.7] mm)
    scene.panels[1]
        .scale_bar
        .as_mut()
        .unwrap()
        .physical_size_um_per_px = Some(0.25);
    let svg_narrow = export_svg(&scene, &assets, &ExportOptions::default()).unwrap();
    assert!(svg_narrow.contains("scale-bar-panel_blot_16"));
    assert!(svg_narrow.contains(r#"width="1.000""#));
    let pdf_narrow = export_pdf(&scene, &assets, &ExportOptions::default()).unwrap();
    assert!(pdf_narrow.starts_with(b"%PDF-"));

    // 4. Calibrated scale bar width: 240 px * 0.25 um/px = 60 um FOV, 30 um bar = exact 50% of 30mm = 15.000mm
    scene.panels[1].bounds_mm = RectMm {
        x_mm: 49.0,
        y_mm: 8.0,
        width_mm: 30.0,
        height_mm: 24.0,
    };
    scene.panels[1].scale_bar = Some(ScaleBarSpec {
        physical_length: 30.0,
        unit: ScaleBarUnit::Um,
        physical_size_um_per_px: Some(0.25),
        bar_height_mm: 0.9,
        position: ScaleBarPosition::BottomRight,
        color_hex: "#FFFFFF".into(),
        pill_background_hex: None,
        show_label: true,
        font_pt: 7.0,
    });
    let svg_cal = export_svg(&scene, &assets, &ExportOptions::default()).unwrap();
    assert!(
        svg_cal.contains(r#"width="15.000""#),
        "expected calibrated 15.000 mm scale bar in SVG"
    );
}

#[test]
fn reg_export_p1_multisample_rgb_plane_icc_undefined_and_multi_sheet_indexing() {
    // 1. Multi-sample RGB (spp=3) and RGBA (spp=4) planes convert cleanly to width*height*3
    let rgb_plane = ImagePlane {
        c: 0,
        z: 0,
        t: 0,
        width: 4,
        height: 3,
        samples_per_pixel: 3,
        source_pixel_type: PixelType::U8,
        effective_bit_depth: 8,
        pixels: PixelBuffer::U8(vec![200u8; 4 * 3 * 3]),
        label: None,
    };
    let buf_rgb = PanelRasterBuffer::from_decoded_plane(
        &rgb_plane,
        0.0,
        255.0,
        false,
        [1.0, 1.0, 1.0],
        false,
    );
    match &buf_rgb {
        PanelRasterBuffer::Rgb8 {
            width,
            height,
            data,
        } => {
            assert_eq!((*width, *height), (4, 3));
            assert_eq!(data.len(), 4 * 3 * 3);
        }
        other => panic!("expected Rgb8, got {other:?}"),
    }
    assert!(buf_rgb.to_lossless_png().is_ok());

    let rgba_plane = ImagePlane {
        c: 0,
        z: 0,
        t: 0,
        width: 4,
        height: 3,
        samples_per_pixel: 4,
        source_pixel_type: PixelType::U16,
        effective_bit_depth: 16,
        pixels: PixelBuffer::U16(vec![32768u16; 4 * 3 * 4]),
        label: None,
    };
    let buf_rgba16 = PanelRasterBuffer::from_decoded_plane(
        &rgba_plane,
        0.0,
        65535.0,
        false,
        [1.0, 1.0, 1.0],
        true,
    );
    match &buf_rgba16 {
        PanelRasterBuffer::Rgb16 {
            width,
            height,
            data,
        } => {
            assert_eq!((*width, *height), (4, 3));
            assert_eq!(data.len(), 4 * 3 * 3);
        }
        other => panic!("expected Rgb16, got {other:?}"),
    }
    assert!(buf_rgba16.to_lossless_png().is_ok());

    // 2. ICC tag 34675 must use TIFF field type 7 (UNDEFINED), not 1 (BYTE)
    let (mut scene, mut assets) = make_sample_scene(JournalPresetId::Plos);
    scene.width_mm = 25.4;
    scene.height_mm = 25.4;
    scene.panels.truncate(1);
    scene.panels[0].bounds_mm = RectMm {
        x_mm: 3.0,
        y_mm: 4.0,
        width_mm: 18.0,
        height_mm: 14.0,
    };
    let tif = export_tiff_pace_8bit(&scene, &assets, 300).unwrap();
    // Parse little-endian IFD0 directly to verify exact field type == 7 (UNDEFINED) for tag 34675
    let is_le = &tif[0..2] == b"II";
    assert!(is_le, "expected little-endian TIFF");
    let ifd_off = u32::from_le_bytes([tif[4], tif[5], tif[6], tif[7]]) as usize;
    let num_entries = u16::from_le_bytes([tif[ifd_off], tif[ifd_off + 1]]) as usize;
    let mut icc_field_type = None;
    for i in 0..num_entries {
        let e = ifd_off + 2 + i * 12;
        let tag = u16::from_le_bytes([tif[e], tif[e + 1]]);
        let ftype = u16::from_le_bytes([tif[e + 2], tif[e + 3]]);
        if tag == 34675 {
            icc_field_type = Some(ftype);
        }
    }
    assert_eq!(
        icc_field_type,
        Some(7),
        "TIFF ICC tag 34675 must have field type 7 (UNDEFINED)"
    );

    // 3. Multiple raw_membranes in assemble_publication_package produce sequential sheet indices (1, 2, 3)
    let make_mem = |id: &str| RawMembraneSheetInput {
        asset_id: id.into(),
        raw_sha256: "abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789".into(),
        width_px: 120,
        height_px: 80,
        target_name: id.into(),
        main_panel_label: "A".into(),
        crop_box_px: SourceCropPx {
            x: 10.0,
            y: 10.0,
            width: 60.0,
            height: 40.0,
        },
        all_lanes: vec![(1, "L1".into(), 30.0)],
        included_lanes: vec![1],
        cut_prior_to_hybridization: false,
        display_min: 0.0,
        display_max: 65535.0,
        saturated_pixels: 0,
    };
    for id in ["m1", "m2", "m3"] {
        assets.insert(
            id,
            PanelRasterBuffer::Gray8 {
                width: 120,
                height: 80,
                data: vec![128u8; 120 * 80],
            },
        );
    }
    let pkg = assemble_publication_package(
        &PublicationPackageInput {
            main_scene: scene,
            source_data_sheets: Vec::new(),
            raw_membranes: vec![make_mem("m1"), make_mem("m2"), make_mem("m3")],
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
    let ids: Vec<&str> = pkg
        .source_data_sheets
        .iter()
        .map(|s| s.figure_id.as_str())
        .collect();
    assert_eq!(
        ids,
        vec![
            "fig1_blot_demo_source_sheet_1",
            "fig1_blot_demo_source_sheet_2",
            "fig1_blot_demo_source_sheet_3",
        ]
    );
}

#[test]
fn reg_export_p1_fontless_vector_fallback_preflight_arrows_xml_and_16bit_overlay() {
    let (mut scene, mut assets) = make_sample_scene(JournalPresetId::Nature);
    scene.width_mm = 25.4;
    scene.height_mm = 25.4;
    scene.title = "Test\u{0000}\u{0007}Title".into(); // C0 control chars must be stripped
    scene.panels.truncate(1);
    scene.panels[0].panel_id = "p16".into();
    scene.panels[0].source_crop_px = None;
    scene.panels[0].splice_markers.clear();
    scene.panels[0].scale_bar = None;
    scene.panels[0].bounds_mm = RectMm {
        x_mm: 4.0,
        y_mm: 4.0,
        width_mm: 16.0,
        height_mm: 14.0,
    };
    // Add an arrow line AND a text annotation overlapping panel 0
    scene.annotations = vec![
        FigureAnnotation::Line {
            id: "arrow_1".into(),
            x1_mm: 5.0,
            y1_mm: 20.0,
            x2_mm: 20.0,
            y2_mm: 20.0,
            stroke_pt: 1.0,
            color_hex: "#000000".into(),
            dashed: false,
            arrow_head: true,
            layer_group: "annotations".into(),
        },
        FigureAnnotation::Text {
            id: "txt_1".into(),
            x_mm: 6.0,
            y_mm: 11.0,
            text: "LABEL".into(),
            font_family: "Arial".into(),
            font_pt: 10.0,
            bold: true,
            color_hex: "#000000".into(),
            layer_group: "annotations".into(),
        },
    ];
    // Pure white 16-bit panel so any dark text rendered on top is easily detectable
    assets.insert(
        "p16",
        PanelRasterBuffer::Rgb16 {
            width: 32,
            height: 32,
            data: vec![65535u16; 32 * 32 * 3],
        },
    );

    // 1. SVG strips C0 control chars and renders arrowhead polygon
    let svg = export_svg(&scene, &assets, &ExportOptions::default()).unwrap();
    assert!(!svg.contains('\u{0000}') && !svg.contains('\u{0007}'));
    assert!(svg.contains("<title>TestTitle</title>"));
    assert!(svg.contains(r#"id="arrow_1-arrow""#));

    // 2. Fontless PDF with enforce_journal_preflight=true returns PreflightError
    let fontless_preflight = ExportOptions {
        regular_font_bytes: Some(Vec::new()),
        bold_font_bytes: Some(Vec::new()),
        dpi_override: Some(300),
        bit_depth_16: false,
        enforce_journal_preflight: true,
    };
    let err = export_pdf(&scene, &assets, &fontless_preflight).unwrap_err();
    assert!(matches!(err, ExportError::PreflightError(_)));

    // 3. Fontless PDF with enforce_journal_preflight=false succeeds using vector-stroke fallback
    let fontless_fallback = ExportOptions {
        enforce_journal_preflight: false,
        ..fontless_preflight.clone()
    };
    let pdf = export_pdf(&scene, &assets, &fontless_fallback).unwrap();
    assert!(pdf.starts_with(b"%PDF-"));

    // 4. Fontless 16-bit LZW TIFF:
    //    (a) renders vector-stroke fallback text (so pixels inside panel are NOT blank white)
    //    (b) does NOT overwrite the overlapping "LABEL" annotation inside the 16-bit panel!
    let tif16 = export_lzw_tiff(
        &scene,
        &assets,
        &ExportOptions {
            regular_font_bytes: Some(Vec::new()),
            bold_font_bytes: Some(Vec::new()),
            dpi_override: Some(150),
            bit_depth_16: true,
            enforce_journal_preflight: false,
        },
    )
    .unwrap();
    let dec = decode_bytes(&tif16, Some("fontless_16bit.tif")).unwrap();
    let PixelBuffer::U16(pix) = &dec.planes[0].pixels else {
        panic!("expected U16 pixels");
    };
    // Count dark pixels inside the panel region (y in 25..105, x in 25..120 at 150 DPI)
    let mut dark_in_panel = 0usize;
    let w = dec.size_x as usize;
    for y in 25..105 {
        for x in 25..120 {
            let idx = (y * w + x) * 3;
            if pix[idx] < 30_000 {
                dark_in_panel += 1;
            }
        }
    }
    assert!(
        dark_in_panel > 20,
        "fontless vector fallback text overlapping 16-bit panel must be preserved (dark_in_panel={dark_in_panel})"
    );
}

#[test]
fn archival_16bit_tiff_preserves_panel_z_order_for_overlapping_overlays() {
    // Panel A (z=0): 40x40 mm dark 16-bit image (value 1000) with a bright white (#FFFFFF)
    // calibrated scale bar in the bottom-right corner.
    // Panel B (z=1): 22x22 mm inset zoom panel (uniform 16-bit value 32_123, non-multiple of 257!)
    // overlapping Panel A's bottom-right corner where Panel A's scale bar sits.
    let (mut scene, _) = make_sample_scene(JournalPresetId::Nature);
    scene.figure_id = "zorder-16bit".into();
    scene.title = "Overlapping 16-bit Z-Order Test".into();
    scene.width_mm = 55.0;
    scene.height_mm = 55.0;
    scene.target_dpi = 150;
    scene.annotations.clear();
    scene.panels.truncate(2);

    scene.panels[0].panel_id = "panel_base".into();
    scene.panels[0].label = "a".into();
    scene.panels[0].kind = FigurePanelKind::Micrograph;
    scene.panels[0].bounds_mm = RectMm {
        x_mm: 5.0,
        y_mm: 5.0,
        width_mm: 40.0,
        height_mm: 40.0,
    };
    scene.panels[0].source_asset_id = Some("asset_base".into());
    scene.panels[0].source_crop_px = None;
    scene.panels[0].interpolation = InterpolationMode::Nearest;
    scene.panels[0].splice_markers.clear();
    scene.panels[0].kda_ticks.clear();
    scene.panels[0].scale_bar = Some(ScaleBarSpec {
        physical_length: 50.0,
        unit: ScaleBarUnit::Um,
        physical_size_um_per_px: Some(1.0),
        position: ScaleBarPosition::BottomRight,
        color_hex: "#FFFFFF".into(),
        bar_height_mm: 1.5,
        font_pt: 7.0,
        show_label: true,
        pill_background_hex: Some("#FFFFFF".into()),
    });

    scene.panels[1].panel_id = "panel_inset".into();
    scene.panels[1].label = "b".into();
    scene.panels[1].kind = FigurePanelKind::InsetZoom;
    scene.panels[1].bounds_mm = RectMm {
        x_mm: 23.0,
        y_mm: 23.0,
        width_mm: 22.0,
        height_mm: 22.0,
    };
    scene.panels[1].source_asset_id = Some("asset_inset".into());
    scene.panels[1].source_crop_px = None;
    scene.panels[1].interpolation = InterpolationMode::Nearest;
    scene.panels[1].splice_markers.clear();
    scene.panels[1].kda_ticks.clear();
    scene.panels[1].scale_bar = None;

    let mut assets = ExportAssets::new();
    assets.insert(
        "asset_base",
        PanelRasterBuffer::Rgb16 {
            width: 200,
            height: 200,
            data: vec![1000u16; 200 * 200 * 3],
        },
    );
    assets.insert(
        "asset_inset",
        PanelRasterBuffer::Rgb16 {
            width: 64,
            height: 64,
            data: vec![32_123u16; 64 * 64 * 3],
        },
    );

    let tif16 = export_tiff_archival_16bit(&scene, &assets, 150).unwrap();
    let dec = decode_bytes(&tif16, Some("zorder_16bit.tif")).unwrap();
    let PixelBuffer::U16(pix) = &dec.planes[0].pixels else {
        panic!("expected U16 pixels");
    };
    let w = dec.size_x as usize;

    // Sample interior of Panel B (26..43 mm), which completely covers Panel A's BottomRight white
    // scale bar! Every pixel inside Panel B's interior must retain Panel B's exact 16-bit value
    // (32_123) with ZERO bright-white bleed from Panel A's scale bar.
    let x0 = ((26.0 / 55.0) * (dec.size_x as f64)).round() as usize;
    let x1 = ((43.0 / 55.0) * (dec.size_x as f64)).round() as usize;
    let y0 = ((26.0 / 55.0) * (dec.size_y as f64)).round() as usize;
    let y1 = ((43.0 / 55.0) * (dec.size_y as f64)).round() as usize;
    let mut bled_white = 0usize;
    let mut exact_inset = 0usize;
    for y in y0..y1 {
        for x in x0..x1 {
            let idx = (y * w + x) * 3;
            let r = pix[idx];
            if r > 50_000 {
                bled_white += 1;
            }
            if r == 32_123 {
                exact_inset += 1;
            }
        }
    }
    assert_eq!(
        bled_white, 0,
        "Panel A's scale bar must NOT bleed on top of higher-z Panel B's 16-bit raster"
    );
    assert!(
        exact_inset > 2000,
        "Panel B's native 16-bit pixels (32_123) must remain intact (exact_inset={exact_inset})"
    );
}
