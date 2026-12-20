//! Zero-JPEG, editable-text publication PDF exporter powered by pure-Rust `krilla`.
//!
//! Guarantees:
//! - Strictly lossless raster image streams (`/FlateDecode` via PNG decoding — ZERO `/DCTDecode` JPEG!)
//! - Exact physical millimeter -> PostScript point page dimensions (`72 / 25.4`)
//! - Subsetted embedded editable TrueType/OpenType text (Nature/eLife/PLOS compliant)
//! - Non-removable blot splice markers, calibrated `kDa`/`bp` ticks, vector scale bars,
//!   Okabe-Ito crop boxes, and PLOS bold `"X"` excluded-lane markers
//! - Multi-page PDF support for Supplementary Uncropped Source Data (`S1_raw_images.pdf`)

use std::sync::Arc;

use krilla::color::rgb;
use krilla::geom::{PathBuilder, Point, Size, Transform};
use krilla::image::Image as KrillaImage;
use krilla::metadata::Metadata;
use krilla::num::NormalizedF32;
use krilla::page::PageSettings;
use krilla::paint::{Fill, FillRule, Stroke, StrokeDash};
use krilla::surface::Surface;
use krilla::text::{Font, TextDirection};
use krilla::Document;
use pixelogy_engine::math::det_hypot;

use crate::error::{ExportError, ExportResult};
use crate::scene::{
    compute_scale_bar_layout, format_panel_label, journal_preset_spec, load_default_system_font,
    mm_to_pt, parse_hex_rgba, validate_scene, ExportAssets, ExportOptions, FigureAnnotation,
    FigureSceneIR, InterpolationMode, PanelLabelCase, SpliceMarkerStyle,
};
use crate::vector_font::{stroke_text_polylines, TextAnchor};

struct LoadedFonts {
    regular: Option<Font>,
    bold: Option<Font>,
}

impl LoadedFonts {
    fn resolve(options: &ExportOptions) -> Self {
        let reg_bytes = options
            .regular_font_bytes
            .clone()
            .or_else(|| load_default_system_font(false));
        let bold_bytes = options
            .bold_font_bytes
            .clone()
            .or_else(|| load_default_system_font(true))
            .or_else(|| reg_bytes.clone());

        let regular = reg_bytes.and_then(|b| Font::new(Arc::new(b).into(), 0));
        let bold = bold_bytes.and_then(|b| Font::new(Arc::new(b).into(), 0));
        Self { regular, bold }
    }

    fn has_any(&self) -> bool {
        self.regular.is_some() || self.bold.is_some()
    }

    fn pick(&self, bold: bool) -> Option<Font> {
        if bold {
            self.bold.clone().or_else(|| self.regular.clone())
        } else {
            self.regular.clone().or_else(|| self.bold.clone())
        }
    }
}

fn fill_solid(rgba: [u8; 4]) -> Fill {
    Fill {
        paint: rgb::Color::new(rgba[0], rgba[1], rgba[2]).into(),
        opacity: NormalizedF32::new((rgba[3] as f32) / 255.0).unwrap_or(NormalizedF32::ONE),
        rule: FillRule::NonZero,
    }
}

fn stroke_solid(rgba: [u8; 4], width_pt: f32, dashed: bool) -> Stroke {
    Stroke {
        paint: rgb::Color::new(rgba[0], rgba[1], rgba[2]).into(),
        width: width_pt.max(0.1),
        opacity: NormalizedF32::new((rgba[3] as f32) / 255.0).unwrap_or(NormalizedF32::ONE),
        dash: if dashed {
            Some(StrokeDash {
                array: vec![3.2, 2.2],
                offset: 0.0,
            })
        } else {
            None
        },
        ..Default::default()
    }
}

fn draw_rect(
    surface: &mut Surface,
    x_pt: f32,
    y_pt: f32,
    w_pt: f32,
    h_pt: f32,
    fill: Option<Fill>,
    stroke: Option<Stroke>,
) {
    let mut pb = PathBuilder::new();
    pb.move_to(x_pt, y_pt);
    pb.line_to(x_pt + w_pt, y_pt);
    pb.line_to(x_pt + w_pt, y_pt + h_pt);
    pb.line_to(x_pt, y_pt + h_pt);
    pb.close();
    if let Some(path) = pb.finish() {
        surface.set_fill(fill);
        surface.set_stroke(stroke);
        surface.draw_path(&path);
    }
}

fn draw_line(
    surface: &mut Surface,
    x1_pt: f32,
    y1_pt: f32,
    x2_pt: f32,
    y2_pt: f32,
    stroke: Stroke,
) {
    let mut pb = PathBuilder::new();
    pb.move_to(x1_pt, y1_pt);
    pb.line_to(x2_pt, y2_pt);
    if let Some(path) = pb.finish() {
        surface.set_fill(None);
        surface.set_stroke(Some(stroke));
        surface.draw_path(&path);
    }
}

/// Crisp fallback vector-stroke ASCII + µ renderer when no TrueType font file is available
/// (e.g., bare WASM or fontless Linux containers) so no labels/annotations are silently lost.
fn draw_vector_text_fallback(
    surface: &mut Surface,
    x_pt: f32,
    y_pt: f32,
    size_pt: f32,
    text: &str,
    bold: bool,
    rgba: [u8; 4],
) {
    let polys = stroke_text_polylines(text, x_pt, y_pt, size_pt.max(1.0), TextAnchor::Start);
    let sw = (size_pt * if bold { 0.14 } else { 0.10 }).max(0.45);
    let st = stroke_solid(rgba, sw, false);
    for poly in polys {
        let mut pb = PathBuilder::new();
        pb.move_to(poly[0].0, poly[0].1);
        for &(px, py) in &poly[1..] {
            pb.line_to(px, py);
        }
        if let Some(path) = pb.finish() {
            surface.set_fill(None);
            surface.set_stroke(Some(st.clone()));
            surface.draw_path(&path);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_label_text(
    surface: &mut Surface,
    fonts: &LoadedFonts,
    x_pt: f32,
    y_pt: f32,
    size_pt: f32,
    text: &str,
    bold: bool,
    rgba: [u8; 4],
) {
    if let Some(font) = fonts.pick(bold) {
        surface.set_fill(Some(fill_solid(rgba)));
        surface.set_stroke(None);
        surface.draw_text(
            Point::from_xy(x_pt, y_pt),
            font,
            size_pt.max(1.0),
            text,
            false,
            TextDirection::Auto,
        );
    } else if !text.is_empty() {
        draw_vector_text_fallback(surface, x_pt, y_pt, size_pt, text, bold, rgba);
    }
}

fn render_scene_page(
    document: &mut Document,
    scene: &FigureSceneIR,
    assets: &ExportAssets,
    fonts: &LoadedFonts,
) -> ExportResult<()> {
    validate_scene(scene)?;
    let spec = journal_preset_spec(scene.journal_preset);
    let w_pt = mm_to_pt(scene.width_mm) as f32;
    let h_pt = mm_to_pt(scene.height_mm) as f32;

    let page_settings = PageSettings::from_wh(w_pt, h_pt).ok_or_else(|| {
        ExportError::PdfError(format!("invalid PDF page size {}x{} pt", w_pt, h_pt))
    })?;
    let mut page = document.start_page_with(page_settings);
    let mut surface = page.surface();

    // 1. Opaque background plate
    let bg_rgba = parse_hex_rgba(&scene.background_color_hex);
    draw_rect(
        &mut surface,
        0.0,
        0.0,
        w_pt,
        h_pt,
        Some(fill_solid(bg_rgba)),
        None,
    );

    // 2. Panels (strictly lossless PNG -> /FlateDecode, NEVER /DCTDecode JPEG!)
    for panel in &scene.panels {
        let b = panel.bounds_mm;
        let px = mm_to_pt(b.x_mm) as f32;
        let py = mm_to_pt(b.y_mm) as f32;
        let pw = mm_to_pt(b.width_mm) as f32;
        let ph = mm_to_pt(b.height_mm) as f32;

        let resolved_raster = assets.resolve_for_panel(panel);
        let raster_width_px = resolved_raster.as_ref().map(|r| r.dimensions().0);
        if let Some(raster) = &resolved_raster {
            let png_bytes = raster.to_lossless_png()?;
            let interpolate = !matches!(panel.interpolation, InterpolationMode::Nearest);
            let k_img = KrillaImage::from_png(Arc::new(png_bytes).into(), interpolate)
                .map_err(|e| ExportError::PdfError(format!("PNG->PDF embed failed: {e}")))?;
            if let Some(size) = Size::from_wh(pw, ph) {
                surface.push_transform(&Transform::from_translate(px, py));
                surface.draw_image(k_img, size);
                surface.pop();
            }
        } else {
            draw_rect(
                &mut surface,
                px,
                py,
                pw,
                ph,
                Some(fill_solid([241, 245, 249, 255])),
                Some(stroke_solid([148, 163, 184, 255], 0.7, false)),
            );
        }

        // Structurally non-removable vertical blot splice markers
        for sm in &panel.splice_markers {
            let sx = mm_to_pt(b.x_mm + sm.x_offset_mm) as f32;
            match sm.style {
                SpliceMarkerStyle::WhiteGap2pt => {
                    draw_line(
                        &mut surface,
                        sx,
                        py,
                        sx,
                        py + ph,
                        stroke_solid([255, 255, 255, 255], 2.0, false),
                    );
                }
                SpliceMarkerStyle::BlackLine1pt => {
                    draw_line(
                        &mut surface,
                        sx,
                        py,
                        sx,
                        py + ph,
                        stroke_solid([0, 0, 0, 255], 1.0, false),
                    );
                }
                SpliceMarkerStyle::DashedBlack1pt => {
                    draw_line(
                        &mut surface,
                        sx,
                        py,
                        sx,
                        py + ph,
                        stroke_solid([0, 0, 0, 255], 1.0, true),
                    );
                }
                SpliceMarkerStyle::DoubleBorderCrossGel => {
                    draw_line(
                        &mut surface,
                        sx,
                        py,
                        sx,
                        py + ph,
                        stroke_solid([255, 255, 255, 255], 2.5, false),
                    );
                    draw_line(
                        &mut surface,
                        sx - 1.25,
                        py,
                        sx - 1.25,
                        py + ph,
                        stroke_solid([0, 0, 0, 255], 0.75, false),
                    );
                    draw_line(
                        &mut surface,
                        sx + 1.25,
                        py,
                        sx + 1.25,
                        py + ph,
                        stroke_solid([0, 0, 0, 255], 0.75, false),
                    );
                }
            }
        }

        // Calibrated kDa / bp molecular weight ticks
        for tick in &panel.kda_ticks {
            let ty = mm_to_pt(b.y_mm + tick.y_offset_mm) as f32;
            let tx_left = mm_to_pt(b.x_mm - 1.4) as f32;
            draw_line(
                &mut surface,
                tx_left,
                ty,
                px,
                ty,
                stroke_solid([0, 0, 0, 255], 0.7, false),
            );
            let lbl = if (tick.value - tick.value.round()).abs() < 1e-6 {
                format!("{} {}", tick.value.round() as i64, tick.unit.as_str())
            } else {
                format!("{:.1} {}", tick.value, tick.unit.as_str())
            };
            let fs = spec.min_font_pt.max(6.0) as f32;
            draw_label_text(
                &mut surface,
                fonts,
                (tx_left - (lbl.len() as f32) * fs * 0.52).max(2.0),
                ty + fs * 0.32,
                fs,
                &lbl,
                false,
                [0, 0, 0, 255],
            );
        }

        // Calibrated vector scale bar
        if let Some(sb) = &panel.scale_bar {
            let (bx_mm, by_mm, bw_mm, bh_mm, lx_mm, ly_mm) =
                compute_scale_bar_layout(panel, sb, raster_width_px);
            let bx = mm_to_pt(bx_mm) as f32;
            let by = mm_to_pt(by_mm) as f32;
            let bw = mm_to_pt(bw_mm) as f32;
            let bh = mm_to_pt(bh_mm) as f32;
            if let Some(pill_hex) = &sb.pill_background_hex {
                let mut prgba = parse_hex_rgba(pill_hex);
                if prgba[3] == 255 {
                    prgba[3] = 185;
                }
                let pad = 2.8_f32;
                let extra_h = if sb.show_label {
                    (sb.font_pt as f32) + 3.0
                } else {
                    0.0
                };
                let pill_y = if sb.position == crate::scene::ScaleBarPosition::ExternalBelow {
                    by - pad
                } else {
                    by - extra_h - pad
                };
                draw_rect(
                    &mut surface,
                    bx - pad,
                    pill_y,
                    bw + 2.0 * pad,
                    bh + extra_h + 2.0 * pad,
                    Some(fill_solid(prgba)),
                    None,
                );
            }
            let bar_rgba = parse_hex_rgba(&sb.color_hex);
            draw_rect(
                &mut surface,
                bx,
                by,
                bw,
                bh,
                Some(fill_solid(bar_rgba)),
                None,
            );
            if sb.show_label {
                let lbl = if (sb.physical_length - sb.physical_length.round()).abs() < 1e-6 {
                    format!(
                        "{} {}",
                        sb.physical_length.round() as i64,
                        sb.unit.display_suffix()
                    )
                } else {
                    format!("{:.1} {}", sb.physical_length, sb.unit.display_suffix())
                };
                let fs = sb.font_pt as f32;
                let lx = (mm_to_pt(lx_mm) as f32) - (lbl.len() as f32) * fs * 0.27;
                let ly = mm_to_pt(ly_mm) as f32;
                draw_label_text(&mut surface, fonts, lx, ly, fs, &lbl, true, bar_rgba);
            }
        }
    }

    // 3. Annotations (including Okabe-Ito crop boxes & PLOS bold "X" excluded-lane markers)
    let mut has_panel_labels = false;
    for ann in &scene.annotations {
        match ann {
            FigureAnnotation::Text {
                x_mm,
                y_mm,
                text,
                font_pt,
                bold,
                color_hex,
                layer_group,
                ..
            } => {
                if layer_group == "panel_labels" {
                    has_panel_labels = true;
                }
                let fs = *font_pt as f32;
                let tx = if layer_group == "source_data_lanes" {
                    (mm_to_pt(*x_mm) as f32) - (text.chars().count() as f32) * fs * 0.27
                } else {
                    mm_to_pt(*x_mm) as f32
                };
                draw_label_text(
                    &mut surface,
                    fonts,
                    tx,
                    mm_to_pt(*y_mm) as f32,
                    fs,
                    text,
                    *bold,
                    parse_hex_rgba(color_hex),
                );
            }
            FigureAnnotation::Line {
                x1_mm,
                y1_mm,
                x2_mm,
                y2_mm,
                stroke_pt,
                color_hex,
                dashed,
                arrow_head,
                ..
            } => {
                let x1 = mm_to_pt(*x1_mm) as f32;
                let y1 = mm_to_pt(*y1_mm) as f32;
                let x2 = mm_to_pt(*x2_mm) as f32;
                let y2 = mm_to_pt(*y2_mm) as f32;
                let rgba = parse_hex_rgba(color_hex);
                let sw = *stroke_pt as f32;
                let dx = (*x2_mm - *x1_mm) * crate::scene::MM_TO_PT;
                let dy = (*y2_mm - *y1_mm) * crate::scene::MM_TO_PT;
                let seg_len = det_hypot(dx, dy);
                if *arrow_head && seg_len > 1e-4 {
                    let ux = (dx / seg_len) as f32;
                    let uy = (dy / seg_len) as f32;
                    let nx = -uy;
                    let ny = ux;
                    let head_len = (sw * 5.0).max(5.0).min((seg_len as f32) * 0.45);
                    let half_w = head_len * 0.42;
                    let bx = x2 - ux * head_len;
                    let by = y2 - uy * head_len;
                    draw_line(
                        &mut surface,
                        x1,
                        y1,
                        bx,
                        by,
                        stroke_solid(rgba, sw, *dashed),
                    );
                    let mut pb = PathBuilder::new();
                    pb.move_to(x2, y2);
                    pb.line_to(bx + nx * half_w, by + ny * half_w);
                    pb.line_to(bx - nx * half_w, by - ny * half_w);
                    pb.close();
                    if let Some(tri) = pb.finish() {
                        surface.set_fill(Some(fill_solid(rgba)));
                        surface.set_stroke(None);
                        surface.draw_path(&tri);
                    }
                } else {
                    draw_line(
                        &mut surface,
                        x1,
                        y1,
                        x2,
                        y2,
                        stroke_solid(rgba, sw, *dashed),
                    );
                }
            }
            FigureAnnotation::Rect {
                bounds_mm,
                stroke_pt,
                stroke_hex,
                fill_hex,
                dashed,
                ..
            } => {
                let fill = fill_hex.as_deref().map(|h| fill_solid(parse_hex_rgba(h)));
                let stroke = stroke_solid(parse_hex_rgba(stroke_hex), *stroke_pt as f32, *dashed);
                draw_rect(
                    &mut surface,
                    mm_to_pt(bounds_mm.x_mm) as f32,
                    mm_to_pt(bounds_mm.y_mm) as f32,
                    mm_to_pt(bounds_mm.width_mm) as f32,
                    mm_to_pt(bounds_mm.height_mm) as f32,
                    fill,
                    Some(stroke),
                );
            }
            FigureAnnotation::ExcludedLaneX {
                x_mm,
                y_mm,
                font_pt,
                color_hex,
                ..
            } => {
                let fs = *font_pt as f32;
                let cx = mm_to_pt(*x_mm) as f32;
                let cy = mm_to_pt(*y_mm) as f32;
                let rgba = parse_hex_rgba(color_hex);
                // Render editable bold "X" text (or crisp vector "X" if font unavailable)
                draw_label_text(&mut surface, fonts, cx - fs * 0.32, cy, fs, "X", true, rgba);
            }
        }
    }

    // 4. Auto panel labels if not explicitly present in annotations
    if !has_panel_labels {
        let fs = spec.panel_label_pt as f32;
        for (idx, panel) in scene.panels.iter().enumerate() {
            let lbl = if panel.label.is_empty() {
                format_panel_label(idx, scene.journal_preset)
            } else {
                match spec.panel_label_case {
                    PanelLabelCase::LowercaseBold => panel.label.to_ascii_lowercase(),
                    PanelLabelCase::UppercaseBold => panel.label.to_ascii_uppercase(),
                }
            };
            let lx = mm_to_pt((panel.bounds_mm.x_mm - 3.5).max(0.5)) as f32;
            let ly = mm_to_pt((panel.bounds_mm.y_mm + 2.5).max(2.0)) as f32;
            draw_label_text(&mut surface, fonts, lx, ly, fs, &lbl, true, [0, 0, 0, 255]);
        }
    }

    surface.finish();
    page.finish();
    Ok(())
}

/// Export a single `FigureSceneIR` to a strictly lossless, zero-JPEG editable-text PDF via `krilla`.
pub fn export_pdf(
    scene: &FigureSceneIR,
    assets: &ExportAssets,
    options: &ExportOptions,
) -> ExportResult<Vec<u8>> {
    export_multipage_pdf(std::slice::from_ref(scene), assets, options)
}

/// Export one or more `FigureSceneIR` pages into a single multi-page lossless PDF
/// (used for Supplementary Uncropped Source Data sheets & PLOS `S1_raw_images.pdf`).
pub fn export_multipage_pdf(
    scenes: &[FigureSceneIR],
    assets: &ExportAssets,
    options: &ExportOptions,
) -> ExportResult<Vec<u8>> {
    if scenes.is_empty() {
        return Err(ExportError::InvalidScene(
            "cannot build PDF from zero pages".into(),
        ));
    }
    let fonts = LoadedFonts::resolve(options);
    if options.enforce_journal_preflight
        && scenes.iter().any(|s| s.editable_text)
        && !fonts.has_any()
    {
        return Err(ExportError::PreflightError(
            "editable vector text required by journal preflight, but no TrueType/OpenType font bytes were provided or found on the system".into(),
        ));
    }
    let mut document = Document::new();
    document.set_metadata(
        Metadata::new()
            .title(scenes[0].title.clone())
            .creator(concat!("Pixelogy v", env!("CARGO_PKG_VERSION")).into())
            .producer(
                "Pixelogy Pure-Rust Publication Exporter (krilla, zero-JPEG FlateDecode)".into(),
            ),
    );

    for scene in scenes {
        render_scene_page(&mut document, scene, assets, &fonts)?;
    }

    document
        .finish()
        .map_err(|e| ExportError::PdfError(format!("krilla finish error: {e:?}")))
}
