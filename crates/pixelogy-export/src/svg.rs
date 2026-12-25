//! Editable-text, Illustrator/Inkscape/Affinity-ready SVG 1.1 figure serializer.
//!
//! Emits exact physical millimeter dimensions (`width="...mm"`, `height="...mm"`, `viewBox`),
//! strictly lossless base64 PNG panel embedding (zero JPEG), clean `<g>` layer hierarchy,
//! non-removable vertical blot splice dividers, calibrated `kDa`/`bp` ticks, vector scale
//! bars, journal-compliant panel label casing, and PLOS `"X"` excluded-lane markers.

use std::fmt::Write as _;

use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use base64::Engine as _;
use pixelogy_engine::math::det_hypot;

use crate::error::ExportResult;
use crate::scene::{
    compute_scale_bar_layout, format_panel_label, journal_preset_spec, pt_to_mm, validate_scene,
    ExportAssets, ExportOptions, FigureAnnotation, FigurePanel, FigureSceneIR, InterpolationMode,
    JournalPresetId, SpliceMarkerStyle,
};
use crate::vector_font::{stroke_text_svg_path_d, TextAnchor};

fn escape_xml(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        // Strip XML 1.0 illegal C0 control characters and non-characters U+FFFE/U+FFFF
        if (ch < ' ' && !matches!(ch, '\t' | '\n' | '\r')) || matches!(ch, '\u{FFFE}' | '\u{FFFF}')
        {
            continue;
        }
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(ch),
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn write_svg_text_or_path(
    svg: &mut String,
    indent: &str,
    id_attr: Option<&str>,
    x_mm: f64,
    y_mm: f64,
    anchor: TextAnchor,
    dominant_middle: bool,
    font_stack: &str,
    font_size_mm: f64,
    bold: bool,
    fill_hex: &str,
    extra_attrs: &str,
    text: &str,
    vector_text_fallback: bool,
) {
    if vector_text_fallback {
        let y_base = if dominant_middle {
            y_mm + font_size_mm * 0.35
        } else {
            y_mm
        };
        let d = stroke_text_svg_path_d(text, x_mm, y_base, font_size_mm, anchor);
        if !d.is_empty() {
            let sw = (font_size_mm * if bold { 0.16 } else { 0.11 }).max(0.12);
            let id_s = id_attr
                .map(|i| format!(r#" id="{}""#, escape_xml(i)))
                .unwrap_or_default();
            let _ = writeln!(
                svg,
                r#"{indent}<path{id_s} d="{d}" fill="none" stroke="{}" stroke-width="{sw:.3}" stroke-linecap="round" stroke-linejoin="round"{extra_attrs} />"#,
                escape_xml(fill_hex)
            );
        }
    } else {
        let id_s = id_attr
            .map(|i| format!(r#" id="{}""#, escape_xml(i)))
            .unwrap_or_default();
        let anchor_s = match anchor {
            TextAnchor::Start => "",
            TextAnchor::Middle => r#" text-anchor="middle""#,
            TextAnchor::End => r#" text-anchor="end""#,
        };
        let dom_s = if dominant_middle {
            r#" dominant-baseline="middle""#
        } else {
            ""
        };
        let weight = if bold { "bold" } else { "normal" };
        let _ = writeln!(
            svg,
            r#"{indent}<text{id_s} x="{x_mm:.3}" y="{y_mm:.3}"{anchor_s}{dom_s} font-family="{font_stack}" font-size="{font_size_mm:.3}" font-weight="{weight}" fill="{}"{extra_attrs}>{}</text>"#,
            escape_xml(fill_hex),
            escape_xml(text)
        );
    }
}

fn font_stack_for_preset(font_family: &str, preset: JournalPresetId) -> String {
    match preset {
        JournalPresetId::Plos => {
            let lower = font_family.to_ascii_lowercase();
            if lower.contains("times") {
                "Times, 'Times New Roman', serif".into()
            } else if lower.contains("symbol") {
                "Symbol, Arial, sans-serif".into()
            } else {
                "Arial, 'Liberation Sans', sans-serif".into()
            }
        }
        _ => format!(
            "{}, Arial, Helvetica, 'Liberation Sans', sans-serif",
            escape_xml(font_family)
        ),
    }
}

/// Serialize a `FigureSceneIR` and its raster panel attachments into an Illustrator/Inkscape-ready
/// editable-text SVG 1.1 document in exact physical millimeters.
pub fn export_svg(
    scene: &FigureSceneIR,
    assets: &ExportAssets,
    options: &ExportOptions,
) -> ExportResult<String> {
    export_svg_internal(scene, assets, options, false, false)
}

fn write_svg_header(svg: &mut String, scene: &FigureSceneIR) {
    let w = scene.width_mm;
    let h = scene.height_mm;
    let _ = writeln!(svg, r#"<?xml version="1.0" encoding="UTF-8"?>"#);
    let _ = writeln!(
        svg,
        r#"<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="{w:.3}mm" height="{h:.3}mm" viewBox="0 0 {w:.3} {h:.3}" data-figure-id="{}" data-journal-preset="{:?}" data-lossless-only="true">"#,
        escape_xml(&scene.figure_id),
        scene.journal_preset
    );
    let _ = writeln!(svg, "  <title>{}</title>", escape_xml(&scene.title));
}

fn write_panel_svg(
    svg: &mut String,
    scene: &FigureSceneIR,
    panel: &FigurePanel,
    assets: &ExportAssets,
    vector_text_fallback: bool,
    vector_overlay_only: bool,
) -> ExportResult<()> {
    let spec = journal_preset_spec(scene.journal_preset);
    let b = panel.bounds_mm;
    let pid = escape_xml(&panel.panel_id);
    let _ = writeln!(
        svg,
        r#"    <g id="panel-{pid}" data-panel-label="{}" data-panel-kind="{:?}">"#,
        escape_xml(&panel.label),
        panel.kind
    );

    let resolved_raster = assets.resolve_for_panel(panel);
    let raster_width_px = resolved_raster.as_ref().map(|r| r.dimensions().0);
    if let Some(raster) = &resolved_raster {
        if !vector_overlay_only {
            let png_bytes = raster.to_lossless_png()?;
            let b64 = BASE64_STANDARD.encode(&png_bytes);
            let rendering = match panel.interpolation {
                InterpolationMode::Nearest => "pixelated",
                InterpolationMode::Bilinear | InterpolationMode::Lanczos3 => "auto",
            };
            let _ = writeln!(
                svg,
                r#"      <image x="{:.3}" y="{:.3}" width="{:.3}" height="{:.3}" preserveAspectRatio="none" image-rendering="{rendering}" href="data:image/png;base64,{b64}" />"#,
                b.x_mm, b.y_mm, b.width_mm, b.height_mm
            );
        }
    } else {
        // Crisp placeholder frame when exporting pure vector layout without pixel buffers
        let _ = writeln!(
            svg,
            r##"      <rect x="{:.3}" y="{:.3}" width="{:.3}" height="{:.3}" fill="#F1F5F9" stroke="#94A3B8" stroke-width="0.25" />"##,
            b.x_mm, b.y_mm, b.width_mm, b.height_mm
        );
    }

    // Structurally non-removable vertical blot splice markers
    if !panel.splice_markers.is_empty() {
        let _ = writeln!(svg, r#"      <g id="splice-markers-{pid}">"#);
        for sm in &panel.splice_markers {
            let sx = b.x_mm + sm.x_offset_mm;
            let y1 = b.y_mm;
            let y2 = b.y_mm + b.height_mm;
            match sm.style {
                SpliceMarkerStyle::WhiteGap2pt => {
                    let sw = pt_to_mm(2.0);
                    let _ = writeln!(
                        svg,
                        r##"        <line x1="{sx:.3}" y1="{y1:.3}" x2="{sx:.3}" y2="{y2:.3}" stroke="#FFFFFF" stroke-width="{sw:.3}" data-splice-after-lane="{}" />"##,
                        sm.after_lane_index
                    );
                }
                SpliceMarkerStyle::BlackLine1pt => {
                    let sw = pt_to_mm(1.0);
                    let _ = writeln!(
                        svg,
                        r##"        <line x1="{sx:.3}" y1="{y1:.3}" x2="{sx:.3}" y2="{y2:.3}" stroke="#000000" stroke-width="{sw:.3}" data-splice-after-lane="{}" />"##,
                        sm.after_lane_index
                    );
                }
                SpliceMarkerStyle::DashedBlack1pt => {
                    let sw = pt_to_mm(1.0);
                    let _ = writeln!(
                        svg,
                        r##"        <line x1="{sx:.3}" y1="{y1:.3}" x2="{sx:.3}" y2="{y2:.3}" stroke="#000000" stroke-width="{sw:.3}" stroke-dasharray="1.0 0.8" data-splice-after-lane="{}" />"##,
                        sm.after_lane_index
                    );
                }
                SpliceMarkerStyle::DoubleBorderCrossGel => {
                    let sw_gap = pt_to_mm(2.5);
                    let sw_edge = pt_to_mm(0.75);
                    let dx = sw_gap * 0.5;
                    let _ = writeln!(
                        svg,
                        r##"        <line x1="{sx:.3}" y1="{y1:.3}" x2="{sx:.3}" y2="{y2:.3}" stroke="#FFFFFF" stroke-width="{sw_gap:.3}" data-cross-gel="true" data-splice-after-lane="{}" />"##,
                        sm.after_lane_index
                    );
                    let _ = writeln!(
                        svg,
                        r##"        <line x1="{:.3}" y1="{y1:.3}" x2="{:.3}" y2="{y2:.3}" stroke="#000000" stroke-width="{sw_edge:.3}" />"##,
                        sx - dx,
                        sx - dx
                    );
                    let _ = writeln!(
                        svg,
                        r##"        <line x1="{:.3}" y1="{y1:.3}" x2="{:.3}" y2="{y2:.3}" stroke="#000000" stroke-width="{sw_edge:.3}" />"##,
                        sx + dx,
                        sx + dx
                    );
                }
            }
        }
        let _ = writeln!(svg, "      </g>");
    }

    // Calibrated kDa / bp molecular-weight ticks along left edge of blot/gel panel
    if !panel.kda_ticks.is_empty() {
        let _ = writeln!(svg, r#"      <g id="mw-ticks-{pid}">"#);
        let tick_font_mm = pt_to_mm(spec.min_font_pt.max(6.0));
        let font_stack = font_stack_for_preset(spec.primary_font, scene.journal_preset);
        for tick in &panel.kda_ticks {
            let ty = b.y_mm + tick.y_offset_mm;
            let tx_right = b.x_mm;
            let tx_left = b.x_mm - 1.4;
            let _ = writeln!(
                svg,
                r##"        <line x1="{tx_left:.3}" y1="{ty:.3}" x2="{tx_right:.3}" y2="{ty:.3}" stroke="#000000" stroke-width="0.25" />"##
            );
            let val_str = if (tick.value - tick.value.round()).abs() < 1e-6 {
                format!("{} {}", tick.value.round() as i64, tick.unit.as_str())
            } else {
                format!("{:.1} {}", tick.value, tick.unit.as_str())
            };
            write_svg_text_or_path(
                svg,
                "        ",
                None,
                tx_left - 0.6,
                ty,
                TextAnchor::End,
                true,
                &font_stack,
                tick_font_mm,
                false,
                "#000000",
                "",
                &val_str,
                vector_text_fallback,
            );
        }
        let _ = writeln!(svg, "      </g>");
    }

    // Calibrated vector scale bar
    if let Some(sb) = &panel.scale_bar {
        let layout = compute_scale_bar_layout(panel, sb, raster_width_px)?;
        let (bx, by, bar_w, bar_h, lx, ly) = (
            layout.bar_x_mm,
            layout.bar_y_mm,
            layout.bar_w_mm,
            layout.bar_h_mm,
            layout.label_x_mm,
            layout.label_y_mm,
        );
        let _ = writeln!(svg, r#"      <g id="scale-bar-{pid}">"#);
        if let Some(pill) = &sb.pill_background_hex {
            let pill_pad = 1.0;
            let pill_h = bar_h
                + if sb.show_label {
                    pt_to_mm(sb.font_pt) + 1.8
                } else {
                    0.0
                }
                + pill_pad * 2.0;
            let pill_y =
                if sb.show_label && sb.position != crate::scene::ScaleBarPosition::ExternalBelow {
                    ly - pt_to_mm(sb.font_pt) - pill_pad
                } else {
                    by - pill_pad
                };
            let _ = writeln!(
                svg,
                r#"        <rect x="{:.3}" y="{:.3}" width="{:.3}" height="{:.3}" rx="0.6" fill="{}" fill-opacity="0.72" />"#,
                bx - pill_pad,
                pill_y,
                bar_w + pill_pad * 2.0,
                pill_h,
                escape_xml(pill)
            );
        }
        let _ = writeln!(
            svg,
            r#"        <rect x="{bx:.3}" y="{by:.3}" width="{bar_w:.3}" height="{bar_h:.3}" fill="{}" />"#,
            escape_xml(&sb.color_hex)
        );
        if sb.show_label {
            let lbl = layout.format_label();
            let f_mm = pt_to_mm(sb.font_pt);
            let font_stack = font_stack_for_preset(spec.primary_font, scene.journal_preset);
            write_svg_text_or_path(
                svg,
                "        ",
                None,
                lx,
                ly,
                TextAnchor::Middle,
                false,
                &font_stack,
                f_mm,
                true,
                &sb.color_hex,
                "",
                &lbl,
                vector_text_fallback,
            );
        }
        let _ = writeln!(svg, "      </g>");
    }

    let _ = writeln!(svg, "    </g>");
    Ok(())
}

fn write_global_overlays_svg(svg: &mut String, scene: &FigureSceneIR, vector_text_fallback: bool) {
    let spec = journal_preset_spec(scene.journal_preset);
    let mut has_panel_labels = false;
    let mut general_anns = Vec::new();
    let mut excluded_x_anns = Vec::new();
    let mut label_anns = Vec::new();

    for ann in &scene.annotations {
        match ann {
            FigureAnnotation::ExcludedLaneX { .. } => excluded_x_anns.push(ann),
            FigureAnnotation::Text { layer_group, .. } if layer_group == "panel_labels" => {
                has_panel_labels = true;
                label_anns.push(ann);
            }
            _ => general_anns.push(ann),
        }
    }

    let _ = writeln!(svg, r#"  <g id="annotations">"#);
    for ann in general_anns {
        write_annotation_svg(svg, ann, scene.journal_preset, vector_text_fallback);
    }
    let _ = writeln!(svg, "  </g>");

    if !excluded_x_anns.is_empty() {
        let _ = writeln!(svg, r#"  <g id="source-data-markers">"#);
        for ann in excluded_x_anns {
            write_annotation_svg(svg, ann, scene.journal_preset, vector_text_fallback);
        }
        let _ = writeln!(svg, "  </g>");
    }

    // Panel labels (auto-emit in exact journal casing if composer did not already insert `panel_labels`)
    let _ = writeln!(svg, r#"  <g id="panel-labels">"#);
    if has_panel_labels {
        for ann in label_anns {
            write_annotation_svg(svg, ann, scene.journal_preset, vector_text_fallback);
        }
    } else {
        let font_stack = font_stack_for_preset(spec.primary_font, scene.journal_preset);
        let f_mm = pt_to_mm(spec.panel_label_pt);
        for (idx, panel) in scene.panels.iter().enumerate() {
            let lbl = if panel.label.is_empty() {
                format_panel_label(idx, scene.journal_preset)
            } else {
                match spec.panel_label_case {
                    crate::scene::PanelLabelCase::LowercaseBold => panel.label.to_ascii_lowercase(),
                    crate::scene::PanelLabelCase::UppercaseBold => panel.label.to_ascii_uppercase(),
                }
            };
            let lx = (panel.bounds_mm.x_mm - 3.5).max(0.5);
            let ly = (panel.bounds_mm.y_mm + 2.5).max(2.0);
            write_svg_text_or_path(
                svg,
                "    ",
                None,
                lx,
                ly,
                TextAnchor::Start,
                false,
                &font_stack,
                f_mm,
                true,
                "#000000",
                "",
                &lbl,
                vector_text_fallback,
            );
        }
    }
    let _ = writeln!(svg, "  </g>");
}

/// Serialize ONLY one panel's transparent vector overlay (placeholder if unattached, splice
/// markers, kDa ticks, scale bar) so 16-bit TIFF export can composite each panel's raster and
/// vector overlays in exact panel z-order without earlier panels' overlays bleeding above later
/// overlapping panels.
pub(crate) fn export_panel_overlay_svg(
    scene: &FigureSceneIR,
    panel: &FigurePanel,
    assets: &ExportAssets,
    vector_text_fallback: bool,
) -> ExportResult<String> {
    let mut svg = String::with_capacity(4 * 1024);
    write_svg_header(&mut svg, scene);
    let _ = writeln!(svg, r#"  <g id="panels">"#);
    write_panel_svg(&mut svg, scene, panel, assets, vector_text_fallback, true)?;
    let _ = writeln!(svg, "  </g>");
    let _ = writeln!(svg, "</svg>");
    Ok(svg)
}

/// Serialize ONLY scene-level global vector overlays (`annotations`, `source-data-markers`,
/// `panel-labels`) on a transparent canvas for archival 16-bit TIFF final compositing.
pub(crate) fn export_global_overlay_svg(
    scene: &FigureSceneIR,
    vector_text_fallback: bool,
) -> ExportResult<String> {
    let mut svg = String::with_capacity(4 * 1024);
    write_svg_header(&mut svg, scene);
    write_global_overlays_svg(&mut svg, scene, vector_text_fallback);
    let _ = writeln!(svg, "</svg>");
    Ok(svg)
}

/// Internal SVG serializer with optional vector-stroke text fallback (used by `tiff_pace`
/// when rasterizing on fontless hosts so text labels are never silently omitted) and
/// optional `vector_overlay_only` mode (omits opaque background and attached panel `<image>`
/// rasters so archival 16-bit TIFF export can composite native 16-bit rasters directly and
/// alpha-blend crisp vector overlays on top without 8-bit quantization loss).
pub(crate) fn export_svg_internal(
    scene: &FigureSceneIR,
    assets: &ExportAssets,
    _options: &ExportOptions,
    vector_text_fallback: bool,
    vector_overlay_only: bool,
) -> ExportResult<String> {
    validate_scene(scene)?;
    let w = scene.width_mm;
    let h = scene.height_mm;

    let mut svg = String::with_capacity(16 * 1024);
    write_svg_header(&mut svg, scene);

    // Background opaque plate (omitted in vector_overlay_only mode so overlay pixmap stays transparent)
    if !vector_overlay_only {
        let _ = writeln!(svg, r#"  <g id="background">"#);
        let _ = writeln!(
            svg,
            r#"    <rect x="0" y="0" width="{w:.3}" height="{h:.3}" fill="{}" />"#,
            escape_xml(&scene.background_color_hex)
        );
        let _ = writeln!(svg, "  </g>");
    }

    // Image panels + splice dividers + kDa/bp ticks + scale bars
    let _ = writeln!(svg, r#"  <g id="panels">"#);
    for panel in &scene.panels {
        write_panel_svg(
            &mut svg,
            scene,
            panel,
            assets,
            vector_text_fallback,
            vector_overlay_only,
        )?;
    }
    let _ = writeln!(svg, "  </g>");

    write_global_overlays_svg(&mut svg, scene, vector_text_fallback);
    let _ = writeln!(svg, "</svg>");

    Ok(svg)
}

fn write_annotation_svg(
    svg: &mut String,
    ann: &FigureAnnotation,
    preset: JournalPresetId,
    vector_text_fallback: bool,
) {
    let spec = journal_preset_spec(preset);
    match ann {
        FigureAnnotation::Text {
            id,
            x_mm,
            y_mm,
            text,
            font_family,
            font_pt,
            bold,
            color_hex,
            layer_group,
        } => {
            let f_mm = pt_to_mm(*font_pt);
            let stack = font_stack_for_preset(font_family, preset);
            let anchor = if layer_group == "source_data_lanes" {
                TextAnchor::Middle
            } else {
                TextAnchor::Start
            };
            write_svg_text_or_path(
                svg,
                "    ",
                Some(id),
                *x_mm,
                *y_mm,
                anchor,
                false,
                &stack,
                f_mm,
                *bold,
                color_hex,
                "",
                text,
                vector_text_fallback,
            );
        }
        FigureAnnotation::Line {
            id,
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
            let sw = pt_to_mm(*stroke_pt);
            let dash_attr = if *dashed {
                r#" stroke-dasharray="1.2 0.9""#
            } else {
                ""
            };
            let dx = *x2_mm - *x1_mm;
            let dy = *y2_mm - *y1_mm;
            let seg_len = det_hypot(dx, dy);
            if *arrow_head && seg_len > 1e-6 {
                let ux = dx / seg_len;
                let uy = dy / seg_len;
                let nx = -uy;
                let ny = ux;
                let head_len = (sw * 5.0).max(1.8).min(seg_len * 0.45);
                let half_w = head_len * 0.42;
                let bx = *x2_mm - ux * head_len;
                let by = *y2_mm - uy * head_len;
                let lx = bx + nx * half_w;
                let ly = by + ny * half_w;
                let rx = bx - nx * half_w;
                let ry = by - ny * half_w;
                let color = escape_xml(color_hex);
                let _ = writeln!(
                    svg,
                    r#"    <line id="{}" x1="{x1_mm:.3}" y1="{y1_mm:.3}" x2="{bx:.3}" y2="{by:.3}" stroke="{color}" stroke-width="{sw:.3}"{dash_attr} />"#,
                    escape_xml(id)
                );
                let _ = writeln!(
                    svg,
                    r#"    <polygon id="{}-arrow" points="{x2_mm:.3},{y2_mm:.3} {lx:.3},{ly:.3} {rx:.3},{ry:.3}" fill="{color}" />"#,
                    escape_xml(id)
                );
            } else {
                let _ = writeln!(
                    svg,
                    r#"    <line id="{}" x1="{x1_mm:.3}" y1="{y1_mm:.3}" x2="{x2_mm:.3}" y2="{y2_mm:.3}" stroke="{}" stroke-width="{sw:.3}"{dash_attr} />"#,
                    escape_xml(id),
                    escape_xml(color_hex)
                );
            }
        }
        FigureAnnotation::Rect {
            id,
            bounds_mm,
            stroke_pt,
            stroke_hex,
            fill_hex,
            dashed,
            ..
        } => {
            let sw = pt_to_mm(*stroke_pt);
            let fill = fill_hex.as_deref().unwrap_or("none");
            let dash_attr = if *dashed {
                r#" stroke-dasharray="1.4 0.9""#
            } else {
                ""
            };
            let _ = writeln!(
                svg,
                r#"    <rect id="{}" x="{:.3}" y="{:.3}" width="{:.3}" height="{:.3}" fill="{}" stroke="{}" stroke-width="{sw:.3}"{dash_attr} />"#,
                escape_xml(id),
                bounds_mm.x_mm,
                bounds_mm.y_mm,
                bounds_mm.width_mm,
                bounds_mm.height_mm,
                escape_xml(fill),
                escape_xml(stroke_hex)
            );
        }
        FigureAnnotation::ExcludedLaneX {
            id,
            x_mm,
            y_mm,
            lane_index,
            font_pt,
            color_hex,
            ..
        } => {
            let f_mm = pt_to_mm(*font_pt);
            let stack = font_stack_for_preset(spec.primary_font, preset);
            let extra =
                format!(r#" data-marker="plos-excluded-lane-x" data-lane-index="{lane_index}""#);
            write_svg_text_or_path(
                svg,
                "    ",
                Some(id),
                *x_mm,
                *y_mm,
                TextAnchor::Middle,
                false,
                &stack,
                f_mm,
                true,
                color_hex,
                &extra,
                "X",
                vector_text_fallback,
            );
        }
    }
}
