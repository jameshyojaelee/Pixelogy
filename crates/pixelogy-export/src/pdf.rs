//! Zero-JPEG, editable-text publication PDF exporter powered by pure-Rust `krilla`.
//!
//! Guarantees:
//! - Strictly lossless raster image streams (`/FlateDecode` via PNG decoding — ZERO `/DCTDecode` JPEG!)
//! - Exact physical millimeter -> PostScript point page dimensions (`72 / 25.4`)
//! - Subsetted embedded editable TrueType/OpenType text (Nature/Cell/Science/eLife/PLOS compliant)
//! - Exact UTF-8 / SFNT `cmap` + `hmtx` horizontal glyph advance measurement for centered & right-aligned labels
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
    compute_scale_bar_layout, format_kda_tick_label, format_panel_label, journal_preset_spec,
    load_default_system_font, mm_to_pt, parse_hex_rgba, resolve_inset_callouts,
    validate_journal_preflight, validate_scene, ExportAssets, ExportOptions, FigureAnnotation,
    FigureSceneIR, InterpolationMode, PanelLabelCase, SpliceMarkerStyle,
};
use crate::vector_font::{stroke_text_polylines, text_advance_width, TextAnchor};

#[derive(Clone)]
struct FontEntry {
    font: Font,
    bytes: Arc<[u8]>,
}

struct LoadedFonts {
    regular: Option<FontEntry>,
    bold: Option<FontEntry>,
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

        let regular = reg_bytes.and_then(|b| {
            let font = Font::new(Arc::new(b.clone()).into(), 0)?;
            Some(FontEntry {
                font,
                bytes: Arc::from(b.into_boxed_slice()),
            })
        });
        let bold = bold_bytes.and_then(|b| {
            let font = Font::new(Arc::new(b.clone()).into(), 0)?;
            Some(FontEntry {
                font,
                bytes: Arc::from(b.into_boxed_slice()),
            })
        });
        Self { regular, bold }
    }

    fn has_any(&self) -> bool {
        self.regular.is_some() || self.bold.is_some()
    }

    fn pick(&self, bold: bool) -> Option<&FontEntry> {
        if bold {
            self.bold.as_ref().or(self.regular.as_ref())
        } else {
            self.regular.as_ref().or(self.bold.as_ref())
        }
    }

    fn measure_text_pt(&self, text: &str, size_pt: f32, bold: bool, editable_text: bool) -> f32 {
        let fs = size_pt.max(1.0);
        if editable_text {
            if let Some(entry) = self.pick(bold) {
                return measure_ttf_text_width_pt(&entry.bytes, text, fs);
            }
        }
        text_advance_width(text, fs)
    }
}

#[inline]
fn read_u16_be(bytes: &[u8], off: usize) -> Option<u16> {
    let s = bytes.get(off..off.checked_add(2)?)?;
    Some(u16::from_be_bytes([s[0], s[1]]))
}

#[inline]
fn read_i16_be(bytes: &[u8], off: usize) -> Option<i16> {
    let s = bytes.get(off..off.checked_add(2)?)?;
    Some(i16::from_be_bytes([s[0], s[1]]))
}

#[inline]
fn read_u32_be(bytes: &[u8], off: usize) -> Option<u32> {
    let s = bytes.get(off..off.checked_add(4)?)?;
    Some(u32::from_be_bytes([s[0], s[1], s[2], s[3]]))
}

/// Proportional character-class em-width fallback (strictly `char`-based, never UTF-8 byte length).
fn char_fallback_em_width(ch: char) -> f32 {
    match ch {
        ' ' | '\t' => 0.30,
        'i' | 'l' | 'I' | '.' | ',' | ':' | ';' | '!' | '\'' | '|' | '`' => 0.28,
        'j' | 'f' | 't' | 'r' | '(' | ')' | '[' | ']' | '{' | '}' | '"' | '-' => 0.36,
        'm' | 'w' => 0.84,
        'M' | 'W' => 0.90,
        'A'..='Z' => 0.68,
        '\u{2E80}'..='\u{9FFF}'
        | '\u{AC00}'..='\u{D7AF}'
        | '\u{F900}'..='\u{FAFF}'
        | '\u{FF01}'..='\u{FF60}'
        | '\u{1F000}'..='\u{1FAFF}' => 1.00,
        _ => 0.56,
    }
}

fn lookup_cmap_format4(bytes: &[u8], sub_off: usize, cp: u32) -> Option<u16> {
    if cp > 0xFFFF {
        return None;
    }
    let code = cp as u16;
    let seg_count_x2 = read_u16_be(bytes, sub_off.checked_add(6)?)? as usize;
    if seg_count_x2 == 0 || seg_count_x2 % 2 != 0 {
        return None;
    }
    let seg_count = seg_count_x2 / 2;
    let end_counts = sub_off.checked_add(14)?;
    let start_counts = end_counts.checked_add(seg_count_x2)?.checked_add(2)?;
    let id_deltas = start_counts.checked_add(seg_count_x2)?;
    let id_range_offsets = id_deltas.checked_add(seg_count_x2)?;

    for i in 0..seg_count {
        let off2 = i.checked_mul(2)?;
        let end_c = read_u16_be(bytes, end_counts.checked_add(off2)?)?;
        if code > end_c {
            continue;
        }
        let start_c = read_u16_be(bytes, start_counts.checked_add(off2)?)?;
        if code < start_c {
            return None;
        }
        let delta = read_i16_be(bytes, id_deltas.checked_add(off2)?)?;
        let range_off_pos = id_range_offsets.checked_add(off2)?;
        let range_off = read_u16_be(bytes, range_off_pos)? as usize;
        if range_off == 0 {
            let gid = code.wrapping_add(delta as u16);
            return if gid == 0 { None } else { Some(gid) };
        }
        let glyph_idx_pos = range_off_pos
            .checked_add(range_off)?
            .checked_add(((code - start_c) as usize).checked_mul(2)?)?;
        let raw_gid = read_u16_be(bytes, glyph_idx_pos)?;
        if raw_gid == 0 {
            return None;
        }
        let gid = raw_gid.wrapping_add(delta as u16);
        return if gid == 0 { None } else { Some(gid) };
    }
    None
}

fn lookup_cmap_format12(bytes: &[u8], sub_off: usize, cp: u32) -> Option<u16> {
    let num_groups = read_u32_be(bytes, sub_off.checked_add(12)?)? as usize;
    let groups_off = sub_off.checked_add(16)?;
    let mut lo = 0usize;
    let mut hi = num_groups;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let g_off = groups_off.checked_add(mid.checked_mul(12)?)?;
        let start_c = read_u32_be(bytes, g_off)?;
        let end_c = read_u32_be(bytes, g_off.checked_add(4)?)?;
        if cp < start_c {
            hi = mid;
        } else if cp > end_c {
            lo = mid + 1;
        } else {
            let start_gid = read_u32_be(bytes, g_off.checked_add(8)?)?;
            let gid = start_gid.checked_add(cp - start_c)?;
            return u16::try_from(gid).ok().filter(|&g| g != 0);
        }
    }
    None
}

/// Measure horizontal advance width of `text` at `size_pt` directly from TrueType/OpenType
/// `head`, `hhea`, `cmap`, and `hmtx` SFNT tables, falling back per-`char` to proportional
/// character-class widths when a glyph is unmapped.
fn measure_ttf_text_width_pt(bytes: &[u8], text: &str, size_pt: f32) -> f32 {
    let fs = size_pt.max(0.5);
    let fallback_total = || -> f32 { text.chars().map(char_fallback_em_width).sum::<f32>() * fs };

    if bytes.len() < 16 {
        return fallback_total();
    }
    let dir_off = if bytes.get(0..4) == Some(b"ttcf") {
        let Some(off) = read_u32_be(bytes, 12) else {
            return fallback_total();
        };
        off as usize
    } else {
        0usize
    };

    let Some(num_tables) = read_u16_be(bytes, dir_off.saturating_add(4)).map(usize::from) else {
        return fallback_total();
    };
    let records_off = match dir_off.checked_add(12) {
        Some(v) => v,
        None => return fallback_total(),
    };

    let mut head_off = None;
    let mut hhea_off = None;
    let mut cmap_off = None;
    let mut hmtx_off = None;

    for i in 0..num_tables {
        let Some(rec) = records_off.checked_add(i.saturating_mul(16)) else {
            break;
        };
        let Some(tag) = bytes.get(rec..rec.saturating_add(4)) else {
            break;
        };
        let Some(t_off) = read_u32_be(bytes, rec + 8).map(|v| v as usize) else {
            break;
        };
        match tag {
            b"head" => head_off = Some(t_off),
            b"hhea" => hhea_off = Some(t_off),
            b"cmap" => cmap_off = Some(t_off),
            b"hmtx" => hmtx_off = Some(t_off),
            _ => {}
        }
    }

    let (Some(head), Some(hhea), Some(cmap), Some(hmtx)) = (head_off, hhea_off, cmap_off, hmtx_off)
    else {
        return fallback_total();
    };
    let Some(upem) = read_u16_be(bytes, head.saturating_add(18)).filter(|&u| u > 0) else {
        return fallback_total();
    };
    let Some(num_h_metrics) = read_u16_be(bytes, hhea.saturating_add(34)).filter(|&n| n > 0) else {
        return fallback_total();
    };
    let Some(cmap_num) = read_u16_be(bytes, cmap.saturating_add(2)).map(usize::from) else {
        return fallback_total();
    };

    let mut fmt12_off = None;
    let mut fmt4_off = None;
    for i in 0..cmap_num {
        let Some(rec) = cmap.checked_add(4 + i * 8) else {
            break;
        };
        let Some(platform) = read_u16_be(bytes, rec) else {
            break;
        };
        let Some(encoding) = read_u16_be(bytes, rec + 2) else {
            break;
        };
        let Some(rel_off) = read_u32_be(bytes, rec + 4).map(|v| v as usize) else {
            break;
        };
        let Some(sub) = cmap.checked_add(rel_off) else {
            continue;
        };
        let is_unicode = platform == 0 || (platform == 3 && (encoding == 1 || encoding == 10));
        if !is_unicode {
            continue;
        }
        match read_u16_be(bytes, sub) {
            Some(12) if fmt12_off.is_none() => fmt12_off = Some(sub),
            Some(4) if fmt4_off.is_none() => fmt4_off = Some(sub),
            _ => {}
        }
    }

    let upem_f = f32::from(upem);
    let nhm = usize::from(num_h_metrics);
    let mut total_pt = 0.0_f32;

    for ch in text.chars() {
        let cp = ch as u32;
        let gid = fmt12_off
            .and_then(|sub| lookup_cmap_format12(bytes, sub, cp))
            .or_else(|| fmt4_off.and_then(|sub| lookup_cmap_format4(bytes, sub, cp)));
        if let Some(g) = gid {
            let metric_idx = usize::from(g).min(nhm - 1);
            if let Some(adv) = hmtx
                .checked_add(metric_idx.saturating_mul(4))
                .and_then(|pos| read_u16_be(bytes, pos))
            {
                total_pt += (f32::from(adv) / upem_f) * fs;
                continue;
            }
        }
        total_pt += char_fallback_em_width(ch) * fs;
    }

    total_pt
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
/// or when outlined text (`editable_text == false`) is requested.
#[allow(clippy::too_many_arguments)]
fn draw_vector_text_fallback(
    surface: &mut Surface,
    x_pt: f32,
    y_pt: f32,
    size_pt: f32,
    text: &str,
    bold: bool,
    rgba: [u8; 4],
    anchor: TextAnchor,
) {
    let polys = stroke_text_polylines(text, x_pt, y_pt, size_pt.max(1.0), anchor);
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
fn draw_label_text_anchored(
    surface: &mut Surface,
    fonts: &LoadedFonts,
    x_pt: f32,
    y_pt: f32,
    size_pt: f32,
    text: &str,
    bold: bool,
    rgba: [u8; 4],
    anchor: TextAnchor,
    editable_text: bool,
) {
    if text.is_empty() {
        return;
    }
    let fs = size_pt.max(1.0);
    if editable_text {
        if let Some(entry) = fonts.pick(bold) {
            let aligned_x = match anchor {
                TextAnchor::Start => x_pt,
                TextAnchor::Middle => {
                    x_pt - measure_ttf_text_width_pt(&entry.bytes, text, fs) * 0.5
                }
                TextAnchor::End => x_pt - measure_ttf_text_width_pt(&entry.bytes, text, fs),
            };
            surface.set_fill(Some(fill_solid(rgba)));
            surface.set_stroke(None);
            surface.draw_text(
                Point::from_xy(aligned_x, y_pt),
                entry.font.clone(),
                fs,
                text,
                false,
                TextDirection::Auto,
            );
            return;
        }
    }
    draw_vector_text_fallback(surface, x_pt, y_pt, fs, text, bold, rgba, anchor);
}

fn render_scene_page(
    document: &mut Document,
    scene: &FigureSceneIR,
    assets: &ExportAssets,
    fonts: &LoadedFonts,
) -> ExportResult<()> {
    validate_scene(scene)?;
    let inset_callouts = resolve_inset_callouts(scene, assets)?;
    let spec = journal_preset_spec(scene.journal_preset);
    let w_pt = mm_to_pt(scene.width_mm) as f32;
    let h_pt = mm_to_pt(scene.height_mm) as f32;
    let editable = scene.editable_text;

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

        let resolved_raster = assets.resolve_for_panel_checked(panel)?;
        let raster_dims_px = resolved_raster.as_ref().map(|r| r.dimensions());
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
            let lbl = format_kda_tick_label(tick);
            let fs = spec.min_font_pt.max(6.0) as f32;
            let lbl_w = fonts.measure_text_pt(&lbl, fs, false, editable);
            let lx = (tx_left - 1.7 - lbl_w).max(1.5);
            draw_label_text_anchored(
                &mut surface,
                fonts,
                lx,
                ty + fs * 0.32,
                fs,
                &lbl,
                false,
                [0, 0, 0, 255],
                TextAnchor::Start,
                editable,
            );
        }

        // Calibrated vector scale bar
        if let Some(sb) = &panel.scale_bar {
            let layout = compute_scale_bar_layout(panel, sb, raster_dims_px)?;
            let bx = mm_to_pt(layout.bar_x_mm) as f32;
            let by = mm_to_pt(layout.bar_y_mm) as f32;
            let bw = mm_to_pt(layout.bar_w_mm) as f32;
            let bh = mm_to_pt(layout.bar_h_mm) as f32;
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
                let lbl = layout.format_label();
                let fs = sb.font_pt as f32;
                let lx = mm_to_pt(layout.label_x_mm) as f32;
                let ly = mm_to_pt(layout.label_y_mm) as f32;
                draw_label_text_anchored(
                    &mut surface,
                    fonts,
                    lx,
                    ly,
                    fs,
                    &lbl,
                    true,
                    bar_rgba,
                    TextAnchor::Middle,
                    editable,
                );
            }
        }
    }

    // 2b. Crisp vector zoom-inset callout ROI boxes, inset borders, connector lines & labels
    for callout in &inset_callouts {
        let rgba = parse_hex_rgba(&callout.border_color_hex);
        let sw = callout.stroke_width_pt as f32;
        let stroke = stroke_solid(rgba, sw, false);
        let r = callout.roi_bounds_mm;
        draw_rect(
            &mut surface,
            mm_to_pt(r.x_mm) as f32,
            mm_to_pt(r.y_mm) as f32,
            mm_to_pt(r.width_mm) as f32,
            mm_to_pt(r.height_mm) as f32,
            None,
            Some(stroke.clone()),
        );
        let ib = callout.inset_bounds_mm;
        draw_rect(
            &mut surface,
            mm_to_pt(ib.x_mm) as f32,
            mm_to_pt(ib.y_mm) as f32,
            mm_to_pt(ib.width_mm) as f32,
            mm_to_pt(ib.height_mm) as f32,
            None,
            Some(stroke.clone()),
        );
        if let Some(lines) = callout.connector_lines {
            for (x1, y1, x2, y2) in lines {
                draw_line(
                    &mut surface,
                    mm_to_pt(x1) as f32,
                    mm_to_pt(y1) as f32,
                    mm_to_pt(x2) as f32,
                    mm_to_pt(y2) as f32,
                    stroke.clone(),
                );
            }
        }
        if let Some(ref lbl) = callout.label {
            if !lbl.trim().is_empty() {
                let fs = spec.min_font_pt.max(6.0) as f32;
                let lx = mm_to_pt(r.x_mm) as f32;
                let ly = (mm_to_pt(r.y_mm) as f32 - 2.2).max(fs + 1.0);
                draw_label_text_anchored(
                    &mut surface,
                    fonts,
                    lx,
                    ly,
                    fs,
                    lbl,
                    true,
                    rgba,
                    TextAnchor::Start,
                    editable,
                );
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
                let anchor = if layer_group == "source_data_lanes" {
                    TextAnchor::Middle
                } else {
                    TextAnchor::Start
                };
                draw_label_text_anchored(
                    &mut surface,
                    fonts,
                    mm_to_pt(*x_mm) as f32,
                    mm_to_pt(*y_mm) as f32,
                    fs,
                    text,
                    *bold,
                    parse_hex_rgba(color_hex),
                    anchor,
                    editable,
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
                draw_label_text_anchored(
                    &mut surface,
                    fonts,
                    cx,
                    cy,
                    fs,
                    "X",
                    true,
                    rgba,
                    TextAnchor::Middle,
                    editable,
                );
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
            draw_label_text_anchored(
                &mut surface,
                fonts,
                lx,
                ly,
                fs,
                &lbl,
                true,
                [0, 0, 0, 255],
                TextAnchor::Start,
                editable,
            );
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
    for scene in scenes {
        validate_scene(scene)?;
        validate_journal_preflight(scene, options, false)?;
    }
    let fonts = LoadedFonts::resolve(options);
    if options.enforce_journal_preflight
        && scenes.iter().any(|s| {
            s.editable_text || journal_preset_spec(s.journal_preset).requires_editable_vector_text
        })
        && !fonts.has_any()
    {
        return Err(ExportError::PreflightError(
            "editable vector text required by journal preflight, but no TrueType/OpenType font bytes were provided or found".into(),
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
