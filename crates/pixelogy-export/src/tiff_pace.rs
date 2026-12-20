//! PLOS-PACE Compliant 300/600 DPI Flattened 8-Bit & 16-Bit LZW TIFF Exporter.
//!
//! Guarantees:
//! - Strictly flattened single layer with ZERO alpha channels (`RGB8` or `RGB16`, `SamplesPerPixel = 3`,
//!   zero `ExtraSamples`)
//! - Lossless `Compression = 5` (LZW) + `Predictor = 2` (Horizontal differencing)
//! - Exact `XResolution` / `YResolution` = `dpi / 1` and `ResolutionUnit = 2` (Inch)
//! - Standard embedded IEC 61966-2.1 sRGB ICC v2 profile in TIFF tag `34675` (`IccProfile`)
//! - Vector anti-aliased rendering via pure-Rust `resvg` + `tiny-skia`

use std::borrow::Cow;
use std::io::Cursor;

use resvg::{tiny_skia, usvg};
use tiff::encoder::colortype::{RGB16, RGB8};
use tiff::encoder::{Compression, Predictor, Rational, TiffEncoder, TiffValue};
use tiff::tags::{ResolutionUnit, Tag, Type};

use crate::error::{ExportError, ExportResult};
use crate::scene::{
    journal_preset_spec, load_default_system_font, parse_hex_rgba, pt_to_mm, validate_scene,
    ExportAssets, ExportOptions, FigureAnnotation, FigureSceneIR, JournalPresetId, RectMm,
};
use crate::svg::export_svg_internal;

/// Wrapper emitting TIFF `Type::UNDEFINED` (type 7) as mandated by the ICC.1 / TIFF spec
/// for tag `34675` (`ICCProfile`), rather than `Type::BYTE` (type 1).
struct UndefinedBytes<'a>(&'a [u8]);

impl TiffValue for UndefinedBytes<'_> {
    const BYTE_LEN: u8 = 1;
    const FIELD_TYPE: Type = Type::UNDEFINED;

    fn count(&self) -> usize {
        self.0.len()
    }

    fn data(&self) -> Cow<'_, [u8]> {
        Cow::Borrowed(self.0)
    }
}

/// Build a valid, clean-room public-domain (CC0) minimal IEC 61966-2.1 sRGB ICC v2.1 profile
/// (header + 9 standard tags: `desc`, `wtpt`, `rXYZ`, `gXYZ`, `bXYZ`, `rTRC`, `gTRC`, `bTRC`, `cprt`)
/// for TIFF tag `34675` (`ICCProfile`).
pub fn build_srgb_icc_profile() -> Vec<u8> {
    // Helper for s15Fixed16Number big-endian encoding
    let s15f16 = |val: f64| -> [u8; 4] {
        (val * 65536.0)
            .round()
            .clamp(-2_147_483_648.0, 2_147_483_647.0)
            .to_string()
            .parse::<i32>()
            .unwrap_or(0)
            .to_be_bytes()
    };
    let make_xyz = |x: f64, y: f64, z: f64| -> Vec<u8> {
        let mut v = Vec::with_capacity(20);
        v.extend_from_slice(b"XYZ ");
        v.extend_from_slice(&[0u8; 4]);
        v.extend_from_slice(&s15f16(x));
        v.extend_from_slice(&s15f16(y));
        v.extend_from_slice(&s15f16(z));
        v
    };

    // Standard ICC `desc` tag: "sRGB IEC61966-2.1"
    let desc_str = b"sRGB IEC61966-2.1\0";
    let mut desc = Vec::new();
    desc.extend_from_slice(b"desc");
    desc.extend_from_slice(&[0u8; 4]);
    desc.extend_from_slice(&(desc_str.len() as u32).to_be_bytes());
    desc.extend_from_slice(desc_str);
    desc.extend_from_slice(&[0u8; 4]); // Unicode lang
    desc.extend_from_slice(&[0u8; 4]); // Unicode count
    desc.extend_from_slice(&[0u8; 2]); // ScriptCode code
    desc.push(0u8); // ScriptCode count
    desc.extend_from_slice(&[0u8; 67]); // ScriptCode 67-byte string

    // Copyright tag (`text`): "CC0 Public Domain sRGB"
    let cprt_str = b"CC0 Public Domain sRGB IEC61966-2.1\0";
    let mut cprt = Vec::new();
    cprt.extend_from_slice(b"text");
    cprt.extend_from_slice(&[0u8; 4]);
    cprt.extend_from_slice(cprt_str);

    // D50-adapted Bradford sRGB primaries & D50 illuminant whitepoint (exact ICC sRGB v2 values)
    let wtpt = make_xyz(0.95045, 1.00000, 1.08905);
    let r_xyz = make_xyz(0.43607, 0.22249, 0.01392);
    let g_xyz = make_xyz(0.38515, 0.71687, 0.09708);
    let b_xyz = make_xyz(0.14307, 0.06061, 0.71410);

    // Curve tag (`curv`) with u8Fixed8 gamma 2.2 (single entry = 0x0233 = 563 / 256 ~ 2.1992)
    let mut trc = Vec::with_capacity(14);
    trc.extend_from_slice(b"curv");
    trc.extend_from_slice(&[0u8; 4]);
    trc.extend_from_slice(&1u32.to_be_bytes());
    trc.extend_from_slice(&0x0233u16.to_be_bytes());

    let unique_tags: [(&[u8; 4], Vec<u8>); 7] = [
        (b"desc", desc),
        (b"wtpt", wtpt),
        (b"rXYZ", r_xyz),
        (b"gXYZ", g_xyz),
        (b"bXYZ", b_xyz),
        (b"rTRC", trc),
        (b"cprt", cprt),
    ];

    // Tag table has 9 entries (gTRC & bTRC share rTRC payload offset)
    let tag_count: u32 = 9;
    let table_size = 4 + (tag_count as usize) * 12;
    let mut cur_offset = 128 + table_size;

    let mut offsets: Vec<(usize, usize)> = Vec::new();
    let mut payload = Vec::new();
    for (_, data) in &unique_tags {
        let off = cur_offset;
        let len = data.len();
        payload.extend_from_slice(data);
        let pad = (4 - (len % 4)) % 4;
        payload.extend(std::iter::repeat_n(0u8, pad));
        cur_offset += len + pad;
        offsets.push((off, len));
    }

    let total_size = cur_offset as u32;
    let mut profile = Vec::with_capacity(total_size as usize);

    // 128-byte ICC v2.1.0 header
    profile.extend_from_slice(&total_size.to_be_bytes()); // 0..4 Profile size
    profile.extend_from_slice(&[0u8; 4]); // 4..8 Preferred CMM
    profile.extend_from_slice(&[0x02, 0x10, 0x00, 0x00]); // 8..12 Version 2.1.0
    profile.extend_from_slice(b"mntr"); // 12..16 Device class: Display
    profile.extend_from_slice(b"RGB "); // 16..20 Color space: RGB
    profile.extend_from_slice(b"XYZ "); // 20..24 PCS: XYZ
    profile.extend_from_slice(&[0u8; 12]); // 24..36 Date/time (deterministic zero)
    profile.extend_from_slice(b"acsp"); // 36..40 Signature
    profile.extend_from_slice(&[0u8; 4]); // 40..44 Primary platform
    profile.extend_from_slice(&[0u8; 4]); // 44..48 Flags
    profile.extend_from_slice(&[0u8; 4]); // 48..52 Device manufacturer
    profile.extend_from_slice(&[0u8; 4]); // 52..56 Device model
    profile.extend_from_slice(&[0u8; 8]); // 56..64 Device attributes
    profile.extend_from_slice(&[0u8; 4]); // 64..68 Rendering intent: Perceptual
                                          // 68..80 PCS illuminant D50 (0.9642, 1.0000, 0.8249)
    profile.extend_from_slice(&s15f16(0.9642));
    profile.extend_from_slice(&s15f16(1.0000));
    profile.extend_from_slice(&s15f16(0.8249));
    profile.extend_from_slice(b"PXLG"); // 80..84 Creator
    profile.extend_from_slice(&[0u8; 44]); // 84..128 Profile ID + Reserved
    debug_assert_eq!(profile.len(), 128);

    // Tag table
    profile.extend_from_slice(&tag_count.to_be_bytes());
    let table_entries: [(&[u8; 4], usize); 9] = [
        (b"desc", 0),
        (b"wtpt", 1),
        (b"rXYZ", 2),
        (b"gXYZ", 3),
        (b"bXYZ", 4),
        (b"rTRC", 5),
        (b"gTRC", 5),
        (b"bTRC", 5),
        (b"cprt", 6),
    ];
    for (sig, idx) in table_entries {
        let (off, len) = offsets[idx];
        profile.extend_from_slice(sig);
        profile.extend_from_slice(&(off as u32).to_be_bytes());
        profile.extend_from_slice(&(len as u32).to_be_bytes());
    }
    profile.extend_from_slice(&payload);
    profile
}

/// Rasterize the scene SVG at exact physical `dpi` using `resvg` + `tiny-skia` and encode a
/// PLOS-PACE compliant flattened single-layer LZW TIFF (`Compression=LZW`, `Predictor=2`,
/// `XResolution`/`YResolution = dpi/1`, `ResolutionUnit=Inch`, embedded sRGB ICC profile
/// tag `34675`, zero alpha channels).
pub fn export_lzw_tiff(
    scene: &FigureSceneIR,
    assets: &ExportAssets,
    options: &ExportOptions,
) -> ExportResult<Vec<u8>> {
    validate_scene(scene)?;
    let spec = journal_preset_spec(scene.journal_preset);
    let dpi = options.dpi_override.unwrap_or(scene.target_dpi);

    if dpi < 72 {
        return Err(ExportError::PreflightError(format!(
            "DPI {} is unrealistically low",
            dpi
        )));
    }
    if options.enforce_journal_preflight {
        if dpi < spec.min_dpi {
            return Err(ExportError::PreflightError(format!(
                "{} requires >= {} DPI (got {})",
                spec.display_name, spec.min_dpi, dpi
            )));
        }
        if let Some(max_d) = spec.max_dpi {
            if dpi > max_d {
                return Err(ExportError::PreflightError(format!(
                    "{} requires <= {} DPI (got {})",
                    spec.display_name, max_d, dpi
                )));
            }
        }
        if scene.journal_preset == JournalPresetId::Plos && options.bit_depth_16 {
            return Err(ExportError::PreflightError(
                "PLOS PACE main figures require 8-bit RGB flattened LZW TIFF".into(),
            ));
        }
    }

    // Configure usvg with explicit fonts (works identically on native and wasm32 without fontconfig).
    // If no font data is available (e.g., bare wasm32 or fontless container), render vector-stroke
    // fallback glyphs in the SVG fed to resvg so labels/ticks/annotations are never silently dropped.
    let mut usvg_opt = usvg::Options::default();
    if let Some(reg) = options.regular_font_bytes.as_ref() {
        if !reg.is_empty() {
            usvg_opt.fontdb_mut().load_font_data(reg.clone());
        }
    } else if let Some(sys_reg) = load_default_system_font(false) {
        usvg_opt.fontdb_mut().load_font_data(sys_reg);
    }
    if let Some(bold) = options.bold_font_bytes.as_ref() {
        if !bold.is_empty() {
            usvg_opt.fontdb_mut().load_font_data(bold.clone());
        }
    } else if let Some(sys_bold) = load_default_system_font(true) {
        usvg_opt.fontdb_mut().load_font_data(sys_bold);
    }
    usvg_opt.font_family = spec.primary_font.to_string();

    // Enforce OOM pixel cap regardless of enforce_journal_preflight BEFORE rendering/allocating.
    const MAX_TIFF_RASTER_PIXELS: usize = 64_000_000;
    let px_w_f = ((scene.width_mm / 25.4) * (dpi as f64)).round();
    let px_h_f = ((scene.height_mm / 25.4) * (dpi as f64)).round();
    if !px_w_f.is_finite()
        || !px_h_f.is_finite()
        || px_w_f > (u32::MAX as f64)
        || px_h_f > (u32::MAX as f64)
    {
        return Err(ExportError::RenderError(format!(
            "computed raster dimensions ({px_w_f}x{px_h_f}) exceed maximum {MAX_TIFF_RASTER_PIXELS} pixels"
        )));
    }
    let px_w = px_w_f.max(1.0) as u32;
    let px_h = px_h_f.max(1.0) as u32;
    let total_px = (px_w as usize).checked_mul(px_h as usize).ok_or_else(|| {
        ExportError::RenderError(format!("raster pixel count overflow for {px_w}x{px_h}"))
    })?;
    if total_px > MAX_TIFF_RASTER_PIXELS {
        return Err(ExportError::RenderError(format!(
            "raster dimensions {px_w}x{px_h} ({total_px} px) exceed maximum {MAX_TIFF_RASTER_PIXELS} px"
        )));
    }

    let use_vector_text_fallback = usvg_opt.fontdb.is_empty();
    let svg_str = export_svg_internal(scene, assets, options, use_vector_text_fallback)?;

    let tree = usvg::Tree::from_str(&svg_str, &usvg_opt)
        .map_err(|e| ExportError::RenderError(format!("usvg parse error: {e}")))?;

    let mut pixmap = tiny_skia::Pixmap::new(px_w, px_h).ok_or_else(|| {
        ExportError::RenderError(format!("cannot allocate {}x{} pixmap", px_w, px_h))
    })?;

    let bg = parse_hex_rgba(&scene.background_color_hex);
    pixmap.fill(tiny_skia::Color::from_rgba8(bg[0], bg[1], bg[2], 255));

    let sx = (px_w as f32) / tree.size().width();
    let sy = (px_h as f32) / tree.size().height();
    resvg::render(
        &tree,
        tiny_skia::Transform::from_scale(sx, sy),
        &mut pixmap.as_mut(),
    );

    // Flatten premultiplied RGBA onto opaque background into strictly 3-channel no-alpha RGB!
    let rgba = pixmap.data();
    let icc = build_srgb_icc_profile();
    let desc = format!(
        "Pixelogy Publication Figure | id={} | preset={:?} | dpi={} | lossless=LZW+Predictor2 | alpha=none",
        scene.figure_id, scene.journal_preset, dpi
    );

    let mut out_bytes = Vec::new();
    let mut encoder = TiffEncoder::new(Cursor::new(&mut out_bytes))
        .map_err(|e| ExportError::TiffError(e.to_string()))?
        .with_compression(Compression::Lzw)
        .with_predictor(Predictor::Horizontal);

    if options.bit_depth_16 {
        let mut rgb16 = Vec::with_capacity((px_w as usize) * (px_h as usize) * 3);
        for chunk in rgba.chunks_exact(4) {
            let (r, g, b) = flatten_premul_rgb8(chunk, bg);
            rgb16.push((r as u16) * 257);
            rgb16.push((g as u16) * 257);
            rgb16.push((b as u16) * 257);
        }
        // Preserve native 16-bit panel data inside panel rectangles when 16-bit buffers are attached
        composite_native_16bit_panels(scene, assets, px_w, px_h, &mut rgb16);

        let mut img = encoder
            .new_image::<RGB16>(px_w, px_h)
            .map_err(|e| ExportError::TiffError(e.to_string()))?;
        img.resolution(ResolutionUnit::Inch, Rational { n: dpi, d: 1 });
        img.encoder()
            .write_tag(
                Tag::Software,
                concat!("Pixelogy v", env!("CARGO_PKG_VERSION")),
            )
            .map_err(|e| ExportError::TiffError(e.to_string()))?;
        img.encoder()
            .write_tag(Tag::ImageDescription, desc.as_str())
            .map_err(|e| ExportError::TiffError(e.to_string()))?;
        img.encoder()
            .write_tag(Tag::IccProfile, UndefinedBytes(icc.as_slice()))
            .map_err(|e| ExportError::TiffError(e.to_string()))?;
        img.write_data(&rgb16)
            .map_err(|e| ExportError::TiffError(e.to_string()))?;
    } else {
        let mut rgb8 = Vec::with_capacity((px_w as usize) * (px_h as usize) * 3);
        for chunk in rgba.chunks_exact(4) {
            let (r, g, b) = flatten_premul_rgb8(chunk, bg);
            rgb8.push(r);
            rgb8.push(g);
            rgb8.push(b);
        }

        let mut img = encoder
            .new_image::<RGB8>(px_w, px_h)
            .map_err(|e| ExportError::TiffError(e.to_string()))?;
        img.resolution(ResolutionUnit::Inch, Rational { n: dpi, d: 1 });
        img.encoder()
            .write_tag(
                Tag::Software,
                concat!("Pixelogy v", env!("CARGO_PKG_VERSION")),
            )
            .map_err(|e| ExportError::TiffError(e.to_string()))?;
        img.encoder()
            .write_tag(Tag::ImageDescription, desc.as_str())
            .map_err(|e| ExportError::TiffError(e.to_string()))?;
        img.encoder()
            .write_tag(Tag::IccProfile, UndefinedBytes(icc.as_slice()))
            .map_err(|e| ExportError::TiffError(e.to_string()))?;
        img.write_data(&rgb8)
            .map_err(|e| ExportError::TiffError(e.to_string()))?;
    }

    Ok(out_bytes)
}

#[inline]
fn flatten_premul_rgb8(premul: &[u8], bg: [u8; 4]) -> (u8, u8, u8) {
    let a = premul[3] as u16;
    if a == 255 {
        return (premul[0], premul[1], premul[2]);
    }
    let inv_a = 255 - a;
    let r = (premul[0] as u16 + (bg[0] as u16 * inv_a) / 255).min(255) as u8;
    let g = (premul[1] as u16 + (bg[1] as u16 * inv_a) / 255).min(255) as u8;
    let b = (premul[2] as u16 + (bg[2] as u16 * inv_a) / 255).min(255) as u8;
    (r, g, b)
}

fn rects_intersect(a: RectMm, b: RectMm) -> bool {
    a.x_mm < b.x_mm + b.width_mm
        && a.x_mm + a.width_mm > b.x_mm
        && a.y_mm < b.y_mm + b.height_mm
        && a.y_mm + a.height_mm > b.y_mm
}

fn annotation_bounds_mm(ann: &FigureAnnotation) -> RectMm {
    match ann {
        FigureAnnotation::Text {
            x_mm,
            y_mm,
            text,
            font_pt,
            layer_group,
            ..
        } => {
            let h = pt_to_mm(*font_pt).max(1.0);
            let w = (text.chars().count().max(1) as f64) * h * 0.7;
            let x_left = if layer_group == "source_data_lanes" {
                *x_mm - 0.5 * w - 0.5
            } else {
                *x_mm - 0.5
            };
            RectMm {
                x_mm: x_left,
                y_mm: *y_mm - h - 0.5,
                width_mm: w + 1.0,
                height_mm: h * 1.4 + 1.0,
            }
        }
        FigureAnnotation::Line {
            x1_mm,
            y1_mm,
            x2_mm,
            y2_mm,
            stroke_pt,
            arrow_head,
            ..
        } => {
            let pad = pt_to_mm(*stroke_pt).max(0.5) + if *arrow_head { 2.5 } else { 0.5 };
            let min_x = x1_mm.min(*x2_mm) - pad;
            let min_y = y1_mm.min(*y2_mm) - pad;
            let max_x = x1_mm.max(*x2_mm) + pad;
            let max_y = y1_mm.max(*y2_mm) + pad;
            RectMm {
                x_mm: min_x,
                y_mm: min_y,
                width_mm: (max_x - min_x).max(0.5),
                height_mm: (max_y - min_y).max(0.5),
            }
        }
        FigureAnnotation::Rect {
            bounds_mm,
            stroke_pt,
            ..
        } => {
            let pad = pt_to_mm(*stroke_pt).max(0.5);
            RectMm {
                x_mm: bounds_mm.x_mm - pad,
                y_mm: bounds_mm.y_mm - pad,
                width_mm: bounds_mm.width_mm + 2.0 * pad,
                height_mm: bounds_mm.height_mm + 2.0 * pad,
            }
        }
        FigureAnnotation::ExcludedLaneX {
            x_mm,
            y_mm,
            font_pt,
            ..
        } => {
            let h = pt_to_mm(*font_pt).max(1.0);
            RectMm {
                x_mm: *x_mm - h,
                y_mm: *y_mm - h * 1.2,
                width_mm: h * 2.0,
                height_mm: h * 1.6,
            }
        }
    }
}

/// When exporting archival 16-bit LZW TIFFs with native 16-bit panel rasters and no
/// overlapping annotations, later panels, splice markers, or scale bars inside the panel,
/// preserve full 16-bit precision using unclamped source mapping for off-canvas clipping.
fn composite_native_16bit_panels(
    scene: &FigureSceneIR,
    assets: &ExportAssets,
    px_w: u32,
    px_h: u32,
    rgb16: &mut [u16],
) {
    let spec = journal_preset_spec(scene.journal_preset);
    let has_explicit_panel_labels = scene.annotations.iter().any(|ann| {
        matches!(
            ann,
            FigureAnnotation::Text { layer_group, .. } if layer_group == "panel_labels"
        )
    });

    // Collect bounding boxes of auto-emitted panel labels and every panel's kDa ticks
    // so native 16-bit panel compositing never erases vector overlays rendered on top.
    let mut overlay_boxes: Vec<RectMm> = Vec::new();
    if !has_explicit_panel_labels {
        let lbl_h = pt_to_mm(spec.panel_label_pt).max(1.0);
        for (idx, p) in scene.panels.iter().enumerate() {
            let lbl_len = if p.label.is_empty() {
                crate::scene::format_panel_label(idx, scene.journal_preset)
                    .chars()
                    .count()
            } else {
                p.label.chars().count()
            }
            .max(1);
            let lx = (p.bounds_mm.x_mm - 3.5).max(0.5);
            let ly = (p.bounds_mm.y_mm + 2.5).max(2.0);
            let lbl_w = (lbl_len as f64) * lbl_h * 0.7;
            overlay_boxes.push(RectMm {
                x_mm: lx - 0.5,
                y_mm: ly - lbl_h - 0.5,
                width_mm: lbl_w + 1.0,
                height_mm: lbl_h * 1.4 + 1.0,
            });
        }
    }
    let tick_font_mm = pt_to_mm(spec.min_font_pt.clamp(6.0, 8.0));
    for p in &scene.panels {
        let pb = p.bounds_mm;
        for tick in &p.kda_ticks {
            let ty = pb.y_mm + tick.y_offset_mm;
            let val_str = if (tick.value - tick.value.round()).abs() < 1e-6 {
                format!("{} {}", tick.value.round() as i64, tick.unit.as_str())
            } else {
                format!("{:.1} {}", tick.value, tick.unit.as_str())
            };
            let text_w = (val_str.chars().count().max(1) as f64) * tick_font_mm * 0.7;
            let x_left = pb.x_mm - 2.0 - text_w - 0.5;
            let x_right = pb.x_mm + 0.5;
            overlay_boxes.push(RectMm {
                x_mm: x_left,
                y_mm: ty - tick_font_mm * 0.9 - 0.5,
                width_mm: (x_right - x_left).max(1.0),
                height_mm: tick_font_mm * 1.8 + 1.0,
            });
        }
    }

    for (panel_idx, panel) in scene.panels.iter().enumerate() {
        if !panel.splice_markers.is_empty() || panel.scale_bar.is_some() {
            continue;
        }
        let b = panel.bounds_mm;
        // Skip overwriting if any annotation, auto-label, kDa tick, or subsequent panel intersects this panel
        if scene
            .annotations
            .iter()
            .any(|ann| rects_intersect(b, annotation_bounds_mm(ann)))
            || overlay_boxes.iter().any(|&ob| rects_intersect(b, ob))
            || scene.panels[(panel_idx + 1)..]
                .iter()
                .any(|later| rects_intersect(b, later.bounds_mm))
        {
            continue;
        }
        let Some(raster) = assets.resolve_for_panel(panel) else {
            continue;
        };
        if !matches!(
            raster,
            crate::scene::PanelRasterBuffer::Rgb16 { .. }
                | crate::scene::PanelRasterBuffer::Gray16 { .. }
        ) {
            continue;
        }
        let (sw, sh, src16) = raster.to_rgb16();
        if sw == 0 || sh == 0 {
            continue;
        }
        // Compute unclamped panel pixel extent so partially off-canvas panels clip cleanly without squishing
        let fx0 = (b.x_mm / scene.width_mm) * (px_w as f64);
        let fy0 = (b.y_mm / scene.height_mm) * (px_h as f64);
        let fw = (b.width_mm / scene.width_mm) * (px_w as f64);
        let fh = (b.height_mm / scene.height_mm) * (px_h as f64);
        if fw <= 0.0 || fh <= 0.0 {
            continue;
        }
        let x0_i = fx0.round() as isize;
        let y0_i = fy0.round() as isize;
        let x1_i = (fx0 + fw).round() as isize;
        let y1_i = (fy0 + fh).round() as isize;
        if x1_i <= 0 || y1_i <= 0 || x0_i >= (px_w as isize) || y0_i >= (px_h as isize) {
            continue;
        }
        let cx0 = x0_i.clamp(0, px_w as isize) as u32;
        let cy0 = y0_i.clamp(0, px_h as isize) as u32;
        let cx1 = x1_i.clamp(0, px_w as isize) as u32;
        let cy1 = y1_i.clamp(0, px_h as isize) as u32;
        if cx0 >= cx1 || cy0 >= cy1 {
            continue;
        }
        let use_bilinear = panel.interpolation != crate::scene::InterpolationMode::Nearest;
        let sw_u = sw as usize;
        let sh_u = sh as usize;
        for py in cy0..cy1 {
            let v_norm = (((py as f64) + 0.5) - fy0) / fh;
            let dst_row = (py * px_w) as usize;
            if !use_bilinear {
                let sy =
                    ((v_norm * (sh as f64)).floor() as isize).clamp(0, (sh - 1) as isize) as usize;
                for px in cx0..cx1 {
                    let u_norm = (((px as f64) + 0.5) - fx0) / fw;
                    let sx = ((u_norm * (sw as f64)).floor() as isize).clamp(0, (sw - 1) as isize)
                        as usize;
                    let s_idx = (sy * sw_u + sx) * 3;
                    let d_idx = (dst_row + (px as usize)) * 3;
                    rgb16[d_idx] = src16[s_idx];
                    rgb16[d_idx + 1] = src16[s_idx + 1];
                    rgb16[d_idx + 2] = src16[s_idx + 2];
                }
            } else {
                let fy = (v_norm * (sh as f64) - 0.5).clamp(0.0, (sh - 1) as f64);
                let y0 = (fy.floor() as usize).min(sh_u - 1);
                let y1 = (y0 + 1).min(sh_u - 1);
                let wy = fy - (y0 as f64);
                let wy0 = 1.0 - wy;
                for px in cx0..cx1 {
                    let u_norm = (((px as f64) + 0.5) - fx0) / fw;
                    let fx = (u_norm * (sw as f64) - 0.5).clamp(0.0, (sw - 1) as f64);
                    let x0 = (fx.floor() as usize).min(sw_u - 1);
                    let x1 = (x0 + 1).min(sw_u - 1);
                    let wx = fx - (x0 as f64);
                    let wx0 = 1.0 - wx;
                    let i00 = (y0 * sw_u + x0) * 3;
                    let i10 = (y0 * sw_u + x1) * 3;
                    let i01 = (y1 * sw_u + x0) * 3;
                    let i11 = (y1 * sw_u + x1) * 3;
                    let d_idx = (dst_row + (px as usize)) * 3;
                    for c in 0..3 {
                        let top = (src16[i00 + c] as f64) * wx0 + (src16[i10 + c] as f64) * wx;
                        let bot = (src16[i01 + c] as f64) * wx0 + (src16[i11 + c] as f64) * wx;
                        rgb16[d_idx + c] =
                            (top * wy0 + bot * wy).round().clamp(0.0, 65535.0) as u16;
                    }
                }
            }
        }
    }
}

/// Convenience wrapper for PLOS-PACE compliant 8-bit flattened LZW TIFF export (`300..=600` DPI).
pub fn export_tiff_pace_8bit(
    scene: &FigureSceneIR,
    assets: &ExportAssets,
    dpi: u32,
) -> ExportResult<Vec<u8>> {
    export_lzw_tiff(
        scene,
        assets,
        &ExportOptions {
            dpi_override: Some(dpi),
            bit_depth_16: false,
            enforce_journal_preflight: true,
            ..ExportOptions::default()
        },
    )
}

/// Convenience wrapper for archival 16-bit flattened LZW TIFF export.
pub fn export_tiff_archival_16bit(
    scene: &FigureSceneIR,
    assets: &ExportAssets,
    dpi: u32,
) -> ExportResult<Vec<u8>> {
    export_lzw_tiff(
        scene,
        assets,
        &ExportOptions {
            dpi_override: Some(dpi),
            bit_depth_16: true,
            enforce_journal_preflight: false,
            ..ExportOptions::default()
        },
    )
}
