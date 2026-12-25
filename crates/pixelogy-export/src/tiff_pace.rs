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
    journal_preset_spec, load_default_system_font, parse_hex_rgba, validate_scene, ExportAssets,
    ExportOptions, FigurePanel, FigureSceneIR, InterpolationMode, JournalPresetId,
};
use crate::svg::{export_global_overlay_svg, export_panel_overlay_svg, export_svg_internal};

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

    // D50-adapted Bradford sRGB primaries, D65 display whitepoint, and Bradford chromatic
    // adaptation matrix (`chad`) mapping D65 -> D50 PCS (0.9642, 1.0000, 0.8249).
    let wtpt = make_xyz(0.95045, 1.00000, 1.08905);
    let r_xyz = make_xyz(0.43607, 0.22249, 0.01392);
    let g_xyz = make_xyz(0.38515, 0.71687, 0.09708);
    let b_xyz = make_xyz(0.14307, 0.06061, 0.71410);

    // Chromatic adaptation tag (`chad`, s15Fixed16ArrayType): exact Bradford D65 -> D50 3x3 matrix
    let chad_matrix: [f64; 9] = [
        1.047886, 0.022919, -0.050216, 0.029582, 0.990484, -0.017079, -0.009252, 0.015073, 0.751678,
    ];
    let mut chad = Vec::with_capacity(8 + 36);
    chad.extend_from_slice(b"sf32");
    chad.extend_from_slice(&[0u8; 4]);
    for v in chad_matrix {
        chad.extend_from_slice(&s15f16(v));
    }

    // Exact IEC 61966-2.1 piecewise sRGB TRC (`curv` 1024-entry LUT preserving linear toe c <= 0.04045)
    const TRC_ENTRIES: usize = 1024;
    let mut trc = Vec::with_capacity(12 + 2 * TRC_ENTRIES);
    trc.extend_from_slice(b"curv");
    trc.extend_from_slice(&[0u8; 4]);
    trc.extend_from_slice(&(TRC_ENTRIES as u32).to_be_bytes());
    for i in 0..TRC_ENTRIES {
        let c = (i as f64) / ((TRC_ENTRIES - 1) as f64);
        let lin = if c <= 0.04045 {
            c / 12.92
        } else {
            ((c + 0.055) / 1.055).powf(2.4)
        };
        let y = (lin * 65535.0).round().clamp(0.0, 65535.0) as u16;
        trc.extend_from_slice(&y.to_be_bytes());
    }

    let unique_tags: [(&[u8; 4], Vec<u8>); 8] = [
        (b"desc", desc),
        (b"wtpt", wtpt),
        (b"rXYZ", r_xyz),
        (b"gXYZ", g_xyz),
        (b"bXYZ", b_xyz),
        (b"rTRC", trc),
        (b"cprt", cprt),
        (b"chad", chad),
    ];

    // Tag table has 10 entries (gTRC & bTRC share rTRC payload offset)
    let tag_count: u32 = 10;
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
    let table_entries: [(&[u8; 4], usize); 10] = [
        (b"desc", 0),
        (b"wtpt", 1),
        (b"rXYZ", 2),
        (b"gXYZ", 3),
        (b"bXYZ", 4),
        (b"rTRC", 5),
        (b"gTRC", 5),
        (b"bTRC", 5),
        (b"cprt", 6),
        (b"chad", 7),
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
    let bg = parse_hex_rgba(&scene.background_color_hex);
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
        // Archival 16-bit pipeline (strict painter's-algorithm z-order):
        // 1. Initialize opaque 16-bit canvas with scene background.
        // 2. For each panel in z-order:
        //    a) Composite the panel's attached raster natively in 16-bit.
        //    b) Render and alpha-composite that panel's vector overlays (scale bars, splice
        //       dividers, kDa ticks, or placeholder rect) so earlier panels' overlays NEVER
        //       bleed on top of later overlapping panels' 16-bit rasters!
        // 3. Render and alpha-composite scene-level global vector overlays (annotations,
        //    source-data markers, and panel labels) on top of all panels.
        let mut overlay_pixmap = tiny_skia::Pixmap::new(px_w, px_h).ok_or_else(|| {
            ExportError::RenderError(format!("cannot allocate {}x{} pixmap", px_w, px_h))
        })?;

        let bg_r16 = (bg[0] as u16) * 257;
        let bg_g16 = (bg[1] as u16) * 257;
        let bg_b16 = (bg[2] as u16) * 257;
        let mut rgb16 = vec![0u16; total_px * 3];
        for px in rgb16.chunks_exact_mut(3) {
            px[0] = bg_r16;
            px[1] = bg_g16;
            px[2] = bg_b16;
        }

        for panel in &scene.panels {
            let has_raster =
                composite_native_16bit_panel(scene, panel, assets, px_w, px_h, &mut rgb16);
            let has_panel_vector = !has_raster
                || panel.scale_bar.is_some()
                || !panel.splice_markers.is_empty()
                || !panel.kda_ticks.is_empty();
            if has_panel_vector {
                let panel_svg =
                    export_panel_overlay_svg(scene, panel, assets, use_vector_text_fallback)?;
                render_and_composite_overlay_rgba8_onto_rgb16(
                    &panel_svg,
                    &usvg_opt,
                    &mut overlay_pixmap,
                    px_w,
                    px_h,
                    &mut rgb16,
                )?;
            }
        }

        let global_svg = export_global_overlay_svg(scene, use_vector_text_fallback)?;
        render_and_composite_overlay_rgba8_onto_rgb16(
            &global_svg,
            &usvg_opt,
            &mut overlay_pixmap,
            px_w,
            px_h,
            &mut rgb16,
        )?;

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
        let svg_str = export_svg_internal(scene, assets, options, use_vector_text_fallback, false)?;
        let tree = usvg::Tree::from_str(&svg_str, &usvg_opt)
            .map_err(|e| ExportError::RenderError(format!("usvg parse error: {e}")))?;

        let mut pixmap = tiny_skia::Pixmap::new(px_w, px_h).ok_or_else(|| {
            ExportError::RenderError(format!("cannot allocate {}x{} pixmap", px_w, px_h))
        })?;
        pixmap.fill(tiny_skia::Color::from_rgba8(bg[0], bg[1], bg[2], 255));

        let sx = (px_w as f32) / tree.size().width();
        let sy = (px_h as f32) / tree.size().height();
        resvg::render(
            &tree,
            tiny_skia::Transform::from_scale(sx, sy),
            &mut pixmap.as_mut(),
        );

        let rgba = pixmap.data();
        let mut rgb8 = Vec::with_capacity(total_px * 3);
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

#[inline]
fn lanczos3_kernel(x: f64) -> f64 {
    let ax = x.abs();
    if ax < 1e-12 {
        1.0
    } else if ax >= 3.0 {
        0.0
    } else {
        let px = std::f64::consts::PI * ax;
        let px3 = px / 3.0;
        (px.sin() / px) * (px3.sin() / px3)
    }
}

fn render_and_composite_overlay_rgba8_onto_rgb16(
    svg_overlay: &str,
    usvg_opt: &usvg::Options<'_>,
    overlay_pixmap: &mut tiny_skia::Pixmap,
    px_w: u32,
    px_h: u32,
    rgb16: &mut [u16],
) -> ExportResult<()> {
    let tree = usvg::Tree::from_str(svg_overlay, usvg_opt)
        .map_err(|e| ExportError::RenderError(format!("usvg parse error: {e}")))?;
    overlay_pixmap.fill(tiny_skia::Color::TRANSPARENT);
    let sx = (px_w as f32) / tree.size().width();
    let sy = (px_h as f32) / tree.size().height();
    resvg::render(
        &tree,
        tiny_skia::Transform::from_scale(sx, sy),
        &mut overlay_pixmap.as_mut(),
    );
    let overlay_rgba = overlay_pixmap.data();
    for (i, chunk) in overlay_rgba.chunks_exact(4).enumerate() {
        let a = chunk[3] as u32;
        if a == 0 {
            continue;
        }
        let d_idx = i * 3;
        if a == 255 {
            rgb16[d_idx] = (chunk[0] as u16) * 257;
            rgb16[d_idx + 1] = (chunk[1] as u16) * 257;
            rgb16[d_idx + 2] = (chunk[2] as u16) * 257;
        } else {
            let inv_a = 255 - a;
            for c in 0..3 {
                let src16 = (chunk[c] as u32) * 257;
                let dst16 = rgb16[d_idx + c] as u32;
                let blended = src16 + (dst16 * inv_a + 127) / 255;
                rgb16[d_idx + c] = blended.min(65535) as u16;
            }
        }
    }
    Ok(())
}

/// Composite a single panel's attached raster onto the 16-bit canvas at native 16-bit fidelity
/// (honoring `source_crop_px` and `Nearest` / `Bilinear` / `Lanczos3`). Returns `true` if a
/// raster asset was resolved and composited for this panel.
fn composite_native_16bit_panel(
    scene: &FigureSceneIR,
    panel: &FigurePanel,
    assets: &ExportAssets,
    px_w: u32,
    px_h: u32,
    rgb16: &mut [u16],
) -> bool {
    let Some(raster) = assets.resolve_for_panel(panel) else {
        return false;
    };
    let (sw, sh, src16) = raster.to_rgb16();
    if sw == 0 || sh == 0 {
        return true;
    }
    let b = panel.bounds_mm;
    // Compute unclamped panel pixel extent so partially off-canvas panels clip cleanly without squishing
    let fx0 = (b.x_mm / scene.width_mm) * (px_w as f64);
    let fy0 = (b.y_mm / scene.height_mm) * (px_h as f64);
    let fw = (b.width_mm / scene.width_mm) * (px_w as f64);
    let fh = (b.height_mm / scene.height_mm) * (px_h as f64);
    if fw <= 0.0 || fh <= 0.0 {
        return true;
    }
    let x0_i = fx0.round() as isize;
    let y0_i = fy0.round() as isize;
    let x1_i = (fx0 + fw).round() as isize;
    let y1_i = (fy0 + fh).round() as isize;
    if x1_i <= 0 || y1_i <= 0 || x0_i >= (px_w as isize) || y0_i >= (px_h as isize) {
        return true;
    }
    let cx0 = x0_i.clamp(0, px_w as isize) as u32;
    let cy0 = y0_i.clamp(0, px_h as isize) as u32;
    let cx1 = x1_i.clamp(0, px_w as isize) as u32;
    let cy1 = y1_i.clamp(0, px_h as isize) as u32;
    if cx0 >= cx1 || cy0 >= cy1 {
        return true;
    }
    let sw_u = sw as usize;
    let sh_u = sh as usize;
    match panel.interpolation {
        InterpolationMode::Nearest => {
            for py in cy0..cy1 {
                let v_norm = (((py as f64) + 0.5) - fy0) / fh;
                let sy =
                    ((v_norm * (sh as f64)).floor() as isize).clamp(0, (sh - 1) as isize) as usize;
                let dst_row = (py * px_w) as usize;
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
            }
        }
        InterpolationMode::Bilinear => {
            for py in cy0..cy1 {
                let v_norm = (((py as f64) + 0.5) - fy0) / fh;
                let fy = (v_norm * (sh as f64) - 0.5).clamp(0.0, (sh - 1) as f64);
                let y0 = (fy.floor() as usize).min(sh_u - 1);
                let y1 = (y0 + 1).min(sh_u - 1);
                let wy = fy - (y0 as f64);
                let wy0 = 1.0 - wy;
                let dst_row = (py * px_w) as usize;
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
        InterpolationMode::Lanczos3 => {
            for py in cy0..cy1 {
                let v_norm = (((py as f64) + 0.5) - fy0) / fh;
                let fy = (v_norm * (sh as f64) - 0.5).clamp(0.0, (sh - 1) as f64);
                let iy_min = (fy.floor() as isize - 2).max(0);
                let iy_max = (fy.floor() as isize + 3).min((sh - 1) as isize);
                let dst_row = (py * px_w) as usize;
                for px in cx0..cx1 {
                    let u_norm = (((px as f64) + 0.5) - fx0) / fw;
                    let fx = (u_norm * (sw as f64) - 0.5).clamp(0.0, (sw - 1) as f64);
                    let ix_min = (fx.floor() as isize - 2).max(0);
                    let ix_max = (fx.floor() as isize + 3).min((sw - 1) as isize);
                    let mut acc = [0.0_f64; 3];
                    let mut wsum = 0.0_f64;
                    for sy in iy_min..=iy_max {
                        let wy = lanczos3_kernel(fy - (sy as f64));
                        let row_off = (sy as usize) * sw_u;
                        for sx in ix_min..=ix_max {
                            let w = wy * lanczos3_kernel(fx - (sx as f64));
                            let s_idx = (row_off + (sx as usize)) * 3;
                            acc[0] += (src16[s_idx] as f64) * w;
                            acc[1] += (src16[s_idx + 1] as f64) * w;
                            acc[2] += (src16[s_idx + 2] as f64) * w;
                            wsum += w;
                        }
                    }
                    let d_idx = (dst_row + (px as usize)) * 3;
                    if wsum.abs() > 1e-12 {
                        for c in 0..3 {
                            rgb16[d_idx + c] = (acc[c] / wsum).round().clamp(0.0, 65535.0) as u16;
                        }
                    }
                }
            }
        }
    }
    true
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
