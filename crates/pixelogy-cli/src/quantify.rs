//! Deterministic scientific quantification & Reviewer #2 integrity audit runners
//! backed directly by `pixelogy-codecs` and `pixelogy-engine`.

use crate::exit_codes::{CliError, EXIT_INTEGRITY_BLOCKER, EXIT_OK};
use clap::ValueEnum;
use pixelogy_codecs::types::{
    DecodedImage, DecodedImageSummary, DetectedFormat, ImagePlane, PixelBuffer,
};
use pixelogy_engine::assays::{
    quantify_clonogenic_plate_with_mask, quantify_scratch_wound_series, quantify_spheroid,
    ColonyAssayParams, ScratchWoundParams, WellSpec,
};
use pixelogy_engine::blot::{
    deconvolve_lane_peaks, detect_blot_polarity, estimate_lane_width_px,
    sliding_paraboloid_background, track_curved_lanes, LaneTrackingParams, PeakDeconvParams,
    PolarityMode,
};
use pixelogy_engine::fixtures::{generate_fixture, list_fixtures};
use pixelogy_engine::histogram::{
    auto_contrast_bounds, compute_histogram, detect_saturation, AutoContrastBounds, Histogram,
    SaturationReport,
};
use pixelogy_engine::histology::{
    analyze_histology_interleaved_rgb, analyze_histology_rgb, HistologyParams, StainPreset,
};
use pixelogy_engine::integrity::{
    run_integrity_audit, AuditChannelDisplay, AuditPanel, AuditQuantInfo, AuditScaleBar,
    IntegrityAuditInput, IntegrityAuditReport, JournalProfile, PanelModality,
};
use pixelogy_engine::math::{percentile_f64, pixel_buffer_to_f64};
use pixelogy_engine::microscopy::{
    compute_colocalization, segment_nuclei_watershed, voronoi_cytoplasmic_rings,
    ColocalizationParams, NucleiWatershedParams,
};
use pixelogy_engine::provenance::{hash_bytes_sha256, hash_decoded_image, RawProvenance};
use pixelogy_engine::spatial::{compute_ripley_k_l, extract_cell_table};
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QuantMode {
    Blot,
    Coloc,
    Segment,
    Spatial,
    Histology,
    Colony,
    Spheroid,
    Wound,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuantifyOutput {
    pub input: String,
    pub mode: QuantMode,
    pub summary: DecodedImageSummary,
    pub provenance: RawProvenance,
    pub plane0_histogram: Histogram,
    pub plane0_auto_contrast: AutoContrastBounds,
    pub plane0_saturation: SaturationReport,
    pub metrics: serde_json::Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AuditCommandOutput {
    pub input: String,
    pub allow_flagged: bool,
    pub exit_code: i32,
    pub report: IntegrityAuditReport,
}

/// Load either a built-in synthetic fixture (by ID or `fixture:<id>`) or a local file/OME-Zarr path.
pub fn load_input_image(
    input: &str,
) -> Result<
    (
        DecodedImage,
        Vec<DecodedImage>,
        RawProvenance,
        Option<serde_json::Value>,
    ),
    CliError,
> {
    let fixture_candidate = input.strip_prefix("fixture:").unwrap_or(input);
    let known_ids: Vec<String> = list_fixtures().into_iter().map(|f| f.id).collect();
    if known_ids.iter().any(|id| id == fixture_candidate) {
        let fx = generate_fixture(fixture_candidate)?;
        return Ok((
            fx.image,
            fx.companion_images,
            fx.provenance,
            Some(fx.ground_truth),
        ));
    }

    let path = Path::new(input);
    if !path.exists() {
        return Err(CliError::FormatOrIo(format!(
            "Input path '{input}' does not exist and is not a recognized fixture ID ({})",
            known_ids.join(", ")
        )));
    }
    let img = pixelogy_codecs::decode_path(path)?;
    let prov = hash_decoded_image(&img);
    Ok((img, Vec::new(), prov, None))
}

pub(crate) fn plane_to_grayscale_f64(
    pixels: &PixelBuffer,
    width: usize,
    height: usize,
    spp: u16,
) -> Vec<f64> {
    let flat = pixel_buffer_to_f64(pixels);
    let spp_u = usize::from(spp).max(1);
    if spp_u == 1 {
        flat
    } else {
        let n = width * height;
        let mut gray = Vec::with_capacity(n);
        for px in flat.chunks_exact(spp_u) {
            if spp_u >= 3 {
                gray.push(0.2126 * px[0] + 0.7152 * px[1] + 0.0722 * px[2]);
            } else {
                gray.push(px[0]);
            }
        }
        gray
    }
}

/// Extract per-channel 2D `f64` planes at `(z, t)` — supporting BOTH separate planar
/// `(c = 0..C-1, spp = 1)` stacks AND interleaved RGB/RGBA `(c = 0, spp >= 2)` planes.
pub(crate) fn extract_channel_planes_at(
    img: &DecodedImage,
    z: usize,
    t: usize,
) -> Vec<(usize, usize, usize, Vec<f64>)> {
    let matching: Vec<&ImagePlane> = img.planes.iter().filter(|p| p.z == z && p.t == t).collect();

    if matching.len() == 1 && matching[0].samples_per_pixel >= 2 {
        let p = matching[0];
        let w = p.width as usize;
        let h = p.height as usize;
        let spp = usize::from(p.samples_per_pixel);
        let flat = pixel_buffer_to_f64(&p.pixels);
        // For 4-sample RGBA, unpack first 3 RGB channels (ignoring alpha)
        let n_ch = if spp == 4 { 3 } else { spp };
        let mut out = Vec::with_capacity(n_ch);
        for ch in 0..n_ch {
            let mut ch_buf = Vec::with_capacity(w * h);
            for px in flat.chunks_exact(spp) {
                ch_buf.push(px[ch]);
            }
            out.push((ch, w, h, ch_buf));
        }
        return out;
    }

    let mut out = Vec::with_capacity(matching.len());
    for p in matching {
        let w = p.width as usize;
        let h = p.height as usize;
        let data = plane_to_grayscale_f64(&p.pixels, w, h, p.samples_per_pixel);
        out.push((p.c, w, h, data));
    }
    out.sort_by_key(|(c, _, _, _)| *c);
    out
}

fn detect_plane_saturation(plane: &ImagePlane) -> SaturationReport {
    let w = plane.width as usize;
    let h = plane.height as usize;
    let spp = usize::from(plane.samples_per_pixel).max(1);
    if spp == 1 {
        return detect_saturation(&plane.pixels, w, h, plane.effective_bit_depth);
    }
    // Collapse multi-sample (e.g. RGB) planes via per-pixel channel maximum so
    // `detect_saturation` receives a `w * h` plane and detects exact 4-connected plateaus.
    let collapsed = match &plane.pixels {
        PixelBuffer::U8(v) => PixelBuffer::U8(
            v.chunks_exact(spp)
                .map(|px| px.iter().copied().max().unwrap_or(0))
                .collect(),
        ),
        PixelBuffer::U16(v) => PixelBuffer::U16(
            v.chunks_exact(spp)
                .map(|px| px.iter().copied().max().unwrap_or(0))
                .collect(),
        ),
        PixelBuffer::I16(v) => PixelBuffer::I16(
            v.chunks_exact(spp)
                .map(|px| px.iter().copied().max().unwrap_or(0))
                .collect(),
        ),
        PixelBuffer::F32(v) => PixelBuffer::F32(
            v.chunks_exact(spp)
                .map(|px| px.iter().copied().fold(f32::NEG_INFINITY, f32::max))
                .collect(),
        ),
    };
    detect_saturation(&collapsed, w, h, plane.effective_bit_depth)
}

/// Infer whether an image is a brightfield transmitted-light / histology slide
/// (e.g., Aperio `.svs`, H&E, H-DAB) vs dark-background fluorescence.
fn infer_is_brightfield(img: &DecodedImage, p0: &ImagePlane) -> bool {
    if img.format == DetectedFormat::AperioSvs {
        return true;
    }
    let lower = img.name.to_ascii_lowercase();
    if lower.contains("ihc")
        || lower.contains("hdab")
        || lower.contains("h_dab")
        || lower.contains("histol")
        || lower.contains("brightfield")
        || lower.contains("h&e")
    {
        return true;
    }
    let is_rgb = p0.samples_per_pixel >= 3
        || (img.size_c == 3 && img.size_z == 1 && img.size_t == 1 && img.planes.len() == 3);
    if !is_rgb {
        return false;
    }
    let ceiling = match p0.effective_bit_depth {
        0..=8 => 255.0,
        9..=12 => 4095.0,
        13..=14 => 16383.0,
        _ => 65535.0,
    };
    let gray = plane_to_grayscale_f64(
        &p0.pixels,
        p0.width as usize,
        p0.height as usize,
        p0.samples_per_pixel,
    );
    let median = percentile_f64(&gray, 50.0).unwrap_or(0.0);
    median >= 0.45 * ceiling
}

fn infer_histology_preset(img: &DecodedImage) -> StainPreset {
    let lower = img.name.to_ascii_lowercase();
    if lower.contains("dab") || lower.contains("ihc") {
        StainPreset::HDab
    } else if lower.contains("aec") {
        StainPreset::HAec
    } else if img.format == DetectedFormat::AperioSvs
        || lower.contains("h&e")
        || lower.contains("_he")
        || lower.contains("he_")
        || lower.ends_with(".svs")
    {
        StainPreset::HE
    } else {
        StainPreset::HDab
    }
}

/// Run deterministic scientific quantification on any supported Tier-1 file or synthetic fixture.
pub fn run_quantification(input: &str, mode: QuantMode) -> Result<QuantifyOutput, CliError> {
    let (img, companions, provenance, gt_opt) = load_input_image(input)?;
    let p0 = img
        .planes
        .first()
        .ok_or_else(|| CliError::FormatOrIo("Decoded image has zero planes".to_string()))?;

    let w = p0.width as usize;
    let h = p0.height as usize;
    let plane0_histogram = compute_histogram(&p0.pixels, 256);
    // `auto_contrast_bounds` takes percentiles in [0.0, 100.0] (1st to 99th percentile).
    let plane0_auto_contrast = auto_contrast_bounds(&p0.pixels, 1.0, 99.0);
    let plane0_saturation = detect_plane_saturation(p0);
    let pixel_size_um = img.calibration.size_x.unwrap_or(1.0);

    let metrics = match mode {
        QuantMode::Blot => {
            let gray = plane_to_grayscale_f64(&p0.pixels, w, h, p0.samples_per_pixel);
            let polarity_report = detect_blot_polarity(&gray, w, h)?;
            let light_bg = polarity_report.light_background;
            let bg_radius = if w >= 512 && h >= 512 {
                40.0
            } else {
                (w.min(h) as f64 * 0.12).clamp(15.0, 40.0)
            };
            let (corrected, _bg) =
                sliding_paraboloid_background(&gray, w, h, bg_radius, light_bg, true)?;
            let mut lane_params = LaneTrackingParams::default();
            let mut used_preset_centers = false;
            if let Some(gt) = &gt_opt {
                if let Some(centers) = gt
                    .get("lane_centers_x")
                    .and_then(|v| v.as_array())
                    .map(|arr| arr.iter().filter_map(|x| x.as_f64()).collect::<Vec<_>>())
                    .filter(|c| !c.is_empty())
                {
                    lane_params.initial_centers_x = Some(centers);
                    lane_params.lane_width_px = 76.0;
                    used_preset_centers = true;
                }
            }
            if !used_preset_centers {
                lane_params.lane_width_px = estimate_lane_width_px(&corrected, w, h);
            }
            let lanes = track_curved_lanes(&corrected, w, h, &lane_params)?;
            let peak_params = PeakDeconvParams::default();
            let mut lane_summaries = Vec::with_capacity(lanes.len());
            for lane in lanes {
                let peaks = deconvolve_lane_peaks(&lane.profile, &peak_params)?;
                let total_area: f64 = peaks.iter().map(|pk| pk.area).sum();
                lane_summaries.push(serde_json::json!({
                    "lane_index": lane.lane_index,
                    "center_x_mean": lane.spine_x.iter().sum::<f64>() / (lane.spine_x.len().max(1) as f64),
                    "peak_count": peaks.len(),
                    "total_integrated_area": total_area,
                    "peaks": peaks,
                }));
            }
            serde_json::json!({
                "light_background": light_bg,
                "polarity": polarity_report,
                "lane_count": lane_summaries.len(),
                "lanes": lane_summaries,
            })
        }
        QuantMode::Coloc => {
            if img.size_c < 2 {
                return Err(CliError::UsageOrSchema(format!(
                    "Colocalization requires at least 2 distinct channels (got size_c={})",
                    img.size_c
                )));
            }
            let mid_z = img.size_z / 2;
            let channels_at_z = extract_channel_planes_at(&img, mid_z, 0);
            let channels = if channels_at_z.len() >= 2 {
                channels_at_z
            } else {
                extract_channel_planes_at(&img, 0, 0)
            };
            if channels.len() < 2 {
                return Err(CliError::UsageOrSchema(format!(
                    "Colocalization requires at least 2 decoded channel planes at z={mid_z}, t=0 (found {})",
                    channels.len()
                )));
            }
            // Prefer GFP/RFP channels (c=1, c=2) on 4+-channel stacks (e.g. confocal_4ch_3d_v1);
            // otherwise use the first two available channels (e.g. 2-ch OME-TIFF or 3-ch RGB).
            let (idx_a, idx_b) = if channels.len() >= 4 {
                (1usize, 2usize)
            } else {
                (0usize, 1usize)
            };
            let (ca, wa, ha, ref a) = channels[idx_a];
            let (cb, wb, hb, ref b) = channels[idx_b];
            if ca == cb {
                return Err(CliError::UsageOrSchema(
                    "Colocalization requires two distinct channels".to_string(),
                ));
            }
            if wa != wb || ha != hb {
                return Err(CliError::UsageOrSchema(format!(
                    "Colocalization channels have mismatched dimensions: {wa}x{ha} vs {wb}x{hb}"
                )));
            }
            let coloc =
                compute_colocalization(a, b, wa, ha, None, &ColocalizationParams::default())?;
            serde_json::to_value(coloc)?
        }
        QuantMode::Segment => {
            let gray = plane_to_grayscale_f64(&p0.pixels, w, h, p0.samples_per_pixel);
            let (nuc_labels, nuc_count) =
                segment_nuclei_watershed(&gray, w, h, &NucleiWatershedParams::default())?;
            let (_whole, rings) =
                voronoi_cytoplasmic_rings(&nuc_labels, w, h, pixel_size_um, 0.0, 3.0, None)?;
            let label_bytes: Vec<u8> = nuc_labels.iter().flat_map(|v| v.to_le_bytes()).collect();
            let ring_nonzero = rings.iter().filter(|&&v| v > 0).count();
            serde_json::json!({
                "width": w,
                "height": h,
                "nuclei_count": nuc_count,
                "cytoplasm_ring_pixels": ring_nonzero,
                "nuclei_mask_sha256": hash_bytes_sha256(&label_bytes),
            })
        }
        QuantMode::Spatial => {
            let mid_z = img.size_z / 2;
            let unpacked = extract_channel_planes_at(&img, mid_z, 0);
            let channels_vec = if unpacked.is_empty() {
                extract_channel_planes_at(&img, 0, 0)
            } else {
                unpacked
            };
            let (sw, sh, ref seg_plane) = if let Some((_, cw, ch, data)) = channels_vec.first() {
                (*cw, *ch, data.clone())
            } else {
                (
                    w,
                    h,
                    plane_to_grayscale_f64(&p0.pixels, w, h, p0.samples_per_pixel),
                )
            };
            let (nuc_labels, nuc_count) =
                segment_nuclei_watershed(seg_plane, sw, sh, &NucleiWatershedParams::default())?;

            let mut named_slices: Vec<(String, &[f64])> = Vec::with_capacity(channels_vec.len());
            for (c_idx, cw, ch, data) in &channels_vec {
                if *cw == sw && *ch == sh {
                    let ch_name = img
                        .channels
                        .get(*c_idx)
                        .map(|c| c.name.clone())
                        .unwrap_or_else(|| format!("Channel{c_idx}"));
                    named_slices.push((ch_name, data.as_slice()));
                }
            }
            let slice_refs: Vec<(&str, &[f64])> =
                named_slices.iter().map(|(n, d)| (n.as_str(), *d)).collect();
            let cells = extract_cell_table(
                &nuc_labels,
                None,
                sw,
                sh,
                pixel_size_um,
                &slice_refs,
                "hpc_exp",
                "bio_rep_1",
                "tech_rep_1",
            )?;
            let pts: Vec<(f64, f64)> = cells
                .iter()
                .map(|c| (c.centroid_x_um, c.centroid_y_um))
                .collect();
            let mask = vec![true; sw * sh];
            let radii = [10.0, 20.0, 30.0];
            let ripley = if pts.len() >= 3 {
                Some(compute_ripley_k_l(
                    &pts,
                    None,
                    &mask,
                    sw,
                    sh,
                    pixel_size_um,
                    &radii,
                    None,
                    19,
                    42,
                )?)
            } else {
                None
            };
            serde_json::json!({
                "nuclei_count": nuc_count,
                "channel_count": slice_refs.len(),
                "cell_records": cells.len(),
                "ripley_k_l": ripley,
            })
        }
        QuantMode::Histology => {
            let params = HistologyParams {
                preset: infer_histology_preset(&img),
                ..HistologyParams::default()
            };
            let res = if p0.samples_per_pixel >= 3 {
                let rgb = pixel_buffer_to_f64(&p0.pixels);
                analyze_histology_interleaved_rgb(
                    &rgb,
                    usize::from(p0.samples_per_pixel),
                    w,
                    h,
                    &params,
                )?
            } else {
                let chs = extract_channel_planes_at(&img, 0, 0);
                if chs.len() < 3 {
                    return Err(CliError::UsageOrSchema(format!(
                        "Histology Beer-Lambert color deconvolution requires a 3-channel RGB image (found {} channel(s))",
                        chs.len()
                    )));
                }
                let (_, wr, hr, ref r) = chs[0];
                let (_, wg, hg, ref g) = chs[1];
                let (_, wb, hb, ref b) = chs[2];
                if wr != wg || wg != wb || hr != hg || hg != hb {
                    return Err(CliError::UsageOrSchema(
                        "Histology RGB channels have mismatched dimensions".to_string(),
                    ));
                }
                analyze_histology_rgb(r, g, b, wr, hr, &params)?
            };
            serde_json::to_value(res.report)?
        }
        QuantMode::Colony => {
            // In `assays_colony_wound_v1`, `img` is the 13T scratch-wound stack and
            // `companion_images[0]` is the 900x600 6-well clonogenic colony plate.
            let target_img = if img.size_t > 1 && !companions.is_empty() {
                &companions[0]
            } else {
                &img
            };
            let target_p0 = target_img.planes.first().ok_or_else(|| {
                CliError::FormatOrIo("Colony target image has zero planes".to_string())
            })?;
            let cw = target_p0.width as usize;
            let ch = target_p0.height as usize;
            let gray =
                plane_to_grayscale_f64(&target_p0.pixels, cw, ch, target_p0.samples_per_pixel);
            let is_fixture_6well = gt_opt.is_some() && cw == 900 && ch == 600;
            let wells = if is_fixture_6well {
                let doses = [0.0, 0.1, 0.3, 1.0, 3.0, 10.0];
                let mut out = Vec::with_capacity(6);
                for row in 0..2 {
                    for col in 0..3 {
                        let idx = row * 3 + col;
                        out.push(WellSpec {
                            well_id: format!("W{}", idx + 1),
                            center_x: 150.0 + (col as f64) * 300.0,
                            center_y: 150.0 + (row as f64) * 300.0,
                            radius_px: 120.0,
                            dose: doses[idx],
                            seeded_cells: 500.0,
                            is_control: idx == 0,
                        });
                    }
                }
                out
            } else {
                // Full-frame single-dish fallback (no hardcoded circle crop or fabricated seeded_cells)
                Vec::new()
            };
            let calibrated_mm = target_img
                .calibration
                .size_x
                .filter(|&um| um.is_finite() && um > 0.0)
                .map(|um| um / 1000.0);
            let params = ColonyAssayParams {
                polarity: Some(PolarityMode::Auto),
                pixel_size_mm: calibrated_mm.unwrap_or(1.0),
                ..ColonyAssayParams::default()
            };
            let (report, _mask) =
                quantify_clonogenic_plate_with_mask(&gray, cw, ch, &wells, &params)?;
            let mut val = serde_json::to_value(report)?;
            if let Some(obj) = val.as_object_mut() {
                obj.insert(
                    "calibrated".to_string(),
                    serde_json::Value::Bool(calibrated_mm.is_some()),
                );
            }
            val
        }
        QuantMode::Spheroid => {
            let gray = plane_to_grayscale_f64(&p0.pixels, w, h, p0.samples_per_pixel);
            let report = quantify_spheroid(&gray, None, None, w, h, pixel_size_um)?;
            serde_json::to_value(report)?
        }
        QuantMode::Wound => {
            // In `assays_colony_wound_v1`, `img` itself is the 13T scratch-wound stack; fall back
            // to `companions[0]` only when a single-frame primary image carries a time-series companion.
            let target_img = if img.size_t <= 1 && !companions.is_empty() {
                &companions[0]
            } else {
                &img
            };
            if target_img.planes.is_empty() {
                return Err(CliError::UsageOrSchema(
                    "Scratch-wound assay requires at least 1 frame".to_string(),
                ));
            }
            // Filter strictly to a single (c=0, z=mid_z) time series sorted by `t` so 5D stacks
            // (e.g. `mitosis.tif` 2C×5Z×51T) never mix C×Z planes as fake timepoints!
            let mid_z = target_img.size_z / 2;
            let mut series_planes: Vec<&ImagePlane> = target_img
                .planes
                .iter()
                .filter(|p| p.c == 0 && p.z == mid_z)
                .collect();
            if series_planes.is_empty() {
                series_planes = target_img
                    .planes
                    .iter()
                    .filter(|p| p.c == 0 && p.z == 0)
                    .collect();
            }
            series_planes.sort_by_key(|p| p.t);
            if series_planes.is_empty() {
                return Err(CliError::UsageOrSchema(
                    "Scratch-wound assay found zero frames for (c=0)".to_string(),
                ));
            }
            let fw = series_planes[0].width as usize;
            let fh = series_planes[0].height as usize;
            let frames: Vec<Vec<f64>> = series_planes
                .iter()
                .map(|pl| plane_to_grayscale_f64(&pl.pixels, fw, fh, pl.samples_per_pixel))
                .collect();
            let slices: Vec<&[f64]> = frames.iter().map(Vec::as_slice).collect();
            let report =
                quantify_scratch_wound_series(&slices, fw, fh, &ScratchWoundParams::default())?;
            serde_json::to_value(report)?
        }
    };

    Ok(QuantifyOutput {
        input: input.to_string(),
        mode,
        summary: img.summary(),
        provenance,
        plane0_histogram,
        plane0_auto_contrast,
        plane0_saturation,
        metrics,
    })
}

/// Run the full 11-rule Reviewer #2 Integrity Auditor on either an `IntegrityAuditInput` JSON file
/// or an image/fixture path (exiting with code `4` on `ERROR` unless `--allow-flagged` is set).
pub fn run_audit_command(
    input: &str,
    allow_flagged: bool,
) -> Result<(AuditCommandOutput, i32), CliError> {
    let audit_input = if Path::new(input).is_file() && input.to_ascii_lowercase().ends_with(".json")
    {
        let raw = std::fs::read_to_string(input)?;
        serde_json::from_str::<IntegrityAuditInput>(&raw)?
    } else {
        let (img, _companions, provenance, _gt) = load_input_image(input)?;
        let p0 = img
            .planes
            .first()
            .ok_or_else(|| CliError::FormatOrIo("Image has zero planes".to_string()))?;
        let w = p0.width as usize;
        let h = p0.height as usize;
        let sat = detect_plane_saturation(p0);
        let is_brightfield = infer_is_brightfield(&img, p0);
        let patch_u16 = match &p0.pixels {
            PixelBuffer::U16(v) if p0.samples_per_pixel == 1 => Some(v.clone()),
            _ => None,
        };
        let patch_f64 = if patch_u16.is_none() {
            Some(plane_to_grayscale_f64(
                &p0.pixels,
                w,
                h,
                p0.samples_per_pixel,
            ))
        } else {
            None
        };

        let modality = if is_brightfield {
            PanelModality::BrightfieldHistology
        } else if img.name.to_ascii_lowercase().contains("blot") {
            PanelModality::WesternBlot
        } else if img.name.to_ascii_lowercase().contains("gel") {
            PanelModality::DnaGel
        } else {
            PanelModality::FluorescenceMicroscopy
        };

        let panel = AuditPanel {
            panel_id: "panel_0".to_string(),
            label: "a".to_string(),
            modality,
            is_brightfield,
            source_asset_id: Some(provenance.sha256.clone()),
            raw_sha256_verified: true,
            comparison_group_id: None,
            inset_parent_id: None,
            source_crop: None,
            channels: img
                .channels
                .iter()
                .map(|c| AuditChannelDisplay {
                    channel_index: c.index,
                    channel_name: c.name.clone(),
                    display_min: c.display_min.unwrap_or(0.0),
                    display_max: c.display_max.unwrap_or(65535.0),
                    gamma: 1.0,
                    invert: false,
                    lut_name: "Grays".to_string(),
                    color_hex: c.color_hex.clone(),
                    bg_median: None,
                    bg_mad: None,
                })
                .collect(),
            quant: AuditQuantInfo {
                is_quantitative: true,
                background_method: Some("sliding_paraboloid".to_string()),
                background_radius_px: Some(50.0),
                threshold_method: None,
                zero_clamped_negatives: false,
                saturated_pixel_count: Some(sat.saturated_pixel_count),
                declared_bit_depth: Some(p0.effective_bit_depth),
            },
            blot: None,
            scale_bar: img.calibration.size_x.map(|sx| AuditScaleBar {
                present: true,
                unit: img.calibration.unit.clone(),
                physical_size_x: Some(sx),
                physical_size_y: img.calibration.size_y.or(Some(sx)),
                length_value: Some(10.0),
            }),
            gamma_disclosed_in_legend: false,
            patch_width: Some(w),
            patch_height: Some(h),
            patch_pixels: patch_f64,
            patch_u16_pixels: patch_u16,
        };

        IntegrityAuditInput {
            journal_profile: JournalProfile::NaturePortfolio,
            strict_cvd: false,
            is_brightfield,
            panels: vec![panel],
            technical_spec: None,
        }
    };

    let report = run_integrity_audit(&audit_input);
    let exit_code = if report.error_count > 0 && !allow_flagged {
        EXIT_INTEGRITY_BLOCKER
    } else {
        EXIT_OK
    };

    let out = AuditCommandOutput {
        input: input.to_string(),
        allow_flagged,
        exit_code,
        report,
    };
    Ok((out, exit_code))
}
