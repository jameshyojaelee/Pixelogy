//! Five deterministic `< 50 ms` procedural synthetic bio-imaging starter fixtures
//! driven strictly by `ChaCha8Rng` + `libm` (0-bit drift across native & `wasm32`):
//! 1. `western_blot_dilution_v1`
//! 2. `dna_gel_digest_v1`
//! 3. `confocal_4ch_3d_v1`
//! 4. `multiplex_12plex_roi_v1`
//! 5. `assays_colony_wound_v1`

use std::collections::BTreeMap;

use pixelogy_codecs::types::{
    ChannelMeta, DecodedImage, DetectedFormat, ImagePlane, PhysicalCalibration, PixelBuffer,
    PixelType,
};
use rand_chacha::rand_core::Rng;
use serde::{Deserialize, Serialize};

use crate::error::{EngineError, EngineResult};
use crate::math::{
    det_cos, det_exp, det_hypot, det_log10, det_round, det_sin, det_sqrt, deterministic_rng,
    next_f64_unit, ChaCha8Rng, PI, TAU,
};
use crate::provenance::{hash_decoded_image, RawProvenance};

/// Descriptor returned by `list_fixtures()`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FixtureDescriptor {
    pub id: String,
    pub title: String,
    pub description: String,
    pub recommended_mode: String,
    pub seed: u64,
    pub dimensions_summary: String,
}

/// Complete generated synthetic fixture with image(s), cryptographic provenance, and analytical ground truth.
#[derive(Debug, Clone)]
pub struct GeneratedFixture {
    pub descriptor: FixtureDescriptor,
    pub image: DecodedImage,
    pub companion_images: Vec<DecodedImage>,
    pub provenance: RawProvenance,
    pub companion_provenances: Vec<RawProvenance>,
    pub ground_truth: serde_json::Value,
}

/// Fast 0-bit deterministic quasi-Gaussian noise (`mean = 0`, `std ~ 1`) extracted from one
/// `ChaCha8Rng::next_u64()` via 4-word Irwin-Hall sum (zero `libm` transcendentals per pixel!).
#[inline]
fn fast_unit_noise(rng: &mut ChaCha8Rng) -> f64 {
    let w = rng.next_u64();
    let s = ((w & 0xFFFF) as i64)
        + (((w >> 16) & 0xFFFF) as i64)
        + (((w >> 32) & 0xFFFF) as i64)
        + (((w >> 48) & 0xFFFF) as i64)
        - 131_070;
    (s as f64) * (1.0 / 37_837.2)
}

#[inline]
fn clamp_u16(v: f64) -> u16 {
    if v <= 0.0 {
        0
    } else if v >= 65535.0 {
        65535
    } else {
        det_round(v) as u16
    }
}

#[inline]
fn clamp_u8(v: f64) -> u8 {
    if v <= 0.0 {
        0
    } else if v >= 255.0 {
        255
    } else {
        det_round(v) as u8
    }
}

#[allow(clippy::too_many_arguments)]
fn add_gaussian_band_u16(
    buf: &mut [f64],
    width: usize,
    height: usize,
    cx: f64,
    cy: f64,
    half_width_x: f64,
    sigma_y: f64,
    amplitude: f64,
) {
    let rx = (half_width_x + 4.0 * 3.0) as isize;
    let ry = (4.5 * sigma_y).ceil() as isize;
    let x0 = (cx as isize - rx).max(0) as usize;
    let x1 = (cx as isize + rx).min((width - 1) as isize) as usize;
    let y0 = (cy as isize - ry).max(0) as usize;
    let y1 = (cy as isize + ry).min((height - 1) as isize) as usize;

    let inv_2sy2 = 0.5 / (sigma_y * sigma_y);
    let edge_s = 3.0_f64;
    let inv_2ex2 = 0.5 / (edge_s * edge_s);
    let flat_hw = (half_width_x - 3.0).max(2.0);

    for y in y0..=y1 {
        let dy = (y as f64) - cy;
        let wy = det_exp(-dy * dy * inv_2sy2);
        let row = y * width;
        for x in x0..=x1 {
            let dx = ((x as f64) - cx).abs();
            let wx = if dx <= flat_hw {
                1.0
            } else {
                let ex = dx - flat_hw;
                det_exp(-ex * ex * inv_2ex2)
            };
            buf[row + x] += amplitude * wx * wy;
        }
    }
}

/// List metadata for all 5 bundled deterministic starter fixtures.
pub fn list_fixtures() -> Vec<FixtureDescriptor> {
    vec![
        FixtureDescriptor {
            id: "western_blot_dilution_v1".into(),
            title: "Western Blot 2-Fold Serial Dilution + TPN & MW Ladder".into(),
            description: "1024x768 3-channel uint16 blot (Target 62 kDa, GAPDH 37 kDa + MW ladder, Total Protein stain) with tilted background, 2-fold serial dilution, controlled saturated lane 7 (192 px), and knockout lane 8.".into(),
            recommended_mode: "blot_gel".into(),
            seed: 0x5745_5354_0001,
            dimensions_summary: "1024x768x3C uint16".into(),
        },
        FixtureDescriptor {
            id: "dna_gel_digest_v1".into(),
            title: "DNA Agarose Gel (1 kb Ladder, Digests, Partial & NTC)".into(),
            description: "1024x768 uint16 SYBR Safe gel with smiling curvature, 1 kb Plus ladder, uncut plasmid, EcoRI single/double/partial digests, PCR amplicon, and negative NTC lane.".into(),
            recommended_mode: "blot_gel".into(),
            seed: 0x444E_4147_0002,
            dimensions_summary: "1024x768x1C uint16".into(),
        },
        FixtureDescriptor {
            id: "confocal_4ch_3d_v1".into(),
            title: "4-Channel 3D Confocal Z-Stack (Colocalization & N/C Truth)".into(),
            description: "256x256x16Zx4C uint16 calibrated stack (0.15x0.15x0.40 um) with 12 3D cells, DAPI/GFP/mCherry/Cy5, and 60% analytical puncta colocalization ground truth.".into(),
            recommended_mode: "fluorescence_zstack".into(),
            seed: 0x434F_4E46_0003,
            dimensions_summary: "256x256x16Zx4C uint16".into(),
        },
        FixtureDescriptor {
            id: "multiplex_12plex_roi_v1".into(),
            title: "12-Plex Spatial Multiplex IF Tissue ROI".into(),
            description: "512x512x12C uint16 tissue ROI (0.50 um/px) with 320 cells across a sinusoidal PanCK+ tumor nest, infiltrating CD8+ T cells, Tregs, macrophages, and clustered CD20+ B-cell TLS.".into(),
            recommended_mode: "multiplex_spatial".into(),
            seed: 0x4D55_4C54_0004,
            dimensions_summary: "512x512x12C uint16".into(),
        },
        FixtureDescriptor {
            id: "assays_colony_wound_v1".into(),
            title: "Scratch-Wound Time-Lapse + 6-Well Clonogenic Colony Plate".into(),
            description: "512x512x13T phase-contrast scratch-wound closure series (90% closure, v_front=3.375 px/h) paired with a 900x600 6-well crystal-violet colony dose-response plate.".into(),
            recommended_mode: "colony_wound_assay".into(),
            seed: 0x4153_5341_0005,
            dimensions_summary: "512x512x13T u8 + 900x600 u8 plate".into(),
        },
    ]
}

/// Generate any bundled deterministic starter fixture by ID (including `histology_hdab_v1`).
pub fn generate_fixture(id: &str) -> EngineResult<GeneratedFixture> {
    match id {
        "western_blot_dilution_v1" => Ok(generate_western_blot_dilution_v1()),
        "dna_gel_digest_v1" => Ok(generate_dna_gel_digest_v1()),
        "confocal_4ch_3d_v1" => Ok(generate_confocal_4ch_3d_v1()),
        "multiplex_12plex_roi_v1" => Ok(generate_multiplex_12plex_roi_v1()),
        "assays_colony_wound_v1" => Ok(generate_assays_colony_wound_v1()),
        "histology_hdab_v1" => Ok(generate_histology_hdab_v1()),
        _ => Err(EngineError::FixtureNotFound(id.into())),
    }
}

// ---------------------------------------------------------------------------
// Fixture 1: western_blot_dilution_v1
// ---------------------------------------------------------------------------

pub fn generate_western_blot_dilution_v1() -> GeneratedFixture {
    let desc = list_fixtures().into_iter().next().unwrap();
    let w = 1024usize;
    let h = 768usize;
    let n = w * h;
    let mut rng = deterministic_rng(desc.seed);

    let lane_centers = [110.0, 224.0, 338.0, 452.0, 566.0, 680.0, 794.0, 908.0];
    let lane_width = 76.0;
    let half_band_w = 28.0;

    // Exact semi-log MW migration mapping y(M): 250 kDa -> y=108, 15 kDa -> y=668
    let log_hi = det_log10(250.0);
    let log_lo = det_log10(15.0);
    let y_of_kda = |kda: f64| -> f64 {
        let frac = (log_hi - det_log10(kda)) / (log_hi - log_lo);
        108.0 + frac * (668.0 - 108.0)
    };

    let ladder_kda = [250.0, 150.0, 100.0, 75.0, 50.0, 37.0, 25.0, 15.0];
    let ladder_bands: Vec<(f64, f64)> = ladder_kda.iter().map(|&k| (k, y_of_kda(k))).collect();
    let y_target = y_of_kda(62.0);
    let y_gapdh = y_of_kda(37.0);

    let mut c0 = vec![0.0_f64; n]; // Target 800 nm
    let mut c1 = vec![0.0_f64; n]; // GAPDH + Ladder 700 nm
    let mut c2 = vec![0.0_f64; n]; // Total Protein Stain (TPN)

    // Precompute smooth tilted membrane background + deterministic noise
    let sin_x: Vec<f64> = (0..w)
        .map(|x| det_sin(PI * (x as f64) / (w as f64)))
        .collect();
    let sin_y: Vec<f64> = (0..h)
        .map(|y| det_sin(PI * (y as f64) / (h as f64)))
        .collect();
    for (y, &sy) in sin_y.iter().enumerate() {
        let row = y * w;
        let by = 420.0 + 0.22 * (y as f64);
        for (x, &sx) in sin_x.iter().enumerate() {
            let bg = by + 0.18 * (x as f64) + 35.0 * sx * sy;
            c0[row + x] = bg + 12.0 * fast_unit_noise(&mut rng);
            c1[row + x] = (bg * 0.92) + 12.0 * fast_unit_noise(&mut rng);
            c2[row + x] = (bg * 0.85) + 10.0 * fast_unit_noise(&mut rng);
        }
    }

    // Lane 1: MW Ladder in C1
    for &(kda, y_pos) in &ladder_bands {
        let amp = if (kda - 75.0).abs() < 1.0 || (kda - 25.0).abs() < 1.0 {
            28_000.0
        } else {
            18_000.0
        };
        add_gaussian_band_u16(&mut c1, w, h, lane_centers[0], y_pos, half_band_w, 4.5, amp);
    }

    // Lanes 2..=6: 2-fold dilution series; Lane 4 has +5% deliberate loading variation
    let dilution_ratios = [1.0, 0.5, 0.25, 0.125, 0.0625];
    let loading_factors = [1.0, 1.0, 1.05, 1.0, 1.0, 1.0, 1.0]; // Lanes 2..=8
    let base_target_amp = 28_000.0;
    let base_gapdh_amp = 20_000.0;

    for (idx, &ratio) in dilution_ratios.iter().enumerate() {
        let lane_i = idx + 1; // 0-based index (Lane 2..6)
        let load = loading_factors[idx];
        add_gaussian_band_u16(
            &mut c0,
            w,
            h,
            lane_centers[lane_i],
            y_target,
            half_band_w,
            6.5,
            base_target_amp * ratio * load,
        );
    }

    // Lane 7 (index 6): Overloaded saturated control with exact 24x8 = 192 pixels at 65535
    add_gaussian_band_u16(
        &mut c0,
        w,
        h,
        lane_centers[6],
        y_target,
        half_band_w,
        7.5,
        52_000.0,
    );
    let sat_cx = lane_centers[6] as usize;
    let sat_cy = det_round(y_target) as usize;
    let sat_x0 = sat_cx - 12;
    let sat_x1 = sat_cx + 12; // 24 px wide
    let sat_y0 = sat_cy - 4;
    let sat_y1 = sat_cy + 4; // 8 px tall => 192 saturated pixels

    // Housekeeping GAPDH (C1) + Total Protein Stain multi-band ladder (C2) across Lanes 2..=8
    let tpn_kdas = [180.0, 110.0, 82.0, 62.0, 48.0, 37.0, 28.0, 19.0];
    let tpn_weights = [0.7, 1.0, 0.85, 1.15, 0.9, 1.25, 0.8, 0.6];
    for lane_i in 1..8 {
        let load = loading_factors[lane_i - 1];
        add_gaussian_band_u16(
            &mut c1,
            w,
            h,
            lane_centers[lane_i],
            y_gapdh,
            half_band_w,
            6.0,
            base_gapdh_amp * load,
        );
        for (&kda, &wt) in tpn_kdas.iter().zip(tpn_weights.iter()) {
            add_gaussian_band_u16(
                &mut c2,
                w,
                h,
                lane_centers[lane_i],
                y_of_kda(kda),
                half_band_w,
                8.5,
                6_000.0 * wt * load,
            );
        }
    }

    // Finalize uint16 buffers, enforcing exact 192 saturated pixels strictly in Lane 7 core
    let mut p0 = vec![0u16; n];
    let mut p1 = vec![0u16; n];
    let mut p2 = vec![0u16; n];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let idx = row + x;
            if x >= sat_x0 && x < sat_x1 && y >= sat_y0 && y < sat_y1 {
                p0[idx] = 65535;
            } else {
                p0[idx] = clamp_u16(c0[idx]).min(62_000);
            }
            p1[idx] = clamp_u16(c1[idx]).min(62_000);
            p2[idx] = clamp_u16(c2[idx]).min(62_000);
        }
    }

    let channels = vec![
        ChannelMeta {
            index: 0,
            id: "ch0_target_800".into(),
            name: "Target Protein (62 kDa, 800 nm)".into(),
            color_hex: Some("#00FFFF".into()),
            excitation_nm: Some(785.0),
            emission_nm: Some(800.0),
            fluorophore: Some("IRDye 800CW".into()),
            exposure_ms: Some(1200.0),
            display_min: Some(400.0),
            display_max: Some(40_000.0),
        },
        ChannelMeta {
            index: 1,
            id: "ch1_gapdh_ladder_700".into(),
            name: "GAPDH (37 kDa) + MW Ladder (700 nm)".into(),
            color_hex: Some("#FF00FF".into()),
            excitation_nm: Some(685.0),
            emission_nm: Some(700.0),
            fluorophore: Some("IRDye 680RD".into()),
            exposure_ms: Some(800.0),
            display_min: Some(380.0),
            display_max: Some(32_000.0),
        },
        ChannelMeta {
            index: 2,
            id: "ch2_total_protein".into(),
            name: "Total Protein Stain (TPN)".into(),
            color_hex: Some("#B0B0B0".into()),
            excitation_nm: Some(302.0),
            emission_nm: Some(460.0),
            fluorophore: Some("Stain-Free TPN".into()),
            exposure_ms: Some(500.0),
            display_min: Some(350.0),
            display_max: Some(15_000.0),
        },
    ];

    let planes = vec![
        ImagePlane {
            c: 0,
            z: 0,
            t: 0,
            width: w as u32,
            height: h as u32,
            samples_per_pixel: 1,
            source_pixel_type: PixelType::U16,
            effective_bit_depth: 16,
            pixels: PixelBuffer::U16(p0),
            label: Some("Target 800nm".into()),
        },
        ImagePlane {
            c: 1,
            z: 0,
            t: 0,
            width: w as u32,
            height: h as u32,
            samples_per_pixel: 1,
            source_pixel_type: PixelType::U16,
            effective_bit_depth: 16,
            pixels: PixelBuffer::U16(p1),
            label: Some("GAPDH + Ladder 700nm".into()),
        },
        ImagePlane {
            c: 2,
            z: 0,
            t: 0,
            width: w as u32,
            height: h as u32,
            samples_per_pixel: 1,
            source_pixel_type: PixelType::U16,
            effective_bit_depth: 16,
            pixels: PixelBuffer::U16(p2),
            label: Some("Total Protein Stain (TPN)".into()),
        },
    ];

    let mut metadata = BTreeMap::new();
    metadata.insert("fixture_id".into(), desc.id.clone());
    metadata.insert("modality".into(), "western_blot_fluorescence".into());

    let image = DecodedImage {
        format: DetectedFormat::OmeTiff,
        name: "western_blot_dilution_v1.ome.tif".into(),
        size_x: w as u32,
        size_y: h as u32,
        size_z: 1,
        size_c: 3,
        size_t: 1,
        dimension_order: "XYCZT".into(),
        source_pixel_type: PixelType::U16,
        effective_bit_depth: 16,
        calibration: PhysicalCalibration {
            size_x: Some(85.0),
            size_y: Some(85.0),
            size_z: None,
            unit: "um".into(),
            time_increment_s: None,
            source: "synthetic_fixture".into(),
        },
        channels,
        pyramid_levels: Vec::new(),
        planes,
        linearization_applied: None,
        metadata,
        embedded_rois: Vec::new(),
    };

    let provenance = hash_decoded_image(&image);
    let ground_truth = serde_json::json!({
        "fixture_id": "western_blot_dilution_v1",
        "seed": desc.seed,
        "lane_centers_x": lane_centers,
        "lane_width_px": lane_width,
        "target_kda": 62.0,
        "target_y_px": y_target,
        "gapdh_kda": 37.0,
        "gapdh_y_px": y_gapdh,
        "ladder_bands_kda_y": ladder_bands,
        "dilution_lanes_1based": [2, 3, 4, 5, 6],
        "expected_dilution_ratios": dilution_ratios,
        "lane4_loading_factor": 1.05,
        "expected_normalized_lane4_ratio": 0.25,
        "saturated_lane_1based": 7,
        "expected_saturated_pixels": 192,
        "knockout_lane_1based": 8
    });

    GeneratedFixture {
        descriptor: desc,
        image,
        companion_images: Vec::new(),
        provenance,
        companion_provenances: Vec::new(),
        ground_truth,
    }
}

// ---------------------------------------------------------------------------
// Fixture 2: dna_gel_digest_v1
// ---------------------------------------------------------------------------

pub fn generate_dna_gel_digest_v1() -> GeneratedFixture {
    let desc = list_fixtures().into_iter().nth(1).unwrap();
    let w = 1024usize;
    let h = 768usize;
    let n = w * h;
    let mut rng = deterministic_rng(desc.seed);

    let lane_centers = [118.0, 249.0, 380.0, 512.0, 644.0, 775.0, 906.0];
    let lane_width = 74.0;
    let half_band_w = 27.0;

    let log_hi = det_log10(10_000.0);
    let log_lo = det_log10(250.0);
    let y_base_of_bp = |bp: f64| -> f64 {
        let frac = (log_hi - det_log10(bp)) / (log_hi - log_lo);
        96.0 + frac * (676.0 - 96.0)
    };
    let smile_dy = |x: f64| -> f64 {
        let u = (x - 512.0) / 512.0;
        6.0 * u * u
    };

    let mut gel = vec![0.0_f64; n];
    // UV transilluminator slight vignetting + readout noise
    for y in 0..h {
        let ny = ((y as f64) - 384.0) / 384.0;
        let row = y * w;
        for x in 0..w {
            let nx = ((x as f64) - 512.0) / 512.0;
            let vignette = 1.0 - 0.14 * (nx * nx + ny * ny);
            gel[row + x] = 650.0 * vignette + 15.0 * fast_unit_noise(&mut rng);
        }
    }

    // Lane 1: 1 kb Plus ladder
    let ladder_bp = [
        10_000.0, 8_000.0, 6_000.0, 5_000.0, 4_000.0, 3_000.0, 2_000.0, 1_500.0, 1_000.0, 750.0,
        500.0, 250.0,
    ];
    let dy_l1 = smile_dy(lane_centers[0]);
    let mut ladder_truth = Vec::new();
    for &bp in &ladder_bp {
        let y_pos = y_base_of_bp(bp) + dy_l1;
        let mult = if (bp - 3_000.0).abs() < 1.0 || (bp - 1_000.0).abs() < 1.0 {
            2.5
        } else {
            1.0
        };
        add_gaussian_band_u16(
            &mut gel,
            w,
            h,
            lane_centers[0],
            y_pos,
            half_band_w,
            3.8,
            12_000.0 * mult,
        );
        ladder_truth.push((bp, y_pos));
    }

    // Helper to add DNA fragment band with intensity proportional to bp mass
    let mut add_dna_band = |lane_idx: usize, bp: f64, amp: f64, sigma_y: f64| {
        let cx = lane_centers[lane_idx];
        let cy = y_base_of_bp(bp) + smile_dy(cx);
        add_gaussian_band_u16(&mut gel, w, h, cx, cy, half_band_w, sigma_y, amp);
    };

    // Lane 2: Uncut plasmid pBioSuite-GFP (5800 bp -> supercoiled apparent 4200 bp + nicked 7200 bp)
    add_dna_band(1, 4_200.0, 24_000.0, 4.5);
    add_dna_band(1, 7_200.0, 7_500.0, 4.5);

    // Lane 3: Single digest EcoRI (5800 bp)
    add_dna_band(2, 5_800.0, 26_000.0, 4.5);

    // Lane 4: Double digest EcoRI + BamHI (4100 bp + 1700 bp, intensity proportional to bp!)
    add_dna_band(3, 4_100.0, 26_000.0 * (4_100.0 / 5_800.0), 4.5);
    add_dna_band(3, 1_700.0, 26_000.0 * (1_700.0 / 5_800.0), 4.5);

    // Lane 5: Partial digest (5800 + 4100 + 2900 + 1700 + 1200 bp)
    add_dna_band(4, 5_800.0, 10_000.0, 4.5);
    add_dna_band(4, 4_100.0, 12_000.0, 4.5);
    add_dna_band(4, 2_900.0, 14_000.0, 4.5);
    add_dna_band(4, 1_700.0, 11_000.0, 4.5);
    add_dna_band(4, 1_200.0, 8_500.0, 4.5);

    // Lane 6: PCR amplicon (850 bp) + faint primer-dimer near bottom (y=725)
    add_dna_band(5, 850.0, 22_000.0, 4.5);
    add_gaussian_band_u16(
        &mut gel,
        w,
        h,
        lane_centers[5],
        725.0,
        half_band_w,
        9.0,
        2_200.0,
    );

    // Lane 7: NTC (no-template control, empty)

    let pixels_u16: Vec<u16> = gel.into_iter().map(|v| clamp_u16(v).min(60_000)).collect();

    let mut metadata = BTreeMap::new();
    metadata.insert("fixture_id".into(), desc.id.clone());
    metadata.insert("modality".into(), "dna_agarose_gel".into());

    let image = DecodedImage {
        format: DetectedFormat::OmeTiff,
        name: "dna_gel_digest_v1.ome.tif".into(),
        size_x: w as u32,
        size_y: h as u32,
        size_z: 1,
        size_c: 1,
        size_t: 1,
        dimension_order: "XYCZT".into(),
        source_pixel_type: PixelType::U16,
        effective_bit_depth: 16,
        calibration: PhysicalCalibration {
            size_x: Some(100.0),
            size_y: Some(100.0),
            size_z: None,
            unit: "um".into(),
            time_increment_s: None,
            source: "synthetic_fixture".into(),
        },
        channels: vec![ChannelMeta {
            index: 0,
            id: "ch0_sybr_safe".into(),
            name: "SYBR Safe DNA".into(),
            color_hex: Some("#FFFFFF".into()),
            excitation_nm: Some(502.0),
            emission_nm: Some(530.0),
            fluorophore: Some("SYBR Safe".into()),
            exposure_ms: Some(450.0),
            display_min: Some(400.0),
            display_max: Some(32_000.0),
        }],
        pyramid_levels: Vec::new(),
        planes: vec![ImagePlane {
            c: 0,
            z: 0,
            t: 0,
            width: w as u32,
            height: h as u32,
            samples_per_pixel: 1,
            source_pixel_type: PixelType::U16,
            effective_bit_depth: 16,
            pixels: PixelBuffer::U16(pixels_u16),
            label: Some("SYBR Safe".into()),
        }],
        linearization_applied: None,
        metadata,
        embedded_rois: Vec::new(),
    };

    let provenance = hash_decoded_image(&image);
    let ground_truth = serde_json::json!({
        "fixture_id": "dna_gel_digest_v1",
        "seed": desc.seed,
        "lane_centers_x": lane_centers,
        "lane_width_px": lane_width,
        "smile_amplitude_px": 6.0,
        "ladder_bands_bp_y": ladder_truth,
        "lanes": [
            { "lane": 1, "name": "1kb_Plus_Ladder", "expected_bp": ladder_bp },
            { "lane": 2, "name": "Uncut_pBioSuite_GFP", "expected_bp": [7200.0, 4200.0], "notes": "supercoiled_shift" },
            { "lane": 3, "name": "Single_EcoRI", "expected_bp": [5800.0] },
            { "lane": 4, "name": "Double_EcoRI_BamHI", "expected_bp": [4100.0, 1700.0], "expected_mass_ratio": 4100.0 / 1700.0 },
            { "lane": 5, "name": "Partial_Digest", "expected_bp": [5800.0, 4100.0, 2900.0, 1700.0, 1200.0] },
            { "lane": 6, "name": "PCR_850bp", "expected_bp": [850.0] },
            { "lane": 7, "name": "NTC", "expected_bp": [] }
        ]
    });

    GeneratedFixture {
        descriptor: desc,
        image,
        companion_images: Vec::new(),
        provenance,
        companion_provenances: Vec::new(),
        ground_truth,
    }
}

// ---------------------------------------------------------------------------
// Fixture 3: confocal_4ch_3d_v1
// ---------------------------------------------------------------------------

pub fn generate_confocal_4ch_3d_v1() -> GeneratedFixture {
    let desc = list_fixtures().into_iter().nth(2).unwrap();
    let w = 256usize;
    let h = 256usize;
    let nz = 16usize;
    let nc = 4usize;
    let plane_len = w * h;
    let mut rng = deterministic_rng(desc.seed);

    let voxel_xy = 0.15_f64;
    let voxel_z = 0.40_f64;

    // 12 well-separated 3D cells on a jittered 4x3 grid
    struct Cell3D {
        cx: f64,
        cy: f64,
        cz: f64,
        nuc_rxy: f64,
        nuc_rz: f64,
        cell_rxy: f64,
        cell_rz: f64,
    }
    let mut cells = Vec::with_capacity(12);
    for gy in 0..3 {
        for gx in 0..4 {
            let cx = 36.0 + (gx as f64) * 60.0 + (next_f64_unit(&mut rng) - 0.5) * 8.0;
            let cy = 44.0 + (gy as f64) * 82.0 + (next_f64_unit(&mut rng) - 0.5) * 8.0;
            let cz = 7.0 + (next_f64_unit(&mut rng) - 0.5) * 2.0;
            let nuc_rxy = 10.5 + next_f64_unit(&mut rng) * 1.5;
            let nuc_rz = 3.0 + next_f64_unit(&mut rng) * 0.4;
            cells.push(Cell3D {
                cx,
                cy,
                cz,
                nuc_rxy,
                nuc_rz,
                cell_rxy: nuc_rxy + 11.0,
                cell_rz: nuc_rz + 1.8,
            });
        }
    }

    // 40 puncta in C1 (GFP) and 40 puncta in C2 (mCherry), with exact 24 overlapping (60%)
    struct Punctum3D {
        x: f64,
        y: f64,
        z: f64,
        amp_c1: f64,
        amp_c2: f64,
    }
    let mut puncta = Vec::with_capacity(56);
    for idx in 0..56 {
        let cell = &cells[idx % 12];
        let ang = next_f64_unit(&mut rng) * TAU;
        let rad = cell.nuc_rxy + 2.5 + next_f64_unit(&mut rng) * 6.5;
        let px = (cell.cx + rad * det_cos(ang)).clamp(6.0, (w - 7) as f64);
        let py = (cell.cy + rad * det_sin(ang)).clamp(6.0, (h - 7) as f64);
        let pz = (cell.cz + (next_f64_unit(&mut rng) - 0.5) * 3.0).clamp(2.0, (nz - 3) as f64);
        let base_amp = 10_000.0 + next_f64_unit(&mut rng) * 8_000.0;
        let (a1, a2) = if idx < 24 {
            // Shared colocalized puncta (correlated amplitudes)
            (base_amp, base_amp * (0.9 + 0.2 * next_f64_unit(&mut rng)))
        } else if idx < 40 {
            // C1-only puncta (16)
            (base_amp, 0.0)
        } else {
            // C2-only puncta (16)
            (0.0, base_amp)
        };
        puncta.push(Punctum3D {
            x: px,
            y: py,
            z: pz,
            amp_c1: a1,
            amp_c2: a2,
        });
    }

    // Allocate planes as `Vec<Vec<u16>>` per (c, z) and fill with fast baseline noise
    let mut vol_f = vec![vec![0.0_f64; plane_len]; nc * nz];
    for c in 0..nc {
        for z in 0..nz {
            let p = &mut vol_f[c * nz + z];
            for v in p.iter_mut() {
                *v = 180.0 + 18.0 * fast_unit_noise(&mut rng);
            }
        }
    }

    // Render 12 cells into C0 (DAPI), C1 (Cytoplasm), C3 (Membrane) within tight 3D bboxes
    for cell in &cells {
        let x0 = (cell.cx - cell.cell_rxy - 3.0).max(0.0) as usize;
        let x1 = ((cell.cx + cell.cell_rxy + 3.0) as usize).min(w - 1);
        let y0 = (cell.cy - cell.cell_rxy - 3.0).max(0.0) as usize;
        let y1 = ((cell.cy + cell.cell_rxy + 3.0) as usize).min(h - 1);
        let z0 = (cell.cz - cell.cell_rz - 2.0).max(0.0) as usize;
        let z1 = ((cell.cz + cell.cell_rz + 2.0) as usize).min(nz - 1);

        for z in z0..=z1 {
            let dzn = ((z as f64) - cell.cz) / cell.nuc_rz;
            let dzc = ((z as f64) - cell.cz) / cell.cell_rz;
            for y in y0..=y1 {
                let dy = (y as f64) - cell.cy;
                let row = y * w;
                for x in x0..=x1 {
                    let dx = (x as f64) - cell.cx;
                    let r_nuc =
                        det_sqrt((dx * dx + dy * dy) / (cell.nuc_rxy * cell.nuc_rxy) + dzn * dzn);
                    let r_cell =
                        det_sqrt((dx * dx + dy * dy) / (cell.cell_rxy * cell.cell_rxy) + dzc * dzc);

                    // Smooth PSF-like logistic roll-off at ellipsoid boundaries
                    if r_nuc < 1.25 {
                        let dapi_sig = 18_000.0 / (1.0 + det_exp((r_nuc - 1.0) * 14.0));
                        vol_f[z][row + x] += dapi_sig;
                    }
                    if r_cell < 1.25 {
                        let cell_mask = 1.0 / (1.0 + det_exp((r_cell - 1.0) * 12.0));
                        let nuc_excl = 1.0 / (1.0 + det_exp((1.0 - r_nuc) * 12.0));
                        // Cytoplasmic GFP shell (C1)
                        vol_f[nz + z][row + x] += 1_800.0 * cell_mask * nuc_excl;
                        // Thin plasma membrane shell (C3)
                        let mem_d = (r_cell - 0.96) * cell.cell_rxy;
                        let mem_sig = 14_000.0 * det_exp(-0.5 * (mem_d / 1.1) * (mem_d / 1.1));
                        vol_f[3 * nz + z][row + x] += mem_sig;
                    }
                }
            }
        }
    }

    // Render 3D Gaussian puncta into C1 & C2
    let inv_2sxy2 = 0.5 / (2.0 * 2.0);
    let inv_2sz2 = 0.5 / (1.4 * 1.4);
    for pk in &puncta {
        let x0 = (pk.x - 6.0).max(0.0) as usize;
        let x1 = ((pk.x + 6.0) as usize).min(w - 1);
        let y0 = (pk.y - 6.0).max(0.0) as usize;
        let y1 = ((pk.y + 6.0) as usize).min(h - 1);
        let z0 = (pk.z - 4.0).max(0.0) as usize;
        let z1 = ((pk.z + 4.0) as usize).min(nz - 1);

        for z in z0..=z1 {
            let dz = (z as f64) - pk.z;
            let wz = det_exp(-dz * dz * inv_2sz2);
            for y in y0..=y1 {
                let dy = (y as f64) - pk.y;
                let row = y * w;
                for x in x0..=x1 {
                    let dx = (x as f64) - pk.x;
                    let wxy = det_exp(-(dx * dx + dy * dy) * inv_2sxy2);
                    let g = wxy * wz;
                    if pk.amp_c1 > 0.0 {
                        vol_f[nz + z][row + x] += pk.amp_c1 * g;
                    }
                    if pk.amp_c2 > 0.0 {
                        vol_f[2 * nz + z][row + x] += pk.amp_c2 * g;
                    }
                }
            }
        }
    }

    let mut planes = Vec::with_capacity(nc * nz);
    for c in 0..nc {
        for z in 0..nz {
            let u16_buf: Vec<u16> = vol_f[c * nz + z].iter().map(|&v| clamp_u16(v)).collect();
            planes.push(ImagePlane {
                c,
                z,
                t: 0,
                width: w as u32,
                height: h as u32,
                samples_per_pixel: 1,
                source_pixel_type: PixelType::U16,
                effective_bit_depth: 16,
                pixels: PixelBuffer::U16(u16_buf),
                label: Some(format!("C{c}_Z{z}")),
            });
        }
    }

    let channels = vec![
        ChannelMeta {
            index: 0,
            id: "ch0_dapi".into(),
            name: "DAPI (Nuclei)".into(),
            color_hex: Some("#00FFFF".into()),
            excitation_nm: Some(405.0),
            emission_nm: Some(461.0),
            fluorophore: Some("DAPI".into()),
            exposure_ms: Some(120.0),
            display_min: Some(150.0),
            display_max: Some(20_000.0),
        },
        ChannelMeta {
            index: 1,
            id: "ch1_gfp".into(),
            name: "GFP (Cytoplasm + Endosomes)".into(),
            color_hex: Some("#00FF00".into()),
            excitation_nm: Some(488.0),
            emission_nm: Some(509.0),
            fluorophore: Some("EGFP".into()),
            exposure_ms: Some(200.0),
            display_min: Some(150.0),
            display_max: Some(18_000.0),
        },
        ChannelMeta {
            index: 2,
            id: "ch2_mcherry".into(),
            name: "mCherry (Puncta)".into(),
            color_hex: Some("#FF00FF".into()),
            excitation_nm: Some(561.0),
            emission_nm: Some(610.0),
            fluorophore: Some("mCherry".into()),
            exposure_ms: Some(200.0),
            display_min: Some(150.0),
            display_max: Some(18_000.0),
        },
        ChannelMeta {
            index: 3,
            id: "ch3_cy5".into(),
            name: "Cy5 (Plasma Membrane)".into(),
            color_hex: Some("#FFFF00".into()),
            excitation_nm: Some(647.0),
            emission_nm: Some(665.0),
            fluorophore: Some("Alexa Fluor 647".into()),
            exposure_ms: Some(250.0),
            display_min: Some(150.0),
            display_max: Some(16_000.0),
        },
    ];

    let total_nuc_vol_um3: f64 = cells
        .iter()
        .map(|c| (4.0 / 3.0) * PI * (c.nuc_rxy * voxel_xy).powi(2) * (c.nuc_rz * voxel_z))
        .sum();

    let mut metadata = BTreeMap::new();
    metadata.insert("fixture_id".into(), desc.id.clone());
    metadata.insert("modality".into(), "confocal_3d_zstack".into());

    let image = DecodedImage {
        format: DetectedFormat::OmeTiff,
        name: "confocal_4ch_3d_v1.ome.tif".into(),
        size_x: w as u32,
        size_y: h as u32,
        size_z: nz,
        size_c: nc,
        size_t: 1,
        dimension_order: "XYCZT".into(),
        source_pixel_type: PixelType::U16,
        effective_bit_depth: 16,
        calibration: PhysicalCalibration {
            size_x: Some(voxel_xy),
            size_y: Some(voxel_xy),
            size_z: Some(voxel_z),
            unit: "um".into(),
            time_increment_s: None,
            source: "synthetic_fixture".into(),
        },
        channels,
        pyramid_levels: Vec::new(),
        planes,
        linearization_applied: None,
        metadata,
        embedded_rois: Vec::new(),
    };

    let provenance = hash_decoded_image(&image);
    let ground_truth = serde_json::json!({
        "fixture_id": "confocal_4ch_3d_v1",
        "seed": desc.seed,
        "nuclear_count": 12,
        "total_nuclear_volume_um3": total_nuc_vol_um3,
        "voxel_size_um": [voxel_xy, voxel_xy, voxel_z],
        "z_xy_aspect_ratio": voxel_z / voxel_xy,
        "c1_puncta_count": 40,
        "c2_puncta_count": 40,
        "colocalized_puncta_count": 24,
        "expected_manders_overlap_fraction": 0.60
    });

    GeneratedFixture {
        descriptor: desc,
        image,
        companion_images: Vec::new(),
        provenance,
        companion_provenances: Vec::new(),
        ground_truth,
    }
}

// ---------------------------------------------------------------------------
// Fixture 4: multiplex_12plex_roi_v1
// ---------------------------------------------------------------------------

pub fn generate_multiplex_12plex_roi_v1() -> GeneratedFixture {
    let desc = list_fixtures().into_iter().nth(3).unwrap();
    let w = 512usize;
    let h = 512usize;
    let n = w * h;
    let px_um = 0.50_f64;
    let mut rng = deterministic_rng(desc.seed);

    const MARKERS: [(&str, &str); 12] = [
        ("DAPI", "#00FFFF"),
        ("PanCK", "#FF00FF"),
        ("Vimentin", "#00FF00"),
        ("CD45", "#FFFF00"),
        ("CD3", "#E69F00"),
        ("CD4", "#56B4E9"),
        ("CD8", "#009E73"),
        ("FOXP3", "#F0E442"),
        ("CD68", "#0072B2"),
        ("CD20", "#D55E00"),
        ("PD-L1", "#CC79A7"),
        ("Ki67", "#FFFFFF"),
    ];

    let boundary_x = |y: f64| -> f64 { 256.0 + 40.0 * det_sin(TAU * y / 512.0) };

    #[derive(Serialize)]
    struct CellGT {
        id: u32,
        x_px: f64,
        y_px: f64,
        x_um: f64,
        y_um: f64,
        radius_px: f64,
        phenotype: String,
    }

    let mut cells_gt: Vec<CellGT> = Vec::with_capacity(320);
    let mut cell_markers: Vec<[f64; 12]> = Vec::with_capacity(320);

    let place_valid = |x: f64, y: f64, existing: &[CellGT], min_d: f64| -> bool {
        existing
            .iter()
            .all(|c| det_hypot(c.x_px - x, c.y_px - y) >= min_d)
    };

    // 1. 160 Tumor cells (PanCK+) on left side of sinusoidal boundary
    for i in 0..160 {
        let mut x = 20.0;
        let mut y = 20.0;
        for _ in 0..80 {
            let cy = 12.0 + next_f64_unit(&mut rng) * 488.0;
            let bx = boundary_x(cy);
            let cx = 12.0 + next_f64_unit(&mut rng) * (bx - 22.0);
            if place_valid(cx, cy, &cells_gt, 10.5) {
                x = cx;
                y = cy;
                break;
            }
        }
        let near_margin = (boundary_x(y) - x) < 55.0;
        let ki67 = i < 56; // 35% Ki67+
        let pdl1 = if near_margin { i % 2 == 0 } else { i < 40 };
        let mut m = [0.0_f64; 12];
        m[0] = 16_000.0; // DAPI
        m[1] = 14_000.0; // PanCK
        if pdl1 {
            m[10] = 11_000.0;
        }
        if ki67 {
            m[11] = 13_000.0;
        }
        cells_gt.push(CellGT {
            id: (cells_gt.len() + 1) as u32,
            x_px: x,
            y_px: y,
            x_um: x * px_um,
            y_um: y * px_um,
            radius_px: 5.5,
            phenotype: "Tumor_PanCK".into(),
        });
        cell_markers.push(m);
    }

    // 2. 25 infiltrating CD8+ T cells within 0..25 um (0..50 px) of the tumor-stroma boundary
    for _ in 0..25 {
        let mut x = 260.0;
        let mut y = 256.0;
        for _ in 0..80 {
            let cy = 16.0 + next_f64_unit(&mut rng) * 480.0;
            let bx = boundary_x(cy);
            let cx = (bx + 4.0 + next_f64_unit(&mut rng) * 42.0).min(498.0);
            if place_valid(cx, cy, &cells_gt, 9.5) {
                x = cx;
                y = cy;
                break;
            }
        }
        let mut m = [0.0_f64; 12];
        m[0] = 15_000.0;
        m[3] = 12_000.0; // CD45
        m[4] = 13_000.0; // CD3
        m[6] = 14_000.0; // CD8
        cells_gt.push(CellGT {
            id: (cells_gt.len() + 1) as u32,
            x_px: x,
            y_px: y,
            x_um: x * px_um,
            y_um: y * px_um,
            radius_px: 4.5,
            phenotype: "CD8_T_cell".into(),
        });
        cell_markers.push(m);
    }

    // 3. 20 tightly clustered CD20+ B cells forming a TLS cluster around (395, 256) (radius ~ 48 px = 24 um)
    for _ in 0..20 {
        let mut placed = None;
        for _ in 0..300 {
            let ang = next_f64_unit(&mut rng) * TAU;
            let rad = det_sqrt(next_f64_unit(&mut rng)) * 48.0;
            let cx = 395.0 + rad * det_cos(ang);
            let cy = 256.0 + rad * det_sin(ang);
            if place_valid(cx, cy, &cells_gt, 11.5) {
                placed = Some((cx, cy));
                break;
            }
        }
        let (x, y) = placed.unwrap_or_else(|| {
            let idx = cells_gt.len() as f64;
            (
                395.0 + 46.0 * det_cos(idx * 1.1),
                256.0 + 46.0 * det_sin(idx * 1.1),
            )
        });
        let mut m = [0.0_f64; 12];
        m[0] = 15_000.0;
        m[3] = 12_500.0; // CD45
        m[9] = 15_500.0; // CD20
        cells_gt.push(CellGT {
            id: (cells_gt.len() + 1) as u32,
            x_px: x,
            y_px: y,
            x_um: x * px_um,
            y_um: y * px_um,
            radius_px: 4.5,
            phenotype: "CD20_B_cell".into(),
        });
        cell_markers.push(m);
    }

    // 4. Remaining 115 stromal/immune cells (50 Fibroblasts, 20 CD8, 20 Tregs, 25 Macrophages)
    let specs = [
        (50usize, "Stroma_Vimentin"),
        (20, "CD8_T_cell"),
        (20, "Treg_CD4_FOXP3"),
        (25, "Macrophage_CD68"),
    ];
    for (count, pheno) in specs {
        for _ in 0..count {
            let mut x = 350.0;
            let mut y = 100.0;
            for _ in 0..80 {
                let cy = 12.0 + next_f64_unit(&mut rng) * 488.0;
                let bx = boundary_x(cy);
                let cx = bx + 10.0 + next_f64_unit(&mut rng) * (496.0 - bx - 10.0);
                if place_valid(cx, cy, &cells_gt, 9.5) {
                    x = cx;
                    y = cy;
                    break;
                }
            }
            let mut m = [0.0_f64; 12];
            m[0] = 15_000.0;
            match pheno {
                "Stroma_Vimentin" => {
                    m[2] = 13_000.0;
                }
                "CD8_T_cell" => {
                    m[3] = 12_000.0;
                    m[4] = 13_000.0;
                    m[6] = 14_000.0;
                }
                "Treg_CD4_FOXP3" => {
                    m[3] = 12_000.0;
                    m[4] = 12_500.0;
                    m[5] = 13_000.0;
                    m[7] = 14_000.0;
                }
                _ => {
                    m[3] = 12_000.0;
                    m[8] = 14_500.0;
                }
            }
            cells_gt.push(CellGT {
                id: (cells_gt.len() + 1) as u32,
                x_px: x,
                y_px: y,
                x_um: x * px_um,
                y_um: y * px_um,
                radius_px: 4.8,
                phenotype: pheno.into(),
            });
            cell_markers.push(m);
        }
    }

    // Allocate 12 channels with low baseline noise and stamp each cell in its tight bbox
    let mut ch_bufs: Vec<Vec<u16>> = (0..12)
        .map(|_| {
            let mut v = vec![0u16; n];
            for px in v.iter_mut() {
                *px = clamp_u16(160.0 + 15.0 * fast_unit_noise(&mut rng));
            }
            v
        })
        .collect();

    for (cell, markers) in cells_gt.iter().zip(cell_markers.iter()) {
        let r_outer = cell.radius_px + 2.5;
        let r_nuc = cell.radius_px * 0.65;
        let x0 = (cell.x_px - r_outer).max(0.0) as usize;
        let x1 = ((cell.x_px + r_outer) as usize).min(w - 1);
        let y0 = (cell.y_px - r_outer).max(0.0) as usize;
        let y1 = ((cell.y_px + r_outer) as usize).min(h - 1);

        for y in y0..=y1 {
            let dy = (y as f64) - cell.y_px;
            let row = y * w;
            for x in x0..=x1 {
                let dx = (x as f64) - cell.x_px;
                let d = det_hypot(dx, dy);
                if d > r_outer {
                    continue;
                }
                let nuc_w = det_exp(-0.5 * (d / r_nuc).powi(2));
                let cell_w = if d <= cell.radius_px {
                    1.0
                } else {
                    det_exp(-0.5 * ((d - cell.radius_px) / 1.0).powi(2))
                };
                let idx = row + x;
                for c in 0..12 {
                    let amp = markers[c];
                    if amp > 0.0 {
                        let is_nuclear = c == 0 || c == 7 || c == 11;
                        let sig = amp * if is_nuclear { nuc_w } else { cell_w };
                        let cur = ch_bufs[c][idx] as f64;
                        ch_bufs[c][idx] = clamp_u16(cur + sig);
                    }
                }
            }
        }
    }

    let channels: Vec<ChannelMeta> = MARKERS
        .iter()
        .enumerate()
        .map(|(i, &(name, hex))| ChannelMeta {
            index: i,
            id: format!("ch{i}_{}", name.to_ascii_lowercase()),
            name: name.into(),
            color_hex: Some(hex.into()),
            excitation_nm: None,
            emission_nm: None,
            fluorophore: Some(name.into()),
            exposure_ms: Some(150.0),
            display_min: Some(120.0),
            display_max: Some(18_000.0),
        })
        .collect();

    let planes: Vec<ImagePlane> = ch_bufs
        .into_iter()
        .enumerate()
        .map(|(c, buf)| ImagePlane {
            c,
            z: 0,
            t: 0,
            width: w as u32,
            height: h as u32,
            samples_per_pixel: 1,
            source_pixel_type: PixelType::U16,
            effective_bit_depth: 16,
            pixels: PixelBuffer::U16(buf),
            label: Some(MARKERS[c].0.into()),
        })
        .collect();

    let mut metadata = BTreeMap::new();
    metadata.insert("fixture_id".into(), desc.id.clone());
    metadata.insert("modality".into(), "multiplex_if_spatial".into());

    let image = DecodedImage {
        format: DetectedFormat::OmeTiff,
        name: "multiplex_12plex_roi_v1.ome.tif".into(),
        size_x: w as u32,
        size_y: h as u32,
        size_z: 1,
        size_c: 12,
        size_t: 1,
        dimension_order: "XYCZT".into(),
        source_pixel_type: PixelType::U16,
        effective_bit_depth: 16,
        calibration: PhysicalCalibration {
            size_x: Some(px_um),
            size_y: Some(px_um),
            size_z: None,
            unit: "um".into(),
            time_increment_s: None,
            source: "synthetic_fixture".into(),
        },
        channels,
        pyramid_levels: Vec::new(),
        planes,
        linearization_applied: None,
        metadata,
        embedded_rois: Vec::new(),
    };

    let provenance = hash_decoded_image(&image);
    let cd20_coords: Vec<(f64, f64)> = cells_gt
        .iter()
        .filter(|c| c.phenotype == "CD20_B_cell")
        .map(|c| (c.x_um, c.y_um))
        .collect();

    let ground_truth = serde_json::json!({
        "fixture_id": "multiplex_12plex_roi_v1",
        "seed": desc.seed,
        "total_cells": cells_gt.len(),
        "pixel_size_um": px_um,
        "cd20_tls_cluster_center_um": [395.0 * px_um, 256.0 * px_um],
        "cd20_coords_um": cd20_coords,
        "cells": cells_gt
    });

    GeneratedFixture {
        descriptor: desc,
        image,
        companion_images: Vec::new(),
        provenance,
        companion_provenances: Vec::new(),
        ground_truth,
    }
}

// ---------------------------------------------------------------------------
// Fixture 5: assays_colony_wound_v1 (5B Scratch-Wound + 5A 6-Well Colony Plate)
// ---------------------------------------------------------------------------

pub fn generate_assays_colony_wound_v1() -> GeneratedFixture {
    let desc = list_fixtures().into_iter().nth(4).unwrap();
    let mut rng = deterministic_rng(desc.seed);

    // --- 5B: Scratch-Wound Time-Lapse (512 x 512 x 13 T, u8, dt = 2h, 0..24h) ---
    let ww = 512usize;
    let wh = 512usize;
    let nt = 13usize;
    let mut wound_planes = Vec::with_capacity(nt);
    let mut expected_widths_px = Vec::with_capacity(nt);
    let mut expected_closures = Vec::with_capacity(nt);

    // Linear gap closure from W(0) = 180 px to W(24h) = 18 px (exact 90.0% closure, v_front = 3.375 px/h)
    for t in 0..nt {
        let time_h = (t as f64) * 2.0;
        let width_px = 180.0 - 6.75 * time_h;
        let half_w = 0.5 * width_px;
        expected_widths_px.push(width_px);
        expected_closures.push(100.0 * (1.0 - width_px / 180.0));

        let mut frame = vec![0u8; ww * wh];
        for y in 0..wh {
            let row = y * ww;
            // Slight natural edge waviness (±2 px)
            let edge_jit = 2.0 * det_sin(TAU * (y as f64) / 128.0 + (t as f64) * 0.3);
            for x in 0..ww {
                let dist_center = ((x as f64) - 256.0).abs();
                let val = if dist_center > half_w + edge_jit {
                    // Confluent phase-contrast granular cell monolayer (high spatial texture SD ~ 36)
                    let cell_tex = 22.0
                        * det_sin((x as f64) * 0.65 + (y as f64) * 0.35)
                        * det_cos((y as f64) * 0.65 - (x as f64) * 0.25);
                    132.0 + cell_tex + 28.0 * fast_unit_noise(&mut rng)
                } else {
                    // Optically smooth cell-free scratch gap (low texture SD ~ 2)
                    132.0 + 2.0 * fast_unit_noise(&mut rng)
                };
                frame[row + x] = clamp_u8(val);
            }
        }
        wound_planes.push(ImagePlane {
            c: 0,
            z: 0,
            t,
            width: ww as u32,
            height: wh as u32,
            samples_per_pixel: 1,
            source_pixel_type: PixelType::U8,
            effective_bit_depth: 8,
            pixels: PixelBuffer::U8(frame),
            label: Some(format!("t={}h", t * 2)),
        });
    }

    let mut w_meta = BTreeMap::new();
    w_meta.insert("fixture_id".into(), desc.id.clone());
    w_meta.insert("sub_fixture".into(), "scratch_wound_timelapse".into());

    let wound_image = DecodedImage {
        format: DetectedFormat::OmeTiff,
        name: "assays_scratch_wound_v1.ome.tif".into(),
        size_x: ww as u32,
        size_y: wh as u32,
        size_z: 1,
        size_c: 1,
        size_t: nt,
        dimension_order: "XYCZT".into(),
        source_pixel_type: PixelType::U8,
        effective_bit_depth: 8,
        calibration: PhysicalCalibration {
            size_x: Some(1.0),
            size_y: Some(1.0),
            size_z: None,
            unit: "um".into(),
            time_increment_s: Some(7200.0),
            source: "synthetic_fixture".into(),
        },
        channels: vec![ChannelMeta {
            index: 0,
            id: "ch0_phase".into(),
            name: "Phase Contrast".into(),
            color_hex: Some("#FFFFFF".into()),
            excitation_nm: None,
            emission_nm: None,
            fluorophore: None,
            exposure_ms: Some(40.0),
            display_min: Some(0.0),
            display_max: Some(255.0),
        }],
        pyramid_levels: Vec::new(),
        planes: wound_planes,
        linearization_applied: None,
        metadata: w_meta,
        embedded_rois: Vec::new(),
    };

    // --- 5A: 6-Well Clonogenic Colony Formation Plate (900 x 600 u8 brightfield crystal violet) ---
    let pw = 900usize;
    let ph = 600usize;
    let mut plate = vec![240u8; pw * ph];

    let well_centers = [
        (150.0, 150.0, "A1", 0.0, 180usize, true),
        (450.0, 150.0, "A2", 0.1, 165, false),
        (750.0, 150.0, "A3", 0.3, 128, false),
        (150.0, 450.0, "B1", 1.0, 72, false),
        (450.0, 450.0, "B2", 3.0, 24, false),
        (750.0, 450.0, "B3", 10.0, 5, false),
    ];
    let well_radius = 125.0_f64;

    // Render plate exterior + subtle well-rim meniscus shadow + interior background
    for y in 0..ph {
        let row = y * pw;
        for x in 0..pw {
            let mut best_d = f64::INFINITY;
            for &(wx, wy, _, _, _, _) in &well_centers {
                let d = det_hypot((x as f64) - wx, (y as f64) - wy);
                if d < best_d {
                    best_d = d;
                }
            }
            let base = if best_d > well_radius {
                210.0 // plastic plate deck
            } else if best_d > well_radius * 0.93 {
                125.0 // dark meniscus rim shadow (excluded by 8% erosion!)
            } else {
                238.0 - 4.0 * (best_d / well_radius)
            };
            plate[row + x] = clamp_u8(base + 2.0 * fast_unit_noise(&mut rng));
        }
    }

    // Place exact ground-truth colonies cleanly inside 0.85 * R with controlled spacing
    let mut actual_counts = Vec::with_capacity(6);
    for &(wx, wy, _wid, _dose, target_cnt, _) in &well_centers {
        let max_r_place = well_radius * 0.84;
        let col_r = 4.2_f64;
        let mut placed: Vec<(f64, f64, f64)> = Vec::with_capacity(target_cnt);

        // First lay out jittered hex/grid candidates inside well so all 180 fit cleanly
        let step = 13.8_f64;
        let mut grid_cands = Vec::new();
        let mut gy = -max_r_place;
        let mut row_i = 0usize;
        while gy <= max_r_place {
            let x_off = if row_i % 2 == 1 { step * 0.5 } else { 0.0 };
            let mut gx = -max_r_place + x_off;
            while gx <= max_r_place {
                let jx = gx + (next_f64_unit(&mut rng) - 0.5) * 2.2;
                let jy = gy + (next_f64_unit(&mut rng) - 0.5) * 2.2;
                if det_hypot(jx, jy) <= max_r_place - col_r {
                    grid_cands.push((wx + jx, wy + jy));
                }
                gx += step;
            }
            gy += step * 0.866;
            row_i += 1;
        }
        crate::math::deterministic_shuffle(&mut rng, &mut grid_cands);
        for &(cx, cy) in grid_cands.iter().take(target_cnt) {
            placed.push((cx, cy, col_r));
        }

        // Stamp crystal-violet stained dark colonies onto plate
        for &(cx, cy, r) in &placed {
            let x0 = (cx - r - 1.0).max(0.0) as usize;
            let x1 = ((cx + r + 1.0) as usize).min(pw - 1);
            let y0 = (cy - r - 1.0).max(0.0) as usize;
            let y1 = ((cy + r + 1.0) as usize).min(ph - 1);
            for y in y0..=y1 {
                let dy = (y as f64) - cy;
                for x in x0..=x1 {
                    let dx = (x as f64) - cx;
                    let d = det_hypot(dx, dy);
                    if d <= r {
                        // Darker core toward center (crystal violet OD)
                        let intensity = 48.0 + 35.0 * (d / r);
                        let cur = plate[y * pw + x] as f64;
                        plate[y * pw + x] = clamp_u8(cur.min(intensity));
                    }
                }
            }
        }
        actual_counts.push(placed.len());
    }

    let mut p_meta = BTreeMap::new();
    p_meta.insert("fixture_id".into(), desc.id.clone());
    p_meta.insert("sub_fixture".into(), "clonogenic_6well_plate".into());

    let plate_image = DecodedImage {
        format: DetectedFormat::Tiff,
        name: "assays_colony_6well_v1.tif".into(),
        size_x: pw as u32,
        size_y: ph as u32,
        size_z: 1,
        size_c: 1,
        size_t: 1,
        dimension_order: "XYCZT".into(),
        source_pixel_type: PixelType::U8,
        effective_bit_depth: 8,
        calibration: PhysicalCalibration {
            size_x: Some(100.0),
            size_y: Some(100.0),
            size_z: None,
            unit: "um".into(),
            time_increment_s: None,
            source: "synthetic_fixture".into(),
        },
        channels: vec![ChannelMeta {
            index: 0,
            id: "ch0_brightfield".into(),
            name: "Crystal Violet Brightfield".into(),
            color_hex: Some("#FFFFFF".into()),
            excitation_nm: None,
            emission_nm: None,
            fluorophore: None,
            exposure_ms: Some(15.0),
            display_min: Some(0.0),
            display_max: Some(255.0),
        }],
        pyramid_levels: Vec::new(),
        planes: vec![ImagePlane {
            c: 0,
            z: 0,
            t: 0,
            width: pw as u32,
            height: ph as u32,
            samples_per_pixel: 1,
            source_pixel_type: PixelType::U8,
            effective_bit_depth: 8,
            pixels: PixelBuffer::U8(plate),
            label: Some("6-Well Colony Plate".into()),
        }],
        linearization_applied: None,
        metadata: p_meta,
        embedded_rois: Vec::new(),
    };

    let provenance = hash_decoded_image(&wound_image);
    let plate_prov = hash_decoded_image(&plate_image);

    let wells_gt: Vec<serde_json::Value> = well_centers
        .iter()
        .zip(actual_counts.iter())
        .map(|(&(cx, cy, wid, dose, _, is_ctrl), &cnt)| {
            serde_json::json!({
                "well_id": wid,
                "center_x": cx,
                "center_y": cy,
                "radius_px": well_radius,
                "dose_uM": dose,
                "seeded_cells": 250.0,
                "is_control": is_ctrl,
                "expected_colony_count": cnt
            })
        })
        .collect();

    let ground_truth = serde_json::json!({
        "fixture_id": "assays_colony_wound_v1",
        "seed": desc.seed,
        "scratch_wound": {
            "dt_hours": 2.0,
            "expected_widths_px": expected_widths_px,
            "expected_pct_closure": expected_closures,
            "expected_final_closure_pct": 90.0,
            "expected_front_velocity_px_per_h": 3.375
        },
        "colony_plate": {
            "wells": wells_gt,
            "expected_ic50_uM": 0.85
        }
    });

    GeneratedFixture {
        descriptor: desc,
        image: wound_image,
        companion_images: vec![plate_image],
        provenance,
        companion_provenances: vec![plate_prov],
        ground_truth,
    }
}

/// Fixture 6: Deterministic Brightfield H-DAB IHC Histology Tissue Section (`256x256 RGB uint8`)
/// with unstained white slide glass margins, light Hematoxylin stroma, and 36 nuclei spanning
/// exact ground-truth `0 / 1+ / 2+ / 3+` DAB Optical Density tiers (`H-Score = 150.0`,
/// `75%` nuclear positive, `Allred = 7`).
pub fn generate_histology_hdab_v1() -> GeneratedFixture {
    let desc = FixtureDescriptor {
        id: "histology_hdab_v1".into(),
        title: "Brightfield H-DAB IHC Tissue Section (Ground-Truth H-Score & Allred)".into(),
        description: "256x256 RGB uint8 brightfield H-DAB slide (0.50 um/px) with unstained white glass border, Hematoxylin stroma, and 36 nuclei across exact 0/1+/2+/3+ DAB OD tiers (expected Nuclear H-Score = 150, Allred = 7).".into(),
        recommended_mode: "brightfield_histology".into(),
        seed: 0x4844_4142_0006,
        dimensions_summary: "256x256 RGB uint8".into(),
    };

    let w = 256usize;
    let h = 256usize;
    let mut rng = deterministic_rng(desc.seed);
    let (cols, _) = crate::histology::stain_vectors(crate::histology::StainPreset::HDab);
    let wp = [246.0_f64, 246.0, 246.0];

    // 36 well-separated nuclei in a 6x6 grid inside tissue region [28..228)^2:
    // 9 negative (0), 9 weak (1+), 9 moderate (2+), 9 strong (3+) => exact H-Score = 150.0
    let mut nucs = Vec::with_capacity(36);
    for idx in 0..36usize {
        let gx = idx % 6;
        let gy = idx / 6;
        let tier = idx % 4;
        let dab_od = match tier {
            0 => 0.02,
            1 => 0.20,
            2 => 0.45,
            _ => 0.85,
        };
        let cx = 44.0 + (gx as f64) * 33.0 + (next_f64_unit(&mut rng) - 0.5) * 3.0;
        let cy = 44.0 + (gy as f64) * 33.0 + (next_f64_unit(&mut rng) - 0.5) * 3.0;
        nucs.push((cx, cy, 6.5_f64, dab_od, tier));
    }

    let mut rgb = vec![0u8; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let in_tissue = (28..228).contains(&x) && (28..228).contains(&y);
            let idx3 = (y * w + x) * 3;
            if !in_tissue {
                let n0 = fast_unit_noise(&mut rng) * 0.8;
                rgb[idx3] = clamp_u8(wp[0] + n0);
                rgb[idx3 + 1] = clamp_u8(wp[1] + n0);
                rgb[idx3 + 2] = clamp_u8(wp[2] + n0);
                continue;
            }
            let mut h_od = 0.11 + 0.01 * det_sin((x as f64) * 0.09) * det_cos((y as f64) * 0.09);
            let mut dab_od = 0.01;
            for &(cx, cy, rad, d_od, _) in &nucs {
                if det_hypot((x as f64) - cx, (y as f64) - cy) <= rad {
                    h_od = 0.55;
                    dab_od = d_od;
                    break;
                }
            }
            let od_r = cols[0][0] * h_od + cols[1][0] * dab_od;
            let od_g = cols[0][1] * h_od + cols[1][1] * dab_od;
            let od_b = cols[0][2] * h_od + cols[1][2] * dab_od;
            let noise = fast_unit_noise(&mut rng) * 0.6;
            rgb[idx3] = clamp_u8(wp[0] * crate::math::det_pow(10.0, -od_r) + noise);
            rgb[idx3 + 1] = clamp_u8(wp[1] * crate::math::det_pow(10.0, -od_g) + noise);
            rgb[idx3 + 2] = clamp_u8(wp[2] * crate::math::det_pow(10.0, -od_b) + noise);
        }
    }

    let plane = ImagePlane {
        c: 0,
        z: 0,
        t: 0,
        width: w as u32,
        height: h as u32,
        samples_per_pixel: 3,
        source_pixel_type: PixelType::U8,
        effective_bit_depth: 8,
        pixels: PixelBuffer::U8(rgb),
        label: Some("Brightfield_H_DAB_RGB".into()),
    };

    let channels = vec![
        ChannelMeta {
            index: 0,
            id: "r".into(),
            name: "Red".into(),
            color_hex: Some("#FF0000".into()),
            excitation_nm: None,
            emission_nm: None,
            fluorophore: None,
            exposure_ms: None,
            display_min: Some(0.0),
            display_max: Some(255.0),
        },
        ChannelMeta {
            index: 1,
            id: "g".into(),
            name: "Green".into(),
            color_hex: Some("#00FF00".into()),
            excitation_nm: None,
            emission_nm: None,
            fluorophore: None,
            exposure_ms: None,
            display_min: Some(0.0),
            display_max: Some(255.0),
        },
        ChannelMeta {
            index: 2,
            id: "b".into(),
            name: "Blue".into(),
            color_hex: Some("#0000FF".into()),
            excitation_nm: None,
            emission_nm: None,
            fluorophore: None,
            exposure_ms: None,
            display_min: Some(0.0),
            display_max: Some(255.0),
        },
    ];

    let mut metadata = BTreeMap::new();
    metadata.insert("fixture_id".into(), desc.id.clone());
    metadata.insert("modality".into(), "brightfield_histology".into());
    metadata.insert("stain_preset".into(), "hdab".into());

    let image = DecodedImage {
        format: DetectedFormat::Tiff,
        name: desc.id.clone(),
        size_x: w as u32,
        size_y: h as u32,
        size_z: 1,
        size_c: 3,
        size_t: 1,
        dimension_order: "XYCZT".into(),
        source_pixel_type: PixelType::U8,
        effective_bit_depth: 8,
        calibration: PhysicalCalibration {
            size_x: Some(0.50),
            size_y: Some(0.50),
            size_z: None,
            unit: "um".into(),
            time_increment_s: None,
            source: "synthetic_ground_truth".into(),
        },
        channels,
        pyramid_levels: Vec::new(),
        planes: vec![plane],
        linearization_applied: None,
        metadata,
        embedded_rois: Vec::new(),
    };
    let provenance = hash_decoded_image(&image);

    let ground_truth = serde_json::json!({
        "fixture_id": "histology_hdab_v1",
        "seed": desc.seed,
        "stain_preset": "hdab",
        "expected_tissue_area_px": 200 * 200,
        "expected_nuclei_count": 36,
        "expected_nuclear_tier_counts": [9, 9, 9, 9],
        "expected_nuclear_positive_pct": 75.0,
        "expected_nuclear_h_score": 150.0,
        "expected_allred_score": 7
    });

    GeneratedFixture {
        descriptor: desc,
        image,
        companion_images: Vec::new(),
        provenance,
        companion_provenances: Vec::new(),
        ground_truth,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::assays::{
        quantify_clonogenic_plate, quantify_scratch_wound_series, ColonyAssayParams,
        ScratchWoundParams, WellSpec,
    };
    use crate::blot::{
        fit_mw_calibration, local_lane_border_median, normalize_blot, BlotLaneInput, BorderMode,
        MwModelKind, NormalizationMode,
    };
    use crate::histogram::{detect_saturation, SaturationSeverity};
    use crate::math::pixel_buffer_to_f64;
    use crate::microscopy::{compute_colocalization, ColocalizationParams};
    use crate::spatial::compute_ripley_k_l;

    #[test]
    fn test_all_5_fixtures_deterministic_and_end_to_end_ground_truth() {
        assert_eq!(list_fixtures().len(), 5);

        // 1. Western blot fixture: exact determinism + saturation + TPN + dilution linearity
        let wb1 = generate_western_blot_dilution_v1();
        let wb2 = generate_fixture("western_blot_dilution_v1").unwrap();
        assert_eq!(wb1.provenance, wb2.provenance);
        let sat = detect_saturation(&wb1.image.planes[0].pixels, 1024, 768, 16);
        assert_eq!(sat.severity, SaturationSeverity::Saturated);
        assert_eq!(sat.saturated_pixel_count, 192);

        let c0 = pixel_buffer_to_f64(&wb1.image.planes[0].pixels);
        let c1 = pixel_buffer_to_f64(&wb1.image.planes[1].pixels);
        let centers = [224usize, 338, 452, 566, 680];
        let y_tgt = det_round(wb1.ground_truth["target_y_px"].as_f64().unwrap()) as usize;
        let y_g = det_round(wb1.ground_truth["gapdh_y_px"].as_f64().unwrap()) as usize;
        let mut lane_inputs = Vec::new();
        for (idx, &cx) in centers.iter().enumerate() {
            let t_res = local_lane_border_median(
                &c0,
                1024,
                768,
                cx - 34,
                y_tgt - 22,
                cx + 34,
                y_tgt + 22,
                4,
                BorderMode::TopBottom,
                50.0,
            )
            .unwrap();
            let g_res = local_lane_border_median(
                &c1,
                1024,
                768,
                cx - 34,
                y_g - 20,
                cx + 34,
                y_g + 20,
                4,
                BorderMode::TopBottom,
                50.0,
            )
            .unwrap();
            lane_inputs.push(BlotLaneInput {
                lane_index: idx + 2,
                sample_id: format!("D{}", idx + 1),
                condition: "Dilution".into(),
                is_control: idx == 0,
                target_signal: t_res.net_signal,
                normalizer_signal: g_res.net_signal,
            });
        }
        let norm = normalize_blot(&lane_inputs, NormalizationMode::TotalProteinMax).unwrap();
        // Lane 4 (index 2 in dilution series) had 1.05x load; normalized ratio must restore 0.250!
        assert!(
            (norm.lanes[2].relative_fold_change - 0.25).abs() < 0.015,
            "got lane 4 ratio {}",
            norm.lanes[2].relative_fold_change
        );

        // MW ladder calibration R^2 >= 0.9999
        let ladder_arr = wb1.ground_truth["ladder_bands_kda_y"].as_array().unwrap();
        let stds: Vec<(f64, f64)> = ladder_arr
            .iter()
            .map(|item| {
                let kda = item[0].as_f64().unwrap();
                let y = item[1].as_f64().unwrap();
                ((y - 50.0) / 700.0, kda)
            })
            .collect();
        let cal = fit_mw_calibration(&stds, MwModelKind::LogLinear, "kDa").unwrap();
        assert!(cal.r_squared > 0.9999);

        // 2. DNA gel fixture determinism
        let gel = generate_dna_gel_digest_v1();
        assert_eq!(
            gel.provenance,
            generate_fixture("dna_gel_digest_v1").unwrap().provenance
        );

        // 3. Confocal 4ch 3D fixture: colocalization ground truth on mid-Z slice
        let conf = generate_confocal_4ch_3d_v1();
        assert_eq!(conf.image.planes.len(), 64);
        let z_mid = 7usize;
        let c1_mid = pixel_buffer_to_f64(&conf.image.planes[16 + z_mid].pixels);
        let c2_mid = pixel_buffer_to_f64(&conf.image.planes[2 * 16 + z_mid].pixels);
        let coloc = compute_colocalization(
            &c1_mid,
            &c2_mid,
            256,
            256,
            None,
            &ColocalizationParams {
                psf_block_size_px: Some(4),
                n_permutations: 50,
                seed: 42,
                manual_thresholds: None,
            },
        )
        .unwrap();
        assert!(coloc.pearson_r > 0.45, "got pearson_r={}", coloc.pearson_r);
        assert!(coloc.costes_p_value < 0.05);

        // 4. Multiplex 12-plex fixture: CD20+ TLS cluster Ripley Besag L > 0
        let mpx = generate_multiplex_12plex_roi_v1();
        assert_eq!(mpx.image.planes.len(), 12);
        let cd20_pts: Vec<(f64, f64)> = mpx.ground_truth["cd20_coords_um"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| (p[0].as_f64().unwrap(), p[1].as_f64().unwrap()))
            .collect();
        let full_mask = vec![true; 512 * 512];
        let rip = compute_ripley_k_l(
            &cd20_pts,
            None,
            &full_mask,
            512,
            512,
            0.5,
            &[10.0, 20.0, 30.0],
            None,
            0,
            42,
        )
        .unwrap();
        assert!(
            rip.curve[1].l_centered > 15.0,
            "CD20 TLS must be strongly clustered, got L={}",
            rip.curve[1].l_centered
        );

        // 5. Assays fixture: scratch-wound velocity + 6-well clonogenic colony counts
        let assays = generate_assays_colony_wound_v1();
        let wound_f64: Vec<Vec<f64>> = assays
            .image
            .planes
            .iter()
            .map(|p| pixel_buffer_to_f64(&p.pixels))
            .collect();
        let wound_refs: Vec<&[f64]> = wound_f64.iter().map(|v| v.as_slice()).collect();
        let w_rep = quantify_scratch_wound_series(
            &wound_refs,
            512,
            512,
            &ScratchWoundParams {
                texture_half_window_px: 5,
                pixel_size_um: 1.0,
                dt_hours: 2.0,
                locked_texture_threshold: None,
            },
        )
        .unwrap();
        assert!(
            (w_rep.front_velocity_px_per_h - 3.375).abs() < 0.35,
            "got v_front={}",
            w_rep.front_velocity_px_per_h
        );
        assert!(
            (w_rep.final_pct_closure - 90.0).abs() < 6.0,
            "got closure={}%",
            w_rep.final_pct_closure
        );

        let plate_f64 = pixel_buffer_to_f64(&assays.companion_images[0].planes[0].pixels);
        let wells_json = assays.ground_truth["colony_plate"]["wells"]
            .as_array()
            .unwrap();
        let well_specs: Vec<WellSpec> = wells_json
            .iter()
            .map(|w| WellSpec {
                well_id: w["well_id"].as_str().unwrap().into(),
                center_x: w["center_x"].as_f64().unwrap(),
                center_y: w["center_y"].as_f64().unwrap(),
                radius_px: w["radius_px"].as_f64().unwrap(),
                dose: w["dose_uM"].as_f64().unwrap(),
                seeded_cells: w["seeded_cells"].as_f64().unwrap(),
                is_control: w["is_control"].as_bool().unwrap(),
            })
            .collect();
        let p_rep = quantify_clonogenic_plate(
            &plate_f64,
            900,
            600,
            &well_specs,
            &ColonyAssayParams {
                rim_erosion_fraction: 0.08,
                dark_colonies_on_light_bg: true,
                polarity: None,
                min_colony_area_px: 8,
                h_maxima_h: 1.2,
                manual_threshold: None,
                pixel_size_mm: 0.1,
            },
        )
        .unwrap();
        for (res, gt) in p_rep.wells.iter().zip(wells_json.iter()) {
            let expected = gt["expected_colony_count"].as_u64().unwrap() as usize;
            let err = res.colony_count.abs_diff(expected);
            let allowed = (expected / 20).max(2);
            assert!(
                err <= allowed,
                "well {} got {} colonies vs expected {}",
                res.well_id,
                res.colony_count,
                expected
            );
        }
    }
}
