//! Dedicated WASM exports for Wave V2-4 Track 4B (TEM/SEM EM & Physiology/Behavior/Bioeng):
//! - EM Suite: Mitochondria & ER–Mito contacts, Myelin g-ratio, Vesicles/Nanoparticles, 2D FFT d-spacing
//! - Physiology Suite: Beat kinetics, Arena behavior, WHO/CASA motility, Dendritic spines,
//!   Miniscope CNMF-lite, Plant root/leaf morphology, Microfluidic droplets, Sessile-drop contact angle

use js_sys::{Float32Array, Uint32Array, Uint8Array};
use pixelogy_engine::em::{
    analyze_em_mitochondria, analyze_fft_d_spacing, analyze_myelin_gratio,
    analyze_vesicles_nanoparticles, EmMitoParams, FftDSpacingParams, FftDSpacingReport,
    LatticePeak, MyelinGRatioParams, RadialProfileBin, VesicleNanoparticleParams,
    VesicleNanoparticleReport, VesicleParticle,
};
use pixelogy_engine::physiology::{
    analyze_arena_behavior, analyze_beat_kinetics, analyze_casa_motility,
    analyze_casa_motility_from_stack, analyze_contact_angle, analyze_dendritic_spines,
    analyze_microfluidic_droplets, analyze_plant_morphology, extract_miniscope_footprints,
    ArenaBehaviorParams, ArenaBehaviorReport, ArenaFramePoint, ArenaZone, ArenaZoneStats,
    BeatKineticsParams, CasaParams, CasaStackParams, CasaTrackInput, ContactAngleParams,
    DendriticSpineParams, DropletMetrics, EncapsulationSummary, LeafBackgroundMode,
    MicrofluidicDropletParams, MicrofluidicDropletReport, MiniscopeCnmfParams, MiniscopeCnmfReport,
    MiniscopeComponent, PlantMorphologyParams, PlantMorphologyReport, PlantRootReport,
};
use serde::{Deserialize, Serialize};
use wasm_bindgen::prelude::*;

fn to_js_err(err: impl std::fmt::Display) -> JsValue {
    JsValue::from_str(&err.to_string())
}

fn deep_merge_json(base: &mut serde_json::Value, overlay: serde_json::Value) {
    match (base, overlay) {
        (serde_json::Value::Object(base_map), serde_json::Value::Object(overlay_map)) => {
            for (k, v) in overlay_map {
                match base_map.get_mut(&k) {
                    Some(existing) => deep_merge_json(existing, v),
                    None => {
                        base_map.insert(k, v);
                    }
                }
            }
        }
        (slot, value) => {
            *slot = value;
        }
    }
}

fn parse_partial_params<T>(raw: Option<String>) -> Result<T, JsValue>
where
    T: Serialize + serde::de::DeserializeOwned + Default,
{
    let mut base = serde_json::to_value(T::default()).map_err(to_js_err)?;
    if let Some(text) = raw {
        if !text.trim().is_empty() {
            let overlay: serde_json::Value = serde_json::from_str(&text).map_err(to_js_err)?;
            deep_merge_json(&mut base, overlay);
        }
    }
    serde_json::from_value(base).map_err(to_js_err)
}

// ---------------------------------------------------------------------------
// 1. EM Suite: Mitochondria, Myelin g-Ratio, Vesicles/Nanoparticles, FFT d-Spacing
// ---------------------------------------------------------------------------

/// Run EM mitochondria morphometry and optional ER–mitochondria contact analysis.
#[wasm_bindgen]
pub fn run_em_mitochondria_json(
    mito_mask: &[u32],
    er_mask: Option<Vec<u8>>,
    width: usize,
    height: usize,
    params_json: Option<String>,
) -> Result<String, JsValue> {
    let planes = 1 + usize::from(er_mask.is_some());
    crate::check_wasm_buffer_budget(width, height, planes, 1).map_err(to_js_err)?;
    let params: EmMitoParams = parse_partial_params(params_json)?;
    let report = analyze_em_mitochondria(mito_mask, er_mask.as_deref(), width, height, &params)
        .map_err(to_js_err)?;
    serde_json::to_string(&report).map_err(to_js_err)
}

/// Run EM myelin g-ratio analysis on concentric inner-axon and outer-myelin masks.
#[wasm_bindgen]
pub fn run_myelin_gratio_json(
    axon_mask: &[u32],
    myelin_mask: &[u32],
    width: usize,
    height: usize,
    params_json: Option<String>,
) -> Result<String, JsValue> {
    crate::check_wasm_buffer_budget(width, height, 2, 1).map_err(to_js_err)?;
    let params: MyelinGRatioParams = parse_partial_params(params_json)?;
    let report =
        analyze_myelin_gratio(axon_mask, myelin_mask, width, height, &params).map_err(to_js_err)?;
    serde_json::to_string(&report).map_err(to_js_err)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct VesicleNanoparticleReportJson {
    width: usize,
    height: usize,
    nm_per_px: f64,
    threshold_used: f64,
    particle_count: usize,
    d10_nm: f64,
    d50_nm: f64,
    d90_nm: f64,
    span: f64,
    mean_diameter_nm: f64,
    std_diameter_nm: f64,
    cv_pct: f64,
    pdi: f64,
    mean_nnd_nm: Option<f64>,
    std_nnd_nm: Option<f64>,
    median_nnd_nm: Option<f64>,
    particles: Vec<VesicleParticle>,
    labels_sha256: String,
    report_sha256: String,
}

/// Zero-base64 handle to watershed-split vesicle / nanoparticle segmentation and size distribution.
#[wasm_bindgen]
pub struct WasmVesicleNanoparticleResult {
    inner: VesicleNanoparticleReport,
}

#[wasm_bindgen]
impl WasmVesicleNanoparticleResult {
    pub fn width(&self) -> usize {
        self.inner.width
    }

    pub fn height(&self) -> usize {
        self.inner.height
    }

    pub fn particle_count(&self) -> usize {
        self.inner.particle_count
    }

    pub fn labels_u32(&self) -> Uint32Array {
        Uint32Array::from(self.inner.labels.as_slice())
    }

    pub fn report_json(&self) -> Result<String, JsValue> {
        let rep = VesicleNanoparticleReportJson {
            width: self.inner.width,
            height: self.inner.height,
            nm_per_px: self.inner.nm_per_px,
            threshold_used: self.inner.threshold_used,
            particle_count: self.inner.particle_count,
            d10_nm: self.inner.d10_nm,
            d50_nm: self.inner.d50_nm,
            d90_nm: self.inner.d90_nm,
            span: self.inner.span,
            mean_diameter_nm: self.inner.mean_diameter_nm,
            std_diameter_nm: self.inner.std_diameter_nm,
            cv_pct: self.inner.cv_pct,
            pdi: self.inner.pdi,
            mean_nnd_nm: self.inner.mean_nnd_nm,
            std_nnd_nm: self.inner.std_nnd_nm,
            median_nnd_nm: self.inner.median_nnd_nm,
            particles: self.inner.particles.clone(),
            labels_sha256: self.inner.labels_sha256.clone(),
            report_sha256: self.inner.report_sha256.clone(),
        };
        serde_json::to_string(&rep).map_err(to_js_err)
    }
}

/// Run watershed-split vesicle / nanoparticle segmentation and diameter distribution analysis.
#[wasm_bindgen]
pub fn run_vesicles_nanoparticles_wasm(
    image: &[f32],
    width: usize,
    height: usize,
    params_json: Option<String>,
) -> Result<WasmVesicleNanoparticleResult, JsValue> {
    crate::check_wasm_buffer_budget(width, height, 1, 1).map_err(to_js_err)?;
    let params: VesicleNanoparticleParams = parse_partial_params(params_json)?;
    let inner = analyze_vesicles_nanoparticles(image, width, height, &params).map_err(to_js_err)?;
    Ok(WasmVesicleNanoparticleResult { inner })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct FftDSpacingReportJson {
    width: usize,
    height: usize,
    nm_per_px: f64,
    nyquist_inv_nm: f64,
    primary_d_spacing_nm: Option<f64>,
    primary_d_spacing_angstrom: Option<f64>,
    peaks: Vec<LatticePeak>,
    radial_profile: Vec<RadialProfileBin>,
    report_sha256: String,
}

/// Zero-base64 handle to 2D Hann-windowed FFT crystallographic lattice d-spacing result.
#[wasm_bindgen]
pub struct WasmFftDSpacingResult {
    inner: FftDSpacingReport,
}

#[wasm_bindgen]
impl WasmFftDSpacingResult {
    pub fn width(&self) -> usize {
        self.inner.width
    }

    pub fn height(&self) -> usize {
        self.inner.height
    }

    pub fn power_spectrum_log_f32(&self) -> Float32Array {
        Float32Array::from(self.inner.power_spectrum_log.as_slice())
    }

    pub fn report_json(&self) -> Result<String, JsValue> {
        let rep = FftDSpacingReportJson {
            width: self.inner.width,
            height: self.inner.height,
            nm_per_px: self.inner.nm_per_px,
            nyquist_inv_nm: self.inner.nyquist_inv_nm,
            primary_d_spacing_nm: self.inner.primary_d_spacing_nm,
            primary_d_spacing_angstrom: self.inner.primary_d_spacing_angstrom,
            peaks: self.inner.peaks.clone(),
            radial_profile: self.inner.radial_profile.clone(),
            report_sha256: self.inner.report_sha256.clone(),
        };
        serde_json::to_string(&rep).map_err(to_js_err)
    }
}

/// Run 2D Hann-windowed FFT radial profile lattice d-spacing analysis.
#[wasm_bindgen]
pub fn run_fft_d_spacing_wasm(
    image: &[f32],
    width: usize,
    height: usize,
    params_json: Option<String>,
) -> Result<WasmFftDSpacingResult, JsValue> {
    crate::check_wasm_buffer_budget(width, height, 1, 1).map_err(to_js_err)?;
    let params: FftDSpacingParams = parse_partial_params(params_json)?;
    let inner = analyze_fft_d_spacing(image, width, height, &params).map_err(to_js_err)?;
    Ok(WasmFftDSpacingResult { inner })
}

// ---------------------------------------------------------------------------
// 2. Physiology, Behavior, Neuro, Miniscope, Plant & Microfluidics
// ---------------------------------------------------------------------------

/// Run cardiomyocyte / cilia beat-frequency and contraction kinetics on a `(T, H, W)` stack.
#[wasm_bindgen]
pub fn run_beat_kinetics_json(
    frames: &[f32],
    frame_count: usize,
    width: usize,
    height: usize,
    params_json: Option<String>,
) -> Result<String, JsValue> {
    let bps = if frame_count > 1 { 4 } else { 1 };
    crate::check_wasm_buffer_budget(width, height, frame_count.max(1), bps).map_err(to_js_err)?;
    let params: BeatKineticsParams = parse_partial_params(params_json)?;
    let report =
        analyze_beat_kinetics(frames, frame_count, width, height, &params).map_err(to_js_err)?;
    serde_json::to_string(&report).map_err(to_js_err)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ArenaBehaviorReportJson {
    frame_count: usize,
    width: usize,
    height: usize,
    fps: f64,
    px_per_cm: f64,
    duration_s: f64,
    detected_frames: usize,
    #[serde(default)]
    insufficient_detection: bool,
    total_distance_px: f64,
    total_distance_cm: f64,
    mean_speed_cm_s: f64,
    max_speed_cm_s: f64,
    freezing_frames: usize,
    freezing_time_s: f64,
    freezing_pct: f64,
    trajectory: Vec<ArenaFramePoint>,
    zone_stats: Vec<ArenaZoneStats>,
    report_sha256: String,
}

/// Zero-base64 handle to overhead arena behavior tracking + 2D occupancy heatmap.
#[wasm_bindgen]
pub struct WasmArenaBehaviorResult {
    inner: ArenaBehaviorReport,
}

#[wasm_bindgen]
impl WasmArenaBehaviorResult {
    pub fn width(&self) -> usize {
        self.inner.width
    }

    pub fn height(&self) -> usize {
        self.inner.height
    }

    pub fn occupancy_heatmap_f32(&self) -> Float32Array {
        Float32Array::from(self.inner.occupancy_heatmap.as_slice())
    }

    pub fn report_json(&self) -> Result<String, JsValue> {
        let rep = ArenaBehaviorReportJson {
            frame_count: self.inner.frame_count,
            width: self.inner.width,
            height: self.inner.height,
            fps: self.inner.fps,
            px_per_cm: self.inner.px_per_cm,
            duration_s: self.inner.duration_s,
            detected_frames: self.inner.detected_frames,
            insufficient_detection: self.inner.insufficient_detection,
            total_distance_px: self.inner.total_distance_px,
            total_distance_cm: self.inner.total_distance_cm,
            mean_speed_cm_s: self.inner.mean_speed_cm_s,
            max_speed_cm_s: self.inner.max_speed_cm_s,
            freezing_frames: self.inner.freezing_frames,
            freezing_time_s: self.inner.freezing_time_s,
            freezing_pct: self.inner.freezing_pct,
            trajectory: self.inner.trajectory.clone(),
            zone_stats: self.inner.zone_stats.clone(),
            report_sha256: self.inner.report_sha256.clone(),
        };
        serde_json::to_string(&rep).map_err(to_js_err)
    }
}

/// Run overhead Open Field / Plus-Maze / Water-Maze centroid tracking, zone dwell & freezing %.
#[wasm_bindgen]
pub fn run_arena_behavior_wasm(
    frames: &[f32],
    frame_count: usize,
    width: usize,
    height: usize,
    zones_json: Option<String>,
    params_json: Option<String>,
) -> Result<WasmArenaBehaviorResult, JsValue> {
    let bps = if frame_count > 1 { 4 } else { 1 };
    crate::check_wasm_buffer_budget(width, height, frame_count.max(1), bps).map_err(to_js_err)?;
    let zones: Vec<ArenaZone> = match zones_json {
        Some(text) if !text.trim().is_empty() => serde_json::from_str(&text).map_err(to_js_err)?,
        _ => Vec::new(),
    };
    let params: ArenaBehaviorParams = parse_partial_params(params_json)?;
    let inner = analyze_arena_behavior(frames, frame_count, width, height, &zones, &params)
        .map_err(to_js_err)?;
    Ok(WasmArenaBehaviorResult { inner })
}

/// Run exact WHO/CASA motility analysis from pre-tracked swimmer trajectories JSON.
#[wasm_bindgen]
pub fn run_casa_motility_json(
    tracks_json: &str,
    params_json: Option<String>,
) -> Result<String, JsValue> {
    let tracks: Vec<CasaTrackInput> = serde_json::from_str(tracks_json).map_err(to_js_err)?;
    let params: CasaParams = parse_partial_params(params_json)?;
    let report = analyze_casa_motility(&tracks, &params).map_err(to_js_err)?;
    serde_json::to_string(&report).map_err(to_js_err)
}

/// Run end-to-end WHO/CASA motility detection, LAP tracking & kinematics from a `(T, H, W)` stack.
#[wasm_bindgen]
pub fn run_casa_motility_stack_json(
    frames: &[f32],
    frame_count: usize,
    width: usize,
    height: usize,
    params_json: Option<String>,
) -> Result<String, JsValue> {
    let bps = if frame_count > 1 { 4 } else { 1 };
    crate::check_wasm_buffer_budget(width, height, frame_count.max(1), bps).map_err(to_js_err)?;
    let params: CasaStackParams = parse_partial_params(params_json)?;
    let report = analyze_casa_motility_from_stack(frames, frame_count, width, height, &params)
        .map_err(to_js_err)?;
    serde_json::to_string(&report).map_err(to_js_err)
}

/// Run dendritic spine classification (Mushroom / Stubby / Thin / Filopodia) and density per 10 µm.
#[wasm_bindgen]
pub fn run_dendritic_spines_json(
    dendrite_mask: &[u8],
    shaft_mask: Option<Vec<u8>>,
    width: usize,
    height: usize,
    params_json: Option<String>,
) -> Result<String, JsValue> {
    let planes = 1 + usize::from(shaft_mask.is_some());
    crate::check_wasm_buffer_budget(width, height, planes, 1).map_err(to_js_err)?;
    let params: DendriticSpineParams = parse_partial_params(params_json)?;
    let report =
        analyze_dendritic_spines(dendrite_mask, shaft_mask.as_deref(), width, height, &params)
            .map_err(to_js_err)?;
    serde_json::to_string(&report).map_err(to_js_err)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct MiniscopeCnmfReportJson {
    frame_count: usize,
    width: usize,
    height: usize,
    component_count: usize,
    iterations_run: usize,
    explained_variance_ratio: f64,
    components: Vec<MiniscopeComponent>,
    background_temporal: Vec<f64>,
    report_sha256: String,
}

/// Zero-base64 handle to CNMF-lite miniscope spatial footprint & calcium trace extraction.
#[wasm_bindgen]
pub struct WasmMiniscopeCnmfResult {
    inner: MiniscopeCnmfReport,
}

#[wasm_bindgen]
impl WasmMiniscopeCnmfResult {
    pub fn width(&self) -> usize {
        self.inner.width
    }

    pub fn height(&self) -> usize {
        self.inner.height
    }

    pub fn component_count(&self) -> usize {
        self.inner.component_count
    }

    pub fn corr_image_f32(&self) -> Float32Array {
        Float32Array::from(self.inner.corr_image.as_slice())
    }

    pub fn pnr_image_f32(&self) -> Float32Array {
        Float32Array::from(self.inner.pnr_image.as_slice())
    }

    pub fn background_spatial_f32(&self) -> Float32Array {
        Float32Array::from(self.inner.background_spatial.as_slice())
    }

    pub fn report_json(&self) -> Result<String, JsValue> {
        let rep = MiniscopeCnmfReportJson {
            frame_count: self.inner.frame_count,
            width: self.inner.width,
            height: self.inner.height,
            component_count: self.inner.component_count,
            iterations_run: self.inner.iterations_run,
            explained_variance_ratio: self.inner.explained_variance_ratio,
            components: self.inner.components.clone(),
            background_temporal: self.inner.background_temporal.clone(),
            report_sha256: self.inner.report_sha256.clone(),
        };
        serde_json::to_string(&rep).map_err(to_js_err)
    }
}

/// Run CNMF-lite miniscope spatial footprint and demixed $\Delta F/F_0$ calcium trace extraction.
#[wasm_bindgen]
pub fn run_miniscope_cnmf_wasm(
    frames: &[f32],
    frame_count: usize,
    width: usize,
    height: usize,
    params_json: Option<String>,
) -> Result<WasmMiniscopeCnmfResult, JsValue> {
    let bps = if frame_count > 1 { 4 } else { 1 };
    crate::check_wasm_buffer_budget(width, height, frame_count.max(1), bps).map_err(to_js_err)?;
    let params: MiniscopeCnmfParams = parse_partial_params(params_json)?;
    let inner = extract_miniscope_footprints(frames, frame_count, width, height, &params)
        .map_err(to_js_err)?;
    Ok(WasmMiniscopeCnmfResult { inner })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct PlantLeafReportJson {
    width: usize,
    height: usize,
    pixel_size_mm: f64,
    resolved_background_mode: LeafBackgroundMode,
    leaf_area_px: usize,
    leaf_area_cm2: f64,
    healthy_area_px: usize,
    healthy_area_cm2: f64,
    healthy_pct: f64,
    diseased_area_px: usize,
    diseased_area_cm2: f64,
    diseased_pct: f64,
    chlorotic_pct: f64,
    necrotic_pct: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct PlantMorphologyReportJson {
    root: Option<PlantRootReport>,
    leaf: Option<PlantLeafReportJson>,
    report_sha256: String,
}

/// Zero-base64 handle to plant root & leaf pathology morphometry results.
#[wasm_bindgen]
pub struct WasmPlantMorphologyResult {
    inner: PlantMorphologyReport,
}

#[wasm_bindgen]
impl WasmPlantMorphologyResult {
    pub fn leaf_class_mask_u8(&self) -> Option<Uint8Array> {
        self.inner
            .leaf
            .as_ref()
            .map(|l| Uint8Array::from(l.class_mask.as_slice()))
    }

    pub fn report_json(&self) -> Result<String, JsValue> {
        let leaf = self.inner.leaf.as_ref().map(|l| PlantLeafReportJson {
            width: l.width,
            height: l.height,
            pixel_size_mm: l.pixel_size_mm,
            resolved_background_mode: l.resolved_background_mode,
            leaf_area_px: l.leaf_area_px,
            leaf_area_cm2: l.leaf_area_cm2,
            healthy_area_px: l.healthy_area_px,
            healthy_area_cm2: l.healthy_area_cm2,
            healthy_pct: l.healthy_pct,
            diseased_area_px: l.diseased_area_px,
            diseased_area_cm2: l.diseased_area_cm2,
            diseased_pct: l.diseased_pct,
            chlorotic_pct: l.chlorotic_pct,
            necrotic_pct: l.necrotic_pct,
        });
        let rep = PlantMorphologyReportJson {
            root: self.inner.root.clone(),
            leaf,
            report_sha256: self.inner.report_sha256.clone(),
        };
        serde_json::to_string(&rep).map_err(to_js_err)
    }
}

/// Run plant root skeleton/diameter-class analysis and/or RGB leaf healthy vs diseased `% area`.
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn run_plant_morphology_wasm(
    root_image: Option<Vec<f32>>,
    root_width: usize,
    root_height: usize,
    leaf_rgb: Option<Vec<u8>>,
    leaf_width: usize,
    leaf_height: usize,
    params_json: Option<String>,
) -> Result<WasmPlantMorphologyResult, JsValue> {
    if root_image.is_some() {
        crate::check_wasm_buffer_budget(root_width, root_height, 1, 1).map_err(to_js_err)?;
    }
    if leaf_rgb.is_some() {
        crate::check_wasm_buffer_budget(leaf_width, leaf_height, 3, 1).map_err(to_js_err)?;
    }
    let params: PlantMorphologyParams = parse_partial_params(params_json)?;
    let inner = analyze_plant_morphology(
        root_image.as_deref(),
        root_width,
        root_height,
        leaf_rgb.as_deref(),
        leaf_width,
        leaf_height,
        &params,
    )
    .map_err(to_js_err)?;
    Ok(WasmPlantMorphologyResult { inner })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct MicrofluidicDropletReportJson {
    width: usize,
    height: usize,
    pixel_size_um: f64,
    threshold_used: f64,
    droplet_count: usize,
    mean_diameter_um: f64,
    std_diameter_um: f64,
    median_diameter_um: f64,
    diameter_cv_pct: f64,
    d10_um: f64,
    d50_um: f64,
    d90_um: f64,
    mean_volume_pl: f64,
    encapsulation: Option<EncapsulationSummary>,
    droplets: Vec<DropletMetrics>,
    labels_sha256: String,
    report_sha256: String,
}

/// Zero-base64 handle to microfluidic droplet sizing & cell encapsulation results.
#[wasm_bindgen]
pub struct WasmMicrofluidicDropletResult {
    inner: MicrofluidicDropletReport,
}

#[wasm_bindgen]
impl WasmMicrofluidicDropletResult {
    pub fn width(&self) -> usize {
        self.inner.width
    }

    pub fn height(&self) -> usize {
        self.inner.height
    }

    pub fn droplet_count(&self) -> usize {
        self.inner.droplet_count
    }

    pub fn labels_u32(&self) -> Uint32Array {
        Uint32Array::from(self.inner.labels.as_slice())
    }

    pub fn report_json(&self) -> Result<String, JsValue> {
        let rep = MicrofluidicDropletReportJson {
            width: self.inner.width,
            height: self.inner.height,
            pixel_size_um: self.inner.pixel_size_um,
            threshold_used: self.inner.threshold_used,
            droplet_count: self.inner.droplet_count,
            mean_diameter_um: self.inner.mean_diameter_um,
            std_diameter_um: self.inner.std_diameter_um,
            median_diameter_um: self.inner.median_diameter_um,
            diameter_cv_pct: self.inner.diameter_cv_pct,
            d10_um: self.inner.d10_um,
            d50_um: self.inner.d50_um,
            d90_um: self.inner.d90_um,
            mean_volume_pl: self.inner.mean_volume_pl,
            encapsulation: self.inner.encapsulation.clone(),
            droplets: self.inner.droplets.clone(),
            labels_sha256: self.inner.labels_sha256.clone(),
            report_sha256: self.inner.report_sha256.clone(),
        };
        serde_json::to_string(&rep).map_err(to_js_err)
    }
}

/// Run microfluidic droplet equivalent diameter, CV%, and optional cell encapsulation counting.
#[wasm_bindgen]
pub fn run_microfluidic_droplets_wasm(
    droplet_image: &[f32],
    cell_channel: Option<Vec<f32>>,
    width: usize,
    height: usize,
    params_json: Option<String>,
) -> Result<WasmMicrofluidicDropletResult, JsValue> {
    let planes = 1 + usize::from(cell_channel.is_some());
    crate::check_wasm_buffer_budget(width, height, planes, 1).map_err(to_js_err)?;
    let params: MicrofluidicDropletParams = parse_partial_params(params_json)?;
    let inner = analyze_microfluidic_droplets(
        droplet_image,
        cell_channel.as_deref(),
        width,
        height,
        &params,
    )
    .map_err(to_js_err)?;
    Ok(WasmMicrofluidicDropletResult { inner })
}

/// Run sessile-drop baseline detection and geometric circle contact angle goniometry (`deg`).
#[wasm_bindgen]
pub fn run_contact_angle_json(
    image: &[f32],
    width: usize,
    height: usize,
    params_json: Option<String>,
) -> Result<String, JsValue> {
    crate::check_wasm_buffer_budget(width, height, 1, 1).map_err(to_js_err)?;
    let params: ContactAngleParams = parse_partial_params(params_json)?;
    let report = analyze_contact_angle(image, width, height, &params).map_err(to_js_err)?;
    serde_json::to_string(&report).map_err(to_js_err)
}
