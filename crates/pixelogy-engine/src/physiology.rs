//! Physiology, Behavior, Neuro, Miniscope, Plant & Microfluidics Compute Suite (Wave V2-4 Track 4B).
//!
//! 100% pure-Rust, `#![forbid(unsafe_code)]`, `libm`-backed deterministic engines compiling
//! identically on native desktop/HPC and `wasm32-unknown-unknown` (0-bit SHA-256 parity):
//!
//! 1. **Cardiomyocyte / Cilia Beat-Frequency & Contraction Kinetics (`analyze_beat_kinetics`)**
//!    - Diastolic reference-frame difference (MUSCLEMOTION-style) and sub-pixel block optical-flow
//!      displacement waveforms over `(T, H, W)` time-lapse stacks.
//!    - Parabolic sub-frame beat peaks -> BPM, Hz, FFT dominant Hz, peak contraction & relaxation
//!      velocities, time-to-peak, 90% relaxation time ($t_{90}$), and inter-beat CV% (arrhythmia index).
//!
//! 2. **Overhead Arena Behavior Tracking (`analyze_arena_behavior`)**
//!    - Open Field / Elevated Plus-Maze / Water-Maze sub-pixel animal centroid tracking with
//!      freeze-robust temporal-percentile background subtraction.
//!    - Total distance (`cm`/`px`), mean/max speed, arbitrary polygon zone dwell time / `% time` /
//!      entries / latency, sustained freezing %, and normalized 2D occupancy heatmap (`Vec<f32>`).
//!
//! 3. **WHO / CASA Sperm & Microswimmer Motility (`analyze_casa_motility`, `analyze_casa_motility_from_stack`)**
//!    - Exact WHO/CASA kinematics from trajectories or raw `(T, H, W)` stacks (via LAP tracking):
//!      **VCL, VSL, VAP, LIN, STR, WOB, ALH, BCF**, `% motile`, and `% progressive`.
//!
//! 4. **Dendritic Spine Morphometry & Classification (`analyze_dendritic_spines`)**
//!    - Automatic or explicit dendrite shaft separation, geodesic base-to-tip width profiling,
//!      classification into **Mushroom / Stubby / Thin / Filopodia**, and spine density per `10 µm`.
//!
//! 5. **Miniscope CNMF-Lite Spatial-Temporal Calcium Extraction (`extract_miniscope_footprints`)**
//!    - Local correlation × PNR residual-greedy seed initialization followed by joint alternating
//!      HALS Non-Negative Matrix Factorization (`Y ~ A * C + b * f`) returning spatial footprints
//!      and demixed $\Delta F / F_0$ calcium traces.
//!
//! 6. **Plant Root & Leaf Pathology Morphometry (`analyze_plant_morphology`)**
//!    - Root skeleton total length, exact odd/even EDT diameter classes (WinRHIZO-style), surface
//!      area & volume; plus RGB leaf healthy vs diseased (chlorotic/necrotic) `% area`.
//!
//! 7. **Microfluidic Droplet & Cell Encapsulation (`analyze_microfluidic_droplets`)**
//!    - Watershed-split droplet equivalent diameter (`µm`), volume (`pL`), CV%, and optional
//!      fluorescence cell-per-droplet encapsulation histogram (`0, 1, 2+`).
//!
//! 8. **Sessile-Drop Contact Angle Goniometry (`analyze_contact_angle`)**
//!    - Automatic sub-pixel substrate baseline detection + dense horizontal/vertical sub-pixel
//!      contour extraction + damped Gauss–Newton geometric circle fitting returning left, right,
//!      and mean contact angles (`deg`) across both acute (`< 90°`) and obtuse (`> 90°`) drops.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap, VecDeque};

use serde::{Deserialize, Serialize};

use crate::deconv::fft_1d;
use crate::error::{EngineError, EngineResult};
use crate::math::{
    det_ceil, det_cos, det_exp, det_fabs, det_floor, det_hypot, det_sqrt, mad_sigma_f64,
    mean_std_f64, median_f64, percentile_f64, solve_linear_system, NeumaierSum, PI, SQRT_2, TAU,
};
use crate::microscopy::{
    connected_components_2d, euclidean_distance_transform_2d, h_maxima_2d, threshold_otsu,
    watershed_2d,
};
use crate::provenance::hash_bytes_sha256;
use crate::skeleton::zhang_suen_thinning;
use crate::tracking::{track_objects_lap, TrackedDetection, TrackingParams};

// ---------------------------------------------------------------------------
// Internal deterministic digest & shared numeric utilities
// ---------------------------------------------------------------------------

struct DigestBuilder {
    bytes: Vec<u8>,
}

impl DigestBuilder {
    fn new() -> Self {
        Self {
            bytes: Vec::with_capacity(4096),
        }
    }

    #[inline]
    fn push_u8(&mut self, v: u8) {
        self.bytes.push(v);
    }

    #[inline]
    fn push_u32(&mut self, v: u32) {
        self.bytes.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn push_u64(&mut self, v: u64) {
        self.bytes.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn push_usize(&mut self, v: usize) {
        self.push_u64(v as u64);
    }

    #[inline]
    fn push_f64(&mut self, v: f64) {
        let canonical = if !v.is_finite() || v == 0.0 {
            0.0_f64
        } else {
            v
        };
        self.bytes.extend_from_slice(&canonical.to_le_bytes());
    }

    #[inline]
    fn push_str(&mut self, s: &str) {
        self.push_usize(s.len());
        self.bytes.extend_from_slice(s.as_bytes());
    }

    fn finish(self) -> String {
        hash_bytes_sha256(&self.bytes)
    }
}

fn hash_u32_le(values: &[u32]) -> String {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for &v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    hash_bytes_sha256(&bytes)
}

fn validate_stack_dims(
    frame_count: usize,
    width: usize,
    height: usize,
    actual_len: usize,
) -> EngineResult<usize> {
    let plane_len = width
        .checked_mul(height)
        .filter(|&n| n > 0)
        .ok_or_else(|| {
            EngineError::InvalidInput(format!("invalid frame dimensions {width}x{height}"))
        })?;
    let total = frame_count
        .checked_mul(plane_len)
        .filter(|&n| n > 0)
        .ok_or_else(|| {
            EngineError::InvalidInput(format!(
                "invalid stack dimensions {frame_count}x{height}x{width}"
            ))
        })?;
    if actual_len != total {
        return Err(EngineError::DimensionMismatch {
            expected: format!("{frame_count}x{height}x{width} ({total})"),
            actual: actual_len.to_string(),
        });
    }
    Ok(plane_len)
}

fn validate_2d_dims(width: usize, height: usize, actual_len: usize) -> EngineResult<usize> {
    let expected = width
        .checked_mul(height)
        .filter(|&n| n > 0)
        .ok_or_else(|| {
            EngineError::InvalidInput(format!("invalid 2D dimensions {width}x{height}"))
        })?;
    if actual_len != expected {
        return Err(EngineError::DimensionMismatch {
            expected: format!("{width}x{height} ({expected})"),
            actual: actual_len.to_string(),
        });
    }
    Ok(expected)
}

fn sanitize_f32_plane(src: &[f32]) -> Vec<f64> {
    let mut sum = NeumaierSum::new();
    let mut cnt = 0usize;
    for &v in src {
        let x = f64::from(v);
        if x.is_finite() {
            sum.add(x);
            cnt += 1;
        }
    }
    let fill = if cnt > 0 {
        sum.total() / (cnt as f64)
    } else {
        0.0
    };
    src.iter()
        .map(|&v| {
            let x = f64::from(v);
            if x.is_finite() {
                x
            } else {
                fill
            }
        })
        .collect()
}

fn separable_gaussian_blur(data: &[f64], width: usize, height: usize, sigma: f64) -> Vec<f64> {
    if !sigma.is_finite() || sigma <= 1e-6 || width == 0 || height == 0 {
        return data.to_vec();
    }
    let radius = (det_ceil(3.0 * sigma) as usize).clamp(1, 32);
    let klen = 2 * radius + 1;
    let mut kernel = vec![0.0_f64; klen];
    let inv_2s2 = 0.5 / (sigma * sigma);
    let mut ksum = NeumaierSum::new();
    for (i, slot) in kernel.iter_mut().enumerate() {
        let d = (i as isize - radius as isize) as f64;
        let v = det_exp(-d * d * inv_2s2);
        *slot = v;
        ksum.add(v);
    }
    let inv_sum = 1.0 / ksum.total().max(1e-15);
    for slot in &mut kernel {
        *slot *= inv_sum;
    }

    let n = width * height;
    let mut tmp = vec![0.0_f64; n];
    for y in 0..height {
        let row = y * width;
        for x in 0..width {
            let mut acc = NeumaierSum::new();
            for (k, &w) in kernel.iter().enumerate() {
                let sx = (x as isize + k as isize - radius as isize).clamp(0, (width - 1) as isize)
                    as usize;
                acc.add(data[row + sx] * w);
            }
            tmp[row + x] = acc.total();
        }
    }

    let mut out = vec![0.0_f64; n];
    for y in 0..height {
        let row = y * width;
        for x in 0..width {
            let mut acc = NeumaierSum::new();
            for (k, &w) in kernel.iter().enumerate() {
                let sy = (y as isize + k as isize - radius as isize).clamp(0, (height - 1) as isize)
                    as usize;
                acc.add(tmp[sy * width + x] * w);
            }
            out[row + x] = acc.total();
        }
    }
    out
}

fn fill_binary_holes(mask: &[bool], width: usize, height: usize) -> Vec<bool> {
    let n = width * height;
    if width < 3 || height < 3 || n == 0 {
        return mask.to_vec();
    }
    let mut exterior = vec![false; n];
    let mut queue = VecDeque::new();
    for x in 0..width {
        for y in [0usize, height - 1] {
            let idx = y * width + x;
            if !mask[idx] && !exterior[idx] {
                exterior[idx] = true;
                queue.push_back(idx);
            }
        }
    }
    for y in 1..(height - 1) {
        for x in [0usize, width - 1] {
            let idx = y * width + x;
            if !mask[idx] && !exterior[idx] {
                exterior[idx] = true;
                queue.push_back(idx);
            }
        }
    }
    while let Some(cur) = queue.pop_front() {
        let cx = cur % width;
        let cy = cur / width;
        for (dx, dy) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
            let nx = cx as isize + dx;
            let ny = cy as isize + dy;
            if nx < 0 || ny < 0 || nx >= width as isize || ny >= height as isize {
                continue;
            }
            let nidx = (ny as usize) * width + (nx as usize);
            if !mask[nidx] && !exterior[nidx] {
                exterior[nidx] = true;
                queue.push_back(nidx);
            }
        }
    }
    (0..n).map(|i| mask[i] || !exterior[i]).collect()
}

fn pearson_r(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    if n < 2 {
        return 0.0;
    }
    let mut sa = NeumaierSum::new();
    let mut sb = NeumaierSum::new();
    for i in 0..n {
        sa.add(a[i]);
        sb.add(b[i]);
    }
    let ma = sa.total() / (n as f64);
    let mb = sb.total() / (n as f64);
    let mut num = NeumaierSum::new();
    let mut da2 = NeumaierSum::new();
    let mut db2 = NeumaierSum::new();
    for i in 0..n {
        let da = a[i] - ma;
        let db = b[i] - mb;
        num.add(da * db);
        da2.add(da * da);
        db2.add(db * db);
    }
    let denom = det_sqrt(da2.total() * db2.total());
    if denom > 1e-18 {
        (num.total() / denom).clamp(-1.0, 1.0)
    } else {
        0.0
    }
}

fn default_true() -> bool {
    true
}

// ---------------------------------------------------------------------------
// 1. Cardiomyocyte / Cilia Beat-Frequency & Contraction Kinetics
// ---------------------------------------------------------------------------

/// Waveform source selector for cardiomyocyte / cilia beat kinetics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BeatWaveformMode {
    #[default]
    Auto,
    FrameDiff,
    OpticalFlow,
}

fn default_beat_fps() -> f64 {
    30.0
}
fn default_block_size() -> usize {
    8
}
fn default_max_shift() -> usize {
    4
}
fn default_min_prominence_frac() -> f64 {
    0.30
}
fn default_min_beat_interval_s() -> f64 {
    0.15
}

/// Parameters for cardiomyocyte / cilia beat-frequency and contraction kinetics analysis.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BeatKineticsParams {
    /// Acquisition frame rate (`frames / second`).
    #[serde(default = "default_beat_fps")]
    pub fps: f64,
    /// Optional pixel size in `µm/px` (used to express optical-flow displacement/velocity in `µm`).
    #[serde(default)]
    pub pixel_size_um: Option<f64>,
    /// Waveform mode (`auto`, `frame_diff`, or `optical_flow`).
    #[serde(default)]
    pub waveform_mode: BeatWaveformMode,
    /// Square block size (`px`) for block-matching optical flow.
    #[serde(default = "default_block_size")]
    pub block_size_px: usize,
    /// Maximum integer search radius (`px`) per axis for block optical flow.
    #[serde(default = "default_max_shift")]
    pub max_shift_px: usize,
    /// Minimum peak prominence as a fraction of global waveform dynamic range (`0.05..=0.9`).
    #[serde(default = "default_min_prominence_frac")]
    pub min_prominence_fraction: f64,
    /// Minimum refractory interval (`s`) between successive beats.
    #[serde(default = "default_min_beat_interval_s")]
    pub min_beat_interval_s: f64,
    /// Optional explicit diastolic reference frame index (`None` = auto-detected rest frame).
    #[serde(default)]
    pub reference_frame_idx: Option<usize>,
}

impl Default for BeatKineticsParams {
    fn default() -> Self {
        Self {
            fps: default_beat_fps(),
            pixel_size_um: None,
            waveform_mode: BeatWaveformMode::Auto,
            block_size_px: default_block_size(),
            max_shift_px: default_max_shift(),
            min_prominence_fraction: default_min_prominence_frac(),
            min_beat_interval_s: default_min_beat_interval_s(),
            reference_frame_idx: None,
        }
    }
}

/// Per-beat contraction and relaxation kinetics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BeatEvent {
    pub beat_index: usize,
    pub peak_frame: usize,
    pub peak_time_s: f64,
    pub onset_time_s: f64,
    pub t90_time_s: f64,
    pub amplitude: f64,
    pub time_to_peak_s: f64,
    pub relaxation_time_90_s: f64,
    pub peak_contraction_velocity: f64,
    pub peak_relaxation_velocity: f64,
}

/// Complete cardiomyocyte / cilia beat-frequency and contraction kinetics report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BeatKineticsReport {
    pub frame_count: usize,
    pub width: usize,
    pub height: usize,
    pub fps: f64,
    pub reference_frame_idx: usize,
    pub active_waveform_mode: BeatWaveformMode,
    pub beat_count: usize,
    pub bpm: f64,
    pub frequency_hz: f64,
    pub fft_frequency_hz: f64,
    pub mean_ibi_s: f64,
    pub std_ibi_s: f64,
    /// Inter-beat interval coefficient of variation (`100 * SD(IBI) / mean(IBI)`), arrhythmia index.
    pub arrhythmia_index_cv_pct: f64,
    pub mean_amplitude: f64,
    pub mean_time_to_peak_s: f64,
    pub mean_relaxation_time_90_s: f64,
    pub mean_peak_contraction_velocity: f64,
    pub mean_peak_relaxation_velocity: f64,
    pub beats: Vec<BeatEvent>,
    pub time_s: Vec<f64>,
    pub waveform: Vec<f64>,
    pub frame_diff_waveform: Vec<f64>,
    pub optical_flow_waveform: Vec<f64>,
    pub report_sha256: String,
}

#[allow(clippy::too_many_arguments)]
fn block_ssd(
    ref_frame: &[f64],
    cur_frame: &[f64],
    width: usize,
    x0: usize,
    y0: usize,
    bw: usize,
    bh: usize,
    dx: isize,
    dy: isize,
) -> f64 {
    let mut sum = 0.0_f64;
    for ly in 0..bh {
        let r_row = (y0 + ly) * width + x0;
        let c_row =
            ((y0 as isize + ly as isize + dy) as usize) * width + ((x0 as isize + dx) as usize);
        for lx in 0..bw {
            let d = cur_frame[c_row + lx] - ref_frame[r_row + lx];
            sum += d * d;
        }
    }
    sum
}

/// Analyze cardiomyocyte or cilia contraction kinetics over a `(T, H, W)` `f32` stack.
pub fn analyze_beat_kinetics(
    frames: &[f32],
    frame_count: usize,
    width: usize,
    height: usize,
    params: &BeatKineticsParams,
) -> EngineResult<BeatKineticsReport> {
    let plane_len = validate_stack_dims(frame_count, width, height, frames.len())?;
    if !params.fps.is_finite() || params.fps <= 0.0 {
        return Err(EngineError::InvalidInput(
            "fps must be finite and > 0".into(),
        ));
    }
    if !params.min_prominence_fraction.is_finite() || params.min_prominence_fraction <= 0.0 {
        return Err(EngineError::InvalidInput(
            "min_prominence_fraction must be finite and > 0".into(),
        ));
    }
    if !params.min_beat_interval_s.is_finite() || params.min_beat_interval_s < 0.0 {
        return Err(EngineError::InvalidInput(
            "min_beat_interval_s must be finite and >= 0".into(),
        ));
    }
    if let Some(um) = params.pixel_size_um {
        if !um.is_finite() || um <= 0.0 {
            return Err(EngineError::InvalidInput(
                "pixel_size_um must be finite and > 0".into(),
            ));
        }
    }

    let dt = 1.0 / params.fps;
    let time_s: Vec<f64> = (0..frame_count).map(|t| (t as f64) * dt).collect();
    if frame_count < 3 {
        let zeros = vec![0.0_f64; frame_count];
        let mut db = DigestBuilder::new();
        db.push_usize(frame_count);
        db.push_usize(width);
        db.push_usize(height);
        db.push_f64(params.fps);
        db.push_usize(0);
        return Ok(BeatKineticsReport {
            frame_count,
            width,
            height,
            fps: params.fps,
            reference_frame_idx: 0,
            active_waveform_mode: BeatWaveformMode::FrameDiff,
            beat_count: 0,
            bpm: 0.0,
            frequency_hz: 0.0,
            fft_frequency_hz: 0.0,
            mean_ibi_s: 0.0,
            std_ibi_s: 0.0,
            arrhythmia_index_cv_pct: 0.0,
            mean_amplitude: 0.0,
            mean_time_to_peak_s: 0.0,
            mean_relaxation_time_90_s: 0.0,
            mean_peak_contraction_velocity: 0.0,
            mean_peak_relaxation_velocity: 0.0,
            beats: Vec::new(),
            time_s,
            waveform: zeros.clone(),
            frame_diff_waveform: zeros.clone(),
            optical_flow_waveform: zeros,
            report_sha256: db.finish(),
        });
    }

    // Sanitize all frames into f64 planes
    let planes: Vec<Vec<f64>> = (0..frame_count)
        .map(|t| sanitize_f32_plane(&frames[t * plane_len..(t + 1) * plane_len]))
        .collect();

    // Step 1: Select diastolic (rest) reference frame
    let inv_n = 1.0 / (plane_len as f64);
    let mut step_motion = vec![0.0_f64; frame_count];
    for t in 1..frame_count {
        let mut s = NeumaierSum::new();
        for p in 0..plane_len {
            s.add(det_fabs(planes[t][p] - planes[t - 1][p]));
        }
        step_motion[t] = s.total() * inv_n;
    }
    step_motion[0] = step_motion[1];

    let ref_idx = match params.reference_frame_idx {
        Some(idx) if idx < frame_count => idx,
        _ => {
            // Rank frames by local 3-frame motion sum; among the quietest candidates, pick the
            // one whose reference-difference curve has the lowest median/max duty ratio (diastole).
            let mut local_quiet: Vec<(usize, f64)> = (0..frame_count)
                .map(|t| {
                    let prev = step_motion[t.saturating_sub(1)];
                    let cur = step_motion[t];
                    let next = step_motion[(t + 1).min(frame_count - 1)];
                    (t, prev + cur + next)
                })
                .collect();
            local_quiet.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));

            let mut candidates: Vec<usize> = local_quiet.iter().take(6).map(|&(t, _)| t).collect();
            if !candidates.contains(&0) {
                candidates.push(0);
            }
            let mut best_r = candidates[0];
            let mut best_ratio = f64::INFINITY;
            for &r in &candidates {
                let mut diffs = Vec::with_capacity(frame_count);
                let mut max_d = 0.0_f64;
                for t in 0..frame_count {
                    let mut s = NeumaierSum::new();
                    for p in 0..plane_len {
                        s.add(det_fabs(planes[t][p] - planes[r][p]));
                    }
                    let v = s.total() * inv_n;
                    if v > max_d {
                        max_d = v;
                    }
                    diffs.push(v);
                }
                let ratio = if max_d > 1e-12 {
                    median_f64(&diffs).unwrap_or(0.0) / max_d
                } else {
                    0.0
                };
                if ratio + 1e-6 < best_ratio {
                    best_ratio = ratio;
                    best_r = r;
                }
            }
            best_r
        }
    };

    // Step 2: Frame-difference displacement waveform relative to rest frame
    let ref_plane = &planes[ref_idx];
    let mut frame_diff_waveform = vec![0.0_f64; frame_count];
    for t in 0..frame_count {
        let mut s = NeumaierSum::new();
        for p in 0..plane_len {
            s.add(det_fabs(planes[t][p] - ref_plane[p]));
        }
        frame_diff_waveform[t] = s.total() * inv_n;
    }

    // Step 3: Block-matching sub-pixel optical-flow displacement waveform relative to rest frame
    let mut optical_flow_waveform = vec![0.0_f64; frame_count];
    let max_shift = params.max_shift_px.clamp(1, 8);
    let bsize = params.block_size_px.clamp(4, 32).min(width).min(height);
    let scale_flow = params.pixel_size_um.unwrap_or(1.0);

    if width >= bsize + 2 * max_shift && height >= bsize + 2 * max_shift {
        let mut active_blocks: Vec<(usize, usize)> = Vec::new();
        let mut y = max_shift;
        while y + bsize + max_shift <= height {
            let mut x = max_shift;
            while x + bsize + max_shift <= width {
                // Keep blocks with nonzero spatial gradient/variance
                let mut sum = 0.0;
                let mut sq = 0.0;
                let cnt = (bsize * bsize) as f64;
                for ly in 0..bsize {
                    let row = (y + ly) * width + x;
                    for lx in 0..bsize {
                        let v = ref_plane[row + lx];
                        sum += v;
                        sq += v * v;
                    }
                }
                let mean = sum / cnt;
                let var = (sq / cnt - mean * mean).max(0.0);
                if var > 1e-8 {
                    active_blocks.push((x, y));
                }
                x += bsize;
            }
            y += bsize;
        }

        if !active_blocks.is_empty() {
            let ms = max_shift as isize;
            let inv_b = 1.0 / (active_blocks.len() as f64);
            for t in 0..frame_count {
                if t == ref_idx {
                    optical_flow_waveform[t] = 0.0;
                    continue;
                }
                let cur = &planes[t];
                let mut disp_sum = NeumaierSum::new();
                for &(bx, by) in &active_blocks {
                    let mut best_dx = 0isize;
                    let mut best_dy = 0isize;
                    let mut best_err = f64::INFINITY;
                    for dy in -ms..=ms {
                        for dx in -ms..=ms {
                            let err =
                                block_ssd(ref_plane, cur, width, bx, by, bsize, bsize, dx, dy);
                            if err < best_err {
                                best_err = err;
                                best_dx = dx;
                                best_dy = dy;
                            }
                        }
                    }
                    // Sub-pixel 1D parabolic refinement along x and y
                    let mut sub_dx = best_dx as f64;
                    if best_dx > -ms && best_dx < ms {
                        let em = block_ssd(
                            ref_plane,
                            cur,
                            width,
                            bx,
                            by,
                            bsize,
                            bsize,
                            best_dx - 1,
                            best_dy,
                        );
                        let ep = block_ssd(
                            ref_plane,
                            cur,
                            width,
                            bx,
                            by,
                            bsize,
                            bsize,
                            best_dx + 1,
                            best_dy,
                        );
                        let denom = 2.0 * (em - 2.0 * best_err + ep);
                        if det_fabs(denom) > 1e-12 {
                            sub_dx += ((em - ep) / denom).clamp(-0.5, 0.5);
                        }
                    }
                    let mut sub_dy = best_dy as f64;
                    if best_dy > -ms && best_dy < ms {
                        let em = block_ssd(
                            ref_plane,
                            cur,
                            width,
                            bx,
                            by,
                            bsize,
                            bsize,
                            best_dx,
                            best_dy - 1,
                        );
                        let ep = block_ssd(
                            ref_plane,
                            cur,
                            width,
                            bx,
                            by,
                            bsize,
                            bsize,
                            best_dx,
                            best_dy + 1,
                        );
                        let denom = 2.0 * (em - 2.0 * best_err + ep);
                        if det_fabs(denom) > 1e-12 {
                            sub_dy += ((em - ep) / denom).clamp(-0.5, 0.5);
                        }
                    }
                    disp_sum.add(det_hypot(sub_dx, sub_dy) * scale_flow);
                }
                optical_flow_waveform[t] = disp_sum.total() * inv_b;
            }
        }
    }

    // Choose active waveform
    let max_flow_px = optical_flow_waveform
        .iter()
        .copied()
        .fold(0.0_f64, f64::max)
        / scale_flow;
    let active_waveform_mode = match params.waveform_mode {
        BeatWaveformMode::FrameDiff => BeatWaveformMode::FrameDiff,
        BeatWaveformMode::OpticalFlow => BeatWaveformMode::OpticalFlow,
        BeatWaveformMode::Auto => {
            if max_flow_px >= 0.25 {
                BeatWaveformMode::OpticalFlow
            } else {
                BeatWaveformMode::FrameDiff
            }
        }
    };
    let waveform = match active_waveform_mode {
        BeatWaveformMode::OpticalFlow => optical_flow_waveform.clone(),
        BeatWaveformMode::FrameDiff | BeatWaveformMode::Auto => frame_diff_waveform.clone(),
    };

    // Step 4: FFT dominant frequency cross-check (Hann-windowed 1D FFT)
    let w_mean = waveform.iter().copied().sum::<f64>() / (frame_count as f64);
    let mut fft_re: Vec<f64> = (0..frame_count)
        .map(|t| {
            let win = 0.5 * (1.0 - det_cos(TAU * (t as f64) / ((frame_count - 1) as f64)));
            (waveform[t] - w_mean) * win
        })
        .collect();
    let mut fft_im = vec![0.0_f64; frame_count];
    let _ = fft_1d(&mut fft_re, &mut fft_im, false);
    let half_t = frame_count / 2;
    let mut best_k = 0usize;
    let mut best_pow = 0.0_f64;
    for k in 1..=half_t {
        let p = fft_re[k] * fft_re[k] + fft_im[k] * fft_im[k];
        if p > best_pow {
            best_pow = p;
            best_k = k;
        }
    }
    let fft_frequency_hz = if best_pow > 1e-18 && best_k > 0 {
        let mut kf = best_k as f64;
        if best_k > 1 && best_k < half_t {
            let pm = det_sqrt(
                fft_re[best_k - 1] * fft_re[best_k - 1] + fft_im[best_k - 1] * fft_im[best_k - 1],
            );
            let p0 = det_sqrt(best_pow);
            let pp = det_sqrt(
                fft_re[best_k + 1] * fft_re[best_k + 1] + fft_im[best_k + 1] * fft_im[best_k + 1],
            );
            let denom = 2.0 * (pm - 2.0 * p0 + pp);
            if det_fabs(denom) > 1e-12 {
                kf += ((pm - pp) / denom).clamp(-0.5, 0.5);
            }
        }
        kf * params.fps / (frame_count as f64)
    } else {
        0.0
    };

    // Step 5: Beat peak detection + per-beat kinetics
    let w_min = waveform.iter().copied().fold(f64::INFINITY, f64::min);
    let w_max = waveform.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let dyn_range = w_max - w_min;

    let mut beats: Vec<BeatEvent> = Vec::new();
    if dyn_range > 1e-9 {
        let prom_thresh = params.min_prominence_fraction.clamp(0.05, 0.95) * dyn_range;
        let min_sep = (det_floor(params.min_beat_interval_s * params.fps) as usize).max(2);

        let mut cands: Vec<(usize, f64)> = Vec::new();
        for t in 1..(frame_count - 1) {
            let y = waveform[t];
            if y >= waveform[t - 1] && y > waveform[t + 1] {
                let mut left_min = y;
                for j in (0..t).rev() {
                    if waveform[j] < left_min {
                        left_min = waveform[j];
                    }
                    if waveform[j] > y {
                        break;
                    }
                }
                let mut right_min = y;
                for &val in &waveform[(t + 1)..frame_count] {
                    if val < right_min {
                        right_min = val;
                    }
                    if val > y {
                        break;
                    }
                }
                let prom = y - left_min.max(right_min);
                if prom >= prom_thresh {
                    cands.push((t, y));
                }
            }
        }

        // Greedy NMS by amplitude
        cands.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let mut selected: Vec<usize> = Vec::new();
        for (t, _) in cands {
            if selected.iter().all(|&st| st.abs_diff(t) >= min_sep) {
                selected.push(t);
            }
        }
        selected.sort_unstable();

        // Compute parabolic sub-frame peak times and per-beat valleys/velocities/t90
        for (idx, &pk) in selected.iter().enumerate() {
            let left_bound = if idx == 0 {
                0
            } else {
                // Valley between previous peak and current peak
                let prev_pk = selected[idx - 1];
                let mut v_idx = prev_pk;
                let mut v_val = f64::INFINITY;
                for (j, &w) in waveform.iter().enumerate().take(pk).skip(prev_pk + 1) {
                    if w < v_val {
                        v_val = w;
                        v_idx = j;
                    }
                }
                v_idx
            };
            let right_bound = if idx + 1 == selected.len() {
                frame_count - 1
            } else {
                let next_pk = selected[idx + 1];
                let mut v_idx = next_pk;
                let mut v_val = f64::INFINITY;
                for (j, &w) in waveform.iter().enumerate().take(next_pk).skip(pk + 1) {
                    if w < v_val {
                        v_val = w;
                        v_idx = j;
                    }
                }
                v_idx
            };

            // Parabolic sub-frame peak timing
            let ym = waveform[pk - 1];
            let y0 = waveform[pk];
            let yp = waveform[pk + 1];
            let denom = 2.0 * (ym - 2.0 * y0 + yp);
            let frac = if det_fabs(denom) > 1e-12 {
                ((ym - yp) / denom).clamp(-0.5, 0.5)
            } else {
                0.0
            };
            let peak_time_s = ((pk as f64) + frac) * dt;
            let peak_val = y0 - 0.25 * (ym - yp) * frac;

            // Local diastolic baseline on left and right
            let mut left_min = y0;
            let mut left_valley = left_bound;
            for (j, &w) in waveform.iter().enumerate().take(pk + 1).skip(left_bound) {
                if w <= left_min {
                    left_min = w;
                    left_valley = j;
                }
            }
            let mut right_min = y0;
            let mut right_valley = right_bound;
            for (j, &w) in waveform.iter().enumerate().take(right_bound + 1).skip(pk) {
                if w < right_min {
                    right_min = w;
                    right_valley = j;
                }
            }
            let base = left_min.min(right_min);
            let amp = (peak_val - base).max(0.0);
            let level_10 = base + 0.10 * amp;

            // Onset crossing (10% above baseline on upstroke)
            let mut onset_time_s = (left_valley as f64) * dt;
            for j in (left_valley..pk).rev() {
                if waveform[j] <= level_10 {
                    let y_lo = waveform[j];
                    let y_hi = waveform[j + 1];
                    let f = if det_fabs(y_hi - y_lo) > 1e-12 {
                        ((level_10 - y_lo) / (y_hi - y_lo)).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    onset_time_s = ((j as f64) + f) * dt;
                    break;
                }
            }

            // Relaxation t90 crossing (10% above baseline on downstroke)
            let mut t90_time_s = (right_valley as f64) * dt;
            for j in pk..right_valley {
                if waveform[j + 1] <= level_10 {
                    let y_hi = waveform[j];
                    let y_lo = waveform[j + 1];
                    let f = if det_fabs(y_hi - y_lo) > 1e-12 {
                        ((y_hi - level_10) / (y_hi - y_lo)).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    t90_time_s = ((j as f64) + f) * dt;
                    break;
                }
            }

            let time_to_peak_s = (peak_time_s - onset_time_s).max(0.0);
            let relaxation_time_90_s = (t90_time_s - peak_time_s).max(0.0);

            // Peak contraction velocity (max positive slope before peak)
            let mut max_up_vel = 0.0_f64;
            for j in left_valley..pk {
                let slope = (waveform[j + 1] - waveform[j]) * params.fps;
                if slope > max_up_vel {
                    max_up_vel = slope;
                }
            }
            // Peak relaxation velocity (max downward slope magnitude after peak)
            let mut max_dn_vel = 0.0_f64;
            for j in pk..right_valley {
                let slope = (waveform[j] - waveform[j + 1]) * params.fps;
                if slope > max_dn_vel {
                    max_dn_vel = slope;
                }
            }

            beats.push(BeatEvent {
                beat_index: idx,
                peak_frame: pk,
                peak_time_s,
                onset_time_s,
                t90_time_s,
                amplitude: amp,
                time_to_peak_s,
                relaxation_time_90_s,
                peak_contraction_velocity: max_up_vel,
                peak_relaxation_velocity: max_dn_vel,
            });
        }
    }

    let beat_count = beats.len();
    let ibis: Vec<f64> = beats
        .windows(2)
        .map(|w| w[1].peak_time_s - w[0].peak_time_s)
        .filter(|&d| d > 0.0 && d.is_finite())
        .collect();
    let (mean_ibi_s, std_ibi_s) = mean_std_f64(&ibis).unwrap_or((0.0, 0.0));
    let frequency_hz = if mean_ibi_s > 1e-12 {
        1.0 / mean_ibi_s
    } else if beat_count == 1 && fft_frequency_hz > 0.0 {
        fft_frequency_hz
    } else {
        0.0
    };
    let bpm = 60.0 * frequency_hz;
    let arrhythmia_index_cv_pct = if ibis.len() >= 2 && mean_ibi_s > 1e-12 {
        100.0 * std_ibi_s / mean_ibi_s
    } else {
        0.0
    };

    let inv_b = if beat_count > 0 {
        1.0 / (beat_count as f64)
    } else {
        0.0
    };
    let mean_amplitude = beats.iter().map(|b| b.amplitude).sum::<f64>() * inv_b;
    let mean_time_to_peak_s = beats.iter().map(|b| b.time_to_peak_s).sum::<f64>() * inv_b;
    let mean_relaxation_time_90_s =
        beats.iter().map(|b| b.relaxation_time_90_s).sum::<f64>() * inv_b;
    let mean_peak_contraction_velocity = beats
        .iter()
        .map(|b| b.peak_contraction_velocity)
        .sum::<f64>()
        * inv_b;
    let mean_peak_relaxation_velocity = beats
        .iter()
        .map(|b| b.peak_relaxation_velocity)
        .sum::<f64>()
        * inv_b;

    let mut db = DigestBuilder::new();
    db.push_usize(frame_count);
    db.push_usize(width);
    db.push_usize(height);
    db.push_f64(params.fps);
    db.push_usize(ref_idx);
    db.push_usize(beat_count);
    db.push_f64(bpm);
    db.push_f64(arrhythmia_index_cv_pct);
    db.push_f64(mean_time_to_peak_s);
    db.push_f64(mean_relaxation_time_90_s);
    for b in &beats {
        db.push_usize(b.peak_frame);
        db.push_f64(b.peak_time_s);
        db.push_f64(b.amplitude);
    }
    let report_sha256 = db.finish();

    Ok(BeatKineticsReport {
        frame_count,
        width,
        height,
        fps: params.fps,
        reference_frame_idx: ref_idx,
        active_waveform_mode,
        beat_count,
        bpm,
        frequency_hz,
        fft_frequency_hz,
        mean_ibi_s,
        std_ibi_s,
        arrhythmia_index_cv_pct,
        mean_amplitude,
        mean_time_to_peak_s,
        mean_relaxation_time_90_s,
        mean_peak_contraction_velocity,
        mean_peak_relaxation_velocity,
        beats,
        time_s,
        waveform,
        frame_diff_waveform,
        optical_flow_waveform,
        report_sha256,
    })
}

// ---------------------------------------------------------------------------
// 2. Overhead Arena Behavior Tracking (Open Field / Plus-Maze / Water-Maze)
// ---------------------------------------------------------------------------

/// Named polygon region of interest inside an overhead behavioral arena.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArenaZone {
    pub name: String,
    pub polygon_px: Vec<[f64; 2]>,
}

fn default_arena_fps() -> f64 {
    30.0
}
fn default_px_per_cm() -> f64 {
    10.0
}
fn default_min_animal_area() -> usize {
    4
}
fn default_freezing_speed_cm_s() -> f64 {
    0.5
}
fn default_freezing_min_dur_s() -> f64 {
    0.25
}
fn default_heatmap_sigma() -> f64 {
    1.5
}

/// Parameters for overhead arena centroid tracking, polygon zones, freezing & heatmap.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArenaBehaviorParams {
    #[serde(default = "default_arena_fps")]
    pub fps: f64,
    #[serde(default = "default_px_per_cm")]
    pub px_per_cm: f64,
    /// `true` for dark animal (e.g. C57BL/6 mouse) on light floor; `false` for light on dark.
    #[serde(default = "default_true")]
    pub dark_animal: bool,
    /// Optional fixed background-subtraction contrast threshold.
    #[serde(default)]
    pub manual_threshold: Option<f64>,
    #[serde(default = "default_min_animal_area")]
    pub min_animal_area_px: usize,
    /// Maximum allowed inter-frame jump (`px`) for outlier rejection (`None` = unconstrained).
    #[serde(default)]
    pub max_jump_px: Option<f64>,
    /// Speed ceiling (`cm/s`) below which an interval is considered freezing / immobile.
    #[serde(default = "default_freezing_speed_cm_s")]
    pub freezing_speed_threshold_cm_s: f64,
    /// Minimum contiguous bout duration (`s`) required to classify freezing.
    #[serde(default = "default_freezing_min_dur_s")]
    pub freezing_min_duration_s: f64,
    /// Gaussian splat sigma (`px`) for the 2D occupancy heatmap (`0.0` = raw pixel bin counts).
    #[serde(default = "default_heatmap_sigma")]
    pub heatmap_sigma_px: f64,
}

impl Default for ArenaBehaviorParams {
    fn default() -> Self {
        Self {
            fps: default_arena_fps(),
            px_per_cm: default_px_per_cm(),
            dark_animal: true,
            manual_threshold: None,
            min_animal_area_px: default_min_animal_area(),
            max_jump_px: None,
            freezing_speed_threshold_cm_s: default_freezing_speed_cm_s(),
            freezing_min_duration_s: default_freezing_min_dur_s(),
            heatmap_sigma_px: default_heatmap_sigma(),
        }
    }
}

/// Per-frame tracked animal centroid and kinematics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArenaFramePoint {
    pub frame: usize,
    pub time_s: f64,
    pub x_px: f64,
    pub y_px: f64,
    pub speed_cm_s: f64,
    pub detected: bool,
    pub is_freezing: bool,
}

/// Per-zone dwell time, entries, distance, and latency metrics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArenaZoneStats {
    pub name: String,
    pub dwell_frames: usize,
    pub dwell_time_s: f64,
    pub dwell_pct: f64,
    /// Number of contiguous visits/entries into this zone.
    pub entries: usize,
    pub distance_in_zone_cm: f64,
    pub latency_to_first_entry_s: Option<f64>,
}

/// Complete overhead arena behavioral tracking report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArenaBehaviorReport {
    pub frame_count: usize,
    pub width: usize,
    pub height: usize,
    pub fps: f64,
    pub px_per_cm: f64,
    pub duration_s: f64,
    pub detected_frames: usize,
    /// `true` when too few frames had a valid animal detection (`< 2` frames or `< 20%` detection rate).
    #[serde(default)]
    pub insufficient_detection: bool,
    pub total_distance_px: f64,
    pub total_distance_cm: f64,
    pub mean_speed_cm_s: f64,
    pub max_speed_cm_s: f64,
    pub freezing_frames: usize,
    pub freezing_time_s: f64,
    pub freezing_pct: f64,
    pub trajectory: Vec<ArenaFramePoint>,
    pub zone_stats: Vec<ArenaZoneStats>,
    /// 2D occupancy heatmap (`width * height`) in seconds spent per pixel.
    pub occupancy_heatmap: Vec<f32>,
    pub report_sha256: String,
}

/// Exact ray-casting point-in-polygon test (inclusive of polygon edges/vertices).
pub fn point_in_polygon(x: f64, y: f64, poly: &[[f64; 2]]) -> bool {
    let m = poly.len();
    if m < 3 || !x.is_finite() || !y.is_finite() {
        return false;
    }
    let mut inside = false;
    let mut j = m - 1;
    for i in 0..m {
        let [xi, yi] = poly[i];
        let [xj, yj] = poly[j];
        // Boundary segment inclusion check
        let dx = xj - xi;
        let dy = yj - yi;
        let len2 = dx * dx + dy * dy;
        if len2 > 1e-18 {
            let t = (((x - xi) * dx + (y - yi) * dy) / len2).clamp(0.0, 1.0);
            let px = xi + t * dx;
            let py = yi + t * dy;
            if det_hypot(x - px, y - py) <= 1e-9 {
                return true;
            }
        }
        let intersects = ((yi > y) != (yj > y)) && (x < (xj - xi) * (y - yi) / (yj - yi) + xi);
        if intersects {
            inside = !inside;
        }
        j = i;
    }
    inside
}

/// Track an animal's centroid across an overhead `(T, H, W)` arena stack, quantifying
/// distance (`cm`/`px`), mean/max speed, polygon zone dwell & entries, freezing %, and
/// a 2D occupancy heatmap (`Vec<f32>`).
pub fn analyze_arena_behavior(
    frames: &[f32],
    frame_count: usize,
    width: usize,
    height: usize,
    zones: &[ArenaZone],
    params: &ArenaBehaviorParams,
) -> EngineResult<ArenaBehaviorReport> {
    let plane_len = validate_stack_dims(frame_count, width, height, frames.len())?;
    if !params.fps.is_finite() || params.fps <= 0.0 {
        return Err(EngineError::InvalidInput(
            "fps must be finite and > 0".into(),
        ));
    }
    if !params.px_per_cm.is_finite() || params.px_per_cm <= 0.0 {
        return Err(EngineError::InvalidInput(
            "px_per_cm must be finite and > 0".into(),
        ));
    }
    if !params.freezing_speed_threshold_cm_s.is_finite()
        || params.freezing_speed_threshold_cm_s < 0.0
    {
        return Err(EngineError::InvalidInput(
            "freezing_speed_threshold_cm_s must be finite and >= 0".into(),
        ));
    }

    let planes: Vec<Vec<f64>> = (0..frame_count)
        .map(|t| sanitize_f32_plane(&frames[t * plane_len..(t + 1) * plane_len]))
        .collect();

    // Freeze-robust background image: p90 across temporal samples for dark animal, p10 for bright
    let sample_count = frame_count.min(64);
    let sample_indices: Vec<usize> = if sample_count <= 1 {
        vec![0]
    } else {
        (0..sample_count)
            .map(|k| (k * (frame_count - 1)) / (sample_count - 1))
            .collect()
    };
    let mut bg = vec![0.0_f64; plane_len];
    let bg_pct = if params.dark_animal { 90.0 } else { 10.0 };
    let mut col_buf = vec![0.0_f64; sample_indices.len()];
    for p in 0..plane_len {
        for (k, &ti) in sample_indices.iter().enumerate() {
            col_buf[k] = planes[ti][p];
        }
        bg[p] = percentile_f64(&col_buf, bg_pct).unwrap_or(planes[0][p]);
    }

    // Check if the animal was completely motionless (100% frozen) so temporal bg swallowed it
    let mut max_temp_diff = 0.0_f64;
    let mut global_min = f64::INFINITY;
    let mut global_max = f64::NEG_INFINITY;
    for &ti in &sample_indices {
        for p in 0..plane_len {
            let v = planes[ti][p];
            if v < global_min {
                global_min = v;
            }
            if v > global_max {
                global_max = v;
            }
            let d = if params.dark_animal {
                bg[p] - v
            } else {
                v - bg[p]
            };
            if d > max_temp_diff {
                max_temp_diff = d;
            }
        }
    }
    let use_spatial_fallback = max_temp_diff < 0.05 * (global_max - global_min).max(1e-9);

    let dt = 1.0 / params.fps;
    let inv_px_cm = 1.0 / params.px_per_cm;
    let min_area = params.min_animal_area_px.max(1);

    let mut trajectory: Vec<ArenaFramePoint> = Vec::with_capacity(frame_count);
    let mut last_det: Option<(usize, f64, f64)> = None;
    let mut detected_frames = 0usize;
    let mut diff_buf = vec![0.0_f64; plane_len];

    for (t, plane) in planes.iter().enumerate() {
        let spatial_bg = if use_spatial_fallback {
            percentile_f64(plane, bg_pct).unwrap_or(0.0)
        } else {
            0.0
        };
        let mut peak_d = 0.0_f64;
        for p in 0..plane_len {
            let bval = if use_spatial_fallback {
                spatial_bg
            } else {
                bg[p]
            };
            let d = if params.dark_animal {
                (bval - plane[p]).max(0.0)
            } else {
                (plane[p] - bval).max(0.0)
            };
            diff_buf[p] = d;
            if d > peak_d {
                peak_d = d;
            }
        }

        let mad = mad_sigma_f64(&diff_buf).unwrap_or(0.0);
        let thresh = match params.manual_threshold {
            Some(th) if th.is_finite() => th,
            _ => (0.5 * peak_d).max(5.0 * mad).max(1e-6),
        };

        let mut found_xy: Option<(f64, f64)> = None;
        if peak_d >= thresh {
            let fg: Vec<bool> = diff_buf.iter().map(|&d| d >= thresh).collect();
            let (cc_labels, cc_count) = connected_components_2d(&fg, width, height);
            if cc_count > 0 {
                let k = cc_count as usize;
                let mut areas = vec![0usize; k + 1];
                let mut w_sums = vec![NeumaierSum::new(); k + 1];
                let mut wx_sums = vec![NeumaierSum::new(); k + 1];
                let mut wy_sums = vec![NeumaierSum::new(); k + 1];

                for idx in 0..plane_len {
                    let cid = cc_labels[idx] as usize;
                    if cid == 0 {
                        continue;
                    }
                    let w = diff_buf[idx];
                    areas[cid] += 1;
                    w_sums[cid].add(w);
                    wx_sums[cid].add(w * ((idx % width) as f64));
                    wy_sums[cid].add(w * ((idx / width) as f64));
                }

                // Prefer largest valid component (scaling max_jump_px by elapsed frames since last detection)
                let mut best_cid = 0usize;
                let mut best_area = 0usize;
                for cid in 1..=k {
                    if areas[cid] < min_area {
                        continue;
                    }
                    let wt = w_sums[cid].total();
                    if wt <= 1e-12 {
                        continue;
                    }
                    let cx = wx_sums[cid].total() / wt;
                    let cy = wy_sums[cid].total() / wt;
                    if let (Some(max_j), Some((last_t, lx, ly))) = (params.max_jump_px, last_det) {
                        if max_j.is_finite() && max_j > 0.0 {
                            let elapsed = t.saturating_sub(last_t).max(1) as f64;
                            if det_hypot(cx - lx, cy - ly) > max_j * elapsed {
                                continue;
                            }
                        }
                    }
                    if areas[cid] > best_area {
                        best_area = areas[cid];
                        best_cid = cid;
                    }
                }
                if best_cid > 0 {
                    let wt = w_sums[best_cid].total();
                    found_xy = Some((
                        wx_sums[best_cid].total() / wt,
                        wy_sums[best_cid].total() / wt,
                    ));
                }
            }
        }

        let (x_px, y_px, detected) = match found_xy {
            Some((cx, cy)) => {
                last_det = Some((t, cx, cy));
                detected_frames += 1;
                (cx, cy, true)
            }
            None => {
                let (lx, ly) = last_det
                    .map(|(_, x, y)| (x, y))
                    .unwrap_or(((width as f64) * 0.5, (height as f64) * 0.5));
                (lx, ly, false)
            }
        };

        trajectory.push(ArenaFramePoint {
            frame: t,
            time_s: (t as f64) * dt,
            x_px,
            y_px,
            speed_cm_s: 0.0,
            detected,
            is_freezing: false,
        });
    }

    let detection_rate = if frame_count > 0 {
        (detected_frames as f64) / (frame_count as f64)
    } else {
        0.0
    };
    let insufficient_detection = detected_frames < 2 || detection_rate < 0.20;

    // Kinematics: distance & instantaneous speed strictly over detected frames
    let mut dist_px_sum = NeumaierSum::new();
    let mut tracked_duration_s = 0.0_f64;
    let mut max_speed_cm_s = 0.0_f64;
    let mut prev_det_idx: Option<usize> = None;
    for t in 0..frame_count {
        if !trajectory[t].detected {
            trajectory[t].speed_cm_s = 0.0;
            continue;
        }
        if let Some(pt_idx) = prev_det_idx {
            let step_px = det_hypot(
                trajectory[t].x_px - trajectory[pt_idx].x_px,
                trajectory[t].y_px - trajectory[pt_idx].y_px,
            );
            let dt_step = ((t - pt_idx) as f64) * dt;
            dist_px_sum.add(step_px);
            tracked_duration_s += dt_step;
            let spd = if dt_step > 1e-12 {
                (step_px * inv_px_cm) / dt_step
            } else {
                0.0
            };
            trajectory[t].speed_cm_s = spd;
            if spd > max_speed_cm_s {
                max_speed_cm_s = spd;
            }
        }
        prev_det_idx = Some(t);
    }
    if frame_count >= 2 && trajectory[0].detected && trajectory[1].detected {
        trajectory[0].speed_cm_s = trajectory[1].speed_cm_s;
    }

    let total_distance_px = dist_px_sum.total();
    let total_distance_cm = total_distance_px * inv_px_cm;
    let duration_s = if frame_count > 1 {
        ((frame_count - 1) as f64) * dt
    } else {
        dt
    };
    let mean_speed_cm_s = if tracked_duration_s > 1e-12 {
        total_distance_cm / tracked_duration_s
    } else {
        0.0
    };

    // Sustained freezing bouts strictly over consecutive detected intervals (never undetected frames)
    let min_bout_frames = (det_ceil(params.freezing_min_duration_s * params.fps) as usize).max(1);
    let mut freezing_intervals = vec![false; frame_count];
    let mut valid_interval_count = 0usize;
    if frame_count >= 2 && !insufficient_detection {
        let mut run_start: Option<usize> = None;
        for t in 1..frame_count {
            let both_det = trajectory[t].detected && trajectory[t - 1].detected;
            if both_det {
                valid_interval_count += 1;
            }
            let slow = both_det
                && trajectory[t].speed_cm_s <= params.freezing_speed_threshold_cm_s + 1e-12;
            match (run_start, slow) {
                (None, true) => run_start = Some(t),
                (Some(s), false) => {
                    if t - s >= min_bout_frames {
                        for slot in freezing_intervals.iter_mut().take(t).skip(s) {
                            *slot = true;
                        }
                    }
                    run_start = None;
                }
                _ => {}
            }
        }
        if let Some(s) = run_start {
            if frame_count - s >= min_bout_frames {
                for slot in freezing_intervals.iter_mut().take(frame_count).skip(s) {
                    *slot = true;
                }
            }
        }
        freezing_intervals[0] =
            trajectory[0].detected && trajectory[1].detected && freezing_intervals[1];
    }
    let mut freezing_frames = 0usize;
    for t in 0..frame_count {
        trajectory[t].is_freezing = freezing_intervals[t];
        if t >= 1 && freezing_intervals[t] {
            freezing_frames += 1;
        }
    }
    let freezing_time_s = (freezing_frames as f64) * dt;
    let freezing_pct = if !insufficient_detection && valid_interval_count > 0 {
        100.0 * (freezing_frames as f64) / (valid_interval_count as f64)
    } else {
        0.0
    };

    // Polygon zone statistics (strictly over detected frames)
    let mut zone_stats = Vec::with_capacity(zones.len());
    for z in zones {
        let mut dwell_frames = 0usize;
        let mut entries = 0usize;
        let mut prev_in = false;
        let mut prev_det_pos: Option<(f64, f64)> = None;
        let mut dist_in_zone = NeumaierSum::new();
        let mut first_entry_s: Option<f64> = None;

        for pt in &trajectory {
            if !pt.detected {
                continue;
            }
            let inside = point_in_polygon(pt.x_px, pt.y_px, &z.polygon_px);
            if inside {
                dwell_frames += 1;
                if !prev_in {
                    entries += 1;
                    if first_entry_s.is_none() {
                        first_entry_s = Some(pt.time_s);
                    }
                } else if let Some((px, py)) = prev_det_pos {
                    let step_cm = det_hypot(pt.x_px - px, pt.y_px - py) * inv_px_cm;
                    dist_in_zone.add(step_cm);
                }
            }
            prev_in = inside;
            prev_det_pos = Some((pt.x_px, pt.y_px));
        }

        let dwell_time_s = (dwell_frames as f64) * dt;
        let dwell_pct = if detected_frames > 0 {
            100.0 * (dwell_frames as f64) / (detected_frames as f64)
        } else {
            0.0
        };
        zone_stats.push(ArenaZoneStats {
            name: z.name.clone(),
            dwell_frames,
            dwell_time_s,
            dwell_pct,
            entries,
            distance_in_zone_cm: dist_in_zone.total(),
            latency_to_first_entry_s: first_entry_s,
        });
    }

    // 2D occupancy heatmap (seconds per pixel over detected frames, optional Gaussian smoothing)
    let mut heat_f64 = vec![0.0_f64; plane_len];
    for pt in &trajectory {
        if !pt.detected {
            continue;
        }
        let ix = (det_floor(pt.x_px + 0.5) as isize).clamp(0, (width - 1) as isize) as usize;
        let iy = (det_floor(pt.y_px + 0.5) as isize).clamp(0, (height - 1) as isize) as usize;
        heat_f64[iy * width + ix] += dt;
    }
    if params.heatmap_sigma_px > 0.0 && params.heatmap_sigma_px.is_finite() {
        heat_f64 = separable_gaussian_blur(&heat_f64, width, height, params.heatmap_sigma_px);
    }
    let occupancy_heatmap: Vec<f32> = heat_f64.into_iter().map(|v| v.max(0.0) as f32).collect();

    let mut db = DigestBuilder::new();
    db.push_usize(frame_count);
    db.push_usize(width);
    db.push_usize(height);
    db.push_f64(total_distance_cm);
    db.push_f64(mean_speed_cm_s);
    db.push_f64(max_speed_cm_s);
    db.push_f64(freezing_pct);
    if insufficient_detection {
        db.push_u8(1);
    }
    db.push_usize(zone_stats.len());
    for zs in &zone_stats {
        db.push_str(&zs.name);
        db.push_usize(zs.dwell_frames);
        db.push_usize(zs.entries);
        db.push_f64(zs.dwell_pct);
    }
    let report_sha256 = db.finish();

    Ok(ArenaBehaviorReport {
        frame_count,
        width,
        height,
        fps: params.fps,
        px_per_cm: params.px_per_cm,
        duration_s,
        detected_frames,
        insufficient_detection,
        total_distance_px,
        total_distance_cm,
        mean_speed_cm_s,
        max_speed_cm_s,
        freezing_frames,
        freezing_time_s,
        freezing_pct,
        trajectory,
        zone_stats,
        occupancy_heatmap,
        report_sha256,
    })
}

// ---------------------------------------------------------------------------
// 3. WHO / CASA Sperm & Microswimmer Motility
// ---------------------------------------------------------------------------

/// Single swimmer trajectory input (in pixel coordinates with frame indices).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CasaTrackPointInput {
    pub frame: usize,
    pub x_px: f64,
    pub y_px: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CasaTrackInput {
    pub track_id: u32,
    pub points: Vec<CasaTrackPointInput>,
}

fn default_casa_fps() -> f64 {
    60.0
}
fn default_casa_pixel_um() -> f64 {
    1.0
}
fn default_vap_window() -> usize {
    5
}
fn default_min_casa_points() -> usize {
    5
}
fn default_motile_vcl() -> f64 {
    5.0
}
fn default_prog_vsl() -> f64 {
    25.0
}
fn default_prog_str() -> f64 {
    0.75
}

/// Parameters for WHO / Hamilton Thorne CASA motility calculations.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CasaParams {
    #[serde(default = "default_casa_fps")]
    pub fps: f64,
    #[serde(default = "default_casa_pixel_um")]
    pub pixel_size_um: f64,
    /// Odd moving-average smoothing window (frames) for Average Path (VAP/ALH/BCF).
    #[serde(default = "default_vap_window")]
    pub vap_smooth_window: usize,
    /// Minimum points per track to evaluate CASA kinematics.
    #[serde(default = "default_min_casa_points")]
    pub min_track_points: usize,
    /// VCL threshold (`µm/s`) separating motile vs immotile swimmers.
    #[serde(default = "default_motile_vcl")]
    pub motile_vcl_min_um_s: f64,
    /// VSL threshold (`µm/s`) for WHO progressive motility.
    #[serde(default = "default_prog_vsl")]
    pub progressive_vsl_min_um_s: f64,
    /// STR (`VSL/VAP`) threshold (`0..=1`) for WHO/Hamilton Thorne progressive motility.
    #[serde(default = "default_prog_str")]
    pub progressive_str_min: f64,
}

impl Default for CasaParams {
    fn default() -> Self {
        Self {
            fps: default_casa_fps(),
            pixel_size_um: default_casa_pixel_um(),
            vap_smooth_window: default_vap_window(),
            min_track_points: default_min_casa_points(),
            motile_vcl_min_um_s: default_motile_vcl(),
            progressive_vsl_min_um_s: default_prog_vsl(),
            progressive_str_min: default_prog_str(),
        }
    }
}

/// WHO motility grade for an individual swimmer track.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CasaMotilityClass {
    Immotile,
    NonProgressive,
    Progressive,
}

/// Exact WHO / CASA motility parameters for one tracked swimmer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CasaTrackMetrics {
    pub track_id: u32,
    pub point_count: usize,
    pub duration_s: f64,
    /// Curvilinear velocity (`µm/s`).
    pub vcl_um_s: f64,
    /// Straight-line velocity (`µm/s`).
    pub vsl_um_s: f64,
    /// Average path velocity (`µm/s`).
    pub vap_um_s: f64,
    /// Linearity = `VSL / VCL` (`0..=1`).
    pub lin: f64,
    /// Straightness (WHO STR) = `VSL / VAP` (`0..=1`).
    pub str_ratio: f64,
    /// Wobble = `VAP / VCL` (`0..=1`).
    pub wob: f64,
    /// Amplitude of Lateral Head displacement (`µm`, peak-to-peak `2 * mean_peak_offset`).
    pub alh_um: f64,
    /// Beat-Cross Frequency (`Hz`, average-path crossings per second).
    pub bcf_hz: f64,
    pub motility_class: CasaMotilityClass,
}

/// Cohort-level WHO / CASA motility report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CasaReport {
    pub track_count: usize,
    pub motile_count: usize,
    pub progressive_count: usize,
    pub non_progressive_count: usize,
    pub immotile_count: usize,
    pub pct_motile: f64,
    pub pct_progressive: f64,
    pub mean_vcl_um_s: f64,
    pub mean_vsl_um_s: f64,
    pub mean_vap_um_s: f64,
    pub mean_lin: f64,
    pub mean_str_ratio: f64,
    pub mean_wob: f64,
    pub mean_alh_um: f64,
    pub mean_bcf_hz: f64,
    pub tracks: Vec<CasaTrackMetrics>,
    pub report_sha256: String,
}

/// Compute exact WHO/CASA motility parameters (`VCL, VSL, VAP, LIN, STR, WOB, ALH, BCF`,
/// `% motile`, `% progressive`) from swimmer trajectories.
pub fn analyze_casa_motility(
    tracks: &[CasaTrackInput],
    params: &CasaParams,
) -> EngineResult<CasaReport> {
    if !params.fps.is_finite() || params.fps <= 0.0 {
        return Err(EngineError::InvalidInput(
            "fps must be finite and > 0".into(),
        ));
    }
    if !params.pixel_size_um.is_finite() || params.pixel_size_um <= 0.0 {
        return Err(EngineError::InvalidInput(
            "pixel_size_um must be finite and > 0".into(),
        ));
    }

    let min_pts = params.min_track_points.max(2);
    let win = if params.vap_smooth_window % 2 == 0 {
        params.vap_smooth_window + 1
    } else {
        params.vap_smooth_window
    }
    .max(3);
    let half = win / 2;
    let px_um = params.pixel_size_um;
    let dt = 1.0 / params.fps;

    let mut out_tracks = Vec::new();
    let mut motile_count = 0usize;
    let mut progressive_count = 0usize;
    let mut non_progressive_count = 0usize;
    let mut immotile_count = 0usize;

    for tr in tracks {
        let mut pts: Vec<(usize, f64, f64)> = tr
            .points
            .iter()
            .filter(|p| p.x_px.is_finite() && p.y_px.is_finite())
            .map(|p| (p.frame, p.x_px * px_um, p.y_px * px_um))
            .collect();
        pts.sort_by_key(|&(f, _, _)| f);
        pts.dedup_by_key(|p| p.0);

        let n = pts.len();
        if n < min_pts {
            continue;
        }
        let span_frames = pts[n - 1].0.saturating_sub(pts[0].0);
        if span_frames == 0 {
            continue;
        }
        let duration_s = (span_frames as f64) * dt;

        // 1. VCL: total curvilinear path length / duration
        let mut curv_sum = NeumaierSum::new();
        for w in pts.windows(2) {
            curv_sum.add(det_hypot(w[1].1 - w[0].1, w[1].2 - w[0].2));
        }
        let vcl_um_s = curv_sum.total() / duration_s;

        // 2. VSL: straight-line displacement / duration
        let straight_dist = det_hypot(pts[n - 1].1 - pts[0].1, pts[n - 1].2 - pts[0].2);
        let vsl_um_s = straight_dist / duration_s;

        // 3. Smoothed Average Path (symmetric running mean) & VAP
        let mut avg_path: Vec<(f64, f64)> = Vec::with_capacity(n);
        for i in 0..n {
            let r = half.min(i).min(n - 1 - i);
            let mut sx = NeumaierSum::new();
            let mut sy = NeumaierSum::new();
            for &(_, x, y) in &pts[(i - r)..=(i + r)] {
                sx.add(x);
                sy.add(y);
            }
            let cnt = (2 * r + 1) as f64;
            avg_path.push((sx.total() / cnt, sy.total() / cnt));
        }

        // Compute VAP over the interior full-window average path when available (eliminates endpoint bias)
        let (i0, i1) = if n > 2 * half {
            (half, n - 1 - half)
        } else {
            (0, n - 1)
        };
        let vap_span_frames = pts[i1].0.saturating_sub(pts[i0].0);
        let mut avg_len = NeumaierSum::new();
        for i in i0..i1 {
            avg_len.add(det_hypot(
                avg_path[i + 1].0 - avg_path[i].0,
                avg_path[i + 1].1 - avg_path[i].1,
            ));
        }
        let raw_vap = if vap_span_frames > 0 {
            avg_len.total() / ((vap_span_frames as f64) * dt)
        } else {
            vsl_um_s
        };
        let vap_um_s = raw_vap.clamp(vsl_um_s.min(vcl_um_s), vcl_um_s);

        // 4. Ratios: LIN, STR, WOB
        let lin = if vcl_um_s > 1e-12 {
            (vsl_um_s / vcl_um_s).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let str_ratio = if vap_um_s > 1e-12 {
            (vsl_um_s / vap_um_s).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let wob = if vcl_um_s > 1e-12 {
            (vap_um_s / vcl_um_s).clamp(0.0, 1.0)
        } else {
            0.0
        };

        // 5. Signed lateral displacement from average path -> ALH & BCF
        let mut signed_lat = Vec::with_capacity(i1 - i0 + 1);
        for i in i0..=i1 {
            let im = i.saturating_sub(1);
            let ip = (i + 1).min(n - 1);
            let tx = avg_path[ip].0 - avg_path[im].0;
            let ty = avg_path[ip].1 - avg_path[im].1;
            let tlen = det_hypot(tx, ty);
            let rx = pts[i].1 - avg_path[i].0;
            let ry = pts[i].2 - avg_path[i].1;
            let s_d = if tlen > 1e-12 {
                (tx * ry - ty * rx) / tlen
            } else {
                0.0
            };
            signed_lat.push(s_d);
        }

        // BCF: exact zero crossings of signed lateral offset per second
        let mut crossings = 0usize;
        let mut last_sign = 0i8;
        for &d in &signed_lat {
            let s = if d > 1e-9 {
                1i8
            } else if d < -1e-9 {
                -1i8
            } else {
                0i8
            };
            if s != 0 {
                if last_sign != 0 && s != last_sign {
                    crossings += 1;
                }
                last_sign = s;
            }
        }
        let interior_dur_s = ((pts[i1].0.saturating_sub(pts[i0].0)) as f64) * dt;
        let bcf_hz = if interior_dur_s > 1e-12 {
            (crossings as f64) / interior_dur_s
        } else {
            0.0
        };

        // ALH: 2 * mean(|local lateral extrema|) (exact peak-to-peak width 2A for sinusoid A*sin).
        // When crossings == 0 (e.g. a smooth non-oscillating circular arc where moving-average chord
        // sagitta produces a constant one-sided offset), head beat amplitude ALH is 0.0.
        let alh_um = if crossings == 0 {
            0.0
        } else {
            let mut peak_devs = Vec::new();
            let m = signed_lat.len();
            if m >= 3 {
                for i in 1..(m - 1) {
                    let prev = signed_lat[i - 1];
                    let cur = signed_lat[i];
                    let next = signed_lat[i + 1];
                    if (cur > 0.0 && cur >= prev && cur > next)
                        || (cur < 0.0 && cur <= prev && cur < next)
                    {
                        peak_devs.push(det_fabs(cur));
                    }
                }
            }
            if !peak_devs.is_empty() {
                2.0 * (peak_devs.iter().sum::<f64>() / (peak_devs.len() as f64))
            } else {
                2.0 * signed_lat
                    .iter()
                    .map(|&v| det_fabs(v))
                    .fold(0.0_f64, f64::max)
            }
        };

        let motility_class = if vcl_um_s < params.motile_vcl_min_um_s {
            immotile_count += 1;
            CasaMotilityClass::Immotile
        } else if vsl_um_s >= params.progressive_vsl_min_um_s
            && str_ratio >= params.progressive_str_min
        {
            motile_count += 1;
            progressive_count += 1;
            CasaMotilityClass::Progressive
        } else {
            motile_count += 1;
            non_progressive_count += 1;
            CasaMotilityClass::NonProgressive
        };

        out_tracks.push(CasaTrackMetrics {
            track_id: tr.track_id,
            point_count: n,
            duration_s,
            vcl_um_s,
            vsl_um_s,
            vap_um_s,
            lin,
            str_ratio,
            wob,
            alh_um,
            bcf_hz,
            motility_class,
        });
    }

    let k = out_tracks.len();
    let inv = if k > 0 { 1.0 / (k as f64) } else { 0.0 };
    let pct_motile = if k > 0 {
        100.0 * (motile_count as f64) * inv
    } else {
        0.0
    };
    let pct_progressive = if k > 0 {
        100.0 * (progressive_count as f64) * inv
    } else {
        0.0
    };

    // Mean kinematic indices across motile tracks (or all tracks if none motile)
    let kin_slice: Vec<&CasaTrackMetrics> = if motile_count > 0 {
        out_tracks
            .iter()
            .filter(|t| t.motility_class != CasaMotilityClass::Immotile)
            .collect()
    } else {
        out_tracks.iter().collect()
    };
    let k_inv = if !kin_slice.is_empty() {
        1.0 / (kin_slice.len() as f64)
    } else {
        0.0
    };

    let mean_vcl_um_s = kin_slice.iter().map(|t| t.vcl_um_s).sum::<f64>() * k_inv;
    let mean_vsl_um_s = kin_slice.iter().map(|t| t.vsl_um_s).sum::<f64>() * k_inv;
    let mean_vap_um_s = kin_slice.iter().map(|t| t.vap_um_s).sum::<f64>() * k_inv;
    let mean_lin = kin_slice.iter().map(|t| t.lin).sum::<f64>() * k_inv;
    let mean_str_ratio = kin_slice.iter().map(|t| t.str_ratio).sum::<f64>() * k_inv;
    let mean_wob = kin_slice.iter().map(|t| t.wob).sum::<f64>() * k_inv;
    let mean_alh_um = kin_slice.iter().map(|t| t.alh_um).sum::<f64>() * k_inv;
    let mean_bcf_hz = kin_slice.iter().map(|t| t.bcf_hz).sum::<f64>() * k_inv;

    let mut db = DigestBuilder::new();
    db.push_usize(k);
    db.push_usize(motile_count);
    db.push_usize(progressive_count);
    db.push_f64(mean_vcl_um_s);
    db.push_f64(mean_vsl_um_s);
    db.push_f64(mean_vap_um_s);
    db.push_f64(mean_lin);
    db.push_f64(mean_str_ratio);
    db.push_f64(mean_wob);
    db.push_f64(mean_alh_um);
    db.push_f64(mean_bcf_hz);
    for t in &out_tracks {
        db.push_u32(t.track_id);
        db.push_f64(t.vcl_um_s);
        db.push_f64(t.vsl_um_s);
        db.push_f64(t.vap_um_s);
    }
    let report_sha256 = db.finish();

    Ok(CasaReport {
        track_count: k,
        motile_count,
        progressive_count,
        non_progressive_count,
        immotile_count,
        pct_motile,
        pct_progressive,
        mean_vcl_um_s,
        mean_vsl_um_s,
        mean_vap_um_s,
        mean_lin,
        mean_str_ratio,
        mean_wob,
        mean_alh_um,
        mean_bcf_hz,
        tracks: out_tracks,
        report_sha256,
    })
}

fn default_casa_max_link() -> f64 {
    12.0
}
fn default_casa_min_area() -> usize {
    3
}

/// Parameters for end-to-end CASA motility extraction from raw `(T, H, W)` video stacks.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CasaStackParams {
    #[serde(default)]
    pub casa: CasaParams,
    /// `false` for bright phase-contrast/fluorescence heads on dark background; `true` for dark heads.
    #[serde(default)]
    pub dark_objects: bool,
    #[serde(default)]
    pub manual_threshold: Option<f64>,
    #[serde(default = "default_casa_min_area")]
    pub min_object_area_px: usize,
    #[serde(default = "default_casa_max_link")]
    pub max_link_dist_px: f64,
    #[serde(default)]
    pub max_gap_frames: usize,
}

impl Default for CasaStackParams {
    fn default() -> Self {
        Self {
            casa: CasaParams::default(),
            dark_objects: false,
            manual_threshold: None,
            min_object_area_px: default_casa_min_area(),
            max_link_dist_px: default_casa_max_link(),
            max_gap_frames: 1,
        }
    }
}

/// Detect swimmers in a `(T, H, W)` stack, link them with exact LAP tracking, and compute
/// full WHO / CASA motility metrics.
pub fn analyze_casa_motility_from_stack(
    frames: &[f32],
    frame_count: usize,
    width: usize,
    height: usize,
    params: &CasaStackParams,
) -> EngineResult<CasaReport> {
    let plane_len = validate_stack_dims(frame_count, width, height, frames.len())?;
    let min_area = params.min_object_area_px.max(1);
    let mut frame_dets: Vec<Vec<TrackedDetection>> = Vec::with_capacity(frame_count);

    for t in 0..frame_count {
        let plane = sanitize_f32_plane(&frames[t * plane_len..(t + 1) * plane_len]);
        let med = median_f64(&plane).unwrap_or(0.0);
        let mad = mad_sigma_f64(&plane).unwrap_or(0.0);
        let thresh = match params.manual_threshold {
            Some(th) if th.is_finite() => th,
            _ => {
                if params.dark_objects {
                    med - (5.0 * mad).max(1e-3)
                } else {
                    med + (5.0 * mad).max(1e-3)
                }
            }
        };
        let fg: Vec<bool> = plane
            .iter()
            .map(|&v| {
                if params.dark_objects {
                    v < thresh
                } else {
                    v > thresh
                }
            })
            .collect();
        let (cc_labels, cc_count) = connected_components_2d(&fg, width, height);
        let mut dets = Vec::new();
        if cc_count > 0 {
            let k = cc_count as usize;
            let mut areas = vec![0usize; k + 1];
            let mut w_sum = vec![0.0_f64; k + 1];
            let mut wx = vec![0.0_f64; k + 1];
            let mut wy = vec![0.0_f64; k + 1];
            for idx in 0..plane_len {
                let cid = cc_labels[idx] as usize;
                if cid == 0 {
                    continue;
                }
                let wt = det_fabs(plane[idx] - med).max(1e-6);
                areas[cid] += 1;
                w_sum[cid] += wt;
                wx[cid] += wt * ((idx % width) as f64);
                wy[cid] += wt * ((idx / width) as f64);
            }
            for cid in 1..=k {
                if areas[cid] >= min_area && w_sum[cid] > 0.0 {
                    dets.push(TrackedDetection {
                        x_px: wx[cid] / w_sum[cid],
                        y_px: wy[cid] / w_sum[cid],
                        intensity: w_sum[cid] / (areas[cid] as f64),
                        area_px: areas[cid] as f64,
                    });
                }
            }
        }
        frame_dets.push(dets);
    }

    let track_rep = track_objects_lap(
        &frame_dets,
        &TrackingParams {
            max_link_dist_px: params.max_link_dist_px,
            max_gap_frames: params.max_gap_frames,
            dt_hours: 1.0 / (params.casa.fps * 3600.0),
            pixel_size_um: params.casa.pixel_size_um,
            min_track_length: params.casa.min_track_points.max(2),
        },
    )?;

    let casa_inputs: Vec<CasaTrackInput> = track_rep
        .tracks
        .into_iter()
        .map(|tr| CasaTrackInput {
            track_id: tr.track_id,
            points: tr
                .points
                .into_iter()
                .map(|p| CasaTrackPointInput {
                    frame: p.t,
                    x_px: p.x_px,
                    y_px: p.y_px,
                })
                .collect(),
        })
        .collect();

    analyze_casa_motility(&casa_inputs, &params.casa)
}

// ---------------------------------------------------------------------------
// 4. Dendritic Spine Typing (Mushroom / Stubby / Thin / Filopodia)
// ---------------------------------------------------------------------------

/// Morphological dendritic spine classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DendriticSpineType {
    Mushroom,
    Stubby,
    Thin,
    Filopodia,
}

fn default_spine_px_um() -> f64 {
    0.1
}
fn default_filopodia_min_len() -> f64 {
    2.0
}
fn default_filopodia_max_ratio() -> f64 {
    1.35
}
fn default_mushroom_min_head() -> f64 {
    0.6
}
fn default_mushroom_min_ratio() -> f64 {
    1.45
}
fn default_stubby_max_ratio() -> f64 {
    1.35
}
fn default_stubby_max_lw() -> f64 {
    1.25
}
fn default_min_spine_area() -> usize {
    4
}
fn default_min_spine_len() -> f64 {
    0.2
}

/// Parameters controlling dendritic shaft separation and spine typing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DendriticSpineParams {
    #[serde(default = "default_spine_px_um")]
    pub pixel_size_um: f64,
    /// Optional explicit dendrite shaft half-width (`px`); `None` auto-estimates from shaft EDT.
    #[serde(default)]
    pub shaft_radius_px: Option<f64>,
    #[serde(default = "default_filopodia_min_len")]
    pub filopodia_min_length_um: f64,
    #[serde(default = "default_filopodia_max_ratio")]
    pub filopodia_max_head_neck_ratio: f64,
    #[serde(default = "default_mushroom_min_head")]
    pub mushroom_min_head_width_um: f64,
    #[serde(default = "default_mushroom_min_ratio")]
    pub mushroom_min_head_neck_ratio: f64,
    #[serde(default = "default_stubby_max_ratio")]
    pub stubby_max_head_neck_ratio: f64,
    #[serde(default = "default_stubby_max_lw")]
    pub stubby_max_length_to_width_ratio: f64,
    #[serde(default = "default_min_spine_area")]
    pub min_spine_area_px: usize,
    #[serde(default = "default_min_spine_len")]
    pub min_spine_length_um: f64,
}

impl Default for DendriticSpineParams {
    fn default() -> Self {
        Self {
            pixel_size_um: default_spine_px_um(),
            shaft_radius_px: None,
            filopodia_min_length_um: default_filopodia_min_len(),
            filopodia_max_head_neck_ratio: default_filopodia_max_ratio(),
            mushroom_min_head_width_um: default_mushroom_min_head(),
            mushroom_min_head_neck_ratio: default_mushroom_min_ratio(),
            stubby_max_head_neck_ratio: default_stubby_max_ratio(),
            stubby_max_length_to_width_ratio: default_stubby_max_lw(),
            min_spine_area_px: default_min_spine_area(),
            min_spine_length_um: default_min_spine_len(),
        }
    }
}

/// Measurements and classification for one dendritic spine.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DendriticSpineMetrics {
    pub spine_id: u32,
    pub spine_type: DendriticSpineType,
    pub base_xy: [f64; 2],
    pub tip_xy: [f64; 2],
    pub area_px: usize,
    pub total_length_um: f64,
    pub neck_length_um: f64,
    pub neck_width_um: f64,
    pub head_width_um: f64,
    pub head_neck_ratio: f64,
}

/// Complete dendritic spine classification and linear density report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DendriticSpineReport {
    pub width: usize,
    pub height: usize,
    pub pixel_size_um: f64,
    pub dendrite_length_um: f64,
    pub estimated_shaft_radius_px: f64,
    pub spine_count: usize,
    pub density_per_10um: f64,
    pub mushroom_count: usize,
    pub stubby_count: usize,
    pub thin_count: usize,
    pub filopodia_count: usize,
    pub mushroom_density_per_10um: f64,
    pub stubby_density_per_10um: f64,
    pub thin_density_per_10um: f64,
    pub filopodia_density_per_10um: f64,
    pub spines: Vec<DendriticSpineMetrics>,
    pub report_sha256: String,
}

#[derive(Clone, Copy, Debug)]
struct GeoNode {
    dist: f64,
    idx: usize,
}
impl PartialEq for GeoNode {
    fn eq(&self, other: &Self) -> bool {
        self.dist.total_cmp(&other.dist) == Ordering::Equal && self.idx == other.idx
    }
}
impl Eq for GeoNode {}
impl PartialOrd for GeoNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for GeoNode {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .dist
            .total_cmp(&self.dist)
            .then_with(|| other.idx.cmp(&self.idx))
    }
}

/// Find the longest geodesic path (diameter) in an 8-connected binary skeleton mask via double Dijkstra.
fn longest_skeleton_path(skel: &[u8], width: usize, height: usize) -> (Vec<usize>, f64) {
    let n = width * height;
    let skel_pixels: Vec<usize> = (0..n).filter(|&i| skel[i] > 0).collect();
    if skel_pixels.is_empty() {
        return (Vec::new(), 0.0);
    }

    let run_dijkstra = |start: usize| -> (usize, Vec<Option<usize>>, Vec<f64>) {
        let mut dist = vec![f64::INFINITY; n];
        let mut parent = vec![None; n];
        let mut heap = BinaryHeap::new();
        dist[start] = 0.0;
        heap.push(GeoNode {
            dist: 0.0,
            idx: start,
        });
        let mut farthest = start;
        let mut max_d = 0.0_f64;

        while let Some(GeoNode { dist: d, idx: cur }) = heap.pop() {
            if d > dist[cur] + 1e-12 {
                continue;
            }
            if d > max_d {
                max_d = d;
                farthest = cur;
            }
            let cx = cur % width;
            let cy = cur / width;
            for dy in -1isize..=1 {
                let ny = cy as isize + dy;
                if ny < 0 || ny >= height as isize {
                    continue;
                }
                for dx in -1isize..=1 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let nx = cx as isize + dx;
                    if nx < 0 || nx >= width as isize {
                        continue;
                    }
                    let nidx = (ny as usize) * width + (nx as usize);
                    if skel[nidx] == 0 {
                        continue;
                    }
                    let step = if dx != 0 && dy != 0 { SQRT_2 } else { 1.0 };
                    let nd = d + step;
                    if nd + 1e-12 < dist[nidx] {
                        dist[nidx] = nd;
                        parent[nidx] = Some(cur);
                        heap.push(GeoNode {
                            dist: nd,
                            idx: nidx,
                        });
                    }
                }
            }
        }
        (farthest, parent, dist)
    };

    // Start from the largest connected skeleton component (fallback first skeleton pixel)
    let skel_bool: Vec<bool> = skel.iter().map(|&v| v > 0).collect();
    let (cc, cc_cnt) = connected_components_2d(&skel_bool, width, height);
    let mut counts = vec![0usize; (cc_cnt as usize) + 1];
    let mut rep_px = vec![0usize; (cc_cnt as usize) + 1];
    for (i, &c_raw) in cc.iter().enumerate() {
        let c = c_raw as usize;
        if c > 0 {
            if counts[c] == 0 {
                rep_px[c] = i;
            }
            counts[c] += 1;
        }
    }
    let best_c = (1..=(cc_cnt as usize))
        .max_by_key(|&c| counts[c])
        .unwrap_or(1);
    let seed = rep_px[best_c];

    let (end_a, _, _) = run_dijkstra(seed);
    let (end_b, parent, dist_b) = run_dijkstra(end_a);
    let path_len = if dist_b[end_b].is_finite() {
        dist_b[end_b]
    } else {
        0.0
    };

    let mut path = Vec::new();
    let mut cur = Some(end_b);
    while let Some(idx) = cur {
        path.push(idx);
        cur = parent[idx];
    }
    path.reverse();
    (path, path_len)
}

/// Estimate high-frequency pixel noise sigma via the 4-neighbor discrete Laplacian MAD.
fn estimate_hf_noise_2d(img: &[f64], width: usize, height: usize) -> f64 {
    if width < 3 || height < 3 {
        return 0.0;
    }
    let mut vals = Vec::with_capacity((width - 2) * (height - 2));
    for y in 1..(height - 1) {
        let row = y * width;
        let up = (y - 1) * width;
        let dn = (y + 1) * width;
        for x in 1..(width - 1) {
            let v = img[row + x]
                - 0.25 * (img[row + x - 1] + img[row + x + 1] + img[up + x] + img[dn + x]);
            vals.push(det_fabs(v));
        }
    }
    let med = median_f64(&vals).unwrap_or(0.0);
    (1.4826 * med) / det_sqrt(1.25)
}

/// Auto-segment dark-on-bright (Golgi-Cox brightfield) or bright-on-dark (fluorescence)
/// continuous 8-bit grayscale dendrite images using multi-scale local contrast + robust MAD gating.
/// Returns `None` on blank, uniform, or pure-noise images (guaranteed 0 false positives).
fn segment_grayscale_dendrites_u8(gray: &[u8], width: usize, height: usize) -> Option<Vec<bool>> {
    let n = width * height;
    if width < 16 || height < 16 || n == 0 {
        return None;
    }
    let img: Vec<f64> = gray.iter().map(|&v| f64::from(v)).collect();
    let noise_hf = estimate_hf_noise_2d(&img, width, height);

    // Fine smoothing preserves 1-2 px spine necks; double sigma=10 blur approximates sigma=14.14
    // local background while staying well inside the separable kernel cap.
    let smooth = separable_gaussian_blur(&img, width, height, 0.8);
    let bg1 = separable_gaussian_blur(&img, width, height, 10.0);
    let bg = separable_gaussian_blur(&bg1, width, height, 10.0);

    let signed_dark: Vec<f64> = bg
        .iter()
        .zip(smooth.iter())
        .map(|(&b, &s)| b - s)
        .collect();
    let med_r = median_f64(&signed_dark).unwrap_or(0.0);
    let mad_r = mad_sigma_f64(&signed_dark).unwrap_or(0.0);

    let dark_th: Vec<f64> = signed_dark.iter().map(|&v| (v - med_r).max(0.0)).collect();
    let bright_th: Vec<f64> = signed_dark.iter().map(|&v| (med_r - v).max(0.0)).collect();
    let p995_dark = percentile_f64(&dark_th, 99.5).unwrap_or(0.0);
    let p995_bright = percentile_f64(&bright_th, 99.5).unwrap_or(0.0);

    let (tophat, p995_th) = if p995_dark >= p995_bright {
        (dark_th, p995_dark)
    } else {
        (bright_th, p995_bright)
    };
    let max_th = tophat.iter().copied().fold(0.0_f64, f64::max);
    let p999_th = percentile_f64(&tophat, 99.9).unwrap_or(max_th);

    let sigma_r = mad_r.max(0.35 * noise_hf).max(1e-6);
    if max_th < (5.5 * sigma_r).max(12.0) || p995_th < (3.8 * sigma_r).max(4.0) {
        return None;
    }

    let thr = (4.0 * sigma_r).max(0.22 * p999_th).max(15.0);
    let fg: Vec<bool> = tophat.iter().map(|&v| v > thr).collect();
    if fg.iter().any(|&b| b) {
        Some(fg)
    } else {
        None
    }
}

#[allow(clippy::too_many_arguments)]
fn measure_protrusions_on_shaft(
    fg: &[bool],
    shaft_bool: &[bool],
    fg_edt: &[f64],
    width: usize,
    height: usize,
    offset_x: f64,
    offset_y: f64,
    params: &DendriticSpineParams,
    spine_id: &mut u32,
    spines: &mut Vec<DendriticSpineMetrics>,
    mushroom_count: &mut usize,
    stubby_count: &mut usize,
    thin_count: &mut usize,
    filopodia_count: &mut usize,
) {
    let n = width * height;
    let protrusions: Vec<bool> = (0..n).map(|i| fg[i] && !shaft_bool[i]).collect();
    let (prot_labels, prot_count) = connected_components_2d(&protrusions, width, height);
    let mut comp_pixels: Vec<Vec<usize>> = vec![Vec::new(); (prot_count as usize) + 1];
    for (idx, &cid_raw) in prot_labels.iter().enumerate() {
        let cid = cid_raw as usize;
        if cid > 0 {
            comp_pixels[cid].push(idx);
        }
    }

    let um = params.pixel_size_um;
    let min_area = params.min_spine_area_px.max(1);
    let mut geo_dist = vec![f64::INFINITY; n];

    for (cid, pixels) in comp_pixels.iter().enumerate().skip(1) {
        if pixels.len() < min_area {
            continue;
        }

        // Base pixels: spine pixels 8-adjacent to shaft_bool
        let mut base_pixels = Vec::new();
        for &idx in pixels {
            let cx = idx % width;
            let cy = idx / width;
            let mut touches_shaft = false;
            'nb: for dy in -1isize..=1 {
                let ny = cy as isize + dy;
                if ny < 0 || ny >= height as isize {
                    continue;
                }
                for dx in -1isize..=1 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let nx = cx as isize + dx;
                    if nx < 0 || nx >= width as isize {
                        continue;
                    }
                    if shaft_bool[(ny as usize) * width + (nx as usize)] {
                        touches_shaft = true;
                        break 'nb;
                    }
                }
            }
            if touches_shaft {
                base_pixels.push(idx);
            }
        }
        if base_pixels.is_empty() {
            continue;
        }

        // Geodesic Dijkstra from base pixels inside this spine component
        let mut heap = BinaryHeap::new();
        for &b in &base_pixels {
            geo_dist[b] = 0.0;
            heap.push(GeoNode { dist: 0.0, idx: b });
        }
        let mut max_geo = 0.0_f64;
        let mut tip_idx = base_pixels[0];

        while let Some(GeoNode { dist: d, idx: cur }) = heap.pop() {
            if d > geo_dist[cur] + 1e-12 {
                continue;
            }
            if d > max_geo {
                max_geo = d;
                tip_idx = cur;
            }
            let cx = cur % width;
            let cy = cur / width;
            for dy in -1isize..=1 {
                let ny = cy as isize + dy;
                if ny < 0 || ny >= height as isize {
                    continue;
                }
                for dx in -1isize..=1 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let nx = cx as isize + dx;
                    if nx < 0 || nx >= width as isize {
                        continue;
                    }
                    let nidx = (ny as usize) * width + (nx as usize);
                    if prot_labels[nidx] as usize != cid {
                        continue;
                    }
                    let step = if dx != 0 && dy != 0 { SQRT_2 } else { 1.0 };
                    let nd = d + step;
                    if nd + 1e-12 < geo_dist[nidx] {
                        geo_dist[nidx] = nd;
                        heap.push(GeoNode {
                            dist: nd,
                            idx: nidx,
                        });
                    }
                }
            }
        }

        let total_length_px = max_geo + 1.0;
        let total_length_um = total_length_px * um;
        if total_length_um < params.min_spine_length_um {
            for &idx in pixels {
                geo_dist[idx] = f64::INFINITY;
            }
            continue;
        }

        // Base centroid & tip coordinate (mapped back to full-image coordinates)
        let mut bx_sum = 0.0;
        let mut by_sum = 0.0;
        for &b in &base_pixels {
            bx_sum += (b % width) as f64;
            by_sum += (b / width) as f64;
        }
        let base_xy = [
            offset_x + bx_sum / (base_pixels.len() as f64),
            offset_y + by_sum / (base_pixels.len() as f64),
        ];
        let tip_xy = [
            offset_x + ((tip_idx % width) as f64),
            offset_y + ((tip_idx / width) as f64),
        ];

        // Cross-sectional width profile w(d) along integer geodesic bins 0..=max_bin
        let max_bin = (det_floor(max_geo) as usize).max(1);
        let num_bins = max_bin + 1;
        let mut bin_counts = vec![0usize; num_bins];
        let mut bin_max_edt = vec![0.0_f64; num_bins];
        for &idx in pixels {
            let d = geo_dist[idx];
            if !d.is_finite() {
                continue;
            }
            let b = (det_floor(d + 0.5) as usize).min(max_bin);
            bin_counts[b] += 1;
            let e = fg_edt[idx];
            if e > bin_max_edt[b] {
                bin_max_edt[b] = e;
            }
        }

        // Estimate local width at each distance bin from cross-section count & EDT
        let mut width_prof = vec![0.0_f64; num_bins];
        for b in 0..num_bins {
            let count_w = bin_counts[b] as f64;
            let edt_w = (2.0 * bin_max_edt[b] - 0.5).max(1.0);
            width_prof[b] = if b + 1 == num_bins {
                count_w.max(1.0)
            } else {
                count_w.min(edt_w * 1.25).max(1.0)
            };
        }

        // Locate head peak (maximum width in the distal >= 25% of spine)
        let distal_start = ((num_bins as f64) * 0.25) as usize;
        let mut head_bin = distal_start.min(num_bins - 1);
        let mut head_width_px = 0.0_f64;
        for (b, &w) in width_prof.iter().enumerate().skip(distal_start) {
            if w > head_width_px {
                head_width_px = w;
                head_bin = b;
            }
        }
        let max_width_px = width_prof.iter().copied().fold(1.0_f64, f64::max);
        if head_width_px <= 0.0 {
            head_width_px = max_width_px;
        }

        // Neck width: minimum width strictly proximal to head peak
        let neck_search_end = head_bin.max(1);
        let neck_search_start = if neck_search_end > 2 { 1 } else { 0 };
        let mut neck_width_px = f64::INFINITY;
        for &w in &width_prof[neck_search_start..neck_search_end] {
            if w < neck_width_px {
                neck_width_px = w;
            }
        }
        if !neck_width_px.is_finite() {
            neck_width_px = width_prof[0].max(1.0);
        }

        let head_width_um = head_width_px * um;
        let neck_width_um = neck_width_px * um;
        let max_width_um = max_width_px * um;
        let head_neck_ratio = (head_width_px / neck_width_px.max(0.5)).max(1.0);
        let length_to_width = total_length_um / max_width_um.max(1e-9);

        // Neck length: distance from base to where head starts expanding above midpoint width
        let expand_thresh = neck_width_px + 0.5 * (head_width_px - neck_width_px).max(0.0);
        let mut neck_len_px = (head_bin as f64 - 0.5 * head_width_px).max(0.0);
        if head_neck_ratio > 1.25 {
            for (b, &w) in width_prof.iter().enumerate().take(head_bin + 1) {
                if b >= neck_search_start && w >= expand_thresh {
                    neck_len_px = b as f64;
                    break;
                }
            }
        }

        // Classification rule tree (Rodriguez et al. / Neurolucida 360)
        let spine_type = if total_length_um >= params.filopodia_min_length_um
            && head_neck_ratio <= params.filopodia_max_head_neck_ratio
            && head_width_um < params.mushroom_min_head_width_um
        {
            *filopodia_count += 1;
            DendriticSpineType::Filopodia
        } else if head_width_um >= params.mushroom_min_head_width_um
            && head_neck_ratio >= params.mushroom_min_head_neck_ratio
        {
            *mushroom_count += 1;
            DendriticSpineType::Mushroom
        } else if head_neck_ratio <= params.stubby_max_head_neck_ratio
            && length_to_width <= params.stubby_max_length_to_width_ratio
        {
            *stubby_count += 1;
            DendriticSpineType::Stubby
        } else {
            *thin_count += 1;
            DendriticSpineType::Thin
        };

        let neck_length_um = if spine_type == DendriticSpineType::Stubby {
            0.0
        } else if spine_type == DendriticSpineType::Filopodia {
            total_length_um
        } else {
            neck_len_px * um
        };

        *spine_id += 1;
        spines.push(DendriticSpineMetrics {
            spine_id: *spine_id,
            spine_type,
            base_xy,
            tip_xy,
            area_px: pixels.len(),
            total_length_um,
            neck_length_um,
            neck_width_um,
            head_width_um,
            head_neck_ratio,
        });

        for &idx in pixels {
            geo_dist[idx] = f64::INFINITY;
        }
    }
}

struct MultiBranchSpineResult {
    spines: Vec<DendriticSpineMetrics>,
    dendrite_length_px: f64,
    estimated_shaft_radius_px: f64,
    mushroom_count: usize,
    stubby_count: usize,
    thin_count: usize,
    filopodia_count: usize,
}

/// Per-branch local-caliber shaft & spine extraction for multi-branch Golgi / fluorescence fields
/// where thick out-of-focus somas or multiple dendritic segments coexist in the same FOV.
fn analyze_dendritic_spines_multi_branch(
    fg: &[bool],
    width: usize,
    height: usize,
    params: &DendriticSpineParams,
) -> MultiBranchSpineResult {
    let n = width * height;
    let (cc, cc_cnt) = connected_components_2d(fg, width, height);
    if cc_cnt == 0 {
        return MultiBranchSpineResult {
            spines: Vec::new(),
            dendrite_length_px: 0.0,
            estimated_shaft_radius_px: 0.0,
            mushroom_count: 0,
            stubby_count: 0,
            thin_count: 0,
            filopodia_count: 0,
        };
    }

    struct BBox {
        area: usize,
        x0: usize,
        y0: usize,
        x1: usize,
        y1: usize,
    }
    let mut boxes: Vec<BBox> = (0..=(cc_cnt as usize))
        .map(|_| BBox {
            area: 0,
            x0: width,
            y0: height,
            x1: 0,
            y1: 0,
        })
        .collect();
    for y in 0..height {
        let row = y * width;
        for x in 0..width {
            let c = cc[row + x] as usize;
            if c == 0 {
                continue;
            }
            let b = &mut boxes[c];
            b.area += 1;
            if x < b.x0 {
                b.x0 = x;
            }
            if y < b.y0 {
                b.y0 = y;
            }
            if x > b.x1 {
                b.x1 = x;
            }
            if y > b.y1 {
                b.y1 = y;
            }
        }
    }

    let max_branch_area = (n / 3).max(200);
    let mut branch_ids: Vec<(usize, usize)> = boxes
        .iter()
        .enumerate()
        .skip(1)
        .filter(|(_, b)| b.area >= 120 && b.area <= max_branch_area)
        .map(|(cid, b)| (b.area, cid))
        .collect();
    branch_ids.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    branch_ids.truncate(12);

    let mut spines = Vec::new();
    let mut mushroom_count = 0usize;
    let mut stubby_count = 0usize;
    let mut thin_count = 0usize;
    let mut filopodia_count = 0usize;
    let mut spine_id = 0u32;
    let mut total_len_px = NeumaierSum::new();
    let mut shaft_rads = Vec::new();

    for (_, cid) in branch_ids {
        let b = &boxes[cid];
        // Build tight 1-px padded crop for fast local EDT & skeletonization
        let bw = (b.x1 - b.x0 + 1) + 2;
        let bh = (b.y1 - b.y0 + 1) + 2;
        let mut sub_fg = vec![false; bw * bh];
        for y in b.y0..=b.y1 {
            let row = y * width;
            let srow = (y - b.y0 + 1) * bw;
            for x in b.x0..=b.x1 {
                if cc[row + x] as usize == cid {
                    sub_fg[srow + (x - b.x0 + 1)] = true;
                }
            }
        }

        let sub_edt = euclidean_distance_transform_2d(&sub_fg, bw, bh);
        let full_skel = zhang_suen_thinning(&sub_fg, bw, bh, 256);
        let skel_edts: Vec<f64> = (0..(bw * bh))
            .filter(|&i| full_skel[i] > 0)
            .map(|i| sub_edt[i])
            .collect();
        if skel_edts.is_empty() {
            continue;
        }
        let r_edt = params
            .shaft_radius_px
            .filter(|r| r.is_finite() && *r > 0.0)
            .map(|r| r + 1.0)
            .unwrap_or_else(|| {
                percentile_f64(&skel_edts, 90.0)
                    .unwrap_or(2.5)
                    .clamp(1.8, 12.0)
            });
        let r_open = (0.72 * r_edt).max(1.5);
        let eroded: Vec<bool> = sub_edt.iter().map(|&d| d >= r_open).collect();
        let (er_cc, er_cnt) = connected_components_2d(&eroded, bw, bh);
        if er_cnt == 0 {
            continue;
        }
        // Keep only the largest eroded connected component (the shaft core) so large bulbous
        // mushroom spine heads that survive erosion are never absorbed into the shaft mask.
        let mut er_areas = vec![0usize; (er_cnt as usize) + 1];
        for &c in &er_cc {
            if c > 0 {
                er_areas[c as usize] += 1;
            }
        }
        let main_er = (1..=(er_cnt as usize))
            .max_by_key(|&c| er_areas[c])
            .unwrap_or(1) as u32;
        let shaft_core: Vec<bool> = er_cc.iter().map(|&c| c == main_er).collect();

        let er_skel = zhang_suen_thinning(&shaft_core, bw, bh, 256);
        let (mut backbone, _) = longest_skeleton_path(&er_skel, bw, bh);
        if backbone.is_empty() {
            continue;
        }
        // Extend both eroded shaft centerline ends straight along local tangents to true ends.
        let extend_end = |path: &mut Vec<usize>, from_start: bool| {
            if path.len() < 2 {
                return;
            }
            let step_ref = path.len().min(9) - 1;
            let (end_idx, ref_idx) = if from_start {
                (path[0], path[step_ref])
            } else {
                (path[path.len() - 1], path[path.len() - 1 - step_ref])
            };
            let ex = (end_idx % bw) as f64;
            let ey = (end_idx / bw) as f64;
            let rx = (ref_idx % bw) as f64;
            let ry = (ref_idx / bw) as f64;
            let dx = ex - rx;
            let dy = ey - ry;
            let len = det_hypot(dx, dy);
            if len <= 1e-6 {
                return;
            }
            let ux = dx / len;
            let uy = dy / len;
            let max_ext = (det_ceil(r_edt * 1.6) as usize).max(2);
            let mut added = Vec::new();
            for s in 1..=max_ext {
                let nx = det_floor(ex + ux * (s as f64) + 0.5) as isize;
                let ny = det_floor(ey + uy * (s as f64) + 0.5) as isize;
                if nx < 0 || ny < 0 || nx >= bw as isize || ny >= bh as isize {
                    break;
                }
                let nidx = (ny as usize) * bw + (nx as usize);
                if !sub_fg[nidx] {
                    break;
                }
                if added.last().copied() != Some(nidx) {
                    added.push(nidx);
                }
            }
            if from_start {
                added.reverse();
                added.extend_from_slice(path);
                *path = added;
            } else {
                path.extend(added);
            }
        };
        extend_end(&mut backbone, true);
        extend_end(&mut backbone, false);

        let mut branch_len_sum = NeumaierSum::new();
        for win in backbone.windows(2) {
            let dx = ((win[1] % bw) as f64) - ((win[0] % bw) as f64);
            let dy = ((win[1] / bw) as f64) - ((win[0] / bw) as f64);
            branch_len_sum.add(det_hypot(dx, dy));
        }
        let branch_len_px = branch_len_sum.total();
        if branch_len_px < 8.0 {
            continue;
        }

        let est_r = (r_edt - 1.0).max(0.5);
        let mut not_bb = vec![true; bw * bh];
        for &idx in &backbone {
            not_bb[idx] = false;
        }
        let dist_to_bb = euclidean_distance_transform_2d(&not_bb, bw, bh);
        let cutoff = est_r + 0.35;
        let sub_shaft: Vec<bool> = (0..(bw * bh))
            .map(|i| sub_fg[i] && dist_to_bb[i] <= cutoff)
            .collect();

        total_len_px.add(branch_len_px);
        shaft_rads.push(est_r);

        let off_x = (b.x0 as f64) - 1.0;
        let off_y = (b.y0 as f64) - 1.0;
        measure_protrusions_on_shaft(
            &sub_fg,
            &sub_shaft,
            &sub_edt,
            bw,
            bh,
            off_x,
            off_y,
            params,
            &mut spine_id,
            &mut spines,
            &mut mushroom_count,
            &mut stubby_count,
            &mut thin_count,
            &mut filopodia_count,
        );
    }

    let est_r = median_f64(&shaft_rads).unwrap_or(0.0);
    MultiBranchSpineResult {
        spines,
        dendrite_length_px: total_len_px.total(),
        estimated_shaft_radius_px: est_r,
        mushroom_count,
        stubby_count,
        thin_count,
        filopodia_count,
    }
}

fn empty_dendritic_spine_report(
    width: usize,
    height: usize,
    pixel_size_um: f64,
) -> DendriticSpineReport {
    let mut db = DigestBuilder::new();
    db.push_usize(width);
    db.push_usize(height);
    db.push_usize(0);
    DendriticSpineReport {
        width,
        height,
        pixel_size_um,
        dendrite_length_um: 0.0,
        estimated_shaft_radius_px: 0.0,
        spine_count: 0,
        density_per_10um: 0.0,
        mushroom_count: 0,
        stubby_count: 0,
        thin_count: 0,
        filopodia_count: 0,
        mushroom_density_per_10um: 0.0,
        stubby_density_per_10um: 0.0,
        thin_density_per_10um: 0.0,
        filopodia_density_per_10um: 0.0,
        spines: Vec::new(),
        report_sha256: db.finish(),
    }
}

/// Segment and classify dendritic spines along a binary dendrite mask or continuous 8-bit
/// grayscale microscopy plane (Golgi-Cox brightfield or confocal fluorescence) into **Mushroom**,
/// **Stubby**, **Thin**, and **Filopodia**, returning per-spine metrics and densities per `10 µm`.
pub fn analyze_dendritic_spines(
    dendrite_mask: &[u8],
    shaft_mask: Option<&[u8]>,
    width: usize,
    height: usize,
    params: &DendriticSpineParams,
) -> EngineResult<DendriticSpineReport> {
    let n = validate_2d_dims(width, height, dendrite_mask.len())?;
    if !params.pixel_size_um.is_finite() || params.pixel_size_um <= 0.0 {
        return Err(EngineError::InvalidInput(
            "pixel_size_um must be finite and > 0".into(),
        ));
    }
    if let Some(sm) = shaft_mask {
        if sm.len() != n {
            return Err(EngineError::DimensionMismatch {
                expected: format!("{width}x{height} ({n})"),
                actual: sm.len().to_string(),
            });
        }
    }

    // Distinguish uniform/blank, binary mask (<=2 unique values), and continuous grayscale (>2 values).
    let mut seen = [false; 256];
    let mut unique_count = 0usize;
    for &v in dendrite_mask {
        let slot = &mut seen[usize::from(v)];
        if !*slot {
            *slot = true;
            unique_count += 1;
            if unique_count > 2 {
                break;
            }
        }
    }
    if unique_count <= 1 {
        return Ok(empty_dendritic_spine_report(
            width,
            height,
            params.pixel_size_um,
        ));
    }

    let um = params.pixel_size_um;

    // Continuous 8-bit grayscale dendrite image (e.g., Golgi-Cox brightfield or fluorescence):
    // auto-segment via multi-scale local contrast + robust MAD gating and multi-branch extraction.
    if unique_count > 2 && shaft_mask.is_none() {
        let Some(fg) = segment_grayscale_dendrites_u8(dendrite_mask, width, height) else {
            return Ok(empty_dendritic_spine_report(width, height, um));
        };
        let mb = analyze_dendritic_spines_multi_branch(&fg, width, height, params);
        let dendrite_length_um = mb.dendrite_length_px * um;
        let spine_count = mb.spines.len();
        let per_10 = |c: usize| -> f64 {
            if dendrite_length_um > 1e-9 {
                10.0 * (c as f64) / dendrite_length_um
            } else {
                0.0
            }
        };
        let mut db = DigestBuilder::new();
        db.push_usize(width);
        db.push_usize(height);
        db.push_f64(dendrite_length_um);
        db.push_usize(spine_count);
        db.push_usize(mb.mushroom_count);
        db.push_usize(mb.stubby_count);
        db.push_usize(mb.thin_count);
        db.push_usize(mb.filopodia_count);
        for s in &mb.spines {
            db.push_u32(s.spine_id);
            db.push_u8(s.spine_type as u8);
            db.push_f64(s.total_length_um);
            db.push_f64(s.head_width_um);
            db.push_f64(s.head_neck_ratio);
        }
        return Ok(DendriticSpineReport {
            width,
            height,
            pixel_size_um: um,
            dendrite_length_um,
            estimated_shaft_radius_px: mb.estimated_shaft_radius_px,
            spine_count,
            density_per_10um: per_10(spine_count),
            mushroom_count: mb.mushroom_count,
            stubby_count: mb.stubby_count,
            thin_count: mb.thin_count,
            filopodia_count: mb.filopodia_count,
            mushroom_density_per_10um: per_10(mb.mushroom_count),
            stubby_density_per_10um: per_10(mb.stubby_count),
            thin_density_per_10um: per_10(mb.thin_count),
            filopodia_density_per_10um: per_10(mb.filopodia_count),
            spines: mb.spines,
            report_sha256: db.finish(),
        });
    }

    let fg: Vec<bool> = dendrite_mask.iter().map(|&v| v != 0).collect();
    let fg_count = fg.iter().filter(|&&b| b).count();
    if fg_count == 0 || fg_count == n {
        return Ok(empty_dendritic_spine_report(width, height, um));
    }

    let fg_edt = euclidean_distance_transform_2d(&fg, width, height);

    // Step 1: Identify dendrite shaft mask & backbone length
    let (shaft_bool, mut dendrite_length_px, mut estimated_shaft_radius_px) =
        if let Some(sm) = shaft_mask {
            let sb: Vec<bool> = sm.iter().map(|&v| v != 0).collect();
            let skel = zhang_suen_thinning(&sb, width, height, 256);
            let (path, path_len) = longest_skeleton_path(&skel, width, height);
            let shaft_edt = euclidean_distance_transform_2d(&sb, width, height);
            let rads: Vec<f64> = path
                .iter()
                .map(|&i| (shaft_edt[i] - 1.0).max(0.5))
                .collect();
            let est_r = median_f64(&rads).unwrap_or(1.0);
            (sb, path_len, est_r)
        } else {
            // Morphological opening by reconstruction: erode away thin spines/necks/bumps so the
            // extracted shaft backbone NEVER detours into long filopodia or mushroom spines.
            let full_skel = zhang_suen_thinning(&fg, width, height, 256);
            let skel_edts: Vec<f64> = (0..n)
                .filter(|&i| full_skel[i] > 0)
                .map(|i| fg_edt[i])
                .collect();
            let shaft_edt_est = params
                .shaft_radius_px
                .filter(|r| r.is_finite() && *r > 0.0)
                .map(|r| r + 1.0)
                .unwrap_or_else(|| percentile_f64(&skel_edts, 90.0).unwrap_or(2.0));
            let est_r = (shaft_edt_est - 1.0).max(0.5);

            let r_open = (0.72 * shaft_edt_est).max(1.5);
            let eroded: Vec<bool> = fg_edt.iter().map(|&d| d >= r_open).collect();
            let (er_cc, er_cnt) = connected_components_2d(&eroded, width, height);

            let mut backbone = if er_cnt > 0 {
                let mut er_areas = vec![0usize; (er_cnt as usize) + 1];
                for &c in &er_cc {
                    if c > 0 {
                        er_areas[c as usize] += 1;
                    }
                }
                let main_er = (1..=(er_cnt as usize))
                    .max_by_key(|&c| er_areas[c])
                    .unwrap_or(1) as u32;
                let shaft_core: Vec<bool> = er_cc.iter().map(|&c| c == main_er).collect();
                let core_skel = zhang_suen_thinning(&shaft_core, width, height, 256);
                let (bb, _) = longest_skeleton_path(&core_skel, width, height);
                bb
            } else {
                longest_skeleton_path(&full_skel, width, height).0
            };

            // Extend both eroded shaft centerline ends straight along their local tangents until
            // reaching the true dendrite ends (eliminating square-end corner artifacts).
            let extend_end = |path: &mut Vec<usize>, from_start: bool| {
                if path.len() < 2 {
                    return;
                }
                let step_ref = path.len().min(9) - 1;
                let (end_idx, ref_idx) = if from_start {
                    (path[0], path[step_ref])
                } else {
                    (path[path.len() - 1], path[path.len() - 1 - step_ref])
                };
                let ex = (end_idx % width) as f64;
                let ey = (end_idx / width) as f64;
                let rx = (ref_idx % width) as f64;
                let ry = (ref_idx / width) as f64;
                let dx = ex - rx;
                let dy = ey - ry;
                let len = det_hypot(dx, dy);
                if len <= 1e-6 {
                    return;
                }
                let ux = dx / len;
                let uy = dy / len;
                let max_ext = (det_ceil(shaft_edt_est * 1.6) as usize).max(2);
                let mut added = Vec::new();
                for s in 1..=max_ext {
                    let nx = det_floor(ex + ux * (s as f64) + 0.5) as isize;
                    let ny = det_floor(ey + uy * (s as f64) + 0.5) as isize;
                    if nx < 0 || ny < 0 || nx >= width as isize || ny >= height as isize {
                        break;
                    }
                    let nidx = (ny as usize) * width + (nx as usize);
                    if !fg[nidx] {
                        break;
                    }
                    if added.last().copied() != Some(nidx) {
                        added.push(nidx);
                    }
                }
                if from_start {
                    added.reverse();
                    added.extend_from_slice(path);
                    *path = added;
                } else {
                    path.extend(added);
                }
            };
            extend_end(&mut backbone, true);
            extend_end(&mut backbone, false);

            // Compute exact arc length of extended shaft centerline
            let mut path_len_sum = NeumaierSum::new();
            for win in backbone.windows(2) {
                let dx = ((win[1] % width) as f64) - ((win[0] % width) as f64);
                let dy = ((win[1] / width) as f64) - ((win[0] / width) as f64);
                path_len_sum.add(det_hypot(dx, dy));
            }

            // Reconstruct full shaft by Euclidean distance to extended centerline (within est_r + 0.35 px)
            let mut not_bb = vec![true; n];
            for &idx in &backbone {
                not_bb[idx] = false;
            }
            let dist_to_bb = euclidean_distance_transform_2d(&not_bb, width, height);
            let cutoff = est_r + 0.35;
            let sb: Vec<bool> = (0..n).map(|i| fg[i] && dist_to_bb[i] <= cutoff).collect();
            (sb, path_len_sum.total(), est_r)
        };

    // Step 2: Protrusion connected components attached to shaft
    let mut spines = Vec::new();
    let mut mushroom_count = 0usize;
    let mut stubby_count = 0usize;
    let mut thin_count = 0usize;
    let mut filopodia_count = 0usize;
    let mut spine_id = 0u32;

    measure_protrusions_on_shaft(
        &fg,
        &shaft_bool,
        &fg_edt,
        width,
        height,
        0.0,
        0.0,
        params,
        &mut spine_id,
        &mut spines,
        &mut mushroom_count,
        &mut stubby_count,
        &mut thin_count,
        &mut filopodia_count,
    );

    // Multi-branch local-caliber fallback when a binary mask contains an out-of-focus thick soma
    // or multiple separate dendrite branches that caused global p90 shaft erosion to drop spiny branches.
    if shaft_mask.is_none() && fg_count * 2 < n {
        let mut try_multi = spines.is_empty();
        if !try_multi {
            let (cc_all, cc_n) = connected_components_2d(&fg, width, height);
            if cc_n >= 2 {
                let mut areas = vec![0usize; (cc_n as usize) + 1];
                for &c in &cc_all {
                    if c > 0 {
                        areas[c as usize] += 1;
                    }
                }
                let large_cc = areas.iter().skip(1).filter(|&&a| a >= 120).count();
                if large_cc >= 2 {
                    try_multi = true;
                }
            }
        }
        if try_multi {
            let mb = analyze_dendritic_spines_multi_branch(&fg, width, height, params);
            if mb.spines.len() > spines.len() {
                spines = mb.spines;
                dendrite_length_px = mb.dendrite_length_px;
                estimated_shaft_radius_px = mb.estimated_shaft_radius_px;
                mushroom_count = mb.mushroom_count;
                stubby_count = mb.stubby_count;
                thin_count = mb.thin_count;
                filopodia_count = mb.filopodia_count;
            }
        }
    }

    let dendrite_length_um = dendrite_length_px * um;
    let spine_count = spines.len();
    let per_10 = |c: usize| -> f64 {
        if dendrite_length_um > 1e-9 {
            10.0 * (c as f64) / dendrite_length_um
        } else {
            0.0
        }
    };
    let density_per_10um = per_10(spine_count);
    let mushroom_density_per_10um = per_10(mushroom_count);
    let stubby_density_per_10um = per_10(stubby_count);
    let thin_density_per_10um = per_10(thin_count);
    let filopodia_density_per_10um = per_10(filopodia_count);

    let mut db = DigestBuilder::new();
    db.push_usize(width);
    db.push_usize(height);
    db.push_f64(dendrite_length_um);
    db.push_usize(spine_count);
    db.push_usize(mushroom_count);
    db.push_usize(stubby_count);
    db.push_usize(thin_count);
    db.push_usize(filopodia_count);
    for s in &spines {
        db.push_u32(s.spine_id);
        db.push_u8(s.spine_type as u8);
        db.push_f64(s.total_length_um);
        db.push_f64(s.head_width_um);
        db.push_f64(s.head_neck_ratio);
    }
    let report_sha256 = db.finish();

    Ok(DendriticSpineReport {
        width,
        height,
        pixel_size_um: um,
        dendrite_length_um,
        estimated_shaft_radius_px,
        spine_count,
        density_per_10um,
        mushroom_count,
        stubby_count,
        thin_count,
        filopodia_count,
        mushroom_density_per_10um,
        stubby_density_per_10um,
        thin_density_per_10um,
        filopodia_density_per_10um,
        spines,
        report_sha256,
    })
}

// ---------------------------------------------------------------------------
// 5. Miniscope CNMF-Lite Spatial-Temporal Calcium Extraction
// ---------------------------------------------------------------------------

fn default_max_components() -> usize {
    20
}
fn default_min_corr() -> f64 {
    0.45
}
fn default_min_pnr() -> f64 {
    3.5
}
fn default_neuron_radius() -> usize {
    3
}
fn default_cnmf_iters() -> usize {
    40
}
fn default_merge_corr() -> f64 {
    0.92
}
fn default_spatial_sparsity() -> f64 {
    0.01
}
fn default_baseline_pct() -> f64 {
    15.0
}

/// Parameters for CNMF-lite spatial footprint & calcium trace demixing (`Y ~ A * C + b * f`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MiniscopeCnmfParams {
    #[serde(default = "default_max_components")]
    pub max_components: usize,
    /// Minimum local 4-neighbor temporal Pearson correlation for seed initialization.
    #[serde(default = "default_min_corr")]
    pub min_corr: f64,
    /// Minimum Peak-to-Noise Ratio for seed initialization.
    #[serde(default = "default_min_pnr")]
    pub min_pnr: f64,
    /// Characteristic neuron soma radius (`px`), setting seed spacing and spatial patch support.
    #[serde(default = "default_neuron_radius")]
    pub neuron_radius_px: usize,
    /// Maximum alternating HALS NMF iterations.
    #[serde(default = "default_cnmf_iters")]
    pub max_iters: usize,
    /// Temporal correlation threshold above which overlapping components are merged.
    #[serde(default = "default_merge_corr")]
    pub merge_corr_threshold: f64,
    /// Mild L1 spatial sparsity penalty to keep footprints localized.
    #[serde(default = "default_spatial_sparsity")]
    pub spatial_sparsity: f64,
    /// Temporal percentile (`0..=50`) used as baseline for $\Delta F / F_0$.
    #[serde(default = "default_baseline_pct")]
    pub baseline_percentile: f64,
}

impl Default for MiniscopeCnmfParams {
    fn default() -> Self {
        Self {
            max_components: default_max_components(),
            min_corr: default_min_corr(),
            min_pnr: default_min_pnr(),
            neuron_radius_px: default_neuron_radius(),
            max_iters: default_cnmf_iters(),
            merge_corr_threshold: default_merge_corr(),
            spatial_sparsity: default_spatial_sparsity(),
            baseline_percentile: default_baseline_pct(),
        }
    }
}

/// Sparse spatial footprint entry `(x, y, weight)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FootprintPixel {
    pub x: usize,
    pub y: usize,
    pub weight: f32,
}

/// Single extracted neuron spatial footprint and demixed $\Delta F / F_0$ calcium trace.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MiniscopeComponent {
    pub component_id: u32,
    pub seed_xy: [usize; 2],
    pub centroid_xy: [f64; 2],
    pub area_px: usize,
    pub peak_df_f0: f64,
    pub snr: f64,
    pub footprint: Vec<FootprintPixel>,
    pub raw_trace: Vec<f64>,
    pub df_f0: Vec<f64>,
}

/// Complete CNMF-lite miniscope calcium extraction report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MiniscopeCnmfReport {
    pub frame_count: usize,
    pub width: usize,
    pub height: usize,
    pub component_count: usize,
    pub iterations_run: usize,
    pub explained_variance_ratio: f64,
    pub components: Vec<MiniscopeComponent>,
    pub corr_image: Vec<f32>,
    pub pnr_image: Vec<f32>,
    pub background_spatial: Vec<f32>,
    pub background_temporal: Vec<f64>,
    pub report_sha256: String,
}

/// Compute local 4-neighbor correlation image and PNR image on a `(P x T)` residual matrix
/// using a fixed per-pixel noise floor so greedy deflation never amplifies zero-noise halos.
#[allow(clippy::too_many_arguments)]
fn compute_corr_pnr(
    res: &[f64],
    noise_floor: &[f64],
    width: usize,
    height: usize,
    frames: usize,
    corr_out: &mut [f64],
    pnr_out: &mut [f64],
    x_range: std::ops::Range<usize>,
    y_range: std::ops::Range<usize>,
) {
    let mut trace_buf = vec![0.0_f64; frames];

    for y in y_range {
        for x in x_range.clone() {
            let p = y * width + x;
            let row = &res[p * frames..(p + 1) * frames];
            trace_buf.copy_from_slice(row);
            let med = median_f64(&trace_buf).unwrap_or(0.0);
            let mut max_v = f64::NEG_INFINITY;
            for &v in row {
                if v > max_v {
                    max_v = v;
                }
            }
            let noise_sd = noise_floor[p].max(1e-6);
            pnr_out[p] = ((max_v - med) / noise_sd).max(0.0);

            let mut c_sum = 0.0_f64;
            let mut c_cnt = 0usize;
            for (dx, dy) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
                let nx = x as isize + dx;
                let ny = y as isize + dy;
                if nx < 0 || ny < 0 || nx >= width as isize || ny >= height as isize {
                    continue;
                }
                let np = (ny as usize) * width + (nx as usize);
                let nb_row = &res[np * frames..(np + 1) * frames];
                c_sum += pearson_r(row, nb_row);
                c_cnt += 1;
            }
            corr_out[p] = if c_cnt > 0 {
                (c_sum / (c_cnt as f64)).clamp(-1.0, 1.0)
            } else {
                0.0
            };
        }
    }
}

/// Extract demixed neuron spatial footprints and $\Delta F/F_0$ calcium traces from a
/// `(T, H, W)` miniscope calcium movie using CNMF-lite (`Y ~ A * C + b * f`).
pub fn extract_miniscope_footprints(
    frames: &[f32],
    frame_count: usize,
    width: usize,
    height: usize,
    params: &MiniscopeCnmfParams,
) -> EngineResult<MiniscopeCnmfReport> {
    let plane_len = validate_stack_dims(frame_count, width, height, frames.len())?;
    if frame_count < 5 {
        return Err(EngineError::InvalidInput(format!(
            "extract_miniscope_footprints requires at least 5 frames (got {frame_count})"
        )));
    }
    if !params.min_corr.is_finite() || !params.min_pnr.is_finite() {
        return Err(EngineError::InvalidInput(
            "min_corr and min_pnr must be finite".into(),
        ));
    }

    // Transpose (T, P) -> pixel-major Y (P x T) for cache-friendly temporal operations
    let mut y_mat = vec![0.0_f64; plane_len * frame_count];
    for t in 0..frame_count {
        let plane = sanitize_f32_plane(&frames[t * plane_len..(t + 1) * plane_len]);
        for p in 0..plane_len {
            y_mat[p * frame_count + t] = plane[p].max(0.0);
        }
    }

    // Initialize rank-1 global neuropil background (b(p), f(t)) prior to seed detection
    // so shared global background fluctuations do not trigger false correlation seeds.
    let mut b_vec = vec![0.0_f64; plane_len];
    for p in 0..plane_len {
        let row = &y_mat[p * frame_count..(p + 1) * frame_count];
        b_vec[p] = percentile_f64(row, 20.0).unwrap_or(0.0).max(0.0);
    }
    let mut f_vec = vec![1.0_f64; frame_count];
    let mut ratio_buf = Vec::with_capacity(plane_len);
    for (t, f_slot) in f_vec.iter_mut().enumerate() {
        ratio_buf.clear();
        for p in 0..plane_len {
            if b_vec[p] > 1e-3 {
                ratio_buf.push(y_mat[p * frame_count + t] / b_vec[p]);
            }
        }
        *f_slot = median_f64(&ratio_buf).unwrap_or(1.0).max(0.0);
    }
    let f_init_mean = f_vec.iter().sum::<f64>() / (frame_count as f64);
    if f_init_mean > 1e-12 {
        let inv_fm = 1.0 / f_init_mean;
        for ft in &mut f_vec {
            *ft *= inv_fm;
        }
        for bp in &mut b_vec {
            *bp *= f_init_mean;
        }
    }

    let mut res = vec![0.0_f64; plane_len * frame_count];
    let mut global_peak_res = 0.0_f64;
    for p in 0..plane_len {
        let row = &y_mat[p * frame_count..(p + 1) * frame_count];
        let bp = b_vec[p];
        let r_row = &mut res[p * frame_count..(p + 1) * frame_count];
        for t in 0..frame_count {
            let v = row[t] - bp * f_vec[t];
            r_row[t] = v;
            if v > global_peak_res {
                global_peak_res = v;
            }
        }
    }

    // Fixed per-pixel high-frequency noise floor (prevents zero-noise deflation halos)
    let mut noise_floor = vec![0.0_f64; plane_len];
    let mut diffs = vec![0.0_f64; frame_count.saturating_sub(1)];
    let inv_sqrt2 = 1.0 / SQRT_2;
    let rel_floor = (0.02 * global_peak_res).max(1e-6);
    for p in 0..plane_len {
        let r_row = &res[p * frame_count..(p + 1) * frame_count];
        for t in 0..(frame_count - 1) {
            diffs[t] = r_row[t + 1] - r_row[t];
        }
        let n_est = mad_sigma_f64(&diffs).unwrap_or(0.0) * inv_sqrt2;
        noise_floor[p] = n_est.max(rel_floor);
    }

    // Step 1: Initial correlation & PNR images
    let mut init_corr = vec![0.0_f64; plane_len];
    let mut init_pnr = vec![0.0_f64; plane_len];
    compute_corr_pnr(
        &res,
        &noise_floor,
        width,
        height,
        frame_count,
        &mut init_corr,
        &mut init_pnr,
        0..width,
        0..height,
    );

    // Step 2: Residual-greedy CNMF-E seed initialization
    let mut work_corr = init_corr.clone();
    let mut work_pnr = init_pnr.clone();
    let mut work_res = res;

    let max_k = params.max_components.clamp(1, 256);
    let r_neu = params.neuron_radius_px.clamp(1, 32);
    let min_seed_dist = r_neu.max(2) as f64;
    let patch_r = (2 * r_neu).max(4);

    let mut seeds: Vec<(usize, usize)> = Vec::new();
    let mut supports: Vec<Vec<usize>> = Vec::new();
    let mut a_cols: Vec<Vec<f64>> = Vec::new(); // each length = plane_len (sparse on support)
    let mut c_rows: Vec<Vec<f64>> = Vec::new(); // each length = frame_count
    let mut first_seed_amp = 0.0_f64;

    for _ in 0..max_k {
        let mut best_p: Option<usize> = None;
        let mut best_score = 0.0_f64;
        for p in 0..plane_len {
            let c_val = work_corr[p];
            let p_val = work_pnr[p];
            if c_val < params.min_corr || p_val < params.min_pnr {
                continue;
            }
            let px = p % width;
            let py = p / width;
            if seeds.iter().any(|&(sx, sy)| {
                det_hypot((px as f64) - (sx as f64), (py as f64) - (sy as f64)) < min_seed_dist
            }) {
                continue;
            }
            let score = c_val * p_val;
            if score > best_score {
                best_score = score;
                best_p = Some(p);
            }
        }
        let Some(p_star) = best_p else {
            break;
        };

        let sx = p_star % width;
        let sy = p_star / width;
        let x0 = sx.saturating_sub(patch_r);
        let x1 = (sx + patch_r).min(width - 1);
        let y0 = sy.saturating_sub(patch_r);
        let y1 = (sy + patch_r).min(height - 1);

        let mut support = Vec::new();
        let pr2 = (patch_r * patch_r) as f64;
        for y in y0..=y1 {
            let dy = (y as f64) - (sy as f64);
            for x in x0..=x1 {
                let dx = (x as f64) - (sx as f64);
                if dx * dx + dy * dy <= pr2 + 0.5 {
                    support.push(y * width + x);
                }
            }
        }

        // Initialize temporal trace at seed pixel
        let seed_row = &work_res[p_star * frame_count..(p_star + 1) * frame_count];
        let mut c_init: Vec<f64> = seed_row.iter().map(|&v| v.max(0.0)).collect();
        let seed_peak = c_init.iter().copied().fold(0.0_f64, f64::max);
        if first_seed_amp <= 0.0 {
            first_seed_amp = seed_peak;
        } else if seed_peak < 0.15 * first_seed_amp {
            break;
        }
        let c_norm2: f64 = c_init.iter().map(|&v| v * v).sum();
        if c_norm2 <= 1e-12 {
            break;
        }

        // Initialize spatial footprint inside patch by non-negative projection
        let mut a_init = vec![0.0_f64; plane_len];
        let mut a_norm2 = 0.0_f64;
        for &p in &support {
            let prow = &work_res[p * frame_count..(p + 1) * frame_count];
            let mut dot = NeumaierSum::new();
            for t in 0..frame_count {
                dot.add(prow[t] * c_init[t]);
            }
            let val = (dot.total() / c_norm2).max(0.0);
            a_init[p] = val;
            a_norm2 += val * val;
        }
        let a_norm = det_sqrt(a_norm2);
        if a_norm <= 1e-12 {
            break;
        }
        for &p in &support {
            a_init[p] /= a_norm;
        }
        for v in &mut c_init {
            *v *= a_norm;
        }

        // Deflate residual inside support and update local corr/pnr
        for &p in &support {
            let ap = a_init[p];
            if ap > 0.0 {
                let prow = &mut work_res[p * frame_count..(p + 1) * frame_count];
                for t in 0..frame_count {
                    prow[t] -= ap * c_init[t];
                }
            }
        }
        let ux0 = x0.saturating_sub(1);
        let ux1 = (x1 + 2).min(width);
        let uy0 = y0.saturating_sub(1);
        let uy1 = (y1 + 2).min(height);
        compute_corr_pnr(
            &work_res,
            &noise_floor,
            width,
            height,
            frame_count,
            &mut work_corr,
            &mut work_pnr,
            ux0..ux1,
            uy0..uy1,
        );

        seeds.push((sx, sy));
        supports.push(support);
        a_cols.push(a_init);
        c_rows.push(c_init);
    }

    // Step 3: Joint Alternating HALS Non-Negative Matrix Factorization (Y ~ A * C + b * f^T)
    let k = seeds.len();
    let max_iters = params.max_iters.clamp(1, 200);
    let mut iterations_run = 0usize;

    if k > 0 {
        let mut g_mat = vec![0.0_f64; k * k];
        let mut ab_vec = vec![0.0_f64; k];
        let mut ay_mat = vec![0.0_f64; k * frame_count];
        let mut h_mat = vec![0.0_f64; k * k];
        let mut cf_vec = vec![0.0_f64; k];

        for iter in 0..max_iters {
            iterations_run = iter + 1;
            let mut max_rel_change = 0.0_f64;

            // --- Temporal update: C and f ---
            for j in 0..k {
                let mut ab = NeumaierSum::new();
                for &p in &supports[j] {
                    ab.add(a_cols[j][p] * b_vec[p]);
                }
                ab_vec[j] = ab.total();

                for l in j..k {
                    let mut g = NeumaierSum::new();
                    for &p in &supports[j] {
                        let al = a_cols[l][p];
                        if al > 0.0 {
                            g.add(a_cols[j][p] * al);
                        }
                    }
                    let gv = g.total();
                    g_mat[j * k + l] = gv;
                    g_mat[l * k + j] = gv;
                }

                // (A^T Y)[j, t]
                let ay_row = &mut ay_mat[j * frame_count..(j + 1) * frame_count];
                ay_row.fill(0.0);
                for &p in &supports[j] {
                    let ap = a_cols[j][p];
                    if ap > 0.0 {
                        let y_row = &y_mat[p * frame_count..(p + 1) * frame_count];
                        for t in 0..frame_count {
                            ay_row[t] += ap * y_row[t];
                        }
                    }
                }
            }

            for j in 0..k {
                let diag = g_mat[j * k + j];
                if diag <= 1e-12 {
                    c_rows[j].fill(0.0);
                    continue;
                }
                let inv_diag = 1.0 / diag;
                let ab_j = ab_vec[j];
                let ay_row = &ay_mat[j * frame_count..(j + 1) * frame_count];
                for t in 0..frame_count {
                    let mut cross = 0.0_f64;
                    for l in 0..k {
                        if l != j {
                            cross += g_mat[j * k + l] * c_rows[l][t];
                        }
                    }
                    let old_v = c_rows[j][t];
                    let new_v = ((ay_row[t] - ab_j * f_vec[t] - cross) * inv_diag).max(0.0);
                    let ch = det_fabs(new_v - old_v) / old_v.abs().max(1.0);
                    if ch > max_rel_change {
                        max_rel_change = ch;
                    }
                    c_rows[j][t] = new_v;
                }
            }

            // Update f_vec (background temporal trace)
            let mut b_norm2 = NeumaierSum::new();
            for &bp in &b_vec {
                b_norm2.add(bp * bp);
            }
            let bn2 = b_norm2.total();
            if bn2 > 1e-12 {
                let inv_bn2 = 1.0 / bn2;
                let mut by_t = vec![0.0_f64; frame_count];
                for p in 0..plane_len {
                    let bp = b_vec[p];
                    if bp > 0.0 {
                        let y_row = &y_mat[p * frame_count..(p + 1) * frame_count];
                        for t in 0..frame_count {
                            by_t[t] += bp * y_row[t];
                        }
                    }
                }
                for t in 0..frame_count {
                    let mut ac_b = 0.0_f64;
                    for j in 0..k {
                        ac_b += ab_vec[j] * c_rows[j][t];
                    }
                    f_vec[t] = ((by_t[t] - ac_b) * inv_bn2).max(0.0);
                }
            }

            // --- Spatial update: A (on supports) and b ---
            for j in 0..k {
                let mut cf = NeumaierSum::new();
                for t in 0..frame_count {
                    cf.add(c_rows[j][t] * f_vec[t]);
                }
                cf_vec[j] = cf.total();
                for l in j..k {
                    let mut h = NeumaierSum::new();
                    for t in 0..frame_count {
                        h.add(c_rows[j][t] * c_rows[l][t]);
                    }
                    let hv = h.total();
                    h_mat[j * k + l] = hv;
                    h_mat[l * k + j] = hv;
                }
            }

            let l1_lambda = params.spatial_sparsity.max(0.0);
            for j in 0..k {
                let diag = h_mat[j * k + j];
                if diag <= 1e-12 {
                    for &p in &supports[j] {
                        a_cols[j][p] = 0.0;
                    }
                    continue;
                }
                let inv_diag = 1.0 / diag;
                let c_l2 = det_sqrt(diag);
                let penalty = l1_lambda * c_l2;
                let cf_j = cf_vec[j];

                let mut norm2 = NeumaierSum::new();
                for &p in &supports[j] {
                    let y_row = &y_mat[p * frame_count..(p + 1) * frame_count];
                    let mut yc = NeumaierSum::new();
                    for t in 0..frame_count {
                        yc.add(y_row[t] * c_rows[j][t]);
                    }
                    let mut cross = 0.0_f64;
                    for l in 0..k {
                        if l != j {
                            let al = a_cols[l][p];
                            if al > 0.0 {
                                cross += al * h_mat[l * k + j];
                            }
                        }
                    }
                    let new_a =
                        ((yc.total() - b_vec[p] * cf_j - cross - penalty) * inv_diag).max(0.0);
                    a_cols[j][p] = new_a;
                    norm2.add(new_a * new_a);
                }

                // Unit-L2 normalization of spatial footprint (transfer scale to C)
                let anorm = det_sqrt(norm2.total());
                if anorm > 1e-12 {
                    let inv_a = 1.0 / anorm;
                    for &p in &supports[j] {
                        a_cols[j][p] *= inv_a;
                    }
                    for val in &mut c_rows[j] {
                        *val *= anorm;
                    }
                    // Keep h_mat and cf_vec consistent for subsequent components & b update
                    cf_vec[j] *= anorm;
                    for l in 0..k {
                        if l == j {
                            h_mat[j * k + j] *= anorm * anorm;
                        } else {
                            h_mat[j * k + l] *= anorm;
                            h_mat[l * k + j] *= anorm;
                        }
                    }
                }
            }

            // Update spatial background b_vec
            let mut ff = NeumaierSum::new();
            for &ft in &f_vec {
                ff.add(ft * ft);
            }
            let ff_tot = ff.total();
            if ff_tot > 1e-12 {
                let inv_ff = 1.0 / ff_tot;
                for p in 0..plane_len {
                    let y_row = &y_mat[p * frame_count..(p + 1) * frame_count];
                    let mut yf = NeumaierSum::new();
                    for t in 0..frame_count {
                        yf.add(y_row[t] * f_vec[t]);
                    }
                    let mut acf = 0.0_f64;
                    for j in 0..k {
                        let aj = a_cols[j][p];
                        if aj > 0.0 {
                            acf += aj * cf_vec[j];
                        }
                    }
                    b_vec[p] = ((yf.total() - acf) * inv_ff).max(0.0);
                }
                // Normalize mean(f) = 1.0
                let f_mean = f_vec.iter().sum::<f64>() / (frame_count as f64);
                if f_mean > 1e-12 {
                    let inv_fm = 1.0 / f_mean;
                    for ft in &mut f_vec {
                        *ft *= inv_fm;
                    }
                    for bp in &mut b_vec {
                        *bp *= f_mean;
                    }
                }
            }

            if iter >= 5 && max_rel_change < 1e-4 {
                break;
            }
        }
    }

    // Step 4: Merge redundant overlapping components with trace r > merge_corr_threshold
    let mut alive = vec![true; k];
    for i in 0..k {
        if !alive[i] {
            continue;
        }
        let max_c = c_rows[i].iter().copied().fold(0.0_f64, f64::max);
        let max_a = supports[i]
            .iter()
            .map(|&p| a_cols[i][p])
            .fold(0.0_f64, f64::max);
        if max_c <= 1e-9 || max_a <= 1e-9 {
            alive[i] = false;
        }
    }
    for i in 0..k {
        if !alive[i] {
            continue;
        }
        for j in (i + 1)..k {
            if !alive[j] {
                continue;
            }
            // Check spatial overlap
            let overlaps = supports[i]
                .iter()
                .any(|&p| a_cols[i][p] > 1e-6 && a_cols[j][p] > 1e-6);
            if overlaps && pearson_r(&c_rows[i], &c_rows[j]) >= params.merge_corr_threshold {
                // Merge j into i while preserving total calcium signal (a_i c_i + a_j c_j)
                let a_i_old: Vec<(usize, f64)> =
                    supports[i].iter().map(|&p| (p, a_cols[i][p])).collect();
                let mut combined_sup = supports[i].clone();
                for &p in &supports[j] {
                    if a_cols[i][p] == 0.0 {
                        combined_sup.push(p);
                    }
                    a_cols[i][p] += a_cols[j][p];
                }
                combined_sup.sort_unstable();
                combined_sup.dedup();
                supports[i] = combined_sup;
                let norm = det_sqrt(
                    supports[i]
                        .iter()
                        .map(|&p| a_cols[i][p] * a_cols[i][p])
                        .sum::<f64>(),
                );
                if norm > 1e-12 {
                    for &p in &supports[i] {
                        a_cols[i][p] /= norm;
                    }
                }
                let mut wi_acc = NeumaierSum::new();
                for &(p, val) in &a_i_old {
                    wi_acc.add(val * a_cols[i][p]);
                }
                let mut wj_acc = NeumaierSum::new();
                for &p in &supports[j] {
                    wj_acc.add(a_cols[j][p] * a_cols[i][p]);
                }
                let wi = wi_acc.total();
                let wj = wj_acc.total();
                for t in 0..frame_count {
                    c_rows[i][t] = wi * c_rows[i][t] + wj * c_rows[j][t];
                }
                alive[j] = false;
            }
        }
    }

    // Step 5: Compute explained variance ratio and extract final components + demixed dF/F0
    let mut y_mean_sum = NeumaierSum::new();
    for &v in &y_mat {
        y_mean_sum.add(v);
    }
    let y_mean = y_mean_sum.total() / ((plane_len * frame_count) as f64);
    let mut ss_tot = NeumaierSum::new();
    let mut ss_res = NeumaierSum::new();
    for p in 0..plane_len {
        let bp = b_vec[p];
        let y_row = &y_mat[p * frame_count..(p + 1) * frame_count];
        for t in 0..frame_count {
            let mut pred = bp * f_vec[t];
            for j in 0..k {
                if alive[j] {
                    let aj = a_cols[j][p];
                    if aj > 0.0 {
                        pred += aj * c_rows[j][t];
                    }
                }
            }
            let diff = y_row[t] - pred;
            let dev = y_row[t] - y_mean;
            ss_res.add(diff * diff);
            ss_tot.add(dev * dev);
        }
    }
    let explained_variance_ratio = if ss_tot.total() > 1e-12 {
        (1.0 - ss_res.total() / ss_tot.total()).clamp(0.0, 1.0)
    } else {
        0.0
    };

    let f_mean = f_vec.iter().sum::<f64>() / (frame_count as f64);
    let mut components = Vec::new();
    let mut comp_id = 0u32;
    let base_pct = params.baseline_percentile.clamp(0.0, 50.0);

    for j in 0..k {
        if !alive[j] {
            continue;
        }
        let peak_a = supports[j]
            .iter()
            .map(|&p| a_cols[j][p])
            .fold(0.0_f64, f64::max);
        if peak_a <= 1e-12 {
            continue;
        }
        let mut footprint = Vec::new();
        let mut w_sum = NeumaierSum::new();
        let mut wx_sum = NeumaierSum::new();
        let mut wy_sum = NeumaierSum::new();
        let mut wb_sum = NeumaierSum::new();
        for &p in &supports[j] {
            let w = a_cols[j][p];
            if w > 0.02 * peak_a {
                let x = p % width;
                let y = p / width;
                footprint.push(FootprintPixel {
                    x,
                    y,
                    weight: (w / peak_a) as f32,
                });
                w_sum.add(w);
                wx_sum.add(w * (x as f64));
                wy_sum.add(w * (y as f64));
                wb_sum.add(w * b_vec[p]);
            }
        }
        if footprint.is_empty() {
            continue;
        }
        let wt = w_sum.total();
        let cx = wx_sum.total() / wt;
        let cy = wy_sum.total() / wt;
        let bg_local = (wb_sum.total() / wt) * f_mean;

        let raw_trace: Vec<f64> = c_rows[j].iter().map(|&v| v * peak_a).collect();
        let c_base = percentile_f64(&raw_trace, base_pct).unwrap_or(0.0);
        let f0 = (bg_local + c_base).max(1e-6);
        let df_f0: Vec<f64> = raw_trace.iter().map(|&v| (v - c_base) / f0).collect();

        let peak_df_f0 = df_f0.iter().copied().fold(0.0_f64, f64::max);
        let diffs: Vec<f64> = df_f0.windows(2).map(|w| w[1] - w[0]).collect();
        let trace_noise = (mad_sigma_f64(&diffs).unwrap_or(0.0) / SQRT_2).max(1e-6);
        let snr = peak_df_f0 / trace_noise;

        comp_id += 1;
        components.push(MiniscopeComponent {
            component_id: comp_id,
            seed_xy: [seeds[j].0, seeds[j].1],
            centroid_xy: [cx, cy],
            area_px: footprint.len(),
            peak_df_f0,
            snr,
            footprint,
            raw_trace,
            df_f0,
        });
    }

    let corr_image: Vec<f32> = init_corr.into_iter().map(|v| v as f32).collect();
    let pnr_image: Vec<f32> = init_pnr.into_iter().map(|v| v as f32).collect();
    let background_spatial: Vec<f32> = b_vec.into_iter().map(|v| v as f32).collect();

    let mut db = DigestBuilder::new();
    db.push_usize(frame_count);
    db.push_usize(width);
    db.push_usize(height);
    db.push_usize(components.len());
    db.push_f64(explained_variance_ratio);
    for c in &components {
        db.push_u32(c.component_id);
        db.push_f64(c.centroid_xy[0]);
        db.push_f64(c.centroid_xy[1]);
        db.push_f64(c.peak_df_f0);
        for &v in &c.df_f0 {
            db.push_f64(v);
        }
    }
    let report_sha256 = db.finish();

    Ok(MiniscopeCnmfReport {
        frame_count,
        width,
        height,
        component_count: components.len(),
        iterations_run,
        explained_variance_ratio,
        components,
        corr_image,
        pnr_image,
        background_spatial,
        background_temporal: f_vec,
        report_sha256,
    })
}

// ---------------------------------------------------------------------------
// 6. Plant Root & Leaf Pathology Morphometry
// ---------------------------------------------------------------------------

fn default_plant_px_mm() -> f64 {
    0.1
}
fn default_root_diameter_edges() -> Vec<f64> {
    vec![0.0, 0.5, 1.0, 2.0]
}
fn default_healthy_h_min() -> f64 {
    65.0
}
fn default_healthy_h_max() -> f64 {
    165.0
}
fn default_healthy_s_min() -> f64 {
    0.18
}
fn default_healthy_v_min() -> f64 {
    0.12
}
fn default_bg_white_v() -> f64 {
    0.78
}
fn default_bg_white_s() -> f64 {
    0.15
}
fn default_bg_black_v() -> f64 {
    0.08
}

/// Background mode for RGB leaf pathology segmentation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LeafBackgroundMode {
    #[default]
    Auto,
    White,
    Black,
}

/// Parameters for plant root skeleton/diameter classes and RGB leaf disease area analysis.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlantMorphologyParams {
    #[serde(default = "default_plant_px_mm")]
    pub pixel_size_mm: f64,
    /// `true` for dark roots scanned on backlit white bed; `false` for bright roots on dark bg.
    #[serde(default = "default_true")]
    pub dark_roots: bool,
    #[serde(default)]
    pub root_manual_threshold: Option<f64>,
    /// Ascending lower edges (`mm`) for WinRHIZO-style root diameter classes (last bin extends to `∞`).
    #[serde(default = "default_root_diameter_edges")]
    pub diameter_class_edges_mm: Vec<f64>,
    #[serde(default)]
    pub leaf_background_mode: LeafBackgroundMode,
    #[serde(default = "default_healthy_h_min")]
    pub healthy_hue_min_deg: f64,
    #[serde(default = "default_healthy_h_max")]
    pub healthy_hue_max_deg: f64,
    #[serde(default = "default_healthy_s_min")]
    pub healthy_min_saturation: f64,
    #[serde(default = "default_healthy_v_min")]
    pub healthy_min_value: f64,
    #[serde(default = "default_bg_white_v")]
    pub bg_white_min_value: f64,
    #[serde(default = "default_bg_white_s")]
    pub bg_white_max_saturation: f64,
    #[serde(default = "default_bg_black_v")]
    pub bg_black_max_value: f64,
}

impl Default for PlantMorphologyParams {
    fn default() -> Self {
        Self {
            pixel_size_mm: default_plant_px_mm(),
            dark_roots: true,
            root_manual_threshold: None,
            diameter_class_edges_mm: default_root_diameter_edges(),
            leaf_background_mode: LeafBackgroundMode::Auto,
            healthy_hue_min_deg: default_healthy_h_min(),
            healthy_hue_max_deg: default_healthy_h_max(),
            healthy_min_saturation: default_healthy_s_min(),
            healthy_min_value: default_healthy_v_min(),
            bg_white_min_value: default_bg_white_v(),
            bg_white_max_saturation: default_bg_white_s(),
            bg_black_max_value: default_bg_black_v(),
        }
    }
}

/// Root length, surface area & volume within one diameter class bin.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RootDiameterClass {
    pub min_mm: f64,
    pub max_mm: Option<f64>,
    pub length_mm: f64,
    pub length_pct: f64,
    pub surface_area_mm2: f64,
    pub volume_mm3: f64,
}

/// Root system morphology summary (WinRHIZO-compatible metrics).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlantRootReport {
    pub width: usize,
    pub height: usize,
    pub pixel_size_mm: f64,
    pub threshold_used: f64,
    pub total_length_px: f64,
    pub total_length_mm: f64,
    pub projected_area_mm2: f64,
    pub surface_area_mm2: f64,
    pub volume_mm3: f64,
    pub mean_diameter_mm: f64,
    pub tip_count: usize,
    pub branch_count: usize,
    pub diameter_classes: Vec<RootDiameterClass>,
}

/// Leaf healthy vs diseased (chlorotic / necrotic) area quantification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlantLeafReport {
    pub width: usize,
    pub height: usize,
    pub pixel_size_mm: f64,
    pub resolved_background_mode: LeafBackgroundMode,
    pub leaf_area_px: usize,
    pub leaf_area_cm2: f64,
    pub healthy_area_px: usize,
    pub healthy_area_cm2: f64,
    pub healthy_pct: f64,
    pub diseased_area_px: usize,
    pub diseased_area_cm2: f64,
    pub diseased_pct: f64,
    pub chlorotic_pct: f64,
    pub necrotic_pct: f64,
    /// Per-pixel class mask: `0 = background`, `1 = healthy`, `2 = diseased`.
    pub class_mask: Vec<u8>,
}

/// Combined plant morphology report (root system + optional leaf pathology).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlantMorphologyReport {
    pub root: Option<PlantRootReport>,
    pub leaf: Option<PlantLeafReport>,
    pub report_sha256: String,
}

fn rgb_u8_to_hsv(r_u8: u8, g_u8: u8, b_u8: u8) -> (f64, f64, f64) {
    let r = f64::from(r_u8) / 255.0;
    let g = f64::from(g_u8) / 255.0;
    let b = f64::from(b_u8) / 255.0;
    let cmax = r.max(g).max(b);
    let cmin = r.min(g).min(b);
    let delta = cmax - cmin;

    let h = if delta <= 1e-12 {
        0.0
    } else if (cmax - r).abs() <= 1e-12 {
        60.0 * (((g - b) / delta).rem_euclid(6.0))
    } else if (cmax - g).abs() <= 1e-12 {
        60.0 * (((b - r) / delta) + 2.0)
    } else {
        60.0 * (((r - g) / delta) + 4.0)
    };
    let s = if cmax > 1e-12 { delta / cmax } else { 0.0 };
    (h, s, cmax)
}

/// Analyze plant root morphology (total length, WinRHIZO diameter classes, surface area, volume)
/// and/or leaf healthy vs diseased `% area` from interleaved RGB `u8` pixels.
#[allow(clippy::too_many_arguments)]
pub fn analyze_plant_morphology(
    root_image: Option<&[f32]>,
    root_width: usize,
    root_height: usize,
    leaf_rgb: Option<&[u8]>,
    leaf_width: usize,
    leaf_height: usize,
    params: &PlantMorphologyParams,
) -> EngineResult<PlantMorphologyReport> {
    if !params.pixel_size_mm.is_finite() || params.pixel_size_mm <= 0.0 {
        return Err(EngineError::InvalidInput(
            "pixel_size_mm must be finite and > 0".into(),
        ));
    }
    if root_image.is_none() && leaf_rgb.is_none() {
        return Err(EngineError::EmptyData(
            "at least one of root_image or leaf_rgb must be provided".into(),
        ));
    }

    let mm = params.pixel_size_mm;
    let mm2 = mm * mm;

    // --- Part A: Root System Analysis ---
    let root = if let Some(r_img) = root_image {
        let n = validate_2d_dims(root_width, root_height, r_img.len())?;
        let clean = sanitize_f32_plane(r_img);
        let min_v = clean.iter().copied().fold(f64::INFINITY, f64::min);
        let max_v = clean.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let thresh = match params.root_manual_threshold {
            Some(t) if t.is_finite() => t,
            Some(_) => {
                return Err(EngineError::InvalidInput(
                    "root_manual_threshold must be finite".into(),
                ));
            }
            None => {
                if max_v - min_v <= 1e-12 {
                    min_v
                } else {
                    threshold_otsu(&clean)?
                }
            }
        };

        let fg: Vec<bool> = if max_v - min_v <= 1e-12 && params.root_manual_threshold.is_none() {
            vec![false; n]
        } else {
            clean
                .iter()
                .map(|&v| {
                    if params.dark_roots {
                        v < thresh
                    } else {
                        v > thresh
                    }
                })
                .collect()
        };

        let fg_count = fg.iter().filter(|&&b| b).count();
        let edt = euclidean_distance_transform_2d(&fg, root_width, root_height);
        let skel = zhang_suen_thinning(&fg, root_width, root_height, 256);

        // Exact odd/even local diameter in pixels at each skeleton pixel
        let local_diam_px = |idx: usize| -> f64 {
            let e = edt[idx];
            if e <= 0.0 {
                return 1.0;
            }
            let x = idx % root_width;
            let y = idx / root_width;
            let mut has_non_skel_same = false;
            for (dx, dy) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
                let nx = x as isize + dx;
                let ny = y as isize + dy;
                if nx >= 0 && ny >= 0 && (nx as usize) < root_width && (ny as usize) < root_height {
                    let nidx = (ny as usize) * root_width + (nx as usize);
                    if skel[nidx] == 0 && det_fabs(edt[nidx] - e) < 0.25 {
                        has_non_skel_same = true;
                        break;
                    }
                }
            }
            if has_non_skel_same {
                (2.0 * e).max(1.0)
            } else {
                (2.0 * e - 1.0).max(1.0)
            }
        };

        // Sanitize ascending diameter class edges
        let mut edges: Vec<f64> = params
            .diameter_class_edges_mm
            .iter()
            .copied()
            .filter(|v| v.is_finite() && *v >= 0.0)
            .collect();
        if edges.is_empty() {
            edges = default_root_diameter_edges();
        }
        edges.sort_by(f64::total_cmp);
        edges.dedup();
        if edges[0] > 0.0 {
            edges.insert(0, 0.0);
        }
        let num_classes = edges.len();
        let mut class_len_mm = vec![NeumaierSum::new(); num_classes];
        let mut class_surf_mm2 = vec![NeumaierSum::new(); num_classes];
        let mut class_vol_mm3 = vec![NeumaierSum::new(); num_classes];

        let mut total_len_px = NeumaierSum::new();
        let mut weighted_diam_sum = NeumaierSum::new();
        let mut total_surf = NeumaierSum::new();
        let mut total_vol = NeumaierSum::new();
        let mut tip_count = 0usize;
        let mut raw_branches = Vec::new();

        let mut record_seg = |i1: usize, i2: usize, seg_px: f64| {
            let d_mm = 0.5 * (local_diam_px(i1) + local_diam_px(i2)) * mm;
            let len_mm = seg_px * mm;
            let surf = PI * d_mm * len_mm;
            let vol = 0.25 * PI * d_mm * d_mm * len_mm;

            total_len_px.add(seg_px);
            weighted_diam_sum.add(d_mm * len_mm);
            total_surf.add(surf);
            total_vol.add(vol);

            let mut cls = num_classes - 1;
            for c in 0..(num_classes - 1) {
                if d_mm >= edges[c] && d_mm < edges[c + 1] {
                    cls = c;
                    break;
                }
            }
            class_len_mm[cls].add(len_mm);
            class_surf_mm2[cls].add(surf);
            class_vol_mm3[cls].add(vol);
        };

        for y in 0..root_height {
            for x in 0..root_width {
                let idx = y * root_width + x;
                if skel[idx] == 0 {
                    continue;
                }
                let right = x + 1 < root_width && skel[idx + 1] > 0;
                let down = y + 1 < root_height && skel[idx + root_width] > 0;
                if right {
                    record_seg(idx, idx + 1, 1.0);
                }
                if down {
                    record_seg(idx, idx + root_width, 1.0);
                }
                if x + 1 < root_width
                    && y + 1 < root_height
                    && skel[idx + root_width + 1] > 0
                    && !right
                    && !down
                {
                    record_seg(idx, idx + root_width + 1, SQRT_2);
                }
                if x > 0
                    && y + 1 < root_height
                    && skel[idx + root_width - 1] > 0
                    && skel[idx - 1] == 0
                    && !down
                {
                    record_seg(idx, idx + root_width - 1, SQRT_2);
                }

                // Degree for tips & branches
                let mut deg = 0u8;
                for dy in -1isize..=1 {
                    let ny = y as isize + dy;
                    if ny < 0 || ny >= root_height as isize {
                        continue;
                    }
                    for dx in -1isize..=1 {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        let nx = x as isize + dx;
                        if nx >= 0
                            && (nx as usize) < root_width
                            && skel[(ny as usize) * root_width + (nx as usize)] > 0
                        {
                            deg += 1;
                        }
                    }
                }
                if deg == 1 {
                    tip_count += 1;
                } else if deg >= 3 {
                    raw_branches.push((x, y));
                }
            }
        }

        // Cluster 8-adjacent branch pixels via deterministic O(K log K) grid BFS
        let mut branch_set: std::collections::BTreeSet<(usize, usize)> =
            raw_branches.iter().copied().collect();
        let mut branch_count = 0usize;
        let mut stack: Vec<(usize, usize)> = Vec::new();
        for &(sx, sy) in &raw_branches {
            if !branch_set.remove(&(sx, sy)) {
                continue;
            }
            branch_count += 1;
            stack.push((sx, sy));
            while let Some((ax, ay)) = stack.pop() {
                for dy in -1isize..=1 {
                    let ny = ay as isize + dy;
                    if ny < 0 || ny >= root_height as isize {
                        continue;
                    }
                    for dx in -1isize..=1 {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        let nx = ax as isize + dx;
                        if nx >= 0 && (nx as usize) < root_width {
                            let key = (nx as usize, ny as usize);
                            if branch_set.remove(&key) {
                                stack.push(key);
                            }
                        }
                    }
                }
            }
        }

        let tot_len_px = total_len_px.total();
        let tot_len_mm = tot_len_px * mm;
        let mean_diameter_mm = if tot_len_mm > 1e-12 {
            weighted_diam_sum.total() / tot_len_mm
        } else {
            0.0
        };
        let diameter_classes: Vec<RootDiameterClass> = (0..num_classes)
            .map(|c| {
                let l = class_len_mm[c].total();
                let pct = if tot_len_mm > 1e-12 {
                    100.0 * l / tot_len_mm
                } else {
                    0.0
                };
                RootDiameterClass {
                    min_mm: edges[c],
                    max_mm: if c + 1 < num_classes {
                        Some(edges[c + 1])
                    } else {
                        None
                    },
                    length_mm: l,
                    length_pct: pct,
                    surface_area_mm2: class_surf_mm2[c].total(),
                    volume_mm3: class_vol_mm3[c].total(),
                }
            })
            .collect();

        Some(PlantRootReport {
            width: root_width,
            height: root_height,
            pixel_size_mm: mm,
            threshold_used: thresh,
            total_length_px: tot_len_px,
            total_length_mm: tot_len_mm,
            projected_area_mm2: (fg_count as f64) * mm2,
            surface_area_mm2: total_surf.total(),
            volume_mm3: total_vol.total(),
            mean_diameter_mm,
            tip_count,
            branch_count,
            diameter_classes,
        })
    } else {
        None
    };

    // --- Part B: Leaf Healthy vs Diseased Area ---
    let leaf = if let Some(rgb) = leaf_rgb {
        let n = leaf_width
            .checked_mul(leaf_height)
            .filter(|&k| k > 0)
            .ok_or_else(|| {
                EngineError::InvalidInput(format!(
                    "invalid leaf dimensions {leaf_width}x{leaf_height}"
                ))
            })?;
        let expected_rgb = n
            .checked_mul(3)
            .ok_or_else(|| EngineError::InvalidInput("leaf RGB size overflow".into()))?;
        if rgb.len() != expected_rgb {
            return Err(EngineError::DimensionMismatch {
                expected: format!("{leaf_width}x{leaf_height}x3 ({expected_rgb})"),
                actual: rgb.len().to_string(),
            });
        }

        // Resolve background polarity (White vs Black) from border pixels when Auto
        let resolved_bg = match params.leaf_background_mode {
            LeafBackgroundMode::White => LeafBackgroundMode::White,
            LeafBackgroundMode::Black => LeafBackgroundMode::Black,
            LeafBackgroundMode::Auto => {
                let mut border_v = Vec::new();
                for x in 0..leaf_width {
                    for y in [0usize, leaf_height - 1] {
                        let off = (y * leaf_width + x) * 3;
                        let (_, _, v) = rgb_u8_to_hsv(rgb[off], rgb[off + 1], rgb[off + 2]);
                        border_v.push(v);
                    }
                }
                for y in 1..leaf_height.saturating_sub(1) {
                    for x in [0usize, leaf_width - 1] {
                        let off = (y * leaf_width + x) * 3;
                        let (_, _, v) = rgb_u8_to_hsv(rgb[off], rgb[off + 1], rgb[off + 2]);
                        border_v.push(v);
                    }
                }
                if median_f64(&border_v).unwrap_or(1.0) >= 0.5 {
                    LeafBackgroundMode::White
                } else {
                    LeafBackgroundMode::Black
                }
            }
        };

        let mut hsv = Vec::with_capacity(n);
        let mut raw_leaf = vec![false; n];
        for (i, slot) in raw_leaf.iter_mut().enumerate() {
            let off = i * 3;
            let (h, s, v) = rgb_u8_to_hsv(rgb[off], rgb[off + 1], rgb[off + 2]);
            hsv.push((h, s, v));
            let is_bg = match resolved_bg {
                LeafBackgroundMode::White | LeafBackgroundMode::Auto => {
                    v >= params.bg_white_min_value && s <= params.bg_white_max_saturation
                }
                LeafBackgroundMode::Black => v <= params.bg_black_max_value,
            };
            *slot = !is_bg;
        }
        // Fill interior holes so internal necrotic/white lesions stay part of the leaf
        let leaf_mask = fill_binary_holes(&raw_leaf, leaf_width, leaf_height);

        let mut class_mask = vec![0u8; n];
        let mut leaf_area_px = 0usize;
        let mut healthy_area_px = 0usize;
        let mut diseased_area_px = 0usize;
        let mut chlorotic_px = 0usize;
        let mut necrotic_px = 0usize;

        for i in 0..n {
            if !leaf_mask[i] {
                continue;
            }
            leaf_area_px += 1;
            let (h, s, v) = hsv[i];
            let is_healthy = h >= params.healthy_hue_min_deg
                && h <= params.healthy_hue_max_deg
                && s >= params.healthy_min_saturation
                && v >= params.healthy_min_value;
            if is_healthy {
                healthy_area_px += 1;
                class_mask[i] = 1;
            } else {
                diseased_area_px += 1;
                class_mask[i] = 2;
                // Sub-classify yellow chlorosis vs dark/brown necrosis
                if h >= 35.0 && h < params.healthy_hue_min_deg && v >= 0.30 {
                    chlorotic_px += 1;
                } else {
                    necrotic_px += 1;
                }
            }
        }

        let inv_leaf = if leaf_area_px > 0 {
            100.0 / (leaf_area_px as f64)
        } else {
            0.0
        };
        let cm2_per_px = mm2 * 0.01; // 1 cm^2 = 100 mm^2
        Some(PlantLeafReport {
            width: leaf_width,
            height: leaf_height,
            pixel_size_mm: mm,
            resolved_background_mode: resolved_bg,
            leaf_area_px,
            leaf_area_cm2: (leaf_area_px as f64) * cm2_per_px,
            healthy_area_px,
            healthy_area_cm2: (healthy_area_px as f64) * cm2_per_px,
            healthy_pct: (healthy_area_px as f64) * inv_leaf,
            diseased_area_px,
            diseased_area_cm2: (diseased_area_px as f64) * cm2_per_px,
            diseased_pct: (diseased_area_px as f64) * inv_leaf,
            chlorotic_pct: (chlorotic_px as f64) * inv_leaf,
            necrotic_pct: (necrotic_px as f64) * inv_leaf,
            class_mask,
        })
    } else {
        None
    };

    let mut db = DigestBuilder::new();
    db.push_f64(mm);
    if let Some(ref r) = root {
        db.push_u8(1);
        db.push_f64(r.total_length_mm);
        db.push_f64(r.mean_diameter_mm);
        for c in &r.diameter_classes {
            db.push_f64(c.length_mm);
        }
    } else {
        db.push_u8(0);
    }
    if let Some(ref l) = leaf {
        db.push_u8(1);
        db.push_usize(l.leaf_area_px);
        db.push_usize(l.healthy_area_px);
        db.push_usize(l.diseased_area_px);
    } else {
        db.push_u8(0);
    }
    let report_sha256 = db.finish();

    Ok(PlantMorphologyReport {
        root,
        leaf,
        report_sha256,
    })
}

// ---------------------------------------------------------------------------
// 7. Microfluidic Droplets & Single-Cell Encapsulation
// ---------------------------------------------------------------------------

fn default_droplet_px_um() -> f64 {
    1.0
}
fn default_droplet_h_maxima() -> f64 {
    1.5
}
fn default_droplet_min_area() -> usize {
    25
}
fn default_droplet_min_circ() -> f64 {
    0.5
}
fn default_cell_snr() -> f64 {
    6.0
}
fn default_cell_min_area() -> usize {
    4
}
fn default_cell_h_maxima() -> f64 {
    1.0
}

/// Parameters for microfluidic droplet sizing and optional cell encapsulation counting.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MicrofluidicDropletParams {
    #[serde(default = "default_droplet_px_um")]
    pub pixel_size_um: f64,
    #[serde(default)]
    pub dark_droplets: bool,
    #[serde(default)]
    pub manual_threshold: Option<f64>,
    #[serde(default = "default_true")]
    pub fill_holes: bool,
    #[serde(default = "default_true")]
    pub watershed_split: bool,
    #[serde(default = "default_droplet_h_maxima")]
    pub h_maxima_px: f64,
    #[serde(default = "default_droplet_min_area")]
    pub min_droplet_area_px: usize,
    #[serde(default = "default_droplet_min_circ")]
    pub min_circularity: f64,
    #[serde(default = "default_true")]
    pub exclude_border: bool,
    #[serde(default)]
    pub cell_manual_threshold: Option<f64>,
    #[serde(default = "default_cell_snr")]
    pub cell_snr_threshold: f64,
    #[serde(default = "default_cell_min_area")]
    pub cell_min_area_px: usize,
    #[serde(default = "default_true")]
    pub cell_watershed_split: bool,
    #[serde(default = "default_cell_h_maxima")]
    pub cell_h_maxima_px: f64,
}

impl Default for MicrofluidicDropletParams {
    fn default() -> Self {
        Self {
            pixel_size_um: default_droplet_px_um(),
            dark_droplets: false,
            manual_threshold: None,
            fill_holes: true,
            watershed_split: true,
            h_maxima_px: default_droplet_h_maxima(),
            min_droplet_area_px: default_droplet_min_area(),
            min_circularity: default_droplet_min_circ(),
            exclude_border: true,
            cell_manual_threshold: None,
            cell_snr_threshold: default_cell_snr(),
            cell_min_area_px: default_cell_min_area(),
            cell_watershed_split: true,
            cell_h_maxima_px: default_cell_h_maxima(),
        }
    }
}

/// Per-droplet diameter, spherical volume (`pL`), and optional encapsulated cell count.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DropletMetrics {
    pub droplet_id: u32,
    pub centroid_xy: [f64; 2],
    pub area_px: f64,
    pub area_um2: f64,
    pub equivalent_diameter_um: f64,
    pub volume_pl: f64,
    pub circularity: f64,
    pub cell_count: Option<usize>,
}

/// Optional cell-per-droplet encapsulation summary (0, 1, 2+ occupancy).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EncapsulationSummary {
    pub total_encapsulated_cells: usize,
    pub unassigned_cells: usize,
    pub empty_droplets: usize,
    pub single_cell_droplets: usize,
    pub multi_cell_droplets: usize,
    pub empty_pct: f64,
    pub single_cell_pct: f64,
    pub multi_cell_pct: f64,
    pub mean_cells_per_droplet: f64,
    /// Exact histogram where `histogram[k]` is the number of droplets containing exactly `k` cells.
    pub histogram: Vec<usize>,
}

/// Complete microfluidic droplet monodispersity & encapsulation report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MicrofluidicDropletReport {
    pub width: usize,
    pub height: usize,
    pub pixel_size_um: f64,
    pub threshold_used: f64,
    pub droplet_count: usize,
    pub mean_diameter_um: f64,
    pub std_diameter_um: f64,
    pub median_diameter_um: f64,
    pub diameter_cv_pct: f64,
    pub d10_um: f64,
    pub d50_um: f64,
    pub d90_um: f64,
    pub mean_volume_pl: f64,
    pub encapsulation: Option<EncapsulationSummary>,
    pub droplets: Vec<DropletMetrics>,
    pub labels: Vec<u32>,
    pub labels_sha256: String,
    pub report_sha256: String,
}

fn watershed_segment_binary(
    binary: &[bool],
    width: usize,
    height: usize,
    h_maxima_px: f64,
    split: bool,
) -> Vec<u32> {
    let n = width * height;
    if !binary.iter().any(|&b| b) {
        return vec![0u32; n];
    }
    if !split {
        return connected_components_2d(binary, width, height).0;
    }
    let edt = euclidean_distance_transform_2d(binary, width, height);
    let smooth_edt = separable_gaussian_blur(&edt, width, height, 0.8);
    let mut seeds = h_maxima_2d(&smooth_edt, width, height, h_maxima_px.max(0.1));
    for i in 0..n {
        if !binary[i] {
            seeds[i] = false;
        }
    }
    let (cc, cc_cnt) = connected_components_2d(binary, width, height);
    if cc_cnt > 0 {
        let k = cc_cnt as usize;
        let mut has_seed = vec![false; k + 1];
        let mut best_v = vec![f64::NEG_INFINITY; k + 1];
        let mut best_i = vec![0usize; k + 1];
        for i in 0..n {
            let cid = cc[i] as usize;
            if cid == 0 {
                continue;
            }
            if seeds[i] {
                has_seed[cid] = true;
            }
            if smooth_edt[i] > best_v[cid] {
                best_v[cid] = smooth_edt[i];
                best_i[cid] = i;
            }
        }
        for cid in 1..=k {
            if !has_seed[cid] && best_v[cid].is_finite() {
                seeds[best_i[cid]] = true;
            }
        }
    }
    let (seed_labels, _) = connected_components_2d(&seeds, width, height);
    let neg_edt: Vec<f64> = smooth_edt.iter().map(|&v| -v).collect();
    watershed_2d(&neg_edt, &seed_labels, binary, width, height)
}

fn marching_squares_perim_local(pixels: &[usize], width: usize) -> (f64, [usize; 4], [f64; 2]) {
    let mut x0 = usize::MAX;
    let mut y0 = usize::MAX;
    let mut x1 = 0usize;
    let mut y1 = 0usize;
    let mut sx = NeumaierSum::new();
    let mut sy = NeumaierSum::new();
    for &idx in pixels {
        let x = idx % width;
        let y = idx / width;
        if x < x0 {
            x0 = x;
        }
        if x > x1 {
            x1 = x;
        }
        if y < y0 {
            y0 = y;
        }
        if y > y1 {
            y1 = y;
        }
        sx.add(x as f64);
        sy.add(y as f64);
    }
    let area = pixels.len() as f64;
    let cx = sx.total() / area.max(1.0);
    let cy = sy.total() / area.max(1.0);

    let pw = (x1 - x0 + 1) + 2;
    let ph = (y1 - y0 + 1) + 2;
    let mut grid = vec![false; pw * ph];
    for &idx in pixels {
        let lx = (idx % width) - x0 + 1;
        let ly = (idx / width) - y0 + 1;
        grid[ly * pw + lx] = true;
    }
    let half_sqrt2 = 0.5 * SQRT_2;
    let mut perim = NeumaierSum::new();
    for y in 0..(ph - 1) {
        let r0 = y * pw;
        let r1 = r0 + pw;
        for x in 0..(pw - 1) {
            let code = u8::from(grid[r0 + x])
                | (u8::from(grid[r0 + x + 1]) << 1)
                | (u8::from(grid[r1 + x + 1]) << 2)
                | (u8::from(grid[r1 + x]) << 3);
            let seg = match code {
                0 | 15 => 0.0,
                1 | 2 | 4 | 8 | 7 | 11 | 13 | 14 => half_sqrt2,
                3 | 6 | 9 | 12 => 1.0,
                5 | 10 => SQRT_2,
                _ => 0.0,
            };
            if seg > 0.0 {
                perim.add(seg);
            }
        }
    }
    let kulpa_factor = PI / (8.0 * (SQRT_2 - 1.0));
    (perim.total() * kulpa_factor, [x0, y0, x1, y1], [cx, cy])
}

/// Segment microfluidic emulsion droplets to quantify equivalent diameter, CV%, spherical
/// volume (`pL`), and optional fluorescence cell-per-droplet encapsulation counts (`0, 1, 2+`).
pub fn analyze_microfluidic_droplets(
    droplet_image: &[f32],
    cell_channel: Option<&[f32]>,
    width: usize,
    height: usize,
    params: &MicrofluidicDropletParams,
) -> EngineResult<MicrofluidicDropletReport> {
    let n = validate_2d_dims(width, height, droplet_image.len())?;
    if !params.pixel_size_um.is_finite() || params.pixel_size_um <= 0.0 {
        return Err(EngineError::InvalidInput(
            "pixel_size_um must be finite and > 0".into(),
        ));
    }
    if let Some(cc) = cell_channel {
        if cc.len() != n {
            return Err(EngineError::DimensionMismatch {
                expected: format!("{width}x{height} ({n})"),
                actual: cc.len().to_string(),
            });
        }
    }

    let clean = sanitize_f32_plane(droplet_image);
    let min_v = clean.iter().copied().fold(f64::INFINITY, f64::min);
    let max_v = clean.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let thresh = match params.manual_threshold {
        Some(t) if t.is_finite() => t,
        Some(_) => {
            return Err(EngineError::InvalidInput(
                "manual_threshold must be finite".into(),
            ));
        }
        None => {
            if max_v - min_v <= 1e-12 {
                min_v
            } else {
                threshold_otsu(&clean)?
            }
        }
    };

    let mut binary: Vec<bool> = if max_v - min_v <= 1e-12 && params.manual_threshold.is_none() {
        vec![false; n]
    } else {
        clean
            .iter()
            .map(|&v| {
                if params.dark_droplets {
                    v < thresh
                } else {
                    v > thresh
                }
            })
            .collect()
    };
    if params.fill_holes && binary.iter().any(|&b| b) {
        binary = fill_binary_holes(&binary, width, height);
    }

    let raw_labels = watershed_segment_binary(
        &binary,
        width,
        height,
        params.h_maxima_px,
        params.watershed_split,
    );

    let mut regions: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    for (idx, &lbl) in raw_labels.iter().enumerate() {
        if lbl > 0 {
            regions.entry(lbl).or_default().push(idx);
        }
    }

    let um = params.pixel_size_um;
    let um2 = um * um;
    let min_area = params.min_droplet_area_px.max(1);
    let mut labels = vec![0u32; n];
    let mut droplets = Vec::new();
    let mut next_id = 0u32;

    for pixels in regions.into_values() {
        if pixels.len() < min_area {
            continue;
        }
        let (perim, [x0, y0, x1, y1], centroid) = marching_squares_perim_local(&pixels, width);
        if params.exclude_border && (x0 == 0 || y0 == 0 || x1 + 1 == width || y1 + 1 == height) {
            continue;
        }
        let area_px = pixels.len() as f64;
        let circ = if perim > 1e-9 {
            ((4.0 * PI * area_px) / (perim * perim)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        if circ < params.min_circularity {
            continue;
        }

        next_id += 1;
        for &idx in &pixels {
            labels[idx] = next_id;
        }
        let eq_d_um = 2.0 * det_sqrt(area_px / PI) * um;
        // Spherical volume in picoliters: (pi / 6) * d_um^3 * 1e-3 (1 pL = 1000 um^3)
        let vol_pl = (PI / 6.0) * eq_d_um * eq_d_um * eq_d_um * 1e-3;
        droplets.push(DropletMetrics {
            droplet_id: next_id,
            centroid_xy: centroid,
            area_px,
            area_um2: area_px * um2,
            equivalent_diameter_um: eq_d_um,
            volume_pl: vol_pl,
            circularity: circ,
            cell_count: None,
        });
    }

    // Optional fluorescence cell encapsulation counting
    let encapsulation = if let Some(cell_img) = cell_channel {
        let cell_clean = sanitize_f32_plane(cell_img);
        let c_med = median_f64(&cell_clean).unwrap_or(0.0);
        let c_mad = mad_sigma_f64(&cell_clean).unwrap_or(0.0);
        let c_max = cell_clean.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let cell_thresh = match params.cell_manual_threshold {
            Some(t) if t.is_finite() => t,
            _ => {
                if c_mad > 1e-9 {
                    c_med + params.cell_snr_threshold * c_mad
                } else if c_max > c_med + 1e-6 {
                    c_med + 0.5 * (c_max - c_med)
                } else {
                    c_max + 1.0
                }
            }
        };
        let cell_fg: Vec<bool> = cell_clean.iter().map(|&v| v > cell_thresh).collect();
        let cell_labels = watershed_segment_binary(
            &cell_fg,
            width,
            height,
            params.cell_h_maxima_px,
            params.cell_watershed_split,
        );
        let mut cell_regions: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
        for (idx, &cl) in cell_labels.iter().enumerate() {
            if cl > 0 {
                cell_regions.entry(cl).or_default().push(idx);
            }
        }

        let mut counts_per_droplet = vec![0usize; droplets.len() + 1];
        let mut total_encap = 0usize;
        let mut unassigned = 0usize;
        let c_min_area = params.cell_min_area_px.max(1);

        for cpixels in cell_regions.into_values() {
            if cpixels.len() < c_min_area {
                continue;
            }
            // Assign cell to droplet enclosing its centroid (fallback: majority pixel overlap)
            let mut sx = 0.0;
            let mut sy = 0.0;
            for &idx in &cpixels {
                sx += (idx % width) as f64;
                sy += (idx / width) as f64;
            }
            let cx = (det_floor(sx / (cpixels.len() as f64) + 0.5) as usize).min(width - 1);
            let cy = (det_floor(sy / (cpixels.len() as f64) + 0.5) as usize).min(height - 1);
            let mut owner = labels[cy * width + cx];
            if owner == 0 {
                let mut votes = BTreeMap::<u32, usize>::new();
                for &idx in &cpixels {
                    let dl = labels[idx];
                    if dl > 0 {
                        *votes.entry(dl).or_insert(0) += 1;
                    }
                }
                if let Some((&best_dl, _)) = votes.iter().max_by_key(|&(_, &c)| c) {
                    owner = best_dl;
                }
            }
            if owner > 0 && (owner as usize) <= droplets.len() {
                counts_per_droplet[owner as usize] += 1;
                total_encap += 1;
            } else {
                unassigned += 1;
            }
        }

        let mut max_c = 0usize;
        let mut empty = 0usize;
        let mut single = 0usize;
        let mut multi = 0usize;
        for d in &mut droplets {
            let cnt = counts_per_droplet[d.droplet_id as usize];
            d.cell_count = Some(cnt);
            if cnt > max_c {
                max_c = cnt;
            }
            match cnt {
                0 => empty += 1,
                1 => single += 1,
                _ => multi += 1,
            }
        }
        let mut histogram = vec![0usize; max_c.max(2) + 1];
        for d in &droplets {
            let cnt = d.cell_count.unwrap_or(0);
            histogram[cnt] += 1;
        }
        let nd = droplets.len();
        let inv_nd = if nd > 0 { 1.0 / (nd as f64) } else { 0.0 };
        Some(EncapsulationSummary {
            total_encapsulated_cells: total_encap,
            unassigned_cells: unassigned,
            empty_droplets: empty,
            single_cell_droplets: single,
            multi_cell_droplets: multi,
            empty_pct: 100.0 * (empty as f64) * inv_nd,
            single_cell_pct: 100.0 * (single as f64) * inv_nd,
            multi_cell_pct: 100.0 * (multi as f64) * inv_nd,
            mean_cells_per_droplet: (total_encap as f64) * inv_nd,
            histogram,
        })
    } else {
        None
    };

    let diams: Vec<f64> = droplets.iter().map(|d| d.equivalent_diameter_um).collect();
    let (mean_diameter_um, std_diameter_um) = mean_std_f64(&diams).unwrap_or((0.0, 0.0));
    let median_diameter_um = median_f64(&diams).unwrap_or(0.0);
    let diameter_cv_pct = if mean_diameter_um > 1e-12 {
        100.0 * std_diameter_um / mean_diameter_um
    } else {
        0.0
    };
    let d10_um = percentile_f64(&diams, 10.0).unwrap_or(0.0);
    let d50_um = percentile_f64(&diams, 50.0).unwrap_or(0.0);
    let d90_um = percentile_f64(&diams, 90.0).unwrap_or(0.0);
    let mean_volume_pl = if !droplets.is_empty() {
        droplets.iter().map(|d| d.volume_pl).sum::<f64>() / (droplets.len() as f64)
    } else {
        0.0
    };

    let labels_sha256 = hash_u32_le(&labels);
    let mut db = DigestBuilder::new();
    db.push_usize(width);
    db.push_usize(height);
    db.push_usize(droplets.len());
    db.push_f64(mean_diameter_um);
    db.push_f64(diameter_cv_pct);
    for d in &droplets {
        db.push_u32(d.droplet_id);
        db.push_f64(d.equivalent_diameter_um);
        db.push_usize(d.cell_count.unwrap_or(usize::MAX));
    }
    let report_sha256 = db.finish();

    Ok(MicrofluidicDropletReport {
        width,
        height,
        pixel_size_um: um,
        threshold_used: thresh,
        droplet_count: droplets.len(),
        mean_diameter_um,
        std_diameter_um,
        median_diameter_um,
        diameter_cv_pct,
        d10_um,
        d50_um,
        d90_um,
        mean_volume_pl,
        encapsulation,
        droplets,
        labels,
        labels_sha256,
        report_sha256,
    })
}

// ---------------------------------------------------------------------------
// 8. Sessile-Drop Contact Angle Goniometry (Acute & Obtuse Drops)
// ---------------------------------------------------------------------------

fn default_substrate_coverage() -> f64 {
    0.80
}

/// Parameters for sessile-drop baseline detection and contact angle measurement.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContactAngleParams {
    /// `true` for standard dark shadowgraphy drop on bright backlight; `false` for bright silhouette.
    #[serde(default = "default_true")]
    pub dark_drop: bool,
    #[serde(default)]
    pub manual_threshold: Option<f64>,
    /// Optional explicit horizontal baseline row `y_base` (`None` = auto-detected).
    #[serde(default)]
    pub manual_baseline_y: Option<f64>,
    /// Row foreground coverage fraction (`0.5..=0.99`) identifying a solid horizontal substrate bar.
    #[serde(default = "default_substrate_coverage")]
    pub substrate_row_coverage: f64,
}

impl Default for ContactAngleParams {
    fn default() -> Self {
        Self {
            dark_drop: true,
            manual_threshold: None,
            manual_baseline_y: None,
            substrate_row_coverage: default_substrate_coverage(),
        }
    }
}

/// Complete sessile-drop contact angle goniometry report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContactAngleReport {
    pub width: usize,
    pub height: usize,
    pub threshold_used: f64,
    pub baseline_y_px: f64,
    pub substrate_detected: bool,
    pub left_contact_angle_deg: f64,
    pub right_contact_angle_deg: f64,
    pub mean_contact_angle_deg: f64,
    pub circle_center_xy: [f64; 2],
    pub circle_radius_px: f64,
    pub contact_left_x_px: f64,
    pub contact_right_x_px: f64,
    pub contact_width_px: f64,
    pub drop_height_px: f64,
    pub drop_volume_px3: f64,
    pub contour_point_count: usize,
    pub fit_rmse_px: f64,
    pub report_sha256: String,
}

/// 3-point circumcircle fallback initializer when centered Kasa algebraic matrix is ill-conditioned
/// (e.g., very shallow low-curvature hydrophilic arcs).
fn init_circle_3pt(points: &[(f64, f64)]) -> Option<(f64, f64, f64)> {
    let n = points.len();
    if n < 3 {
        return None;
    }
    let mut left_pt = points[0];
    let mut right_pt = points[0];
    let mut top_pt = points[0];
    for &p in points {
        if p.0 < left_pt.0 {
            left_pt = p;
        }
        if p.0 > right_pt.0 {
            right_pt = p;
        }
        if p.1 < top_pt.1 {
            top_pt = p;
        }
    }
    let (x1, y1) = left_pt;
    let (x2, y2) = top_pt;
    let (x3, y3) = right_pt;
    let d = 2.0 * (x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2));
    if !d.is_finite() || det_fabs(d) < 1e-9 {
        return None;
    }
    let s1 = x1 * x1 + y1 * y1;
    let s2 = x2 * x2 + y2 * y2;
    let s3 = x3 * x3 + y3 * y3;
    let cx = (s1 * (y2 - y3) + s2 * (y3 - y1) + s3 * (y1 - y2)) / d;
    let cy = (s1 * (x3 - x2) + s2 * (x1 - x3) + s3 * (x2 - x1)) / d;
    let r = det_hypot(x1 - cx, y1 - cy);
    if cx.is_finite() && cy.is_finite() && r.is_finite() && r > 1.0 {
        Some((cx, cy, r))
    } else {
        None
    }
}

/// Taubin algebraic circle fit initializer (unbiased on short low-curvature hydrophilic arcs).
fn init_circle_taubin(points: &[(f64, f64)]) -> Option<(f64, f64, f64)> {
    let n = points.len();
    if n < 5 {
        return None;
    }
    let mut mx = NeumaierSum::new();
    let mut my = NeumaierSum::new();
    for &(x, y) in points {
        mx.add(x);
        my.add(y);
    }
    let xbar = mx.total() / (n as f64);
    let ybar = my.total() / (n as f64);
    let nf = n as f64;
    let (mut mxx, mut myy, mut mxy, mut mxz, mut myz, mut mzz) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    for &(x, y) in points {
        let xi = x - xbar;
        let yi = y - ybar;
        let zi = xi * xi + yi * yi;
        mxy += xi * yi;
        mxx += xi * xi;
        myy += yi * yi;
        mxz += xi * zi;
        myz += yi * zi;
        mzz += zi * zi;
    }
    mxx /= nf;
    myy /= nf;
    mxy /= nf;
    mxz /= nf;
    myz /= nf;
    mzz /= nf;
    let mz = mxx + myy;
    let cov_xy = mxx * myy - mxy * mxy;
    let var_z = mzz - mz * mz;
    let a3 = 4.0 * mz;
    let a2 = -3.0 * mz * mz - mzz;
    let a1 = var_z * mz + 4.0 * cov_xy * mz - mxz * mxz - myz * myz;
    let a0 = mxz * (mxz * myy - myz * mxy) + myz * (myz * mxx - mxz * mxy) - var_z * cov_xy;
    let a22 = a2 + a2;
    let a33 = a3 + a3 + a3;
    let mut x = 0.0_f64;
    let mut y = a0;
    for _ in 0..20 {
        let dy = a1 + x * (a22 + a33 * x);
        if det_fabs(dy) < 1e-18 {
            break;
        }
        let xnew = x - y / dy;
        if !xnew.is_finite() || det_fabs(xnew - x) < 1e-12 {
            x = xnew;
            break;
        }
        let ynew = a0 + xnew * (a1 + xnew * (a2 + xnew * a3));
        if det_fabs(ynew) >= det_fabs(y) {
            break;
        }
        x = xnew;
        y = ynew;
    }
    let det = x * x - x * mz + cov_xy;
    if !det.is_finite() || det_fabs(det) < 1e-12 {
        return None;
    }
    let xcenter = (mxz * (myy - x) - myz * mxy) / (2.0 * det);
    let ycenter = (myz * (mxx - x) - mxz * mxy) / (2.0 * det);
    let r2 = xcenter * xcenter + ycenter * ycenter + mz;
    if !xcenter.is_finite() || !ycenter.is_finite() || !r2.is_finite() || r2 <= 1.0 {
        return None;
    }
    Some((xbar + xcenter, ybar + ycenter, det_sqrt(r2)))
}

/// Core geometric circle fit via Kasa/Taubin/3-point initialization + damped LM refinement.
fn fit_circle_geometric_once(points: &[(f64, f64)]) -> Option<(f64, f64, f64, f64)> {
    let n = points.len();
    if n < 5 {
        return None;
    }
    let mut mx = NeumaierSum::new();
    let mut my = NeumaierSum::new();
    for &(x, y) in points {
        mx.add(x);
        my.add(y);
    }
    let xbar = mx.total() / (n as f64);
    let ybar = my.total() / (n as f64);

    // Centered Kasa algebraic circle fit, with Taubin and 3-point circumcircle fallback
    let mut suu = NeumaierSum::new();
    let mut suv = NeumaierSum::new();
    let mut svv = NeumaierSum::new();
    let mut su = NeumaierSum::new();
    let mut sv = NeumaierSum::new();
    let mut suz = NeumaierSum::new();
    let mut svz = NeumaierSum::new();
    let mut sz = NeumaierSum::new();
    for &(x, y) in points {
        let u = x - xbar;
        let v = y - ybar;
        let z = u * u + v * v;
        suu.add(u * u);
        suv.add(u * v);
        svv.add(v * v);
        su.add(u);
        sv.add(v);
        suz.add(u * z);
        svz.add(v * z);
        sz.add(z);
    }
    let a = [
        suu.total(),
        suv.total(),
        su.total(),
        suv.total(),
        svv.total(),
        sv.total(),
        su.total(),
        sv.total(),
        n as f64,
    ];
    let b = [-suz.total(), -svz.total(), -sz.total()];
    let (mut cx, mut cy, mut rad) = if let Some(sol) = solve_linear_system(&a, &b, 3) {
        let uc = -0.5 * sol[0];
        let vc = -0.5 * sol[1];
        let r2 = uc * uc + vc * vc - sol[2];
        if r2.is_finite() && r2 > 1e-6 {
            (xbar + uc, ybar + vc, det_sqrt(r2))
        } else {
            init_circle_taubin(points).or_else(|| init_circle_3pt(points))?
        }
    } else {
        init_circle_taubin(points).or_else(|| init_circle_3pt(points))?
    };

    let eval_cost = |cx_v: f64, cy_v: f64, r_v: f64| -> f64 {
        let mut s = NeumaierSum::new();
        for &(x, y) in points {
            let e = det_hypot(x - cx_v, y - cy_v) - r_v;
            s.add(e * e);
        }
        s.total()
    };

    // Damped Levenberg-Marquardt geometric circle refinement
    let mut cost = eval_cost(cx, cy, rad);
    let mut lambda = 1e-4_f64;

    for _ in 0..30 {
        let mut jtj = [0.0_f64; 9];
        let mut jte = [0.0_f64; 3];
        for &(x, y) in points {
            let dx = x - cx;
            let dy = y - cy;
            let ri = det_hypot(dx, dy).max(1e-9);
            let e = ri - rad;
            let j0 = -dx / ri;
            let j1 = -dy / ri;
            let j2 = -1.0;
            let j = [j0, j1, j2];
            for r in 0..3 {
                jte[r] += j[r] * e;
                for c in 0..3 {
                    jtj[r * 3 + c] += j[r] * j[c];
                }
            }
        }
        let mut mat = jtj;
        for d in 0..3 {
            mat[d * 3 + d] += lambda * mat[d * 3 + d].max(1e-6);
        }
        let rhs = [-jte[0], -jte[1], -jte[2]];
        let Some(step) = solve_linear_system(&mat, &rhs, 3) else {
            lambda *= 10.0;
            continue;
        };
        let ncx = cx + step[0];
        let ncy = cy + step[1];
        let nrad = rad + step[2];
        if !ncx.is_finite() || !ncy.is_finite() || !nrad.is_finite() || nrad <= 1.0 {
            lambda *= 10.0;
            continue;
        }
        let ncost = eval_cost(ncx, ncy, nrad);
        if ncost < cost {
            let delta = det_hypot(step[0], step[1]) + det_fabs(step[2]);
            cx = ncx;
            cy = ncy;
            rad = nrad;
            cost = ncost;
            lambda = (lambda * 0.3).max(1e-10);
            if delta < 1e-7 {
                break;
            }
        } else {
            lambda = (lambda * 5.0).min(1e8);
        }
    }

    let rmse = det_sqrt((cost / (n as f64)).max(0.0));
    Some((cx, cy, rad, rmse))
}

/// Fit a geometric circle `(cx, cy, r, rmse)` to 2D points via centered Kasa/Taubin initialization
/// followed by damped Levenberg-Marquardt radial residual minimization and outlier-trimmed refit
/// when initial RMSE indicates contour contamination (> 2.0 px).
fn fit_circle_geometric(points: &[(f64, f64)]) -> Option<(f64, f64, f64, f64)> {
    let first = fit_circle_geometric_once(points)?;
    let (cx, cy, rad, rmse) = first;
    // Keep clean sub-pixel fits bit-identical (zero perturbation for rmse <= 2.0 px)
    if rmse <= 2.0 || points.len() < 16 {
        return Some(first);
    }
    let abs_res: Vec<f64> = points
        .iter()
        .map(|&(x, y)| det_fabs(det_hypot(x - cx, y - cy) - rad))
        .collect();
    let med_res = median_f64(&abs_res).unwrap_or(rmse);
    let cut = (2.5 * med_res).max(2.0);
    let inliers: Vec<(f64, f64)> = points
        .iter()
        .zip(abs_res.iter())
        .filter(|(_, &e)| e <= cut)
        .map(|(&p, _)| p)
        .collect();
    if inliers.len() * 2 >= points.len() && inliers.len() >= 8 {
        if let Some(refined) = fit_circle_geometric_once(&inliers) {
            if refined.3 < rmse {
                return Some(refined);
            }
        }
    }
    Some(first)
}

/// Spherical-cap fallback `(cx, cy, r, rmse)` in baseline-aligned `(u, v)` coordinates
/// (where `v = 0` is the baseline and `v > 0` points into the drop) when geometric circle
/// fitting fails or produces an upside-down circle (`v_c >= v_max`).
fn spherical_cap_fallback_uv(points_uv: &[(f64, f64)]) -> Option<(f64, f64, f64, f64)> {
    if points_uv.len() < 3 {
        return None;
    }
    let mut u_min = f64::INFINITY;
    let mut u_max = f64::NEG_INFINITY;
    let mut v_max = 0.0_f64;
    for &(u, v) in points_uv {
        if u < u_min {
            u_min = u;
        }
        if u > u_max {
            u_max = u;
        }
        if v > v_max {
            v_max = v;
        }
    }
    if v_max <= 1.0 || (u_max - u_min) <= 2.0 {
        return None;
    }
    // Find contact width near baseline (lowest 15% of drop height) vs widest horizontal equator
    let low_band = (0.15 * v_max).max(3.0);
    let mut base_u_min = f64::INFINITY;
    let mut base_u_max = f64::NEG_INFINITY;
    for &(u, v) in points_uv {
        if v <= low_band {
            base_u_min = base_u_min.min(u);
            base_u_max = base_u_max.max(u);
        }
    }
    let w_max = u_max - u_min;
    let w_base = if base_u_max > base_u_min {
        base_u_max - base_u_min
    } else {
        w_max
    };
    let u_c = 0.5 * (u_min + u_max);
    // Determine acute (widest at base) vs obtuse (widest strictly above base)
    let (r, v_c) = if w_max > w_base + 4.0 && v_max > 0.5 * w_max {
        // Obtuse drop: equator diameter == 2R, apex height H == v_c + R => v_c == H - R > 0
        let rad = (0.5 * w_max).max(1.5);
        (rad, v_max - rad)
    } else {
        // Acute or near-90 spherical cap: R = (H^2 + (W/2)^2) / (2H), v_c = H - R
        let half_w = 0.5 * w_base.max(2.0);
        let rad = ((v_max * v_max + half_w * half_w) / (2.0 * v_max)).max(1.5);
        (rad, v_max - rad)
    };
    let mut cost = NeumaierSum::new();
    for &(u, v) in points_uv {
        let e = det_hypot(u - u_c, v - v_c) - r;
        cost.add(e * e);
    }
    let rmse = det_sqrt((cost.total() / (points_uv.len() as f64)).max(0.0));
    Some((u_c, v_c, r, rmse))
}

/// Detect the sessile-drop substrate baseline and fit the sub-pixel drop contour to compute
/// left, right, and mean contact angles (`deg`) across both acute (`< 90°`) and obtuse (`> 90°`) drops.
pub fn analyze_contact_angle(
    image: &[f32],
    width: usize,
    height: usize,
    params: &ContactAngleParams,
) -> EngineResult<ContactAngleReport> {
    let n = validate_2d_dims(width, height, image.len())?;
    if width < 12 || height < 12 {
        return Err(EngineError::InvalidInput(format!(
            "contact angle requires at least 12x12 image (got {width}x{height})"
        )));
    }
    let clean = sanitize_f32_plane(image);
    let min_v = clean.iter().copied().fold(f64::INFINITY, f64::min);
    let max_v = clean.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if max_v - min_v <= 1e-12 && params.manual_threshold.is_none() {
        return Err(EngineError::EmptyData(
            "contact angle image has zero contrast".into(),
        ));
    }

    let thresh = match params.manual_threshold {
        Some(t) if t.is_finite() => t,
        Some(_) => {
            return Err(EngineError::InvalidInput(
                "manual_threshold must be finite".into(),
            ));
        }
        None => threshold_otsu(&clean)?,
    };

    let mut fg: Vec<bool> = clean
        .iter()
        .map(|&v| {
            if params.dark_drop {
                v < thresh
            } else {
                v > thresh
            }
        })
        .collect();

    // Auto-detect dark-background / bright-drop polarity (e.g., dark-field or fluorescence shadowgraphy)
    // when top border rows are overwhelmingly marked as foreground under dark_drop=true.
    if params.manual_threshold.is_none() && params.manual_baseline_y.is_none() && params.dark_drop {
        let top_rows = (height / 10).clamp(3, 24).min(height);
        let top_fg = fg[0..top_rows * width].iter().filter(|&&b| b).count();
        if (top_fg as f64) / ((top_rows * width) as f64) >= 0.80 {
            for b in &mut fg {
                *b = !*b;
            }
        }
    }

    // Step 1: Detect solid horizontal (or slightly tilted) substrate baseline, or drop bottom baseline
    let cov_thresh = params.substrate_row_coverage.clamp(0.5, 0.99);
    let mut detected_sub_row: Option<usize> = None;
    for y in 2..height {
        let row_start = y * width;
        let row_fg = fg[row_start..row_start + width]
            .iter()
            .filter(|&&b| b)
            .count();
        if (row_fg as f64) / (width as f64) >= cov_thresh {
            detected_sub_row = Some(y);
            break;
        }
    }

    // Baseline line model: y_base(x) = base_slope * (x - base_x_ref) + base_y_ref
    let base_x_ref = 0.5 * (width as f64);
    let mut base_slope = 0.0_f64;

    let (mut baseline_y_px, substrate_detected, drop_max_y) = if let Some(mb) =
        params.manual_baseline_y
    {
        if !mb.is_finite() || mb <= 1.0 || mb >= (height as f64) {
            return Err(EngineError::InvalidInput(
                "manual_baseline_y out of image bounds".into(),
            ));
        }
        (
            mb,
            detected_sub_row.is_some(),
            (det_floor(mb) as usize).min(height - 1),
        )
    } else if let Some(y_sub) = detected_sub_row {
        // Sub-pixel baseline interpolation along non-drop left/right substrate columns
        let mut sub_ys = Vec::new();
        for x in 0..width {
            if !fg[(y_sub - 1) * width + x] && fg[y_sub * width + x] {
                let v0 = clean[(y_sub - 1) * width + x];
                let v1 = clean[y_sub * width + x];
                let frac = if det_fabs(v1 - v0) > 1e-12 {
                    ((thresh - v0) / (v1 - v0)).clamp(0.0, 1.0)
                } else {
                    0.5
                };
                sub_ys.push(((y_sub - 1) as f64) + frac);
            }
        }
        let yb_level = median_f64(&sub_ys).unwrap_or((y_sub as f64) - 0.5);

        // Check left vs right image flanks for a tilted substrate (|tilt| <= ~10 deg)
        let flank_w = (width / 6).clamp(8, 120).min(width / 3);
        let search_up = (height / 8).clamp(8, 64);
        let search_dn = (height / 12).clamp(6, 48);
        let y_lo = y_sub.saturating_sub(search_up).max(2);
        let y_hi = (y_sub + search_dn).min(height - 1);

        let mut col_edges: Vec<(f64, f64)> = Vec::with_capacity(width);
        let mut left_ys = Vec::new();
        let mut right_ys = Vec::new();
        for x in 0..width {
            // Find the lowest sky->substrate transition in [y_lo..=y_hi]
            let mut found_y: Option<f64> = None;
            for y in (y_lo..=y_hi).rev() {
                if fg[y * width + x] && !fg[(y - 1) * width + x] {
                    let v0 = clean[(y - 1) * width + x];
                    let v1 = clean[y * width + x];
                    let frac = if det_fabs(v1 - v0) > 1e-12 {
                        ((thresh - v0) / (v1 - v0)).clamp(0.0, 1.0)
                    } else {
                        0.5
                    };
                    found_y = Some(((y - 1) as f64) + frac);
                    break;
                }
            }
            if let Some(ye) = found_y {
                col_edges.push((x as f64, ye));
                if x < flank_w {
                    left_ys.push(ye);
                } else if x >= width - flank_w {
                    right_ys.push(ye);
                }
            }
        }

        let mut yb_final = yb_level;
        let mut max_y_final = y_sub.saturating_sub(1);
        if left_ys.len() >= 4 && right_ys.len() >= 4 {
            if let (Some(yl), Some(yr)) = (median_f64(&left_ys), median_f64(&right_ys)) {
                if det_fabs(yr - yl) >= 1.5 {
                    let xl = 0.5 * (flank_w as f64);
                    let xr = (width as f64) - 0.5 * (flank_w as f64);
                    let init_slope = (yr - yl) / (xr - xl).max(1.0);
                    let init_y_ref = yl + init_slope * (base_x_ref - xl);
                    // Refine tilted baseline via least-squares over all non-drop flank inliers
                    let mut sx = NeumaierSum::new();
                    let mut sy = NeumaierSum::new();
                    let mut sxx = NeumaierSum::new();
                    let mut sxy = NeumaierSum::new();
                    let mut cnt = 0usize;
                    for &(ex, ey) in &col_edges {
                        let pred = init_y_ref + init_slope * (ex - base_x_ref);
                        if det_fabs(ey - pred) <= 3.0 {
                            let dx = ex - base_x_ref;
                            sx.add(dx);
                            sy.add(ey);
                            sxx.add(dx * dx);
                            sxy.add(dx * ey);
                            cnt += 1;
                        }
                    }
                    if cnt >= 12 {
                        let nf = cnt as f64;
                        let denom = nf * sxx.total() - sx.total() * sx.total();
                        if det_fabs(denom) > 1e-9 {
                            let slope = (nf * sxy.total() - sx.total() * sy.total()) / denom;
                            let y_ref = (sy.total() - slope * sx.total()) / nf;
                            if slope.is_finite() && y_ref.is_finite() && det_fabs(slope) <= 0.20 {
                                base_slope = slope;
                                yb_final = y_ref;
                                let max_base_y = (y_ref + det_fabs(slope) * (0.5 * (width as f64)))
                                    .min((height - 1) as f64);
                                max_y_final = (det_floor(max_base_y) as usize).min(height - 1);
                            }
                        }
                    }
                }
            }
        }
        (yb_final, true, max_y_final)
    } else {
        // No solid substrate bar: baseline is the flat bottom edge of the largest drop component
        let (cc, cc_cnt) = connected_components_2d(&fg, width, height);
        if cc_cnt == 0 {
            return Err(EngineError::EmptyData("no drop foreground detected".into()));
        }
        let mut counts = vec![0usize; (cc_cnt as usize) + 1];
        let mut max_ys = vec![0usize; (cc_cnt as usize) + 1];
        for (idx, &c_raw) in cc.iter().enumerate() {
            let c = c_raw as usize;
            if c > 0 {
                counts[c] += 1;
                let y = idx / width;
                if y > max_ys[c] {
                    max_ys[c] = y;
                }
            }
        }
        let best_c = (1..=(cc_cnt as usize))
            .max_by_key(|&c| counts[c])
            .unwrap_or(1);
        let y_bot = max_ys[best_c];
        let yb = if y_bot + 1 < height {
            let mut bot_ys = Vec::new();
            for x in 0..width {
                if cc[y_bot * width + x] as usize == best_c && !fg[(y_bot + 1) * width + x] {
                    let v0 = clean[y_bot * width + x];
                    let v1 = clean[(y_bot + 1) * width + x];
                    let frac = if det_fabs(v1 - v0) > 1e-12 {
                        ((thresh - v0) / (v1 - v0)).clamp(0.0, 1.0)
                    } else {
                        0.5
                    };
                    bot_ys.push((y_bot as f64) + frac);
                }
            }
            median_f64(&bot_ys).unwrap_or((y_bot as f64) + 0.5)
        } else {
            (y_bot as f64) + 0.5
        };
        (yb, false, y_bot)
    };

    let y_base_at = |x: f64| -> f64 { baseline_y_px + base_slope * (x - base_x_ref) };
    let is_tilted = det_fabs(base_slope) > 1e-9;

    // Step 2: Isolate largest drop component strictly above baseline (preferring components touching substrate)
    let mut above_fg = vec![false; n];
    for y in 0..=drop_max_y {
        let row = y * width;
        let yf = y as f64;
        for x in 0..width {
            if fg[row + x] && (!is_tilted || yf < y_base_at(x as f64) - 1.5) {
                above_fg[row + x] = true;
            }
        }
    }
    let (drop_cc, drop_cc_cnt) = connected_components_2d(&above_fg, width, height);
    if drop_cc_cnt == 0 {
        return Err(EngineError::EmptyData(
            "no sessile drop found above detected baseline".into(),
        ));
    }
    let mut d_counts = vec![0usize; (drop_cc_cnt as usize) + 1];
    let mut touches_sub = vec![false; (drop_cc_cnt as usize) + 1];
    for (idx, &c_raw) in drop_cc.iter().enumerate() {
        let c = c_raw as usize;
        if c > 0 {
            d_counts[c] += 1;
            if substrate_detected {
                let y = idx / width;
                let x = idx % width;
                if (y as f64) >= y_base_at(x as f64) - 4.0 {
                    touches_sub[c] = true;
                }
            }
        }
    }
    let drop_cid = if substrate_detected && touches_sub.iter().any(|&t| t) {
        (1..=(drop_cc_cnt as usize))
            .filter(|&c| touches_sub[c])
            .max_by_key(|&c| d_counts[c])
            .unwrap_or(1) as u32
    } else {
        (1..=(drop_cc_cnt as usize))
            .max_by_key(|&c| d_counts[c])
            .unwrap_or(1) as u32
    };

    // Detect and exclude a vertical dispensing needle entering from top border (y = 0)
    let mut needle_y_cut: Option<usize> = None;
    let mut needle_x_range: Option<(usize, usize)> = None;
    {
        let row_span = |y: usize| -> Option<(usize, usize)> {
            let row = y * width;
            let mut xl = None;
            let mut xr = None;
            for x in 0..width {
                if drop_cc[row + x] == drop_cid {
                    if xl.is_none() {
                        xl = Some(x);
                    }
                    xr = Some(x);
                }
            }
            xl.zip(xr)
        };
        if let Some((xl0, xr0)) = row_span(0) {
            let w0 = xr0.saturating_sub(xl0);
            let probe_h = (height / 12).clamp(6, 16).min(drop_max_y);
            if w0 >= 3 && (w0 as f64) <= 0.35 * (width as f64) && probe_h >= 6 {
                let mut is_shaft = true;
                for y in 1..probe_h {
                    match row_span(y) {
                        Some((xl, xr))
                            if xr.saturating_sub(xl) <= w0 + 6
                                && xl.abs_diff(xl0) <= 6
                                && xr.abs_diff(xr0) <= 6 => {}
                        _ => {
                            is_shaft = false;
                            break;
                        }
                    }
                }
                if is_shaft {
                    let mut y_end = probe_h - 1;
                    for y in probe_h..=drop_max_y {
                        match row_span(y) {
                            Some((xl, xr))
                                if xr.saturating_sub(xl) <= w0 + 8
                                    && xl + 6 >= xl0
                                    && xr <= xr0 + 6 =>
                            {
                                y_end = y;
                            }
                            _ => break,
                        }
                    }
                    if y_end + 6 < drop_max_y {
                        needle_y_cut = Some(y_end + 3);
                        needle_x_range = Some((xl0.saturating_sub(4), (xr0 + 4).min(width - 1)));
                    }
                }
            }
        }
    }

    // Step 3: Dense sub-pixel contour extraction (row left/right edges + column top edges)
    let mut contour_pts: Vec<(f64, f64)> = Vec::new();
    let row_start_y = needle_y_cut.map(|yc| yc.max(1)).unwrap_or(1);
    let row_end = drop_max_y.saturating_sub(if substrate_detected && !is_tilted {
        1
    } else {
        0
    });

    // 3a. Horizontal left & right edges per row
    for y in row_start_y..=row_end {
        let row = y * width;
        let mut x_left: Option<usize> = None;
        let mut x_right: Option<usize> = None;
        for x in 1..(width - 1) {
            if drop_cc[row + x] == drop_cid {
                if x_left.is_none() {
                    x_left = Some(x);
                }
                x_right = Some(x);
            }
        }
        if let (Some(xl), Some(xr)) = (x_left, x_right) {
            if xr > xl {
                // Sub-pixel left edge between (xl - 1) and xl
                let vl0 = clean[row + xl - 1];
                let vl1 = clean[row + xl];
                let fl = if det_fabs(vl1 - vl0) > 1e-12 {
                    ((thresh - vl0) / (vl1 - vl0)).clamp(0.0, 1.0)
                } else {
                    0.5
                };
                let px_l = ((xl - 1) as f64) + fl;
                if !is_tilted || (y as f64) < y_base_at(px_l) - 2.0 {
                    contour_pts.push((px_l, y as f64));
                }

                // Sub-pixel right edge between xr and (xr + 1)
                let vr0 = clean[row + xr];
                let vr1 = clean[row + xr + 1];
                let fr = if det_fabs(vr1 - vr0) > 1e-12 {
                    ((thresh - vr0) / (vr1 - vr0)).clamp(0.0, 1.0)
                } else {
                    0.5
                };
                let px_r = (xr as f64) + fr;
                if !is_tilted || (y as f64) < y_base_at(px_r) - 2.0 {
                    contour_pts.push((px_r, y as f64));
                }
            }
        }
    }

    // 3b. Vertical top edge per column (critical for shallow acute drops!)
    for x in 1..(width - 1) {
        if let Some((nxl, nxr)) = needle_x_range {
            if x >= nxl && x <= nxr {
                continue;
            }
        }
        for y in row_start_y..=row_end {
            if drop_cc[y * width + x] == drop_cid {
                if drop_cc[(y - 1) * width + x] != drop_cid {
                    let v0 = clean[(y - 1) * width + x];
                    let v1 = clean[y * width + x];
                    let ft = if det_fabs(v1 - v0) > 1e-12 {
                        ((thresh - v0) / (v1 - v0)).clamp(0.0, 1.0)
                    } else {
                        0.5
                    };
                    let py = ((y - 1) as f64) + ft;
                    if !is_tilted || py < y_base_at(x as f64) - 2.0 {
                        contour_pts.push((x as f64, py));
                    }
                }
                break;
            }
        }
    }

    if contour_pts.len() < 5 {
        return Err(EngineError::NumericalError(
            "failed to fit circle to sessile-drop contour".into(),
        ));
    }

    // Step 4: Global geometric circle fit -> exact contact angle across (0 deg, 180 deg).
    // When substrate is tilted, evaluate in baseline-aligned (u, v) coordinates where v=0 is the
    // substrate line and v>0 points upward into the drop; when level (base_slope == 0), evaluate
    // directly in image (x, y) coordinates to preserve exact 0-bit parity on level fixtures.
    let base_y_ref = baseline_y_px;
    let cos_a = 1.0 / det_hypot(1.0, base_slope);
    let sin_a = base_slope * cos_a;
    let to_uv = |(x, y): (f64, f64)| -> (f64, f64) {
        let dx = x - base_x_ref;
        let dy = y - base_y_ref;
        let u = dx * cos_a + dy * sin_a;
        let v = dx * sin_a - dy * cos_a;
        (u, v)
    };
    let uv_to_xy = |(u, v): (f64, f64)| -> (f64, f64) {
        let dx = u * cos_a + v * sin_a;
        let dy = u * sin_a - v * cos_a;
        (base_x_ref + dx, base_y_ref + dy)
    };

    let contour_uv: Vec<(f64, f64)> = contour_pts.iter().copied().map(to_uv).collect();
    let v_max = contour_uv.iter().map(|&(_, v)| v).fold(0.0_f64, f64::max);

    let (cx, cy, radius_px, fit_rmse_px, uc_center, vc_center) = if !is_tilted {
        let y_apex = baseline_y_px - v_max;
        match fit_circle_geometric(&contour_pts) {
            Some((fx, fy, fr, ferr))
                if fy > y_apex + 0.1 * v_max.max(1.0)
                    && fr <= 50.0 * (width as f64)
                    && ferr <= (0.45 * v_max).max(6.0) =>
            {
                (fx, fy, fr, ferr, fx - base_x_ref, baseline_y_px - fy)
            }
            _ => {
                let (fu, fv, fr, ferr) =
                    spherical_cap_fallback_uv(&contour_uv).ok_or_else(|| {
                        EngineError::NumericalError(
                            "failed to fit circle to sessile-drop contour".into(),
                        )
                    })?;
                let (fx, fy) = uv_to_xy((fu, fv));
                (fx, fy, fr, ferr, fu, fv)
            }
        }
    } else {
        match fit_circle_geometric(&contour_uv) {
            Some((fu, fv, fr, ferr))
                if fv < v_max - 0.1 * v_max.max(1.0)
                    && fr <= 50.0 * (width as f64)
                    && ferr <= (0.45 * v_max).max(6.0) =>
            {
                let (fx, fy) = uv_to_xy((fu, fv));
                (fx, fy, fr, ferr, fu, fv)
            }
            _ => {
                let (fu, fv, fr, ferr) =
                    spherical_cap_fallback_uv(&contour_uv).ok_or_else(|| {
                        EngineError::NumericalError(
                            "failed to fit circle to sessile-drop contour".into(),
                        )
                    })?;
                let (fx, fy) = uv_to_xy((fu, fv));
                (fx, fy, fr, ferr, fu, fv)
            }
        }
    };

    // Report baseline_y_px at the drop horizontal center cx
    if is_tilted {
        baseline_y_px = y_base_at(cx);
    }

    let angle_from_vc = |vc: f64, r: f64| -> f64 {
        // vc < 0 => center below substrate => acute (< 90 deg)
        // vc > 0 => center above substrate => obtuse (> 90 deg)
        let cos_t = (-vc / r.max(1e-9)).clamp(-1.0, 1.0);
        libm::acos(cos_t) * (180.0 / PI)
    };
    let angle_from_circle = |c_y: f64, r: f64| -> f64 {
        let cos_t = ((c_y - baseline_y_px) / r.max(1e-9)).clamp(-1.0, 1.0);
        libm::acos(cos_t) * (180.0 / PI)
    };

    let global_angle_deg = if !is_tilted {
        angle_from_circle(cy, radius_px)
    } else {
        angle_from_vc(vc_center, radius_px)
    };

    // Independent left & right arc circle fits (anchored across the apex for stability)
    let (left_contact_angle_deg, right_contact_angle_deg) = if !is_tilted {
        let y_apex = baseline_y_px - v_max;
        let left_pts: Vec<(f64, f64)> = contour_pts
            .iter()
            .copied()
            .filter(|&(x, _)| x <= cx + 0.35 * radius_px)
            .collect();
        let right_pts: Vec<(f64, f64)> = contour_pts
            .iter()
            .copied()
            .filter(|&(x, _)| x >= cx - 0.35 * radius_px)
            .collect();

        let left_deg = fit_circle_geometric(&left_pts)
            .filter(|&(_, lcy, r, err)| {
                lcy > y_apex + 0.1 * v_max.max(1.0)
                    && r > 2.0
                    && r < 4.0 * radius_px
                    && err <= 3.0 * fit_rmse_px.max(0.5)
            })
            .map(|(_, lcy, lr, _)| angle_from_circle(lcy, lr))
            .filter(|&a| det_fabs(a - global_angle_deg) <= 35.0)
            .unwrap_or(global_angle_deg);

        let right_deg = fit_circle_geometric(&right_pts)
            .filter(|&(_, rcy, r, err)| {
                rcy > y_apex + 0.1 * v_max.max(1.0)
                    && r > 2.0
                    && r < 4.0 * radius_px
                    && err <= 3.0 * fit_rmse_px.max(0.5)
            })
            .map(|(_, rcy, rr, _)| angle_from_circle(rcy, rr))
            .filter(|&a| det_fabs(a - global_angle_deg) <= 35.0)
            .unwrap_or(global_angle_deg);

        (left_deg, right_deg)
    } else {
        let left_pts: Vec<(f64, f64)> = contour_uv
            .iter()
            .copied()
            .filter(|&(u, _)| u <= uc_center + 0.35 * radius_px)
            .collect();
        let right_pts: Vec<(f64, f64)> = contour_uv
            .iter()
            .copied()
            .filter(|&(u, _)| u >= uc_center - 0.35 * radius_px)
            .collect();

        let left_deg = fit_circle_geometric(&left_pts)
            .filter(|&(_, lvc, r, err)| {
                lvc < v_max - 0.1 * v_max.max(1.0)
                    && r > 2.0
                    && r < 4.0 * radius_px
                    && err <= 3.0 * fit_rmse_px.max(0.5)
            })
            .map(|(_, lvc, lr, _)| angle_from_vc(lvc, lr))
            .filter(|&a| det_fabs(a - global_angle_deg) <= 35.0)
            .unwrap_or(global_angle_deg);

        let right_deg = fit_circle_geometric(&right_pts)
            .filter(|&(_, rvc, r, err)| {
                rvc < v_max - 0.1 * v_max.max(1.0)
                    && r > 2.0
                    && r < 4.0 * radius_px
                    && err <= 3.0 * fit_rmse_px.max(0.5)
            })
            .map(|(_, rvc, rr, _)| angle_from_vc(rvc, rr))
            .filter(|&a| det_fabs(a - global_angle_deg) <= 35.0)
            .unwrap_or(global_angle_deg);

        (left_deg, right_deg)
    };

    let mean_contact_angle_deg = 0.5 * (left_contact_angle_deg + right_contact_angle_deg);

    // Contact footprint & spherical cap volume
    let dy_base = if !is_tilted {
        baseline_y_px - cy
    } else {
        vc_center
    };
    let half_chord = det_sqrt((radius_px * radius_px - dy_base * dy_base).max(0.0));
    let (contact_left_x_px, contact_right_x_px) = if !is_tilted {
        (cx - half_chord, cx + half_chord)
    } else {
        let x_l = uv_to_xy((uc_center - half_chord, 0.0)).0;
        let x_r = uv_to_xy((uc_center + half_chord, 0.0)).0;
        (x_l.min(x_r), x_l.max(x_r))
    };
    let contact_width_px = 2.0 * half_chord;
    let drop_height_px = if !is_tilted {
        (baseline_y_px - (cy - radius_px)).max(0.0)
    } else {
        (vc_center + radius_px).max(0.0)
    };
    let drop_volume_px3 =
        (PI / 3.0) * drop_height_px * drop_height_px * (3.0 * radius_px - drop_height_px).max(0.0);

    let mut db = DigestBuilder::new();
    db.push_usize(width);
    db.push_usize(height);
    db.push_f64(baseline_y_px);
    db.push_f64(left_contact_angle_deg);
    db.push_f64(right_contact_angle_deg);
    db.push_f64(mean_contact_angle_deg);
    db.push_f64(radius_px);
    db.push_f64(contact_width_px);
    db.push_f64(drop_height_px);
    let report_sha256 = db.finish();

    Ok(ContactAngleReport {
        width,
        height,
        threshold_used: thresh,
        baseline_y_px,
        substrate_detected,
        left_contact_angle_deg,
        right_contact_angle_deg,
        mean_contact_angle_deg,
        circle_center_xy: [cx, cy],
        circle_radius_px: radius_px,
        contact_left_x_px,
        contact_right_x_px,
        contact_width_px,
        drop_height_px,
        drop_volume_px3,
        contour_point_count: contour_pts.len(),
        fit_rmse_px,
        report_sha256,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_arena_empty_never_100pct_freezing_and_dropout_jump_scaling() {
        let (t, h, w) = (12usize, 32usize, 32usize);
        // Empty uniform arena: 0 detections must NEVER report 100% freezing
        let empty = vec![200.0_f32; t * h * w];
        let zone = ArenaZone {
            name: "center".into(),
            polygon_px: vec![[8.0, 8.0], [24.0, 8.0], [24.0, 24.0], [8.0, 24.0]],
        };
        let params = ArenaBehaviorParams {
            fps: 10.0,
            px_per_cm: 2.0,
            dark_animal: true,
            ..ArenaBehaviorParams::default()
        };
        let rep =
            analyze_arena_behavior(&empty, t, w, h, std::slice::from_ref(&zone), &params).unwrap();
        assert!(rep.insufficient_detection);
        assert_eq!(rep.detected_frames, 0);
        assert_eq!(rep.freezing_frames, 0);
        assert!(
            rep.freezing_pct.abs() < 1e-9,
            "empty arena must NEVER report 100% freezing, got {}%",
            rep.freezing_pct
        );
        assert!(rep.zone_stats[0].dwell_pct.abs() < 1e-9);

        // Moving dark animal with 2 dropped frames in the middle:
        // moves 4 px/frame -> across 3 elapsed frames jumps 12 px (within scaled max_jump_px=6*3=18)
        let mut stack = vec![200.0_f32; 8 * h * w];
        let positions: [Option<(usize, usize)>; 8] = [
            Some((6, 16)),
            Some((10, 16)),
            None,
            None,
            Some((22, 16)),
            Some((26, 16)),
            Some((26, 20)),
            Some((26, 24)),
        ];
        for (fi, pos) in positions.iter().enumerate() {
            if let Some((cx, cy)) = pos {
                for dy in -1i32..=1 {
                    for dx in -1i32..=1 {
                        let px = (*cx as i32 + dx) as usize;
                        let py = (*cy as i32 + dy) as usize;
                        stack[fi * h * w + py * w + px] = 20.0;
                    }
                }
            }
        }
        let params_move = ArenaBehaviorParams {
            fps: 10.0,
            px_per_cm: 2.0,
            dark_animal: true,
            max_jump_px: Some(6.0),
            min_animal_area_px: 4,
            ..ArenaBehaviorParams::default()
        };
        let rep_move = analyze_arena_behavior(&stack, 8, w, h, &[zone], &params_move).unwrap();
        assert!(!rep_move.insufficient_detection);
        assert_eq!(rep_move.detected_frames, 6);
        // Total path: 4 + 12 + 4 + 4 + 4 = 28 px (scaled jump across dropout is accepted, not rejected)
        assert!(
            (rep_move.total_distance_px - 28.0).abs() < 1.5,
            "expected ~28 px total distance across dropout, got {}",
            rep_move.total_distance_px
        );
        // Undetected frames must not count as freezing
        assert!(
            rep_move.freezing_pct < 1e-6,
            "moving animal with dropout frames should have 0% freezing, got {}",
            rep_move.freezing_pct
        );
    }

    #[test]
    fn test_contact_angle_dark_background_tilted_substrate_and_needle_robustness() {
        let (w, h) = (240usize, 180usize);

        // 1. Bright hydrophilic drop on solid black background (mimics dark-field fig4b)
        let mut bright_img = vec![0.0_f32; w * h];
        let base_y = 132.0_f64;
        let r = 80.0_f64;
        let theta_deg = 40.0_f64;
        let cy = base_y + r * det_cos(theta_deg * PI / 180.0);
        let cx = 120.0_f64;
        for y in 0..h {
            for x in 0..w {
                if (y as f64) < base_y && det_hypot(x as f64 - cx, y as f64 - cy) <= r {
                    bright_img[y * w + x] = 180.0;
                }
            }
        }
        let rep_dark_bg =
            analyze_contact_angle(&bright_img, w, h, &ContactAngleParams::default()).unwrap();
        assert!(
            det_fabs(rep_dark_bg.mean_contact_angle_deg - theta_deg) < 2.5,
            "dark-background bright drop failed: got {:.2} deg (expected {theta_deg})",
            rep_dark_bg.mean_contact_angle_deg
        );

        // 2. Acute drop (38 deg) with top-entering dispensing needle touching apex (no 180-deg flip)
        let mut needle_img = vec![235.0_f32; w * h];
        let th_n = 38.0_f64;
        let r_n = 90.0_f64;
        let cy_n = base_y + r_n * det_cos(th_n * PI / 180.0);
        for y in 0..h {
            for x in 0..w {
                let yf = y as f64;
                let xf = x as f64;
                let is_sub = yf >= base_y;
                let is_drop = yf < base_y && det_hypot(xf - cx, yf - cy_n) <= r_n;
                let is_needle = yf <= base_y - 10.0 && (xf - cx).abs() <= 10.0;
                if is_sub || is_drop || is_needle {
                    needle_img[y * w + x] = 20.0;
                }
            }
        }
        let rep_needle =
            analyze_contact_angle(&needle_img, w, h, &ContactAngleParams::default()).unwrap();
        assert!(
            det_fabs(rep_needle.mean_contact_angle_deg - th_n) < 3.0,
            "needle-attached acute drop failed: got {:.2} deg (expected {th_n})",
            rep_needle.mean_contact_angle_deg
        );

        // 3. Obtuse drop (120 deg) on a 2-degree tilted substrate
        let mut tilted_img = vec![235.0_f32; w * h];
        let th_t = 120.0_f64;
        let r_t = 44.0_f64;
        let slope = 0.035_f64; // ~2.0 deg tilt
        let cos_a = 1.0 / det_hypot(1.0, slope);
        let sin_a = slope * cos_a;
        let vc_t = -r_t * det_cos(th_t * PI / 180.0);
        let cx_t = cx + vc_t * sin_a;
        let cy_t = base_y - vc_t * cos_a;
        for y in 0..h {
            for x in 0..w {
                let xf = x as f64;
                let yf = y as f64;
                let yb = base_y + slope * (xf - cx);
                if yf >= yb || (yf < yb && det_hypot(xf - cx_t, yf - cy_t) <= r_t) {
                    tilted_img[y * w + x] = 20.0;
                }
            }
        }
        let rep_tilted =
            analyze_contact_angle(&tilted_img, w, h, &ContactAngleParams::default()).unwrap();
        assert!(
            det_fabs(rep_tilted.mean_contact_angle_deg - th_t) < 2.5,
            "tilted-substrate obtuse drop failed: got {:.2} deg (expected {th_t})",
            rep_tilted.mean_contact_angle_deg
        );
    }

    #[test]
    fn test_dendritic_spines_golgi_brightfield_fluorescence_and_multi_branch() {
        let (w, h) = (200usize, 120usize);
        let mut rng = crate::math::deterministic_rng(7401);

        // Helper to paint a spiny dendrite into a mask
        let mut dend_ref = vec![false; w * h];
        for y in 62..=70 {
            for x in 18..=182 {
                dend_ref[y * w + x] = true;
            }
        }
        // Mushroom spine at x=45
        for y in 51..=62 {
            for x in 44..=46 {
                dend_ref[y * w + x] = true;
            }
        }
        for y in 0..h {
            for x in 0..w {
                if det_hypot(x as f64 - 45.0, y as f64 - 47.0) <= 5.0 {
                    dend_ref[y * w + x] = true;
                }
            }
        }
        // Stubby spine at x=90
        for y in 55..=62 {
            for x in 86..=93 {
                dend_ref[y * w + x] = true;
            }
        }
        // Filopodia at x=140
        for y in 36..=62 {
            for x in 139..=141 {
                dend_ref[y * w + x] = true;
            }
        }

        // 1. Dark-on-bright Golgi-Cox grayscale image with uneven brightfield illumination
        let mut golgi = vec![0u8; w * h];
        for y in 0..h {
            for x in 0..w {
                let bg = 185.0 + 45.0 * (x as f64) / ((w - 1) as f64)
                    + 3.0 * crate::math::next_normal_f64(&mut rng);
                let val = if dend_ref[y * w + x] {
                    28.0 + 4.0 * crate::math::next_normal_f64(&mut rng)
                } else {
                    bg
                };
                golgi[y * w + x] = val.clamp(0.0, 255.0) as u8;
            }
        }
        let rep_golgi =
            analyze_dendritic_spines(&golgi, None, w, h, &DendriticSpineParams::default()).unwrap();
        assert!(
            rep_golgi.spine_count >= 3,
            "Golgi-Cox grayscale dendrite must detect >= 3 spines, got {} (len={:.2} um)",
            rep_golgi.spine_count,
            rep_golgi.dendrite_length_um
        );
        assert!(rep_golgi.dendrite_length_um > 10.0);

        // 2. Low-contrast bright-on-dark fluorescence grayscale dendrite
        let mut fluo = vec![0u8; w * h];
        for y in 0..h {
            for x in 0..w {
                let bg = 24.0 + 2.5 * crate::math::next_normal_f64(&mut rng);
                let val = if dend_ref[y * w + x] { bg + 95.0 } else { bg };
                fluo[y * w + x] = val.clamp(0.0, 255.0) as u8;
            }
        }
        let rep_fluo =
            analyze_dendritic_spines(&fluo, None, w, h, &DendriticSpineParams::default()).unwrap();
        assert!(
            rep_fluo.spine_count >= 3,
            "fluorescence grayscale dendrite must detect >= 3 spines, got {}",
            rep_fluo.spine_count
        );

        // 3. Multi-branch binary mask with an out-of-focus thick soma + separate spiny branch
        let mut multi_bin = vec![0u8; w * h];
        for y in 0..h {
            for x in 0..w {
                // Thick smooth soma blob (radius 22) in upper-left that would dominate global p90 EDT
                if det_hypot(x as f64 - 28.0, y as f64 - 24.0) <= 20.0 {
                    multi_bin[y * w + x] = 1;
                }
                if y >= 50 && dend_ref[y * w + x] {
                    multi_bin[y * w + x] = 1;
                }
            }
        }
        let rep_multi =
            analyze_dendritic_spines(&multi_bin, None, w, h, &DendriticSpineParams::default())
                .unwrap();
        assert!(
            rep_multi.spine_count >= 2,
            "multi-branch binary mask with soma must still detect spines, got {}",
            rep_multi.spine_count
        );
    }

    #[test]
    fn test_dendritic_spines_blank_uniform_and_noise_zero_fp() {
        let (w, h) = (128usize, 128usize);
        let mut rng = crate::math::deterministic_rng(7402);

        let all_zero = vec![0u8; w * h];
        let all_one = vec![1u8; w * h];
        let all_255 = vec![255u8; w * h];
        let all_128 = vec![128u8; w * h];
        let gauss_noise: Vec<u8> = (0..(w * h))
            .map(|_| (200.0 + 15.0 * crate::math::next_normal_f64(&mut rng)).clamp(0.0, 255.0) as u8)
            .collect();
        let unif_noise: Vec<u8> = (0..(w * h))
            .map(|_| (255.0 * crate::math::next_f64_unit(&mut rng)).clamp(0.0, 255.0) as u8)
            .collect();

        for (label, buf) in [
            ("all_zero", &all_zero),
            ("all_one", &all_one),
            ("all_255", &all_255),
            ("all_128", &all_128),
            ("gauss_noise", &gauss_noise),
            ("unif_noise", &unif_noise),
        ] {
            let rep =
                analyze_dendritic_spines(buf, None, w, h, &DendriticSpineParams::default())
                    .unwrap();
            assert_eq!(
                rep.spine_count, 0,
                "{label} must yield 0 false-positive spines, got {}",
                rep.spine_count
            );
        }
    }
}
