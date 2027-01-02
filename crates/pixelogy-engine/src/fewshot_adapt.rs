//! Pure-Rust, zero-unsafe, deterministic **In-App Few-Shot Dense Feature Adapter** (<2s)
//! and **Zero-Click "Prompt-by-Example" SAM 2.1 Auto-Proposer**.
//!
//! Compiles identically on native desktop/HPC and `wasm32-unknown-unknown` with 0-bit drift
//! (`#![forbid(unsafe_code)]`, `libm`-backed math, `ChaCha8Rng`, `BTreeMap`, `sha2`).
//!
//! ## Part 1 — <2-Second Few-Shot Dense Feature Adapter
//! - Accepts any frozen dense multi-scale feature tensor `[C_feat, Hf, Wf]` (SAM 2.1 Hiera,
//!   DINOv2, OmniCell, etc.) or extracts rich multi-scale texture / directional derivative /
//!   exact separable LoG / exact separable zero-DC Gabor features directly from raw pixels via
//!   [`extract_lightweight_multiscale_features`] with zero ONNX weights required.
//! - Automatically builds balanced training targets from a user-proofread 2D instance mask
//!   (`fg_prob`, `boundary_prob`, unit centroid vectors `flow_y` & `flow_x`, plus
//!   boundary-adjacent background hard-negatives).
//! - Solves closed-form L2-regularized multi-output Ridge regression
//!   `(X^T W X + lambda * I) W_mat = X^T W Y` via exact Cholesky decomposition in `f64`
//!   plus optional 1D Platt/temperature calibration.
//! - Emits a compact `<500 KB` cryptographically hashed [`FewShotAdapterArtifact`]
//!   (`schema_version: "pixelogy-adapter-v1"`) ready to persist in `.pixelogy-study/adapters/`.
//! - [`predict_fewshot_adapter`] predicts `(fg_prob, boundary_prob, flow_y, flow_x)` on any
//!   new FOV and decodes separated instances via boundary- & distance-guided seeded watershed.
//!
//! ## Part 2 — Zero-Click "Prompt-by-Example" SAM 2.1 Auto-Proposer
//! - [`propose_prompts_by_example`] pools an L2-normalized exemplar prototype vector from a
//!   single bounding box or binary mask over cached image embeddings `[C, Hf, Wf]`, evaluates
//!   dense cosine similarity across the full FOV, detects matched-scale local peaks, applies
//!   box-size-aware NMS, and returns ranked [`AutoBoxPrompt`] candidates for SAM 2.1 decoding.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap, VecDeque};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::{EngineError, EngineResult};
use crate::math::{
    det_ceil, det_cos, det_exp, det_fabs, det_floor, det_hypot, det_round, det_sin, det_sqrt,
    deterministic_rng, deterministic_shuffle, NeumaierSum, PI, TAU,
};
use crate::provenance::bytes_to_hex;

/// Canonical schema version for serialized few-shot adapter artifacts.
pub const ADAPTER_SCHEMA_VERSION: &str = "pixelogy-adapter-v1";

/// Number of adapter prediction channels: `[fg_prob, boundary_prob, flow_y, flow_x]`.
pub const ADAPTER_OUTPUT_CHANNELS: usize = 4;

/// Compact artifact size target (500 KiB) for `.pixelogy-study/adapters/`.
pub const MAX_ADAPTER_ARTIFACT_BYTES: usize = 500 * 1024;

const MAX_FEATURE_CHANNELS: usize = 4096;
const MAX_SPATIAL_PIXELS: usize = 64 * 1024 * 1024;
const DEFAULT_SEED: u64 = 0x5049_5845_4C4F_4759;

// ---------------------------------------------------------------------------
// Dense Feature Map & Lightweight Multi-Scale Fallback Extractor
// ---------------------------------------------------------------------------

/// Dense channel-major feature tensor `[channels, height, width]` (`CHW` layout).
///
/// Compatible with frozen encoder embeddings (e.g., SAM 2.1 Hiera `256 x 64 x 64`,
/// DINOv2, OmniCell) as well as [`extract_lightweight_multiscale_features`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DenseFeatureMap {
    /// Number of feature channels `C_feat`.
    pub channels: usize,
    /// Spatial height `Hf`.
    pub height: usize,
    /// Spatial width `Wf`.
    pub width: usize,
    /// Channel-major `[C_feat, Hf, Wf]` dense values (`f32`).
    pub data: Vec<f32>,
    /// Optional human-readable descriptor per feature channel.
    #[serde(default)]
    pub channel_names: Vec<String>,
}

impl DenseFeatureMap {
    /// Construct and validate a dense `[channels, height, width]` feature map.
    pub fn new(channels: usize, height: usize, width: usize, data: Vec<f32>) -> EngineResult<Self> {
        let map = Self {
            channels,
            height,
            width,
            data,
            channel_names: Vec::new(),
        };
        map.validate()?;
        Ok(map)
    }

    /// Construct and validate a dense feature map with explicit channel names.
    pub fn with_names(
        channels: usize,
        height: usize,
        width: usize,
        data: Vec<f32>,
        channel_names: Vec<String>,
    ) -> EngineResult<Self> {
        if !channel_names.is_empty() && channel_names.len() != channels {
            return Err(EngineError::DimensionMismatch {
                expected: channels.to_string(),
                actual: channel_names.len().to_string(),
            });
        }
        let map = Self {
            channels,
            height,
            width,
            data,
            channel_names,
        };
        map.validate()?;
        Ok(map)
    }

    /// Validate tensor geometry, overflow bounds, and finite values.
    pub fn validate(&self) -> EngineResult<()> {
        if self.channels == 0 || self.height == 0 || self.width == 0 {
            return Err(EngineError::EmptyData(
                "DenseFeatureMap dimensions must all be > 0".to_string(),
            ));
        }
        if self.channels > MAX_FEATURE_CHANNELS {
            return Err(EngineError::InvalidInput(format!(
                "DenseFeatureMap channel count {} exceeds limit {}",
                self.channels, MAX_FEATURE_CHANNELS
            )));
        }
        let hw = self
            .height
            .checked_mul(self.width)
            .ok_or_else(|| EngineError::InvalidInput("feature spatial size overflow".into()))?;
        if hw > MAX_SPATIAL_PIXELS {
            return Err(EngineError::InvalidInput(format!(
                "DenseFeatureMap pixel count {} exceeds limit {}",
                hw, MAX_SPATIAL_PIXELS
            )));
        }
        let expected_len = self
            .channels
            .checked_mul(hw)
            .ok_or_else(|| EngineError::InvalidInput("feature tensor size overflow".into()))?;
        if self.data.len() != expected_len {
            return Err(EngineError::DimensionMismatch {
                expected: expected_len.to_string(),
                actual: self.data.len().to_string(),
            });
        }
        if !self.channel_names.is_empty() && self.channel_names.len() != self.channels {
            return Err(EngineError::DimensionMismatch {
                expected: self.channels.to_string(),
                actual: self.channel_names.len().to_string(),
            });
        }
        if let Some((idx, v)) = self.data.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            return Err(EngineError::NumericalError(format!(
                "DenseFeatureMap contains non-finite value {v} at index {idx}"
            )));
        }
        Ok(())
    }

    /// Spatial plane size `height * width`.
    #[inline]
    pub fn plane_len(&self) -> usize {
        self.height * self.width
    }

    /// Access value at `(c, y, x)`.
    #[inline]
    pub fn get(&self, c: usize, y: usize, x: usize) -> f32 {
        self.data[c * self.plane_len() + y * self.width + x]
    }

    /// Deterministic canonical SHA-256 hex digest of this feature tensor.
    pub fn sha256_hex(&self) -> String {
        let mut hasher = Sha256::new();
        hasher.update(b"pixelogy-dense-features-v1\0");
        hasher.update((self.channels as u64).to_le_bytes());
        hasher.update((self.height as u64).to_le_bytes());
        hasher.update((self.width as u64).to_le_bytes());
        for &v in &self.data {
            hasher.update(canonical_f32_bits(v).to_le_bytes());
        }
        bytes_to_hex(hasher.finalize().as_slice())
    }
}

/// Configuration for the built-in zero-dependency multi-scale texture / LoG / Gabor extractor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LightweightFeatureConfig {
    /// Gaussian pyramid scales in pixels (default `[1.0, 2.5, 4.5]`).
    #[serde(default = "default_lightweight_sigmas")]
    pub sigmas: Vec<f64>,
    /// Include raw per-channel intensity.
    #[serde(default = "default_true")]
    pub include_raw: bool,
    /// Include centered squared intensity `(I - mean)^2` to separate band-pass / ring stains.
    #[serde(default = "default_true")]
    pub include_quadratic_intensity: bool,
    /// Include signed multi-scale Gaussian derivatives `Gx`, `Gy`, and gradient magnitude.
    /// Signed directional derivatives enable accurate linear `flow_y` / `flow_x` prediction.
    #[serde(default = "default_true")]
    pub include_directional_gradients: bool,
    /// Include exact separable Laplacian-of-Gaussian (`Gxx + Gyy`) per scale.
    #[serde(default = "default_true")]
    pub include_log: bool,
    /// Include multi-scale local texture standard deviation `sqrt(G(I^2) - G(I)^2)`.
    #[serde(default = "default_true")]
    pub include_local_std: bool,
    /// Include exact separable 2D zero-DC Gabor texture magnitude at 4 orientations.
    #[serde(default = "default_true")]
    pub include_gabor: bool,
    /// Gaussian envelope sigma for the Gabor bank (default `2.0`).
    #[serde(default = "default_gabor_sigma")]
    pub gabor_sigma: f64,
    /// Carrier wavelength in pixels for the Gabor bank (default `4.5`).
    #[serde(default = "default_gabor_wavelength")]
    pub gabor_wavelength: f64,
    /// Spatial downsampling stride (`1` = full resolution, `>= 2` = strided feature map).
    #[serde(default = "default_stride")]
    pub stride: usize,
}

fn default_lightweight_sigmas() -> Vec<f64> {
    vec![1.0, 2.5, 4.5]
}

fn default_true() -> bool {
    true
}

fn default_gabor_sigma() -> f64 {
    2.0
}

fn default_gabor_wavelength() -> f64 {
    4.5
}

fn default_stride() -> usize {
    1
}

impl Default for LightweightFeatureConfig {
    fn default() -> Self {
        Self {
            sigmas: default_lightweight_sigmas(),
            include_raw: true,
            include_quadratic_intensity: true,
            include_directional_gradients: true,
            include_log: true,
            include_local_std: true,
            include_gabor: true,
            gabor_sigma: default_gabor_sigma(),
            gabor_wavelength: default_gabor_wavelength(),
            stride: default_stride(),
        }
    }
}

/// Extract fast, deterministic multi-scale intensity, signed derivative, LoG, local-variance,
/// and exact separable zero-DC Gabor texture features directly from raw CHW pixels `[C, H, W]`.
///
/// Works out-of-the-box with zero ONNX weights on both native and `wasm32`.
pub fn extract_lightweight_multiscale_features(
    channels: usize,
    height: usize,
    width: usize,
    pixels_chw: &[f32],
    config: &LightweightFeatureConfig,
) -> EngineResult<DenseFeatureMap> {
    if channels == 0 || height == 0 || width == 0 {
        return Err(EngineError::EmptyData(
            "image dimensions must all be > 0".to_string(),
        ));
    }
    if config.stride == 0 {
        return Err(EngineError::InvalidInput(
            "LightweightFeatureConfig.stride must be >= 1".to_string(),
        ));
    }
    let hw = height
        .checked_mul(width)
        .ok_or_else(|| EngineError::InvalidInput("image spatial size overflow".into()))?;
    if hw > MAX_SPATIAL_PIXELS {
        return Err(EngineError::InvalidInput(format!(
            "image pixel count {hw} exceeds limit {MAX_SPATIAL_PIXELS}"
        )));
    }
    let expected = channels
        .checked_mul(hw)
        .ok_or_else(|| EngineError::InvalidInput("image buffer size overflow".into()))?;
    if pixels_chw.len() != expected {
        return Err(EngineError::DimensionMismatch {
            expected: expected.to_string(),
            actual: pixels_chw.len().to_string(),
        });
    }
    for &s in &config.sigmas {
        if !s.is_finite() || s <= 0.0 || s > 64.0 {
            return Err(EngineError::InvalidInput(format!(
                "invalid Gaussian sigma {s} (must be finite in (0, 64])"
            )));
        }
    }
    if config.include_gabor
        && (!config.gabor_sigma.is_finite()
            || config.gabor_sigma <= 0.0
            || !config.gabor_wavelength.is_finite()
            || config.gabor_wavelength <= 0.0)
    {
        return Err(EngineError::InvalidInput(
            "gabor_sigma and gabor_wavelength must be positive and finite".to_string(),
        ));
    }

    let out_h = height.div_ceil(config.stride);
    let out_w = width.div_ceil(config.stride);
    let out_hw = out_h * out_w;

    let mut feature_planes: Vec<Vec<f32>> = Vec::new();
    let mut channel_names: Vec<String> = Vec::new();

    // Reusable scratch buffers for separable filtering.
    let mut plane_f64 = vec![0.0_f64; hw];
    let mut sq_plane_f64 = vec![0.0_f64; hw];
    let mut tmp_a = vec![0.0_f64; hw];
    let mut tmp_b = vec![0.0_f64; hw];
    let mut blur_buf = vec![0.0_f64; hw];
    let mut aux_a = vec![0.0_f64; hw];
    let mut aux_b = vec![0.0_f64; hw];

    for c in 0..channels {
        let src = &pixels_chw[c * hw..(c + 1) * hw];
        let mut mean_acc = NeumaierSum::new();
        for (dst, &val) in plane_f64.iter_mut().zip(src.iter()) {
            let v = if val.is_finite() { f64::from(val) } else { 0.0 };
            *dst = v;
            mean_acc.add(v);
        }
        let mean_val = mean_acc.total() / (hw as f64);

        if config.include_raw {
            feature_planes.push(downsample_plane_f64(
                &plane_f64,
                height,
                width,
                config.stride,
            ));
            channel_names.push(format!("c{c}_raw"));
        }

        if config.include_quadratic_intensity {
            for (dst, &v) in aux_a.iter_mut().zip(plane_f64.iter()) {
                let d = v - mean_val;
                *dst = d * d;
            }
            feature_planes.push(downsample_plane_f64(&aux_a, height, width, config.stride));
            channel_names.push(format!("c{c}_quad_centered"));
        }

        if config.include_local_std {
            for (dst, &v) in sq_plane_f64.iter_mut().zip(plane_f64.iter()) {
                *dst = v * v;
            }
        }

        for &sigma in &config.sigmas {
            let g0 = gaussian_kernel_1d(sigma);
            separable_convolve_2d(
                &plane_f64,
                height,
                width,
                &g0,
                &g0,
                &mut tmp_a,
                &mut blur_buf,
            );
            feature_planes.push(downsample_plane_f64(
                &blur_buf,
                height,
                width,
                config.stride,
            ));
            channel_names.push(format!("c{c}_gauss_s{sigma:.2}"));

            if config.include_directional_gradients {
                let g1 = gaussian_d1_kernel_1d(sigma);
                // Scale-normalized signed dG/dx and dG/dy.
                separable_convolve_2d(&plane_f64, height, width, &g1, &g0, &mut tmp_a, &mut aux_a);
                separable_convolve_2d(&plane_f64, height, width, &g0, &g1, &mut tmp_a, &mut aux_b);
                for v in &mut aux_a {
                    *v *= sigma;
                }
                for v in &mut aux_b {
                    *v *= sigma;
                }
                feature_planes.push(downsample_plane_f64(&aux_a, height, width, config.stride));
                channel_names.push(format!("c{c}_gx_s{sigma:.2}"));
                feature_planes.push(downsample_plane_f64(&aux_b, height, width, config.stride));
                channel_names.push(format!("c{c}_gy_s{sigma:.2}"));

                for ((dst, &gx), &gy) in tmp_b.iter_mut().zip(aux_a.iter()).zip(aux_b.iter()) {
                    *dst = det_hypot(gx, gy);
                }
                feature_planes.push(downsample_plane_f64(&tmp_b, height, width, config.stride));
                channel_names.push(format!("c{c}_gradmag_s{sigma:.2}"));
            }

            if config.include_log {
                let g2 = gaussian_d2_kernel_1d(sigma);
                separable_convolve_2d(&plane_f64, height, width, &g2, &g0, &mut tmp_a, &mut aux_a);
                separable_convolve_2d(&plane_f64, height, width, &g0, &g2, &mut tmp_a, &mut aux_b);
                let s2 = sigma * sigma;
                for ((dst, &gxx), &gyy) in tmp_b.iter_mut().zip(aux_a.iter()).zip(aux_b.iter()) {
                    *dst = s2 * (gxx + gyy);
                }
                feature_planes.push(downsample_plane_f64(&tmp_b, height, width, config.stride));
                channel_names.push(format!("c{c}_log_s{sigma:.2}"));
            }

            if config.include_local_std {
                separable_convolve_2d(
                    &sq_plane_f64,
                    height,
                    width,
                    &g0,
                    &g0,
                    &mut tmp_a,
                    &mut aux_a,
                );
                for ((dst, &e_sq), &e_val) in
                    aux_b.iter_mut().zip(aux_a.iter()).zip(blur_buf.iter())
                {
                    let var = (e_sq - e_val * e_val).max(0.0);
                    *dst = det_sqrt(var);
                }
                feature_planes.push(downsample_plane_f64(&aux_b, height, width, config.stride));
                channel_names.push(format!("c{c}_local_std_s{sigma:.2}"));
            }
        }

        if config.include_gabor {
            // Exact separable 2D zero-DC Gabor magnitude across 4 orientations.
            let g_env = gaussian_kernel_1d(config.gabor_sigma);
            separable_convolve_2d(
                &plane_f64,
                height,
                width,
                &g_env,
                &g_env,
                &mut tmp_a,
                &mut blur_buf,
            );
            let omega = TAU / config.gabor_wavelength;
            let orientations = [0.0_f64, 0.25 * PI, 0.5 * PI, 0.75 * PI];
            let deg_labels = ["0", "45", "90", "135"];
            for (&theta, &deg) in orientations.iter().zip(deg_labels.iter()) {
                let kx = omega * det_cos(theta);
                let ky = omega * det_sin(theta);
                let (hx_re, hx_im, sum_hx_re) = gabor_1d_kernels(config.gabor_sigma, kx);
                let (hy_re, hy_im, sum_hy_re) = gabor_1d_kernels(config.gabor_sigma, ky);
                let dc_gain = sum_hx_re * sum_hy_re;

                // Horizontal complex pass.
                convolve_1d_horizontal(&plane_f64, height, width, &hx_re, &mut tmp_a);
                convolve_1d_horizontal(&plane_f64, height, width, &hx_im, &mut tmp_b);

                // Vertical complex pass:
                // out_re = (tx_re * hy_re - tx_im * hy_im) - dc_gain * blur_buf
                // out_im =  tx_re * hy_im + tx_im * hy_re
                convolve_1d_vertical(&tmp_a, height, width, &hy_re, &mut aux_a);
                convolve_1d_vertical(&tmp_b, height, width, &hy_im, &mut aux_b);
                for ((re, &im_term), &blur_v) in
                    aux_a.iter_mut().zip(aux_b.iter()).zip(blur_buf.iter())
                {
                    *re = (*re - im_term) - dc_gain * blur_v;
                }

                // Store real part in `aux_a`, reuse `aux_b` for imaginary part.
                // We need one more temporary for `tx_re * hy_im` + `tx_im * hy_re`.
                let mut im_part = vec![0.0_f64; hw];
                convolve_1d_vertical(&tmp_a, height, width, &hy_im, &mut im_part);
                convolve_1d_vertical(&tmp_b, height, width, &hy_re, &mut aux_b);
                for (dst, (&re, &im1)) in aux_b.iter_mut().zip(aux_a.iter().zip(im_part.iter())) {
                    let im2 = *dst;
                    *dst = det_hypot(re, im1 + im2);
                }

                feature_planes.push(downsample_plane_f64(&aux_b, height, width, config.stride));
                channel_names.push(format!("c{c}_gabor_deg{deg}"));
            }
        }
    }

    let num_feat = feature_planes.len();
    if num_feat == 0 {
        return Err(EngineError::InvalidInput(
            "LightweightFeatureConfig produced 0 feature channels".to_string(),
        ));
    }

    let mut data = Vec::with_capacity(num_feat * out_hw);
    for plane in feature_planes {
        data.extend_from_slice(&plane);
    }

    DenseFeatureMap::with_names(num_feat, out_h, out_w, data, channel_names)
}

// ---------------------------------------------------------------------------
// Part 1 — <2-Second Few-Shot Dense Feature Adapter
// ---------------------------------------------------------------------------

/// Configuration for fitting a closed-form L2-regularized multi-output Ridge adapter.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FewShotFitConfig {
    /// Isotropic L2 ridge regularization penalty `lambda > 0` on standardized features.
    #[serde(default = "default_ridge_lambda")]
    pub ridge_lambda: f64,
    /// Maximum stratified training pixels sampled from the ROI (default `4096`).
    #[serde(default = "default_max_train_samples")]
    pub max_train_samples: usize,
    /// Radius in feature-grid pixels around foreground boundaries defining hard-negative bg.
    #[serde(default = "default_hard_negative_radius")]
    pub hard_negative_radius_px: usize,
    /// Fraction of background sample weight allocated to boundary-adjacent hard negatives.
    #[serde(default = "default_hard_negative_share")]
    pub hard_negative_weight_share: f64,
    /// Fit 1D Platt / temperature calibration on `fg_prob` and `boundary_prob` heads.
    #[serde(default = "default_true")]
    pub platt_calibration: bool,
    /// Deterministic `ChaCha8Rng` seed for stratified subsampling.
    #[serde(default = "default_seed")]
    pub seed: u64,
    /// Optional SHA-256 digest of the source raw image; defaults to feature tensor SHA-256.
    #[serde(default)]
    pub source_image_sha256: Option<String>,
    /// Optional record of the lightweight feature config used to build `features`.
    #[serde(default)]
    pub feature_extractor: Option<LightweightFeatureConfig>,
}

fn default_ridge_lambda() -> f64 {
    1.0
}

fn default_max_train_samples() -> usize {
    4096
}

fn default_hard_negative_radius() -> usize {
    5
}

fn default_hard_negative_share() -> f64 {
    0.60
}

fn default_seed() -> u64 {
    DEFAULT_SEED
}

impl Default for FewShotFitConfig {
    fn default() -> Self {
        Self {
            ridge_lambda: default_ridge_lambda(),
            max_train_samples: default_max_train_samples(),
            hard_negative_radius_px: default_hard_negative_radius(),
            hard_negative_weight_share: default_hard_negative_share(),
            platt_calibration: true,
            seed: DEFAULT_SEED,
            source_image_sha256: None,
            feature_extractor: None,
        }
    }
}

/// 1D Platt / temperature calibration parameters: `prob = sigmoid(scale * raw + shift)`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PlattCalibration {
    pub scale: f64,
    pub shift: f64,
    pub enabled: bool,
}

impl Default for PlattCalibration {
    fn default() -> Self {
        Self {
            scale: 1.0,
            shift: 0.0,
            enabled: false,
        }
    }
}

impl PlattCalibration {
    /// Apply calibration to a raw Ridge output score, producing a probability in `[0.0, 1.0]`.
    #[inline]
    pub fn apply(&self, raw: f64) -> f64 {
        if self.enabled {
            sigmoid_f64(self.scale * raw + self.shift)
        } else {
            raw.clamp(0.0, 1.0)
        }
    }
}

/// Diagnostic & quality statistics recorded during adapter fitting.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FewShotTrainStats {
    pub total_samples: usize,
    pub interior_fg_samples: usize,
    pub boundary_fg_samples: usize,
    pub hard_negative_bg_samples: usize,
    pub far_bg_samples: usize,
    pub train_fg_f1: f64,
    pub train_boundary_f1: f64,
    pub train_flow_cosine: f64,
    pub cholesky_relative_residual: f64,
    pub ridge_lambda: f64,
    #[serde(default)]
    pub metadata: BTreeMap<String, String>,
}

/// Compact, schema-versioned, SHA-256-sealed few-shot adapter artifact (`<500 KB`)
/// ready to persist inside `.pixelogy-study/adapters/<adapter_id>.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FewShotAdapterArtifact {
    pub schema_version: String,
    pub adapter_sha256: String,
    pub source_image_sha256: String,
    pub feature_dim: usize,
    /// Row-major `[4, feature_dim]` weights for `[fg, boundary, flow_y, flow_x]`.
    pub weights: Vec<f64>,
    /// Intercepts for `[fg, boundary, flow_y, flow_x]`.
    pub bias: [f64; ADAPTER_OUTPUT_CHANNELS],
    pub fg_calibration: PlattCalibration,
    pub boundary_calibration: PlattCalibration,
    pub train_stats: FewShotTrainStats,
    pub instance_count: usize,
    #[serde(default)]
    pub feature_extractor: Option<LightweightFeatureConfig>,
}

impl FewShotAdapterArtifact {
    /// Compute the deterministic canonical SHA-256 hex digest of all payload fields
    /// (excluding `adapter_sha256` itself).
    pub fn compute_canonical_sha256(&self) -> String {
        let mut hasher = Sha256::new();
        hasher.update(b"pixelogy-fewshot-adapter-canonical-v1\0");
        update_len_str(&mut hasher, &self.schema_version);
        update_len_str(&mut hasher, &self.source_image_sha256);
        hasher.update((self.feature_dim as u64).to_le_bytes());
        hasher.update((self.instance_count as u64).to_le_bytes());

        hasher.update((self.weights.len() as u64).to_le_bytes());
        for &w in &self.weights {
            hasher.update(canonical_f64_bits(w).to_le_bytes());
        }
        for &b in &self.bias {
            hasher.update(canonical_f64_bits(b).to_le_bytes());
        }
        update_platt(&mut hasher, &self.fg_calibration);
        update_platt(&mut hasher, &self.boundary_calibration);

        // Training statistics.
        hasher.update((self.train_stats.total_samples as u64).to_le_bytes());
        hasher.update((self.train_stats.interior_fg_samples as u64).to_le_bytes());
        hasher.update((self.train_stats.boundary_fg_samples as u64).to_le_bytes());
        hasher.update((self.train_stats.hard_negative_bg_samples as u64).to_le_bytes());
        hasher.update((self.train_stats.far_bg_samples as u64).to_le_bytes());
        hasher.update(canonical_f64_bits(self.train_stats.train_fg_f1).to_le_bytes());
        hasher.update(canonical_f64_bits(self.train_stats.train_boundary_f1).to_le_bytes());
        hasher.update(canonical_f64_bits(self.train_stats.train_flow_cosine).to_le_bytes());
        hasher
            .update(canonical_f64_bits(self.train_stats.cholesky_relative_residual).to_le_bytes());
        hasher.update(canonical_f64_bits(self.train_stats.ridge_lambda).to_le_bytes());
        hasher.update((self.train_stats.metadata.len() as u64).to_le_bytes());
        for (k, v) in &self.train_stats.metadata {
            update_len_str(&mut hasher, k);
            update_len_str(&mut hasher, v);
        }

        // Optional lightweight feature extractor provenance.
        match &self.feature_extractor {
            None => hasher.update([0u8]),
            Some(cfg) => {
                hasher.update([1u8]);
                hasher.update((cfg.sigmas.len() as u64).to_le_bytes());
                for &s in &cfg.sigmas {
                    hasher.update(canonical_f64_bits(s).to_le_bytes());
                }
                hasher.update([
                    u8::from(cfg.include_raw),
                    u8::from(cfg.include_quadratic_intensity),
                    u8::from(cfg.include_directional_gradients),
                    u8::from(cfg.include_log),
                    u8::from(cfg.include_local_std),
                    u8::from(cfg.include_gabor),
                ]);
                hasher.update(canonical_f64_bits(cfg.gabor_sigma).to_le_bytes());
                hasher.update(canonical_f64_bits(cfg.gabor_wavelength).to_le_bytes());
                hasher.update((cfg.stride as u64).to_le_bytes());
            }
        }

        bytes_to_hex(hasher.finalize().as_slice())
    }

    /// Validate schema version, weight geometry, finiteness, and cryptographic `adapter_sha256`.
    pub fn verify_integrity(&self) -> EngineResult<()> {
        if self.schema_version != ADAPTER_SCHEMA_VERSION {
            return Err(EngineError::InvalidInput(format!(
                "unsupported adapter schema_version '{}' (expected '{}')",
                self.schema_version, ADAPTER_SCHEMA_VERSION
            )));
        }
        if self.feature_dim == 0 || self.feature_dim > MAX_FEATURE_CHANNELS {
            return Err(EngineError::InvalidInput(format!(
                "invalid adapter feature_dim {}",
                self.feature_dim
            )));
        }
        let expected_w = ADAPTER_OUTPUT_CHANNELS * self.feature_dim;
        if self.weights.len() != expected_w {
            return Err(EngineError::DimensionMismatch {
                expected: expected_w.to_string(),
                actual: self.weights.len().to_string(),
            });
        }
        if self.weights.iter().any(|v| !v.is_finite()) || self.bias.iter().any(|v| !v.is_finite()) {
            return Err(EngineError::NumericalError(
                "adapter artifact contains non-finite weights or bias".to_string(),
            ));
        }
        let expected_sha = self.compute_canonical_sha256();
        if !constant_time_str_eq(&self.adapter_sha256, &expected_sha) {
            return Err(EngineError::InvalidInput(format!(
                "adapter SHA-256 mismatch: stored '{}', computed '{}'",
                self.adapter_sha256, expected_sha
            )));
        }
        Ok(())
    }

    /// Serialize to deterministic compact JSON (keys ordered by struct declaration & `BTreeMap`).
    pub fn to_canonical_json(&self) -> EngineResult<String> {
        self.verify_integrity()?;
        serde_json::to_string(self)
            .map_err(|e| EngineError::InvalidInput(format!("adapter serialization failed: {e}")))
    }

    /// Deserialize from JSON and immediately verify schema & SHA-256 integrity.
    pub fn from_json(json: &str) -> EngineResult<Self> {
        let artifact: Self = serde_json::from_str(json).map_err(|e| {
            EngineError::InvalidInput(format!("adapter deserialization failed: {e}"))
        })?;
        artifact.verify_integrity()?;
        Ok(artifact)
    }

    /// Build a sanitized relative path `adapters/<adapter_id>.json` for `.pixelogy-study/`.
    pub fn suggested_bundle_path(&self, adapter_id: &str) -> EngineResult<String> {
        if adapter_id.is_empty()
            || adapter_id.len() > 96
            || adapter_id.starts_with('.')
            || adapter_id.contains("..")
            || !adapter_id
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
        {
            return Err(EngineError::InvalidInput(format!(
                "invalid adapter_id '{adapter_id}' (allowed: [A-Za-z0-9_-], len 1..=96)"
            )));
        }
        Ok(format!("adapters/{adapter_id}.json"))
    }
}

/// Fitted in-memory few-shot dense feature adapter wrapping a verified [`FewShotAdapterArtifact`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FewShotAdapter {
    pub artifact: FewShotAdapterArtifact,
}

impl FewShotAdapter {
    /// Construct an executable adapter from a serialized artifact after integrity verification.
    pub fn from_artifact(artifact: FewShotAdapterArtifact) -> EngineResult<Self> {
        artifact.verify_integrity()?;
        Ok(Self { artifact })
    }

    /// Borrow the underlying serializable artifact.
    pub fn to_artifact(&self) -> &FewShotAdapterArtifact {
        &self.artifact
    }

    /// Serialize directly to deterministic compact JSON.
    pub fn to_json(&self) -> EngineResult<String> {
        self.artifact.to_canonical_json()
    }

    /// Deserialize and verify directly from JSON.
    pub fn from_json(json: &str) -> EngineResult<Self> {
        let artifact = FewShotAdapterArtifact::from_json(json)?;
        Ok(Self { artifact })
    }

    /// Expected input feature dimensionality `C_feat`.
    #[inline]
    pub fn feature_dim(&self) -> usize {
        self.artifact.feature_dim
    }
}

/// Configuration for inference and instance decoding via [`predict_fewshot_adapter`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FewShotPredictConfig {
    /// Optional upsampled output height (defaults to `features.height`).
    #[serde(default)]
    pub target_height: Option<usize>,
    /// Optional upsampled output width (defaults to `features.width`).
    #[serde(default)]
    pub target_width: Option<usize>,
    /// Foreground probability threshold for binary cell mask (default `0.50`).
    #[serde(default = "default_fg_threshold")]
    pub fg_threshold: f32,
    /// Boundary probability threshold used to separate touching instance cores (default `0.60`).
    #[serde(default = "default_boundary_threshold")]
    pub boundary_threshold: f32,
    /// Minimum Euclidean distance in pixels between two watershed seeds inside the same core.
    #[serde(default = "default_min_seed_distance")]
    pub min_seed_distance: usize,
    /// Minimum pixel area to keep a decoded instance (default `8`).
    #[serde(default = "default_min_instance_area")]
    pub min_instance_area: usize,
}

fn default_fg_threshold() -> f32 {
    0.50
}

fn default_boundary_threshold() -> f32 {
    0.60
}

fn default_min_seed_distance() -> usize {
    4
}

fn default_min_instance_area() -> usize {
    8
}

impl Default for FewShotPredictConfig {
    fn default() -> Self {
        Self {
            target_height: None,
            target_width: None,
            fg_threshold: default_fg_threshold(),
            boundary_threshold: default_boundary_threshold(),
            min_seed_distance: default_min_seed_distance(),
            min_instance_area: default_min_instance_area(),
        }
    }
}

/// Dense multi-head prediction and watershed-decoded instance segmentation from
/// [`predict_fewshot_adapter`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FewShotPrediction {
    pub height: usize,
    pub width: usize,
    /// Foreground probability per pixel in `[0.0, 1.0]`.
    pub fg_prob: Vec<f32>,
    /// Instance boundary probability per pixel in `[0.0, 1.0]`.
    pub boundary_prob: Vec<f32>,
    /// Predicted unit flow Y component pointing toward instance center (`[-1.0, 1.0]`).
    pub flow_y: Vec<f32>,
    /// Predicted unit flow X component pointing toward instance center (`[-1.0, 1.0]`).
    pub flow_x: Vec<f32>,
    /// Decoded 2D instance label mask (`0` = background, `1..=instance_count` = instances).
    pub instance_labels: Vec<u32>,
    pub instance_count: usize,
}

/// Fit a closed-form L2-regularized multi-output Ridge few-shot adapter from frozen dense
/// features `[C_feat, Hf, Wf]` and a user-proofread 2D instance label mask.
///
/// - Automatically constructs balanced training targets (`fg_prob`, `boundary_prob`,
///   `flow_y`, `flow_x`) and boundary-adjacent background hard-negatives.
/// - Solves `(X^T W X + lambda * I) W = X^T W Y` via exact Cholesky decomposition in `f64`
///   with optional 1D Platt/temperature calibration.
pub fn fit_fewshot_adapter(
    features: &DenseFeatureMap,
    labels: &[u32],
    label_height: usize,
    label_width: usize,
    edited_roi_mask: Option<&[u8]>,
    config: &FewShotFitConfig,
) -> EngineResult<FewShotAdapter> {
    features.validate()?;
    if label_height == 0 || label_width == 0 {
        return Err(EngineError::EmptyData(
            "label mask dimensions must be > 0".to_string(),
        ));
    }
    let label_hw = label_height
        .checked_mul(label_width)
        .ok_or_else(|| EngineError::InvalidInput("label mask dimension overflow".into()))?;
    if labels.len() != label_hw {
        return Err(EngineError::DimensionMismatch {
            expected: label_hw.to_string(),
            actual: labels.len().to_string(),
        });
    }
    if let Some(roi) = edited_roi_mask {
        if roi.len() != label_hw {
            return Err(EngineError::DimensionMismatch {
                expected: label_hw.to_string(),
                actual: roi.len().to_string(),
            });
        }
    }
    if !config.ridge_lambda.is_finite() || config.ridge_lambda <= 0.0 {
        return Err(EngineError::InvalidInput(format!(
            "ridge_lambda must be finite and > 0, got {}",
            config.ridge_lambda
        )));
    }
    if config.max_train_samples < 16 {
        return Err(EngineError::InvalidInput(
            "max_train_samples must be >= 16".to_string(),
        ));
    }
    if !config.hard_negative_weight_share.is_finite()
        || !(0.0..=1.0).contains(&config.hard_negative_weight_share)
    {
        return Err(EngineError::InvalidInput(
            "hard_negative_weight_share must be in [0.0, 1.0]".to_string(),
        ));
    }

    let hf = features.height;
    let wf = features.width;
    let hw = hf * wf;
    let d = features.channels;

    // 1. Align labels and optional ROI mask to the feature grid [Hf, Wf].
    let aligned_labels = if hf == label_height && wf == label_width {
        labels.to_vec()
    } else {
        resample_labels_nearest(labels, label_height, label_width, hf, wf)
    };
    let aligned_roi: Vec<bool> = match edited_roi_mask {
        None => vec![true; hw],
        Some(mask) => {
            if hf == label_height && wf == label_width {
                mask.iter().map(|&v| v != 0).collect()
            } else {
                resample_mask_nearest(mask, label_height, label_width, hf, wf)
            }
        }
    };

    // 2. Collect instances inside the active ROI and compute interior centers + targets.
    let mut inst_pixels: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    for idx in 0..hw {
        if !aligned_roi[idx] {
            continue;
        }
        let lbl = aligned_labels[idx];
        if lbl > 0 {
            inst_pixels.entry(lbl).or_default().push(idx);
        }
    }
    let instance_count = inst_pixels.len();
    if instance_count == 0 {
        return Err(EngineError::EmptyData(
            "no proofread foreground instances found inside active ROI".to_string(),
        ));
    }

    let mut inst_centers: BTreeMap<u32, (f64, f64)> = BTreeMap::new();
    for (&lbl, pix) in &inst_pixels {
        inst_centers.insert(lbl, compute_instance_center(pix, wf, &aligned_labels, lbl));
    }

    // Build boundary flags and hard-negative background ring via multi-source BFS.
    let mut is_boundary = vec![false; hw];
    let mut dist_to_fg = vec![u16::MAX; hw];
    let mut bfs_q: VecDeque<usize> = VecDeque::new();

    for y in 0..hf {
        let row = y * wf;
        for x in 0..wf {
            let idx = row + x;
            if !aligned_roi[idx] {
                continue;
            }
            let lbl = aligned_labels[idx];
            if lbl > 0 {
                dist_to_fg[idx] = 0;
                let border = y == 0
                    || aligned_labels[idx - wf] != lbl
                    || y + 1 == hf
                    || aligned_labels[idx + wf] != lbl
                    || x == 0
                    || aligned_labels[idx - 1] != lbl
                    || x + 1 == wf
                    || aligned_labels[idx + 1] != lbl;
                if border {
                    is_boundary[idx] = true;
                    bfs_q.push_back(idx);
                }
            }
        }
    }

    let hard_radius = config.hard_negative_radius_px.min(64) as u16;
    while let Some(curr) = bfs_q.pop_front() {
        let d_curr = dist_to_fg[curr];
        if d_curr >= hard_radius {
            continue;
        }
        let y = curr / wf;
        let x = curr % wf;
        let next_d = d_curr + 1;
        let neighbors = [
            (y > 0).then(|| curr - wf),
            (y + 1 < hf).then(|| curr + wf),
            (x > 0).then(|| curr - 1),
            (x + 1 < wf).then(|| curr + 1),
        ];
        for n in neighbors.into_iter().flatten() {
            if aligned_roi[n] && aligned_labels[n] == 0 && dist_to_fg[n] > next_d {
                dist_to_fg[n] = next_d;
                bfs_q.push_back(n);
            }
        }
    }

    // 3. Partition ROI pixels into 4 strata: interior fg, boundary fg, hard-neg bg, far bg.
    let mut interior_fg_idx = Vec::new();
    let mut boundary_fg_idx = Vec::new();
    let mut hard_neg_bg_idx = Vec::new();
    let mut far_bg_idx = Vec::new();

    for idx in 0..hw {
        if !aligned_roi[idx] {
            continue;
        }
        if aligned_labels[idx] > 0 {
            if is_boundary[idx] {
                boundary_fg_idx.push(idx);
            } else {
                interior_fg_idx.push(idx);
            }
        } else if dist_to_fg[idx] <= hard_radius && dist_to_fg[idx] > 0 {
            hard_neg_bg_idx.push(idx);
        } else {
            far_bg_idx.push(idx);
        }
    }

    let total_bg_avail = hard_neg_bg_idx.len() + far_bg_idx.len();
    if total_bg_avail == 0 {
        return Err(EngineError::EmptyData(
            "no background pixels found inside active ROI".to_string(),
        ));
    }

    // Deterministic stratified subsampling within `max_train_samples`.
    let mut rng = deterministic_rng(config.seed);
    let fg_budget = config.max_train_samples / 2;
    let bg_budget = config.max_train_samples - fg_budget;

    let (sel_interior, sel_boundary) = subsample_two_strata(
        &mut interior_fg_idx,
        &mut boundary_fg_idx,
        fg_budget,
        &mut rng,
    );
    let (sel_hard_neg, sel_far_bg) = subsample_two_strata_weighted(
        &mut hard_neg_bg_idx,
        &mut far_bg_idx,
        bg_budget,
        config.hard_negative_weight_share,
        &mut rng,
    );

    let n_int = sel_interior.len();
    let n_bnd = sel_boundary.len();
    let n_hneg = sel_hard_neg.len();
    let n_fbg = sel_far_bg.len();
    let n_fg = n_int + n_bnd;
    let n_bg = n_hneg + n_fbg;
    let n_total = n_fg + n_bg;

    if n_fg == 0 || n_bg == 0 {
        return Err(EngineError::EmptyData(
            "both foreground and background samples are required to fit adapter".to_string(),
        ));
    }

    // Balanced sample weights summing to 1.0:
    // 50% total foreground weight, 50% total background weight.
    // Within background, split between hard-negatives and far background.
    let w_fg_each = 0.5 / (n_fg as f64);
    let (w_hneg_each, w_fbg_each) = if n_hneg > 0 && n_fbg > 0 {
        let share = config.hard_negative_weight_share;
        (
            (0.5 * share) / (n_hneg as f64),
            (0.5 * (1.0 - share)) / (n_fbg as f64),
        )
    } else if n_hneg > 0 {
        (0.5 / (n_hneg as f64), 0.0)
    } else {
        (0.0, 0.5 / (n_fbg as f64))
    };

    let mut sample_indices = Vec::with_capacity(n_total);
    let mut sample_weights = Vec::with_capacity(n_total);
    for &idx in &sel_interior {
        sample_indices.push(idx);
        sample_weights.push(w_fg_each);
    }
    for &idx in &sel_boundary {
        sample_indices.push(idx);
        sample_weights.push(w_fg_each);
    }
    for &idx in &sel_hard_neg {
        sample_indices.push(idx);
        sample_weights.push(w_hneg_each);
    }
    for &idx in &sel_far_bg {
        sample_indices.push(idx);
        sample_weights.push(w_fbg_each);
    }

    // 4. Construct target matrix Y [n_total x 4] and gather feature rows X [n_total x d].
    let mut y_targets = vec![[0.0_f64; ADAPTER_OUTPUT_CHANNELS]; n_total];
    for (s_i, &pix_idx) in sample_indices.iter().enumerate() {
        let lbl = aligned_labels[pix_idx];
        if lbl > 0 {
            let fg = 1.0_f64;
            let bnd = if is_boundary[pix_idx] { 1.0 } else { 0.0 };
            let (cy, cx) = inst_centers[&lbl];
            let py = (pix_idx / wf) as f64;
            let px = (pix_idx % wf) as f64;
            let dy = cy - py;
            let dx = cx - px;
            let norm = det_hypot(dy, dx);
            let (fy, fx) = if norm > 1e-6 {
                (dy / norm, dx / norm)
            } else {
                (0.0, 0.0)
            };
            y_targets[s_i] = [fg, bnd, fy, fx];
        }
    }

    // Gather X into contiguous row-major [n_total, d] and compute weighted mean & std per feature.
    let mut x_rows = vec![0.0_f64; n_total * d];
    let mut feat_mean = vec![0.0_f64; d];
    for c in 0..d {
        let plane = &features.data[c * hw..(c + 1) * hw];
        let mut m_acc = NeumaierSum::new();
        for (s_i, (&pix_idx, &w)) in sample_indices.iter().zip(sample_weights.iter()).enumerate() {
            let v = f64::from(plane[pix_idx]);
            x_rows[s_i * d + c] = v;
            m_acc.add(w * v);
        }
        feat_mean[c] = m_acc.total();
    }

    let mut feat_std = vec![0.0_f64; d];
    for c in 0..d {
        let mu = feat_mean[c];
        let mut var_acc = NeumaierSum::new();
        for (s_i, &w) in sample_weights.iter().enumerate() {
            let diff = x_rows[s_i * d + c] - mu;
            var_acc.add(w * diff * diff);
        }
        let s = det_sqrt(var_acc.total().max(0.0));
        feat_std[c] = if s > 1e-8 { s } else { 0.0 };
    }

    // Standardize X in-place (zero-mean, unit-variance; constant channels zeroed).
    for s_i in 0..n_total {
        let row = &mut x_rows[s_i * d..(s_i + 1) * d];
        for c in 0..d {
            let s = feat_std[c];
            row[c] = if s > 0.0 {
                (row[c] - feat_mean[c]) / s
            } else {
                0.0
            };
        }
    }

    // Weighted mean of each target channel (unpenalized intercept in standardized space).
    let mut y_mean = [0.0_f64; ADAPTER_OUTPUT_CHANNELS];
    for k in 0..ADAPTER_OUTPUT_CHANNELS {
        let mut acc = NeumaierSum::new();
        for (s_i, &w) in sample_weights.iter().enumerate() {
            acc.add(w * y_targets[s_i][k]);
        }
        y_mean[k] = acc.total();
    }

    // 5. Assemble normal equations: A = Z^T W Z + (lambda / n_eff_scale) * I, B = Z^T W (Y - y_mean).
    // Since sum(w_i) == 1.0, scale A and B by `n_total` so `ridge_lambda` has the classic
    // sample-count-proportional Ridge meaning `(X^T X + lambda * I) W = X^T Y`.
    let scale_n = n_total as f64;
    let mut xtx = vec![0.0_f64; d * d];
    let mut xty = vec![0.0_f64; d * ADAPTER_OUTPUT_CHANNELS];

    for s_i in 0..n_total {
        let w = sample_weights[s_i] * scale_n;
        let row = &x_rows[s_i * d..(s_i + 1) * d];
        let y_c = [
            y_targets[s_i][0] - y_mean[0],
            y_targets[s_i][1] - y_mean[1],
            y_targets[s_i][2] - y_mean[2],
            y_targets[s_i][3] - y_mean[3],
        ];
        for i in 0..d {
            let wxi = w * row[i];
            let a_row = &mut xtx[i * d..i * d + d];
            for j in i..d {
                a_row[j] += wxi * row[j];
            }
            let b_base = i * ADAPTER_OUTPUT_CHANNELS;
            xty[b_base] += wxi * y_c[0];
            xty[b_base + 1] += wxi * y_c[1];
            xty[b_base + 2] += wxi * y_c[2];
            xty[b_base + 3] += wxi * y_c[3];
        }
    }

    // Mirror upper triangle to lower triangle and add ridge penalty on diagonal.
    for i in 0..d {
        xtx[i * d + i] += config.ridge_lambda;
        for j in (i + 1)..d {
            xtx[j * d + i] = xtx[i * d + j];
        }
    }

    // 6. Exact Cholesky decomposition & multi-RHS solve in f64.
    let chol_l = cholesky_factorize_lower(&xtx, d)?;
    let w_std = cholesky_solve_multi_rhs(&chol_l, d, &xty, ADAPTER_OUTPUT_CHANNELS)?;
    let cholesky_relative_residual =
        compute_relative_residual(&xtx, &w_std, &xty, d, ADAPTER_OUTPUT_CHANNELS);

    // 7. Fold standardization `(feat_mean, feat_std)` back into raw-feature `(weights, bias)`.
    // weights layout: row-major `[4, d]`.
    let mut weights = vec![0.0_f64; ADAPTER_OUTPUT_CHANNELS * d];
    let mut bias = y_mean;
    for k in 0..ADAPTER_OUTPUT_CHANNELS {
        let mut shift_acc = NeumaierSum::new();
        for c in 0..d {
            let s = feat_std[c];
            if s > 0.0 {
                let w_raw = w_std[c * ADAPTER_OUTPUT_CHANNELS + k] / s;
                weights[k * d + c] = w_raw;
                shift_acc.add(w_raw * feat_mean[c]);
            }
        }
        bias[k] -= shift_acc.total();
    }

    // 8. Evaluate training predictions and fit optional 1D Platt / temperature calibration.
    let mut raw_fg = vec![0.0_f64; n_total];
    let mut raw_bnd = vec![0.0_f64; n_total];
    let mut pred_fy = vec![0.0_f64; n_total];
    let mut pred_fx = vec![0.0_f64; n_total];

    for s_i in 0..n_total {
        let row = &x_rows[s_i * d..(s_i + 1) * d];
        let mut s0 = y_mean[0];
        let mut s1 = y_mean[1];
        let mut s2 = y_mean[2];
        let mut s3 = y_mean[3];
        for (c, &x_val) in row.iter().enumerate().take(d) {
            let base = c * ADAPTER_OUTPUT_CHANNELS;
            s0 += x_val * w_std[base];
            s1 += x_val * w_std[base + 1];
            s2 += x_val * w_std[base + 2];
            s3 += x_val * w_std[base + 3];
        }
        raw_fg[s_i] = s0;
        raw_bnd[s_i] = s1;
        pred_fy[s_i] = s2.clamp(-1.0, 1.0);
        pred_fx[s_i] = s3.clamp(-1.0, 1.0);
    }

    let fg_labels_f64: Vec<f64> = y_targets.iter().map(|y| y[0]).collect();
    let bnd_labels_f64: Vec<f64> = y_targets.iter().map(|y| y[1]).collect();

    let fg_calibration = if config.platt_calibration {
        fit_platt_calibration(&raw_fg, &fg_labels_f64, &sample_weights)
    } else {
        PlattCalibration::default()
    };

    // For boundary Platt calibration, balance boundary vs non-boundary weights (35% pos / 65% neg)
    // so boundary probabilities remain sharp and selective on cell borders.
    let boundary_calibration = if config.platt_calibration && n_bnd > 0 && n_bnd < n_total {
        let bnd_weights = build_binary_balanced_weights(&bnd_labels_f64, 0.40);
        fit_platt_calibration(&raw_bnd, &bnd_labels_f64, &bnd_weights)
    } else {
        PlattCalibration::default()
    };

    // Compute training diagnostics.
    let train_fg_f1 = compute_binary_f1(
        &raw_fg
            .iter()
            .map(|&s| fg_calibration.apply(s) >= 0.5)
            .collect::<Vec<_>>(),
        &fg_labels_f64.iter().map(|&y| y >= 0.5).collect::<Vec<_>>(),
    );
    let train_boundary_f1 = compute_binary_f1(
        &raw_bnd
            .iter()
            .map(|&s| boundary_calibration.apply(s) >= 0.5)
            .collect::<Vec<_>>(),
        &bnd_labels_f64.iter().map(|&y| y >= 0.5).collect::<Vec<_>>(),
    );
    let train_flow_cosine = compute_flow_cosine(&pred_fy, &pred_fx, &y_targets);

    let source_image_sha256 = config
        .source_image_sha256
        .clone()
        .unwrap_or_else(|| features.sha256_hex());

    let mut metadata = BTreeMap::new();
    metadata.insert("solver".to_string(), "cholesky_ridge_f64".to_string());
    metadata.insert("feature_grid".to_string(), format!("{hf}x{wf}"));
    metadata.insert(
        "label_grid".to_string(),
        format!("{label_height}x{label_width}"),
    );

    let mut artifact = FewShotAdapterArtifact {
        schema_version: ADAPTER_SCHEMA_VERSION.to_string(),
        adapter_sha256: String::new(),
        source_image_sha256,
        feature_dim: d,
        weights,
        bias,
        fg_calibration,
        boundary_calibration,
        train_stats: FewShotTrainStats {
            total_samples: n_total,
            interior_fg_samples: n_int,
            boundary_fg_samples: n_bnd,
            hard_negative_bg_samples: n_hneg,
            far_bg_samples: n_fbg,
            train_fg_f1,
            train_boundary_f1,
            train_flow_cosine,
            cholesky_relative_residual,
            ridge_lambda: config.ridge_lambda,
            metadata,
        },
        instance_count,
        feature_extractor: config.feature_extractor.clone(),
    };
    artifact.adapter_sha256 = artifact.compute_canonical_sha256();

    FewShotAdapter::from_artifact(artifact)
}

/// Run fast linear + calibrated inference on any new FOV feature tensor `[C_feat, Hf, Wf]`
/// and decode separated 2D cell instances via distance- and boundary-guided seeded watershed.
pub fn predict_fewshot_adapter(
    adapter: &FewShotAdapter,
    features: &DenseFeatureMap,
    config: &FewShotPredictConfig,
) -> EngineResult<FewShotPrediction> {
    adapter.artifact.verify_integrity()?;
    features.validate()?;

    let d = adapter.artifact.feature_dim;
    if features.channels != d {
        return Err(EngineError::DimensionMismatch {
            expected: format!("{d} feature channels"),
            actual: format!("{} feature channels", features.channels),
        });
    }
    let hf = features.height;
    let wf = features.width;
    let hw = hf * wf;

    let target_h = config.target_height.unwrap_or(hf);
    let target_w = config.target_width.unwrap_or(wf);
    if target_h == 0 || target_w == 0 {
        return Err(EngineError::InvalidInput(
            "target prediction dimensions must be > 0".to_string(),
        ));
    }
    let target_hw = target_h
        .checked_mul(target_w)
        .ok_or_else(|| EngineError::InvalidInput("target size overflow".into()))?;
    if target_hw > MAX_SPATIAL_PIXELS {
        return Err(EngineError::InvalidInput(format!(
            "target pixel count {target_hw} exceeds limit {MAX_SPATIAL_PIXELS}"
        )));
    }

    let w_fg = &adapter.artifact.weights[0..d];
    let w_bnd = &adapter.artifact.weights[d..2 * d];
    let w_fy = &adapter.artifact.weights[2 * d..3 * d];
    let w_fx = &adapter.artifact.weights[3 * d..4 * d];

    // Accumulate channel-by-channel for cache-friendly linear projection across `[C_feat, Hf, Wf]`.
    let mut acc_fg = vec![adapter.artifact.bias[0]; hw];
    let mut acc_bnd = vec![adapter.artifact.bias[1]; hw];
    let mut acc_fy = vec![adapter.artifact.bias[2]; hw];
    let mut acc_fx = vec![adapter.artifact.bias[3]; hw];

    for c in 0..d {
        let wf_c = w_fg[c];
        let wb_c = w_bnd[c];
        let wy_c = w_fy[c];
        let wx_c = w_fx[c];
        let plane = &features.data[c * hw..(c + 1) * hw];
        for i in 0..hw {
            let x = f64::from(plane[i]);
            acc_fg[i] += wf_c * x;
            acc_bnd[i] += wb_c * x;
            acc_fy[i] += wy_c * x;
            acc_fx[i] += wx_c * x;
        }
    }

    let mut fg_grid = vec![0.0_f32; hw];
    let mut bnd_grid = vec![0.0_f32; hw];
    let mut fy_grid = vec![0.0_f32; hw];
    let mut fx_grid = vec![0.0_f32; hw];

    for i in 0..hw {
        fg_grid[i] = adapter.artifact.fg_calibration.apply(acc_fg[i]) as f32;
        bnd_grid[i] = adapter.artifact.boundary_calibration.apply(acc_bnd[i]) as f32;
        fy_grid[i] = acc_fy[i].clamp(-1.0, 1.0) as f32;
        fx_grid[i] = acc_fx[i].clamp(-1.0, 1.0) as f32;
    }

    let (fg_prob, boundary_prob, flow_y, flow_x) = if target_h == hf && target_w == wf {
        (fg_grid, bnd_grid, fy_grid, fx_grid)
    } else {
        (
            bilinear_resize_f32(&fg_grid, hf, wf, target_h, target_w),
            bilinear_resize_f32(&bnd_grid, hf, wf, target_h, target_w),
            bilinear_resize_f32(&fy_grid, hf, wf, target_h, target_w),
            bilinear_resize_f32(&fx_grid, hf, wf, target_h, target_w),
        )
    };

    let (instance_labels, instance_count) = decode_instances_watershed(
        &fg_prob,
        &boundary_prob,
        &flow_y,
        &flow_x,
        target_h,
        target_w,
        config,
    );

    Ok(FewShotPrediction {
        height: target_h,
        width: target_w,
        fg_prob,
        boundary_prob,
        flow_y,
        flow_x,
        instance_labels,
        instance_count,
    })
}

// ---------------------------------------------------------------------------
// Part 2 — Zero-Click "Prompt-by-Example" SAM 2.1 Auto-Proposer
// ---------------------------------------------------------------------------

/// Single-instance user exemplar supplied to [`propose_prompts_by_example`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ExemplarPrompt {
    /// Exemplar bounding box in image pixel coordinates `(x0, y0, x1, y1)`.
    Box { x0: f32, y0: f32, x1: f32, y1: f32 },
    /// Exemplar binary mask (`0` = background, non-zero = exemplar foreground) in image space.
    Mask {
        width: usize,
        height: usize,
        mask: Vec<u8>,
    },
}

/// Ranked box candidate ready to feed directly into SAM 2.1's prompt decoder.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AutoBoxPrompt {
    pub x0: f32,
    pub y0: f32,
    pub x1: f32,
    pub y1: f32,
    pub score: f32,
}

impl AutoBoxPrompt {
    /// Width of the proposed box (`max(0, x1 - x0)`).
    #[inline]
    pub fn width(&self) -> f32 {
        (self.x1 - self.x0).max(0.0)
    }

    /// Height of the proposed box (`max(0, y1 - y0)`).
    #[inline]
    pub fn height(&self) -> f32 {
        (self.y1 - self.y0).max(0.0)
    }

    /// Axis-aligned Intersection-over-Union with another box.
    pub fn iou(&self, other: &Self) -> f32 {
        let ix0 = self.x0.max(other.x0);
        let iy0 = self.y0.max(other.y0);
        let ix1 = self.x1.min(other.x1);
        let iy1 = self.y1.min(other.y1);
        let iw = (ix1 - ix0).max(0.0);
        let ih = (iy1 - iy0).max(0.0);
        let inter = iw * ih;
        if inter <= 0.0 {
            return 0.0;
        }
        let area_a = self.width() * self.height();
        let area_b = other.width() * other.height();
        let union = area_a + area_b - inter;
        if union <= 0.0 {
            0.0
        } else {
            inter / union
        }
    }
}

/// Configuration for [`propose_prompts_by_example`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PromptByExampleConfig {
    /// Target FOV image width in pixels (coordinate space of exemplar & output boxes).
    pub image_width: usize,
    /// Target FOV image height in pixels (coordinate space of exemplar & output boxes).
    pub image_height: usize,
    /// Use center-weighted elliptical + self-refined foreground pooling (default `true`).
    #[serde(default = "default_true")]
    pub foreground_weighted_pooling: bool,
    /// Minimum cosine similarity threshold in `[-1.0, 1.0]` to emit a proposal (default `0.65`).
    #[serde(default = "default_min_similarity")]
    pub min_similarity: f32,
    /// Box-size-aware NMS IoU suppression threshold (default `0.35`).
    #[serde(default = "default_nms_iou")]
    pub nms_iou_threshold: f32,
    /// Maximum number of ranked box candidates to return (default `256`).
    #[serde(default = "default_max_proposals")]
    pub max_proposals: usize,
    /// Optional explicit local-maximum neighborhood radius in feature-grid cells.
    /// When `None`, automatically derived from the exemplar box size.
    #[serde(default)]
    pub peak_neighborhood_radius: Option<usize>,
    /// Whether to retain the original exemplar location among returned proposals (default `true`).
    #[serde(default = "default_true")]
    pub include_exemplar: bool,
}

fn default_min_similarity() -> f32 {
    0.65
}

fn default_nms_iou() -> f32 {
    0.35
}

fn default_max_proposals() -> usize {
    256
}

impl PromptByExampleConfig {
    /// Convenience constructor for a given `(image_width, image_height)` with defaults.
    pub fn for_image(image_width: usize, image_height: usize) -> Self {
        Self {
            image_width,
            image_height,
            foreground_weighted_pooling: true,
            min_similarity: default_min_similarity(),
            nms_iou_threshold: default_nms_iou(),
            max_proposals: default_max_proposals(),
            peak_neighborhood_radius: None,
            include_exemplar: true,
        }
    }
}

/// Output of [`propose_prompts_by_example`]: ranked box prompts, L2 prototype, and dense map.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PromptByExampleResult {
    /// Ranked SAM 2.1 candidate box prompts sorted by descending cosine similarity `score`.
    pub proposals: Vec<AutoBoxPrompt>,
    /// L2-normalized exemplar prototype vector (`len == embedding.channels`).
    pub prototype: Vec<f32>,
    /// Dense cosine similarity map `[similarity_height * similarity_width]` in `[-1.0, 1.0]`.
    pub similarity_map: Vec<f32>,
    pub similarity_height: usize,
    pub similarity_width: usize,
    /// Normalized exemplar bounding box `[x0, y0, x1, y1]` in image coordinates.
    pub exemplar_box: [f32; 4],
}

/// Zero-click "Prompt-by-Example" SAM 2.1 auto-proposer.
///
/// Given a cached dense image embedding `[C, Hf, Wf]` and a single exemplar bounding box
/// or binary mask:
/// 1. Pools an L2-normalized prototype vector (mean + optional foreground-weighted pooling).
/// 2. Evaluates dense cosine similarity across the full FOV.
/// 3. Detects matched-scale local-maxima peaks with parabolic sub-pixel refinement.
/// 4. Applies box-size-aware NMS and returns ranked [`AutoBoxPrompt`] candidates.
pub fn propose_prompts_by_example(
    embedding: &DenseFeatureMap,
    exemplar: &ExemplarPrompt,
    config: &PromptByExampleConfig,
) -> EngineResult<PromptByExampleResult> {
    embedding.validate()?;
    if config.image_width == 0 || config.image_height == 0 {
        return Err(EngineError::EmptyData(
            "PromptByExampleConfig image dimensions must be > 0".to_string(),
        ));
    }
    if !config.min_similarity.is_finite() || !(-1.0..=1.0).contains(&config.min_similarity) {
        return Err(EngineError::InvalidInput(format!(
            "min_similarity must be in [-1.0, 1.0], got {}",
            config.min_similarity
        )));
    }
    if !config.nms_iou_threshold.is_finite() || !(0.0..=1.0).contains(&config.nms_iou_threshold) {
        return Err(EngineError::InvalidInput(format!(
            "nms_iou_threshold must be in [0.0, 1.0], got {}",
            config.nms_iou_threshold
        )));
    }

    let c_dim = embedding.channels;
    let hf = embedding.height;
    let wf = embedding.width;
    let hw = hf * wf;
    let img_w = config.image_width as f64;
    let img_h = config.image_height as f64;
    let sx = (wf as f64) / img_w;
    let sy = (hf as f64) / img_h;

    // 1. Precompute per-pixel L2 norms of the embedding map for fast cosine evaluation.
    let mut pixel_norms = vec![0.0_f64; hw];
    for c in 0..c_dim {
        let plane = &embedding.data[c * hw..(c + 1) * hw];
        for i in 0..hw {
            let v = f64::from(plane[i]);
            pixel_norms[i] += v * v;
        }
    }
    for n in &mut pixel_norms {
        *n = det_sqrt(*n);
    }

    // 2. Parse exemplar into image-space box + per-feature-cell pooling weights.
    let (exemplar_box_f64, pool_weights): ([f64; 4], Vec<(usize, f64)>) = match exemplar {
        ExemplarPrompt::Box { x0, y0, x1, y1 } => {
            if !x0.is_finite() || !y0.is_finite() || !x1.is_finite() || !y1.is_finite() {
                return Err(EngineError::InvalidInput(
                    "exemplar box coordinates must be finite".to_string(),
                ));
            }
            let bx0 = f64::from(x0.min(*x1)).clamp(0.0, img_w);
            let by0 = f64::from(y0.min(*y1)).clamp(0.0, img_h);
            let bx1 = f64::from(x0.max(*x1)).clamp(0.0, img_w);
            let by1 = f64::from(y0.max(*y1)).clamp(0.0, img_h);
            if (bx1 - bx0) <= 1e-3 || (by1 - by0) <= 1e-3 {
                return Err(EngineError::InvalidInput(
                    "exemplar box must have positive width and height".to_string(),
                ));
            }

            let fx0 = bx0 * sx;
            let fy0 = by0 * sy;
            let fx1 = bx1 * sx;
            let fy1 = by1 * sy;
            let fcx = 0.5 * (fx0 + fx1);
            let fcy = 0.5 * (fy0 + fy1);
            let rx = (0.42 * (fx1 - fx0)).max(0.5);
            let ry = (0.42 * (fy1 - fy0)).max(0.5);

            let y_start = (det_floor(fy0) as isize).clamp(0, (hf - 1) as isize) as usize;
            let y_end = (det_ceil(fy1) as isize).clamp(1, hf as isize) as usize;
            let x_start = (det_floor(fx0) as isize).clamp(0, (wf - 1) as isize) as usize;
            let x_end = (det_ceil(fx1) as isize).clamp(1, wf as isize) as usize;

            let mut weights = Vec::new();
            for fy in y_start..y_end {
                let cy = (fy as f64) + 0.5;
                for fx in x_start..x_end {
                    let cx = (fx as f64) + 0.5;
                    let idx = fy * wf + fx;
                    if pixel_norms[idx] <= 1e-12 {
                        continue;
                    }
                    let w = if config.foreground_weighted_pooling {
                        let dx = (cx - fcx) / rx;
                        let dy = (cy - fcy) / ry;
                        det_exp(-0.5 * (dx * dx + dy * dy))
                    } else {
                        1.0
                    };
                    weights.push((idx, w));
                }
            }
            if weights.is_empty() {
                let fy = (det_floor(fcy) as isize).clamp(0, (hf - 1) as isize) as usize;
                let fx = (det_floor(fcx) as isize).clamp(0, (wf - 1) as isize) as usize;
                weights.push((fy * wf + fx, 1.0));
            }
            ([bx0, by0, bx1, by1], weights)
        }
        ExemplarPrompt::Mask {
            width,
            height,
            mask,
        } => {
            if *width == 0 || *height == 0 {
                return Err(EngineError::EmptyData(
                    "exemplar mask dimensions must be > 0".to_string(),
                ));
            }
            let m_hw = width
                .checked_mul(*height)
                .ok_or_else(|| EngineError::InvalidInput("exemplar mask overflow".into()))?;
            if mask.len() != m_hw {
                return Err(EngineError::DimensionMismatch {
                    expected: m_hw.to_string(),
                    actual: mask.len().to_string(),
                });
            }

            let mut min_x = *width;
            let mut min_y = *height;
            let mut max_x = 0usize;
            let mut max_y = 0usize;
            let mut cell_counts: BTreeMap<usize, f64> = BTreeMap::new();
            let msx = (wf as f64) / (*width as f64);
            let msy = (hf as f64) / (*height as f64);

            for my in 0..*height {
                let row = my * *width;
                for mx in 0..*width {
                    if mask[row + mx] != 0 {
                        min_x = min_x.min(mx);
                        min_y = min_y.min(my);
                        max_x = max_x.max(mx);
                        max_y = max_y.max(my);
                        let fx = (det_floor(((mx as f64) + 0.5) * msx) as isize)
                            .clamp(0, (wf - 1) as isize) as usize;
                        let fy = (det_floor(((my as f64) + 0.5) * msy) as isize)
                            .clamp(0, (hf - 1) as isize) as usize;
                        *cell_counts.entry(fy * wf + fx).or_insert(0.0) += 1.0;
                    }
                }
            }
            if cell_counts.is_empty() {
                return Err(EngineError::EmptyData(
                    "exemplar mask contains no foreground pixels".to_string(),
                ));
            }

            let scale_x_img = img_w / (*width as f64);
            let scale_y_img = img_h / (*height as f64);
            let bx0 = (min_x as f64) * scale_x_img;
            let by0 = (min_y as f64) * scale_y_img;
            let bx1 = ((max_x + 1) as f64) * scale_x_img;
            let by1 = ((max_y + 1) as f64) * scale_y_img;

            let weights: Vec<(usize, f64)> = cell_counts
                .into_iter()
                .filter(|&(idx, _)| pixel_norms[idx] > 1e-12)
                .collect();
            if weights.is_empty() {
                return Err(EngineError::NumericalError(
                    "exemplar mask maps exclusively to zero-norm embedding cells".to_string(),
                ));
            }
            ([bx0, by0, bx1, by1], weights)
        }
    };

    // 3. Pool L2-normalized exemplar prototype vector (with optional foreground self-refinement).
    let mut proto = pool_l2_prototype(embedding, &pixel_norms, &pool_weights)?;
    if config.foreground_weighted_pooling && pool_weights.len() > 2 {
        let mut refined_weights = Vec::with_capacity(pool_weights.len());
        let mut w_sum = 0.0_f64;
        for &(idx, base_w) in &pool_weights {
            let sim = pixel_cosine_with_proto(embedding, &pixel_norms, idx, &proto).max(0.0);
            let w_new = base_w * sim * sim;
            w_sum += w_new;
            refined_weights.push((idx, w_new));
        }
        if w_sum > 1e-9 {
            if let Ok(refined) = pool_l2_prototype(embedding, &pixel_norms, &refined_weights) {
                proto = refined;
            }
        }
    }

    // 4. Evaluate dense cosine similarity map across the full FOV `[Hf, Wf]`.
    let mut dot_map = vec![0.0_f64; hw];
    for c in 0..c_dim {
        let pc = proto[c];
        if pc == 0.0 {
            continue;
        }
        let plane = &embedding.data[c * hw..(c + 1) * hw];
        for i in 0..hw {
            dot_map[i] += pc * f64::from(plane[i]);
        }
    }

    let mut similarity_map = vec![0.0_f32; hw];
    let mut sim_f64 = vec![0.0_f64; hw];
    for i in 0..hw {
        let n = pixel_norms[i];
        let val = if n > 1e-12 {
            (dot_map[i] / n).clamp(-1.0, 1.0)
        } else {
            0.0
        };
        sim_f64[i] = val;
        similarity_map[i] = val as f32;
    }

    // 5. Box-size-aware matched smoothing for plateau-free local-maxima peak detection.
    let box_w_img = (exemplar_box_f64[2] - exemplar_box_f64[0]).max(1.0);
    let box_h_img = (exemplar_box_f64[3] - exemplar_box_f64[1]).max(1.0);
    let box_w_f = box_w_img * sx;
    let box_h_f = box_h_img * sy;

    let detect_map = if box_w_f > 2.5 || box_h_f > 2.5 {
        let sig_x = (0.25 * box_w_f).clamp(0.5, 6.0);
        let sig_y = (0.25 * box_h_f).clamp(0.5, 6.0);
        let kx = gaussian_kernel_1d(sig_x);
        let ky = gaussian_kernel_1d(sig_y);
        let mut tmp = vec![0.0_f64; hw];
        let mut smoothed = vec![0.0_f64; hw];
        separable_convolve_2d(&sim_f64, hf, wf, &kx, &ky, &mut tmp, &mut smoothed);
        smoothed
    } else {
        sim_f64.clone()
    };

    let radius = config.peak_neighborhood_radius.unwrap_or_else(|| {
        let auto_r = det_round(0.30 * box_w_f.min(box_h_f)) as usize;
        auto_r.clamp(1, 8)
    });

    // Collect local maxima above `min_similarity`.
    struct CandidatePeak {
        box_prompt: AutoBoxPrompt,
        rank_score: f64,
        fy: usize,
        fx: usize,
    }

    let min_sim_f64 = f64::from(config.min_similarity);
    let mut candidates: Vec<CandidatePeak> = Vec::new();
    let half_w = 0.5 * box_w_img;
    let half_h = 0.5 * box_h_img;

    for fy in 0..hf {
        let y0_n = fy.saturating_sub(radius);
        let y1_n = (fy + radius).min(hf - 1);
        for fx in 0..wf {
            let idx = fy * wf + fx;
            let raw_s = sim_f64[idx];
            if raw_s < min_sim_f64 {
                continue;
            }
            let det_s = detect_map[idx];
            let x0_n = fx.saturating_sub(radius);
            let x1_n = (fx + radius).min(wf - 1);

            let mut is_max = true;
            'nbr: for ny in y0_n..=y1_n {
                let nrow = ny * wf;
                for nx in x0_n..=x1_n {
                    if ny == fy && nx == fx {
                        continue;
                    }
                    if detect_map[nrow + nx] > det_s {
                        is_max = false;
                        break 'nbr;
                    }
                }
            }
            if !is_max {
                continue;
            }

            // 1D parabolic sub-pixel refinement on `detect_map`, clamped to [-0.5, 0.5].
            let sub_x = if fx > 0 && fx + 1 < wf {
                parabolic_offset(detect_map[idx - 1], det_s, detect_map[idx + 1])
            } else {
                0.0
            };
            let sub_y = if fy > 0 && fy + 1 < hf {
                parabolic_offset(detect_map[idx - wf], det_s, detect_map[idx + wf])
            } else {
                0.0
            };

            let cx_img = ((fx as f64) + 0.5 + sub_x) / sx;
            let cy_img = ((fy as f64) + 0.5 + sub_y) / sy;

            let bx0 = (cx_img - half_w).clamp(0.0, img_w);
            let by0 = (cy_img - half_h).clamp(0.0, img_h);
            let bx1 = (cx_img + half_w).clamp(0.0, img_w);
            let by1 = (cy_img + half_h).clamp(0.0, img_h);

            // Rank centers ahead of rim pixels on flat similarity plateaus.
            let rank_score = 0.65 * det_s + 0.35 * raw_s;
            candidates.push(CandidatePeak {
                box_prompt: AutoBoxPrompt {
                    x0: bx0 as f32,
                    y0: by0 as f32,
                    x1: bx1 as f32,
                    y1: by1 as f32,
                    score: raw_s as f32,
                },
                rank_score,
                fy,
                fx,
            });
        }
    }

    // Deterministic sort for box-size-aware NMS.
    candidates.sort_by(|a, b| {
        b.rank_score
            .total_cmp(&a.rank_score)
            .then_with(|| b.box_prompt.score.total_cmp(&a.box_prompt.score))
            .then_with(|| a.fy.cmp(&b.fy))
            .then_with(|| a.fx.cmp(&b.fx))
    });

    let exemplar_auto = AutoBoxPrompt {
        x0: exemplar_box_f64[0] as f32,
        y0: exemplar_box_f64[1] as f32,
        x1: exemplar_box_f64[2] as f32,
        y1: exemplar_box_f64[3] as f32,
        score: 1.0,
    };

    // 6. Box-size-aware NMS (IoU threshold + minimum center distance relative to box size).
    let min_center_dist = 0.45 * box_w_img.min(box_h_img);
    let mut kept: Vec<AutoBoxPrompt> = Vec::new();

    for cand in candidates {
        if !config.include_exemplar && cand.box_prompt.iou(&exemplar_auto) >= 0.5 {
            continue;
        }
        let cx_c = 0.5 * f64::from(cand.box_prompt.x0 + cand.box_prompt.x1);
        let cy_c = 0.5 * f64::from(cand.box_prompt.y0 + cand.box_prompt.y1);

        let mut suppressed = false;
        for existing in &kept {
            if cand.box_prompt.iou(existing) > config.nms_iou_threshold {
                suppressed = true;
                break;
            }
            let cx_e = 0.5 * f64::from(existing.x0 + existing.x1);
            let cy_e = 0.5 * f64::from(existing.y0 + existing.y1);
            if det_hypot(cx_c - cx_e, cy_c - cy_e) < min_center_dist {
                suppressed = true;
                break;
            }
        }
        if !suppressed {
            kept.push(cand.box_prompt);
            if kept.len() >= config.max_proposals {
                break;
            }
        }
    }

    // Final deterministic ranking by cosine similarity score descending.
    kept.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.y0.total_cmp(&b.y0))
            .then_with(|| a.x0.total_cmp(&b.x0))
    });

    Ok(PromptByExampleResult {
        proposals: kept,
        prototype: proto.into_iter().map(|v| v as f32).collect(),
        similarity_map,
        similarity_height: hf,
        similarity_width: wf,
        exemplar_box: [
            exemplar_box_f64[0] as f32,
            exemplar_box_f64[1] as f32,
            exemplar_box_f64[2] as f32,
            exemplar_box_f64[3] as f32,
        ],
    })
}

// ---------------------------------------------------------------------------
// Instance Segmentation Evaluation Utility
// ---------------------------------------------------------------------------

/// Instance-level matching metrics (at a specified IoU threshold) plus binary pixel Dice.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct InstanceEvaluationMetrics {
    pub true_positives: usize,
    pub false_positives: usize,
    pub false_negatives: usize,
    pub precision: f64,
    pub recall: f64,
    pub f1: f64,
    pub pixel_dice: f64,
}

/// Evaluate predicted 2D instance labels against ground-truth labels at `iou_threshold`
/// (typically `0.5`) using deterministic one-to-one greedy IoU matching.
pub fn evaluate_instance_segmentation(
    pred_labels: &[u32],
    gt_labels: &[u32],
    iou_threshold: f64,
) -> EngineResult<InstanceEvaluationMetrics> {
    if pred_labels.len() != gt_labels.len() {
        return Err(EngineError::DimensionMismatch {
            expected: gt_labels.len().to_string(),
            actual: pred_labels.len().to_string(),
        });
    }
    if !iou_threshold.is_finite() || !(0.0..=1.0).contains(&iou_threshold) {
        return Err(EngineError::InvalidInput(
            "iou_threshold must be finite in [0.0, 1.0]".to_string(),
        ));
    }

    let mut pred_area: BTreeMap<u32, usize> = BTreeMap::new();
    let mut gt_area: BTreeMap<u32, usize> = BTreeMap::new();
    let mut inter: BTreeMap<(u32, u32), usize> = BTreeMap::new();
    let mut pix_tp = 0usize;
    let mut pix_pred = 0usize;
    let mut pix_gt = 0usize;

    for (&p, &g) in pred_labels.iter().zip(gt_labels.iter()) {
        if p > 0 {
            *pred_area.entry(p).or_insert(0) += 1;
            pix_pred += 1;
        }
        if g > 0 {
            *gt_area.entry(g).or_insert(0) += 1;
            pix_gt += 1;
        }
        if p > 0 && g > 0 {
            *inter.entry((p, g)).or_insert(0) += 1;
            pix_tp += 1;
        }
    }

    let mut pairs: Vec<(f64, u32, u32)> = Vec::new();
    for (&(p, g), &ov) in &inter {
        let union = pred_area[&p] + gt_area[&g] - ov;
        let iou = if union > 0 {
            (ov as f64) / (union as f64)
        } else {
            0.0
        };
        if iou >= iou_threshold {
            pairs.push((iou, p, g));
        }
    }
    pairs.sort_by(|a, b| {
        b.0.total_cmp(&a.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });

    let mut matched_p: BTreeSet<u32> = BTreeSet::new();
    let mut matched_g: BTreeSet<u32> = BTreeSet::new();
    for (_, p, g) in pairs {
        if !matched_p.contains(&p) && !matched_g.contains(&g) {
            matched_p.insert(p);
            matched_g.insert(g);
        }
    }

    let tp = matched_p.len();
    let fp = pred_area.len().saturating_sub(tp);
    let fn_count = gt_area.len().saturating_sub(tp);
    let precision = if tp + fp > 0 {
        (tp as f64) / ((tp + fp) as f64)
    } else {
        0.0
    };
    let recall = if tp + fn_count > 0 {
        (tp as f64) / ((tp + fn_count) as f64)
    } else {
        0.0
    };
    let f1 = if precision + recall > 0.0 {
        2.0 * precision * recall / (precision + recall)
    } else {
        0.0
    };
    let pixel_dice = if pix_pred + pix_gt > 0 {
        (2.0 * (pix_tp as f64)) / ((pix_pred + pix_gt) as f64)
    } else {
        1.0
    };

    Ok(InstanceEvaluationMetrics {
        true_positives: tp,
        false_positives: fp,
        false_negatives: fn_count,
        precision,
        recall,
        f1,
        pixel_dice,
    })
}

// ---------------------------------------------------------------------------
// Internal Linear Algebra: Exact f64 Cholesky Decomposition & Multi-RHS Solve
// ---------------------------------------------------------------------------

/// Compute lower-triangular Cholesky factor `L` such that `L * L^T = A` for SPD `A [n x n]`.
fn cholesky_factorize_lower(a: &[f64], n: usize) -> EngineResult<Vec<f64>> {
    let mut l = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = NeumaierSum::new();
            let row_i = i * n;
            let row_j = j * n;
            for k in 0..j {
                sum.add(l[row_i + k] * l[row_j + k]);
            }
            if i == j {
                let diag = a[row_i + i] - sum.total();
                if !diag.is_finite() || diag <= 1e-15 {
                    return Err(EngineError::NumericalError(format!(
                        "Cholesky factorization failed at pivot {i} (diag={diag:.3e}); increase ridge_lambda"
                    )));
                }
                l[row_i + j] = det_sqrt(diag);
            } else {
                l[row_i + j] = (a[row_i + j] - sum.total()) / l[row_j + j];
            }
        }
    }
    Ok(l)
}

/// Solve `L * L^T * X = B` for `X [n x k_rhs]` given lower-triangular `L [n x n]` and `B [n x k_rhs]`.
fn cholesky_solve_multi_rhs(
    l: &[f64],
    n: usize,
    b: &[f64],
    k_rhs: usize,
) -> EngineResult<Vec<f64>> {
    let mut y = vec![0.0_f64; n * k_rhs];
    // Forward substitution: L * Y = B.
    for i in 0..n {
        let diag = l[i * n + i];
        if diag <= 0.0 || !diag.is_finite() {
            return Err(EngineError::NumericalError(
                "singular Cholesky diagonal during forward substitution".to_string(),
            ));
        }
        for r in 0..k_rhs {
            let mut sum = NeumaierSum::new();
            for j in 0..i {
                sum.add(l[i * n + j] * y[j * k_rhs + r]);
            }
            y[i * k_rhs + r] = (b[i * k_rhs + r] - sum.total()) / diag;
        }
    }

    // Backward substitution: L^T * X = Y.
    let mut x = vec![0.0_f64; n * k_rhs];
    for i in (0..n).rev() {
        let diag = l[i * n + i];
        for r in 0..k_rhs {
            let mut sum = NeumaierSum::new();
            for j in (i + 1)..n {
                sum.add(l[j * n + i] * x[j * k_rhs + r]);
            }
            x[i * k_rhs + r] = (y[i * k_rhs + r] - sum.total()) / diag;
        }
    }

    Ok(x)
}

fn compute_relative_residual(a: &[f64], x: &[f64], b: &[f64], n: usize, k_rhs: usize) -> f64 {
    let mut res_sq = NeumaierSum::new();
    let mut b_sq = NeumaierSum::new();
    for i in 0..n {
        for r in 0..k_rhs {
            let mut ax = NeumaierSum::new();
            for j in 0..n {
                ax.add(a[i * n + j] * x[j * k_rhs + r]);
            }
            let bi = b[i * k_rhs + r];
            let diff = ax.total() - bi;
            res_sq.add(diff * diff);
            b_sq.add(bi * bi);
        }
    }
    let denom = det_sqrt(b_sq.total());
    if denom <= 1e-15 {
        0.0
    } else {
        det_sqrt(res_sq.total()) / denom
    }
}

// ---------------------------------------------------------------------------
// Internal Calibration, Watershed Decoding & Signal-Processing Helpers
// ---------------------------------------------------------------------------

#[inline]
fn sigmoid_f64(z: f64) -> f64 {
    let clamped = z.clamp(-40.0, 40.0);
    1.0 / (1.0 + det_exp(-clamped))
}

/// Fit 1D regularized logistic (Platt) calibration `p = sigmoid(scale * s + shift)`
/// using deterministic 2x2 Newton-Raphson iterations.
fn fit_platt_calibration(scores: &[f64], labels: &[f64], weights: &[f64]) -> PlattCalibration {
    if scores.len() < 4 {
        return PlattCalibration::default();
    }
    // Start near linear ridge scale (raw Ridge outputs ~[0, 1], centered at 0.5).
    let mut scale = 4.0_f64;
    let mut shift = -2.0_f64;
    let reg = 1e-3_f64;

    for _ in 0..16 {
        let mut g0 = NeumaierSum::new();
        let mut g1 = NeumaierSum::new();
        let mut h00 = NeumaierSum::new();
        let mut h01 = NeumaierSum::new();
        let mut h11 = NeumaierSum::new();

        for ((&s, &y), &w) in scores.iter().zip(labels.iter()).zip(weights.iter()) {
            let p = sigmoid_f64(scale * s + shift);
            let err = w * (p - y);
            let v = w * (p * (1.0 - p)).max(1e-9);
            g0.add(err * s);
            g1.add(err);
            h00.add(v * s * s);
            h01.add(v * s);
            h11.add(v);
        }

        let grad0 = g0.total() + reg * (scale - 1.0);
        let grad1 = g1.total() + reg * shift;
        let a = h00.total() + reg;
        let b = h01.total();
        let d = h11.total() + reg;
        let det = a * d - b * b;
        if det.abs() <= 1e-18 || !det.is_finite() {
            break;
        }
        let step_scale = (d * grad0 - b * grad1) / det;
        let step_shift = (-b * grad0 + a * grad1) / det;
        scale = (scale - step_scale).clamp(0.1, 32.0);
        shift = (shift - step_shift).clamp(-32.0, 32.0);
        if det_fabs(step_scale) < 1e-7 && det_fabs(step_shift) < 1e-7 {
            break;
        }
    }

    PlattCalibration {
        scale,
        shift,
        enabled: true,
    }
}

fn build_binary_balanced_weights(labels: &[f64], pos_share: f64) -> Vec<f64> {
    let n_pos = labels.iter().filter(|&&y| y >= 0.5).count();
    let n_neg = labels.len().saturating_sub(n_pos);
    let w_pos = if n_pos > 0 {
        pos_share / (n_pos as f64)
    } else {
        0.0
    };
    let w_neg = if n_neg > 0 {
        (1.0 - pos_share) / (n_neg as f64)
    } else {
        0.0
    };
    labels
        .iter()
        .map(|&y| if y >= 0.5 { w_pos } else { w_neg })
        .collect()
}

fn compute_binary_f1(pred: &[bool], gt: &[bool]) -> f64 {
    let mut tp = 0usize;
    let mut fp = 0usize;
    let mut fn_c = 0usize;
    for (&p, &g) in pred.iter().zip(gt.iter()) {
        match (p, g) {
            (true, true) => tp += 1,
            (true, false) => fp += 1,
            (false, true) => fn_c += 1,
            (false, false) => {}
        }
    }
    let denom = 2 * tp + fp + fn_c;
    if denom == 0 {
        0.0
    } else {
        (2 * tp) as f64 / (denom as f64)
    }
}

fn compute_flow_cosine(
    pred_fy: &[f64],
    pred_fx: &[f64],
    targets: &[[f64; ADAPTER_OUTPUT_CHANNELS]],
) -> f64 {
    let mut acc = NeumaierSum::new();
    let mut count = 0usize;
    for i in 0..targets.len() {
        if targets[i][0] < 0.5 {
            continue;
        }
        let ty = targets[i][2];
        let tx = targets[i][3];
        let t_norm = det_hypot(ty, tx);
        let p_norm = det_hypot(pred_fy[i], pred_fx[i]);
        if t_norm > 1e-6 && p_norm > 1e-6 {
            acc.add((pred_fy[i] * ty + pred_fx[i] * tx) / (p_norm * t_norm));
            count += 1;
        }
    }
    if count == 0 {
        0.0
    } else {
        acc.total() / (count as f64)
    }
}

/// Compute an interior centroid for instance `lbl` (snapping to closest interior pixel
/// if the geometric center falls outside a concave cell).
fn compute_instance_center(pixels: &[usize], width: usize, labels: &[u32], lbl: u32) -> (f64, f64) {
    let mut sy = NeumaierSum::new();
    let mut sx = NeumaierSum::new();
    for &idx in pixels {
        sy.add((idx / width) as f64);
        sx.add((idx % width) as f64);
    }
    let n = pixels.len() as f64;
    let cy = sy.total() / n;
    let cx = sx.total() / n;

    let r_y = det_round(cy) as usize;
    let r_x = det_round(cx) as usize;
    let center_idx = r_y.saturating_mul(width).saturating_add(r_x);
    if center_idx < labels.len() && labels[center_idx] == lbl {
        return (cy, cx);
    }

    // Concave fallback: choose the instance pixel closest to the geometric centroid.
    let mut best_idx = pixels[0];
    let mut best_dist = f64::INFINITY;
    for &idx in pixels {
        let dy = (idx / width) as f64 - cy;
        let dx = (idx % width) as f64 - cx;
        let d2 = dy * dy + dx * dx;
        if d2 < best_dist {
            best_dist = d2;
            best_idx = idx;
        }
    }
    ((best_idx / width) as f64, (best_idx % width) as f64)
}

fn subsample_two_strata(
    a: &mut [usize],
    b: &mut [usize],
    budget: usize,
    rng: &mut crate::math::ChaCha8Rng,
) -> (Vec<usize>, Vec<usize>) {
    if a.len() + b.len() <= budget {
        return (a.to_vec(), b.to_vec());
    }
    deterministic_shuffle(rng, a);
    deterministic_shuffle(rng, b);
    let half = budget / 2;
    let take_b = b.len().min(half);
    let take_a = a.len().min(budget - take_b);
    let extra_b = b.len().saturating_sub(take_b).min(budget - take_a - take_b);
    (a[..take_a].to_vec(), b[..take_b + extra_b].to_vec())
}

fn subsample_two_strata_weighted(
    hard_neg: &mut [usize],
    far_bg: &mut [usize],
    budget: usize,
    hard_share: f64,
    rng: &mut crate::math::ChaCha8Rng,
) -> (Vec<usize>, Vec<usize>) {
    if hard_neg.len() + far_bg.len() <= budget {
        return (hard_neg.to_vec(), far_bg.to_vec());
    }
    deterministic_shuffle(rng, hard_neg);
    deterministic_shuffle(rng, far_bg);
    let target_hard = det_round((budget as f64) * hard_share) as usize;
    let take_hard = hard_neg.len().min(target_hard);
    let take_far = far_bg.len().min(budget - take_hard);
    let extra_hard = hard_neg
        .len()
        .saturating_sub(take_hard)
        .min(budget - take_hard - take_far);
    (
        hard_neg[..take_hard + extra_hard].to_vec(),
        far_bg[..take_far].to_vec(),
    )
}

fn resample_labels_nearest(
    src: &[u32],
    src_h: usize,
    src_w: usize,
    dst_h: usize,
    dst_w: usize,
) -> Vec<u32> {
    let mut out = vec![0u32; dst_h * dst_w];
    let sy = (src_h as f64) / (dst_h as f64);
    let sx = (src_w as f64) / (dst_w as f64);
    for y in 0..dst_h {
        let src_y = (det_floor(((y as f64) + 0.5) * sy) as usize).min(src_h - 1);
        let src_row = src_y * src_w;
        let dst_row = y * dst_w;
        for x in 0..dst_w {
            let src_x = (det_floor(((x as f64) + 0.5) * sx) as usize).min(src_w - 1);
            out[dst_row + x] = src[src_row + src_x];
        }
    }
    out
}

fn resample_mask_nearest(
    src: &[u8],
    src_h: usize,
    src_w: usize,
    dst_h: usize,
    dst_w: usize,
) -> Vec<bool> {
    let mut out = vec![false; dst_h * dst_w];
    let sy = (src_h as f64) / (dst_h as f64);
    let sx = (src_w as f64) / (dst_w as f64);
    for y in 0..dst_h {
        let src_y = (det_floor(((y as f64) + 0.5) * sy) as usize).min(src_h - 1);
        let src_row = src_y * src_w;
        let dst_row = y * dst_w;
        for x in 0..dst_w {
            let src_x = (det_floor(((x as f64) + 0.5) * sx) as usize).min(src_w - 1);
            out[dst_row + x] = src[src_row + src_x] != 0;
        }
    }
    out
}

fn bilinear_resize_f32(
    src: &[f32],
    src_h: usize,
    src_w: usize,
    dst_h: usize,
    dst_w: usize,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; dst_h * dst_w];
    let sy = (src_h as f64) / (dst_h as f64);
    let sx = (src_w as f64) / (dst_w as f64);
    for y in 0..dst_h {
        let fy = (((y as f64) + 0.5) * sy - 0.5).clamp(0.0, (src_h - 1) as f64);
        let y0 = det_floor(fy) as usize;
        let y1 = (y0 + 1).min(src_h - 1);
        let wy = fy - (y0 as f64);
        let row0 = y0 * src_w;
        let row1 = y1 * src_w;
        let dst_row = y * dst_w;
        for x in 0..dst_w {
            let fx = (((x as f64) + 0.5) * sx - 0.5).clamp(0.0, (src_w - 1) as f64);
            let x0 = det_floor(fx) as usize;
            let x1 = (x0 + 1).min(src_w - 1);
            let wx = fx - (x0 as f64);
            let v00 = f64::from(src[row0 + x0]);
            let v01 = f64::from(src[row0 + x1]);
            let v10 = f64::from(src[row1 + x0]);
            let v11 = f64::from(src[row1 + x1]);
            let top = v00 + wx * (v01 - v00);
            let bot = v10 + wx * (v11 - v10);
            out[dst_row + x] = (top + wy * (bot - top)) as f32;
        }
    }
    out
}

/// Deterministic ordered `f64` priority key for `BinaryHeap` (max-heap on `score`, tie-break
/// on smallest pixel index).
#[derive(Clone, Copy, PartialEq)]
struct WatershedNode {
    priority: f64,
    idx: usize,
    label: u32,
}

impl Eq for WatershedNode {}

impl Ord for WatershedNode {
    fn cmp(&self, other: &Self) -> Ordering {
        self.priority
            .total_cmp(&other.priority)
            .then_with(|| other.idx.cmp(&self.idx))
            .then_with(|| other.label.cmp(&self.label))
    }
}

impl PartialOrd for WatershedNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Decode 2D instances from `(fg_prob, boundary_prob, flow_y, flow_x)` via exact 2D Euclidean
/// distance transform + flow-convergence peak seeding + boundary-aware seeded watershed.
fn decode_instances_watershed(
    fg_prob: &[f32],
    boundary_prob: &[f32],
    flow_y: &[f32],
    flow_x: &[f32],
    height: usize,
    width: usize,
    config: &FewShotPredictConfig,
) -> (Vec<u32>, usize) {
    let hw = height * width;
    let mut fg_mask = vec![false; hw];
    let mut core_mask = vec![false; hw];
    for i in 0..hw {
        if fg_prob[i] >= config.fg_threshold {
            fg_mask[i] = true;
            if boundary_prob[i] < config.boundary_threshold {
                core_mask[i] = true;
            }
        }
    }

    // Exact 2D Euclidean distance transform on `core_mask` and `fg_mask`.
    let edt_core = exact_edt_2d(&core_mask, height, width);
    let edt_fg = exact_edt_2d(&fg_mask, height, width);

    // Light 3x3 smoothing of `edt_core` inside `core_mask` to collapse flat distance plateaus.
    let mut seed_score = vec![0.0_f64; hw];
    for y in 0..height {
        for x in 0..width {
            let idx = y * width + x;
            if !core_mask[idx] {
                continue;
            }
            let mut sum = 0.0_f64;
            let mut w_sum = 0.0_f64;
            for dy in -1isize..=1 {
                let ny = y as isize + dy;
                if ny < 0 || ny >= height as isize {
                    continue;
                }
                for dx in -1isize..=1 {
                    let nx = x as isize + dx;
                    if nx < 0 || nx >= width as isize {
                        continue;
                    }
                    let nidx = (ny as usize) * width + (nx as usize);
                    let w = match (dy == 0, dx == 0) {
                        (true, true) => 4.0,
                        (true, false) | (false, true) => 2.0,
                        (false, false) => 1.0,
                    };
                    sum += w * edt_core[nidx];
                    w_sum += w;
                }
            }
            // Inward flow convergence bonus (-div(flow)) reinforces true cell centers.
            let conv_y = if y > 0 && y + 1 < height {
                0.5 * (f64::from(flow_y[idx - width]) - f64::from(flow_y[idx + width]))
            } else {
                0.0
            };
            let conv_x = if x > 0 && x + 1 < width {
                0.5 * (f64::from(flow_x[idx - 1]) - f64::from(flow_x[idx + 1]))
            } else {
                0.0
            };
            let conv = (conv_y + conv_x).max(0.0);
            seed_score[idx] = (sum / w_sum) + 0.35 * conv;
        }
    }

    // Label 4-connected components of `core_mask` so each disconnected core keeps >= 1 seed.
    let (core_cc, num_core_cc) = connected_components_4(&core_mask, height, width);

    // Find local maxima of `seed_score` inside `core_mask`.
    let min_dist = config.min_seed_distance.max(1);
    let mut candidate_seeds: Vec<(f64, usize, u32)> = Vec::new();
    let mut best_per_cc: Vec<(f64, usize)> = vec![(-1.0, usize::MAX); num_core_cc + 1];

    for y in 0..height {
        for x in 0..width {
            let idx = y * width + x;
            let cc = core_cc[idx];
            if cc == 0 {
                continue;
            }
            let sc = seed_score[idx];
            let entry = &mut best_per_cc[cc as usize];
            if sc > entry.0 || (sc == entry.0 && idx < entry.1) {
                *entry = (sc, idx);
            }

            let y0 = y.saturating_sub(min_dist);
            let y1 = (y + min_dist).min(height - 1);
            let x0 = x.saturating_sub(min_dist);
            let x1 = (x + min_dist).min(width - 1);
            let mut is_max = true;
            'check: for ny in y0..=y1 {
                let row = ny * width;
                for nx in x0..=x1 {
                    let nidx = row + nx;
                    if nidx == idx || core_cc[nidx] != cc {
                        continue;
                    }
                    if seed_score[nidx] > sc {
                        is_max = false;
                        break 'check;
                    }
                }
            }
            if is_max && edt_core[idx] >= 1.0 {
                candidate_seeds.push((sc, idx, cc));
            }
        }
    }

    // Ensure every core component has at least its highest-scoring pixel as a candidate seed.
    for (cc_id, &(sc, idx)) in best_per_cc.iter().enumerate().skip(1) {
        if idx != usize::MAX && !candidate_seeds.iter().any(|&(_, i, _)| i == idx) {
            candidate_seeds.push((sc, idx, cc_id as u32));
        }
    }

    candidate_seeds.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    // Suppress seeds within `min_seed_distance` inside the SAME core component.
    let mut labels = vec![0u32; hw];
    let mut seeds: Vec<(usize, u32, u32)> = Vec::new(); // (idx, label, core_cc)
    let mut next_label = 1u32;
    let min_dist_f64 = min_dist as f64;

    for &(_, idx, cc) in &candidate_seeds {
        let sy = (idx / width) as f64;
        let sx = (idx % width) as f64;
        let too_close = seeds.iter().any(|&(other_idx, _, other_cc)| {
            if other_cc != cc {
                return false;
            }
            let oy = (other_idx / width) as f64;
            let ox = (other_idx % width) as f64;
            det_hypot(sy - oy, sx - ox) < min_dist_f64
        });
        if !too_close {
            labels[idx] = next_label;
            seeds.push((idx, next_label, cc));
            next_label += 1;
        }
    }

    // Priority-queue seeded watershed across all foreground pixels.
    let mut heap: BinaryHeap<WatershedNode> = BinaryHeap::new();
    for &(idx, lbl, _) in &seeds {
        let prio = edt_fg[idx] - 2.0 * f64::from(boundary_prob[idx]);
        heap.push(WatershedNode {
            priority: prio,
            idx,
            label: lbl,
        });
    }

    while let Some(node) = heap.pop() {
        let y = node.idx / width;
        let x = node.idx % width;
        let neighbors = [
            (y > 0).then(|| node.idx - width),
            (y + 1 < height).then(|| node.idx + width),
            (x > 0).then(|| node.idx - 1),
            (x + 1 < width).then(|| node.idx + 1),
        ];
        for n in neighbors.into_iter().flatten() {
            if fg_mask[n] && labels[n] == 0 {
                labels[n] = node.label;
                let prio = edt_fg[n] - 2.0 * f64::from(boundary_prob[n]);
                heap.push(WatershedNode {
                    priority: prio,
                    idx: n,
                    label: node.label,
                });
            }
        }
    }

    // Recover any remaining unlabeled foreground connected components (e.g., thin objects).
    let mut q = VecDeque::new();
    for idx in 0..hw {
        if fg_mask[idx] && labels[idx] == 0 {
            let lbl = next_label;
            next_label += 1;
            labels[idx] = lbl;
            q.push_back(idx);
            while let Some(curr) = q.pop_front() {
                let y = curr / width;
                let x = curr % width;
                let neighbors = [
                    (y > 0).then(|| curr - width),
                    (y + 1 < height).then(|| curr + width),
                    (x > 0).then(|| curr - 1),
                    (x + 1 < width).then(|| curr + 1),
                ];
                for n in neighbors.into_iter().flatten() {
                    if fg_mask[n] && labels[n] == 0 {
                        labels[n] = lbl;
                        q.push_back(n);
                    }
                }
            }
        }
    }

    // Filter out specks below `min_instance_area` and relabel deterministically in raster order.
    let mut areas: BTreeMap<u32, usize> = BTreeMap::new();
    for &lbl in &labels {
        if lbl > 0 {
            *areas.entry(lbl).or_insert(0) += 1;
        }
    }
    let mut remap: BTreeMap<u32, u32> = BTreeMap::new();
    let mut clean_next = 1u32;
    for lbl in &mut labels {
        if *lbl == 0 {
            continue;
        }
        if areas.get(lbl).copied().unwrap_or(0) < config.min_instance_area {
            *lbl = 0;
        } else {
            let mapped = *remap.entry(*lbl).or_insert_with(|| {
                let id = clean_next;
                clean_next += 1;
                id
            });
            *lbl = mapped;
        }
    }

    (labels, (clean_next - 1) as usize)
}

fn connected_components_4(mask: &[bool], height: usize, width: usize) -> (Vec<u32>, usize) {
    let hw = height * width;
    let mut cc = vec![0u32; hw];
    let mut next_cc = 1u32;
    let mut q = VecDeque::new();
    for idx in 0..hw {
        if mask[idx] && cc[idx] == 0 {
            let id = next_cc;
            next_cc += 1;
            cc[idx] = id;
            q.push_back(idx);
            while let Some(curr) = q.pop_front() {
                let y = curr / width;
                let x = curr % width;
                let neighbors = [
                    (y > 0).then(|| curr - width),
                    (y + 1 < height).then(|| curr + width),
                    (x > 0).then(|| curr - 1),
                    (x + 1 < width).then(|| curr + 1),
                ];
                for n in neighbors.into_iter().flatten() {
                    if mask[n] && cc[n] == 0 {
                        cc[n] = id;
                        q.push_back(n);
                    }
                }
            }
        }
    }
    (cc, (next_cc - 1) as usize)
}

/// Exact O(H*W) 2D Euclidean Distance Transform (Felzenszwalb & Huttenlocher parabolic envelope).
/// Returns distance from each foreground (`true`) pixel to the nearest background (`false`) pixel.
fn exact_edt_2d(mask: &[bool], height: usize, width: usize) -> Vec<f64> {
    let hw = height * width;
    let inf = 1.0e20_f64;
    let mut grid = vec![0.0_f64; hw];
    for i in 0..hw {
        grid[i] = if mask[i] { inf } else { 0.0 };
    }

    // Pass 1: along columns.
    let mut f_col = vec![0.0_f64; height];
    let mut d_col = vec![0.0_f64; height];
    let mut v = vec![0usize; height.max(width)];
    let mut z = vec![0.0_f64; height.max(width) + 1];

    for x in 0..width {
        for y in 0..height {
            f_col[y] = grid[y * width + x];
        }
        edt_1d(&f_col, &mut d_col, &mut v, &mut z);
        for y in 0..height {
            grid[y * width + x] = d_col[y];
        }
    }

    // Pass 2: along rows.
    let mut d_row = vec![0.0_f64; width];
    for y in 0..height {
        let row = &grid[y * width..(y + 1) * width];
        edt_1d(row, &mut d_row, &mut v, &mut z);
        for x in 0..width {
            grid[y * width + x] = if mask[y * width + x] {
                det_sqrt(d_row[x].max(0.0))
            } else {
                0.0
            };
        }
    }

    grid
}

fn edt_1d(f: &[f64], d: &mut [f64], v: &mut [usize], z: &mut [f64]) {
    let n = f.len();
    if n == 0 {
        return;
    }
    let mut k = 0usize;
    v[0] = 0;
    z[0] = f64::NEG_INFINITY;
    z[1] = f64::INFINITY;

    for q in 1..n {
        let fq = f[q];
        if fq >= 1.0e19 {
            continue;
        }
        loop {
            let vk = v[k];
            let fvk = f[vk];
            let s = if fvk >= 1.0e19 {
                f64::NEG_INFINITY
            } else {
                ((fq + (q * q) as f64) - (fvk + (vk * vk) as f64)) / (2.0 * ((q - vk) as f64))
            };
            if s <= z[k] {
                if k == 0 {
                    v[0] = q;
                    z[0] = f64::NEG_INFINITY;
                    z[1] = f64::INFINITY;
                    break;
                }
                k -= 1;
            } else {
                k += 1;
                v[k] = q;
                z[k] = s;
                z[k + 1] = f64::INFINITY;
                break;
            }
        }
    }

    let mut k_eval = 0usize;
    for (q, d_q) in d.iter_mut().enumerate().take(n) {
        let qf = q as f64;
        while z[k_eval + 1] < qf {
            k_eval += 1;
        }
        let vk = v[k_eval];
        let diff = qf - (vk as f64);
        *d_q = (diff * diff + f[vk]).min(1.0e20);
    }
}

// ---------------------------------------------------------------------------
// Separable 1D Gaussian, Derivative, LoG, and Exact Separable 2D Gabor Kernels
// ---------------------------------------------------------------------------

fn gaussian_kernel_1d(sigma: f64) -> Vec<f64> {
    let radius = (det_ceil(3.0 * sigma) as usize).max(1);
    let mut k = vec![0.0_f64; 2 * radius + 1];
    let inv_2s2 = 1.0 / (2.0 * sigma * sigma);
    let mut sum = NeumaierSum::new();
    for (i, slot) in k.iter_mut().enumerate() {
        let x = (i as isize - radius as isize) as f64;
        let v = det_exp(-x * x * inv_2s2);
        *slot = v;
        sum.add(v);
    }
    let total = sum.total();
    for v in &mut k {
        *v /= total;
    }
    k
}

fn gaussian_d1_kernel_1d(sigma: f64) -> Vec<f64> {
    let radius = (det_ceil(3.0 * sigma) as usize).max(1);
    let s2 = sigma * sigma;
    let inv_2s2 = 1.0 / (2.0 * s2);
    let mut g = vec![0.0_f64; 2 * radius + 1];
    let mut g_sum = NeumaierSum::new();
    for (i, slot) in g.iter_mut().enumerate() {
        let x = (i as isize - radius as isize) as f64;
        let v = det_exp(-x * x * inv_2s2);
        *slot = v;
        g_sum.add(v);
    }
    let norm = g_sum.total();
    let mut k = vec![0.0_f64; 2 * radius + 1];
    for i in 0..k.len() {
        // Correlation convention: derivative along increasing coordinate `dI/dx`.
        let x = (i as isize - radius as isize) as f64;
        k[i] = (x / s2) * (g[i] / norm);
    }
    k
}

fn gaussian_d2_kernel_1d(sigma: f64) -> Vec<f64> {
    let radius = (det_ceil(3.0 * sigma) as usize).max(1);
    let s2 = sigma * sigma;
    let s4 = s2 * s2;
    let inv_2s2 = 1.0 / (2.0 * s2);
    let mut g = vec![0.0_f64; 2 * radius + 1];
    let mut g_sum = NeumaierSum::new();
    for (i, slot) in g.iter_mut().enumerate() {
        let x = (i as isize - radius as isize) as f64;
        let v = det_exp(-x * x * inv_2s2);
        *slot = v;
        g_sum.add(v);
    }
    let norm = g_sum.total();
    let mut k = vec![0.0_f64; 2 * radius + 1];
    let mut mean = NeumaierSum::new();
    for i in 0..k.len() {
        let x = (i as isize - radius as isize) as f64;
        let v = ((x * x - s2) / s4) * (g[i] / norm);
        k[i] = v;
        mean.add(v);
    }
    // Enforce exact zero DC response on truncated support.
    let dc = mean.total() / (k.len() as f64);
    for v in &mut k {
        *v -= dc;
    }
    k
}

fn gabor_1d_kernels(sigma: f64, k_freq: f64) -> (Vec<f64>, Vec<f64>, f64) {
    let radius = (det_ceil(3.0 * sigma) as usize).max(1);
    let len = 2 * radius + 1;
    let inv_2s2 = 1.0 / (2.0 * sigma * sigma);
    let mut g = vec![0.0_f64; len];
    let mut g_sum = NeumaierSum::new();
    for (i, slot) in g.iter_mut().enumerate().take(len) {
        let x = (i as isize - radius as isize) as f64;
        let v = det_exp(-x * x * inv_2s2);
        *slot = v;
        g_sum.add(v);
    }
    let norm = g_sum.total();
    let mut k_re = vec![0.0_f64; len];
    let mut k_im = vec![0.0_f64; len];
    let mut sum_re = NeumaierSum::new();
    for i in 0..len {
        let x = (i as isize - radius as isize) as f64;
        let env = g[i] / norm;
        let re = env * det_cos(k_freq * x);
        let im = env * det_sin(k_freq * x);
        k_re[i] = re;
        k_im[i] = im;
        sum_re.add(re);
    }
    (k_re, k_im, sum_re.total())
}

fn convolve_1d_horizontal(
    src: &[f64],
    height: usize,
    width: usize,
    kernel: &[f64],
    dst: &mut [f64],
) {
    let radius = (kernel.len() / 2) as isize;
    let w_isize = width as isize;
    for y in 0..height {
        let row = y * width;
        for x in 0..width {
            let mut acc = 0.0_f64;
            let xi = x as isize;
            for (ki, &kv) in kernel.iter().enumerate() {
                let sx = (xi + (ki as isize) - radius).clamp(0, w_isize - 1) as usize;
                acc += src[row + sx] * kv;
            }
            dst[row + x] = acc;
        }
    }
}

fn convolve_1d_vertical(src: &[f64], height: usize, width: usize, kernel: &[f64], dst: &mut [f64]) {
    let radius = (kernel.len() / 2) as isize;
    let h_isize = height as isize;
    for y in 0..height {
        let dst_row = &mut dst[y * width..(y + 1) * width];
        dst_row.fill(0.0);
        let yi = y as isize;
        for (ki, &kv) in kernel.iter().enumerate() {
            let sy = (yi + (ki as isize) - radius).clamp(0, h_isize - 1) as usize;
            let src_row = &src[sy * width..(sy + 1) * width];
            for x in 0..width {
                dst_row[x] += src_row[x] * kv;
            }
        }
    }
}

fn separable_convolve_2d(
    src: &[f64],
    height: usize,
    width: usize,
    kx: &[f64],
    ky: &[f64],
    tmp: &mut [f64],
    dst: &mut [f64],
) {
    convolve_1d_horizontal(src, height, width, kx, tmp);
    convolve_1d_vertical(tmp, height, width, ky, dst);
}

fn downsample_plane_f64(src: &[f64], height: usize, width: usize, stride: usize) -> Vec<f32> {
    if stride == 1 {
        return src.iter().map(|&v| v as f32).collect();
    }
    let out_h = height.div_ceil(stride);
    let out_w = width.div_ceil(stride);
    let mut out = Vec::with_capacity(out_h * out_w);
    for oy in 0..out_h {
        let y = (oy * stride).min(height - 1);
        let row = y * width;
        for ox in 0..out_w {
            let x = (ox * stride).min(width - 1);
            out.push(src[row + x] as f32);
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Prompt-by-Example Prototype & Peak Helpers
// ---------------------------------------------------------------------------

fn pool_l2_prototype(
    embedding: &DenseFeatureMap,
    pixel_norms: &[f64],
    weighted_pixels: &[(usize, f64)],
) -> EngineResult<Vec<f64>> {
    let c_dim = embedding.channels;
    let hw = embedding.plane_len();
    let mut proto = vec![0.0_f64; c_dim];

    for c in 0..c_dim {
        let plane = &embedding.data[c * hw..(c + 1) * hw];
        let mut acc = NeumaierSum::new();
        for &(idx, w) in weighted_pixels {
            let norm = pixel_norms[idx];
            if w > 0.0 && norm > 1e-12 {
                acc.add(w * (f64::from(plane[idx]) / norm));
            }
        }
        proto[c] = acc.total();
    }

    let mut norm_sq = NeumaierSum::new();
    for &v in &proto {
        norm_sq.add(v * v);
    }
    let p_norm = det_sqrt(norm_sq.total());
    if p_norm <= 1e-12 || !p_norm.is_finite() {
        return Err(EngineError::NumericalError(
            "exemplar prototype vector has zero norm".to_string(),
        ));
    }
    for v in &mut proto {
        *v /= p_norm;
    }
    Ok(proto)
}

fn pixel_cosine_with_proto(
    embedding: &DenseFeatureMap,
    pixel_norms: &[f64],
    idx: usize,
    proto: &[f64],
) -> f64 {
    let norm = pixel_norms[idx];
    if norm <= 1e-12 {
        return 0.0;
    }
    let hw = embedding.plane_len();
    let mut dot = NeumaierSum::new();
    for (c, &pc) in proto.iter().enumerate() {
        dot.add(pc * f64::from(embedding.data[c * hw + idx]));
    }
    (dot.total() / norm).clamp(-1.0, 1.0)
}

#[inline]
fn parabolic_offset(left: f64, center: f64, right: f64) -> f64 {
    let denom = left - 2.0 * center + right;
    if det_fabs(denom) <= 1e-12 {
        0.0
    } else {
        (0.5 * (left - right) / denom).clamp(-0.5, 0.5)
    }
}

// ---------------------------------------------------------------------------
// Cryptographic Canonicalization Helpers
// ---------------------------------------------------------------------------

#[inline]
fn canonical_f64_bits(v: f64) -> u64 {
    if v == 0.0 {
        0.0_f64.to_bits()
    } else if v.is_nan() {
        f64::NAN.to_bits()
    } else {
        v.to_bits()
    }
}

#[inline]
fn canonical_f32_bits(v: f32) -> u32 {
    if v == 0.0 {
        0.0_f32.to_bits()
    } else if v.is_nan() {
        f32::NAN.to_bits()
    } else {
        v.to_bits()
    }
}

fn update_len_str(hasher: &mut Sha256, s: &str) {
    hasher.update((s.len() as u64).to_le_bytes());
    hasher.update(s.as_bytes());
}

fn update_platt(hasher: &mut Sha256, p: &PlattCalibration) {
    hasher.update([u8::from(p.enabled)]);
    hasher.update(canonical_f64_bits(p.scale).to_le_bytes());
    hasher.update(canonical_f64_bits(p.shift).to_le_bytes());
}

fn constant_time_str_eq(a: &str, b: &str) -> bool {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    if ab.len() != bb.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in ab.iter().zip(bb.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

// ---------------------------------------------------------------------------
// Comprehensive Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::{next_f64_unit, next_normal_f64};
    use std::time::Instant;

    #[derive(Clone, Copy)]
    enum StainKind {
        /// Standard source-domain green fluorescence on dark background.
        StandardFluorescence,
        /// Unseen target-domain dark-magenta chromogenic stain on bright textured tissue
        /// with distracting bright-yellow artifacts.
        UnseenChromogenic,
    }

    struct SyntheticFov {
        channels: usize,
        height: usize,
        width: usize,
        pixels_chw: Vec<f32>,
        labels: Vec<u32>,
        #[allow(dead_code)]
        centers: Vec<(f64, f64, f64)>,
    }

    fn synthesize_stain_fov(
        stain: StainKind,
        height: usize,
        width: usize,
        centers: &[(f64, f64, f64)],
        seed: u64,
    ) -> SyntheticFov {
        let mut rng = deterministic_rng(seed);
        let hw = height * width;
        let channels = 3usize;
        let mut pixels = vec![0.0_f32; channels * hw];
        let mut labels = vec![0u32; hw];

        // Fill background with gentle illumination gradient + noise.
        for y in 0..height {
            let gy = (y as f64) / (height as f64);
            for x in 0..width {
                let gx = (x as f64) / (width as f64);
                let idx = y * width + x;
                let n0 = 0.025 * next_normal_f64(&mut rng);
                let n1 = 0.025 * next_normal_f64(&mut rng);
                let n2 = 0.025 * next_normal_f64(&mut rng);
                let (r, g, b) = match stain {
                    StainKind::StandardFluorescence => (
                        0.06 + 0.03 * gx + n0,
                        0.08 + 0.04 * gy + n1,
                        0.07 + 0.02 * gx + n2,
                    ),
                    StainKind::UnseenChromogenic => (
                        0.84 - 0.05 * gx + n0,
                        0.80 - 0.04 * gy + n1,
                        0.73 - 0.03 * (gx + gy) + n2,
                    ),
                };
                pixels[idx] = r.clamp(0.0, 1.0) as f32;
                pixels[hw + idx] = g.clamp(0.0, 1.0) as f32;
                pixels[2 * hw + idx] = b.clamp(0.0, 1.0) as f32;
            }
        }

        // For the unseen chromogenic stain, inject 4 distracting non-cell artifacts
        // (bright cyan/green spots) so simple luminance or channel-1 thresholding fails.
        if matches!(stain, StainKind::UnseenChromogenic) {
            let distractors = [
                (18.0, 108.0, 6.0),
                (108.0, 18.0, 5.5),
                (64.0, 112.0, 5.0),
                (112.0, 105.0, 5.5),
            ];
            for &(dy_c, dx_c, rad) in &distractors {
                for y in 0..height {
                    for x in 0..width {
                        let d = det_hypot((y as f64) - dy_c, (x as f64) - dx_c);
                        if d <= rad {
                            let idx = y * width + x;
                            let w = det_exp(-0.5 * (d / (0.65 * rad)) * (d / (0.65 * rad)));
                            pixels[idx] =
                                (f64::from(pixels[idx]) - 0.30 * w).clamp(0.0, 1.0) as f32;
                            pixels[hw + idx] =
                                (f64::from(pixels[hw + idx]) + 0.12 * w).clamp(0.0, 1.0) as f32;
                            pixels[2 * hw + idx] =
                                (f64::from(pixels[2 * hw + idx]) + 0.15 * w).clamp(0.0, 1.0) as f32;
                        }
                    }
                }
            }
        }

        // Stamp cells with distinct internal stain, dark/bright membrane rim, and texture.
        for (i, &(cy, cx, rad)) in centers.iter().enumerate() {
            let lbl = (i + 1) as u32;
            let y0 = (det_floor(cy - rad - 1.0) as isize).max(0) as usize;
            let y1 = (det_ceil(cy + rad + 1.0) as isize).min((height - 1) as isize) as usize;
            let x0 = (det_floor(cx - rad - 1.0) as isize).max(0) as usize;
            let x1 = (det_ceil(cx + rad + 1.0) as isize).min((width - 1) as isize) as usize;

            for y in y0..=y1 {
                for x in x0..=x1 {
                    let dy = (y as f64) - cy;
                    let dx = (x as f64) - cx;
                    let d = det_hypot(dy, dx);
                    if d <= rad {
                        let idx = y * width + x;
                        labels[idx] = lbl;
                        let r_norm = d / rad;
                        let rim = det_exp(-((r_norm - 0.88) / 0.14) * ((r_norm - 0.88) / 0.14));
                        let core = (1.0 - r_norm * r_norm).max(0.0);
                        let tex = 0.04 * det_sin(1.4 * dx + 0.9 * dy);
                        let noise = 0.02 * next_normal_f64(&mut rng);
                        let (r, g, b) = match stain {
                            StainKind::StandardFluorescence => (
                                0.12 + 0.10 * core + noise,
                                0.45 + 0.42 * core + 0.10 * rim + tex + noise,
                                0.18 + 0.12 * core + noise,
                            ),
                            StainKind::UnseenChromogenic => (
                                0.44 - 0.18 * rim - 0.06 * core + tex + noise,
                                0.14 - 0.08 * rim + 0.04 * core + noise,
                                0.48 - 0.14 * rim + 0.08 * core - tex + noise,
                            ),
                        };
                        pixels[idx] = r.clamp(0.0, 1.0) as f32;
                        pixels[hw + idx] = g.clamp(0.0, 1.0) as f32;
                        pixels[2 * hw + idx] = b.clamp(0.0, 1.0) as f32;
                    }
                }
            }
        }

        SyntheticFov {
            channels,
            height,
            width,
            pixels_chw: pixels,
            labels,
            centers: centers.to_vec(),
        }
    }

    #[test]
    fn test_fewshot_adapter_five_cells_improves_unseen_stain_over_20pp_under_500ms() {
        let h = 128usize;
        let w = 128usize;
        let feat_cfg = LightweightFeatureConfig {
            sigmas: vec![1.0, 2.5],
            ..LightweightFeatureConfig::default()
        };

        // 1. Pre-train an unadapted source-domain adapter on standard green fluorescence.
        let src_centers = [
            (25.0, 28.0, 8.5),
            (30.0, 86.0, 8.0),
            (66.0, 56.0, 9.0),
            (98.0, 32.0, 8.0),
            (96.0, 92.0, 8.5),
        ];
        let src_fov = synthesize_stain_fov(StainKind::StandardFluorescence, h, w, &src_centers, 11);
        let src_feats = extract_lightweight_multiscale_features(
            src_fov.channels,
            src_fov.height,
            src_fov.width,
            &src_fov.pixels_chw,
            &feat_cfg,
        )
        .expect("source feature extraction");
        let unadapted = fit_fewshot_adapter(
            &src_feats,
            &src_fov.labels,
            h,
            w,
            None,
            &FewShotFitConfig {
                feature_extractor: Some(feat_cfg.clone()),
                ..FewShotFitConfig::default()
            },
        )
        .expect("source adapter fit");

        // 2. Construct unseen-stain Training FOV (only 5 proofread cells!) and Held-out FOV (10 cells).
        let train_centers_5 = [
            (24.0, 26.0, 8.0),
            (28.0, 74.0, 8.5),
            (62.0, 44.0, 8.0),
            (88.0, 28.0, 7.5),
            (84.0, 78.0, 9.0),
        ];
        let train_fov =
            synthesize_stain_fov(StainKind::UnseenChromogenic, h, w, &train_centers_5, 42);

        let heldout_centers_10 = [
            (18.0, 22.0, 7.5),
            (20.0, 54.0, 8.0),
            (26.0, 84.0, 8.5),
            (48.0, 34.0, 8.0),
            (50.0, 68.0, 8.5),
            (56.0, 92.0, 7.5),
            (76.0, 22.0, 8.0),
            (78.0, 52.0, 9.0),
            (92.0, 80.0, 8.0),
            (104.0, 46.0, 7.5),
        ];
        let heldout_fov =
            synthesize_stain_fov(StainKind::UnseenChromogenic, h, w, &heldout_centers_10, 99);

        let train_feats = extract_lightweight_multiscale_features(
            train_fov.channels,
            train_fov.height,
            train_fov.width,
            &train_fov.pixels_chw,
            &feat_cfg,
        )
        .expect("train feature extraction");
        let heldout_feats = extract_lightweight_multiscale_features(
            heldout_fov.channels,
            heldout_fov.height,
            heldout_fov.width,
            &heldout_fov.pixels_chw,
            &feat_cfg,
        )
        .expect("heldout feature extraction");

        // Evaluate unadapted baseline on held-out unseen stain FOV.
        let pred_cfg = FewShotPredictConfig {
            min_seed_distance: 5,
            min_instance_area: 25,
            ..FewShotPredictConfig::default()
        };
        let baseline_pred =
            predict_fewshot_adapter(&unadapted, &heldout_feats, &pred_cfg).expect("baseline pred");
        let baseline_metrics = evaluate_instance_segmentation(
            &baseline_pred.instance_labels,
            &heldout_fov.labels,
            0.5,
        )
        .expect("baseline eval");

        // Fit few-shot adapter on 5 proofread cells and assert latency < 500 ms.
        let fit_cfg = FewShotFitConfig {
            ridge_lambda: 2.0,
            max_train_samples: 2048,
            feature_extractor: Some(feat_cfg.clone()),
            ..FewShotFitConfig::default()
        };
        let t0 = Instant::now();
        let adapted = fit_fewshot_adapter(&train_feats, &train_fov.labels, h, w, None, &fit_cfg)
            .expect("few-shot adapter fit");
        let fit_elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

        assert_eq!(adapted.artifact.instance_count, 5);
        assert!(
            fit_elapsed_ms < 500.0,
            "few-shot adapter fit took {fit_elapsed_ms:.2} ms (limit: < 500 ms)"
        );
        assert!(
            adapted.artifact.train_stats.cholesky_relative_residual < 1e-8,
            "Cholesky residual too large: {:.3e}",
            adapted.artifact.train_stats.cholesky_relative_residual
        );

        // Evaluate adapted model on held-out FOV.
        let t_pred = Instant::now();
        let adapted_pred =
            predict_fewshot_adapter(&adapted, &heldout_feats, &pred_cfg).expect("adapted pred");
        let pred_elapsed_ms = t_pred.elapsed().as_secs_f64() * 1000.0;

        let adapted_metrics =
            evaluate_instance_segmentation(&adapted_pred.instance_labels, &heldout_fov.labels, 0.5)
                .expect("adapted eval");

        let gain_pp = (adapted_metrics.f1 - baseline_metrics.f1) * 100.0;
        eprintln!(
            "[fewshot benchmark] fit={fit_elapsed_ms:.2} ms, pred={pred_elapsed_ms:.2} ms, \
             baseline_F1={:.3}, adapted_F1={:.3}, gain=+{gain_pp:.1} pp, dice={:.3}, \
             flow_cos={:.3}",
            baseline_metrics.f1,
            adapted_metrics.f1,
            adapted_metrics.pixel_dice,
            adapted.artifact.train_stats.train_flow_cosine
        );

        assert!(
            gain_pp >= 20.0,
            "expected >= +20 pp F1 gain over unadapted baseline, got +{gain_pp:.1} pp \
             (baseline={:.3}, adapted={:.3})",
            baseline_metrics.f1,
            adapted_metrics.f1
        );
        assert!(
            adapted_metrics.f1 >= 0.90,
            "expected adapted held-out F1 >= 0.90, got {:.3}",
            adapted_metrics.f1
        );
        assert!(
            adapted.artifact.train_stats.train_flow_cosine >= 0.55,
            "expected positive directional flow alignment, got {:.3}",
            adapted.artifact.train_stats.train_flow_cosine
        );

        // Also test edited_roi_mask scoping (training only inside a cropped ROI still succeeds).
        // Cells 1..3 lie strictly inside y < 74, while cells 4 (y>=80.5) & 5 (y>=75) lie outside.
        let mut roi_mask = vec![0u8; h * w];
        for y in 0..74 {
            for x in 0..96 {
                roi_mask[y * w + x] = 1;
            }
        }
        let roi_adapted = fit_fewshot_adapter(
            &train_feats,
            &train_fov.labels,
            h,
            w,
            Some(&roi_mask),
            &fit_cfg,
        )
        .expect("ROI-scoped fit");
        assert_eq!(roi_adapted.artifact.instance_count, 3);
    }

    #[test]
    fn test_adapter_artifact_deterministic_serialization_sha256_and_size_budget() {
        let h = 64usize;
        let w = 64usize;
        let centers = [(18.0, 20.0, 6.5), (44.0, 42.0, 7.0), (18.0, 46.0, 6.0)];
        let fov = synthesize_stain_fov(StainKind::UnseenChromogenic, h, w, &centers, 777);
        let feat_cfg = LightweightFeatureConfig {
            sigmas: vec![1.0, 2.0],
            ..LightweightFeatureConfig::default()
        };
        let feats =
            extract_lightweight_multiscale_features(fov.channels, h, w, &fov.pixels_chw, &feat_cfg)
                .expect("features");

        let fit_cfg = FewShotFitConfig {
            max_train_samples: 1024,
            seed: 12345,
            feature_extractor: Some(feat_cfg),
            ..FewShotFitConfig::default()
        };

        let adapter_a = fit_fewshot_adapter(&feats, &fov.labels, h, w, None, &fit_cfg).expect("a");
        let adapter_b = fit_fewshot_adapter(&feats, &fov.labels, h, w, None, &fit_cfg).expect("b");

        assert_eq!(adapter_a.artifact.schema_version, ADAPTER_SCHEMA_VERSION);
        assert_eq!(adapter_a.artifact.adapter_sha256.len(), 64);
        assert_eq!(adapter_a.artifact.source_image_sha256.len(), 64);
        assert_eq!(
            adapter_a.artifact.adapter_sha256,
            adapter_b.artifact.adapter_sha256
        );

        let json_a = adapter_a.to_json().expect("json_a");
        let json_b = adapter_b.to_json().expect("json_b");
        assert_eq!(json_a, json_b, "canonical JSON must be byte-identical");
        assert!(
            json_a.len() < MAX_ADAPTER_ARTIFACT_BYTES,
            "artifact JSON {} bytes exceeds 500 KB budget",
            json_a.len()
        );

        let bundle_rel = adapter_a
            .artifact
            .suggested_bundle_path("stain_v1_adapter")
            .expect("valid bundle path");
        assert_eq!(bundle_rel, "adapters/stain_v1_adapter.json");
        assert!(adapter_a
            .artifact
            .suggested_bundle_path("../escape")
            .is_err());

        // Round-trip deserialization produces bit-identical predictions.
        let restored = FewShotAdapter::from_json(&json_a).expect("round-trip restore");
        assert_eq!(restored.artifact, adapter_a.artifact);

        let pred_cfg = FewShotPredictConfig::default();
        let pred_orig = predict_fewshot_adapter(&adapter_a, &feats, &pred_cfg).expect("pred_orig");
        let pred_rest = predict_fewshot_adapter(&restored, &feats, &pred_cfg).expect("pred_rest");
        assert_eq!(pred_orig.fg_prob, pred_rest.fg_prob);
        assert_eq!(pred_orig.boundary_prob, pred_rest.boundary_prob);
        assert_eq!(pred_orig.flow_y, pred_rest.flow_y);
        assert_eq!(pred_orig.flow_x, pred_rest.flow_x);
        assert_eq!(pred_orig.instance_labels, pred_rest.instance_labels);

        // Tampering with a single weight must fail SHA-256 verification.
        let mut tampered = restored.artifact.clone();
        tampered.weights[0] += 1e-6;
        assert!(tampered.verify_integrity().is_err());
        assert!(FewShotAdapter::from_artifact(tampered).is_err());
    }

    #[test]
    fn test_prompt_by_example_recovers_all_exemplars_with_high_recall_and_zero_bg_fp() {
        // Simulate a SAM 2.1 cached dense image embedding [C=64, Hf=64, Wf=64] for a 512x512 FOV.
        let c_dim = 64usize;
        let hf = 64usize;
        let wf = 64usize;
        let hw = hf * wf;
        let img_w = 512usize;
        let img_h = 512usize;

        let mut rng = deterministic_rng(202607);
        let random_unit_vec = |rng: &mut crate::math::ChaCha8Rng| -> Vec<f64> {
            let mut v = vec![0.0_f64; c_dim];
            let mut n2 = 0.0_f64;
            for x in &mut v {
                let g = next_normal_f64(rng);
                *x = g;
                n2 += g * g;
            }
            let n = det_sqrt(n2);
            for x in &mut v {
                *x /= n;
            }
            v
        };

        // Construct orthogonalized target vs background vs distractor class prototypes.
        let target_proto = random_unit_vec(&mut rng);
        let mut bg_proto = random_unit_vec(&mut rng);
        let dot_tb: f64 = target_proto
            .iter()
            .zip(bg_proto.iter())
            .map(|(a, b)| a * b)
            .sum();
        let mut bn2 = 0.0_f64;
        for (b, &t) in bg_proto.iter_mut().zip(target_proto.iter()) {
            *b -= dot_tb * t;
            bn2 += *b * *b;
        }
        let bn = det_sqrt(bn2);
        for b in &mut bg_proto {
            *b /= bn;
        }

        let mut distractor_proto = random_unit_vec(&mut rng);
        let dot_td: f64 = target_proto
            .iter()
            .zip(distractor_proto.iter())
            .map(|(a, b)| a * b)
            .sum();
        let mut dn2 = 0.0_f64;
        for (d, &t) in distractor_proto.iter_mut().zip(target_proto.iter()) {
            *d -= dot_td * t;
            dn2 += *d * *d;
        }
        let dn = det_sqrt(dn2);
        for d in &mut distractor_proto {
            *d /= dn;
        }

        // Fill embedding map with noisy background embeddings.
        let mut data = vec![0.0_f32; c_dim * hw];
        for idx in 0..hw {
            for c in 0..c_dim {
                let val = bg_proto[c] + 0.12 * next_normal_f64(&mut rng);
                data[c * hw + idx] = val as f32;
            }
        }

        // Place 12 matching target instances (size 4x4 in feature space = 32x32 px in image space)
        // plus 3 unrelated distractor objects that must NOT be triggered.
        let target_centers_feat: [(f64, f64); 12] = [
            (8.0, 8.0),
            (8.0, 24.0),
            (8.0, 42.0),
            (10.0, 56.0),
            (24.0, 12.0),
            (24.0, 30.0),
            (26.0, 48.0),
            (40.0, 10.0),
            (40.0, 26.0),
            (42.0, 44.0),
            (54.0, 18.0),
            (54.0, 50.0),
        ];
        let distractor_centers_feat: [(f64, f64); 3] = [(16.0, 16.0), (34.0, 36.0), (52.0, 34.0)];
        let half_rad_f = 2.0_f64;

        let stamp_object = |data: &mut [f32],
                            proto: &[f64],
                            cy: f64,
                            cx: f64,
                            rng: &mut crate::math::ChaCha8Rng| {
            for fy in 0..hf {
                for fx in 0..wf {
                    let d = det_hypot((fy as f64) + 0.5 - cy, (fx as f64) + 0.5 - cx);
                    if d <= half_rad_f {
                        let idx = fy * wf + fx;
                        for c in 0..c_dim {
                            // Small per-instance perturbation.
                            let val = proto[c] + 0.08 * next_normal_f64(rng);
                            data[c * hw + idx] = val as f32;
                        }
                    }
                }
            }
        };

        for &(cy, cx) in &target_centers_feat {
            stamp_object(&mut data, &target_proto, cy, cx, &mut rng);
        }
        for &(cy, cx) in &distractor_centers_feat {
            stamp_object(&mut data, &distractor_proto, cy, cx, &mut rng);
        }

        let embedding = DenseFeatureMap::new(c_dim, hf, wf, data).expect("embedding");

        // Single exemplar bounding box around target #0 (with slight padding to test fg pooling).
        let scale = (img_w as f64) / (wf as f64); // 8.0 px per feature cell
        let (ey, ex) = target_centers_feat[0];
        let box_half_img = (half_rad_f + 0.35) * scale;
        let exemplar = ExemplarPrompt::Box {
            x0: (ex * scale - box_half_img) as f32,
            y0: (ey * scale - box_half_img) as f32,
            x1: (ex * scale + box_half_img) as f32,
            y1: (ey * scale + box_half_img) as f32,
        };

        let pbe_cfg = PromptByExampleConfig {
            min_similarity: 0.65,
            nms_iou_threshold: 0.35,
            ..PromptByExampleConfig::for_image(img_w, img_h)
        };

        let t0 = Instant::now();
        let res =
            propose_prompts_by_example(&embedding, &exemplar, &pbe_cfg).expect("prompt-by-example");
        let pbe_ms = t0.elapsed().as_secs_f64() * 1000.0;

        eprintln!(
            "[prompt-by-example benchmark] time={pbe_ms:.2} ms, proposals={} (expected 12)",
            res.proposals.len()
        );

        // Verify L2-normalized prototype.
        let proto_norm: f64 = det_sqrt(
            res.prototype
                .iter()
                .map(|&v| f64::from(v) * f64::from(v))
                .sum(),
        );
        assert!((proto_norm - 1.0).abs() < 1e-5);

        // Verify >= 0.95 recall on all 12 targets and 0 false positives on background/distractors.
        let mut matched_targets = vec![false; target_centers_feat.len()];
        let mut false_positives = 0usize;

        for prop in &res.proposals {
            let px = 0.5 * f64::from(prop.x0 + prop.x1);
            let py = 0.5 * f64::from(prop.y0 + prop.y1);
            let mut best_ti = None;
            let mut best_dist = f64::INFINITY;
            for (ti, &(ty, tx)) in target_centers_feat.iter().enumerate() {
                let d = det_hypot(px - tx * scale, py - ty * scale);
                if d < best_dist {
                    best_dist = d;
                    best_ti = Some(ti);
                }
            }
            if let Some(ti) = best_ti {
                if best_dist <= 1.2 * box_half_img && !matched_targets[ti] {
                    matched_targets[ti] = true;
                } else {
                    false_positives += 1;
                }
            } else {
                false_positives += 1;
            }
        }

        let recalled = matched_targets.iter().filter(|&&m| m).count();
        let recall = (recalled as f64) / (target_centers_feat.len() as f64);
        assert!(
            recall >= 0.95,
            "expected recall >= 0.95 on 12 targets, got {recall:.3} ({recalled}/12)"
        );
        assert_eq!(
            false_positives, 0,
            "expected 0 false positives on background/distractors, got {false_positives}"
        );

        // Also verify ExemplarPrompt::Mask mode works identically on a binary exemplar mask.
        let mut ex_mask = vec![0u8; img_h * img_w];
        let x0_m = ((ex - half_rad_f) * scale) as usize;
        let x1_m = ((ex + half_rad_f) * scale) as usize;
        let y0_m = ((ey - half_rad_f) * scale) as usize;
        let y1_m = ((ey + half_rad_f) * scale) as usize;
        for y in y0_m..y1_m {
            for x in x0_m..x1_m {
                if det_hypot((y as f64) - ey * scale, (x as f64) - ex * scale) <= half_rad_f * scale
                {
                    ex_mask[y * img_w + x] = 1;
                }
            }
        }
        let mask_res = propose_prompts_by_example(
            &embedding,
            &ExemplarPrompt::Mask {
                width: img_w,
                height: img_h,
                mask: ex_mask,
            },
            &pbe_cfg,
        )
        .expect("mask prompt-by-example");
        assert_eq!(mask_res.proposals.len(), 12);

        // Verify deterministic repeatability & random tie-free ordering.
        let res_repeat =
            propose_prompts_by_example(&embedding, &exemplar, &pbe_cfg).expect("repeat");
        assert_eq!(res.proposals, res_repeat.proposals);
        assert_eq!(res.prototype, res_repeat.prototype);

        // Verify unused helper import doesn't trigger warnings by checking noise range once.
        assert!((0.0..1.0).contains(&next_f64_unit(&mut rng)));
    }

    #[test]
    fn test_fewshot_adapter_coarse_deep_encoder_embedding_upsampling() {
        // Verify SAM2-style coarse embedding [C=128, Hf=32, Wf=32] trained with full-res 128x128 labels
        // and predicted back at 128x128 completes fast and separates touching/nearby cells.
        let c_dim = 128usize;
        let hf = 32usize;
        let wf = 32usize;
        let hw = hf * wf;
        let img_h = 128usize;
        let img_w = 128usize;
        let mut rng = deterministic_rng(9001);

        let mut labels = vec![0u32; img_h * img_w];
        let centers = [
            (28.0, 28.0, 14.0),
            (28.0, 92.0, 14.0),
            (92.0, 32.0, 14.0),
            (92.0, 92.0, 14.0),
        ];
        for (i, &(cy, cx, rad)) in centers.iter().enumerate() {
            let lbl = (i + 1) as u32;
            for y in 0..img_h {
                for x in 0..img_w {
                    if det_hypot((y as f64) - cy, (x as f64) - cx) <= rad {
                        labels[y * img_w + x] = lbl;
                    }
                }
            }
        }

        // Synthesize separable 128-D deep encoder embeddings.
        let mut data = vec![0.0_f32; c_dim * hw];
        for fy in 0..hf {
            for fx in 0..wf {
                let iy = fy * 4 + 2;
                let ix = fx * 4 + 2;
                let is_fg = labels[iy * img_w + ix] > 0;
                let idx = fy * wf + fx;
                for c in 0..c_dim {
                    let signal = if is_fg {
                        if c % 2 == 0 {
                            1.0
                        } else {
                            -0.5
                        }
                    } else if c % 2 == 0 {
                        -0.6
                    } else {
                        0.8
                    };
                    data[c * hw + idx] = (signal + 0.15 * next_normal_f64(&mut rng)) as f32;
                }
            }
        }

        let emb = DenseFeatureMap::new(c_dim, hf, wf, data).expect("emb");
        let t0 = Instant::now();
        let adapter = fit_fewshot_adapter(
            &emb,
            &labels,
            img_h,
            img_w,
            None,
            &FewShotFitConfig {
                ridge_lambda: 5.0,
                max_train_samples: 1024,
                ..FewShotFitConfig::default()
            },
        )
        .expect("coarse fit");
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let max_ms = if cfg!(debug_assertions) {
            3000.0
        } else {
            500.0
        };
        assert!(
            elapsed_ms < max_ms,
            "coarse fit took {elapsed_ms:.2} ms (limit {max_ms:.0} ms)"
        );

        let pred = predict_fewshot_adapter(
            &adapter,
            &emb,
            &FewShotPredictConfig {
                target_height: Some(img_h),
                target_width: Some(img_w),
                min_seed_distance: 8,
                min_instance_area: 60,
                ..FewShotPredictConfig::default()
            },
        )
        .expect("coarse predict");
        assert_eq!(pred.height, img_h);
        assert_eq!(pred.width, img_w);

        let metrics = evaluate_instance_segmentation(&pred.instance_labels, &labels, 0.5)
            .expect("coarse eval");
        assert_eq!(metrics.true_positives, 4);
        assert_eq!(metrics.false_positives, 0);
        assert!(metrics.f1 >= 0.99);
    }
}
