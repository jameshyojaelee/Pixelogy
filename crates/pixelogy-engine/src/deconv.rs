//! Pure-Rust, `libm`-deterministic 2D & 3D Richardson–Lucy Deconvolution Engine.
//!
//! Features:
//! - Deterministic 1D / 2D / 3D FFT (precomputed `libm` twiddle radix-2 + Bluestein arbitrary-length)
//!   guaranteeing 0-bit drift between native and `wasm32-unknown-unknown`.
//! - Analytical 2D & 3D Gaussian PSF generators.
//! - Analytical 3D Gibson–Lanni scalar optical diffraction PSF generator (NA, emission wavelength,
//!   immersion/coverslip/specimen refractive indices, fluorophore depth, anisotropic voxel pitch)
//!   using cancellation-free optical path difference and `libm::j0`.
//! - Iterative 2D & 3D Richardson–Lucy deconvolution with optional Dey et al. (2006)
//!   Total Variation (TV) regularization, strict non-negativity, reflective/taper boundary
//!   handling, flux-conservation telemetry, and per-iteration convergence/sharpening metrics.

use std::borrow::Cow;
use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::error::{EngineError, EngineResult};
use crate::math::{det_cos, det_exp, det_fabs, det_sin, det_sqrt, NeumaierSum, PI, TAU};

// ---------------------------------------------------------------------------
// 1. Deterministic `libm` 1D / 2D / 3D FFT (Radix-2 + Bluestein)
// ---------------------------------------------------------------------------

struct Radix2Plan {
    n: usize,
    inverse: bool,
    twiddle_re: Vec<f64>,
    twiddle_im: Vec<f64>,
}

impl Radix2Plan {
    fn new(n: usize, inverse: bool) -> Self {
        debug_assert!(n.is_power_of_two());
        let half = n / 2;
        let sign = if inverse { 1.0 } else { -1.0 };
        let mut twiddle_re = Vec::with_capacity(half);
        let mut twiddle_im = Vec::with_capacity(half);
        let inv_n = if n > 0 { 1.0 / (n as f64) } else { 0.0 };
        for j in 0..half {
            let ang = sign * TAU * (j as f64) * inv_n;
            twiddle_re.push(det_cos(ang));
            twiddle_im.push(det_sin(ang));
        }
        Self {
            n,
            inverse,
            twiddle_re,
            twiddle_im,
        }
    }

    fn execute(&self, re: &mut [f64], im: &mut [f64]) {
        let n = self.n;
        debug_assert_eq!(re.len(), n);
        debug_assert_eq!(im.len(), n);
        if n <= 1 {
            return;
        }

        // Bit-reversal permutation
        let mut j = 0usize;
        for i in 1..n {
            let mut bit = n >> 1;
            while (j & bit) != 0 {
                j ^= bit;
                bit >>= 1;
            }
            j ^= bit;
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }

        let mut len = 2usize;
        while len <= n {
            let half = len >> 1;
            let stride = n / len;
            let mut start = 0usize;
            while start < n {
                for k in 0..half {
                    let tw = k * stride;
                    let wr = self.twiddle_re[tw];
                    let wi = self.twiddle_im[tw];
                    let idx1 = start + k;
                    let idx2 = idx1 + half;
                    let tr = wr * re[idx2] - wi * im[idx2];
                    let ti = wr * im[idx2] + wi * re[idx2];
                    re[idx2] = re[idx1] - tr;
                    im[idx2] = im[idx1] - ti;
                    re[idx1] += tr;
                    im[idx1] += ti;
                }
                start += len;
            }
            len <<= 1;
        }

        if self.inverse {
            let inv_n = 1.0 / (n as f64);
            for i in 0..n {
                re[i] *= inv_n;
                im[i] *= inv_n;
            }
        }
    }
}

enum Fft1dPlan {
    Trivial,
    Radix2(Radix2Plan),
    Bluestein {
        n: usize,
        m: usize,
        inverse: bool,
        chirp_re: Vec<f64>,
        chirp_im: Vec<f64>,
        b_fft_re: Vec<f64>,
        b_fft_im: Vec<f64>,
        fwd_m: Radix2Plan,
        inv_m: Radix2Plan,
    },
}

impl Fft1dPlan {
    fn new(n: usize, inverse: bool) -> Self {
        if n <= 1 {
            return Self::Trivial;
        }
        if n.is_power_of_two() {
            return Self::Radix2(Radix2Plan::new(n, inverse));
        }

        let m = (2 * n - 1).next_power_of_two();
        let sign = if inverse { 1.0 } else { -1.0 };
        let mut chirp_re = vec![0.0_f64; n];
        let mut chirp_im = vec![0.0_f64; n];
        for k in 0..n {
            let k2 = ((k as u64) * (k as u64)) % ((2 * n) as u64);
            let ang = sign * PI * (k2 as f64) / (n as f64);
            chirp_re[k] = det_cos(ang);
            chirp_im[k] = det_sin(ang);
        }

        let mut b_fft_re = vec![0.0_f64; m];
        let mut b_fft_im = vec![0.0_f64; m];
        b_fft_re[0] = chirp_re[0];
        b_fft_im[0] = -chirp_im[0];
        for k in 1..n {
            b_fft_re[k] = chirp_re[k];
            b_fft_im[k] = -chirp_im[k];
            b_fft_re[m - k] = chirp_re[k];
            b_fft_im[m - k] = -chirp_im[k];
        }

        let fwd_m = Radix2Plan::new(m, false);
        let inv_m = Radix2Plan::new(m, true);
        fwd_m.execute(&mut b_fft_re, &mut b_fft_im);

        Self::Bluestein {
            n,
            m,
            inverse,
            chirp_re,
            chirp_im,
            b_fft_re,
            b_fft_im,
            fwd_m,
            inv_m,
        }
    }

    fn execute(
        &self,
        re: &mut [f64],
        im: &mut [f64],
        scratch_re: &mut [f64],
        scratch_im: &mut [f64],
    ) {
        match self {
            Self::Trivial => {}
            Self::Radix2(plan) => plan.execute(re, im),
            Self::Bluestein {
                n,
                m,
                inverse,
                chirp_re,
                chirp_im,
                b_fft_re,
                b_fft_im,
                fwd_m,
                inv_m,
            } => {
                let a_re = &mut scratch_re[..*m];
                let a_im = &mut scratch_im[..*m];
                a_re.fill(0.0);
                a_im.fill(0.0);
                for k in 0..*n {
                    a_re[k] = re[k] * chirp_re[k] - im[k] * chirp_im[k];
                    a_im[k] = re[k] * chirp_im[k] + im[k] * chirp_re[k];
                }
                fwd_m.execute(a_re, a_im);
                for i in 0..*m {
                    let tr = a_re[i] * b_fft_re[i] - a_im[i] * b_fft_im[i];
                    let ti = a_re[i] * b_fft_im[i] + a_im[i] * b_fft_re[i];
                    a_re[i] = tr;
                    a_im[i] = ti;
                }
                inv_m.execute(a_re, a_im);
                let scale = if *inverse { 1.0 / (*n as f64) } else { 1.0 };
                for k in 0..*n {
                    let tr = a_re[k] * chirp_re[k] - a_im[k] * chirp_im[k];
                    let ti = a_re[k] * chirp_im[k] + a_im[k] * chirp_re[k];
                    re[k] = tr * scale;
                    im[k] = ti * scale;
                }
            }
        }
    }

    fn scratch_len(&self) -> usize {
        match self {
            Self::Bluestein { m, .. } => *m,
            _ => 0,
        }
    }
}

/// Deterministic 1D FFT (radix-2 + Bluestein arbitrary length) using `libm::{sin, cos}`.
pub fn fft_1d(re: &mut [f64], im: &mut [f64], inverse: bool) -> EngineResult<()> {
    if re.len() != im.len() {
        return Err(EngineError::DimensionMismatch {
            expected: re.len().to_string(),
            actual: im.len().to_string(),
        });
    }
    let plan = Fft1dPlan::new(re.len(), inverse);
    let mut s_re = vec![0.0_f64; plan.scratch_len()];
    let mut s_im = vec![0.0_f64; plan.scratch_len()];
    plan.execute(re, im, &mut s_re, &mut s_im);
    Ok(())
}

/// Deterministic 2D FFT (row-major `height x width`) using `libm::{sin, cos}`.
pub fn fft_2d(
    re: &mut [f64],
    im: &mut [f64],
    width: usize,
    height: usize,
    inverse: bool,
) -> EngineResult<()> {
    fft_3d(re, im, width, height, 1, inverse)
}

/// Deterministic 3D FFT (`depth x height x width`, index `(z * height + y) * width + x`)
/// using `libm::{sin, cos}`.
pub fn fft_3d(
    re: &mut [f64],
    im: &mut [f64],
    width: usize,
    height: usize,
    depth: usize,
    inverse: bool,
) -> EngineResult<()> {
    let expected = width
        .checked_mul(height)
        .and_then(|n| n.checked_mul(depth))
        .ok_or_else(|| EngineError::InvalidInput("3D FFT dimensions overflow usize".into()))?;
    if re.len() != expected || im.len() != expected {
        return Err(EngineError::DimensionMismatch {
            expected: format!("{width}x{height}x{depth} ({expected})"),
            actual: format!("re={}, im={}", re.len(), im.len()),
        });
    }
    if expected == 0 {
        return Ok(());
    }

    let plan_x = Fft1dPlan::new(width, inverse);
    let plan_y = Fft1dPlan::new(height, inverse);
    let plan_z = Fft1dPlan::new(depth, inverse);
    let max_scratch = plan_x
        .scratch_len()
        .max(plan_y.scratch_len())
        .max(plan_z.scratch_len());
    let mut s_re = vec![0.0_f64; max_scratch];
    let mut s_im = vec![0.0_f64; max_scratch];

    let slice_stride = width * height;

    // 1. Along X
    if width > 1 {
        for z in 0..depth {
            let z_base = z * slice_stride;
            for y in 0..height {
                let row = z_base + y * width;
                plan_x.execute(
                    &mut re[row..row + width],
                    &mut im[row..row + width],
                    &mut s_re,
                    &mut s_im,
                );
            }
        }
    }

    // 2. Along Y
    if height > 1 {
        let mut col_re = vec![0.0_f64; height];
        let mut col_im = vec![0.0_f64; height];
        for z in 0..depth {
            let z_base = z * slice_stride;
            for x in 0..width {
                for y in 0..height {
                    let idx = z_base + y * width + x;
                    col_re[y] = re[idx];
                    col_im[y] = im[idx];
                }
                plan_y.execute(&mut col_re, &mut col_im, &mut s_re, &mut s_im);
                for y in 0..height {
                    let idx = z_base + y * width + x;
                    re[idx] = col_re[y];
                    im[idx] = col_im[y];
                }
            }
        }
    }

    // 3. Along Z
    if depth > 1 {
        let mut pil_re = vec![0.0_f64; depth];
        let mut pil_im = vec![0.0_f64; depth];
        for y in 0..height {
            let y_base = y * width;
            for x in 0..width {
                let xy = y_base + x;
                for z in 0..depth {
                    let idx = z * slice_stride + xy;
                    pil_re[z] = re[idx];
                    pil_im[z] = im[idx];
                }
                plan_z.execute(&mut pil_re, &mut pil_im, &mut s_re, &mut s_im);
                for z in 0..depth {
                    let idx = z * slice_stride + xy;
                    re[idx] = pil_re[z];
                    im[idx] = pil_im[z];
                }
            }
        }
    }

    Ok(())
}

// Reusable 3D FFT executor for iterative RL loops (avoids re-allocating plans & buffers each step).
struct Fft3dWorkspace {
    width: usize,
    height: usize,
    depth: usize,
    fwd_x: Fft1dPlan,
    fwd_y: Fft1dPlan,
    fwd_z: Fft1dPlan,
    inv_x: Fft1dPlan,
    inv_y: Fft1dPlan,
    inv_z: Fft1dPlan,
    col_re: Vec<f64>,
    col_im: Vec<f64>,
    pil_re: Vec<f64>,
    pil_im: Vec<f64>,
    s_re: Vec<f64>,
    s_im: Vec<f64>,
}

impl Fft3dWorkspace {
    fn new(width: usize, height: usize, depth: usize) -> Self {
        let fwd_x = Fft1dPlan::new(width, false);
        let fwd_y = Fft1dPlan::new(height, false);
        let fwd_z = Fft1dPlan::new(depth, false);
        let inv_x = Fft1dPlan::new(width, true);
        let inv_y = Fft1dPlan::new(height, true);
        let inv_z = Fft1dPlan::new(depth, true);
        let max_scratch = fwd_x
            .scratch_len()
            .max(fwd_y.scratch_len())
            .max(fwd_z.scratch_len())
            .max(inv_x.scratch_len())
            .max(inv_y.scratch_len())
            .max(inv_z.scratch_len());
        Self {
            width,
            height,
            depth,
            fwd_x,
            fwd_y,
            fwd_z,
            inv_x,
            inv_y,
            inv_z,
            col_re: vec![0.0_f64; height],
            col_im: vec![0.0_f64; height],
            pil_re: vec![0.0_f64; depth],
            pil_im: vec![0.0_f64; depth],
            s_re: vec![0.0_f64; max_scratch],
            s_im: vec![0.0_f64; max_scratch],
        }
    }

    fn execute(&mut self, re: &mut [f64], im: &mut [f64], inverse: bool) {
        let (plan_x, plan_y, plan_z) = if inverse {
            (&self.inv_x, &self.inv_y, &self.inv_z)
        } else {
            (&self.fwd_x, &self.fwd_y, &self.fwd_z)
        };
        let w = self.width;
        let h = self.height;
        let d = self.depth;
        let slice_stride = w * h;

        if w > 1 {
            for z in 0..d {
                let z_base = z * slice_stride;
                for y in 0..h {
                    let row = z_base + y * w;
                    plan_x.execute(
                        &mut re[row..row + w],
                        &mut im[row..row + w],
                        &mut self.s_re,
                        &mut self.s_im,
                    );
                }
            }
        }

        if h > 1 {
            for z in 0..d {
                let z_base = z * slice_stride;
                for x in 0..w {
                    for y in 0..h {
                        let idx = z_base + y * w + x;
                        self.col_re[y] = re[idx];
                        self.col_im[y] = im[idx];
                    }
                    plan_y.execute(
                        &mut self.col_re,
                        &mut self.col_im,
                        &mut self.s_re,
                        &mut self.s_im,
                    );
                    for y in 0..h {
                        let idx = z_base + y * w + x;
                        re[idx] = self.col_re[y];
                        im[idx] = self.col_im[y];
                    }
                }
            }
        }

        if d > 1 {
            for y in 0..h {
                let y_base = y * w;
                for x in 0..w {
                    let xy = y_base + x;
                    for z in 0..d {
                        let idx = z * slice_stride + xy;
                        self.pil_re[z] = re[idx];
                        self.pil_im[z] = im[idx];
                    }
                    plan_z.execute(
                        &mut self.pil_re,
                        &mut self.pil_im,
                        &mut self.s_re,
                        &mut self.s_im,
                    );
                    for z in 0..d {
                        let idx = z * slice_stride + xy;
                        re[idx] = self.pil_re[z];
                        im[idx] = self.pil_im[z];
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Analytical Gaussian (2D/3D) & Gibson–Lanni (3D Optical) PSF Generators
// ---------------------------------------------------------------------------

/// Physical parameters for the Gibson–Lanni (1991) scalar diffraction 3D optical PSF model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GibsonLanniPsfParams {
    /// Lateral kernel width in voxels (odd recommended, e.g., 15).
    #[serde(default = "default_psf_xy")]
    pub size_x: usize,
    /// Lateral kernel height in voxels (odd recommended, e.g., 15).
    #[serde(default = "default_psf_xy")]
    pub size_y: usize,
    /// Axial kernel depth in Z slices (odd recommended, e.g., 15).
    #[serde(default = "default_psf_z")]
    pub size_z: usize,
    /// Objective numerical aperture (e.g. `1.4` oil, `1.2` water, `0.75` air).
    #[serde(default = "default_na")]
    pub na: f64,
    /// Emission wavelength in nanometers (e.g. `520.0`).
    #[serde(default = "default_wavelength_nm")]
    pub wavelength_nm: f64,
    /// Actual immersion medium refractive index (e.g. `1.518` oil).
    #[serde(default = "default_ni")]
    pub ni: f64,
    /// Design immersion medium refractive index (defaults to `1.518`).
    #[serde(default = "default_ni")]
    pub ni0: f64,
    /// Specimen refractive index (e.g. `1.33` aqueous / `1.47` mounting medium).
    #[serde(default = "default_ns")]
    pub ns: f64,
    /// Actual coverslip refractive index (`1.525` standard #1.5 borosilicate).
    #[serde(default = "default_ng")]
    pub ng: f64,
    /// Design coverslip refractive index (`1.525`).
    #[serde(default = "default_ng")]
    pub ng0: f64,
    /// Actual coverslip thickness in µm (`170.0`).
    #[serde(default = "default_tg_um")]
    pub tg_um: f64,
    /// Design coverslip thickness in µm (`170.0`).
    #[serde(default = "default_tg_um")]
    pub tg0_um: f64,
    /// Design immersion working distance in µm (`150.0`).
    #[serde(default = "default_ti0_um")]
    pub ti0_um: f64,
    /// Fluorophore depth below coverslip in µm (`0.0` = diffraction-limited at coverslip).
    #[serde(default)]
    pub particle_depth_um: f64,
    /// Lateral voxel spacing along X in µm.
    #[serde(default = "default_dxy_um")]
    pub dx_um: f64,
    /// Lateral voxel spacing along Y in µm.
    #[serde(default = "default_dxy_um")]
    pub dy_um: f64,
    /// Axial voxel spacing along Z in µm.
    #[serde(default = "default_dz_um")]
    pub dz_um: f64,
    /// Radial pupil quadrature samples in `[0, 1]` (default `64`).
    #[serde(default = "default_pupil_samples")]
    pub num_pupil_samples: usize,
}

fn default_psf_xy() -> usize {
    15
}
fn default_psf_z() -> usize {
    15
}
fn default_na() -> f64 {
    1.4
}
fn default_wavelength_nm() -> f64 {
    520.0
}
fn default_ni() -> f64 {
    1.518
}
fn default_ns() -> f64 {
    1.33
}
fn default_ng() -> f64 {
    1.525
}
fn default_tg_um() -> f64 {
    170.0
}
fn default_ti0_um() -> f64 {
    150.0
}
fn default_dxy_um() -> f64 {
    0.1
}
fn default_dz_um() -> f64 {
    0.25
}
fn default_pupil_samples() -> usize {
    64
}

impl Default for GibsonLanniPsfParams {
    fn default() -> Self {
        Self {
            size_x: default_psf_xy(),
            size_y: default_psf_xy(),
            size_z: default_psf_z(),
            na: default_na(),
            wavelength_nm: default_wavelength_nm(),
            ni: default_ni(),
            ni0: default_ni(),
            ns: default_ns(),
            ng: default_ng(),
            ng0: default_ng(),
            tg_um: default_tg_um(),
            tg0_um: default_tg_um(),
            ti0_um: default_ti0_um(),
            particle_depth_um: 0.0,
            dx_um: default_dxy_um(),
            dy_um: default_dxy_um(),
            dz_um: default_dz_um(),
            num_pupil_samples: default_pupil_samples(),
        }
    }
}

/// Declarative PSF specification for JSON / WASM deconvolution calls.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PsfSpec {
    Gaussian2d {
        size_x: usize,
        size_y: usize,
        sigma_x: f64,
        sigma_y: f64,
    },
    Gaussian3d {
        size_x: usize,
        size_y: usize,
        size_z: usize,
        sigma_x: f64,
        sigma_y: f64,
        sigma_z: f64,
    },
    GibsonLanni3d(GibsonLanniPsfParams),
}

/// Generate a unit-sum 2D Gaussian PSF centered at `(width / 2, height / 2)`.
pub fn generate_gaussian_psf_2d(
    width: usize,
    height: usize,
    sigma_x: f64,
    sigma_y: f64,
) -> EngineResult<Vec<f64>> {
    generate_gaussian_psf_3d(width, height, 1, sigma_x, sigma_y, 1.0)
}

/// Generate a unit-sum 3D Gaussian PSF centered at `(width / 2, height / 2, depth / 2)`.
pub fn generate_gaussian_psf_3d(
    width: usize,
    height: usize,
    depth: usize,
    sigma_x: f64,
    sigma_y: f64,
    sigma_z: f64,
) -> EngineResult<Vec<f64>> {
    let total = width
        .checked_mul(height)
        .and_then(|n| n.checked_mul(depth))
        .filter(|&n| n > 0)
        .ok_or_else(|| {
            EngineError::InvalidInput(format!("invalid PSF dimensions {width}x{height}x{depth}"))
        })?;
    if !sigma_x.is_finite()
        || !sigma_y.is_finite()
        || !sigma_z.is_finite()
        || sigma_x <= 0.0
        || sigma_y <= 0.0
        || sigma_z <= 0.0
    {
        return Err(EngineError::InvalidInput(
            "Gaussian PSF sigmas must be finite and > 0".into(),
        ));
    }

    let cx = (width / 2) as f64;
    let cy = (height / 2) as f64;
    let cz = (depth / 2) as f64;
    let inv_2sx2 = 1.0 / (2.0 * sigma_x * sigma_x);
    let inv_2sy2 = 1.0 / (2.0 * sigma_y * sigma_y);
    let inv_2sz2 = 1.0 / (2.0 * sigma_z * sigma_z);

    let mut psf = vec![0.0_f64; total];
    let mut sum = NeumaierSum::new();
    let slice_stride = width * height;
    for z in 0..depth {
        let dz = (z as f64) - cz;
        let ez = if depth > 1 { dz * dz * inv_2sz2 } else { 0.0 };
        for y in 0..height {
            let dy = (y as f64) - cy;
            let ey = if height > 1 { dy * dy * inv_2sy2 } else { 0.0 };
            let row = z * slice_stride + y * width;
            for x in 0..width {
                let dx = (x as f64) - cx;
                let ex = if width > 1 { dx * dx * inv_2sx2 } else { 0.0 };
                let val = det_exp(-(ex + ey + ez));
                psf[row + x] = val;
                sum.add(val);
            }
        }
    }

    let total_sum = sum.total();
    if total_sum <= 0.0 || !total_sum.is_finite() {
        return Err(EngineError::NumericalError(
            "Gaussian PSF sum collapsed to zero".into(),
        ));
    }
    let inv = 1.0 / total_sum;
    for v in &mut psf {
        *v *= inv;
    }
    Ok(psf)
}

/// Cancellation-free evaluation of `sqrt(n^2 - s^2) - n = -s^2 / (sqrt(n^2 - s^2) + n)`.
#[inline]
fn opd_slab_delta(n: f64, s2: f64) -> f64 {
    let rad = (n * n - s2).max(0.0);
    -s2 / (det_sqrt(rad) + n)
}

/// Generate a unit-sum 3D optical PSF using the Gibson–Lanni (1991) scalar diffraction integral:
///
/// `PSF(r, dz) = | integral_0^{rho_max} J_0(k0 * NA * r * rho) * exp(i * k0 * OPD(rho, dz)) * T(rho) * rho d rho |^2`
///
/// Uses exact cancellation-free OPD centered at paraxial focus and `libm::j0` for 0-bit
/// native <-> WASM determinism.
pub fn generate_gibson_lanni_psf_3d(params: &GibsonLanniPsfParams) -> EngineResult<Vec<f64>> {
    let w = params.size_x;
    let h = params.size_y;
    let d = params.size_z;
    let total = w
        .checked_mul(h)
        .and_then(|n| n.checked_mul(d))
        .filter(|&n| n > 0)
        .ok_or_else(|| {
            EngineError::InvalidInput(format!("invalid Gibson-Lanni PSF dimensions {w}x{h}x{d}"))
        })?;

    let positive_checks = [
        ("na", params.na),
        ("wavelength_nm", params.wavelength_nm),
        ("ni", params.ni),
        ("ni0", params.ni0),
        ("ns", params.ns),
        ("ng", params.ng),
        ("ng0", params.ng0),
        ("dx_um", params.dx_um),
        ("dy_um", params.dy_um),
        ("dz_um", params.dz_um),
    ];
    for (name, val) in positive_checks {
        if !val.is_finite() || val <= 0.0 {
            return Err(EngineError::InvalidInput(format!(
                "Gibson-Lanni parameter `{name}` must be finite and > 0 (got {val})"
            )));
        }
    }
    let nonneg_checks = [
        ("tg_um", params.tg_um),
        ("tg0_um", params.tg0_um),
        ("ti0_um", params.ti0_um),
        ("particle_depth_um", params.particle_depth_um),
    ];
    for (name, val) in nonneg_checks {
        if !val.is_finite() || val < 0.0 {
            return Err(EngineError::InvalidInput(format!(
                "Gibson-Lanni parameter `{name}` must be finite and >= 0 (got {val})"
            )));
        }
    }

    let lambda_um = params.wavelength_nm * 1e-3;
    let k0 = TAU / lambda_um;
    let na = params.na;
    let m = params.num_pupil_samples.clamp(16, 512);

    // Propagating pupil limit across immersion and coverslip media (blocks TIR rays cleanly).
    let max_n_prop = params.ni.min(params.ni0).min(params.ng).min(params.ng0);
    let rho_max = (max_n_prop / na).min(1.0);
    if rho_max <= 0.0 {
        return Err(EngineError::InvalidInput(
            "effective Gibson-Lanni pupil radius <= 0".into(),
        ));
    }

    let d_rho = rho_max / (m as f64);
    let mut rhos = Vec::with_capacity(m);
    let mut base_weights = Vec::with_capacity(m);
    let mut static_opd = Vec::with_capacity(m);
    let mut defocus_slope = Vec::with_capacity(m);

    // Paraxial focal immersion thickness so PSF peak is centered at delta_z = 0
    let ti_focus = params.ni
        * (params.ti0_um / params.ni0
            - params.particle_depth_um / params.ns
            - params.tg_um / params.ng
            + params.tg0_um / params.ng0);

    for j in 0..m {
        let rho = ((j as f64) + 0.5) * d_rho;
        let s = na * rho;
        let s2 = s * s;

        // Evanescent attenuation for supercritical specimen rays (NA * rho > ns) at depth zp > 0
        let (spec_opd, atten) = if s < params.ns {
            (
                params.particle_depth_um * opd_slab_delta(params.ns, s2),
                1.0,
            )
        } else {
            let decay = if params.particle_depth_um > 0.0 {
                det_exp(
                    -k0 * params.particle_depth_um
                        * det_sqrt((s2 - params.ns * params.ns).max(0.0)),
                )
            } else {
                1.0
            };
            (-params.particle_depth_um * params.ns, decay)
        };

        let glass_opd = params.tg_um * opd_slab_delta(params.ng, s2)
            - params.tg0_um * opd_slab_delta(params.ng0, s2);
        let imm_slope = opd_slab_delta(params.ni, s2);
        let imm_static = ti_focus * imm_slope - params.ti0_um * opd_slab_delta(params.ni0, s2);

        rhos.push(rho);
        base_weights.push(rho * d_rho * atten);
        static_opd.push(spec_opd + glass_opd + imm_static);
        defocus_slope.push(imm_slope);
    }

    let cx = (w / 2) as isize;
    let cy = (h / 2) as isize;
    let cz = (d / 2) as isize;

    // Deduplicate physical radii across the XY grid (exploits 4x/8x symmetry in O(WH log WH)).
    let mut radius_map: BTreeMap<u64, usize> = BTreeMap::new();
    let mut unique_radii: Vec<f64> = Vec::new();
    let mut xy_to_r_idx = vec![0usize; w * h];
    for y in 0..h {
        let dy = ((y as isize - cy) as f64) * params.dy_um;
        for x in 0..w {
            let dx = ((x as isize - cx) as f64) * params.dx_um;
            let r = det_sqrt(dx * dx + dy * dy);
            let key = r.to_bits();
            let r_idx = *radius_map.entry(key).or_insert_with(|| {
                let pos = unique_radii.len();
                unique_radii.push(r);
                pos
            });
            xy_to_r_idx[y * w + x] = r_idx;
        }
    }

    // Precompute weighted J0 table: j0_table[r_idx * m + j] = J0(k0 * NA * r * rho_j) * w_j
    let n_r = unique_radii.len();
    let mut j0_table = vec![0.0_f64; n_r * m];
    for (r_idx, &r) in unique_radii.iter().enumerate() {
        let k_na_r = k0 * na * r;
        let row = r_idx * m;
        for j in 0..m {
            j0_table[row + j] = libm::j0(k_na_r * rhos[j]) * base_weights[j];
        }
    }

    let mut psf = vec![0.0_f64; total];
    let mut sum = NeumaierSum::new();
    let mut cos_phi = vec![0.0_f64; m];
    let mut sin_phi = vec![0.0_f64; m];
    let mut r_intensity = vec![0.0_f64; n_r];
    let slice_stride = w * h;

    for z in 0..d {
        let dz = ((z as isize - cz) as f64) * params.dz_um;
        for j in 0..m {
            let phi = k0 * (static_opd[j] + dz * defocus_slope[j]);
            cos_phi[j] = det_cos(phi);
            sin_phi[j] = det_sin(phi);
        }
        for (r_idx, slot) in r_intensity.iter_mut().enumerate().take(n_r) {
            let row = r_idx * m;
            let mut acc_re = 0.0_f64;
            let mut acc_im = 0.0_f64;
            for j in 0..m {
                let wj = j0_table[row + j];
                acc_re += wj * cos_phi[j];
                acc_im += wj * sin_phi[j];
            }
            *slot = acc_re * acc_re + acc_im * acc_im;
        }
        let z_base = z * slice_stride;
        for xy in 0..slice_stride {
            let val = r_intensity[xy_to_r_idx[xy]];
            psf[z_base + xy] = val;
            sum.add(val);
        }
    }

    let total_sum = sum.total();
    if total_sum <= 0.0 || !total_sum.is_finite() {
        return Err(EngineError::NumericalError(
            "Gibson-Lanni PSF integral collapsed to zero".into(),
        ));
    }
    let inv = 1.0 / total_sum;
    for v in &mut psf {
        *v *= inv;
    }
    Ok(psf)
}

// ---------------------------------------------------------------------------
// 3. FFT Convolution Helpers (2D & 3D)
// ---------------------------------------------------------------------------

/// Boundary extension mode for FFT convolution and Richardson–Lucy deconvolution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BoundaryMode {
    /// Mirror reflection padding into next power-of-two FFT grid (zero wraparound, flat-field exact).
    #[default]
    Reflective,
    /// Mirror reflection across the PSF halo + smooth cosine taper at the outer FFT wrap seam.
    ReflectiveTaper,
    /// Zero padding into next power-of-two FFT grid.
    ZeroPad,
    /// Direct periodic circular convolution on the original dimensions (uses Bluestein if non-pow2).
    Periodic,
}

#[inline]
fn reflect_index(idx: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let n = len as isize;
    let period = 2 * n;
    let mut m = idx.rem_euclid(period);
    if m >= n {
        m = period - 1 - m;
    }
    m as usize
}

fn compute_pad_axis(len: usize, psf_len: usize, boundary: BoundaryMode) -> (usize, usize, usize) {
    if len <= 1 || psf_len <= 1 || boundary == BoundaryMode::Periodic {
        return (len, 0, 0);
    }
    let r = psf_len / 2;
    let padded = (len + 2 * r).next_power_of_two();
    let offset = (padded - len) / 2;
    (padded, offset, r)
}

struct PadLayout3d {
    dims: [usize; 3],
    padded: [usize; 3],
    offset: [usize; 3],
    radius: [usize; 3],
}

impl PadLayout3d {
    fn new(dims: [usize; 3], psf_dims: [usize; 3], boundary: BoundaryMode) -> Self {
        let (pw, off_x, rx) = compute_pad_axis(dims[0], psf_dims[0], boundary);
        let (ph, off_y, ry) = compute_pad_axis(dims[1], psf_dims[1], boundary);
        let (pd, off_z, rz) = compute_pad_axis(dims[2], psf_dims[2], boundary);
        Self {
            dims,
            padded: [pw, ph, pd],
            offset: [off_x, off_y, off_z],
            radius: [rx, ry, rz],
        }
    }
}

fn fill_padded_volume(src: &[f64], layout: &PadLayout3d, boundary: BoundaryMode) -> Vec<f64> {
    let [w, h, d] = layout.dims;
    let [pw, ph, pd] = layout.padded;
    let [off_x, off_y, off_z] = layout.offset;
    let [rx, ry, rz] = layout.radius;
    let n_pad = pw * ph * pd;
    let mut dst = vec![0.0_f64; n_pad];
    let src_stride = w * h;
    let dst_stride = pw * ph;

    // Border mean used as far-field target for ReflectiveTaper
    let border_mean = if boundary == BoundaryMode::ReflectiveTaper {
        let mut s = NeumaierSum::new();
        let mut cnt = 0usize;
        for z in 0..d {
            for y in 0..h {
                for x in 0..w {
                    if x == 0
                        || x + 1 == w
                        || y == 0
                        || y + 1 == h
                        || (d > 1 && (z == 0 || z + 1 == d))
                    {
                        s.add(src[z * src_stride + y * w + x]);
                        cnt += 1;
                    }
                }
            }
        }
        if cnt > 0 {
            s.total() / (cnt as f64)
        } else {
            0.0
        }
    } else {
        0.0
    };

    let taper_axis = |p: usize, off: usize, len: usize, p_len: usize, r: usize| -> f64 {
        if boundary != BoundaryMode::ReflectiveTaper || p_len <= len {
            return 1.0;
        }
        let inner_lo = off.saturating_sub(r);
        let inner_hi = (off + len + r).min(p_len);
        if p < inner_lo && inner_lo > 0 {
            let t = (p as f64) / (inner_lo as f64);
            0.5 * (1.0 - det_cos(PI * t))
        } else if p >= inner_hi && p_len > inner_hi {
            let dist = (p_len - 1 - p) as f64;
            let span = (p_len - inner_hi) as f64;
            0.5 * (1.0 - det_cos(PI * (dist / span)))
        } else {
            1.0
        }
    };

    for pz in 0..pd {
        let tz = taper_axis(pz, off_z, d, pd, rz);
        let sz_signed = (pz as isize) - (off_z as isize);
        let z_in = sz_signed >= 0 && (sz_signed as usize) < d;
        let sz = reflect_index(sz_signed, d);
        for py in 0..ph {
            let ty = taper_axis(py, off_y, h, ph, ry);
            let sy_signed = (py as isize) - (off_y as isize);
            let y_in = sy_signed >= 0 && (sy_signed as usize) < h;
            let sy = reflect_index(sy_signed, h);
            let dst_row = pz * dst_stride + py * pw;
            for px in 0..pw {
                let sx_signed = (px as isize) - (off_x as isize);
                let x_in = sx_signed >= 0 && (sx_signed as usize) < w;
                let val = if x_in && y_in && z_in {
                    src[(sz_signed as usize) * src_stride
                        + (sy_signed as usize) * w
                        + (sx_signed as usize)]
                } else {
                    match boundary {
                        BoundaryMode::ZeroPad => 0.0,
                        BoundaryMode::Periodic => {
                            let wx = sx_signed.rem_euclid(w as isize) as usize;
                            let wy = sy_signed.rem_euclid(h as isize) as usize;
                            let wz = sz_signed.rem_euclid(d as isize) as usize;
                            src[wz * src_stride + wy * w + wx]
                        }
                        BoundaryMode::Reflective => {
                            let sx = reflect_index(sx_signed, w);
                            src[sz * src_stride + sy * w + sx]
                        }
                        BoundaryMode::ReflectiveTaper => {
                            let sx = reflect_index(sx_signed, w);
                            let tx = taper_axis(px, off_x, w, pw, rx);
                            let raw = src[sz * src_stride + sy * w + sx];
                            let w_taper = tx * ty * tz;
                            border_mean + w_taper * (raw - border_mean)
                        }
                    }
                };
                dst[dst_row + px] = val;
            }
        }
    }
    dst
}

/// When a 3D PSF (`psf_d > 1`) is applied to a single-slice 2D volume (`depth == 1`),
/// extract and renormalize the central focal slice (`kz = psf_d / 2`) so out-of-focus Z-planes
/// do not wrap into slice 0 via periodic Z-folding.
fn effective_psf_for_depth<'a>(
    psf: &'a [f64],
    psf_w: usize,
    psf_h: usize,
    psf_d: usize,
    depth: usize,
) -> EngineResult<(Cow<'a, [f64]>, usize)> {
    let expected = psf_w
        .checked_mul(psf_h)
        .and_then(|n| n.checked_mul(psf_d))
        .filter(|&n| n > 0)
        .ok_or_else(|| EngineError::InvalidInput("invalid PSF dimensions".into()))?;
    if psf.len() != expected {
        return Err(EngineError::DimensionMismatch {
            expected: format!("{psf_w}x{psf_h}x{psf_d} ({expected})"),
            actual: psf.len().to_string(),
        });
    }
    if depth == 1 && psf_d > 1 {
        for &v in psf {
            if !v.is_finite() || v < 0.0 {
                return Err(EngineError::InvalidInput(
                    "PSF must contain only finite non-negative values".into(),
                ));
            }
        }
        let slice_len = psf_w * psf_h;
        let kz = psf_d / 2;
        let central = &psf[kz * slice_len..(kz + 1) * slice_len];
        let mut sum = NeumaierSum::new();
        for &v in central {
            sum.add(v);
        }
        let total = sum.total();
        if total <= 0.0 || !total.is_finite() {
            return Err(EngineError::InvalidInput(
                "central focal slice of 3D PSF has zero energy".into(),
            ));
        }
        let inv = 1.0 / total;
        let renorm: Vec<f64> = central.iter().map(|&v| v * inv).collect();
        Ok((Cow::Owned(renorm), 1))
    } else {
        Ok((Cow::Borrowed(psf), psf_d))
    }
}

fn build_otf_3d(
    psf: &[f64],
    psf_dims: [usize; 3],
    padded_dims: [usize; 3],
    ws: &mut Fft3dWorkspace,
) -> EngineResult<(Vec<f64>, Vec<f64>)> {
    let [kw, kh, kd] = psf_dims;
    let [pw, ph, pd] = padded_dims;
    let expected = kw
        .checked_mul(kh)
        .and_then(|n| n.checked_mul(kd))
        .filter(|&n| n > 0)
        .ok_or_else(|| EngineError::InvalidInput("invalid PSF dimensions".into()))?;
    if psf.len() != expected {
        return Err(EngineError::DimensionMismatch {
            expected: format!("{kw}x{kh}x{kd} ({expected})"),
            actual: psf.len().to_string(),
        });
    }

    let mut sum = NeumaierSum::new();
    for &v in psf {
        if !v.is_finite() || v < 0.0 {
            return Err(EngineError::InvalidInput(
                "PSF must contain only finite non-negative values".into(),
            ));
        }
        sum.add(v);
    }
    let psf_sum = sum.total();
    if psf_sum <= 0.0 || !psf_sum.is_finite() {
        return Err(EngineError::InvalidInput(
            "PSF sum must be strictly positive".into(),
        ));
    }
    let inv_sum = 1.0 / psf_sum;

    let n_pad = pw * ph * pd;
    let mut otf_re = vec![0.0_f64; n_pad];
    let mut otf_im = vec![0.0_f64; n_pad];
    let cx = (kw / 2) as isize;
    let cy = (kh / 2) as isize;
    let cz = (kd / 2) as isize;
    let psf_stride = kw * kh;
    let pad_stride = pw * ph;

    for kz in 0..kd {
        let wz = (kz as isize - cz).rem_euclid(pd as isize) as usize;
        for ky in 0..kh {
            let wy = (ky as isize - cy).rem_euclid(ph as isize) as usize;
            let psf_row = kz * psf_stride + ky * kw;
            let dst_row = wz * pad_stride + wy * pw;
            for kx in 0..kw {
                let wx = (kx as isize - cx).rem_euclid(pw as isize) as usize;
                otf_re[dst_row + wx] += psf[psf_row + kx] * inv_sum;
            }
        }
    }

    ws.execute(&mut otf_re, &mut otf_im, false);
    Ok((otf_re, otf_im))
}

/// Deterministic 2D FFT linear convolution with zero-shift PSF centering.
pub fn convolve_2d_fft(
    image: &[f64],
    width: usize,
    height: usize,
    psf: &[f64],
    psf_w: usize,
    psf_h: usize,
    boundary: BoundaryMode,
) -> EngineResult<Vec<f64>> {
    convolve_3d_fft(image, width, height, 1, psf, psf_w, psf_h, 1, boundary)
}

/// Deterministic 3D FFT linear convolution with zero-shift PSF centering.
#[allow(clippy::too_many_arguments)]
pub fn convolve_3d_fft(
    volume: &[f64],
    width: usize,
    height: usize,
    depth: usize,
    psf: &[f64],
    psf_w: usize,
    psf_h: usize,
    psf_d: usize,
    boundary: BoundaryMode,
) -> EngineResult<Vec<f64>> {
    let n = width
        .checked_mul(height)
        .and_then(|v| v.checked_mul(depth))
        .filter(|&v| v > 0)
        .ok_or_else(|| {
            EngineError::InvalidInput(format!(
                "invalid volume dimensions {width}x{height}x{depth}"
            ))
        })?;
    if volume.len() != n {
        return Err(EngineError::DimensionMismatch {
            expected: format!("{width}x{height}x{depth} ({n})"),
            actual: volume.len().to_string(),
        });
    }

    let (eff_psf, eff_psf_d) = effective_psf_for_depth(psf, psf_w, psf_h, psf_d, depth)?;
    let sanitized: Vec<f64> = volume
        .iter()
        .map(|&v| if v.is_finite() { v } else { 0.0 })
        .collect();
    let layout = PadLayout3d::new([width, height, depth], [psf_w, psf_h, eff_psf_d], boundary);
    let [pw, ph, pd] = layout.padded;
    let [off_x, off_y, off_z] = layout.offset;

    let mut ws = Fft3dWorkspace::new(pw, ph, pd);
    let (otf_re, otf_im) =
        build_otf_3d(&eff_psf, [psf_w, psf_h, eff_psf_d], layout.padded, &mut ws)?;

    let mut re = fill_padded_volume(&sanitized, &layout, boundary);
    let mut im = vec![0.0_f64; pw * ph * pd];
    ws.execute(&mut re, &mut im, false);
    for i in 0..re.len() {
        let tr = re[i] * otf_re[i] - im[i] * otf_im[i];
        let ti = re[i] * otf_im[i] + im[i] * otf_re[i];
        re[i] = tr;
        im[i] = ti;
    }
    ws.execute(&mut re, &mut im, true);

    let mut out = vec![0.0_f64; n];
    let dst_stride = width * height;
    let pad_stride = pw * ph;
    for z in 0..depth {
        for y in 0..height {
            let src_row = (z + off_z) * pad_stride + (y + off_y) * pw + off_x;
            let dst_row = z * dst_stride + y * width;
            out[dst_row..dst_row + width].copy_from_slice(&re[src_row..src_row + width]);
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// 4. Total Variation (TV) Divergence & Iterative Richardson–Lucy 2D/3D
// ---------------------------------------------------------------------------

/// Compute normalized Total Variation divergence `div(grad(x) / sqrt(|grad(x)|^2 + eps^2))`
/// with zero-flux Neumann boundary conditions and physical voxel spacing weights.
fn compute_tv_divergence_3d(
    x: &[f64],
    w: usize,
    h: usize,
    d: usize,
    voxel_size_um: [f64; 3],
    tv_eps: f64,
    out_div: &mut [f64],
) {
    let n = w * h * d;
    let slice_stride = w * h;
    let min_v = voxel_size_um[0]
        .min(voxel_size_um[1])
        .min(if d > 1 {
            voxel_size_um[2]
        } else {
            voxel_size_um[0]
        })
        .max(1e-9);
    let inv_dx = min_v / voxel_size_um[0].max(1e-9);
    let inv_dy = min_v / voxel_size_um[1].max(1e-9);
    let inv_dz = if d > 1 {
        min_v / voxel_size_um[2].max(1e-9)
    } else {
        0.0
    };
    let eps2 = tv_eps * tv_eps;

    let mut px = vec![0.0_f64; n];
    let mut py = vec![0.0_f64; n];
    let mut pz = vec![0.0_f64; n];

    // Forward differences normalized by gradient magnitude
    for z in 0..d {
        let z_base = z * slice_stride;
        for y in 0..h {
            let row = z_base + y * w;
            for xi in 0..w {
                let idx = row + xi;
                let cur = x[idx];
                let gx = if xi + 1 < w {
                    (x[idx + 1] - cur) * inv_dx
                } else {
                    0.0
                };
                let gy = if y + 1 < h {
                    (x[idx + w] - cur) * inv_dy
                } else {
                    0.0
                };
                let gz = if z + 1 < d {
                    (x[idx + slice_stride] - cur) * inv_dz
                } else {
                    0.0
                };
                let norm = det_sqrt(gx * gx + gy * gy + gz * gz + eps2);
                px[idx] = gx / norm;
                py[idx] = gy / norm;
                pz[idx] = gz / norm;
            }
        }
    }

    // Backward divergence (negative adjoint of forward gradient)
    for z in 0..d {
        let z_base = z * slice_stride;
        for y in 0..h {
            let row = z_base + y * w;
            for xi in 0..w {
                let idx = row + xi;
                let dx_term = if xi == 0 {
                    px[idx]
                } else if xi + 1 == w {
                    -px[idx - 1]
                } else {
                    px[idx] - px[idx - 1]
                };
                let dy_term = if y == 0 {
                    py[idx]
                } else if y + 1 == h {
                    -py[idx - w]
                } else {
                    py[idx] - py[idx - w]
                };
                let dz_term = if d <= 1 {
                    0.0
                } else if z == 0 {
                    pz[idx]
                } else if z + 1 == d {
                    -pz[idx - slice_stride]
                } else {
                    pz[idx] - pz[idx - slice_stride]
                };
                out_div[idx] = dx_term * inv_dx + dy_term * inv_dy + dz_term * inv_dz;
            }
        }
    }
}

/// Parameters controlling 2D / 3D Richardson–Lucy deconvolution.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeconvParams {
    /// Number of Richardson–Lucy iterations (default `20`).
    #[serde(default = "default_iterations")]
    pub iterations: usize,
    /// Total Variation regularization weight (`0.0` disables TV; typical `0.001..0.02`).
    #[serde(default)]
    pub tv_lambda: f64,
    /// Smoothing floor inside the TV gradient magnitude `sqrt(|grad x|^2 + tv_eps^2)`.
    #[serde(default = "default_tv_eps")]
    pub tv_eps: f64,
    /// Denominator stabilization floor for `y / max(H x, epsilon)`.
    #[serde(default = "default_deconv_eps")]
    pub epsilon: f64,
    /// Boundary extension mode (default `Reflective`).
    #[serde(default)]
    pub boundary: BoundaryMode,
    /// Physical voxel size `[dx_um, dy_um, dz_um]` used for anisotropic TV scaling.
    #[serde(default = "default_voxel_um")]
    pub voxel_size_um: [f64; 3],
    /// Optional early stopping tolerance on relative L2 iterate change (`0.0` = run all iterations).
    #[serde(default)]
    pub stop_rel_tol: f64,
}

fn default_iterations() -> usize {
    20
}
fn default_tv_eps() -> f64 {
    1e-6
}
fn default_deconv_eps() -> f64 {
    1e-12
}
fn default_voxel_um() -> [f64; 3] {
    [1.0, 1.0, 1.0]
}

impl Default for DeconvParams {
    fn default() -> Self {
        Self {
            iterations: default_iterations(),
            tv_lambda: 0.0,
            tv_eps: default_tv_eps(),
            epsilon: default_deconv_eps(),
            boundary: BoundaryMode::Reflective,
            voxel_size_um: default_voxel_um(),
            stop_rel_tol: 0.0,
        }
    }
}

/// Per-iteration convergence and sharpening diagnostics from Richardson–Lucy deconvolution.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeconvIterationMetric {
    pub iteration: usize,
    pub relative_change: f64,
    pub residual_l2: f64,
    pub peak_intensity: f64,
    pub flux_ratio: f64,
}

/// Complete output of 2D or 3D Richardson–Lucy deconvolution.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeconvResult {
    pub width: usize,
    pub height: usize,
    pub depth: usize,
    pub restored: Vec<f64>,
    pub iterations_run: usize,
    pub flux_input: f64,
    pub flux_output: f64,
    pub flux_relative_error: f64,
    pub initial_peak: f64,
    pub final_peak: f64,
    pub sharpening_ratio: f64,
    pub history: Vec<DeconvIterationMetric>,
}

/// 2D Richardson–Lucy deconvolution with optional TV regularization.
pub fn richardson_lucy_2d(
    image: &[f64],
    width: usize,
    height: usize,
    psf: &[f64],
    psf_w: usize,
    psf_h: usize,
    params: &DeconvParams,
) -> EngineResult<DeconvResult> {
    richardson_lucy_3d(image, width, height, 1, psf, psf_w, psf_h, 1, params)
}

/// 3D Richardson–Lucy deconvolution with optional Dey et al. (2006) Total Variation regularization,
/// strict non-negativity, reflective/taper boundary handling, and flux-conservation diagnostics.
#[allow(clippy::too_many_arguments)]
pub fn richardson_lucy_3d(
    volume: &[f64],
    width: usize,
    height: usize,
    depth: usize,
    psf: &[f64],
    psf_w: usize,
    psf_h: usize,
    psf_d: usize,
    params: &DeconvParams,
) -> EngineResult<DeconvResult> {
    let n = width
        .checked_mul(height)
        .and_then(|v| v.checked_mul(depth))
        .filter(|&v| v > 0)
        .ok_or_else(|| {
            EngineError::InvalidInput(format!(
                "invalid volume dimensions {width}x{height}x{depth}"
            ))
        })?;
    if volume.len() != n {
        return Err(EngineError::DimensionMismatch {
            expected: format!("{width}x{height}x{depth} ({n})"),
            actual: volume.len().to_string(),
        });
    }
    if !params.tv_lambda.is_finite() || params.tv_lambda < 0.0 {
        return Err(EngineError::InvalidInput(
            "tv_lambda must be finite and >= 0".into(),
        ));
    }
    if !params.tv_eps.is_finite() || params.tv_eps <= 0.0 {
        return Err(EngineError::InvalidInput(
            "tv_eps must be finite and > 0".into(),
        ));
    }
    if !params.epsilon.is_finite() || params.epsilon <= 0.0 {
        return Err(EngineError::InvalidInput(
            "epsilon must be finite and > 0".into(),
        ));
    }
    if params
        .voxel_size_um
        .iter()
        .any(|&v| !v.is_finite() || v <= 0.0)
    {
        return Err(EngineError::CalibrationError(
            "voxel_size_um entries must be finite and > 0".into(),
        ));
    }

    // Sanitize input: non-finite and negative values are clamped to 0 (non-negative photon model).
    let mut y_clean = vec![0.0_f64; n];
    let mut flux_in_acc = NeumaierSum::new();
    let mut initial_peak = 0.0_f64;
    for (dst, &src) in y_clean.iter_mut().zip(volume.iter()) {
        let v = if src.is_finite() && src > 0.0 {
            src
        } else {
            0.0
        };
        *dst = v;
        flux_in_acc.add(v);
        if v > initial_peak {
            initial_peak = v;
        }
    }
    let flux_input = flux_in_acc.total();

    // Validate PSF before potential early return on zero image so invalid PSFs are always caught.
    let (eff_psf, eff_psf_d) = effective_psf_for_depth(psf, psf_w, psf_h, psf_d, depth)?;
    let layout = PadLayout3d::new(
        [width, height, depth],
        [psf_w, psf_h, eff_psf_d],
        params.boundary,
    );
    let [pw, ph, pd] = layout.padded;
    let [off_x, off_y, off_z] = layout.offset;
    let mut ws = Fft3dWorkspace::new(pw, ph, pd);
    let (otf_re, otf_im) =
        build_otf_3d(&eff_psf, [psf_w, psf_h, eff_psf_d], layout.padded, &mut ws)?;

    if flux_input <= 0.0 || params.iterations == 0 {
        let final_peak = initial_peak;
        let sharpening_ratio = if initial_peak > 0.0 { 1.0 } else { 0.0 };
        return Ok(DeconvResult {
            width,
            height,
            depth,
            restored: y_clean,
            iterations_run: 0,
            flux_input,
            flux_output: flux_input,
            flux_relative_error: 0.0,
            initial_peak,
            final_peak,
            sharpening_ratio,
            history: Vec::new(),
        });
    }

    let n_pad = pw * ph * pd;
    let y_pad = fill_padded_volume(&y_clean, &layout, params.boundary);

    // Uniform positive initialization guarantees no voxel is multiplicatively locked at zero
    // and preserves total flux from iteration 0.
    let mut y_pad_sum = NeumaierSum::new();
    y_pad_sum.add_slice(&y_pad);
    let mean_init = (y_pad_sum.total() / (n_pad as f64)).max(params.epsilon);

    let mut x = vec![mean_init; n_pad];
    let mut x_next = vec![0.0_f64; n_pad];
    let mut buf_re = vec![0.0_f64; n_pad];
    let mut buf_im = vec![0.0_f64; n_pad];
    let mut tv_div = if params.tv_lambda > 0.0 {
        vec![0.0_f64; n_pad]
    } else {
        Vec::new()
    };

    let mut history = Vec::with_capacity(params.iterations);
    let eps = params.epsilon;
    let use_tv = params.tv_lambda > 0.0;
    let roi_stride = width * height;
    let pad_stride = pw * ph;

    for iter in 1..=params.iterations {
        // 1. Forward projection: H * x
        buf_re.copy_from_slice(&x);
        buf_im.fill(0.0);
        ws.execute(&mut buf_re, &mut buf_im, false);
        for i in 0..n_pad {
            let tr = buf_re[i] * otf_re[i] - buf_im[i] * otf_im[i];
            let ti = buf_re[i] * otf_im[i] + buf_im[i] * otf_re[i];
            buf_re[i] = tr;
            buf_im[i] = ti;
        }
        ws.execute(&mut buf_re, &mut buf_im, true);

        // Compute ROI residual L2 and ratio y / max(H * x, eps)
        let mut res_sq = NeumaierSum::new();
        for z in 0..depth {
            for y in 0..height {
                let p_row = (z + off_z) * pad_stride + (y + off_y) * pw + off_x;
                let r_row = z * roi_stride + y * width;
                for xi in 0..width {
                    let pred = buf_re[p_row + xi].max(0.0);
                    let diff = pred - y_clean[r_row + xi];
                    res_sq.add(diff * diff);
                }
            }
        }
        let residual_l2 = det_sqrt(res_sq.total() / (n as f64));

        for i in 0..n_pad {
            let hx = buf_re[i];
            let yi = y_pad[i];
            buf_re[i] = if hx > eps {
                yi / hx
            } else if yi > 0.0 {
                yi / eps
            } else {
                0.0
            };
            buf_im[i] = 0.0;
        }

        // 2. Adjoint back-projection: H^T * (y / (H * x)) using conj(OTF)
        ws.execute(&mut buf_re, &mut buf_im, false);
        for i in 0..n_pad {
            // Multiply by conj(otf) = (otf_re, -otf_im)
            let tr = buf_re[i] * otf_re[i] + buf_im[i] * otf_im[i];
            let ti = buf_im[i] * otf_re[i] - buf_re[i] * otf_im[i];
            buf_re[i] = tr;
            buf_im[i] = ti;
        }
        ws.execute(&mut buf_re, &mut buf_im, true);

        // 3. Optional Total Variation denominator
        if use_tv {
            compute_tv_divergence_3d(
                &x,
                pw,
                ph,
                pd,
                params.voxel_size_um,
                params.tv_eps,
                &mut tv_div,
            );
        }

        // 4. Multiplicative strictly non-negative update
        for i in 0..n_pad {
            let corr = buf_re[i].max(0.0);
            let denom = if use_tv {
                (1.0 - params.tv_lambda * tv_div[i]).max(0.25)
            } else {
                1.0
            };
            let updated = x[i] * (corr / denom);
            x_next[i] = if updated.is_finite() && updated > 0.0 {
                updated
            } else {
                0.0
            };
        }

        // 5. ROI convergence, peak & flux metrics
        let mut diff_sq = NeumaierSum::new();
        let mut prev_sq = NeumaierSum::new();
        let mut cur_flux = NeumaierSum::new();
        let mut peak = 0.0_f64;
        for z in 0..depth {
            for y in 0..height {
                let p_row = (z + off_z) * pad_stride + (y + off_y) * pw + off_x;
                for xi in 0..width {
                    let old_v = x[p_row + xi];
                    let new_v = x_next[p_row + xi];
                    let d_v = new_v - old_v;
                    diff_sq.add(d_v * d_v);
                    prev_sq.add(old_v * old_v);
                    cur_flux.add(new_v);
                    if new_v > peak {
                        peak = new_v;
                    }
                }
            }
        }
        let relative_change = det_sqrt(diff_sq.total()) / (det_sqrt(prev_sq.total()) + 1e-15);
        let flux_ratio = cur_flux.total() / flux_input;

        history.push(DeconvIterationMetric {
            iteration: iter,
            relative_change,
            residual_l2,
            peak_intensity: peak,
            flux_ratio,
        });

        core::mem::swap(&mut x, &mut x_next);

        if params.stop_rel_tol > 0.0 && relative_change < params.stop_rel_tol {
            break;
        }
    }

    // Crop valid ROI
    let mut restored = vec![0.0_f64; n];
    let mut flux_out_acc = NeumaierSum::new();
    let mut final_peak = 0.0_f64;
    for z in 0..depth {
        for y in 0..height {
            let p_row = (z + off_z) * pad_stride + (y + off_y) * pw + off_x;
            let r_row = z * roi_stride + y * width;
            for xi in 0..width {
                let v = x[p_row + xi];
                restored[r_row + xi] = v;
                flux_out_acc.add(v);
                if v > final_peak {
                    final_peak = v;
                }
            }
        }
    }

    let flux_output = flux_out_acc.total();
    let flux_relative_error = det_fabs(flux_output - flux_input) / flux_input.max(1e-15);
    let sharpening_ratio = if initial_peak > 0.0 {
        final_peak / initial_peak
    } else {
        0.0
    };
    let iterations_run = history.len();

    Ok(DeconvResult {
        width,
        height,
        depth,
        restored,
        iterations_run,
        flux_input,
        flux_output,
        flux_relative_error,
        initial_peak,
        final_peak,
        sharpening_ratio,
        history,
    })
}

/// Generate PSF from `PsfSpec` and run 2D/3D Richardson–Lucy deconvolution.
pub fn deconvolve_with_psf_spec(
    volume: &[f64],
    width: usize,
    height: usize,
    depth: usize,
    psf_spec: &PsfSpec,
    params: &DeconvParams,
) -> EngineResult<DeconvResult> {
    match psf_spec {
        PsfSpec::Gaussian2d {
            size_x,
            size_y,
            sigma_x,
            sigma_y,
        } => {
            if depth != 1 {
                return Err(EngineError::InvalidInput(
                    "Gaussian2d PSF requires depth == 1".into(),
                ));
            }
            let psf = generate_gaussian_psf_2d(*size_x, *size_y, *sigma_x, *sigma_y)?;
            richardson_lucy_2d(volume, width, height, &psf, *size_x, *size_y, params)
        }
        PsfSpec::Gaussian3d {
            size_x,
            size_y,
            size_z,
            sigma_x,
            sigma_y,
            sigma_z,
        } => {
            let psf =
                generate_gaussian_psf_3d(*size_x, *size_y, *size_z, *sigma_x, *sigma_y, *sigma_z)?;
            richardson_lucy_3d(
                volume, width, height, depth, &psf, *size_x, *size_y, *size_z, params,
            )
        }
        PsfSpec::GibsonLanni3d(gl) => {
            let psf = generate_gibson_lanni_psf_3d(gl)?;
            richardson_lucy_3d(
                volume, width, height, depth, &psf, gl.size_x, gl.size_y, gl.size_z, params,
            )
        }
    }
}
