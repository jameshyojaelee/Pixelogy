//! 3D Stockham radix-2 FFT + Richardson-Lucy deconvolution kernel types, padding
//! helpers, and deterministic CPU fallback (backed by `pixelogy-engine`).

use crate::error::{WgpuError, WgpuResult};
use pixelogy_engine::deconv::{richardson_lucy_3d, BoundaryMode, DeconvParams};
use serde::{Deserialize, Serialize};

/// Configuration for 3D FFT Richardson-Lucy deconvolution.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Fft3dRlConfig {
    /// Number of Richardson-Lucy multiplicative iterations.
    pub iterations: usize,
    /// Stabilization floor `eps` in `ratio = observed / max(conv, eps)`.
    pub epsilon: f32,
    /// Boundary extension mode (default `BoundaryMode::Reflective`).
    pub boundary: BoundaryMode,
}

impl Default for Fft3dRlConfig {
    fn default() -> Self {
        Self {
            iterations: 15,
            epsilon: 1e-6,
            boundary: BoundaryMode::Reflective,
        }
    }
}

/// Output volume and diagnostics from 3D FFT Richardson-Lucy deconvolution.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Fft3dRlOutput {
    pub width: usize,
    pub height: usize,
    pub depth: usize,
    pub restored: Vec<f32>,
    pub iterations_run: usize,
    pub flux_input: f64,
    pub flux_output: f64,
    pub executed_on_gpu: bool,
}

/// Validate dimensions and inputs for 3D FFT Richardson-Lucy deconvolution.
#[allow(clippy::too_many_arguments)]
pub fn validate_fft3d_rl_inputs(
    volume: &[f32],
    dims: [usize; 3],
    psf: &[f32],
    psf_dims: [usize; 3],
    config: &Fft3dRlConfig,
) -> WgpuResult<()> {
    let [w, h, d] = dims;
    let [pw, ph, pd] = psf_dims;
    let n = w
        .checked_mul(h)
        .and_then(|v| v.checked_mul(d))
        .filter(|&v| v > 0)
        .ok_or_else(|| WgpuError::InvalidInput(format!("invalid volume dims {w}x{h}x{d}")))?;
    if volume.len() != n {
        return Err(WgpuError::InvalidInput(format!(
            "volume length {} != {w}*{h}*{d} ({n})",
            volume.len()
        )));
    }
    let pn = pw
        .checked_mul(ph)
        .and_then(|v| v.checked_mul(pd))
        .filter(|&v| v > 0)
        .ok_or_else(|| WgpuError::InvalidInput(format!("invalid PSF dims {pw}x{ph}x{pd}")))?;
    if psf.len() != pn {
        return Err(WgpuError::InvalidInput(format!(
            "PSF length {} != {pw}*{ph}*{pd} ({pn})",
            psf.len()
        )));
    }
    if !config.epsilon.is_finite() || config.epsilon <= 0.0 {
        return Err(WgpuError::InvalidInput(
            "Fft3dRlConfig::epsilon must be finite and > 0".into(),
        ));
    }
    Ok(())
}

/// Compute power-of-2 padded 3D grid `[nx, ny, nz]` and ROI offset `[ox, oy, oz]`
/// matching `pixelogy-engine`'s `PadLayout3d`.
pub(crate) fn compute_pow2_pad_layout(
    dims: [usize; 3],
    psf_dims: [usize; 3],
    boundary: BoundaryMode,
) -> ([usize; 3], [usize; 3]) {
    let mut padded = [0usize; 3];
    let mut offset = [0usize; 3];
    for a in 0..3 {
        let len = dims[a];
        let k = psf_dims[a];
        if len == 1 && k == 1 {
            padded[a] = 1;
            offset[a] = 0;
            continue;
        }
        match boundary {
            BoundaryMode::Periodic => {
                padded[a] = len.next_power_of_two();
                offset[a] = 0;
            }
            BoundaryMode::ZeroPad
            | BoundaryMode::Reflective
            | BoundaryMode::ReflectiveTaper => {
                let halo = k / 2;
                let min_len = len + 2 * halo;
                padded[a] = min_len.next_power_of_two();
                offset[a] = halo;
            }
        }
    }
    (padded, offset)
}

#[inline]
fn reflect_index(idx: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let period = 2 * (len - 1);
    let m = idx.rem_euclid(period as isize) as usize;
    if m < len {
        m
    } else {
        period - m
    }
}

/// Fill power-of-2 padded complex buffer `[re, im]` from real input volume.
pub(crate) fn fill_padded_complex_volume(
    volume: &[f32],
    dims: [usize; 3],
    padded: [usize; 3],
    offset: [usize; 3],
    boundary: BoundaryMode,
) -> Vec<[f32; 2]> {
    let [w, h, d] = dims;
    let [pw, ph, pd] = padded;
    let [ox, oy, oz] = offset;
    let mut out = vec![[0.0_f32; 2]; pw * ph * pd];

    for pz in 0..pd {
        let sz = pz as isize - oz as isize;
        let in_z = sz >= 0 && (sz as usize) < d;
        for py in 0..ph {
            let sy = py as isize - oy as isize;
            let in_y = sy >= 0 && (sy as usize) < h;
            for px in 0..pw {
                let sx = px as isize - ox as isize;
                let in_x = sx >= 0 && (sx as usize) < w;
                let val = if in_x && in_y && in_z {
                    let v = volume[(sz as usize * h + sy as usize) * w + sx as usize];
                    if v.is_finite() && v > 0.0 {
                        v
                    } else {
                        0.0
                    }
                } else {
                    match boundary {
                        BoundaryMode::ZeroPad | BoundaryMode::Periodic => 0.0,
                        BoundaryMode::Reflective | BoundaryMode::ReflectiveTaper => {
                            let rx = reflect_index(sx, w);
                            let ry = reflect_index(sy, h);
                            let rz = reflect_index(sz, d);
                            let v = volume[(rz * h + ry) * w + rx];
                            if v.is_finite() && v > 0.0 {
                                v
                            } else {
                                0.0
                            }
                        }
                    }
                };
                out[(pz * ph + py) * pw + px][0] = val;
            }
        }
    }
    out
}

/// Normalize and circularly center-shift PSF into a power-of-2 complex grid for OTF FFT.
pub(crate) fn fill_centered_complex_psf(
    psf: &[f32],
    psf_dims: [usize; 3],
    padded: [usize; 3],
) -> WgpuResult<Vec<[f32; 2]>> {
    let [kw, kh, kd] = psf_dims;
    let [pw, ph, pd] = padded;
    let mut sum = 0.0_f64;
    for &v in psf {
        if !v.is_finite() || v < 0.0 {
            return Err(WgpuError::InvalidInput(
                "PSF entries must be finite and >= 0".into(),
            ));
        }
        sum += f64::from(v);
    }
    if sum <= 0.0 {
        return Err(WgpuError::InvalidInput("PSF sum must be > 0".into()));
    }
    let inv_sum = 1.0 / sum;
    let cx = kw / 2;
    let cy = kh / 2;
    let cz = kd / 2;
    let mut out = vec![[0.0_f32; 2]; pw * ph * pd];
    for kz in 0..kd {
        let dz = (kz + pd - cz) % pd;
        for ky in 0..kh {
            let dy = (ky + ph - cy) % ph;
            for kx in 0..kw {
                let dx = (kx + pw - cx) % pw;
                let v = (f64::from(psf[(kz * kh + ky) * kw + kx]) * inv_sum) as f32;
                out[(dz * ph + dy) * pw + dx][0] += v;
            }
        }
    }
    Ok(out)
}

/// Deterministic CPU fallback backed directly by `pixelogy_engine::deconv::richardson_lucy_3d`.
pub fn run_fft3d_rl_cpu(
    volume: &[f32],
    dims: [usize; 3],
    psf: &[f32],
    psf_dims: [usize; 3],
    config: &Fft3dRlConfig,
) -> WgpuResult<Fft3dRlOutput> {
    validate_fft3d_rl_inputs(volume, dims, psf, psf_dims, config)?;
    let vol_f64: Vec<f64> = volume.iter().map(|&v| f64::from(v)).collect();
    let psf_f64: Vec<f64> = psf.iter().map(|&v| f64::from(v)).collect();
    let params = DeconvParams {
        iterations: config.iterations,
        tv_lambda: 0.0,
        epsilon: f64::from(config.epsilon),
        boundary: config.boundary,
        ..DeconvParams::default()
    };
    let res = richardson_lucy_3d(
        &vol_f64,
        dims[0],
        dims[1],
        dims[2],
        &psf_f64,
        psf_dims[0],
        psf_dims[1],
        psf_dims[2],
        &params,
    )?;
    Ok(Fft3dRlOutput {
        width: res.width,
        height: res.height,
        depth: res.depth,
        restored: res.restored.into_iter().map(|v| v as f32).collect(),
        iterations_run: res.iterations_run,
        flux_input: res.flux_input,
        flux_output: res.flux_output,
        executed_on_gpu: false,
    })
}

/// Reference pure-Rust Stockham radix-2 3D FFT matching `shaders/fft3d_rl.wgsl` line-for-line.
/// Used to verify exact butterfly indexing parity against `pixelogy_engine::deconv::fft_3d`.
pub fn stockham_fft_3d_reference(
    data: &[[f32; 2]],
    dims: [usize; 3],
    inverse: bool,
) -> WgpuResult<Vec<[f32; 2]>> {
    let [nx, ny, nz] = dims;
    if !nx.is_power_of_two() || !ny.is_power_of_two() || !nz.is_power_of_two() {
        return Err(WgpuError::InvalidInput(format!(
            "Stockham radix-2 FFT requires power-of-2 dimensions, got {nx}x{ny}x{nz}"
        )));
    }
    let total = nx * ny * nz;
    if data.len() != total {
        return Err(WgpuError::InvalidInput(format!(
            "complex buffer length {} != {total}",
            data.len()
        )));
    }

    let mut src = data.to_vec();
    let mut dst = vec![[0.0_f32; 2]; total];
    let sign = if inverse { 1.0_f32 } else { -1.0_f32 };
    let two_pi = std::f32::consts::TAU;
    let voxel_idx = |x: usize, y: usize, z: usize| -> usize { (z * ny + y) * nx + x };

    for axis in 0..3 {
        let axis_len = dims[axis];
        if axis_len <= 1 {
            continue;
        }
        let half_axis = axis_len >> 1;
        let total_butterflies = total >> 1;
        let mut m = 1usize;
        while m < axis_len {
            let l = axis_len / (2 * m);
            for tid in 0..total_butterflies {
                let line_id = tid / half_axis;
                let t = tid - line_id * half_axis;
                let k = t / l;
                let j = t - k * l;

                let in_pos0 = k * (2 * l) + j;
                let in_pos1 = in_pos0 + l;
                let out_pos0 = k * l + j;
                let out_pos1 = (k + m) * l + j;

                let (in_idx0, in_idx1, out_idx0, out_idx1) = match axis {
                    0 => {
                        let z = line_id / ny;
                        let y = line_id - z * ny;
                        (
                            voxel_idx(in_pos0, y, z),
                            voxel_idx(in_pos1, y, z),
                            voxel_idx(out_pos0, y, z),
                            voxel_idx(out_pos1, y, z),
                        )
                    }
                    1 => {
                        let z = line_id / nx;
                        let x = line_id - z * nx;
                        (
                            voxel_idx(x, in_pos0, z),
                            voxel_idx(x, in_pos1, z),
                            voxel_idx(x, out_pos0, z),
                            voxel_idx(x, out_pos1, z),
                        )
                    }
                    _ => {
                        let y = line_id / nx;
                        let x = line_id - y * nx;
                        (
                            voxel_idx(x, y, in_pos0),
                            voxel_idx(x, y, in_pos1),
                            voxel_idx(x, y, out_pos0),
                            voxel_idx(x, y, out_pos1),
                        )
                    }
                };

                let a = src[in_idx0];
                let b = src[in_idx1];
                let angle = sign * two_pi * (k as f32) / ((2 * m) as f32);
                let (s_a, c_a) = angle.sin_cos();
                let wb = [c_a * b[0] - s_a * b[1], c_a * b[1] + s_a * b[0]];

                let mut y0 = [a[0] + wb[0], a[1] + wb[1]];
                let mut y1 = [a[0] - wb[0], a[1] - wb[1]];
                if inverse && l == 1 {
                    let inv_n = 1.0 / (axis_len as f32);
                    y0 = [y0[0] * inv_n, y0[1] * inv_n];
                    y1 = [y1[0] * inv_n, y1[1] * inv_n];
                }
                dst[out_idx0] = y0;
                dst[out_idx1] = y1;
            }
            std::mem::swap(&mut src, &mut dst);
            m <<= 1;
        }
    }

    Ok(src)
}
