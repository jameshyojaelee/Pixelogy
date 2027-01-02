// Pixelogy shared WGSL compute shader: Parallel per-pixel flat-field / dark-field
// residual, IRLS reweighted L1 soft-thresholding shrinkage, and normal-equation field
// update for BaSiC retrospective shading correction (Peng et al., Nat. Commun. 2017).
//
// Shared verbatim between native `pixelogy-wgpu` (Metal/Vulkan/DX12) and
// Browser WebGPU (`packages/pixelogy-gpu`).
//
// Image formation model for stack frame t in [0, num_frames) and pixel p in [0, width * height):
//   I_t(p) = S(p) * B_t + D(p) + R_t(p)
// where:
//   S(p)   = multiplicative flat-field shading profile
//   B_t    = per-frame scalar baseline modulation
//   D(p)   = additive dark-field offset
//   R_t(p) = sparse biological foreground residual

struct BasicShadingParams {
    width: u32,
    height: u32,
    num_frames: u32,
    mode: u32,          // 0 = flat-field only, 1 = flat + dark retrospective, 2 = prospective calibration
    mu: f32,            // ADMM / IALM penalty parameter (> 0)
    lambda_res: f32,    // L1 sparsity regularization weight for residual R_t
    weight_eps: f32,    // IRLS epsilon in w_t = 1 / (|R_t| + weight_eps)
    flat_eps: f32,      // denominator floor (> 0)
    mean_flat: f32,     // mean(S) normalization scale for corrected output
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
};

@group(0) @binding(0) var<uniform> params: BasicShadingParams;
@group(0) @binding(1) var<storage, read> stack_in: array<f32>;
@group(0) @binding(2) var<storage, read> frame_baseline: array<f32>;
@group(0) @binding(3) var<storage, read_write> flat_field: array<f32>;
@group(0) @binding(4) var<storage, read_write> dark_field: array<f32>;
@group(0) @binding(5) var<storage, read_write> residual: array<f32>;
@group(0) @binding(6) var<storage, read_write> dual_y: array<f32>;
@group(0) @binding(7) var<storage, read_write> weights: array<f32>;

fn soft_threshold(u: f32, tau: f32) -> f32 {
    if (u > tau) {
        return u - tau;
    }
    if (u < -tau) {
        return u + tau;
    }
    return 0.0;
}

/// Parallel per-(frame, pixel) residual & reweighted soft-thresholding shrinkage step,
/// followed by scaled Lagrange dual multiplier and IRLS weight updates.
@compute @workgroup_size(64, 1, 1)
fn basic_residual_shrinkage(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n_pix = params.width * params.height;
    let total = n_pix * params.num_frames;
    let idx = gid.x;
    if (idx >= total) {
        return;
    }

    let frame = idx / n_pix;
    let pix = idx - frame * n_pix;

    let inv_mu = 1.0 / max(params.mu, 1e-8);
    let b_t = frame_baseline[frame];
    let s_p = flat_field[pix];
    let d_p = select(0.0, dark_field[pix], params.mode != 0u);
    let recon = s_p * b_t + d_p;

    let y_old = dual_y[idx];
    let u = stack_in[idx] - recon + y_old * inv_mu;
    let tau = (params.lambda_res * max(weights[idx], 0.0)) * inv_mu;
    let r_new = soft_threshold(u, tau);

    residual[idx] = r_new;
    dual_y[idx] = y_old + params.mu * (stack_in[idx] - recon - r_new);
    weights[idx] = 1.0 / (abs(r_new) + max(params.weight_eps, 1e-6));
}

/// Parallel per-pixel closed-form least-squares update of flat-field `S(p)` and optional
/// dark-field `D(p)` across all `num_frames` observations after subtracting sparse residuals.
@compute @workgroup_size(64, 1, 1)
fn basic_update_fields(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n_pix = params.width * params.height;
    let pix = gid.x;
    if (pix >= n_pix) {
        return;
    }

    let inv_mu = 1.0 / max(params.mu, 1e-8);
    var sum_b: f32 = 0.0;
    var sum_b2: f32 = 0.0;
    var sum_z: f32 = 0.0;
    var sum_bz: f32 = 0.0;

    for (var t: u32 = 0u; t < params.num_frames; t = t + 1u) {
        let idx = t * n_pix + pix;
        let b_t = frame_baseline[t];
        let z_t = stack_in[idx] - residual[idx] + dual_y[idx] * inv_mu;
        sum_b = sum_b + b_t;
        sum_b2 = sum_b2 + b_t * b_t;
        sum_z = sum_z + z_t;
        sum_bz = sum_bz + b_t * z_t;
    }

    let eps = max(params.flat_eps, 1e-9);
    if (params.mode == 0u) {
        let s_new = max(sum_bz / max(sum_b2, eps), eps);
        flat_field[pix] = s_new;
        dark_field[pix] = 0.0;
    } else {
        let tf = f32(params.num_frames);
        let det = tf * sum_b2 - sum_b * sum_b;
        if (abs(det) > 1e-6) {
            let s_new = (tf * sum_bz - sum_b * sum_z) / det;
            let d_new = (sum_b2 * sum_z - sum_b * sum_bz) / det;
            flat_field[pix] = max(s_new, eps);
            dark_field[pix] = d_new;
        } else {
            let s_new = max(sum_bz / max(sum_b2, eps), eps);
            flat_field[pix] = s_new;
            dark_field[pix] = 0.0;
        }
    }
}

/// Apply flat-field and dark-field illumination correction to every frame in `stack_in`,
/// writing the corrected images into `residual` (reused as output buffer to keep binding count <= 8).
///
/// - Retrospective BaSiC mode (`mode <= 1`): `I_corr = max(I - D, 0) / max(S, eps) * mean_flat`
/// - Prospective calibration mode (`mode == 2`): `I_corr = max(I - D, 0) / max(F - D, eps) * mean_flat`
@compute @workgroup_size(64, 1, 1)
fn apply_shading_correction(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n_pix = params.width * params.height;
    let total = n_pix * params.num_frames;
    let idx = gid.x;
    if (idx >= total) {
        return;
    }

    let pix = idx - (idx / n_pix) * n_pix;
    let raw = stack_in[idx];
    let d_p = select(0.0, dark_field[pix], params.mode != 0u);
    let f_p = flat_field[pix];
    let eps = max(params.flat_eps, 1e-9);

    let num = max(raw - d_p, 0.0);
    let den_raw = select(f_p, f_p - d_p, params.mode == 2u);
    let den = max(den_raw, eps);
    residual[idx] = (num / den) * params.mean_flat;
}
