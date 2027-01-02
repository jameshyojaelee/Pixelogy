// Pixelogy shared WGSL compute shader: Separable 3D radix-2 Stockham FFT,
// complex OTF multiplication, and Richardson-Lucy deconvolution update.
//
// Shared verbatim between native `pixelogy-wgpu` (Metal/Vulkan/DX12) and
// Browser WebGPU (`packages/pixelogy-gpu`).
//
// Buffer convention:
// - Complex 3D volumes are stored as flat row-major `array<vec2<f32>>` of length
//   `nx * ny * nz`, indexed as `idx = (z * ny + y) * nx + x`, with `.x = re`, `.y = im`.
// - `nx`, `ny`, `nz` must each be a power of 2 (>= 1; axes of length 1 are skipped).

struct Fft3dRlParams {
    nx: u32,
    ny: u32,
    nz: u32,
    axis: u32,          // 0 = X, 1 = Y, 2 = Z
    sub_dft_len: u32,   // m = 2^stage (1, 2, 4, ..., N/2)
    stride_len: u32,    // L = N / (2 * m)
    inverse: u32,       // 0 = forward (-2*pi), 1 = inverse (+2*pi, scaled by 1/N at L==1)
    conjugate_otf: u32, // 0 = H * X, 1 = conj(H) * X
    eps: f32,           // denominator floor for RL ratio = observed / max(conv, eps)
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
};

@group(0) @binding(0) var<uniform> params: Fft3dRlParams;
@group(0) @binding(1) var<storage, read> buf_a: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> buf_b: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read_write> buf_out: array<vec2<f32>>;

const TWO_PI: f32 = 6.28318530717958647692;

fn cmul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

fn cmul_conj(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(a.x * b.x + a.y * b.y, a.y * b.x - a.x * b.y);
}

fn voxel_index(x: u32, y: u32, z: u32) -> u32 {
    return (z * params.ny + y) * params.nx + x;
}

/// One stage of auto-sorting radix-2 DIT Stockham FFT along `params.axis` (0=X, 1=Y, 2=Z).
/// Dispatched with `ceil((nx * ny * nz / 2) / 64)` workgroups along X.
@compute @workgroup_size(64, 1, 1)
fn stockham_fft_stage(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total_voxels = params.nx * params.ny * params.nz;
    let total_butterflies = total_voxels >> 1u;
    let tid = gid.x;
    if (tid >= total_butterflies) {
        return;
    }

    var axis_len: u32 = params.nx;
    if (params.axis == 1u) {
        axis_len = params.ny;
    } else if (params.axis == 2u) {
        axis_len = params.nz;
    }
    if (axis_len <= 1u) {
        return;
    }

    let half_axis = axis_len >> 1u;
    let line_id = tid / half_axis;
    let t = tid - line_id * half_axis;

    let m = params.sub_dft_len;
    let l = params.stride_len;
    let k = t / l;
    let j = t - k * l;

    let in_pos0 = k * (2u * l) + j;
    let in_pos1 = in_pos0 + l;
    let out_pos0 = k * l + j;
    let out_pos1 = (k + m) * l + j;

    var in_idx0: u32 = 0u;
    var in_idx1: u32 = 0u;
    var out_idx0: u32 = 0u;
    var out_idx1: u32 = 0u;

    if (params.axis == 0u) {
        let z = line_id / params.ny;
        let y = line_id - z * params.ny;
        in_idx0 = voxel_index(in_pos0, y, z);
        in_idx1 = voxel_index(in_pos1, y, z);
        out_idx0 = voxel_index(out_pos0, y, z);
        out_idx1 = voxel_index(out_pos1, y, z);
    } else if (params.axis == 1u) {
        let z = line_id / params.nx;
        let x = line_id - z * params.nx;
        in_idx0 = voxel_index(x, in_pos0, z);
        in_idx1 = voxel_index(x, in_pos1, z);
        out_idx0 = voxel_index(x, out_pos0, z);
        out_idx1 = voxel_index(x, out_pos1, z);
    } else {
        let y = line_id / params.nx;
        let x = line_id - y * params.nx;
        in_idx0 = voxel_index(x, y, in_pos0);
        in_idx1 = voxel_index(x, y, in_pos1);
        out_idx0 = voxel_index(x, y, out_pos0);
        out_idx1 = voxel_index(x, y, out_pos1);
    }

    let a = buf_a[in_idx0];
    let b = buf_a[in_idx1];

    let sign = select(-1.0, 1.0, params.inverse != 0u);
    let angle = sign * TWO_PI * f32(k) / f32(2u * m);
    let twiddle = vec2<f32>(cos(angle), sin(angle));
    let wb = cmul(twiddle, b);

    var y0 = a + wb;
    var y1 = a - wb;

    // Apply 1/N inverse normalization on the final Stockham stage (L == 1).
    if (params.inverse != 0u && l == 1u) {
        let inv_n = 1.0 / f32(axis_len);
        y0 = y0 * inv_n;
        y1 = y1 * inv_n;
    }

    buf_out[out_idx0] = y0;
    buf_out[out_idx1] = y1;
}

/// Pointwise complex spectral multiplication: `buf_out[i] = buf_a[i] * otf` (or `conj(otf)`).
@compute @workgroup_size(64, 1, 1)
fn complex_mul_otf(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total = params.nx * params.ny * params.nz;
    let i = gid.x;
    if (i >= total) {
        return;
    }
    let spec = buf_a[i];
    let otf = buf_b[i];
    if (params.conjugate_otf != 0u) {
        buf_out[i] = cmul_conj(spec, otf);
    } else {
        buf_out[i] = cmul(spec, otf);
    }
}

/// Richardson-Lucy ratio step: `ratio = observed / max(conv, eps)` (with `0` when `observed <= 0`).
/// `buf_a` holds forward-convolved estimate `H * x`; `buf_b` holds observed volume `y`.
@compute @workgroup_size(64, 1, 1)
fn rl_ratio(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total = params.nx * params.ny * params.nz;
    let i = gid.x;
    if (i >= total) {
        return;
    }
    let conv_re = buf_a[i].x;
    let obs_re = max(buf_b[i].x, 0.0);
    let denom = max(conv_re, params.eps);
    let ratio = select(0.0, obs_re / denom, obs_re > 0.0);
    buf_out[i] = vec2<f32>(ratio, 0.0);
}

/// Richardson-Lucy multiplicative update: `est_new = max(est_old * max(corr, 0.0), 0.0)`.
/// `buf_a` holds back-projected correction `H^T * ratio`; `buf_b` holds current estimate `x`.
@compute @workgroup_size(64, 1, 1)
fn rl_update(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total = params.nx * params.ny * params.nz;
    let i = gid.x;
    if (i >= total) {
        return;
    }
    let corr = max(buf_a[i].x, 0.0);
    let est = max(buf_b[i].x, 0.0);
    let updated = max(est * corr, 0.0);
    buf_out[i] = vec2<f32>(updated, 0.0);
}
