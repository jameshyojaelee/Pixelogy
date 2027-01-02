// Pixelogy shared WGSL compute shader: Separable 3D Gaussian 0th/1st/2nd derivative
// convolution + analytical 3x3 symmetric eigenvalue Frangi (1998) 3D vesselness filter.
//
// Shared verbatim between native `pixelogy-wgpu` (Metal/Vulkan/DX12) and
// Browser WebGPU (`packages/pixelogy-gpu`).
//
// Matches the exact reflect-boundary separable convolution, Cardano/Smith trigonometric
// 3x3 symmetric eigensolver (`|lambda_1| <= |lambda_2| <= |lambda_3|`), and multi-scale
// Frangi response in `pixelogy-engine/src/vesselness.rs`.

struct HessianFrangiParams {
    nx: u32,
    ny: u32,
    nz: u32,
    axis: u32,        // 0 = X, 1 = Y, 2 = Z
    radius: u32,      // half-length of 1D kernel (kernel length = 2 * radius + 1)
    polarity: u32,    // 0 = BrightTubes (l2 < 0 && l3 < 0), 1 = DarkTubes (l2 > 0 && l3 > 0)
    accumulate: u32,  // 0 = overwrite dst_buf, 1 = max-aggregate across scales
    _pad0: u32,
    scale2: f32,      // sigma^2 scale-normalization factor
    inv_2alpha2: f32, // 1 / (2 * alpha^2)
    inv_2beta2: f32,  // 1 / (2 * beta^2)
    inv_2c2: f32,     // 1 / (2 * c^2)
};

@group(0) @binding(0) var<uniform> params: HessianFrangiParams;
@group(0) @binding(1) var<storage, read> src_vol: array<f32>;
@group(0) @binding(2) var<storage, read> kernel_buf: array<f32>;
@group(0) @binding(3) var<storage, read> hessian_buf: array<f32>;
@group(0) @binding(4) var<storage, read_write> dst_buf: array<f32>;
@group(0) @binding(5) var<storage, read_write> eigen_buf: array<vec4<f32>>;

const TAU_OVER_3: f32 = 2.09439510239319549231;

fn reflect_index(idx: i32, len: i32) -> u32 {
    if (len <= 1) {
        return 0u;
    }
    if (idx < 0) {
        return u32(min(-idx, len - 1));
    }
    if (idx >= len) {
        let excess = idx - (len - 1);
        return u32(max(len - 1 - excess, 0));
    }
    return u32(idx);
}

fn voxel_index(x: u32, y: u32, z: u32) -> u32 {
    return (z * params.ny + y) * params.nx + x;
}

/// Analytical eigenvalues of a real 3x3 symmetric matrix sorted by ascending
/// absolute value: `|lambda_1| <= |lambda_2| <= |lambda_3|` (Frangi 1998).
fn symmetric_eigenvalues_3x3(
    a00: f32,
    a01: f32,
    a02: f32,
    a11: f32,
    a12: f32,
    a22: f32,
) -> vec3<f32> {
    let p1 = a01 * a01 + a02 * a02 + a12 * a12;
    let diag_sq = a00 * a00 + a11 * a11 + a22 * a22;

    var e0: f32 = a00;
    var e1: f32 = a11;
    var e2: f32 = a22;

    if (p1 > 1e-12 * max(diag_sq, 1e-20)) {
        let q = (a00 + a11 + a22) / 3.0;
        let d0 = a00 - q;
        let d1 = a11 - q;
        let d2 = a22 - q;
        let p2 = d0 * d0 + d1 * d1 + d2 * d2 + 2.0 * p1;
        let p = sqrt(max(p2 / 6.0, 0.0));
        if (p > 1e-12) {
            let inv_p = 1.0 / p;
            let b00 = d0 * inv_p;
            let b11 = d1 * inv_p;
            let b22 = d2 * inv_p;
            let b01 = a01 * inv_p;
            let b02 = a02 * inv_p;
            let b12 = a12 * inv_p;

            let det_b = b00 * (b11 * b22 - b12 * b12)
                - b01 * (b01 * b22 - b12 * b02)
                + b02 * (b01 * b12 - b11 * b02);
            let r = clamp(0.5 * det_b, -1.0, 1.0);
            let phi = acos(r) / 3.0;

            e0 = q + 2.0 * p * cos(phi);
            e2 = q + 2.0 * p * cos(phi + TAU_OVER_3);
            e1 = 3.0 * q - e0 - e2;
        } else {
            e0 = q;
            e1 = q;
            e2 = q;
        }
    }

    // Sort ascending by |lambda| via 3-element sorting network.
    if (abs(e0) > abs(e1)) {
        let tmp = e0;
        e0 = e1;
        e1 = tmp;
    }
    if (abs(e1) > abs(e2)) {
        let tmp = e1;
        e1 = e2;
        e2 = tmp;
    }
    if (abs(e0) > abs(e1)) {
        let tmp = e0;
        e0 = e1;
        e1 = tmp;
    }
    return vec3<f32>(e0, e1, e2);
}

/// Separable 1D Gaussian (0th/1st/2nd derivative) convolution along X, Y, or Z with
/// reflect-clamped boundary handling.
@compute @workgroup_size(4, 4, 4)
fn convolve_axis_3d(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.nx || gid.y >= params.ny || gid.z >= params.nz) {
        return;
    }
    let r = i32(params.radius);
    let klen = 2 * r + 1;
    var acc: f32 = 0.0;

    if (params.axis == 0u) {
        let nx_i = i32(params.nx);
        let x0 = i32(gid.x);
        for (var ki: i32 = 0; ki < klen; ki = ki + 1) {
            let sx = reflect_index(x0 + ki - r, nx_i);
            acc = acc + src_vol[voxel_index(sx, gid.y, gid.z)] * kernel_buf[u32(ki)];
        }
    } else if (params.axis == 1u) {
        let ny_i = i32(params.ny);
        let y0 = i32(gid.y);
        for (var ki: i32 = 0; ki < klen; ki = ki + 1) {
            let sy = reflect_index(y0 + ki - r, ny_i);
            acc = acc + src_vol[voxel_index(gid.x, sy, gid.z)] * kernel_buf[u32(ki)];
        }
    } else {
        let nz_i = i32(params.nz);
        let z0 = i32(gid.z);
        for (var ki: i32 = 0; ki < klen; ki = ki + 1) {
            let sz = reflect_index(z0 + ki - r, nz_i);
            acc = acc + src_vol[voxel_index(gid.x, gid.y, sz)] * kernel_buf[u32(ki)];
        }
    }

    dst_buf[voxel_index(gid.x, gid.y, gid.z)] = acc;
}

/// Compute scale-normalized 3x3 Hessian eigenvalues `(l1, l2, l3)` and Frobenius norm `S`.
/// `hessian_buf` stores 6 planar volumes `[hxx | hxy | hxz | hyy | hyz | hzz]` of stride `N`.
@compute @workgroup_size(4, 4, 4)
fn hessian_eigenvalues_3d(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.nx || gid.y >= params.ny || gid.z >= params.nz) {
        return;
    }
    let n = params.nx * params.ny * params.nz;
    let idx = voxel_index(gid.x, gid.y, gid.z);
    let s2 = params.scale2;

    let hxx = hessian_buf[idx] * s2;
    let hxy = hessian_buf[n + idx] * s2;
    let hxz = hessian_buf[2u * n + idx] * s2;
    let hyy = hessian_buf[3u * n + idx] * s2;
    let hyz = hessian_buf[4u * n + idx] * s2;
    let hzz = hessian_buf[5u * n + idx] * s2;

    let ev = symmetric_eigenvalues_3x3(hxx, hxy, hxz, hyy, hyz, hzz);
    let s_norm = sqrt(ev.x * ev.x + ev.y * ev.y + ev.z * ev.z);

    eigen_buf[idx] = vec4<f32>(ev.x, ev.y, ev.z, s_norm);
    dst_buf[idx] = s_norm;
}

/// Evaluate Frangi (1998) 3D tubular vesselness from `eigen_buf` and optionally max-aggregate
/// into `dst_buf` across scales.
@compute @workgroup_size(4, 4, 4)
fn frangi_vesselness_3d(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.nx || gid.y >= params.ny || gid.z >= params.nz) {
        return;
    }
    let idx = voxel_index(gid.x, gid.y, gid.z);
    let ev = eigen_buf[idx];
    let l1 = ev.x;
    let l2 = ev.y;
    let l3 = ev.z;
    let s_norm = ev.w;

    var valid_sign = false;
    if (params.polarity == 0u) {
        valid_sign = (l2 < 0.0) && (l3 < 0.0);
    } else {
        valid_sign = (l2 > 0.0) && (l3 > 0.0);
    }

    var v: f32 = 0.0;
    let abs_l2 = abs(l2);
    let abs_l3 = abs(l3);
    if (valid_sign && abs_l2 > 1e-12 && abs_l3 > 1e-12 && params.inv_2c2 > 0.0) {
        let ra = abs_l2 / abs_l3;
        let rb = abs(l1) / sqrt(abs_l2 * abs_l3);
        let term_plate = 1.0 - exp(-(ra * ra) * params.inv_2alpha2);
        let term_blob = exp(-(rb * rb) * params.inv_2beta2);
        let term_struct = 1.0 - exp(-(s_norm * s_norm) * params.inv_2c2);
        v = clamp(term_plate * term_blob * term_struct, 0.0, 1.0);
    }

    if (params.accumulate != 0u) {
        dst_buf[idx] = max(dst_buf[idx], v);
    } else {
        dst_buf[idx] = v;
    }
}
