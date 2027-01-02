// Pixelogy shared WGSL compute shader: Multi-scale Lucas-Kanade & Horn-Schunck dense
// optical-flow bilinear warp, spatial/temporal Jacobian gradients, iterative flow update,
// and coarse-to-fine 2x pyramid upsampling.
//
// Shared verbatim between native `pixelogy-wgpu` (Metal/Vulkan/DX12) and
// Browser WebGPU (`packages/pixelogy-gpu`).
//
// Brightness constancy convention:
//   moving(x + u(x, y), y + v(x, y)) ~= fixed(x, y)
//   It = moving(x + u, y + v) - fixed(x, y)
//   Ix * du + Iy * dv = -It

struct OptFlowParams {
    width: u32,
    height: u32,
    coarse_width: u32,
    coarse_height: u32,
    window_radius: u32, // Lucas-Kanade half-window radius (e.g., 2 -> 5x5 window)
    mode: u32,          // 0 = Lucas-Kanade, 1 = Horn-Schunck
    _pad0: u32,
    _pad1: u32,
    alpha: f32,         // Horn-Schunck smoothness regularization weight alpha
    damping: f32,       // Tikhonov diagonal damping for 2x2 Lucas-Kanade normal matrix
    max_step: f32,      // per-iteration displacement clamp in pixels
    scale_factor: f32,  // coarse-to-fine flow vector scale (typically 2.0)
};

@group(0) @binding(0) var<uniform> params: OptFlowParams;
@group(0) @binding(1) var<storage, read> fixed_img: array<f32>;
@group(0) @binding(2) var<storage, read> moving_img: array<f32>;
@group(0) @binding(3) var<storage, read> flow_in: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read_write> grad_buf: array<vec4<f32>>; // (warped, Ix, Iy, It)
@group(0) @binding(5) var<storage, read_write> flow_out: array<vec2<f32>>;

fn sample_moving_bilinear(fx: f32, fy: f32) -> f32 {
    let max_x = f32(params.width - 1u);
    let max_y = f32(params.height - 1u);
    let cx = clamp(fx, 0.0, max_x);
    let cy = clamp(fy, 0.0, max_y);

    let x0 = u32(floor(cx));
    let y0 = u32(floor(cy));
    let x1 = min(x0 + 1u, params.width - 1u);
    let y1 = min(y0 + 1u, params.height - 1u);

    let tx = cx - f32(x0);
    let ty = cy - f32(y0);

    let w = params.width;
    let v00 = moving_img[y0 * w + x0];
    let v10 = moving_img[y0 * w + x1];
    let v01 = moving_img[y1 * w + x0];
    let v11 = moving_img[y1 * w + x1];

    let top = mix(v00, v10, tx);
    let bot = mix(v01, v11, tx);
    return mix(top, bot, ty);
}

/// Bilinearly warp `moving_img` by `flow_in` and compute central-difference spatial gradients
/// `(Ix, Iy)` and brightness residual `It = warped - fixed` packed into `grad_buf`.
@compute @workgroup_size(8, 8, 1)
fn warp_and_gradients(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let idx = gid.y * params.width + gid.x;
    let f = flow_in[idx];
    let wx = f32(gid.x) + f.x;
    let wy = f32(gid.y) + f.y;

    let warped = sample_moving_bilinear(wx, wy);
    let ix = 0.5 * (sample_moving_bilinear(wx + 1.0, wy) - sample_moving_bilinear(wx - 1.0, wy));
    let iy = 0.5 * (sample_moving_bilinear(wx, wy + 1.0) - sample_moving_bilinear(wx, wy - 1.0));
    let it = warped - fixed_img[idx];

    grad_buf[idx] = vec4<f32>(warped, ix, iy, it);
}

/// Iterative Lucas-Kanade local-window Jacobian update:
/// solves `(J^T W J + damping * I) * [du, dv]^T = -J^T W It` over `(2r+1)x(2r+1)` window.
@compute @workgroup_size(8, 8, 1)
fn lucas_kanade_update(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let r = i32(params.window_radius);
    let w_i = i32(params.width);
    let h_i = i32(params.height);
    let x0 = i32(gid.x);
    let y0 = i32(gid.y);
    let sigma = max(f32(r) * 0.5, 0.75);
    let inv_2s2 = 1.0 / (2.0 * sigma * sigma);

    var sxx: f32 = 0.0;
    var syy: f32 = 0.0;
    var sxy: f32 = 0.0;
    var bx: f32 = 0.0;
    var by: f32 = 0.0;

    for (var dy: i32 = -r; dy <= r; dy = dy + 1) {
        let ny = u32(clamp(y0 + dy, 0, h_i - 1));
        for (var dx: i32 = -r; dx <= r; dx = dx + 1) {
            let nx = u32(clamp(x0 + dx, 0, w_i - 1));
            let g = grad_buf[ny * params.width + nx];
            let ix = g.y;
            let iy = g.z;
            let it = g.w;
            let dist2 = f32(dx * dx + dy * dy);
            let wt = exp(-dist2 * inv_2s2);

            sxx = sxx + wt * ix * ix;
            syy = syy + wt * iy * iy;
            sxy = sxy + wt * ix * iy;
            bx = bx - wt * ix * it;
            by = by - wt * iy * it;
        }
    }

    let damp = max(params.damping, 1e-6);
    let a00 = sxx + damp;
    let a11 = syy + damp;
    let det = a00 * a11 - sxy * sxy;

    var du: f32 = 0.0;
    var dv: f32 = 0.0;
    if (abs(det) > 1e-10) {
        du = (a11 * bx - sxy * by) / det;
        dv = (a00 * by - sxy * bx) / det;
    }

    let step = max(params.max_step, 0.0);
    du = clamp(du, -step, step);
    dv = clamp(dv, -step, step);

    let idx = gid.y * params.width + gid.x;
    flow_out[idx] = flow_in[idx] + vec2<f32>(du, dv);
}

/// Variational Horn-Schunck Jacobi iteration with 4-neighbor flow smoothing and
/// incremental brightness-constancy linearization around the warped flow `flow_in`.
@compute @workgroup_size(8, 8, 1)
fn horn_schunck_update(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let w = params.width;
    let h = params.height;
    let x = gid.x;
    let y = gid.y;
    let idx = y * w + x;

    let xm = select(x - 1u, 0u, x == 0u);
    let xp = min(x + 1u, w - 1u);
    let ym = select(y - 1u, 0u, y == 0u);
    let yp = min(y + 1u, h - 1u);

    let f_cur = flow_in[idx];
    let f_avg = 0.25 * (
        flow_in[y * w + xm]
        + flow_in[y * w + xp]
        + flow_in[ym * w + x]
        + flow_in[yp * w + x]
    );

    let g = grad_buf[idx];
    let ix = g.y;
    let iy = g.z;
    let it = g.w;

    let denom = params.alpha * params.alpha + ix * ix + iy * iy + max(params.damping, 1e-8);
    let num = ix * (f_avg.x - f_cur.x) + iy * (f_avg.y - f_cur.y) + it;
    let f_new = f_avg - vec2<f32>(ix, iy) * (num / denom);

    let step = max(params.max_step, 0.0);
    let delta = clamp(f_new - f_cur, vec2<f32>(-step, -step), vec2<f32>(step, step));
    flow_out[idx] = f_cur + delta;
}

/// Bilinearly upsample a coarse pyramid flow field (`coarse_width x coarse_height` in `flow_in`)
/// to `(width x height)` in `flow_out` and scale displacements by `params.scale_factor`.
@compute @workgroup_size(8, 8, 1)
fn upsample_flow_2x(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let cw = params.coarse_width;
    let ch = params.coarse_height;
    let sx = (f32(gid.x) + 0.5) * (f32(cw) / f32(params.width)) - 0.5;
    let sy = (f32(gid.y) + 0.5) * (f32(ch) / f32(params.height)) - 0.5;

    let cx = clamp(sx, 0.0, f32(cw - 1u));
    let cy = clamp(sy, 0.0, f32(ch - 1u));
    let x0 = u32(floor(cx));
    let y0 = u32(floor(cy));
    let x1 = min(x0 + 1u, cw - 1u);
    let y1 = min(y0 + 1u, ch - 1u);
    let tx = cx - f32(x0);
    let ty = cy - f32(y0);

    let f00 = flow_in[y0 * cw + x0];
    let f10 = flow_in[y0 * cw + x1];
    let f01 = flow_in[y1 * cw + x0];
    let f11 = flow_in[y1 * cw + x1];

    let interp = mix(mix(f00, f10, tx), mix(f01, f11, tx), ty);
    flow_out[gid.y * params.width + gid.x] = interp * params.scale_factor;
}
