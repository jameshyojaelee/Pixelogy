/**
 * Hardware 3D volume and segmented-surface raymarching shaders for Pixelogy:
 * - WGSL (`VOLUME3D_VERTEX_WGSL`, `VOLUME3D_FRAGMENT_WGSL`) for WebGPU `texture_3d<f32>` + `texture_3d<u32>`
 * - GLSL ES 3.00 (`VOLUME3D_VERTEX_GLSL`, `VOLUME3D_FRAGMENT_GLSL`) for WebGL2 `sampler3D` + `usampler3D`
 *
 * Supports four rendering modes with orthogonal XYZ clip planes:
 *   0 = mip               (Maximum Intensity Projection across RGBA composited volume)
 *   1 = alpha             (Front-to-back Beer-Lambert alpha compositing with early termination)
 *   2 = isosurface        (Binary-refined iso-threshold hit + 6-tap central-difference Blinn-Phong)
 *   3 = segmented_surface (3D instance label surface raycast + discrete normal shading + Glasbey/intensity LUT + selected-ID Fresnel highlight rim)
 */

export const VOLUME3D_UNIFORM_FLOATS = 36; // 9 x vec4 = 144 bytes

export const VOLUME3D_VERTEX_WGSL = /* wgsl */ `
@vertex fn vertex(@builtin(vertex_index) idx: u32) -> @builtin(position) vec4<f32> {
  let xy = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>(3.0, -1.0),
    vec2<f32>(-1.0, 3.0),
  );
  return vec4<f32>(xy[idx], 0.0, 1.0);
}
`;

export const VOLUME3D_FRAGMENT_WGSL = /* wgsl */ `
struct Volume3dUniforms {
  viewport: vec4<f32>,       // (width, height, focal, zScale)
  cameraPos: vec4<f32>,      // (cx, cy, cz, stepCount)
  cameraRight: vec4<f32>,    // (rx, ry, rz, aspect)
  cameraDown: vec4<f32>,     // (dx, dy, dz, alphaDensity)
  cameraForward: vec4<f32>,  // (fx, fy, fz, isoThreshold)
  boxHalfExtents: vec4<f32>, // (hx, hy, hz, mode: 0=mip 1=alpha 2=iso 3=seg)
  clipMin: vec4<f32>,        // (clipX0, clipY0, clipZ0, labelColorMode: 0=glasbey 1=intensity)
  clipMax: vec4<f32>,        // (clipX1, clipY1, clipZ1, showLabels)
  volDims: vec4<u32>,        // (vx, vy, nz, selectedLabelId)
};

@group(0) @binding(0) var<uniform> u: Volume3dUniforms;
@group(0) @binding(1) var volumeTex: texture_3d<f32>;
@group(0) @binding(2) var volumeSampler: sampler;
@group(0) @binding(3) var labelTex: texture_3d<u32>;
@group(0) @binding(4) var labelIntensityTex: texture_2d<f32>;

fn intersectBox(ro: vec3<f32>, rd: vec3<f32>, bmin: vec3<f32>, bmax: vec3<f32>) -> vec2<f32> {
  let invD = vec3<f32>(
    select(1.0 / rd.x, 1e9, abs(rd.x) < 1e-7),
    select(1.0 / rd.y, 1e9, abs(rd.y) < 1e-7),
    select(1.0 / rd.z, 1e9, abs(rd.z) < 1e-7),
  );
  let t0s = (bmin - ro) * invD;
  let t1s = (bmax - ro) * invD;
  let tsmaller = min(t0s, t1s);
  let tbigger = max(t0s, t1s);
  let tNear = max(max(tsmaller.x, tsmaller.y), max(tsmaller.z, 0.0));
  let tFar = min(min(tbigger.x, tbigger.y), tbigger.z);
  return vec2<f32>(tNear, tFar);
}

fn worldToUvw(p: vec3<f32>) -> vec3<f32> {
  let he = max(u.boxHalfExtents.xyz, vec3<f32>(1e-5));
  return p / (2.0 * he) + vec3<f32>(0.5);
}

fn sampleVol(uvw: vec3<f32>) -> vec4<f32> {
  let c = clamp(uvw, vec3<f32>(0.0), vec3<f32>(1.0));
  return textureSampleLevel(volumeTex, volumeSampler, c, 0.0);
}

fn sampleLabel(uvw: vec3<f32>) -> u32 {
  let dims = vec3<i32>(i32(u.volDims.x), i32(u.volDims.y), i32(u.volDims.z));
  if (dims.x <= 0 || dims.y <= 0 || dims.z <= 0) {
    return 0u;
  }
  let q = clamp(
    vec3<i32>(floor(uvw * vec3<f32>(f32(dims.x), f32(dims.y), f32(dims.z)))),
    vec3<i32>(0),
    dims - vec3<i32>(1),
  );
  return textureLoad(labelTex, q, 0).r;
}

fn sampleLabelCoord(q: vec3<i32>) -> u32 {
  let dims = vec3<i32>(i32(u.volDims.x), i32(u.volDims.y), i32(u.volDims.z));
  if (any(q < vec3<i32>(0)) || any(q >= dims)) {
    return 0u;
  }
  return textureLoad(labelTex, q, 0).r;
}

fn glasbeyColor(id: u32) -> vec3<f32> {
  let palette = array<vec3<f32>, 16>(
    vec3<f32>(0.90, 0.35, 0.25),
    vec3<f32>(0.22, 0.68, 0.88),
    vec3<f32>(0.25, 0.78, 0.45),
    vec3<f32>(0.95, 0.78, 0.20),
    vec3<f32>(0.76, 0.40, 0.86),
    vec3<f32>(0.96, 0.56, 0.16),
    vec3<f32>(0.20, 0.82, 0.78),
    vec3<f32>(0.92, 0.32, 0.64),
    vec3<f32>(0.58, 0.82, 0.24),
    vec3<f32>(0.42, 0.54, 0.96),
    vec3<f32>(0.88, 0.58, 0.52),
    vec3<f32>(0.45, 0.88, 0.68),
    vec3<f32>(0.94, 0.68, 0.80),
    vec3<f32>(0.68, 0.74, 0.94),
    vec3<f32>(0.86, 0.74, 0.40),
    vec3<f32>(0.54, 0.70, 0.46),
  );
  let h = (id * 2654435761u) >> 24u;
  return palette[h % 16u];
}

fn viridisColor(tIn: f32) -> vec3<f32> {
  let t = clamp(tIn, 0.0, 1.0);
  let c0 = vec3<f32>(0.267, 0.005, 0.329);
  let c1 = vec3<f32>(0.229, 0.322, 0.546);
  let c2 = vec3<f32>(0.128, 0.567, 0.551);
  let c3 = vec3<f32>(0.369, 0.789, 0.383);
  let c4 = vec3<f32>(0.993, 0.906, 0.144);
  if (t < 0.25) { return mix(c0, c1, t * 4.0); }
  if (t < 0.50) { return mix(c1, c2, (t - 0.25) * 4.0); }
  if (t < 0.75) { return mix(c2, c3, (t - 0.50) * 4.0); }
  return mix(c3, c4, (t - 0.75) * 4.0);
}

fn labelBaseColor(id: u32) -> vec3<f32> {
  if (u.clipMin.w >= 0.5) {
    let lutDims = textureDimensions(labelIntensityTex);
    if (lutDims.x > 0u && lutDims.y > 0u) {
      let lx = i32(id % lutDims.x);
      let ly = i32(min(id / lutDims.x, lutDims.y - 1u));
      let intensity = textureLoad(labelIntensityTex, vec2<i32>(lx, ly), 0).r;
      return viridisColor(intensity);
    }
  }
  return glasbeyColor(id);
}

fn blinnPhong(baseRgb: vec3<f32>, normalIn: vec3<f32>, viewDir: vec3<f32>) -> vec3<f32> {
  let nLen = length(normalIn);
  let n = select(viewDir, normalize(normalIn), nLen > 1e-5);
  let orientedN = select(n, -n, dot(n, viewDir) < 0.0);
  let lightDir = normalize(u.cameraRight.xyz * 0.45 - u.cameraDown.xyz * 0.55 + viewDir * 0.70);
  let halfVec = normalize(lightDir + viewDir);
  let diff = max(dot(orientedN, lightDir), 0.0);
  let spec = pow(max(dot(orientedN, halfVec), 0.0), 28.0);
  let rim = pow(1.0 - max(dot(orientedN, viewDir), 0.0), 2.5);
  return clamp(baseRgb * (0.24 + 0.74 * diff) + vec3<f32>(0.26 * spec + 0.12 * rim), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn encodeSrgb(c: vec3<f32>) -> vec3<f32> {
  let x = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
  return select(1.055 * pow(x, vec3<f32>(1.0 / 2.4)) - vec3<f32>(0.055), 12.92 * x, x <= vec3<f32>(0.0031308));
}

@fragment fn fragment(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
  let w = max(u.viewport.x, 1.0);
  let h = max(u.viewport.y, 1.0);
  let ndcX = (pos.x / w) * 2.0 - 1.0;
  let ndcY = (pos.y / h) * 2.0 - 1.0;

  let ro = u.cameraPos.xyz;
  let rd = normalize(
    u.cameraForward.xyz * u.viewport.z +
    u.cameraRight.xyz * (ndcX * u.cameraRight.w) +
    u.cameraDown.xyz * ndcY
  );

  let he = u.boxHalfExtents.xyz;
  let bmin = -he + 2.0 * he * clamp(u.clipMin.xyz, vec3<f32>(0.0), vec3<f32>(1.0));
  let bmax = -he + 2.0 * he * clamp(u.clipMax.xyz, vec3<f32>(0.0), vec3<f32>(1.0));

  let hit = intersectBox(ro, rd, bmin, bmax);
  if (hit.y <= hit.x) {
    return vec4<f32>(0.03, 0.04, 0.06, 1.0);
  }

  let steps = max(i32(u.cameraPos.w), 32);
  let dt = (hit.y - hit.x) / f32(steps);
  let mode = i32(round(u.boxHalfExtents.w));
  let viewDir = -rd;
  let showLabels = u.clipMax.w >= 0.5;
  let selectedId = u.volDims.w;

  // Mode 3: 3D Segmented Surface Raymarch
  if (mode == 3) {
    let dimsF = vec3<f32>(f32(u.volDims.x), f32(u.volDims.y), f32(u.volDims.z));
    let dimsI = vec3<i32>(i32(u.volDims.x), i32(u.volDims.y), i32(u.volDims.z));
    for (var i = 0; i < steps; i = i + 1) {
      let t = hit.x + (f32(i) + 0.5) * dt;
      let uvw = worldToUvw(ro + rd * t);
      let id = sampleLabel(uvw);
      if (id != 0u) {
        let q = clamp(vec3<i32>(floor(uvw * dimsF)), vec3<i32>(0), dimsI - vec3<i32>(1));
        let gx = f32(select(0, 1, sampleLabelCoord(q + vec3<i32>(1, 0, 0)) == id)) -
                 f32(select(0, 1, sampleLabelCoord(q - vec3<i32>(1, 0, 0)) == id));
        let gy = f32(select(0, 1, sampleLabelCoord(q + vec3<i32>(0, 1, 0)) == id)) -
                 f32(select(0, 1, sampleLabelCoord(q - vec3<i32>(0, 1, 0)) == id));
        let gz = f32(select(0, 1, sampleLabelCoord(q + vec3<i32>(0, 0, 1)) == id)) -
                 f32(select(0, 1, sampleLabelCoord(q - vec3<i32>(0, 0, 1)) == id));
        let normal = -vec3<f32>(gx, gy, gz / max(u.viewport.w, 0.05));
        let baseCol = labelBaseColor(id);
        var shaded = blinnPhong(baseCol, normal, viewDir);
        if (selectedId != 0u && id == selectedId) {
          let nLen = length(normal);
          let n = select(viewDir, normalize(normal), nLen > 1e-5);
          let orientedN = select(n, -n, dot(n, viewDir) < 0.0);
          let fresnel = pow(1.0 - max(dot(orientedN, viewDir), 0.0), 1.6);
          shaded = clamp(mix(shaded, vec3<f32>(1.0, 0.92, 0.30), 0.35 + 0.55 * fresnel), vec3<f32>(0.0), vec3<f32>(1.0));
        }
        return vec4<f32>(shaded, 1.0);
      }
    }
    return vec4<f32>(0.03, 0.04, 0.06, 1.0);
  }

  // Mode 2: Central-Difference Blinn-Phong Iso-Surface
  if (mode == 2) {
    let isoThresh = clamp(u.cameraForward.w, 0.01, 0.99);
    let stepUvw = vec3<f32>(
      1.0 / max(f32(u.volDims.x), 2.0),
      1.0 / max(f32(u.volDims.y), 2.0),
      1.0 / max(f32(u.volDims.z), 2.0),
    );
    var prevT = hit.x;
    for (var i = 0; i < steps; i = i + 1) {
      let t = hit.x + (f32(i) + 0.5) * dt;
      let uvw = worldToUvw(ro + rd * t);
      let s = sampleVol(uvw);
      if (s.a >= isoThresh) {
        var lo = prevT;
        var hi = t;
        for (var b = 0; b < 4; b = b + 1) {
          let mid = 0.5 * (lo + hi);
          let ms = sampleVol(worldToUvw(ro + rd * mid));
          if (ms.a >= isoThresh) { hi = mid; } else { lo = mid; }
        }
        let hitUvw = worldToUvw(ro + rd * hi);
        let hitCol = sampleVol(hitUvw).rgb;
        let gx = sampleVol(hitUvw + vec3<f32>(stepUvw.x, 0.0, 0.0)).a - sampleVol(hitUvw - vec3<f32>(stepUvw.x, 0.0, 0.0)).a;
        let gy = sampleVol(hitUvw + vec3<f32>(0.0, stepUvw.y, 0.0)).a - sampleVol(hitUvw - vec3<f32>(0.0, stepUvw.y, 0.0)).a;
        let gz = sampleVol(hitUvw + vec3<f32>(0.0, 0.0, stepUvw.z)).a - sampleVol(hitUvw - vec3<f32>(0.0, 0.0, stepUvw.z)).a;
        let normal = -vec3<f32>(gx, gy, gz / max(u.viewport.w, 0.05));
        let baseRgb = select(hitCol, vec3<f32>(0.85, 0.90, 0.96), dot(hitCol, hitCol) < 1e-4);
        return vec4<f32>(blinnPhong(baseRgb, normal, viewDir), 1.0);
      }
      prevT = t;
    }
    return vec4<f32>(0.03, 0.04, 0.06, 1.0);
  }

  // Mode 1: Beer-Lambert Front-to-Back Alpha Compositing
  if (mode == 1) {
    let density = max(u.cameraDown.w, 0.1);
    var accRgb = vec3<f32>(0.0);
    var accAlpha = 0.0;
    for (var i = 0; i < steps; i = i + 1) {
      let t = hit.x + (f32(i) + 0.5) * dt;
      let uvw = worldToUvw(ro + rd * t);
      let s = sampleVol(uvw);
      var col = s.rgb;
      var sigma = s.a;
      if (showLabels) {
        let id = sampleLabel(uvw);
        if (id != 0u) {
          let lcol = select(labelBaseColor(id), vec3<f32>(1.0, 0.92, 0.30), selectedId != 0u && id == selectedId);
          col = mix(col, lcol, 0.45);
          sigma = max(sigma, 0.35);
        }
      }
      let a = 1.0 - exp(-sigma * density * dt * 8.0);
      accRgb = accRgb + (1.0 - accAlpha) * a * col;
      accAlpha = accAlpha + (1.0 - accAlpha) * a;
      if (accAlpha >= 0.985) {
        break;
      }
    }
    let bg = vec3<f32>(0.03, 0.04, 0.06);
    return vec4<f32>(clamp(accRgb + (1.0 - accAlpha) * bg, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
  }

  // Mode 0: Maximum Intensity Projection (MIP)
  var maxRgb = vec3<f32>(0.0);
  var hitLabel = 0u;
  for (var i = 0; i < steps; i = i + 1) {
    let t = hit.x + (f32(i) + 0.5) * dt;
    let uvw = worldToUvw(ro + rd * t);
    let s = sampleVol(uvw);
    maxRgb = max(maxRgb, s.rgb);
    if (showLabels && hitLabel == 0u) {
      hitLabel = sampleLabel(uvw);
    }
  }
  if (showLabels && hitLabel != 0u) {
    let lcol = select(labelBaseColor(hitLabel), vec3<f32>(1.0, 0.92, 0.30), selectedId != 0u && hitLabel == selectedId);
    maxRgb = mix(maxRgb, lcol, 0.35);
  }
  return vec4<f32>(clamp(maxRgb, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
`;

export const VOLUME3D_VERTEX_GLSL = `#version 300 es
void main() {
  vec2 xy = vec2(-1.0, -1.0);
  if (gl_VertexID == 1) xy = vec2(3.0, -1.0);
  else if (gl_VertexID == 2) xy = vec2(-1.0, 3.0);
  gl_Position = vec4(xy, 0.0, 1.0);
}
`;

export const VOLUME3D_FRAGMENT_GLSL = `#version 300 es
precision highp float;
precision highp int;
precision highp sampler3D;
precision highp usampler3D;

uniform vec4 uViewport;
uniform vec4 uCameraPos;
uniform vec4 uCameraRight;
uniform vec4 uCameraDown;
uniform vec4 uCameraForward;
uniform vec4 uBoxHalfExtents;
uniform vec4 uClipMin;
uniform vec4 uClipMax;
uniform uvec4 uVolDims;

uniform sampler3D uVolumeTex;
uniform usampler3D uLabelTex;
uniform sampler2D uLabelIntensityTex;

out vec4 fragColor;

vec2 intersectBox(vec3 ro, vec3 rd, vec3 bmin, vec3 bmax) {
  vec3 invD = vec3(
    abs(rd.x) < 1e-7 ? 1e9 : 1.0 / rd.x,
    abs(rd.y) < 1e-7 ? 1e9 : 1.0 / rd.y,
    abs(rd.z) < 1e-7 ? 1e9 : 1.0 / rd.z
  );
  vec3 t0s = (bmin - ro) * invD;
  vec3 t1s = (bmax - ro) * invD;
  vec3 tsmaller = min(t0s, t1s);
  vec3 tbigger = max(t0s, t1s);
  float tNear = max(max(tsmaller.x, tsmaller.y), max(tsmaller.z, 0.0));
  float tFar = min(min(tbigger.x, tbigger.y), tbigger.z);
  return vec2(tNear, tFar);
}

vec3 worldToUvw(vec3 p) {
  vec3 he = max(uBoxHalfExtents.xyz, vec3(1e-5));
  return p / (2.0 * he) + vec3(0.5);
}

uint sampleLabelCoord(ivec3 q) {
  ivec3 dims = ivec3(int(uVolDims.x), int(uVolDims.y), int(uVolDims.z));
  if (any(lessThan(q, ivec3(0))) || any(greaterThanEqual(q, dims))) return 0u;
  return texelFetch(uLabelTex, q, 0).r;
}

uint sampleLabel(vec3 uvw) {
  ivec3 dims = ivec3(int(uVolDims.x), int(uVolDims.y), int(uVolDims.z));
  if (dims.x <= 0 || dims.y <= 0 || dims.z <= 0) return 0u;
  ivec3 q = clamp(ivec3(floor(uvw * vec3(dims))), ivec3(0), dims - ivec3(1));
  return texelFetch(uLabelTex, q, 0).r;
}

vec3 glasbeyColor(uint id) {
  uint idx = ((id * 2654435761u) >> 24u) % 16u;
  if (idx == 0u) return vec3(0.90, 0.35, 0.25);
  if (idx == 1u) return vec3(0.22, 0.68, 0.88);
  if (idx == 2u) return vec3(0.25, 0.78, 0.45);
  if (idx == 3u) return vec3(0.95, 0.78, 0.20);
  if (idx == 4u) return vec3(0.76, 0.40, 0.86);
  if (idx == 5u) return vec3(0.96, 0.56, 0.16);
  if (idx == 6u) return vec3(0.20, 0.82, 0.78);
  if (idx == 7u) return vec3(0.92, 0.32, 0.64);
  if (idx == 8u) return vec3(0.58, 0.82, 0.24);
  if (idx == 9u) return vec3(0.42, 0.54, 0.96);
  if (idx == 10u) return vec3(0.88, 0.58, 0.52);
  if (idx == 11u) return vec3(0.45, 0.88, 0.68);
  if (idx == 12u) return vec3(0.94, 0.68, 0.80);
  if (idx == 13u) return vec3(0.68, 0.74, 0.94);
  if (idx == 14u) return vec3(0.86, 0.74, 0.40);
  return vec3(0.54, 0.70, 0.46);
}

vec3 viridisColor(float tIn) {
  float t = clamp(tIn, 0.0, 1.0);
  vec3 c0 = vec3(0.267, 0.005, 0.329);
  vec3 c1 = vec3(0.229, 0.322, 0.546);
  vec3 c2 = vec3(0.128, 0.567, 0.551);
  vec3 c3 = vec3(0.369, 0.789, 0.383);
  vec3 c4 = vec3(0.993, 0.906, 0.144);
  if (t < 0.25) return mix(c0, c1, t * 4.0);
  if (t < 0.50) return mix(c1, c2, (t - 0.25) * 4.0);
  if (t < 0.75) return mix(c2, c3, (t - 0.50) * 4.0);
  return mix(c3, c4, (t - 0.75) * 4.0);
}

vec3 labelBaseColor(uint id) {
  if (uClipMin.w >= 0.5) {
    ivec2 sz = textureSize(uLabelIntensityTex, 0);
    if (sz.x > 0 && sz.y > 0) {
      int lx = int(id % uint(sz.x));
      int ly = min(int(id / uint(sz.x)), sz.y - 1);
      float intensity = texelFetch(uLabelIntensityTex, ivec2(lx, ly), 0).r;
      return viridisColor(intensity);
    }
  }
  return glasbeyColor(id);
}

vec3 blinnPhong(vec3 baseRgb, vec3 normalIn, vec3 viewDir) {
  float nLen = length(normalIn);
  vec3 n = nLen > 1e-5 ? normalize(normalIn) : viewDir;
  if (dot(n, viewDir) < 0.0) n = -n;
  vec3 lightDir = normalize(uCameraRight.xyz * 0.45 - uCameraDown.xyz * 0.55 + viewDir * 0.70);
  vec3 halfVec = normalize(lightDir + viewDir);
  float diff = max(dot(n, lightDir), 0.0);
  float spec = pow(max(dot(n, halfVec), 0.0), 28.0);
  float rim = pow(1.0 - max(dot(n, viewDir), 0.0), 2.5);
  return clamp(baseRgb * (0.24 + 0.74 * diff) + vec3(0.26 * spec + 0.12 * rim), 0.0, 1.0);
}

void main() {
  float w = max(uViewport.x, 1.0);
  float h = max(uViewport.y, 1.0);
  float ndcX = (gl_FragCoord.x / w) * 2.0 - 1.0;
  float ndcY = ((h - gl_FragCoord.y) / h) * 2.0 - 1.0;

  vec3 ro = uCameraPos.xyz;
  vec3 rd = normalize(
    uCameraForward.xyz * uViewport.z +
    uCameraRight.xyz * (ndcX * uCameraRight.w) +
    uCameraDown.xyz * ndcY
  );

  vec3 he = uBoxHalfExtents.xyz;
  vec3 bmin = -he + 2.0 * he * clamp(uClipMin.xyz, 0.0, 1.0);
  vec3 bmax = -he + 2.0 * he * clamp(uClipMax.xyz, 0.0, 1.0);

  vec2 hit = intersectBox(ro, rd, bmin, bmax);
  if (hit.y <= hit.x) {
    fragColor = vec4(0.03, 0.04, 0.06, 1.0);
    return;
  }

  int steps = max(int(uCameraPos.w), 32);
  float dt = (hit.y - hit.x) / float(steps);
  int mode = int(floor(uBoxHalfExtents.w + 0.5));
  vec3 viewDir = -rd;
  bool showLabels = uClipMax.w >= 0.5;
  uint selectedId = uVolDims.w;

  if (mode == 3) {
    ivec3 dimsI = ivec3(int(uVolDims.x), int(uVolDims.y), int(uVolDims.z));
    vec3 dimsF = vec3(dimsI);
    for (int i = 0; i < 512; i++) {
      if (i >= steps) break;
      float t = hit.x + (float(i) + 0.5) * dt;
      vec3 uvw = worldToUvw(ro + rd * t);
      uint id = sampleLabel(uvw);
      if (id != 0u) {
        ivec3 q = clamp(ivec3(floor(uvw * dimsF)), ivec3(0), dimsI - ivec3(1));
        float gx = float(sampleLabelCoord(q + ivec3(1, 0, 0)) == id) - float(sampleLabelCoord(q - ivec3(1, 0, 0)) == id);
        float gy = float(sampleLabelCoord(q + ivec3(0, 1, 0)) == id) - float(sampleLabelCoord(q - ivec3(0, 1, 0)) == id);
        float gz = float(sampleLabelCoord(q + ivec3(0, 0, 1)) == id) - float(sampleLabelCoord(q - ivec3(0, 0, 1)) == id);
        vec3 normal = -vec3(gx, gy, gz / max(uViewport.w, 0.05));
        vec3 shaded = blinnPhong(labelBaseColor(id), normal, viewDir);
        if (selectedId != 0u && id == selectedId) {
          float nLen = length(normal);
          vec3 n = nLen > 1e-5 ? normalize(normal) : viewDir;
          if (dot(n, viewDir) < 0.0) n = -n;
          float fresnel = pow(1.0 - max(dot(n, viewDir), 0.0), 1.6);
          shaded = clamp(mix(shaded, vec3(1.0, 0.92, 0.30), 0.35 + 0.55 * fresnel), 0.0, 1.0);
        }
        fragColor = vec4(shaded, 1.0);
        return;
      }
    }
    fragColor = vec4(0.03, 0.04, 0.06, 1.0);
    return;
  }

  if (mode == 2) {
    float isoThresh = clamp(uCameraForward.w, 0.01, 0.99);
    vec3 stepUvw = vec3(
      1.0 / max(float(uVolDims.x), 2.0),
      1.0 / max(float(uVolDims.y), 2.0),
      1.0 / max(float(uVolDims.z), 2.0)
    );
    float prevT = hit.x;
    for (int i = 0; i < 512; i++) {
      if (i >= steps) break;
      float t = hit.x + (float(i) + 0.5) * dt;
      vec3 uvw = worldToUvw(ro + rd * t);
      vec4 s = texture(uVolumeTex, clamp(uvw, 0.0, 1.0));
      if (s.a >= isoThresh) {
        float lo = prevT;
        float hi = t;
        for (int b = 0; b < 4; b++) {
          float mid = 0.5 * (lo + hi);
          if (texture(uVolumeTex, clamp(worldToUvw(ro + rd * mid), 0.0, 1.0)).a >= isoThresh) hi = mid;
          else lo = mid;
        }
        vec3 hitUvw = worldToUvw(ro + rd * hi);
        vec3 hitCol = texture(uVolumeTex, clamp(hitUvw, 0.0, 1.0)).rgb;
        float gx = texture(uVolumeTex, clamp(hitUvw + vec3(stepUvw.x, 0.0, 0.0), 0.0, 1.0)).a -
                   texture(uVolumeTex, clamp(hitUvw - vec3(stepUvw.x, 0.0, 0.0), 0.0, 1.0)).a;
        float gy = texture(uVolumeTex, clamp(hitUvw + vec3(0.0, stepUvw.y, 0.0), 0.0, 1.0)).a -
                   texture(uVolumeTex, clamp(hitUvw - vec3(0.0, stepUvw.y, 0.0), 0.0, 1.0)).a;
        float gz = texture(uVolumeTex, clamp(hitUvw + vec3(0.0, 0.0, stepUvw.z), 0.0, 1.0)).a -
                   texture(uVolumeTex, clamp(hitUvw - vec3(0.0, 0.0, stepUvw.z), 0.0, 1.0)).a;
        vec3 normal = -vec3(gx, gy, gz / max(uViewport.w, 0.05));
        vec3 baseRgb = dot(hitCol, hitCol) < 1e-4 ? vec3(0.85, 0.90, 0.96) : hitCol;
        fragColor = vec4(blinnPhong(baseRgb, normal, viewDir), 1.0);
        return;
      }
      prevT = t;
    }
    fragColor = vec4(0.03, 0.04, 0.06, 1.0);
    return;
  }

  if (mode == 1) {
    float density = max(uCameraDown.w, 0.1);
    vec3 accRgb = vec3(0.0);
    float accAlpha = 0.0;
    for (int i = 0; i < 512; i++) {
      if (i >= steps) break;
      float t = hit.x + (float(i) + 0.5) * dt;
      vec3 uvw = worldToUvw(ro + rd * t);
      vec4 s = texture(uVolumeTex, clamp(uvw, 0.0, 1.0));
      vec3 col = s.rgb;
      float sigma = s.a;
      if (showLabels) {
        uint id = sampleLabel(uvw);
        if (id != 0u) {
          vec3 lcol = (selectedId != 0u && id == selectedId) ? vec3(1.0, 0.92, 0.30) : labelBaseColor(id);
          col = mix(col, lcol, 0.45);
          sigma = max(sigma, 0.35);
        }
      }
      float a = 1.0 - exp(-sigma * density * dt * 8.0);
      accRgb += (1.0 - accAlpha) * a * col;
      accAlpha += (1.0 - accAlpha) * a;
      if (accAlpha >= 0.985) break;
    }
    fragColor = vec4(clamp(accRgb + (1.0 - accAlpha) * vec3(0.03, 0.04, 0.06), 0.0, 1.0), 1.0);
    return;
  }

  vec3 maxRgb = vec3(0.0);
  uint hitLabel = 0u;
  for (int i = 0; i < 512; i++) {
    if (i >= steps) break;
    float t = hit.x + (float(i) + 0.5) * dt;
    vec3 uvw = worldToUvw(ro + rd * t);
    vec4 s = texture(uVolumeTex, clamp(uvw, 0.0, 1.0));
    maxRgb = max(maxRgb, s.rgb);
    if (showLabels && hitLabel == 0u) hitLabel = sampleLabel(uvw);
  }
  if (showLabels && hitLabel != 0u) {
    vec3 lcol = (selectedId != 0u && hitLabel == selectedId) ? vec3(1.0, 0.92, 0.30) : labelBaseColor(hitLabel);
    maxRgb = mix(maxRgb, lcol, 0.35);
  }
  fragColor = vec4(clamp(maxRgb, 0.0, 1.0), 1.0);
}
`;
