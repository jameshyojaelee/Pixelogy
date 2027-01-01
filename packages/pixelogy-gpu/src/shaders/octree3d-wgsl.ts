/**
 * Pure WGSL shaders for Track 3B-2:
 *  1. Bricked 64^3 multi-resolution 3D octree raymarching (MIP, Alpha, Isosurface,
 *     Segmented-Surface) with Amanatides-Woo 3D DDA empty-space brick skipping,
 *     coarse-to-fine octree parent fallback, and native `u16` (`r16uint`) / `f32`
 *     (`r32float`) per-channel GPU transfer functions.
 *  2. Arbitrary Oblique Multi-Planar Reformatting (MPR) slice & thick-slab
 *     (`slice`, `mip`, `minip`, `mean`) shader over the same bricked 3D atlas and
 *     indirection table with physical anisotropic voxel-size (`voxelUm`) sampling.
 */

export type OctreeBrickDtype = 'u16' | 'f32';

/** Maximum simultaneous channels bound in the octree uniform block. */
export const OCTREE3D_MAX_CHANNELS = 4;

/** Float/u32 count for `Octree3dUniforms`: 11 header vec4s + 4 * 3 channel vec4s = 92 (368 bytes). */
export const OCTREE3D_RAYMARCH_UNIFORM_FLOATS = 92;

/** Float/u32 count for `ObliqueMprUniforms`: 8 header vec4s + 4 * 3 channel vec4s = 80 (320 bytes). */
export const OCTREE3D_OBLIQUE_MPR_UNIFORM_FLOATS = 80;

/** Bit flags stored in `indirection.a` (uint16 / uint32). */
export const INDIRECTION_FLAG_RESIDENT = 0x0001;
export const INDIRECTION_FLAG_EMPTY = 0x0002;
export const INDIRECTION_FLAG_FALLBACK = 0x0004;
export const INDIRECTION_LOD_SHIFT = 4;
export const INDIRECTION_LOD_MASK = 0x00f0;

export const OCTREE3D_VERTEX_WGSL = /* wgsl */ `
@vertex fn vertex(@builtin(vertex_index) idx: u32) -> @builtin(position) vec4<f32> {
  let xy = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>(3.0, -1.0),
    vec2<f32>(-1.0, 3.0),
  );
  return vec4<f32>(xy[idx], 0.0, 1.0);
}
`;

function sharedAtlasSamplingWgsl(dtype: OctreeBrickDtype): string {
  const texType = dtype === 'u16' ? 'texture_3d<u32>' : 'texture_3d<f32>';
  const loadExpr =
    dtype === 'u16'
      ? 'f32(textureLoad(brickAtlas, q, 0).r)'
      : 'textureLoad(brickAtlas, q, 0).r';

  return /* wgsl */ `
const INDIRECTION_RESIDENT: u32 = ${INDIRECTION_FLAG_RESIDENT}u;
const INDIRECTION_EMPTY: u32 = ${INDIRECTION_FLAG_EMPTY}u;
const INDIRECTION_FALLBACK: u32 = ${INDIRECTION_FLAG_FALLBACK}u;
const INDIRECTION_LOD_SHIFT: u32 = ${INDIRECTION_LOD_SHIFT}u;
const MAX_CHANNELS: i32 = ${OCTREE3D_MAX_CHANNELS};

struct OctreeChannelTransfer {
  window: vec4<f32>, // (minVal, invSpan, gamma, opacity)
  color: vec4<f32>,  // (r, g, b, lutRow; < 0.0 uses direct RGB tint)
  meta: vec4<f32>,   // (flags: bit0=invert, channelIndex, emptyThreshold, reserved)
};

@group(0) @binding(1) var brickAtlas: ${texType};
@group(0) @binding(2) var indirectionTex: texture_3d<u32>;
@group(0) @binding(3) var lutTex: texture_2d<f32>;

fn loadAtlasScalar(q: vec3<i32>) -> f32 {
  return ${loadExpr};
}

fn lookupIndirection(brickCell: vec3<i32>, channelIdx: i32, gridZ: i32) -> vec4<u32> {
  let coord = vec3<i32>(brickCell.x, brickCell.y, channelIdx * gridZ + brickCell.z);
  return textureLoad(indirectionTex, coord, 0);
}

fn sampleBrickScalar(
  entry: vec4<u32>,
  brickCell: vec3<i32>,
  virtualVoxel: vec3<f32>,
  brickSizeI: i32,
  nearest: bool,
) -> f32 {
  if ((entry.w & INDIRECTION_RESIDENT) == 0u || (entry.w & INDIRECTION_EMPTY) != 0u) {
    return 0.0;
  }
  let lodDelta = (entry.w >> INDIRECTION_LOD_SHIFT) & 0x0fu;
  let lodScale = f32(1u << lodDelta);
  let brickSizeF = f32(brickSizeI);
  let parentBrick = floor(vec3<f32>(brickCell) / lodScale);
  let localF = (virtualVoxel - parentBrick * brickSizeF * lodScale) / lodScale - vec3<f32>(0.5);
  let maxCoord = f32(max(brickSizeI - 1, 0));
  let clamped = clamp(localF, vec3<f32>(0.0), vec3<f32>(maxCoord));
  let slotOrigin = vec3<i32>(i32(entry.x), i32(entry.y), i32(entry.z)) * brickSizeI;

  if (nearest) {
    let q = slotOrigin + clamp(vec3<i32>(floor(clamped + vec3<f32>(0.5))), vec3<i32>(0), vec3<i32>(brickSizeI - 1));
    return loadAtlasScalar(q);
  }

  let p0 = clamp(vec3<i32>(floor(clamped)), vec3<i32>(0), vec3<i32>(brickSizeI - 1));
  let p1 = min(p0 + vec3<i32>(1), vec3<i32>(brickSizeI - 1));
  let f = clamped - vec3<f32>(p0);

  let c000 = loadAtlasScalar(slotOrigin + vec3<i32>(p0.x, p0.y, p0.z));
  let c100 = loadAtlasScalar(slotOrigin + vec3<i32>(p1.x, p0.y, p0.z));
  let c010 = loadAtlasScalar(slotOrigin + vec3<i32>(p0.x, p1.y, p0.z));
  let c110 = loadAtlasScalar(slotOrigin + vec3<i32>(p1.x, p1.y, p0.z));
  let c001 = loadAtlasScalar(slotOrigin + vec3<i32>(p0.x, p0.y, p1.z));
  let c101 = loadAtlasScalar(slotOrigin + vec3<i32>(p1.x, p0.y, p1.z));
  let c011 = loadAtlasScalar(slotOrigin + vec3<i32>(p0.x, p1.y, p1.z));
  let c111 = loadAtlasScalar(slotOrigin + vec3<i32>(p1.x, p1.y, p1.z));

  let c00 = mix(c000, c100, f.x);
  let c10 = mix(c010, c110, f.x);
  let c01 = mix(c001, c101, f.x);
  let c11 = mix(c011, c111, f.x);
  let c0 = mix(c00, c10, f.y);
  let c1 = mix(c01, c11, f.y);
  return mix(c0, c1, f.z);
}

fn evalChannelTransfer(raw: f32, ch: OctreeChannelTransfer) -> vec4<f32> {
  if (ch.window.w <= 0.0) {
    return vec4<f32>(0.0);
  }
  var t = clamp((raw - ch.window.x) * ch.window.y, 0.0, 1.0);
  let flags = u32(ch.meta.x);
  if ((flags & 1u) != 0u) {
    t = 1.0 - t;
  }
  t = pow(t, max(ch.window.z, 0.01));
  var rgb = ch.color.rgb * t;
  if (ch.color.w >= 0.0) {
    let lutDims = textureDimensions(lutTex);
    if (lutDims.x > 0u && lutDims.y > 0u) {
      let lx = clamp(i32(floor(t * f32(lutDims.x - 1u) + 0.5)), 0, i32(lutDims.x - 1u));
      let ly = clamp(i32(ch.color.w), 0, i32(lutDims.y - 1u));
      rgb = textureLoad(lutTex, vec2<i32>(lx, ly), 0).rgb;
    }
  }
  return vec4<f32>(rgb * ch.window.w, t * ch.window.w);
}
`;
}

/**
 * Build the WGSL fragment shader for bricked 64^3 3D octree raymarching
 * supporting native `u16` (`texture_3d<u32>`) or `f32` (`texture_3d<f32>`) brick atlases.
 */
export function buildOctree3dRaymarchWgsl(dtype: OctreeBrickDtype): string {
  return /* wgsl */ `
struct Octree3dUniforms {
  viewport: vec4<f32>,       // (width, height, focal, zScale)
  cameraPos: vec4<f32>,      // (cx, cy, cz, maxSteps)
  cameraRight: vec4<f32>,    // (rx, ry, rz, aspect)
  cameraDown: vec4<f32>,     // (dx, dy, dz, alphaDensity)
  cameraForward: vec4<f32>,  // (fx, fy, fz, isoThreshold)
  boxHalfExtents: vec4<f32>, // (hx, hy, hz, mode: 0=mip 1=alpha 2=iso 3=seg)
  clipMin: vec4<f32>,        // (clipX0, clipY0, clipZ0, labelColorMode: 0=glasbey 1=intensity)
  clipMax: vec4<f32>,        // (clipX1, clipY1, clipZ1, showLabels)
  volDims: vec4<u32>,        // (vx, vy, nz, selectedLabelId)
  brickGrid: vec4<u32>,      // (gridX, gridY, gridZ, brickSize)
  octreeConfig: vec4<u32>,   // (numChannels, hasBrickedLabels, maxLodDelta, interpolationMode)
  channels: array<OctreeChannelTransfer, ${OCTREE3D_MAX_CHANNELS}>,
};

@group(0) @binding(0) var<uniform> u: Octree3dUniforms;
${sharedAtlasSamplingWgsl(dtype)}
@group(0) @binding(4) var labelAtlas: texture_3d<u32>;
@group(0) @binding(5) var labelIntensityTex: texture_2d<f32>;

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

fn isBrickCellEmpty(brickCell: vec3<i32>, mode: i32, showLabels: bool) -> bool {
  let gridZ = i32(u.brickGrid.z);
  let numCh = min(i32(u.octreeConfig.x), MAX_CHANNELS);
  let hasBrickedLabels = u.octreeConfig.y != 0u;

  if (mode == 3) {
    if (!hasBrickedLabels) {
      return false;
    }
    let lEntry = lookupIndirection(brickCell, numCh, gridZ);
    return (lEntry.w & INDIRECTION_RESIDENT) == 0u || (lEntry.w & INDIRECTION_EMPTY) != 0u;
  }

  for (var c = 0; c < MAX_CHANNELS; c = c + 1) {
    if (c >= numCh) { break; }
    if (u.channels[c].window.w <= 0.0) { continue; }
    let entry = lookupIndirection(brickCell, c, gridZ);
    if ((entry.w & INDIRECTION_RESIDENT) != 0u && (entry.w & INDIRECTION_EMPTY) == 0u) {
      return false;
    }
  }

  if (showLabels) {
    if (!hasBrickedLabels) {
      return false;
    }
    let lEntry = lookupIndirection(brickCell, numCh, gridZ);
    if ((lEntry.w & INDIRECTION_RESIDENT) != 0u && (lEntry.w & INDIRECTION_EMPTY) == 0u) {
      return false;
    }
  }
  return true;
}

fn sampleBrickedChannels(virtualVoxel: vec3<f32>, brickCell: vec3<i32>) -> vec4<f32> {
  let gridZ = i32(u.brickGrid.z);
  let brickSizeI = i32(u.brickGrid.w);
  let numCh = min(i32(u.octreeConfig.x), MAX_CHANNELS);
  let nearest = u.octreeConfig.w != 0u;
  var accRgb = vec3<f32>(0.0);
  var maxAlpha = 0.0;

  for (var c = 0; c < MAX_CHANNELS; c = c + 1) {
    if (c >= numCh) { break; }
    let ch = u.channels[c];
    if (ch.window.w <= 0.0) { continue; }
    let entry = lookupIndirection(brickCell, c, gridZ);
    let raw = sampleBrickScalar(entry, brickCell, virtualVoxel, brickSizeI, nearest);
    let mapped = evalChannelTransfer(raw, ch);
    accRgb = min(accRgb + mapped.rgb, vec3<f32>(1.0));
    maxAlpha = max(maxAlpha, mapped.a);
  }
  return vec4<f32>(accRgb, maxAlpha);
}

fn sampleBrickedChannelsAtVoxel(virtualVoxel: vec3<f32>) -> vec4<f32> {
  let volDimsF = vec3<f32>(f32(u.volDims.x), f32(u.volDims.y), f32(u.volDims.z));
  let gridI = vec3<i32>(i32(u.brickGrid.x), i32(u.brickGrid.y), i32(u.brickGrid.z));
  let brickSizeF = max(f32(u.brickGrid.w), 1.0);
  let clamped = clamp(virtualVoxel, vec3<f32>(0.0), volDimsF - vec3<f32>(1e-4));
  let cell = clamp(vec3<i32>(floor(clamped / brickSizeF)), vec3<i32>(0), gridI - vec3<i32>(1));
  return sampleBrickedChannels(clamped, cell);
}

fn sampleBrickedLabelCoord(q: vec3<i32>) -> u32 {
  let dimsI = vec3<i32>(i32(u.volDims.x), i32(u.volDims.y), i32(u.volDims.z));
  if (any(q < vec3<i32>(0)) || any(q >= dimsI)) {
    return 0u;
  }
  if (u.octreeConfig.y == 0u) {
    let lDims = textureDimensions(labelAtlas);
    if (lDims.x == 0u || lDims.y == 0u || lDims.z == 0u) {
      return 0u;
    }
    let cl = clamp(q, vec3<i32>(0), vec3<i32>(i32(lDims.x) - 1, i32(lDims.y) - 1, i32(lDims.z) - 1));
    return textureLoad(labelAtlas, cl, 0).r;
  }
  let brickSizeI = max(i32(u.brickGrid.w), 1);
  let gridI = vec3<i32>(i32(u.brickGrid.x), i32(u.brickGrid.y), i32(u.brickGrid.z));
  let cell = clamp(q / brickSizeI, vec3<i32>(0), gridI - vec3<i32>(1));
  let numCh = min(i32(u.octreeConfig.x), MAX_CHANNELS);
  let entry = lookupIndirection(cell, numCh, gridI.z);
  if ((entry.w & INDIRECTION_RESIDENT) == 0u || (entry.w & INDIRECTION_EMPTY) != 0u) {
    return 0u;
  }
  let lodDelta = (entry.w >> INDIRECTION_LOD_SHIFT) & 0x0fu;
  let shift = lodDelta;
  let parentOrigin = (cell >> vec3<u32>(shift)) * (brickSizeI << shift);
  let local = clamp((q - parentOrigin) >> vec3<u32>(shift), vec3<i32>(0), vec3<i32>(brickSizeI - 1));
  let slotOrigin = vec3<i32>(i32(entry.x), i32(entry.y), i32(entry.z)) * brickSizeI;
  return textureLoad(labelAtlas, slotOrigin + local, 0).r;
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

  let volDimsF = vec3<f32>(f32(u.volDims.x), f32(u.volDims.y), f32(u.volDims.z));
  let dimsI = vec3<i32>(i32(u.volDims.x), i32(u.volDims.y), i32(u.volDims.z));
  let gridI = vec3<i32>(i32(u.brickGrid.x), i32(u.brickGrid.y), i32(u.brickGrid.z));
  let brickSizeF = max(f32(u.brickGrid.w), 1.0);
  let maxSteps = max(i32(u.cameraPos.w), 32);
  let dt = (hit.y - hit.x) / f32(maxSteps);
  let mode = i32(round(u.boxHalfExtents.w));
  let viewDir = -rd;
  let showLabels = u.clipMax.w >= 0.5;
  let selectedId = u.volDims.w;
  let density = max(u.cameraDown.w, 0.1);
  let isoThresh = clamp(u.cameraForward.w, 0.01, 0.99);

  // Amanatides-Woo 3D DDA setup in brick-grid coordinates
  let safeHe = max(he, vec3<f32>(1e-5));
  let roBrick = worldToUvw(ro) * (volDimsF / brickSizeF);
  let rdBrick = (rd / (2.0 * safeHe)) * (volDimsF / brickSizeF);

  var tCur = hit.x;
  let startBrickPos = roBrick + rdBrick * (tCur + 1e-5);
  var cell = clamp(vec3<i32>(floor(startBrickPos)), vec3<i32>(0), gridI - vec3<i32>(1));
  let stepDir = vec3<i32>(
    select(-1, 1, rdBrick.x >= 0.0),
    select(-1, 1, rdBrick.y >= 0.0),
    select(-1, 1, rdBrick.z >= 0.0),
  );
  let tDelta = vec3<f32>(
    select(abs(1.0 / rdBrick.x), 1e30, abs(rdBrick.x) < 1e-7),
    select(abs(1.0 / rdBrick.y), 1e30, abs(rdBrick.y) < 1e-7),
    select(abs(1.0 / rdBrick.z), 1e30, abs(rdBrick.z) < 1e-7),
  );
  var tMax = vec3<f32>(
    select(((f32(cell.x) + select(0.0, 1.0, rdBrick.x >= 0.0)) - roBrick.x) / rdBrick.x, 1e30, abs(rdBrick.x) < 1e-7),
    select(((f32(cell.y) + select(0.0, 1.0, rdBrick.y >= 0.0)) - roBrick.y) / rdBrick.y, 1e30, abs(rdBrick.y) < 1e-7),
    select(((f32(cell.z) + select(0.0, 1.0, rdBrick.z >= 0.0)) - roBrick.z) / rdBrick.z, 1e30, abs(rdBrick.z) < 1e-7),
  );

  var maxRgb = vec3<f32>(0.0);
  var accRgb = vec3<f32>(0.0);
  var accAlpha = 0.0;
  var hitLabel = 0u;
  var prevT = hit.x;
  let maxDdaSteps = gridI.x + gridI.y + gridI.z + 6;

  for (var dda = 0; dda < maxDdaSteps; dda = dda + 1) {
    let tCellExit = min(min(tMax.x, tMax.y), min(tMax.z, hit.y));

    // Empty-space DDA brick skipping: bypass entire 64^3 empty bricks in O(1)
    if (!isBrickCellEmpty(cell, mode, showLabels) && tCellExit > tCur) {
      let sStart = max(0, i32(ceil((tCur - hit.x) / dt - 0.5)));
      let sEnd = min(maxSteps, i32(floor((tCellExit - hit.x) / dt - 0.5)) + 1);

      for (var sIdx = sStart; sIdx < sEnd; sIdx = sIdx + 1) {
        let t = hit.x + (f32(sIdx) + 0.5) * dt;
        let uvw = worldToUvw(ro + rd * t);
        let virtualVoxel = clamp(uvw * volDimsF, vec3<f32>(0.0), volDimsF - vec3<f32>(1e-4));

        if (mode == 3) {
          let q = clamp(vec3<i32>(floor(virtualVoxel)), vec3<i32>(0), dimsI - vec3<i32>(1));
          let id = sampleBrickedLabelCoord(q);
          if (id != 0u) {
            let gx = f32(select(0, 1, sampleBrickedLabelCoord(q + vec3<i32>(1, 0, 0)) == id)) -
                     f32(select(0, 1, sampleBrickedLabelCoord(q - vec3<i32>(1, 0, 0)) == id));
            let gy = f32(select(0, 1, sampleBrickedLabelCoord(q + vec3<i32>(0, 1, 0)) == id)) -
                     f32(select(0, 1, sampleBrickedLabelCoord(q - vec3<i32>(0, 1, 0)) == id));
            let gz = f32(select(0, 1, sampleBrickedLabelCoord(q + vec3<i32>(0, 0, 1)) == id)) -
                     f32(select(0, 1, sampleBrickedLabelCoord(q - vec3<i32>(0, 0, 1)) == id));
            let normal = -vec3<f32>(gx, gy, gz / max(u.viewport.w, 0.05));
            var shaded = blinnPhong(labelBaseColor(id), normal, viewDir);
            if (selectedId != 0u && id == selectedId) {
              let nLen = length(normal);
              let n = select(viewDir, normalize(normal), nLen > 1e-5);
              let orientedN = select(n, -n, dot(n, viewDir) < 0.0);
              let fresnel = pow(1.0 - max(dot(orientedN, viewDir), 0.0), 1.6);
              shaded = clamp(mix(shaded, vec3<f32>(1.0, 0.92, 0.30), 0.35 + 0.55 * fresnel), vec3<f32>(0.0), vec3<f32>(1.0));
            }
            return vec4<f32>(shaded, 1.0);
          }
        } else if (mode == 2) {
          let s = sampleBrickedChannels(virtualVoxel, cell);
          if (s.a >= isoThresh) {
            var lo = prevT;
            var hi = t;
            for (var b = 0; b < 4; b = b + 1) {
              let mid = 0.5 * (lo + hi);
              let mVox = worldToUvw(ro + rd * mid) * volDimsF;
              if (sampleBrickedChannelsAtVoxel(mVox).a >= isoThresh) { hi = mid; } else { lo = mid; }
            }
            let hitVox = worldToUvw(ro + rd * hi) * volDimsF;
            let hitCol = sampleBrickedChannelsAtVoxel(hitVox).rgb;
            let gx = sampleBrickedChannelsAtVoxel(hitVox + vec3<f32>(1.0, 0.0, 0.0)).a -
                     sampleBrickedChannelsAtVoxel(hitVox - vec3<f32>(1.0, 0.0, 0.0)).a;
            let gy = sampleBrickedChannelsAtVoxel(hitVox + vec3<f32>(0.0, 1.0, 0.0)).a -
                     sampleBrickedChannelsAtVoxel(hitVox - vec3<f32>(0.0, 1.0, 0.0)).a;
            let gz = sampleBrickedChannelsAtVoxel(hitVox + vec3<f32>(0.0, 0.0, 1.0)).a -
                     sampleBrickedChannelsAtVoxel(hitVox - vec3<f32>(0.0, 0.0, 1.0)).a;
            let normal = -vec3<f32>(gx, gy, gz / max(u.viewport.w, 0.05));
            let baseRgb = select(hitCol, vec3<f32>(0.85, 0.90, 0.96), dot(hitCol, hitCol) < 1e-4);
            return vec4<f32>(blinnPhong(baseRgb, normal, viewDir), 1.0);
          }
          prevT = t;
        } else if (mode == 1) {
          let s = sampleBrickedChannels(virtualVoxel, cell);
          var col = s.rgb;
          var sigma = s.a;
          if (showLabels) {
            let q = clamp(vec3<i32>(floor(virtualVoxel)), vec3<i32>(0), dimsI - vec3<i32>(1));
            let id = sampleBrickedLabelCoord(q);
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
            let bg = vec3<f32>(0.03, 0.04, 0.06);
            return vec4<f32>(clamp(accRgb + (1.0 - accAlpha) * bg, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
          }
        } else {
          let s = sampleBrickedChannels(virtualVoxel, cell);
          maxRgb = max(maxRgb, s.rgb);
          if (showLabels && hitLabel == 0u) {
            let q = clamp(vec3<i32>(floor(virtualVoxel)), vec3<i32>(0), dimsI - vec3<i32>(1));
            hitLabel = sampleBrickedLabelCoord(q);
          }
        }
      }
    }

    // Advance 3D DDA to next brick cell
    if (tMax.x <= tMax.y && tMax.x <= tMax.z) {
      tCur = tMax.x;
      tMax.x = tMax.x + tDelta.x;
      cell.x = cell.x + stepDir.x;
    } else if (tMax.y <= tMax.z) {
      tCur = tMax.y;
      tMax.y = tMax.y + tDelta.y;
      cell.y = cell.y + stepDir.y;
    } else {
      tCur = tMax.z;
      tMax.z = tMax.z + tDelta.z;
      cell.z = cell.z + stepDir.z;
    }
    prevT = max(prevT, tCur);

    if (tCur >= hit.y || any(cell < vec3<i32>(0)) || any(cell >= gridI)) {
      break;
    }
  }

  if (mode == 1) {
    let bg = vec3<f32>(0.03, 0.04, 0.06);
    return vec4<f32>(clamp(accRgb + (1.0 - accAlpha) * bg, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
  }
  if (mode == 0) {
    if (showLabels && hitLabel != 0u) {
      let lcol = select(labelBaseColor(hitLabel), vec3<f32>(1.0, 0.92, 0.30), selectedId != 0u && hitLabel == selectedId);
      maxRgb = mix(maxRgb, lcol, 0.35);
    }
    return vec4<f32>(clamp(maxRgb, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
  }
  return vec4<f32>(0.03, 0.04, 0.06, 1.0);
}
`;
}

/**
 * Build the WGSL fragment shader for arbitrary Oblique Multi-Planar Reformatting (MPR)
 * with anisotropic physical voxel sizing (`voxelUm`) and thick-slab projection modes:
 *   0 = slice (single thin oblique plane)
 *   1 = mip   (Maximum Intensity Projection across thick slab)
 *   2 = minip (Minimum Intensity Projection across thick slab)
 *   3 = mean  (Arithmetic mean across thick slab)
 */
export function buildObliqueMprWgsl(dtype: OctreeBrickDtype): string {
  return /* wgsl */ `
struct ObliqueMprUniforms {
  viewport: vec4<f32>,      // (width, height, pixelSpacingUm, slabThicknessUm)
  planeOriginUm: vec4<f32>, // (ox, oy, oz, slabSteps)
  planeAxisU: vec4<f32>,    // (ux, uy, uz, slabMode: 0=slice 1=mip 2=minip 3=mean)
  planeAxisV: vec4<f32>,    // (vx, vy, vz, numChannels)
  planeNormal: vec4<f32>,   // (nx, ny, nz, interpolationMode: 0=trilinear 1=nearest)
  voxelUm: vec4<f32>,       // (dx, dy, dz, outsideValue)
  volDims: vec4<u32>,       // (vx, vy, nz, brickSize)
  brickGrid: vec4<u32>,     // (gridX, gridY, gridZ, maxLodDelta)
  channels: array<OctreeChannelTransfer, ${OCTREE3D_MAX_CHANNELS}>,
};

@group(0) @binding(0) var<uniform> u: ObliqueMprUniforms;
${sharedAtlasSamplingWgsl(dtype)}

@fragment fn fragment(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
  let w = max(u.viewport.x, 1.0);
  let h = max(u.viewport.y, 1.0);
  let spacing = max(u.viewport.z, 1e-6);
  let slabThickness = max(u.viewport.w, 0.0);
  let slabMode = i32(round(u.planeAxisU.w));
  let slabSteps = select(1, max(i32(round(u.planeOriginUm.w)), 1), slabMode != 0 && slabThickness > 0.0);
  let numCh = min(i32(round(u.planeAxisV.w)), MAX_CHANNELS);
  let nearest = u.planeNormal.w >= 0.5;
  let voxelUm = max(u.voxelUm.xyz, vec3<f32>(1e-6));
  let outsideVal = u.voxelUm.w;

  let volDimsF = vec3<f32>(f32(u.volDims.x), f32(u.volDims.y), f32(u.volDims.z));
  let brickSizeI = max(i32(u.volDims.w), 1);
  let brickSizeF = f32(brickSizeI);
  let gridI = vec3<i32>(i32(u.brickGrid.x), i32(u.brickGrid.y), i32(u.brickGrid.z));

  let du = (pos.x - 0.5 * w) * spacing;
  let dv = (pos.y - 0.5 * h) * spacing;
  let basePosUm = u.planeOriginUm.xyz + u.planeAxisU.xyz * du + u.planeAxisV.xyz * dv;

  var compRgb = vec3<f32>(0.0);
  var anyInside = false;

  for (var c = 0; c < MAX_CHANNELS; c = c + 1) {
    if (c >= numCh) { break; }
    let ch = u.channels[c];
    if (ch.window.w <= 0.0) { continue; }

    var aggVal = 0.0;
    var minVal = 3.4e38;
    var maxVal = -3.4e38;
    var sumVal = 0.0;
    var validCount = 0;

    for (var s = 0; s < slabSteps; s = s + 1) {
      var frac = 0.0;
      if (slabSteps > 1) {
        frac = f32(s) / f32(slabSteps - 1) - 0.5;
      }
      let pUm = basePosUm + u.planeNormal.xyz * (frac * slabThickness);
      let vox = pUm / voxelUm;

      if (all(vox >= vec3<f32>(0.0)) && all(vox <= volDimsF)) {
        let clampedVox = clamp(vox, vec3<f32>(0.0), volDimsF - vec3<f32>(1e-4));
        let cell = clamp(vec3<i32>(floor(clampedVox / brickSizeF)), vec3<i32>(0), gridI - vec3<i32>(1));
        let entry = lookupIndirection(cell, c, gridI.z);
        let sampleVal = sampleBrickScalar(entry, cell, clampedVox, brickSizeI, nearest);
        minVal = min(minVal, sampleVal);
        maxVal = max(maxVal, sampleVal);
        sumVal = sumVal + sampleVal;
        validCount = validCount + 1;
        anyInside = true;
      }
    }

    if (validCount == 0) {
      aggVal = outsideVal;
    } else if (slabMode == 1) {
      aggVal = maxVal;
    } else if (slabMode == 2) {
      aggVal = minVal;
    } else if (slabMode == 3) {
      aggVal = sumVal / f32(validCount);
    } else {
      aggVal = sumVal;
    }

    let mapped = evalChannelTransfer(aggVal, ch);
    compRgb = min(compRgb + mapped.rgb, vec3<f32>(1.0));
  }

  if (!anyInside) {
    return vec4<f32>(0.02, 0.025, 0.04, 1.0);
  }
  return vec4<f32>(clamp(compRgb, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
`;
}

export const OCTREE3D_RAYMARCH_U16_WGSL = buildOctree3dRaymarchWgsl('u16');
export const OCTREE3D_RAYMARCH_F32_WGSL = buildOctree3dRaymarchWgsl('f32');
export const OCTREE3D_OBLIQUE_MPR_U16_WGSL = buildObliqueMprWgsl('u16');
export const OCTREE3D_OBLIQUE_MPR_F32_WGSL = buildObliqueMprWgsl('f32');
