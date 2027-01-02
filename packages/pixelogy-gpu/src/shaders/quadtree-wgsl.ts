/**
 * Pure WGSL virtual-pyramid quadtree tile atlas shaders for `@pixelogy/gpu`.
 *
 * Implements single-pass hardware virtual-pyramid indirection:
 * 1. Maps fragment screen position -> level-0 slide coordinates -> target pyramid level coordinates.
 * 2. Looks up the active tile in the windowed `pageTable` (`texture_2d<u32>`, RGBA16U or RGBA32U):
 *      - `entry.r`: physical atlas slot + 1 (`0u` = unmapped / missing)
 *      - `entry.g`: fallback downsample factor (`1u` = exact, `2u` = 1 level coarser, `2^k` = k levels coarser)
 *      - `entry.b`: integer sub-tile X offset within the fallback parent tile
 *      - `entry.a`: integer sub-tile Y offset within the fallback parent tile
 * 3. Scales tile-local UV into the resolved physical tile with half-texel seamless border clamping
 *    so tile boundaries and coarse-to-fine fallback transitions never bleed or flash blank.
 * 4. Applies linear LUT windowing + gamma + optional inversion directly from immutable raw counts
 *    stored in `tileAtlas` (`texture_2d_array<u32>` or `texture_2d_array<f32>`).
 */

export type QuadtreeAtlasTextureFormat = 'r8uint' | 'r16uint' | 'r8unorm' | 'r16unorm' | 'r32float';

export interface QuadtreeShaderOptions {
  /** Underlying WebGPU texture format for the physical tile atlas `texture_2d_array`. */
  readonly format?: QuadtreeAtlasTextureFormat;
  /** Enable hardware linear filtering via `@binding(4)` sampler (valid for filterable float/unorm formats). */
  readonly filterFloat?: boolean;
}

export const QUADTREE_UNIFORM_FLOATS = 24; // 6 x vec4 = 96 bytes
export const QUADTREE_UNIFORM_BYTES = QUADTREE_UNIFORM_FLOATS * 4;

export const QUADTREE_BINDINGS = {
  params: 0,
  pageTable: 1,
  tileAtlas: 2,
  palettes: 3,
  sampler: 4,
} as const;

export interface QuadtreeUniformInput {
  readonly panX: number;
  readonly panY: number;
  readonly zoom: number;
  readonly downsample: number;
  readonly levelWidth: number;
  readonly levelHeight: number;
  readonly tileSize: number;
  readonly borderInset?: number;
  readonly originTileX: number;
  readonly originTileY: number;
  readonly pageTableWidth: number;
  readonly pageTableHeight: number;
  readonly displayMin: number;
  readonly displayMax: number;
  readonly gamma?: number;
  readonly opacity?: number;
  readonly lutRow?: number;
  readonly invert?: boolean;
  readonly bilinear?: boolean;
  readonly blendMode?: number;
  readonly formatKind?: 0 | 1 | 2;
  readonly fallbackColor?: readonly [number, number, number, number];
}

/**
 * Pack `QuadtreeParams` uniform buffer (96 bytes, 6 x vec4, std140/WGSL aligned).
 * Uses dual Float32Array / Uint32Array views so `vec4u` fields carry exact unsigned integers.
 */
export function packQuadtreeUniforms(input: QuadtreeUniformInput): ArrayBuffer {
  const buf = new ArrayBuffer(QUADTREE_UNIFORM_BYTES);
  const f32 = new Float32Array(buf);
  const u32 = new Uint32Array(buf);

  // vec4f camera: (panX, panY, zoom, downsample)
  f32[0] = Math.fround(input.panX);
  f32[1] = Math.fround(input.panY);
  f32[2] = Math.fround(input.zoom);
  f32[3] = Math.fround(Math.max(input.downsample, 1));

  // vec4f levelDims: (levelWidth, levelHeight, tileSize, borderInset)
  f32[4] = Math.fround(input.levelWidth);
  f32[5] = Math.fround(input.levelHeight);
  f32[6] = Math.fround(input.tileSize);
  f32[7] = Math.fround(input.borderInset ?? 0.5);

  // vec4u pageWindow: (originTileX, originTileY, tableWidth, tableHeight)
  u32[8] = input.originTileX >>> 0;
  u32[9] = input.originTileY >>> 0;
  u32[10] = input.pageTableWidth >>> 0;
  u32[11] = input.pageTableHeight >>> 0;

  // vec4f window: (displayMin, displayMax, gamma, opacity)
  f32[12] = Math.fround(input.displayMin);
  f32[13] = Math.fround(input.displayMax);
  f32[14] = Math.fround(input.gamma ?? 1.0);
  f32[15] = Math.fround(input.opacity ?? 1.0);

  // vec4u channelInfo: (lutRow, flags, blendMode, formatKind)
  const flags = (input.invert ? 1 : 0) | ((input.bilinear ?? true) ? 2 : 0);
  u32[16] = (input.lutRow ?? 0) >>> 0;
  u32[17] = flags >>> 0;
  u32[18] = (input.blendMode ?? 0) >>> 0;
  u32[19] = (input.formatKind ?? 1) >>> 0;

  // vec4f fallbackColor: (r, g, b, a)
  const bg = input.fallbackColor ?? [0.0, 0.0, 0.0, 0.0];
  f32[20] = Math.fround(bg[0]);
  f32[21] = Math.fround(bg[1]);
  f32[22] = Math.fround(bg[2]);
  f32[23] = Math.fround(bg[3]);

  return buf;
}

export function quadtreeUsesHardwareSampler(options: QuadtreeShaderOptions = {}): boolean {
  const format = options.format ?? 'r16uint';
  return format === 'r32float' && Boolean(options.filterFloat);
}

export const QUADTREE_VERTEX_WGSL = /* wgsl */ `
@vertex fn vertex(@builtin(vertex_index) idx: u32) -> @builtin(position) vec4f {
  let xy = array<vec2f, 3>(
    vec2f(-1.0, -1.0),
    vec2f(3.0, -1.0),
    vec2f(-1.0, 3.0),
  );
  return vec4f(xy[idx], 0.0, 1.0);
}
`;

/**
 * Build the virtual-pyramid indirection fragment WGSL for a given physical atlas texture format.
 * Preserves immutable raw pixel counts in the physical atlas and applies linear LUT windowing on the fly.
 */
export function buildQuadtreeFragmentWgsl(options: QuadtreeShaderOptions = {}): string {
  const format = options.format ?? 'r16uint';
  const isUint = format === 'r8uint' || format === 'r16uint';
  const useSampler = quadtreeUsesHardwareSampler(options);
  const rawScale =
    format === 'r16unorm' ? '65535.0' : format === 'r8unorm' ? '255.0' : '1.0';
  const atlasType = isUint ? 'u32' : 'f32';

  const samplerDecl = useSampler
    ? `@group(0) @binding(${QUADTREE_BINDINGS.sampler}) var atlasSampler: sampler;\n`
    : '';

  const rawExpr =
    rawScale === '1.0'
      ? 'f32(textureLoad(tileAtlas, texel, slot, 0).r)'
      : `round(f32(textureLoad(tileAtlas, texel, slot, 0).r) * ${rawScale})`;

  const sampleBody = useSampler
    ? `
fn sampleAtlas(clampedUv: vec2f, tileSize: f32, slot: i32, bilinear: bool) -> f32 {
  if (!bilinear) {
    let maxTexel = max(i32(tileSize) - 1, 0);
    let q = clamp(vec2i(floor(clampedUv * tileSize)), vec2i(0), vec2i(maxTexel));
    return loadAtlasTexel(q, slot);
  }
  let filtered = textureSampleLevel(tileAtlas, atlasSampler, clampedUv, slot, 0.0).r;
  let maxTexel = max(i32(tileSize) - 1, 0);
  let nearest = loadAtlasTexel(clamp(vec2i(floor(clampedUv * tileSize)), vec2i(0), vec2i(maxTexel)), slot);
  return select(nearest, filtered, validRaw(filtered));
}`
    : `
fn sampleAtlas(clampedUv: vec2f, tileSize: f32, slot: i32, bilinear: bool) -> f32 {
  let maxTexel = max(i32(tileSize) - 1, 0);
  let maxTexelF = f32(maxTexel);
  if (!bilinear) {
    let q = clamp(vec2i(floor(clampedUv * tileSize)), vec2i(0), vec2i(maxTexel));
    return loadAtlasTexel(q, slot);
  }
  let st = clamp(clampedUv * tileSize - vec2f(0.5), vec2f(0.0), vec2f(maxTexelF));
  let p0 = vec2i(floor(st));
  let p1 = min(p0 + vec2i(1), vec2i(maxTexel));
  let frac = fract(st);
  let bx = select(p0.x, p1.x, frac.x > 0.0);
  let by = select(p0.y, p1.y, frac.y > 0.0);
  let s00 = loadAtlasTexel(p0, slot);
  let s10 = loadAtlasTexel(vec2i(bx, p0.y), slot);
  let s01 = loadAtlasTexel(vec2i(p0.x, by), slot);
  let s11 = loadAtlasTexel(vec2i(bx, by), slot);
  let filtered = mix(mix(s00, s10, frac.x), mix(s01, s11, frac.x), frac.y);
  return select(s00, filtered, validRaw(filtered));
}`;

  return /* wgsl */ `
struct QuadtreeParams {
  camera: vec4f,         // (panX, panY, zoom, downsample)
  levelDims: vec4f,      // (levelWidth, levelHeight, tileSize, borderInset)
  pageWindow: vec4u,     // (originTileX, originTileY, tableWidth, tableHeight)
  window: vec4f,         // (displayMin, displayMax, gamma, opacity)
  channelInfo: vec4u,    // (lutRow, flags: bit0=invert bit1=bilinear, blendMode, formatKind)
  fallbackColor: vec4f,  // (r, g, b, a) when outside slide or unmapped
};

@group(0) @binding(${QUADTREE_BINDINGS.params}) var<uniform> params: QuadtreeParams;
@group(0) @binding(${QUADTREE_BINDINGS.pageTable}) var pageTable: texture_2d<u32>;
@group(0) @binding(${QUADTREE_BINDINGS.tileAtlas}) var tileAtlas: texture_2d_array<${atlasType}>;
@group(0) @binding(${QUADTREE_BINDINGS.palettes}) var palettes: texture_2d<f32>;
${samplerDecl}
fn validRaw(v: f32) -> bool {
  return (bitcast<u32>(v) & 0x7f800000u) != 0x7f800000u;
}

fn loadAtlasTexel(texel: vec2i, slot: i32) -> f32 {
  return ${rawExpr};
}
${sampleBody}

fn applyLutWindow(rawValue: f32) -> vec4f {
  if (!validRaw(rawValue)) {
    return vec4f(0.0, 0.0, 0.0, 0.0);
  }
  let lo = params.window.x;
  let hi = params.window.y;
  let halfMid = 0.25 * (lo + hi);
  let halfSpan = max(0.5 * (hi - lo), 1e-12);
  let sc = select(1.0, 1.52587890625e-5, halfSpan > 1e30);
  var t = clamp(0.5 + ((rawValue * 0.5) * sc - halfMid * sc) / (halfSpan * sc), 0.0, 1.0);
  if ((params.channelInfo.y & 1u) != 0u) {
    t = 1.0 - t;
  }
  let gamma = max(params.window.z, 1e-4);
  let lutIdx = i32(clamp(floor(255.0 * pow(t, gamma) + 0.5), 0.0, 255.0));
  let lutRow = i32(params.channelInfo.x);
  let opacity = clamp(params.window.w, 0.0, 1.0);
  let rgb = textureLoad(palettes, vec2i(lutIdx, lutRow), 0).rgb * opacity;
  return vec4f(rgb, opacity);
}

@fragment fn fragment(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let zoom = max(params.camera.z, 1e-9);
  let downsample = max(params.camera.w, 1.0);
  let imgPos = (pos.xy - params.camera.xy) / zoom;
  let levelPos = imgPos / downsample;

  if (any(levelPos < vec2f(0.0)) || any(levelPos >= params.levelDims.xy)) {
    return params.fallbackColor;
  }

  let tileSize = max(params.levelDims.z, 1.0);
  let tileF = levelPos / tileSize;
  let tileCoord = vec2u(floor(tileF));
  let localUv = fract(tileF);

  // Guard against tiles outside the active page-table window.
  if (tileCoord.x < params.pageWindow.x || tileCoord.y < params.pageWindow.y) {
    return params.fallbackColor;
  }
  let ptCoord = tileCoord - params.pageWindow.xy;
  if (ptCoord.x >= params.pageWindow.z || ptCoord.y >= params.pageWindow.w) {
    return params.fallbackColor;
  }

  // Indirection lookup: RGBA16U/RGBA32U -> (slot + 1, scaleFactor, subTileX, subTileY).
  let entry = textureLoad(pageTable, vec2i(ptCoord), 0);
  if (entry.r == 0u) {
    return params.fallbackColor;
  }

  let slot = i32(entry.r - 1u);
  let scaleFactor = f32(max(entry.g, 1u));
  let uvScale = 1.0 / scaleFactor;
  let subOrigin = vec2f(f32(entry.b), f32(entry.a)) * uvScale;
  let rawAtlasUv = subOrigin + localUv * uvScale;

  // Seamless border clamping inside the resolved physical atlas tile.
  let inset = clamp(max(params.levelDims.w, 0.5) / tileSize, 0.0, 0.49);
  let clampedUv = clamp(rawAtlasUv, vec2f(inset), vec2f(1.0 - inset));

  let bilinear = (params.channelInfo.y & 2u) != 0u;
  let rawValue = sampleAtlas(clampedUv, tileSize, slot, bilinear);
  return applyLutWindow(rawValue);
}
`;
}

/** Default lossless integer (r16uint / r8uint) virtual-pyramid fragment shader. */
export const QUADTREE_FRAGMENT_WGSL = buildQuadtreeFragmentWgsl({ format: 'r16uint', filterFloat: false });

/** Float32 (r32float) virtual-pyramid fragment shader with manual NaN-safe bilinear filtering. */
export const QUADTREE_FRAGMENT_FLOAT_WGSL = buildQuadtreeFragmentWgsl({ format: 'r32float', filterFloat: false });
