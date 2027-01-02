/**
 * Pure WebGPU WGSL instanced SDF-disc shaders and perceptually uniform categorical
 * palettes (Okabe-Ito & Glasbey) for 50M+ single-molecule RNA transcript rendering
 * (Xenium, MERSCOPE, CosMx, Visium HD 2um) alongside 40-plex WSI morphology.
 *
 * Supports:
 * - Compact 12-byte transcript storage records (`x: f32, y: f32, packedGeneCell: u32`)
 * - Full 16-byte transcript storage records (`x: f32, y: f32, geneId: u32, cellId: u32`)
 * - Per-gene RGBA visibility & color LUT buffer (zero-fragment vertex culling when alpha == 0)
 * - Bit-packed cell-selection highlight bitmask (instant lasso & FlowCyto back-gating)
 * - Smooth anti-aliased signed-distance-field (SDF) disc edges with selection halo rim
 */

export type TranscriptShaderLayout = 'compact12' | 'full16';
export type TranscriptPaletteName = 'okabe-ito' | 'glasbey';

/** 5 x vec4 = 20 x 4-byte lanes = 80 bytes (16-byte uniform-aligned). */
export const TRANSCRIPT_UNIFORM_FLOATS = 20;
export const TRANSCRIPT_UNIFORM_BYTES = TRANSCRIPT_UNIFORM_FLOATS * 4;

/**
 * Colorblind-safe Okabe-Ito 8-color categorical palette (sRGB 0..1),
 * tuned for high legibility over dark-field fluorescence and WSI overlays.
 */
export const OKABE_ITO_PALETTE: readonly (readonly [number, number, number])[] = [
  [0.902, 0.624, 0.0], // Orange (#E69F00)
  [0.337, 0.706, 0.914], // Sky Blue (#56B4E9)
  [0.0, 0.62, 0.451], // Bluish Green (#009E73)
  [0.941, 0.894, 0.259], // Yellow (#F0E442)
  [0.0, 0.447, 0.698], // Blue (#0072B2)
  [0.835, 0.369, 0.0], // Vermilion (#D55E00)
  [0.8, 0.475, 0.655], // Reddish Purple (#CC79A7)
  [0.898, 0.906, 0.922], // High-contrast Silver (#E5E7EB)
];

/**
 * 32-color maximally distinct Glasbey-inspired categorical palette (sRGB 0..1)
 * for high-plex spatial transcriptomics gene panels (Xenium/MERSCOPE/CosMx).
 */
export const GLASBEY_PALETTE: readonly (readonly [number, number, number])[] = [
  [0.902, 0.349, 0.251],
  [0.22, 0.678, 0.882],
  [0.251, 0.78, 0.451],
  [0.949, 0.78, 0.2],
  [0.761, 0.4, 0.859],
  [0.961, 0.561, 0.161],
  [0.2, 0.82, 0.78],
  [0.922, 0.322, 0.639],
  [0.58, 0.82, 0.239],
  [0.42, 0.541, 0.961],
  [0.98, 0.89, 0.569],
  [0.451, 0.878, 0.678],
  [0.941, 0.678, 0.8],
  [0.678, 0.741, 0.941],
  [0.859, 0.741, 0.4],
  [0.541, 0.702, 0.459],
  [0.98, 0.451, 0.451],
  [0.149, 0.776, 0.855],
  [0.675, 0.929, 0.349],
  [0.992, 0.639, 0.412],
  [0.62, 0.478, 0.98],
  [0.98, 0.302, 0.749],
  [0.349, 0.898, 0.6],
  [0.851, 0.898, 0.22],
  [0.322, 0.659, 0.988],
  [0.929, 0.569, 0.51],
  [0.439, 0.859, 0.922],
  [0.812, 0.588, 0.929],
  [0.969, 0.749, 0.451],
  [0.522, 0.761, 0.659],
  [0.949, 0.49, 0.722],
  [0.749, 0.839, 0.651],
];

function hslToRgb(h: number, s: number, l: number): readonly [number, number, number] {
  const c = (1 - Math.abs(2 * l - 1)) * s;
  const hp = ((h % 1) + 1) % 1 * 6;
  const x = c * (1 - Math.abs((hp % 2) - 1));
  let r1 = 0;
  let g1 = 0;
  let b1 = 0;
  if (hp < 1) {
    r1 = c;
    g1 = x;
  } else if (hp < 2) {
    r1 = x;
    g1 = c;
  } else if (hp < 3) {
    g1 = c;
    b1 = x;
  } else if (hp < 4) {
    g1 = x;
    b1 = c;
  } else if (hp < 5) {
    r1 = x;
    b1 = c;
  } else {
    r1 = c;
    b1 = x;
  }
  const m = l - c * 0.5;
  return [r1 + m, g1 + m, b1 + m];
}

/**
 * Resolve a deterministic, perceptually separated color for any gene ID (0..65535+).
 */
export function resolveGenePaletteColor(
  geneId: number,
  palette: TranscriptPaletteName = 'glasbey',
): readonly [number, number, number] {
  const idx = Math.max(0, Math.floor(geneId));
  const table = palette === 'okabe-ito' ? OKABE_ITO_PALETTE : GLASBEY_PALETTE;
  if (idx < table.length) {
    return table[idx]!;
  }
  if (palette === 'okabe-ito') {
    return table[idx % table.length]!;
  }
  // Golden-ratio conjugate hue spacing for large gene panels (>32 genes)
  const hue = (idx * 0.6180339887498949) % 1;
  const sat = 0.72 + ((idx % 3) * 0.08);
  const lit = 0.56 + (((idx >>> 2) % 3) * 0.06);
  return hslToRgb(hue, Math.min(0.95, sat), Math.min(0.75, lit));
}

export interface GeneColorLutOptions {
  palette?: TranscriptPaletteName;
  /** Visible gene IDs or packed Uint32Array bitmask. Omit for all visible. */
  visibleGenes?: Iterable<number> | Uint32Array | null;
  /** Optional per-gene RGB overrides (0..1). */
  customColors?: ReadonlyMap<number, readonly [number, number, number]>;
  /** Base alpha for visible genes (default 1.0). */
  opacity?: number;
}

/**
 * Build a GPU-ready `vec4<f32>` per-gene color & visibility LUT (`Float32Array(geneCount * 4)`).
 * Alpha == 0.0 triggers zero-fragment culling in the WGSL vertex shader.
 */
export function buildGeneColorLut(geneCount: number, options: GeneColorLutOptions = {}): Float32Array {
  const count = Math.max(1, Math.floor(geneCount));
  const lut = new Float32Array(count * 4);
  const palette = options.palette ?? 'glasbey';
  const opacity = options.opacity ?? 1.0;

  let visibleMask: Uint32Array | null = null;
  if (options.visibleGenes instanceof Uint32Array) {
    visibleMask = options.visibleGenes;
  } else if (options.visibleGenes != null) {
    visibleMask = new Uint32Array(Math.ceil(count / 32));
    for (const g of options.visibleGenes) {
      if (g >= 0 && g < count) {
        visibleMask[g >>> 5] = (visibleMask[g >>> 5] ?? 0) | (1 << (g & 31));
      }
    }
  }

  for (let g = 0; g < count; g += 1) {
    const rgb = options.customColors?.get(g) ?? resolveGenePaletteColor(g, palette);
    const isVisible =
      visibleMask === null ? true : (((visibleMask[g >>> 5] ?? 0) >>> (g & 31)) & 1) === 1;
    const base = g * 4;
    lut[base] = rgb[0];
    lut[base + 1] = rgb[1];
    lut[base + 2] = rgb[2];
    lut[base + 3] = isVisible ? opacity : 0.0;
  }
  return lut;
}

/**
 * Generate pure WGSL instanced SDF-disc transcript shader for either the
 * compact 12-byte (`x, y, packedGeneCell`) or full 16-byte (`x, y, geneId, cellId`)
 * GPU storage buffer layout.
 */
export function createTranscriptShaderWgsl(layout: TranscriptShaderLayout = 'compact12'): string {
  const isCompact = layout === 'compact12';
  const recordStruct = isCompact
    ? `struct TranscriptRecord {
  x: f32,
  y: f32,
  packedGeneCell: u32,
};`
    : `struct TranscriptRecord {
  x: f32,
  y: f32,
  geneId: u32,
  cellId: u32,
};`;

  const unpackFields = isCompact
    ? `  let geneId = rec.packedGeneCell & 0xffffu;
  let cellId = (rec.packedGeneCell >> 16u) & 0xffffu;`
    : `  let geneId = rec.geneId;
  let cellId = rec.cellId;`;

  return /* wgsl */ `
// Pixelogy 50M-Transcript Hilbert-Curve WebGPU Instanced SDF-Disc Shader (${layout})

struct TranscriptUniforms {
  camera: vec4<f32>,    // (panX, panY, zoom, pointRadiusPx)
  viewport: vec4<f32>,  // (width, height, aaFeatherPx, globalOpacity)
  highlight: vec4<f32>, // (highlightBoost, dimmedAlpha, haloRadiusScale, hasSelectionMask)
  counts: vec4<u32>,    // (geneCount, cellMaskWords, layoutMode, reserved)
  bounds: vec4<f32>,    // (clipMinX, clipMinY, clipMaxX, clipMaxY)
};

${recordStruct}

struct VertexOut {
  @builtin(position) clipPos: vec4<f32>,
  @location(0) localPosPx: vec2<f32>,
  @location(1) color: vec4<f32>,
  @location(2) radiusPx: f32,
  @location(3) selected: f32,
};

@group(0) @binding(0) var<uniform> u: TranscriptUniforms;
@group(0) @binding(1) var<storage, read> transcripts: array<TranscriptRecord>;
@group(0) @binding(2) var<storage, read> geneLut: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> cellSelectionMask: array<u32>;

fn isCellSelected(cellId: u32) -> bool {
  if (cellId == 0u) {
    return false;
  }
  let wordIdx = cellId >> 5u;
  if (wordIdx >= u.counts.y) {
    return false;
  }
  let bitMask = 1u << (cellId & 31u);
  return (cellSelectionMask[wordIdx] & bitMask) != 0u;
}

@vertex
fn vs_main(
  @builtin(vertex_index) vertexIdx: u32,
  @builtin(instance_index) instanceIdx: u32,
) -> VertexOut {
  var out: VertexOut;
  out.clipPos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
  out.localPosPx = vec2<f32>(0.0, 0.0);
  out.color = vec4<f32>(0.0, 0.0, 0.0, 0.0);
  out.radiusPx = 0.0;
  out.selected = 0.0;

  let rec = transcripts[instanceIdx];
${unpackFields}

  if (geneId >= u.counts.x) {
    return out;
  }
  let geneColor = geneLut[geneId];
  if (geneColor.a <= 0.001) {
    return out;
  }

  let hasSelection = u.highlight.w > 0.5;
  let cellHit = hasSelection && isCellSelected(cellId);
  var alpha = geneColor.a * u.viewport.w;
  var radiusPx = max(u.camera.w, 0.75);

  if (hasSelection) {
    if (cellHit) {
      radiusPx = radiusPx * max(u.highlight.z, 1.0);
    } else {
      alpha = alpha * clamp(u.highlight.y, 0.0, 1.0);
      if (alpha <= 0.001) {
        return out;
      }
    }
  }

  // Pixelogy ViewportCamera convention: screen = world * zoom + pan
  let screenPx = vec2<f32>(
    rec.x * u.camera.z + u.camera.x,
    rec.y * u.camera.z + u.camera.y,
  );
  let featherPx = max(u.viewport.z, 0.5);
  let quadHalfPx = radiusPx + featherPx + 0.5;

  // Screen-space frustum guard to avoid rasterizing offscreen quads
  if (
    screenPx.x + quadHalfPx < 0.0 ||
    screenPx.x - quadHalfPx > u.viewport.x ||
    screenPx.y + quadHalfPx < 0.0 ||
    screenPx.y - quadHalfPx > u.viewport.y
  ) {
    return out;
  }

  var corners = array<vec2<f32>, 6>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 1.0, -1.0),
    vec2<f32>(-1.0,  1.0),
    vec2<f32>(-1.0,  1.0),
    vec2<f32>( 1.0, -1.0),
    vec2<f32>( 1.0,  1.0),
  );
  let corner = corners[vertexIdx % 6u];
  let localPx = corner * quadHalfPx;
  let posPx = screenPx + localPx;

  let invW = 1.0 / max(u.viewport.x, 1.0);
  let invH = 1.0 / max(u.viewport.y, 1.0);
  let ndcX = posPx.x * invW * 2.0 - 1.0;
  let ndcY = 1.0 - posPx.y * invH * 2.0;

  out.clipPos = vec4<f32>(ndcX, ndcY, 0.0, 1.0);
  out.localPosPx = localPx;
  out.color = vec4<f32>(geneColor.rgb, alpha);
  out.radiusPx = radiusPx;
  out.selected = select(0.0, 1.0, cellHit);
  return out;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
  let distPx = length(in.localPosPx);
  let sdf = distPx - in.radiusPx;
  let feather = max(u.viewport.z, 0.5);

  // Smooth anti-aliased SDF disc coverage
  let coverage = 1.0 - smoothstep(-feather, feather, sdf);
  if (coverage <= 0.002) {
    discard;
  }

  var rgb = in.color.rgb;
  if (in.selected > 0.5) {
    // Crisp white-gold selection halo rim for lassoed / FlowCyto back-gated cells
    let boost = max(u.highlight.x, 1.0);
    let innerRim = smoothstep(in.radiusPx * 0.55, in.radiusPx * 0.92, distPx);
    let haloColor = vec3<f32>(1.0, 0.97, 0.86);
    rgb = clamp(mix(rgb * boost, haloColor, innerRim * 0.65), vec3<f32>(0.0), vec3<f32>(1.0));
  }

  return vec4<f32>(rgb, in.color.a * coverage);
}
`;
}

export const TRANSCRIPT_SHADER_COMPACT12_WGSL = createTranscriptShaderWgsl('compact12');
export const TRANSCRIPT_SHADER_FULL16_WGSL = createTranscriptShaderWgsl('full16');
export const TRANSCRIPT_WGSL = TRANSCRIPT_SHADER_COMPACT12_WGSL;

/**
 * Pure WGSL fullscreen overlay shader for zoomed-out macro gene-expression and
 * dual-gene co-expression density heatmaps computed by `buildGeneDensityGrid`.
 */
export const TRANSCRIPT_DENSITY_OVERLAY_WGSL = /* wgsl */ `
struct DensityUniforms {
  camera: vec4<f32>,    // (panX, panY, zoom, opacity)
  viewport: vec4<f32>,  // (width, height, gridWidth, gridHeight)
  bounds: vec4<f32>,    // (minX, minY, maxX, maxY)
};

@group(0) @binding(0) var<uniform> u: DensityUniforms;
@group(0) @binding(1) var densityTex: texture_2d<f32>;
@group(0) @binding(2) var densitySampler: sampler;

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
  var xy = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 3.0, -1.0),
    vec2<f32>(-1.0,  3.0),
  );
  return vec4<f32>(xy[vid], 0.0, 1.0);
}

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
  let world = (pos.xy - u.camera.xy) / max(u.camera.z, 1e-6);
  let span = max(u.bounds.zw - u.bounds.xy, vec2<f32>(1e-5));
  let uv = (world - u.bounds.xy) / span;
  if (any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0))) {
    discard;
  }
  let sampleColor = textureSampleLevel(densityTex, densitySampler, uv, 0.0);
  let outAlpha = sampleColor.a * clamp(u.camera.w, 0.0, 1.0);
  if (outAlpha <= 0.002) {
    discard;
  }
  return vec4<f32>(sampleColor.rgb, outAlpha);
}
`;
