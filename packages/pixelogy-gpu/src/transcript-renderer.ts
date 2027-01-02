/// <reference types="@webgpu/types" />
/**
 * 50M-Transcript Hilbert-Curve WebGPU Instanced Spatial Omics Renderer for Pixelogy.
 *
 * Designed for Xenium, MERSCOPE, CosMx, and Visium HD (2 um) single-molecule RNA
 * transcripts rendered at 60 fps alongside 40-plex WSI morphology:
 * - Compact 12-byte GPU-ready binary layout (`x: f32, y: f32, packedGeneCell: u32`)
 *   and optional 16-byte full-cell-ID layout (`x: f32, y: f32, geneId: u32, cellId: u32`)
 * - 2D Hilbert-curve spatial chunking (`SpatialTranscriptIndex`) with per-chunk AABBs,
 *   gene presence bitmasks (`Uint32Array`), and zero-duplication 64-stratum prefix LOD
 * - Sub-millisecond viewport frustum + gene-bitmask culling (`selectVisibleTranscriptChunks`)
 *   with draw-indirect ranges, hard `maxPointsPerFrame` enforcement, and bounded VRAM pool
 * - Fast single-gene and dual-gene co-expression density grid aggregator (`buildGeneDensityGrid`)
 * - WebGPU instanced SDF-disc renderer (`WebGpuTranscriptRenderer`) with Okabe-Ito / Glasbey
 *   gene LUTs and instant FlowCyto / lasso cell-selection bitmask highlighting
 */

import type { Surface, ViewportCamera } from './types.js';
import {
  TRANSCRIPT_SHADER_COMPACT12_WGSL,
  TRANSCRIPT_SHADER_FULL16_WGSL,
  TRANSCRIPT_UNIFORM_BYTES,
  TRANSCRIPT_UNIFORM_FLOATS,
  buildGeneColorLut,
  type TranscriptPaletteName,
} from './shaders/transcript-wgsl.js';

export type TranscriptBufferLayout = 'compact12' | 'full16';

export const TRANSCRIPT_STRIDE_12 = 12;
export const TRANSCRIPT_STRIDE_16 = 16;

const LOD_STRATA_COUNT = 64;
const DEFAULT_LOD_STRATA_CUTOFFS = [1, 4, 16, 32, 64] as const;
export const DEFAULT_LOD_FRACTIONS: readonly number[] = [1 / 64, 1 / 16, 1 / 4, 1 / 2, 1.0];

export interface TranscriptBounds {
  readonly minX: number;
  readonly minY: number;
  readonly maxX: number;
  readonly maxY: number;
}

export interface TranscriptDatasetInput {
  readonly x: Float32Array;
  readonly y: Float32Array;
  readonly geneIds: Uint16Array | Uint32Array;
  /** Optional cell/cluster ID per transcript (0 = extracellular/unassigned). */
  readonly cellIds?: Uint16Array | Uint32Array;
  /** Optional gene symbol names indexed by geneId. */
  readonly geneNames?: readonly string[];
}

export interface SpatialTranscriptIndexOptions {
  /** Binary storage layout: 'compact12' (default, 12 B/transcript) or 'full16' (16 B/transcript). */
  layout?: TranscriptBufferLayout;
  /** Explicit 2D Hilbert grid order (1..10). Auto-selected from count & targetChunkSize when omitted. */
  hilbertOrder?: number;
  /** Target average transcripts per spatial chunk when auto-selecting Hilbert order (default: 2048). */
  targetChunkSize?: number;
  /** Optional explicit world coordinate bounds; computed tightly from data if omitted. */
  bounds?: TranscriptBounds;
  /** Optional explicit gene count; derived from max(geneIds) + 1 and geneNames.length if omitted. */
  geneCount?: number;
}

export interface SpatialTranscriptChunk {
  readonly chunkId: number;
  readonly hilbertIndex: number;
  readonly tileX: number;
  readonly tileY: number;
  readonly minX: number;
  readonly minY: number;
  readonly maxX: number;
  readonly maxY: number;
  /** First transcript index in the flat packed GPU buffer. */
  readonly firstIndex: number;
  /** Total transcript count in this chunk. */
  readonly count: number;
  /** Byte offset in the flat packed GPU buffer. */
  readonly byteOffset: number;
  /** Byte length of this chunk in the flat packed GPU buffer. */
  readonly byteLength: number;
  /** Cumulative stratified LOD prefix counts for [1/64, 1/16, 1/4, 1/2, 1.0]. */
  readonly lodCounts: Uint32Array;
  /** Per-chunk gene presence bitmask (1 bit per geneId). */
  readonly geneBitmask: Uint32Array;
}

export interface TranscriptRecordView {
  readonly x: number;
  readonly y: number;
  readonly geneId: number;
  readonly cellId: number;
}

export interface TranscriptViewportQuery {
  readonly camera: ViewportCamera;
  readonly viewportWidth: number;
  readonly viewportHeight: number;
  /** Active gene bitmask (Uint32Array) or iterable of gene IDs. Omit/null for all genes. */
  readonly activeGeneMask?: Uint32Array | Iterable<number> | null;
  /** Maximum total transcript instances to draw this frame (default: 2_000_000). */
  readonly maxPointsPerFrame?: number;
  /** Maximum GPU VRAM budget in bytes for resident chunks (default: 256 MB). */
  readonly maxGpuBytes?: number;
  /** Target average pixel spacing between transcripts before LOD thinning kicks in (default: 1.5). */
  readonly targetPixelsPerTranscript?: number;
  /** Optional zoom threshold at or above which 100% of visible transcripts are revealed (within budget). */
  readonly fullDetailZoom?: number;
  /** Optional world-space padding added around camera frustum for point radius (default: 0). */
  readonly frustumPadWorld?: number;
}

export interface TranscriptDrawRange {
  readonly chunkId: number;
  readonly hilbertIndex: number;
  /** First instance index in the full packed buffer (or bound GPU buffer when streamed 1:1). */
  readonly firstInstance: number;
  /** Exact number of instances to draw for this chunk at the chosen LOD. */
  readonly instanceCount: number;
  /** Total transcripts available in this chunk at 100% detail. */
  readonly chunkCount: number;
  /** Selected LOD tier index (0 = coarsest .. 4 = full detail). */
  readonly lodLevel: number;
  /** Effective fraction drawn (`instanceCount / chunkCount`). */
  readonly lodFraction: number;
  /** Byte offset of this chunk in the packed buffer. */
  readonly byteOffset: number;
  /** Resident VRAM byte length for this chunk's active prefix or full chunk. */
  readonly byteLength: number;
}

export interface TranscriptSelectionResult {
  readonly draws: readonly TranscriptDrawRange[];
  /** Packed WebGPU DrawIndirect arguments: [vertexCount=6, instanceCount, firstVertex=0, firstInstance] per draw. */
  readonly drawIndirectData: Uint32Array;
  readonly visibleChunkCount: number;
  readonly culledByFrustum: number;
  readonly culledByGeneMask: number;
  readonly culledByVramBudget: number;
  readonly totalVisibleTranscripts: number;
  readonly totalDrawnInstances: number;
  readonly totalGpuBytes: number;
  readonly effectiveLodFraction: number;
  readonly worldViewport: TranscriptBounds;
}

export interface GeneDensityGridOptions {
  readonly gridWidth: number;
  readonly gridHeight: number;
  /** Gene ID, iterable of gene IDs, or packed Uint32Array bitmask for channel A. */
  readonly geneA: number | Iterable<number> | Uint32Array;
  /** Optional second gene ID / set / bitmask for dual-gene co-expression analysis. */
  readonly geneB?: number | Iterable<number> | Uint32Array | null;
  /** World-space bounds to bin (defaults to index.bounds). */
  readonly bounds?: TranscriptBounds;
  /** Apply log1p compression before normalization (default: true). */
  readonly logScale?: boolean;
  /** sRGB 0..1 color for Gene A (default: Cyan [0.0, 0.83, 1.0]). */
  readonly colorA?: readonly [number, number, number];
  /** sRGB 0..1 color for Gene B (default: Magenta [1.0, 0.22, 0.68]). */
  readonly colorB?: readonly [number, number, number];
  /** sRGB 0..1 highlight color for strong dual-gene co-expression (default: Warm Gold [1.0, 0.96, 0.62]). */
  readonly coColor?: readonly [number, number, number];
}

export interface GeneDensityGridResult {
  readonly gridWidth: number;
  readonly gridHeight: number;
  readonly bounds: TranscriptBounds;
  readonly countsA: Uint32Array;
  readonly countsB: Uint32Array;
  readonly normalizedA: Float32Array;
  readonly normalizedB: Float32Array;
  /** Geometric-mean co-expression intensity `sqrt(normA * normB)` in [0, 1]. */
  readonly coexpression: Float32Array;
  /** RGBA8 texture pixels ready for WebGPU `writeTexture` / Canvas2D overlay. */
  readonly rgba: Uint8ClampedArray;
  readonly totalA: number;
  readonly totalB: number;
  readonly maxCountA: number;
  readonly maxCountB: number;
  readonly occupiedBinsA: number;
  readonly occupiedBinsB: number;
  readonly colocalizedBins: number;
  readonly pearsonR: number;
}

// ---------------------------------------------------------------------------
// Compact binary packing helpers
// ---------------------------------------------------------------------------

/** Pack 16-bit gene ID (low bits) and 16-bit cell/cluster bucket (high bits) into one u32. */
export function packGeneCell(geneId: number, cellBucket: number): number {
  return (((geneId & 0xffff) | ((cellBucket & 0xffff) << 16)) >>> 0);
}

/** Extract 16-bit gene ID from packed u32. */
export function unpackGeneId(packed: number): number {
  return packed & 0xffff;
}

/** Extract 16-bit cell/cluster bucket from packed u32. */
export function unpackCellBucket(packed: number): number {
  return (packed >>> 16) & 0xffff;
}

/** Pack columnar transcript arrays directly into a GPU-ready 12-byte or 16-byte ArrayBuffer. */
export function packTranscripts(
  input: TranscriptDatasetInput,
  layout: TranscriptBufferLayout = 'compact12',
): ArrayBuffer {
  const n = input.x.length;
  if (input.y.length !== n || input.geneIds.length !== n) {
    throw new RangeError('Transcript x, y, and geneIds arrays must have identical length');
  }
  if (input.cellIds && input.cellIds.length !== n) {
    throw new RangeError('Transcript cellIds array length must match x.length');
  }
  const strideBytes = layout === 'compact12' ? TRANSCRIPT_STRIDE_12 : TRANSCRIPT_STRIDE_16;
  const buffer = new ArrayBuffer(n * strideBytes);
  const f32 = new Float32Array(buffer);
  const u32 = new Uint32Array(buffer);
  const { x, y, geneIds, cellIds } = input;

  if (layout === 'compact12') {
    for (let i = 0; i < n; i += 1) {
      const w = i * 3;
      f32[w] = x[i]!;
      f32[w + 1] = y[i]!;
      const g = geneIds[i]!;
      const c = cellIds ? cellIds[i]! : 0;
      u32[w + 2] = (((g & 0xffff) | ((c & 0xffff) << 16)) >>> 0);
    }
  } else {
    for (let i = 0; i < n; i += 1) {
      const w = i * 4;
      f32[w] = x[i]!;
      f32[w + 1] = y[i]!;
      u32[w + 2] = geneIds[i]! >>> 0;
      u32[w + 3] = cellIds ? cellIds[i]! >>> 0 : 0;
    }
  }
  return buffer;
}

// ---------------------------------------------------------------------------
// 2D Hilbert Space-Filling Curve Math (exact for order 1..16)
// ---------------------------------------------------------------------------

function validateHilbertOrder(order: number): number {
  if (!Number.isInteger(order) || order < 1 || order > 16) {
    throw new RangeError(`Hilbert order must be an integer in [1, 16], got ${order}`);
  }
  return 1 << order;
}

/**
 * Convert 2D grid coordinates `(x, y)` in `[0, 2^order - 1]` to a 1D Hilbert curve index
 * in `[0, 4^order - 1]`. Preserves strict spatial locality (adjacent indices are 4-neighbors).
 */
export function hilbertXYToIndex(order: number, x: number, y: number): number {
  const n = validateHilbertOrder(order);
  if (!Number.isInteger(x) || !Number.isInteger(y) || x < 0 || y < 0 || x >= n || y >= n) {
    throw new RangeError(`Hilbert coordinates (${x}, ${y}) out of range [0, ${n - 1}]`);
  }
  let cx = x;
  let cy = y;
  let d = 0;
  for (let s = n >>> 1; s > 0; s >>>= 1) {
    const rx = (cx & s) !== 0 ? 1 : 0;
    const ry = (cy & s) !== 0 ? 1 : 0;
    d += s * s * ((3 * rx) ^ ry);
    if (ry === 0) {
      if (rx === 1) {
        cx = n - 1 - cx;
        cy = n - 1 - cy;
      }
      const tmp = cx;
      cx = cy;
      cy = tmp;
    }
  }
  return d;
}

/**
 * Inverse 2D Hilbert mapping: convert 1D Hilbert index `d` in `[0, 4^order - 1]`
 * back to 2D grid coordinates `{ x, y }` in `[0, 2^order - 1]`.
 */
export function hilbertIndexToXY(order: number, index: number): { x: number; y: number } {
  const n = validateHilbertOrder(order);
  const maxIndex = n * n;
  if (!Number.isInteger(index) || index < 0 || index >= maxIndex) {
    throw new RangeError(`Hilbert index ${index} out of range [0, ${maxIndex - 1}]`);
  }
  let t = index >>> 0;
  let x = 0;
  let y = 0;
  for (let s = 1; s < n; s <<= 1) {
    const rx = 1 & (t >>> 1);
    const ry = 1 & (t ^ rx);
    if (ry === 0) {
      if (rx === 1) {
        x = s - 1 - x;
        y = s - 1 - y;
      }
      const tmp = x;
      x = y;
      y = tmp;
    }
    x += s * rx;
    y += s * ry;
    t >>>= 2;
  }
  return { x, y };
}

// ---------------------------------------------------------------------------
// Gene & Cell Selection Bitmask Utilities
// ---------------------------------------------------------------------------

export function geneBitmaskWordCount(geneCount: number): number {
  return Math.max(1, Math.ceil(Math.max(0, geneCount) / 32));
}

export function createGeneBitmask(
  geneCount: number,
  activeGeneIds?: Iterable<number> | 'all',
): Uint32Array {
  const words = geneBitmaskWordCount(geneCount);
  const mask = new Uint32Array(words);
  if (activeGeneIds === 'all') {
    for (let g = 0; g < geneCount; g += 1) {
      mask[g >>> 5] = (mask[g >>> 5]! | (1 << (g & 31))) >>> 0;
    }
    return mask;
  }
  if (activeGeneIds) {
    for (const g of activeGeneIds) {
      if (g >= 0 && g < geneCount) {
        mask[g >>> 5] = (mask[g >>> 5]! | (1 << (g & 31))) >>> 0;
      }
    }
  }
  return mask;
}

export function setGeneBit(mask: Uint32Array, geneId: number, enabled = true): void {
  const w = geneId >>> 5;
  if (geneId < 0 || w >= mask.length) return;
  const bit = 1 << (geneId & 31);
  mask[w] = enabled ? (mask[w]! | bit) >>> 0 : (mask[w]! & ~bit) >>> 0;
}

export function hasGeneBit(mask: Uint32Array, geneId: number): boolean {
  const w = geneId >>> 5;
  if (geneId < 0 || w >= mask.length) return false;
  return (((mask[w]! >>> (geneId & 31)) & 1) === 1);
}

export function createCellSelectionBitmask(
  maxCellId: number,
  selectedCellIds?: Iterable<number>,
): Uint32Array {
  const words = Math.max(1, Math.ceil((Math.max(0, maxCellId) + 1) / 32));
  const mask = new Uint32Array(words);
  if (selectedCellIds) {
    for (const id of selectedCellIds) {
      if (id > 0) {
        const w = id >>> 5;
        if (w < words) {
          mask[w] = (mask[w]! | (1 << (id & 31))) >>> 0;
        }
      }
    }
  }
  return mask;
}

function normalizeGeneSelectorToMask(
  selector: number | Iterable<number> | Uint32Array,
  geneCount: number,
): Uint32Array {
  if (selector instanceof Uint32Array) {
    return selector;
  }
  const mask = new Uint32Array(geneBitmaskWordCount(geneCount));
  if (typeof selector === 'number') {
    setGeneBit(mask, selector, true);
    return mask;
  }
  for (const g of selector) {
    setGeneBit(mask, g, true);
  }
  return mask;
}

/** Deterministic, order-independent 6-bit stratum hash in [0, 63]. */
function computeStratifiedBucket(index: number, geneId: number, cellId: number): number {
  let h = (index ^ 0x9e3779b9) | 0;
  h = Math.imul(h ^ Math.imul(geneId + 1, 0x85ebca6b), 0xc2b2ae35);
  h = Math.imul(h ^ ((cellId + 0x27d4eb2d) | 0), 0x165667b1);
  h = h ^ (h >>> 16);
  h = Math.imul(h, 0x85ebca6b);
  return ((h ^ (h >>> 13)) >>> 26) & 63;
}

// ---------------------------------------------------------------------------
// SpatialTranscriptIndex (Hilbert-Curve Spatial Chunking + Prefix LOD)
// ---------------------------------------------------------------------------

export class SpatialTranscriptIndex {
  readonly count: number;
  readonly geneCount: number;
  readonly maxCellId: number;
  readonly layout: TranscriptBufferLayout;
  readonly strideBytes: number;
  readonly hilbertOrder: number;
  readonly bounds: TranscriptBounds;
  readonly bitmaskWords: number;
  readonly lodFractions: readonly number[] = DEFAULT_LOD_FRACTIONS;
  readonly geneNames: readonly string[];
  readonly chunks: readonly SpatialTranscriptChunk[];
  readonly packedBuffer: ArrayBuffer;

  /** Cache-friendly Structure-of-Arrays chunk culling tables. */
  readonly chunkMinX: Float32Array;
  readonly chunkMinY: Float32Array;
  readonly chunkMaxX: Float32Array;
  readonly chunkMaxY: Float32Array;
  readonly chunkGeneBitmasks: Uint32Array;

  private readonly f32View: Float32Array;
  private readonly u32View: Uint32Array;

  private constructor(params: {
    count: number;
    geneCount: number;
    maxCellId: number;
    layout: TranscriptBufferLayout;
    strideBytes: number;
    hilbertOrder: number;
    bounds: TranscriptBounds;
    bitmaskWords: number;
    geneNames: readonly string[];
    chunks: readonly SpatialTranscriptChunk[];
    packedBuffer: ArrayBuffer;
    chunkMinX: Float32Array;
    chunkMinY: Float32Array;
    chunkMaxX: Float32Array;
    chunkMaxY: Float32Array;
    chunkGeneBitmasks: Uint32Array;
  }) {
    this.count = params.count;
    this.geneCount = params.geneCount;
    this.maxCellId = params.maxCellId;
    this.layout = params.layout;
    this.strideBytes = params.strideBytes;
    this.hilbertOrder = params.hilbertOrder;
    this.bounds = params.bounds;
    this.bitmaskWords = params.bitmaskWords;
    this.geneNames = params.geneNames;
    this.chunks = params.chunks;
    this.packedBuffer = params.packedBuffer;
    this.chunkMinX = params.chunkMinX;
    this.chunkMinY = params.chunkMinY;
    this.chunkMaxX = params.chunkMaxX;
    this.chunkMaxY = params.chunkMaxY;
    this.chunkGeneBitmasks = params.chunkGeneBitmasks;
    this.f32View = new Float32Array(this.packedBuffer);
    this.u32View = new Uint32Array(this.packedBuffer);
  }

  /**
   * Build a Hilbert-ordered, LOD-stratified GPU spatial transcript index in O(N) time
   * with zero per-transcript JS object allocations.
   */
  static build(
    input: TranscriptDatasetInput,
    options: SpatialTranscriptIndexOptions = {},
  ): SpatialTranscriptIndex {
    const { x, y, geneIds, cellIds } = input;
    const count = x.length;
    if (y.length !== count || geneIds.length !== count) {
      throw new RangeError('Transcript x, y, and geneIds arrays must have identical length');
    }
    if (cellIds && cellIds.length !== count) {
      throw new RangeError('Transcript cellIds array length must match x.length');
    }

    const layout: TranscriptBufferLayout = options.layout ?? 'compact12';
    const strideBytes = layout === 'compact12' ? TRANSCRIPT_STRIDE_12 : TRANSCRIPT_STRIDE_16;
    const geneNames = input.geneNames ? [...input.geneNames] : [];

    if (count === 0) {
      const geneCount = Math.max(options.geneCount ?? 0, geneNames.length);
      const bitmaskWords = geneBitmaskWordCount(geneCount);
      const order = options.hilbertOrder ?? 2;
      validateHilbertOrder(order);
      return new SpatialTranscriptIndex({
        count: 0,
        geneCount,
        maxCellId: 0,
        layout,
        strideBytes,
        hilbertOrder: order,
        bounds: options.bounds ?? { minX: 0, minY: 0, maxX: 0, maxY: 0 },
        bitmaskWords,
        geneNames,
        chunks: [],
        packedBuffer: new ArrayBuffer(0),
        chunkMinX: new Float32Array(0),
        chunkMinY: new Float32Array(0),
        chunkMaxX: new Float32Array(0),
        chunkMaxY: new Float32Array(0),
        chunkGeneBitmasks: new Uint32Array(0),
      });
    }

    // Pass 1: Bounds, geneCount, maxCellId
    let minX = Infinity;
    let minY = Infinity;
    let maxX = -Infinity;
    let maxY = -Infinity;
    let maxGene = 0;
    let maxCellId = 0;

    for (let i = 0; i < count; i += 1) {
      const px = x[i]!;
      const py = y[i]!;
      if (px < minX) minX = px;
      if (px > maxX) maxX = px;
      if (py < minY) minY = py;
      if (py > maxY) maxY = py;
      const g = geneIds[i]!;
      if (g > maxGene) maxGene = g;
      if (cellIds) {
        const c = cellIds[i]!;
        if (c > maxCellId) maxCellId = c;
      }
    }

    const bounds: TranscriptBounds = options.bounds ?? { minX, minY, maxX, maxY };
    const geneCount = Math.max(options.geneCount ?? 0, maxGene + 1, geneNames.length);
    const bitmaskWords = geneBitmaskWordCount(geneCount);

    // Choose Hilbert order (grid 2^order x 2^order)
    let hilbertOrder: number;
    if (options.hilbertOrder !== undefined) {
      if (!Number.isInteger(options.hilbertOrder) || options.hilbertOrder < 1 || options.hilbertOrder > 10) {
        throw new RangeError(
          `SpatialTranscriptIndex hilbertOrder must be an integer in [1, 10], got ${options.hilbertOrder}`,
        );
      }
      hilbertOrder = options.hilbertOrder;
    } else {
      const targetChunkSize = Math.max(64, options.targetChunkSize ?? 2048);
      const desiredTiles = Math.max(16, count / targetChunkSize);
      hilbertOrder = Math.min(7, Math.max(2, Math.ceil(Math.log2(desiredTiles) / 2)));
    }

    const gridSize = 1 << hilbertOrder;
    const totalTiles = gridSize * gridSize;

    // Precompute O(1) grid -> Hilbert LUT
    const hilbertLut = new Uint32Array(totalTiles);
    for (let ty = 0; ty < gridSize; ty += 1) {
      const rowOffset = ty * gridSize;
      for (let tx = 0; tx < gridSize; tx += 1) {
        hilbertLut[rowOffset + tx] = hilbertXYToIndex(hilbertOrder, tx, ty);
      }
    }

    const spanX = bounds.maxX - bounds.minX;
    const spanY = bounds.maxY - bounds.minY;
    const scaleX = spanX > 0 ? gridSize / spanX : 0;
    const scaleY = spanY > 0 ? gridSize / spanY : 0;
    const maxCoord = gridSize - 1;
    const bMinX = bounds.minX;
    const bMinY = bounds.minY;

    // Pass 2: Assign Hilbert tile + accumulate counts & tight per-tile AABBs
    const pointTile = totalTiles <= 65536 ? new Uint16Array(count) : new Uint32Array(count);
    const tileCounts = new Uint32Array(totalTiles);
    const tileMinX = new Float32Array(totalTiles);
    const tileMinY = new Float32Array(totalTiles);
    const tileMaxX = new Float32Array(totalTiles);
    const tileMaxY = new Float32Array(totalTiles);
    tileMinX.fill(Infinity);
    tileMinY.fill(Infinity);
    tileMaxX.fill(-Infinity);
    tileMaxY.fill(-Infinity);

    for (let i = 0; i < count; i += 1) {
      const px = x[i]!;
      const py = y[i]!;
      let gx = ((px - bMinX) * scaleX) | 0;
      let gy = ((py - bMinY) * scaleY) | 0;
      if (gx < 0) gx = 0;
      else if (gx > maxCoord) gx = maxCoord;
      if (gy < 0) gy = 0;
      else if (gy > maxCoord) gy = maxCoord;

      const h = hilbertLut[gy * gridSize + gx]!;
      pointTile[i] = h;
      tileCounts[h] = tileCounts[h]! + 1;
      if (px < tileMinX[h]!) tileMinX[h] = px;
      if (px > tileMaxX[h]!) tileMaxX[h] = px;
      if (py < tileMinY[h]!) tileMinY[h] = py;
      if (py > tileMaxY[h]!) tileMaxY[h] = py;
    }

    // Compact non-empty tiles in strict ascending Hilbert curve order
    let chunkCount = 0;
    for (let h = 0; h < totalTiles; h += 1) {
      if (tileCounts[h]! > 0) chunkCount += 1;
    }

    const tileToChunk = new Int32Array(totalTiles);
    tileToChunk.fill(-1);
    const chunkHilbert = new Uint32Array(chunkCount);
    const chunkCounts = new Uint32Array(chunkCount);
    const chunkFirst = new Uint32Array(chunkCount);
    const chunkMinX = new Float32Array(chunkCount);
    const chunkMinY = new Float32Array(chunkCount);
    const chunkMaxX = new Float32Array(chunkCount);
    const chunkMaxY = new Float32Array(chunkCount);

    let runningOffset = 0;
    let cIdx = 0;
    for (let h = 0; h < totalTiles; h += 1) {
      const cnt = tileCounts[h]!;
      if (cnt === 0) continue;
      tileToChunk[h] = cIdx;
      chunkHilbert[cIdx] = h;
      chunkCounts[cIdx] = cnt;
      chunkFirst[cIdx] = runningOffset;
      chunkMinX[cIdx] = tileMinX[h]!;
      chunkMinY[cIdx] = tileMinY[h]!;
      chunkMaxX[cIdx] = tileMaxX[h]!;
      chunkMaxY[cIdx] = tileMaxY[h]!;
      runningOffset += cnt;
      cIdx += 1;
    }

    // Pass 3: Populate chunk gene bitmasks & 64-stratum deterministic LOD histograms
    const chunkGeneBitmasks = new Uint32Array(chunkCount * bitmaskWords);
    const strataCounts = new Uint32Array(chunkCount * LOD_STRATA_COUNT);
    const pointStratum = new Uint8Array(count);

    for (let i = 0; i < count; i += 1) {
      const chunkId = tileToChunk[pointTile[i]!]!;
      const g = geneIds[i]!;
      const cell = cellIds ? cellIds[i]! : 0;

      const wordIdx = chunkId * bitmaskWords + (g >>> 5);
      chunkGeneBitmasks[wordIdx] = (chunkGeneBitmasks[wordIdx]! | (1 << (g & 31))) >>> 0;

      const stratum = computeStratifiedBucket(i, g, cell);
      pointStratum[i] = stratum;
      const sSlot = chunkId * LOD_STRATA_COUNT + stratum;
      strataCounts[sSlot] = strataCounts[sSlot]! + 1;
    }

    // Compute per-chunk LOD tier cumulative counts and write cursors inside packedBuffer
    const strataCursors = new Uint32Array(chunkCount * LOD_STRATA_COUNT);
    const chunks: SpatialTranscriptChunk[] = new Array(chunkCount);

    for (let c = 0; c < chunkCount; c += 1) {
      const baseIndex = chunkFirst[c]!;
      const cnt = chunkCounts[c]!;
      const strataBase = c * LOD_STRATA_COUNT;
      let cursor = baseIndex;
      let cumInChunk = 0;
      const lodCounts = new Uint32Array(DEFAULT_LOD_STRATA_CUTOFFS.length);
      let lodTier = 0;

      for (let s = 0; s < LOD_STRATA_COUNT; s += 1) {
        strataCursors[strataBase + s] = cursor;
        const sc = strataCounts[strataBase + s]!;
        cursor += sc;
        cumInChunk += sc;
        while (
          lodTier < DEFAULT_LOD_STRATA_CUTOFFS.length &&
          s + 1 === DEFAULT_LOD_STRATA_CUTOFFS[lodTier]!
        ) {
          // Guarantee at least 1 representative transcript even in tiny chunks
          lodCounts[lodTier] = Math.max(1, Math.min(cnt, cumInChunk));
          lodTier += 1;
        }
      }
      lodCounts[DEFAULT_LOD_STRATA_CUTOFFS.length - 1] = cnt;

      const h = chunkHilbert[c]!;
      const { x: tileX, y: tileY } = hilbertIndexToXY(hilbertOrder, h);
      chunks[c] = {
        chunkId: c,
        hilbertIndex: h,
        tileX,
        tileY,
        minX: chunkMinX[c]!,
        minY: chunkMinY[c]!,
        maxX: chunkMaxX[c]!,
        maxY: chunkMaxY[c]!,
        firstIndex: baseIndex,
        count: cnt,
        byteOffset: baseIndex * strideBytes,
        byteLength: cnt * strideBytes,
        lodCounts,
        geneBitmask: chunkGeneBitmasks.subarray(c * bitmaskWords, (c + 1) * bitmaskWords),
      };
    }

    // Pass 4: Scatter directly into GPU-ready flat binary storage buffer
    const packedBuffer = new ArrayBuffer(count * strideBytes);
    const f32 = new Float32Array(packedBuffer);
    const u32 = new Uint32Array(packedBuffer);

    if (layout === 'compact12') {
      for (let i = 0; i < count; i += 1) {
        const chunkId = tileToChunk[pointTile[i]!]!;
        const sSlot = chunkId * LOD_STRATA_COUNT + pointStratum[i]!;
        const outIdx = strataCursors[sSlot]!;
        strataCursors[sSlot] = outIdx + 1;

        const w = outIdx * 3;
        f32[w] = x[i]!;
        f32[w + 1] = y[i]!;
        const g = geneIds[i]!;
        const cell = cellIds ? cellIds[i]! : 0;
        u32[w + 2] = (((g & 0xffff) | ((cell & 0xffff) << 16)) >>> 0);
      }
    } else {
      for (let i = 0; i < count; i += 1) {
        const chunkId = tileToChunk[pointTile[i]!]!;
        const sSlot = chunkId * LOD_STRATA_COUNT + pointStratum[i]!;
        const outIdx = strataCursors[sSlot]!;
        strataCursors[sSlot] = outIdx + 1;

        const w = outIdx * 4;
        f32[w] = x[i]!;
        f32[w + 1] = y[i]!;
        u32[w + 2] = geneIds[i]! >>> 0;
        u32[w + 3] = cellIds ? cellIds[i]! >>> 0 : 0;
      }
    }

    return new SpatialTranscriptIndex({
      count,
      geneCount,
      maxCellId,
      layout,
      strideBytes,
      hilbertOrder,
      bounds,
      bitmaskWords,
      geneNames,
      chunks,
      packedBuffer,
      chunkMinX,
      chunkMinY,
      chunkMaxX,
      chunkMaxY,
      chunkGeneBitmasks,
    });
  }

  /** Zero-copy byte slice of a single spatial chunk for GPU upload. */
  getChunkSlice(chunkId: number): Uint8Array {
    const chunk = this.chunks[chunkId];
    if (!chunk) {
      throw new RangeError(`Chunk ${chunkId} out of bounds [0, ${this.chunks.length - 1}]`);
    }
    return new Uint8Array(this.packedBuffer, chunk.byteOffset, chunk.byteLength);
  }

  /** Zero-copy byte slice of the first `instanceCount` LOD-stratified transcripts of a chunk. */
  getChunkLodSlice(chunkId: number, instanceCount: number): Uint8Array {
    const chunk = this.chunks[chunkId];
    if (!chunk) {
      throw new RangeError(`Chunk ${chunkId} out of bounds [0, ${this.chunks.length - 1}]`);
    }
    const clamped = Math.max(0, Math.min(chunk.count, Math.floor(instanceCount)));
    return new Uint8Array(this.packedBuffer, chunk.byteOffset, clamped * this.strideBytes);
  }

  /** Read a single unpacked transcript from the packed GPU buffer by linear index. */
  readTranscript(index: number): TranscriptRecordView {
    if (index < 0 || index >= this.count) {
      throw new RangeError(`Transcript index ${index} out of bounds [0, ${this.count - 1}]`);
    }
    if (this.layout === 'compact12') {
      const w = index * 3;
      const packed = this.u32View[w + 2]!;
      return {
        x: this.f32View[w]!,
        y: this.f32View[w + 1]!,
        geneId: packed & 0xffff,
        cellId: (packed >>> 16) & 0xffff,
      };
    }
    const w = index * 4;
    return {
      x: this.f32View[w]!,
      y: this.f32View[w + 1]!,
      geneId: this.u32View[w + 2]!,
      cellId: this.u32View[w + 3]!,
    };
  }

  /** Convenience wrapper for `selectVisibleTranscriptChunks(this, query)`. */
  query(params: TranscriptViewportQuery): TranscriptSelectionResult {
    return selectVisibleTranscriptChunks(this, params);
  }

  /** Convenience wrapper for `buildGeneDensityGrid(this, options)`. */
  buildDensityGrid(options: GeneDensityGridOptions): GeneDensityGridResult {
    return buildGeneDensityGrid(this, options);
  }
}

// ---------------------------------------------------------------------------
// Fast O(chunks) Viewport + Gene-Bitmask + Bounded-VRAM Query
// ---------------------------------------------------------------------------

/**
 * Compute world-space visible bounds from Pixelogy's `ViewportCamera`
 * (`screen = world * zoom + pan`).
 */
export function cameraToWorldBounds(
  camera: ViewportCamera,
  viewportWidth: number,
  viewportHeight: number,
  padWorld = 0,
): TranscriptBounds {
  if (!Number.isFinite(camera.zoom) || camera.zoom <= 0) {
    throw new RangeError(`Invalid camera zoom: ${camera.zoom}`);
  }
  const invZoom = 1 / camera.zoom;
  const minX = -camera.panX * invZoom - padWorld;
  const minY = -camera.panY * invZoom - padWorld;
  const maxX = (viewportWidth - camera.panX) * invZoom + padWorld;
  const maxY = (viewportHeight - camera.panY) * invZoom + padWorld;
  return { minX, minY, maxX, maxY };
}

/**
 * O(chunks) camera frustum + gene presence bitmask culling with multi-resolution
 * LOD thinning, hard `maxPointsPerFrame` enforcement, and bounded VRAM pool budgeting.
 */
export function selectVisibleTranscriptChunks(
  index: SpatialTranscriptIndex,
  query: TranscriptViewportQuery,
): TranscriptSelectionResult {
  const { camera, viewportWidth, viewportHeight } = query;
  const pad = Math.max(0, query.frustumPadWorld ?? 0);
  const worldViewport = cameraToWorldBounds(camera, viewportWidth, viewportHeight, pad);
  const vMinX = worldViewport.minX;
  const vMinY = worldViewport.minY;
  const vMaxX = worldViewport.maxX;
  const vMaxY = worldViewport.maxY;

  const maxPointsPerFrame = Math.max(0, Math.floor(query.maxPointsPerFrame ?? 2_000_000));
  const maxGpuBytes = Math.max(0, Math.floor(query.maxGpuBytes ?? 256 * 1024 * 1024));
  const targetPx = Math.max(0.25, query.targetPixelsPerTranscript ?? 1.5);
  const fullDetailZoom = query.fullDetailZoom;

  let activeMask: Uint32Array | null = null;
  if (query.activeGeneMask instanceof Uint32Array) {
    activeMask = query.activeGeneMask;
  } else if (query.activeGeneMask != null) {
    activeMask = createGeneBitmask(index.geneCount, query.activeGeneMask);
  }

  const chunkCount = index.chunks.length;
  const { chunkMinX, chunkMinY, chunkMaxX, chunkMaxY, chunkGeneBitmasks, bitmaskWords, strideBytes } =
    index;

  let culledByFrustum = 0;
  let culledByGeneMask = 0;
  let culledByVramBudget = 0;

  // Candidate chunk IDs surviving frustum + gene bitmask tests
  const visibleIds: number[] = [];
  const checkWords = activeMask ? Math.min(bitmaskWords, activeMask.length) : 0;

  for (let c = 0; c < chunkCount; c += 1) {
    if (
      chunkMaxX[c]! < vMinX ||
      chunkMinX[c]! > vMaxX ||
      chunkMaxY[c]! < vMinY ||
      chunkMinY[c]! > vMaxY
    ) {
      culledByFrustum += 1;
      continue;
    }

    if (activeMask !== null) {
      let match = false;
      const base = c * bitmaskWords;
      for (let w = 0; w < checkWords; w += 1) {
        if ((chunkGeneBitmasks[base + w]! & activeMask[w]!) !== 0) {
          match = true;
          break;
        }
      }
      if (!match) {
        culledByGeneMask += 1;
        continue;
      }
    }

    visibleIds.push(c);
  }

  if (visibleIds.length === 0 || maxPointsPerFrame === 0 || maxGpuBytes < strideBytes) {
    culledByVramBudget = visibleIds.length > 0 && maxGpuBytes < strideBytes ? visibleIds.length : 0;
    return {
      draws: [],
      drawIndirectData: new Uint32Array(0),
      visibleChunkCount: 0,
      culledByFrustum,
      culledByGeneMask,
      culledByVramBudget,
      totalVisibleTranscripts: 0,
      totalDrawnInstances: 0,
      totalGpuBytes: 0,
      effectiveLodFraction: 0,
      worldViewport,
    };
  }

  // Enforce bounded VRAM chunk pool (`maxGpuBytes`), prioritizing chunks nearest viewport center
  let totalFullBytes = 0;
  for (let i = 0; i < visibleIds.length; i += 1) {
    totalFullBytes += index.chunks[visibleIds[i]!]!.byteLength;
  }

  let selectedIds = visibleIds;
  const maxInstancesByVram = new Map<number, number>();

  if (totalFullBytes > maxGpuBytes) {
    const viewCenterX = 0.5 * (vMinX + vMaxX);
    const viewCenterY = 0.5 * (vMinY + vMaxY);
    const prioritized = [...visibleIds].sort((a, b) => {
      const ax = 0.5 * (chunkMinX[a]! + chunkMaxX[a]!) - viewCenterX;
      const ay = 0.5 * (chunkMinY[a]! + chunkMaxY[a]!) - viewCenterY;
      const bx = 0.5 * (chunkMinX[b]! + chunkMaxX[b]!) - viewCenterX;
      const by = 0.5 * (chunkMinY[b]! + chunkMaxY[b]!) - viewCenterY;
      return ax * ax + ay * ay - (bx * bx + by * by);
    });

    const kept: number[] = [];
    let usedBytes = 0;
    for (let i = 0; i < prioritized.length; i += 1) {
      const cid = prioritized[i]!;
      const chunk = index.chunks[cid]!;
      if (usedBytes + chunk.byteLength <= maxGpuBytes) {
        kept.push(cid);
        usedBytes += chunk.byteLength;
      } else if (kept.length === 0 && maxGpuBytes >= strideBytes) {
        // Stream highest-priority chunk's LOD prefix when a single chunk exceeds tight VRAM cap
        const fitCount = Math.max(1, Math.min(chunk.count, Math.floor(maxGpuBytes / strideBytes)));
        kept.push(cid);
        maxInstancesByVram.set(cid, fitCount);
        usedBytes += fitCount * strideBytes;
      } else {
        culledByVramBudget += 1;
      }
    }
    // Restore ascending Hilbert order for sequential GPU memory traversal
    kept.sort((a, b) => a - b);
    selectedIds = kept;
  }

  // Compute screen-space natural LOD target per chunk
  const zoom = camera.zoom;
  const invPxArea = 1 / (targetPx * targetPx);
  const nSel = selectedIds.length;
  const desiredCounts = new Uint32Array(nSel);
  let totalDesired = 0;
  let totalVisibleTranscripts = 0;

  for (let i = 0; i < nSel; i += 1) {
    const cid = selectedIds[i]!;
    const chunk = index.chunks[cid]!;
    const vramCap = maxInstancesByVram.get(cid) ?? chunk.count;
    totalVisibleTranscripts += chunk.count;

    let desired: number;
    if (fullDetailZoom !== undefined && zoom >= fullDetailZoom) {
      desired = vramCap;
    } else {
      const ix0 = Math.max(chunk.minX, vMinX);
      const ix1 = Math.min(chunk.maxX, vMaxX);
      const iy0 = Math.max(chunk.minY, vMinY);
      const iy1 = Math.min(chunk.maxY, vMaxY);
      const screenW = Math.max(1, (ix1 - ix0) * zoom);
      const screenH = Math.max(1, (iy1 - iy0) * zoom);
      const densityCap = Math.ceil(screenW * screenH * invPxArea);
      desired = Math.max(1, Math.min(vramCap, densityCap));
    }

    desiredCounts[i] = desired;
    totalDesired += desired;
  }

  // Enforce hard frame instance budget (`totalDrawnInstances <= maxPointsPerFrame`)
  const finalCounts = new Uint32Array(nSel);
  if (totalDesired <= maxPointsPerFrame) {
    finalCounts.set(desiredCounts);
  } else {
    const scale = maxPointsPerFrame / totalDesired;
    let assigned = 0;
    const remainders = new Float64Array(nSel);

    for (let i = 0; i < nSel; i += 1) {
      const exact = desiredCounts[i]! * scale;
      const floored = Math.floor(exact);
      finalCounts[i] = floored;
      assigned += floored;
      remainders[i] = exact - floored;
    }

    let leftover = maxPointsPerFrame - assigned;
    if (leftover > 0) {
      // Distribute remaining budget deterministically by largest fractional deficit
      const order = Array.from({ length: nSel }, (_, idx) => idx);
      order.sort((a, b) => remainders[b]! - remainders[a]! || a - b);
      for (let k = 0; k < order.length && leftover > 0; k += 1) {
        const idx = order[k]!;
        if (finalCounts[idx]! < desiredCounts[idx]!) {
          finalCounts[idx] = finalCounts[idx]! + 1;
          leftover -= 1;
        }
      }
    }
  }

  // Build final draw ranges + WebGPU DrawIndirect buffer
  const draws: TranscriptDrawRange[] = [];
  let totalDrawnInstances = 0;
  let totalGpuBytes = 0;

  for (let i = 0; i < nSel; i += 1) {
    const instCount = finalCounts[i]!;
    if (instCount === 0) continue;
    const cid = selectedIds[i]!;
    const chunk = index.chunks[cid]!;

    // Identify lowest LOD tier containing `instCount`
    let lodLevel = chunk.lodCounts.length - 1;
    for (let lvl = 0; lvl < chunk.lodCounts.length; lvl += 1) {
      if (instCount <= chunk.lodCounts[lvl]!) {
        lodLevel = lvl;
        break;
      }
    }

    const vramCap = maxInstancesByVram.get(cid);
    const residentBytes = vramCap !== undefined ? vramCap * strideBytes : chunk.byteLength;
    totalDrawnInstances += instCount;
    totalGpuBytes += residentBytes;

    draws.push({
      chunkId: chunk.chunkId,
      hilbertIndex: chunk.hilbertIndex,
      firstInstance: chunk.firstIndex,
      instanceCount: instCount,
      chunkCount: chunk.count,
      lodLevel,
      lodFraction: instCount / chunk.count,
      byteOffset: chunk.byteOffset,
      byteLength: residentBytes,
    });
  }

  const drawIndirectData = new Uint32Array(draws.length * 4);
  for (let i = 0; i < draws.length; i += 1) {
    const d = draws[i]!;
    const base = i * 4;
    drawIndirectData[base] = 6; // vertexCount (2 triangles = 6 vertices per SDF disc quad)
    drawIndirectData[base + 1] = d.instanceCount;
    drawIndirectData[base + 2] = 0; // firstVertex
    drawIndirectData[base + 3] = d.firstInstance;
  }

  return {
    draws,
    drawIndirectData,
    visibleChunkCount: draws.length,
    culledByFrustum,
    culledByGeneMask,
    culledByVramBudget,
    totalVisibleTranscripts,
    totalDrawnInstances,
    totalGpuBytes,
    effectiveLodFraction:
      totalVisibleTranscripts > 0 ? totalDrawnInstances / totalVisibleTranscripts : 0,
    worldViewport,
  };
}

// ---------------------------------------------------------------------------
// Co-Expression Density Heatmap Aggregator
// ---------------------------------------------------------------------------

/**
 * Aggregate spatial RNA counts into a fast macro density grid for zoomed-out
 * whole-slide expression heatmaps and dual-gene co-expression colormaps.
 * Uses the Hilbert index AABBs and gene presence bitmasks to skip irrelevant chunks.
 */
export function buildGeneDensityGrid(
  index: SpatialTranscriptIndex,
  options: GeneDensityGridOptions,
): GeneDensityGridResult {
  const gridWidth = Math.floor(options.gridWidth);
  const gridHeight = Math.floor(options.gridHeight);
  if (!Number.isInteger(gridWidth) || !Number.isInteger(gridHeight) || gridWidth <= 0 || gridHeight <= 0) {
    throw new RangeError(`Density grid dimensions must be positive integers, got ${gridWidth}x${gridHeight}`);
  }

  const bounds = options.bounds ?? index.bounds;
  const logScale = options.logScale ?? true;
  const colorA = options.colorA ?? ([0.0, 0.83, 1.0] as const);
  const colorB = options.colorB ?? ([1.0, 0.22, 0.68] as const);
  const coColor = options.coColor ?? ([1.0, 0.96, 0.62] as const);

  const maskA = normalizeGeneSelectorToMask(options.geneA, index.geneCount);
  const hasB = options.geneB !== undefined && options.geneB !== null;
  const maskB = hasB ? normalizeGeneSelectorToMask(options.geneB!, index.geneCount) : null;

  const numBins = gridWidth * gridHeight;
  const countsA = new Uint32Array(numBins);
  const countsB = new Uint32Array(numBins);

  const spanX = bounds.maxX - bounds.minX;
  const spanY = bounds.maxY - bounds.minY;
  const scaleX = spanX > 0 ? gridWidth / spanX : 0;
  const scaleY = spanY > 0 ? gridHeight / spanY : 0;
  const bMinX = bounds.minX;
  const bMinY = bounds.minY;
  const bMaxX = bounds.maxX;
  const bMaxY = bounds.maxY;

  const f32 = new Float32Array(index.packedBuffer);
  const u32 = new Uint32Array(index.packedBuffer);
  const isCompact = index.layout === 'compact12';
  const wordsPerRecord = isCompact ? 3 : 4;
  const { chunkMinX, chunkMinY, chunkMaxX, chunkMaxY, chunkGeneBitmasks, bitmaskWords } = index;
  const checkWordsA = Math.min(bitmaskWords, maskA.length);
  const checkWordsB = maskB ? Math.min(bitmaskWords, maskB.length) : 0;

  let totalA = 0;
  let totalB = 0;

  for (let c = 0; c < index.chunks.length; c += 1) {
    if (
      chunkMaxX[c]! < bMinX ||
      chunkMinX[c]! > bMaxX ||
      chunkMaxY[c]! < bMinY ||
      chunkMinY[c]! > bMaxY
    ) {
      continue;
    }

    const bitBase = c * bitmaskWords;
    let hasChunkA = false;
    for (let w = 0; w < checkWordsA; w += 1) {
      if ((chunkGeneBitmasks[bitBase + w]! & maskA[w]!) !== 0) {
        hasChunkA = true;
        break;
      }
    }
    let hasChunkB = false;
    if (maskB) {
      for (let w = 0; w < checkWordsB; w += 1) {
        if ((chunkGeneBitmasks[bitBase + w]! & maskB[w]!) !== 0) {
          hasChunkB = true;
          break;
        }
      }
    }
    if (!hasChunkA && !hasChunkB) continue;

    const chunk = index.chunks[c]!;
    const endIdx = chunk.firstIndex + chunk.count;
    for (let idx = chunk.firstIndex; idx < endIdx; idx += 1) {
      const wOff = idx * wordsPerRecord;
      const g = isCompact ? (u32[wOff + 2]! & 0xffff) : u32[wOff + 2]!;
      const gw = g >>> 5;
      const gb = 1 << (g & 31);
      const matchA = hasChunkA && gw < maskA.length && (maskA[gw]! & gb) !== 0;
      const matchB = hasChunkB && maskB !== null && gw < maskB.length && (maskB[gw]! & gb) !== 0;
      if (!matchA && !matchB) continue;

      const px = f32[wOff]!;
      const py = f32[wOff + 1]!;
      if (px < bMinX || px > bMaxX || py < bMinY || py > bMaxY) continue;

      let bx = Math.floor((px - bMinX) * scaleX);
      let by = Math.floor((py - bMinY) * scaleY);
      if (bx < 0) bx = 0;
      else if (bx >= gridWidth) bx = gridWidth - 1;
      if (by < 0) by = 0;
      else if (by >= gridHeight) by = gridHeight - 1;

      const bin = by * gridWidth + bx;
      if (matchA) {
        countsA[bin] = countsA[bin]! + 1;
        totalA += 1;
      }
      if (matchB) {
        countsB[bin] = countsB[bin]! + 1;
        totalB += 1;
      }
    }
  }

  let maxCountA = 0;
  let maxCountB = 0;
  let occupiedBinsA = 0;
  let occupiedBinsB = 0;
  let colocalizedBins = 0;

  for (let i = 0; i < numBins; i += 1) {
    const a = countsA[i]!;
    const b = countsB[i]!;
    if (a > maxCountA) maxCountA = a;
    if (b > maxCountB) maxCountB = b;
    if (a > 0) occupiedBinsA += 1;
    if (b > 0) occupiedBinsB += 1;
    if (a > 0 && b > 0) colocalizedBins += 1;
  }

  const normalizedA = new Float32Array(numBins);
  const normalizedB = new Float32Array(numBins);
  const coexpression = new Float32Array(numBins);
  const rgba = new Uint8ClampedArray(numBins * 4);

  const denomA = maxCountA > 0 ? (logScale ? Math.log1p(maxCountA) : maxCountA) : 1;
  const denomB = maxCountB > 0 ? (logScale ? Math.log1p(maxCountB) : maxCountB) : 1;

  // Compute Pearson correlation across bins in dual-gene mode
  let pearsonR = 0;
  if (hasB && numBins > 1) {
    const meanA = totalA / numBins;
    const meanB = totalB / numBins;
    let cov = 0;
    let varA = 0;
    let varB = 0;
    for (let i = 0; i < numBins; i += 1) {
      const da = countsA[i]! - meanA;
      const db = countsB[i]! - meanB;
      cov += da * db;
      varA += da * da;
      varB += db * db;
    }
    const denom = Math.sqrt(varA * varB);
    pearsonR = denom > 0 ? cov / denom : 0;
  }

  for (let i = 0; i < numBins; i += 1) {
    const a = countsA[i]!;
    const b = countsB[i]!;
    const nA = a > 0 ? (logScale ? Math.log1p(a) : a) / denomA : 0;
    const nB = b > 0 ? (logScale ? Math.log1p(b) : b) / denomB : 0;
    const co = Math.sqrt(nA * nB);

    normalizedA[i] = nA;
    normalizedB[i] = nB;
    coexpression[i] = co;

    let r: number;
    let g: number;
    let bl: number;
    let alpha: number;

    if (!hasB) {
      // Single-gene density overlay
      const boost = 0.25 + 0.75 * nA;
      r = colorA[0] * boost;
      g = colorA[1] * boost;
      bl = colorA[2] * boost;
      alpha = nA;
    } else {
      // Dual-gene bivariate co-expression colormap
      const baseR = Math.min(1, colorA[0] * nA + colorB[0] * nB);
      const baseG = Math.min(1, colorA[1] * nA + colorB[1] * nB);
      const baseB = Math.min(1, colorA[2] * nA + colorB[2] * nB);
      const coWeight = Math.min(1, co * 0.85);
      r = baseR * (1 - coWeight) + coColor[0] * coWeight;
      g = baseG * (1 - coWeight) + coColor[1] * coWeight;
      bl = baseB * (1 - coWeight) + coColor[2] * coWeight;
      alpha = Math.max(nA, nB);
    }

    const p = i * 4;
    rgba[p] = Math.round(Math.min(1, Math.max(0, r)) * 255);
    rgba[p + 1] = Math.round(Math.min(1, Math.max(0, g)) * 255);
    rgba[p + 2] = Math.round(Math.min(1, Math.max(0, bl)) * 255);
    rgba[p + 3] = Math.round(Math.min(1, Math.max(0, alpha)) * 255);
  }

  return {
    gridWidth,
    gridHeight,
    bounds,
    countsA,
    countsB,
    normalizedA,
    normalizedB,
    coexpression,
    rgba,
    totalA,
    totalB,
    maxCountA,
    maxCountB,
    occupiedBinsA,
    occupiedBinsB,
    colocalizedBins,
    pearsonR,
  };
}

// ---------------------------------------------------------------------------
// Bounded-VRAM LRU Chunk Pool + WebGPU Instanced Transcript Renderer
// ---------------------------------------------------------------------------

export interface GpuResidentChunkEntry {
  readonly chunkId: number;
  readonly byteOffsetInPool: number;
  readonly byteLength: number;
  readonly firstInstanceInPool: number;
  readonly instanceCount: number;
  lastUsedFrame: number;
}

/**
 * Bounded-VRAM LRU chunk allocator mapping visible Hilbert chunks into a fixed-cap
 * GPU storage buffer (`maxGpuBytes`) so 50M+ transcript datasets stream cleanly without OOM.
 */
export class GpuTranscriptChunkPool {
  readonly maxGpuBytes: number;
  readonly strideBytes: number;
  private readonly resident = new Map<number, GpuResidentChunkEntry>();
  private usedBytes = 0;
  private frameCounter = 0;
  private _uploads = 0;
  private _evictions = 0;

  constructor(maxGpuBytes: number, strideBytes: number) {
    if (!Number.isFinite(maxGpuBytes) || maxGpuBytes < strideBytes) {
      throw new RangeError(`maxGpuBytes (${maxGpuBytes}) must be >= strideBytes (${strideBytes})`);
    }
    this.maxGpuBytes = Math.floor(maxGpuBytes);
    this.strideBytes = strideBytes;
  }

  get residentBytes(): number {
    return this.usedBytes;
  }

  get residentChunkCount(): number {
    return this.resident.size;
  }

  get uploads(): number {
    return this._uploads;
  }

  get evictions(): number {
    return this._evictions;
  }

  beginFrame(): number {
    this.frameCounter += 1;
    return this.frameCounter;
  }

  get(chunkId: number): GpuResidentChunkEntry | undefined {
    const entry = this.resident.get(chunkId);
    if (entry) {
      entry.lastUsedFrame = this.frameCounter;
    }
    return entry;
  }

  /**
   * Ensure a chunk (or its active LOD prefix) is resident within `maxGpuBytes`,
   * evicting least-recently-used chunks if needed.
   */
  ensureResident(
    chunkId: number,
    byteLength: number,
    onUpload?: (entry: GpuResidentChunkEntry) => void,
  ): GpuResidentChunkEntry | null {
    const alignedBytes = Math.floor(byteLength / this.strideBytes) * this.strideBytes;
    if (alignedBytes <= 0 || alignedBytes > this.maxGpuBytes) {
      return null;
    }

    const existing = this.resident.get(chunkId);
    if (existing && existing.byteLength >= alignedBytes) {
      existing.lastUsedFrame = this.frameCounter;
      return existing;
    }
    if (existing) {
      this.usedBytes -= existing.byteLength;
      this.resident.delete(chunkId);
    }

    while (this.usedBytes + alignedBytes > this.maxGpuBytes && this.resident.size > 0) {
      let oldestId = -1;
      let oldestFrame = Infinity;
      for (const [id, entry] of this.resident) {
        if (entry.lastUsedFrame < oldestFrame) {
          oldestFrame = entry.lastUsedFrame;
          oldestId = id;
        }
      }
      if (oldestId === -1) break;
      const evicted = this.resident.get(oldestId)!;
      this.usedBytes -= evicted.byteLength;
      this.resident.delete(oldestId);
      this._evictions += 1;
    }

    if (this.usedBytes + alignedBytes > this.maxGpuBytes) {
      return null;
    }

    const byteOffsetInPool = this.findFreeOffset(alignedBytes);
    if (byteOffsetInPool === -1) {
      // Compact pool offsets on fragmentation
      this.compact(onUpload);
    }
    const finalOffset = this.findFreeOffset(alignedBytes);
    if (finalOffset === -1) {
      return null;
    }

    const entry: GpuResidentChunkEntry = {
      chunkId,
      byteOffsetInPool: finalOffset,
      byteLength: alignedBytes,
      firstInstanceInPool: finalOffset / this.strideBytes,
      instanceCount: alignedBytes / this.strideBytes,
      lastUsedFrame: this.frameCounter,
    };
    this.resident.set(chunkId, entry);
    this.usedBytes += alignedBytes;
    this._uploads += 1;
    onUpload?.(entry);
    return entry;
  }

  clear(): void {
    this.resident.clear();
    this.usedBytes = 0;
  }

  private findFreeOffset(byteLength: number): number {
    if (this.resident.size === 0) return 0;
    const intervals = Array.from(this.resident.values()).sort(
      (a, b) => a.byteOffsetInPool - b.byteOffsetInPool,
    );
    let cursor = 0;
    for (let i = 0; i < intervals.length; i += 1) {
      const iv = intervals[i]!;
      if (iv.byteOffsetInPool - cursor >= byteLength) {
        return cursor;
      }
      cursor = iv.byteOffsetInPool + iv.byteLength;
    }
    return this.maxGpuBytes - cursor >= byteLength ? cursor : -1;
  }

  private compact(onUpload?: (entry: GpuResidentChunkEntry) => void): void {
    const entries = Array.from(this.resident.values()).sort(
      (a, b) => a.byteOffsetInPool - b.byteOffsetInPool,
    );
    this.resident.clear();
    let cursor = 0;
    for (let i = 0; i < entries.length; i += 1) {
      const old = entries[i]!;
      const moved: GpuResidentChunkEntry = {
        chunkId: old.chunkId,
        byteOffsetInPool: cursor,
        byteLength: old.byteLength,
        firstInstanceInPool: cursor / this.strideBytes,
        instanceCount: old.instanceCount,
        lastUsedFrame: old.lastUsedFrame,
      };
      this.resident.set(moved.chunkId, moved);
      cursor += moved.byteLength;
      if (moved.byteOffsetInPool !== old.byteOffsetInPool) {
        this._uploads += 1;
        onUpload?.(moved);
      }
    }
  }
}

export interface TranscriptRenderFrame extends TranscriptViewportQuery {
  readonly pointRadiusPx?: number;
  readonly aaFeatherPx?: number;
  readonly opacity?: number;
  readonly highlightBoost?: number;
  readonly dimmedAlpha?: number;
  readonly haloRadiusScale?: number;
  readonly clearColor?: readonly [number, number, number, number];
}

export interface TranscriptRendererOptions {
  readonly layout?: TranscriptBufferLayout;
  readonly maxGpuBytes?: number;
  readonly palette?: TranscriptPaletteName;
  /** Optional pre-existing WebGPU device for compositing alongside WSI morphology. */
  readonly device?: GPUDevice;
  readonly targetFormat?: GPUTextureFormat;
}

export interface TranscriptRendererHandle {
  readonly backend: 'webgpu' | 'software';
  readonly layout: TranscriptBufferLayout;
  readonly pool: GpuTranscriptChunkPool;
  setIndex(index: SpatialTranscriptIndex): void;
  setGeneLut(lut: Float32Array): void;
  setCellSelectionMask(mask: Uint32Array | null): void;
  render(frame: TranscriptRenderFrame): TranscriptSelectionResult;
  dispose(): void;
}

/**
 * Pack `TranscriptUniforms` (80 bytes = 20 lanes) matching `shaders/transcript-wgsl.ts`.
 */
export function packTranscriptUniforms(params: {
  camera: ViewportCamera;
  viewportWidth: number;
  viewportHeight: number;
  pointRadiusPx: number;
  aaFeatherPx: number;
  opacity: number;
  highlightBoost: number;
  dimmedAlpha: number;
  haloRadiusScale: number;
  hasSelectionMask: boolean;
  geneCount: number;
  cellMaskWords: number;
  layout: TranscriptBufferLayout;
  bounds: TranscriptBounds;
}): ArrayBuffer {
  const buf = new ArrayBuffer(TRANSCRIPT_UNIFORM_BYTES);
  const f32 = new Float32Array(buf);
  const u32 = new Uint32Array(buf);
  // vec4 camera
  f32[0] = params.camera.panX;
  f32[1] = params.camera.panY;
  f32[2] = params.camera.zoom;
  f32[3] = params.pointRadiusPx;
  // vec4 viewport
  f32[4] = params.viewportWidth;
  f32[5] = params.viewportHeight;
  f32[6] = params.aaFeatherPx;
  f32[7] = params.opacity;
  // vec4 highlight
  f32[8] = params.highlightBoost;
  f32[9] = params.dimmedAlpha;
  f32[10] = params.haloRadiusScale;
  f32[11] = params.hasSelectionMask ? 1.0 : 0.0;
  // vec4<u32> counts
  u32[12] = params.geneCount >>> 0;
  u32[13] = params.cellMaskWords >>> 0;
  u32[14] = params.layout === 'compact12' ? 0 : 1;
  u32[15] = 0;
  // vec4 bounds
  f32[16] = params.bounds.minX;
  f32[17] = params.bounds.minY;
  f32[18] = params.bounds.maxX;
  f32[19] = params.bounds.maxY;
  return buf;
}

function toGpuBytes(view: ArrayBufferView): Uint8Array<ArrayBuffer> {
  return new Uint8Array(view.buffer as ArrayBuffer, view.byteOffset, view.byteLength);
}

/**
 * Create a WebGPU instanced spatial transcript renderer (with graceful headless
 * software fallback when WebGPU is unavailable).
 */
export async function createTranscriptRenderer(
  canvas?: Surface | null,
  options: TranscriptRendererOptions = {},
): Promise<TranscriptRendererHandle> {
  const layout: TranscriptBufferLayout = options.layout ?? 'compact12';
  const strideBytes = layout === 'compact12' ? TRANSCRIPT_STRIDE_12 : TRANSCRIPT_STRIDE_16;
  const maxGpuBytes = Math.max(strideBytes, Math.floor(options.maxGpuBytes ?? 256 * 1024 * 1024));
  const palette: TranscriptPaletteName = options.palette ?? 'glasbey';
  const pool = new GpuTranscriptChunkPool(maxGpuBytes, strideBytes);

  let index: SpatialTranscriptIndex | null = null;
  let geneLut: Float32Array = buildGeneColorLut(1, { palette });
  let cellMask: Uint32Array = new Uint32Array(1);
  let hasSelectionMask = false;

  const gpu = globalThis.navigator?.gpu;
  let device: GPUDevice | null = options.device ?? null;
  let ownsDevice = false;
  let context: GPUCanvasContext | null = null;
  let format: GPUTextureFormat = options.targetFormat ?? 'bgra8unorm';

  if (canvas && (device || gpu)) {
    try {
      if (!device && gpu) {
        const adapter = await gpu.requestAdapter();
        if (adapter) {
          device = await adapter.requestDevice();
          ownsDevice = true;
          format = options.targetFormat ?? gpu.getPreferredCanvasFormat();
        }
      }
      if (device) {
        context = canvas.getContext('webgpu') as GPUCanvasContext | null;
        if (context) {
          context.configure({ device, format, alphaMode: 'premultiplied' });
        } else {
          if (ownsDevice) device.destroy();
          device = null;
        }
      }
    } catch {
      if (ownsDevice && device) device.destroy();
      device = null;
      context = null;
    }
  }

  // Headless software fallback (still performs full Hilbert culling, LOD, and VRAM pooling)
  if (!device || !context) {
    return {
      backend: 'software',
      layout,
      pool,
      setIndex(nextIndex: SpatialTranscriptIndex) {
        index = nextIndex;
        pool.clear();
        if (geneLut.length < Math.max(1, nextIndex.geneCount) * 4) {
          geneLut = buildGeneColorLut(Math.max(1, nextIndex.geneCount), { palette });
        }
      },
      setGeneLut(lut: Float32Array) {
        geneLut = lut;
      },
      setCellSelectionMask(mask: Uint32Array | null) {
        if (mask && mask.length > 0) {
          cellMask = mask;
          hasSelectionMask = true;
        } else {
          cellMask = new Uint32Array(1);
          hasSelectionMask = false;
        }
      },
      render(frame: TranscriptRenderFrame): TranscriptSelectionResult {
        if (!index) {
          return {
            draws: [],
            drawIndirectData: new Uint32Array(0),
            visibleChunkCount: 0,
            culledByFrustum: 0,
            culledByGeneMask: 0,
            culledByVramBudget: 0,
            totalVisibleTranscripts: 0,
            totalDrawnInstances: 0,
            totalGpuBytes: 0,
            effectiveLodFraction: 0,
            worldViewport: cameraToWorldBounds(
              frame.camera,
              frame.viewportWidth,
              frame.viewportHeight,
              frame.frustumPadWorld ?? 0,
            ),
          };
        }
        const selection = selectVisibleTranscriptChunks(index, {
          ...frame,
          maxGpuBytes: Math.min(frame.maxGpuBytes ?? maxGpuBytes, maxGpuBytes),
        });
        pool.beginFrame();
        for (const d of selection.draws) {
          pool.ensureResident(d.chunkId, d.byteLength);
        }
        return selection;
      },
      dispose() {
        pool.clear();
        index = null;
      },
    };
  }

  // Hardware WebGPU pipeline setup
  const shaderCode =
    layout === 'compact12' ? TRANSCRIPT_SHADER_COMPACT12_WGSL : TRANSCRIPT_SHADER_FULL16_WGSL;
  const shaderModule = device.createShaderModule({ code: shaderCode });

  const bindGroupLayout = device.createBindGroupLayout({
    entries: [
      {
        binding: 0,
        visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
        buffer: { type: 'uniform' },
      },
      {
        binding: 1,
        visibility: GPUShaderStage.VERTEX,
        buffer: { type: 'read-only-storage' },
      },
      {
        binding: 2,
        visibility: GPUShaderStage.VERTEX,
        buffer: { type: 'read-only-storage' },
      },
      {
        binding: 3,
        visibility: GPUShaderStage.VERTEX,
        buffer: { type: 'read-only-storage' },
      },
    ],
  });

  const pipeline = await device.createRenderPipelineAsync({
    layout: device.createPipelineLayout({ bindGroupLayouts: [bindGroupLayout] }),
    vertex: {
      module: shaderModule,
      entryPoint: 'vs_main',
    },
    fragment: {
      module: shaderModule,
      entryPoint: 'fs_main',
      targets: [
        {
          format,
          blend: {
            color: {
              srcFactor: 'src-alpha',
              dstFactor: 'one-minus-src-alpha',
              operation: 'add',
            },
            alpha: {
              srcFactor: 'one',
              dstFactor: 'one-minus-src-alpha',
              operation: 'add',
            },
          },
        },
      ],
    },
    primitive: {
      topology: 'triangle-list',
    },
  });

  const uniformBuffer = device.createBuffer({
    size: TRANSCRIPT_UNIFORM_BYTES,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });

  const transcriptPoolBuffer = device.createBuffer({
    size: Math.max(strideBytes, maxGpuBytes),
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });

  let geneLutBuffer = device.createBuffer({
    size: Math.max(16, geneLut.byteLength),
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  device.queue.writeBuffer(geneLutBuffer, 0, toGpuBytes(geneLut));

  let cellMaskBuffer = device.createBuffer({
    size: Math.max(4, cellMask.byteLength),
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  device.queue.writeBuffer(cellMaskBuffer, 0, toGpuBytes(cellMask));

  let bindGroup = device.createBindGroup({
    layout: bindGroupLayout,
    entries: [
      { binding: 0, resource: { buffer: uniformBuffer } },
      { binding: 1, resource: { buffer: transcriptPoolBuffer } },
      { binding: 2, resource: { buffer: geneLutBuffer } },
      { binding: 3, resource: { buffer: cellMaskBuffer } },
    ],
  });

  const rebuildBindGroup = () => {
    bindGroup = device!.createBindGroup({
      layout: bindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: uniformBuffer } },
        { binding: 1, resource: { buffer: transcriptPoolBuffer } },
        { binding: 2, resource: { buffer: geneLutBuffer } },
        { binding: 3, resource: { buffer: cellMaskBuffer } },
      ],
    });
  };

  const updateGeneLut = (lut: Float32Array) => {
    geneLut = lut;
    const requiredBytes = Math.max(16, lut.byteLength);
    if (requiredBytes > geneLutBuffer.size) {
      geneLutBuffer.destroy();
      geneLutBuffer = device!.createBuffer({
        size: requiredBytes,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      rebuildBindGroup();
    }
    device!.queue.writeBuffer(geneLutBuffer, 0, toGpuBytes(lut));
  };

  return {
    backend: 'webgpu',
    layout,
    pool,
    setIndex(nextIndex: SpatialTranscriptIndex) {
      if (nextIndex.layout !== layout) {
        throw new RangeError(
          `Index layout '${nextIndex.layout}' does not match renderer layout '${layout}'`,
        );
      }
      index = nextIndex;
      pool.clear();
      if (geneLut.length < Math.max(1, nextIndex.geneCount) * 4) {
        updateGeneLut(buildGeneColorLut(Math.max(1, nextIndex.geneCount), { palette }));
      }
    },
    setGeneLut(lut: Float32Array) {
      updateGeneLut(lut);
    },
    setCellSelectionMask(mask: Uint32Array | null) {
      if (mask && mask.length > 0) {
        cellMask = mask;
        hasSelectionMask = true;
      } else {
        cellMask = new Uint32Array(1);
        hasSelectionMask = false;
      }
      const requiredBytes = Math.max(4, cellMask.byteLength);
      if (requiredBytes > cellMaskBuffer.size) {
        cellMaskBuffer.destroy();
        cellMaskBuffer = device!.createBuffer({
          size: requiredBytes,
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        });
        rebuildBindGroup();
      }
      device!.queue.writeBuffer(cellMaskBuffer, 0, toGpuBytes(cellMask));
    },
    render(frame: TranscriptRenderFrame): TranscriptSelectionResult {
      const selection = index
        ? selectVisibleTranscriptChunks(index, {
            ...frame,
            maxGpuBytes: Math.min(frame.maxGpuBytes ?? maxGpuBytes, maxGpuBytes),
          })
        : {
            draws: [],
            drawIndirectData: new Uint32Array(0),
            visibleChunkCount: 0,
            culledByFrustum: 0,
            culledByGeneMask: 0,
            culledByVramBudget: 0,
            totalVisibleTranscripts: 0,
            totalDrawnInstances: 0,
            totalGpuBytes: 0,
            effectiveLodFraction: 0,
            worldViewport: cameraToWorldBounds(
              frame.camera,
              frame.viewportWidth,
              frame.viewportHeight,
              frame.frustumPadWorld ?? 0,
            ),
          };

      const uniforms = packTranscriptUniforms({
        camera: frame.camera,
        viewportWidth: frame.viewportWidth,
        viewportHeight: frame.viewportHeight,
        pointRadiusPx: frame.pointRadiusPx ?? 2.25,
        aaFeatherPx: frame.aaFeatherPx ?? 0.75,
        opacity: frame.opacity ?? 0.92,
        highlightBoost: frame.highlightBoost ?? 1.35,
        dimmedAlpha: frame.dimmedAlpha ?? 0.16,
        haloRadiusScale: frame.haloRadiusScale ?? 1.45,
        hasSelectionMask,
        geneCount: Math.max(1, index?.geneCount ?? geneLut.length / 4),
        cellMaskWords: cellMask.length,
        layout,
        bounds: index?.bounds ?? selection.worldViewport,
      });
      device!.queue.writeBuffer(uniformBuffer, 0, uniforms);

      // Stream any missing visible chunks into the bounded VRAM pool
      pool.beginFrame();
      const poolDraws: Array<{ firstInstance: number; instanceCount: number }> = [];
      if (index) {
        for (let i = 0; i < selection.draws.length; i += 1) {
          const d = selection.draws[i]!;
          const entry = pool.ensureResident(d.chunkId, d.byteLength, (allocated) => {
            const slice = index!.getChunkLodSlice(allocated.chunkId, allocated.instanceCount);
            device!.queue.writeBuffer(
              transcriptPoolBuffer,
              allocated.byteOffsetInPool,
              toGpuBytes(slice),
            );
          });
          if (entry) {
            poolDraws.push({
              firstInstance: entry.firstInstanceInPool,
              instanceCount: Math.min(d.instanceCount, entry.instanceCount),
            });
          }
        }
      }

      const clear = frame.clearColor ?? ([0, 0, 0, 0] as const);
      const encoder = device!.createCommandEncoder();
      const pass = encoder.beginRenderPass({
        colorAttachments: [
          {
            view: context!.getCurrentTexture().createView(),
            loadOp: 'clear',
            clearValue: { r: clear[0], g: clear[1], b: clear[2], a: clear[3] },
            storeOp: 'store',
          },
        ],
      });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      for (let i = 0; i < poolDraws.length; i += 1) {
        const pd = poolDraws[i]!;
        if (pd.instanceCount > 0) {
          pass.draw(6, pd.instanceCount, 0, pd.firstInstance);
        }
      }
      pass.end();
      device!.queue.submit([encoder.finish()]);

      return selection;
    },
    dispose() {
      pool.clear();
      uniformBuffer.destroy();
      transcriptPoolBuffer.destroy();
      geneLutBuffer.destroy();
      cellMaskBuffer.destroy();
      if (ownsDevice) {
        device!.destroy();
      }
      index = null;
    },
  };
}

export { TRANSCRIPT_UNIFORM_FLOATS };
