/// <reference types="@webgpu/types" />
/**
 * Track 3B-2: Bricked 64^3 Multi-Resolution 3D Octree GPU Brick Cache
 * + Arbitrary Oblique Multi-Planar Reformatting (MPR) Slicer.
 *
 * Designed so 20–50+ GB light-sheet / Imaris (.ims) / OME-Zarr multi-channel 3D
 * volumes (native `u16` and `f32`) stream cleanly within a bounded VRAM budget
 * (e.g. 256 MiB on an 18 GB laptop) via:
 *  - `Octree3dBrickCache`: O(1) LRU physical 3D atlas slot allocator with empty-space
 *    skipping (0 VRAM cost for empty bricks) and coarse-to-fine octree parent fallback.
 *  - `selectVisibleBricks`: screen-space LOD selector with frustum culling, clip-box
 *    culling, empty-brick skipping, and priority-budgeted octree refinement.
 *  - `buildOctreeIndirectionTexture`: 3D `rgba16uint` virtual-to-physical indirection
 *    table mapping `(bx, by, bz, channel)` -> `(slotX, slotY, slotZ, flags + lodDelta)`.
 *  - `ObliqueMprPlane` & `sampleObliqueSliceCpu`: arbitrary quaternion / normal+origin
 *    oblique slice & thick-slab (`slice`, `mip`, `minip`, `mean`) sampler respecting
 *    anisotropic physical voxel dimensions (`voxelUm: [dx, dy, dz]`).
 */

import {
  INDIRECTION_FLAG_EMPTY,
  INDIRECTION_FLAG_FALLBACK,
  INDIRECTION_FLAG_RESIDENT,
  INDIRECTION_LOD_SHIFT,
  OCTREE3D_MAX_CHANNELS,
  OCTREE3D_OBLIQUE_MPR_UNIFORM_FLOATS,
  OCTREE3D_RAYMARCH_UNIFORM_FLOATS,
  type OctreeBrickDtype,
} from './shaders/octree3d-wgsl.js';
import {
  computeVolume3dCamera,
  type Volume3dCameraBasis,
  type Volume3dFrameSpec,
  type Volume3dRenderMode,
} from './volume3d-webgpu.js';

export type { OctreeBrickDtype } from './shaders/octree3d-wgsl.js';

export type BrickVoxelArray = Uint16Array | Float32Array;
export type Vec3 = readonly [number, number, number];
export type Quat4 = readonly [number, number, number, number];

export const DEFAULT_BRICK_SIZE = 64;
export const DEFAULT_MAX_VRAM_BYTES = 256 * 1024 * 1024; // 256 MiB
export const DEFAULT_MAX_TEXTURE_DIM_3D = 2048;

/** Unique address of a virtual brick in the multi-resolution 3D octree. */
export interface BrickKey {
  /** Pyramid level: 0 is full resolution; higher levels are progressively coarser. */
  readonly level: number;
  /** 0-based channel index. */
  readonly channel: number;
  /** Virtual brick index along X (`0 <= bx < brickGrid[0]`). */
  readonly bx: number;
  /** Virtual brick index along Y (`0 <= by < brickGrid[1]`). */
  readonly by: number;
  /** Virtual brick index along Z (`0 <= bz < brickGrid[2]`). */
  readonly bz: number;
}

/** Specification of a single resolution level in the 3D octree pyramid. */
export interface OctreeLevelSpec {
  readonly level: number;
  /** Voxel dimensions `[vx, vy, nz]` at this level. */
  readonly dims: Vec3;
  /** Brick grid dimensions `[gridX, gridY, gridZ] = ceil(dims / brickSize)`. */
  readonly brickGrid: Vec3;
  /** Integer downsample scale factor relative to level 0 along `[x, y, z]`. */
  readonly scaleFactor: Vec3;
  /** Physical voxel size in micrometers `[dx, dy, dz]` at this level. */
  readonly voxelUm: Vec3;
  /** Physical brick edge length in voxels (typically 64). */
  readonly brickSize: number;
}

/** Overflow-safe size & brick-grid statistics for massive multi-channel 3D volumes. */
export interface VirtualVolumeStats {
  readonly dims: Vec3;
  readonly channels: number;
  readonly dtype: OctreeBrickDtype;
  readonly bytesPerVoxel: number;
  readonly brickSize: number;
  readonly brickGrid: Vec3;
  readonly bricksPerChannel: number;
  readonly totalBricksAllChannels: number;
  readonly totalVoxelsPerChannel: bigint;
  readonly totalVoxelsAllChannels: bigint;
  readonly totalBytes: bigint;
  readonly totalGiB: number;
  readonly totalGB: number;
  readonly bytesPerBrick: number;
}

/** Per-brick intensity summary used for empty-space skipping and window culling. */
export interface BrickMetadata {
  readonly key: BrickKey;
  readonly minVal: number;
  readonly maxVal: number;
  readonly isEmpty: boolean;
  readonly nonZeroCount: number;
}

/** Physical 3D slot coordinate inside the bounded-VRAM GPU brick atlas. */
export interface AtlasSlotCoord {
  readonly slotIndex: number;
  readonly slotX: number;
  readonly slotY: number;
  readonly slotZ: number;
}

/** Resident physical brick tracked in the LRU cache. */
export interface ResidentBrickEntry {
  readonly key: BrickKey;
  readonly keyId: string;
  readonly slot: AtlasSlotCoord;
  readonly metadata: BrickMetadata;
  readonly pinned: boolean;
  readonly lastAccessTick: number;
  readonly data?: BrickVoxelArray;
}

export interface BrickCacheInsertResult {
  readonly status: 'inserted' | 'updated' | 'empty_skipped';
  readonly metadata: BrickMetadata;
  readonly slot: AtlasSlotCoord | null;
  readonly evictedKey: BrickKey | null;
}

export type BrickResolutionResult =
  | {
      readonly status: 'resident';
      readonly entry: ResidentBrickEntry;
      readonly lodDelta: 0;
    }
  | {
      readonly status: 'fallback';
      readonly entry: ResidentBrickEntry;
      readonly lodDelta: number;
    }
  | {
      readonly status: 'empty';
      readonly metadata: BrickMetadata;
    }
  | {
      readonly status: 'missing';
    };

export interface AtlasGridLayout {
  readonly gridBricks: Vec3;
  readonly dimsVoxels: Vec3;
  readonly capacitySlots: number;
  readonly bytesPerBrick: number;
  readonly allocatedVramBytes: number;
}

export interface Octree3dBrickCacheConfig {
  /** Brick edge length in voxels (default 64). */
  readonly brickSize?: number;
  /** Native scalar voxel format (`'u16'` -> `r16uint`, `'f32'` -> `r32float`). */
  readonly dtype: OctreeBrickDtype;
  /** Strict upper bound on atlas VRAM in bytes (default 256 MiB). */
  readonly maxVramBytes?: number;
  /** Maximum 3D texture extent per axis supported by GPU (default 2048). */
  readonly maxTextureDimension3D?: number;
  /** Voxels with `maxVal <= emptyThreshold` are marked empty and consume 0 atlas slots (default 0). */
  readonly emptyThreshold?: number;
  /** If true (default), empty bricks are tracked in metadata only and never occupy a physical atlas slot. */
  readonly skipEmptyBricks?: boolean;
  /** Retain typed-array copies of resident bricks in CPU memory for software / oblique MPR sampling (default false). */
  readonly keepCpuMirror?: boolean;
  /** Optional WebGPU device for immediate 3D atlas texture creation and `writeTexture` uploads. */
  readonly device?: GPUDevice;
}

export interface Octree3dBrickCacheStats {
  readonly dtype: OctreeBrickDtype;
  readonly brickSize: number;
  readonly bytesPerBrick: number;
  readonly capacitySlots: number;
  readonly residentCount: number;
  readonly pinnedCount: number;
  readonly knownEmptyCount: number;
  readonly usedVramBytes: number;
  readonly allocatedAtlasVramBytes: number;
  readonly maxVramBytes: number;
  readonly atlasGridBricks: Vec3;
  readonly atlasDimsVoxels: Vec3;
  readonly hits: number;
  readonly misses: number;
  readonly evictions: number;
  readonly emptySkipped: number;
}

export interface Octree3dChannelTransferConfig {
  readonly channel: number;
  readonly visible?: boolean;
  readonly windowMin: number;
  readonly windowMax: number;
  readonly gamma?: number;
  readonly opacity?: number;
  readonly invert?: boolean;
  /** Direct linear RGB tint `[r, g, b]` in `[0, 1]`, used when `lutRow` is omitted or `< 0`. */
  readonly color?: Vec3;
  /** Row index inside `lutTex` (`>= 0`), or `< 0` to use `color`. */
  readonly lutRow?: number;
  readonly emptyThreshold?: number;
}

export interface BrickSelectionOptions {
  /** Channels to include (default `[0]`). */
  readonly channels?: readonly number[];
  /** Target projected pixel footprint per voxel before refining to a finer level (default 1.0). */
  readonly targetPixelsPerVoxel?: number;
  /** Known brick metadata keyed by `serializeBrickKey(key)` for empty-space skipping. */
  readonly metadata?: ReadonlyMap<string, BrickMetadata>;
  /** Optional per-channel display window minimum for transfer-function empty-space skipping. */
  readonly windowMinByChannel?: Readonly<Record<number, number>>;
  /** Normalized volume clip minimum `[0..1]^3` (default `[0, 0, 0]`). */
  readonly clipMin?: Vec3;
  /** Normalized volume clip maximum `[0..1]^3` (default `[1, 1, 1]`). */
  readonly clipMax?: Vec3;
  /** Minimum (finest) level allowed for selection (default `0`). */
  readonly minLevel?: number;
}

export interface SelectedBrick {
  readonly key: BrickKey;
  readonly projectedVoxelPx: number;
  readonly distanceToCamera: number;
  readonly priority: number;
  readonly worldMin: Vec3;
  readonly worldMax: Vec3;
  readonly parentKey: BrickKey | null;
}

export interface BrickSelectionResult {
  readonly bricks: readonly SelectedBrick[];
  readonly fallbackAncestors: readonly BrickKey[];
  readonly stats: {
    readonly frustumCulled: number;
    readonly clipCulled: number;
    readonly emptySkipped: number;
    readonly refinedNodes: number;
    readonly budgetLimited: boolean;
  };
}

export interface IndirectionEntry {
  readonly slotX: number;
  readonly slotY: number;
  readonly slotZ: number;
  readonly resident: boolean;
  readonly isEmpty: boolean;
  readonly isFallback: boolean;
  readonly lodDelta: number;
  readonly lodScale: number;
}

export interface OctreeIndirectionTable {
  readonly baseLevel: number;
  readonly brickGrid: Vec3;
  readonly channels: readonly number[];
  /** Packed `rgba16uint` texel dimensions `[gridX, gridY, gridZ * channels.length]`. */
  readonly textureDims: Vec3;
  /** Raw `rgba16uint` buffer (`4 * gridX * gridY * gridZ * channels.length` entries). */
  readonly data: Uint16Array;
  readonly stats: {
    readonly residentExact: number;
    readonly residentFallback: number;
    readonly empty: number;
    readonly missing: number;
  };
  /** Created WebGPU `rgba16uint` 3D texture when `device` was provided. */
  readonly texture?: GPUTexture;
}

export type ObliqueSlabMode = 'slice' | 'mip' | 'minip' | 'mean';
export type ObliqueInterpolation = 'trilinear' | 'nearest';
export type CanonicalMprOrientation = 'axial' | 'coronal' | 'sagittal';

export interface ObliqueMprPlaneConfig {
  /** Center of the oblique plane in physical micrometers `[ox, oy, oz]`. */
  readonly originUm: Vec3;
  /** Unit quaternion `[x, y, z, w]` orienting `(axisU, axisV, normal)` from `(X, Y, Z)`. */
  readonly quaternion?: Quat4;
  /** Plane normal `[nx, ny, nz]` (used if `quaternion` is not supplied). */
  readonly normal?: Vec3;
  /** Optional up-axis hint when constructing from `normal`. */
  readonly upHint?: Vec3;
  /** Anisotropic physical voxel dimensions in micrometers `[dx, dy, dz]`. */
  readonly voxelUm: Vec3;
  /** Isotropic output pixel spacing in micrometers on the oblique plane. */
  readonly pixelSpacingUm: number;
  /** Slab thickness in micrometers along `normal` (`0` = infinitesimally thin slice). */
  readonly slabThicknessUm?: number;
  /** Explicit number of samples across the slab (auto-derived if omitted). */
  readonly slabSteps?: number;
  /** Projection mode across thick slab (`'slice' | 'mip' | 'minip' | 'mean'`). */
  readonly slabMode?: ObliqueSlabMode;
  /** Sampling filter (`'trilinear' | 'nearest'`, default `'trilinear'`). */
  readonly interpolation?: ObliqueInterpolation;
  /** Value returned when all slab samples lie outside volume bounds (default `0`). */
  readonly outsideValue?: number;
}

export type ObliqueSliceVolumeSource =
  | {
      readonly kind: 'dense';
      readonly dims: Vec3;
      readonly data: BrickVoxelArray;
    }
  | {
      readonly kind: 'octree';
      readonly cache: Octree3dBrickCache;
      readonly levels: readonly OctreeLevelSpec[];
      readonly channel?: number;
      readonly baseLevel?: number;
    }
  | {
      readonly kind: 'callback';
      readonly dims: Vec3;
      readonly sampleVoxel: (ix: number, iy: number, iz: number) => number;
    };

export interface ObliqueSliceResult {
  readonly width: number;
  readonly height: number;
  /** Deterministic Float32 output buffer (`width * height`, row-major). */
  readonly data: Float32Array;
  /** Per-pixel mask (`1` if at least one slab sample hit volume bounds, `0` otherwise). */
  readonly insideMask: Uint8Array;
  readonly minVal: number;
  readonly maxVal: number;
}

// ---------------------------------------------------------------------------
// Key & Octree Pyramid Math (Overflow-Safe for 50+ GB Volumes)
// ---------------------------------------------------------------------------

export function serializeBrickKey(key: BrickKey): string {
  return `${key.level}:${key.channel}:${key.bx},${key.by},${key.bz}`;
}

export function parseBrickKey(id: string): BrickKey {
  const parts = id.split(':');
  if (parts.length !== 3) {
    throw new Error(`Invalid BrickKey string: "${id}"`);
  }
  const level = Number(parts[0]);
  const channel = Number(parts[1]);
  const coords = parts[2]!.split(',').map(Number);
  if (
    coords.length !== 3 ||
    !Number.isInteger(level) ||
    !Number.isInteger(channel) ||
    !coords.every((n) => Number.isInteger(n))
  ) {
    throw new Error(`Invalid BrickKey string: "${id}"`);
  }
  return { level, channel, bx: coords[0]!, by: coords[1]!, bz: coords[2]! };
}

/**
 * Compute the parent brick key one level coarser in the octree pyramid.
 * When `levels` is provided, honors anisotropic level scale factors; otherwise uses factor 2.
 */
export function getParentBrickKey(
  key: BrickKey,
  levels?: readonly OctreeLevelSpec[],
): BrickKey | null {
  if (levels) {
    const cur = levels.find((l) => l.level === key.level);
    const parent = levels.find((l) => l.level === key.level + 1);
    if (!cur || !parent) return null;
    const rx = Math.max(1, Math.round(parent.scaleFactor[0] / cur.scaleFactor[0]));
    const ry = Math.max(1, Math.round(parent.scaleFactor[1] / cur.scaleFactor[1]));
    const rz = Math.max(1, Math.round(parent.scaleFactor[2] / cur.scaleFactor[2]));
    return {
      level: parent.level,
      channel: key.channel,
      bx: Math.floor(key.bx / rx),
      by: Math.floor(key.by / ry),
      bz: Math.floor(key.bz / rz),
    };
  }
  return {
    level: key.level + 1,
    channel: key.channel,
    bx: Math.floor(key.bx / 2),
    by: Math.floor(key.by / 2),
    bz: Math.floor(key.bz / 2),
  };
}

/**
 * Enumerate the valid child bricks one level finer (`level - 1`) bounded by `childSpec.brickGrid`.
 */
export function getChildBrickKeys(
  key: BrickKey,
  parentSpec: OctreeLevelSpec,
  childSpec: OctreeLevelSpec,
): BrickKey[] {
  if (childSpec.level !== parentSpec.level - 1) {
    throw new RangeError(`Expected childSpec.level=${parentSpec.level - 1}, got ${childSpec.level}`);
  }
  const rx = Math.max(1, Math.round(parentSpec.scaleFactor[0] / childSpec.scaleFactor[0]));
  const ry = Math.max(1, Math.round(parentSpec.scaleFactor[1] / childSpec.scaleFactor[1]));
  const rz = Math.max(1, Math.round(parentSpec.scaleFactor[2] / childSpec.scaleFactor[2]));

  const x0 = key.bx * rx;
  const y0 = key.by * ry;
  const z0 = key.bz * rz;
  const x1 = Math.min(childSpec.brickGrid[0], x0 + rx);
  const y1 = Math.min(childSpec.brickGrid[1], y0 + ry);
  const z1 = Math.min(childSpec.brickGrid[2], z0 + rz);

  const children: BrickKey[] = [];
  for (let bz = z0; bz < z1; bz += 1) {
    for (let by = y0; by < y1; by += 1) {
      for (let bx = x0; bx < x1; bx += 1) {
        children.push({ level: childSpec.level, channel: key.channel, bx, by, bz });
      }
    }
  }
  return children;
}

/**
 * Compute overflow-safe BigInt voxel and byte counts for massive 3D volumes
 * (e.g. 2048x2048x2048 x 3ch u16 = 51.5 GB) without 32-bit integer overflow.
 */
export function computeVirtualVolumeStats(
  dims: Vec3,
  channels: number,
  dtype: OctreeBrickDtype,
  brickSize = DEFAULT_BRICK_SIZE,
): VirtualVolumeStats {
  const [vx, vy, nz] = dims;
  if (
    !Number.isSafeInteger(vx) ||
    vx <= 0 ||
    !Number.isSafeInteger(vy) ||
    vy <= 0 ||
    !Number.isSafeInteger(nz) ||
    nz <= 0 ||
    !Number.isSafeInteger(channels) ||
    channels <= 0 ||
    !Number.isSafeInteger(brickSize) ||
    brickSize <= 0
  ) {
    throw new RangeError(
      `Invalid virtual volume dimensions (${vx}x${vy}x${nz}, ch=${channels}, brick=${brickSize})`,
    );
  }
  const bytesPerVoxel = dtype === 'u16' ? 2 : 4;
  const gx = Math.ceil(vx / brickSize);
  const gy = Math.ceil(vy / brickSize);
  const gz = Math.ceil(nz / brickSize);
  const bricksPerChannel = gx * gy * gz;
  const totalBricksAllChannels = bricksPerChannel * channels;

  const totalVoxelsPerChannel = BigInt(vx) * BigInt(vy) * BigInt(nz);
  const totalVoxelsAllChannels = totalVoxelsPerChannel * BigInt(channels);
  const totalBytes = totalVoxelsAllChannels * BigInt(bytesPerVoxel);
  const totalBytesNum = Number(totalBytes);

  return {
    dims: [vx, vy, nz],
    channels,
    dtype,
    bytesPerVoxel,
    brickSize,
    brickGrid: [gx, gy, gz],
    bricksPerChannel,
    totalBricksAllChannels,
    totalVoxelsPerChannel,
    totalVoxelsAllChannels,
    totalBytes,
    totalGiB: totalBytesNum / (1024 * 1024 * 1024),
    totalGB: totalBytesNum / 1e9,
    bytesPerBrick: brickSize * brickSize * brickSize * bytesPerVoxel,
  };
}

/**
 * Build a multi-resolution 3D octree level pyramid from full-resolution volume dimensions.
 */
export function buildOctreeLevelSpecs(options: {
  readonly dims: Vec3;
  readonly voxelUm?: Vec3;
  readonly brickSize?: number;
  readonly maxLevels?: number;
  /** When true, only downsample Z once `voxelUmZ <= max(voxelUmX, voxelUmY) * 1.5`. */
  readonly anisotropicZ?: boolean;
}): OctreeLevelSpec[] {
  const [vx0, vy0, nz0] = options.dims;
  const brickSize = options.brickSize ?? DEFAULT_BRICK_SIZE;
  const voxelUm0: Vec3 = options.voxelUm ?? [1, 1, 1];
  if (
    !Number.isSafeInteger(vx0) ||
    vx0 <= 0 ||
    !Number.isSafeInteger(vy0) ||
    vy0 <= 0 ||
    !Number.isSafeInteger(nz0) ||
    nz0 <= 0 ||
    !Number.isSafeInteger(brickSize) ||
    brickSize <= 0
  ) {
    throw new RangeError(`Invalid octree pyramid parameters (${vx0}x${vy0}x${nz0}, brick=${brickSize})`);
  }
  if (voxelUm0[0] <= 0 || voxelUm0[1] <= 0 || voxelUm0[2] <= 0) {
    throw new RangeError(`voxelUm must be strictly positive, got [${voxelUm0.join(', ')}]`);
  }

  const levels: OctreeLevelSpec[] = [];
  let vx = vx0;
  let vy = vy0;
  let nz = nz0;
  let sx = 1;
  let sy = 1;
  let sz = 1;
  const maxLevels = Math.max(1, options.maxLevels ?? 16);

  for (let level = 0; level < maxLevels; level += 1) {
    const gx = Math.ceil(vx / brickSize);
    const gy = Math.ceil(vy / brickSize);
    const gz = Math.ceil(nz / brickSize);
    levels.push({
      level,
      dims: [vx, vy, nz],
      brickGrid: [gx, gy, gz],
      scaleFactor: [sx, sy, sz],
      voxelUm: [voxelUm0[0] * sx, voxelUm0[1] * sy, voxelUm0[2] * sz],
      brickSize,
    });
    if (gx === 1 && gy === 1 && gz === 1) break;

    const nextVx = Math.max(1, Math.ceil(vx / 2));
    const nextVy = Math.max(1, Math.ceil(vy / 2));
    const nextSx = sx * 2;
    const nextSy = sy * 2;

    const downsampleZ =
      !options.anisotropicZ || voxelUm0[2] * sz <= Math.max(voxelUm0[0] * sx, voxelUm0[1] * sy) * 1.5;
    const nextNz = downsampleZ ? Math.max(1, Math.ceil(nz / 2)) : nz;
    const nextSz = downsampleZ ? sz * 2 : sz;

    if (nextVx === vx && nextVy === vy && nextNz === nz) break;
    vx = nextVx;
    vy = nextVy;
    nz = nextNz;
    sx = nextSx;
    sy = nextSy;
    sz = nextSz;
  }

  return levels;
}

/**
 * Compute per-brick `minVal`, `maxVal`, `isEmpty`, and `nonZeroCount` in a single pass.
 */
export function computeBrickMetadata(
  key: BrickKey,
  data: BrickVoxelArray,
  emptyThreshold = 0,
): BrickMetadata {
  let minVal = Infinity;
  let maxVal = -Infinity;
  let nonZeroCount = 0;
  for (let i = 0; i < data.length; i += 1) {
    const v = data[i]!;
    if (!Number.isFinite(v)) continue;
    if (v < minVal) minVal = v;
    if (v > maxVal) maxVal = v;
    if (v > emptyThreshold) nonZeroCount += 1;
  }
  if (minVal === Infinity) {
    return { key, minVal: 0, maxVal: 0, isEmpty: true, nonZeroCount: 0 };
  }
  return {
    key,
    minVal,
    maxVal,
    isEmpty: maxVal <= emptyThreshold,
    nonZeroCount,
  };
}

/**
 * Dynamic empty-space predicate combining brick metadata with the active channel display window.
 */
export function isBrickEmptyForWindow(
  meta: BrickMetadata,
  windowMin?: number,
  emptyThreshold = 0,
): boolean {
  if (meta.isEmpty) return true;
  if (meta.maxVal <= emptyThreshold) return true;
  if (windowMin !== undefined && Number.isFinite(windowMin) && meta.maxVal <= windowMin) {
    return true;
  }
  return false;
}

// ---------------------------------------------------------------------------
// Bounded-VRAM 3D Atlas Layout & LRU Brick Cache
// ---------------------------------------------------------------------------

/**
 * Compute a compact 3D atlas grid `[slotsX, slotsY, slotsZ]` whose physical 3D texture
 * strictly fits within both `maxVramBytes` and WebGPU `maxTextureDimension3D`.
 */
export function computeAtlasGridLayout(
  maxVramBytes: number,
  brickSize: number,
  dtype: OctreeBrickDtype,
  maxTextureDimension3D = DEFAULT_MAX_TEXTURE_DIM_3D,
): AtlasGridLayout {
  if (!Number.isFinite(maxVramBytes) || maxVramBytes <= 0) {
    throw new RangeError(`maxVramBytes must be positive, got ${maxVramBytes}`);
  }
  if (!Number.isSafeInteger(brickSize) || brickSize <= 0) {
    throw new RangeError(`brickSize must be a positive integer, got ${brickSize}`);
  }
  const bytesPerVoxel = dtype === 'u16' ? 2 : 4;
  const bytesPerBrick = brickSize * brickSize * brickSize * bytesPerVoxel;
  const maxSlotsByVram = Math.floor(maxVramBytes / bytesPerBrick);
  if (maxSlotsByVram < 1) {
    throw new RangeError(
      `VRAM cap (${maxVramBytes} B) is smaller than a single ${brickSize}^3 ${dtype} brick (${bytesPerBrick} B)`,
    );
  }
  const maxPerAxis = Math.floor(maxTextureDimension3D / brickSize);
  if (maxPerAxis < 1) {
    throw new RangeError(
      `brickSize (${brickSize}) exceeds maxTextureDimension3D (${maxTextureDimension3D})`,
    );
  }
  const targetSlots = Math.min(maxSlotsByVram, maxPerAxis * maxPerAxis * maxPerAxis);

  let bestX = 1;
  let bestY = 1;
  let bestZ = 1;
  let bestCount = 1;
  let bestSurface = Infinity;

  const maxZ = Math.min(maxPerAxis, Math.ceil(Math.cbrt(targetSlots)) + 1);
  for (let sz = 1; sz <= maxZ; sz += 1) {
    const remAfterZ = Math.floor(targetSlots / sz);
    const maxY = Math.min(maxPerAxis, Math.ceil(Math.sqrt(remAfterZ)) + 1);
    for (let sy = sz; sy <= maxY; sy += 1) {
      const sx = Math.min(maxPerAxis, Math.floor(targetSlots / (sz * sy)));
      if (sx < 1) continue;
      const count = sx * sy * sz;
      if (count > targetSlots) continue;
      const surface = sx * sy + sy * sz + sz * sx;
      if (count > bestCount || (count === bestCount && surface < bestSurface)) {
        bestCount = count;
        bestSurface = surface;
        const sorted = [sx, sy, sz].sort((a, b) => b - a);
        bestX = sorted[0]!;
        bestY = sorted[1]!;
        bestZ = sorted[2]!;
      }
    }
  }

  return {
    gridBricks: [bestX, bestY, bestZ],
    dimsVoxels: [bestX * brickSize, bestY * brickSize, bestZ * brickSize],
    capacitySlots: bestCount,
    bytesPerBrick,
    allocatedVramBytes: bestCount * bytesPerBrick,
  };
}

function writeSubTexture3dAligned(
  device: GPUDevice,
  texture: GPUTexture,
  origin: readonly [number, number, number],
  data: Uint8Array,
  vx: number,
  vy: number,
  nz: number,
  bytesPerPixel: number,
): void {
  const unalignedRow = vx * bytesPerPixel;
  const alignedRow = Math.ceil(unalignedRow / 256) * 256;
  if (alignedRow === unalignedRow) {
    device.queue.writeTexture(
      { texture, origin: [origin[0], origin[1], origin[2]] },
      data.buffer as ArrayBuffer,
      { offset: data.byteOffset, bytesPerRow: alignedRow, rowsPerImage: vy },
      [vx, vy, nz],
    );
    return;
  }
  const padded = new Uint8Array(alignedRow * vy * nz);
  for (let z = 0; z < nz; z += 1) {
    for (let y = 0; y < vy; y += 1) {
      const srcOff = (z * vy + y) * unalignedRow;
      const dstOff = (z * vy + y) * alignedRow;
      padded.set(data.subarray(srcOff, srcOff + unalignedRow), dstOff);
    }
  }
  device.queue.writeTexture(
    { texture, origin: [origin[0], origin[1], origin[2]] },
    padded,
    { bytesPerRow: alignedRow, rowsPerImage: vy },
    [vx, vy, nz],
  );
}

/**
 * Bounded-VRAM LRU 3D physical brick cache (`64x64x64` default) supporting native
 * `u16` (`r16uint`) and `f32` (`r32float`) volumes, empty-space metadata skipping,
 * pinned coarse ancestors, and optional WebGPU 3D atlas texture synchronization.
 */
export class Octree3dBrickCache {
  readonly brickSize: number;
  readonly dtype: OctreeBrickDtype;
  readonly bytesPerVoxel: number;
  readonly bytesPerBrick: number;
  readonly maxVramBytes: number;
  readonly emptyThreshold: number;
  readonly skipEmptyBricks: boolean;
  readonly keepCpuMirror: boolean;
  readonly layout: AtlasGridLayout;

  private readonly resident = new Map<string, ResidentBrickEntry>();
  private readonly metadataMap = new Map<string, BrickMetadata>();
  private readonly freeSlots: number[] = [];
  private tick = 0;
  private hits = 0;
  private misses = 0;
  private evictions = 0;
  private emptySkipped = 0;
  private device: GPUDevice | null = null;
  private atlasTexture: GPUTexture | null = null;

  constructor(config: Octree3dBrickCacheConfig) {
    this.brickSize = config.brickSize ?? DEFAULT_BRICK_SIZE;
    this.dtype = config.dtype;
    this.bytesPerVoxel = this.dtype === 'u16' ? 2 : 4;
    this.maxVramBytes = config.maxVramBytes ?? DEFAULT_MAX_VRAM_BYTES;
    this.emptyThreshold = config.emptyThreshold ?? 0;
    this.skipEmptyBricks = config.skipEmptyBricks ?? true;
    this.keepCpuMirror = config.keepCpuMirror ?? false;

    this.layout = computeAtlasGridLayout(
      this.maxVramBytes,
      this.brickSize,
      this.dtype,
      config.maxTextureDimension3D ?? DEFAULT_MAX_TEXTURE_DIM_3D,
    );
    this.bytesPerBrick = this.layout.bytesPerBrick;

    for (let i = this.layout.capacitySlots - 1; i >= 0; i -= 1) {
      this.freeSlots.push(i);
    }

    if (config.device) {
      this.attachGpuDevice(config.device);
    }
  }

  get capacitySlots(): number {
    return this.layout.capacitySlots;
  }

  get gpuAtlasTexture(): GPUTexture | null {
    return this.atlasTexture;
  }

  /** Attach a WebGPU device and allocate the bounded-VRAM 3D brick atlas texture. */
  attachGpuDevice(device: GPUDevice): GPUTexture {
    if (this.atlasTexture) {
      this.atlasTexture.destroy();
    }
    this.device = device;
    const [ax, ay, az] = this.layout.dimsVoxels;
    this.atlasTexture = device.createTexture({
      size: [ax, ay, az],
      dimension: '3d',
      format: this.dtype === 'u16' ? 'r16uint' : 'r32float',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });

    // Re-upload any CPU-mirrored resident bricks
    for (const entry of this.resident.values()) {
      if (entry.data) {
        this.uploadSlotToGpu(entry.slot, entry.data);
      }
    }
    return this.atlasTexture;
  }

  slotIndexToCoord(slotIndex: number): AtlasSlotCoord {
    const [gx, gy] = this.layout.gridBricks;
    const slice = gx * gy;
    const slotZ = Math.floor(slotIndex / slice);
    const rem = slotIndex - slotZ * slice;
    const slotY = Math.floor(rem / gx);
    const slotX = rem - slotY * gx;
    return { slotIndex, slotX, slotY, slotZ };
  }

  /** Register metadata (e.g. from OME-Zarr / `.ims` index headers) without uploading voxels. */
  registerMetadata(meta: BrickMetadata): void {
    const keyId = serializeBrickKey(meta.key);
    this.metadataMap.set(keyId, meta);
    if (meta.isEmpty && this.skipEmptyBricks) {
      this.emptySkipped += 1;
    }
  }

  getMetadata(key: BrickKey): BrickMetadata | undefined {
    return this.metadataMap.get(serializeBrickKey(key));
  }

  getMetadataMap(): ReadonlyMap<string, BrickMetadata> {
    return this.metadataMap;
  }

  has(key: BrickKey): boolean {
    return this.resident.has(serializeBrickKey(key));
  }

  /** Lookup a resident brick and refresh its LRU recency. */
  get(key: BrickKey): ResidentBrickEntry | undefined {
    const keyId = serializeBrickKey(key);
    const entry = this.resident.get(keyId);
    if (!entry) {
      this.misses += 1;
      return undefined;
    }
    this.hits += 1;
    return this.touchEntry(entry);
  }

  /** Peek at a resident brick without mutating LRU order or hit/miss counters. */
  peek(key: BrickKey): ResidentBrickEntry | undefined {
    return this.resident.get(serializeBrickKey(key));
  }

  /** Pin or unpin a resident brick (e.g. keep root coarse brick immune to LRU eviction). */
  setPinned(key: BrickKey, pinned: boolean): boolean {
    const keyId = serializeBrickKey(key);
    const entry = this.resident.get(keyId);
    if (!entry) return false;
    const updated: ResidentBrickEntry = { ...entry, pinned };
    this.resident.set(keyId, updated);
    return true;
  }

  /**
   * Insert or update a brick in the 3D atlas.
   * Empty bricks are recorded in metadata only (consuming 0 VRAM slots) when `skipEmptyBricks` is true.
   * When at capacity, evicts the least-recently-used unpinned brick.
   */
  put(
    key: BrickKey,
    data: BrickVoxelArray,
    options?: { readonly metadata?: BrickMetadata; readonly pinned?: boolean },
  ): BrickCacheInsertResult {
    const expectedVoxels = this.brickSize * this.brickSize * this.brickSize;
    if (data.length !== expectedVoxels) {
      throw new RangeError(
        `Brick voxel length (${data.length}) does not match ${this.brickSize}^3 (${expectedVoxels})`,
      );
    }
    if (this.dtype === 'u16' && !(data instanceof Uint16Array)) {
      throw new TypeError('Octree3dBrickCache configured for dtype="u16" requires Uint16Array bricks');
    }
    if (this.dtype === 'f32' && !(data instanceof Float32Array)) {
      throw new TypeError('Octree3dBrickCache configured for dtype="f32" requires Float32Array bricks');
    }

    const keyId = serializeBrickKey(key);
    const metadata = options?.metadata ?? computeBrickMetadata(key, data, this.emptyThreshold);
    this.metadataMap.set(keyId, metadata);

    if (this.skipEmptyBricks && metadata.isEmpty) {
      // If previously resident, release its physical slot!
      const prev = this.resident.get(keyId);
      if (prev) {
        this.resident.delete(keyId);
        this.freeSlots.push(prev.slot.slotIndex);
      }
      this.emptySkipped += 1;
      return { status: 'empty_skipped', metadata, slot: null, evictedKey: null };
    }

    const existing = this.resident.get(keyId);
    if (existing) {
      const updated: ResidentBrickEntry = {
        ...existing,
        metadata,
        pinned: options?.pinned ?? existing.pinned,
        lastAccessTick: ++this.tick,
        data: this.keepCpuMirror ? this.cloneBrickData(data) : undefined,
      };
      this.resident.delete(keyId);
      this.resident.set(keyId, updated);
      this.uploadSlotToGpu(updated.slot, data);
      return { status: 'updated', metadata, slot: updated.slot, evictedKey: null };
    }

    let slotIndex: number;
    let evictedKey: BrickKey | null = null;

    if (this.freeSlots.length > 0) {
      slotIndex = this.freeSlots.pop()!;
    } else {
      const victim = this.findLruEvictionCandidate();
      if (!victim) {
        throw new Error(
          `Octree3dBrickCache is completely full of pinned bricks (${this.capacitySlots} slots)`,
        );
      }
      this.resident.delete(victim.keyId);
      slotIndex = victim.slot.slotIndex;
      evictedKey = victim.key;
      this.evictions += 1;
    }

    const slot = this.slotIndexToCoord(slotIndex);
    const entry: ResidentBrickEntry = {
      key,
      keyId,
      slot,
      metadata,
      pinned: options?.pinned ?? false,
      lastAccessTick: ++this.tick,
      data: this.keepCpuMirror ? this.cloneBrickData(data) : undefined,
    };
    this.resident.set(keyId, entry);
    this.uploadSlotToGpu(slot, data);

    return { status: 'inserted', metadata, slot, evictedKey };
  }

  /**
   * Resolve a virtual brick at `key` with coarse-to-fine octree parent fallback.
   * Checks exact metadata (empty skip) -> exact resident slot -> coarser ancestor slots up to `maxLevel`.
   */
  resolveBrickWithFallback(
    key: BrickKey,
    maxLevel: number,
    options?: {
      readonly levels?: readonly OctreeLevelSpec[];
      readonly touchLru?: boolean;
      readonly windowMin?: number;
    },
  ): BrickResolutionResult {
    const touchLru = options?.touchLru ?? false;
    const keyId = serializeBrickKey(key);

    const exactMeta = this.metadataMap.get(keyId);
    if (exactMeta && isBrickEmptyForWindow(exactMeta, options?.windowMin, this.emptyThreshold)) {
      return { status: 'empty', metadata: exactMeta };
    }

    const exactEntry = this.resident.get(keyId);
    if (exactEntry) {
      const out = touchLru ? this.touchEntry(exactEntry) : exactEntry;
      return { status: 'resident', entry: out, lodDelta: 0 };
    }

    let cursor: BrickKey | null = key;
    while (cursor && cursor.level < maxLevel) {
      cursor = getParentBrickKey(cursor, options?.levels);
      if (!cursor) break;
      const cid = serializeBrickKey(cursor);
      const ancestorMeta = this.metadataMap.get(cid);
      if (ancestorMeta && isBrickEmptyForWindow(ancestorMeta, options?.windowMin, this.emptyThreshold)) {
        return { status: 'empty', metadata: ancestorMeta };
      }
      const ancestorEntry = this.resident.get(cid);
      if (ancestorEntry) {
        const out = touchLru ? this.touchEntry(ancestorEntry) : ancestorEntry;
        return {
          status: 'fallback',
          entry: out,
          lodDelta: cursor.level - key.level,
        };
      }
    }

    return { status: 'missing' };
  }

  /** Remove a specific brick from physical atlas residency (metadata is optionally preserved). */
  evict(key: BrickKey, keepMetadata = true): boolean {
    const keyId = serializeBrickKey(key);
    const entry = this.resident.get(keyId);
    if (!keepMetadata) {
      this.metadataMap.delete(keyId);
    }
    if (!entry) return false;
    this.resident.delete(keyId);
    this.freeSlots.push(entry.slot.slotIndex);
    return true;
  }

  /** Iterate resident entries ordered from least-recently-used to most-recently-used. */
  entriesLruOrder(): ResidentBrickEntry[] {
    return Array.from(this.resident.values());
  }

  getStats(): Octree3dBrickCacheStats {
    let pinnedCount = 0;
    for (const entry of this.resident.values()) {
      if (entry.pinned) pinnedCount += 1;
    }
    let knownEmptyCount = 0;
    for (const meta of this.metadataMap.values()) {
      if (meta.isEmpty) knownEmptyCount += 1;
    }
    return {
      dtype: this.dtype,
      brickSize: this.brickSize,
      bytesPerBrick: this.bytesPerBrick,
      capacitySlots: this.layout.capacitySlots,
      residentCount: this.resident.size,
      pinnedCount,
      knownEmptyCount,
      usedVramBytes: this.resident.size * this.bytesPerBrick,
      allocatedAtlasVramBytes: this.layout.allocatedVramBytes,
      maxVramBytes: this.maxVramBytes,
      atlasGridBricks: this.layout.gridBricks,
      atlasDimsVoxels: this.layout.dimsVoxels,
      hits: this.hits,
      misses: this.misses,
      evictions: this.evictions,
      emptySkipped: this.emptySkipped,
    };
  }

  clear(): void {
    this.resident.clear();
    this.metadataMap.clear();
    this.freeSlots.length = 0;
    for (let i = this.layout.capacitySlots - 1; i >= 0; i -= 1) {
      this.freeSlots.push(i);
    }
    this.tick = 0;
    this.hits = 0;
    this.misses = 0;
    this.evictions = 0;
    this.emptySkipped = 0;
  }

  dispose(): void {
    this.clear();
    this.atlasTexture?.destroy();
    this.atlasTexture = null;
    this.device = null;
  }

  private touchEntry(entry: ResidentBrickEntry): ResidentBrickEntry {
    const updated: ResidentBrickEntry = { ...entry, lastAccessTick: ++this.tick };
    this.resident.delete(entry.keyId);
    this.resident.set(entry.keyId, updated);
    return updated;
  }

  private findLruEvictionCandidate(): ResidentBrickEntry | null {
    for (const entry of this.resident.values()) {
      if (!entry.pinned) return entry;
    }
    return null;
  }

  private cloneBrickData(data: BrickVoxelArray): BrickVoxelArray {
    return data instanceof Uint16Array ? new Uint16Array(data) : new Float32Array(data);
  }

  private uploadSlotToGpu(slot: AtlasSlotCoord, data: BrickVoxelArray): void {
    if (!this.device || !this.atlasTexture) return;
    const bytes = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
    writeSubTexture3dAligned(
      this.device,
      this.atlasTexture,
      [slot.slotX * this.brickSize, slot.slotY * this.brickSize, slot.slotZ * this.brickSize],
      bytes,
      this.brickSize,
      this.brickSize,
      this.brickSize,
      this.bytesPerVoxel,
    );
  }
}

// ---------------------------------------------------------------------------
// Screen-Space LOD Brick Selector (Frustum + Clip + Empty Skip + Fallback)
// ---------------------------------------------------------------------------

function dot3(a: Vec3, b: Vec3): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

function brickNormalizedBounds(
  spec: OctreeLevelSpec,
  bx: number,
  by: number,
  bz: number,
): { readonly uvwMin: Vec3; readonly uvwMax: Vec3 } {
  const b = spec.brickSize;
  const u0 = (bx * b) / spec.dims[0];
  const v0 = (by * b) / spec.dims[1];
  const w0 = (bz * b) / spec.dims[2];
  const u1 = Math.min(1, ((bx + 1) * b) / spec.dims[0]);
  const v1 = Math.min(1, ((by + 1) * b) / spec.dims[1]);
  const w1 = Math.min(1, ((bz + 1) * b) / spec.dims[2]);
  return { uvwMin: [u0, v0, w0], uvwMax: [u1, v1, w1] };
}

function uvwBoundsToWorld(
  uvwMin: Vec3,
  uvwMax: Vec3,
  halfExtents: Vec3,
): { readonly worldMin: Vec3; readonly worldMax: Vec3 } {
  const [hx, hy, hz] = halfExtents;
  return {
    worldMin: [
      -hx + 2 * hx * uvwMin[0],
      -hy + 2 * hy * uvwMin[1],
      -hz + 2 * hz * uvwMin[2],
    ],
    worldMax: [
      -hx + 2 * hx * uvwMax[0],
      -hy + 2 * hy * uvwMax[1],
      -hz + 2 * hz * uvwMax[2],
    ],
  };
}

function isAabbInFrustum(
  camera: Volume3dCameraBasis,
  bmin: Vec3,
  bmax: Vec3,
  nearPlane = 1e-4,
): { readonly visible: boolean; readonly closestDepth: number; readonly centerDist: number } {
  const { camPos, right, down, forward, focal, aspect } = camera;
  let allBehind = true;
  let allLeft = true;
  let allRight = true;
  let allTop = true;
  let allBottom = true;
  let minDepth = Infinity;

  for (let i = 0; i < 8; i += 1) {
    const px = (i & 1) !== 0 ? bmax[0] : bmin[0];
    const py = (i & 2) !== 0 ? bmax[1] : bmin[1];
    const pz = (i & 4) !== 0 ? bmax[2] : bmin[2];
    const dx = px - camPos[0];
    const dy = py - camPos[1];
    const dz = pz - camPos[2];

    const zCam = dx * forward[0] + dy * forward[1] + dz * forward[2];
    const xCam = dx * right[0] + dy * right[1] + dz * right[2];
    const yCam = dx * down[0] + dy * down[1] + dz * down[2];

    if (zCam > nearPlane) {
      allBehind = false;
      if (zCam < minDepth) minDepth = zCam;
    }
    const zBound = Math.max(zCam, nearPlane);
    if (xCam * focal >= -zBound * aspect) allLeft = false;
    if (xCam * focal <= zBound * aspect) allRight = false;
    if (yCam * focal >= -zBound) allTop = false;
    if (yCam * focal <= zBound) allBottom = false;
  }

  const visible = !(allBehind || allLeft || allRight || allTop || allBottom);
  const cx = 0.5 * (bmin[0] + bmax[0]) - camPos[0];
  const cy = 0.5 * (bmin[1] + bmax[1]) - camPos[1];
  const cz = 0.5 * (bmin[2] + bmax[2]) - camPos[2];
  const centerDist = Math.hypot(cx, cy, cz);

  // Also compute closest AABB point distance to camera for accurate screen-space error
  const clx = Math.max(bmin[0], Math.min(camPos[0], bmax[0])) - camPos[0];
  const cly = Math.max(bmin[1], Math.min(camPos[1], bmax[1])) - camPos[1];
  const clz = Math.max(bmin[2], Math.min(camPos[2], bmax[2])) - camPos[2];
  const closestDist = Math.hypot(clx, cly, clz);
  const closestDepth = Math.max(
    nearPlane,
    Math.min(minDepth === Infinity ? centerDist : minDepth, Math.max(closestDist, nearPlane)),
  );

  return { visible, closestDepth, centerDist };
}

/**
 * Screen-space LOD brick selector with frustum culling, clip-box culling,
 * metadata empty-space skipping, and coarse-to-fine octree refinement under a brick budget.
 */
export function selectVisibleBricks(
  camera: Volume3dCameraBasis,
  levels: readonly OctreeLevelSpec[],
  viewportPx: readonly [number, number],
  budget: number,
  options?: BrickSelectionOptions,
): BrickSelectionResult {
  const maxBricks = Math.max(0, Math.floor(budget));
  const emptyResult: BrickSelectionResult = {
    bricks: [],
    fallbackAncestors: [],
    stats: {
      frustumCulled: 0,
      clipCulled: 0,
      emptySkipped: 0,
      refinedNodes: 0,
      budgetLimited: false,
    },
  };
  if (levels.length === 0 || maxBricks === 0) {
    return emptyResult;
  }

  const sortedLevels = [...levels].sort((a, b) => a.level - b.level);
  const levelByIdx = new Map<number, OctreeLevelSpec>();
  for (const spec of sortedLevels) {
    levelByIdx.set(spec.level, spec);
  }
  const coarsestSpec = sortedLevels[sortedLevels.length - 1]!;
  const minLevel = Math.max(sortedLevels[0]!.level, options?.minLevel ?? 0);
  const channels = options?.channels && options.channels.length > 0 ? options.channels : [0];
  const targetPxPerVoxel = Math.max(0.1, options?.targetPixelsPerVoxel ?? 1.0);
  const metadata = options?.metadata;
  const windowMinByChannel = options?.windowMinByChannel;
  const clipMin: Vec3 = options?.clipMin ?? [0, 0, 0];
  const clipMax: Vec3 = options?.clipMax ?? [1, 1, 1];
  const viewportH = Math.max(1, viewportPx[1]);

  let frustumCulled = 0;
  let clipCulled = 0;
  let emptySkipped = 0;
  let refinedNodes = 0;
  let budgetLimited = false;

  const evaluateNode = (
    key: BrickKey,
    spec: OctreeLevelSpec,
    parentKey: BrickKey | null,
  ): SelectedBrick | null => {
    const { uvwMin, uvwMax } = brickNormalizedBounds(spec, key.bx, key.by, key.bz);
    if (
      uvwMax[0] <= clipMin[0] ||
      uvwMin[0] >= clipMax[0] ||
      uvwMax[1] <= clipMin[1] ||
      uvwMin[1] >= clipMax[1] ||
      uvwMax[2] <= clipMin[2] ||
      uvwMin[2] >= clipMax[2]
    ) {
      clipCulled += 1;
      return null;
    }

    if (metadata) {
      const meta = metadata.get(serializeBrickKey(key));
      if (meta && isBrickEmptyForWindow(meta, windowMinByChannel?.[key.channel])) {
        emptySkipped += 1;
        return null;
      }
    }

    const { worldMin, worldMax } = uvwBoundsToWorld(uvwMin, uvwMax, camera.halfExtents);
    const frustum = isAabbInFrustum(camera, worldMin, worldMax);
    if (!frustum.visible) {
      frustumCulled += 1;
      return null;
    }

    const voxelWorldX = (2 * camera.halfExtents[0]) / Math.max(spec.dims[0], 1);
    const voxelWorldY = (2 * camera.halfExtents[1]) / Math.max(spec.dims[1], 1);
    const voxelWorldZ = (2 * camera.halfExtents[2]) / Math.max(spec.dims[2], 1);
    const maxVoxelWorld = Math.max(voxelWorldX, voxelWorldY, voxelWorldZ);
    const projectedVoxelPx = (maxVoxelWorld * camera.focal * (viewportH * 0.5)) / frustum.closestDepth;
    const priority = projectedVoxelPx / Math.max(frustum.centerDist, 1e-3);

    return {
      key,
      projectedVoxelPx,
      distanceToCamera: frustum.centerDist,
      priority,
      worldMin,
      worldMax,
      parentKey,
    };
  };

  // Seed active frontier with visible coarsest-level bricks across requested channels
  const active: SelectedBrick[] = [];
  for (const ch of channels) {
    const [gx, gy, gz] = coarsestSpec.brickGrid;
    for (let bz = 0; bz < gz; bz += 1) {
      for (let by = 0; by < gy; by += 1) {
        for (let bx = 0; bx < gx; bx += 1) {
          const node = evaluateNode(
            { level: coarsestSpec.level, channel: ch, bx, by, bz },
            coarsestSpec,
            null,
          );
          if (node) active.push(node);
        }
      }
    }
  }

  // If even coarsest bricks exceed budget, keep highest-priority closest bricks
  if (active.length > maxBricks) {
    budgetLimited = true;
    active.sort((a, b) => b.priority - a.priority);
    active.length = maxBricks;
  }

  const fallbackMap = new Map<string, BrickKey>();

  // Iteratively refine the visible brick with largest screen-space voxel footprint
  while (true) {
    let bestIdx = -1;
    let bestError = targetPxPerVoxel;

    for (let i = 0; i < active.length; i += 1) {
      const candidate = active[i]!;
      if (candidate.key.level <= minLevel) continue;
      if (!levelByIdx.has(candidate.key.level - 1)) continue;
      if (candidate.projectedVoxelPx > bestError) {
        bestError = candidate.projectedVoxelPx;
        bestIdx = i;
      }
    }

    if (bestIdx === -1) break;

    const parent = active[bestIdx]!;
    const parentSpec = levelByIdx.get(parent.key.level)!;
    const childSpec = levelByIdx.get(parent.key.level - 1)!;
    const childKeys = getChildBrickKeys(parent.key, parentSpec, childSpec);

    const visibleChildren: SelectedBrick[] = [];
    for (const ck of childKeys) {
      const childNode = evaluateNode(ck, childSpec, parent.key);
      if (childNode) visibleChildren.push(childNode);
    }

    // If all children were culled or empty, remove the parent node cleanly
    if (visibleChildren.length === 0) {
      active.splice(bestIdx, 1);
      refinedNodes += 1;
      continue;
    }

    // Check budget: replacing 1 parent with `visibleChildren.length` children
    if (active.length - 1 + visibleChildren.length > maxBricks) {
      budgetLimited = true;
      break;
    }

    fallbackMap.set(serializeBrickKey(parent.key), parent.key);
    active.splice(bestIdx, 1, ...visibleChildren);
    refinedNodes += 1;
  }

  // Sort final bricks: coarser fallback levels / closest high-priority bricks first
  active.sort((a, b) => {
    if (b.priority !== a.priority) return b.priority - a.priority;
    return a.distanceToCamera - b.distanceToCamera;
  });

  const fallbackAncestors = Array.from(fallbackMap.values()).sort((a, b) => b.level - a.level);

  return {
    bricks: active,
    fallbackAncestors,
    stats: {
      frustumCulled,
      clipCulled,
      emptySkipped,
      refinedNodes,
      budgetLimited,
    },
  };
}

// ---------------------------------------------------------------------------
// 3D Indirection Table Builder (Virtual Brick -> Atlas Slot + LOD Scale)
// ---------------------------------------------------------------------------

export function packIndirectionMeta(
  flags: { readonly resident?: boolean; readonly isEmpty?: boolean; readonly isFallback?: boolean },
  lodDelta = 0,
): number {
  let meta = 0;
  if (flags.resident) meta |= INDIRECTION_FLAG_RESIDENT;
  if (flags.isEmpty) meta |= INDIRECTION_FLAG_EMPTY;
  if (flags.isFallback) meta |= INDIRECTION_FLAG_FALLBACK;
  const clampedLod = Math.max(0, Math.min(15, Math.floor(lodDelta)));
  meta |= clampedLod << INDIRECTION_LOD_SHIFT;
  return meta & 0xffff;
}

export function unpackIndirectionMeta(packed: number): {
  readonly resident: boolean;
  readonly isEmpty: boolean;
  readonly isFallback: boolean;
  readonly lodDelta: number;
  readonly lodScale: number;
} {
  const resident = (packed & INDIRECTION_FLAG_RESIDENT) !== 0;
  const isEmpty = (packed & INDIRECTION_FLAG_EMPTY) !== 0;
  const isFallback = (packed & INDIRECTION_FLAG_FALLBACK) !== 0;
  const lodDelta = (packed >> INDIRECTION_LOD_SHIFT) & 0x0f;
  return {
    resident,
    isEmpty,
    isFallback,
    lodDelta,
    lodScale: 1 << lodDelta,
  };
}

export function decodeIndirectionEntry(
  table: OctreeIndirectionTable,
  bx: number,
  by: number,
  bz: number,
  channelIndexInTable = 0,
): IndirectionEntry {
  const [gx, gy, gz] = table.brickGrid;
  if (
    bx < 0 ||
    by < 0 ||
    bz < 0 ||
    bx >= gx ||
    by >= gy ||
    bz >= gz ||
    channelIndexInTable < 0 ||
    channelIndexInTable >= table.channels.length
  ) {
    return {
      slotX: 0,
      slotY: 0,
      slotZ: 0,
      resident: false,
      isEmpty: true,
      isFallback: false,
      lodDelta: 0,
      lodScale: 1,
    };
  }
  const zTex = channelIndexInTable * gz + bz;
  const idx = (zTex * gy * gx + by * gx + bx) * 4;
  const slotX = table.data[idx]!;
  const slotY = table.data[idx + 1]!;
  const slotZ = table.data[idx + 2]!;
  const meta = unpackIndirectionMeta(table.data[idx + 3]!);
  return {
    slotX,
    slotY,
    slotZ,
    ...meta,
  };
}

/**
 * Build the 3D `rgba16uint` indirection table mapping every virtual brick `(bx, by, bz)`
 * across `channels` at `baseLevel` -> physical atlas slot `(slotX, slotY, slotZ)` + LOD
 * scale factor (supporting exact resident bricks, coarse ancestor fallbacks, and empty-space flags).
 */
export function buildOctreeIndirectionTexture(
  cache: Octree3dBrickCache,
  levels: readonly OctreeLevelSpec[],
  options?: {
    readonly baseLevel?: number;
    readonly channels?: readonly number[];
    readonly windowMinByChannel?: Readonly<Record<number, number>>;
    readonly device?: GPUDevice;
  },
): OctreeIndirectionTable {
  if (levels.length === 0) {
    throw new RangeError('levels must contain at least one OctreeLevelSpec');
  }
  const baseLevel = options?.baseLevel ?? 0;
  const baseSpec = levels.find((l) => l.level === baseLevel);
  if (!baseSpec) {
    throw new RangeError(`baseLevel ${baseLevel} not found in levels`);
  }
  const maxLevel = levels.reduce((acc, l) => Math.max(acc, l.level), baseLevel);
  const channels = options?.channels && options.channels.length > 0 ? [...options.channels] : [0];
  const [gx, gy, gz] = baseSpec.brickGrid;
  const totalZ = gz * channels.length;
  const data = new Uint16Array(gx * gy * totalZ * 4);

  let residentExact = 0;
  let residentFallback = 0;
  let empty = 0;
  let missing = 0;

  for (let cIdx = 0; cIdx < channels.length; cIdx += 1) {
    const channel = channels[cIdx]!;
    const windowMin = options?.windowMinByChannel?.[channel];
    for (let bz = 0; bz < gz; bz += 1) {
      const zTex = cIdx * gz + bz;
      for (let by = 0; by < gy; by += 1) {
        for (let bx = 0; bx < gx; bx += 1) {
          const res = cache.resolveBrickWithFallback(
            { level: baseLevel, channel, bx, by, bz },
            maxLevel,
            { levels, touchLru: false, windowMin },
          );
          const off = (zTex * gy * gx + by * gx + bx) * 4;
          if (res.status === 'resident') {
            data[off] = res.entry.slot.slotX;
            data[off + 1] = res.entry.slot.slotY;
            data[off + 2] = res.entry.slot.slotZ;
            data[off + 3] = packIndirectionMeta({ resident: true }, 0);
            residentExact += 1;
          } else if (res.status === 'fallback') {
            data[off] = res.entry.slot.slotX;
            data[off + 1] = res.entry.slot.slotY;
            data[off + 2] = res.entry.slot.slotZ;
            data[off + 3] = packIndirectionMeta({ resident: true, isFallback: true }, res.lodDelta);
            residentFallback += 1;
          } else if (res.status === 'empty') {
            data[off] = 0;
            data[off + 1] = 0;
            data[off + 2] = 0;
            data[off + 3] = packIndirectionMeta({ isEmpty: true }, 0);
            empty += 1;
          } else {
            data[off] = 0;
            data[off + 1] = 0;
            data[off + 2] = 0;
            data[off + 3] = 0;
            missing += 1;
          }
        }
      }
    }
  }

  let texture: GPUTexture | undefined;
  if (options?.device) {
    texture = options.device.createTexture({
      size: [gx, gy, totalZ],
      dimension: '3d',
      format: 'rgba16uint',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    const bytes = new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
    writeSubTexture3dAligned(options.device, texture, [0, 0, 0], bytes, gx, gy, totalZ, 8);
  }

  return {
    baseLevel,
    brickGrid: [gx, gy, gz],
    channels,
    textureDims: [gx, gy, totalZ],
    data,
    stats: { residentExact, residentFallback, empty, missing },
    texture,
  };
}

// ---------------------------------------------------------------------------
// Arbitrary Oblique Multi-Planar Reformatting (MPR) Plane & CPU Sampler
// ---------------------------------------------------------------------------

function normalize3(v: Vec3): Vec3 {
  const len = Math.hypot(v[0], v[1], v[2]);
  if (len <= 1e-12) {
    throw new RangeError(`Cannot normalize zero-length vector [${v.join(', ')}]`);
  }
  return [v[0] / len, v[1] / len, v[2] / len];
}

function cross3(a: Vec3, b: Vec3): Vec3 {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

function normalizeQuat(q: Quat4): Quat4 {
  const len = Math.hypot(q[0], q[1], q[2], q[3]);
  if (len <= 1e-12) {
    return [0, 0, 0, 1];
  }
  return [q[0] / len, q[1] / len, q[2] / len, q[3] / len];
}

function basisFromQuaternion(qIn: Quat4): {
  readonly axisU: Vec3;
  readonly axisV: Vec3;
  readonly normal: Vec3;
  readonly quaternion: Quat4;
} {
  const [qx, qy, qz, qw] = normalizeQuat(qIn);
  const axisU: Vec3 = normalize3([
    1 - 2 * (qy * qy + qz * qz),
    2 * (qx * qy + qz * qw),
    2 * (qx * qz - qy * qw),
  ]);
  const axisV: Vec3 = normalize3([
    2 * (qx * qy - qz * qw),
    1 - 2 * (qx * qx + qz * qz),
    2 * (qy * qz + qx * qw),
  ]);
  const normal: Vec3 = normalize3([
    2 * (qx * qz + qy * qw),
    2 * (qy * qz - qx * qw),
    1 - 2 * (qx * qx + qy * qy),
  ]);
  return { axisU, axisV, normal, quaternion: [qx, qy, qz, qw] };
}

function quaternionFromBasis(axisU: Vec3, axisV: Vec3, normal: Vec3): Quat4 {
  // Rotation matrix columns are [axisU, axisV, normal]
  const m00 = axisU[0];
  const m10 = axisU[1];
  const m20 = axisU[2];
  const m01 = axisV[0];
  const m11 = axisV[1];
  const m21 = axisV[2];
  const m02 = normal[0];
  const m12 = normal[1];
  const m22 = normal[2];

  const trace = m00 + m11 + m22;
  let qx: number;
  let qy: number;
  let qz: number;
  let qw: number;

  if (trace > 0) {
    const s = Math.sqrt(trace + 1.0) * 2;
    qw = 0.25 * s;
    qx = (m21 - m12) / s;
    qy = (m02 - m20) / s;
    qz = (m10 - m01) / s;
  } else if (m00 > m11 && m00 > m22) {
    const s = Math.sqrt(1.0 + m00 - m11 - m22) * 2;
    qw = (m21 - m12) / s;
    qx = 0.25 * s;
    qy = (m01 + m10) / s;
    qz = (m02 + m20) / s;
  } else if (m11 > m22) {
    const s = Math.sqrt(1.0 + m11 - m00 - m22) * 2;
    qw = (m02 - m20) / s;
    qx = (m01 + m10) / s;
    qy = 0.25 * s;
    qz = (m12 + m21) / s;
  } else {
    const s = Math.sqrt(1.0 + m22 - m00 - m11) * 2;
    qw = (m10 - m01) / s;
    qx = (m02 + m20) / s;
    qy = (m12 + m21) / s;
    qz = 0.25 * s;
  }
  return normalizeQuat([qx, qy, qz, qw]);
}

function basisFromNormal(normalIn: Vec3, upHintIn?: Vec3): {
  readonly axisU: Vec3;
  readonly axisV: Vec3;
  readonly normal: Vec3;
  readonly quaternion: Quat4;
} {
  const normal = normalize3(normalIn);
  let upHint: Vec3 = upHintIn ? normalize3(upHintIn) : [0, 1, 0];
  if (Math.abs(dot3(normal, upHint)) > 0.99) {
    upHint = Math.abs(normal[2]) < 0.99 ? [0, 0, -1] : [1, 0, 0];
  }
  // Right-handed frame: axisU = normalize(cross(upHint, normal)), axisV = cross(normal, axisU)
  // so cross(axisU, axisV) = normal.
  const axisU = normalize3(cross3(upHint, normal));
  const axisV = normalize3(cross3(normal, axisU));
  const quaternion = quaternionFromBasis(axisU, axisV, normal);
  return { axisU, axisV, normal, quaternion };
}

function slabModeToInt(mode: ObliqueSlabMode): number {
  switch (mode) {
    case 'slice':
      return 0;
    case 'mip':
      return 1;
    case 'minip':
      return 2;
    case 'mean':
      return 3;
  }
}

/**
 * Arbitrary Oblique Multi-Planar Reformatting (MPR) slice & thick-slab plane definition
 * parameterized in physical micrometers with anisotropic `voxelUm: [dx, dy, dz]`.
 */
export class ObliqueMprPlane {
  readonly originUm: Vec3;
  readonly axisU: Vec3;
  readonly axisV: Vec3;
  readonly normal: Vec3;
  readonly quaternion: Quat4;
  readonly voxelUm: Vec3;
  readonly pixelSpacingUm: number;
  readonly slabThicknessUm: number;
  readonly slabSteps: number;
  readonly slabMode: ObliqueSlabMode;
  readonly interpolation: ObliqueInterpolation;
  readonly outsideValue: number;

  constructor(config: ObliqueMprPlaneConfig) {
    if (
      config.voxelUm[0] <= 0 ||
      config.voxelUm[1] <= 0 ||
      config.voxelUm[2] <= 0 ||
      !Number.isFinite(config.voxelUm[0]) ||
      !Number.isFinite(config.voxelUm[1]) ||
      !Number.isFinite(config.voxelUm[2])
    ) {
      throw new RangeError(`voxelUm must be positive finite values, got [${config.voxelUm.join(', ')}]`);
    }
    if (!Number.isFinite(config.pixelSpacingUm) || config.pixelSpacingUm <= 0) {
      throw new RangeError(`pixelSpacingUm must be positive, got ${config.pixelSpacingUm}`);
    }

    const frame = config.quaternion
      ? basisFromQuaternion(config.quaternion)
      : config.normal
        ? basisFromNormal(config.normal, config.upHint)
        : basisFromQuaternion([0, 0, 0, 1]);

    this.originUm = [config.originUm[0], config.originUm[1], config.originUm[2]];
    this.axisU = frame.axisU;
    this.axisV = frame.axisV;
    this.normal = frame.normal;
    this.quaternion = frame.quaternion;
    this.voxelUm = [config.voxelUm[0], config.voxelUm[1], config.voxelUm[2]];
    this.pixelSpacingUm = config.pixelSpacingUm;
    this.slabMode = config.slabMode ?? 'slice';
    this.slabThicknessUm = Math.max(0, config.slabThicknessUm ?? 0);
    this.interpolation = config.interpolation ?? 'trilinear';
    this.outsideValue = config.outsideValue ?? 0;

    if (this.slabMode === 'slice' || this.slabThicknessUm <= 0) {
      this.slabSteps = 1;
    } else if (config.slabSteps !== undefined) {
      this.slabSteps = Math.max(1, Math.floor(config.slabSteps));
    } else {
      // Sample at <= 0.5x of the effective voxel pitch along the plane normal
      const pitchAlongNormal =
        Math.abs(this.normal[0]) * this.voxelUm[0] +
        Math.abs(this.normal[1]) * this.voxelUm[1] +
        Math.abs(this.normal[2]) * this.voxelUm[2];
      const stepUm = Math.max(1e-4, 0.5 * Math.min(pitchAlongNormal, Math.min(...this.voxelUm)));
      this.slabSteps = Math.max(3, Math.ceil(this.slabThicknessUm / stepUm) + 1);
    }
  }

  static fromQuaternion(
    originUm: Vec3,
    quaternion: Quat4,
    voxelUm: Vec3,
    opts?: Omit<ObliqueMprPlaneConfig, 'originUm' | 'quaternion' | 'normal' | 'voxelUm' | 'pixelSpacingUm'> & {
      readonly pixelSpacingUm?: number;
    },
  ): ObliqueMprPlane {
    return new ObliqueMprPlane({
      originUm,
      quaternion,
      voxelUm,
      pixelSpacingUm: opts?.pixelSpacingUm ?? Math.min(voxelUm[0], voxelUm[1], voxelUm[2]),
      ...opts,
    });
  }

  static fromNormal(
    originUm: Vec3,
    normal: Vec3,
    voxelUm: Vec3,
    opts?: Omit<ObliqueMprPlaneConfig, 'originUm' | 'quaternion' | 'normal' | 'voxelUm' | 'pixelSpacingUm'> & {
      readonly pixelSpacingUm?: number;
    },
  ): ObliqueMprPlane {
    return new ObliqueMprPlane({
      originUm,
      normal,
      voxelUm,
      pixelSpacingUm: opts?.pixelSpacingUm ?? Math.min(voxelUm[0], voxelUm[1], voxelUm[2]),
      ...opts,
    });
  }

  static fromAxisAngle(
    originUm: Vec3,
    axis: Vec3,
    angleRad: number,
    voxelUm: Vec3,
    opts?: Omit<ObliqueMprPlaneConfig, 'originUm' | 'quaternion' | 'normal' | 'voxelUm' | 'pixelSpacingUm'> & {
      readonly pixelSpacingUm?: number;
    },
  ): ObliqueMprPlane {
    const [ax, ay, az] = normalize3(axis);
    const half = angleRad * 0.5;
    const s = Math.sin(half);
    const c = Math.cos(half);
    return ObliqueMprPlane.fromQuaternion(originUm, [ax * s, ay * s, az * s, c], voxelUm, opts);
  }

  /**
   * Canonical anatomical/microscopy planes:
   * - `axial`:    U=+X, V=+Y, N=+Z (XY slice)
   * - `coronal`:  U=+X, V=+Z, N=-Y (XZ slice)
   * - `sagittal`: U=+Y, V=+Z, N=+X (YZ slice)
   */
  static preset(
    orientation: CanonicalMprOrientation,
    originUm: Vec3,
    voxelUm: Vec3,
    opts?: Omit<ObliqueMprPlaneConfig, 'originUm' | 'quaternion' | 'normal' | 'voxelUm' | 'pixelSpacingUm'> & {
      readonly pixelSpacingUm?: number;
    },
  ): ObliqueMprPlane {
    let q: Quat4;
    switch (orientation) {
      case 'axial':
        q = [0, 0, 0, 1];
        break;
      case 'coronal':
        // Rotate +90 deg around X: U=(1,0,0), V=(0,0,1), N=(0,-1,0)
        q = [Math.SQRT1_2, 0, 0, Math.SQRT1_2];
        break;
      case 'sagittal': {
        // Basis U=(0,1,0), V=(0,0,1), N=(1,0,0)
        q = quaternionFromBasis([0, 1, 0], [0, 0, 1], [1, 0, 0]);
        break;
      }
    }
    return ObliqueMprPlane.fromQuaternion(originUm, q, voxelUm, opts);
  }

  /** Map output pixel `(px, py)` + optional slab offset (um) into physical world micrometers. */
  pixelToWorldUm(
    px: number,
    py: number,
    width: number,
    height: number,
    slabOffsetUm = 0,
  ): [number, number, number] {
    const du = (px + 0.5 - 0.5 * width) * this.pixelSpacingUm;
    const dv = (py + 0.5 - 0.5 * height) * this.pixelSpacingUm;
    return [
      this.originUm[0] + this.axisU[0] * du + this.axisV[0] * dv + this.normal[0] * slabOffsetUm,
      this.originUm[1] + this.axisU[1] * du + this.axisV[1] * dv + this.normal[1] * slabOffsetUm,
      this.originUm[2] + this.axisU[2] * du + this.axisV[2] * dv + this.normal[2] * slabOffsetUm,
    ];
  }

  /** Convert physical micrometers to continuous voxel coordinates `[0, dims]`. */
  worldUmToVoxel(posUm: Vec3): [number, number, number] {
    return [
      posUm[0] / this.voxelUm[0],
      posUm[1] / this.voxelUm[1],
      posUm[2] / this.voxelUm[2],
    ];
  }

  /** Map output pixel `(px, py)` directly into continuous voxel coordinates. */
  pixelToVoxel(
    px: number,
    py: number,
    width: number,
    height: number,
    slabOffsetUm = 0,
  ): [number, number, number] {
    return this.worldUmToVoxel(this.pixelToWorldUm(px, py, width, height, slabOffsetUm));
  }

  /** Pack WebGPU `ObliqueMprUniforms` matching `OCTREE3D_OBLIQUE_MPR_*_WGSL`. */
  packUniforms(
    width: number,
    height: number,
    volDims: Vec3,
    brickGrid: Vec3,
    brickSize: number,
    channels: readonly Octree3dChannelTransferConfig[],
    maxLodDelta = 8,
  ): ArrayBuffer {
    return packObliqueMprUniforms(
      this,
      width,
      height,
      volDims,
      brickGrid,
      brickSize,
      channels,
      maxLodDelta,
    );
  }
}

function sampleTrilinearFromAccessor(
  vx: number,
  vy: number,
  nz: number,
  voxX: number,
  voxY: number,
  voxZ: number,
  nearest: boolean,
  readAt: (ix: number, iy: number, iz: number) => number,
): number {
  const cx = Math.max(0, Math.min(vx - 1, voxX - 0.5));
  const cy = Math.max(0, Math.min(vy - 1, voxY - 0.5));
  const cz = Math.max(0, Math.min(nz - 1, voxZ - 0.5));

  if (nearest) {
    return readAt(
      Math.max(0, Math.min(vx - 1, Math.round(cx))),
      Math.max(0, Math.min(vy - 1, Math.round(cy))),
      Math.max(0, Math.min(nz - 1, Math.round(cz))),
    );
  }

  const x0 = Math.floor(cx);
  const y0 = Math.floor(cy);
  const z0 = Math.floor(cz);
  const x1 = Math.min(x0 + 1, vx - 1);
  const y1 = Math.min(y0 + 1, vy - 1);
  const z1 = Math.min(z0 + 1, nz - 1);
  const fx = cx - x0;
  const fy = cy - y0;
  const fz = cz - z0;

  const c000 = readAt(x0, y0, z0);
  const c100 = readAt(x1, y0, z0);
  const c010 = readAt(x0, y1, z0);
  const c110 = readAt(x1, y1, z0);
  const c001 = readAt(x0, y0, z1);
  const c101 = readAt(x1, y0, z1);
  const c011 = readAt(x0, y1, z1);
  const c111 = readAt(x1, y1, z1);

  const c00 = c000 + (c100 - c000) * fx;
  const c10 = c010 + (c110 - c010) * fx;
  const c01 = c001 + (c101 - c001) * fx;
  const c11 = c011 + (c111 - c011) * fx;
  const c0 = c00 + (c10 - c00) * fy;
  const c1 = c01 + (c11 - c01) * fy;
  return c0 + (c1 - c0) * fz;
}

function sampleOctreeVoxelCpu(
  cache: Octree3dBrickCache,
  levels: readonly OctreeLevelSpec[],
  baseSpec: OctreeLevelSpec,
  maxLevel: number,
  channel: number,
  voxX: number,
  voxY: number,
  voxZ: number,
  nearest: boolean,
): number {
  const b = baseSpec.brickSize;
  const [vx, vy, nz] = baseSpec.dims;
  const [gx, gy, gz] = baseSpec.brickGrid;
  const clampedX = Math.max(0, Math.min(vx - 1e-4, voxX));
  const clampedY = Math.max(0, Math.min(vy - 1e-4, voxY));
  const clampedZ = Math.max(0, Math.min(nz - 1e-4, voxZ));

  const bx = Math.max(0, Math.min(gx - 1, Math.floor(clampedX / b)));
  const by = Math.max(0, Math.min(gy - 1, Math.floor(clampedY / b)));
  const bz = Math.max(0, Math.min(gz - 1, Math.floor(clampedZ / b)));

  const res = cache.resolveBrickWithFallback(
    { level: baseSpec.level, channel, bx, by, bz },
    maxLevel,
    { levels, touchLru: false },
  );
  if (res.status !== 'resident' && res.status !== 'fallback') {
    return 0;
  }
  const brickData = res.entry.data;
  if (!brickData) {
    throw new Error(
      'Octree3dBrickCache must be created with keepCpuMirror: true to sample bricks on CPU',
    );
  }
  const lodScale = 1 << res.lodDelta;
  const parentBx = Math.floor(bx / lodScale);
  const parentBy = Math.floor(by / lodScale);
  const parentBz = Math.floor(bz / lodScale);

  const localX = (clampedX - parentBx * b * lodScale) / lodScale;
  const localY = (clampedY - parentBy * b * lodScale) / lodScale;
  const localZ = (clampedZ - parentBz * b * lodScale) / lodScale;
  const slice = b * b;

  return sampleTrilinearFromAccessor(
    b,
    b,
    b,
    localX,
    localY,
    localZ,
    nearest,
    (ix, iy, iz) => brickData[iz * slice + iy * b + ix]!,
  );
}

/**
 * Exact deterministic CPU reference sampler for arbitrary Oblique MPR slices & thick slabs
 * (`slice`, `mip`, `minip`, `mean`), matching `OCTREE3D_OBLIQUE_MPR_*_WGSL` coordinate conventions.
 * Works over dense `Uint16Array`/`Float32Array` volumes, CPU-mirrored `Octree3dBrickCache`,
 * or custom analytical voxel callbacks.
 */
export function sampleObliqueSliceCpu(
  source: ObliqueSliceVolumeSource,
  plane: ObliqueMprPlane,
  width: number,
  height: number,
): ObliqueSliceResult {
  const w = Math.max(1, Math.floor(width));
  const h = Math.max(1, Math.floor(height));

  let dims: Vec3;
  let octreeCtx: {
    readonly cache: Octree3dBrickCache;
    readonly levels: readonly OctreeLevelSpec[];
    readonly baseSpec: OctreeLevelSpec;
    readonly maxLevel: number;
    readonly channel: number;
  } | null = null;
  let denseRead: ((ix: number, iy: number, iz: number) => number) | null = null;

  if (source.kind === 'dense') {
    dims = source.dims;
    const [vx, vy, nz] = dims;
    if (source.data.length !== vx * vy * nz) {
      throw new RangeError(`Dense volume length (${source.data.length}) != ${vx}x${vy}x${nz}`);
    }
    const slice = vx * vy;
    const data = source.data;
    denseRead = (ix, iy, iz) => data[iz * slice + iy * vx + ix]!;
  } else if (source.kind === 'callback') {
    dims = source.dims;
    denseRead = source.sampleVoxel;
  } else {
    const baseLevel = source.baseLevel ?? 0;
    const baseSpec = source.levels.find((l) => l.level === baseLevel);
    if (!baseSpec) {
      throw new RangeError(`baseLevel ${baseLevel} not found in octree levels`);
    }
    const maxLevel = source.levels.reduce((acc, l) => Math.max(acc, l.level), baseLevel);
    dims = baseSpec.dims;
    octreeCtx = {
      cache: source.cache,
      levels: source.levels,
      baseSpec,
      maxLevel,
      channel: source.channel ?? 0,
    };
  }

  const [vx, vy, nz] = dims;
  const out = new Float32Array(w * h);
  const insideMask = new Uint8Array(w * h);
  const nearest = plane.interpolation === 'nearest';
  const steps = plane.slabMode === 'slice' || plane.slabThicknessUm <= 0 ? 1 : plane.slabSteps;

  let globalMin = Infinity;
  let globalMax = -Infinity;

  for (let py = 0; py < h; py += 1) {
    const dv = (py + 0.5 - 0.5 * h) * plane.pixelSpacingUm;
    const rowBaseX = plane.originUm[0] + plane.axisV[0] * dv;
    const rowBaseY = plane.originUm[1] + plane.axisV[1] * dv;
    const rowBaseZ = plane.originUm[2] + plane.axisV[2] * dv;

    for (let px = 0; px < w; px += 1) {
      const du = (px + 0.5 - 0.5 * w) * plane.pixelSpacingUm;
      const baseX = rowBaseX + plane.axisU[0] * du;
      const baseY = rowBaseY + plane.axisU[1] * du;
      const baseZ = rowBaseZ + plane.axisU[2] * du;

      let minV = Infinity;
      let maxV = -Infinity;
      let sumV = 0;
      let validCount = 0;

      for (let s = 0; s < steps; s += 1) {
        const frac = steps > 1 ? s / (steps - 1) - 0.5 : 0;
        const offset = frac * plane.slabThicknessUm;
        const pUmX = baseX + plane.normal[0] * offset;
        const pUmY = baseY + plane.normal[1] * offset;
        const pUmZ = baseZ + plane.normal[2] * offset;

        const voxX = pUmX / plane.voxelUm[0];
        const voxY = pUmY / plane.voxelUm[1];
        const voxZ = pUmZ / plane.voxelUm[2];

        if (voxX < 0 || voxY < 0 || voxZ < 0 || voxX > vx || voxY > vy || voxZ > nz) {
          continue;
        }

        const val = octreeCtx
          ? sampleOctreeVoxelCpu(
              octreeCtx.cache,
              octreeCtx.levels,
              octreeCtx.baseSpec,
              octreeCtx.maxLevel,
              octreeCtx.channel,
              voxX,
              voxY,
              voxZ,
              nearest,
            )
          : sampleTrilinearFromAccessor(vx, vy, nz, voxX, voxY, voxZ, nearest, denseRead!);

        if (val < minV) minV = val;
        if (val > maxV) maxV = val;
        sumV += val;
        validCount += 1;
      }

      const idx = py * w + px;
      let agg: number;
      if (validCount === 0) {
        agg = plane.outsideValue;
        insideMask[idx] = 0;
      } else {
        insideMask[idx] = 1;
        if (plane.slabMode === 'mip') {
          agg = maxV;
        } else if (plane.slabMode === 'minip') {
          agg = minV;
        } else if (plane.slabMode === 'mean') {
          agg = sumV / validCount;
        } else {
          agg = sumV;
        }
        if (agg < globalMin) globalMin = agg;
        if (agg > globalMax) globalMax = agg;
      }
      out[idx] = agg;
    }
  }

  return {
    width: w,
    height: h,
    data: out,
    insideMask,
    minVal: globalMin === Infinity ? plane.outsideValue : globalMin,
    maxVal: globalMax === -Infinity ? plane.outsideValue : globalMax,
  };
}

// ---------------------------------------------------------------------------
// WebGPU Uniform Packers (Matching `octree3d-wgsl.ts` Struct Layouts)
// ---------------------------------------------------------------------------

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function renderModeToInt(mode: Volume3dRenderMode): number {
  switch (mode) {
    case 'mip':
      return 0;
    case 'alpha':
      return 1;
    case 'isosurface':
      return 2;
    case 'segmented_surface':
      return 3;
  }
}

function writeChannelTransfers(
  f32: Float32Array,
  baseFloatOffset: number,
  channels: readonly Octree3dChannelTransferConfig[],
): void {
  const count = Math.min(channels.length, OCTREE3D_MAX_CHANNELS);
  for (let i = 0; i < count; i += 1) {
    const ch = channels[i]!;
    const off = baseFloatOffset + i * 12;
    const span = Math.max(ch.windowMax - ch.windowMin, 1e-6);
    const opacity = ch.visible === false ? 0 : clamp01(ch.opacity ?? 1);
    const color = ch.color ?? [1, 1, 1];
    // window: (minVal, invSpan, gamma, opacity)
    f32[off] = ch.windowMin;
    f32[off + 1] = 1 / span;
    f32[off + 2] = Math.max(ch.gamma ?? 1, 0.01);
    f32[off + 3] = opacity;
    // color: (r, g, b, lutRow)
    f32[off + 4] = color[0];
    f32[off + 5] = color[1];
    f32[off + 6] = color[2];
    f32[off + 7] = ch.lutRow ?? -1;
    // meta: (flags, channelIndex, emptyThreshold, reserved)
    f32[off + 8] = ch.invert ? 1 : 0;
    f32[off + 9] = ch.channel;
    f32[off + 10] = ch.emptyThreshold ?? 0;
    f32[off + 11] = 0;
  }
}

/**
 * Pack the 368-byte `Octree3dUniforms` buffer for `OCTREE3D_RAYMARCH_*_WGSL`.
 */
export function packOctree3dRaymarchUniforms(
  spec: Volume3dFrameSpec,
  baseLevel: OctreeLevelSpec,
  channels: readonly Octree3dChannelTransferConfig[],
  options?: {
    readonly maxSteps?: number;
    readonly hasBrickedLabels?: boolean;
    readonly maxLodDelta?: number;
    readonly interpolation?: ObliqueInterpolation;
  },
): ArrayBuffer {
  const [vx, vy, nz] = baseLevel.dims;
  const [gx, gy, gz] = baseLevel.brickGrid;
  const cam = computeVolume3dCamera(spec, vx, vy, nz);

  const buf = new ArrayBuffer(OCTREE3D_RAYMARCH_UNIFORM_FLOATS * 4);
  const f32 = new Float32Array(buf);
  const u32 = new Uint32Array(buf);

  const zScale = Number.isFinite(spec.zScale) && spec.zScale > 0 ? spec.zScale : 1;
  const maxSteps =
    options?.maxSteps ?? Math.max(64, Math.min(512, Math.ceil(Math.max(vx, vy, nz) * 1.5)));

  // 0: viewport
  f32[0] = Math.max(spec.width, 1);
  f32[1] = Math.max(spec.height, 1);
  f32[2] = cam.focal;
  f32[3] = zScale;
  // 1: cameraPos
  f32[4] = cam.camPos[0];
  f32[5] = cam.camPos[1];
  f32[6] = cam.camPos[2];
  f32[7] = maxSteps;
  // 2: cameraRight
  f32[8] = cam.right[0];
  f32[9] = cam.right[1];
  f32[10] = cam.right[2];
  f32[11] = cam.aspect;
  // 3: cameraDown
  f32[12] = cam.down[0];
  f32[13] = cam.down[1];
  f32[14] = cam.down[2];
  f32[15] = spec.alphaDensity ?? 1.5;
  // 4: cameraForward
  f32[16] = cam.forward[0];
  f32[17] = cam.forward[1];
  f32[18] = cam.forward[2];
  f32[19] = spec.isoThreshold ?? 0.35;
  // 5: boxHalfExtents
  f32[20] = cam.halfExtents[0];
  f32[21] = cam.halfExtents[1];
  f32[22] = cam.halfExtents[2];
  f32[23] = renderModeToInt(spec.mode);
  // 6: clipMin
  f32[24] = clamp01(Math.min(spec.clipX[0], spec.clipX[1]));
  f32[25] = clamp01(Math.min(spec.clipY[0], spec.clipY[1]));
  f32[26] = clamp01(Math.min(spec.clipZ[0], spec.clipZ[1]));
  f32[27] = spec.labelColorMode === 'intensity' ? 1 : 0;
  // 7: clipMax
  f32[28] = clamp01(Math.max(spec.clipX[0], spec.clipX[1]));
  f32[29] = clamp01(Math.max(spec.clipY[0], spec.clipY[1]));
  f32[30] = clamp01(Math.max(spec.clipZ[0], spec.clipZ[1]));
  f32[31] = spec.showLabels ? 1 : 0;
  // 8: volDims (u32)
  u32[32] = vx >>> 0;
  u32[33] = vy >>> 0;
  u32[34] = nz >>> 0;
  u32[35] = spec.selectedLabelId && spec.selectedLabelId > 0 ? spec.selectedLabelId >>> 0 : 0;
  // 9: brickGrid (u32)
  u32[36] = gx >>> 0;
  u32[37] = gy >>> 0;
  u32[38] = gz >>> 0;
  u32[39] = baseLevel.brickSize >>> 0;
  // 10: octreeConfig (u32)
  u32[40] = Math.min(channels.length, OCTREE3D_MAX_CHANNELS) >>> 0;
  u32[41] = options?.hasBrickedLabels ? 1 : 0;
  u32[42] = (options?.maxLodDelta ?? 8) >>> 0;
  u32[43] = options?.interpolation === 'nearest' ? 1 : 0;

  writeChannelTransfers(f32, 44, channels);
  return buf;
}

/**
 * Pack the 320-byte `ObliqueMprUniforms` buffer for `OCTREE3D_OBLIQUE_MPR_*_WGSL`.
 */
export function packObliqueMprUniforms(
  plane: ObliqueMprPlane,
  width: number,
  height: number,
  volDims: Vec3,
  brickGrid: Vec3,
  brickSize: number,
  channels: readonly Octree3dChannelTransferConfig[],
  maxLodDelta = 8,
): ArrayBuffer {
  const buf = new ArrayBuffer(OCTREE3D_OBLIQUE_MPR_UNIFORM_FLOATS * 4);
  const f32 = new Float32Array(buf);
  const u32 = new Uint32Array(buf);

  // 0: viewport
  f32[0] = Math.max(width, 1);
  f32[1] = Math.max(height, 1);
  f32[2] = plane.pixelSpacingUm;
  f32[3] = plane.slabThicknessUm;
  // 1: planeOriginUm
  f32[4] = plane.originUm[0];
  f32[5] = plane.originUm[1];
  f32[6] = plane.originUm[2];
  f32[7] = plane.slabSteps;
  // 2: planeAxisU
  f32[8] = plane.axisU[0];
  f32[9] = plane.axisU[1];
  f32[10] = plane.axisU[2];
  f32[11] = slabModeToInt(plane.slabMode);
  // 3: planeAxisV
  f32[12] = plane.axisV[0];
  f32[13] = plane.axisV[1];
  f32[14] = plane.axisV[2];
  f32[15] = Math.min(channels.length, OCTREE3D_MAX_CHANNELS);
  // 4: planeNormal
  f32[16] = plane.normal[0];
  f32[17] = plane.normal[1];
  f32[18] = plane.normal[2];
  f32[19] = plane.interpolation === 'nearest' ? 1 : 0;
  // 5: voxelUm
  f32[20] = plane.voxelUm[0];
  f32[21] = plane.voxelUm[1];
  f32[22] = plane.voxelUm[2];
  f32[23] = plane.outsideValue;
  // 6: volDims (u32)
  u32[24] = volDims[0] >>> 0;
  u32[25] = volDims[1] >>> 0;
  u32[26] = volDims[2] >>> 0;
  u32[27] = brickSize >>> 0;
  // 7: brickGrid (u32)
  u32[28] = brickGrid[0] >>> 0;
  u32[29] = brickGrid[1] >>> 0;
  u32[30] = brickGrid[2] >>> 0;
  u32[31] = maxLodDelta >>> 0;

  writeChannelTransfers(f32, 32, channels);
  return buf;
}
