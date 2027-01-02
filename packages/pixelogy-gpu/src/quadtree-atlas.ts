import type { ViewportCamera } from './types.js';

export const DEFAULT_TILE_SIZE = 512;
export const DEFAULT_MAX_VRAM_BYTES = 512 * 1024 * 1024; // 512 MiB
export const MAX_PYRAMID_CHANNELS = 40;

export type TilePixelFormat = 'u8' | 'u16' | 'f32';
export type TilePixelArray = Uint8Array | Uint16Array | Float32Array;

/** Canonical deterministic tile key: `${level}:${tx}:${ty}:${channel}`. */
export type TileKey = `${number}:${number}:${number}:${number}`;

export interface TileCoord {
  readonly level: number;
  readonly tx: number;
  readonly ty: number;
  /** Zero-based channel index (0..39). Defaults to 0 when omitted. */
  readonly channel?: number;
}

export interface PyramidLevelDescriptor {
  /** 0 = full native resolution; higher levels are progressively coarser. */
  readonly level: number;
  /** Pixel width at this pyramid level. */
  readonly width: number;
  /** Pixel height at this pyramid level. */
  readonly height: number;
  /** Downsample factor relative to level 0 (e.g., 1, 2, 4, 8, ...). */
  readonly downsample: number;
  /** Square tile dimension in pixels at this level (e.g., 256 or 512). */
  readonly tileSize: number;
  /** Number of tiles along X: ceil(width / tileSize). */
  readonly tilesX: number;
  /** Number of tiles along Y: ceil(height / tileSize). */
  readonly tilesY: number;
}

export type PyramidCamera = ViewportCamera &
  (
    | { readonly viewportWidth: number; readonly viewportHeight: number; readonly width?: number; readonly height?: number }
    | { readonly width: number; readonly height: number; readonly viewportWidth?: number; readonly viewportHeight?: number }
  );

export interface TileBounds {
  readonly minTx: number;
  readonly maxTx: number;
  readonly minTy: number;
  readonly maxTy: number;
  readonly width: number;
  readonly height: number;
}

export interface PrioritizedTile {
  readonly level: number;
  readonly tx: number;
  readonly ty: number;
  readonly channel: number;
  readonly key: TileKey;
  /** Squared distance in tile units from the continuous viewport center tile coordinate. */
  readonly distanceSq: number;
  /** Higher value means higher fetch priority (strictly monotonic with center-outward ordering). */
  readonly priority: number;
  /** True when the tile intersects the strict viewport; false for overscan prefetch halo tiles. */
  readonly inViewport: boolean;
}

export interface VirtualPyramidPlan {
  readonly level: PyramidLevelDescriptor;
  readonly tileSize: number;
  readonly overscan: number;
  /** Strict visible tile bounds (clamped to level extent; width/height = 0 if off-slide). */
  readonly viewportBounds: TileBounds;
  /** Visible + overscan tile bounds (clamped to level extent; width/height = 0 if off-slide). */
  readonly bounds: TileBounds;
  readonly centerTileX: number;
  readonly centerTileY: number;
  /** Center-outward ordered tiles (strict viewport tiles first, then overscan halo). */
  readonly tiles: readonly PrioritizedTile[];
  /** Coarse ancestor tiles (root-first) recommended to pin/prefetch for zero-flash fallback. */
  readonly fallbackAncestors: readonly Required<TileCoord>[];
}

export interface VisibleTilesOptions {
  /** Channels to enumerate (defaults to `[0]`). Supports up to 40 channels. */
  readonly channels?: readonly number[];
  /** Optional LOD bias in log2 units (0 = exact 1:1 texel threshold). */
  readonly lodBias?: number;
}

export interface ResidentSlotLookup {
  getSlot(key: TileKey): number | undefined;
}

export interface ResolvedTileFallback {
  readonly requested: Required<TileCoord>;
  readonly resolved: Required<TileCoord>;
  readonly resolvedKey: TileKey;
  /** Physical atlas layer index (0..capacity-1). */
  readonly slot: number;
  /** Number of pyramid levels coarser than requested (`0` = exact resident hit). */
  readonly levelDelta: number;
  /** Downsample ratio between resolved and requested levels (`1` = exact, `2`, `4`, `8`, ...). */
  readonly scaleFactor: number;
  /** Sub-tile UV X origin inside the resolved physical tile `[0, 1)`. */
  readonly uvOffsetX: number;
  /** Sub-tile UV Y origin inside the resolved physical tile `[0, 1)`. */
  readonly uvOffsetY: number;
  /** Sub-tile UV scale inside the resolved physical tile `(0, 1]`. */
  readonly uvScale: number;
  /** Integer sub-tile X index inside the resolved tile (`0 .. scaleFactor - 1`). */
  readonly subTileX: number;
  /** Integer sub-tile Y index inside the resolved tile (`0 .. scaleFactor - 1`). */
  readonly subTileY: number;
  readonly isExact: boolean;
}

export type PageTableEncoding = 'rgba16uint' | 'rgba32uint';

export interface PageTableBuffer {
  readonly encoding: PageTableEncoding;
  readonly data: Uint16Array | Uint32Array;
  readonly level: number;
  readonly channel: number;
  readonly originTileX: number;
  readonly originTileY: number;
  readonly width: number;
  readonly height: number;
  readonly exactCount: number;
  readonly fallbackCount: number;
  readonly missingCount: number;
}

export interface DecodedPageTableEntry {
  readonly resident: boolean;
  readonly slot: number;
  readonly scaleFactor: number;
  readonly levelDelta: number;
  readonly subTileX: number;
  readonly subTileY: number;
  readonly uvOffsetX: number;
  readonly uvOffsetY: number;
  readonly uvScale: number;
}

export interface LruAtlasAllocatorOptions {
  /** Tile width/height in pixels (default 512). */
  readonly tileSize?: number;
  /** Pixel format per channel sample (default `'u16'`). */
  readonly format?: TilePixelFormat;
  /** Maximum VRAM budget in bytes for the physical tile atlas (default 512 MiB). */
  readonly maxVramBytes?: number;
  /** Optional GPU layer ceiling (e.g., WebGPU `maxTextureArrayLayers`, default Infinity). */
  readonly maxSlots?: number;
  /** Number of channels packed per physical slot (default 1). */
  readonly channelsPerSlot?: number;
}

export interface AtlasSlotRecord {
  readonly key: TileKey;
  readonly coord: Required<TileCoord>;
  readonly slot: number;
  readonly pinned: boolean;
  readonly lastAccessTick: number;
  readonly byteSize: number;
}

export interface AtlasEviction {
  readonly key: TileKey;
  readonly coord: Required<TileCoord>;
  readonly slot: number;
}

export interface AtlasAllocationResult {
  readonly slot: number;
  readonly reused: boolean;
  readonly evicted: AtlasEviction | null;
}

export interface AtlasVramStats {
  readonly capacity: number;
  readonly usedSlots: number;
  readonly freeSlots: number;
  readonly pinnedSlots: number;
  readonly bytesPerSlot: number;
  readonly usedVramBytes: number;
  readonly maxVramBytes: number;
  readonly hits: number;
  readonly misses: number;
  readonly evictions: number;
}

export interface TileDataPayload {
  readonly coord: Required<TileCoord>;
  readonly width: number;
  readonly height: number;
  readonly format: TilePixelFormat;
  readonly data: TilePixelArray;
  readonly sourceUrl?: string;
}

export interface PyramidTileSource {
  buildUrl(coord: TileCoord, tileSize: number): string;
  fetchTile(coord: TileCoord, tileSize: number, signal?: AbortSignal): Promise<TileDataPayload>;
}

export interface HttpPyramidTileSourceOptions {
  /** Slide / image asset identifier interpolated into `{assetId}`. */
  readonly assetId: string;
  /** Base URL prefix (default `'bioimg://localhost/pyramid'`). Supports `bioimg://`, `http://`, `https://`. */
  readonly baseUrl?: string;
  /** Expected pixel format when decoding raw tile payloads (default `'u16'`). */
  readonly format?: TilePixelFormat;
  /**
   * Whether to append `&channel={ch}` to tile URLs:
   * - `'auto'` (default): omits `channel` for channel 0, appends `&channel=N` for `N > 0`
   * - `'always'`: always appends `&channel=N`
   * - `'never'`: never appends `channel`
   */
  readonly includeChannelParam?: 'auto' | 'always' | 'never';
  /** Optional custom HTTP headers (e.g., auth or cache control). */
  readonly headers?: Readonly<Record<string, string>>;
  /** Injectable fetch implementation (defaults to `globalThis.fetch`). */
  readonly fetchImpl?: typeof fetch;
  /** Optional custom payload decoder for compressed/containerized responses (e.g. PNG/WebP/LZ4/Zarr). */
  readonly decode?: (
    buffer: ArrayBuffer,
    coord: Required<TileCoord>,
    tileSize: number,
    format: TilePixelFormat,
    response: Response,
  ) => TileDataPayload;
}

export interface QuadtreeTileAtlasOptions {
  /** Full native slide width in pixels (e.g. up to 1,000,000+). */
  readonly width: number;
  /** Full native slide height in pixels (e.g. up to 1,000,000+). */
  readonly height: number;
  /** Number of channels (1..40, default 1). */
  readonly channels?: number;
  /** Tile width/height in pixels (default 512). */
  readonly tileSize?: number;
  /** Pixel format (`'u8' | 'u16' | 'f32'`, default `'u16'`). */
  readonly format?: TilePixelFormat;
  /** Optional explicit pyramid levels (auto-built dyadically if omitted). */
  readonly levels?: readonly PyramidLevelDescriptor[];
  /** Physical atlas VRAM ceiling in bytes (default 512 MiB). */
  readonly maxVramBytes?: number;
  /** Optional GPU texture array layer limit. */
  readonly maxSlots?: number;
  /** Optional tile fetcher abstraction (`bioimg://` or HTTP). */
  readonly source?: PyramidTileSource;
  /** Automatically pin coarsest root tile(s) on insert to prevent blank flashes (default true). */
  readonly pinRootTiles?: boolean;
  /** Maximum concurrent tile fetches during `requestVisibleTiles` (default 8). */
  readonly maxConcurrentFetches?: number;
  /** Optional callback invoked whenever a tile payload is assigned to a physical atlas slot. */
  readonly onUploadSlot?: (slot: number, payload: TileDataPayload) => void;
  /** Optional callback invoked whenever a physical atlas slot is evicted. */
  readonly onEvictSlot?: (eviction: AtlasEviction) => void;
}

export interface TileStreamingReport {
  readonly requested: number;
  readonly alreadyResident: number;
  readonly started: number;
  readonly completed: number;
  readonly cancelled: number;
  readonly failed: number;
}

function assertPositiveInt(value: number, name: string): void {
  if (!Number.isSafeInteger(value) || value <= 0) {
    throw new RangeError(`Expected ${name} to be a positive safe integer, got ${value}`);
  }
}

function assertNonNegativeInt(value: number, name: string): void {
  if (!Number.isSafeInteger(value) || value < 0) {
    throw new RangeError(`Expected ${name} to be a non-negative safe integer, got ${value}`);
  }
}

export function bytesPerSample(format: TilePixelFormat): number {
  switch (format) {
    case 'u8':
      return 1;
    case 'u16':
      return 2;
    case 'f32':
      return 4;
  }
}

export function normalizeTileCoord(coord: TileCoord): Required<TileCoord> {
  assertNonNegativeInt(coord.level, 'level');
  assertNonNegativeInt(coord.tx, 'tx');
  assertNonNegativeInt(coord.ty, 'ty');
  const channel = coord.channel ?? 0;
  assertNonNegativeInt(channel, 'channel');
  if (channel >= MAX_PYRAMID_CHANNELS) {
    throw new RangeError(`Channel ${channel} exceeds maximum supported channels (${MAX_PYRAMID_CHANNELS})`);
  }
  return { level: coord.level, tx: coord.tx, ty: coord.ty, channel };
}

export function tileKey(coord: TileCoord): TileKey {
  const c = normalizeTileCoord(coord);
  return `${c.level}:${c.tx}:${c.ty}:${c.channel}`;
}

export function parseTileKey(key: TileKey): Required<TileCoord> {
  const parts = key.split(':');
  if (parts.length !== 4) {
    throw new RangeError(`Invalid TileKey: ${key}`);
  }
  const level = Number(parts[0]);
  const tx = Number(parts[1]);
  const ty = Number(parts[2]);
  const channel = Number(parts[3]);
  return normalizeTileCoord({ level, tx, ty, channel });
}

/**
 * Generate a standard dyadic 2D image pyramid from native level 0 up to the single-tile root overview.
 * Supports arbitrary gigapixel dimensions (e.g. 1,000,000 x 1,000,000 px).
 */
export function buildPyramidLevels(
  width: number,
  height: number,
  tileSize = DEFAULT_TILE_SIZE,
  maxLevels?: number,
): PyramidLevelDescriptor[] {
  assertPositiveInt(width, 'width');
  assertPositiveInt(height, 'height');
  assertPositiveInt(tileSize, 'tileSize');
  if (maxLevels !== undefined) assertPositiveInt(maxLevels, 'maxLevels');

  const levels: PyramidLevelDescriptor[] = [];
  let level = 0;
  let downsample = 1;

  for (;;) {
    const levelWidth = Math.max(1, Math.ceil(width / downsample));
    const levelHeight = Math.max(1, Math.ceil(height / downsample));
    const tilesX = Math.max(1, Math.ceil(levelWidth / tileSize));
    const tilesY = Math.max(1, Math.ceil(levelHeight / tileSize));

    levels.push({
      level,
      width: levelWidth,
      height: levelHeight,
      downsample,
      tileSize,
      tilesX,
      tilesY,
    });

    if ((tilesX === 1 && tilesY === 1) || (maxLevels !== undefined && levels.length >= maxLevels)) {
      break;
    }
    level += 1;
    downsample *= 2;
  }

  return levels;
}

function sortLevelsAscending(levels: readonly PyramidLevelDescriptor[]): PyramidLevelDescriptor[] {
  if (levels.length === 0) {
    throw new RangeError('Expected at least one PyramidLevelDescriptor');
  }
  return [...levels].sort((a, b) => a.downsample - b.downsample || a.level - b.level);
}

/**
 * Choose the coarsest pyramid level whose downsample does not undersample the viewport zoom.
 * Guarantees crisp >= 1:1 texel-to-pixel density whenever a sufficiently fine level exists.
 */
export function selectPyramidLevel(
  zoom: number,
  levels: readonly PyramidLevelDescriptor[],
  lodBias = 0,
): PyramidLevelDescriptor {
  if (!Number.isFinite(zoom) || zoom <= 0) {
    throw new RangeError(`Expected positive finite zoom, got ${zoom}`);
  }
  if (!Number.isFinite(lodBias)) {
    throw new RangeError(`Expected finite lodBias, got ${lodBias}`);
  }
  const sorted = sortLevelsAscending(levels);
  const idealDownsample = Math.max(1, (1 / zoom) * Math.pow(2, lodBias));

  let chosen = sorted[0]!;
  for (let i = 1; i < sorted.length; i++) {
    const candidate = sorted[i]!;
    if (candidate.downsample <= idealDownsample + 1e-9) {
      chosen = candidate;
    } else {
      break;
    }
  }
  return chosen;
}

function resolveViewportDims(camera: PyramidCamera): { vpW: number; vpH: number } {
  const vpW = camera.viewportWidth ?? camera.width;
  const vpH = camera.viewportHeight ?? camera.height;
  if (
    !Number.isFinite(camera.panX) ||
    !Number.isFinite(camera.panY) ||
    !Number.isFinite(camera.zoom) ||
    camera.zoom <= 0 ||
    vpW === undefined ||
    vpH === undefined ||
    !Number.isFinite(vpW) ||
    !Number.isFinite(vpH) ||
    vpW <= 0 ||
    vpH <= 0
  ) {
    throw new RangeError('Invalid PyramidCamera viewport or transform');
  }
  return { vpW, vpH };
}

function emptyBounds(): TileBounds {
  return { minTx: 0, maxTx: -1, minTy: 0, maxTy: -1, width: 0, height: 0 };
}

function clampBounds(minTx: number, maxTx: number, minTy: number, maxTy: number, tilesX: number, tilesY: number): TileBounds {
  const cMinTx = Math.max(0, minTx);
  const cMaxTx = Math.min(tilesX - 1, maxTx);
  const cMinTy = Math.max(0, minTy);
  const cMaxTy = Math.min(tilesY - 1, maxTy);
  if (cMinTx > cMaxTx || cMinTy > cMaxTy) {
    return emptyBounds();
  }
  return {
    minTx: cMinTx,
    maxTx: cMaxTx,
    minTy: cMinTy,
    maxTy: cMaxTy,
    width: cMaxTx - cMinTx + 1,
    height: cMaxTy - cMinTy + 1,
  };
}

/**
 * Enumerate visible + overscan tiles for any camera viewport, prioritized center-outward.
 * In-viewport tiles always precede overscan halo tiles; ties break deterministically by `(ty, tx, channel)`.
 */
export function computeVisibleTiles(
  camera: PyramidCamera,
  levels: readonly PyramidLevelDescriptor[],
  tileSize?: number,
  overscan = 1,
  options?: VisibleTilesOptions,
): VirtualPyramidPlan {
  const { vpW, vpH } = resolveViewportDims(camera);
  assertNonNegativeInt(overscan, 'overscan');
  if (tileSize !== undefined) assertPositiveInt(tileSize, 'tileSize');

  const sortedLevels = sortLevelsAscending(levels);
  const selected = selectPyramidLevel(camera.zoom, sortedLevels, options?.lodBias ?? 0);
  const effectiveTileSize = tileSize ?? selected.tileSize;
  const tilesX = Math.max(1, Math.ceil(selected.width / effectiveTileSize));
  const tilesY = Math.max(1, Math.ceil(selected.height / effectiveTileSize));
  const level: PyramidLevelDescriptor =
    effectiveTileSize === selected.tileSize
      ? selected
      : { ...selected, tileSize: effectiveTileSize, tilesX, tilesY };

  const channels = options?.channels ?? [0];
  if (channels.length === 0 || channels.length > MAX_PYRAMID_CHANNELS) {
    throw new RangeError(`Expected 1..${MAX_PYRAMID_CHANNELS} channels, got ${channels.length}`);
  }
  for (const ch of channels) {
    assertNonNegativeInt(ch, 'channel');
    if (ch >= MAX_PYRAMID_CHANNELS) {
      throw new RangeError(`Channel ${ch} exceeds maximum (${MAX_PYRAMID_CHANNELS - 1})`);
    }
  }

  // Screen [0..vpW, 0..vpH] -> level-0 native pixels -> selected level pixels.
  const d = level.downsample;
  const lx0 = (0 - camera.panX) / camera.zoom / d;
  const ly0 = (0 - camera.panY) / camera.zoom / d;
  const lx1 = (vpW - camera.panX) / camera.zoom / d;
  const ly1 = (vpH - camera.panY) / camera.zoom / d;

  const rawMinTx = Math.floor(lx0 / effectiveTileSize);
  const rawMaxTx = Math.max(rawMinTx, Math.ceil((lx1 - 1e-9) / effectiveTileSize) - 1);
  const rawMinTy = Math.floor(ly0 / effectiveTileSize);
  const rawMaxTy = Math.max(rawMinTy, Math.ceil((ly1 - 1e-9) / effectiveTileSize) - 1);

  const viewportBounds = clampBounds(rawMinTx, rawMaxTx, rawMinTy, rawMaxTy, tilesX, tilesY);
  const bounds = clampBounds(
    rawMinTx - overscan,
    rawMaxTx + overscan,
    rawMinTy - overscan,
    rawMaxTy + overscan,
    tilesX,
    tilesY,
  );

  const centerTileX = ((lx0 + lx1) * 0.5) / effectiveTileSize;
  const centerTileY = ((ly0 + ly1) * 0.5) / effectiveTileSize;

  const tiles: PrioritizedTile[] = [];
  if (bounds.width > 0 && bounds.height > 0) {
    for (let ty = bounds.minTy; ty <= bounds.maxTy; ty++) {
      const dy = ty + 0.5 - centerTileY;
      const inY = ty >= rawMinTy && ty <= rawMaxTy;
      for (let tx = bounds.minTx; tx <= bounds.maxTx; tx++) {
        const dx = tx + 0.5 - centerTileX;
        const distanceSq = dx * dx + dy * dy;
        const inViewport = inY && tx >= rawMinTx && tx <= rawMaxTx;
        const priority = (inViewport ? 1.0 : 0.25) / (1.0 + distanceSq);
        for (const channel of channels) {
          tiles.push({
            level: level.level,
            tx,
            ty,
            channel,
            key: `${level.level}:${tx}:${ty}:${channel}`,
            distanceSq,
            priority,
            inViewport,
          });
        }
      }
    }

    tiles.sort((a, b) => {
      if (a.inViewport !== b.inViewport) return a.inViewport ? -1 : 1;
      const distDiff = a.distanceSq - b.distanceSq;
      if (Math.abs(distDiff) > 1e-9) return distDiff;
      if (a.ty !== b.ty) return a.ty - b.ty;
      if (a.tx !== b.tx) return a.tx - b.tx;
      return a.channel - b.channel;
    });
  }

  // Collect coarse fallback ancestors (coarsest root first) covering the viewport center/bounds.
  const fallbackAncestors: Required<TileCoord>[] = [];
  const seenAncestors = new Set<TileKey>();
  const coarsestFirst = [...sortedLevels].filter((l) => l.downsample > level.downsample).reverse();
  if (viewportBounds.width > 0 && viewportBounds.height > 0) {
    for (const ancestorLevel of coarsestFirst) {
      const ratio = ancestorLevel.downsample / level.downsample;
      const aMinTx = Math.max(
        0,
        Math.min(ancestorLevel.tilesX - 1, Math.floor((viewportBounds.minTx * effectiveTileSize) / ratio / ancestorLevel.tileSize)),
      );
      const aMaxTx = Math.max(
        0,
        Math.min(ancestorLevel.tilesX - 1, Math.floor((viewportBounds.maxTx * effectiveTileSize) / ratio / ancestorLevel.tileSize)),
      );
      const aMinTy = Math.max(
        0,
        Math.min(ancestorLevel.tilesY - 1, Math.floor((viewportBounds.minTy * effectiveTileSize) / ratio / ancestorLevel.tileSize)),
      );
      const aMaxTy = Math.max(
        0,
        Math.min(ancestorLevel.tilesY - 1, Math.floor((viewportBounds.maxTy * effectiveTileSize) / ratio / ancestorLevel.tileSize)),
      );
      for (let ty = aMinTy; ty <= aMaxTy; ty++) {
        for (let tx = aMinTx; tx <= aMaxTx; tx++) {
          for (const channel of channels) {
            const coord: Required<TileCoord> = { level: ancestorLevel.level, tx, ty, channel };
            const key = tileKey(coord);
            if (!seenAncestors.has(key)) {
              seenAncestors.add(key);
              fallbackAncestors.push(coord);
            }
          }
        }
      }
    }
  }

  return {
    level,
    tileSize: effectiveTileSize,
    overscan,
    viewportBounds,
    bounds,
    centerTileX,
    centerTileY,
    tiles,
    fallbackAncestors,
  };
}

function lookupSlot(
  resident: ResidentSlotLookup | ReadonlyMap<TileKey, number> | ((key: TileKey) => number | undefined),
  key: TileKey,
): number | undefined {
  if (typeof resident === 'function') return resident(key);
  if ('getSlot' in resident) return resident.getSlot(key);
  return resident.get(key);
}

/**
 * Resolve a requested tile coordinate to the finest resident ancestor tile in the pyramid.
 * Walks coarse-to-fine fallback levels so panning/zooming never flashes blank while high-res tiles stream.
 */
export function resolveTileWithFallback(
  coord: TileCoord,
  levels: readonly PyramidLevelDescriptor[],
  resident: ResidentSlotLookup | ReadonlyMap<TileKey, number> | ((key: TileKey) => number | undefined),
  touchOnHit?: (key: TileKey) => void,
): ResolvedTileFallback | null {
  const requested = normalizeTileCoord(coord);
  const sorted = sortLevelsAscending(levels);
  const startIdx = sorted.findIndex((l) => l.level === requested.level);
  if (startIdx < 0) {
    throw new RangeError(`Unknown pyramid level ${requested.level}`);
  }
  const reqLevel = sorted[startIdx]!;
  if (requested.tx >= reqLevel.tilesX || requested.ty >= reqLevel.tilesY) {
    return null;
  }

  for (let i = startIdx; i < sorted.length; i++) {
    const candLevel = sorted[i]!;
    const scaleFactor = candLevel.downsample / reqLevel.downsample;
    const reqOriginPxX = requested.tx * reqLevel.tileSize;
    const reqOriginPxY = requested.ty * reqLevel.tileSize;
    const candPxX = reqOriginPxX / scaleFactor;
    const candPxY = reqOriginPxY / scaleFactor;

    const ptx = Math.max(0, Math.min(candLevel.tilesX - 1, Math.floor(candPxX / candLevel.tileSize)));
    const pty = Math.max(0, Math.min(candLevel.tilesY - 1, Math.floor(candPxY / candLevel.tileSize)));
    const candCoord: Required<TileCoord> = {
      level: candLevel.level,
      tx: ptx,
      ty: pty,
      channel: requested.channel,
    };
    const candKey = tileKey(candCoord);
    const slot = lookupSlot(resident, candKey);

    if (slot !== undefined) {
      touchOnHit?.(candKey);
      const uvOffsetX = (candPxX - ptx * candLevel.tileSize) / candLevel.tileSize;
      const uvOffsetY = (candPxY - pty * candLevel.tileSize) / candLevel.tileSize;
      const uvScale = reqLevel.tileSize / (scaleFactor * candLevel.tileSize);
      const effectiveScale = Math.max(1, Math.round(1 / uvScale));
      const subTileX = Math.max(0, Math.min(effectiveScale - 1, Math.floor(uvOffsetX * effectiveScale + 1e-6)));
      const subTileY = Math.max(0, Math.min(effectiveScale - 1, Math.floor(uvOffsetY * effectiveScale + 1e-6)));

      return {
        requested,
        resolved: candCoord,
        resolvedKey: candKey,
        slot,
        levelDelta: i - startIdx,
        scaleFactor: effectiveScale,
        uvOffsetX,
        uvOffsetY,
        uvScale,
        subTileX,
        subTileY,
        isExact: i === startIdx,
      };
    }
  }

  return null;
}

/**
 * Deterministic O(1) LRU physical slot allocator bounded by a strict VRAM byte budget.
 * Uses Map insertion order (head = LRU, tail = MRU) and supports pinning coarse root tiles.
 */
export class LruAtlasAllocator implements ResidentSlotLookup {
  readonly tileSize: number;
  readonly format: TilePixelFormat;
  readonly channelsPerSlot: number;
  readonly bytesPerSlot: number;
  readonly maxVramBytes: number;
  readonly capacity: number;

  private readonly entries = new Map<TileKey, AtlasSlotRecord>();
  private readonly freeSlots: number[] = [];
  private tick = 0;
  private hits = 0;
  private misses = 0;
  private evictions = 0;

  constructor(options: LruAtlasAllocatorOptions = {}) {
    this.tileSize = options.tileSize ?? DEFAULT_TILE_SIZE;
    this.format = options.format ?? 'u16';
    this.channelsPerSlot = options.channelsPerSlot ?? 1;
    this.maxVramBytes = options.maxVramBytes ?? DEFAULT_MAX_VRAM_BYTES;

    assertPositiveInt(this.tileSize, 'tileSize');
    assertPositiveInt(this.channelsPerSlot, 'channelsPerSlot');
    if (this.channelsPerSlot > MAX_PYRAMID_CHANNELS) {
      throw new RangeError(`channelsPerSlot (${this.channelsPerSlot}) exceeds ${MAX_PYRAMID_CHANNELS}`);
    }
    if (!Number.isFinite(this.maxVramBytes) || this.maxVramBytes <= 0) {
      throw new RangeError(`Expected positive maxVramBytes, got ${this.maxVramBytes}`);
    }

    this.bytesPerSlot = this.tileSize * this.tileSize * bytesPerSample(this.format) * this.channelsPerSlot;
    const vramCapacity = Math.floor(this.maxVramBytes / this.bytesPerSlot);
    const maxSlots = options.maxSlots ?? Number.POSITIVE_INFINITY;
    if (maxSlots !== Number.POSITIVE_INFINITY) {
      assertPositiveInt(maxSlots, 'maxSlots');
    }
    this.capacity = Math.min(vramCapacity, maxSlots);
    if (this.capacity < 1) {
      throw new RangeError(
        `VRAM budget (${this.maxVramBytes} bytes) cannot hold even one tile slot (${this.bytesPerSlot} bytes)`,
      );
    }

    // Push in reverse so first allocations assign physical slots 0, 1, 2, ... deterministically.
    for (let s = this.capacity - 1; s >= 0; s--) {
      this.freeSlots.push(s);
    }
  }

  get size(): number {
    return this.entries.size;
  }

  has(key: TileKey): boolean {
    return this.entries.has(key);
  }

  /** Side-effect-free physical slot lookup (does not alter LRU recency). */
  getSlot(key: TileKey): number | undefined {
    return this.entries.get(key)?.slot;
  }

  getRecord(key: TileKey): AtlasSlotRecord | undefined {
    return this.entries.get(key);
  }

  /** Mark a resident tile as most-recently-used. Returns its slot or undefined if absent. */
  touch(key: TileKey): number | undefined {
    const existing = this.entries.get(key);
    if (!existing) return undefined;
    this.entries.delete(key);
    const updated: AtlasSlotRecord = { ...existing, lastAccessTick: ++this.tick };
    this.entries.set(key, updated);
    return updated.slot;
  }

  /** Prevent a resident tile (such as the coarsest root overview) from being evicted. */
  pin(key: TileKey): boolean {
    const existing = this.entries.get(key);
    if (!existing) return false;
    if (existing.pinned) return true;
    const updated: AtlasSlotRecord = { ...existing, pinned: true, lastAccessTick: ++this.tick };
    this.entries.delete(key);
    this.entries.set(key, updated);
    return true;
  }

  unpin(key: TileKey): boolean {
    const existing = this.entries.get(key);
    if (!existing) return false;
    if (!existing.pinned) return true;
    const updated: AtlasSlotRecord = { ...existing, pinned: false, lastAccessTick: ++this.tick };
    this.entries.delete(key);
    this.entries.set(key, updated);
    return true;
  }

  /**
   * Allocate or reuse a physical slot for a tile key, evicting the least-recently-used
   * unpinned tile when the VRAM ceiling has been reached.
   */
  allocate(keyOrCoord: TileKey | TileCoord, pin = false): AtlasAllocationResult {
    const key = typeof keyOrCoord === 'string' ? keyOrCoord : tileKey(keyOrCoord);
    const coord = typeof keyOrCoord === 'string' ? parseTileKey(keyOrCoord) : normalizeTileCoord(keyOrCoord);

    const existing = this.entries.get(key);
    if (existing) {
      this.hits += 1;
      this.entries.delete(key);
      this.entries.set(key, {
        ...existing,
        pinned: existing.pinned || pin,
        lastAccessTick: ++this.tick,
      });
      return { slot: existing.slot, reused: true, evicted: null };
    }

    this.misses += 1;
    let slot: number;
    let evicted: AtlasEviction | null = null;

    if (this.freeSlots.length > 0) {
      slot = this.freeSlots.pop()!;
    } else {
      const victim = this.findLruEvictable();
      if (!victim) {
        throw new RangeError('All physical atlas slots are pinned; cannot evict to satisfy allocation');
      }
      this.entries.delete(victim.key);
      this.evictions += 1;
      slot = victim.slot;
      evicted = { key: victim.key, coord: victim.coord, slot: victim.slot };
    }

    this.entries.set(key, {
      key,
      coord,
      slot,
      pinned: pin,
      lastAccessTick: ++this.tick,
      byteSize: this.bytesPerSlot,
    });

    return { slot, reused: false, evicted };
  }

  private findLruEvictable(): AtlasSlotRecord | undefined {
    for (const record of this.entries.values()) {
      if (!record.pinned) return record;
    }
    return undefined;
  }

  /** Explicitly evict up to `count` least-recently-used unpinned tiles. */
  evictLru(count = 1): AtlasEviction[] {
    assertNonNegativeInt(count, 'count');
    const removed: AtlasEviction[] = [];
    for (let i = 0; i < count; i++) {
      const victim = this.findLruEvictable();
      if (!victim) break;
      this.entries.delete(victim.key);
      this.freeSlots.push(victim.slot);
      this.evictions += 1;
      removed.push({ key: victim.key, coord: victim.coord, slot: victim.slot });
    }
    return removed;
  }

  release(key: TileKey): AtlasEviction | null {
    const existing = this.entries.get(key);
    if (!existing) return null;
    this.entries.delete(key);
    this.freeSlots.push(existing.slot);
    return { key: existing.key, coord: existing.coord, slot: existing.slot };
  }

  clear(): void {
    this.entries.clear();
    this.freeSlots.length = 0;
    for (let s = this.capacity - 1; s >= 0; s--) {
      this.freeSlots.push(s);
    }
    this.tick = 0;
  }

  /** Resident keys in LRU -> MRU order. */
  keys(): TileKey[] {
    return [...this.entries.keys()];
  }

  stats(): AtlasVramStats {
    let pinnedSlots = 0;
    for (const record of this.entries.values()) {
      if (record.pinned) pinnedSlots += 1;
    }
    return {
      capacity: this.capacity,
      usedSlots: this.entries.size,
      freeSlots: this.freeSlots.length,
      pinnedSlots,
      bytesPerSlot: this.bytesPerSlot,
      usedVramBytes: this.entries.size * this.bytesPerSlot,
      maxVramBytes: this.maxVramBytes,
      hits: this.hits,
      misses: this.misses,
      evictions: this.evictions,
    };
  }
}

export interface BuildPageTableOptions {
  readonly encoding?: PageTableEncoding;
  readonly channel?: number;
  /** Optional hook to mark resolved tiles (including fallbacks) as recently used. */
  readonly touchOnHit?: (key: TileKey) => void;
}

/**
 * Build an exact RGBA16U (`Uint16Array`) or RGBA32U (`Uint32Array`) indirection texture
 * covering `plan.bounds` for GPU shaders (`pageTable: texture_2d<u32>`).
 *
 * Texel layout `(r, g, b, a)`:
 * - `r = 0`: unmapped / missing tile
 * - `r > 0`: `slot = r - 1`, `g = scaleFactor` (`1` = exact, `2^k` = fallback), `b = subTileX`, `a = subTileY`
 */
export function buildPageTableTextureData(
  plan: VirtualPyramidPlan,
  levels: readonly PyramidLevelDescriptor[],
  resident: ResidentSlotLookup | ReadonlyMap<TileKey, number> | ((key: TileKey) => number | undefined),
  options: BuildPageTableOptions = {},
): PageTableBuffer {
  const encoding = options.encoding ?? 'rgba16uint';
  const channel = options.channel ?? 0;
  assertNonNegativeInt(channel, 'channel');

  const { bounds, level } = plan;
  const width = Math.max(0, bounds.width);
  const height = Math.max(0, bounds.height);
  const totalTexels = width * height;
  const data = encoding === 'rgba16uint' ? new Uint16Array(totalTexels * 4) : new Uint32Array(totalTexels * 4);
  const maxChannelValue = encoding === 'rgba16uint' ? 0xffff : 0xffffffff;

  let exactCount = 0;
  let fallbackCount = 0;
  let missingCount = 0;

  if (width > 0 && height > 0) {
    for (let dy = 0; dy < height; dy++) {
      const ty = bounds.minTy + dy;
      for (let dx = 0; dx < width; dx++) {
        const tx = bounds.minTx + dx;
        const resolved = resolveTileWithFallback(
          { level: level.level, tx, ty, channel },
          levels,
          resident,
          options.touchOnHit,
        );
        const offset = (dy * width + dx) * 4;

        if (!resolved) {
          data[offset] = 0;
          data[offset + 1] = 0;
          data[offset + 2] = 0;
          data[offset + 3] = 0;
          missingCount += 1;
          continue;
        }

        const encodedSlot = resolved.slot + 1;
        if (
          encodedSlot > maxChannelValue ||
          resolved.scaleFactor > maxChannelValue ||
          resolved.subTileX > maxChannelValue ||
          resolved.subTileY > maxChannelValue
        ) {
          throw new RangeError(
            `Page table value overflows ${encoding} (slot=${resolved.slot}, scaleFactor=${resolved.scaleFactor}); use 'rgba32uint'`,
          );
        }

        data[offset] = encodedSlot;
        data[offset + 1] = resolved.scaleFactor;
        data[offset + 2] = resolved.subTileX;
        data[offset + 3] = resolved.subTileY;

        if (resolved.isExact) exactCount += 1;
        else fallbackCount += 1;
      }
    }
  }

  return {
    encoding,
    data,
    level: level.level,
    channel,
    originTileX: width > 0 ? bounds.minTx : 0,
    originTileY: height > 0 ? bounds.minTy : 0,
    width,
    height,
    exactCount,
    fallbackCount,
    missingCount,
  };
}

/** Decode a single `(localX, localY)` texel from a page-table buffer built by `buildPageTableTextureData`. */
export function decodePageTableEntry(
  table: Pick<PageTableBuffer, 'data' | 'width' | 'height'>,
  localX: number,
  localY: number,
): DecodedPageTableEntry {
  if (localX < 0 || localY < 0 || localX >= table.width || localY >= table.height) {
    throw new RangeError(`Page table coord (${localX}, ${localY}) out of bounds (${table.width}x${table.height})`);
  }
  const offset = (localY * table.width + localX) * 4;
  const r = table.data[offset] ?? 0;
  if (r === 0) {
    return {
      resident: false,
      slot: -1,
      scaleFactor: 0,
      levelDelta: -1,
      subTileX: 0,
      subTileY: 0,
      uvOffsetX: 0,
      uvOffsetY: 0,
      uvScale: 0,
    };
  }
  const scaleFactor = Math.max(1, table.data[offset + 1] ?? 1);
  const subTileX = table.data[offset + 2] ?? 0;
  const subTileY = table.data[offset + 3] ?? 0;
  const uvScale = 1 / scaleFactor;
  return {
    resident: true,
    slot: r - 1,
    scaleFactor,
    levelDelta: Math.round(Math.log2(scaleFactor)),
    subTileX,
    subTileY,
    uvOffsetX: subTileX * uvScale,
    uvOffsetY: subTileY * uvScale,
    uvScale,
  };
}

function decodeRawTileBuffer(
  buffer: ArrayBuffer,
  coord: Required<TileCoord>,
  tileSize: number,
  format: TilePixelFormat,
  response: Response,
  sourceUrl: string,
): TileDataPayload {
  const sampleBytes = bytesPerSample(format);
  const headerW = Number(response.headers?.get?.('x-tile-width') ?? 0);
  const headerH = Number(response.headers?.get?.('x-tile-height') ?? 0);
  const srcWidth = headerW > 0 ? headerW : tileSize;
  const srcHeight = headerH > 0 ? headerH : tileSize;
  const expectedSrcBytes = srcWidth * srcHeight * sampleBytes;

  if (buffer.byteLength !== expectedSrcBytes) {
    throw new RangeError(
      `Tile payload byte length mismatch for ${sourceUrl}: expected ${expectedSrcBytes} bytes (${srcWidth}x${srcHeight} ${format}), got ${buffer.byteLength}`,
    );
  }

  const wrapView = (buf: ArrayBuffer): TilePixelArray => {
    switch (format) {
      case 'u8':
        return new Uint8Array(buf);
      case 'u16':
        return new Uint16Array(buf);
      case 'f32':
        return new Float32Array(buf);
    }
  };

  if (srcWidth === tileSize && srcHeight === tileSize) {
    return {
      coord,
      width: tileSize,
      height: tileSize,
      format,
      data: wrapView(buffer),
      sourceUrl,
    };
  }

  // Pad partial edge tiles into a full tileSize x tileSize physical atlas slot.
  const src = wrapView(buffer);
  const padded =
    format === 'u8'
      ? new Uint8Array(tileSize * tileSize)
      : format === 'u16'
        ? new Uint16Array(tileSize * tileSize)
        : new Float32Array(tileSize * tileSize);

  for (let y = 0; y < srcHeight; y++) {
    padded.set(src.subarray(y * srcWidth, (y + 1) * srcWidth), y * tileSize);
  }
  return {
    coord,
    width: tileSize,
    height: tileSize,
    format,
    data: padded,
    sourceUrl,
  };
}

/**
 * Clean `bioimg://` and HTTP(S) pyramid tile source.
 * Default URL pattern: `bioimg://localhost/pyramid/{assetId}/{level}/{tx}/{ty}?tile_size=512`.
 */
export class HttpPyramidTileSource implements PyramidTileSource {
  readonly assetId: string;
  readonly baseUrl: string;
  readonly format: TilePixelFormat;
  readonly includeChannelParam: 'auto' | 'always' | 'never';
  private readonly headers?: Readonly<Record<string, string>>;
  private readonly fetchImpl: typeof fetch;
  private readonly customDecode?: HttpPyramidTileSourceOptions['decode'];

  constructor(options: HttpPyramidTileSourceOptions) {
    if (!options.assetId.trim()) {
      throw new RangeError('Expected non-empty assetId');
    }
    this.assetId = options.assetId;
    this.baseUrl = (options.baseUrl ?? 'bioimg://localhost/pyramid').replace(/\/+$/, '');
    this.format = options.format ?? 'u16';
    this.includeChannelParam = options.includeChannelParam ?? 'auto';
    this.headers = options.headers;
    this.fetchImpl = options.fetchImpl ?? globalThis.fetch;
    this.customDecode = options.decode;
  }

  buildUrl(coord: TileCoord, tileSize = DEFAULT_TILE_SIZE): string {
    const c = normalizeTileCoord(coord);
    assertPositiveInt(tileSize, 'tileSize');
    const encodedAsset = encodeURIComponent(this.assetId);
    const base = `${this.baseUrl}/${encodedAsset}/${c.level}/${c.tx}/${c.ty}?tile_size=${tileSize}`;
    if (
      this.includeChannelParam === 'always' ||
      (this.includeChannelParam === 'auto' && c.channel > 0)
    ) {
      return `${base}&channel=${c.channel}`;
    }
    return base;
  }

  async fetchTile(coord: TileCoord, tileSize = DEFAULT_TILE_SIZE, signal?: AbortSignal): Promise<TileDataPayload> {
    const c = normalizeTileCoord(coord);
    const url = this.buildUrl(c, tileSize);
    if (typeof this.fetchImpl !== 'function') {
      throw new Error(`No fetch implementation available to load ${url}`);
    }
    const response = await this.fetchImpl(url, {
      method: 'GET',
      headers: this.headers,
      signal,
    });
    if (!response.ok) {
      throw new Error(`Failed to fetch pyramid tile ${url}: HTTP ${response.status} ${response.statusText}`);
    }
    const buffer = await response.arrayBuffer();
    if (this.customDecode) {
      return this.customDecode(buffer, c, tileSize, this.format, response);
    }
    return decodeRawTileBuffer(buffer, c, tileSize, this.format, response, url);
  }
}

export function createPyramidTileSource(options: HttpPyramidTileSourceOptions): PyramidTileSource {
  return new HttpPyramidTileSource(options);
}

/**
 * High-level 2D Quadtree Virtual Pyramid Tile Atlas & Page Table coordinator.
 * Combines pyramid geometry, bounded-VRAM LRU slot management, coarse-to-fine fallback,
 * GPU indirection page-table construction, and cancellable center-outward tile streaming.
 */
export class QuadtreeTileAtlas {
  readonly width: number;
  readonly height: number;
  readonly channels: number;
  readonly tileSize: number;
  readonly format: TilePixelFormat;
  readonly levels: readonly PyramidLevelDescriptor[];
  readonly allocator: LruAtlasAllocator;
  readonly source?: PyramidTileSource;

  private readonly pinRootTiles: boolean;
  private readonly maxConcurrentFetches: number;
  private readonly onUploadSlot?: (slot: number, payload: TileDataPayload) => void;
  private readonly onEvictSlot?: (eviction: AtlasEviction) => void;
  private readonly inFlight = new Map<TileKey, AbortController>();
  private disposed = false;

  constructor(options: QuadtreeTileAtlasOptions) {
    assertPositiveInt(options.width, 'width');
    assertPositiveInt(options.height, 'height');
    const channels = options.channels ?? 1;
    assertPositiveInt(channels, 'channels');
    if (channels > MAX_PYRAMID_CHANNELS) {
      throw new RangeError(`channels (${channels}) exceeds maximum (${MAX_PYRAMID_CHANNELS})`);
    }

    this.width = options.width;
    this.height = options.height;
    this.channels = channels;
    this.tileSize = options.tileSize ?? DEFAULT_TILE_SIZE;
    this.format = options.format ?? 'u16';
    this.levels = options.levels
      ? sortLevelsAscending(options.levels)
      : buildPyramidLevels(this.width, this.height, this.tileSize);
    this.allocator = new LruAtlasAllocator({
      tileSize: this.tileSize,
      format: this.format,
      maxVramBytes: options.maxVramBytes ?? DEFAULT_MAX_VRAM_BYTES,
      maxSlots: options.maxSlots,
    });
    this.source = options.source;
    this.pinRootTiles = options.pinRootTiles ?? true;
    this.maxConcurrentFetches = options.maxConcurrentFetches ?? 8;
    assertPositiveInt(this.maxConcurrentFetches, 'maxConcurrentFetches');
    this.onUploadSlot = options.onUploadSlot;
    this.onEvictSlot = options.onEvictSlot;
  }

  get coarsestLevel(): PyramidLevelDescriptor {
    return this.levels[this.levels.length - 1]!;
  }

  planViewport(camera: PyramidCamera, overscan = 1, options?: VisibleTilesOptions): VirtualPyramidPlan {
    return computeVisibleTiles(camera, this.levels, this.tileSize, overscan, options);
  }

  hasTile(coord: TileCoord): boolean {
    return this.allocator.has(tileKey(coord));
  }

  getSlot(coord: TileCoord): number | undefined {
    return this.allocator.getSlot(tileKey(coord));
  }

  /**
   * Insert a decoded tile (or reserve its physical slot) into the bounded-VRAM atlas.
   * Automatically pins coarsest root tiles when `pinRootTiles` is enabled.
   */
  insertTile(coord: TileCoord, payload?: TileDataPayload, pin?: boolean): AtlasAllocationResult {
    const normalized = normalizeTileCoord(coord);
    const shouldPin = pin ?? (this.pinRootTiles && normalized.level === this.coarsestLevel.level);
    const result = this.allocator.allocate(normalized, shouldPin);
    if (result.evicted) {
      this.onEvictSlot?.(result.evicted);
    }
    if (payload) {
      this.onUploadSlot?.(result.slot, payload);
    }
    return result;
  }

  pinTile(coord: TileCoord): boolean {
    return this.allocator.pin(tileKey(coord));
  }

  unpinTile(coord: TileCoord): boolean {
    return this.allocator.unpin(tileKey(coord));
  }

  resolveTile(coord: TileCoord, touch = true): ResolvedTileFallback | null {
    return resolveTileWithFallback(
      coord,
      this.levels,
      this.allocator,
      touch ? (key) => this.allocator.touch(key) : undefined,
    );
  }

  buildPageTable(
    plan: VirtualPyramidPlan,
    encoding: PageTableEncoding = 'rgba16uint',
    channel = 0,
    touch = true,
  ): PageTableBuffer {
    return buildPageTableTextureData(plan, this.levels, this.allocator, {
      encoding,
      channel,
      touchOnHit: touch ? (key) => this.allocator.touch(key) : undefined,
    });
  }

  /** Cancel any in-flight tile fetches that are no longer part of `keepKeys`. */
  cancelStaleRequests(keepKeys: ReadonlySet<TileKey>): number {
    let cancelled = 0;
    for (const [key, controller] of this.inFlight) {
      if (!keepKeys.has(key)) {
        controller.abort();
        this.inFlight.delete(key);
        cancelled += 1;
      }
    }
    return cancelled;
  }

  /**
   * Stream missing tiles for a `VirtualPyramidPlan` in center-outward priority order,
   * optionally prefetching coarsest fallback ancestors first so the viewport never flashes blank.
   */
  async requestVisibleTiles(
    plan: VirtualPyramidPlan,
    options: { readonly includeFallbackAncestors?: boolean; readonly cancelStale?: boolean } = {},
  ): Promise<TileStreamingReport> {
    if (this.disposed) {
      throw new Error('QuadtreeTileAtlas has been disposed');
    }
    if (!this.source) {
      throw new Error('Cannot stream tiles without a configured PyramidTileSource');
    }

    const includeAncestors = options.includeFallbackAncestors ?? true;
    const queue: Required<TileCoord>[] = [];
    const desiredKeys = new Set<TileKey>();

    if (includeAncestors) {
      for (const anc of plan.fallbackAncestors) {
        const key = tileKey(anc);
        if (!desiredKeys.has(key)) {
          desiredKeys.add(key);
          queue.push(anc);
        }
      }
    }
    for (const tile of plan.tiles) {
      if (!desiredKeys.has(tile.key)) {
        desiredKeys.add(tile.key);
        queue.push({ level: tile.level, tx: tile.tx, ty: tile.ty, channel: tile.channel });
      }
    }

    const cancelled = options.cancelStale === false ? 0 : this.cancelStaleRequests(desiredKeys);

    let alreadyResident = 0;
    const missing: Required<TileCoord>[] = [];
    for (const coord of queue) {
      const key = tileKey(coord);
      if (this.allocator.has(key)) {
        this.allocator.touch(key);
        alreadyResident += 1;
      } else if (!this.inFlight.has(key)) {
        missing.push(coord);
      }
    }

    let started = 0;
    let completed = 0;
    let failed = 0;
    let cursor = 0;

    const worker = async () => {
      while (!this.disposed) {
        const idx = cursor++;
        const coord = missing[idx];
        if (!coord) break;
        const key = tileKey(coord);
        if (this.allocator.has(key) || this.inFlight.has(key)) continue;

        const controller = new AbortController();
        this.inFlight.set(key, controller);
        started += 1;

        try {
          const payload = await this.source!.fetchTile(coord, plan.tileSize, controller.signal);
          if (!controller.signal.aborted && !this.disposed) {
            this.insertTile(coord, payload);
            completed += 1;
          }
        } catch (err) {
          if (!(err instanceof DOMException && err.name === 'AbortError') && !controller.signal.aborted) {
            failed += 1;
          }
        } finally {
          if (this.inFlight.get(key) === controller) {
            this.inFlight.delete(key);
          }
        }
      }
    };

    const workerCount = Math.min(this.maxConcurrentFetches, Math.max(1, missing.length));
    await Promise.all(Array.from({ length: workerCount }, () => worker()));

    return {
      requested: queue.length,
      alreadyResident,
      started,
      completed,
      cancelled,
      failed,
    };
  }

  stats(): AtlasVramStats & { readonly inFlightCount: number } {
    return {
      ...this.allocator.stats(),
      inFlightCount: this.inFlight.size,
    };
  }

  dispose(): void {
    this.disposed = true;
    for (const controller of this.inFlight.values()) {
      controller.abort();
    }
    this.inFlight.clear();
    this.allocator.clear();
  }
}
