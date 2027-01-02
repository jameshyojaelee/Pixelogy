/**
 * Studio Multiscale Pyramid Tile Streaming Client (Track 3B-3).
 *
 * Connects both Tauri Desktop `bioimg://localhost/pyramid/{assetId}/{level}/{tx}/{ty}?tile_size=512`
 * and `pixelogy-serve` HTTP (`http://127.0.0.1:47860/pyramid/...` with optional bearer auth)
 * endpoints to Pixelogy's GPU renderer with zero full-plane allocations:
 *
 * - Zero-JSON binary response parsing (`ArrayBuffer` -> little-endian `Uint8Array` / `Uint16Array` /
 *   `Int16Array` / `Float32Array`) matching `apps/desktop/src-tauri/src/protocol.rs` headers.
 * - Priority queue + immediate `AbortController` cancellation on fast pan/zoom, bounded by
 *   `maxConcurrency` (default 6).
 * - Bounded-RAM TypedArray LRU tile cache (`maxCacheBytes`, default 256 MiB) with per-tile
 *   `X-Pixelogy-Sha256` provenance tracking.
 * - Progressive coarse-to-fine viewport streaming (`requestViewportTiles`) returning cached exact
 *   tiles or best available coarser parent tiles + exact UV sub-rects synchronously while
 *   prefetching missing coarse parents, exact-LOD viewport tiles (center-outward), and 1-tile pan
 *   border overscan asynchronously.
 */

export const BIOIMG_DEFAULT_BASE_URL = 'bioimg://localhost'
export const BIOIMG_WINDOWS_BASE_URL = 'http://bioimg.localhost'
export const PIXELOGY_SERVE_DEFAULT_BASE_URL = 'http://127.0.0.1:47860'

export const DEFAULT_PYRAMID_TILE_SIZE = 512
export const MAX_PYRAMID_TILE_SIZE = 4096
export const DEFAULT_MAX_CONCURRENCY = 6
export const DEFAULT_MAX_CACHE_BYTES = 256 * 1024 * 1024 // 256 MiB
export const DEFAULT_OVERSCAN_TILES = 1
export const DEFAULT_MAX_COARSE_PREFETCH_LEVELS = 3

/** Canonical binary tile headers emitted by `protocol.rs` and `pixelogy-serve`. */
export const PYRAMID_HEADERS = {
  WIDTH: 'X-Pixelogy-Width',
  HEIGHT: 'X-Pixelogy-Height',
  CHANNELS: 'X-Pixelogy-Channels',
  DTYPE: 'X-Pixelogy-Dtype',
  BIT_DEPTH: 'X-Pixelogy-BitDepth',
  SHA256: 'X-Pixelogy-Sha256',
  SAMPLES_PER_PIXEL: 'X-Pixelogy-SamplesPerPixel',
  ASSET_ID: 'X-Pixelogy-AssetId',
  LEVEL: 'X-Pixelogy-Level',
  DOWNSAMPLE: 'X-Pixelogy-Downsample',
} as const

export type PyramidEndpointMode = 'bioimg' | 'serve' | 'custom'
export type PyramidTileDtype = 'u8' | 'u16' | 'i16' | 'f32'
export type PyramidTilePixels = Uint8Array | Uint16Array | Int16Array | Float32Array

/**
 * Compatible with both `PyramidLevelInfo` from `desktop-bridge.ts` (snake_case)
 * and camelCase level descriptors.
 */
export interface PyramidLevelDescriptor {
  level: number
  width: number
  height: number
  downsample: number
  tileSize?: number
  tile_size?: number
  tileWidth?: number
  tile_width?: number
  tileHeight?: number
  tile_height?: number
  samplesPerPixel?: number
  samples_per_pixel?: number
  effectiveBitDepth?: number
  effective_bit_depth?: number
}

export interface NormalizedPyramidLevel {
  level: number
  width: number
  height: number
  downsample: number
  tileSize: number
  samplesPerPixel: number
  effectiveBitDepth: number
}

export interface PyramidTileCoord {
  assetId: string
  level: number
  tx: number
  ty: number
  tileSize: number
  c?: number
  z?: number
  t?: number
}

export interface ParsedPyramidTileHeaders {
  width: number
  height: number
  dtype: PyramidTileDtype
  bitDepth: number
  samplesPerPixel: number
  sha256: string
  assetId: string
  level: number
  downsample: number
}

export interface DecodedPyramidTile {
  key: string
  assetId: string
  level: number
  tx: number
  ty: number
  tileSize: number
  width: number
  height: number
  dtype: PyramidTileDtype
  bitDepth: number
  samplesPerPixel: number
  downsample: number
  sha256: string
  data: PyramidTilePixels
  byteLength: number
  fetchedAtMs: number
}

export interface TileProvenanceRecord {
  key: string
  assetId: string
  level: number
  tx: number
  ty: number
  tileSize: number
  width: number
  height: number
  dtype: PyramidTileDtype
  bitDepth: number
  downsample: number
  sha256: string
  byteLength: number
}

export interface UvRect {
  u0: number
  v0: number
  u1: number
  v1: number
}

export interface WorldRect {
  x: number
  y: number
  width: number
  height: number
}

export interface PyramidViewport {
  /** Left edge of the visible viewport in Level-0 image coordinates. */
  x: number
  /** Top edge of the visible viewport in Level-0 image coordinates. */
  y: number
  /** Visible viewport width in Level-0 image coordinates. */
  width: number
  /** Visible viewport height in Level-0 image coordinates. */
  height: number
  /** Backing screen pixels per Level-0 image pixel (`1.0` = native 1:1). */
  zoom: number
  /** Optional explicit pyramid level override instead of automatic zoom LOD selection. */
  level?: number
}

export interface ResolvedViewportTile {
  coord: PyramidTileCoord
  key: string
  worldRect: WorldRect
  status: 'exact' | 'fallback' | 'pending'
  tile: DecodedPyramidTile | null
  uvRect: UvRect
  isFallback: boolean
  distanceSq: number
}

export interface ViewportTileSnapshot {
  requestId: number
  assetId: string
  level: number
  downsample: number
  tileSize: number
  tiles: ResolvedViewportTile[]
  overscanCoords: PyramidTileCoord[]
  complete: boolean
  pendingVisibleCount: number
  pendingOverscanCount: number
}

export interface ProgressiveTileEvent {
  requestId: number
  kind: 'coarse' | 'exact' | 'overscan'
  tile: DecodedPyramidTile
  targetLevel: number
  affectedSlots: ResolvedViewportTile[]
  snapshot: ViewportTileSnapshot
}

export interface ViewportTileRequestOptions {
  assetId: string
  levels: readonly PyramidLevelDescriptor[]
  viewport: PyramidViewport
  tileSize?: number
  overscanTiles?: number
  /** Prefetch missing coarser parent tiles at highest priority for cold progressive reveal (default true). */
  prefetchCoarse?: boolean
  /** Max number of coarser pyramid tiers to prefetch for a cold viewport (default 3). */
  maxCoarsePrefetchLevels?: number
  /** Called as each coarse parent, exact-LOD visible tile, or overscan tile resolves. */
  onTileReady?: (event: ProgressiveTileEvent) => void
  /** Called whenever visible viewport coverage improves (coarse fallback arrival or exact tile arrival). */
  onViewportUpdate?: (snapshot: ViewportTileSnapshot) => void
  /** Called on non-abort fetch or protocol errors. */
  onTileError?: (error: Error, coord: PyramidTileCoord) => void
}

export interface ViewportTileRequestHandle extends ViewportTileSnapshot {
  /** Resolves once all visible tiles for this viewport have settled (or the viewport is cancelled/superseded). */
  visibleDone: Promise<ViewportTileSnapshot>
  /** Resolves once all coarse, visible, and overscan fetches for this viewport have settled. */
  done: Promise<ViewportTileSnapshot>
  /** Immediately aborts queued/in-flight fetches exclusive to this viewport request. */
  cancel: () => void
}

export interface PyramidCacheStats {
  tileCount: number
  byteLength: number
  maxCacheBytes: number
  hits: number
  misses: number
  evictions: number
  aborts: number
  inFlight: number
  queued: number
}

export interface PyramidStreamClientOptions {
  /** Endpoint preset: `'bioimg'` (Tauri desktop) or `'serve'` (`pixelogy-serve` HTTP). */
  mode?: PyramidEndpointMode
  /** Explicit base URL override (e.g. `bioimg://localhost`, `http://bioimg.localhost`, `http://127.0.0.1:47860`). */
  baseUrl?: string
  /** Optional platform hint for `'bioimg'` mode (`'windows'` selects `http://bioimg.localhost`). */
  platform?: 'macos' | 'windows' | 'linux' | 'ios' | 'ipados'
  /** Optional bearer token forwarded as `Authorization: Bearer <token>` (for `pixelogy-serve`). */
  bearerToken?: string | null
  /** Optional static headers merged onto every tile request. */
  headers?: Record<string, string>
  /** Maximum concurrent in-flight tile fetches (default 6). */
  maxConcurrency?: number
  /** Maximum decoded TypedArray tile cache budget in bytes (default 256 MiB). */
  maxCacheBytes?: number
  /** Default tile side length in pixels (default 512). */
  defaultTileSize?: number
  /** Default 1-tile pan border overscan around visible tiles (default 1). */
  overscanTiles?: number
  /** Custom `fetch` implementation (for tests or custom transports). */
  fetchImpl?: typeof fetch
  /** Optional hook invoked whenever a tile is evicted from the LRU cache. */
  onCacheEvict?: (tile: DecodedPyramidTile) => void
}

export interface FetchTileOptions {
  signal?: AbortSignal
  downsample?: number
  priority?: number
}

export class PyramidStreamHttpError extends Error {
  readonly status: number
  readonly url: string
  readonly coord: PyramidTileCoord

  constructor(status: number, url: string, coord: PyramidTileCoord, detail?: string) {
    super(
      `Pyramid tile request failed (${status}) for ${coord.assetId} L${coord.level} (${coord.tx},${coord.ty})${detail ? `: ${detail}` : ''}`,
    )
    this.name = 'PyramidStreamHttpError'
    this.status = status
    this.url = url
    this.coord = coord
  }
}

export class PyramidStreamProtocolError extends Error {
  constructor(message: string) {
    super(message)
    this.name = 'PyramidStreamProtocolError'
  }
}

const IS_LITTLE_ENDIAN = new Uint8Array(new Uint16Array([0x00ff]).buffer)[0] === 0xff

const FULL_UV_RECT: UvRect = Object.freeze({ u0: 0, v0: 0, u1: 1, v1: 1 })

function clamp01(v: number): number {
  if (v <= 0) return 0
  if (v >= 1) return 1
  return v
}

function isAbortError(err: unknown): boolean {
  if (err instanceof DOMException && err.name === 'AbortError') return true
  if (err instanceof Error && err.name === 'AbortError') return true
  return false
}

function createAbortError(message: string): Error {
  if (typeof DOMException !== 'undefined') {
    return new DOMException(message, 'AbortError')
  }
  const err = new Error(message)
  err.name = 'AbortError'
  return err
}

function stripTrailingSlashes(url: string): string {
  return url.replace(/\/+$/, '')
}

function parsePositiveIntHeader(
  headers: Headers,
  name: string,
  fallback?: number,
): number {
  const raw = headers.get(name)
  if (raw == null || raw.trim() === '') {
    if (fallback !== undefined && Number.isInteger(fallback) && fallback > 0) {
      return fallback
    }
    throw new PyramidStreamProtocolError(`Missing required positive integer header '${name}'`)
  }
  const parsed = Number(raw)
  if (!Number.isInteger(parsed) || parsed <= 0) {
    throw new PyramidStreamProtocolError(`Invalid positive integer header '${name}': '${raw}'`)
  }
  return parsed
}

function parseNonNegativeIntHeader(
  headers: Headers,
  name: string,
  fallback?: number,
): number {
  const raw = headers.get(name)
  if (raw == null || raw.trim() === '') {
    if (fallback !== undefined && Number.isInteger(fallback) && fallback >= 0) {
      return fallback
    }
    throw new PyramidStreamProtocolError(`Missing required integer header '${name}'`)
  }
  const parsed = Number(raw)
  if (!Number.isInteger(parsed) || parsed < 0) {
    throw new PyramidStreamProtocolError(`Invalid non-negative integer header '${name}': '${raw}'`)
  }
  return parsed
}

function parsePositiveFloatHeader(
  headers: Headers,
  name: string,
  fallback?: number,
): number {
  const raw = headers.get(name)
  if (raw == null || raw.trim() === '') {
    if (fallback !== undefined && Number.isFinite(fallback) && fallback > 0) {
      return fallback
    }
    return 1.0
  }
  const parsed = Number(raw)
  if (!Number.isFinite(parsed) || parsed <= 0) {
    throw new PyramidStreamProtocolError(`Invalid positive float header '${name}': '${raw}'`)
  }
  return parsed
}

export function normalizePyramidDtype(raw: string): PyramidTileDtype {
  const norm = raw.trim().toLowerCase()
  if (norm === 'u8' || norm === 'uint8') return 'u8'
  if (norm === 'u16' || norm === 'uint16') return 'u16'
  if (norm === 'i16' || norm === 'int16') return 'i16'
  if (norm === 'f32' || norm === 'float32') return 'f32'
  throw new PyramidStreamProtocolError(`Unsupported X-Pixelogy-Dtype header value: '${raw}'`)
}

export function bytesPerSampleForDtype(dtype: PyramidTileDtype): 1 | 2 | 4 {
  switch (dtype) {
    case 'u8':
      return 1
    case 'u16':
    case 'i16':
      return 2
    case 'f32':
      return 4
  }
}

export function defaultBitDepthForDtype(dtype: PyramidTileDtype): number {
  switch (dtype) {
    case 'u8':
      return 8
    case 'u16':
    case 'i16':
      return 16
    case 'f32':
      return 32
  }
}

/**
 * Parse canonical `X-Pixelogy-*` binary response headers matching
 * `apps/desktop/src-tauri/src/protocol.rs` and `apps/web/src/lib/data.ts`.
 */
export function parsePyramidTileHeaders(
  headers: Headers,
  fallback?: Partial<ParsedPyramidTileHeaders>,
): ParsedPyramidTileHeaders {
  const width = parsePositiveIntHeader(headers, PYRAMID_HEADERS.WIDTH, fallback?.width)
  const height = parsePositiveIntHeader(headers, PYRAMID_HEADERS.HEIGHT, fallback?.height)
  const rawDtype = headers.get(PYRAMID_HEADERS.DTYPE)
  const dtype =
    rawDtype != null && rawDtype.trim() !== ''
      ? normalizePyramidDtype(rawDtype)
      : fallback?.dtype
        ? normalizePyramidDtype(fallback.dtype)
        : (() => {
            throw new PyramidStreamProtocolError(`Missing required header '${PYRAMID_HEADERS.DTYPE}'`)
          })()
  const bitDepth = parsePositiveIntHeader(
    headers,
    PYRAMID_HEADERS.BIT_DEPTH,
    fallback?.bitDepth ?? defaultBitDepthForDtype(dtype),
  )

  const sppHeader = headers.get(PYRAMID_HEADERS.SAMPLES_PER_PIXEL)
  const channelsHeader = headers.get(PYRAMID_HEADERS.CHANNELS)
  const samplesPerPixel =
    sppHeader != null && sppHeader.trim() !== ''
      ? parsePositiveIntHeader(headers, PYRAMID_HEADERS.SAMPLES_PER_PIXEL)
      : channelsHeader != null && channelsHeader.trim() !== ''
        ? parsePositiveIntHeader(headers, PYRAMID_HEADERS.CHANNELS)
        : (fallback?.samplesPerPixel ?? 1)

  const sha256 = (headers.get(PYRAMID_HEADERS.SHA256) ?? fallback?.sha256 ?? '').trim()
  const assetId = (headers.get(PYRAMID_HEADERS.ASSET_ID) ?? fallback?.assetId ?? '').trim()
  const level = parseNonNegativeIntHeader(headers, PYRAMID_HEADERS.LEVEL, fallback?.level ?? 0)
  const downsample = parsePositiveFloatHeader(
    headers,
    PYRAMID_HEADERS.DOWNSAMPLE,
    fallback?.downsample ?? 1.0,
  )

  return {
    width,
    height,
    dtype,
    bitDepth,
    samplesPerPixel,
    sha256,
    assetId,
    level,
    downsample,
  }
}

/**
 * Decode raw little-endian bytes from an `ArrayBuffer` into a TypedArray with zero JSON overhead.
 * Zero-copy on little-endian platforms; explicit `DataView` fallback on big-endian hosts.
 */
export function decodeLittleEndianPixels(
  buffer: ArrayBuffer,
  dtype: PyramidTileDtype,
  expectedSampleCount?: number,
): PyramidTilePixels {
  const bpe = bytesPerSampleForDtype(dtype)
  if (buffer.byteLength % bpe !== 0) {
    throw new PyramidStreamProtocolError(
      `Binary tile byteLength (${buffer.byteLength}) is not divisible by ${bpe} bytes/sample for dtype '${dtype}'`,
    )
  }
  const sampleCount = buffer.byteLength / bpe
  if (expectedSampleCount !== undefined && sampleCount !== expectedSampleCount) {
    throw new PyramidStreamProtocolError(
      `Binary tile payload size mismatch: expected ${expectedSampleCount} ${dtype} samples (${expectedSampleCount * bpe} bytes), got ${sampleCount} samples (${buffer.byteLength} bytes)`,
    )
  }

  if (dtype === 'u8') {
    return new Uint8Array(buffer)
  }

  if (IS_LITTLE_ENDIAN) {
    if (dtype === 'u16') return new Uint16Array(buffer)
    if (dtype === 'i16') return new Int16Array(buffer)
    return new Float32Array(buffer)
  }

  const view = new DataView(buffer)
  if (dtype === 'u16') {
    const out = new Uint16Array(sampleCount)
    for (let i = 0; i < sampleCount; i++) out[i] = view.getUint16(i * 2, true)
    return out
  }
  if (dtype === 'i16') {
    const out = new Int16Array(sampleCount)
    for (let i = 0; i < sampleCount; i++) out[i] = view.getInt16(i * 2, true)
    return out
  }
  const out = new Float32Array(sampleCount)
  for (let i = 0; i < sampleCount; i++) out[i] = view.getFloat32(i * 4, true)
  return out
}

export function pyramidTileKey(coord: PyramidTileCoord): string {
  const base = `${coord.assetId}|L${coord.level}|${coord.tx},${coord.ty}|s${coord.tileSize}`
  if (coord.c === undefined && coord.z === undefined && coord.t === undefined) {
    return base
  }
  return `${base}|c${coord.c ?? 0}|z${coord.z ?? 0}|t${coord.t ?? 0}`
}

export function buildPyramidTileUrl(baseUrl: string, coord: PyramidTileCoord): string {
  if (!coord.assetId || coord.assetId.trim() === '') {
    throw new RangeError('Pyramid tile coord requires a non-empty assetId')
  }
  if (!Number.isInteger(coord.level) || coord.level < 0) {
    throw new RangeError(`Invalid pyramid level: ${coord.level}`)
  }
  if (!Number.isInteger(coord.tx) || coord.tx < 0 || !Number.isInteger(coord.ty) || coord.ty < 0) {
    throw new RangeError(`Invalid pyramid tile coordinates: (${coord.tx}, ${coord.ty})`)
  }
  if (
    !Number.isInteger(coord.tileSize) ||
    coord.tileSize <= 0 ||
    coord.tileSize > MAX_PYRAMID_TILE_SIZE
  ) {
    throw new RangeError(
      `Invalid pyramid tileSize ${coord.tileSize} (expected 1..=${MAX_PYRAMID_TILE_SIZE})`,
    )
  }

  const root = stripTrailingSlashes(baseUrl)
  const encodedAssetId = encodeURIComponent(coord.assetId)
  const queryParts = [`tile_size=${coord.tileSize}`]
  if (coord.c !== undefined) queryParts.push(`c=${coord.c}`)
  if (coord.z !== undefined) queryParts.push(`z=${coord.z}`)
  if (coord.t !== undefined) queryParts.push(`t=${coord.t}`)
  return `${root}/pyramid/${encodedAssetId}/${coord.level}/${coord.tx}/${coord.ty}?${queryParts.join('&')}`
}

export async function parsePyramidTileResponse(
  response: Response,
  coord: PyramidTileCoord,
  url: string,
  fallbackDownsample = 1.0,
): Promise<DecodedPyramidTile> {
  if (!response.ok) {
    let detail = response.statusText
    try {
      const text = await response.text()
      if (text) detail = text.slice(0, 240)
    } catch {
      // Ignore secondary error-body read failures.
    }
    throw new PyramidStreamHttpError(response.status, url, coord, detail)
  }

  const buffer = await response.arrayBuffer()
  const headers = parsePyramidTileHeaders(response.headers, {
    assetId: coord.assetId,
    level: coord.level,
    downsample: fallbackDownsample,
  })
  const expectedSamples = headers.width * headers.height * headers.samplesPerPixel
  const data = decodeLittleEndianPixels(buffer, headers.dtype, expectedSamples)

  return {
    key: pyramidTileKey(coord),
    assetId: headers.assetId || coord.assetId,
    level: headers.level,
    tx: coord.tx,
    ty: coord.ty,
    tileSize: coord.tileSize,
    width: headers.width,
    height: headers.height,
    dtype: headers.dtype,
    bitDepth: headers.bitDepth,
    samplesPerPixel: headers.samplesPerPixel,
    downsample: headers.downsample,
    sha256: headers.sha256,
    data,
    byteLength: data.byteLength,
    fetchedAtMs: Date.now(),
  }
}

export function normalizePyramidLevels(
  levels: readonly PyramidLevelDescriptor[],
  defaultTileSize = DEFAULT_PYRAMID_TILE_SIZE,
): NormalizedPyramidLevel[] {
  if (levels.length === 0) {
    throw new RangeError('Pyramid must define at least one resolution level')
  }
  const normalized = levels.map((lvl) => {
    if (!Number.isInteger(lvl.level) || lvl.level < 0) {
      throw new RangeError(`Invalid pyramid level index: ${lvl.level}`)
    }
    if (!Number.isFinite(lvl.width) || lvl.width <= 0 || !Number.isFinite(lvl.height) || lvl.height <= 0) {
      throw new RangeError(`Invalid pyramid dimensions for level ${lvl.level}: ${lvl.width}x${lvl.height}`)
    }
    if (!Number.isFinite(lvl.downsample) || lvl.downsample <= 0) {
      throw new RangeError(`Invalid pyramid downsample for level ${lvl.level}: ${lvl.downsample}`)
    }
    const rawTileSize =
      lvl.tileSize ??
      lvl.tile_size ??
      Math.max(lvl.tileWidth ?? lvl.tile_width ?? 0, lvl.tileHeight ?? lvl.tile_height ?? 0)
    const tileSize = Math.min(
      MAX_PYRAMID_TILE_SIZE,
      Math.max(1, Math.round(rawTileSize || defaultTileSize)),
    )
    return {
      level: lvl.level,
      width: Math.round(lvl.width),
      height: Math.round(lvl.height),
      downsample: lvl.downsample,
      tileSize,
      samplesPerPixel: Math.max(1, Math.round(lvl.samplesPerPixel ?? lvl.samples_per_pixel ?? 1)),
      effectiveBitDepth: Math.max(1, Math.round(lvl.effectiveBitDepth ?? lvl.effective_bit_depth ?? 16)),
    }
  })

  normalized.sort((a, b) => a.downsample - b.downsample || a.level - b.level)
  return normalized
}

/**
 * Pick the optimal pyramid level for a given screen zoom (`backing px / Level-0 px`).
 * Selects the coarsest level whose `downsample <= 1 / zoom` so pixels are never unnecessarily
 * upsampled past 1:1 display density.
 */
export function selectPyramidLevel(
  levels: readonly NormalizedPyramidLevel[],
  zoom: number,
  explicitLevel?: number,
): NormalizedPyramidLevel {
  if (levels.length === 0) {
    throw new RangeError('Cannot select level from an empty pyramid')
  }
  if (explicitLevel !== undefined) {
    const matched = levels.find((l) => l.level === explicitLevel)
    if (matched) return matched
  }
  const safeZoom = Number.isFinite(zoom) && zoom > 0 ? zoom : 1
  const idealDownsample = 1 / safeZoom
  let chosen = levels[0]!
  for (const lvl of levels) {
    if (lvl.downsample <= idealDownsample + 1e-6) {
      chosen = lvl
    } else {
      break
    }
  }
  return chosen
}

/**
 * Convert a `@pixelogy/gpu` `ViewportCamera` (`panX, panY, zoom`) + canvas dimensions into a
 * Level-0 world-space `PyramidViewport`.
 */
export function viewportFromCamera(
  camera: { panX: number; panY: number; zoom: number },
  viewWidth: number,
  viewHeight: number,
): PyramidViewport {
  if (!Number.isFinite(camera.zoom) || camera.zoom <= 0) {
    throw new RangeError(`Invalid camera zoom: ${camera.zoom}`)
  }
  if (!Number.isFinite(viewWidth) || viewWidth <= 0 || !Number.isFinite(viewHeight) || viewHeight <= 0) {
    throw new RangeError(`Invalid viewport dimensions: ${viewWidth}x${viewHeight}`)
  }
  return {
    x: -camera.panX / camera.zoom,
    y: -camera.panY / camera.zoom,
    width: viewWidth / camera.zoom,
    height: viewHeight / camera.zoom,
    zoom: camera.zoom,
  }
}

/**
 * Compute the coarser parent tile coordinate `(tx, ty)` and exact normalized UV sub-rect
 * `[u0, v0]..[u1, v1]` that maps a fine tile onto a coarser pyramid level.
 */
export function computeCoarseParentUv(
  fineLevel: NormalizedPyramidLevel,
  fineTx: number,
  fineTy: number,
  fineTileSize: number,
  coarseLevel: NormalizedPyramidLevel,
  coarseTileSize: number,
): { tx: number; ty: number; uvRect: UvRect } {
  const fx0 = fineTx * fineTileSize
  const fy0 = fineTy * fineTileSize
  const fx1 = Math.min(fx0 + fineTileSize, fineLevel.width)
  const fy1 = Math.min(fy0 + fineTileSize, fineLevel.height)

  const cx0 = (fx0 / fineLevel.width) * coarseLevel.width
  const cx1 = (fx1 / fineLevel.width) * coarseLevel.width
  const cy0 = (fy0 / fineLevel.height) * coarseLevel.height
  const cy1 = (fy1 / fineLevel.height) * coarseLevel.height

  const maxCoarseTx = Math.max(0, Math.ceil(coarseLevel.width / coarseTileSize) - 1)
  const maxCoarseTy = Math.max(0, Math.ceil(coarseLevel.height / coarseTileSize) - 1)
  const parentTx = Math.min(maxCoarseTx, Math.max(0, Math.floor(((cx0 + cx1) * 0.5) / coarseTileSize)))
  const parentTy = Math.min(maxCoarseTy, Math.max(0, Math.floor(((cy0 + cy1) * 0.5) / coarseTileSize)))

  const parentOriginX = parentTx * coarseTileSize
  const parentOriginY = parentTy * coarseTileSize
  const parentTileW = Math.max(1, Math.min(coarseTileSize, coarseLevel.width - parentOriginX))
  const parentTileH = Math.max(1, Math.min(coarseTileSize, coarseLevel.height - parentOriginY))

  return {
    tx: parentTx,
    ty: parentTy,
    uvRect: {
      u0: clamp01((cx0 - parentOriginX) / parentTileW),
      v0: clamp01((cy0 - parentOriginY) / parentTileH),
      u1: clamp01((cx1 - parentOriginX) / parentTileW),
      v1: clamp01((cy1 - parentOriginY) / parentTileH),
    },
  }
}

function tileWorldRect(
  level: NormalizedPyramidLevel,
  baseWidth: number,
  baseHeight: number,
  tx: number,
  ty: number,
  tileSize: number,
): WorldRect {
  const lx0 = tx * tileSize
  const ly0 = ty * tileSize
  const lw = Math.max(0, Math.min(tileSize, level.width - lx0))
  const lh = Math.max(0, Math.min(tileSize, level.height - ly0))
  const scaleToWorldX = baseWidth / level.width
  const scaleToWorldY = baseHeight / level.height
  return {
    x: lx0 * scaleToWorldX,
    y: ly0 * scaleToWorldY,
    width: lw * scaleToWorldX,
    height: lh * scaleToWorldY,
  }
}

function tileProvenanceFromDecoded(tile: DecodedPyramidTile): TileProvenanceRecord {
  return {
    key: tile.key,
    assetId: tile.assetId,
    level: tile.level,
    tx: tile.tx,
    ty: tile.ty,
    tileSize: tile.tileSize,
    width: tile.width,
    height: tile.height,
    dtype: tile.dtype,
    bitDepth: tile.bitDepth,
    downsample: tile.downsample,
    sha256: tile.sha256,
    byteLength: tile.byteLength,
  }
}

/**
 * Bounded-RAM LRU TypedArray tile cache.
 * Never allows total cached `byteLength` to exceed `maxCacheBytes`.
 */
export class PyramidTileLruCache {
  private readonly entries = new Map<string, DecodedPyramidTile>()
  private totalBytes = 0
  private maxBytes: number
  private hitCount = 0
  private missCount = 0
  private evictionCount = 0
  private readonly onEvict?: (tile: DecodedPyramidTile) => void

  constructor(
    maxCacheBytes = DEFAULT_MAX_CACHE_BYTES,
    onEvict?: (tile: DecodedPyramidTile) => void,
  ) {
    if (!Number.isFinite(maxCacheBytes) || maxCacheBytes < 0) {
      throw new RangeError(`Invalid maxCacheBytes: ${maxCacheBytes}`)
    }
    this.maxBytes = Math.floor(maxCacheBytes)
    this.onEvict = onEvict
  }

  get maxCacheBytes(): number {
    return this.maxBytes
  }

  get byteLength(): number {
    return this.totalBytes
  }

  get size(): number {
    return this.entries.size
  }

  get hits(): number {
    return this.hitCount
  }

  get misses(): number {
    return this.missCount
  }

  get evictions(): number {
    return this.evictionCount
  }

  has(key: string): boolean {
    return this.entries.has(key)
  }

  peek(key: string): DecodedPyramidTile | undefined {
    return this.entries.get(key)
  }

  get(key: string): DecodedPyramidTile | undefined {
    const existing = this.entries.get(key)
    if (!existing) {
      this.missCount++
      return undefined
    }
    this.hitCount++
    // Promote to most-recently-used position.
    this.entries.delete(key)
    this.entries.set(key, existing)
    return existing
  }

  /**
   * Insert or replace a decoded tile, evicting least-recently-used entries until
   * `totalBytes + tile.byteLength <= maxCacheBytes`.
   * Returns `false` without storing if the single tile exceeds `maxCacheBytes`.
   */
  set(tile: DecodedPyramidTile): boolean {
    const prev = this.entries.get(tile.key)
    if (prev) {
      this.totalBytes -= prev.byteLength
      this.entries.delete(tile.key)
    }

    if (tile.byteLength > this.maxBytes) {
      return false
    }

    while (this.entries.size > 0 && this.totalBytes + tile.byteLength > this.maxBytes) {
      const oldestKey = this.entries.keys().next().value
      if (oldestKey === undefined) break
      const oldest = this.entries.get(oldestKey)!
      this.entries.delete(oldestKey)
      this.totalBytes -= oldest.byteLength
      this.evictionCount++
      this.onEvict?.(oldest)
    }

    this.entries.set(tile.key, tile)
    this.totalBytes += tile.byteLength
    return true
  }

  delete(key: string): boolean {
    const existing = this.entries.get(key)
    if (!existing) return false
    this.entries.delete(key)
    this.totalBytes -= existing.byteLength
    return true
  }

  clear(assetId?: string): void {
    if (assetId === undefined) {
      this.entries.clear()
      this.totalBytes = 0
      return
    }
    for (const [key, tile] of this.entries) {
      if (tile.assetId === assetId) {
        this.entries.delete(key)
        this.totalBytes -= tile.byteLength
      }
    }
  }

  setMaxBytes(maxCacheBytes: number): void {
    if (!Number.isFinite(maxCacheBytes) || maxCacheBytes < 0) {
      throw new RangeError(`Invalid maxCacheBytes: ${maxCacheBytes}`)
    }
    this.maxBytes = Math.floor(maxCacheBytes)
    while (this.entries.size > 0 && this.totalBytes > this.maxBytes) {
      const oldestKey = this.entries.keys().next().value
      if (oldestKey === undefined) break
      const oldest = this.entries.get(oldestKey)!
      this.entries.delete(oldestKey)
      this.totalBytes -= oldest.byteLength
      this.evictionCount++
      this.onEvict?.(oldest)
    }
  }

  getProvenance(key: string): TileProvenanceRecord | undefined {
    const tile = this.entries.get(key)
    return tile ? tileProvenanceFromDecoded(tile) : undefined
  }

  listProvenance(assetId?: string): TileProvenanceRecord[] {
    const out: TileProvenanceRecord[] = []
    for (const tile of this.entries.values()) {
      if (assetId === undefined || tile.assetId === assetId) {
        out.push(tileProvenanceFromDecoded(tile))
      }
    }
    return out
  }
}

interface DirectTileWaiter {
  resolve: (tile: DecodedPyramidTile) => void
  reject: (err: unknown) => void
  cleanupAbort?: () => void
}

interface ViewportSlotMeta {
  coord: PyramidTileCoord
  key: string
  worldRect: WorldRect
  distanceSq: number
  /** Current best resolved level (`Infinity` when pending, `targetLevel` when exact). */
  bestLevel: number
  current: ResolvedViewportTile
}

interface ActiveViewportState {
  requestId: number
  assetId: string
  levels: NormalizedPyramidLevel[]
  targetLevel: NormalizedPyramidLevel
  tileSize: number
  slots: ViewportSlotMeta[]
  slotByKey: Map<string, ViewportSlotMeta>
  overscanCoords: PyramidTileCoord[]
  overscanKeys: Set<string>
  coarseKeys: Set<string>
  desiredKeys: Set<string>
  pendingVisibleKeys: Set<string>
  pendingAllKeys: Set<string>
  cancelled: boolean
  superseded: boolean
  onTileReady?: (event: ProgressiveTileEvent) => void
  onViewportUpdate?: (snapshot: ViewportTileSnapshot) => void
  onTileError?: (error: Error, coord: PyramidTileCoord) => void
  visibleResolved: boolean
  allResolved: boolean
  resolveVisible: (snapshot: ViewportTileSnapshot) => void
  resolveAll: (snapshot: ViewportTileSnapshot) => void
}

interface TileFetchJob {
  key: string
  coord: PyramidTileCoord
  fallbackDownsample: number
  /** 0 = coarse parent (coarsest first), 1 = visible exact LOD, 2 = pan overscan, 3 = direct fetchTile */
  tier: number
  /** Secondary priority inside tier (e.g. `-level` for tier 0 so coarsest resolves first). */
  subPriority: number
  distanceSq: number
  subscribers: Set<ActiveViewportState>
  directWaiters: Set<DirectTileWaiter>
  controller: AbortController
  state: 'queued' | 'in-flight' | 'settled' | 'aborted'
}

function compareJobs(a: TileFetchJob, b: TileFetchJob): number {
  if (a.tier !== b.tier) return a.tier - b.tier
  if (a.subPriority !== b.subPriority) return a.subPriority - b.subPriority
  return a.distanceSq - b.distanceSq
}

function resolveDefaultBaseUrl(options: PyramidStreamClientOptions): string {
  if (options.baseUrl && options.baseUrl.trim() !== '') {
    return stripTrailingSlashes(options.baseUrl.trim())
  }
  if (options.mode === 'serve') {
    return PIXELOGY_SERVE_DEFAULT_BASE_URL
  }
  if (options.mode === 'custom') {
    throw new RangeError("PyramidStreamClient mode 'custom' requires a non-empty baseUrl")
  }
  return options.platform === 'windows' ? BIOIMG_WINDOWS_BASE_URL : BIOIMG_DEFAULT_BASE_URL
}

/**
 * Multiscale pyramid tile streaming client for Pixelogy Studio.
 */
export class PyramidStreamClient {
  private baseUrl: string
  private bearerToken: string | null
  private readonly extraHeaders: Record<string, string>
  private readonly maxConcurrency: number
  private readonly defaultTileSize: number
  private readonly defaultOverscanTiles: number
  private readonly fetchImpl: typeof fetch
  private readonly cache: PyramidTileLruCache

  private readonly queue: TileFetchJob[] = []
  private readonly queuedByKey = new Map<string, TileFetchJob>()
  private readonly inFlight = new Map<string, TileFetchJob>()
  private activeViewport: ActiveViewportState | null = null
  private nextRequestId = 0
  private abortCount = 0

  constructor(options: PyramidStreamClientOptions = {}) {
    this.baseUrl = resolveDefaultBaseUrl(options)
    this.bearerToken = options.bearerToken?.trim() || null
    this.extraHeaders = { ...(options.headers ?? {}) }
    const concurrency = options.maxConcurrency ?? DEFAULT_MAX_CONCURRENCY
    if (!Number.isInteger(concurrency) || concurrency <= 0) {
      throw new RangeError(`Invalid maxConcurrency: ${concurrency}`)
    }
    this.maxConcurrency = concurrency
    const tileSize = options.defaultTileSize ?? DEFAULT_PYRAMID_TILE_SIZE
    if (!Number.isInteger(tileSize) || tileSize <= 0 || tileSize > MAX_PYRAMID_TILE_SIZE) {
      throw new RangeError(`Invalid defaultTileSize: ${tileSize}`)
    }
    this.defaultTileSize = tileSize
    const overscan = options.overscanTiles ?? DEFAULT_OVERSCAN_TILES
    if (!Number.isInteger(overscan) || overscan < 0) {
      throw new RangeError(`Invalid overscanTiles: ${overscan}`)
    }
    this.defaultOverscanTiles = overscan
    const resolvedFetch = options.fetchImpl ?? globalThis.fetch?.bind(globalThis)
    if (!resolvedFetch) {
      throw new Error('No fetch implementation available for PyramidStreamClient')
    }
    this.fetchImpl = resolvedFetch
    this.cache = new PyramidTileLruCache(
      options.maxCacheBytes ?? DEFAULT_MAX_CACHE_BYTES,
      options.onCacheEvict,
    )
  }

  get endpointBaseUrl(): string {
    return this.baseUrl
  }

  setBaseUrl(baseUrl: string): void {
    const clean = stripTrailingSlashes(baseUrl.trim())
    if (!clean) throw new RangeError('baseUrl must be non-empty')
    this.baseUrl = clean
  }

  setBearerToken(token: string | null): void {
    this.bearerToken = token?.trim() || null
  }

  setMaxCacheBytes(maxCacheBytes: number): void {
    this.cache.setMaxBytes(maxCacheBytes)
  }

  buildTileUrl(coord: PyramidTileCoord): string {
    return buildPyramidTileUrl(this.baseUrl, coord)
  }

  getCachedTile(coord: PyramidTileCoord): DecodedPyramidTile | undefined {
    return this.cache.get(pyramidTileKey(coord))
  }

  peekCachedTile(coord: PyramidTileCoord): DecodedPyramidTile | undefined {
    return this.cache.peek(pyramidTileKey(coord))
  }

  getTileProvenance(coord: PyramidTileCoord): TileProvenanceRecord | undefined {
    return this.cache.getProvenance(pyramidTileKey(coord))
  }

  listCachedProvenance(assetId?: string): TileProvenanceRecord[] {
    return this.cache.listProvenance(assetId)
  }

  getCacheStats(): PyramidCacheStats {
    return {
      tileCount: this.cache.size,
      byteLength: this.cache.byteLength,
      maxCacheBytes: this.cache.maxCacheBytes,
      hits: this.cache.hits,
      misses: this.cache.misses,
      evictions: this.cache.evictions,
      aborts: this.abortCount,
      inFlight: this.inFlight.size,
      queued: this.queue.length,
    }
  }

  clearCache(assetId?: string): void {
    this.cache.clear(assetId)
  }

  /**
   * Fetch a single pyramid tile (checking LRU cache first, deduplicating concurrent requests,
   * and respecting the concurrency cap and optional AbortSignal).
   */
  fetchTile(coord: PyramidTileCoord, options: FetchTileOptions = {}): Promise<DecodedPyramidTile> {
    const normalizedCoord: PyramidTileCoord = {
      ...coord,
      tileSize: coord.tileSize || this.defaultTileSize,
    }
    const key = pyramidTileKey(normalizedCoord)
    const cached = this.cache.get(key)
    if (cached) {
      return Promise.resolve(cached)
    }

    if (options.signal?.aborted) {
      return Promise.reject(createAbortError('Pyramid tile fetch aborted before dispatch'))
    }

    return new Promise<DecodedPyramidTile>((resolve, reject) => {
      const existing = this.inFlight.get(key) ?? this.queuedByKey.get(key)
      const job: TileFetchJob =
        existing ??
        this.createJob(
          key,
          normalizedCoord,
          options.downsample ?? 1.0,
          3,
          options.priority ?? 0,
          0,
        )

      const waiter: DirectTileWaiter = { resolve, reject }
      if (options.signal) {
        const onAbort = () => {
          job.directWaiters.delete(waiter)
          waiter.cleanupAbort = undefined
          reject(createAbortError('Pyramid tile fetch aborted'))
          if (job.subscribers.size === 0 && job.directWaiters.size === 0) {
            this.abortJob(job)
          }
        }
        options.signal.addEventListener('abort', onAbort, { once: true })
        waiter.cleanupAbort = () => options.signal?.removeEventListener('abort', onAbort)
      }

      job.directWaiters.add(waiter)
      if (!existing) {
        this.enqueueJob(job)
      }
      this.pumpQueue()
    })
  }

  /**
   * Progressive coarse-to-fine viewport tile requester.
   *
   * Immediately returns cached exact-LOD tiles or best available coarser parent tiles + exact UV
   * sub-rects, cancels obsolete out-of-viewport fetches from previous viewports, and schedules
   * missing coarse parents (coarsest -> finest), visible exact-LOD tiles (viewport-center first),
   * and 1-tile pan border overscan asynchronously within `maxConcurrency`.
   */
  requestViewportTiles(options: ViewportTileRequestOptions): ViewportTileRequestHandle {
    const levels = normalizePyramidLevels(options.levels, this.defaultTileSize)
    const baseLevel = levels[0]!
    const targetLevel = selectPyramidLevel(levels, options.viewport.zoom, options.viewport.level)
    const tileSize = options.tileSize ?? targetLevel.tileSize ?? this.defaultTileSize
    const overscanTiles = options.overscanTiles ?? this.defaultOverscanTiles
    const prefetchCoarse = options.prefetchCoarse ?? true
    const maxCoarsePrefetchLevels =
      options.maxCoarsePrefetchLevels ?? DEFAULT_MAX_COARSE_PREFETCH_LEVELS

    const requestId = ++this.nextRequestId

    // Compute visible and 1-tile overscan tile coordinates at `targetLevel`.
    const scaleX = targetLevel.width / baseLevel.width
    const scaleY = targetLevel.height / baseLevel.height
    const vx0 = options.viewport.x
    const vy0 = options.viewport.y
    const vx1 = vx0 + Math.max(0, options.viewport.width)
    const vy1 = vy0 + Math.max(0, options.viewport.height)

    const lx0 = Math.max(0, Math.floor(vx0 * scaleX))
    const ly0 = Math.max(0, Math.floor(vy0 * scaleY))
    const lx1 = Math.min(targetLevel.width, Math.ceil(vx1 * scaleX))
    const ly1 = Math.min(targetLevel.height, Math.ceil(vy1 * scaleY))

    const tilesAcross = Math.ceil(targetLevel.width / tileSize)
    const tilesDown = Math.ceil(targetLevel.height / tileSize)
    const vcx = (vx0 + vx1) * 0.5 * scaleX
    const vcy = (vy0 + vy1) * 0.5 * scaleY

    const rawVisible: Array<{ coord: PyramidTileCoord; distanceSq: number }> = []
    const rawOverscan: Array<{ coord: PyramidTileCoord; distanceSq: number }> = []

    if (lx1 > lx0 && ly1 > ly0) {
      const txMin = Math.floor(lx0 / tileSize)
      const txMax = Math.min(tilesAcross - 1, Math.floor((lx1 - 1) / tileSize))
      const tyMin = Math.floor(ly0 / tileSize)
      const tyMax = Math.min(tilesDown - 1, Math.floor((ly1 - 1) / tileSize))

      const overTxMin = Math.max(0, txMin - overscanTiles)
      const overTxMax = Math.min(tilesAcross - 1, txMax + overscanTiles)
      const overTyMin = Math.max(0, tyMin - overscanTiles)
      const overTyMax = Math.min(tilesDown - 1, tyMax + overscanTiles)

      for (let ty = overTyMin; ty <= overTyMax; ty++) {
        const th = Math.min(tileSize, targetLevel.height - ty * tileSize)
        const tcy = ty * tileSize + th * 0.5
        for (let tx = overTxMin; tx <= overTxMax; tx++) {
          const tw = Math.min(tileSize, targetLevel.width - tx * tileSize)
          const tcx = tx * tileSize + tw * 0.5
          const dx = tcx - vcx
          const dy = tcy - vcy
          const distanceSq = dx * dx + dy * dy
          const coord: PyramidTileCoord = {
            assetId: options.assetId,
            level: targetLevel.level,
            tx,
            ty,
            tileSize,
          }
          if (tx >= txMin && tx <= txMax && ty >= tyMin && ty <= tyMax) {
            rawVisible.push({ coord, distanceSq })
          } else {
            rawOverscan.push({ coord, distanceSq })
          }
        }
      }
    }

    rawVisible.sort((a, b) => a.distanceSq - b.distanceSq)
    rawOverscan.sort((a, b) => a.distanceSq - b.distanceSq)

    // Coarser levels sorted finest-coarse -> coarsest for fallback lookup.
    const coarserLevels = levels
      .filter((l) => l.level > targetLevel.level)
      .sort((a, b) => a.level - b.level)

    const slots: ViewportSlotMeta[] = []
    const slotByKey = new Map<string, ViewportSlotMeta>()
    const pendingVisibleKeys = new Set<string>()
    const pendingAllKeys = new Set<string>()
    const desiredKeys = new Set<string>()
    const coarseRequests = new Map<
      string,
      { coord: PyramidTileCoord; levelInfo: NormalizedPyramidLevel; distanceSq: number }
    >()

    for (const item of rawVisible) {
      const key = pyramidTileKey(item.coord)
      const worldRect = tileWorldRect(
        targetLevel,
        baseLevel.width,
        baseLevel.height,
        item.coord.tx,
        item.coord.ty,
        tileSize,
      )
      const exactTile = this.cache.get(key)
      if (exactTile) {
        const resolved: ResolvedViewportTile = {
          coord: item.coord,
          key,
          worldRect,
          status: 'exact',
          tile: exactTile,
          uvRect: { ...FULL_UV_RECT },
          isFallback: false,
          distanceSq: item.distanceSq,
        }
        const meta: ViewportSlotMeta = {
          coord: item.coord,
          key,
          worldRect,
          distanceSq: item.distanceSq,
          bestLevel: targetLevel.level,
          current: resolved,
        }
        slots.push(meta)
        slotByKey.set(key, meta)
        continue
      }

      // Missing exact tile: look for the finest cached coarser parent tile + exact UV sub-rect.
      let bestFallback: { tile: DecodedPyramidTile; uvRect: UvRect; level: number } | null = null
      for (const coarse of coarserLevels) {
        const coarseTileSize = options.tileSize ?? coarse.tileSize ?? tileSize
        const mapping = computeCoarseParentUv(
          targetLevel,
          item.coord.tx,
          item.coord.ty,
          tileSize,
          coarse,
          coarseTileSize,
        )
        const parentCoord: PyramidTileCoord = {
          assetId: options.assetId,
          level: coarse.level,
          tx: mapping.tx,
          ty: mapping.ty,
          tileSize: coarseTileSize,
        }
        const parentTile = this.cache.get(pyramidTileKey(parentCoord))
        if (parentTile) {
          bestFallback = { tile: parentTile, uvRect: mapping.uvRect, level: coarse.level }
          break
        }
      }

      const resolved: ResolvedViewportTile = bestFallback
        ? {
            coord: item.coord,
            key,
            worldRect,
            status: 'fallback',
            tile: bestFallback.tile,
            uvRect: bestFallback.uvRect,
            isFallback: true,
            distanceSq: item.distanceSq,
          }
        : {
            coord: item.coord,
            key,
            worldRect,
            status: 'pending',
            tile: null,
            uvRect: { ...FULL_UV_RECT },
            isFallback: false,
            distanceSq: item.distanceSq,
          }

      const meta: ViewportSlotMeta = {
        coord: item.coord,
        key,
        worldRect,
        distanceSq: item.distanceSq,
        bestLevel: bestFallback ? bestFallback.level : Infinity,
        current: resolved,
      }
      slots.push(meta)
      slotByKey.set(key, meta)
      desiredKeys.add(key)
      pendingVisibleKeys.add(key)
      pendingAllKeys.add(key)

      // Schedule missing coarser parent tiles strictly finer than any already-cached fallback.
      if (prefetchCoarse && coarserLevels.length > 0 && maxCoarsePrefetchLevels > 0) {
        const eligibleCoarse = coarserLevels.filter((c) => c.level < meta.bestLevel)
        // Pick coarsest tiers first up to `maxCoarsePrefetchLevels` so progressive reveal flows coarsest -> finest.
        const selectedCoarse =
          eligibleCoarse.length <= maxCoarsePrefetchLevels
            ? eligibleCoarse
            : eligibleCoarse.slice(eligibleCoarse.length - maxCoarsePrefetchLevels)
        for (const coarse of selectedCoarse) {
          const coarseTileSize = options.tileSize ?? coarse.tileSize ?? tileSize
          const mapping = computeCoarseParentUv(
            targetLevel,
            item.coord.tx,
            item.coord.ty,
            tileSize,
            coarse,
            coarseTileSize,
          )
          const parentCoord: PyramidTileCoord = {
            assetId: options.assetId,
            level: coarse.level,
            tx: mapping.tx,
            ty: mapping.ty,
            tileSize: coarseTileSize,
          }
          const parentKey = pyramidTileKey(parentCoord)
          if (!this.cache.has(parentKey)) {
            const prev = coarseRequests.get(parentKey)
            if (!prev || item.distanceSq < prev.distanceSq) {
              coarseRequests.set(parentKey, {
                coord: parentCoord,
                levelInfo: coarse,
                distanceSq: item.distanceSq,
              })
            }
          }
        }
      }
    }

    const coarseKeys = new Set<string>()
    for (const [parentKey] of coarseRequests) {
      coarseKeys.add(parentKey)
      desiredKeys.add(parentKey)
      pendingAllKeys.add(parentKey)
    }

    const overscanCoords: PyramidTileCoord[] = []
    const overscanKeys = new Set<string>()
    for (const item of rawOverscan) {
      overscanCoords.push(item.coord)
      const key = pyramidTileKey(item.coord)
      if (!this.cache.has(key)) {
        overscanKeys.add(key)
        desiredKeys.add(key)
        pendingAllKeys.add(key)
      }
    }

    let resolveVisible!: (snapshot: ViewportTileSnapshot) => void
    let resolveAll!: (snapshot: ViewportTileSnapshot) => void
    const visibleDone = new Promise<ViewportTileSnapshot>((r) => {
      resolveVisible = r
    })
    const done = new Promise<ViewportTileSnapshot>((r) => {
      resolveAll = r
    })

    const state: ActiveViewportState = {
      requestId,
      assetId: options.assetId,
      levels,
      targetLevel,
      tileSize,
      slots,
      slotByKey,
      overscanCoords,
      overscanKeys,
      coarseKeys,
      desiredKeys,
      pendingVisibleKeys,
      pendingAllKeys,
      cancelled: false,
      superseded: false,
      onTileReady: options.onTileReady,
      onViewportUpdate: options.onViewportUpdate,
      onTileError: options.onTileError,
      visibleResolved: false,
      allResolved: false,
      resolveVisible,
      resolveAll,
    }

    // Supersede the previous viewport and immediately abort all obsolete out-of-viewport fetches.
    const prevViewport = this.activeViewport
    this.activeViewport = state
    if (prevViewport) {
      this.supersedeViewport(prevViewport, desiredKeys)
    }

    // Register coarse parent jobs (tier 0, coarsest first via subPriority = -level).
    for (const [parentKey, req] of coarseRequests) {
      this.subscribeViewportJob(
        state,
        parentKey,
        req.coord,
        req.levelInfo.downsample,
        0,
        -req.levelInfo.level,
        req.distanceSq,
      )
    }

    // Register visible exact-LOD jobs (tier 1, center-outward).
    for (const slot of slots) {
      if (pendingVisibleKeys.has(slot.key)) {
        this.subscribeViewportJob(
          state,
          slot.key,
          slot.coord,
          targetLevel.downsample,
          1,
          0,
          slot.distanceSq,
        )
      }
    }

    // Register 1-tile pan border overscan jobs (tier 2, center-outward).
    for (const item of rawOverscan) {
      const key = pyramidTileKey(item.coord)
      if (overscanKeys.has(key)) {
        this.subscribeViewportJob(
          state,
          key,
          item.coord,
          targetLevel.downsample,
          2,
          0,
          item.distanceSq,
        )
      }
    }

    this.checkViewportCompletion(state)
    this.pumpQueue()

    const initialSnapshot = this.buildSnapshot(state)
    return {
      ...initialSnapshot,
      visibleDone,
      done,
      cancel: () => {
        this.cancelViewport(state)
      },
    }
  }

  /**
   * Immediately abort all queued and in-flight tile fetches.
   */
  cancelAll(): void {
    if (this.activeViewport) {
      const vp = this.activeViewport
      this.activeViewport = null
      vp.cancelled = true
      this.finalizeViewportPromises(vp)
    }
    const jobsToAbort = [...this.queue, ...this.inFlight.values()]
    for (const job of jobsToAbort) {
      this.abortJob(job)
    }
  }

  /**
   * Abort all pending fetches and clear the decoded tile cache.
   */
  dispose(): void {
    this.cancelAll()
    this.cache.clear()
  }

  private buildSnapshot(state: ActiveViewportState): ViewportTileSnapshot {
    const tiles = state.slots.map((s) => ({
      ...s.current,
      uvRect: { ...s.current.uvRect },
      worldRect: { ...s.current.worldRect },
    }))
    let pendingOverscanCount = 0
    for (const key of state.overscanKeys) {
      if (state.pendingAllKeys.has(key)) pendingOverscanCount++
    }
    return {
      requestId: state.requestId,
      assetId: state.assetId,
      level: state.targetLevel.level,
      downsample: state.targetLevel.downsample,
      tileSize: state.tileSize,
      tiles,
      overscanCoords: state.overscanCoords,
      complete: state.pendingVisibleKeys.size === 0,
      pendingVisibleCount: state.pendingVisibleKeys.size,
      pendingOverscanCount,
    }
  }

  private finalizeViewportPromises(state: ActiveViewportState): void {
    const snapshot = this.buildSnapshot(state)
    if (!state.visibleResolved) {
      state.visibleResolved = true
      state.resolveVisible(snapshot)
    }
    if (!state.allResolved) {
      state.allResolved = true
      state.resolveAll(snapshot)
    }
  }

  private checkViewportCompletion(state: ActiveViewportState): void {
    if (!state.visibleResolved && state.pendingVisibleKeys.size === 0) {
      state.visibleResolved = true
      state.resolveVisible(this.buildSnapshot(state))
    }
    if (!state.allResolved && state.pendingAllKeys.size === 0) {
      state.allResolved = true
      state.resolveAll(this.buildSnapshot(state))
    }
  }

  private supersedeViewport(prev: ActiveViewportState, nextDesiredKeys: Set<string>): void {
    prev.superseded = true
    const allJobs = [...this.queue, ...this.inFlight.values()]
    for (const job of allJobs) {
      if (!job.subscribers.has(prev)) continue
      job.subscribers.delete(prev)
      if (!nextDesiredKeys.has(job.key) && job.subscribers.size === 0 && job.directWaiters.size === 0) {
        this.abortJob(job)
      }
    }
    this.finalizeViewportPromises(prev)
  }

  private cancelViewport(state: ActiveViewportState): void {
    if (state.cancelled || state.superseded) return
    state.cancelled = true
    if (this.activeViewport === state) {
      this.activeViewport = null
    }
    const allJobs = [...this.queue, ...this.inFlight.values()]
    for (const job of allJobs) {
      if (!job.subscribers.has(state)) continue
      job.subscribers.delete(state)
      if (job.subscribers.size === 0 && job.directWaiters.size === 0) {
        this.abortJob(job)
      }
    }
    this.finalizeViewportPromises(state)
    this.pumpQueue()
  }

  private createJob(
    key: string,
    coord: PyramidTileCoord,
    fallbackDownsample: number,
    tier: number,
    subPriority: number,
    distanceSq: number,
  ): TileFetchJob {
    return {
      key,
      coord,
      fallbackDownsample,
      tier,
      subPriority,
      distanceSq,
      subscribers: new Set(),
      directWaiters: new Set(),
      controller: new AbortController(),
      state: 'queued',
    }
  }

  private subscribeViewportJob(
    state: ActiveViewportState,
    key: string,
    coord: PyramidTileCoord,
    fallbackDownsample: number,
    tier: number,
    subPriority: number,
    distanceSq: number,
  ): void {
    const existing = this.inFlight.get(key) ?? this.queuedByKey.get(key)
    if (existing) {
      const hadSubscribers = existing.subscribers.size > 0
      existing.subscribers.add(state)
      // Always update queued priority to reflect the active viewport's tier & center distance.
      if (existing.state === 'queued') {
        if (!hadSubscribers) {
          existing.tier = tier
          existing.subPriority = subPriority
          existing.distanceSq = distanceSq
        } else {
          existing.tier = Math.min(existing.tier, tier)
          existing.subPriority =
            existing.tier === 0 ? Math.min(existing.subPriority, subPriority) : subPriority
          existing.distanceSq = Math.min(existing.distanceSq, distanceSq)
        }
      }
      return
    }
    const job = this.createJob(key, coord, fallbackDownsample, tier, subPriority, distanceSq)
    job.subscribers.add(state)
    this.enqueueJob(job)
  }

  private enqueueJob(job: TileFetchJob): void {
    this.queue.push(job)
    this.queuedByKey.set(job.key, job)
  }

  private dequeueHighestPriorityJob(): TileFetchJob | undefined {
    if (this.queue.length === 0) return undefined
    let bestIdx = 0
    for (let i = 1; i < this.queue.length; i++) {
      if (compareJobs(this.queue[i]!, this.queue[bestIdx]!) < 0) {
        bestIdx = i
      }
    }
    const [job] = this.queue.splice(bestIdx, 1)
    if (job) this.queuedByKey.delete(job.key)
    return job
  }

  private abortJob(job: TileFetchJob): void {
    if (job.state === 'aborted' || job.state === 'settled') return
    const prevState = job.state
    job.state = 'aborted'
    this.abortCount++

    if (prevState === 'queued') {
      const idx = this.queue.indexOf(job)
      if (idx >= 0) this.queue.splice(idx, 1)
      this.queuedByKey.delete(job.key)
    } else if (prevState === 'in-flight') {
      this.inFlight.delete(job.key)
    }

    const abortErr = createAbortError(`Pyramid tile ${job.key} aborted`)
    try {
      job.controller.abort(abortErr)
    } catch {
      // Ignore secondary abort listener exceptions.
    }

    for (const waiter of job.directWaiters) {
      waiter.cleanupAbort?.()
      waiter.reject(abortErr)
    }
    job.directWaiters.clear()
    job.subscribers.clear()
  }

  private buildRequestHeaders(): Headers {
    const headers = new Headers(this.extraHeaders)
    if (!headers.has('Accept')) {
      headers.set('Accept', 'application/octet-stream')
    }
    if (this.bearerToken) {
      headers.set('Authorization', `Bearer ${this.bearerToken}`)
    }
    return headers
  }

  private pumpQueue(): void {
    while (this.inFlight.size < this.maxConcurrency && this.queue.length > 0) {
      const job = this.dequeueHighestPriorityJob()
      if (!job || job.state !== 'queued') continue
      job.state = 'in-flight'
      this.inFlight.set(job.key, job)
      void this.executeJob(job)
    }
  }

  private isJobAborted(job: TileFetchJob): boolean {
    return job.state === 'aborted' || job.controller.signal.aborted
  }

  private async executeJob(job: TileFetchJob): Promise<void> {
    const url = this.buildTileUrl(job.coord)
    const headers = this.buildRequestHeaders()

    try {
      const response = await this.fetchImpl(url, {
        method: 'GET',
        headers,
        signal: job.controller.signal,
      })

      if (this.isJobAborted(job)) {
        return
      }

      const decoded = await parsePyramidTileResponse(
        response,
        job.coord,
        url,
        job.fallbackDownsample,
      )

      if (this.isJobAborted(job)) {
        return
      }

      job.state = 'settled'
      this.inFlight.delete(job.key)
      this.cache.set(decoded)

      for (const waiter of job.directWaiters) {
        waiter.cleanupAbort?.()
        waiter.resolve(decoded)
      }
      job.directWaiters.clear()

      const subscribers = [...job.subscribers]
      job.subscribers.clear()
      for (const vp of subscribers) {
        this.deliverTileToViewport(vp, job.key, decoded)
      }
    } catch (err) {
      if (job.state === 'aborted' || job.controller.signal.aborted || isAbortError(err)) {
        if (job.state === 'in-flight') {
          job.state = 'aborted'
          this.inFlight.delete(job.key)
        }
      } else {
        job.state = 'settled'
        this.inFlight.delete(job.key)
        const error = err instanceof Error ? err : new Error(String(err))

        for (const waiter of job.directWaiters) {
          waiter.cleanupAbort?.()
          waiter.reject(error)
        }
        job.directWaiters.clear()

        const subscribers = [...job.subscribers]
        job.subscribers.clear()
        for (const vp of subscribers) {
          this.deliverErrorToViewport(vp, job.key, job.coord, error)
        }
      }
    } finally {
      this.pumpQueue()
    }
  }

  private deliverTileToViewport(
    state: ActiveViewportState,
    key: string,
    tile: DecodedPyramidTile,
  ): void {
    if (state.cancelled || state.superseded) return

    state.pendingAllKeys.delete(key)

    // Case 1: Exact-LOD visible tile.
    const directSlot = state.slotByKey.get(key)
    if (directSlot) {
      state.pendingVisibleKeys.delete(key)
      directSlot.bestLevel = state.targetLevel.level
      directSlot.current = {
        coord: directSlot.coord,
        key: directSlot.key,
        worldRect: directSlot.worldRect,
        status: 'exact',
        tile,
        uvRect: { ...FULL_UV_RECT },
        isFallback: false,
        distanceSq: directSlot.distanceSq,
      }
      const snapshot = this.buildSnapshot(state)
      state.onTileReady?.({
        requestId: state.requestId,
        kind: 'exact',
        tile,
        targetLevel: state.targetLevel.level,
        affectedSlots: [{ ...directSlot.current, uvRect: { ...FULL_UV_RECT }, worldRect: { ...directSlot.worldRect } }],
        snapshot,
      })
      state.onViewportUpdate?.(snapshot)
      this.checkViewportCompletion(state)
      return
    }

    // Case 2: Coarser parent tile improving one or more still-pending visible slots.
    if (state.coarseKeys.has(key)) {
      const coarseLevel = state.levels.find((l) => l.level === tile.level)
      const affectedSlots: ResolvedViewportTile[] = []
      if (coarseLevel) {
        for (const slot of state.slots) {
          // Never downgrade an exact tile or a finer fallback already attached to this slot.
          if (slot.bestLevel <= coarseLevel.level) continue
          const mapping = computeCoarseParentUv(
            state.targetLevel,
            slot.coord.tx,
            slot.coord.ty,
            state.tileSize,
            coarseLevel,
            tile.tileSize,
          )
          if (mapping.tx === tile.tx && mapping.ty === tile.ty) {
            slot.bestLevel = coarseLevel.level
            slot.current = {
              coord: slot.coord,
              key: slot.key,
              worldRect: slot.worldRect,
              status: 'fallback',
              tile,
              uvRect: mapping.uvRect,
              isFallback: true,
              distanceSq: slot.distanceSq,
            }
            affectedSlots.push({
              ...slot.current,
              uvRect: { ...mapping.uvRect },
              worldRect: { ...slot.worldRect },
            })
          }
        }
      }
      if (affectedSlots.length > 0) {
        const snapshot = this.buildSnapshot(state)
        state.onTileReady?.({
          requestId: state.requestId,
          kind: 'coarse',
          tile,
          targetLevel: state.targetLevel.level,
          affectedSlots,
          snapshot,
        })
        state.onViewportUpdate?.(snapshot)
      }
      this.checkViewportCompletion(state)
      return
    }

    // Case 3: 1-tile pan border overscan tile.
    if (state.overscanKeys.has(key)) {
      const snapshot = this.buildSnapshot(state)
      state.onTileReady?.({
        requestId: state.requestId,
        kind: 'overscan',
        tile,
        targetLevel: state.targetLevel.level,
        affectedSlots: [],
        snapshot,
      })
      this.checkViewportCompletion(state)
    }
  }

  private deliverErrorToViewport(
    state: ActiveViewportState,
    key: string,
    coord: PyramidTileCoord,
    error: Error,
  ): void {
    if (state.cancelled || state.superseded) return
    state.pendingVisibleKeys.delete(key)
    state.pendingAllKeys.delete(key)
    state.onTileError?.(error, coord)
    this.checkViewportCompletion(state)
  }
}
