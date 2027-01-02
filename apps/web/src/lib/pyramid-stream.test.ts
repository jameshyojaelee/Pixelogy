import { describe, expect, it, vi } from 'vitest'
import {
  BIOIMG_DEFAULT_BASE_URL,
  BIOIMG_WINDOWS_BASE_URL,
  DEFAULT_MAX_CACHE_BYTES,
  DEFAULT_MAX_CONCURRENCY,
  PIXELOGY_SERVE_DEFAULT_BASE_URL,
  PYRAMID_HEADERS,
  PyramidStreamClient,
  PyramidStreamHttpError,
  PyramidStreamProtocolError,
  PyramidTileLruCache,
  buildPyramidTileUrl,
  computeCoarseParentUv,
  decodeLittleEndianPixels,
  normalizePyramidLevels,
  parsePyramidTileHeaders,
  selectPyramidLevel,
  viewportFromCamera,
  type DecodedPyramidTile,
  type ProgressiveTileEvent,
  type PyramidLevelDescriptor,
  type PyramidTileDtype,
} from './pyramid-stream'

interface MockTileSpec {
  width: number
  height: number
  dtype: 'uint8' | 'uint16' | 'int16' | 'float32' | PyramidTileDtype
  bitDepth?: number
  samplesPerPixel?: number
  sha256?: string
  assetId?: string
  level?: number
  downsample?: number
  values?: number[]
  extraBytes?: number
}

function makeLittleEndianBytes(
  dtype: MockTileSpec['dtype'],
  values: number[],
  extraBytes = 0,
): ArrayBuffer {
  const norm = dtype.toLowerCase()
  const bpe = norm === 'u8' || norm === 'uint8' ? 1 : norm === 'f32' || norm === 'float32' ? 4 : 2
  const buf = new ArrayBuffer(values.length * bpe + extraBytes)
  const view = new DataView(buf)
  for (let i = 0; i < values.length; i++) {
    const v = values[i]!
    if (norm === 'u8' || norm === 'uint8') {
      view.setUint8(i, v)
    } else if (norm === 'u16' || norm === 'uint16') {
      view.setUint16(i * 2, v, true)
    } else if (norm === 'i16' || norm === 'int16') {
      view.setInt16(i * 2, v, true)
    } else {
      view.setFloat32(i * 4, v, true)
    }
  }
  return buf
}

function makeBinaryTileResponse(spec: MockTileSpec): Response {
  const spp = spec.samplesPerPixel ?? 1
  const count = spec.width * spec.height * spp
  const values =
    spec.values ??
    Array.from({ length: count }, (_, idx) => {
      if (spec.dtype === 'f32' || spec.dtype === 'float32') return idx * 0.25 - 1.5
      if (spec.dtype === 'i16' || spec.dtype === 'int16') return (idx % 200) - 100
      if (spec.dtype === 'u8' || spec.dtype === 'uint8') return idx & 0xff
      return (idx * 17) & 0xffff
    })
  const body = makeLittleEndianBytes(spec.dtype, values, spec.extraBytes ?? 0)
  const bitDepth =
    spec.bitDepth ??
    (spec.dtype === 'u8' || spec.dtype === 'uint8'
      ? 8
      : spec.dtype === 'f32' || spec.dtype === 'float32'
        ? 32
        : 16)

  const headers = new Headers({
    'Content-Type': 'application/octet-stream',
    [PYRAMID_HEADERS.WIDTH]: String(spec.width),
    [PYRAMID_HEADERS.HEIGHT]: String(spec.height),
    [PYRAMID_HEADERS.CHANNELS]: String(spp),
    [PYRAMID_HEADERS.SAMPLES_PER_PIXEL]: String(spp),
    [PYRAMID_HEADERS.DTYPE]: spec.dtype,
    [PYRAMID_HEADERS.BIT_DEPTH]: String(bitDepth),
    [PYRAMID_HEADERS.SHA256]: spec.sha256 ?? `sha256-l${spec.level ?? 0}-${spec.width}x${spec.height}`,
    [PYRAMID_HEADERS.ASSET_ID]: spec.assetId ?? 'asset-test',
    [PYRAMID_HEADERS.LEVEL]: String(spec.level ?? 0),
    [PYRAMID_HEADERS.DOWNSAMPLE]: (spec.downsample ?? 1).toFixed(6),
  })
  return new Response(body, { status: 200, headers })
}

interface DeferredFetch {
  url: string
  init?: RequestInit
  level: number
  tx: number
  ty: number
  signal: AbortSignal | undefined
  resolve: (response: Response) => void
  reject: (err: unknown) => void
}

function parseTileUrlParts(url: string): { assetId: string; level: number; tx: number; ty: number; tileSize: number } {
  const match = url.match(/\/pyramid\/([^/]+)\/(\d+)\/(\d+)\/(\d+)\?tile_size=(\d+)/)
  if (!match) throw new Error(`Unexpected pyramid tile URL: ${url}`)
  return {
    assetId: decodeURIComponent(match[1]!),
    level: Number(match[2]!),
    tx: Number(match[3]!),
    ty: Number(match[4]!),
    tileSize: Number(match[5]!),
  }
}

function createControlledFetcher() {
  const calls: DeferredFetch[] = []
  const callWaiters = new Map<number, Array<(call: DeferredFetch) => void>>()
  let active = 0
  let peakActive = 0

  const fetchImpl = vi.fn((input: RequestInfo | URL, init?: RequestInit): Promise<Response> => {
    const url = String(input)
    const parts = parseTileUrlParts(url)
    const signal = init?.signal ?? undefined
    active++
    if (active > peakActive) peakActive = active

    return new Promise<Response>((resolve, reject) => {
      let settled = false
      const done = () => {
        if (settled) return false
        settled = true
        active--
        return true
      }

      const entry: DeferredFetch = {
        url,
        init,
        level: parts.level,
        tx: parts.tx,
        ty: parts.ty,
        signal,
        resolve: (resp) => {
          if (done()) resolve(resp)
        },
        reject: (err) => {
          if (done()) reject(err)
        },
      }
      const idx = calls.length
      calls.push(entry)
      const waiting = callWaiters.get(idx)
      if (waiting) {
        callWaiters.delete(idx)
        for (const cb of waiting) cb(entry)
      }

      if (signal) {
        const onAbort = () => {
          const err = new DOMException('Aborted', 'AbortError')
          entry.reject(err)
        }
        if (signal.aborted) {
          onAbort()
        } else {
          signal.addEventListener('abort', onAbort, { once: true })
        }
      }
    })
  })

  const waitForCall = (index: number): Promise<DeferredFetch> => {
    if (calls[index]) return Promise.resolve(calls[index]!)
    return new Promise<DeferredFetch>((resolve) => {
      const list = callWaiters.get(index) ?? []
      list.push(resolve)
      callWaiters.set(index, list)
    })
  }

  return {
    fetchImpl: fetchImpl as unknown as typeof fetch,
    spy: fetchImpl,
    calls,
    waitForCall,
    getActive: () => active,
    getPeakActive: () => peakActive,
  }
}

const THREE_LEVEL_PYRAMID: PyramidLevelDescriptor[] = [
  { level: 0, width: 1024, height: 1024, downsample: 1.0, tile_size: 512, samples_per_pixel: 1, effective_bit_depth: 16 },
  { level: 1, width: 512, height: 512, downsample: 2.0, tile_size: 512, samples_per_pixel: 1, effective_bit_depth: 16 },
  { level: 2, width: 256, height: 256, downsample: 4.0, tile_size: 512, samples_per_pixel: 1, effective_bit_depth: 16 },
]

describe('pyramid-stream binary header parsing & little-endian TypedArray decoding', () => {
  it('parses u8, u16 (including 12-bit depth), i16, and f32 responses matching protocol.rs headers', async () => {
    const u8Values = [0, 42, 128, 255]
    const u16Values = [0, 1023, 4095, 65535]
    const i16Values = [-32768, -12, 0, 12345]
    const f32Values = [-3.5, 0.0, 1.25, 1024.75]

    const responses = new Map<string, Response>([
      [
        'u8-asset',
        makeBinaryTileResponse({
          width: 2,
          height: 2,
          dtype: 'uint8',
          bitDepth: 8,
          samplesPerPixel: 1,
          sha256: 'aa'.repeat(32),
          assetId: 'u8-asset',
          level: 0,
          downsample: 1.0,
          values: u8Values,
        }),
      ],
      [
        'u16-asset',
        makeBinaryTileResponse({
          width: 2,
          height: 2,
          dtype: 'uint16',
          bitDepth: 12,
          samplesPerPixel: 1,
          sha256: 'bb'.repeat(32),
          assetId: 'u16-asset',
          level: 1,
          downsample: 2.0,
          values: u16Values,
        }),
      ],
      [
        'i16-asset',
        makeBinaryTileResponse({
          width: 2,
          height: 2,
          dtype: 'int16',
          bitDepth: 16,
          samplesPerPixel: 1,
          sha256: 'cc'.repeat(32),
          assetId: 'i16-asset',
          level: 2,
          downsample: 4.0,
          values: i16Values,
        }),
      ],
      [
        'f32-asset',
        makeBinaryTileResponse({
          width: 2,
          height: 2,
          dtype: 'float32',
          bitDepth: 32,
          samplesPerPixel: 1,
          sha256: 'dd'.repeat(32),
          assetId: 'f32-asset',
          level: 3,
          downsample: 8.5,
          values: f32Values,
        }),
      ],
    ])

    const client = new PyramidStreamClient({
      mode: 'bioimg',
      fetchImpl: (async (input: RequestInfo | URL) => {
        const parts = parseTileUrlParts(String(input))
        return responses.get(parts.assetId)!
      }) as typeof fetch,
    })

    const tU8 = await client.fetchTile({ assetId: 'u8-asset', level: 0, tx: 0, ty: 0, tileSize: 512 })
    expect(tU8.dtype).toBe('u8')
    expect(tU8.bitDepth).toBe(8)
    expect(tU8.width).toBe(2)
    expect(tU8.height).toBe(2)
    expect(tU8.level).toBe(0)
    expect(tU8.downsample).toBe(1)
    expect(tU8.sha256).toBe('aa'.repeat(32))
    expect(tU8.data).toBeInstanceOf(Uint8Array)
    expect(Array.from(tU8.data)).toEqual(u8Values)
    expect(tU8.byteLength).toBe(4)

    const tU16 = await client.fetchTile({ assetId: 'u16-asset', level: 1, tx: 0, ty: 0, tileSize: 512 })
    expect(tU16.dtype).toBe('u16')
    expect(tU16.bitDepth).toBe(12)
    expect(tU16.level).toBe(1)
    expect(tU16.downsample).toBe(2)
    expect(tU16.sha256).toBe('bb'.repeat(32))
    expect(tU16.data).toBeInstanceOf(Uint16Array)
    expect(Array.from(tU16.data)).toEqual(u16Values)
    expect(tU16.byteLength).toBe(8)

    const tI16 = await client.fetchTile({ assetId: 'i16-asset', level: 2, tx: 0, ty: 0, tileSize: 512 })
    expect(tI16.dtype).toBe('i16')
    expect(tI16.bitDepth).toBe(16)
    expect(tI16.level).toBe(2)
    expect(tI16.downsample).toBe(4)
    expect(tI16.sha256).toBe('cc'.repeat(32))
    expect(tI16.data).toBeInstanceOf(Int16Array)
    expect(Array.from(tI16.data)).toEqual(i16Values)
    expect(tI16.byteLength).toBe(8)

    const tF32 = await client.fetchTile({ assetId: 'f32-asset', level: 3, tx: 0, ty: 0, tileSize: 512 })
    expect(tF32.dtype).toBe('f32')
    expect(tF32.bitDepth).toBe(32)
    expect(tF32.level).toBe(3)
    expect(tF32.downsample).toBeCloseTo(8.5, 6)
    expect(tF32.sha256).toBe('dd'.repeat(32))
    expect(tF32.data).toBeInstanceOf(Float32Array)
    expect(Array.from(tF32.data)).toEqual(f32Values)
    expect(tF32.byteLength).toBe(16)

    // Verify per-tile SHA-256 provenance registry
    const prov = client.getTileProvenance({ assetId: 'u16-asset', level: 1, tx: 0, ty: 0, tileSize: 512 })
    expect(prov).toMatchObject({
      assetId: 'u16-asset',
      level: 1,
      dtype: 'u16',
      bitDepth: 12,
      downsample: 2,
      sha256: 'bb'.repeat(32),
      byteLength: 8,
    })
    expect(client.listCachedProvenance()).toHaveLength(4)
    expect(client.listCachedProvenance('f32-asset')).toHaveLength(1)
  })

  it('supports RGB multi-sample tiles via X-Pixelogy-SamplesPerPixel / X-Pixelogy-Channels', async () => {
    const rgb = [255, 0, 128, 10, 20, 30, 40, 50, 60, 70, 80, 90]
    const client = new PyramidStreamClient({
      fetchImpl: (async () =>
        makeBinaryTileResponse({
          width: 2,
          height: 2,
          dtype: 'u8',
          samplesPerPixel: 3,
          sha256: 'rgb-sha',
          values: rgb,
        })) as typeof fetch,
    })
    const tile = await client.fetchTile({ assetId: 'wsi-rgb', level: 0, tx: 0, ty: 0, tileSize: 512 })
    expect(tile.samplesPerPixel).toBe(3)
    expect(tile.data).toBeInstanceOf(Uint8Array)
    expect(Array.from(tile.data)).toEqual(rgb)
    expect(tile.byteLength).toBe(12)
  })

  it('rejects malformed headers, truncated binary payloads, and HTTP errors explicitly', async () => {
    expect(() => parsePyramidTileHeaders(new Headers({ 'X-Pixelogy-Dtype': 'uint8' }))).toThrow(
      PyramidStreamProtocolError,
    )
    expect(() =>
      parsePyramidTileHeaders(
        new Headers({
          'X-Pixelogy-Width': '4',
          'X-Pixelogy-Height': '4',
          'X-Pixelogy-Dtype': 'float64',
        }),
      ),
    ).toThrow(PyramidStreamProtocolError)
    expect(() => decodeLittleEndianPixels(new ArrayBuffer(3), 'u16')).toThrow(PyramidStreamProtocolError)
    expect(() => decodeLittleEndianPixels(new ArrayBuffer(8), 'f32', 4)).toThrow(
      PyramidStreamProtocolError,
    )

    const truncatedClient = new PyramidStreamClient({
      fetchImpl: (async () =>
        makeBinaryTileResponse({
          width: 4,
          height: 4,
          dtype: 'u16',
          values: [1, 2, 3], // only 3 samples instead of 16
        })) as typeof fetch,
    })
    await expect(
      truncatedClient.fetchTile({ assetId: 'bad', level: 0, tx: 0, ty: 0, tileSize: 512 }),
    ).rejects.toBeInstanceOf(PyramidStreamProtocolError)

    const httpErrClient = new PyramidStreamClient({
      fetchImpl: (async () => new Response('{"error":"out of bounds"}', { status: 404 })) as typeof fetch,
    })
    await expect(
      httpErrClient.fetchTile({ assetId: 'missing', level: 0, tx: 99, ty: 99, tileSize: 512 }),
    ).rejects.toSatisfy((err: unknown) => err instanceof PyramidStreamHttpError && err.status === 404)
  })
})

describe('pyramid-stream endpoint URLs & bearer token forwarding', () => {
  it('builds exact desktop bioimg:// and pixelogy-serve URLs and forwards bearer tokens', async () => {
    expect(
      buildPyramidTileUrl(BIOIMG_DEFAULT_BASE_URL, {
        assetId: 'asset-42',
        level: 2,
        tx: 3,
        ty: 4,
        tileSize: 512,
      }),
    ).toBe('bioimg://localhost/pyramid/asset-42/2/3/4?tile_size=512')

    expect(
      buildPyramidTileUrl(BIOIMG_WINDOWS_BASE_URL, {
        assetId: 'slide/with space',
        level: 0,
        tx: 1,
        ty: 2,
        tileSize: 256,
      }),
    ).toBe('http://bioimg.localhost/pyramid/slide%2Fwith%20space/0/1/2?tile_size=256')

    const seenCalls: Array<{ url: string; auth: string | null; accept: string | null }> = []
    const mockFetch = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const h = new Headers(init?.headers)
      seenCalls.push({
        url: String(input),
        auth: h.get('Authorization'),
        accept: h.get('Accept'),
      })
      return makeBinaryTileResponse({ width: 4, height: 4, dtype: 'uint8', level: 1, downsample: 2 })
    })

    // 1. pixelogy-serve mode with bearer token
    const serveClient = new PyramidStreamClient({
      mode: 'serve',
      bearerToken: 'secret-lab-token-123',
      fetchImpl: mockFetch as unknown as typeof fetch,
    })
    expect(serveClient.endpointBaseUrl).toBe(PIXELOGY_SERVE_DEFAULT_BASE_URL)
    await serveClient.fetchTile({ assetId: 'wsi-01', level: 1, tx: 2, ty: 3, tileSize: 512 })
    expect(seenCalls[0]).toEqual({
      url: 'http://127.0.0.1:47860/pyramid/wsi-01/1/2/3?tile_size=512',
      auth: 'Bearer secret-lab-token-123',
      accept: 'application/octet-stream',
    })

    // 2. Rotating / clearing bearer token dynamically
    serveClient.setBearerToken('rotated-token-456')
    await serveClient.fetchTile({ assetId: 'wsi-01', level: 1, tx: 2, ty: 4, tileSize: 512 })
    expect(seenCalls[1]?.auth).toBe('Bearer rotated-token-456')

    serveClient.setBearerToken(null)
    await serveClient.fetchTile({ assetId: 'wsi-01', level: 1, tx: 2, ty: 5, tileSize: 512 })
    expect(seenCalls[2]?.auth).toBeNull()

    // 3. Default bioimg:// mode without Authorization header
    const desktopClient = new PyramidStreamClient({
      mode: 'bioimg',
      fetchImpl: mockFetch as unknown as typeof fetch,
    })
    expect(desktopClient.endpointBaseUrl).toBe(BIOIMG_DEFAULT_BASE_URL)
    await desktopClient.fetchTile({ assetId: 'desk-1', level: 0, tx: 0, ty: 0, tileSize: 512 })
    expect(seenCalls[3]).toEqual({
      url: 'bioimg://localhost/pyramid/desk-1/0/0/0?tile_size=512',
      auth: null,
      accept: 'application/octet-stream',
    })
  })
})

describe('pyramid-stream concurrency cap, viewport-center priority & abort cancellation on pan', () => {
  it('enforces maxConcurrency (default 6 and custom cap) and prioritizes center tiles before edge/overscan tiles', async () => {
    expect(DEFAULT_MAX_CONCURRENCY).toBe(6)
    expect(DEFAULT_MAX_CACHE_BYTES).toBe(256 * 1024 * 1024)

    const fetcher = createControlledFetcher()
    const client = new PyramidStreamClient({
      maxConcurrency: 3,
      fetchImpl: fetcher.fetchImpl,
    })

    // Single-level 5x5 grid of 512x512 tiles (2560x2560)
    const levels: PyramidLevelDescriptor[] = [
      { level: 0, width: 2560, height: 2560, downsample: 1, tileSize: 512 },
    ]
    // Visible viewport covers center 3x3 tiles: tx in [1..3], ty in [1..3], centered directly on (2,2).
    // 1-tile pan overscan adds the outer ring (16 tiles) -> 9 visible + 16 overscan = 25 total tiles.
    const handle = client.requestViewportTiles({
      assetId: 'grid-5x5',
      levels,
      viewport: { x: 512, y: 512, width: 1536, height: 1536, zoom: 1.0 },
      tileSize: 512,
      overscanTiles: 1,
      prefetchCoarse: false,
    })

    expect(handle.tiles).toHaveLength(9)
    expect(handle.overscanCoords).toHaveLength(16)
    expect(fetcher.calls).toHaveLength(3)
    expect(fetcher.getPeakActive()).toBe(3)
    expect(client.getCacheStats().inFlight).toBe(3)
    expect(client.getCacheStats().queued).toBe(22)

    // First dispatched tile MUST be exact center (2, 2)!
    expect([fetcher.calls[0]!.tx, fetcher.calls[0]!.ty]).toEqual([2, 2])

    // Drain all 25 requests one-by-one while asserting concurrency NEVER exceeds 3
    for (let resolvedIndex = 0; resolvedIndex < 25; resolvedIndex++) {
      const call = await fetcher.waitForCall(resolvedIndex)
      expect(fetcher.getActive()).toBeLessThanOrEqual(3)
      expect(fetcher.getPeakActive()).toBeLessThanOrEqual(3)
      call.resolve(
        makeBinaryTileResponse({
          width: 4,
          height: 4,
          dtype: 'uint8',
          level: call.level,
          downsample: 1,
        }),
      )
    }

    const finalSnap = await handle.done
    expect(finalSnap.complete).toBe(true)
    expect(finalSnap.pendingVisibleCount).toBe(0)
    expect(finalSnap.pendingOverscanCount).toBe(0)
    expect(fetcher.calls).toHaveLength(25)
    expect(fetcher.getPeakActive()).toBe(3)

    // All 9 visible tiles (tx in 1..3, ty in 1..3) MUST have been dispatched before any overscan tile
    const first9 = fetcher.calls.slice(0, 9)
    for (const c of first9) {
      expect(c.tx).toBeGreaterThanOrEqual(1)
      expect(c.tx).toBeLessThanOrEqual(3)
      expect(c.ty).toBeGreaterThanOrEqual(1)
      expect(c.ty).toBeLessThanOrEqual(3)
    }
    const last16 = fetcher.calls.slice(9)
    for (const c of last16) {
      const isOuter = c.tx === 0 || c.tx === 4 || c.ty === 0 || c.ty === 4
      expect(isOuter).toBe(true)
    }
  })

  it('immediately aborts obsolete out-of-viewport fetches on fast pan while keeping overlapping tiles alive', async () => {
    const fetcher = createControlledFetcher()
    const client = new PyramidStreamClient({
      maxConcurrency: 4,
      fetchImpl: fetcher.fetchImpl,
    })

    const levels: PyramidLevelDescriptor[] = [
      { level: 0, width: 4096, height: 4096, downsample: 1, tileSize: 512 },
    ]
    const staleEvents: ProgressiveTileEvent[] = []
    const freshEvents: ProgressiveTileEvent[] = []

    // Viewport 1: tiles (0,0) and (1,0) visible, no overscan
    const vp1 = client.requestViewportTiles({
      assetId: 'pan-slide',
      levels,
      viewport: { x: 0, y: 0, width: 1024, height: 512, zoom: 1.0 },
      tileSize: 512,
      overscanTiles: 0,
      prefetchCoarse: false,
      onTileReady: (ev) => staleEvents.push(ev),
    })

    expect(fetcher.calls).toHaveLength(2)
    const call00 = fetcher.calls.find((c) => c.tx === 0 && c.ty === 0)!
    const call10 = fetcher.calls.find((c) => c.tx === 1 && c.ty === 0)!
    expect(call00.signal?.aborted).toBe(false)
    expect(call10.signal?.aborted).toBe(false)

    // Fast pan right by 1 tile -> Viewport 2 needs (1,0) [overlap!] and (2,0) [new!], dropping (0,0) [obsolete!]
    const vp2 = client.requestViewportTiles({
      assetId: 'pan-slide',
      levels,
      viewport: { x: 512, y: 0, width: 1024, height: 512, zoom: 1.0 },
      tileSize: 512,
      overscanTiles: 0,
      prefetchCoarse: false,
      onTileReady: (ev) => freshEvents.push(ev),
    })

    // (0,0) is aborted immediately; (1,0) stays alive without redundant refetch; (2,0) is dispatched!
    expect(call00.signal?.aborted).toBe(true)
    expect(call10.signal?.aborted).toBe(false)
    expect(fetcher.calls).toHaveLength(3)
    const call20 = fetcher.calls.find((c) => c.tx === 2 && c.ty === 0)!
    expect(call20.signal?.aborted).toBe(false)
    expect(client.getCacheStats().aborts).toBe(1)

    // Resolve surviving (1,0) and new (2,0)
    call10.resolve(makeBinaryTileResponse({ width: 4, height: 4, dtype: 'uint8', level: 0 }))
    call20.resolve(makeBinaryTileResponse({ width: 4, height: 4, dtype: 'uint8', level: 0 }))

    const snap2 = await vp2.done
    await vp1.done

    expect(snap2.complete).toBe(true)
    expect(staleEvents).toHaveLength(0) // Superseded viewport never receives stale callbacks
    expect(freshEvents).toHaveLength(2)
    expect(freshEvents.map((e) => `${e.tile.tx},${e.tile.ty}`).sort()).toEqual(['1,0', '2,0'])
  })

  it('aborts all queued and in-flight obsolete fetches when panning to a completely disjoint region', async () => {
    const fetcher = createControlledFetcher()
    const client = new PyramidStreamClient({
      maxConcurrency: 2,
      fetchImpl: fetcher.fetchImpl,
    })

    const levels: PyramidLevelDescriptor[] = [
      { level: 0, width: 4096, height: 4096, downsample: 1, tileSize: 512 },
    ]

    // Viewport 1 requests 4 tiles (2 in-flight, 2 queued)
    client.requestViewportTiles({
      assetId: 'disjoint',
      levels,
      viewport: { x: 0, y: 0, width: 1024, height: 1024, zoom: 1.0 },
      tileSize: 512,
      overscanTiles: 0,
      prefetchCoarse: false,
    })
    expect(fetcher.calls).toHaveLength(2)
    expect(client.getCacheStats().queued).toBe(2)

    // Pan to far bottom-right corner (tx=6..7, ty=6..7)
    const vp2 = client.requestViewportTiles({
      assetId: 'disjoint',
      levels,
      viewport: { x: 3072, y: 3072, width: 1024, height: 1024, zoom: 1.0 },
      tileSize: 512,
      overscanTiles: 0,
      prefetchCoarse: false,
    })

    // Both old in-flight calls aborted AND both old queued calls aborted (4 total aborts)
    expect(fetcher.calls[0]!.signal?.aborted).toBe(true)
    expect(fetcher.calls[1]!.signal?.aborted).toBe(true)
    expect(client.getCacheStats().aborts).toBe(4)

    // New viewport immediately fills the 2 concurrency slots with bottom-right tiles
    expect(fetcher.calls).toHaveLength(4)
    expect(fetcher.calls[2]!.tx).toBeGreaterThanOrEqual(6)
    expect(fetcher.calls[3]!.tx).toBeGreaterThanOrEqual(6)

    vp2.cancel()
    expect(fetcher.calls[2]!.signal?.aborted).toBe(true)
    expect(fetcher.calls[3]!.signal?.aborted).toBe(true)
    expect(client.getCacheStats().inFlight).toBe(0)
    expect(client.getCacheStats().queued).toBe(0)
  })

  it('defaults to maxConcurrency=6 and deduplicates concurrent fetchTile calls for the same tile', async () => {
    const fetcher = createControlledFetcher()
    const client = new PyramidStreamClient({
      fetchImpl: fetcher.fetchImpl,
    })

    // Fire 10 distinct tiles + 1 duplicate of tile (0,0) simultaneously
    const pDupA = client.fetchTile({ assetId: 'dedup', level: 0, tx: 0, ty: 0, tileSize: 512 })
    const pDupB = client.fetchTile({ assetId: 'dedup', level: 0, tx: 0, ty: 0, tileSize: 512 })
    const others = Array.from({ length: 9 }, (_, i) =>
      client.fetchTile({ assetId: 'dedup', level: 0, tx: i + 1, ty: 0, tileSize: 512 }),
    )

    // Default concurrency cap is strictly 6, with 4 remaining queued (duplicate merged into tile 0)
    expect(fetcher.calls).toHaveLength(6)
    expect(fetcher.getPeakActive()).toBe(6)
    expect(client.getCacheStats().queued).toBe(4)

    for (let i = 0; i < 10; i++) {
      const call = await fetcher.waitForCall(i)
      expect(fetcher.getPeakActive()).toBe(6)
      call.resolve(
        makeBinaryTileResponse({
          width: 2,
          height: 2,
          dtype: 'uint8',
          level: 0,
          sha256: `dedup-${call.tx}`,
        }),
      )
    }

    const [tA, tB] = await Promise.all([pDupA, pDupB, ...others])
    expect(tA).toBe(tB)
    expect(fetcher.spy).toHaveBeenCalledTimes(10)
    expect(fetcher.getPeakActive()).toBe(6)
  })
})

describe('pyramid-stream bounded-RAM LRU TypedArray cache eviction', () => {
  it('enforces maxCacheBytes with strict LRU eviction order and tracks cache stats', async () => {
    const evictedKeys: string[] = []
    // Each 4x4 uint16 tile = 16 * 2 = 32 bytes. Budget = 64 bytes => holds at most 2 tiles.
    const client = new PyramidStreamClient({
      maxCacheBytes: 64,
      onCacheEvict: (tile: DecodedPyramidTile) => evictedKeys.push(tile.key),
      fetchImpl: (async (input: RequestInfo | URL) => {
        const parts = parseTileUrlParts(String(input))
        return makeBinaryTileResponse({
          width: 4,
          height: 4,
          dtype: 'uint16',
          level: parts.level,
          sha256: `sha-${parts.tx}-${parts.ty}`,
        })
      }) as typeof fetch,
    })

    const c0 = { assetId: 'lru', level: 0, tx: 0, ty: 0, tileSize: 512 }
    const c1 = { assetId: 'lru', level: 0, tx: 1, ty: 0, tileSize: 512 }
    const c2 = { assetId: 'lru', level: 0, tx: 2, ty: 0, tileSize: 512 }

    await client.fetchTile(c0) // cache: [c0] (32B)
    await client.fetchTile(c1) // cache: [c0, c1] (64B)
    expect(client.getCacheStats().byteLength).toBe(64)
    expect(client.getCacheStats().tileCount).toBe(2)

    // Touch c0 to promote it to MRU -> c1 is now LRU!
    const hit = client.getCachedTile(c0)
    expect(hit?.sha256).toBe('sha-0-0')

    // Fetch c2 -> must evict c1 (LRU), NOT c0!
    await client.fetchTile(c2)
    expect(client.getCacheStats().byteLength).toBe(64)
    expect(client.getCacheStats().tileCount).toBe(2)
    expect(client.getCacheStats().evictions).toBe(1)
    expect(client.peekCachedTile(c0)).toBeDefined()
    expect(client.peekCachedTile(c1)).toBeUndefined()
    expect(client.peekCachedTile(c2)).toBeDefined()
    expect(evictedKeys).toHaveLength(1)
    expect(evictedKeys[0]).toContain('|1,0|')

    // Dynamic budget shrink immediately evicts LRU down to 32 bytes (evicts c0, keeps c2)
    client.setMaxCacheBytes(32)
    expect(client.getCacheStats().byteLength).toBe(32)
    expect(client.getCacheStats().tileCount).toBe(1)
    expect(client.peekCachedTile(c0)).toBeUndefined()
    expect(client.peekCachedTile(c2)).toBeDefined()
  })

  it('never breaches maxCacheBytes even if a single decoded tile exceeds the cache budget', async () => {
    const cache = new PyramidTileLruCache(16)
    const oversized: DecodedPyramidTile = {
      key: 'big',
      assetId: 'a',
      level: 0,
      tx: 0,
      ty: 0,
      tileSize: 512,
      width: 4,
      height: 4,
      dtype: 'f32',
      bitDepth: 32,
      samplesPerPixel: 1,
      downsample: 1,
      sha256: 'abc',
      data: new Float32Array(16), // 64 bytes > 16 byte cap
      byteLength: 64,
      fetchedAtMs: Date.now(),
    }
    expect(cache.set(oversized)).toBe(false)
    expect(cache.byteLength).toBe(0)
    expect(cache.size).toBe(0)
  })
})

describe('pyramid-stream progressive coarse-to-fine prefetcher & UV sub-rect mapping', () => {
  it('streams strictly coarse -> intermediate -> exact fine callbacks on a cold 3-level pyramid with exact UV sub-rects', async () => {
    const fetcher = createControlledFetcher()
    // maxConcurrency: 1 makes dispatch & arrival order 100% deterministic for verifying queue priority
    const client = new PyramidStreamClient({
      maxConcurrency: 1,
      fetchImpl: fetcher.fetchImpl,
    })

    const events: ProgressiveTileEvent[] = []
    const handle = client.requestViewportTiles({
      assetId: 'wsi-3lvl',
      levels: THREE_LEVEL_PYRAMID,
      viewport: { x: 0, y: 0, width: 1024, height: 1024, zoom: 1.0 },
      tileSize: 512,
      overscanTiles: 1,
      prefetchCoarse: true,
      onTileReady: (ev) => events.push(ev),
    })

    // Synchronously returns 4 pending Level 0 slots
    expect(handle.level).toBe(0)
    expect(handle.complete).toBe(false)
    expect(handle.tiles).toHaveLength(4)
    expect(handle.tiles.every((t) => t.status === 'pending' && t.tile === null)).toBe(true)

    // Total fetches needed: Level 2 (1 tile) + Level 1 (1 tile) + Level 0 (4 tiles) = 6 tiles
    for (let i = 0; i < 6; i++) {
      const call = await fetcher.waitForCall(i)
      const dim = call.level === 2 ? 256 : 512
      call.resolve(
        makeBinaryTileResponse({
          width: dim,
          height: dim,
          dtype: 'uint8',
          level: call.level,
          downsample: 2 ** call.level,
          sha256: `sha-L${call.level}-${call.tx}-${call.ty}`,
        }),
      )
    }

    const finalSnap = await handle.done
    expect(finalSnap.complete).toBe(true)
    expect(finalSnap.tiles.every((t) => t.status === 'exact' && !t.isFallback)).toBe(true)

    // Verify strict coarse-to-fine callback sequencing: Level 2 -> Level 1 -> Level 0 (x4)
    expect(events.map((e) => `${e.kind}:L${e.tile.level}`)).toEqual([
      'coarse:L2',
      'coarse:L1',
      'exact:L0',
      'exact:L0',
      'exact:L0',
      'exact:L0',
    ])

    // Event 0 (Level 2 coarse arrival): updates all 4 Level-0 slots with exact quadrant UV sub-rects
    expect(events[0]!.affectedSlots).toHaveLength(4)
    const l2ByCoord = new Map(
      events[0]!.affectedSlots.map((s) => [`${s.coord.tx},${s.coord.ty}`, s]),
    )
    expect(l2ByCoord.get('0,0')?.uvRect).toEqual({ u0: 0, v0: 0, u1: 0.5, v1: 0.5 })
    expect(l2ByCoord.get('1,0')?.uvRect).toEqual({ u0: 0.5, v0: 0, u1: 1, v1: 0.5 })
    expect(l2ByCoord.get('0,1')?.uvRect).toEqual({ u0: 0, v0: 0.5, u1: 0.5, v1: 1 })
    expect(l2ByCoord.get('1,1')?.uvRect).toEqual({ u0: 0.5, v0: 0.5, u1: 1, v1: 1 })
    expect(l2ByCoord.get('1,1')?.isFallback).toBe(true)
    expect(l2ByCoord.get('1,1')?.tile?.level).toBe(2)

    // Event 1 (Level 1 coarse arrival): upgrades all 4 slots from Level 2 to Level 1
    expect(events[1]!.affectedSlots).toHaveLength(4)
    expect(events[1]!.affectedSlots.every((s) => s.status === 'fallback' && s.tile?.level === 1)).toBe(
      true,
    )

    // Events 2..5 (Level 0 exact arrivals): upgrade each slot to exact full-UV [0..1]
    for (const ev of events.slice(2)) {
      expect(ev.affectedSlots).toHaveLength(1)
      expect(ev.affectedSlots[0]!.status).toBe('exact')
      expect(ev.affectedSlots[0]!.isFallback).toBe(false)
      expect(ev.affectedSlots[0]!.uvRect).toEqual({ u0: 0, v0: 0, u1: 1, v1: 1 })
    }
  })

  it('immediately returns cached coarser parent + UV sub-rect synchronously and prefetches fine + 1-tile overscan without redundant coarser fetches', async () => {
    const requestedUrls: string[] = []
    const client = new PyramidStreamClient({
      maxConcurrency: 4,
      fetchImpl: (async (input: RequestInfo | URL) => {
        const url = String(input)
        requestedUrls.push(url)
        const parts = parseTileUrlParts(url)
        return makeBinaryTileResponse({
          width: 4,
          height: 4,
          dtype: 'uint16',
          level: parts.level,
          downsample: 2 ** parts.level,
          sha256: `sha-L${parts.level}-${parts.tx}-${parts.ty}`,
        })
      }) as typeof fetch,
    })

    // 4x4 Level 0 tiles (2048x2048), 2x2 Level 1 tiles (1024x1024), 1x1 Level 2 tile (512x512)
    const levels: PyramidLevelDescriptor[] = [
      { level: 0, width: 2048, height: 2048, downsample: 1, tileSize: 512 },
      { level: 1, width: 1024, height: 1024, downsample: 2, tileSize: 512 },
      { level: 2, width: 512, height: 512, downsample: 4, tileSize: 512 },
    ]

    // Pre-warm Level 1 tile (0, 0) in cache (covers Level 0 tiles (0,0), (1,0), (0,1), (1,1))
    await client.fetchTile({ assetId: 'warm', level: 1, tx: 0, ty: 0, tileSize: 512 }, { downsample: 2 })
    requestedUrls.length = 0

    // Request viewport covering Level 0 tile (1, 1) only -> 1-tile overscan includes surrounding 8 tiles
    const events: ProgressiveTileEvent[] = []
    const handle = client.requestViewportTiles({
      assetId: 'warm',
      levels,
      viewport: { x: 512, y: 512, width: 512, height: 512, zoom: 1.0 },
      tileSize: 512,
      overscanTiles: 1,
      prefetchCoarse: true,
      onTileReady: (ev) => events.push(ev),
    })

    // Synchronously returns cached Level 1 parent with bottom-right quadrant UV [0.5..1, 0.5..1]!
    expect(handle.tiles).toHaveLength(1)
    expect(handle.tiles[0]!.status).toBe('fallback')
    expect(handle.tiles[0]!.isFallback).toBe(true)
    expect(handle.tiles[0]!.tile?.level).toBe(1)
    expect(handle.tiles[0]!.uvRect).toEqual({ u0: 0.5, v0: 0.5, u1: 1, v1: 1 })
    expect(handle.overscanCoords).toHaveLength(8)

    const finalSnap = await handle.done
    expect(finalSnap.complete).toBe(true)
    expect(finalSnap.tiles[0]!.status).toBe('exact')
    expect(finalSnap.tiles[0]!.tile?.level).toBe(0)

    // Must NOT have wasted bandwidth fetching Level 2 since Level 1 was already cached!
    expect(requestedUrls.some((u) => u.includes('/pyramid/warm/2/'))).toBe(false)
    // Exact visible tile (1,1) + 8 overscan tiles = 9 Level-0 fetches
    expect(requestedUrls).toHaveLength(9)
    expect(events.filter((e) => e.kind === 'exact')).toHaveLength(1)
    expect(events.filter((e) => e.kind === 'overscan')).toHaveLength(8)
  })

  it('never downgrades an exact tile if a slower coarse tile resolves afterward', async () => {
    const fetcher = createControlledFetcher()
    const client = new PyramidStreamClient({
      maxConcurrency: 6,
      fetchImpl: fetcher.fetchImpl,
    })

    const updates: number[] = []
    const handle = client.requestViewportTiles({
      assetId: 'race',
      levels: THREE_LEVEL_PYRAMID,
      viewport: { x: 0, y: 0, width: 512, height: 512, zoom: 1.0 },
      tileSize: 512,
      overscanTiles: 0,
      prefetchCoarse: true,
      onViewportUpdate: (snap) => {
        updates.push(snap.tiles[0]!.tile?.level ?? -1)
      },
    })

    // All 3 levels (L2, L1, L0) for (0,0) are in flight concurrently
    expect(fetcher.calls).toHaveLength(3)
    const callL2 = fetcher.calls.find((c) => c.level === 2)!
    const callL1 = fetcher.calls.find((c) => c.level === 1)!
    const callL0 = fetcher.calls.find((c) => c.level === 0)!

    // Resolve exact Level 0 FIRST (faster server response) and wait for visible completion
    callL0.resolve(makeBinaryTileResponse({ width: 512, height: 512, dtype: 'uint8', level: 0, downsample: 1 }))
    await handle.visibleDone

    // Now resolve slower coarse Level 1 & Level 2
    callL1.resolve(makeBinaryTileResponse({ width: 512, height: 512, dtype: 'uint8', level: 1, downsample: 2 }))
    callL2.resolve(makeBinaryTileResponse({ width: 256, height: 256, dtype: 'uint8', level: 2, downsample: 4 }))

    const finalSnap = await handle.done
    expect(finalSnap.tiles[0]!.status).toBe('exact')
    expect(finalSnap.tiles[0]!.tile?.level).toBe(0)
    // Only the Level 0 arrival should have triggered onViewportUpdate
    expect(updates).toEqual([0])
  })

  it('selects optimal LOD from camera zoom and computes exact UV sub-rects on partial edge tiles', () => {
    const levels = normalizePyramidLevels([
      { level: 2, width: 384, height: 384, downsample: 4, tileSize: 512 },
      { level: 0, width: 1536, height: 1536, downsample: 1, tileSize: 512 },
      { level: 1, width: 768, height: 768, downsample: 2, tileSize: 512 },
    ])

    expect(selectPyramidLevel(levels, 2.0).level).toBe(0)
    expect(selectPyramidLevel(levels, 1.0).level).toBe(0)
    expect(selectPyramidLevel(levels, 0.6).level).toBe(0)
    expect(selectPyramidLevel(levels, 0.5).level).toBe(1)
    expect(selectPyramidLevel(levels, 0.25).level).toBe(2)
    expect(selectPyramidLevel(levels, 0.1).level).toBe(2)
    expect(selectPyramidLevel(levels, 1.0, 2).level).toBe(2)

    const vp = viewportFromCamera({ panX: -200, panY: -100, zoom: 0.5 }, 800, 600)
    expect(vp).toEqual({ x: 400, y: 200, width: 1600, height: 1200, zoom: 0.5 })

    // Edge tile (2, 2) on 1536x1536 Level 0 maps onto partial edge tile (1, 1) (256x256) on 768x768 Level 1
    const edgeMapping = computeCoarseParentUv(levels[0]!, 2, 2, 512, levels[1]!, 512)
    expect(edgeMapping.tx).toBe(1)
    expect(edgeMapping.ty).toBe(1)
    expect(edgeMapping.uvRect).toEqual({ u0: 0, v0: 0, u1: 1, v1: 1 })
  })
})
