import {
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type PointerEvent as ReactPointer,
} from 'react'
import {
  extractOrthoSlice,
  createTileRenderer,
  QuadtreeTileAtlas,
  SpringCameraController,
  tileKey,
  type AtlasVramStats,
  type ChannelRenderConfig,
  type PyramidTileSource,
  type RenderOverlayState,
  type TileDataPayload,
  type TilePixelFormat,
  type ViewportCamera,
  type TileRenderer,
  type VirtualPyramidPlan,
} from '@pixelogy/gpu'
import { Box, Maximize, Minus, Plus, Scan } from 'lucide-react'
import { motion, useReducedMotion } from 'framer-motion'
import {
  clamp,
  effectivePixelSize,
  modes,
  project,
  type Roi,
  type Dataset,
  type Stage,
  type Samples,
} from '../lib/model'
import {
  hitRoi,
  isPolygonRoi,
  magicWandRegion,
  polygonBounds,
  simplifyPolylineRdp,
  wandOutlineFromRuns,
} from '../lib/measure'
import type { Session, Tool } from '../studio'
import { ScientificOverlay } from './ScientificOverlay'
import { runSmartTissueWandWasm } from '@pixelogy/data'
import { BRUSH_CLASS_PALETTE } from './PixelClassifierPanel'
import { IconButton } from './Shell'
import { Volume3D } from './Volume3D'
import { useProofreadBridge } from './MaskProofreadToolbar'
import { useSpatialOverlayBridge, type SpatialOmicsOverlayData } from './SpatialOmicsPanel'
import { isOsiMobileHost, listenOsiEvent, osiTriggerHaptic } from '../lib/desktop-bridge'

export interface ViewportProps {
  v: Session
  labels?: Uint32Array
  spatialOverlay?: SpatialOmicsOverlayData | null
  onSelectSpatialSpot?: (spotId: string | null) => void
  onPickStainRgb?: (slot: 0 | 1, rgb: [number, number, number]) => void
  onUpdateStage?: (patch: Partial<Stage>) => void
  onAddBandPeak?: (laneIdx: number, y: number) => void
  onRemoveBandPeak?: (laneIdx: number, y: number) => void
  onNudgeLane?: (laneIdx: number, dx: number) => void
}

export interface ViewportQuadtreeTelemetry {
  readonly backendMode: 'webgpu-quadtree' | 'canvas2d-fallback'
  readonly levels: number
  readonly activeLevel: number
  readonly downsample: number
  readonly visibleTiles: number
  readonly residentSlots: number
  readonly usedVramBytes: number
  readonly pageTableExact: number
  readonly pageTableFallback: number
}

/**
 * Create a bounded-VRAM `QuadtreeTileAtlas` for gigapixel WSI / multiscale pyramid streaming.
 * Works identically in WebGPU browsers and headless Canvas2D environments (`navigator.gpu === undefined`).
 */
export function createViewportQuadtreeAtlas(
  d: Pick<Dataset, 'width' | 'height' | 'names' | 'planes'>,
  options?: {
    tileSize?: number
    maxVramBytes?: number
    source?: PyramidTileSource
  },
): QuadtreeTileAtlas {
  const firstPlane = d.planes[0]?.[0]
  const format: TilePixelFormat = firstPlane instanceof Float32Array ? 'f32' : 'u16'
  const channels = clamp(Math.max(1, d.names.length), 1, 40)
  const tileSize = options?.tileSize ?? 512
  return new QuadtreeTileAtlas({
    width: Math.max(1, Math.floor(d.width)),
    height: Math.max(1, Math.floor(d.height)),
    channels,
    tileSize,
    format,
    maxVramBytes: options?.maxVramBytes ?? 256 * 1024 * 1024,
    source: options?.source,
    pinRootTiles: true,
  })
}

/**
 * Evaluate the visible quadtree pyramid plan, seed coarsest root fallback + visible tiles
 * into the LRU atlas, and build the page table without requiring WebGPU (`navigator.gpu`).
 */
export function evaluateViewportQuadtreeState(
  atlas: QuadtreeTileAtlas,
  camera: ViewportCamera,
  viewportWidth: number,
  viewportHeight: number,
  channels: readonly number[] = [0],
  webgpuAvailable = typeof navigator !== 'undefined' && Boolean((navigator as { gpu?: unknown }).gpu),
): {
  plan: VirtualPyramidPlan
  stats: AtlasVramStats & { readonly inFlightCount: number }
  telemetry: ViewportQuadtreeTelemetry
} {
  const safeW = Math.max(1, Math.round(Number.isFinite(viewportWidth) ? viewportWidth : 1))
  const safeH = Math.max(1, Math.round(Number.isFinite(viewportHeight) ? viewportHeight : 1))
  const safeZoom = Number.isFinite(camera.zoom) && camera.zoom > 0 ? camera.zoom : 1
  const safePanX = Number.isFinite(camera.panX) ? camera.panX : 0
  const safePanY = Number.isFinite(camera.panY) ? camera.panY : 0
  const validChannels = channels.filter((c) => Number.isInteger(c) && c >= 0 && c < atlas.channels)
  const chList = validChannels.length > 0 ? validChannels : [0]

  // Always keep coarsest root tile pinned for zero-flash fallback during rapid zoom/pan
  const rootLevel = atlas.coarsestLevel
  for (const ch of chList) {
    const rootCoord = { level: rootLevel.level, tx: 0, ty: 0, channel: ch }
    if (!atlas.hasTile(rootCoord)) {
      const dummyPayload: TileDataPayload = {
        coord: rootCoord,
        width: Math.min(atlas.tileSize, rootLevel.width),
        height: Math.min(atlas.tileSize, rootLevel.height),
        format: atlas.format,
        data: atlas.format === 'f32' ? new Float32Array(0) : new Uint16Array(0),
      }
      atlas.insertTile(rootCoord, dummyPayload, true)
    }
  }

  const plan = atlas.planViewport(
    {
      panX: safePanX,
      panY: safePanY,
      zoom: safeZoom,
      viewportWidth: safeW,
      viewportHeight: safeH,
    },
    1,
    { channels: chList },
  )

  // Register visible in-viewport tiles as resident when backed by in-memory planes (no remote source)
  if (!atlas.source) {
    for (const tile of plan.tiles) {
      if (!tile.inViewport) continue
      const coord = { level: tile.level, tx: tile.tx, ty: tile.ty, channel: tile.channel }
      if (!atlas.hasTile(coord)) {
        atlas.insertTile(coord)
      }
    }
  } else {
    // Keep track of canonical keys for potential async streaming without blocking synchronous render
    void tileKey({ level: plan.level.level, tx: 0, ty: 0, channel: chList[0]! })
  }

  const pageTable = atlas.buildPageTable(plan, 'rgba16uint', chList[0]!, true)
  const stats = atlas.stats()
  return {
    plan,
    stats,
    telemetry: {
      backendMode: webgpuAvailable ? 'webgpu-quadtree' : 'canvas2d-fallback',
      levels: atlas.levels.length,
      activeLevel: plan.level.level,
      downsample: plan.level.downsample,
      visibleTiles: plan.tiles.filter((t) => t.inViewport).length,
      residentSlots: stats.usedSlots,
      usedVramBytes: stats.usedVramBytes,
      pageTableExact: pageTable.exactCount,
      pageTableFallback: pageTable.fallbackCount,
    },
  }
}

type ResizeHandle = 'nw' | 'n' | 'ne' | 'e' | 'se' | 's' | 'sw' | 'w' | 'p1' | 'p2'

function upload(r: TileRenderer, width: number, height: number, images: Samples[]) {
  r.replacePlanes(images.map((data, channel) => ({ channel, width, height, data })))
}
function display(
  r: TileRenderer,
  d: Dataset,
  s: Stage,
  labels?: Uint32Array,
  stainOd?: Float32Array,
  isFloatPlane = false,
  showTransparency = false,
) {
  const sourceAlpha = showTransparency ? d.pngDisplayAlpha : undefined
  if (stainOd) {
    let maxOd = 0.25
    for (let i = 0; i < stainOd.length; i += 4) {
      if (sourceAlpha && !sourceAlpha[i]) continue
      const v = stainOd[i]!
      if (Number.isFinite(v) && v > maxOd) maxOd = v
    }
    r.setChannels([
      {
        channel: 0,
        visible: true,
        lut: 'grays-inverted',
        displayMin: 0,
        displayMax: Math.min(2.5, Math.max(0.4, maxOd)),
        gamma: 1,
        detectorFloor: 0,
        detectorCeiling: 3.4e38,
        hiLo: false,
      },
    ])
    r.setOverlays({
      hiLo: false,
      cvd: s.cvd ? 'deuteranopia' : 'none',
      blendMode: 'additive',
      sourceAlpha,
      labels: s.mask ? labels : undefined,
      contours: s.mask,
    })
    return
  }
  const sum = s.projection === 'Sum' ? d.planes.length : 1
  const detectorLimit = Number.isFinite(s.detector) && s.detector > 0 ? s.detector : d.ceiling
  const validDetector = !isFloatPlane && Number.isFinite(detectorLimit) && s.projection === 'Slice'
  const channels: ChannelRenderConfig[] = s.channels.map((c, channel) => ({
    channel,
    visible: c.visible,
    lut: c.lut.toLowerCase() as ChannelRenderConfig['lut'],
    displayMin: c.min * sum,
    displayMax: Math.max(c.max, c.min + Math.max(1, Math.abs(c.min)) * 0.000001) * sum,
    gamma: c.gamma,
    detectorFloor: 0,
    detectorCeiling: validDetector ? detectorLimit : 3.4e38,
    hiLo: validDetector && s.hilo,
  }))
  const overlay: RenderOverlayState = {
    hiLo: validDetector && s.hilo,
    cvd: s.cvd ? 'deuteranopia' : 'none',
    blendMode: 'additive',
    sourceAlpha,
    labels: s.mask ? labels : undefined,
    contours: s.mask,
  }
  r.setChannels(channels)
  r.setOverlays(overlay)
}

// Re-render directly from native planes. The source image never depends on a screenshot or camera.
export function stainPlane(v: Session) {
  if (v.split || v.d.mode !== modes[3] || v.s.stainView === 'RGB') return undefined
  const stains = v.wasmSnap?.histology ?? v.wasmSnap?.pixelFallback
  return v.s.stainView === 'primary' ? stains?.stain1Od : stains?.stain2Od
}
export interface PreviewRenderMetadata {
  dataUrl: string
  sourceWidthPx: number
  sourceHeightPx: number
  renderedWidthPx: number
  renderedHeightPx: number
  contentRect: { x: number; y: number; width: number; height: number }
  scale: number
  umPerPx: number | null
  umPerExportedPx: number | null
  calibrationSource: 'embedded_metadata' | 'user_calibrated' | 'uncalibrated'
}

export interface CalibratedScaleBarSelection {
  um: number
  barPx: number
  label: string
}

/**
 * Dynamically select a 1 / 2 / 5 × 10^k calibrated scale bar covering super-resolution EM (nm)
 * through macroscopic whole-slide scans (cm), strictly honoring exact 1:1 metrology:
 * NEVER clamps `barPx` independently of `um`; returns `null` when no clean bar fits.
 */
export function selectCalibratedScaleBar(
  widthPx: number,
  umPerExportedPx: number,
): CalibratedScaleBarSelection | null {
  if (
    !Number.isFinite(widthPx) ||
    widthPx <= 0 ||
    !Number.isFinite(umPerExportedPx) ||
    umPerExportedPx <= 0
  ) {
    return null
  }
  const minBarPx = 12
  const maxBarPx = widthPx * 0.45
  if (maxBarPx < minBarPx) return null

  const targetUm = widthPx * 0.22 * umPerExportedPx
  const minUm = minBarPx * umPerExportedPx
  const maxUm = maxBarPx * umPerExportedPx
  const minExp = Math.max(-6, Math.floor(Math.log10(minUm)) - 1)
  const maxExp = Math.min(8, Math.ceil(Math.log10(maxUm)) + 1)

  let bestUm: number | null = null
  let bestDiff = Infinity
  for (let exp = minExp; exp <= maxExp; exp += 1) {
    const base = Math.pow(10, exp)
    for (const mult of [1, 2, 5]) {
      const cand = Number((mult * base).toPrecision(12))
      if (!(cand > 0) || !Number.isFinite(cand)) continue
      const pxLen = cand / umPerExportedPx
      if (pxLen < minBarPx || pxLen > maxBarPx) continue
      const diff = Math.abs(Math.log10(cand / Math.max(1e-12, targetUm)))
      if (diff < bestDiff) {
        bestDiff = diff
        bestUm = cand
      }
    }
  }
  if (bestUm === null) return null

  const barPx = bestUm / umPerExportedPx
  let label: string
  if (bestUm < 1) {
    label = `${Number((bestUm * 1000).toPrecision(6))} nm`
  } else if (bestUm >= 10000) {
    label = `${Number((bestUm / 10000).toPrecision(6))} cm`
  } else if (bestUm >= 1000) {
    label = `${Number((bestUm / 1000).toPrecision(6))} mm`
  } else {
    label = `${Number(bestUm.toPrecision(6))} µm`
  }
  return { um: bestUm, barPx, label }
}

export async function previewWithMetadata(
  d: Dataset,
  s: Stage,
  size: number,
  annotated = false,
  excluded: Roi[] = [],
  od?: Float32Array,
): Promise<PreviewRenderMetadata> {
  const r = createTileRenderer()
  await r.init()
  try {
    const activePlanes = od ? [od] : project(d, s.z, s.projection)
    const isFloatPlane = activePlanes.some((p) => p instanceof Float32Array)
    upload(r, d.width, d.height, activePlanes)
    display(r, d, { ...s, hilo: annotated, mask: false, cvd: false }, undefined, od, isFloatPlane, true)
    const scale = Math.min(1, (size - (annotated ? 36 : 0)) / Math.max(d.width, d.height))
    const w = Math.max(1, Math.round(d.width * scale)),
      h = Math.max(1, Math.round(d.height * scale))
    r.setCamera({ zoom: scale, panX: 0, panY: 0 })
    const pixels = r.renderToPixels(w, h)
    const canvas = document.createElement('canvas')
    const offset = excluded.length ? 24 : 0
    canvas.width = w
    canvas.height = h + (annotated ? 36 : 0) + offset
    const g = canvas.getContext('2d')!
    g.fillStyle = '#111214'
    g.fillRect(0, 0, w, canvas.height)
    g.putImageData(new ImageData(new Uint8ClampedArray(pixels), w, h), 0, offset)
    g.fillStyle = 'white'
    g.font = 'bold 16px sans-serif'
    g.textAlign = 'center'
    for (const lane of excluded) g.fillText('X', (lane.x + lane.w / 2) * scale, 18)

    const pxSize = effectivePixelSize(d, s)
    const validUmPerPx = typeof pxSize === 'number' && Number.isFinite(pxSize) && pxSize > 0 ? pxSize : null
    const actualScale = w / Math.max(1, d.width)
    const umPerExportedPx =
      validUmPerPx !== null && actualScale > 0 ? Number((validUmPerPx / actualScale).toFixed(6)) : null
    const calibrationSource: 'embedded_metadata' | 'user_calibrated' | 'uncalibrated' =
      validUmPerPx === null
        ? 'uncalibrated'
        : s.pixelSizeOverride != null && s.pixelSizeOverride > 0
          ? 'user_calibrated'
          : 'embedded_metadata'

    if (annotated) {
      g.translate(0, offset)
      g.strokeStyle = '#ffbd44'
      for (const roi of s.rois) {
        if (roi.hidden) continue
        const x = roi.x * scale,
          y = roi.y * scale,
          rw = roi.w * scale,
          rh = roi.h * scale
        g.beginPath()
        if (isPolygonRoi(roi) && roi.points) {
          for (const ring of [roi.points, ...(roi.subtractPoints ?? [])]) {
            if (ring.length < 3) continue
            g.moveTo(ring[0]![0] * scale, ring[0]![1] * scale)
            for (let pi = 1; pi < ring.length; pi++) {
              g.lineTo(ring[pi]![0] * scale, ring[pi]![1] * scale)
            }
            g.closePath()
          }
        } else if (roi.kind === 'Oval') g.ellipse(x + rw / 2, y + rh / 2, rw / 2, rh / 2, 0, 0, 2 * Math.PI)
        else if (roi.kind === 'Line') {
          g.moveTo(x, y)
          g.lineTo(x + rw, y + rh)
        } else g.rect(x, y, rw, rh)
        g.stroke()
      }
      const ch = s.channels.find((c) => c.visible) ?? s.channels[0]
      g.textAlign = 'left'
      g.font = '11px monospace'
      g.fillText(
        'XY 0,0 → ' +
          d.width +
          ',' +
          d.height +
          ' · ' +
          (od ? s.stain + ' OD' : ch.lut + ' ' + ch.min + '…' + ch.max),
        6,
        h + 14,
      )
      if (umPerExportedPx !== null) {
        const chosen = selectCalibratedScaleBar(w, umPerExportedPx)
        if (chosen) {
          g.fillRect(6, h + 25, chosen.barPx, 2)
          g.fillText(chosen.label, 12 + chosen.barPx, h + 30)
        }
      } else {
        g.fillText('UNCALIBRATED (px only)', 6, h + 30)
      }
    }
    return {
      dataUrl: canvas.toDataURL('image/png'),
      sourceWidthPx: d.width,
      sourceHeightPx: d.height,
      renderedWidthPx: canvas.width,
      renderedHeightPx: canvas.height,
      contentRect: { x: 0, y: offset, width: w, height: h },
      scale: actualScale,
      umPerPx: validUmPerPx,
      umPerExportedPx,
      calibrationSource,
    }
  } finally {
    r.dispose()
  }
}

export async function preview(
  d: Dataset,
  s: Stage,
  size: number,
  annotated = false,
  excluded: Roi[] = [],
  od?: Float32Array,
) {
  const res = await previewWithMetadata(d, s, size, annotated, excluded, od)
  return res.dataUrl
}

function Orthogonal({ d, s, axis }: { d: Dataset; s: Stage; axis: 'XZ' | 'YZ' }) {
  const ref = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    let disposed = false
    const r = createTileRenderer(),
      w = axis === 'XZ' ? d.width : d.height,
      h = d.planes.length
    void r.init().then(() => {
      if (disposed) return
      const planes = d.names.map((_, ch) =>
        extractOrthoSlice(
          d.planes.map((slice) => slice[ch]),
          d.width,
          d.height,
          axis === 'XZ' ? 'xz' : 'yz',
          Math.floor((axis === 'XZ' ? d.height : d.width) / 2),
        ),
      )
      const isFloatPlane = planes.some((p) => p instanceof Float32Array)
      upload(r, w, h, planes)
      display(r, d, { ...s, projection: 'Slice', mask: false }, undefined, undefined, isFloatPlane)
      ref
        .current!.getContext('2d')!
        .putImageData(new ImageData(new Uint8ClampedArray(r.renderToPixels(w, h)), w, h), 0, 0)
    })
    return () => {
      disposed = true
      r.dispose()
    }
  }, [axis, d, s])
  return (
    <div>
      <canvas ref={ref} width={axis === 'XZ' ? d.width : d.height} height={d.planes.length} />
      <span>{axis} · center</span>
    </div>
  )
}

function SplitGrid({
  d,
  s,
  planes,
  hover,
  view,
}: {
  d: Dataset
  s: Stage
  planes: Samples[]
  hover: { x: number; y: number } | null
  view: ViewportCamera
}) {
  const tiles = useMemo(() => [...s.channels.flatMap((c, i) => (c.visible ? [i] : [])), -1], [s.channels])
  const columns = Math.ceil(Math.sqrt(tiles.length))
  const refs = useRef(new Map<number, HTMLCanvasElement>())
  const [renderer, setRenderer] = useState<TileRenderer>()
  useEffect(() => {
    let disposed = false
    const r = createTileRenderer()
    void r.init().then(() => {
      if (disposed) r.dispose()
      else setRenderer(r)
    })
    return () => {
      disposed = true
      r.dispose()
    }
  }, [])
  useLayoutEffect(() => {
    if (renderer) upload(renderer, d.width, d.height, planes)
  }, [renderer, planes, d.width, d.height])
  useLayoutEffect(() => {
    if (!renderer) return
    const scale = window.devicePixelRatio || 1
    renderer.setCamera({ zoom: view.zoom * scale, panX: view.panX * scale, panY: view.panY * scale })
    const isFloatPlane = planes.some((p) => p instanceof Float32Array)
    for (const idx of tiles) {
      const canvas = refs.current.get(idx)
      if (!canvas) continue
      const width = (canvas.width = Math.max(1, Math.round(canvas.clientWidth * scale)))
      const height = (canvas.height = Math.max(1, Math.round(canvas.clientHeight * scale)))
      display(
        renderer,
        d,
        idx === -1 ? s : { ...s, channels: s.channels.map((c, j) => ({ ...c, visible: j === idx })) },
        undefined,
        undefined,
        isFloatPlane,
        true,
      )
      const pixels = renderer.renderToPixels(width, height)
      canvas.getContext('2d')?.putImageData(new ImageData(new Uint8ClampedArray(pixels), width, height), 0, 0)
    }
  }, [view, renderer, s, d, tiles, planes])
  return (
    <div
      className="split-grid"
      style={{ gridTemplateColumns: 'repeat(' + columns + ',minmax(0,1fr))', gridAutoRows: 'minmax(0,1fr)' }}
    >
      {tiles.map((idx) => (
        <div className="split-tile" key={idx}>
          <canvas
            ref={(el) => {
              if (el) refs.current.set(idx, el)
              else refs.current.delete(idx)
            }}
          />
          {hover && (
            <div
              className="crosshair"
              style={{
                left: view.panX + (hover.x + 0.5) * view.zoom,
                top: view.panY + (hover.y + 0.5) * view.zoom,
              }}
            />
          )}
          <span className="split-label">
            {idx === -1 ? 'Merge' : d.names[idx]}
            {hover && idx >= 0 ? ' · ' + planes[idx][hover.y * d.width + hover.x] : ''}
          </span>
        </div>
      ))}
    </div>
  )
}

function applyResize(r: Roi, handle: ResizeHandle, x: number, y: number, width: number, height: number): Roi {
  if (r.kind === 'Line') {
    const x2 = r.x + r.w
    const y2 = r.y + r.h
    if (handle === 'p1') {
      const nx = clamp(x, 0, width - 1)
      const ny = clamp(y, 0, height - 1)
      return { ...r, x: nx, y: ny, w: x2 - nx, h: y2 - ny }
    }
    const nx2 = clamp(x, 0, width - 1)
    const ny2 = clamp(y, 0, height - 1)
    return { ...r, w: nx2 - r.x, h: ny2 - r.y }
  }
  let x0 = r.x,
    y0 = r.y,
    x1 = r.x + r.w,
    y1 = r.y + r.h
  if (handle.includes('w')) x0 = clamp(x, 0, x1 - 2)
  if (handle.includes('e')) x1 = clamp(x + 1, x0 + 2, width)
  if (handle.includes('n')) y0 = clamp(y, 0, y1 - 2)
  if (handle.includes('s')) y1 = clamp(y + 1, y0 + 2, height)
  return { ...r, x: x0, y: y0, w: Math.max(2, x1 - x0), h: Math.max(2, y1 - y0) }
}

const HANDLE_CURSORS: Record<ResizeHandle, string> = {
  nw: 'nwse-resize',
  se: 'nwse-resize',
  ne: 'nesw-resize',
  sw: 'nesw-resize',
  n: 'ns-resize',
  s: 'ns-resize',
  e: 'ew-resize',
  w: 'ew-resize',
  p1: 'move',
  p2: 'move',
}

function roiPathD(r: Roi, panX: number, panY: number, zoom: number): string {
  const ring = (pts: readonly [number, number][]) =>
    pts
      .map(([px, py], idx) => `${idx === 0 ? 'M' : 'L'}${(panX + px * zoom).toFixed(1)},${(panY + py * zoom).toFixed(1)}`)
      .join(' ') + ' Z'
  const parts = [ring(r.points ?? [])]
  if (r.subtractPoints) {
    for (const hole of r.subtractPoints) {
      if (hole.length >= 3) parts.push(ring(hole))
    }
  }
  return parts.join(' ')
}

function translatePolygonRoi(r: Roi, dx: number, dy: number, width: number, height: number): Roi {
  const clampDx = clamp(dx, -r.x, width - (r.x + r.w))
  const clampDy = clamp(dy, -r.y, height - (r.y + r.h))
  const shift = (pts: [number, number][]): [number, number][] =>
    pts.map(([px, py]) => [px + clampDx, py + clampDy])
  const nextPts = r.points ? shift(r.points) : undefined
  const nextHoles = r.subtractPoints ? r.subtractPoints.map(shift) : undefined
  return {
    ...r,
    x: r.x + clampDx,
    y: r.y + clampDy,
    points: nextPts,
    subtractPoints: nextHoles,
  }
}

export function Viewport({
  v,
  labels,
  spatialOverlay: spatialOverlayProp,
  onSelectSpatialSpot,
  onPickStainRgb,
  onUpdateStage,
  onAddBandPeak,
  onRemoveBandPeak,
  onNudgeLane,
}: ViewportProps) {
  const { d, s } = v
  const proofread = useProofreadBridge(d)
  const spatialBridge = useSpatialOverlayBridge(d)
  const activeSpatialOverlay =
    spatialOverlayProp !== undefined ? spatialOverlayProp : spatialBridge.overlay
  const selectSpatialSpot = onSelectSpatialSpot ?? spatialBridge.selectSpot
  const proofreadTool = proofread?.snapshot.state.tool ?? 'none'
  const ref = useRef<HTMLCanvasElement>(null)
  const viewport = useRef<HTMLDivElement>(null)
  const [renderer, setRenderer] = useState<TileRenderer>()
  const [view, setView] = useState<ViewportCamera>({ panX: 0, panY: 0, zoom: 1 })
  const [draft, setDraft] = useState<Roi>()
  const [polyDraft, setPolyDraft] = useState<[number, number][]>([])
  const [hoverPt, setHoverPt] = useState<{ x: number; y: number } | null>(null)
  const [contextMenu, setContextMenu] = useState<{ x: number; y: number } | null>(null)
  const [sam2DragBox, setSam2DragBox] = useState<[number, number, number, number] | null>(null)
  const [pulseTarget, setPulseTarget] = useState<{ x: number; y: number; r: number; key: number } | null>(null)
  const prevSelectedIdRef = useRef<number>(v.selectedId)
  const activeTouches = useRef<Map<number, { x: number; y: number }>>(new Map())
  const pinchState = useRef<{ dist: number; midX: number; midY: number } | null>(null)
  const activePenId = useRef<number | null>(null)
  const longPressTimer = useRef<number | null>(null)
  const longPressOrigin = useRef<{ x: number; y: number } | null>(null)
  const lastDrawTool = useRef<Tool>('Rectangle')
  const paintRef = useRef<() => void>(() => {})
  const drag = useRef<{
    x: number
    y: number
    roi?: Roi
    index?: number
    pan?: boolean
    lastClientX?: number
    lastClientY?: number
    handle?: ResizeHandle
    vertex?: number
    freehand?: [number, number][]
    brush?: { lastX: number; lastY: number }
    laneNudge?: { laneIdx: number; startX: number; baseDx: number }
    proofreadKnife?: { x0: number; y0: number }
    proofreadBrush?: { lastX: number; lastY: number; erase: boolean }
    sam2Prompt?: { startX: number; startY: number; startClientX: number; startClientY: number; dragged: boolean }
  } | null>(null)
  const reduced = useReducedMotion()
  const ctrl = useMemo(() => new SpringCameraController(undefined, !!reduced), [reduced])
  const planes = useMemo(() => project(d, s.z, s.projection), [d, s.z, s.projection])
  const isFloatPlane = useMemo(() => planes.some((p) => p instanceof Float32Array), [planes])
  const quadtreeAtlas = useMemo(
    () => createViewportQuadtreeAtlas(d, { tileSize: 512 }),
    [d.width, d.height, d.names.length, isFloatPlane],
  )
  useEffect(() => () => quadtreeAtlas.dispose(), [quadtreeAtlas])
  const quadtreeTelemetry = useMemo<ViewportQuadtreeTelemetry>(() => {
    const el = ref.current
    const vpW = Math.max(1, el?.clientWidth || d.width)
    const vpH = Math.max(1, el?.clientHeight || d.height)
    const visChannels = s.channels
      .map((c, idx) => (c.visible ? idx : -1))
      .filter((idx) => idx >= 0 && idx < quadtreeAtlas.channels)
    const hasWebGpu = typeof navigator !== 'undefined' && Boolean((navigator as { gpu?: unknown }).gpu)
    return evaluateViewportQuadtreeState(
      quadtreeAtlas,
      view,
      vpW,
      vpH,
      visChannels.length > 0 ? visChannels : [0],
      hasWebGpu,
    ).telemetry
  }, [quadtreeAtlas, view, s.channels, d.width, d.height])
  const tileCount = v.split ? s.channels.filter((c) => c.visible).length + 1 : 0
  const stainOd = stainPlane(v)
  const frame = useRef(0),
    space = useRef(false)
  const backendRef = useRef<string>('')
  const syncBackend = (r: TileRenderer) => {
    if (backendRef.current !== r.backend) {
      backendRef.current = r.backend
      v.setBackend(r.backend)
    }
  }
  const dpi = () => (typeof window !== 'undefined' ? window.devicePixelRatio || 1 : 1)
  const pixSize = effectivePixelSize(d, s)

  const patchStage = (patch: Partial<Stage>) => {
    if (onUpdateStage) onUpdateStage(patch)
    else v.change(patch)
  }

  // Track last non-navigation drawing tool so Apple Pencil double-tap toggles smoothly.
  useEffect(() => {
    if (v.tool !== 'Select' && v.tool !== 'Pan') {
      lastDrawTool.current = v.tool
    }
  }, [v.tool])

  // Clear open polygon draft on tool switch or Escape
  useEffect(() => {
    setPolyDraft([])
    setContextMenu(null)
  }, [v.tool, d])

  // Smooth pan/zoom + pulsing highlight whenever v.selectedId changes (e.g. from linked scatter/gate plot click)
  useEffect(() => {
    const id = v.selectedId
    const prevId = prevSelectedIdRef.current
    prevSelectedIdRef.current = id
    if (!id || id === prevId || s.volume3d) return

    let cx: number | null = null
    let cy: number | null = null
    let radius = 14

    const cell = v.wasmSnap?.cellTable?.find((c) => c.cell_id === id)
    if (cell) {
      cx = cell.centroid_x_px
      cy = cell.centroid_y_px
      radius = Math.max(8, Math.sqrt(Math.max(16, cell.area_px) / Math.PI) * 1.45)
    } else {
      const lbl =
        labels ?? v.advancedOverlay.onnxMask?.labels ?? v.wasmSnap?.segmentation?.nucleiLabels
      if (lbl && lbl.length === d.width * d.height) {
        let minX = d.width,
          minY = d.height,
          maxX = -1,
          maxY = -1
        for (let i = 0; i < lbl.length; i++) {
          if (lbl[i] !== id) continue
          const px = i % d.width
          const py = (i - px) / d.width
          if (px < minX) minX = px
          if (px > maxX) maxX = px
          if (py < minY) minY = py
          if (py > maxY) maxY = py
        }
        if (maxX >= minX && maxY >= minY) {
          cx = (minX + maxX) * 0.5
          cy = (minY + maxY) * 0.5
          radius = Math.max(8, Math.hypot(maxX - minX, maxY - minY) * 0.6)
        }
      }
    }

    if (cx === null || cy === null) return
    const pad = Math.max(radius * 4.5, Math.min(d.width, d.height) * 0.14)
    v.camera.current({
      kind: 'Rectangle',
      x: clamp(cx - pad, 0, Math.max(0, d.width - 16)),
      y: clamp(cy - pad, 0, Math.max(0, d.height - 16)),
      w: Math.min(d.width, pad * 2),
      h: Math.min(d.height, pad * 2),
    })
    const key = Date.now()
    setPulseTarget({ x: cx, y: cy, r: radius, key })
    const timer = window.setTimeout(() => {
      setPulseTarget((cur) => (cur?.key === key ? null : cur))
    }, 1850)
    return () => window.clearTimeout(timer)
  }, [
    v.selectedId,
    v.wasmSnap?.cellTable,
    v.wasmSnap?.segmentation?.nucleiLabels,
    v.advancedOverlay.onnxMask?.labels,
    labels,
    d.width,
    d.height,
    s.volume3d,
  ])

  const cancelLongPress = () => {
    if (longPressTimer.current !== null) {
      window.clearTimeout(longPressTimer.current)
      longPressTimer.current = null
    }
    longPressOrigin.current = null
  }

  useEffect(() => () => cancelLongPress(), [])

  // Handle Apple Pencil double-tap (toggle Select <-> active drawing tool)
  useEffect(() => {
    if (!isOsiMobileHost()) return
    let active = true
    let unsub: (() => void) | null = null
    void listenOsiEvent('osi:pencil-double-tap', () => {
      if (!active) return
      void osiTriggerHaptic('selection')
      const fallbackTool: Tool = d.mode === modes[0] ? 'Lane' : 'Rectangle'
      const targetTool =
        v.tool === 'Select' ? (lastDrawTool.current || fallbackTool) : 'Select'
      v.setTool(targetTool)
      v.u.notify(`Apple Pencil: ${targetTool}`)
    }).then((fn) => {
      if (active) unsub = fn
      else fn()
    })
    return () => {
      active = false
      unsub?.()
    }
  }, [v.tool, d.mode])

  // Release WebGL/WebGPU staging buffers cleanly under iOS Jetsam memory pressure
  useEffect(() => {
    if (!renderer) return
    const onMemoryWarning = () => {
      renderer.clear()
      if (stainOd) upload(renderer, d.width, d.height, [stainOd])
      else upload(renderer, d.width, d.height, planes)
      display(renderer, d, v.colonies ? { ...s, mask: false } : s, labels, stainOd, isFloatPlane, true)
      renderer.setCamera(ctrl.camera)
      if (!v.split) renderer.render()
    }
    window.addEventListener('pixelogy-memory-warning', onMemoryWarning)
    return () => window.removeEventListener('pixelogy-memory-warning', onMemoryWarning)
  }, [renderer, d, s, planes, stainOd, labels, ctrl, isFloatPlane, v.split, v.colonies])

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        if (polyDraft.length > 0) setPolyDraft([])
        if (s.stainPickSlot != null) patchStage({ stainPickSlot: null })
        setContextMenu(null)
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [polyDraft.length, s.stainPickSlot])
  useEffect(() => {
    const r = createTileRenderer()
    let disposed = false
    void r
      .init(ref.current!)
      .then(() => {
        if (disposed) {
          r.dispose()
          return
        }
        setRenderer(r)
        syncBackend(r)
      })
      .catch((err) => {
        if (!disposed) v.u.notify('Renderer failed: ' + String(err))
      })
    return () => {
      disposed = true
      setRenderer(undefined)
      r.clear()
      r.dispose()
    }
  }, [])
  useLayoutEffect(() => {
    if (!renderer) return
    if (stainOd) upload(renderer, d.width, d.height, [stainOd])
    else upload(renderer, d.width, d.height, planes)
  }, [renderer, d.width, d.height, planes, stainOd])
  useLayoutEffect(() => {
    if (!renderer) return
    const el = ref.current
    if (!v.split) {
      if (!el || el.clientWidth < 2 || el.clientHeight < 2) return
      const bw = Math.max(1, Math.round(el.clientWidth * dpi()))
      const bh = Math.max(1, Math.round(el.clientHeight * dpi()))
      if (el.width !== bw) el.width = bw
      if (el.height !== bh) el.height = bh
    }
    display(renderer, d, v.colonies ? { ...s, mask: false } : s, labels, stainOd, isFloatPlane, true)
    renderer.setCamera(ctrl.camera)
    if (!v.split) {
      renderer.render()
      syncBackend(renderer)
    }
  }, [renderer, s, labels, ctrl, d, stainOd, isFloatPlane, v.split, v.colonies])
  useEffect(() => {
    const surface = viewport.current!
    const el = ref.current!
    const tile = surface.querySelector<HTMLCanvasElement>('.split-tile canvas') ?? el
    if (!renderer) return
    let last = performance.now()
    const viewSize = () => {
      const active = tileCount ? (surface.querySelector<HTMLCanvasElement>('.split-tile canvas') ?? tile) : el
      const scale = dpi()
      const w =
        active.clientWidth >= 2 ? Math.max(1, Math.round(active.clientWidth * scale)) : Math.max(1, active.width)
      const h =
        active.clientHeight >= 2
          ? Math.max(1, Math.round(active.clientHeight * scale))
          : Math.max(1, active.height)
      return { w, h }
    }
    function paint(t = performance.now()) {
      cancelAnimationFrame(frame.current)
      const c = ctrl.step(Math.max(0.001, Math.min(0.04, (t - last) / 1000)))
      last = t
      renderer!.setCamera(c)
      if (!tileCount) {
        renderer!.render()
        syncBackend(renderer!)
      }
      setView({ zoom: c.zoom / dpi(), panX: c.panX / dpi(), panY: c.panY / dpi() })
      if (ctrl.moving) frame.current = requestAnimationFrame(paint)
    }
    paintRef.current = () => paint()
    function fit(animate: boolean) {
      const { w, h } = viewSize()
      ctrl.focusOnROI(
        { x: 0, y: 0, width: d.width, height: d.height },
        w,
        h,
        Math.min((tileCount ? 14 : 56) * dpi(), w / 5, h / 5),
        animate,
      )
      paint()
    }
    v.camera.current = (action) => {
      const { w, h } = viewSize()
      if (typeof action !== 'string') {
        const rx = Math.min(action.x, action.x + action.w)
        const ry = Math.min(action.y, action.y + action.h)
        ctrl.focusOnROI(
          { x: rx, y: ry, width: Math.max(8, Math.abs(action.w)), height: Math.max(8, Math.abs(action.h)) },
          w,
          h,
          Math.min(48 * dpi(), w / 4, h / 4),
          true,
        )
        paint()
        return
      }
      if (action === 'fit') return fit(true)
      if (action === 'native') ctrl.nativeZoom(w, h)
      else
        ctrl.zoomAt(
          w / 2,
          h / 2,
          clamp(ctrl.target.zoom * (action === '+' ? 1.25 : 0.8), 0.005, 128),
        )
      paint()
    }
    function wheel(e: WheelEvent) {
      if ((e.target as Element | null)?.closest('.volume3d')) return
      e.preventDefault()
      const b = (
        (e.target as Element).closest('.split-tile')?.querySelector('canvas') ?? el
      ).getBoundingClientRect()
      ctrl.zoomAt(
        (e.clientX - b.left) * dpi(),
        (e.clientY - b.top) * dpi(),
        clamp(ctrl.target.zoom * Math.exp(-e.deltaY * 0.002), 0.005, 128),
      )
      paint()
    }
    let fitted = false
    const syncAndPaint = () => {
      const active = tileCount ? (surface.querySelector<HTMLCanvasElement>('.split-tile canvas') ?? tile) : el
      const cw = active.clientWidth
      const ch = active.clientHeight
      if (cw < 2 || ch < 2) return
      if (!tileCount) {
        const bw = Math.max(1, Math.round(cw * dpi()))
        const bh = Math.max(1, Math.round(ch * dpi()))
        if (el.width !== bw) el.width = bw
        if (el.height !== bh) el.height = bh
      }
      if (!fitted) {
        fitted = true
        fit(false)
      } else {
        paint()
      }
    }
    syncAndPaint()
    let currentDpr = dpi()
    let dprMql: MediaQueryList | null = null
    const onDprChange = () => {
      const nextDpr = dpi()
      if (nextDpr !== currentDpr && nextDpr > 0) {
        const ratio = nextDpr / currentDpr
        currentDpr = nextDpr
        ctrl.rescale(ratio)
        syncAndPaint()
      }
      watchDpr()
    }
    const watchDpr = () => {
      if (dprMql) {
        dprMql.removeEventListener('change', onDprChange)
        dprMql = null
      }
      if (typeof window.matchMedia === 'function') {
        dprMql = window.matchMedia(`(resolution: ${currentDpr}dppx)`)
        dprMql.addEventListener('change', onDprChange)
      }
    }
    watchDpr()
    const ro = new ResizeObserver(syncAndPaint)
    const key = (e: KeyboardEvent) => {
      if (e.code === 'Space') space.current = e.type === 'keydown'
    }
    const blur = () => {
      space.current = false
    }
    const move = (e: PointerEvent) => {
      const cur = drag.current
      if (cur?.pan && surface.hasPointerCapture(e.pointerId)) {
        const dx = (e.clientX - (cur.lastClientX ?? e.clientX)) * dpi()
        const dy = (e.clientY - (cur.lastClientY ?? e.clientY)) * dpi()
        cur.lastClientX = e.clientX
        cur.lastClientY = e.clientY
        if (dx !== 0 || dy !== 0) {
          ctrl.panBy(dx, dy, false)
          paint()
        }
      }
    }
    ro.observe(tile)
    surface.addEventListener('wheel', wheel, { passive: false })
    surface.addEventListener('pointermove', move)
    window.addEventListener('blur', blur)
    window.addEventListener('keydown', key)
    window.addEventListener('keyup', key)
    return () => {
      if (dprMql) dprMql.removeEventListener('change', onDprChange)
      ro.disconnect()
      cancelAnimationFrame(frame.current)
      surface.removeEventListener('wheel', wheel)
      surface.removeEventListener('pointermove', move)
      window.removeEventListener('blur', blur)
      window.removeEventListener('keydown', key)
      window.removeEventListener('keyup', key)
    }
  }, [renderer, ctrl, d.width, d.height, tileCount])

  function formatPixelHud(x: number, y: number) {
    const offset = y * d.width + x
    const activeVal = d.planes[s.z][v.ch][offset]
    const fmtVal = (val: number) => String(val)
    const phys = pixSize
      ? (() => {
          const ux = x * pixSize
          const uy = y * pixSize
          return ux >= 1000 || uy >= 1000
            ? ` · ${(ux / 1000).toFixed(2)}, ${(uy / 1000).toFixed(2)} mm`
            : ` · ${ux.toFixed(2)}, ${uy.toFixed(2)} µm`
        })()
      : ' · px'
    const extras = s.channels
      .map((cfg, idx) => ({ cfg, idx }))
      .filter(({ cfg, idx }) => cfg.visible && idx !== v.ch && planes[idx])
      .map(({ idx }) => `${d.names[idx]} ${fmtVal(d.planes[s.z][idx][offset])}`)
      .join(' · ')
    const projTag = (d.timepoints?.length ?? 1) > 1 ? ' T ' + (s.t + 1) : ''
    const primary = `${d.names[v.ch]} ${fmtVal(activeVal)} raw`
    return `X ${x} Y ${y}${phys} Z ${s.z + 1}${projTag}   ·   ${primary}${extras ? '   ·   ' + extras : ''}`
  }

  function commitPolygon(pts: [number, number][]) {
    if (pts.length < 3) {
      setPolyDraft([])
      return
    }
    const bounds = polygonBounds(pts, d.width, d.height)
    const nextRoi: Roi = { kind: 'Polygon', ...bounds, points: pts }
    const rs = [...s.rois, nextRoi]
    v.rois(rs)
    v.select(rs.length - 1)
    setPolyDraft([])
  }

  function sampleStainRgb(cx: number, cy: number): [number, number, number] {
    const slice = d.planes[s.z] ?? d.planes[0]!
    const scale = Number.isFinite(d.ceiling) && d.ceiling > 0 ? 255 / d.ceiling : 1
    const sums = [0, 0, 0]
    let n = 0
    for (let dy = -1; dy <= 1; dy++) {
      const ny = clamp(cy + dy, 0, d.height - 1)
      for (let dx = -1; dx <= 1; dx++) {
        const nx = clamp(cx + dx, 0, d.width - 1)
        const off = ny * d.width + nx
        for (let c = 0; c < 3; c++) {
          const chPlane = slice[c] ?? slice[0]!
          sums[c] += chPlane[off]! * scale
        }
        n++
      }
    }
    return [
      Math.round(clamp(sums[0]! / n, 0, 255)),
      Math.round(clamp(sums[1]! / n, 0, 255)),
      Math.round(clamp(sums[2]! / n, 0, 255)),
    ]
  }

  function pointer(e: ReactPointer<HTMLDivElement>) {
    const el = e.currentTarget
    if ((e.target as Element).closest('.camera,.volume3d,.osi-context-menu,.sam2-hud')) {
      setHoverPt(null)
      v.setHud('')
      return
    }

    // Apple Pencil palm rejection: ignore stray palm/finger touch events while Pencil is active.
    if (e.pointerType === 'pen') {
      if (e.type === 'pointerdown') activePenId.current = e.pointerId
      if (e.type === 'pointerup' || e.type === 'pointercancel') {
        if (activePenId.current === e.pointerId) activePenId.current = null
      }
    } else if (e.pointerType === 'touch' && activePenId.current !== null) {
      return
    }

    // Multi-touch 2-finger pinch-zoom & pan + 500ms touch long-press context menu
    if (e.pointerType === 'touch') {
      if (e.type === 'pointerdown') {
        setContextMenu(null)
        activeTouches.current.set(e.pointerId, { x: e.clientX, y: e.clientY })
        if (activeTouches.current.size === 1) {
          const rect = el.getBoundingClientRect()
          const localX = clamp(e.clientX - rect.left, 16, Math.max(16, rect.width - 196))
          const localY = clamp(e.clientY - rect.top, 16, Math.max(16, rect.height - 210))
          longPressOrigin.current = { x: e.clientX, y: e.clientY }
          cancelLongPress()
          longPressOrigin.current = { x: e.clientX, y: e.clientY }
          longPressTimer.current = window.setTimeout(() => {
            longPressTimer.current = null
            drag.current = null
            setDraft(undefined)
            void osiTriggerHaptic('medium')
            setContextMenu({ x: localX, y: localY })
          }, 500)
        } else if (activeTouches.current.size >= 2) {
          cancelLongPress()
          drag.current = null
          setDraft(undefined)
          const [a, b] = [...activeTouches.current.values()]
          if (a && b) {
            pinchState.current = {
              dist: Math.max(1, Math.hypot(b.x - a.x, b.y - a.y)),
              midX: (a.x + b.x) / 2,
              midY: (a.y + b.y) / 2,
            }
          }
          try {
            el.setPointerCapture(e.pointerId)
          } catch {
            // ignore capture error on synthetic touch events
          }
          return
        }
      } else if (e.type === 'pointermove') {
        if (activeTouches.current.has(e.pointerId)) {
          activeTouches.current.set(e.pointerId, { x: e.clientX, y: e.clientY })
        }
        if (longPressOrigin.current) {
          const moved = Math.hypot(
            e.clientX - longPressOrigin.current.x,
            e.clientY - longPressOrigin.current.y,
          )
          if (moved > 10) cancelLongPress()
        }
        if (activeTouches.current.size >= 2) {
          const [a, b] = [...activeTouches.current.values()]
          if (a && b && pinchState.current) {
            const nextDist = Math.max(1, Math.hypot(b.x - a.x, b.y - a.y))
            const nextMidX = (a.x + b.x) / 2
            const nextMidY = (a.y + b.y) / 2
            const ratio = nextDist / pinchState.current.dist
            const panDx = (nextMidX - pinchState.current.midX) * dpi()
            const panDy = (nextMidY - pinchState.current.midY) * dpi()
            const rect = el.getBoundingClientRect()
            const focusX = (nextMidX - rect.left) * dpi()
            const focusY = (nextMidY - rect.top) * dpi()
            if (Math.abs(panDx) > 0.01 || Math.abs(panDy) > 0.01) {
              ctrl.panBy(panDx, panDy, false)
            }
            if (Math.abs(ratio - 1) > 0.002) {
              ctrl.zoomAt(focusX, focusY, clamp(ctrl.target.zoom * ratio, 0.005, 128))
            }
            pinchState.current = { dist: nextDist, midX: nextMidX, midY: nextMidY }
            paintRef.current()
          }
          return
        }
      } else if (e.type === 'pointerup' || e.type === 'pointercancel') {
        cancelLongPress()
        activeTouches.current.delete(e.pointerId)
        if (activeTouches.current.size < 2 && pinchState.current) {
          pinchState.current = null
          drag.current = null
          setDraft(undefined)
          return
        }
      }
    } else if (e.type === 'pointerdown') {
      setContextMenu(null)
    }

    const tile = (e.target as Element).closest('.split-tile')?.querySelector('canvas')
    const b = (tile ?? el).getBoundingClientRect()
    const p = ctrl.screenToImage((e.clientX - b.left) * dpi(), (e.clientY - b.top) * dpi())
    const x = clamp(Math.floor(p.x), 0, d.width - 1),
      y = clamp(Math.floor(p.y), 0, d.height - 1)
    const inside = (!v.split || !!tile) && x === Math.floor(p.x) && y === Math.floor(p.y)
    if (e.type === 'pointerdown') {
      if (v.split) {
        el.setPointerCapture(e.pointerId)
        drag.current = { x, y, pan: true, lastClientX: e.clientX, lastClientY: e.clientY }
        return
      }
      // 1. Histology Custom Stain Eyedropper mode
      if (s.stainPickSlot != null && inside && e.button === 0) {
        const slot = s.stainPickSlot
        const rgb = sampleStainRgb(x, y)
        onPickStainRgb?.(slot, rgb)
        window.dispatchEvent(new CustomEvent('pixelogy-pick-stain', { detail: { slot, rgb } }))
        patchStage({ stainPickSlot: null })
        v.u.notify(`Sampled Stain ${slot + 1} RGB(${rgb.join(', ')})`)
        return
      }
      // 2. Blot Lane Nudge header handle
      const laneAttr = (e.target as Element).getAttribute('data-lane-nudge')
      if (laneAttr != null && e.button === 0) {
        const laneIdx = Number(laneAttr)
        const baseDx = s.laneAdjustments?.[laneIdx]?.dx ?? 0
        el.setPointerCapture(e.pointerId)
        drag.current = { x, y, laneNudge: { laneIdx, startX: x, baseDx } }
        return
      }
      // 3. Blot Alt+Click manual peak add / Alt+Shift+Click peak remove
      if (d.mode === modes[0] && s.laneOverlay && e.altKey && inside && e.button === 0) {
        const lanes = v.wasmSnap?.blot?.lanes ?? []
        const laneIdx = lanes.findIndex((ln, idx) => {
          const adjDx = s.laneAdjustments?.[idx]?.dx ?? 0
          const half = Math.max(8, ln.lane.lane_width_px / 2)
          const cx = ln.lane.initial_center_x + adjDx
          return Math.abs(p.x - cx) <= half
        })
        if (laneIdx >= 0) {
          const cur = s.laneAdjustments?.[laneIdx] ?? { dx: 0, addedPeaks: [], removedPeaks: [] }
          if (e.shiftKey) {
            if (onRemoveBandPeak) onRemoveBandPeak(laneIdx, y)
            else {
              patchStage({
                laneAdjustments: {
                  ...(s.laneAdjustments ?? {}),
                  [laneIdx]: {
                    ...cur,
                    addedPeaks: cur.addedPeaks.filter((py) => Math.abs(py - y) > 10),
                    removedPeaks: [...cur.removedPeaks, y],
                  },
                },
              })
            }
            v.u.notify(`Removed band near y=${y} in Lane ${laneIdx + 1}`)
          } else {
            if (onAddBandPeak) onAddBandPeak(laneIdx, y)
            else {
              patchStage({
                laneAdjustments: {
                  ...(s.laneAdjustments ?? {}),
                  [laneIdx]: {
                    ...cur,
                    addedPeaks: [...cur.addedPeaks, y],
                  },
                },
              })
            }
            v.u.notify(`Added manual band at y=${y} in Lane ${laneIdx + 1}`)
          }
          return
        }
      }
      // 4. Polygon vertex handle drag
      const vertAttr = (e.target as Element).getAttribute('data-vertex')
      if (vertAttr != null && v.selected >= 0 && s.rois[v.selected]?.points) {
        el.setPointerCapture(e.pointerId)
        drag.current = { x, y, roi: s.rois[v.selected], index: v.selected, vertex: Number(vertAttr) }
        return
      }
      // 5. Box / Line resize handle drag
      const handleAttr = (e.target as Element).getAttribute('data-handle') as ResizeHandle | null
      if (handleAttr && v.selected >= 0 && s.rois[v.selected]) {
        el.setPointerCapture(e.pointerId)
        drag.current = { x, y, roi: s.rois[v.selected], index: v.selected, handle: handleAttr }
        return
      }
      if (!inside && !space.current && e.button !== 1 && v.tool !== 'Pan' && v.tool !== 'Select') return

      // 5b. Interactive SAM2 & Mask Proofreading tools (when active in MaskProofreadToolbar)
      if (proofread && proofreadTool !== 'none' && !space.current && e.button !== 1 && inside) {
        if (proofreadTool === 'sam2_prompt') {
          if (e.button === 2 || (e.button === 0 && e.altKey)) {
            e.preventDefault()
            proofread.onAddSam2Point(p.x, p.y, false)
            return
          }
          if (e.button === 0) {
            el.setPointerCapture(e.pointerId)
            drag.current = {
              x,
              y,
              sam2Prompt: {
                startX: p.x,
                startY: p.y,
                startClientX: e.clientX,
                startClientY: e.clientY,
                dragged: false,
              },
            }
            return
          }
        } else if (proofreadTool === 'split' && e.button === 0) {
          el.setPointerCapture(e.pointerId)
          proofread.onKnifePreview({ x0: p.x, y0: p.y, x1: p.x, y1: p.y })
          drag.current = { x, y, proofreadKnife: { x0: p.x, y0: p.y } }
          return
        } else if (proofreadTool === 'merge' && e.button === 0) {
          proofread.onClickMerge(p.x, p.y)
          return
        } else if (proofreadTool === 'delete' && e.button === 0) {
          proofread.onDeleteAt(p.x, p.y)
          return
        } else if ((proofreadTool === 'paint' || proofreadTool === 'erase') && e.button === 0) {
          if (proofreadTool === 'paint' && e.altKey) {
            proofread.onPickLabelAt(p.x, p.y)
            return
          }
          const erase = proofreadTool === 'erase'
          el.setPointerCapture(e.pointerId)
          proofread.onBrushStroke(p.x, p.y, p.x, p.y, erase)
          drag.current = { x, y, proofreadBrush: { lastX: p.x, lastY: p.y, erase } }
          return
        }
      }

      // 5c. Spatial Omics spot click selection (non-destructive overlay above raw pixels)
      if (
        activeSpatialOverlay?.visible &&
        activeSpatialOverlay.spots.length > 0 &&
        v.tool === 'Select' &&
        !space.current &&
        e.button === 0 &&
        inside
      ) {
        let bestId: string | null = null
        let bestDist = Infinity
        for (const sp of activeSpatialOverlay.spots) {
          const hitR = Math.max(4, sp.radiusPx * activeSpatialOverlay.spotRadiusScale * 1.35)
          const dist = Math.hypot(p.x - sp.xPx, p.y - sp.yPx)
          if (dist <= hitR && dist < bestDist) {
            bestDist = dist
            bestId = sp.id
          }
        }
        if (bestId) {
          selectSpatialSpot(bestId)
          return
        }
      }

      // 6. Brush Pixel Classifier painting stroke
      if (v.tool === 'Brush' && !space.current && e.button === 0 && inside) {
        el.setPointerCapture(e.pointerId)
        v.brush.paintSegment(p.x, p.y, p.x, p.y)
        drag.current = { x, y, brush: { lastX: p.x, lastY: p.y } }
        return
      }

      // 6b. Edge-Aware Smart Tissue Wand single-click ROI (multi-channel pure-Rust WASM with sync fallback)
      if (v.tool === 'Wand' && !space.current && e.button === 0 && inside) {
        const tol = Math.max(0.6, Math.min(8.0, (s.wandTolerance / 100) * 4.5 + 1.0))
        const chPlanes = planes.length > 0 ? planes : [planes[v.ch]!]
        void runSmartTissueWandWasm(chPlanes, d.width, d.height, [[x, y]], {
          tolerance: tol,
          edge_weight: 0.65,
          fill_holes: true,
        })
          .then((res) => {
            if (res.area_px > 0) {
              const wandRoi: Roi = {
                name: `Tissue Wand ${s.rois.length + 1}`,
                kind: 'Polygon',
                x: res.bbox_x,
                y: res.bbox_y,
                w: Math.max(1, res.bbox_w),
                h: Math.max(1, res.bbox_h),
                // res.polygon is simplified through pixel centers and measures short.
                ...wandOutlineFromRuns(res.mask_rle, d.width, d.height),
              }
              const rs = [...v.s.rois, wandRoi]
              v.rois(rs)
              v.select(rs.length - 1)
              v.u.notify(`Smart Tissue Wand selected ${wandRoi.name} (${res.area_px} px)`)
            } else {
              v.u.notify('Smart Tissue Wand found no contiguous region at this seed.')
            }
          })
          .catch(() => {
            const wandRoi = magicWandRegion(planes[v.ch]!, d.width, d.height, x, y, s.wandTolerance)
            if (wandRoi) {
              const rs = [...v.s.rois, wandRoi]
              v.rois(rs)
              v.select(rs.length - 1)
              v.u.notify(`Magic Wand selected ${wandRoi.name}`)
            } else {
              v.u.notify('Magic Wand needs a finite seed and a region of at most 400,000 pixels.')
            }
          })
        return
      }

      // 7. Polygon vertex-by-vertex click drawing
      if (v.tool === 'Polygon' && !space.current && e.button === 0 && inside) {
        const pt: [number, number] = [p.x, p.y]
        if (polyDraft.length >= 3) {
          const first = polyDraft[0]!
          const screenDist = Math.hypot((pt[0] - first[0]) * view.zoom, (pt[1] - first[1]) * view.zoom)
          if (screenDist <= 9 || e.detail >= 2) {
            commitPolygon(polyDraft)
            return
          }
        }
        setPolyDraft((prev) => [...prev, pt])
        return
      }

      el.setPointerCapture(e.pointerId)
      const index = s.rois.findLastIndex((r) => hitRoi(r, p.x, p.y, (4 * dpi()) / ctrl.camera.zoom))
      const pan = space.current || e.button === 1 || v.tool === 'Pan' || (v.tool === 'Select' && index === -1)
      if (v.tool === 'Select' && !space.current) {
        v.select(index)
        if (v.gate && e.button === 0) {
          const id = inside ? v.wasmSnap?.segmentation?.wholeCellLabels?.[y * d.width + x] : 0
          v.inspect(id ?? 0)
          if (id) v.setTab('Analysis')
        }
      }
      drag.current = pan
        ? { x, y, pan, lastClientX: e.clientX, lastClientY: e.clientY }
        : v.tool === 'Select'
          ? { x, y, roi: s.rois[index], index }
          : v.tool === 'Freehand'
            ? { x, y, freehand: [[p.x, p.y]] }
            : { x, y }
    } else if (e.type === 'pointermove') {
      setHoverPt(inside ? { x, y } : null)
      v.setHud(inside ? formatPixelHud(x, y) : '')
      const start = drag.current
      if (!start || start.pan) return
      if (start.sam2Prompt) {
        const moved = Math.hypot(
          e.clientX - start.sam2Prompt.startClientX,
          e.clientY - start.sam2Prompt.startClientY,
        )
        if (moved >= 5) {
          start.sam2Prompt.dragged = true
          setSam2DragBox([
            start.sam2Prompt.startX,
            start.sam2Prompt.startY,
            clamp(p.x, 0, d.width - 1),
            clamp(p.y, 0, d.height - 1),
          ])
        }
        return
      }
      if (start.proofreadKnife && proofread) {
        proofread.onKnifePreview({
          x0: start.proofreadKnife.x0,
          y0: start.proofreadKnife.y0,
          x1: clamp(p.x, 0, d.width - 1),
          y1: clamp(p.y, 0, d.height - 1),
        })
        return
      }
      if (start.proofreadBrush && proofread) {
        proofread.onBrushStroke(
          start.proofreadBrush.lastX,
          start.proofreadBrush.lastY,
          p.x,
          p.y,
          start.proofreadBrush.erase,
        )
        start.proofreadBrush.lastX = p.x
        start.proofreadBrush.lastY = p.y
        return
      }
      if (start.brush) {
        v.brush.paintSegment(start.brush.lastX, start.brush.lastY, p.x, p.y)
        start.brush.lastX = p.x
        start.brush.lastY = p.y
        return
      }
      if (start.laneNudge) {
        const nextDx = clamp(start.laneNudge.baseDx + (x - start.laneNudge.startX), -80, 80)
        const li = start.laneNudge.laneIdx
        if (onNudgeLane) onNudgeLane(li, nextDx)
        else {
          const cur = s.laneAdjustments?.[li] ?? { dx: 0, addedPeaks: [], removedPeaks: [] }
          patchStage({
            laneAdjustments: {
              ...(s.laneAdjustments ?? {}),
              [li]: { ...cur, dx: nextDx },
            },
          })
        }
        return
      }
      if (start.freehand) {
        const last = start.freehand[start.freehand.length - 1]!
        if (Math.hypot(p.x - last[0], p.y - last[1]) >= 1.5) {
          start.freehand.push([clamp(p.x, 0, d.width - 1), clamp(p.y, 0, d.height - 1)])
          const bounds = polygonBounds(start.freehand, d.width, d.height)
          setDraft({ kind: 'Freehand', ...bounds, points: [...start.freehand] })
        }
        return
      }
      const r = start.roi
      if (r && start.vertex != null && r.points) {
        const nextPts = r.points.map((pt, vi) =>
          vi === start.vertex ? ([clamp(p.x, 0, d.width - 1), clamp(p.y, 0, d.height - 1)] as [number, number]) : pt,
        )
        const bounds = polygonBounds(nextPts, d.width, d.height)
        setDraft({ ...r, ...bounds, points: nextPts })
      } else if (r && start.handle) {
        setDraft(applyResize(r, start.handle, x, y, d.width, d.height))
      } else if (r && isPolygonRoi(r)) {
        setDraft(translatePolygonRoi(r, x - start.x, y - start.y, d.width, d.height))
      } else if (r)
        setDraft({
          ...r,
          x: clamp(
            r.x + x - start.x,
            Math.max(0, -r.w),
            d.width - (r.kind === 'Line' ? 1 + Math.max(0, r.w) : r.w),
          ),
          y: clamp(
            r.y + y - start.y,
            Math.max(0, -r.h),
            d.height - (r.kind === 'Line' ? 1 + Math.max(0, r.h) : r.h),
          ),
        })
      else if (v.tool === 'Line')
        setDraft({ kind: 'Line', x: start.x, y: start.y, w: x - start.x, h: y - start.y })
      else
        setDraft({
          kind: v.tool as Roi['kind'],
          x: Math.min(x, start.x),
          y: Math.min(y, start.y),
          w: Math.abs(x - start.x) + 1,
          h: Math.abs(y - start.y) + 1,
        })
    } else {
      if (e.type === 'pointerup' && drag.current?.sam2Prompt && proofread) {
        const sp = drag.current.sam2Prompt
        if (sp.dragged && sam2DragBox) {
          proofread.onSetSam2Box(sam2DragBox)
        } else {
          proofread.onAddSam2Point(sp.startX, sp.startY, true)
        }
        setSam2DragBox(null)
      } else if (e.type === 'pointerup' && drag.current?.proofreadKnife && proofread) {
        proofread.onCommitKnifeSplit(
          drag.current.proofreadKnife.x0,
          drag.current.proofreadKnife.y0,
          clamp(p.x, 0, d.width - 1),
          clamp(p.y, 0, d.height - 1),
        )
      } else if (e.type === 'pointerup' && drag.current?.freehand) {
        const simplified = simplifyPolylineRdp(drag.current.freehand, 1.5)
        if (simplified.length >= 3) {
          const bounds = polygonBounds(simplified, d.width, d.height)
          const nextRoi: Roi = { kind: 'Freehand', ...bounds, points: simplified }
          const rs = [...s.rois, nextRoi]
          v.rois(rs)
          v.select(rs.length - 1)
        }
      } else if (e.type === 'pointerup' && draft) {
        const index = drag.current?.index ?? s.rois.length
        const rs = [...s.rois]
        rs[index] = draft
        v.rois(rs)
        v.select(index)
      }
      drag.current = null
      setDraft(undefined)
    }
  }
  const { panX, panY, zoom } = view
  function shape(r: Roi, index: number, className: string, showHandles = false) {
    if (r.hidden) return null
    const x = panX + r.x * zoom,
      y = panY + r.y * zoom,
      w = r.w * zoom,
      h = r.h * zoom
    const strokeStyle = r.color ? { stroke: r.color } : undefined
    if (isPolygonRoi(r) && r.points) {
      const showVertices = showHandles && r.points.length <= 48
      return (
        <g key={className + index} className={className + ' roi-poly'} style={strokeStyle}>
          <path d={roiPathD(r, panX, panY, zoom)} fillRule="evenodd" />
          {showVertices &&
            r.points.map(([px, py], vi) => (
              <circle
                key={vi}
                className="roi-vertex"
                data-vertex={vi}
                cx={panX + px * zoom}
                cy={panY + py * zoom}
                r={3.5}
                style={{ pointerEvents: 'all', cursor: 'move' }}
              />
            ))}
        </g>
      )
    }
    const handlePts: Array<[ResizeHandle, number, number]> =
      showHandles && r.kind === 'Line'
        ? [
            ['p1', x, y],
            ['p2', x + w, y + h],
          ]
        : showHandles
          ? [
              ['nw', x, y],
              ['n', x + w / 2, y],
              ['ne', x + w, y],
              ['e', x + w, y + h / 2],
              ['se', x + w, y + h],
              ['s', x + w / 2, y + h],
              ['sw', x, y + h],
              ['w', x, y + h / 2],
            ]
          : []
    return (
      <g key={className + index} className={className} style={strokeStyle}>
        {r.kind === 'Line' ? (
          <line x1={x} x2={x + w} y1={y} y2={y + h} />
        ) : r.kind === 'Oval' ? (
          <ellipse cx={x + w / 2} cy={y + h / 2} rx={w / 2} ry={h / 2} />
        ) : (
          <rect x={x} y={y} width={w} height={h} />
        )}
        {handlePts.map(([name, hx, hy]) => (
          <circle
            key={name}
            className="roi-handle"
            data-handle={name}
            cx={hx}
            cy={hy}
            r={3.5}
            style={{ pointerEvents: 'all', cursor: HANDLE_CURSORS[name] }}
          />
        ))}
      </g>
    )
  }
  const bar = pixSize ? 10 ** Math.floor(Math.log10((130 * pixSize) / zoom)) : 0
  const blotLanes = d.mode === modes[0] && s.laneOverlay && !v.split ? (v.wasmSnap?.blot?.lanes ?? []) : []
  return (
    <div className="image-space">
      <div
        className={'viewport' + (s.stainPickSlot != null ? ' eyedropper-active' : '')}
        ref={viewport}
        onPointerDown={pointer}
        onPointerMove={pointer}
        onPointerUp={pointer}
        onPointerCancel={pointer}
        onContextMenu={(e) => {
          if (proofreadTool === 'sam2_prompt') e.preventDefault()
        }}
        onDoubleClick={() => {
          if (v.tool === 'Polygon' && polyDraft.length >= 3) commitPolygon(polyDraft)
        }}
        onPointerLeave={() => {
          setHoverPt(null)
          v.setHud('')
        }}
      >
        <canvas
          ref={ref}
          aria-label="Scientific image"
          className={'sensor ' + v.tool}
          style={{
            visibility:
              (v.split && d.names.length > 1) || (s.volume3d && d.planes.length > 1) ? 'hidden' : 'visible',
            clipPath: `inset(${panY}px calc(100% - ${panX + d.width * zoom}px) calc(100% - ${panY + d.height * zoom}px) ${panX}px)`,
          }}
        />
        {s.volume3d && d.planes.length > 1 ? (
          <Volume3D
            d={d}
            s={s}
            labels3d={
              labels ?? v.advancedOverlay.onnxMask?.labels ?? v.wasmSnap?.segmentation?.nucleiLabels ?? null
            }
            selectedId={v.selectedId || null}
            onSelectId={(id) => {
              v.inspect(id ?? 0)
              if (id) v.setTab('Analysis')
            }}
            onClose={() => patchStage({ volume3d: false })}
          />
        ) : v.split && d.names.length > 1 ? (
          <SplitGrid view={view} d={d} s={s} planes={planes} hover={hoverPt} />
        ) : (
          <>
            {s.projection === 'Slice' && (
              <ScientificOverlay v={v} view={view} spatialOverlay={activeSpatialOverlay} />
            )}
            <svg className="overlay">
              {s.rois.map((r, i) => {
                if (draft && drag.current?.index === i) return null
                const isChosen = i === v.selected
                return shape(r, i, isChosen ? 'chosen' : r.kind, isChosen)
              })}
              {v.pending.map((r, i) => shape(r, i, 'proposed'))}
              {draft && shape(draft, 0, 'chosen', true)}
              {polyDraft.length > 0 && (
                <g className="chosen roi-poly">
                  <polyline
                    fill="none"
                    points={[
                      ...polyDraft,
                      ...(hoverPt ? [[hoverPt.x, hoverPt.y] as [number, number]] : []),
                    ]
                      .map(([px, py]) => `${(panX + px * zoom).toFixed(1)},${(panY + py * zoom).toFixed(1)}`)
                      .join(' ')}
                  />
                  {polyDraft.map(([px, py], vi) => (
                    <circle
                      key={vi}
                      className="roi-vertex"
                      cx={panX + px * zoom}
                      cy={panY + py * zoom}
                      r={vi === 0 ? 4.5 : 3}
                    />
                  ))}
                </g>
              )}
              {blotLanes.length > 0 &&
                v.tool === 'Select' &&
                blotLanes.map((ln, li) => {
                  const adjDx = s.laneAdjustments?.[li]?.dx ?? 0
                  const cx = panX + (ln.lane.initial_center_x + adjDx) * zoom
                  const topY = Math.max(10, panY + 6)
                  return (
                    <circle
                      key={'lane-nudge-' + li}
                      className="lane-nudge-handle"
                      data-lane-nudge={li}
                      cx={cx}
                      cy={topY}
                      r={5}
                      style={{ pointerEvents: 'all', cursor: 'ew-resize' }}
                    />
                  )
                })}
              {v.tool === 'Brush' && hoverPt && (
                <circle
                  cx={panX + (hoverPt.x + 0.5) * zoom}
                  cy={panY + (hoverPt.y + 0.5) * zoom}
                  r={Math.max(3, v.brush.radius * zoom)}
                  fill="none"
                  stroke={
                    v.brush.activeClass === 0
                      ? '#f8fafc'
                      : BRUSH_CLASS_PALETTE[v.brush.activeClass].hex
                  }
                  strokeWidth={1.6}
                  strokeDasharray="3 2"
                />
              )}
              {/* Mask Proofreading brush cursor (paint/erase) */}
              {(proofreadTool === 'paint' || proofreadTool === 'erase') && hoverPt && proofread && (
                <circle
                  cx={panX + (hoverPt.x + 0.5) * zoom}
                  cy={panY + (hoverPt.y + 0.5) * zoom}
                  r={Math.max(3, proofread.snapshot.state.brushRadiusPx * zoom)}
                  fill="none"
                  stroke={proofreadTool === 'erase' ? '#f87171' : '#38bdf8'}
                  strokeWidth={1.8}
                  strokeDasharray="4 2"
                />
              )}
              {/* Mask Proofreading knife split preview line */}
              {proofread?.snapshot.knifePreview && (
                <g>
                  <line
                    x1={panX + proofread.snapshot.knifePreview.x0 * zoom}
                    y1={panY + proofread.snapshot.knifePreview.y0 * zoom}
                    x2={panX + proofread.snapshot.knifePreview.x1 * zoom}
                    y2={panY + proofread.snapshot.knifePreview.y1 * zoom}
                    stroke="#ffffff"
                    strokeWidth={3.2}
                    strokeLinecap="round"
                  />
                  <line
                    x1={panX + proofread.snapshot.knifePreview.x0 * zoom}
                    y1={panY + proofread.snapshot.knifePreview.y0 * zoom}
                    x2={panX + proofread.snapshot.knifePreview.x1 * zoom}
                    y2={panY + proofread.snapshot.knifePreview.y1 * zoom}
                    stroke="#ef4444"
                    strokeWidth={1.8}
                    strokeDasharray="5 3"
                    strokeLinecap="round"
                  />
                </g>
              )}
              {/* Interactive SAM2 Box Prompt (live drag or committed) */}
              {(sam2DragBox ?? proofread?.snapshot.state.sam2Box) && (() => {
                const bx = (sam2DragBox ?? proofread!.snapshot.state.sam2Box)!
                const rx = panX + Math.min(bx[0], bx[2]) * zoom
                const ry = panY + Math.min(bx[1], bx[3]) * zoom
                const rw = Math.abs(bx[2] - bx[0]) * zoom
                const rh = Math.abs(bx[3] - bx[1]) * zoom
                return (
                  <rect
                    x={rx}
                    y={ry}
                    width={rw}
                    height={rh}
                    fill="rgba(34, 211, 238, 0.1)"
                    stroke="#22d3ee"
                    strokeWidth={1.8}
                    strokeDasharray="5 3"
                  />
                )
              })()}
              {/* Interactive SAM2 Point Prompts (green + / red -) */}
              {proofread?.snapshot.state.sam2Points.map((pt, idx) => {
                const cx = panX + pt.x * zoom
                const cy = panY + pt.y * zoom
                return (
                  <g key={'sam2-pt-' + idx}>
                    <circle
                      cx={cx}
                      cy={cy}
                      r={5.5}
                      fill={pt.positive ? '#22c55e' : '#ef4444'}
                      stroke="#ffffff"
                      strokeWidth={1.5}
                    />
                    <text
                      x={cx}
                      y={cy + 3}
                      textAnchor="middle"
                      fill="#ffffff"
                      fontSize={9}
                      fontWeight={700}
                    >
                      {pt.positive ? '+' : '−'}
                    </text>
                  </g>
                )
              })}
              {/* Pulsing highlight ring when v.selectedId updates from a linked plot click */}
              {pulseTarget && (
                <g key={pulseTarget.key}>
                  <motion.circle
                    cx={panX + (pulseTarget.x + 0.5) * zoom}
                    cy={panY + (pulseTarget.y + 0.5) * zoom}
                    r={Math.max(10, pulseTarget.r * zoom)}
                    fill="none"
                    stroke="#38bdf8"
                    strokeWidth={2.4}
                    initial={reduced ? { opacity: 0.95 } : { scale: 0.75, opacity: 1 }}
                    animate={
                      reduced
                        ? { opacity: [0.95, 0.4, 0.95] }
                        : { scale: [0.85, 1.55, 0.95, 1.4], opacity: [1, 0.25, 0.95, 0] }
                    }
                    transition={{ duration: 1.75, ease: 'easeOut' }}
                  />
                </g>
              )}
            </svg>
          </>
        )}
        {proofread && proofreadTool === 'sam2_prompt' && !s.volume3d && (
          <div
            className="sam2-hud"
            data-testid="viewport-sam2-hud"
            style={{
              position: 'absolute',
              top: 10,
              left: '50%',
              transform: 'translateX(-50%)',
              zIndex: 8,
              display: 'flex',
              alignItems: 'center',
              gap: 8,
              padding: '5px 10px',
              borderRadius: 999,
              border: '1px solid rgba(34,211,238,0.45)',
              background: 'rgba(11,13,18,0.9)',
              color: '#f1f5f9',
              fontSize: 11,
              fontFamily: 'var(--mono)',
            }}
          >
            <span>SAM2 Prompt · L-click +, R/Alt-click −, Drag box</span>
            <button
              type="button"
              className="volume3d-btn"
              disabled={!proofread.snapshot.sam2PreviewMask}
              onClick={() => proofread.onCommitSam2()}
              style={{ background: '#0ea5e9', color: '#09090b', borderColor: '#38bdf8', fontWeight: 600 }}
            >
              Commit (Enter)
            </button>
            {proofread.snapshot.hasZStack && (
              <button
                type="button"
                className="volume3d-btn"
                disabled={!proofread.snapshot.sam2PreviewMask}
                onClick={() => proofread.onPropagateSam2Z()}
              >
                Propagate Z
              </button>
            )}
            <button
              type="button"
              className="volume3d-btn"
              disabled={
                proofread.snapshot.state.sam2Points.length === 0 && !proofread.snapshot.state.sam2Box
              }
              onClick={() => proofread.onClearSam2()}
            >
              Clear
            </button>
          </div>
        )}
        {proofread && proofreadTool === 'merge' && proofread.snapshot.state.pendingMergeIds.length > 0 && !s.volume3d && (
          <div
            className="sam2-hud"
            style={{
              position: 'absolute',
              top: 10,
              left: '50%',
              transform: 'translateX(-50%)',
              zIndex: 8,
              display: 'flex',
              alignItems: 'center',
              gap: 8,
              padding: '5px 10px',
              borderRadius: 999,
              border: '1px solid rgba(251,191,36,0.5)',
              background: 'rgba(11,13,18,0.9)',
              color: '#fde68a',
              fontSize: 11,
              fontFamily: 'var(--mono)',
            }}
          >
            <span>Merge selected: {proofread.snapshot.state.pendingMergeIds.map((id) => `#${id}`).join(', ')}</span>
            <button
              type="button"
              className="volume3d-btn"
              disabled={proofread.snapshot.state.pendingMergeIds.length < 2}
              onClick={() => proofread.onCommitMerge()}
              style={{ background: '#f59e0b', color: '#09090b', borderColor: '#fbbf24', fontWeight: 600 }}
            >
              Merge (Enter)
            </button>
          </div>
        )}
        {s.stainPickSlot != null && (
          <div className="eyedropper-banner">
            Click specimen to sample Stain {s.stainPickSlot + 1} · Esc to cancel
          </div>
        )}
        {contextMenu && (
          <div
            className="osi-context-menu"
            role="menu"
            data-testid="osi-viewport-context-menu"
            style={{ left: contextMenu.x, top: contextMenu.y }}
          >
            <button
              type="button"
              role="menuitem"
              onClick={() => {
                setContextMenu(null)
                v.camera.current('fit')
              }}
            >
              Fit image to view
            </button>
            <button
              type="button"
              role="menuitem"
              onClick={() => {
                setContextMenu(null)
                patchStage({ hilo: !s.hilo })
              }}
            >
              {s.hilo ? 'Disable HiLo clipping' : 'Enable HiLo clipping'}
            </button>
            {d.mode === modes[0] && (
              <button
                type="button"
                role="menuitem"
                onClick={() => {
                  setContextMenu(null)
                  v.auto()
                }}
              >
                Auto-detect lanes
              </button>
            )}
            {v.selected >= 0 && (
              <button
                type="button"
                role="menuitem"
                onClick={() => {
                  setContextMenu(null)
                  v.select(-1)
                }}
              >
                Clear selection
              </button>
            )}
            {isOsiMobileHost() && (
              <>
                <button
                  type="button"
                  role="menuitem"
                  onClick={() => {
                    setContextMenu(null)
                    void import('../lib/osi-handoff')
                      .then((m) => m.handoffCsvToSigCurve(v))
                      .catch((err) => v.u.notify(err instanceof Error ? err.message : 'Handoff failed.'))
                  }}
                >
                  Send CSV to SigCurve
                </button>
                <button
                  type="button"
                  role="menuitem"
                  onClick={() => {
                    setContextMenu(null)
                    void import('../lib/osi-handoff')
                      .then((m) => m.handoffCalibratedImageToFigSmith(v))
                      .catch((err) => v.u.notify(err instanceof Error ? err.message : 'Handoff failed.'))
                  }}
                >
                  Send Scale-Bar PNG to FigSmith
                </button>
              </>
            )}
          </div>
        )}
        <div className="image-label">
          {s.volume3d && d.planes.length > 1 ? '3D MIP · ' : ''}
          {v.ortho ? 'XY · ' : ''}
          {v.split && d.names.length > 1 ? 'Split · ' : ''}
          {stainOd
            ? (v.wasmSnap?.histology?.report.stain_names[s.stainView === 'primary' ? 0 : 1] ?? 'Stain') +
              ' OD · '
            : ''}
          {d.width} × {d.height} · {d.sourceDtype}
          {quadtreeTelemetry.levels > 1 && (
            <span
              data-testid="viewport-quadtree-status"
              style={{ marginLeft: 8, opacity: 0.85 }}
              title={`Quadtree pyramid (${quadtreeTelemetry.backendMode}) · ${quadtreeTelemetry.residentSlots} resident tiles`}
            >
              · Pyr L{quadtreeTelemetry.activeLevel}/{quadtreeTelemetry.levels - 1} ({quadtreeTelemetry.visibleTiles}t)
            </span>
          )}
        </div>
        {d.pngDisplayAlpha && (
          <div className="opacity-note">
            Transparency is display only. Measurements use stored pixel values.
          </div>
        )}
        {!!bar && !v.split && !s.volume3d && (
          <div className="scalebar">
            <i style={{ width: (bar / pixSize!) * zoom }} />
            {bar >= 1000 ? `${bar / 1000} mm` : `${bar} µm`}
          </div>
        )}
        {!pixSize && !v.split && !s.volume3d && (
          <div className="scalebar" title="No pixel size in this file. Set scale with a Line ROI.">
            UNCALIBRATED (px only)
          </div>
        )}
        <motion.div className="camera" initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }}>
          <IconButton label="Zoom out" icon={Minus} click={() => v.camera.current('-')} />
          <button title="Native pixels" onClick={() => v.camera.current('native')}>
            {Math.round(zoom * dpi() * 100)}%
          </button>
          <IconButton label="Zoom in" icon={Plus} click={() => v.camera.current('+')} />
          <IconButton label="Fit to view" icon={Maximize} click={() => v.camera.current('fit')} />
          {d.names.length > 1 && (
            <div className="view-choice">
              <button aria-pressed={!v.split} onClick={() => v.setSplit(false)}>
                Composite
              </button>
              <button
                aria-label="Split channels (⇧S)"
                aria-pressed={v.split}
                title="Split channels (⇧S)"
                onClick={() => v.setSplit(!v.split)}
              >
                Split
              </button>
            </div>
          )}
          {d.planes.length > 1 && (
            <>
              <IconButton
                label="Orthogonal XY/XZ/YZ"
                icon={Scan}
                active={v.ortho}
                click={() => v.setOrtho(!v.ortho)}
              />
              <IconButton
                label="3D Volume MIP"
                icon={Box}
                active={!!s.volume3d}
                click={() => patchStage({ volume3d: !s.volume3d })}
              />
            </>
          )}
        </motion.div>
      </div>
      {v.ortho && (
        <div className="ortho">
          <Orthogonal d={d} s={s} axis="XZ" />
          <Orthogonal d={d} s={s} axis="YZ" />
        </div>
      )}
    </div>
  )
}
