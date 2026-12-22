import { useEffect, useMemo, useRef, useState, type PointerEvent as ReactPointer } from 'react'
import { evaluateLutRgb, LUT_NAMES, simulateCvdSrgb, type LutPresetName } from '@pixelogy/gpu'
import { RotateCcw, Play, Pause } from 'lucide-react'
import { clamp, type Dataset, type Stage } from '../lib/model'

const LUT_SET = new Set<string>(LUT_NAMES)

function resolveLutName(name: string): LutPresetName {
  const k = name.toLowerCase()
  return LUT_SET.has(k) ? (k as LutPresetName) : 'grays'
}

export function buildVolumeLut(name: string): {
  lutR: Uint8Array
  lutG: Uint8Array
  lutB: Uint8Array
  nonZeroFloor: boolean
} {
  const preset = resolveLutName(name)
  const lutR = new Uint8Array(256)
  const lutG = new Uint8Array(256)
  const lutB = new Uint8Array(256)
  for (let i = 0; i < 256; i++) {
    const [r, g, b] = evaluateLutRgb(preset, i / 255)
    lutR[i] = Math.round(clamp(r, 0, 1) * 255)
    lutG[i] = Math.round(clamp(g, 0, 1) * 255)
    lutB[i] = Math.round(clamp(b, 0, 1) * 255)
  }
  const nonZeroFloor = lutR[0]! !== 0 || lutG[0]! !== 0 || lutB[0]! !== 0
  return { lutR, lutG, lutB, nonZeroFloor }
}

export function mapVoxelIndex(u: number, n: number): number {
  return Math.min(n - 1, Math.max(0, Math.floor(u * n)))
}

export function applyDisplayGamma(norm: number, gamma: number): number {
  const g = Math.max(0.05, gamma)
  return g === 1 ? norm : Math.pow(norm, g)
}

/**
 * Interactive 60fps 3D Z-Stack Maximum Intensity Projection (MIP) raycaster.
 * Pure Canvas2D over native Dataset planes (respects channel visibility, B&C, gamma, LUTs & CVD).
 */
export function Volume3D({
  d,
  s,
  onClose,
}: {
  d: Dataset
  s: Stage
  onClose?: () => void
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const activePointers = useRef<Map<number, { x: number; y: number }>>(new Map())
  const pinchDist = useRef<number | null>(null)
  const [yaw, setYaw] = useState(0.55) // radians
  const [pitch, setPitch] = useState(0.42)
  const [zoom, setZoom] = useState(1.0)
  const [zScale, setZScale] = useState(2.2)
  const [spinning, setSpinning] = useState(false)
  const [dragging, setDragging] = useState(false)
  const [boxSize, setBoxSize] = useState<{ w: number; h: number }>({ w: 0, h: 0 })
  const lastPtr = useRef<{ x: number; y: number } | null>(null)

  // Observe canvas container size so cw/ch always preserve aspect ratio on resize
  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    const updateSize = () => {
      const w = canvas.clientWidth
      const h = canvas.clientHeight
      if (w > 0 && h > 0) {
        setBoxSize((prev) => (prev.w === w && prev.h === h ? prev : { w, h }))
      }
    }
    updateSize()
    if (typeof ResizeObserver === 'undefined') return
    const ro = new ResizeObserver(updateSize)
    ro.observe(canvas)
    return () => ro.disconnect()
  }, [])

  // Native non-passive wheel listener to zoom 3D cleanly without leaking scroll events
  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    const onWheel = (e: WheelEvent) => {
      e.preventDefault()
      e.stopPropagation()
      setZoom((z) => clamp(z * Math.exp(-e.deltaY * 0.0015), 0.4, 3.5))
    }
    canvas.addEventListener('wheel', onWheel, { passive: false })
    return () => canvas.removeEventListener('wheel', onWheel)
  }, [])

  // Downsample/cap raw volume ONLY when dataset changes (decoupled from B&C / LUT edits)
  const rawVolume = useMemo(() => {
    const srcNz = d.planes.length
    const maxDim = 160
    const scale = Math.min(1, maxDim / Math.max(d.width, d.height))
    const vx = Math.max(1, Math.round(d.width * scale))
    const vy = Math.max(1, Math.round(d.height * scale))
    const vz = Math.max(1, Math.min(srcNz, 128))
    const nCh = d.names.length
    const rawChannels = Array.from({ length: nCh }, (_, ch) => {
      const out = new Float32Array(vx * vy * vz)
      for (let z = 0; z < vz; z++) {
        const sz = vz === srcNz ? z : Math.min(srcNz - 1, Math.floor(((z + 0.5) * srcNz) / vz))
        const src = d.planes[sz]?.[ch]
        if (!src) continue
        const zOff = z * vx * vy
        for (let y = 0; y < vy; y++) {
          const sy = Math.min(d.height - 1, Math.floor(((y + 0.5) * d.height) / vy))
          const sRow = sy * d.width
          const dRow = zOff + y * vx
          for (let x = 0; x < vx; x++) {
            const sx = Math.min(d.width - 1, Math.floor(((x + 0.5) * d.width) / vx))
            out[dRow + x] = src[sRow + sx]!
          }
        }
      }
      return out
    })
    return { vx, vy, nz: vz, rawChannels }
  }, [d.planes, d.width, d.height, d.names.length])

  // Apply per-channel B&C, gamma (pow(norm, cfg.gamma) matching pixelogy-gpu) and LUTs
  const volume = useMemo(() => {
    const { vx, vy, nz, rawChannels } = rawVolume
    const total = vx * vy * nz
    const visible = s.channels
      .map((cfg, ch) => ({ cfg, ch }))
      .filter(({ cfg, ch }) => cfg.visible && rawChannels[ch])

    const channels = visible.map(({ cfg, ch }) => {
      const src = rawChannels[ch]!
      const data = new Uint8Array(total)
      const invRange = 1 / Math.max(1e-6, cfg.max - cfg.min)
      const gamma = Math.max(0.05, cfg.gamma)
      for (let i = 0; i < total; i++) {
        const norm = clamp((src[i]! - cfg.min) * invRange, 0, 1)
        const adj = applyDisplayGamma(norm, gamma)
        data[i] = Math.round(adj * 255)
      }
      const { lutR, lutG, lutB, nonZeroFloor } = buildVolumeLut(cfg.lut)
      const isInverted = resolveLutName(cfg.lut) === 'grays-inverted'
      return { data, lutR, lutG, lutB, nonZeroFloor, isInverted }
    })

    return { vx, vy, nz, channels }
  }, [rawVolume, s.channels])

  useEffect(() => {
    if (!spinning) return
    let raf = 0
    let prev = performance.now()
    const tick = (now: number) => {
      const dt = Math.min(0.05, (now - prev) / 1000)
      prev = now
      setYaw((y) => (y + dt * 0.55) % (Math.PI * 2))
      raf = requestAnimationFrame(tick)
    }
    raf = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(raf)
  }, [spinning])

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    const ctx = canvas.getContext('2d')
    if (!ctx) return

    const maxRes = dragging || spinning ? 240 : 380
    const cssW = Math.max(1, boxSize.w || canvas.clientWidth || maxRes)
    const cssH = Math.max(1, boxSize.h || canvas.clientHeight || maxRes)
    const resScale = Math.min(1, maxRes / Math.max(cssW, cssH))
    const cw = Math.max(1, Math.round(cssW * resScale))
    const ch = Math.max(1, Math.round(cssH * resScale))
    if (canvas.width !== cw) canvas.width = cw
    if (canvas.height !== ch) canvas.height = ch

    const img = ctx.createImageData(cw, ch)
    const out = img.data

    const { vx, vy, nz, channels } = volume
    const maxXY = Math.max(vx, vy)
    // Volume half-extents in normalized cube coordinates
    const hx = (vx / maxXY) * 0.5
    const hy = (vy / maxXY) * 0.5
    const hz = Math.min(0.6, Math.max(0.08, (nz / maxXY) * zScale * 0.5))

    const cy = Math.cos(yaw),
      sy = Math.sin(yaw)
    const cp = Math.cos(pitch),
      sp = Math.sin(pitch)

    // Camera basis (orthographic MIP raycast)
    const rx = cy,
      ry = 0,
      rz = -sy
    const ux = sy * sp,
      uy = cp,
      uz = cy * sp
    const fx = sy * cp,
      fy = -sp,
      fz = cy * cp

    const invScale = 1.45 / (Math.min(cw, ch) * zoom)
    const baseSteps = dragging || spinning ? 48 : 84
    const steps = Math.min(256, Math.max(baseSteps, Math.ceil(nz * (dragging || spinning ? 1.5 : 2.5))))
    const xyStride = vx * vy

    // Preallocate max-value buffer per channel for inner ray loop
    const chCount = channels.length
    const maxVals = new Uint8Array(chCount)
    const cvdMode = s.cvd ? 'deuteranopia' : 'none'

    for (let py = 0; py < ch; py++) {
      const ny = (py - ch * 0.5) * invScale
      const rowOff = py * cw * 4
      for (let px = 0; px < cw; px++) {
        const nx = (px - cw * 0.5) * invScale

        // Ray origin at z_cam = -1.0 along camera forward
        const ox = nx * rx + ny * ux - fx
        const oy = nx * ry + ny * uy - fy
        const oz = nx * rz + ny * uz - fz

        // Slab intersection with volume box [-hx, hx] x [-hy, hy] x [-hz, hz]
        let tMin = 0.0
        let tMax = 2.0
        const slab = (o: number, dir: number, hExt: number) => {
          if (Math.abs(dir) < 1e-6) {
            if (o < -hExt || o > hExt) return false
            return true
          }
          let t0 = (-hExt - o) / dir
          let t1 = (hExt - o) / dir
          if (t0 > t1) {
            const tmp = t0
            t0 = t1
            t1 = tmp
          }
          if (t0 > tMin) tMin = t0
          if (t1 < tMax) tMax = t1
          return tMin <= tMax
        }

        const outIdx = rowOff + px * 4
        if (!slab(ox, fx, hx) || !slab(oy, fy, hy) || !slab(oz, fz, hz)) {
          out[outIdx] = 11
          out[outIdx + 1] = 12
          out[outIdx + 2] = 15
          out[outIdx + 3] = 255
          continue
        }

        maxVals.fill(0)
        const span = tMax - tMin
        for (let stepIdx = 0; stepIdx < steps; stepIdx++) {
          const t = tMin + ((stepIdx + 0.5) / steps) * span
          const wx = ox + t * fx
          const wy = oy + t * fy
          const wz = oz + t * fz
          const uxCoord = (wx + hx) / (2 * hx)
          const uyCoord = (wy + hy) / (2 * hy)
          const uzCoord = (wz + hz) / (2 * hz)
          if (uxCoord < 0 || uxCoord > 1 || uyCoord < 0 || uyCoord > 1 || uzCoord < 0 || uzCoord > 1)
            continue
          const ix = mapVoxelIndex(uxCoord, vx)
          const iy = mapVoxelIndex(uyCoord, vy)
          const iz = mapVoxelIndex(uzCoord, nz)
          const vIdx = iz * xyStride + iy * vx + ix
          for (let c = 0; c < chCount; c++) {
            const val = channels[c]!.data[vIdx]!
            if (val > maxVals[c]!) maxVals[c] = val
          }
        }

        let r = 11,
          g = 12,
          b = 15
        for (let c = 0; c < chCount; c++) {
          const mv = maxVals[c]!
          const chObj = channels[c]!
          if (mv === 0 && (!chObj.nonZeroFloor || chObj.isInverted)) continue
          r += chObj.lutR[mv]!
          g += chObj.lutG[mv]!
          b += chObj.lutB[mv]!
        }
        r = r > 255 ? 255 : r
        g = g > 255 ? 255 : g
        b = b > 255 ? 255 : b
        if (cvdMode !== 'none') {
          const [cr, cg, cb] = simulateCvdSrgb([r / 255, g / 255, b / 255], cvdMode)
          r = Math.round(clamp(cr, 0, 1) * 255)
          g = Math.round(clamp(cg, 0, 1) * 255)
          b = Math.round(clamp(cb, 0, 1) * 255)
        }
        out[outIdx] = r
        out[outIdx + 1] = g
        out[outIdx + 2] = b
        out[outIdx + 3] = 255
      }
    }

    ctx.putImageData(img, 0, 0)

    // Subtle 3D bounding wireframe indicator
    ctx.strokeStyle = 'rgba(255,255,255,0.22)'
    ctx.lineWidth = 1
    const proj = (x: number, y: number, z: number): [number, number] => {
      const cxp = x * rx + y * ry + z * rz
      const cyp = x * ux + y * uy + z * uz
      return [cw * 0.5 + cxp / invScale, ch * 0.5 + cyp / invScale]
    }
    const corners: [number, number, number][] = [
      [-hx, -hy, -hz],
      [hx, -hy, -hz],
      [hx, hy, -hz],
      [-hx, hy, -hz],
      [-hx, -hy, hz],
      [hx, -hy, hz],
      [hx, hy, hz],
      [-hx, hy, hz],
    ]
    const edges: [number, number][] = [
      [0, 1],
      [1, 2],
      [2, 3],
      [3, 0],
      [4, 5],
      [5, 6],
      [6, 7],
      [7, 4],
      [0, 4],
      [1, 5],
      [2, 6],
      [3, 7],
    ]
    ctx.beginPath()
    for (const [a, b] of edges) {
      const p1 = proj(...corners[a]!)
      const p2 = proj(...corners[b]!)
      ctx.moveTo(p1[0], p1[1])
      ctx.lineTo(p2[0], p2[1])
    }
    ctx.stroke()
  }, [volume, yaw, pitch, zoom, zScale, dragging, spinning, boxSize, s.cvd])

  function onPointerDown(e: ReactPointer<HTMLCanvasElement>) {
    try {
      e.currentTarget.setPointerCapture(e.pointerId)
    } catch {
      // ignore synthetic event capture failures
    }
    activePointers.current.set(e.pointerId, { x: e.clientX, y: e.clientY })
    if (activePointers.current.size >= 2) {
      const [a, b] = [...activePointers.current.values()]
      if (a && b) pinchDist.current = Math.max(1, Math.hypot(b.x - a.x, b.y - a.y))
      lastPtr.current = null
    } else {
      pinchDist.current = null
      lastPtr.current = { x: e.clientX, y: e.clientY }
    }
    setDragging(true)
    setSpinning(false)
  }

  function onPointerMove(e: ReactPointer<HTMLCanvasElement>) {
    if (!activePointers.current.has(e.pointerId)) return
    activePointers.current.set(e.pointerId, { x: e.clientX, y: e.clientY })
    if (activePointers.current.size >= 2) {
      const [a, b] = [...activePointers.current.values()]
      if (a && b && pinchDist.current) {
        const nextDist = Math.max(1, Math.hypot(b.x - a.x, b.y - a.y))
        const ratio = nextDist / pinchDist.current
        pinchDist.current = nextDist
        setZoom((z) => clamp(z * ratio, 0.35, 4.0))
      }
      return
    }
    if (!dragging || !lastPtr.current) return
    const dx = e.clientX - lastPtr.current.x
    const dy = e.clientY - lastPtr.current.y
    lastPtr.current = { x: e.clientX, y: e.clientY }
    setYaw((y) => y + dx * 0.01)
    setPitch((p) => clamp(p + dy * 0.01, -Math.PI / 2 + 0.05, Math.PI / 2 - 0.05))
  }

  function onPointerUp(e: ReactPointer<HTMLCanvasElement>) {
    activePointers.current.delete(e.pointerId)
    if (activePointers.current.size < 2) {
      pinchDist.current = null
    }
    if (activePointers.current.size === 1) {
      const [only] = [...activePointers.current.values()]
      lastPtr.current = only ? { x: only.x, y: only.y } : null
    } else {
      setDragging(false)
      lastPtr.current = null
    }
  }

  return (
    <div className="volume3d" aria-label="3D Volume MIP Viewer">
      <canvas
        ref={canvasRef}
        className="volume3d-canvas"
        style={{ touchAction: 'none' }}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={onPointerUp}
        onPointerCancel={onPointerUp}
      />
      <div className="volume3d-bar">
        <span className="volume3d-tag">
          3D MIP · {d.planes.length} Z · Yaw {Math.round(((yaw * 180) / Math.PI) % 360)}° · Pitch{' '}
          {Math.round((pitch * 180) / Math.PI)}°
        </span>
        <label className="volume3d-ctrl">
          <span>Z-scale</span>
          <input
            type="range"
            min={0.5}
            max={8}
            step={0.1}
            value={zScale}
            onChange={(e) => setZScale(Number(e.target.value))}
          />
          <span>{zScale.toFixed(1)}×</span>
        </label>
        <button
          type="button"
          className="volume3d-btn"
          title={spinning ? 'Pause orbit' : 'Auto-orbit'}
          onClick={() => setSpinning((v) => !v)}
        >
          {spinning ? <Pause size={12} /> : <Play size={12} />}
        </button>
        <button
          type="button"
          className="volume3d-btn"
          title="Reset 3D view"
          onClick={() => {
            setYaw(0.55)
            setPitch(0.42)
            setZoom(1.0)
            setZScale(2.2)
            setSpinning(false)
          }}
        >
          <RotateCcw size={12} />
        </button>
        {onClose && (
          <button type="button" className="volume3d-btn" onClick={onClose}>
            2D Slice
          </button>
        )}
      </div>
    </div>
  )
}
