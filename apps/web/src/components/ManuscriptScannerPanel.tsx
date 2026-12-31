import { useEffect, useRef, useState, type DragEvent } from 'react'
import {
  applyDihedralTransformWasm,
  detectBlotSpliceSeamsWasm,
  scanManuscriptPanelsWasm,
  type BBox2D,
  type DihedralTransform,
  type ManuscriptMatch,
  type ManuscriptScanReport,
  type SpliceSeamFinding,
} from '@pixelogy/data'
import {
  AlertTriangle,
  CheckCircle2,
  Download,
  FilePlus2,
  LockKeyhole,
  Play,
  ShieldAlert,
  Trash2,
} from 'lucide-react'
import type { Session } from '../studio'
import { openSource } from '../lib/data'
import { clamp, download, modes, type Dataset } from '../lib/model'
import { activePlaneF64, seededRng } from '../lib/v2-assays'
import { DemoInputBadge, MetricGrid } from './V2AssayChrome'

/** Minimum downsampling ceiling (>= 1024 px on long axis) for manuscript duplication tile scans. */
export const MANUSCRIPT_DUPLICATION_MAX_DIM = 1024
const MAX_FULL_RES_SPLICE_PIXELS = 25_000_000

/**
 * Extract full-resolution Rec.709 luminance (`0.2126 R + 0.7152 G + 0.0722 B`) for RGB / brightfield
 * panels, or full-resolution active channel intensities for single-channel / fluorescence panels.
 */
export function extractPanelLuminanceF64(d: Dataset, z: number, ch: number): Float64Array {
  const slice = d.planes[clamp(z, 0, Math.max(0, d.planes.length - 1))] ?? d.planes[0]!
  if ((d.rgb || d.mode === modes[3]) && slice.length >= 3) {
    const r = slice[0]!
    const g = slice[1]!
    const b = slice[2]!
    const n = d.width * d.height
    const out = new Float64Array(n)
    for (let i = 0; i < n; i++) {
      out[i] = 0.2126 * r[i]! + 0.7152 * g[i]! + 0.0722 * b[i]!
    }
    return out
  }
  return activePlaneF64(d, z, ch)
}

/**
 * Downsample a 2D `Float64Array` image with an exact fractional area-averaging box filter
 * whenever `max(srcW, srcH) > maxDim`. Never decimates panels already `<= maxDim`.
 */
export function downsampleBoxFilter2dF64(
  src: Float64Array,
  srcW: number,
  srcH: number,
  maxDim = MANUSCRIPT_DUPLICATION_MAX_DIM,
): {
  pixels: Float64Array
  width: number
  height: number
  scaleX: number
  scaleY: number
  downsampled: boolean
} {
  const longAxis = Math.max(srcW, srcH)
  if (longAxis <= maxDim || maxDim <= 0) {
    return {
      pixels: src,
      width: srcW,
      height: srcH,
      scaleX: 1,
      scaleY: 1,
      downsampled: false,
    }
  }
  const scale = maxDim / longAxis
  const dstW = Math.max(32, Math.round(srcW * scale))
  const dstH = Math.max(32, Math.round(srcH * scale))
  if (dstW >= srcW && dstH >= srcH) {
    return {
      pixels: src,
      width: srcW,
      height: srcH,
      scaleX: 1,
      scaleY: 1,
      downsampled: false,
    }
  }
  const scaleX = srcW / dstW
  const scaleY = srcH / dstH
  const dst = new Float64Array(dstW * dstH)

  for (let dy = 0; dy < dstH; dy++) {
    const y0 = dy * scaleY
    const y1 = Math.min(srcH, (dy + 1) * scaleY)
    const syStart = Math.floor(y0)
    const syEnd = Math.min(srcH - 1, Math.max(syStart, Math.ceil(y1) - 1))
    for (let dx = 0; dx < dstW; dx++) {
      const x0 = dx * scaleX
      const x1 = Math.min(srcW, (dx + 1) * scaleX)
      const sxStart = Math.floor(x0)
      const sxEnd = Math.min(srcW - 1, Math.max(sxStart, Math.ceil(x1) - 1))

      let sum = 0
      let weightSum = 0
      for (let sy = syStart; sy <= syEnd; sy++) {
        const wy = Math.min(y1, sy + 1) - Math.max(y0, sy)
        if (wy <= 0) continue
        const rowOff = sy * srcW
        for (let sx = sxStart; sx <= sxEnd; sx++) {
          const wx = Math.min(x1, sx + 1) - Math.max(x0, sx)
          if (wx <= 0) continue
          const w = wx * wy
          sum += src[rowOff + sx]! * w
          weightSum += w
        }
      }
      dst[dy * dstW + dx] = weightSum > 0 ? sum / weightSum : 0
    }
  }

  return {
    pixels: dst,
    width: dstW,
    height: dstH,
    scaleX,
    scaleY,
    downsampled: true,
  }
}

/** Scale a bounding box from box-filtered scan coordinates back to native full-resolution coordinates. */
export function scaleBBoxToNative(
  bbox: BBox2D,
  scaleX: number,
  scaleY: number,
  nativeW: number,
  nativeH: number,
): BBox2D {
  if (scaleX === 1 && scaleY === 1) return bbox
  const x = clamp(Math.round(bbox.x * scaleX), 0, Math.max(0, nativeW - 1))
  const y = clamp(Math.round(bbox.y * scaleY), 0, Math.max(0, nativeH - 1))
  const x2 = clamp(Math.round((bbox.x + bbox.width) * scaleX), x + 1, Math.max(x + 1, nativeW))
  const y2 = clamp(Math.round((bbox.y + bbox.height) * scaleY), y + 1, Math.max(y + 1, nativeH))
  return {
    x,
    y,
    width: Math.max(1, x2 - x),
    height: Math.max(1, y2 - y),
  }
}

interface QueuedPanel {
  panel_id: string
  folder_group: string
  width: number
  height: number
  pixels: Float64Array
  isDemo?: boolean
}

function transformBadge(t: DihedralTransform): string {
  const map: Record<DihedralTransform, string> = {
    identity: 'Exact',
    rot90: 'Rot90',
    rot180: 'Rot180',
    rot270: 'Rot270',
    flip_h: 'FlipH',
    flip_v: 'FlipV',
    flip_h_rot90: 'FlipH+Rot90',
    flip_v_rot90: 'FlipV+Rot90',
  }
  return map[t] ?? t
}

function matchKindBadge(kind: ManuscriptMatch['kind']): string {
  if (kind === 'intra_panel_clone') return 'Clone'
  if (kind === 'partial_crop_overlap') return 'PartialCrop'
  if (kind === 'transformed_duplicate') return 'Transformed'
  return 'Duplicate'
}

function PanelThumb({
  panel,
  bbox,
  seam,
  label,
}: {
  panel: QueuedPanel
  bbox?: BBox2D
  seam?: SpliceSeamFinding
  label: string
}) {
  const ref = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    const canvas = ref.current
    if (!canvas) return
    const w = panel.width
    const h = panel.height
    canvas.width = w
    canvas.height = h
    const ctx = canvas.getContext('2d')
    if (!ctx) return
    let lo = Infinity
    let hi = -Infinity
    for (let i = 0; i < panel.pixels.length; i++) {
      const v = panel.pixels[i]!
      if (Number.isFinite(v)) {
        if (v < lo) lo = v
        if (v > hi) hi = v
      }
    }
    const span = Math.max(1e-6, hi - lo)
    const img = ctx.createImageData(w, h)
    for (let i = 0; i < w * h; i++) {
      const g = clamp(Math.round(((panel.pixels[i]! - lo) / span) * 255), 0, 255)
      img.data[i * 4] = g
      img.data[i * 4 + 1] = g
      img.data[i * 4 + 2] = g
      img.data[i * 4 + 3] = 255
    }
    ctx.putImageData(img, 0, 0)
    if (bbox) {
      ctx.strokeStyle = '#ef4444'
      ctx.lineWidth = Math.max(2, Math.round(Math.min(w, h) * 0.025))
      ctx.strokeRect(bbox.x, bbox.y, bbox.width, bbox.height)
    }
    if (seam) {
      ctx.strokeStyle = '#f59e0b'
      ctx.lineWidth = Math.max(2, Math.round(Math.min(w, h) * 0.025))
      ctx.setLineDash([4, 3])
      ctx.beginPath()
      if (seam.orientation === 'vertical') {
        ctx.moveTo(seam.coordinate, 0)
        ctx.lineTo(seam.coordinate, h)
      } else {
        ctx.moveTo(0, seam.coordinate)
        ctx.lineTo(w, seam.coordinate)
      }
      ctx.stroke()
      ctx.setLineDash([])
    }
  }, [panel, bbox, seam])

  return (
    <div className="scanner-thumb">
      <canvas ref={ref} aria-label={label} />
      <small className="mono truncate" title={label}>
        {label}
      </small>
    </div>
  )
}

/** Build a deterministic multi-panel test set with a real Rot90 duplicate + vertical blot splice seam. */
async function buildIntegrityDemoPanels(): Promise<QueuedPanel[]> {
  const w = 96
  const h = 96
  const rng = seededRng(90421)
  const makeTexturedMicrograph = (seedOffset: number) => {
    const r = seededRng(90421 + seedOffset)
    const buf = new Float64Array(w * h)
    // Multi-frequency cellular texture blobs so perceptual hash & NCC match unmistakably
    const blobs: Array<[number, number, number, number]> = []
    for (let k = 0; k < 28; k++) {
      blobs.push([8 + r() * (w - 16), 8 + r() * (h - 16), 3 + r() * 7, 45 + r() * 165])
    }
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        let val = 24 + (r() - 0.5) * 6
        for (const [bx, by, br, amp] of blobs) {
          const d2 = (x - bx) ** 2 + (y - by) ** 2
          if (d2 < br * br * 4) val += amp * Math.exp(-d2 / (2 * br * br))
        }
        buf[y * w + x] = clamp(val, 0, 255)
      }
    }
    return buf
  }

  const fig1a = makeTexturedMicrograph(1)
  // Real Rot90 dihedral transform of Fig1A via Rust WASM!
  const rot = await applyDihedralTransformWasm(fig1a, w, h, 'rot90')

  // Synthetic Western blot with a crisp vertical splice seam at x = 48 (background floor jump + lane step)
  const blot = new Float64Array(w * h)
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const rightSide = x >= 48
      const bg = rightSide ? 236 : 196
      const noise = (rng() - 0.5) * (rightSide ? 1.5 : 8.0)
      const bandY = rightSide ? 56 : 42
      const band =
        (x % 22 > 5 && x % 22 < 17 ? Math.exp(-((y - bandY) ** 2) / 28) * 120 : 0)
      blot[y * w + x] = clamp(bg - band + noise, 0, 255)
    }
  }

  return [
    { panel_id: 'Fig1A_Control', folder_group: 'Figure_1', width: w, height: h, pixels: fig1a, isDemo: true },
    {
      panel_id: 'Fig3B_Treated',
      folder_group: 'Figure_3',
      width: rot.width,
      height: rot.height,
      pixels: rot.pixels,
      isDemo: true,
    },
    {
      panel_id: 'Fig2C_Blot_Splice',
      folder_group: 'Figure_2',
      width: w,
      height: h,
      pixels: blot,
      isDemo: true,
    },
  ]
}

export function ManuscriptScannerPanel({ v }: { v: Session }) {
  const { d, s, ch, u } = v
  const [panels, setPanels] = useState<QueuedPanel[]>([])
  const [report, setReport] = useState<ManuscriptScanReport | null>(null)
  const [extraSeams, setExtraSeams] = useState<SpliceSeamFinding[]>([])
  const [busy, setBusy] = useState(false)
  const [dragOver, setDragOver] = useState(false)
  const [error, setError] = useState('')

  function addActiveCanvasPanel() {
    const pixels = extractPanelLuminanceF64(d, s.z, ch)
    const w = d.width
    const h = d.height
    const baseName = d.name.replace(/\.[^.]+$/, '')
    const id = `${baseName}_P${panels.length + 1}`
    setPanels((prev) => [
      ...prev,
      { panel_id: id, folder_group: 'Active_Session', width: w, height: h, pixels },
    ])
    u.notify(`Added ${id} (${w}×${h}) to local integrity queue`)
  }

  async function ingestFiles(fileList: FileList | File[]) {
    setError('')
    setBusy(true)
    try {
      const files = Array.from(fileList)
      const added: QueuedPanel[] = []
      for (const file of files) {
        const ds = await openSource(file)
        const pixels = extractPanelLuminanceF64(ds, 0, 0)
        added.push({
          panel_id: file.name,
          folder_group: 'Uploaded',
          width: ds.width,
          height: ds.height,
          pixels,
        })
      }
      setPanels((prev) => [...prev, ...added])
      u.notify(`Queued ${added.length} local panel(s) for integrity scan`)
    } catch (err) {
      setError('Failed to decode panel: ' + (err instanceof Error ? err.message : String(err)))
    } finally {
      setBusy(false)
    }
  }

  async function runScan(targetPanels = panels) {
    if (targetPanels.length === 0) {
      setError('Add 2+ figure panels (or load the demo integrity set) to scan.')
      return
    }
    setError('')
    setBusy(true)
    try {
      const scaleByPanel = new Map<
        string,
        { scaleX: number; scaleY: number; nativeW: number; nativeH: number }
      >()
      const scanInputs = targetPanels.map((p) => {
        const ds = downsampleBoxFilter2dF64(
          p.pixels,
          p.width,
          p.height,
          MANUSCRIPT_DUPLICATION_MAX_DIM,
        )
        scaleByPanel.set(p.panel_id, {
          scaleX: ds.scaleX,
          scaleY: ds.scaleY,
          nativeW: p.width,
          nativeH: p.height,
        })
        return {
          panel_id: p.panel_id,
          folder_group: p.folder_group,
          width: ds.width,
          height: ds.height,
          pixels: ds.pixels,
          // Blot splice seams are audited separately on full-resolution Rec.709 luminance below.
          check_splice_seams: false,
        }
      })

      // Pass NO JS overrides so hardened Rust `ManuscriptScanParams::default()`
      // (`tile_sizes: [24, 32, 48]`, `min_ncc: 0.92`) governs duplication matching.
      const rawRep = await scanManuscriptPanelsWasm(scanInputs)

      const scaledMatches: ManuscriptMatch[] = rawRep.matches.map((m) => {
        const srcScale = scaleByPanel.get(m.source_panel_id)
        const dstScale = scaleByPanel.get(m.target_panel_id)
        return {
          ...m,
          source_bbox: srcScale
            ? scaleBBoxToNative(
                m.source_bbox,
                srcScale.scaleX,
                srcScale.scaleY,
                srcScale.nativeW,
                srcScale.nativeH,
              )
            : m.source_bbox,
          target_bbox: dstScale
            ? scaleBBoxToNative(
                m.target_bbox,
                dstScale.scaleX,
                dstScale.scaleY,
                dstScale.nativeW,
                dstScale.nativeH,
              )
            : m.target_bbox,
        }
      })

      // Run blot-splice seam detection on full-resolution Rec.709 luminance for every panel.
      const fullResSeams: SpliceSeamFinding[] = []
      for (const p of targetPanels) {
        let seamInput = p.pixels
        let seamW = p.width
        let seamH = p.height
        let seamScaleX = 1
        let seamScaleY = 1
        if (p.width * p.height > MAX_FULL_RES_SPLICE_PIXELS) {
          const capDim = Math.floor(
            Math.max(p.width, p.height) *
              Math.sqrt(MAX_FULL_RES_SPLICE_PIXELS / (p.width * p.height)),
          )
          const capped = downsampleBoxFilter2dF64(p.pixels, p.width, p.height, capDim)
          seamInput = capped.pixels
          seamW = capped.width
          seamH = capped.height
          seamScaleX = capped.scaleX
          seamScaleY = capped.scaleY
        }
        const seams = await detectBlotSpliceSeamsWasm(seamInput, seamW, seamH, p.panel_id)
        for (const sm of seams) {
          const scaledCoord =
            sm.orientation === 'vertical'
              ? clamp(Math.round(sm.coordinate * seamScaleX), 0, Math.max(0, p.width - 1))
              : clamp(Math.round(sm.coordinate * seamScaleY), 0, Math.max(0, p.height - 1))
          const exists = fullResSeams.some(
            (e) =>
              e.panel_id === sm.panel_id &&
              e.orientation === sm.orientation &&
              Math.abs(e.coordinate - scaledCoord) <= 3,
          )
          if (!exists) {
            fullResSeams.push({ ...sm, coordinate: scaledCoord })
          }
        }
      }

      const rep: ManuscriptScanReport = {
        ...rawRep,
        matches: scaledMatches,
        splice_seams: fullResSeams,
        summary: {
          ...rawRep.summary,
          total_splice_seams: fullResSeams.length,
          clean: scaledMatches.length === 0 && fullResSeams.length === 0,
        },
      }
      setReport(rep)
      setExtraSeams([])
      const totalFlags = rep.matches.length + fullResSeams.length
      u.notify(
        totalFlags > 0
          ? `Integrity scan flagged ${rep.matches.length} duplication(s) & ${fullResSeams.length} splice seam(s)`
          : 'Integrity scan clean · 0 duplications or splice seams detected',
      )
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
    } finally {
      setBusy(false)
    }
  }

  async function loadDemoAndScan() {
    setBusy(true)
    setError('')
    try {
      const demo = await buildIntegrityDemoPanels()
      setPanels(demo)
      await runScan(demo)
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
      setBusy(false)
    }
  }

  function onQueueDrop(e: DragEvent<HTMLDivElement>) {
    e.preventDefault()
    e.stopPropagation()
    setDragOver(false)
    if (e.dataTransfer.files?.length) {
      void ingestFiles(e.dataTransfer.files)
    }
  }

  const allSeams = [...(report?.splice_seams ?? []), ...extraSeams]
  const hasDemo = panels.some((p) => p.isDemo)
  const panelById = new Map(panels.map((p) => [p.panel_id, p]))

  return (
    <div className="stack" data-testid="manuscript-scanner-panel">
      <div className="row">
        <span className="tag green" data-testid="local-privacy-badge">
          <LockKeyhole size={11} /> 100% Local · Zero Cloud Upload
        </span>
      </div>

      <div
        className={'scanner-dropzone ' + (dragOver ? 'active' : '')}
        onDragOver={(e) => {
          e.preventDefault()
          e.stopPropagation()
          setDragOver(true)
        }}
        onDragLeave={() => setDragOver(false)}
        onDrop={onQueueDrop}
      >
        <small>Drop multiple figure panels here or add below</small>
        <div className="row" style={{ marginTop: 6 }}>
          <button
            type="button"
            className="secondary grow"
            onClick={() => {
              const inp = document.createElement('input')
              inp.type = 'file'
              inp.multiple = true
              inp.accept = '.tif,.tiff,.png,.jpg,.jpeg,.bmp'
              inp.onchange = () => {
                if (inp.files?.length) void ingestFiles(inp.files)
              }
              inp.click()
            }}
          >
            <FilePlus2 size={13} /> Add Panels
          </button>
          <button type="button" className="secondary" onClick={addActiveCanvasPanel}>
            + Active
          </button>
        </div>
      </div>

      <div className="row">
        <button
          type="button"
          className="primary grow"
          disabled={busy || panels.length === 0}
          onClick={() => void runScan()}
        >
          <Play size={13} /> {busy ? 'Scanning WASM…' : `Scan ${panels.length} Panel(s)`}
        </button>
        <button
          type="button"
          className="secondary"
          disabled={busy}
          onClick={() => void loadDemoAndScan()}
          title="Load deterministic 3-panel test set (Rot90 duplicate + blot splice seam) and scan"
        >
          Demo Audit Set
        </button>
      </div>

      {hasDemo && (
        <DemoInputBadge label="Synthetic Rot90 clone + vertical blot-splice panel set (drop real panels above)" />
      )}

      {panels.length > 0 && (
        <div className="scanner-queue">
          <div className="row">
            <small className="mono">Queue ({panels.length} panels)</small>
            <button
              type="button"
              className="secondary"
              onClick={() => {
                setPanels([])
                setReport(null)
                setExtraSeams([])
              }}
            >
              <Trash2 size={11} /> Clear
            </button>
          </div>
          <div className="queue-chips">
            {panels.map((p) => (
              <span key={p.panel_id} className="tag mono">
                {p.panel_id} ({p.width}×{p.height})
              </span>
            ))}
          </div>
        </div>
      )}

      {error && <small className="danger">{error}</small>}

      {report && (
        <>
          <div className="row">
            <span
              className={
                'tag ' +
                (report.summary.clean && allSeams.length === 0 ? 'green' : 'danger')
              }
              data-testid="manuscript-verdict"
            >
              {report.summary.clean && allSeams.length === 0 ? (
                <>
                  <CheckCircle2 size={12} /> Clean · No Findings
                </>
              ) : (
                <>
                  <ShieldAlert size={12} /> Flagged · {report.matches.length} Match(es), {allSeams.length} Seam(s)
                </>
              )}
            </span>
          </div>

          <MetricGrid
            items={[
              ['Panels', String(report.summary.panel_count)],
              ['Tiles Indexed', String(report.summary.total_tiles_indexed)],
              ['Matches', String(report.matches.length)],
              ['Splice Seams', String(allSeams.length)],
            ]}
          />

          {report.matches.slice(0, 6).map((m, idx) => {
            const srcP = panelById.get(m.source_panel_id)
            const dstP = panelById.get(m.target_panel_id)
            return (
              <div key={idx} className="card stack" data-testid="manuscript-match-card">
                <div className="row">
                  <span className="tag danger">{transformBadge(m.transform)}</span>
                  <span className="tag amber">{matchKindBadge(m.kind)}</span>
                  <small className="mono">NCC {m.ncc.toFixed(3)}</small>
                </div>
                <small className="mono">
                  {m.source_panel_id} ↔ {m.target_panel_id} · conf {(m.confidence * 100).toFixed(0)}%
                </small>
                {srcP && dstP && (
                  <div className="scanner-pair">
                    <PanelThumb panel={srcP} bbox={m.source_bbox} label={m.source_panel_id} />
                    <PanelThumb panel={dstP} bbox={m.target_bbox} label={m.target_panel_id} />
                  </div>
                )}
              </div>
            )
          })}

          {allSeams.slice(0, 4).map((sm, idx) => {
            const p = panelById.get(sm.panel_id)
            return (
              <div key={idx} className="card stack" data-testid="manuscript-seam-card">
                <div className="row">
                  <span className="tag amber">
                    <AlertTriangle size={11} /> {sm.orientation} splice @ {sm.coordinate}px
                  </span>
                  <small className="mono">Z {sm.z_score.toFixed(1)}</small>
                </div>
                <small className="mono">
                  {sm.panel_id} · BG step {sm.bg_step_sigma.toFixed(1)}σ · coherence {(sm.coherence * 100).toFixed(0)}%
                </small>
                {p && <PanelThumb panel={p} seam={sm} label={`${sm.panel_id} (${sm.orientation} seam)`} />}
              </div>
            )
          })}

          <button
            type="button"
            className="secondary"
            onClick={() => {
              download(
                'pixelogy-manuscript-integrity-report.json',
                JSON.stringify({ ...report, extra_splice_seams: extraSeams }, null, 2),
              )
              u.notify('Exported local Manuscript Integrity JSON report')
            }}
          >
            <Download size={13} /> Export Integrity Report JSON
          </button>
        </>
      )}
    </div>
  )
}
