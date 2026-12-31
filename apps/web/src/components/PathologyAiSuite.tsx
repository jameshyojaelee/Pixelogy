import { useEffect, useMemo, useRef, useState } from 'react'
import {
  clusterPatchEmbeddingsWasm,
  computeEmbeddingPcaRgbWasm,
  computeTumorMarginBandsWasm,
  decodeBytesWasm,
  extractCellFeaturesWasm,
  extractPatchEmbeddingsWasm,
  findSimilarTissueWasm,
  rasterizePolygonMaskWasm,
  registerSerialSlidesWasm,
  trainValidateCellPhenotyperWasm,
  transferPolygonsWasm,
  warpPlaneToFixedWasm,
  type CellPhenotyperReport,
  type EmbeddingPcaMap,
  type LabeledCellPoint,
  type PatchEmbeddingGrid,
  type RegistrationTransform,
  type SimilarTissueResult,
  type TissueClusterResult,
  type TransferredPolygon,
  type TumorMarginBandsReport,
} from '@pixelogy/data'
import { Download, Layers, Play, Search, SplitSquareHorizontal, Target, Upload } from 'lucide-react'
import type { Session } from '../studio'
import { download, effectivePixelSize, type Roi } from '../lib/model'
import { activeRgb255, rasterizeRoiMask } from '../lib/v2-assays'
import { DemoInputBadge, MetricGrid, RuoBanner } from './V2AssayChrome'

const fmt = (v: number | null | undefined, d = 2) =>
  v != null && Number.isFinite(v) ? v.toFixed(d) : 'N/A'

function resolveSegmentedCellCentroids(
  v: Session,
): Array<{ cell_id: number; centroid_x_px: number; centroid_y_px: number }> {
  if (v.wasmSnap?.cellTable && v.wasmSnap.cellTable.length > 0) {
    return v.wasmSnap.cellTable
  }
  const labels = v.wasmSnap?.histology?.nucleiLabels ?? v.wasmSnap?.segmentation?.nucleiLabels
  const w = v.d.width
  const h = v.d.height
  if (!labels || labels.length !== w * h) return []
  const acc = new Map<number, { sx: number; sy: number; n: number }>()
  for (let i = 0; i < labels.length; i++) {
    const id = labels[i]!
    if (id === 0) continue
    const x = i % w
    const y = (i - x) / w
    const cur = acc.get(id)
    if (cur) {
      cur.sx += x
      cur.sy += y
      cur.n += 1
    } else {
      acc.set(id, { sx: x, sy: y, n: 1 })
    }
  }
  return Array.from(acc.entries())
    .sort(([a], [b]) => a - b)
    .map(([id, c]) => ({
      cell_id: id,
      centroid_x_px: c.sx / c.n,
      centroid_y_px: c.sy / c.n,
    }))
}

function activeChannelsF64(v: Session): {
  planes: Float64Array[]
  width: number
  height: number
  isBrightfield: boolean
} {
  const { d, s } = v
  const z = Math.min(Math.max(0, s.z), Math.max(0, d.planes.length - 1))
  const raw = d.planes[z] ?? d.planes[0] ?? []
  const n = d.width * d.height
  if (raw.length === 0) {
    const rgb = activeRgb255(d, z)
    return {
      planes: [Float64Array.from(rgb.r), Float64Array.from(rgb.g), Float64Array.from(rgb.b)],
      width: d.width,
      height: d.height,
      isBrightfield: true,
    }
  }
  const planes = raw.map((p) => {
    const out = new Float64Array(n)
    const len = Math.min(n, p.length)
    for (let i = 0; i < len; i++) out[i] = Number(p[i] ?? 0)
    return out
  })
  const isBrightfield =
    planes.length === 3 && (d.mode === 'Histology & Pathology' || d.ceiling <= 255)
  return { planes, width: d.width, height: d.height, isBrightfield }
}

function roiToPolygon(roi: Roi): Array<[number, number]> {
  if (roi.points && roi.points.length >= 3) {
    return roi.points.map(([x, y]) => [x, y])
  }
  return [
    [roi.x, roi.y],
    [roi.x + roi.w, roi.y],
    [roi.x + roi.w, roi.y + roi.h],
    [roi.x, roi.y + roi.h],
  ]
}

// ===========================================================================
// 1. Tissue Embeddings, 1-Click Morphology Search & Cluster Explorer
// ===========================================================================

export function SimilarTissuePanel({ v }: { v: Session }) {
  const { d, s } = v
  const [patchSize, setPatchSize] = useState(16)
  const [viewMode, setViewMode] = useState<'similarity' | 'pca' | 'clusters'>('similarity')
  const [kClusters, setKClusters] = useState(4)
  const [queryPt, setQueryPt] = useState<[number, number]>(() => [
    Math.round(d.width * 0.5),
    Math.round(d.height * 0.5),
  ])
  const [grid, setGrid] = useState<PatchEmbeddingGrid | null>(null)
  const [gridKey, setGridKey] = useState('')
  const [sim, setSim] = useState<SimilarTissueResult | null>(null)
  const [pca, setPca] = useState<EmbeddingPcaMap | null>(null)
  const [clusters, setClusters] = useState<TissueClusterResult | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const reqRef = useRef(0)

  const cacheKey = `${d.name}:${d.width}x${d.height}:z${s.z}:t${s.t}:c${v.ch}:p${patchSize}`

  useEffect(() => {
    reqRef.current++
    setGrid(null)
    setGridKey('')
    setSim(null)
    setPca(null)
    setClusters(null)
    setError('')
    setBusy(false)
    setQueryPt([Math.round(d.width * 0.5), Math.round(d.height * 0.5)])
  }, [d, s.z, s.t, v.ch])

  async function runSearch(point: [number, number] = queryPt) {
    const ticket = ++reqRef.current
    setError('')
    setBusy(true)
    try {
      const { planes, width, height, isBrightfield } = activeChannelsF64(v)
      const g =
        grid &&
        gridKey === cacheKey &&
        grid.patch_size === patchSize &&
        grid.image_width === width &&
        grid.image_height === height
          ? grid
          : await extractPatchEmbeddingsWasm(planes, width, height, patchSize, isBrightfield)
      if (reqRef.current !== ticket) return
      setGrid(g)
      setGridKey(cacheKey)
      const [simRes, pcaRes] = await Promise.all([
        findSimilarTissueWasm(g, [point], [], 24),
        computeEmbeddingPcaRgbWasm(g, 42),
      ])
      if (reqRef.current !== ticket) return
      setSim(simRes)
      setPca(pcaRes)
      if (g.tissue_patch_count >= kClusters) {
        const clRes = await clusterPatchEmbeddingsWasm(g, kClusters, 42)
        if (reqRef.current !== ticket) return
        setClusters(clRes)
      } else {
        setClusters(null)
      }
    } catch (err) {
      if (reqRef.current === ticket) {
        setError(err instanceof Error ? err.message : String(err))
      }
    } finally {
      if (reqRef.current === ticket) {
        setBusy(false)
      }
    }
  }

  useEffect(() => {
    const cv = canvasRef.current
    if (!cv || !grid) return
    const cw = grid.grid_cols
    const ch = grid.grid_rows
    cv.width = cw
    cv.height = ch
    const ctx = cv.getContext('2d')
    if (!ctx) return
    const img = ctx.createImageData(cw, ch)
    const palette: Array<[number, number, number]> = [
      [230, 159, 0],
      [86, 180, 233],
      [0, 158, 115],
      [240, 228, 66],
      [0, 114, 178],
      [213, 94, 0],
      [204, 121, 167],
      [148, 163, 184],
    ]
    for (let i = 0; i < cw * ch; i++) {
      let r = 15,
        g = 23,
        b = 42
      if (viewMode === 'similarity' && sim) {
        const score = sim.heatmap[i] ?? 0
        // Viridis/Amber thermal ramp
        r = Math.round(25 + 230 * Math.pow(score, 0.75))
        g = Math.round(20 + 195 * Math.pow(score, 1.2))
        b = Math.round(45 + 140 * Math.sin(score * Math.PI) * 0.5)
      } else if (viewMode === 'pca' && pca) {
        r = pca.rgb_bytes[i * 3] ?? 0
        g = pca.rgb_bytes[i * 3 + 1] ?? 0
        b = pca.rgb_bytes[i * 3 + 2] ?? 0
      } else if (viewMode === 'clusters' && clusters) {
        const lbl = clusters.labels[i] ?? -1
        if (lbl >= 0) {
          const [pr, pg, pb] = palette[lbl % palette.length]!
          r = pr
          g = pg
          b = pb
        }
      }
      img.data[i * 4] = r
      img.data[i * 4 + 1] = g
      img.data[i * 4 + 2] = b
      img.data[i * 4 + 3] = 255
    }
    ctx.putImageData(img, 0, 0)
  }, [grid, sim, pca, clusters, viewMode])

  return (
    <div className="stack" data-testid="similar-tissue-panel">
      <RuoBanner />
      <small>
        Click anywhere on the map below (or use your active ROI center) to highlight matching morphology across
        brightfield H&amp;E/IHC or multiplex IF channels.
      </small>
      <div className="row">
        <label className="grow">
          Patch px
          <select
            value={patchSize}
            onChange={(e) => {
              setPatchSize(Number(e.target.value))
              setGrid(null)
            }}
          >
            {[8, 16, 32, 64].map((p) => (
              <option key={p} value={p}>
                {p} px
              </option>
            ))}
          </select>
        </label>
        <label className="grow">
          Clusters (k)
          <input
            type="number"
            min={2}
            max={12}
            value={kClusters}
            onChange={(e) => setKClusters(Math.max(2, Math.min(12, Number(e.target.value) || 3)))}
          />
        </label>
      </div>
      <div className="row">
        <button
          type="button"
          className="secondary"
          disabled={s.rois.length === 0}
          onClick={() => {
            const r = s.rois[v.selected] ?? s.rois[0]
            if (!r) return
            const pt: [number, number] = [Math.round(r.x + r.w / 2), Math.round(r.y + r.h / 2)]
            setQueryPt(pt)
            void runSearch(pt)
          }}
        >
          <Target size={12} /> Use ROI Center
        </button>
        <button type="button" className="primary grow" disabled={busy} onClick={() => void runSearch()}>
          <Search size={13} /> {busy ? 'Embedding…' : 'Find Similar Tissue'}
        </button>
      </div>
      {error && <small className="danger">{error}</small>}
      {grid && (
        <>
          <div className="segment" aria-label="Embedding map mode">
            {(
              [
                ['similarity', 'Similarity'],
                ['pca', 'PCA RGB'],
                ['clusters', 'Clusters'],
              ] as const
            ).map(([id, lbl]) => (
              <button
                key={id}
                type="button"
                className={viewMode === id ? 'active' : ''}
                onClick={() => setViewMode(id)}
              >
                {lbl}
              </button>
            ))}
          </div>
          <canvas
            ref={canvasRef}
            style={{
              width: '100%',
              aspectRatio: `${d.width} / ${d.height}`,
              imageRendering: 'pixelated',
              borderRadius: 6,
              border: '1px solid var(--rim)',
              cursor: 'crosshair',
            }}
            title="Click a tissue region to search similar morphology"
            onClick={(e) => {
              const rect = e.currentTarget.getBoundingClientRect()
              const fx = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width))
              const fy = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height))
              const pt: [number, number] = [Math.round(fx * d.width), Math.round(fy * d.height)]
              setQueryPt(pt)
              void runSearch(pt)
            }}
          />
          <MetricGrid
            items={[
              ['Tissue Patches', `${grid.tissue_patch_count} / ${grid.patches.length}`],
              ['Query (px)', `${queryPt[0]}, ${queryPt[1]}`],
              ['Mean Sim', fmt(sim?.mean_tissue_similarity, 3)],
              ['PC1 Var', pca ? `${(pca.explained_variance_ratio[0] * 100).toFixed(1)}%` : 'N/A'],
            ]}
          />
        </>
      )}
    </div>
  )
}

// ===========================================================================
// 2. Tumor-Margin Signed Distance Bands (Interior & Exterior cells/mm^2)
// ===========================================================================

export function TumorMarginBandsPanel({ v }: { v: Session }) {
  const { d, s } = v
  const [edgesText, setEdgesText] = useState('-100, -50, 0, 50, 150, 300')
  const [report, setReport] = useState<TumorMarginBandsReport | null>(null)
  const [usedTissueMask, setUsedTissueMask] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const reqRef = useRef(0)

  const umPerPx = useMemo(() => {
    const eff = effectivePixelSize(d, s)
    return typeof eff === 'number' && Number.isFinite(eff) && eff > 0 ? eff : null
  }, [d, s])

  const activeRoi = useMemo(() => {
    const sel = s.rois[v.selected]
    if (sel && sel.kind !== 'Line') return sel
    return s.rois.find((r) => r.kind !== 'Line')
  }, [s.rois, v.selected])

  useEffect(() => {
    reqRef.current++
    setReport(null)
    setUsedTissueMask(false)
    setError('')
    setBusy(false)
  }, [d, s.z, s.t, v.ch])

  async function run() {
    const ticket = ++reqRef.current
    setError('')
    setBusy(true)
    try {
      const edges = edgesText
        .split(',')
        .map((x) => Number(x.trim()))
        .filter((x) => Number.isFinite(x))
      if (edges.length < 2) throw new Error('Enter at least 2 comma-separated increasing distance edges.')
      if (!activeRoi) {
        throw new Error(
          'Draw or select a closed region ROI first. No silent fallback tumor box is invented.',
        )
      }
      const poly = roiToPolygon(activeRoi)
      const mask = await rasterizePolygonMaskWasm(poly, d.width, d.height)
      if (reqRef.current !== ticket) return
      const segCells = resolveSegmentedCellCentroids(v)
      // Never auto-label Nuclear-High/Stromal from an unverified N/C heuristic.
      const cells: LabeledCellPoint[] = segCells.map((c) => ({
        x_px: c.centroid_x_px,
        y_px: c.centroid_y_px,
        phenotype: 'Segmented Cell (untyped)',
      }))
      const histMask = v.wasmSnap?.histology?.tissueMask
      const tissueMask =
        histMask && histMask.length === d.width * d.height ? histMask : null
      const rep = await computeTumorMarginBandsWasm(
        mask,
        d.width,
        d.height,
        umPerPx,
        edges,
        cells,
        tissueMask,
      )
      if (reqRef.current !== ticket) return
      setUsedTissueMask(tissueMask !== null)
      setReport(rep)
    } catch (err) {
      if (reqRef.current === ticket) {
        setError(err instanceof Error ? err.message : String(err))
      }
    } finally {
      if (reqRef.current === ticket) {
        setBusy(false)
      }
    }
  }

  return (
    <div className="stack" data-testid="tumor-margin-bands-panel">
      <RuoBanner notice={report?.ruo_notice} />
      <small>
        Quantifies concentric signed distance bands inside (negative) and outside (positive) your selected ROI
        border. {umPerPx ? `Calibrated at ${umPerPx.toFixed(4)} um/px.` : 'Uncalibrated: reporting px bands only.'}{' '}
        {activeRoi
          ? `Active ROI: ${activeRoi.name || activeRoi.kind}.`
          : 'No closed ROI selected: draw a region ROI on the canvas first.'}{' '}
        {resolveSegmentedCellCentroids(v).length === 0
          ? 'No segmented cells loaded yet: band areas will be computed with 0 cells until you run segmentation.'
          : `${resolveSegmentedCellCentroids(v).length} untyped segmented cells ready.`}
      </small>
      <label className="stack">
        <span>Band edges ({umPerPx ? 'um' : 'px'}, comma-separated)</span>
        <input
          className="mono"
          value={edgesText}
          onChange={(e) => setEdgesText(e.target.value)}
        />
      </label>
      <button type="button" className="primary" disabled={busy || !activeRoi} onClick={() => void run()}>
        <Play size={13} /> {busy ? 'Computing bands…' : 'Compute Margin Distance Bands'}
      </button>
      {error && <small className="danger">{error}</small>}
      {report && (
        <>
          {!usedTissueMask && (
            <small className="amber">
              No tissue mask supplied: band areas and densities use geometric image area (not glass-excluded tissue area).
            </small>
          )}
          <MetricGrid
            items={[
              ['Calibration', report.calibration_status],
              [
                'Region Area',
                report.region_area_mm2 != null
                  ? `${fmt(report.region_area_mm2, 4)} mm2`
                  : `${report.region_area_px} px`,
              ],
              ['Area Basis', usedTissueMask ? 'Tissue mask' : 'Image area (unmasked)'],
              ['Bands', String(report.bands.length)],
            ]}
          />
          <table className="compact-table">
            <thead>
              <tr>
                <th>Band</th>
                <th>Cells</th>
                <th>
                  {report.um_per_px
                    ? usedTissueMask
                      ? 'Cells/mm2 (tissue)'
                      : 'Cells/mm2 (image area)'
                    : 'Area px'}
                </th>
              </tr>
            </thead>
            <tbody>
              {report.bands.map((b) => (
                <tr key={b.band_index}>
                  <td className="mono">{b.label}</td>
                  <td className="mono">{b.total_cells}</td>
                  <td className="mono">
                    {b.cells_per_mm2 != null ? fmt(b.cells_per_mm2, 1) : String(b.area_px)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          <button
            type="button"
            className="secondary"
            onClick={() => {
              const areaBasis = usedTissueMask ? 'tissue_mask' : 'geometric_image_area_unmasked'
              const header =
                'band,compartment,min_dist,max_dist,units,area_basis,area_px,area_mm2,total_cells,cells_per_mm2\n'
              const rows = report.bands
                .map((b) =>
                  [
                    `"${b.label}"`,
                    b.compartment,
                    b.min_distance,
                    b.max_distance,
                    b.units,
                    areaBasis,
                    b.area_px,
                    b.area_mm2 ?? '',
                    b.total_cells,
                    b.cells_per_mm2 ?? '',
                  ].join(','),
                )
                .join('\n')
              download('pixelogy-margin-bands.csv', header + rows)
              v.u.notify('Exported margin distance bands CSV')
            }}
          >
            <Download size={13} /> Export Distance Bands CSV
          </button>
        </>
      )}
    </div>
  )
}

// ===========================================================================
// 3. Cell Phenotyper with Spatial-Gap & Slide-Level Holdout Validation
// ===========================================================================

export function CellPhenotyperPanel({ v }: { v: Session }) {
  const { d, s } = v
  const [holdoutMode, setHoldoutMode] = useState<'spatial_block_gap' | 'leave_slide_out'>(
    'spatial_block_gap',
  )
  const [gapPx, setGapPx] = useState(24)
  const [csvLabels, setCsvLabels] = useState<Map<number, string>>(new Map())
  const [report, setReport] = useState<CellPhenotyperReport | null>(null)
  const [isSyntheticDemo, setIsSyntheticDemo] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const reqRef = useRef(0)

  useEffect(() => {
    reqRef.current++
    setReport(null)
    setIsSyntheticDemo(false)
    setCsvLabels(new Map())
    setError('')
    setBusy(false)
  }, [d, s.z, s.t, v.ch])

  // Derive user-provided ground-truth labels from named area ROIs and/or imported CSV (cell_id,class).
  const userAnnotations = useMemo(() => {
    const segCells = resolveSegmentedCellCentroids(v)
    const labels = new Map<number, string>()
    const namedRois = s.rois.filter((r) => r.kind !== 'Line' && r.name && r.name.trim().length > 0)
    if (namedRois.length > 0 && segCells.length > 0) {
      const masks = namedRois.map((r) => ({
        name: r.name!.trim(),
        mask: rasterizeRoiMask(r, d.width, d.height),
      }))
      for (const c of segCells) {
        const ix = Math.max(0, Math.min(d.width - 1, Math.round(c.centroid_x_px)))
        const iy = Math.max(0, Math.min(d.height - 1, Math.round(c.centroid_y_px)))
        const idx = iy * d.width + ix
        for (const m of masks) {
          if (m.mask[idx] === 1) {
            labels.set(c.cell_id, m.name)
            break
          }
        }
      }
    }
    for (const [id, lbl] of csvLabels) {
      labels.set(id, lbl)
    }
    const classes = new Set(labels.values())
    return { labels, classCount: classes.size, classNames: Array.from(classes) }
  }, [
    v.wasmSnap?.cellTable,
    v.wasmSnap?.histology?.nucleiLabels,
    v.wasmSnap?.segmentation?.nucleiLabels,
    s.rois,
    d.width,
    d.height,
    csvLabels,
  ])

  function importAnnotationCsv(file: File) {
    void file
      .text()
      .then((text) => {
        const next = new Map<number, string>()
        for (const line of text.trim().split(/\r?\n/)) {
          const parts = line.split(/[,\t]/).map((x) => x.trim())
          if (parts.length < 2) continue
          const id = Number(parts[0])
          const cls = parts[1]!
          if (Number.isInteger(id) && id > 0 && cls.length > 0 && cls.toLowerCase() !== 'class') {
            next.set(id, cls)
          }
        }
        if (next.size === 0) {
          setError('CSV must contain rows of "cell_id,class_name" with positive integer cell IDs.')
          return
        }
        setError('')
        setCsvLabels(next)
        v.u.notify(`Loaded ${next.size} cell annotations from ${file.name}`)
      })
      .catch((err) => setError(err instanceof Error ? err.message : String(err)))
  }

  async function runReal() {
    const ticket = ++reqRef.current
    setError('')
    setIsSyntheticDemo(false)
    setBusy(true)
    try {
      const segCells = resolveSegmentedCellCentroids(v)
      if (segCells.length === 0) {
        throw new Error(
          'No segmented cells available on the active image. Run nuclear/cell segmentation first.',
        )
      }
      if (userAnnotations.classCount < 2) {
        throw new Error(
          `Found ${userAnnotations.classCount} user-annotated class(es). Draw at least 2 named ROIs covering cells or import a cell_id,class CSV before training.`,
        )
      }
      const { planes, width, height } = activeChannelsF64(v)
      const seeds = segCells.map((c) => ({
        cell_id: c.cell_id,
        x_px: c.centroid_x_px,
        y_px: c.centroid_y_px,
        label: userAnnotations.labels.get(c.cell_id) ?? null,
      }))
      const samples = await extractCellFeaturesWasm(planes, width, height, seeds, d.name)
      if (reqRef.current !== ticket) return
      const rep = await trainValidateCellPhenotyperWasm(samples, {
        holdout:
          holdoutMode === 'leave_slide_out'
            ? { mode: 'leave_slide_out' }
            : { mode: 'spatial_block_gap', val_fraction: 0.25, gap_px: gapPx },
      })
      if (reqRef.current !== ticket) return
      setReport(rep)
    } catch (err) {
      if (reqRef.current === ticket) {
        setError(err instanceof Error ? err.message : String(err))
      }
    } finally {
      if (reqRef.current === ticket) {
        setBusy(false)
      }
    }
  }

  async function runSyntheticDemo() {
    const ticket = ++reqRef.current
    setError('')
    setBusy(true)
    try {
      const { planes, width, height } = activeChannelsF64(v)
      const seeds = Array.from({ length: 36 }, (_, idx) => {
        const x = ((idx % 6) + 0.5) * (width / 6)
        const y = (Math.floor(idx / 6) + 0.5) * (height / 6)
        const labeled = idx < 24
        return {
          cell_id: idx + 1,
          x_px: x,
          y_px: y,
          label: labeled ? (x < width * 0.5 ? 'Demo_Left' : 'Demo_Right') : null,
        }
      })
      const samples = await extractCellFeaturesWasm(planes, width, height, seeds, `${d.name} (synthetic demo)`)
      if (reqRef.current !== ticket) return
      const rep = await trainValidateCellPhenotyperWasm(samples, {
        holdout:
          holdoutMode === 'leave_slide_out'
            ? { mode: 'leave_slide_out' }
            : { mode: 'spatial_block_gap', val_fraction: 0.25, gap_px: gapPx },
      })
      if (reqRef.current !== ticket) return
      setIsSyntheticDemo(true)
      setReport(rep)
    } catch (err) {
      if (reqRef.current === ticket) {
        setError(err instanceof Error ? err.message : String(err))
      }
    } finally {
      if (reqRef.current === ticket) {
        setBusy(false)
      }
    }
  }

  return (
    <div className="stack" data-testid="cell-phenotyper-panel">
      <RuoBanner notice={report?.ruo_notice} />
      <small>
        Trains a deterministic CPU cell phenotyper on core + ring microenvironment features with spatial-gap
        buffer holdout. Requires real user-provided annotations (&gt;= 2 classes via named ROIs or CSV).
        {' '}Annotated: {userAnnotations.labels.size} cells across {userAnnotations.classCount} class(es).
      </small>
      <div className="row">
        <label className="grow">
          Holdout validation
          <select
            value={holdoutMode}
            onChange={(e) => setHoldoutMode(e.target.value as typeof holdoutMode)}
          >
            <option value="spatial_block_gap">Spatial Block + Gap</option>
            <option value="leave_slide_out">Leave-Slide-Out</option>
          </select>
        </label>
        {holdoutMode === 'spatial_block_gap' && (
          <label style={{ width: 92 }}>
            Gap (px)
            <input
              type="number"
              min={0}
              max={256}
              value={gapPx}
              onChange={(e) => setGapPx(Math.max(0, Number(e.target.value) || 0))}
            />
          </label>
        )}
      </div>
      <div className="row">
        <button
          type="button"
          className="secondary grow"
          onClick={() => {
            const inp = document.createElement('input')
            inp.type = 'file'
            inp.accept = '.csv,.tsv,.txt'
            inp.onchange = () => {
              const f = inp.files?.[0]
              if (f) importAnnotationCsv(f)
            }
            inp.click()
          }}
        >
          <Upload size={12} /> Import Annotations CSV
        </button>
      </div>
      <div className="row">
        <button
          type="button"
          className="primary grow"
          disabled={busy}
          onClick={() => void runReal()}
        >
          <Layers size={13} /> {busy ? 'Training & Validating…' : 'Train & Validate Phenotyper'}
        </button>
        <button
          type="button"
          className="secondary"
          disabled={busy}
          onClick={() => void runSyntheticDemo()}
        >
          Run Synthetic Demo
        </button>
      </div>
      {isSyntheticDemo && (
        <DemoInputBadge label="DEMO (Synthetic): 36-point spatial grid demo, not real cell annotations" />
      )}
      {error && <small className="danger">{error}</small>}
      {report && (
        <>
          <MetricGrid
            items={[
              ['Val Accuracy', `${(report.validation.accuracy * 100).toFixed(1)}%`],
              ['Macro F1', `${(report.validation.macro_f1 * 100).toFixed(1)}%`],
              ['Gap Excluded', String(report.validation.gap_excluded_count)],
              ['Classified', String(report.predictions.length)],
            ]}
          />
          {report.validation.warning && <small className="amber">{report.validation.warning}</small>}
          <table className="compact-table">
            <thead>
              <tr>
                <th>Phenotype</th>
                <th>Total</th>
                <th>Val F1</th>
              </tr>
            </thead>
            <tbody>
              {report.validation.per_class.map((c) => (
                <tr key={c.class_name}>
                  <td>{c.class_name}</td>
                  <td className="mono">{report.class_counts[c.class_name] ?? 0}</td>
                  <td className="mono">{(c.f1 * 100).toFixed(1)}%</td>
                </tr>
              ))}
            </tbody>
          </table>
          <button
            type="button"
            className="secondary"
            onClick={() => {
              download(
                isSyntheticDemo ? 'pixelogy-phenotyper-demo.json' : 'pixelogy-phenotyper-report.json',
                JSON.stringify({ synthetic: isSyntheticDemo, report }, null, 2),
              )
              v.u.notify('Exported Cell Phenotyper report JSON')
            }}
          >
            <Download size={13} /> Export Report JSON
          </button>
        </>
      )}
    </div>
  )
}

// ===========================================================================
// 4. Multi-Stain Serial-Section Alignment + Split-Curtain Wipe + ROI Transfer
// ===========================================================================

export function SerialAlignmentPanel({ v }: { v: Session }) {
  const { d, s } = v
  const [movingName, setMovingName] = useState('')
  const [movingPlanes, setMovingPlanes] = useState<{
    planes: Float64Array[]
    width: number
    height: number
  } | null>(null)
  const [transform, setTransform] = useState<RegistrationTransform | null>(null)
  const [warpedGray, setWarpedGray] = useState<Float64Array | null>(null)
  const [curtainPct, setCurtainPct] = useState(50)
  const [enableNonrigid, setEnableNonrigid] = useState(true)
  const [transferred, setTransferred] = useState<TransferredPolygon[]>([])
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const curtainRef = useRef<HTMLCanvasElement>(null)
  const reqRef = useRef(0)

  useEffect(() => {
    reqRef.current++
    setTransform(null)
    setWarpedGray(null)
    setTransferred([])
    setError('')
    setBusy(false)
  }, [d, s.z, s.t, v.ch])

  async function loadMovingFile(file: File) {
    const ticket = ++reqRef.current
    setError('')
    setBusy(true)
    try {
      const bytes = new Uint8Array(await file.arrayBuffer())
      const dec = await decodeBytesWasm(bytes, file.name)
      if (reqRef.current !== ticket) return
      const p0 = dec.planes[0]
      if (!p0) throw new Error('No decodable plane in moving slide.')
      const n = dec.summary.size_x * dec.summary.size_y
      const gray = new Float64Array(n)
      const spp = Math.max(1, p0.meta.samples_per_pixel)
      for (let i = 0; i < n; i++) {
        let sum = 0
        for (let c = 0; c < spp; c++) sum += Number(p0.pixels[i * spp + c] ?? 0)
        gray[i] = sum / spp
      }
      setMovingName(file.name)
      setMovingPlanes({ planes: [gray], width: dec.summary.size_x, height: dec.summary.size_y })
      setTransform(null)
      setWarpedGray(null)
      setTransferred([])
    } catch (err) {
      if (reqRef.current === ticket) {
        setError(err instanceof Error ? err.message : String(err))
      }
    } finally {
      if (reqRef.current === ticket) {
        setBusy(false)
      }
    }
  }

  async function runRegistration() {
    if (!movingPlanes) return
    const ticket = ++reqRef.current
    setError('')
    setBusy(true)
    try {
      const fixed = activeChannelsF64(v)
      const tr = await registerSerialSlidesWasm(
        fixed.planes,
        fixed.width,
        fixed.height,
        movingPlanes.planes,
        movingPlanes.width,
        movingPlanes.height,
        { max_rotation_deg: 15, enable_nonrigid: enableNonrigid },
      )
      if (reqRef.current !== ticket) return
      setTransform(tr)
      const warped = await warpPlaneToFixedWasm(movingPlanes.planes[0]!, tr)
      if (reqRef.current !== ticket) return
      setWarpedGray(warped)
      if (s.rois.length > 0) {
        const polys: TransferredPolygon[] = s.rois.map((r, idx) => ({
          name: r.name ?? `ROI_${idx + 1}`,
          vertices: roiToPolygon(r),
        }))
        const moved = await transferPolygonsWasm(tr, polys, true)
        if (reqRef.current !== ticket) return
        setTransferred(moved)
      }
    } catch (err) {
      if (reqRef.current === ticket) {
        setError(err instanceof Error ? err.message : String(err))
      }
    } finally {
      if (reqRef.current === ticket) {
        setBusy(false)
      }
    }
  }

  useEffect(() => {
    const cv = curtainRef.current
    if (!cv || !warpedGray || !transform) return
    const fw = transform.fixed_width
    const fh = transform.fixed_height
    cv.width = fw
    cv.height = fh
    const ctx = cv.getContext('2d')
    if (!ctx) return
    const fixed = activeChannelsF64(v)
    const fp = fixed.planes[0]!
    const norm = (arr: Float64Array) => {
      let lo = Infinity,
        hi = -Infinity
      for (let i = 0; i < arr.length; i++) {
        const x = arr[i]!
        if (x < lo) lo = x
        if (x > hi) hi = x
      }
      const span = hi > lo ? hi - lo : 1
      return { lo, inv: 255 / span }
    }
    const fn = norm(fp)
    const mn = norm(warpedGray)
    const splitX = Math.round((curtainPct / 100) * fw)
    const img = ctx.createImageData(fw, fh)
    for (let y = 0; y < fh; y++) {
      for (let x = 0; x < fw; x++) {
        const idx = y * fw + x
        const useMoving = x >= splitX
        const raw = useMoving ? (warpedGray[idx]! - mn.lo) * mn.inv : (fp[idx]! - fn.lo) * fn.inv
        const g = Math.max(0, Math.min(255, Math.round(raw)))
        // Tint fixed slightly cyan-white and moving slightly amber so alignment seam is unmistakable
        img.data[idx * 4] = useMoving ? g : Math.round(g * 0.92)
        img.data[idx * 4 + 1] = g
        img.data[idx * 4 + 2] = useMoving ? Math.round(g * 0.85) : g
        img.data[idx * 4 + 3] = 255
      }
    }
    ctx.putImageData(img, 0, 0)
    ctx.strokeStyle = '#38bdf8'
    ctx.lineWidth = Math.max(1, Math.round(fw / 240))
    ctx.beginPath()
    ctx.moveTo(splitX, 0)
    ctx.lineTo(splitX, fh)
    ctx.stroke()
  }, [warpedGray, transform, curtainPct, v])

  return (
    <div className="stack" data-testid="serial-alignment-panel">
      <small>
        Align serial H&amp;E, IHC, or Multiplex IF sections in pure Rust (stain-invariant Sobel FFT rigid +
        non-rigid warp) and transfer ROIs across stains.
      </small>
      <div className="row">
        <button
          type="button"
          className="secondary grow"
          onClick={() => {
            const inp = document.createElement('input')
            inp.type = 'file'
            inp.accept = '.tif,.tiff,.png,.jpg,.jpeg,.svs,.ndpi,.czi'
            inp.onchange = () => {
              const f = inp.files?.[0]
              if (f) void loadMovingFile(f)
            }
            inp.click()
          }}
        >
          <Upload size={13} /> {movingName ? `Moving: ${movingName}` : 'Load Serial Moving Slide…'}
        </button>
      </div>
      <label className="row">
        <input
          type="checkbox"
          checked={enableNonrigid}
          onChange={(e) => setEnableNonrigid(e.target.checked)}
        />
        <span>Local non-rigid warp refinement (Jacobian guarded)</span>
      </label>
      <button
        type="button"
        className="primary"
        disabled={busy || !movingPlanes}
        onClick={() => void runRegistration()}
      >
        <SplitSquareHorizontal size={13} /> {busy ? 'Aligning slides…' : 'Align Serial Section'}
      </button>
      {error && <small className="danger">{error}</small>}
      {transform && (
        <>
          <MetricGrid
            items={[
              ['Rotation', `${fmt(transform.rotation_deg, 2)} deg`],
              ['Shift (px)', `${fmt(transform.tx_px, 1)}, ${fmt(transform.ty_px, 1)}`],
              ['NCC Before', fmt(transform.ncc_before, 3)],
              ['NCC Aligned', fmt(transform.ncc_after_nonrigid, 3)],
            ]}
          />
          <label className="stack">
            <span>Split-curtain wipe ({curtainPct}% Fixed | {100 - curtainPct}% Aligned Moving)</span>
            <input
              type="range"
              min={0}
              max={100}
              value={curtainPct}
              onChange={(e) => setCurtainPct(Number(e.target.value))}
            />
          </label>
          <canvas
            ref={curtainRef}
            style={{
              width: '100%',
              aspectRatio: `${d.width} / ${d.height}`,
              borderRadius: 6,
              border: '1px solid var(--rim)',
            }}
          />
          {transferred.length > 0 && (
            <button
              type="button"
              className="secondary"
              onClick={() => {
                const fc = {
                  type: 'FeatureCollection',
                  features: transferred.map((p) => ({
                    type: 'Feature',
                    properties: { name: p.name, objectType: 'annotation', transferredFrom: d.name },
                    geometry: {
                      type: 'Polygon',
                      coordinates: [[...p.vertices, p.vertices[0]!]],
                    },
                  })),
                }
                download('pixelogy-transferred-rois.geojson', JSON.stringify(fc, null, 2))
                v.u.notify(`Exported ${transferred.length} transferred ROIs as QuPath GeoJSON`)
              }}
            >
              <Download size={13} /> Export {transferred.length} Transferred ROIs (.geojson)
            </button>
          )}
        </>
      )}
    </div>
  )
}
