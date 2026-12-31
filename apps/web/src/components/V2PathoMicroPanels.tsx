import { useEffect, useMemo, useRef, useState } from 'react'
import {
  runBrightfieldStainWasm,
  runColonyScreeningGfpWasm,
  runColonyScreeningXGalWasm,
  runEliSpotWasm,
  runHemocytometerWasm,
  runIhcScoringWasm,
  runKirbyBauerWasm,
  runOrganoidViabilityWasm,
  runSegmentationWasm,
  runStereologyCavalieriMasksWasm,
  runStereologyFractionatorWasm,
  runTranswellInvasionWasm,
  runViralPlaqueWasm,
  type BrightfieldStainPreset,
  type BrightfieldStainReport,
  type CavalieriStereologyReport,
  type ColonyScreeningReport,
  type EliSpotMode,
  type EliSpotReport,
  type FractionatorStereologyReport,
  type GundersenSmoothness,
  type HemocytometerReport,
  type IhcAssayMode,
  type IhcScoringReport,
  type KirbyBauerReport,
  type OrganoidViabilityReport,
  type StainAreaDenominator,
  type TranswellInvasionReport,
  type ViralAssayMode,
  type ViralPlaqueReport,
} from '@pixelogy/data'
import { Download, Play } from 'lucide-react'
import type { Session } from '../studio'
import { stainPresetFor } from '../lib/data'
import { download, effectivePixelSize } from '../lib/model'
import {
  activePlaneF32,
  activeRgb255,
  buildDemoStereologyObjects,
  buildStereologyFrames,
} from '../lib/v2-assays'
import { Slider } from './Range'
import { DemoInputBadge, MetricGrid, MiniSvgCurve, RuoBanner } from './V2AssayChrome'

const fmt = (v: number | null | undefined, d = 2) =>
  v != null && Number.isFinite(v) ? v.toFixed(d) : 'N/A'

// ===========================================================================
// Mode 4: Histology & Pathology V2 Sub-Assays (All RUO)
// ===========================================================================

export function IhcScoringPanel({ v }: { v: Session }) {
  const { d, s } = v
  const [ihcMode, setIhcMode] = useState<IhcAssayMode>('ki67')
  const [report, setReport] = useState<IhcScoringReport | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const reqRef = useRef(0)

  useEffect(() => {
    reqRef.current++
    setReport(null)
    setError('')
    setBusy(false)
  }, [d, s.z, s.t, v.ch])

  async function run() {
    const ticket = ++reqRef.current
    setError('')
    setBusy(true)
    try {
      const { r, g, b } = activeRgb255(d, s.z)
      const rep = await runIhcScoringWasm(r, g, b, d.width, d.height, {
        params: {
          mode: ihcMode,
          stain_preset: stainPresetFor(s.stain, s.customStainMatrix),
          tier_1_od: s.tiers[0],
          tier_2_od: s.tiers[1],
          tier_3_od: s.tiers[2],
          um_per_px: effectivePixelSize(d, s) ?? null,
        },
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

  return (
    <div className="stack" data-testid="ihc-scoring-panel">
      <RuoBanner notice={report?.ruo_notice} />
      <div className="segment" aria-label="IHC scoring mode">
        {(
          [
            ['ki67', 'Ki-67'],
            ['her2', 'HER2'],
            ['er_pr_allred', 'Allred'],
            ['pdl1', 'PD-L1'],
          ] as const
        ).map(([id, lbl]) => (
          <button
            key={id}
            type="button"
            className={ihcMode === id ? 'active' : ''}
            onClick={() => setIhcMode(id)}
          >
            {lbl}
          </button>
        ))}
      </div>
      <button type="button" className="primary" disabled={busy} onClick={() => void run()}>
        <Play size={13} /> {busy ? 'Scoring IHC…' : `Run ${ihcMode.toUpperCase()} Scoring (WASM)`}
      </button>
      {error && <small className="danger">{error}</small>}
      {report && (
        <>
          <MetricGrid
            items={[
              ['Cells', String(report.total_cells)],
              ['H-Score', fmt(report.h_score as number | null | undefined, 1)],
              ...(report.ki67_positive_pct != null
                ? [['Ki-67 Pos %', `${fmt(report.ki67_positive_pct, 1)}%`] as [string, string]]
                : report.mode === 'ki67'
                  ? [['Ki-67 Pos %', 'Non-evaluable'] as [string, string]]
                  : []),
              ...(report.her2
                ? [
                    [
                      'HER2 Score',
                      (report.her2.score as string) === 'non_evaluable'
                        ? 'Non-evaluable'
                        : report.her2.score,
                    ] as [string, string],
                    [
                      'Membrane %',
                      (report.her2.mean_membrane_completeness_pct as number | null | undefined) != null
                        ? `${fmt(report.her2.mean_membrane_completeness_pct, 1)}%`
                        : 'N/A',
                    ] as [string, string],
                  ]
                : []),
              ...(report.allred
                ? [
                    [
                      'Allred Score',
                      (report.allred.total_score as number | null | undefined) != null
                        ? `${report.allred.total_score} / 8 (P${report.allred.proportion_score}+I${report.allred.intensity_score})`
                        : 'Non-evaluable',
                    ] as [string, string],
                  ]
                : []),
              ...(report.pdl1
                ? [
                    [
                      'PD-L1 TPS',
                      (report.pdl1.tps_pct as number | null | undefined) != null
                        ? `${fmt(report.pdl1.tps_pct, 1)}%`
                        : 'Non-evaluable',
                    ] as [string, string],
                    [
                      'PD-L1 CPS',
                      (report.pdl1.cps as number | null | undefined) != null
                        ? fmt(report.pdl1.cps, 1)
                        : 'Non-evaluable',
                    ] as [string, string],
                  ]
                : []),
              [
                'Pos %',
                (report.positive_cell_pct as number | null | undefined) != null
                  ? `${fmt(report.positive_cell_pct, 1)}%`
                  : 'N/A',
              ],
            ]}
          />
          <button
            type="button"
            className="secondary"
            onClick={() => {
              download('pixelogy-ihc-scoring-ruo.json', JSON.stringify(report, null, 2))
            }}
          >
            <Download size={13} /> Export IHC Report (RUO)
          </button>
        </>
      )}
    </div>
  )
}

export function BrightfieldStainsPanel({ v }: { v: Session }) {
  const { d, s } = v
  const [preset, setPreset] = useState<BrightfieldStainPreset>('massons_trichrome')
  const [denom, setDenom] = useState<StainAreaDenominator>('tissue')
  const [odThresh, setOdThresh] = useState(0.18)
  const [report, setReport] = useState<BrightfieldStainReport | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const reqRef = useRef(0)

  const effPx = effectivePixelSize(d, s)

  useEffect(() => {
    reqRef.current++
    setReport(null)
    setError('')
    setBusy(false)
  }, [d, s.z, s.t, v.ch])

  async function run() {
    const ticket = ++reqRef.current
    setError('')
    setBusy(true)
    try {
      const { r, g, b } = activeRgb255(d, s.z)
      const rep = await runBrightfieldStainWasm(r, g, b, d.width, d.height, {
        preset,
        area_denominator: denom,
        pixel_size_um: effPx ?? undefined,
        target_od_threshold: odThresh,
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

  const iodPerMm2 = report?.integrated_od_per_mm2 as number | null | undefined

  return (
    <div className="stack" data-testid="brightfield-stains-panel">
      <label className="row">
        Stain Preset
        <select
          aria-label="Brightfield stain preset"
          value={preset}
          onChange={(e) => setPreset(e.target.value as BrightfieldStainPreset)}
        >
          <option value="massons_trichrome">Masson&apos;s Trichrome (Fibrosis)</option>
          <option value="picrosirius_red">Picrosirius Red (Collagen)</option>
          <option value="oil_red_o">Oil Red O (Lipid)</option>
          <option value="alizarin_red">Alizarin Red (Calcium)</option>
          <option value="sa_beta_gal">SA-β-gal (Senescence)</option>
        </select>
      </label>
      <label className="row">
        Area Denominator
        <select value={denom} onChange={(e) => setDenom(e.target.value as StainAreaDenominator)}>
          <option value="tissue">% of Tissue Area</option>
          <option value="total_image">% of Total Image</option>
        </select>
      </label>
      <Slider name="Target OD" min={0.05} max={0.8} step={0.01} value={odThresh} set={setOdThresh} />
      {effPx == null && (
        <small className="amber">Uncalibrated image: reporting % area and raw OD (set scale via Line ROI for mm² density).</small>
      )}
      <button type="button" className="primary" disabled={busy} onClick={() => void run()}>
        <Play size={13} /> {busy ? 'Deconvolving Stain…' : 'Quantify Brightfield Stain (WASM)'}
      </button>
      {error && <small className="danger">{error}</small>}
      {report && (
        <MetricGrid
          items={[
            ['Positive %', `${fmt(report.positive_area_pct, 2)}%`],
            ['Target OD', fmt(report.mean_target_od_positive, 3)],
            [
              iodPerMm2 != null ? 'IOD / mm²' : 'Raw IOD',
              iodPerMm2 != null ? fmt(iodPerMm2, 1) : fmt(report.integrated_od, 1),
            ],
            ['Objects', String(report.positive_object_count)],
          ]}
        />
      )}
    </div>
  )
}

export function extractLabelCentroids(
  labels: Uint32Array | undefined,
  width: number,
  height: number,
): Array<{ x: number; y: number; radius: number }> {
  if (!labels || labels.length !== width * height) return []
  const sumX = new Map<number, number>()
  const sumY = new Map<number, number>()
  const count = new Map<number, number>()
  for (let y = 0; y < height; y++) {
    const row = y * width
    for (let x = 0; x < width; x++) {
      const id = labels[row + x]!
      if (id === 0) continue
      sumX.set(id, (sumX.get(id) ?? 0) + x)
      sumY.set(id, (sumY.get(id) ?? 0) + y)
      count.set(id, (count.get(id) ?? 0) + 1)
    }
  }
  const out: Array<{ x: number; y: number; radius: number }> = []
  for (const [id, n] of count) {
    if (n <= 0) continue
    out.push({
      x: sumX.get(id)! / n,
      y: sumY.get(id)! / n,
      radius: Math.max(1.5, Math.sqrt(n / Math.PI)),
    })
  }
  return out
}

export function StereologyPanel({ v }: { v: Session }) {
  const { d, s, setAdvancedOverlay } = v
  const [stereoMode, setStereoMode] = useState<'cavalieri' | 'fractionator'>('cavalieri')
  const [gridSpacingPx, setGridSpacingPx] = useState(24)
  const [sectionSpacingUm, setSectionSpacingUm] = useState(50)
  const [smoothness, setSmoothness] = useState<GundersenSmoothness>('m1')
  const [cavalieri, setCavalieri] = useState<CavalieriStereologyReport | null>(null)
  const [fractionator, setFractionator] = useState<FractionatorStereologyReport | null>(null)
  const [segmentedObjects, setSegmentedObjects] = useState<Array<{ x: number; y: number; radius: number }> | null>(null)
  const [usedDemoFallback, setUsedDemoFallback] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const reqRef = useRef(0)

  const effPx = effectivePixelSize(d, s)
  const is2DStack = d.planes.length <= 1

  const detectedObjects = useMemo(() => {
    const histCentroids = extractLabelCentroids(v.wasmSnap?.histology?.nucleiLabels, d.width, d.height)
    if (histCentroids.length > 0) return histCentroids
    if (v.wasmSnap?.cellTable?.length) {
      return v.wasmSnap.cellTable.map((c) => ({ x: c.centroid_x_px, y: c.centroid_y_px, radius: 3 }))
    }
    const segCentroids = extractLabelCentroids(v.wasmSnap?.segmentation?.nucleiLabels, d.width, d.height)
    if (segCentroids.length > 0) return segCentroids
    if (segmentedObjects && segmentedObjects.length > 0) return segmentedObjects
    return null
  }, [v.wasmSnap?.histology?.nucleiLabels, v.wasmSnap?.cellTable, v.wasmSnap?.segmentation?.nucleiLabels, segmentedObjects, d.width, d.height])

  useEffect(() => {
    reqRef.current++
    setCavalieri(null)
    setFractionator(null)
    setSegmentedObjects(null)
    setUsedDemoFallback(false)
    setError('')
    setBusy(false)
  }, [d, s.z, s.t, v.ch])

  // Publish live Stereology Point / Counting Frame Grid Overlay onto the viewport (never inject synthetic points unless demo is explicitly active).
  useEffect(() => {
    const tissueMask = v.wasmSnap?.histology?.tissueMask
    if (stereoMode === 'cavalieri') {
      const [ox, oy] = cavalieri?.grid_origin_offset_px ?? [Math.floor(gridSpacingPx / 2), Math.floor(gridSpacingPx / 2)]
      setAdvancedOverlay((prev) => ({
        ...prev,
        stereology: {
          mode: 'cavalieri',
          gridSpacingPx,
          offsetX: ox,
          offsetY: oy,
          tissueMask,
          width: d.width,
          height: d.height,
        },
      }))
    } else {
      const frames = buildStereologyFrames(d.width, d.height, 3, 3, 0.48)
      const objects = usedDemoFallback
        ? buildDemoStereologyObjects(d.width, d.height)
        : (detectedObjects ?? [])
      setAdvancedOverlay((prev) => ({
        ...prev,
        stereology: {
          mode: 'fractionator',
          gridSpacingPx,
          offsetX: 0,
          offsetY: 0,
          width: d.width,
          height: d.height,
          frames,
          objects,
        },
      }))
    }
  }, [stereoMode, gridSpacingPx, cavalieri, d.width, d.height, v.wasmSnap?.histology?.tissueMask, detectedObjects, usedDemoFallback, setAdvancedOverlay])

  useEffect(() => {
    return () => {
      setAdvancedOverlay((prev) => ({ ...prev, stereology: undefined }))
    }
  }, [setAdvancedOverlay])

  async function run(forceDemo = false) {
    const ticket = ++reqRef.current
    setError('')
    setBusy(true)
    try {
      if (stereoMode === 'cavalieri') {
        if (forceDemo) {
          const w = 64
          const h = 64
          const sections = 6
          const flat = new Uint8Array(sections * w * h)
          for (let k = 0; k < sections; k++) {
            const z = (k - 2.5) * 8
            const r2 = Math.max(0, 24 * 24 - z * z)
            for (let y = 0; y < h; y++) {
              for (let x = 0; x < w; x++) {
                if ((x - 32) ** 2 + (y - 32) ** 2 <= r2) flat[k * w * h + y * w + x] = 1
              }
            }
          }
          const rep = await runStereologyCavalieriMasksWasm(flat, sections, w, h, {
            section_spacing_um: sectionSpacingUm,
            pixel_size_um: 1.0,
            grid_spacing_px: Math.min(gridSpacingPx, 12),
            smoothness,
            rng_seed: 42,
          })
          if (reqRef.current !== ticket) return
          setUsedDemoFallback(true)
          setCavalieri(rep)
          return
        }
        if (effPx == null) {
          throw Error(
            'Cavalieri stereology requires calibrated pixel size (set scale via Line ROI) to compute physical volume (mm³).',
          )
        }
        const w = d.width
        const h = d.height
        const tissue = v.wasmSnap?.histology?.tissueMask
        const buildMaskForZ = (zIdx: number) => {
          if (zIdx === s.z && tissue && tissue.length === w * h) return tissue
          const plane = activePlaneF32(d, zIdx, 0)
          const mask = new Uint8Array(w * h)
          for (let i = 0; i < w * h; i++) mask[i] = plane[i]! < d.ceiling * 0.9 ? 1 : 0
          return mask
        }
        const sections = is2DStack ? 5 : d.planes.length
        const flat = new Uint8Array(sections * w * h)
        if (is2DStack) {
          const mask = buildMaskForZ(s.z)
          for (let k = 0; k < sections; k++) flat.set(mask, k * w * h)
        } else {
          for (let k = 0; k < sections; k++) flat.set(buildMaskForZ(k), k * w * h)
        }
        const rep = await runStereologyCavalieriMasksWasm(flat, sections, w, h, {
          section_spacing_um: sectionSpacingUm,
          pixel_size_um: effPx,
          grid_spacing_px: gridSpacingPx,
          smoothness,
          rng_seed: 42,
        })
        if (reqRef.current !== ticket) return
        setUsedDemoFallback(false)
        setCavalieri(rep)
      } else {
        const frames = buildStereologyFrames(d.width, d.height, 3, 3, 0.48)
        if (forceDemo) {
          const demoObjects = buildDemoStereologyObjects(d.width, d.height)
          const rep = await runStereologyFractionatorWasm(
            [
              { section_index: 0, frames, objects: demoObjects },
              { section_index: 1, frames, objects: demoObjects },
              { section_index: 2, frames, objects: demoObjects },
            ],
            { ssf: 0.1, asf: 0.23, hsf: 0.8, smoothness },
          )
          if (reqRef.current !== ticket) return
          setUsedDemoFallback(true)
          setFractionator(rep)
          return
        }
        let objects = detectedObjects
        if (!objects || objects.length === 0) {
          const hPlane = v.wasmSnap?.histology?.stain1Od ?? activePlaneF32(d, s.z, 0)
          const seg = await runSegmentationWasm(hPlane, d.width, d.height, {
            compute_cytoplasm_rings: false,
            pixel_size_um: effPx ?? 1.0,
            watershed: { min_area_px: 8, threshold_method: 'otsu', manual_threshold: null },
          })
          if (reqRef.current !== ticket) return
          const centroids = extractLabelCentroids(seg.nucleiLabels, d.width, d.height)
          objects = centroids
          setSegmentedObjects(centroids)
        }
        setUsedDemoFallback(false)
        const finalObjects = objects ?? []
        const rep = await runStereologyFractionatorWasm(
          [
            { section_index: 0, frames, objects: finalObjects },
            { section_index: 1, frames, objects: finalObjects },
            { section_index: 2, frames, objects: finalObjects },
          ],
          { ssf: 0.1, asf: 0.23, hsf: 0.8, smoothness },
        )
        if (reqRef.current !== ticket) return
        setFractionator(rep)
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

  const cavalieri2DAreaMm2 =
    cavalieri && is2DStack && !usedDemoFallback
      ? (cavalieri.total_points * cavalieri.area_per_point_um2) / (5 * 1e6)
      : null

  return (
    <div className="stack" data-testid="stereology-panel">
      <div className="segment">
        <button
          type="button"
          className={stereoMode === 'cavalieri' ? 'active' : ''}
          onClick={() => {
            setStereoMode('cavalieri')
            setUsedDemoFallback(false)
          }}
        >
          Cavalieri Grid
        </button>
        <button
          type="button"
          className={stereoMode === 'fractionator' ? 'active' : ''}
          onClick={() => {
            setStereoMode('fractionator')
            setUsedDemoFallback(false)
          }}
        >
          Fractionator
        </button>
      </div>
      <Slider name="Grid px" min={10} max={64} step={2} value={gridSpacingPx} set={setGridSpacingPx} />
      {stereoMode === 'cavalieri' && (
        <Slider
          name="Section µm"
          min={10}
          max={200}
          step={5}
          value={sectionSpacingUm}
          set={setSectionSpacingUm}
        />
      )}
      <label className="row">
        Gundersen m
        <select value={smoothness} onChange={(e) => setSmoothness(e.target.value as GundersenSmoothness)}>
          <option value="m1">Smooth (m = 1)</option>
          <option value="m0">Rough (m = 0)</option>
        </select>
      </label>
      <div className="row">
        <button type="button" className="primary grow" disabled={busy} onClick={() => void run(false)}>
          <Play size={13} /> {busy ? 'Estimating Stereology…' : 'Run Unbiased Stereology (WASM)'}
        </button>
        <button type="button" className="secondary" disabled={busy} onClick={() => void run(true)}>
          Run Synthetic Demo
        </button>
      </div>
      {usedDemoFallback && (
        <DemoInputBadge label="DEMO (Synthetic): deterministic stereology phantom (not measured from active image)" />
      )}
      {!usedDemoFallback && stereoMode === 'cavalieri' && is2DStack && (
        <DemoInputBadge label="2D single-section image: 3D Cavalieri volume extrapolated from 5 identical virtual sections (2D area shown below)" />
      )}
      {!usedDemoFallback && stereoMode === 'fractionator' && (
        <DemoInputBadge label="Optical Fractionator clones the active 2D slice 3x with default sampling fractions (ssf=0.1, asf=0.23, hsf=0.8)" />
      )}
      {error && <small className="danger">{error}</small>}
      {stereoMode === 'cavalieri' && cavalieri && (
        <>
          <MetricGrid
            items={
              is2DStack && !usedDemoFallback && cavalieri2DAreaMm2 != null
                ? [
                    ['2D Area (mm²)', fmt(cavalieri2DAreaMm2, 4)],
                    ['Extrapol. Vol (mm³)', fmt(cavalieri.estimated_volume_mm3, 4)],
                    ['Points / Sect', String(Math.round(cavalieri.total_points / 5))],
                    ['Gundersen CE (2D)', fmt(cavalieri.selected_ce, 4)],
                  ]
                : [
                    ['Volume (mm³)', fmt(cavalieri.estimated_volume_mm3, 4)],
                    ['Total Points', String(cavalieri.total_points)],
                    ['Gundersen CE', fmt(cavalieri.selected_ce, 4)],
                    ['Area/pt (µm²)', fmt(cavalieri.area_per_point_um2, 1)],
                  ]
            }
          />
          <button
            type="button"
            className="secondary"
            onClick={() => {
              download(
                usedDemoFallback ? 'pixelogy-cavalieri-demo.json' : 'pixelogy-cavalieri-ruo.json',
                JSON.stringify({ synthetic: usedDemoFallback, report: cavalieri }, null, 2),
              )
            }}
          >
            <Download size={13} /> Export Cavalieri JSON
          </button>
        </>
      )}
      {stereoMode === 'fractionator' && fractionator && (
        <>
          <MetricGrid
            items={[
              ['Est. Total N', fmt(fractionator.estimated_total_n, 0)],
              ['Counted Q⁻', String(fractionator.total_counted_q)],
              ['Forbidden Excl', String(fractionator.excluded_by_forbidden_line)],
              ['Gundersen CE', fmt(fractionator.selected_ce, 4)],
            ]}
          />
          <button
            type="button"
            className="secondary"
            onClick={() => {
              download(
                usedDemoFallback ? 'pixelogy-fractionator-demo.json' : 'pixelogy-fractionator-ruo.json',
                JSON.stringify({ synthetic: usedDemoFallback, report: fractionator }, null, 2),
              )
            }}
          >
            <Download size={13} /> Export Fractionator JSON
          </button>
        </>
      )}
    </div>
  )
}

// ===========================================================================
// Mode 5: Microbiology & Plates V2 Sub-Assays
// ===========================================================================

export function KirbyBauerPanel({ v }: { v: Session }) {
  const { d, s, ch } = v
  const [pxMm, setPxMm] = useState(0.2)
  const [diskMm, setDiskMm] = useState(6.0)
  const [report, setReport] = useState<KirbyBauerReport | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const reqRef = useRef(0)

  useEffect(() => {
    reqRef.current++
    setReport(null)
    setError('')
    setBusy(false)
  }, [d, s.z, s.t, ch])

  async function run() {
    const ticket = ++reqRef.current
    setError('')
    setBusy(true)
    try {
      const plane = activePlaneF32(d, s.z, ch)
      const rep = await runKirbyBauerWasm(plane, d.width, d.height, {
        pixel_size_mm: pxMm,
        disk_diameter_mm: diskMm,
        halo_mode: 'auto',
        default_breakpoints: { resistant_max_mm: 14, susceptible_min_mm: 18 },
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

  return (
    <div className="stack" data-testid="kirby-bauer-panel">
      <RuoBanner />
      <Slider name="mm / px" min={0.05} max={1.0} step={0.05} value={pxMm} set={setPxMm} />
      <Slider name="Disk mm" min={4} max={10} step={0.5} value={diskMm} set={setDiskMm} />
      <button type="button" className="primary" disabled={busy} onClick={() => void run()}>
        <Play size={13} /> {busy ? 'Measuring Halos…' : 'Run Kirby–Bauer (WASM)'}
      </button>
      {error && <small className="danger">{error}</small>}
      {report && (
        <>
          <MetricGrid
            items={[
              ['Disks', String(report.disk_count)],
              ['Max Halo (mm)', fmt(report.disks[0]?.halo_diameter_mm, 1)],
              ['Zone Width', `${fmt(report.disks[0]?.zone_width_mm, 1)} mm`],
              ['Category', report.disks[0]?.category ?? 'N/A'],
            ]}
          />
          {report.disks[0]?.radial_profile.length ? (
            <MiniSvgCurve
              title="Disk Radial Clearing Profile"
              meta={`${fmt(report.disks[0].halo_diameter_mm, 1)} mm`}
              xValues={report.disks[0].radial_profile.map((b) => b.radius_mm)}
              yValues={report.disks[0].radial_profile.map((b) => b.mean_intensity)}
              ariaLabel="Kirby-Bauer radial profile"
            />
          ) : null}
        </>
      )}
    </div>
  )
}

export function ViralPlaquePanel({ v }: { v: Session }) {
  const { d, s, ch } = v
  const [assayMode, setAssayMode] = useState<ViralAssayMode>('plaque_pfu')
  const [dilutionExp, setDilutionExp] = useState(4)
  const [inoculumMl, setInoculumMl] = useState(0.2)
  const [report, setReport] = useState<ViralPlaqueReport | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const reqRef = useRef(0)

  useEffect(() => {
    reqRef.current++
    setReport(null)
    setError('')
    setBusy(false)
  }, [d, s.z, s.t, ch])

  async function run() {
    const ticket = ++reqRef.current
    setError('')
    setBusy(true)
    try {
      const plane = activePlaneF32(d, s.z, ch)
      const rep = await runViralPlaqueWasm(plane, d.width, d.height, {
        assay_mode: assayMode,
        single_dish_dilution_fraction: 10 ** -dilutionExp,
        single_dish_inoculum_volume_ml: inoculumMl,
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

  return (
    <div className="stack" data-testid="viral-plaque-panel">
      <div className="segment">
        <button
          type="button"
          className={assayMode === 'plaque_pfu' ? 'active' : ''}
          onClick={() => {
            setAssayMode('plaque_pfu')
            setReport(null)
          }}
        >
          Plaque (PFU/mL)
        </button>
        <button
          type="button"
          className={assayMode === 'focus_ffu' ? 'active' : ''}
          onClick={() => {
            setAssayMode('focus_ffu')
            setReport(null)
          }}
        >
          Focus (FFU/mL)
        </button>
      </div>
      <Slider name="Dilution 10^-n" min={1} max={8} value={dilutionExp} set={setDilutionExp} />
      <Slider name="Inoculum mL" min={0.05} max={1.0} step={0.05} value={inoculumMl} set={setInoculumMl} />
      <button type="button" className="primary" disabled={busy} onClick={() => void run()}>
        <Play size={13} /> {busy ? 'Counting Plaques…' : 'Quantify Viral Titer (WASM)'}
      </button>
      {error && <small className="danger">{error}</small>}
      {report && (
        <MetricGrid
          items={[
            ['Plaques', String(report.wells[0]?.plaque_count ?? 0)],
            [
              assayMode === 'plaque_pfu' ? 'PFU / mL' : 'FFU / mL',
              (assayMode === 'plaque_pfu' ? report.overall_mean_pfu_per_ml : report.overall_mean_ffu_per_ml).toExponential(2),
            ],
            ['Lysed Area', `${fmt(report.wells[0]?.pct_lysed_area, 1)}%`],
            ['Mean Diam', `${fmt(report.wells[0]?.mean_plaque_diameter_mm, 2)} mm`],
          ]}
        />
      )}
    </div>
  )
}

export function BlueWhiteGfpPanel({ v }: { v: Session }) {
  const { d, s } = v
  const [screenMode, setScreenMode] = useState<'xgal' | 'gfp'>(d.rgb ? 'xgal' : 'gfp')
  const [report, setReport] = useState<ColonyScreeningReport | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const reqRef = useRef(0)

  useEffect(() => {
    reqRef.current++
    setReport(null)
    setError('')
    setBusy(false)
  }, [d, s.z, s.t, v.ch])

  async function run() {
    const ticket = ++reqRef.current
    setError('')
    setBusy(true)
    try {
      let rep: ColonyScreeningReport
      if (screenMode === 'xgal') {
        const { r, g, b } = activeRgb255(d, s.z)
        rep = await runColonyScreeningXGalWasm(r, g, b, d.width, d.height)
      } else {
        const total = activePlaneF32(d, s.z, 0)
        const gfp = activePlaneF32(d, s.z, d.names.length > 1 ? 1 : 0)
        rep = await runColonyScreeningGfpWasm(total, gfp, d.width, d.height)
      }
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

  return (
    <div className="stack" data-testid="bluewhite-panel">
      <div className="segment">
        <button
          type="button"
          className={screenMode === 'xgal' ? 'active' : ''}
          onClick={() => {
            setScreenMode('xgal')
            setReport(null)
          }}
        >
          Blue–White (X-Gal)
        </button>
        <button
          type="button"
          className={screenMode === 'gfp' ? 'active' : ''}
          onClick={() => {
            setScreenMode('gfp')
            setReport(null)
          }}
        >
          GFP Screening
        </button>
      </div>
      <button type="button" className="primary" disabled={busy} onClick={() => void run()}>
        <Play size={13} /> {busy ? 'Screening Colonies…' : 'Run Colony Screen (WASM)'}
      </button>
      {error && <small className="danger">{error}</small>}
      {report && (
        <MetricGrid
          items={[
            ['Total', String(report.total_colonies)],
            [screenMode === 'xgal' ? 'Blue (+)' : 'GFP (+)', String(report.positive_count)],
            [screenMode === 'xgal' ? 'White (−)' : 'GFP (−)', String(report.negative_count)],
            ['Positive %', `${fmt(report.positive_pct, 1)}%`],
          ]}
        />
      )}
    </div>
  )
}

export function EliSpotPanel({ v }: { v: Session }) {
  const { d, s } = v
  const [mode, setMode] = useState<EliSpotMode>('brightfield_elispot')
  const [seeded, setSeeded] = useState(250000)
  const [report, setReport] = useState<EliSpotReport | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const reqRef = useRef(0)

  const effPx = effectivePixelSize(d, s)

  useEffect(() => {
    reqRef.current++
    setReport(null)
    setError('')
    setBusy(false)
  }, [d, s.z, s.t, v.ch])

  async function run() {
    const ticket = ++reqRef.current
    setError('')
    setBusy(true)
    try {
      const slice = d.planes[s.z] ?? d.planes[0]!
      const channels =
        mode === 'fluorospot' && slice.length >= 2
          ? slice.slice(0, 3).map((_, idx) => activePlaneF32(d, s.z, idx))
          : [activePlaneF32(d, s.z, 0)]
      const rep = await runEliSpotWasm(channels, d.width, d.height, {
        mode,
        default_cells_seeded: seeded,
        pixel_size_um: effPx ?? 1.0,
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

  return (
    <div className="stack" data-testid="elispot-panel">
      <div className="segment">
        <button
          type="button"
          className={mode === 'brightfield_elispot' ? 'active' : ''}
          onClick={() => setMode('brightfield_elispot')}
        >
          ELISPOT
        </button>
        <button
          type="button"
          className={mode === 'fluorospot' ? 'active' : ''}
          onClick={() => setMode('fluorospot')}
        >
          FluoroSpot
        </button>
      </div>
      <label className="row">
        Cells seeded / well
        <input
          type="number"
          min={1000}
          step={10000}
          value={seeded}
          onChange={(e) => setSeeded(Math.max(1000, +e.target.value || 250000))}
        />
      </label>
      <button type="button" className="primary" disabled={busy} onClick={() => void run()}>
        <Play size={13} /> {busy ? 'Counting ELISPOT…' : 'Run ELISPOT / FluoroSpot (WASM)'}
      </button>
      {error && <small className="danger">{error}</small>}
      {report && (
        <MetricGrid
          items={[
            ['Ch1 Spots', String(report.total_spots_per_channel[0] ?? 0)],
            ['SFU / 10⁶', fmt(report.mean_sfu_per_million_per_channel[0], 1)],
            ['Dual Pos', String(report.total_dual_positive_ch0_ch1)],
            ['Triple Pos', String(report.total_triple_positive)],
          ]}
        />
      )}
    </div>
  )
}

export function HemocytometerPanel({ v }: { v: Session }) {
  const { d, s } = v
  const [dilution, setDilution] = useState(2)
  const [report, setReport] = useState<HemocytometerReport | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const reqRef = useRef(0)

  useEffect(() => {
    reqRef.current++
    setReport(null)
    setError('')
    setBusy(false)
  }, [d, s.z, s.t, v.ch])

  async function run() {
    const ticket = ++reqRef.current
    setError('')
    setBusy(true)
    try {
      const { r, g, b } = activeRgb255(d, s.z)
      const rep = await runHemocytometerWasm(r, g, b, d.width, d.height, {
        dilution_factor: dilution,
        chamber_depth_mm: 0.1,
        square_side_mm: 1.0,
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

  return (
    <div className="stack" data-testid="hemocytometer-panel">
      <Slider name="Dilution ×" min={1} max={10} step={0.5} value={dilution} set={setDilution} />
      <button type="button" className="primary" disabled={busy} onClick={() => void run()}>
        <Play size={13} /> {busy ? 'Counting Hemocytometer…' : 'Count Live / Dead (WASM)'}
      </button>
      {error && <small className="danger">{error}</small>}
      {report && (
        <MetricGrid
          items={[
            ['Live / Dead', `${report.total_live_count} / ${report.total_dead_count}`],
            ['Viability', `${fmt(report.viability_pct, 1)}%`],
            ['Live / mL', report.live_cells_per_ml.toExponential(2)],
            ['Grid Detect', report.grid_auto_detected ? 'Auto' : 'Whole FOV'],
          ]}
        />
      )}
    </div>
  )
}

export function TranswellPanel({ v }: { v: Session }) {
  const { d, s, ch } = v
  const [poreUm, setPoreUm] = useState(8.0)
  const [report, setReport] = useState<TranswellInvasionReport | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const reqRef = useRef(0)

  const effPx = effectivePixelSize(d, s)

  useEffect(() => {
    reqRef.current++
    setReport(null)
    setError('')
    setBusy(false)
  }, [d, s.z, s.t, ch])

  async function run() {
    const ticket = ++reqRef.current
    setError('')
    setBusy(true)
    try {
      const plane = activePlaneF32(d, s.z, ch)
      const rep = await runTranswellInvasionWasm(plane, d.width, d.height, {
        pixel_size_um: effPx ?? 1.0,
        pore_diameter_um: poreUm,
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

  return (
    <div className="stack" data-testid="transwell-panel">
      <Slider name={effPx != null ? 'Pore Ø (µm)' : 'Pore Ø (px)'} min={3} max={12} step={1} value={poreUm} set={setPoreUm} />
      {effPx == null && (
        <small className="amber">Uncalibrated image: cells/mm² density requires pixel calibration (set scale via Line ROI).</small>
      )}
      <button type="button" className="primary" disabled={busy} onClick={() => void run()}>
        <Play size={13} /> {busy ? 'Analyzing Invasion…' : 'Run Transwell Invasion (WASM)'}
      </button>
      {error && <small className="danger">{error}</small>}
      {report && (
        <MetricGrid
          items={[
            ['Invading Cells', String(report.invading_cell_count)],
            ['Rejected Pores', String(report.rejected_pore_count)],
            ['Cells / mm²', effPx != null ? fmt(report.invading_cells_per_mm2, 1) : 'Uncalibrated'],
            ['Invading Area', `${fmt(report.invading_area_pct, 2)}%`],
          ]}
        />
      )}
    </div>
  )
}

export function OrganoidPanel({ v }: { v: Session }) {
  const { d, s } = v
  const [bins, setBins] = useState(12)
  const [report, setReport] = useState<OrganoidViabilityReport | null>(null)
  const [usedProxyPi, setUsedProxyPi] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const reqRef = useRef(0)

  const effPx = effectivePixelSize(d, s)
  const lenUnit = effPx != null ? 'µm' : 'px'

  useEffect(() => {
    reqRef.current++
    setReport(null)
    setUsedProxyPi(false)
    setError('')
    setBusy(false)
  }, [d, s.z, s.t, v.ch])

  async function run() {
    const ticket = ++reqRef.current
    setError('')
    setBusy(true)
    try {
      const calcein = activePlaneF32(d, s.z, 0)
      let pi: Float32Array
      let proxyFlag = false
      if (d.names.length >= 2) {
        pi = activePlaneF32(d, s.z, 1)
      } else {
        // Invert single channel as dark-core proxy when only 1 channel is open
        const mx = calcein.reduce((m, val) => (val > m ? val : m), 1)
        pi = Float32Array.from(calcein, (val) => Math.max(0, mx - val))
        proxyFlag = true
      }
      const rep = await runOrganoidViabilityWasm(calcein, pi, d.width, d.height, {
        params: { pixel_size_um: effPx ?? 1.0, num_radial_bins: bins },
      })
      if (reqRef.current !== ticket) return
      setUsedProxyPi(proxyFlag)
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
    <div className="stack" data-testid="organoid-panel">
      <Slider name="Radial bins" min={5} max={24} value={bins} set={setBins} />
      {effPx == null && (
        <small className="amber">Uncalibrated image: diameters reported in px (set scale via Line ROI for µm).</small>
      )}
      <button type="button" className="primary" disabled={busy} onClick={() => void run()}>
        <Play size={13} /> {busy ? 'Profiling Organoid…' : 'Run Organoid Core–Shell (WASM)'}
      </button>
      {usedProxyPi && (
        <DemoInputBadge label="Single-channel dark-core proxy for PI (load 2-ch Calcein/PI for dual-stain viability)" />
      )}
      {error && <small className="danger">{error}</small>}
      {report && (
        <>
          <MetricGrid
            items={[
              ['Viability %', `${fmt(report.overall_viability_pct, 1)}%`],
              [`Diameter (${lenUnit})`, fmt(report.diameter_um, 1)],
              ['Necrotic Core', `${fmt(report.necrotic_core_diameter_um, 1)} ${lenUnit}`],
              ['Core/Shell', fmt(report.core_shell_ratio, 2)],
            ]}
          />
          {report.radial_profile.length > 2 && (
            <MiniSvgCurve
              title="Radial Viability (Core → Shell)"
              meta={`${fmt(report.overall_viability_pct, 1)}% viable`}
              xValues={report.radial_profile.map((b) => b.r_norm_center)}
              yValues={report.radial_profile.map((b) => b.viability_fraction * 100)}
              ariaLabel="Organoid radial viability profile"
            />
          )}
        </>
      )}
    </div>
  )
}
