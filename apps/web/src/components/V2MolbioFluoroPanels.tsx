import { useEffect, useRef, useState } from 'react'
import {
  runAnalyze2dPageDigeWasm,
  runAnalyzeCytokineArrayWasm,
  runAnalyzeEmsaWasm,
  runAnalyzeTlcPlateWasm,
  runDeconv2dWasm,
  runDeconv3dWasm,
  runDetectPunctaWasm,
  runFishDotsWasm,
  runFlimDecayWasm,
  runFlimPhasorWasm,
  runFrapStackWasm,
  runFrapTracesWasm,
  runSegmentObjects3dWasm,
  runSegmentationWasm,
  runSmlmDbscanWasm,
  runSmlmFrcWasm,
  type BoundaryMode,
  type CytokineArrayResult,
  type DeconvWasmResult,
  type DigeResult,
  type EmsaResult,
  type FishDotsReport,
  type FlimDecayReport,
  type FlimPhasorWasmResult,
  type FrapReport,
  type Objects3dWasmResult,
  type PsfSpec,
  type SmlmDbscanWasmResult,
  type SmlmFrcReport,
  type ThresholdMethod3d,
  type TlcResult,
} from '@pixelogy/data'
import { Download, Play, RotateCcw, Upload } from 'lucide-react'
import type { Session } from '../studio'
import { openSource } from '../lib/data'
import {
  clamp,
  download,
  effectivePixelSize,
  effectivePixelSizeZ,
  type Samples,
} from '../lib/model'
import {
  activePlaneF32,
  activePlaneF64,
  activeZStackF64,
  buildDemoFlimData,
  buildDemoFrapTraces,
  buildDemoSmlmCoords,
  buildEmsaSigCurveHandoff,
  buildFrapSigCurveHandoff,
  rasterizeRoiMask,
  scaleMinVoxelCountForStack,
} from '../lib/v2-assays'
import { Slider } from './Range'
import { DemoInputBadge, MetricGrid, MiniSvgCurve, RuoBanner } from './V2AssayChrome'

const fmt = (v: number | null | undefined, d = 2) =>
  v != null && Number.isFinite(v) ? v.toFixed(d) : 'N/A'

// ===========================================================================
// Mode 1: Blot & Gel V2 Sub-Assays (EMSA, 2D-PAGE DIGE, Cytokine Array, TLC)
// ===========================================================================

export function EmsaPanel({ v }: { v: Session }) {
  const { d, s, ch, u } = v
  const [concText, setConcText] = useState('0, 0.5, 1, 2, 5, 10, 25, 50')
  const [constrain, setConstrain] = useState(true)
  const [result, setResult] = useState<EmsaResult | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const reqRef = useRef(0)

  useEffect(() => {
    reqRef.current++
    setResult(null)
    setError('')
    setBusy(false)
  }, [d, s.z, s.t, ch])

  async function run() {
    const ticket = ++reqRef.current
    setError('')
    setBusy(true)
    try {
      const concs = concText
        .split(/[,\s]+/)
        .map((x) => parseFloat(x))
        .filter((n) => Number.isFinite(n) && n >= 0)
      if (concs.length < 3) throw Error('Enter at least 3 non-negative ligand concentrations (nM).')
      const plane = activePlaneF64(d, s.z, ch)
      const res = await runAnalyzeEmsaWasm(plane, d.width, d.height, {
        concentrations_nm: concs,
        polarity: 'auto',
        constrain_bounds: constrain,
      })
      if (reqRef.current !== ticket) return
      setResult(res)
      u.notify(`EMSA Hill fit complete: Kd = ${fmt(res.fit.kd, 2)} nM (R² ${res.fit.r_squared.toFixed(3)})`)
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
    <div className="stack" data-testid="emsa-panel">
      <label className="stack">
        <small>Lane ligand concentrations (nM, comma-separated)</small>
        <input value={concText} onChange={(e) => setConcText(e.target.value)} aria-label="EMSA concentrations nM" />
      </label>
      <label className="row">
        Constrain 0–1 bounds
        <input type="checkbox" checked={constrain} onChange={(e) => setConstrain(e.target.checked)} />
      </label>
      <button type="button" className="primary" disabled={busy} onClick={() => void run()}>
        <Play size={13} /> {busy ? 'Fitting Hill Isotherm…' : 'Run EMSA Kd Fit (WASM)'}
      </button>
      {error && <small className="danger">{error}</small>}
      {result && (
        <>
          <MetricGrid
            items={[
              ['Kd (nM)', fmt(result.fit.kd, 2)],
              ['Hill n', fmt(result.fit.hill_n, 2)],
              ['R²', fmt(result.fit.r_squared, 4)],
              ['Bmax', fmt(result.fit.b_max, 3)],
            ]}
          />
          <MiniSvgCurve
            title="Hill Binding Isotherm"
            meta={`Kd ${fmt(result.fit.kd, 2)} nM`}
            xValues={result.lanes.map((l) => l.concentration_nm)}
            yValues={result.lanes.map((l) => l.bound_fraction)}
            fitYValues={result.lanes.map((l) => l.fitted_fraction)}
            ariaLabel="EMSA Hill binding curve"
          />
          <button
            type="button"
            className="secondary"
            onClick={() => {
              const payload = buildEmsaSigCurveHandoff(`${d.name} EMSA`, result)
              download('pixelogy-emsa-sigcurve.json', JSON.stringify(payload, null, 2))
              u.notify('Exported EMSA dose-response table (sigcurve-handoff-v1)')
            }}
          >
            <Upload size={13} /> Export Kd Table → SigCurve
          </button>
        </>
      )}
    </div>
  )
}

export function DigePanel({ v }: { v: Session }) {
  const { d, s, ch, u } = v
  const [testGel, setTestGel] = useState<{ name: string; pixels: Float64Array } | null>(null)
  const [minSnr, setMinSnr] = useState(3.0)
  const [fcThresh, setFcThresh] = useState(1.5)
  const [result, setResult] = useState<DigeResult | null>(null)
  const [usedSelfCompare, setUsedSelfCompare] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const reqRef = useRef(0)

  useEffect(() => {
    reqRef.current++
    setResult(null)
    setUsedSelfCompare(false)
    setError('')
    setBusy(false)
  }, [d, s.z, s.t, ch])

  async function pickTestGel(file: File) {
    try {
      const ds = await openSource(file)
      if (ds.width !== d.width || ds.height !== d.height) {
        throw Error(`Test gel (${ds.width}×${ds.height}) must match reference (${d.width}×${d.height}).`)
      }
      setTestGel({ name: file.name, pixels: activePlaneF64(ds, 0, 0) })
      u.notify(`Loaded comparison test gel: ${file.name}`)
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
    }
  }

  async function run() {
    const ticket = ++reqRef.current
    setError('')
    setBusy(true)
    try {
      const refPixels = activePlaneF64(d, s.z, ch)
      let testPixels: Float64Array
      let selfCompare = false
      if (testGel) {
        testPixels = testGel.pixels
      } else {
        // Use active Ch2 if multi-channel, else 2px shifted copy of active gel (clearly labeled)
        if (d.names.length >= 2) {
          const otherCh = ch === 0 ? 1 : 0
          testPixels = activePlaneF64(d, s.z, otherCh)
        } else {
          testPixels = new Float64Array(refPixels.length)
          for (let y = 0; y < d.height; y++) {
            const sy = clamp(y - 2, 0, d.height - 1)
            for (let x = 0; x < d.width; x++) {
              const sx = clamp(x - 2, 0, d.width - 1)
              testPixels[y * d.width + x] = refPixels[sy * d.width + sx]! * 1.1
            }
          }
          selfCompare = true
        }
      }
      const res = await runAnalyze2dPageDigeWasm(refPixels, testPixels, d.width, d.height, {
        params: {
          min_snr: minSnr,
          fold_change_threshold: fcThresh,
          alignment_mode: 'auto_affine',
        },
      })
      if (reqRef.current !== ticket) return
      setUsedSelfCompare(selfCompare)
      setResult(res)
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
    <div className="stack" data-testid="dige-panel">
      <div className="row">
        <button
          type="button"
          className="secondary grow"
          onClick={() => {
            const inp = document.createElement('input')
            inp.type = 'file'
            inp.accept = '.tif,.tiff,.png,.jpg,.gel'
            inp.onchange = () => {
              const f = inp.files?.[0]
              if (f) void pickTestGel(f)
            }
            inp.click()
          }}
        >
          {testGel ? `Test: ${testGel.name}` : 'Load Test Gel (Cy5)…'}
        </button>
      </div>
      <Slider name="Min SNR" min={1.5} max={8} step={0.5} value={minSnr} set={setMinSnr} />
      <Slider name="FC cutoff" min={1.2} max={4} step={0.1} value={fcThresh} set={setFcThresh} />
      <button type="button" className="primary" disabled={busy} onClick={() => void run()}>
        <Play size={13} /> {busy ? 'Matching 2D Spots…' : 'Run 2D-PAGE / DIGE (WASM)'}
      </button>
      {usedSelfCompare && (
        <DemoInputBadge label="Compared against 2 px shifted self-gel (load Test Gel above for 2-gel DIGE)" />
      )}
      {error && <small className="danger">{error}</small>}
      {result && (
        <MetricGrid
          items={[
            ['Matched Spots', String(result.summary.matched_count)],
            ['Match Rate', `${(result.summary.match_rate * 100).toFixed(1)}%`],
            ['Up / Down', `${result.summary.upregulated_count} / ${result.summary.downregulated_count}`],
            ['RMS Shift (px)', fmt(result.alignment.rms_residual_px, 2)],
          ]}
        />
      )}
    </div>
  )
}

export function CytokineArrayPanel({ v }: { v: Session }) {
  const { d, s, ch } = v
  const [rows, setRows] = useState(4)
  const [cols, setCols] = useState(6)
  const [spotRadius, setSpotRadius] = useState(5)
  const [result, setResult] = useState<CytokineArrayResult | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const reqRef = useRef(0)

  useEffect(() => {
    reqRef.current++
    setResult(null)
    setError('')
    setBusy(false)
  }, [d, s.z, s.t, ch])

  async function run() {
    const ticket = ++reqRef.current
    setError('')
    setBusy(true)
    try {
      const plane = activePlaneF64(d, s.z, ch)
      const res = await runAnalyzeCytokineArrayWasm(plane, d.width, d.height, {
        rows,
        cols,
        spot_radius_px: spotRadius,
        duplicate_axis: 'horizontal',
        positive_ref_spots: [
          [0, 0],
          [0, 1],
        ],
        polarity: 'auto',
      })
      if (reqRef.current !== ticket) return
      setResult(res)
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
    <div className="stack" data-testid="cytokine-panel">
      <div className="row">
        <label className="grow">
          Rows
          <input type="number" min={2} max={16} value={rows} onChange={(e) => setRows(Math.max(2, +e.target.value || 4))} />
        </label>
        <label className="grow">
          Cols
          <input type="number" min={2} max={24} value={cols} onChange={(e) => setCols(Math.max(2, +e.target.value || 6))} />
        </label>
      </div>
      <Slider name="Spot rad (px)" min={2} max={18} value={spotRadius} set={setSpotRadius} />
      <button type="button" className="primary" disabled={busy} onClick={() => void run()}>
        <Play size={13} /> {busy ? 'Quantifying Array…' : 'Run Cytokine Array (WASM)'}
      </button>
      {error && <small className="danger">{error}</small>}
      {result && (
        <>
          <MetricGrid
            items={[
              ['Analytes', String(result.analytes.length)],
              ['Grid Tilt', `${fmt(result.estimated_tilt_deg, 2)}°`],
              ['Median Dup CV', `${fmt(result.median_duplicate_cv_pct, 1)}%`],
              ['Pos Ref Mean', fmt(result.positive_ref_mean, 1)],
            ]}
          />
          {result.analytes.length > 0 && (
            <table>
              <thead>
                <tr>
                  <th>Analyte</th>
                  <th>Norm</th>
                  <th>CV%</th>
                </tr>
              </thead>
              <tbody>
                {result.analytes.slice(0, 6).map((a) => (
                  <tr key={a.analyte_id}>
                    <td>{a.label || a.analyte_id}</td>
                    <td className="mono">{fmt(a.normalized_signal, 2)}</td>
                    <td className="mono">{fmt(a.cv_pct, 1)}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </>
      )}
    </div>
  )
}

export function TlcPanel({ v }: { v: Session }) {
  const { d, s, ch } = v
  const [lanes, setLanes] = useState(4)
  const [minSnr, setMinSnr] = useState(2.5)
  const [result, setResult] = useState<TlcResult | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const reqRef = useRef(0)

  useEffect(() => {
    reqRef.current++
    setResult(null)
    setError('')
    setBusy(false)
  }, [d, s.z, s.t, ch])

  async function run() {
    const ticket = ++reqRef.current
    setError('')
    setBusy(true)
    try {
      const plane = activePlaneF64(d, s.z, ch)
      const res = await runAnalyzeTlcPlateWasm(plane, d.width, d.height, {
        expected_lanes: lanes,
        min_snr: minSnr,
        polarity: 'auto',
      })
      if (reqRef.current !== ticket) return
      setResult(res)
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
    <div className="stack" data-testid="tlc-panel">
      <Slider name="Lanes" min={1} max={12} value={lanes} set={setLanes} />
      <Slider name="Min SNR" min={1.5} max={8} step={0.5} value={minSnr} set={setMinSnr} />
      <button type="button" className="primary" disabled={busy} onClick={() => void run()}>
        <Play size={13} /> {busy ? 'Quantifying TLC…' : 'Run TLC Rf Quantifier (WASM)'}
      </button>
      {error && <small className="danger">{error}</small>}
      {result && (
        <>
          <MetricGrid
            items={[
              ['Total Spots', String(result.total_spots)],
              ['Span (px)', fmt(result.migration_span_px, 1)],
              ['Origin Y', fmt(result.y_origin, 0)],
              ['Front Y', fmt(result.y_front, 0)],
            ]}
          />
          {result.lanes.some((l) => l.spots.length > 0) && (
            <table>
              <thead>
                <tr>
                  <th>Lane</th>
                  <th>Rf</th>
                  <th>Area %</th>
                </tr>
              </thead>
              <tbody>
                {result.lanes
                  .flatMap((ln) => ln.spots.slice(0, 2).map((sp) => ({ lane: ln.lane_index + 1, sp })))
                  .slice(0, 8)
                  .map(({ lane, sp }, idx) => (
                    <tr key={idx}>
                      <td>L{lane}</td>
                      <td className="mono">{fmt(sp.rf, 3)}</td>
                      <td className="mono">{fmt(sp.relative_area_pct, 1)}%</td>
                    </tr>
                  ))}
              </tbody>
            </table>
          )}
        </>
      )}
    </div>
  )
}

// ===========================================================================
// Mode 2: Fluorescence & 3D V2 Sub-Assays
// (RL Deconvolution, 3D Objects, FRAP, RNAscope/FISH [RUO], FLIM, SMLM)
// ===========================================================================

export function DeconvPanel({ v }: { v: Session }) {
  const { d, s, ch, u } = v
  const is3d = d.planes.length > 1
  const [psfKind, setPsfKind] = useState<'gaussian2d' | 'gaussian3d' | 'gibson_lanni3d'>(
    is3d ? 'gibson_lanni3d' : 'gaussian2d',
  )
  const [iterations, setIterations] = useState(12)
  const [tvLambda, setTvLambda] = useState(0.002)
  const [sigmaPx, setSigmaPx] = useState(1.4)
  const [na, setNa] = useState(1.4)
  const [boundary, setBoundary] = useState<BoundaryMode>('reflective')
  const [result, setResult] = useState<{
    res: DeconvWasmResult
    z: number
    ch: number
    downsampleNote?: string
  } | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const reqRef = useRef(0)

  useEffect(() => {
    reqRef.current++
    setResult(null)
    setError('')
    setBusy(false)
  }, [d, s.z, s.t, ch])

  async function run() {
    const ticket = ++reqRef.current
    setError('')
    setBusy(true)
    const runZ = s.z
    const runCh = ch
    try {
      const effPx = effectivePixelSize(d, s)
      const effPz = effectivePixelSizeZ(d)
      let res: DeconvWasmResult
      let downsampleNote: string | undefined
      if (is3d && psfKind !== 'gaussian2d') {
        const stack = activeZStackF64(d, runCh)
        if (stack.downsampled) {
          downsampleNote = `Box-filtered ${stack.scaleX.toFixed(2)}x${stack.scaleY.toFixed(2)} (${stack.width}x${stack.height}); XY spacing scaled`
        }
        if (psfKind === 'gibson_lanni3d' && (effPx == null || effPz == null)) {
          throw Error(
            effPx == null
              ? 'Gibson-Lanni 3D PSF requires calibrated XY pixel size and Z-step spacing, or switch to Gaussian PSF.'
              : 'Gibson-Lanni 3D PSF requires real Z-step calibration (calibration.size_z missing in metadata); switch to Gaussian 3D PSF.',
          )
        }
        const psf: PsfSpec =
          psfKind === 'gibson_lanni3d'
            ? {
                kind: 'gibson_lanni3d',
                size_x: 9,
                size_y: 9,
                size_z: Math.min(7, stack.depth | 1),
                na,
                wavelength_nm: 520,
                ni: 1.515,
                ns: 1.33,
                dx_um: effPx! * stack.scaleX,
                dy_um: effPx! * stack.scaleY,
                dz_um: effPz!,
              }
            : {
                kind: 'gaussian3d',
                size_x: 7,
                size_y: 7,
                size_z: 5,
                sigma_x: Math.max(0.25, sigmaPx / stack.scaleX),
                sigma_y: Math.max(0.25, sigmaPx / stack.scaleY),
                sigma_z: 1.0,
              }
        res = await runDeconv3dWasm(stack.volume, stack.width, stack.height, stack.depth, psf, {
          iterations,
          tv_lambda: tvLambda,
          boundary,
        })
      } else {
        const plane = activePlaneF64(d, runZ, runCh)
        res = await runDeconv2dWasm(
          plane,
          d.width,
          d.height,
          { kind: 'gaussian2d', size_x: 9, size_y: 9, sigma_x: sigmaPx, sigma_y: sigmaPx },
          { iterations, tv_lambda: tvLambda, boundary },
        )
      }
      if (reqRef.current !== ticket) return
      setResult({ res, z: runZ, ch: runCh, downsampleNote })
      u.notify(
        `RL Deconv complete (${res.report.iterations_run} iters · ${res.report.sharpening_ratio.toFixed(2)}× sharpening)`,
      )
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

  function applyRestored() {
    if (!result) return
    if (result.res.report.width !== d.width || result.res.report.height !== d.height) {
      u.notify('3D preview was downsampled; run Gaussian 2D on full slice to preview restored pixels.')
      return
    }
    const nextPlanes: Samples[][] = v.source.planes.map((slice, zi) =>
      zi === result.z
        ? slice.map((p, ci) => (ci === result.ch ? new Float32Array(result.res.restoredF32) : p))
        : slice,
    )
    v.applyPreprocess(`RL Deconv (${result.res.report.iterations_run} iters)`, nextPlanes)
    u.notify(`Applied non-destructive RL deconvolved plane (Z ${result.z + 1}, Ch ${result.ch + 1})`)
  }

  return (
    <div className="stack" data-testid="deconv-panel">
      <label className="row">
        PSF model
        <select
          aria-label="PSF model"
          value={psfKind}
          onChange={(e) => setPsfKind(e.target.value as typeof psfKind)}
        >
          <option value="gaussian2d">Gaussian 2D (Slice)</option>
          {is3d && <option value="gaussian3d">Gaussian 3D (Z-Stack)</option>}
          {is3d && <option value="gibson_lanni3d">Gibson–Lanni 3D PSF</option>}
        </select>
      </label>
      {psfKind === 'gibson_lanni3d' ? (
        <Slider name="Obj. NA" min={0.5} max={1.49} step={0.05} value={na} set={setNa} />
      ) : (
        <Slider name="PSF σ (px)" min={0.6} max={4.0} step={0.1} value={sigmaPx} set={setSigmaPx} />
      )}
      <Slider name="Iterations" min={3} max={40} value={iterations} set={setIterations} />
      <Slider name="TV λ" min={0} max={0.05} step={0.001} value={tvLambda} set={setTvLambda} />
      <label className="row">
        Boundary
        <select value={boundary} onChange={(e) => setBoundary(e.target.value as BoundaryMode)}>
          <option value="reflective">Reflective</option>
          <option value="reflective_taper">Reflective Taper</option>
          <option value="zero_pad">Zero Pad</option>
        </select>
      </label>
      <button type="button" className="primary" disabled={busy} onClick={() => void run()}>
        <Play size={13} /> {busy ? 'Deconvolving WASM…' : 'Run RL Deconvolution (WASM)'}
      </button>
      {error && <small className="danger">{error}</small>}
      {result?.downsampleNote && <DemoInputBadge label={result.downsampleNote} />}
      {result && (
        <>
          <MetricGrid
            items={[
              ['Sharpening', `${fmt(result.res.report.sharpening_ratio, 2)}×`],
              ['Flux Err', `${(Math.abs(result.res.report.flux_relative_error) * 100).toFixed(3)}%`],
              ['Final Peak', fmt(result.res.report.final_peak, 1)],
              ['Iters Run', String(result.res.report.iterations_run)],
            ]}
          />
          {result.res.report.history.length > 1 && (
            <MiniSvgCurve
              title="RL Peak Sharpening Trajectory"
              meta={`${result.res.report.iterations_run} iters`}
              xValues={result.res.report.history.map((h) => h.iteration)}
              yValues={result.res.report.history.map((h) => h.peak_intensity)}
              ariaLabel="RL deconvolution convergence"
            />
          )}
          <div className="row">
            {result.res.report.depth === 1 && result.res.report.width === d.width && (
              <button type="button" className="secondary grow" onClick={applyRestored}>
                Apply Non-Destructive
              </button>
            )}
            {v.preprocessLabel && (
              <button type="button" className="secondary" onClick={v.resetPreprocess}>
                <RotateCcw size={12} /> Raw
              </button>
            )}
          </div>
        </>
      )}
    </div>
  )
}

export function Objects3dPanel({ v }: { v: Session }) {
  const { d, s, ch } = v
  const [method, setMethod] = useState<ThresholdMethod3d>('otsu')
  const [watershed, setWatershed] = useState(true)
  const [minVoxels, setMinVoxels] = useState(12)
  const [result, setResult] = useState<Objects3dWasmResult | null>(null)
  const [downsampleNote, setDownsampleNote] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const reqRef = useRef(0)

  const effPx = effectivePixelSize(d, s)
  const effPz = effectivePixelSizeZ(d)
  const has3dCal = effPx != null && effPz != null
  const volUnit = has3dCal ? 'µm³' : 'px³'
  const areaUnit = has3dCal ? 'µm²' : 'px²'
  const colUnit = has3dCal ? 'um' : 'px'

  useEffect(() => {
    reqRef.current++
    setResult(null)
    setDownsampleNote(null)
    setError('')
    setBusy(false)
  }, [d, s.z, s.t, ch, effPx, effPz])

  async function run() {
    const ticket = ++reqRef.current
    setError('')
    setBusy(true)
    try {
      const stack = activeZStackF64(d, ch)
      const voxelSizeUm: [number, number, number] = has3dCal
        ? [effPx! * stack.scaleX, effPx! * stack.scaleY, effPz!]
        : [stack.scaleX, stack.scaleY, 1.0]
      const scaledMinVoxels = scaleMinVoxelCountForStack(
        minVoxels,
        stack.scaleX,
        stack.scaleY,
        stack.downsampled,
      )
      const res = await runSegmentObjects3dWasm(stack.volume, stack.width, stack.height, stack.depth, {
        voxel_size_um: voxelSizeUm,
        threshold_method: method,
        use_watershed: watershed,
        min_voxel_count: scaledMinVoxels,
      })
      if (reqRef.current !== ticket) return
      setDownsampleNote(
        stack.downsampled
          ? `Box-filtered ${stack.scaleX.toFixed(2)}x${stack.scaleY.toFixed(2)} (${stack.width}x${stack.height}); XY spacing & min voxels (${scaledMinVoxels}) scaled`
          : null,
      )
      setResult(res)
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
    <div className="stack" data-testid="objects3d-panel">
      <label className="row">
        Threshold
        <select value={method} onChange={(e) => setMethod(e.target.value as ThresholdMethod3d)}>
          <option value="otsu">Otsu</option>
          <option value="yen">Yen</option>
          <option value="triangle">Triangle</option>
          <option value="li">Li</option>
        </select>
      </label>
      <Slider name="Min voxels" min={4} max={200} value={minVoxels} set={setMinVoxels} />
      <label className="row">
        3D Watershed split
        <input type="checkbox" checked={watershed} onChange={(e) => setWatershed(e.target.checked)} />
      </label>
      {!has3dCal && (
        <small className="amber">
          {effPx == null
            ? 'Uncalibrated stack: volumes and areas are reported in pixel/voxel units (set scale via Line ROI and load Z-calibrated metadata for µm³).'
            : 'Missing Z-step calibration (calibration.size_z): reporting voxel units (px³) rather than fabricating isotropic/anisotropic dz.'}
        </small>
      )}
      <button type="button" className="primary" disabled={busy} onClick={() => void run()}>
        <Play size={13} /> {busy ? 'Segmenting 3D Volume…' : 'Segment 3D Objects (WASM)'}
      </button>
      {downsampleNote && <DemoInputBadge label={downsampleNote} />}
      {error && <small className="danger">{error}</small>}
      {result && (
        <>
          <MetricGrid
            items={[
              ['3D Objects', String(result.report.object_count)],
              ['Threshold', fmt(result.report.threshold_used, 1)],
              [
                `Mean Vol (${volUnit})`,
                fmt(
                  result.report.objects.length
                    ? result.report.objects.reduce((a, o) => a + o.volume_um3, 0) /
                        result.report.objects.length
                    : 0,
                  1,
                ),
              ],
              [
                'Mean Sphericity',
                fmt(
                  result.report.objects.length
                    ? result.report.objects.reduce((a, o) => a + o.sphericity, 0) /
                        result.report.objects.length
                    : 0,
                  3,
                ),
              ],
            ]}
          />
          {result.report.objects.length > 0 && (
            <>
              <table>
                <thead>
                  <tr>
                    <th>ID</th>
                    <th>Vol {volUnit}</th>
                    <th>Surf {areaUnit}</th>
                    <th>Spher.</th>
                  </tr>
                </thead>
                <tbody>
                  {result.report.objects.slice(0, 6).map((o) => (
                    <tr key={o.label_id}>
                      <td>#{o.label_id}</td>
                      <td className="mono">{fmt(o.volume_um3, 1)}</td>
                      <td className="mono">{fmt(o.surface_area_um2, 1)}</td>
                      <td className="mono">{fmt(o.sphericity, 2)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <button
                type="button"
                className="secondary"
                onClick={() => {
                  download(
                    'pixelogy-3d-objects.tsv',
                    [
                      `LabelID\tVoxels\tVolume_${colUnit}3\tSurfaceArea_${colUnit}2\tSphericity\tEquivDiam_${colUnit}\tElongation`,
                      ...result.report.objects.map((o) =>
                        [
                          o.label_id,
                          o.voxel_count,
                          o.volume_um3,
                          o.surface_area_um2,
                          o.sphericity,
                          o.equiv_diameter_um,
                          o.elongation,
                        ].join('\t'),
                      ),
                    ].join('\n'),
                  )
                }}
              >
                <Download size={13} /> Export 3D MorphoLibJ TSV
              </button>
            </>
          )}
        </>
      )}
    </div>
  )
}

export function FrapPanel({ v }: { v: Session }) {
  const { d, s, ch, u } = v
  const [bleachIdx, setBleachIdx] = useState(5)
  const [report, setReport] = useState<FrapReport | null>(null)
  const [usedDemo, setUsedDemo] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const reqRef = useRef(0)

  useEffect(() => {
    reqRef.current++
    setReport(null)
    setUsedDemo(false)
    setError('')
    setBusy(false)
  }, [d, s.z, s.t, ch])

  async function run(forceDemo = false) {
    const ticket = ++reqRef.current
    setError('')
    setBusy(true)
    try {
      if (forceDemo) {
        const demo = buildDemoFrapTraces()
        const rep = await runFrapTracesWasm(demo.timeS, demo.bleach, {
          reference: demo.reference,
          background: demo.background,
          params: { bleach_frame_idx: bleachIdx, full_scale_normalize: true },
        })
        if (reqRef.current !== ticket) return
        setUsedDemo(true)
        setReport(rep)
        return
      }
      const tps = d.timepoints
      if (!tps || tps.length < 10) {
        throw Error(
          'FRAP stack analysis requires a time-lapse with >= 10 frames. Load a FRAP time-lapse or click Run Synthetic Demo.',
        )
      }
      const selectedRoi = s.rois[v.selected]
      const bleachRoi =
        selectedRoi && selectedRoi.kind !== 'Line' && !selectedRoi.background
          ? selectedRoi
          : s.rois.find((r) => r.kind !== 'Line' && !r.background)
      if (!bleachRoi) {
        throw Error(
          'Draw or select a bleach ROI on the canvas first (no hardcoded center circle is substituted).',
        )
      }
      const nFrames = Math.min(tps.length, 60)
      const w = d.width
      const h = d.height
      const flat = new Float32Array(nFrames * w * h)
      const dtS = (d.dtHours ?? 1 / 3600) * 3600
      const timeS = new Float64Array(nFrames)
      for (let t = 0; t < nFrames; t++) {
        timeS[t] = t * dtS
        const plane = tps[t]![clamp(s.z, 0, tps[t]!.length - 1)]![ch]!
        flat.set(plane, t * w * h)
      }
      const bleachMask = rasterizeRoiMask(bleachRoi, w, h)
      if (!bleachMask.some((px) => px > 0)) {
        throw Error('Selected bleach ROI covers 0 pixels inside the image.')
      }
      const bgRoi = s.rois.find((r) => r.kind !== 'Line' && r.background)
      const bgMask = bgRoi ? rasterizeRoiMask(bgRoi, w, h) : undefined
      const rep = await runFrapStackWasm(flat, nFrames, w, h, timeS, bleachMask, {
        backgroundMask: bgMask,
        params: { bleach_frame_idx: clamp(bleachIdx, 1, nFrames - 4) },
      })
      if (reqRef.current !== ticket) return
      setUsedDemo(false)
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
    <div className="stack" data-testid="frap-panel">
      <Slider name="Bleach frame" min={1} max={12} value={bleachIdx} set={setBleachIdx} />
      <div className="row">
        <button type="button" className="primary grow" disabled={busy} onClick={() => void run(false)}>
          <Play size={13} /> {busy ? 'Fitting FRAP Recovery…' : 'Run FRAP Recovery Fit (WASM)'}
        </button>
        <button type="button" className="secondary" disabled={busy} onClick={() => void run(true)}>
          Run Synthetic Demo
        </button>
      </div>
      {usedDemo && (
        <DemoInputBadge label="DEMO (Synthetic): Phair FRAP recovery trace (not measured from active image)" />
      )}
      {error && <small className="danger">{error}</small>}
      {report && (
        <>
          <MetricGrid
            items={[
              ['Mobile Mf', `${(report.mobile_fraction * 100).toFixed(1)}%`],
              ['t½ (s)', fmt(report.t_half_s, 2)],
              ['Model', report.preferred_model === 'single_exponential' ? 'Single-Exp' : 'Bi-Exp'],
              ['R²', fmt(report.single_exp.r_squared, 4)],
            ]}
          />
          <MiniSvgCurve
            title="FRAP Double-Normalized Recovery"
            meta={`Mf ${(report.mobile_fraction * 100).toFixed(1)}% · t½ ${fmt(report.t_half_s, 2)}s`}
            xValues={report.time_s}
            yValues={report.full_scale_normalized}
            fitYValues={report.fitted_curve}
            ariaLabel="FRAP recovery curve"
          />
          <button
            type="button"
            className="secondary"
            onClick={() => {
              const title = usedDemo ? `${d.name} FRAP (Synthetic Demo)` : `${d.name} FRAP`
              const envelope = buildFrapSigCurveHandoff(title, report)
              const payload = usedDemo ? { ...envelope, synthetic: true } : envelope
              download('pixelogy-frap-sigcurve.json', JSON.stringify(payload, null, 2))
              u.notify('Exported FRAP recovery curve (sigcurve-handoff-v1)')
            }}
          >
            <Upload size={13} /> Export → SigCurve JSON
          </button>
        </>
      )}
    </div>
  )
}

export function FishPanel({ v }: { v: Session }) {
  const { d, s } = v
  const [nucCh, setNucCh] = useState(s.nuclear)
  const [probe1Ch, setProbe1Ch] = useState(() => (d.names.length > 1 ? 1 : 0))
  const [probe2Ch, setProbe2Ch] = useState(() => (d.names.length > 2 ? 2 : -1))
  const [minSnr, setMinSnr] = useState(3.0)
  const [report, setReport] = useState<FishDotsReport | null>(null)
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
      const pxScale = effPx ?? 1.0
      const slice = d.planes[s.z] ?? d.planes[0]!
      const nucPlane = slice[clamp(nucCh, 0, slice.length - 1)]!
      const seg = await runSegmentationWasm(nucPlane, d.width, d.height, {
        pixel_size_um: pxScale,
        watershed: { min_area_px: 10, threshold_method: 'otsu' },
      })
      if (reqRef.current !== ticket) return
      const p1 = activePlaneF32(d, s.z, clamp(probe1Ch, 0, slice.length - 1))
      const p2 = probe2Ch >= 0 && probe2Ch < slice.length ? activePlaneF32(d, s.z, probe2Ch) : undefined
      const rep = await runFishDotsWasm(seg.nucleiLabels, p1, d.width, d.height, {
        secondaryProbe: p2,
        params: { pixel_size_um: pxScale, min_snr: minSnr },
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
    <div className="stack" data-testid="fish-panel">
      <RuoBanner notice={report?.ruo_notice} />
      <div className="row channel-pair">
        <label className="grow">
          Nuclei
          <select value={clamp(nucCh, 0, d.names.length - 1)} onChange={(e) => setNucCh(+e.target.value)}>
            {d.names.map((n, i) => (
              <option key={i} value={i}>
                {n}
              </option>
            ))}
          </select>
        </label>
        <label className="grow">
          Probe 1
          <select value={clamp(probe1Ch, 0, d.names.length - 1)} onChange={(e) => setProbe1Ch(+e.target.value)}>
            {d.names.map((n, i) => (
              <option key={i} value={i}>
                {n}
              </option>
            ))}
          </select>
        </label>
      </div>
      {d.names.length >= 2 && (
        <label className="row">
          Dual Probe (CEP17)
          <select value={probe2Ch} onChange={(e) => setProbe2Ch(+e.target.value)}>
            <option value={-1}>Single-probe RNAscope</option>
            {d.names.map((n, i) => (
              <option key={i} value={i}>
                {n}
              </option>
            ))}
          </select>
        </label>
      )}
      <Slider name="Min SNR" min={2} max={8} step={0.2} value={minSnr} set={setMinSnr} />
      <button type="button" className="primary" disabled={busy} onClick={() => void run()}>
        <Play size={13} /> {busy ? 'Counting FISH Puncta…' : 'Run RNAscope / FISH (WASM)'}
      </button>
      {error && <small className="danger">{error}</small>}
      {report && (
        <>
          <MetricGrid
            items={[
              ['Cells', String(report.cell_count)],
              ['Dots / Cell', fmt(report.mean_dots_per_cell, 2)],
              ['RNAscope H', fmt(report.rnascope_h_score, 1)],
              [
                'HER2/CEP17',
                report.dual_probe?.her2_cep17_total_ratio != null
                  ? fmt(report.dual_probe.her2_cep17_total_ratio, 2)
                  : 'Single',
              ],
            ]}
          />
          {report.dual_probe && (
            <small className="mono">
              Class: {report.dual_probe.research_classification} · Rearranged:{' '}
              {report.dual_probe.rearranged_cell_pct.toFixed(1)}%
            </small>
          )}
        </>
      )}
    </div>
  )
}

export function FlimPanel() {
  const [freqMhz, setFreqMhz] = useState(80)
  const [phasor, setPhasor] = useState<FlimPhasorWasmResult | null>(null)
  const [decay, setDecay] = useState<FlimDecayReport | null>(null)
  const [usedDemo, setUsedDemo] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const reqRef = useRef(0)

  async function runReal() {
    setError(
      'No TCSPC FLIM time-bin decay stack loaded on the active image. Load a TCSPC lifetime stack or click Run Synthetic Demo.',
    )
    setPhasor(null)
    setDecay(null)
    setUsedDemo(false)
  }

  async function runSyntheticDemo() {
    const ticket = ++reqRef.current
    setError('')
    setBusy(true)
    try {
      const demo = buildDemoFlimData()
      const [ph, dec] = await Promise.all([
        runFlimPhasorWasm(demo.decayStack, demo.timeBins, demo.width, demo.height, {
          params: { freq_mhz: freqMhz, dt_ns: 0.2, two_component_tau_ns: [1.2, 3.8] },
        }),
        runFlimDecayWasm(demo.timeNs, demo.counts, { weighting: 'poisson' }),
      ])
      if (reqRef.current !== ticket) return
      setUsedDemo(true)
      setPhasor(ph)
      setDecay(dec)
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
    <div className="stack" data-testid="flim-panel">
      <Slider name="Laser MHz" min={20} max={120} step={10} value={freqMhz} set={setFreqMhz} />
      <div className="row">
        <button type="button" className="primary grow" disabled={busy} onClick={() => void runReal()}>
          <Play size={13} /> Run FLIM Phasor &amp; Decay (WASM)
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
      {usedDemo && phasor && (
        <DemoInputBadge label="DEMO (Synthetic): 2-component TCSPC stack (1.2 ns + 3.8 ns)" />
      )}
      {error && <small className="danger">{error}</small>}
      {phasor && decay && (
        <>
          <MetricGrid
            items={[
              ['τ_φ / τ_m (ns)', `${fmt(phasor.report.mean_tau_phi_ns, 2)} / ${fmt(phasor.report.mean_tau_m_ns, 2)}`],
              ['Phasor (g, s)', `${fmt(phasor.report.mean_g, 2)}, ${fmt(phasor.report.mean_s, 2)}`],
              ['τ_int (ns)', fmt(decay.tau_int_ns, 2)],
              ['χ²_r / R²', `${fmt(decay.reduced_chi2, 2)} / ${fmt(decay.r_squared, 3)}`],
            ]}
          />
          <div className="sci-chart">
            <div className="row">
              <small>Universal Semicircle Phasor Plot</small>
              <small className="mono">{decay.preferred_model === 'bi_exponential' ? 'Bi-Exp' : 'Single-Exp'}</small>
            </div>
            <svg viewBox="0 0 220 118" style={{ width: '100%', height: 112 }} aria-label="FLIM universal semicircle phasor plot">
              <line x1="16" y1="102" x2="204" y2="102" stroke="var(--rim)" />
              <path
                d="M 16 102 A 94 94 0 0 1 204 102"
                fill="none"
                stroke="var(--sub)"
                strokeDasharray="3 2"
                strokeWidth="1.2"
              />
              {phasor.report.two_component && (
                <line
                  x1={16 + phasor.report.two_component.component1_phasor[0] * 188}
                  y1={102 - phasor.report.two_component.component1_phasor[1] * 188}
                  x2={16 + phasor.report.two_component.component2_phasor[0] * 188}
                  y2={102 - phasor.report.two_component.component2_phasor[1] * 188}
                  stroke="var(--amber)"
                  strokeWidth="1.2"
                />
              )}
              <circle
                cx={16 + clamp(phasor.report.photon_weighted_g, 0, 1) * 188}
                cy={102 - clamp(phasor.report.photon_weighted_s, 0, 0.55) * 188}
                r={4.5}
                fill="var(--focus)"
              />
              <text x="16" y="114" fontSize="8" fill="var(--muted)">
                g=0
              </text>
              <text x="204" y="114" fontSize="8" fill="var(--muted)" textAnchor="end">
                g=1
              </text>
            </svg>
          </div>
          <button
            type="button"
            className="secondary"
            onClick={() => {
              download(
                usedDemo ? 'pixelogy-flim-demo.json' : 'pixelogy-flim-report.json',
                JSON.stringify({ synthetic: usedDemo, phasor: phasor.report, decay }, null, 2),
              )
            }}
          >
            <Download size={13} /> Export FLIM JSON
          </button>
        </>
      )}
    </div>
  )
}

export function SmlmPanel({ v }: { v: Session }) {
  const { d, s, ch } = v
  const [epsNm, setEpsNm] = useState(55)
  const [minPts, setMinPts] = useState(8)
  const [dbscan, setDbscan] = useState<SmlmDbscanWasmResult | null>(null)
  const [frc, setFrc] = useState<SmlmFrcReport | null>(null)
  const [usedDemo, setUsedDemo] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const reqRef = useRef(0)

  useEffect(() => {
    reqRef.current++
    setDbscan(null)
    setFrc(null)
    setUsedDemo(false)
    setError('')
    setBusy(false)
  }, [d, s.z, s.t, ch])

  async function run(forceDemo = false) {
    const ticket = ++reqRef.current
    setError('')
    setBusy(true)
    try {
      let xNm: Float64Array
      let yNm: Float64Array
      if (forceDemo) {
        const demo = buildDemoSmlmCoords()
        xNm = demo.xNm
        yNm = demo.yNm
      } else {
        const effPx = effectivePixelSize(d, s)
        if (effPx == null) {
          throw Error(
            'SMLM DBSCAN/FRC requires calibrated pixel size (set scale via Line ROI to convert px to nm) or click Run Synthetic Demo.',
          )
        }
        const pxNm = effPx * 1000
        const plane = activePlaneF32(d, s.z, ch)
        const pts = await runDetectPunctaWasm(plane, d.width, d.height, { min_snr: 3.0 })
        if (reqRef.current !== ticket) return
        if (pts.length < minPts) {
          setUsedDemo(false)
          setDbscan(null)
          setFrc(null)
          setError(
            `Detected ${pts.length} localizations on active image (minimum ${minPts} required for clustering; no synthetic fallback substituted).`,
          )
          return
        }
        xNm = Float64Array.from(pts.map((p) => p.x * pxNm))
        yNm = Float64Array.from(pts.map((p) => p.y * pxNm))
      }
      const [db, fr] = await Promise.all([
        runSmlmDbscanWasm(xNm, yNm, { params: { eps_nm: epsNm, min_pts: minPts } }),
        runSmlmFrcWasm(xNm, yNm, { pixel_size_nm: 15, threshold: 1 / 7, seed: 42 }),
      ])
      if (reqRef.current !== ticket) return
      setUsedDemo(forceDemo)
      setDbscan(db)
      setFrc(fr)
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
    <div className="stack" data-testid="smlm-panel">
      <Slider name="DBSCAN ε (nm)" min={15} max={250} step={5} value={epsNm} set={setEpsNm} />
      <Slider name="Min pts" min={3} max={30} value={minPts} set={setMinPts} />
      <div className="row">
        <button type="button" className="primary grow" disabled={busy} onClick={() => void run(false)}>
          <Play size={13} /> {busy ? 'Clustering SMLM…' : 'Run DBSCAN & FRC (WASM)'}
        </button>
        <button type="button" className="secondary" disabled={busy} onClick={() => void run(true)}>
          Run Synthetic Demo
        </button>
      </div>
      {usedDemo && (
        <DemoInputBadge label="DEMO (Synthetic): STORM/PALM nanocluster localizations (nm)" />
      )}
      {error && <small className="danger">{error}</small>}
      {dbscan && frc && (
        <>
          <MetricGrid
            items={[
              ['Clusters', String(dbscan.report.cluster_count)],
              ['Clustered %', `${fmt(dbscan.report.clustered_pct, 1)}%`],
              ['Mean Rg (nm)', fmt(dbscan.report.mean_radius_of_gyration_nm, 1)],
              ['FRC Res (nm)', fmt(frc.resolution_nm, 1)],
            ]}
          />
          {frc.curve.length > 2 && (
            <MiniSvgCurve
              title="Fourier Ring Correlation (1/7 cutoff)"
              meta={`${fmt(frc.resolution_nm, 1)} nm`}
              xValues={frc.curve.map((c) => c.spatial_freq_per_nm)}
              yValues={frc.curve.map((c) => c.frc_smoothed)}
              thresholdY={frc.threshold}
              ariaLabel="SMLM FRC resolution curve"
            />
          )}
          <button
            type="button"
            className="secondary"
            onClick={() => {
              download(
                usedDemo ? 'pixelogy-smlm-demo.json' : 'pixelogy-smlm-report.json',
                JSON.stringify({ synthetic: usedDemo, dbscan: dbscan.report, frc }, null, 2),
              )
            }}
          >
            <Download size={13} /> Export SMLM JSON
          </button>
        </>
      )}
    </div>
  )
}
