import { useEffect, useRef, useState } from 'react'
import {
  runArenaBehaviorWasm,
  runBeatKineticsWasm,
  runCasaMotilityStackWasm,
  runCometAssayWasm,
  runContactAngleWasm,
  runDendriticSpinesWasm,
  runEmMitochondriaWasm,
  runFftDSpacingWasm,
  runFrangiVesselness2dWasm,
  runFrangiVesselness3dWasm,
  runIvisFluxWasm,
  runMicroCtBoneWasm,
  runMicrofluidicDropletsWasm,
  runMiniscopeCnmfWasm,
  runMyelinGRatioWasm,
  runPlantMorphologyWasm,
  runSegmentationWasm,
  runTumorVolume3dWasm,
  runVesiclesNanoparticlesWasm,
  type ArenaBehaviorWasmResult,
  type ArenaZone,
  type BeatKineticsReport,
  type BeatWaveformMode,
  type CasaReport,
  type CometAssayWasmResult,
  type CometTailDirection,
  type ContactAngleReport,
  type DendriticSpineReport,
  type EmMitoReport,
  type FftDSpacingWasmResult,
  type IvisFluxReport,
  type IvisRoiSpec,
  type MicroCtBoneReport,
  type MicrofluidicDropletWasmResult,
  type MiniscopeCnmfWasmResult,
  type MyelinGRatioReport,
  type PlantMorphologyWasmResult,
  type TumorVolume3dReport,
  type VesselnessWasmResult,
  type VesicleNanoparticleWasmResult,
} from '@pixelogy/data'
import { Download, Play, Plus, RotateCcw, Trash2, Upload } from 'lucide-react'
import type { Session } from '../studio'
import {
  download,
  effectivePixelSize,
  effectivePixelSizeZ,
  stats,
  type Samples,
} from '../lib/model'
import {
  activePlaneF32,
  activePlaneF64,
  activeRgb255,
  activeTimeStackF32,
  activeZStackF64,
  buildDemoArenaStack,
  buildDemoDendriteMask,
  buildDemoMicroCtVolume,
  buildIvisSigCurveHandoff,
  defaultArenaZones,
  roiToIvisGeometry,
} from '../lib/v2-assays'
import { Slider } from './Range'
import { Toggle } from './Shell'
import { DemoInputBadge, MetricGrid, MiniSvgCurve, RuoBanner } from './V2AssayChrome'

const fmt = (v: number | null | undefined, d = 2) =>
  v != null && Number.isFinite(v) ? v.toFixed(d) : 'N/A'

// ===========================================================================
// Mode 6: Live, Kinetics & Behavior V2 Sub-Assays
// (Miniscope CNMF-lite, Beat Frequency, Overhead Arena Behavior, CASA Motility)
// ===========================================================================

function timeStackDemoLabel(reason?: 'z_slices' | 'single_frame'): string {
  return reason === 'z_slices'
    ? '3D Z-slices repurposed as time frames (open a multi-frame time-lapse or video for real kinetics)'
    : 'Single 2D frame input (open a multi-frame time-lapse stack or video for temporal kinetics)'
}

export function MiniscopeCnmfPanel({ v }: { v: Session }) {
  const { d, s, ch, setAdvancedOverlay } = v
  const [maxComp, setMaxComp] = useState(8)
  const [radiusPx, setRadiusPx] = useState(5)
  const [result, setResult] = useState<MiniscopeCnmfWasmResult | null>(null)
  const [demoLabel, setDemoLabel] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const mountedRef = useRef(true)
  const reqRef = useRef(0)

  useEffect(() => {
    reqRef.current++
    setResult(null)
    setDemoLabel(null)
    setError('')
    setBusy(false)
    setAdvancedOverlay((prev) => ({ ...prev, miniscope: undefined }))
  }, [d, s.z, s.t, ch, setAdvancedOverlay])

  useEffect(() => {
    mountedRef.current = true
    return () => {
      mountedRef.current = false
      reqRef.current++
      setAdvancedOverlay((prev) => ({ ...prev, miniscope: undefined }))
    }
  }, [setAdvancedOverlay])

  async function run() {
    const ticket = ++reqRef.current
    setError('')
    setBusy(true)
    try {
      const stack = activeTimeStackF32(d, s.z, ch, 96, 48)
      const res = await runMiniscopeCnmfWasm(stack.frames, stack.frameCount, stack.width, stack.height, {
        max_components: maxComp,
        neuron_radius_px: radiusPx,
        min_corr: 0.2,
        min_pnr: 1.5,
      })
      if (!mountedRef.current || reqRef.current !== ticket) return
      setDemoLabel(stack.isDemo ? timeStackDemoLabel(stack.demoReason) : null)
      setResult(res)
      setAdvancedOverlay((prev) => ({
        ...prev,
        miniscope: { components: res.report.components, width: stack.width, height: stack.height },
      }))
    } catch (err) {
      if (mountedRef.current && reqRef.current === ticket) {
        setError(err instanceof Error ? err.message : String(err))
      }
    } finally {
      if (mountedRef.current && reqRef.current === ticket) {
        setBusy(false)
      }
    }
  }

  return (
    <div className="stack" data-testid="miniscope-panel">
      <Slider name="Max cells" min={2} max={25} value={maxComp} set={setMaxComp} />
      <Slider name="Radius px" min={2} max={14} value={radiusPx} set={setRadiusPx} />
      <button type="button" className="primary" disabled={busy} onClick={() => void run()}>
        <Play size={13} /> {busy ? 'Extracting Footprints…' : 'Run Miniscope CNMF-lite (WASM)'}
      </button>
      {demoLabel && <DemoInputBadge label={demoLabel} />}
      {error && <small className="danger">{error}</small>}
      {result && (
        <>
          <MetricGrid
            items={[
              ['Components', String(result.report.component_count)],
              ['Explained Var', `${(result.report.explained_variance_ratio * 100).toFixed(1)}%`],
              ['Frames', String(result.report.frame_count)],
              ['Iters', String(result.report.iterations_run)],
            ]}
          />
          {result.report.components[0]?.df_f0.length ? (
            <MiniSvgCurve
              title="Cell #1 Demixed ΔF/F0 Trace"
              meta={`SNR ${fmt(result.report.components[0].snr, 1)}`}
              xValues={result.report.components[0].df_f0.map((_, i) => i)}
              yValues={result.report.components[0].df_f0}
              ariaLabel="Miniscope CNMF dF/F0 trace"
            />
          ) : null}
        </>
      )}
    </div>
  )
}

export function BeatKineticsPanel({ v }: { v: Session }) {
  const { d, s, ch } = v
  const [fps, setFps] = useState(d.fps ?? 20)
  useEffect(() => {
    if (d.fps) setFps(d.fps)
  }, [d.fps])
  const [waveMode, setWaveMode] = useState<BeatWaveformMode>('auto')
  const [report, setReport] = useState<BeatKineticsReport | null>(null)
  const [demoLabel, setDemoLabel] = useState<string | null>(null)
  const [downsampleNote, setDownsampleNote] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const mountedRef = useRef(true)
  const reqRef = useRef(0)

  const effPx = effectivePixelSize(d, s)

  useEffect(() => {
    reqRef.current++
    setReport(null)
    setDemoLabel(null)
    setDownsampleNote(null)
    setError('')
    setBusy(false)
  }, [d, s.z, s.t, ch])

  useEffect(() => {
    mountedRef.current = true
    return () => {
      mountedRef.current = false
      reqRef.current++
    }
  }, [])

  async function run() {
    const ticket = ++reqRef.current
    setError('')
    setBusy(true)
    try {
      const stack = activeTimeStackF32(d, s.z, ch, 96, 64)
      const xyScale = Math.sqrt(stack.scaleX * stack.scaleY)
      const rep = await runBeatKineticsWasm(stack.frames, stack.frameCount, stack.width, stack.height, {
        fps,
        waveform_mode: waveMode,
        pixel_size_um: (effPx ?? 1.0) * xyScale,
      })
      if (!mountedRef.current || reqRef.current !== ticket) return
      setDemoLabel(stack.isDemo ? timeStackDemoLabel(stack.demoReason) : null)
      setDownsampleNote(
        stack.downsampled
          ? `Downsampled ${stack.scaleX.toFixed(2)}x${stack.scaleY.toFixed(2)} (${stack.width}x${stack.height}); XY spacing scaled`
          : null,
      )
      setReport(rep)
    } catch (err) {
      if (mountedRef.current && reqRef.current === ticket) {
        setError(err instanceof Error ? err.message : String(err))
      }
    } finally {
      if (mountedRef.current && reqRef.current === ticket) {
        setBusy(false)
      }
    }
  }

  return (
    <div className="stack" data-testid="beat-panel">
      <Slider name="FPS" min={5} max={120} step={5} value={fps} set={setFps} />
      <label className="row">
        Waveform
        <select value={waveMode} onChange={(e) => setWaveMode(e.target.value as BeatWaveformMode)}>
          <option value="auto">Auto</option>
          <option value="frame_diff">Frame Difference</option>
          <option value="optical_flow">Optical Flow</option>
        </select>
      </label>
      <button type="button" className="primary" disabled={busy} onClick={() => void run()}>
        <Play size={13} /> {busy ? 'Computing Beat Kinetics…' : 'Run Beat & Contraction (WASM)'}
      </button>
      {downsampleNote && <DemoInputBadge label={downsampleNote} />}
      {demoLabel && <DemoInputBadge label={demoLabel} />}
      {error && <small className="danger">{error}</small>}
      {report && (
        <>
          <MetricGrid
            items={[
              ['Beat Rate', `${fmt(report.bpm, 1)} BPM`],
              ['FFT Freq', `${fmt(report.fft_frequency_hz, 2)} Hz`],
              ['Arrhythmia CV', `${fmt(report.arrhythmia_index_cv_pct, 1)}%`],
              ['t90 Relax', `${fmt(report.mean_relaxation_time_90_s, 2)} s`],
            ]}
          />
          {report.waveform.length > 2 && (
            <MiniSvgCurve
              title="Contraction Waveform"
              meta={`${report.beat_count} beats`}
              xValues={report.time_s}
              yValues={report.waveform}
              ariaLabel="Beat contraction waveform"
            />
          )}
        </>
      )}
    </div>
  )
}

export function ArenaBehaviorPanel({ v }: { v: Session }) {
  const { d, s, ch, setAdvancedOverlay } = v
  const [zones, setZones] = useState<ArenaZone[]>(() => defaultArenaZones(d.width, d.height))
  const [showHeatmap, setShowHeatmap] = useState(true)
  const [fps, setFps] = useState(d.fps ?? 15)
  useEffect(() => {
    if (d.fps) setFps(d.fps)
  }, [d.fps])
  const [pxPerCm, setPxPerCm] = useState(10)
  const [result, setResult] = useState<ArenaBehaviorWasmResult | null>(null)
  const [usedDemo, setUsedDemo] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const mountedRef = useRef(true)
  const reqRef = useRef(0)

  // Reset arena zones and results when dataset/slice changes
  useEffect(() => {
    reqRef.current++
    setZones(defaultArenaZones(d.width, d.height))
    setResult(null)
    setUsedDemo(false)
    setError('')
    setBusy(false)
  }, [d, s.z, s.t, ch])

  // Render live Arena Zone Polygons + Occupancy Heatmap on the viewport!
  useEffect(() => {
    setAdvancedOverlay((prev) => ({
      ...prev,
      arena: {
        zones,
        heatmap: result?.occupancyHeatmap,
        width: result?.report.width ?? d.width,
        height: result?.report.height ?? d.height,
        trajectory: result?.report.trajectory,
        showHeatmap,
      },
    }))
  }, [zones, result, showHeatmap, d.width, d.height, setAdvancedOverlay])

  useEffect(() => {
    mountedRef.current = true
    return () => {
      mountedRef.current = false
      reqRef.current++
      setAdvancedOverlay((prev) => ({ ...prev, arena: undefined }))
    }
  }, [setAdvancedOverlay])

  function addPresetZone() {
    const idx = zones.length + 1
    const w = d.width
    const h = d.height
    const nextZone: ArenaZone = {
      name: `Corner Zone ${idx}`,
      polygon_px: [
        [Math.round(w * 0.65), Math.round(h * 0.65)],
        [w - 2, Math.round(h * 0.65)],
        [w - 2, h - 2],
        [Math.round(w * 0.65), h - 2],
      ],
    }
    setZones((prev) => [...prev, nextZone])
  }

  async function run(forceDemo = false) {
    const ticket = ++reqRef.current
    setError('')
    setBusy(true)
    try {
      let frames: Float32Array
      let fw: number
      let fh: number
      let fc: number
      if (forceDemo) {
        const demo = buildDemoArenaStack(64, 64, 24)
        frames = demo.frames
        fw = demo.width
        fh = demo.height
        fc = demo.frameCount
      } else {
        const stack = activeTimeStackF32(d, s.z, ch, 96, 60)
        if (stack.isDemo || stack.frameCount < 4) {
          throw Error(
            'Arena tracking requires a multi-frame video or time-lapse (>= 4 frames). Open a video or click Run Synthetic Demo.',
          )
        }
        frames = stack.frames
        fw = stack.width
        fh = stack.height
        fc = stack.frameCount
      }
      // Scale zone polygons into the tracking coordinate space
      const sx = fw / d.width
      const sy = fh / d.height
      const scaledZones: ArenaZone[] = zones.map((z) => ({
        name: z.name,
        polygon_px: z.polygon_px.map(([px, py]) => [px * sx, py * sy] as [number, number]),
      }))
      const res = await runArenaBehaviorWasm(frames, fc, fw, fh, {
        zones: scaledZones,
        params: {
          fps,
          px_per_cm: pxPerCm * sx,
          dark_animal: forceDemo,
          freezing_speed_threshold_cm_s: 1.5,
          freezing_min_duration_s: 0.2,
          heatmap_sigma_px: 3.0,
        },
      })
      if (!mountedRef.current || reqRef.current !== ticket) return
      setUsedDemo(forceDemo)
      setResult(res)
    } catch (err) {
      if (mountedRef.current && reqRef.current === ticket) {
        setError(err instanceof Error ? err.message : String(err))
      }
    } finally {
      if (mountedRef.current && reqRef.current === ticket) {
        setBusy(false)
      }
    }
  }

  return (
    <div className="stack" data-testid="arena-behavior-panel">
      <div className="row">
        <small>Arena Zones ({zones.length} live on canvas)</small>
        <button type="button" className="secondary" onClick={addPresetZone}>
          <Plus size={12} /> Zone
        </button>
      </div>
      <div className="stack" style={{ gap: 4 }}>
        {zones.map((z, idx) => (
          <div key={z.name + idx} className="row">
            <span className="tag grow">{z.name}</span>
            <button
              type="button"
              className="secondary"
              disabled={zones.length <= 1}
              onClick={() => setZones((prev) => prev.filter((_, i) => i !== idx))}
              aria-label={`Remove ${z.name}`}
            >
              <Trash2 size={11} />
            </button>
          </div>
        ))}
      </div>
      <Toggle on={showHeatmap} change={setShowHeatmap}>
        Show occupancy heatmap overlay
      </Toggle>
      <div className="row">
        <label className="grow">
          FPS
          <input type="number" min={1} max={120} value={fps} onChange={(e) => setFps(Math.max(1, +e.target.value || 15))} />
        </label>
        <label className="grow">
          px / cm
          <input type="number" min={1} max={100} value={pxPerCm} onChange={(e) => setPxPerCm(Math.max(1, +e.target.value || 10))} />
        </label>
      </div>
      <div className="row">
        <button type="button" className="primary grow" disabled={busy} onClick={() => void run(false)}>
          <Play size={13} /> {busy ? 'Tracking Arena…' : 'Run Arena Behavior (WASM)'}
        </button>
        <button type="button" className="secondary" disabled={busy} onClick={() => void run(true)}>
          Run Synthetic Demo
        </button>
      </div>
      {usedDemo && (
        <DemoInputBadge label="DEMO (Synthetic): overhead open-field video (not measured from active image)" />
      )}
      {error && <small className="danger">{error}</small>}
      {result && (
        <>
          <MetricGrid
            items={[
              ['Distance (cm)', fmt(result.report.total_distance_cm, 1)],
              ['Mean Speed', `${fmt(result.report.mean_speed_cm_s, 1)} cm/s`],
              ['Freezing %', `${fmt(result.report.freezing_pct, 1)}%`],
              ['Detected', `${result.report.detected_frames}/${result.report.frame_count}`],
            ]}
          />
          {result.report.zone_stats.length > 0 && (
            <table>
              <thead>
                <tr>
                  <th>Zone</th>
                  <th>Dwell %</th>
                  <th>Entries</th>
                </tr>
              </thead>
              <tbody>
                {result.report.zone_stats.map((zs) => (
                  <tr key={zs.name}>
                    <td>{zs.name}</td>
                    <td className="mono">{fmt(zs.dwell_pct, 1)}%</td>
                    <td className="mono">{zs.entries}</td>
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

export function CasaMotilityPanel({ v }: { v: Session }) {
  const { d, s, ch } = v
  const [fps, setFps] = useState(d.fps ?? 30)
  useEffect(() => {
    if (d.fps) setFps(d.fps)
  }, [d.fps])
  const [report, setReport] = useState<CasaReport | null>(null)
  const [demoLabel, setDemoLabel] = useState<string | null>(null)
  const [downsampleNote, setDownsampleNote] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const mountedRef = useRef(true)
  const reqRef = useRef(0)

  const effPx = effectivePixelSize(d, s)
  const velUnit = effPx != null ? 'µm/s' : 'px/s'

  useEffect(() => {
    reqRef.current++
    setReport(null)
    setDemoLabel(null)
    setDownsampleNote(null)
    setError('')
    setBusy(false)
  }, [d, s.z, s.t, ch])

  useEffect(() => {
    mountedRef.current = true
    return () => {
      mountedRef.current = false
      reqRef.current++
    }
  }, [])

  async function run() {
    const ticket = ++reqRef.current
    setError('')
    setBusy(true)
    try {
      const stack = activeTimeStackF32(d, s.z, ch, 96, 40)
      const xyScale = Math.sqrt(stack.scaleX * stack.scaleY)
      const rep = await runCasaMotilityStackWasm(stack.frames, stack.frameCount, stack.width, stack.height, {
        casa: { fps, pixel_size_um: (effPx ?? 1.0) * xyScale, min_track_points: 3 },
        dark_objects: false,
      })
      if (!mountedRef.current || reqRef.current !== ticket) return
      setDemoLabel(stack.isDemo ? timeStackDemoLabel(stack.demoReason) : null)
      setDownsampleNote(
        stack.downsampled
          ? `Downsampled ${stack.scaleX.toFixed(2)}x${stack.scaleY.toFixed(2)} (${stack.width}x${stack.height}); XY spacing scaled`
          : null,
      )
      setReport(rep)
    } catch (err) {
      if (mountedRef.current && reqRef.current === ticket) {
        setError(err instanceof Error ? err.message : String(err))
      }
    } finally {
      if (mountedRef.current && reqRef.current === ticket) {
        setBusy(false)
      }
    }
  }

  return (
    <div className="stack" data-testid="casa-panel">
      <Slider name="FPS" min={10} max={120} step={5} value={fps} set={setFps} />
      {effPx == null && (
        <small className="amber">Uncalibrated image: velocities are reported in px/s (set scale via Line ROI for µm/s).</small>
      )}
      <button type="button" className="primary" disabled={busy} onClick={() => void run()}>
        <Play size={13} /> {busy ? 'Computing CASA…' : 'Run CASA Motility (WASM)'}
      </button>
      {downsampleNote && <DemoInputBadge label={downsampleNote} />}
      {demoLabel && <DemoInputBadge label={demoLabel} />}
      {error && <small className="danger">{error}</small>}
      {report && (
        <MetricGrid
          items={[
            ['Tracks', String(report.track_count)],
            ['Motile / Prog', `${fmt(report.pct_motile, 0)}% / ${fmt(report.pct_progressive, 0)}%`],
            [`VCL (${velUnit})`, fmt(report.mean_vcl_um_s, 1)],
            ['VSL / VAP', `${fmt(report.mean_vsl_um_s, 1)} / ${fmt(report.mean_vap_um_s, 1)}`],
          ]}
        />
      )}
    </div>
  )
}

// ===========================================================================
// Mode 7: Morphology, EM & Bioeng V2 Sub-Assays
// (Frangi Vesselness, Dendritic Spines, Comet, TEM/SEM Suite, Plant, Microfluidics)
// ===========================================================================

export function FrangiVesselnessPanel({ v }: { v: Session }) {
  const { d, s, ch, u } = v
  const [polarity, setPolarity] = useState<'bright_tubes' | 'dark_tubes'>('bright_tubes')
  const [sigmaMax, setSigmaMax] = useState(4)
  const [result, setResult] = useState<{ res: VesselnessWasmResult; z: number; ch: number } | null>(null)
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
      const sigmas = [1.0, Math.max(1.5, sigmaMax * 0.5), sigmaMax]
      let res: VesselnessWasmResult
      if (d.planes.length > 1) {
        const stack = activeZStackF64(d, runCh)
        res = await runFrangiVesselness3dWasm(stack.volume, stack.width, stack.height, stack.depth, {
          sigmas,
          polarity,
        })
      } else {
        const plane = activePlaneF64(d, runZ, runCh)
        res = await runFrangiVesselness2dWasm(plane, d.width, d.height, { sigmas, polarity })
      }
      if (reqRef.current !== ticket) return
      setResult({ res, z: runZ, ch: runCh })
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

  function applyOverlayPlane() {
    if (!result || result.res.report.width !== d.width || result.res.report.height !== d.height) return
    const floatPlane = new Float32Array(result.res.vesselness)
    const nextPlanes: Samples[][] = v.source.planes.map((slice, zi) =>
      zi === result.z ? slice.map((p, ci) => (ci === result.ch ? floatPlane : p)) : slice,
    )
    const st = stats(floatPlane, Infinity)
    const min = Math.min(st.low, 0)
    const max = st.high > min ? st.high : min + 1
    v.applyPreprocess('Frangi Vesselness', nextPlanes)
    v.change({
      hilo: false,
      channels: v.s.channels.map((item, idx) => (idx === result.ch ? { ...item, min, max } : item)),
    })
    u.notify(`Applied non-destructive Frangi vesselness map (Z ${result.z + 1}, Ch ${result.ch + 1})`)
  }

  return (
    <div className="stack" data-testid="vesselness-panel">
      <label className="row">
        Tube polarity
        <select value={polarity} onChange={(e) => setPolarity(e.target.value as typeof polarity)}>
          <option value="bright_tubes">Bright tubes (fluorescence)</option>
          <option value="dark_tubes">Dark tubes (brightfield/EM)</option>
        </select>
      </label>
      <Slider name="Max σ (px)" min={2} max={10} step={0.5} value={sigmaMax} set={setSigmaMax} />
      <button type="button" className="primary" disabled={busy} onClick={() => void run()}>
        <Play size={13} /> {busy ? 'Filtering Hessian…' : 'Run Frangi Vesselness (WASM)'}
      </button>
      {error && <small className="danger">{error}</small>}
      {result && (
        <>
          <MetricGrid
            items={[
              ['Max Response', fmt(result.res.report.max_response, 3)],
              ['Mean Response', fmt(result.res.report.mean_response, 4)],
              ['Scales', result.res.report.scales_evaluated.map((x) => x.toFixed(1)).join(', ')],
              ['Dims', `${result.res.report.width}×${result.res.report.height}×${result.res.report.depth}`],
            ]}
          />
          <div className="row">
            {result.res.report.depth === 1 && result.res.report.width === d.width && (
              <button type="button" className="secondary grow" onClick={applyOverlayPlane}>
                Preview Vesselness Map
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

export function DendriticSpinesPanel({ v }: { v: Session }) {
  const { d, s, ch } = v
  const [report, setReport] = useState<DendriticSpineReport | null>(null)
  const [usedDemo, setUsedDemo] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const reqRef = useRef(0)

  const effPx = effectivePixelSize(d, s)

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
        const demo = buildDemoDendriteMask()
        const rep = await runDendriticSpinesWasm(demo.mask, demo.width, demo.height, {
          params: { pixel_size_um: effPx ?? 0.2 },
        })
        if (reqRef.current !== ticket) return
        setUsedDemo(true)
        setReport(rep)
        return
      }
      const plane = activePlaneF32(d, s.z, ch)
      // Compute mean + 0.8*SD foreground mask from active raw plane; never swap for a synthetic phantom when 0 spines are detected.
      let sum = 0
      for (let i = 0; i < plane.length; i++) sum += plane[i]!
      const mean = sum / Math.max(1, plane.length)
      let vsum = 0
      for (let i = 0; i < plane.length; i++) vsum += (plane[i]! - mean) ** 2
      const thr = mean + 0.8 * Math.sqrt(vsum / Math.max(1, plane.length))
      const activeMask = new Uint8Array(plane.length)
      for (let i = 0; i < plane.length; i++) activeMask[i] = plane[i]! >= thr ? 1 : 0
      const rep = await runDendriticSpinesWasm(activeMask, d.width, d.height, {
        params: { pixel_size_um: effPx ?? 1.0 },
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
    <div className="stack" data-testid="spines-panel">
      {effPx == null && !usedDemo && (
        <small className="amber">Uncalibrated image: spine density is reported per 10 px (set scale via Line ROI for per 10 µm).</small>
      )}
      <div className="row">
        <button type="button" className="primary grow" disabled={busy} onClick={() => void run(false)}>
          <Play size={13} /> {busy ? 'Typing Spines…' : 'Run Spine Typing (WASM)'}
        </button>
        <button type="button" className="secondary" disabled={busy} onClick={() => void run(true)}>
          Run Synthetic Demo
        </button>
      </div>
      {usedDemo && (
        <DemoInputBadge label="DEMO (Synthetic): dendrite + 4 canonical spine types (not measured from active image)" />
      )}
      {error && <small className="danger">{error}</small>}
      {report && (
        <>
          <MetricGrid
            items={[
              ['Total Spines', String(report.spine_count)],
              [effPx != null || usedDemo ? 'Density / 10µm' : 'Density / 10px', fmt(report.density_per_10um, 2)],
              ['Mushroom / Stubby', `${report.mushroom_count} / ${report.stubby_count}`],
              ['Thin / Filopodia', `${report.thin_count} / ${report.filopodia_count}`],
            ]}
          />
          <button
            type="button"
            className="secondary"
            onClick={() => {
              download(
                usedDemo ? 'pixelogy-spines-demo.json' : 'pixelogy-spines-report.json',
                JSON.stringify({ synthetic: usedDemo, report }, null, 2),
              )
            }}
          >
            <Download size={13} /> Export Spines JSON
          </button>
        </>
      )}
    </div>
  )
}

export function CometAssayPanel({ v }: { v: Session }) {
  const { d, s, ch } = v
  const [dir, setDir] = useState<CometTailDirection>('auto')
  const [result, setResult] = useState<CometAssayWasmResult | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const reqRef = useRef(0)

  const effPx = effectivePixelSize(d, s)
  const lenUnit = effPx != null ? 'µm' : 'px'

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
      const plane = activePlaneF32(d, s.z, ch)
      const res = await runCometAssayWasm(plane, d.width, d.height, {
        pixel_size_um: effPx ?? 1.0,
        tail_direction: dir,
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
    <div className="stack" data-testid="comet-panel">
      <label className="row">
        Tail direction
        <select value={dir} onChange={(e) => setDir(e.target.value as CometTailDirection)}>
          <option value="auto">Auto</option>
          <option value="right">Right →</option>
          <option value="left">← Left</option>
        </select>
      </label>
      {effPx == null && (
        <small className="amber">Uncalibrated image: tail length reported in px (set scale via Line ROI for µm).</small>
      )}
      <button type="button" className="primary" disabled={busy} onClick={() => void run()}>
        <Play size={13} /> {busy ? 'Scoring Comets…' : 'Run Comet Assay (WASM)'}
      </button>
      {error && <small className="danger">{error}</small>}
      {result && (
        <MetricGrid
          items={[
            ['Comets', String(result.report.comet_count)],
            ['% Tail DNA', `${fmt(result.report.cohort_summary?.tail_dna_pct.mean, 1)}%`],
            ['Olive Moment', fmt(result.report.cohort_summary?.olive_tail_moment.mean, 2)],
            [`Tail Len (${lenUnit})`, fmt(result.report.cohort_summary?.tail_length_um.mean, 1)],
          ]}
        />
      )}
    </div>
  )
}

export function EmSuitePanel({ v }: { v: Session }) {
  const { d, s, ch } = v
  const [tool, setTool] = useState<'vesicles' | 'fft' | 'mito' | 'myelin'>('vesicles')
  const [nmPerPx, setNmPerPx] = useState(2.0)
  const [vesicles, setVesicles] = useState<VesicleNanoparticleWasmResult | null>(null)
  const [fftRes, setFftRes] = useState<FftDSpacingWasmResult | null>(null)
  const [mitoRes, setMitoRes] = useState<EmMitoReport | null>(null)
  const [myelinRes, setMyelinRes] = useState<MyelinGRatioReport | null>(null)
  const [usedDemo, setUsedDemo] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const reqRef = useRef(0)

  useEffect(() => {
    reqRef.current++
    setVesicles(null)
    setFftRes(null)
    setMitoRes(null)
    setMyelinRes(null)
    setUsedDemo(false)
    setError('')
    setBusy(false)
  }, [d, s.z, s.t, ch])

  async function run(forceDemo = false) {
    const ticket = ++reqRef.current
    setError('')
    setBusy(true)
    setUsedDemo(false)
    try {
      const plane = activePlaneF32(d, s.z, ch)
      if (tool === 'vesicles') {
        const res = await runVesiclesNanoparticlesWasm(plane, d.width, d.height, {
          nm_per_px: nmPerPx,
          dark_particles: false,
        })
        if (reqRef.current !== ticket) return
        setVesicles(res)
      } else if (tool === 'fft') {
        const res = await runFftDSpacingWasm(plane, d.width, d.height, {
          nm_per_px: nmPerPx,
          apply_hann_window: true,
        })
        if (reqRef.current !== ticket) return
        setFftRes(res)
      } else if (tool === 'mito') {
        const seg = await runSegmentationWasm(d.planes[s.z]![ch]!, d.width, d.height, {
          watershed: { min_area_px: 12, threshold_method: 'otsu' },
        })
        if (reqRef.current !== ticket) return
        const res = await runEmMitochondriaWasm(seg.nucleiLabels, d.width, d.height, {
          params: { nm_per_px: nmPerPx },
        })
        if (reqRef.current !== ticket) return
        setMitoRes(res)
      } else {
        if (!forceDemo) {
          throw Error(
            'Myelin g-ratio requires paired axon and myelin segmentation masks. Load segmented masks or click Run Synthetic Demo.',
          )
        }
        const w = 96
        const h = 96
        const axon = new Uint32Array(w * h)
        const myelin = new Uint32Array(w * h)
        const centers = [
          [28, 30, 10, 15],
          [66, 36, 12, 18],
          [44, 68, 9, 14],
        ]
        centers.forEach(([cx, cy, rIn, rOut], idx) => {
          for (let y = 0; y < h; y++) {
            for (let x = 0; x < w; x++) {
              const r = Math.hypot(x - cx!, y - cy!)
              if (r <= rIn!) axon[y * w + x] = idx + 1
              else if (r <= rOut!) myelin[y * w + x] = idx + 1
            }
          }
        })
        const res = await runMyelinGRatioWasm(axon, myelin, w, h, { nm_per_px: nmPerPx * 20 })
        if (reqRef.current !== ticket) return
        setUsedDemo(true)
        setMyelinRes(res)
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

  return (
    <div className="stack" data-testid="em-suite-panel">
      <div className="segment">
        {(
          [
            ['vesicles', 'NP/Vesicle'],
            ['fft', 'FFT d'],
            ['mito', 'Mito'],
            ['myelin', 'Myelin g'],
          ] as const
        ).map(([id, lbl]) => (
          <button
            key={id}
            type="button"
            className={tool === id ? 'active' : ''}
            onClick={() => {
              setTool(id)
              setUsedDemo(false)
              setError('')
            }}
          >
            {lbl}
          </button>
        ))}
      </div>
      <Slider name="nm / px" min={0.1} max={20} step={0.1} value={nmPerPx} set={setNmPerPx} />
      <div className="row">
        <button type="button" className="primary grow" disabled={busy} onClick={() => void run(false)}>
          <Play size={13} /> {busy ? 'Running EM Engine…' : 'Run TEM / SEM Analysis (WASM)'}
        </button>
        {tool === 'myelin' && (
          <button type="button" className="secondary" disabled={busy} onClick={() => void run(true)}>
            Run Synthetic Demo
          </button>
        )}
      </div>
      {usedDemo && (
        <DemoInputBadge label="DEMO (Synthetic): 3-fiber axon/myelin cross-section mask (not measured from active image)" />
      )}
      {error && <small className="danger">{error}</small>}
      {tool === 'vesicles' && vesicles && (
        <MetricGrid
          items={[
            ['Particles', String(vesicles.report.particle_count)],
            ['D50 (nm)', fmt(vesicles.report.d50_nm, 1)],
            ['CV %', `${fmt(vesicles.report.cv_pct, 1)}%`],
            ['Mean NND (nm)', fmt(vesicles.report.mean_nnd_nm, 1)],
          ]}
        />
      )}
      {tool === 'fft' && fftRes && (
        <>
          <MetricGrid
            items={[
              ['Primary d (nm)', fmt(fftRes.report.primary_d_spacing_nm, 3)],
              ['Primary d (Å)', fmt(fftRes.report.primary_d_spacing_angstrom, 2)],
              ['Peaks', String(fftRes.report.peaks.length)],
              ['Nyquist (nm⁻¹)', fmt(fftRes.report.nyquist_inv_nm, 3)],
            ]}
          />
          {fftRes.report.radial_profile.length > 2 && (
            <MiniSvgCurve
              title="2D FFT Radial Power Profile"
              meta={fftRes.report.primary_d_spacing_nm ? `d = ${fmt(fftRes.report.primary_d_spacing_nm, 2)} nm` : ''}
              xValues={fftRes.report.radial_profile.map((b) => b.spatial_freq_inv_nm)}
              yValues={fftRes.report.radial_profile.map((b) => Math.log1p(Math.max(0, b.mean_power)))}
              ariaLabel="FFT radial power spectrum"
            />
          )}
        </>
      )}
      {tool === 'mito' && mitoRes && (
        <MetricGrid
          items={[
            ['Mitochondria', String(mitoRes.mitochondria_count)],
            ['Mean Length', `${fmt(mitoRes.mean_length_nm, 1)} nm`],
            ['Aspect Ratio', fmt(mitoRes.mean_aspect_ratio, 2)],
            ['Circularity', fmt(mitoRes.mean_circularity, 3)],
          ]}
        />
      )}
      {tool === 'myelin' && myelinRes && (
        <>
          <MetricGrid
            items={[
              ['Fibers', String(myelinRes.fiber_count)],
              ['Mean g-Ratio', fmt(myelinRes.mean_g_ratio, 3)],
              ['Axon Ø (µm)', fmt(myelinRes.mean_axon_diameter_um, 2)],
              ['Myelin (nm)', fmt(myelinRes.mean_myelin_thickness_nm, 1)],
            ]}
          />
          <button
            type="button"
            className="secondary"
            onClick={() => {
              download(
                usedDemo ? 'pixelogy-myelin-demo.json' : 'pixelogy-myelin-report.json',
                JSON.stringify({ synthetic: usedDemo, report: myelinRes }, null, 2),
              )
            }}
          >
            <Download size={13} /> Export Myelin JSON
          </button>
        </>
      )}
    </div>
  )
}

export function PlantMorphologyPanel({ v }: { v: Session }) {
  const { d, s, ch } = v
  const [pxMm, setPxMm] = useState(0.1)
  const [result, setResult] = useState<PlantMorphologyWasmResult | null>(null)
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
      const rootPlane = activePlaneF32(d, s.z, ch)
      let leafRgb: Uint8Array | undefined
      if (d.rgb || d.names.length >= 3) {
        const { r, g, b } = activeRgb255(d, s.z)
        leafRgb = new Uint8Array(d.width * d.height * 3)
        for (let i = 0; i < d.width * d.height; i++) {
          leafRgb[i * 3] = Math.round(r[i]!)
          leafRgb[i * 3 + 1] = Math.round(g[i]!)
          leafRgb[i * 3 + 2] = Math.round(b[i]!)
        }
      }
      const res = await runPlantMorphologyWasm({
        rootImage: rootPlane,
        rootWidth: d.width,
        rootHeight: d.height,
        leafRgb,
        leafWidth: leafRgb ? d.width : 0,
        leafHeight: leafRgb ? d.height : 0,
        params: { pixel_size_mm: pxMm, dark_roots: false },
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
    <div className="stack" data-testid="plant-panel">
      <Slider name="mm / px" min={0.02} max={1.0} step={0.02} value={pxMm} set={setPxMm} />
      <button type="button" className="primary" disabled={busy} onClick={() => void run()}>
        <Play size={13} /> {busy ? 'Measuring Plant…' : 'Run Root & Leaf Analysis (WASM)'}
      </button>
      {error && <small className="danger">{error}</small>}
      {result?.report.root && (
        <MetricGrid
          items={[
            ['Root Length', `${fmt(result.report.root.total_length_mm, 1)} mm`],
            ['Mean Ø', `${fmt(result.report.root.mean_diameter_mm, 2)} mm`],
            ['Tips / Branches', `${result.report.root.tip_count} / ${result.report.root.branch_count}`],
            ['Area (mm²)', fmt(result.report.root.projected_area_mm2, 1)],
          ]}
        />
      )}
      {result?.report.leaf && (
        <MetricGrid
          items={[
            ['Leaf Area', `${fmt(result.report.leaf.leaf_area_cm2, 2)} cm²`],
            ['Healthy', `${fmt(result.report.leaf.healthy_pct, 1)}%`],
            ['Diseased', `${fmt(result.report.leaf.diseased_pct, 1)}%`],
            [
              'Chlor / Necr',
              `${fmt(result.report.leaf.chlorotic_pct, 1)}% / ${fmt(result.report.leaf.necrotic_pct, 1)}%`,
            ],
          ]}
        />
      )}
    </div>
  )
}

export function MicrofluidicsPanel({ v }: { v: Session }) {
  const { d, s, ch } = v
  const [sub, setSub] = useState<'droplets' | 'contact'>('droplets')
  const [droplets, setDroplets] = useState<MicrofluidicDropletWasmResult | null>(null)
  const [contact, setContact] = useState<ContactAngleReport | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const reqRef = useRef(0)

  const effPx = effectivePixelSize(d, s)
  const lenUnit = effPx != null ? 'µm' : 'px'

  useEffect(() => {
    reqRef.current++
    setDroplets(null)
    setContact(null)
    setError('')
    setBusy(false)
  }, [d, s.z, s.t, ch])

  async function run() {
    const ticket = ++reqRef.current
    setError('')
    setBusy(true)
    try {
      const plane = activePlaneF32(d, s.z, ch)
      if (sub === 'droplets') {
        const res = await runMicrofluidicDropletsWasm(plane, d.width, d.height, {
          cellChannel: d.names.length > 1 ? activePlaneF32(d, s.z, 1) : undefined,
          params: { pixel_size_um: effPx ?? 1.0, dark_droplets: false },
        })
        if (reqRef.current !== ticket) return
        setDroplets(res)
      } else {
        const res = await runContactAngleWasm(plane, d.width, d.height, { dark_drop: false })
        if (reqRef.current !== ticket) return
        setContact(res)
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

  return (
    <div className="stack" data-testid="microfluidics-panel">
      <div className="segment">
        <button type="button" className={sub === 'droplets' ? 'active' : ''} onClick={() => setSub('droplets')}>
          Droplet CV%
        </button>
        <button type="button" className={sub === 'contact' ? 'active' : ''} onClick={() => setSub('contact')}>
          Contact Angle
        </button>
      </div>
      {sub === 'droplets' && effPx == null && (
        <small className="amber">Uncalibrated image: diameter reported in px (set scale via Line ROI for µm and pL volume).</small>
      )}
      <button type="button" className="primary" disabled={busy} onClick={() => void run()}>
        <Play size={13} /> {busy ? 'Computing…' : sub === 'droplets' ? 'Quantify Droplets (WASM)' : 'Measure Contact Angle (WASM)'}
      </button>
      {error && <small className="danger">{error}</small>}
      {sub === 'droplets' && droplets && (
        <MetricGrid
          items={[
            ['Droplets', String(droplets.report.droplet_count)],
            [`Mean Ø (${lenUnit})`, fmt(droplets.report.mean_diameter_um, 1)],
            ['Diam CV%', `${fmt(droplets.report.diameter_cv_pct, 1)}%`],
            ['Mean Vol (pL)', effPx != null ? fmt(droplets.report.mean_volume_pl, 2) : 'Uncalibrated'],
          ]}
        />
      )}
      {sub === 'contact' && contact && (
        <MetricGrid
          items={[
            ['Mean Angle', `${fmt(contact.mean_contact_angle_deg, 1)}°`],
            ['Left / Right', `${fmt(contact.left_contact_angle_deg, 1)}° / ${fmt(contact.right_contact_angle_deg, 1)}°`],
            ['Baseline Y', fmt(contact.baseline_y_px, 1)],
            ['Fit RMSE', `${fmt(contact.fit_rmse_px, 2)} px`],
          ]}
        />
      )}
    </div>
  )
}

// ===========================================================================
// Mode 8: Preclinical 3D & Integrity V2 Sub-Assays (IVIS & Micro-CT/Tumor, RUO)
// ===========================================================================

export function IvisFluxPanel({ v }: { v: Session }) {
  const { d, s, ch, u } = v
  const [fovCm, setFovCm] = useState(12.5)
  const [exposureS, setExposureS] = useState(10)
  const [calMode, setCalMode] = useState<'direct_radiance' | 'raw_counts'>('raw_counts')
  const [report, setReport] = useState<IvisFluxReport | null>(null)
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
      const plane = activePlaneF64(d, s.z, ch)
      const areaRois = s.rois.filter((r) => r.kind !== 'Line')
      const rois: IvisRoiSpec[] =
        areaRois.length > 0
          ? areaRois.map((r, idx) => ({
              id: `roi_${idx + 1}`,
              label: r.name || `${r.kind} ${idx + 1}`,
              is_background: Boolean(r.background),
              geometry: roiToIvisGeometry(r),
            }))
          : [
              {
                id: 'tumor_roi',
                label: 'Target Signal ROI',
                group: 'Treated',
                geometry: {
                  shape: 'circle',
                  cx: d.width * 0.5,
                  cy: d.height * 0.5,
                  radius_px: Math.max(8, Math.min(d.width, d.height) * 0.16),
                },
              },
              {
                id: 'bg_roi',
                label: 'Background ROI',
                is_background: true,
                geometry: {
                  shape: 'rect',
                  x: 4,
                  y: 4,
                  width: Math.max(8, Math.round(d.width * 0.14)),
                  height: Math.max(8, Math.round(d.height * 0.14)),
                },
              },
            ]
      const rep = await runIvisFluxWasm(plane, d.width, d.height, {
        fov_cm: fovCm,
        calibration:
          calMode === 'direct_radiance'
            ? { mode: 'direct_radiance' }
            : { mode: 'raw_counts', exposure_s: exposureS, binning: 4, f_stop: 1.0 },
        emission_geometry: 'isotropic4_pi',
        rois,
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

  const primaryRoi = report?.rois.find((r) => !r.is_background) ?? report?.rois[0]

  return (
    <div className="stack" data-testid="ivis-flux-panel">
      <RuoBanner notice={report?.ruo_notice} />
      <label className="row">
        Calibration
        <select value={calMode} onChange={(e) => setCalMode(e.target.value as typeof calMode)}>
          <option value="raw_counts">Raw Counts (exposure/binning)</option>
          <option value="direct_radiance">Direct Radiance (p/s/cm²/sr)</option>
        </select>
      </label>
      <Slider name="FOV (cm)" min={4} max={25} step={0.5} value={fovCm} set={setFovCm} />
      {calMode === 'raw_counts' && (
        <Slider name="Exposure s" min={1} max={60} value={exposureS} set={setExposureS} />
      )}
      <button type="button" className="primary" disabled={busy} onClick={() => void run()}>
        <Play size={13} /> {busy ? 'Integrating Flux…' : 'Run IVIS Photon Flux (WASM)'}
      </button>
      {error && <small className="danger">{error}</small>}
      {report && primaryRoi && (
        <>
          <MetricGrid
            items={[
              ['Total Flux (p/s)', primaryRoi.total_flux_p_s.toExponential(2)],
              ['Avg Radiance', primaryRoi.average_radiance.toExponential(2)],
              ['Net Flux (p/s)', primaryRoi.net_total_flux_p_s.toExponential(2)],
              ['SBR / CNR', `${fmt(primaryRoi.sbr, 2)} / ${fmt(primaryRoi.cnr, 2)}`],
            ]}
          />
          <button
            type="button"
            className="secondary"
            onClick={() => {
              const payload = buildIvisSigCurveHandoff(`${d.name} IVIS Flux (RUO)`, report)
              download('pixelogy-ivis-flux-ruo.json', JSON.stringify(payload, null, 2))
              u.notify('Exported IVIS flux cohort table (sigcurve-handoff-v1, RUO)')
            }}
          >
            <Upload size={13} /> Export Flux → SigCurve (RUO)
          </button>
        </>
      )}
    </div>
  )
}

export function MicroCtTumorPanel({ v }: { v: Session }) {
  const { d, s, ch } = v
  const [sub, setSub] = useState<'bone' | 'tumor'>('bone')
  const [voxelUm, setVoxelUm] = useState(18)
  const [bone, setBone] = useState<MicroCtBoneReport | null>(null)
  const [tumor, setTumor] = useState<TumorVolume3dReport | null>(null)
  const [demoLabel, setDemoLabel] = useState<string | null>(null)
  const [downsampleNote, setDownsampleNote] = useState<string | null>(null)
  const [usedDemo, setUsedDemo] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const reqRef = useRef(0)

  useEffect(() => {
    reqRef.current++
    setBone(null)
    setTumor(null)
    setDemoLabel(null)
    setDownsampleNote(null)
    setUsedDemo(false)
    setError('')
    setBusy(false)
  }, [d, s.z, s.t, ch])

  async function run(forceDemo = false) {
    const ticket = ++reqRef.current
    setError('')
    setBusy(true)
    try {
      const has3d = d.planes.length >= 6
      let vol: Float64Array
      let w: number
      let h: number
      let depth: number
      let mask: Uint8Array
      let scaleX = 1
      let scaleY = 1
      let downsampled = false
      let nextDemoLabel: string | null = null
      if (forceDemo) {
        const demo = buildDemoMicroCtVolume()
        vol = demo.volumeHu
        w = demo.width
        h = demo.height
        depth = demo.depth
        mask = demo.tumorMask
        nextDemoLabel = 'DEMO (Synthetic): 32x32x24 HU trabecular/lesion volume (not measured from active image)'
      } else {
        if (!has3d) {
          throw Error(
            'Micro-CT/3D Tumor analysis requires a 3D stack with >= 6 slices. Load a DICOM/NIfTI 3D scan or click Run Synthetic Demo.',
          )
        }
        const stack = activeZStackF64(d, ch, 64)
        vol = stack.volume
        w = stack.width
        h = stack.height
        depth = stack.depth
        scaleX = stack.scaleX
        scaleY = stack.scaleY
        downsampled = stack.downsampled
        const mean = vol.reduce((a, b) => a + b, 0) / Math.max(1, vol.length)
        mask = Uint8Array.from(vol, (x) => (x > mean ? 1 : 0))
        nextDemoLabel =
          sub === 'bone'
            ? 'Default phantom HU calibration (0/1000 HU -> 0/800 mg HA/cm3; calibrate against your scanner phantom)'
            : 'Auto-mean 3D tumor mask (voxel > volume mean; supply a segmented lesion mask for quantitative RECIST)'
      }
      const vx = voxelUm * scaleX
      const vy = voxelUm * scaleY
      const vz = !forceDemo ? (effectivePixelSizeZ(d) ?? voxelUm) : voxelUm
      if (sub === 'bone') {
        const rep = await runMicroCtBoneWasm(vol, w, h, depth, {
          params: {
            voxel_size_um: [vx, vy, vz],
            threshold_method: 'otsu',
            bmd_phantom_points: [
              { hu: 0, density_mg_ha_cm3: 0 },
              { hu: 1000, density_mg_ha_cm3: 800 },
            ],
          },
        })
        if (reqRef.current !== ticket) return
        setBone(rep)
      } else {
        const rep = await runTumorVolume3dWasm(vol, mask, w, h, depth, {
          voxel_size_mm: [vx / 1000, vy / 1000, vz / 1000],
          relative_necrosis_fraction: 0.25,
        })
        if (reqRef.current !== ticket) return
        setTumor(rep)
      }
      setUsedDemo(forceDemo)
      setDemoLabel(nextDemoLabel)
      setDownsampleNote(
        downsampled
          ? `Downsampled ${scaleX.toFixed(2)}x${scaleY.toFixed(2)} (${w}x${h}); XY voxel spacing scaled`
          : null,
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

  return (
    <div className="stack" data-testid="microct-panel">
      <RuoBanner notice={sub === 'bone' ? bone?.ruo_notice : tumor?.ruo_notice} />
      <div className="segment">
        <button
          type="button"
          className={sub === 'bone' ? 'active' : ''}
          onClick={() => {
            setSub('bone')
            setDemoLabel(null)
            setDownsampleNote(null)
            setUsedDemo(false)
          }}
        >
          Micro-CT Bone
        </button>
        <button
          type="button"
          className={sub === 'tumor' ? 'active' : ''}
          onClick={() => {
            setSub('tumor')
            setDemoLabel(null)
            setDownsampleNote(null)
            setUsedDemo(false)
          }}
        >
          3D Tumor / RECIST
        </button>
      </div>
      <Slider name="Voxel µm" min={5} max={100} value={voxelUm} set={setVoxelUm} />
      <div className="row">
        <button type="button" className="primary grow" disabled={busy} onClick={() => void run(false)}>
          <Play size={13} />{' '}
          {busy ? 'Computing 3D Morphometry…' : sub === 'bone' ? 'Run Micro-CT Bone (WASM)' : 'Run 3D Tumor Volume (WASM)'}
        </button>
        <button type="button" className="secondary" disabled={busy} onClick={() => void run(true)}>
          Run Synthetic Demo
        </button>
      </div>
      {downsampleNote && <DemoInputBadge label={downsampleNote} />}
      {demoLabel && <DemoInputBadge label={demoLabel} />}
      {error && <small className="danger">{error}</small>}
      {sub === 'bone' && bone && (
        <>
          <MetricGrid
            items={[
              ['BV / TV', `${fmt(bone.bv_tv_pct, 1)}%`],
              ['Tb.Th (µm)', fmt(bone.tb_th_um, 1)],
              ['Tb.Sp (µm)', fmt(bone.tb_sp_um, 1)],
              ['BMD (mg/cm³)', fmt(bone.bmd_mg_ha_cm3, 1)],
            ]}
          />
          <button
            type="button"
            className="secondary"
            onClick={() =>
              download(
                usedDemo ? 'pixelogy-microct-bone-demo.json' : 'pixelogy-microct-bone-ruo.json',
                JSON.stringify({ synthetic: usedDemo, report: bone }, null, 2),
              )
            }
          >
            <Download size={13} /> Export Bone Morphometry (RUO)
          </button>
        </>
      )}
      {sub === 'tumor' && tumor && (
        <>
          <MetricGrid
            items={[
              ['Volume (mm³)', fmt(tumor.volume_mm3, 3)],
              ['RECIST 3D (mm)', fmt(tumor.recist_3d_longest_diameter_mm, 2)],
              ['Sphericity', fmt(tumor.sphericity, 3)],
              ['Necrotic Core', `${(tumor.necrosis_core_fraction * 100).toFixed(1)}%`],
            ]}
          />
          <button
            type="button"
            className="secondary"
            onClick={() =>
              download(
                usedDemo ? 'pixelogy-tumor-3d-demo.json' : 'pixelogy-tumor-3d-ruo.json',
                JSON.stringify({ synthetic: usedDemo, report: tumor }, null, 2),
              )
            }
          >
            <Download size={13} /> Export 3D Tumor Report (RUO)
          </button>
        </>
      )}
    </div>
  )
}
