import { useEffect, useMemo, useRef, useState } from 'react'
import {
  predictPixelClassifierWasm,
  trainAndPredictPixelClassifierWasm,
  type ClassifierDiagnostics,
  type PixelClassifierPrediction,
} from '@pixelogy/data'
import {
  listClearedModels,
  OnnxModelRunner,
  verifyModelBytesSha256,
  type InstalledOnnxModelInfo,
  type ModelTask,
  type ModelTier,
  type OnnxModelEntry,
  type OnnxRuntimesReport,
  type OnnxSegmentationTask,
} from '@pixelogy/core'
import {
  Brush,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Copy,
  Cpu,
  Download,
  Eraser,
  FolderOpen,
  Play,
  ShieldCheck,
  Sparkles,
  Terminal,
  Trash2,
  Upload,
} from 'lucide-react'
import { ModelZooModal } from './ModelZooModal'
import type { Session } from '../studio'
import {
  invokeInstallOnnxModelFromUrl,
  invokeListInstalledOnnxModels,
  isTauriDesktop,
} from '../lib/desktop-bridge'
import { copy, download } from '../lib/model'
import { Slider } from './Range'
import { Toggle } from './Shell'
import { MetricGrid } from './V2AssayChrome'

export const BRUSH_CLASS_PALETTE: Record<1 | 2 | 3 | 4, { hex: string; rgb: [number, number, number]; defaultName: string }> = {
  1: { hex: '#0ea5e9', rgb: [14, 165, 233], defaultName: 'Class 1 · Background' },
  2: { hex: '#f59e0b', rgb: [245, 158, 11], defaultName: 'Class 2 · Signal / Nuclei' },
  3: { hex: '#10b981', rgb: [16, 185, 129], defaultName: 'Class 3 · Cytoplasm / Stroma' },
  4: { hex: '#ec4899', rgb: [236, 72, 153], defaultName: 'Class 4 · Membrane / Other' },
}

export function PixelClassifierPanel({ v }: { v: Session }) {
  const { d, s, brush, setTool, tool, setAdvancedOverlay, u } = v
  const [numTrees, setNumTrees] = useState(24)
  const [maxDepth, setMaxDepth] = useState(10)
  const [showOverlay, setShowOverlay] = useState(true)
  const [viewMode, setViewMode] = useState<'class' | 'prob'>('class')
  const [probClassIdx, setProbClassIdx] = useState(0)
  const [opacity, setOpacity] = useState(0.45)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [diagnostics, setDiagnostics] = useState<ClassifierDiagnostics | null>(null)
  const [prediction, setPrediction] = useState<PixelClassifierPrediction | null>(null)
  const [modelJson, setModelJson] = useState<string | null>(null)
  const [zooOpen, setZooOpen] = useState(false)
  const mountedRef = useRef(true)
  const reqRef = useRef(0)

  useEffect(() => {
    mountedRef.current = true
    return () => {
      mountedRef.current = false
      reqRef.current++
    }
  }, [])

  // Reset RF prediction & diagnostics whenever active image, slice, timepoint, or channel changes
  useEffect(() => {
    reqRef.current++
    setPrediction(null)
    setDiagnostics(null)
    setError('')
    setBusy(false)
  }, [d, s.z, s.t, v.ch])

  // Activate Brush tool automatically when opening Brush Pixel Classifier
  useEffect(() => {
    setTool('Brush')
    return () => {
      setTool((cur) => (cur === 'Brush' ? 'Select' : cur))
    }
  }, [setTool])

  // Sync prediction overlay into ScientificOverlay whenever state changes
  useEffect(() => {
    setAdvancedOverlay((prev) => ({
      ...prev,
      pixelClassifier: {
        prediction: prediction ?? undefined,
        showOverlay,
        viewMode,
        probClassIdx,
        opacity,
      },
    }))
  }, [prediction, showOverlay, viewMode, probClassIdx, opacity, setAdvancedOverlay])

  // Clear prediction overlay on unmount
  useEffect(() => {
    return () => {
      setAdvancedOverlay((prev) => ({ ...prev, pixelClassifier: undefined }))
    }
  }, [setAdvancedOverlay])

  const counts = useMemo(() => {
    const mask = brush.maskRef.current
    const c = [0, 0, 0, 0, 0]
    for (let i = 0; i < mask.length; i++) {
      const cls = mask[i]!
      if (cls >= 1 && cls <= 4) c[cls]!++
    }
    return c
  }, [brush.maskRef, brush.version])

  const distinctClasses = ([1, 2, 3, 4] as const).filter((id) => counts[id]! > 0).length

  async function runTrainAndPredict() {
    setError('')
    const mask = brush.maskRef.current
    const labeledClasses = ([1, 2, 3, 4] as const).filter((id) => counts[id]! > 0).length
    if (labeledClasses < 2) {
      setError('Paint at least 2 classes (e.g. Class 1 + Class 2) on the viewport, or click Auto-Seed Brush.')
      return
    }
    const ticket = ++reqRef.current
    setBusy(true)
    try {
      const slice = d.planes[s.z] ?? d.planes[0]!
      const channels = slice.slice(0, Math.min(slice.length, 4))
      const res = await trainAndPredictPixelClassifierWasm(channels, d.width, d.height, mask, {
        num_trees: numTrees,
        max_depth: maxDepth,
        min_samples_leaf: 2,
        class_weight: 'balanced',
        seed: d.seed ?? 42,
        features: {
          sigmas: [1.0, 2.5],
          include_raw: true,
          include_sobel: true,
          include_gaussian: true,
          include_gradient: true,
          include_log: true,
          include_hessian: true,
          include_local_std: true,
        },
      })
      if (!mountedRef.current || reqRef.current !== ticket) return
      setDiagnostics(res.diagnostics)
      setPrediction(res.prediction)
      setModelJson(res.modelJson)
      setShowOverlay(true)
      u.notify(
        `Trained ${numTrees}-tree RF classifier (OOB ${(res.diagnostics.oob_accuracy * 100).toFixed(1)}%)`,
      )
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

  async function importModelJson(file: File) {
    const ticket = ++reqRef.current
    setError('')
    setBusy(true)
    try {
      const text = await file.text()
      const slice = d.planes[s.z] ?? d.planes[0]!
      const channels = slice.slice(0, Math.min(slice.length, 4))
      const pred = await predictPixelClassifierWasm(text, channels, d.width, d.height)
      if (!mountedRef.current || reqRef.current !== ticket) return
      setPrediction(pred)
      setModelJson(text)
      setShowOverlay(true)
      u.notify(`Applied saved classifier model ${file.name} (Rust WASM)`)
    } catch (err) {
      if (mountedRef.current && reqRef.current === ticket) {
        setError('Model load failed: ' + (err instanceof Error ? err.message : String(err)))
      }
    } finally {
      if (mountedRef.current && reqRef.current === ticket) {
        setBusy(false)
      }
    }
  }

  const topFeatures = useMemo(() => {
    if (!diagnostics) return []
    return diagnostics.feature_descriptors
      .map((desc, idx) => ({
        name: desc.name,
        importance: diagnostics.feature_importances[idx] ?? 0,
      }))
      .sort((a, b) => b.importance - a.importance)
      .slice(0, 6)
  }, [diagnostics])

  const maxImp = topFeatures[0]?.importance || 1

  return (
    <div className="stack" data-testid="pixel-classifier-panel">
      <button
        type="button"
        className="primary"
        data-testid="open-model-zoo-btn"
        onClick={() => {
          const ev = new CustomEvent('pixelogy-open-model-zoo', { cancelable: true })
          window.dispatchEvent(ev)
          if (!ev.defaultPrevented) setZooOpen(true)
        }}
        style={{ justifyContent: 'center' }}
      >
        <Sparkles size={13} /> Open Model Zoo (2D/3D Neural, SAM2, Denoise)
      </button>
      {zooOpen && <ModelZooModal v={v} open={zooOpen} onClose={() => setZooOpen(false)} />}

      <div className="row">
        <button
          type="button"
          className={tool === 'Brush' ? 'active grow' : 'secondary grow'}
          onClick={() => setTool(tool === 'Brush' ? 'Select' : 'Brush')}
        >
          <Brush size={13} />
          {tool === 'Brush' ? 'Brush Painting Active' : 'Enable Brush Painter'}
        </button>
        <button
          type="button"
          className="secondary"
          title="Paint deterministic Class 1 (bg) & Class 2 (fg) seed strokes from image percentiles"
          onClick={() => {
            brush.autoSeed()
            setTool('Brush')
          }}
        >
          Auto-Seed
        </button>
        <button
          type="button"
          className="secondary"
          title="Clear all brush strokes"
          onClick={() => {
            brush.clear()
            setPrediction(null)
            setDiagnostics(null)
          }}
        >
          <Trash2 size={13} />
        </button>
      </div>

      <div className="brush-classes" role="group" aria-label="Brush training classes">
        {([1, 2, 3, 4] as const).map((cls) => {
          const spec = BRUSH_CLASS_PALETTE[cls]
          return (
            <button
              key={cls}
              type="button"
              aria-pressed={brush.activeClass === cls}
              className={'brush-class-btn ' + (brush.activeClass === cls ? 'active' : '')}
              onClick={() => {
                brush.setActiveClass(cls)
                setTool('Brush')
              }}
            >
              <i className="roi-dot" style={{ background: spec.hex }} />
              <span className="truncate">C{cls}</span>
              <small className="mono">{counts[cls]} px</small>
            </button>
          )
        })}
        <button
          type="button"
          aria-pressed={brush.activeClass === 0}
          className={'brush-class-btn ' + (brush.activeClass === 0 ? 'active' : '')}
          onClick={() => {
            brush.setActiveClass(0)
            setTool('Brush')
          }}
          title="Erase brush strokes"
        >
          <Eraser size={12} />
          <span>Erase</span>
        </button>
      </div>

      <Slider
        name="Brush radius"
        min={2}
        max={24}
        value={brush.radius}
        set={(r) => brush.setRadius(r)}
      />
      <div className="row">
        <label className="grow">
          Trees
          <select value={numTrees} onChange={(e) => setNumTrees(+e.target.value)}>
            {[12, 24, 48, 80].map((n) => (
              <option key={n} value={n}>
                {n} trees
              </option>
            ))}
          </select>
        </label>
        <label className="grow">
          Max depth
          <select value={maxDepth} onChange={(e) => setMaxDepth(+e.target.value)}>
            {[6, 10, 14].map((n) => (
              <option key={n} value={n}>
                Depth {n}
              </option>
            ))}
          </select>
        </label>
      </div>

      <button
        type="button"
        className="primary"
        disabled={busy || distinctClasses < 2}
        onClick={() => void runTrainAndPredict()}
      >
        <Play size={13} />
        {busy ? 'Training Random Forest…' : 'Train & Predict (WASM)'}
      </button>

      {error && <small className="danger">{error}</small>}

      {prediction && (
        <div className="card stack">
          <Toggle on={showOverlay} change={setShowOverlay}>
            Show live prediction overlay
          </Toggle>
          <div className="segment">
            <button
              type="button"
              className={viewMode === 'class' ? 'active' : ''}
              onClick={() => setViewMode('class')}
            >
              Class Map
            </button>
            <button
              type="button"
              className={viewMode === 'prob' ? 'active' : ''}
              onClick={() => setViewMode('prob')}
            >
              Probability P(c)
            </button>
          </div>
          {viewMode === 'prob' && prediction.classIds.length > 0 && (
            <label className="row">
              Probability class
              <select value={probClassIdx} onChange={(e) => setProbClassIdx(+e.target.value)}>
                {Array.from(prediction.classIds).map((cid, idx) => (
                  <option key={cid} value={idx}>
                    Class {cid}
                  </option>
                ))}
              </select>
            </label>
          )}
          <Slider
            name="Overlay α"
            min={0.1}
            max={0.85}
            step={0.05}
            value={opacity}
            set={setOpacity}
          />
        </div>
      )}

      {diagnostics && prediction && (
        <>
          <MetricGrid
            items={[
              ['OOB Accuracy', `${(diagnostics.oob_accuracy * 100).toFixed(1)}%`],
              ['Train Pixels', String(diagnostics.total_train_samples)],
              ['Features', String(diagnostics.feature_descriptors.length)],
              ['Classes', String(diagnostics.class_ids.length)],
            ]}
          />
          <table>
            <thead>
              <tr>
                <th>Class</th>
                <th>Area %</th>
                <th>OOB F1</th>
              </tr>
            </thead>
            <tbody>
              {diagnostics.per_class.map((c, idx) => {
                const pxCount = prediction.summary.class_pixel_counts[idx] ?? 0
                const totalPx = Math.max(1, prediction.width * prediction.height)
                const sw = BRUSH_CLASS_PALETTE[c.class_id as 1 | 2 | 3 | 4]?.hex ?? '#94a3b8'
                return (
                  <tr key={c.class_id}>
                    <td>
                      <i className="roi-dot" style={{ background: sw }} />
                      C{c.class_id}
                    </td>
                    <td className="mono">{((100 * pxCount) / totalPx).toFixed(1)}%</td>
                    <td className="mono">{(c.oob_f1 * 100).toFixed(1)}%</td>
                  </tr>
                )
              })}
            </tbody>
          </table>

          {topFeatures.length > 0 && (
            <div className="card stack">
              <small>Top Feature Importances (Gini)</small>
              <div className="feat-bars">
                {topFeatures.map((f) => (
                  <div key={f.name} className="feat-row">
                    <span className="truncate mono" title={f.name}>
                      {f.name}
                    </span>
                    <div className="feat-track">
                      <i style={{ width: `${Math.max(4, (f.importance / maxImp) * 100)}%` }} />
                    </div>
                    <small className="mono">{(f.importance * 100).toFixed(1)}%</small>
                  </div>
                ))}
              </div>
            </div>
          )}
        </>
      )}

      <div className="row">
        <button
          type="button"
          className="secondary grow"
          disabled={!modelJson}
          onClick={() => {
            if (!modelJson) return
            download('pixelogy-rf-classifier.json', modelJson)
            u.notify('Exported Random Forest classifier JSON model')
          }}
        >
          <Download size={13} /> Export Model JSON
        </button>
        <button
          type="button"
          className="secondary"
          title="Load saved classifier JSON and predict on active image"
          onClick={() => {
            const inp = document.createElement('input')
            inp.type = 'file'
            inp.accept = '.json'
            inp.onchange = () => {
              const f = inp.files?.[0]
              if (f) void importModelJson(f)
            }
            inp.click()
          }}
        >
          <Upload size={13} /> Load
        </button>
      </div>
    </div>
  )
}

async function computeBytesSha256Hex(bytes: Uint8Array): Promise<string> {
  const subtle = globalThis.crypto?.subtle
  if (subtle && typeof subtle.digest === 'function') {
    const buf = new Uint8Array(bytes.byteLength)
    buf.set(bytes)
    const digest = new Uint8Array(await subtle.digest('SHA-256', buf.buffer))
    return Array.from(digest, (b) => b.toString(16).padStart(2, '0')).join('')
  }
  const fallback = await verifyModelBytesSha256(bytes, '0'.repeat(64))
  return fallback.actualSha256
}

const MODEL_TASK_LABELS: Record<ModelTask, string> = {
  nuclei_segmentation_fluo: 'Nuclei Fluo',
  nuclei_segmentation_he: 'Nuclei H&E',
  nuclei_segmentation_3d: '3D Nuclei',
  cells_segmentation_2d_dual: 'Cells + Nuclei 2D',
  multiplex_if_cell_segmentation: 'Multiplex IF',
  spot_detection_2d: '2D Spots',
  spot_detection_3d: '3D Spots',
  image_denoising_restoration: 'Denoise / Restore',
  cell_boundary_watershed_2d: '2D Boundary',
  cell_segmentation_3d: '3D Cells',
  cell_segmentation_interactive: 'Interactive SAM',
  cell_tracking_transformer: 'Cell Tracking',
  instance_embedding: 'Embedding',
  scratch_wound_2d: 'Scratch Wound',
  virtual_stain_2d: 'Virtual Stain',
  gel_bands_2d: 'Gel & Blot Bands',
}

function resolveRunnerTask(entry: OnnxModelEntry): OnnxSegmentationTask | null {
  switch (entry.decoderTask) {
    case 'stardist_2d':
    case 'instanseg_2d':
    case 'spotiflow_2d':
    case 'image_to_image_2d':
    case 'boundary_watershed_2d':
    case 'microsam_mask':
      return entry.decoderTask
    case 'volume_3d_ort':
    case 'trackastra_ort':
      return null
    default:
      return entry.id.includes('microsam') || entry.id.includes('sam2')
        ? 'microsam_mask'
        : 'stardist_2d'
  }
}

export function LocalOnnxModelsPanel({ v }: { v: Session }) {
  const catalog = useMemo(() => listClearedModels(), [])
  const tierACount = useMemo(
    () => catalog.filter((entry) => (entry.tier ?? 'tier_a_tract') === 'tier_a_tract').length,
    [catalog],
  )
  const tierBCount = useMemo(
    () => catalog.filter((entry) => entry.tier === 'tier_b_gpu_ort').length,
    [catalog],
  )
  const desktop = isTauriDesktop()
  const [tierFilter, setTierFilter] = useState<'all' | ModelTier>('all')
  const [runtimesReport, setRuntimesReport] = useState<OnnxRuntimesReport | null>(null)
  const [runtimeProbeState, setRuntimeProbeState] = useState<'probing' | 'ready' | 'error'>('probing')
  const [installed, setInstalled] = useState<InstalledOnnxModelInfo[]>([])
  const [openRecipes, setOpenRecipes] = useState<Record<string, boolean>>({})
  const [downloadUrls, setDownloadUrls] = useState<Record<string, string>>({})
  const [verifyMsg, setVerifyMsg] = useState<Record<string, string>>({})
  const [computedDigests, setComputedDigests] = useState<Record<string, { fileName: string; sha256: string }>>({})
  const [confirmedManifestSha, setConfirmedManifestSha] = useState<Record<string, string>>({})
  const [expectedInputs, setExpectedInputs] = useState<Record<string, string>>({})
  const [lastMask, setLastMask] = useState<{
    modelName: string
    task: OnnxSegmentationTask
    objectCount: number
    executionProvider: string
    labels: Uint32Array
    width: number
    height: number
  } | null>(null)
  const [lastSpots, setLastSpots] = useState<{
    modelName: string
    executionProvider: string
    spots: Array<{ y: number; x: number; probability: number }>
    width: number
    height: number
  } | null>(null)
  const [lastRestored, setLastRestored] = useState<{
    modelName: string
    executionProvider: string
    restoredPlane: Float32Array
    snrDeltaDb?: number
    width: number
    height: number
  } | null>(null)
  const [showMask, setShowMask] = useState(true)
  const [showSpots, setShowSpots] = useState(true)
  const [showRestored, setShowRestored] = useState(true)
  const [maskOpacity, setMaskOpacity] = useState(0.42)
  const [restoredOpacity, setRestoredOpacity] = useState(0.85)
  const [busyId, setBusyId] = useState<string | null>(null)
  const [zooOpen, setZooOpen] = useState(false)
  const runner = useMemo(() => new OnnxModelRunner(), [])
  const mountedRef = useRef(true)
  const reqRef = useRef(0)

  useEffect(() => {
    mountedRef.current = true
    return () => {
      mountedRef.current = false
      reqRef.current++
    }
  }, [])

  // Reset ONNX results whenever active dataset, Z-slice, timepoint, or channel changes
  useEffect(() => {
    reqRef.current++
    setLastMask(null)
    setLastSpots(null)
    setLastRestored(null)
    setBusyId(null)
  }, [v.d, v.s.z, v.s.t, v.ch])

  const visibleCatalog = useMemo(() => {
    if (tierFilter === 'all') return catalog
    return catalog.filter((entry) => (entry.tier ?? 'tier_a_tract') === tierFilter)
  }, [catalog, tierFilter])

  useEffect(() => {
    let active = true
    setRuntimeProbeState('probing')
    void runner
      .listRuntimes()
      .then((report) => {
        if (active) {
          setRuntimesReport(report)
          setRuntimeProbeState('ready')
        }
      })
      .catch(() => {
        if (active) setRuntimeProbeState('error')
      })
    if (desktop) {
      void runner
        .listInstalledModels()
        .then((list) => {
          if (active) setInstalled(list)
        })
        .catch(() => {})
    }
    return () => {
      active = false
    }
  }, [desktop, runner])

  // Publish returned ONNX overlays non-destructively onto ScientificOverlay
  useEffect(() => {
    v.setAdvancedOverlay((prev) => ({
      ...prev,
      onnxMask:
        lastMask && showMask
          ? {
              labels: lastMask.labels,
              width: lastMask.width,
              height: lastMask.height,
              modelName: lastMask.modelName,
              objectCount: lastMask.objectCount,
              opacity: maskOpacity,
            }
          : undefined,
      onnxSpots:
        lastSpots && showSpots
          ? {
              spots: lastSpots.spots,
              width: lastSpots.width,
              height: lastSpots.height,
              modelName: lastSpots.modelName,
            }
          : undefined,
      onnxRestored:
        lastRestored && showRestored
          ? {
              plane: lastRestored.restoredPlane,
              width: lastRestored.width,
              height: lastRestored.height,
              modelName: lastRestored.modelName,
              snrDeltaDb: lastRestored.snrDeltaDb,
              opacity: restoredOpacity,
            }
          : undefined,
    }))
  }, [
    lastMask,
    showMask,
    maskOpacity,
    lastSpots,
    showSpots,
    lastRestored,
    showRestored,
    restoredOpacity,
    v.setAdvancedOverlay,
  ])

  useEffect(() => {
    return () => {
      v.setAdvancedOverlay((prev) => ({
        ...prev,
        onnxMask: undefined,
        onnxSpots: undefined,
        onnxRestored: undefined,
      }))
    }
  }, [v.setAdvancedOverlay])

  async function verifyLocalOnnxFile(entry: OnnxModelEntry, file: File) {
    const pinnedSha: string | null = (entry as { expectedSha256: string | null }).expectedSha256 ?? null
    const rawUserExpected = (expectedInputs[entry.id] ?? '').trim()
    if (!pinnedSha && rawUserExpected.length > 0 && !/^[0-9a-f]{64}$/i.test(rawUserExpected)) {
      const msg = 'Invalid expected SHA-256: must be exactly 64 hex characters'
      setVerifyMsg((prev) => ({ ...prev, [entry.id]: msg }))
      v.u.notify(msg)
      return
    }
    const ticket = ++reqRef.current
    setBusyId(entry.id)
    try {
      const bytes = new Uint8Array(await file.arrayBuffer())
      const actualSha256 = await computeBytesSha256Hex(bytes)
      if (!mountedRef.current || reqRef.current !== ticket) return
      setComputedDigests((prev) => ({ ...prev, [entry.id]: { fileName: file.name, sha256: actualSha256 } }))

      const userExpected = (rawUserExpected || confirmedManifestSha[entry.id] || '').trim().toLowerCase()
      const targetSha = pinnedSha ?? (userExpected || null)

      if (targetSha && /^[0-9a-f]{64}$/i.test(targetSha)) {
        const check = await verifyModelBytesSha256(bytes, targetSha)
        if (!mountedRef.current || reqRef.current !== ticket) return
        setVerifyMsg((prev) => ({
          ...prev,
          [entry.id]: check.valid
            ? `SHA-256 verified (${check.actualSha256.slice(0, 12)}...)`
            : `SHA-256 mismatch · got ${check.actualSha256.slice(0, 12)}...`,
        }))
        v.u.notify(
          check.valid
            ? `Verified ${entry.name} SHA-256 digest`
            : `SHA-256 mismatch for ${file.name}: execution blocked`,
        )
      } else {
        setVerifyMsg((prev) => ({
          ...prev,
          [entry.id]: `BYO-ONNX SHA-256 computed (${actualSha256.slice(0, 16)}...) · confirm manifest below`,
        }))
        v.u.notify(`Computed real SHA-256 for ${file.name}: ${actualSha256.slice(0, 12)}...`)
      }
    } catch (err) {
      if (mountedRef.current && reqRef.current === ticket) {
        setVerifyMsg((prev) => ({
          ...prev,
          [entry.id]: err instanceof Error ? err.message : String(err),
        }))
      }
    } finally {
      if (mountedRef.current && reqRef.current === ticket) {
        setBusyId(null)
      }
    }
  }

  async function runDesktopModel(entry: OnnxModelEntry) {
    if (!desktop) {
      copy(`pixelogy models inspect ${entry.id}`, v.u.notify)
      return
    }
    const task = resolveRunnerTask(entry)
    if (!task) {
      v.u.notify(
        `${entry.name} requires opt-in Tier B GPU / 3D ORT runtime (~/.pixelogy/runtimes/)`,
      )
      return
    }
    const rawUserExpected = (expectedInputs[entry.id] ?? '').trim()
    if (!entry.expectedSha256 && rawUserExpected.length > 0 && !/^[0-9a-f]{64}$/i.test(rawUserExpected)) {
      const msg = 'Invalid expected SHA-256: must be exactly 64 hex characters'
      setVerifyMsg((prev) => ({ ...prev, [entry.id]: msg }))
      v.u.notify(msg)
      return
    }
    const confirmedSha =
      confirmedManifestSha[entry.id] ??
      (/^[0-9a-f]{64}$/i.test(rawUserExpected) ? rawUserExpected.toLowerCase() : null)
    const ticket = ++reqRef.current
    setBusyId(entry.id)
    try {
      const slice = v.d.planes[v.s.z] ?? v.d.planes[0]!
      const hw = v.d.width * v.d.height
      const isRgbModel =
        entry.tasks.includes('nuclei_segmentation_he') ||
        entry.id.includes('brightfield') ||
        Boolean(v.d.rgb)
      const isMultiplexModel = entry.tasks.includes('multiplex_if_cell_segmentation')
      const channelCount = isRgbModel
        ? 3
        : isMultiplexModel
          ? Math.max(1, Math.min(slice.length, 4))
          : 1
      const f32 = new Float32Array(channelCount * hw)
      if (channelCount === 1) {
        const plane = slice[v.ch] ?? slice[0]!
        for (let i = 0; i < hw; i++) f32[i] = plane[i]!
      } else {
        for (let c = 0; c < channelCount; c++) {
          const plane = slice[c] ?? slice[0]!
          const offset = c * hw
          for (let i = 0; i < hw; i++) f32[offset + i] = plane[i]!
        }
      }
      const res = await runner.runSegmentation({
        modelId: entry.id,
        manifest: { ...entry, expectedSha256: confirmedSha ?? entry.expectedSha256 },
        task,
        inputNchw: f32,
        shape: [1, channelCount, v.d.height, v.d.width],
      })
      if (!mountedRef.current || reqRef.current !== ticket) return
      if (res.task === 'spotiflow_2d') {
        const spots = res.spots ?? []
        setLastSpots({
          modelName: entry.name,
          executionProvider: res.provenance.executionProvider,
          spots,
          width: res.width,
          height: res.height,
        })
        setLastMask(null)
        setLastRestored(null)
        setShowSpots(true)
        v.u.notify(
          `Spotiflow ${entry.name}: ${spots.length} subpixel spots (${res.provenance.executionProvider})`,
        )
      } else if (res.task === 'image_to_image_2d') {
        const restoredPlane = res.restoredPlane ?? new Float32Array(res.width * res.height)
        setLastRestored({
          modelName: entry.name,
          executionProvider: res.provenance.executionProvider,
          restoredPlane,
          snrDeltaDb: res.restoredSnrDeltaDb,
          width: res.width,
          height: res.height,
        })
        setLastMask(null)
        setLastSpots(null)
        setShowRestored(true)
        const snrText =
          res.restoredSnrDeltaDb !== undefined
            ? `${res.restoredSnrDeltaDb >= 0 ? '+' : ''}${res.restoredSnrDeltaDb.toFixed(2)} dB SNR`
            : 'non-destructive preview ready'
        v.u.notify(
          `Restored ${entry.name}: ${snrText} (raw pixels immutable, ${res.provenance.executionProvider})`,
        )
      } else {
        setLastMask({
          modelName: entry.name,
          task: res.task,
          objectCount: res.objectCount,
          executionProvider: res.provenance.executionProvider,
          labels: res.labels,
          width: res.width,
          height: res.height,
        })
        setLastSpots(null)
        setLastRestored(null)
        setShowMask(true)
        v.u.notify(
          `ONNX ${entry.name}: ${res.objectCount} instances (${res.provenance.executionProvider})`,
        )
      }
    } catch (err) {
      if (mountedRef.current && reqRef.current === ticket) {
        v.u.notify('ONNX run: ' + (err instanceof Error ? err.message : String(err)))
      }
    } finally {
      if (mountedRef.current && reqRef.current === ticket) {
        setBusyId(null)
      }
    }
  }

  const tractRuntime = runtimesReport?.runtimes.find((r) => r.id === 'tract_onnx_cpu')
  const webgpuRuntime = runtimesReport?.runtimes.find((r) => r.id === 'webgpu_ort')
  const nativeGpuRuntime = runtimesReport?.runtimes.find((r) => r.id === 'ort_dynamic_gpu')
  const tractReady = Boolean(desktop && tractRuntime?.available === true)
  const tractStatusLabel = !desktop
    ? 'Tier A: tract-onnx CPU (Desktop / CLI)'
    : runtimeProbeState === 'probing'
      ? 'Tier A: tract-onnx CPU (Probing...)'
      : tractReady
        ? 'Tier A: tract-onnx CPU Ready'
        : runtimeProbeState === 'error'
          ? 'Tier A: tract-onnx CPU (Probe Error)'
          : 'Tier A: tract-onnx CPU (Unavailable)'
  const tierBReady = desktop
    ? Boolean(nativeGpuRuntime?.available)
    : Boolean(runtimesReport?.webgpuProbe?.webgpuAvailable || webgpuRuntime?.available)

  return (
    <div className="stack" data-testid="onnx-models-panel">
      <button
        type="button"
        className="primary"
        data-testid="open-model-zoo-from-onnx-btn"
        onClick={() => {
          const ev = new CustomEvent('pixelogy-open-model-zoo', { cancelable: true })
          window.dispatchEvent(ev)
          if (!ev.defaultPrevented) setZooOpen(true)
        }}
        style={{ justifyContent: 'center' }}
      >
        <Sparkles size={13} /> Open Model Zoo (2D/3D Neural, SAM2, Denoise)
      </button>
      {zooOpen && <ModelZooModal v={v} open={zooOpen} onClose={() => setZooOpen(false)} />}

      <div className="row" style={{ flexWrap: 'wrap', justifyContent: 'flex-start' }}>
        <span className="tag green">
          <ShieldCheck size={12} /> 0 Bundled Weights
        </span>
        <span className="tag">
          <Cpu size={11} /> ~/.pixelogy/models/
        </span>
      </div>

      <div
        className="row"
        data-testid="onnx-runtime-status"
        style={{ flexWrap: 'wrap', justifyContent: 'flex-start' }}
      >
        <span className={'tag ' + (tractReady ? 'green' : '')}>
          {tractStatusLabel}
        </span>
        <span className={'tag ' + (tierBReady ? 'green' : '')}>
          {desktop
            ? tierBReady
              ? 'Tier B: ORT GPU Ready (~/.pixelogy/runtimes/)'
              : 'Tier B: ~/.pixelogy/runtimes/ (Opt-In ORT)'
            : tierBReady
              ? 'Tier B: WebGPU Ready (Opt-In ORT)'
              : 'Tier B: WebGPU / ORT Opt-In'}
        </span>
      </div>

      <small>
        {catalog.length} commercial-safe BYO-ONNX templates (MIT / BSD-3-Clause / Apache-2.0).
        Tier A runs on built-in pure-Rust tract-onnx; Tier B uses opt-in GPU / 3D ORT
        (~/.pixelogy/runtimes/ or browser WebGPU). Compute and pin your local SHA-256 manifest
        before execution; desktop installer stays &lt; 35 MB.
      </small>

      <div className="segment" role="group" aria-label="ONNX runtime tier filter">
        <button
          type="button"
          data-testid="onnx-filter-all"
          className={tierFilter === 'all' ? 'active' : ''}
          onClick={() => setTierFilter('all')}
        >
          All ({catalog.length})
        </button>
        <button
          type="button"
          data-testid="onnx-filter-tier-a"
          className={tierFilter === 'tier_a_tract' ? 'active' : ''}
          onClick={() => setTierFilter('tier_a_tract')}
        >
          Tier A: tract-onnx ({tierACount})
        </button>
        <button
          type="button"
          data-testid="onnx-filter-tier-b"
          className={tierFilter === 'tier_b_gpu_ort' ? 'active' : ''}
          onClick={() => setTierFilter('tier_b_gpu_ort')}
        >
          Tier B: GPU / 3D ORT ({tierBCount})
        </button>
      </div>

      {lastMask && (
        <div className="card stack" data-testid="onnx-mask-result">
          <div className="row" style={{ flexWrap: 'wrap' }}>
            <strong>ONNX Mask · {lastMask.modelName}</strong>
            <button type="button" className="secondary" onClick={() => setLastMask(null)}>
              Clear
            </button>
          </div>
          <MetricGrid
            items={[
              ['Instances', String(lastMask.objectCount)],
              ['Task', lastMask.task],
              ['Provider', lastMask.executionProvider],
              ['Dims', `${lastMask.width}x${lastMask.height}`],
            ]}
          />
          <Toggle on={showMask} change={setShowMask}>
            Display ONNX segmentation mask
          </Toggle>
          <Slider
            name="Mask α"
            min={0.1}
            max={0.85}
            step={0.05}
            value={maskOpacity}
            set={setMaskOpacity}
          />
        </div>
      )}

      {lastSpots && (
        <div className="card stack" data-testid="onnx-spots-result">
          <div className="row" style={{ flexWrap: 'wrap' }}>
            <strong>Spotiflow Spots · {lastSpots.modelName}</strong>
            <button type="button" className="secondary" onClick={() => setLastSpots(null)}>
              Clear
            </button>
          </div>
          <MetricGrid
            items={[
              ['Subpixel Spots', String(lastSpots.spots.length)],
              [
                'Mean Prob',
                lastSpots.spots.length > 0
                  ? (
                      lastSpots.spots.reduce((acc, s) => acc + s.probability, 0) /
                      lastSpots.spots.length
                    ).toFixed(2)
                  : '0.00',
              ],
              ['Provider', lastSpots.executionProvider],
              ['Dims', `${lastSpots.width}x${lastSpots.height}`],
            ]}
          />
          <Toggle on={showSpots} change={setShowSpots}>
            Display subpixel spot markers
          </Toggle>
          {lastSpots.spots.length > 0 && (
            <table>
              <thead>
                <tr>
                  <th>#</th>
                  <th>X (px)</th>
                  <th>Y (px)</th>
                  <th>Prob</th>
                </tr>
              </thead>
              <tbody>
                {lastSpots.spots.slice(0, 6).map((spot, idx) => (
                  <tr key={`${spot.x.toFixed(3)}-${spot.y.toFixed(3)}-${idx}`}>
                    <td className="mono">{idx + 1}</td>
                    <td className="mono">{spot.x.toFixed(2)}</td>
                    <td className="mono">{spot.y.toFixed(2)}</td>
                    <td className="mono">{spot.probability.toFixed(2)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      )}

      {lastRestored && (
        <div className="card stack" data-testid="onnx-restored-result">
          <div className="row" style={{ flexWrap: 'wrap' }}>
            <strong>Restored Preview · {lastRestored.modelName}</strong>
            <button type="button" className="secondary" onClick={() => setLastRestored(null)}>
              Clear
            </button>
          </div>
          <span className="tag green" style={{ alignSelf: 'flex-start' }}>
            Non-Destructive Preview (Raw Pixels Immutable)
          </span>
          <MetricGrid
            items={[
              [
                'SNR Delta',
                lastRestored.snrDeltaDb !== undefined
                  ? `${lastRestored.snrDeltaDb >= 0 ? '+' : ''}${lastRestored.snrDeltaDb.toFixed(2)} dB`
                  : 'N/A',
              ],
              ['Provider', lastRestored.executionProvider],
              ['Dims', `${lastRestored.width}x${lastRestored.height}`],
              ['Preview', showRestored ? 'Visible' : 'Hidden'],
            ]}
          />
          <Toggle on={showRestored} change={setShowRestored}>
            Show non-destructive denoised preview
          </Toggle>
          <Slider
            name="Preview α"
            min={0.1}
            max={1.0}
            step={0.05}
            value={restoredOpacity}
            set={setRestoredOpacity}
          />
        </div>
      )}

      {visibleCatalog.map((entry) => {
        const isInstalled = installed.some((i) => i.id === entry.id)
        const isTierB = entry.tier === 'tier_b_gpu_ort'
        const runnableTask = resolveRunnerTask(entry)
        const cliCmd = `pixelogy models inspect ${entry.id}`
        const pinnedSha: string | null = (entry as { expectedSha256: string | null }).expectedSha256 ?? null
        const confirmedSha = confirmedManifestSha[entry.id]
        const displaySha = pinnedSha ?? confirmedSha ?? null
        const computed = computedDigests[entry.id]
        const recipeOpen = Boolean(openRecipes[entry.id])
        return (
          <div key={entry.id} className="card stack" data-testid={`onnx-model-card-${entry.id}`}>
            <div className="row" style={{ flexWrap: 'wrap', alignItems: 'flex-start' }}>
              <strong style={{ flex: '1 1 160px' }}>{entry.name}</strong>
              <span className="tag green">{entry.spdxId}</span>
            </div>
            <div className="row" style={{ flexWrap: 'wrap', justifyContent: 'flex-start' }}>
              <span className={'tag ' + (isTierB ? 'amber' : '')}>
                {isTierB ? 'Tier B · GPU / 3D ORT' : 'Tier A · tract-onnx'}
              </span>
              {entry.tasks.map((taskKey) => (
                <span key={taskKey} className="tag">
                  {MODEL_TASK_LABELS[taskKey] ?? taskKey}
                </span>
              ))}
            </div>
            <div className="row" style={{ flexWrap: 'wrap' }}>
              <small className="mono">{entry.sizeMb.toFixed(1)} MB</small>
              <small className="mono" title={displaySha ?? 'Bring-Your-Own-ONNX manifest digest'}>
                {displaySha ? `SHA-256 ${displaySha.slice(0, 12)}...` : 'BYO-ONNX · unpinned'}
              </small>
            </div>
            <div className="row" style={{ flexWrap: 'wrap', justifyContent: 'flex-start', gap: 4 }}>
              {entry.trainingDatasets.map((dataset) => (
                <span
                  key={dataset}
                  className="tag"
                  style={{
                    fontSize: 10,
                    maxWidth: '100%',
                    whiteSpace: 'normal',
                    overflowWrap: 'anywhere',
                  }}
                >
                  {dataset}
                </span>
              ))}
            </div>
            {entry.exportRecipe && (
              <div className="stack" style={{ gap: 6 }}>
                <button
                  type="button"
                  className="secondary"
                  aria-expanded={recipeOpen}
                  style={{ justifyContent: 'space-between', width: '100%' }}
                  onClick={() =>
                    setOpenRecipes((prev) => ({ ...prev, [entry.id]: !prev[entry.id] }))
                  }
                >
                  <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                    <Terminal size={12} /> Export .onnx Recipe
                  </span>
                  {recipeOpen ? <ChevronUp size={12} /> : <ChevronDown size={12} />}
                </button>
                {recipeOpen && (
                  <div className="stack" style={{ gap: 6 }}>
                    <pre className="mono" style={{ margin: 0, fontSize: 10, padding: '6px 8px' }}>
                      {entry.exportRecipe}
                    </pre>
                    <button
                      type="button"
                      className="secondary"
                      onClick={() => copy(entry.exportRecipe!, v.u.notify)}
                    >
                      <Copy size={12} /> Copy Export Recipe
                    </button>
                  </div>
                )}
              </div>
            )}
            {pinnedSha === null && (
              <input
                type="text"
                aria-label={`Expected SHA-256 for ${entry.name}`}
                placeholder="Optional expected 64-hex SHA-256 manifest digest..."
                value={expectedInputs[entry.id] ?? ''}
                onChange={(e) =>
                  setExpectedInputs((prev) => ({ ...prev, [entry.id]: e.target.value }))
                }
              />
            )}
            {desktop && !isInstalled && (
              <div className="row" style={{ flexWrap: 'wrap' }}>
                <input
                  type="url"
                  className="grow"
                  aria-label={`Permissive HTTPS model URL for ${entry.name}`}
                  placeholder="https://huggingface.co/.../model.onnx (opt-in)"
                  disabled={v.u.privacy === 'Air-gapped' || busyId !== null}
                  value={downloadUrls[entry.id] ?? ''}
                  onChange={(e) =>
                    setDownloadUrls((prev) => ({ ...prev, [entry.id]: e.target.value }))
                  }
                />
                <button
                  type="button"
                  className="secondary"
                  disabled={
                    v.u.privacy === 'Air-gapped' ||
                    busyId !== null ||
                    !(downloadUrls[entry.id] ?? '').trim() ||
                    !(pinnedSha || /^[0-9a-f]{64}$/i.test((expectedInputs[entry.id] ?? '').trim()))
                  }
                  onClick={() => {
                    const url = (downloadUrls[entry.id] ?? '').trim()
                    const sha = (pinnedSha ?? (expectedInputs[entry.id] ?? '').trim()).toLowerCase()
                    setBusyId(entry.id)
                    void invokeInstallOnnxModelFromUrl(url, {
                      id: entry.id,
                      name: entry.name,
                      version: entry.version,
                      license: entry.license,
                      spdx_id: entry.spdxId,
                      commercial_safe: entry.commercialSafe,
                      expected_sha256: sha,
                      size_mb: entry.sizeMb,
                      tasks: entry.tasks,
                      training_datasets: entry.trainingDatasets,
                      citation: entry.citation,
                      source_url: entry.sourceUrl,
                      notes: entry.notes,
                    })
                      .then(async () => {
                        setVerifyMsg((prev) => ({
                          ...prev,
                          [entry.id]: `Downloaded & verified (${sha.slice(0, 12)}...)`,
                        }))
                        v.u.notify(`Installed ${entry.name} locally`)
                        const refreshed = await invokeListInstalledOnnxModels()
                        if (Array.isArray(refreshed)) {
                          setInstalled(refreshed as unknown as InstalledOnnxModelInfo[])
                        }
                      })
                      .catch((err) => {
                        const msg = err instanceof Error ? err.message : String(err)
                        setVerifyMsg((prev) => ({ ...prev, [entry.id]: msg }))
                        v.u.notify(msg)
                      })
                      .finally(() => setBusyId(null))
                  }}
                >
                  <Download size={12} /> Install URL
                </button>
              </div>
            )}
            {verifyMsg[entry.id] && <small className="mono">{verifyMsg[entry.id]}</small>}
            {pinnedSha === null && computed && confirmedSha !== computed.sha256 && (
              <div className="row" style={{ flexWrap: 'wrap' }}>
                <button
                  type="button"
                  className="secondary grow"
                  onClick={() => {
                    setConfirmedManifestSha((prev) => ({ ...prev, [entry.id]: computed.sha256 }))
                    setExpectedInputs((prev) => ({ ...prev, [entry.id]: computed.sha256 }))
                    setVerifyMsg((prev) => ({
                      ...prev,
                      [entry.id]: `Confirmed local manifest SHA-256 (${computed.sha256.slice(0, 12)}...)`,
                    }))
                    v.u.notify(`Confirmed BYO-ONNX manifest digest for ${computed.fileName}`)
                  }}
                >
                  <CheckCircle2 size={12} /> Confirm Manifest SHA-256
                </button>
                <button
                  type="button"
                  className="secondary"
                  onClick={() => copy(computed.sha256, v.u.notify)}
                >
                  <Copy size={12} /> Copy Hash
                </button>
              </div>
            )}
            <div className="row" style={{ flexWrap: 'wrap' }}>
              <button
                type="button"
                className="secondary grow"
                disabled={busyId !== null}
                onClick={() => {
                  const inp = document.createElement('input')
                  inp.type = 'file'
                  inp.accept = '.onnx'
                  inp.onchange = () => {
                    const f = inp.files?.[0]
                    if (f) void verifyLocalOnnxFile(entry, f)
                  }
                  inp.click()
                }}
              >
                <FolderOpen size={12} /> {pinnedSha ? 'Verify .onnx' : 'Hash / Verify .onnx'}
              </button>
              {desktop && isInstalled && runnableTask ? (
                <button
                  type="button"
                  className="primary"
                  disabled={busyId !== null}
                  onClick={() => void runDesktopModel(entry)}
                >
                  <CheckCircle2 size={12} /> Run
                </button>
              ) : (
                <button
                  type="button"
                  className="secondary"
                  onClick={() => copy(cliCmd, v.u.notify)}
                >
                  <Copy size={12} /> CLI cmd
                </button>
              )}
            </div>
          </div>
        )
      })}
    </div>
  )
}
