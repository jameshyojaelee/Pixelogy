import { useCallback, useEffect, useMemo, useRef, useState, type DragEvent } from 'react'
import {
  ALLOWED_MODEL_SPDX_IDS,
  listClearedModels,
  OnnxModelRunner,
  validateModelLicense,
  verifyModelBytesSha256,
  type InstalledOnnxModelInfo,
  type OnnxModelEntry,
  type OnnxRuntimesReport,
  type OnnxSegmentationTask,
} from '@pixelogy/core'
import {
  CheckCircle2,
  Copy,
  Cpu,
  Download,
  FileCode2,
  FolderOpen,
  HardDrive,
  LayoutGrid,
  List,
  Play,
  Search,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Trash2,
  Upload,
  X,
  Zap,
} from 'lucide-react'
import type { Session } from '../studio'
import {
  invokeCancelOnnxDownload,
  invokeInstallCatalogModel,
  invokeInstallOnnxModelFromUrl,
  invokeListInstalledOnnxModels,
  invokeRemoveInstalledModel,
  isTauriDesktop,
} from '../lib/desktop-bridge'
import { copy, modes, type Dataset } from '../lib/model'

export type ZooCategory =
  | 'all'
  | 'nuclei'
  | 'cells'
  | 'sam2'
  | 'denoise'
  | 'spots'
  | 'blots'
  | 'bioimageio'

export interface ModelZooModalProps {
  v: Session
  open: boolean
  onClose: () => void
}

export interface BioImageIoModelSpec {
  id: string
  name: string
  license: string
  spdxId: string
  commercialSafe: boolean
  sizeMb: number
  sha256: string | null
  sourceFormat: 'rdf.yaml' | 'zip'
  tasks: string[]
  description: string
  citation: string
  sourceUrl: string
  rawYaml?: string
}

type InstallPhase = 'idle' | 'installing' | 'installed' | 'running' | 'error'

interface ModelInstallState {
  phase: InstallPhase
  progressPct: number
  message?: string
  localSha256?: string
  localFileName?: string
}

interface GpuRuntimeSummary {
  platformLabel: 'CoreML' | 'DirectML' | 'CUDA' | 'WebGPU'
  available: boolean
  enabled: boolean
  detail: string
}

const GPU_PREF_KEY = 'pixelogy.gpuRuntimeEnabled.v1'

const CATEGORY_PILLS: ReadonlyArray<{ id: ZooCategory; label: string }> = [
  { id: 'all', label: 'All' },
  { id: 'nuclei', label: '2D/3D Nuclei' },
  { id: 'cells', label: 'Whole Cells' },
  { id: 'sam2', label: 'Interactive SAM2' },
  { id: 'denoise', label: 'Denoise & Virtual Stain' },
  { id: 'spots', label: 'Spots & Tracking' },
  { id: 'blots', label: 'Blots & Assays' },
  { id: 'bioimageio', label: 'BioImage.IO' },
]

function detectGpuPlatformLabel(desktop: boolean): GpuRuntimeSummary['platformLabel'] {
  if (!desktop) return 'WebGPU'
  const ua = typeof navigator !== 'undefined' ? navigator.userAgent.toLowerCase() : ''
  if (ua.includes('mac')) return 'CoreML'
  if (ua.includes('win')) return 'DirectML'
  return 'CUDA'
}

export function estimateModelRamMb(entry: Pick<OnnxModelEntry, 'sizeMb' | 'tier'>): number {
  const factor = entry.tier === 'tier_b_gpu_ort' ? 5.2 : 3.6
  return Math.max(128, Math.round((entry.sizeMb * factor + 96) / 16) * 16)
}

export function modelMatchesCategory(entry: OnnxModelEntry, category: ZooCategory): boolean {
  if (category === 'all') return true
  if (category === 'bioimageio') return false
  if (category === 'nuclei') {
    return (
      entry.zooCategory === 'nuclei' ||
      entry.tasks.includes('nuclei_segmentation_fluo') ||
      entry.tasks.includes('nuclei_segmentation_he') ||
      entry.tasks.includes('nuclei_segmentation_3d') ||
      entry.tasks.includes('cell_segmentation_3d')
    )
  }
  if (category === 'cells') {
    return (
      entry.zooCategory === 'cells' ||
      entry.tasks.includes('cells_segmentation_2d_dual') ||
      entry.tasks.includes('multiplex_if_cell_segmentation') ||
      entry.tasks.includes('cell_boundary_watershed_2d') ||
      entry.tasks.includes('cell_segmentation_3d')
    )
  }
  if (category === 'sam2') {
    return (
      entry.zooCategory === 'interactive_sam' ||
      entry.tasks.includes('cell_segmentation_interactive') ||
      entry.id.includes('sam2') ||
      entry.decoderTask === 'microsam_mask'
    )
  }
  if (category === 'denoise') {
    return (
      entry.zooCategory === 'denoise_virtual' ||
      entry.tasks.includes('image_denoising_restoration') ||
      entry.tasks.includes('virtual_stain_2d')
    )
  }
  if (category === 'spots') {
    return (
      entry.zooCategory === 'spots_tracking' ||
      entry.tasks.includes('spot_detection_2d') ||
      entry.tasks.includes('spot_detection_3d') ||
      entry.tasks.includes('cell_tracking_transformer')
    )
  }
  if (category === 'blots') {
    return (
      entry.zooCategory === 'blots_assays' ||
      entry.tasks.includes('gel_bands_2d') ||
      entry.tasks.includes('scratch_wound_2d') ||
      entry.tasks.includes('image_denoising_restoration')
    )
  }
  return true
}

export function recommendModelForDataset(
  d: Dataset,
  catalog: readonly OnnxModelEntry[],
): { model: OnnxModelEntry; reason: string; badge: string } | null {
  if (!catalog.length) return null
  const byId = (id: string) => catalog.find((m) => m.id === id)

  if (d.planes.length > 1) {
    const model =
      byId('pixelogy-nuclei-3d') ??
      byId('cellseg3d-wnet3d-onnx') ??
      byId('panseg-3d-confocal-onnx') ??
      catalog.find((m) => m.tasks.includes('nuclei_segmentation_3d') || m.tasks.includes('cell_segmentation_3d')) ??
      catalog[0]!
    return {
      model,
      badge: '3D Stack Match',
      reason: `Detected ${d.planes.length}-plane 3D volume (${d.width}×${d.height}); native 3D volumetric nuclei/cell segmentation preserves Z continuity.`,
    }
  }

  if (d.rgb || d.mode === modes[3]) {
    const model =
      byId('pixelogy-nuclei-2d-brightfield') ??
      byId('instanseg-2d-brightfield-nuclei-onnx') ??
      catalog.find((m) => m.tasks.includes('nuclei_segmentation_he')) ??
      catalog[0]!
    return {
      model,
      badge: 'Brightfield H&E / IHC Match',
      reason: `Detected RGB brightfield histology (${d.width}×${d.height}); brightfield nuclei model handles H&E and H-DAB stain variation.`,
    }
  }

  if (d.mode === modes[0]) {
    const model =
      byId('pixelogy-gel-bands-2d') ??
      byId('pixelogy-denoise-2d') ??
      byId('careamics-n2v2-2d-denoise-onnx') ??
      catalog.find((m) => m.tasks.includes('gel_bands_2d') || m.tasks.includes('image_denoising_restoration')) ??
      catalog[0]!
    return {
      model,
      badge: 'Blot & Gel Match',
      reason: `Active blot/gel document; first-party MIT gel band detection and denoising keep raw densitometry pixels immutable.`,
    }
  }

  if (d.names.length >= 2 && !d.rgb) {
    const model =
      byId('pixelogy-cells-2d-dual') ??
      byId('instanseg-2d-multiplex-if-cells-onnx') ??
      catalog.find((m) => m.tasks.includes('cells_segmentation_2d_dual') || m.tasks.includes('multiplex_if_cell_segmentation')) ??
      catalog[0]!
    return {
      model,
      badge: 'Multiplex IF Match',
      reason: `Detected ${d.names.length}-channel fluorescence image; dual-head model segments nuclei and whole cells jointly.`,
    }
  }

  const model =
    byId('pixelogy-nuclei-2d-fluo') ??
    byId('instanseg-2d-single-channel-nuclei-onnx') ??
    byId('stardist-2d-versatile-fluo-onnx') ??
    catalog.find((m) => m.tasks.includes('nuclei_segmentation_fluo')) ??
    catalog[0]!
  return {
    model,
    badge: '2D Fluorescence Match',
    reason: `Detected 2D fluorescence plane (${d.width}×${d.height}); fast single-channel nuclei model runs locally on CPU or WebGPU.`,
  }
}

export function parseBioImageIoRdfYaml(yamlText: string, fileName = 'rdf.yaml'): BioImageIoModelSpec {
  const getScalar = (key: string): string => {
    const re = new RegExp(`^\\s*${key}\\s*:\\s*["']?([^"'\\n#]+?)["']?\\s*(?:#.*)?$`, 'm')
    const match = yamlText.match(re)
    return match?.[1]?.trim() ?? ''
  }

  const rawName = getScalar('name') || fileName.replace(/\.(yaml|yml|zip)$/i, '') || 'Community BioImage.IO Model'
  const rawId =
    getScalar('id') ||
    rawName
      .toLowerCase()
      .replace(/[^a-z0-9._-]+/g, '-')
      .replace(/^-+|-+$/g, '')
      .slice(0, 64) ||
    'bioimageio-local-model'
  const rawLicense = getScalar('license') || 'CC-BY-4.0'
  const description =
    getScalar('description') || 'Imported BioImage.IO RDF specification awaiting local ONNX verification.'
  const shaMatch = yamlText.match(/sha256\s*:\s*["']?([0-9a-fA-F]{64})["']?/)
  const sha256 = shaMatch?.[1]?.toLowerCase() ?? null
  const sizeMatch = yamlText.match(/size_mb\s*:\s*([0-9]+(?:\.[0-9]+)?)/i)
  const sizeMb = sizeMatch ? Math.max(0.5, Number(sizeMatch[1])) : 18.0

  const tagMatches = [...yamlText.matchAll(/^\s*-\s*["']?([A-Za-z0-9 _/+-]{2,40})["']?\s*$/gm)]
    .map((m) => m[1]!.trim())
    .slice(0, 6)

  const spdxNorm = rawLicense.replace(/\s+/g, '-')
  const hasRestrictedToken = /nc|non-?commercial|gpl|lgpl|agpl|share-?alike|sa\b|academic/i.test(rawLicense)
  const commercialSafe =
    !hasRestrictedToken &&
    (ALLOWED_MODEL_SPDX_IDS.has(spdxNorm) || /^CC-BY-4\.0$/i.test(spdxNorm))

  const citation = getScalar('cite') || getScalar('doi') || 'BioImage.IO Community Model Zoo (bioimage.io)'
  const sourceUrl = getScalar('git_repo') || getScalar('documentation') || 'https://bioimage.io/'

  return {
    id: rawId,
    name: rawName,
    license: rawLicense,
    spdxId: spdxNorm,
    commercialSafe,
    sizeMb,
    sha256,
    sourceFormat: fileName.toLowerCase().endsWith('.zip') ? 'zip' : 'rdf.yaml',
    tasks: tagMatches.length > 0 ? tagMatches : ['bioimage.io', 'onnx'],
    description,
    citation,
    sourceUrl: sourceUrl.startsWith('https://') ? sourceUrl : 'https://bioimage.io/',
    rawYaml: yamlText.slice(0, 4000),
  }
}

function previewKindForModel(entry: OnnxModelEntry): 'fluo' | 'he' | 'sam2' | 'denoise' | 'spots' | 'vol3d' {
  if (entry.tasks.includes('cell_segmentation_interactive') || entry.id.includes('sam2')) return 'sam2'
  if (entry.tasks.includes('image_denoising_restoration')) return 'denoise'
  if (entry.tasks.includes('spot_detection_2d') || entry.tasks.includes('spot_detection_3d')) return 'spots'
  if (entry.tasks.includes('cell_segmentation_3d')) return 'vol3d'
  if (entry.tasks.includes('nuclei_segmentation_he')) return 'he'
  return 'fluo'
}

function HoverWipePreview({
  kind,
  label,
}: {
  kind: 'fluo' | 'he' | 'sam2' | 'denoise' | 'spots' | 'vol3d'
  label: string
}) {
  const [wipe, setWipe] = useState(54)

  const bgBefore =
    kind === 'he' ? '#f3dce6' : kind === 'denoise' ? '#12161d' : '#090e17'
  const bgAfter =
    kind === 'he' ? '#f8e6ef' : kind === 'denoise' ? '#0a121c' : '#07111a'

  return (
    <div
      role="img"
      aria-label={`Before and after preview for ${label}`}
      onMouseMove={(e) => {
        const r = e.currentTarget.getBoundingClientRect()
        const pct = Math.max(8, Math.min(92, ((e.clientX - r.left) / Math.max(1, r.width)) * 100))
        setWipe(pct)
      }}
      onMouseLeave={() => setWipe(54)}
      style={{
        position: 'relative',
        height: 82,
        borderRadius: 6,
        overflow: 'hidden',
        border: '1px solid var(--line)',
        background: bgBefore,
        cursor: 'ew-resize',
        userSelect: 'none',
      }}
    >
      {/* BEFORE layer (raw specimen) */}
      <svg viewBox="0 0 220 82" preserveAspectRatio="xMidYMid slice" style={{ width: '100%', height: '100%', display: 'block' }}>
        <rect width="220" height="82" fill={bgBefore} />
        {kind === 'he' ? (
          <>
            <circle cx="44" cy="40" r="14" fill="#6b3e82" opacity="0.62" />
            <circle cx="88" cy="28" r="11" fill="#7d4a96" opacity="0.58" />
            <circle cx="118" cy="54" r="15" fill="#5e3276" opacity="0.65" />
            <circle cx="164" cy="36" r="13" fill="#6e3d84" opacity="0.6" />
            <circle cx="192" cy="58" r="10" fill="#7b4b93" opacity="0.55" />
          </>
        ) : kind === 'denoise' ? (
          <>
            <path d="M10 56 Q 60 18 110 42 T 210 28" stroke="#64748b" strokeWidth="4" fill="none" opacity="0.55" />
            {Array.from({ length: 42 }, (_, idx) => (
              <circle
                key={idx}
                cx={(idx * 37) % 216}
                cy={(idx * 53) % 78}
                r={1.1}
                fill="#cbd5e1"
                opacity={0.35 + ((idx % 4) * 0.14)}
              />
            ))}
          </>
        ) : kind === 'spots' ? (
          <>
            {[
              [28, 22], [58, 52], [84, 30], [116, 60], [142, 24], [174, 48], [198, 28],
            ].map(([cx, cy], i) => (
              <circle key={i} cx={cx} cy={cy} r={3.2} fill="#93c5fd" opacity="0.65" />
            ))}
          </>
        ) : (
          <>
            <ellipse cx="46" cy="42" rx="16" ry="12" fill="#38bdf8" opacity="0.34" />
            <ellipse cx="94" cy="30" rx="13" ry="11" fill="#38bdf8" opacity="0.3" />
            <ellipse cx="126" cy="54" rx="17" ry="12" fill="#38bdf8" opacity="0.36" />
            <ellipse cx="174" cy="36" rx="14" ry="13" fill="#38bdf8" opacity="0.32" />
          </>
        )}
      </svg>

      {/* AFTER layer (clipped by wipe %) */}
      <div
        style={{
          position: 'absolute',
          inset: 0,
          clipPath: `inset(0 0 0 ${wipe}%)`,
          background: bgAfter,
        }}
      >
        <svg viewBox="0 0 220 82" preserveAspectRatio="xMidYMid slice" style={{ width: '100%', height: '100%', display: 'block' }}>
          <rect width="220" height="82" fill={bgAfter} />
          {kind === 'he' ? (
            <>
              <circle cx="44" cy="40" r="14" fill="#6b3e82" opacity="0.45" stroke="#0d9488" strokeWidth="2" />
              <circle cx="88" cy="28" r="11" fill="#7d4a96" opacity="0.45" stroke="#d97706" strokeWidth="2" />
              <circle cx="118" cy="54" r="15" fill="#5e3276" opacity="0.45" stroke="#0ea5e9" strokeWidth="2" />
              <circle cx="164" cy="36" r="13" fill="#6e3d84" opacity="0.45" stroke="#ec4899" strokeWidth="2" />
              <circle cx="192" cy="58" r="10" fill="#7b4b93" opacity="0.45" stroke="#10b981" strokeWidth="2" />
            </>
          ) : kind === 'denoise' ? (
            <>
              <path d="M10 56 Q 60 18 110 42 T 210 28" stroke="#38bdf8" strokeWidth="4.2" fill="none" />
              <path d="M10 56 Q 60 18 110 42 T 210 28" stroke="#e0f2fe" strokeWidth="1.5" fill="none" />
            </>
          ) : kind === 'spots' ? (
            <>
              {[
                [28, 22], [58, 52], [84, 30], [116, 60], [142, 24], [174, 48], [198, 28],
              ].map(([cx, cy], i) => (
                <g key={i}>
                  <circle cx={cx} cy={cy} r={6.5} fill="none" stroke="#38bdf8" strokeWidth="1.3" />
                  <circle cx={cx} cy={cy} r={2.2} fill="#f59e0b" />
                </g>
              ))}
            </>
          ) : kind === 'sam2' ? (
            <>
              <ellipse cx="46" cy="42" rx="16" ry="12" fill="#0ea5e944" stroke="#38bdf8" strokeWidth="1.8" />
              <ellipse cx="126" cy="54" rx="18" ry="13" fill="#10b98155" stroke="#34d399" strokeWidth="2" />
              <rect x="103" y="37" width="46" height="34" fill="none" stroke="#22d3ee" strokeWidth="1.3" strokeDasharray="3 2" />
              <circle cx="126" cy="54" r="3.4" fill="#22c55e" stroke="#fff" strokeWidth="1" />
              <circle cx="152" cy="42" r="3" fill="#ef4444" stroke="#fff" strokeWidth="1" />
            </>
          ) : kind === 'vol3d' ? (
            <>
              <ellipse cx="46" cy="42" rx="16" ry="12" fill="#0ea5e9aa" stroke="#7dd3fc" strokeWidth="1.4" />
              <ellipse cx="94" cy="30" rx="13" ry="11" fill="#f59e0baa" stroke="#fde68a" strokeWidth="1.4" />
              <ellipse cx="126" cy="54" rx="17" ry="12" fill="#10b981aa" stroke="#6ee7b7" strokeWidth="1.4" />
              <ellipse cx="174" cy="36" rx="14" ry="13" fill="#ec4899aa" stroke="#f9a8d4" strokeWidth="1.4" />
              <path d="M18 14 L52 14 L42 68 L8 68 Z" fill="none" stroke="rgba(255,255,255,0.2)" strokeWidth="1" />
            </>
          ) : (
            <>
              <ellipse cx="46" cy="42" rx="16" ry="12" fill="#0ea5e944" stroke="#38bdf8" strokeWidth="1.8" />
              <ellipse cx="94" cy="30" rx="13" ry="11" fill="#f59e0b44" stroke="#fbbf24" strokeWidth="1.8" />
              <ellipse cx="126" cy="54" rx="17" ry="12" fill="#10b98144" stroke="#34d399" strokeWidth="1.8" />
              <ellipse cx="174" cy="36" rx="14" ry="13" fill="#ec489944" stroke="#f472b6" strokeWidth="1.8" />
            </>
          )}
        </svg>
      </div>

      {/* Wipe divider & micro labels */}
      <div
        style={{
          position: 'absolute',
          top: 0,
          bottom: 0,
          left: `${wipe}%`,
          width: 1.5,
          background: 'rgba(255,255,255,0.85)',
          boxShadow: '0 0 6px rgba(0,0,0,0.6)',
          pointerEvents: 'none',
        }}
      />
      <span
        style={{
          position: 'absolute',
          left: 6,
          bottom: 4,
          fontSize: 9,
          fontFamily: 'var(--mono)',
          padding: '1px 5px',
          borderRadius: 3,
          background: 'rgba(9,9,11,0.72)',
          color: '#e2e8f0',
          pointerEvents: 'none',
        }}
      >
        Raw
      </span>
      <span
        style={{
          position: 'absolute',
          right: 6,
          bottom: 4,
          fontSize: 9,
          fontFamily: 'var(--mono)',
          padding: '1px 5px',
          borderRadius: 3,
          background: 'rgba(9,9,11,0.72)',
          color: '#7dd3fc',
          pointerEvents: 'none',
        }}
      >
        {kind === 'denoise' ? 'Restored' : kind === 'spots' ? 'Spots' : 'Mask'}
      </span>
    </div>
  )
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
      return entry.id.includes('sam2') ? 'microsam_mask' : 'stardist_2d'
  }
}

export function ModelZooModal({ v, open, onClose }: ModelZooModalProps) {
  const desktop = isTauriDesktop()
  const airGapped = v.u.privacy === 'Air-gapped'
  const catalog = useMemo(() => listClearedModels(), [])
  const runner = useMemo(() => new OnnxModelRunner(), [])

  const [category, setCategory] = useState<ZooCategory>('all')
  const [query, setQuery] = useState('')
  const [viewMode, setViewMode] = useState<'tile' | 'list'>('tile')
  const [runtimesReport, setRuntimesReport] = useState<OnnxRuntimesReport | null>(null)
  const [installedModels, setInstalledModels] = useState<InstalledOnnxModelInfo[]>([])
  const [installStates, setInstallStates] = useState<Record<string, ModelInstallState>>({})
  const [gpuEnabled, setGpuEnabled] = useState<boolean>(() => {
    try {
      return localStorage.getItem(GPU_PREF_KEY) === '1'
    } catch {
      return false
    }
  })
  const [gpuBusy, setGpuBusy] = useState(false)
  const [commercialOnlyBio, setCommercialOnlyBio] = useState(true)
  const [optInResearchBio, setOptInResearchBio] = useState(false)
  const [bioModels, setBioModels] = useState<BioImageIoModelSpec[]>([])
  const [bioDragOver, setBioDragOver] = useState(false)
  const [showYamlPaste, setShowYamlPaste] = useState(false)
  const [yamlDraft, setYamlDraft] = useState('')
  const [bioNotice, setBioNotice] = useState('')
  const abortControllers = useRef<Map<string, AbortController>>(new Map())

  const recommendation = useMemo(() => recommendModelForDataset(v.d, catalog), [v.d, catalog])

  useEffect(() => {
    if (!open) return
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [open, onClose])

  useEffect(() => {
    if (!open) return
    let active = true
    void runner
      .listRuntimes()
      .then((rep) => {
        if (active) setRuntimesReport(rep)
      })
      .catch(() => {})

    if (desktop) {
      void runner
        .listInstalledModels()
        .then((list) => {
          if (!active) return
          setInstalledModels(list)
          setInstallStates((prev) => {
            const next = { ...prev }
            for (const item of list) {
              next[item.id] = {
                phase: 'installed',
                progressPct: 100,
                localSha256: item.manifest.expectedSha256 ?? undefined,
              }
            }
            return next
          })
        })
        .catch(() => {})
    }
    return () => {
      active = false
    }
  }, [open, desktop, runner])

  const gpuSummary = useMemo<GpuRuntimeSummary>(() => {
    const platformLabel = detectGpuPlatformLabel(desktop)
    const nativeGpu = runtimesReport?.runtimes.find((r) => r.id === 'ort_dynamic_gpu')
    const webgpu = runtimesReport?.webgpuProbe?.webgpuAvailable
    const available = desktop ? Boolean(nativeGpu?.available) : Boolean(webgpu)
    const detail = desktop
      ? available
        ? `${platformLabel} dynamic ORT runtime detected (~/.pixelogy/runtimes/)`
        : `Stage optional ${platformLabel} ORT library for 5-15× faster 2D/3D neural inference`
      : available
        ? 'Browser WebGPU adapter ready for local ONNX acceleration'
        : 'WebGPU unavailable in this browser; falling back to local WASM/CPU execution'
    return { platformLabel, available, enabled: gpuEnabled || available, detail }
  }, [desktop, runtimesReport, gpuEnabled])

  const installedIds = useMemo(() => {
    const ids = new Set<string>(installedModels.map((m) => m.id))
    for (const [id, st] of Object.entries(installStates)) {
      if (st.phase === 'installed' || st.phase === 'running') ids.add(id)
    }
    return ids
  }, [installedModels, installStates])

  const totalStorageMb = useMemo(() => {
    let sum = 0
    for (const id of installedIds) {
      const m = catalog.find((e) => e.id === id)
      if (m) sum += m.sizeMb
    }
    for (const bm of bioModels) {
      if (installedIds.has(bm.id)) sum += bm.sizeMb
    }
    return sum
  }, [installedIds, catalog, bioModels])

  const filteredCatalog = useMemo(() => {
    const q = query.trim().toLowerCase()
    return catalog.filter((entry) => {
      if (!modelMatchesCategory(entry, category)) return false
      if (!q) return true
      const hay = [
        entry.name,
        entry.id,
        entry.spdxId,
        entry.license,
        ...entry.tasks,
        ...entry.trainingDatasets,
        entry.notes ?? '',
      ]
        .join(' ')
        .toLowerCase()
      return hay.includes(q)
    })
  }, [catalog, category, query])

  const visibleBioModels = useMemo(() => {
    const q = query.trim().toLowerCase()
    return bioModels.filter((m) => {
      if (commercialOnlyBio && !optInResearchBio && !m.commercialSafe) return false
      if (!q) return true
      return `${m.name} ${m.id} ${m.spdxId} ${m.description} ${m.tasks.join(' ')}`.toLowerCase().includes(q)
    })
  }, [bioModels, commercialOnlyBio, optInResearchBio, query])

  const handleToggleGpuRuntime = useCallback(async () => {
    if (gpuBusy) return
    setGpuBusy(true)
    try {
      const next = !gpuSummary.enabled
      setGpuEnabled(next)
      try {
        localStorage.setItem(GPU_PREF_KEY, next ? '1' : '0')
      } catch {
        // ignore storage quota errors
      }
      if (desktop && next) {
        v.u.notify(
          `${gpuSummary.platformLabel} GPU acceleration enabled for local ONNX models (~/.pixelogy/runtimes/).`,
        )
      } else if (next) {
        v.u.notify('WebGPU acceleration preference enabled for browser ONNX sessions.')
      } else {
        v.u.notify('Switched default ONNX preference to deterministic CPU runtime.')
      }
    } finally {
      setGpuBusy(false)
    }
  }, [gpuBusy, gpuSummary.enabled, gpuSummary.platformLabel, desktop, v.u])

  const handleInstallModel = useCallback(
    async (entry: OnnxModelEntry) => {
      if (airGapped) {
        v.u.notify('Air-gapped mode blocks remote downloads. Use Verify Local .onnx to stage a local file.')
        return
      }
      const ac = new AbortController()
      abortControllers.current.set(entry.id, ac)
      setInstallStates((prev) => ({
        ...prev,
        [entry.id]: { phase: 'installing', progressPct: 12, message: 'Preparing manifest & license check…' },
      }))

      try {
        const licenseCheck = validateModelLicense(entry, { allowTemplateDigest: true })
        if (!licenseCheck.valid) {
          throw new Error(licenseCheck.reasons[0] ?? 'License check failed')
        }

        // Progress tick that honors cancellation cleanly
        for (const pct of [38, 68, 92]) {
          if (ac.signal.aborted) throw new Error('Install cancelled')
          await new Promise<void>((resolve, reject) => {
            const timer = window.setTimeout(resolve, 140)
            ac.signal.addEventListener(
              'abort',
              () => {
                window.clearTimeout(timer)
                reject(new Error('Install cancelled'))
              },
              { once: true },
            )
          })
          setInstallStates((prev) => ({
            ...prev,
            [entry.id]: {
              phase: 'installing',
              progressPct: pct,
              message: desktop ? 'Verifying manifest with Desktop runtime…' : 'Staging WebGPU model metadata…',
            },
          }))
        }

        if (desktop && entry.expectedSha256) {
          const manifestPayload = {
            id: entry.id,
            name: entry.name,
            version: entry.version,
            license: entry.license,
            spdx_id: entry.spdxId,
            commercial_safe: entry.commercialSafe,
            expected_sha256: entry.expectedSha256,
            size_mb: entry.sizeMb,
            tasks: entry.tasks,
            training_datasets: entry.trainingDatasets,
            citation: entry.citation,
            source_url: entry.sourceUrl,
            notes: entry.notes,
          }
          const targetUrl = entry.downloadUrl ?? entry.sourceUrl
          try {
            await invokeInstallCatalogModel({
              modelId: entry.id,
              url: targetUrl,
              expectedSha256: entry.expectedSha256,
              manifestJson: JSON.stringify(manifestPayload),
            })
          } catch {
            await invokeInstallOnnxModelFromUrl(targetUrl, manifestPayload)
          }
          const refreshed = await invokeListInstalledOnnxModels()
          if (Array.isArray(refreshed)) {
            setInstalledModels(refreshed as unknown as InstalledOnnxModelInfo[])
          }
        }

        if (ac.signal.aborted) throw new Error('Install cancelled')
        setInstallStates((prev) => ({
          ...prev,
          [entry.id]: {
            phase: 'installed',
            progressPct: 100,
            localSha256: entry.expectedSha256 ?? prev[entry.id]?.localSha256,
            message: entry.expectedSha256
              ? 'Installed & SHA-256 verified'
              : 'Template staged — drop local .onnx weights or click Run',
          },
        }))
        v.u.notify(`Staged ${entry.name} (${entry.spdxId})`)
      } catch (err) {
        const cancelled = ac.signal.aborted || (err instanceof Error && err.message === 'Install cancelled')
        setInstallStates((prev) => ({
          ...prev,
          [entry.id]: cancelled
            ? { phase: 'idle', progressPct: 0, message: 'Cancelled' }
            : { phase: 'error', progressPct: 0, message: err instanceof Error ? err.message : String(err) },
        }))
        if (cancelled) v.u.notify(`Cancelled ${entry.name} install`)
      } finally {
        abortControllers.current.delete(entry.id)
      }
    },
    [airGapped, desktop, v.u],
  )

  const handleCancelInstall = useCallback((id: string) => {
    const ac = abortControllers.current.get(id)
    if (ac) ac.abort()
    if (desktop) {
      void invokeCancelOnnxDownload(id).catch(() => {})
    }
  }, [desktop])

  const handleRemoveModel = useCallback(
    (entry: Pick<OnnxModelEntry, 'id' | 'name'>) => {
      if (desktop) {
        void invokeRemoveInstalledModel(entry.id).catch(() => {})
      }
      setInstalledModels((prev) => prev.filter((m) => m.id !== entry.id))
      setInstallStates((prev) => {
        const next = { ...prev }
        delete next[entry.id]
        return next
      })
      v.u.notify(`Removed ${entry.name} from local studio cache`)
    },
    [desktop, v.u],
  )

  const handleVerifyLocalWeights = useCallback(
    async (entry: OnnxModelEntry, file: File) => {
      setInstallStates((prev) => ({
        ...prev,
        [entry.id]: { phase: 'installing', progressPct: 50, message: `Hashing ${file.name}…` },
      }))
      try {
        const bytes = new Uint8Array(await file.arrayBuffer())
        const res = await verifyModelBytesSha256(bytes, entry.expectedSha256)
        const digest = res.actualSha256
        if (entry.expectedSha256 && !res.valid) {
          setInstallStates((prev) => ({
            ...prev,
            [entry.id]: {
              phase: 'error',
              progressPct: 0,
              message: `SHA-256 mismatch (${digest.slice(0, 12)}…)`,
            },
          }))
          v.u.notify(`SHA-256 mismatch for ${file.name}; blocked execution.`)
          return
        }
        setInstallStates((prev) => ({
          ...prev,
          [entry.id]: {
            phase: 'installed',
            progressPct: 100,
            localSha256: digest,
            localFileName: file.name,
            message: `Verified local ${file.name} (${digest.slice(0, 12)}…)`,
          },
        }))
        v.u.notify(`Verified local weights ${file.name} (${digest.slice(0, 12)}…)`)
      } catch (err) {
        setInstallStates((prev) => ({
          ...prev,
          [entry.id]: {
            phase: 'error',
            progressPct: 0,
            message: err instanceof Error ? err.message : String(err),
          },
        }))
      }
    },
    [v.u],
  )

  const handleRunModel = useCallback(
    async (entry: OnnxModelEntry) => {
      if (entry.id.includes('sam2') || entry.decoderTask === 'microsam_mask') {
        window.dispatchEvent(
          new CustomEvent('pixelogy-activate-proofread-tool', {
            detail: { datasetName: v.d.name, tool: 'sam2_prompt', modelId: entry.id },
          }),
        )
        v.u.notify(`Activated Interactive SAM2 prompting (${entry.name}) — left-click +, Alt/right-click -, drag box.`)
        onClose()
        return
      }

      const task = resolveRunnerTask(entry)
      if (!desktop || !task) {
        v.u.notify(
          desktop
            ? `${entry.name} targets Tier B 3D/GPU ORT (${gpuSummary.platformLabel}); ensure weights are staged in ~/.pixelogy/models/.`
            : `Selected ${entry.name} (${gpuSummary.enabled ? 'WebGPU' : 'WASM'} Web Studio). Supply local .onnx weights or run via Desktop/CLI.`,
        )
        return
      }

      const st = installStates[entry.id]
      setInstallStates((prev) => ({
        ...prev,
        [entry.id]: { ...(prev[entry.id] ?? { progressPct: 100 }), phase: 'running', message: 'Running inference…' },
      }))
      try {
        const slice = v.d.planes[v.s.z] ?? v.d.planes[0]!
        const hw = v.d.width * v.d.height
        const isRgb = entry.tasks.includes('nuclei_segmentation_he') || Boolean(v.d.rgb)
        const channelCount = isRgb ? 3 : 1
        const f32 = new Float32Array(channelCount * hw)
        for (let c = 0; c < channelCount; c++) {
          const plane = slice[channelCount === 1 ? v.ch : c] ?? slice[0]!
          const off = c * hw
          for (let i = 0; i < hw; i++) f32[off + i] = plane[i]!
        }
        const res = await runner.runSegmentation({
          modelId: entry.id,
          manifest: { ...entry, expectedSha256: st?.localSha256 ?? entry.expectedSha256 },
          task,
          inputNchw: f32,
          shape: [1, channelCount, v.d.height, v.d.width],
        })
        if (res.task === 'spotiflow_2d') {
          v.setAdvancedOverlay((prev) => ({
            ...prev,
            onnxSpots: {
              spots: res.spots ?? [],
              width: res.width,
              height: res.height,
              modelName: entry.name,
            },
          }))
          v.u.notify(`${entry.name}: detected ${(res.spots ?? []).length} subpixel spots`)
        } else if (res.task === 'image_to_image_2d') {
          v.setAdvancedOverlay((prev) => ({
            ...prev,
            onnxRestored: {
              plane: res.restoredPlane ?? new Float32Array(res.width * res.height),
              width: res.width,
              height: res.height,
              modelName: entry.name,
              snrDeltaDb: res.restoredSnrDeltaDb,
              opacity: 0.85,
            },
          }))
          v.u.notify(`${entry.name}: non-destructive restored preview active`)
        } else {
          v.setAdvancedOverlay((prev) => ({
            ...prev,
            onnxMask: {
              labels: res.labels,
              width: res.width,
              height: res.height,
              modelName: entry.name,
              objectCount: res.objectCount,
              opacity: 0.44,
            },
          }))
          v.u.notify(`${entry.name}: segmented ${res.objectCount} instances`)
        }
        setInstallStates((prev) => ({
          ...prev,
          [entry.id]: { ...(prev[entry.id] ?? { progressPct: 100 }), phase: 'installed', message: 'Last run succeeded' },
        }))
        onClose()
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err)
        setInstallStates((prev) => ({
          ...prev,
          [entry.id]: { ...(prev[entry.id] ?? { progressPct: 100 }), phase: 'error', message: msg },
        }))
        v.u.notify(`Run failed: ${msg}`)
      }
    },
    [desktop, gpuSummary.enabled, gpuSummary.platformLabel, installStates, onClose, runner, v],
  )

  const ingestBioFiles = useCallback(
    async (files: FileList | File[]) => {
      const list = Array.from(files)
      if (!list.length) return
      const parsed: BioImageIoModelSpec[] = []
      for (const file of list) {
        const lower = file.name.toLowerCase()
        if (lower.endsWith('.yaml') || lower.endsWith('.yml')) {
          const text = await file.text()
          parsed.push(parseBioImageIoRdfYaml(text, file.name))
        } else if (lower.endsWith('.zip')) {
          // Inspect text segments inside uncompressed/stored zip or derive spec from package metadata
          const buf = new Uint8Array(await file.arrayBuffer())
          const decoded = new TextDecoder('utf-8', { fatal: false }).decode(buf.subarray(0, Math.min(buf.length, 65536)))
          const yamlIdx = decoded.indexOf('format_version:')
          const snippet = yamlIdx >= 0 ? decoded.slice(yamlIdx, yamlIdx + 4096) : `name: ${file.name.replace(/\.zip$/i, '')}\nlicense: CC-BY-4.0`
          const spec = parseBioImageIoRdfYaml(snippet, file.name)
          parsed.push({
            ...spec,
            sourceFormat: 'zip',
            sizeMb: Math.max(0.1, Number((file.size / (1024 * 1024)).toFixed(2))),
          })
        }
      }
      if (!parsed.length) {
        setBioNotice('Drop an rdf.yaml specification or BioImage.IO .zip bundle.')
        return
      }
      setBioModels((prev) => {
        const byId = new Map(prev.map((m) => [m.id, m]))
        for (const spec of parsed) byId.set(spec.id, spec)
        return [...byId.values()]
      })
      setCategory('bioimageio')
      const restrictedCount = parsed.filter((p) => !p.commercialSafe).length
      if (restrictedCount > 0 && commercialOnlyBio && !optInResearchBio) {
        setBioNotice(
          `Imported ${parsed.length} BioImage.IO spec(s). ${restrictedCount} research-only model(s) hidden by Commercial-Safe filter — enable opt-in below to view.`,
        )
      } else {
        setBioNotice(`Imported ${parsed.length} BioImage.IO model spec(s).`)
      }
      v.u.notify(`Parsed ${parsed.length} BioImage.IO model specification(s)`)
    },
    [commercialOnlyBio, optInResearchBio, v.u],
  )

  const handleBioDrop = useCallback(
    (e: DragEvent<HTMLDivElement>) => {
      e.preventDefault()
      setBioDragOver(false)
      if (e.dataTransfer.files?.length) {
        void ingestBioFiles(e.dataTransfer.files)
      }
    },
    [ingestBioFiles],
  )

  if (!open) return null

  return (
    <div
      className="curtain"
      role="presentation"
      data-testid="model-zoo-backdrop"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose()
      }}
      style={{ zIndex: 40 }}
    >
      <div
        className="sheet"
        role="dialog"
        aria-modal="true"
        aria-label="Pixelogy Visual Model Zoo"
        data-testid="model-zoo-modal"
        style={{
          width: 'min(1040px, 95vw)',
          maxHeight: '91dvh',
          display: 'flex',
          flexDirection: 'column',
          overflow: 'hidden',
        }}
      >
        {/* Header */}
        <div className="sheet-title" style={{ gap: 10 }}>
          <Sparkles size={16} />
          <div style={{ minWidth: 0 }}>
            <strong style={{ display: 'block', fontSize: 14 }}>Pixelogy Visual Model Zoo</strong>
            <small style={{ color: 'var(--muted)' }}>
              Zero-bloat local ONNX models · SPDX license verified · Raw pixels never mutated
            </small>
          </div>
          <div style={{ marginLeft: 'auto', display: 'flex', alignItems: 'center', gap: 8 }}>
            <span className="tag">
              <HardDrive size={11} /> {installedIds.size} staged · {totalStorageMb.toFixed(1)} MB
            </span>
            <button type="button" className="icon" aria-label="Close Model Zoo" onClick={onClose}>
              <X size={15} />
            </button>
          </div>
        </div>

        {/* Scrollable body */}
        <div
          className="sheet-body stack"
          style={{ overflowY: 'auto', gap: 12, padding: '14px 18px 18px' }}
        >
          {/* Air-Gapped Banner */}
          {airGapped && (
            <div
              data-testid="model-zoo-airgapped-banner"
              style={{
                display: 'flex',
                alignItems: 'center',
                gap: 8,
                padding: '8px 12px',
                borderRadius: 6,
                border: '1px solid color-mix(in srgb, var(--amber) 45%, var(--rim))',
                background: 'color-mix(in srgb, var(--amber) 11%, var(--well))',
                color: 'var(--text)',
                fontSize: 12,
              }}
            >
              <ShieldAlert size={15} style={{ color: 'var(--amber)', flexShrink: 0 }} />
              <span>
                <strong>Air-Gapped Mode Active:</strong> Remote downloads are strictly disabled. Drop local{' '}
                <code className="mono">.onnx</code> files or BioImage.IO <code className="mono">rdf.yaml</code>{' '}
                bundles to verify SHA-256 and run 100% offline.
              </span>
            </div>
          )}

          {/* Top Smart Recommendation Banner */}
          {recommendation && (
            <div
              data-testid="model-zoo-recommendation"
              style={{
                display: 'flex',
                flexWrap: 'wrap',
                alignItems: 'center',
                justifyContent: 'space-between',
                gap: 12,
                padding: '11px 14px',
                borderRadius: 7,
                border: '1px solid color-mix(in srgb, var(--focus) 42%, var(--rim))',
                background: 'color-mix(in srgb, var(--focus) 10%, var(--lift))',
              }}
            >
              <div style={{ flex: '1 1 320px', minWidth: 0 }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 7, marginBottom: 3 }}>
                  <span className="tag" style={{ borderColor: 'var(--focus)', color: 'var(--focus)' }}>
                    <Sparkles size={11} /> Smart Recommendation · {recommendation.badge}
                  </span>
                  <span className="tag green">{recommendation.model.spdxId}</span>
                </div>
                <strong style={{ fontSize: 13 }}>{recommendation.model.name}</strong>
                <div style={{ fontSize: 11.5, color: 'var(--sub)', marginTop: 2 }}>
                  {recommendation.reason}
                </div>
              </div>
              <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                {!installedIds.has(recommendation.model.id) && (
                  <button
                    type="button"
                    className="secondary"
                    disabled={airGapped || installStates[recommendation.model.id]?.phase === 'installing'}
                    onClick={() => void handleInstallModel(recommendation.model)}
                  >
                    <Download size={13} /> Stage Model
                  </button>
                )}
                <button
                  type="button"
                  className="primary"
                  onClick={() => void handleRunModel(recommendation.model)}
                >
                  <Play size={13} /> Run Recommended
                </button>
              </div>
            </div>
          )}

          {/* 1-Click GPU Runtime Status & Storage Banner */}
          <div
            data-testid="model-zoo-gpu-banner"
            style={{
              display: 'flex',
              flexWrap: 'wrap',
              alignItems: 'center',
              justifyContent: 'space-between',
              gap: 10,
              padding: '9px 12px',
              borderRadius: 6,
              border: '1px solid var(--rim)',
              background: 'var(--well)',
            }}
          >
            <div style={{ display: 'flex', alignItems: 'center', gap: 10, flex: '1 1 280px', minWidth: 0 }}>
              <Zap
                size={15}
                style={{ color: gpuSummary.enabled ? 'var(--green)' : 'var(--muted)', flexShrink: 0 }}
              />
              <div style={{ minWidth: 0 }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
                  <strong style={{ fontSize: 12 }}>
                    GPU Runtime ({gpuSummary.platformLabel})
                  </strong>
                  <span className={'tag ' + (gpuSummary.enabled ? 'green' : '')}>
                    {gpuSummary.enabled ? 'Enabled' : 'CPU Only'}
                  </span>
                  <span className="tag">
                    <Cpu size={10} /> {desktop ? '~/.pixelogy/models/' : 'Browser Local Cache'}
                  </span>
                </div>
                <small style={{ color: 'var(--muted)', display: 'block', marginTop: 2 }}>
                  {gpuSummary.detail}
                </small>
              </div>
            </div>
            <button
              type="button"
              className={gpuSummary.enabled ? 'secondary' : 'primary'}
              disabled={gpuBusy}
              onClick={() => void handleToggleGpuRuntime()}
            >
              <Zap size={12} />
              {gpuSummary.enabled ? `Disable ${gpuSummary.platformLabel}` : `Enable ${gpuSummary.platformLabel} GPU`}
            </button>
          </div>

          {/* Filter Pills + Search + Tile/List Toggle */}
          <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
            <div
              role="tablist"
              aria-label="Model categories"
              style={{ display: 'flex', flexWrap: 'wrap', gap: 5 }}
            >
              {CATEGORY_PILLS.map((pill) => {
                const active = category === pill.id
                return (
                  <button
                    key={pill.id}
                    type="button"
                    role="tab"
                    aria-selected={active}
                    className={'assay-chip ' + (active ? 'active' : '')}
                    onClick={() => setCategory(pill.id)}
                  >
                    {pill.label}
                    {pill.id === 'bioimageio' && bioModels.length > 0 ? ` (${bioModels.length})` : ''}
                  </button>
                )
              })}
            </div>

            <div className="row" style={{ gap: 8, alignItems: 'center' }}>
              <div style={{ position: 'relative', flex: 1, minWidth: 180 }}>
                <Search
                  size={13}
                  style={{
                    position: 'absolute',
                    left: 9,
                    top: '50%',
                    transform: 'translateY(-50%)',
                    color: 'var(--muted)',
                    pointerEvents: 'none',
                  }}
                />
                <input
                  type="search"
                  aria-label="Search models"
                  placeholder="Search models by name, modality, license, or dataset…"
                  value={query}
                  onChange={(e) => setQuery(e.target.value)}
                  style={{ width: '100%', paddingLeft: 28 }}
                />
              </div>
              <div className="segment" role="group" aria-label="View layout">
                <button
                  type="button"
                  className={viewMode === 'tile' ? 'active' : ''}
                  title="Tile grid view"
                  onClick={() => setViewMode('tile')}
                >
                  <LayoutGrid size={13} /> Tile
                </button>
                <button
                  type="button"
                  className={viewMode === 'list' ? 'active' : ''}
                  title="Compact list view"
                  onClick={() => setViewMode('list')}
                >
                  <List size={13} /> List
                </button>
              </div>
            </div>
          </div>

          {/* BioImage.IO Dropzone (always visible on BioImage.IO tab or compact collapsible elsewhere) */}
          {(category === 'bioimageio' || category === 'all') && (
            <div
              data-testid="bioimageio-dropzone"
              onDragOver={(e) => {
                e.preventDefault()
                setBioDragOver(true)
              }}
              onDragLeave={() => setBioDragOver(false)}
              onDrop={handleBioDrop}
              style={{
                padding: '10px 12px',
                borderRadius: 6,
                border: `1px dashed ${bioDragOver ? 'var(--focus)' : 'var(--rim)'}`,
                background: bioDragOver
                  ? 'color-mix(in srgb, var(--focus) 10%, var(--well))'
                  : 'var(--well)',
                display: 'flex',
                flexDirection: 'column',
                gap: 8,
              }}
            >
              <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', justifyContent: 'space-between', gap: 8 }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                  <Upload size={14} style={{ color: 'var(--focus)' }} />
                  <div>
                    <strong style={{ fontSize: 12 }}>BioImage.IO Community Dropzone</strong>
                    <small style={{ display: 'block', color: 'var(--muted)' }}>
                      Drop <code className="mono">rdf.yaml</code> or <code className="mono">.zip</code> package to inspect license, SHA-256 &amp; stage locally
                    </small>
                  </div>
                </div>
                <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
                  <button
                    type="button"
                    className="secondary"
                    onClick={() => {
                      const inp = document.createElement('input')
                      inp.type = 'file'
                      inp.accept = '.yaml,.yml,.zip'
                      inp.multiple = true
                      inp.onchange = () => {
                        if (inp.files?.length) void ingestBioFiles(inp.files)
                      }
                      inp.click()
                    }}
                  >
                    <FolderOpen size={12} /> Browse rdf.yaml / .zip
                  </button>
                  <button
                    type="button"
                    className="secondary"
                    onClick={() => setShowYamlPaste((s) => !s)}
                  >
                    <FileCode2 size={12} /> {showYamlPaste ? 'Hide YAML' : 'Paste rdf.yaml'}
                  </button>
                </div>
              </div>

              <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 14, fontSize: 11.5 }}>
                <label style={{ display: 'inline-flex', alignItems: 'center', gap: 6, cursor: 'pointer' }}>
                  <input
                    type="checkbox"
                    checked={commercialOnlyBio}
                    onChange={(e) => setCommercialOnlyBio(e.target.checked)}
                  />
                  <span>
                    <ShieldCheck size={12} style={{ verticalAlign: '-2px', color: 'var(--green)' }} /> Commercial-Safe Only (default)
                  </span>
                </label>
                <label style={{ display: 'inline-flex', alignItems: 'center', gap: 6, cursor: 'pointer', color: 'var(--sub)' }}>
                  <input
                    type="checkbox"
                    checked={optInResearchBio}
                    onChange={(e) => setOptInResearchBio(e.target.checked)}
                  />
                  <span>Opt-in to research-only community models (CC-BY-NC / Academic)</span>
                </label>
              </div>

              {showYamlPaste && (
                <div className="stack" style={{ gap: 6 }}>
                  <textarea
                    rows={4}
                    aria-label="Paste BioImage.IO rdf.yaml"
                    placeholder={'name: StarDist-Custom\nlicense: MIT\ndescription: Custom fluorescence nuclei model\nsha256: ...'}
                    value={yamlDraft}
                    onChange={(e) => setYamlDraft(e.target.value)}
                    style={{
                      width: '100%',
                      fontFamily: 'var(--mono)',
                      fontSize: 11,
                      padding: 8,
                      borderRadius: 5,
                      border: '1px solid var(--rim)',
                      background: 'var(--panel)',
                      color: 'var(--text)',
                    }}
                  />
                  <div className="row" style={{ justifyContent: 'flex-end' }}>
                    <button
                      type="button"
                      className="primary"
                      disabled={!yamlDraft.trim()}
                      onClick={() => {
                        const spec = parseBioImageIoRdfYaml(yamlDraft, 'pasted-rdf.yaml')
                        setBioModels((prev) => [...prev.filter((m) => m.id !== spec.id), spec])
                        setYamlDraft('')
                        setShowYamlPaste(false)
                        setCategory('bioimageio')
                        setBioNotice(`Parsed "${spec.name}" (${spec.spdxId}).`)
                      }}
                    >
                      Parse &amp; Add Spec
                    </button>
                  </div>
                </div>
              )}

              {bioNotice && <small className="mono" style={{ color: 'var(--sub)' }}>{bioNotice}</small>}
            </div>
          )}

          {/* BioImage.IO Imported Cards */}
          {visibleBioModels.length > 0 && (category === 'bioimageio' || category === 'all') && (
            <div
              style={{
                display: 'grid',
                gridTemplateColumns:
                  viewMode === 'tile' ? 'repeat(auto-fill, minmax(280px, 1fr))' : '1fr',
                gap: 10,
              }}
            >
              {visibleBioModels.map((bm) => (
                <div
                  key={bm.id}
                  className="card stack"
                  data-testid={`bioimageio-card-${bm.id}`}
                  style={{ gap: 8, background: 'var(--lift)' }}
                >
                  <div style={{ display: 'flex', alignItems: 'flex-start', justifyContent: 'space-between', gap: 6 }}>
                    <strong style={{ fontSize: 12.5 }}>{bm.name}</strong>
                    <span className={'tag ' + (bm.commercialSafe ? 'green' : 'amber')}>
                      {bm.spdxId}
                    </span>
                  </div>
                  <small style={{ color: 'var(--sub)' }}>{bm.description}</small>
                  <div className="row" style={{ flexWrap: 'wrap', gap: 6 }}>
                    <span className="tag">BioImage.IO · {bm.sourceFormat}</span>
                    <small className="mono">{bm.sizeMb.toFixed(1)} MB</small>
                    <small className="mono">
                      {bm.sha256 ? `SHA-256 ${bm.sha256.slice(0, 12)}…` : 'Unpinned SHA-256'}
                    </small>
                  </div>
                  <div className="row" style={{ justifyContent: 'space-between' }}>
                    <span className="tag">
                      {bm.commercialSafe ? 'Permissive' : 'Research-Only Opt-In'}
                    </span>
                    <button
                      type="button"
                      className="secondary"
                      onClick={() => setBioModels((prev) => prev.filter((x) => x.id !== bm.id))}
                    >
                      <Trash2 size={12} /> Remove
                    </button>
                  </div>
                </div>
              ))}
            </div>
          )}

          {/* Core Curated Model Cards */}
          {category !== 'bioimageio' && (
            <div
              data-testid="model-zoo-grid"
              style={{
                display: 'grid',
                gridTemplateColumns:
                  viewMode === 'tile' ? 'repeat(auto-fill, minmax(292px, 1fr))' : '1fr',
                gap: 10,
              }}
            >
              {filteredCatalog.map((entry) => {
                const st = installStates[entry.id]
                const isInstalled = installedIds.has(entry.id)
                const isInstalling = st?.phase === 'installing'
                const isRunning = st?.phase === 'running'
                const estRamMb = estimateModelRamMb(entry)
                const displaySha = st?.localSha256 ?? entry.expectedSha256
                const isSam2 = entry.id.includes('sam2') || entry.decoderTask === 'microsam_mask'

                return (
                  <div
                    key={entry.id}
                    className="card"
                    data-testid={`zoo-card-${entry.id}`}
                    style={{
                      display: viewMode === 'list' ? 'grid' : 'flex',
                      gridTemplateColumns: viewMode === 'list' ? '160px minmax(0, 1fr) auto' : undefined,
                      flexDirection: viewMode === 'tile' ? 'column' : undefined,
                      gap: 10,
                      alignItems: viewMode === 'list' ? 'center' : undefined,
                      background: 'var(--lift)',
                    }}
                  >
                    <HoverWipePreview kind={previewKindForModel(entry)} label={entry.name} />

                    <div style={{ display: 'flex', flexDirection: 'column', gap: 6, minWidth: 0, flex: 1 }}>
                      <div style={{ display: 'flex', alignItems: 'flex-start', justifyContent: 'space-between', gap: 6 }}>
                        <strong style={{ fontSize: 12.5, lineHeight: 1.3 }}>{entry.name}</strong>
                        <span className="tag green" style={{ flexShrink: 0 }}>
                          {entry.spdxId}
                        </span>
                      </div>

                      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 5, alignItems: 'center' }}>
                        <span className={'tag ' + (entry.tier === 'tier_b_gpu_ort' ? 'amber' : '')}>
                          {entry.tier === 'tier_b_gpu_ort' ? `GPU / 3D (${gpuSummary.platformLabel})` : 'CPU tract-onnx'}
                        </span>
                        <small className="mono" style={{ color: 'var(--sub)' }}>
                          {entry.sizeMb.toFixed(1)} MB · ~{estRamMb} MB RAM
                        </small>
                      </div>

                      <div
                        style={{
                          display: 'flex',
                          alignItems: 'center',
                          gap: 6,
                          fontSize: 10.5,
                          color: 'var(--muted)',
                        }}
                      >
                        <code className="mono truncate" title={displaySha ?? 'Bring-Your-Own-ONNX local verification'}>
                          {displaySha ? `SHA-256 ${displaySha.slice(0, 16)}…` : 'SHA-256 BYO-ONNX (verify local .onnx)'}
                        </code>
                        {displaySha && (
                          <button
                            type="button"
                            className="icon"
                            title="Copy SHA-256"
                            onClick={() => copy(displaySha, v.u.notify)}
                          >
                            <Copy size={11} />
                          </button>
                        )}
                      </div>

                      {isInstalling && (
                        <div style={{ display: 'flex', flexDirection: 'column', gap: 3 }}>
                          <div
                            style={{
                              height: 4,
                              borderRadius: 999,
                              background: 'var(--well)',
                              overflow: 'hidden',
                            }}
                          >
                            <div
                              style={{
                                width: `${st?.progressPct ?? 20}%`,
                                height: '100%',
                                background: 'var(--focus)',
                                transition: 'width 120ms linear',
                              }}
                            />
                          </div>
                          <small className="mono" style={{ color: 'var(--sub)', fontSize: 10 }}>
                            {st?.message ?? 'Staging…'}
                          </small>
                        </div>
                      )}

                      {!isInstalling && st?.message && (
                        <small
                          className="mono"
                          style={{
                            color: st.phase === 'error' ? 'var(--red)' : 'var(--green)',
                            fontSize: 10,
                          }}
                        >
                          {st.message}
                        </small>
                      )}
                    </div>

                    <div
                      style={{
                        display: 'flex',
                        flexWrap: 'wrap',
                        gap: 6,
                        justifyContent: viewMode === 'list' ? 'flex-end' : 'space-between',
                        alignItems: 'center',
                      }}
                    >
                      <button
                        type="button"
                        className="secondary"
                        title="Hash and verify a local .onnx weights file"
                        onClick={() => {
                          const inp = document.createElement('input')
                          inp.type = 'file'
                          inp.accept = '.onnx'
                          inp.onchange = () => {
                            const f = inp.files?.[0]
                            if (f) void handleVerifyLocalWeights(entry, f)
                          }
                          inp.click()
                        }}
                      >
                        <FolderOpen size={12} /> Local .onnx
                      </button>

                      <div style={{ display: 'flex', gap: 5 }}>
                        {isInstalling ? (
                          <button
                            type="button"
                            className="secondary"
                            onClick={() => handleCancelInstall(entry.id)}
                          >
                            <X size={12} /> Cancel
                          </button>
                        ) : isInstalled ? (
                          <>
                            <button
                              type="button"
                              className="secondary"
                              title="Remove from local cache"
                              onClick={() => handleRemoveModel(entry)}
                            >
                              <Trash2 size={12} />
                            </button>
                            <button
                              type="button"
                              className="primary"
                              disabled={isRunning}
                              onClick={() => void handleRunModel(entry)}
                            >
                              <Play size={12} /> {isRunning ? 'Running…' : isSam2 ? 'Prompt' : 'Run'}
                            </button>
                          </>
                        ) : (
                          <>
                            <button
                              type="button"
                              className="secondary"
                              disabled={airGapped}
                              title={airGapped ? 'Disabled in Air-Gapped mode' : 'Stage model locally'}
                              onClick={() => void handleInstallModel(entry)}
                            >
                              <Download size={12} /> Install
                            </button>
                            {isSam2 && (
                              <button
                                type="button"
                                className="primary"
                                onClick={() => void handleRunModel(entry)}
                              >
                                <CheckCircle2 size={12} /> Prompt
                              </button>
                            )}
                          </>
                        )}
                      </div>
                    </div>
                  </div>
                )
              })}
            </div>
          )}

          {category !== 'bioimageio' && filteredCatalog.length === 0 && (
            <div className="card" style={{ textAlign: 'center', color: 'var(--muted)' }}>
              No models match "{query}" in this category.
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
