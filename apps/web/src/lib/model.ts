import { invokeSaveExportFile, isTauriRuntime } from './desktop-bridge'
import type { FixtureId, PStashGelLadderV1 } from '@pixelogy/data'
import { projectStack, type ProjectionMode } from '@pixelogy/gpu'

export const modes = [
  'Blot & Gel',
  'Fluorescence & 3D',
  'Spatial IF & AI',
  'Histology & Pathology',
  'Microbiology & Plates',
] as const
export type Mode = (typeof modes)[number]
export const extraModes = [
  'Live, Kinetics & Behavior',
  'Morphology, EM & Bioeng',
  'Preclinical 3D & Integrity',
] as const
export type ExtraMode = (typeof extraModes)[number]
export type AnyMode = Mode | ExtraMode
export const allStudioModes: readonly AnyMode[] = [...modes, ...extraModes] as const

export const WASM_FIXTURE_IDS: readonly FixtureId[] = [
  'western_blot_dilution_v1',
  'dna_gel_digest_v1',
  'confocal_4ch_3d_v1',
  'multiplex_12plex_roi_v1',
  'assays_colony_wound_v1',
] as const

export interface RealSampleSpec {
  id: string
  name: string
  short: string
  mode: Mode
  file: string
  detail: string
  citation: string
  license: string
  sourceUrl: string
  channelColors?: (string | null)[]
}

export const realSamples: readonly RealSampleSpec[] = [
  {
    id: 'nih_gel_blot',
    name: 'Protein Gel Dilution (NIH)',
    short: 'Blot & Gel',
    mode: modes[0],
    file: 'samples/nih_gel_blot.tif',
    detail: 'NIH ImageJ · Public Domain',
    citation: 'NIH ImageJ (gel.tif) · Public Domain · Schneider et al., Nat. Methods 2012',
    license: 'Public Domain',
    sourceUrl: 'https://wsr.imagej.net/images/',
  },
  {
    id: 'nih_fluorescent_cells',
    name: 'BPAE Fluorescent Cells (NIH)',
    short: 'Fluorescence & 3D',
    mode: modes[1],
    file: 'samples/nih_fluorescent_cells.tif',
    detail: 'NIH ImageJ · Public Domain',
    citation: 'NIH ImageJ (FluorescentCells.tif) · Public Domain · Schneider et al., Nat. Methods 2012',
    license: 'Public Domain',
    sourceUrl: 'https://wsr.imagej.net/images/',
  },
  {
    id: 'bbbc039_u2os_nuclei',
    name: 'U2OS Hoechst Nuclei (BBBC039)',
    short: 'Spatial IF & AI',
    mode: modes[2],
    file: 'samples/bbbc039_u2os_nuclei.tif',
    detail: 'Broad BBBC039 · CC0 1.0',
    citation: 'Broad BBBC039v1 (IXMtest_M15_s8) · CC0 1.0 · Caicedo et al. 2019; Ljosa et al. 2012',
    license: 'CC0 1.0',
    sourceUrl: 'https://bbbc.broadinstitute.org/BBBC039',
    channelColors: ['#00D8FF'],
  },
  {
    id: 'cmmi_ihc_hdab',
    name: 'Colonic Glands H-DAB (CMMI)',
    short: 'Histology (RUO)',
    mode: modes[3],
    file: 'samples/cmmi_ihc_hdab.png',
    detail: 'CMMI / skimage · Unrestricted',
    citation: 'CMMI (ULB) / scikit-image (ihc.png) · No known restrictions · van der Walt et al. 2014',
    license: 'No known restrictions',
    sourceUrl: 'https://scikit-image.org/',
  },
  {
    id: 'nih_cell_colony',
    name: 'Clonogenic Dish (NIH)',
    short: 'Microbiology',
    mode: modes[4],
    file: 'samples/nih_cell_colony.tif',
    detail: 'NIH ImageJ · Public Domain',
    citation: 'NIH ImageJ (Cell_Colony.tif) · Public Domain · Schneider et al., Nat. Methods 2012',
    license: 'Public Domain',
    sourceUrl: 'https://wsr.imagej.net/images/',
  },
] as const

export const fixtures = [
  {
    id: 'western_blot_dilution_v1' as FixtureId,
    name: 'Western Blot Dilution',
    mode: modes[0],
    short: 'Western blot',
    detail: '2-fold dilution · TPN',
  },
  {
    id: 'dna_gel_digest_v1' as FixtureId,
    name: 'DNA Gel Digest',
    mode: modes[0],
    short: 'DNA gel',
    detail: '1 kb ladder · digest',
  },
  {
    id: 'confocal_4ch_3d_v1' as FixtureId,
    name: 'Confocal 4-Ch 3D Z-Stack',
    mode: modes[1],
    short: 'Confocal stack',
    detail: '4 channels · 16 Z',
  },
  {
    id: 'multiplex_12plex_roi_v1' as FixtureId,
    name: '12-Plex Spatial Tissue',
    mode: modes[2],
    short: 'Spatial tissue',
    detail: '12-plex · 320 cells',
  },
  {
    id: 'assays_colony_wound_v1' as FixtureId,
    name: 'Colony & Wound Assays',
    mode: modes[4],
    short: 'Colony & wound',
    detail: '6-well · 13 frames',
  },
  {
    id: undefined,
    name: 'Histology section',
    mode: modes[3],
    short: 'Histology',
    detail: 'H-DAB brightfield',
  },
]

export type Samples = Uint16Array | Float32Array

export interface ColonyWellSpec {
  well_id: string
  center_x: number
  center_y: number
  radius_px: number
  dose_uM: number
  seeded_cells: number
  is_control: boolean
}

export interface Dataset {
  name: string
  mode: AnyMode
  width: number
  height: number
  names: string[]
  planes: Samples[][] // [z][channel][y*width+x]. All display operations use separate buffers.
  pngDisplayAlpha?: Uint8Array // Display opacity only. Planes keep the stored values beneath it.
  ceiling: number
  sourceDtype: string
  rgb?: boolean
  timepoints?: Samples[][][]
  dtHours?: number
  fps?: number
  pixelSize?: number
  pixelSizeZ?: number
  fixture?: number
  fixtureId?: FixtureId | 'histology_hdab_v1'
  sampleId?: string
  citation?: string
  license?: string
  sourceUrl?: string
  seed?: number
  ladder?: number[][]
  wound?: { frames: Samples[]; width: number; height?: number; dt: number; pixelSize?: number }
  well?: { seeded: number; radius: number }
  colonyWells?: ColonyWellSpec[]
  windows?: number[]
  displayMins?: number[]
  channelColors?: (string | null)[]
  groundTruth?: Record<string, unknown>
  engine: string
  wasmBacked?: boolean
  sha256?: string
  blake3?: string
  dna?: boolean
}

export type Roi = {
  name?: string
  color?: string
  hidden?: boolean
  background?: boolean
  x: number
  y: number
  w: number
  h: number
  kind: 'Band' | 'Lane' | 'Rectangle' | 'Oval' | 'Line' | 'Polygon' | 'Freehand' | 'Wand'
  points?: [number, number][]
  subtractPoints?: [number, number][][]
}

export type LaneAdjustment = {
  dx: number
  addedPeaks: number[]
  removedPeaks: number[]
}

export type StandardCurvePoint = {
  lane: number
  concentration: number
}

export type GateTreeNode = {
  id: string
  parentId: string | null
  label: string
  feature: 'Marker channel intensity' | 'Nuclear Area' | 'Circularity' | 'N/C Ratio'
  channel: number
  preset: 'Otsu Auto' | 'Bimodal / Valley' | 'Top 25%' | 'Manual'
  cut: number
}

export type Settings = { min: number; max: number; gamma: number; lut: string; visible: boolean }
export type Projection = 'Slice' | 'MIP' | 'Sum' | 'Mean' | 'StdDev'

export type Stage = {
  reviews: { status: 'accepted' | 'accepted_with_edits' | 'rejected'; regions: Roi[]; z: number }[]
  pstash?: PStashGelLadderV1
  channels: Settings[]
  rois: Roi[]
  z: number
  t: number
  dtHours?: number
  channelA: number
  channelB: number
  scope: boolean
  autoGate: boolean
  signal: number
  ringWidth: number
  nuclei: boolean
  rings: boolean
  graph: boolean
  colorGate: boolean
  gateFeature: 'Marker channel intensity' | 'Nuclear Area' | 'Circularity' | 'N/C Ratio'
  gatePreset: 'Otsu Auto' | 'Bimodal / Valley' | 'Top 25%' | 'Manual'
  gateCut: number
  gatedRipley: boolean
  puncta: boolean
  snr: number
  overlap: boolean
  laneOverlay: boolean
  traceLane: number
  reference: number
  excluded: number[]
  tiers: [number, number, number]
  showTiers: boolean
  tissueOutline: boolean
  minArea: number
  maxArea?: number
  minCirc: number
  woundMask: boolean
  woundView: boolean
  companionRois: Roi[]
  nuclear: number
  segmentation: 'otsu' | 'yen' | 'li' | 'triangle' | 'manual'
  layout: 'Single Dish' | '6-Well 2×3' | '12-Well 3×4' | 'Oval ROIs'
  polarity: 'Auto' | 'Dark on light' | 'Light on dark'
  background: 'Sliding paraboloid' | 'Rolling ball' | 'Lane border median' | 'Valley-to-valley'
  projection: Projection
  hilo: boolean
  cvd: boolean
  lane: number
  target: number
  detector: number
  norm: 'TPN' | 'HKP'
  manualColony: boolean
  spheroid: boolean
  mask: boolean
  rim: number
  stain: 'H&E' | 'H-DAB' | 'H-AEC' | 'FastRed/Blue/DAB'
  stainView: 'RGB' | 'primary' | 'target'
  scoring: 'Pixel' | 'Nuclear'
  threshold: number
  wandTolerance: number
  pixelSizeOverride?: number
  customStainMatrix?: [[number, number, number], [number, number, number], [number, number, number]]
  stainPickSlot?: 0 | 1 | null
  laneAdjustments?: Record<number, LaneAdjustment>
  standardCurve?: StandardCurvePoint[]
  gateTree?: GateTreeNode[]
  activeGateNodeId?: string | null
  stainSwatches?: [[number, number, number] | null, [number, number, number] | null]
  tpnAreas?: number[]
  tpnName?: string
  volume3d?: boolean
  subMode?: string
}

export function effectivePixelSize(d: Dataset, s?: Pick<Stage, 'pixelSizeOverride'>): number | undefined {
  if (s?.pixelSizeOverride && Number.isFinite(s.pixelSizeOverride) && s.pixelSizeOverride > 0) {
    return s.pixelSizeOverride
  }
  return d.pixelSize
}

export function effectivePixelSizeZ(d: Dataset): number | undefined {
  return d.pixelSizeZ != null && Number.isFinite(d.pixelSizeZ) && d.pixelSizeZ > 0
    ? d.pixelSizeZ
    : undefined
}

export type Panel =
  | 'AI Studio'
  | 'Copilot'
  | 'Workflow guides'
  | 'Commands'
  | 'Reviewer #2'
  | 'Figure composer'
  | 'Recipe inspector'
  | 'Open BioSuite'
  | 'Recent files'
  | 'Preferences'
  | 'Privacy'
  | 'Samples'
  | 'Batch'

export type Privacy = 'Open local' | 'Metrics only' | 'Air-gapped'
export const privacyOptions: Privacy[] = ['Open local', 'Metrics only', 'Air-gapped']

export const clamp = (n: number, min: number, max: number) => Math.min(max, Math.max(min, n))
export const pct = (f: number) => (100 * f).toFixed(2) + '%'

function colorHexToLut(hex: string | null | undefined, index: number): string {
  const clean = hex?.toUpperCase()
  if (clean === '#00FFFF') return 'Cyan'
  if (clean === '#FF00FF') return 'Magenta'
  if (clean === '#00FF00') return 'Green'
  if (clean === '#FFFF00') return 'Yellow'
  if (clean === '#FF0000') return 'Red'
  if (clean === '#0000FF' || clean === '#3388FF') return 'Blue'
  if (clean === '#FFFFFF' || clean === '#B0B0B0') return 'Grays'
  return ['Cyan', 'Magenta', 'Yellow', 'Grays', 'Green', 'Blue'][index % 6]
}

// Count finite samples only. Keep the source buffer immutable.
export function median(a: Samples) {
  const values = a.filter(Number.isFinite).sort()
  return (values[Math.floor((values.length - 1) / 2)] + values[Math.floor(values.length / 2)]) / 2
}

export function lightBackground(d: Dataset, z: number, polarity: Stage['polarity'], ch = 0) {
  if (polarity !== 'Auto') return polarity === 'Dark on light'
  const a = d.planes[z][ch]
  const bound = Number.isFinite(d.ceiling) ? d.ceiling : stats(a, Infinity).high
  return median(a) >= bound * 0.5
}

export function initial(data: Dataset): Stage {
  const midZ = Math.floor(data.planes.length / 2)
  return {
    channels: data.names.map((_, i) => {
      const plane = data.planes[midZ]?.[i] ?? data.planes[0][i]
      const st = stats(plane, data.ceiling)
      const isF32 = data.ceiling === Infinity
      const min = isF32 ? st.low : (data.displayMins?.[i] ?? 0)
      const max = isF32
        ? Math.max(st.high, st.low + 1)
        : data.windows?.[i] || Math.max(st.high, min + 1) || data.ceiling
      return {
        min: clamp(min, isF32 ? -Infinity : 0, Math.max(max - 1, 0)),
        max: Math.max(max, min + 1),
        gamma: 1,
        visible: data.mode === modes[0] ? i === 0 : i < 4,
        lut:
          data.mode === modes[0] && !lightBackground(data, midZ, 'Auto', i)
            ? 'Grays-Inverted'
            : data.mode === modes[0]
              ? 'Grays'
              : data.rgb || data.mode === modes[3]
                ? (['Red', 'Green', 'Blue'][i] ?? 'Grays')
                : data.names.length === 1
                  ? data.channelColors?.[i]
                    ? colorHexToLut(data.channelColors[i], i)
                    : 'Grays'
                  : data.mode === modes[1]
                    ? ['Cyan', 'Magenta', 'Yellow', 'Grays'][i % 4]
                    : data.channelColors?.[i]
                      ? colorHexToLut(data.channelColors[i], i)
                      : ['Cyan', 'Magenta', 'Yellow', 'Grays', 'Green', 'Blue'][i % 6],
      }
    }),
    rois: [],
    reviews: [],
    z: midZ,
    t: 0,
    dtHours: data.dtHours,
    channelA: data.fixture === 2 ? 1 : 0,
    channelB: data.fixture === 2 ? 2 : 1,
    scope: false,
    nuclear: data.mode === modes[1] && data.rgb && data.names.length === 3 ? 2 : 0,
    autoGate: false,
    signal: data.names.length > 1 && (data.rgb || data.fixture === 2 || data.mode === modes[2]) ? 1 : 0,
    ringWidth: 8,
    nuclei: true,
    rings: data.mode === modes[1],
    graph: false,
    colorGate: true,
    gateFeature: 'Marker channel intensity',
    gatePreset: 'Otsu Auto',
    gateCut: 0,
    gatedRipley: false,
    puncta: false,
    snr: 3.5,
    overlap: false,
    laneOverlay: true,
    traceLane: 0,
    reference: 0,
    excluded: [],
    tiers: [0.1, 0.3, 0.6],
    showTiers: false,
    tissueOutline: false,
    minArea: 0,
    minCirc: 0,
    woundMask: false,
    woundView: false,
    companionRois: [],
    segmentation: 'otsu',
    polarity: 'Auto',
    background: 'Sliding paraboloid',
    layout: data.well ? '6-Well 2×3' : 'Single Dish',
    projection: 'Slice',
    hilo: false,
    cvd: false,
    lane: 0,
    target: 0,
    detector: data.ceiling,
    norm: 'TPN',
    manualColony: false,
    spheroid: /spheroid/i.test(data.name),
    mask: false,
    rim: 8,
    stain: data.fixtureId === 'histology_hdab_v1' || /h[-_]?dab|ihc/i.test(data.name) ? 'H-DAB' : 'H&E',
    stainView: 'RGB',
    scoring: 'Pixel',
    threshold: data.mode === modes[4] ? 62 : data.mode === modes[2] ? 18 : 10,
    wandTolerance: 18,
    stainPickSlot: null,
    volume3d: false,
  }
}

/** Samples a viewer can see. For display settings only: measurements always use the full plane. */
export function visibleSamples(a: Samples, alpha?: Uint8Array): Samples {
  const visible = alpha ? a.filter((_, i) => alpha[i]! > 0) : a
  return visible.length ? visible : a
}

export function stats(a: Samples, ceiling: number) {
  let low = Infinity,
    high = -Infinity,
    clipped = 0,
    count = 0,
    sum = 0
  for (const v of a)
    if (Number.isFinite(v)) {
      low = Math.min(low, v)
      high = Math.max(high, v)
      count++
      sum += v
      if (v >= ceiling) clipped++
    }
  if (!count) return { low: 0, high: 1, count, clipped, sum, frac: 0 }
  return { low, high, clipped, count, sum, frac: clipped / count }
}

export function project(data: Dataset, z: number, p: Projection): Samples[] {
  if (p === 'Slice') return data.planes[z]
  return data.names.map((_, channel) =>
    projectStack(
      data.planes.map((s) => s[channel]),
      p.toLowerCase() as ProjectionMode,
    ),
  )
}

type SavePickerWindow = Window & {
  showSaveFilePicker?: (options?: {
    suggestedName?: string
    types?: { description?: string; accept: Record<string, string[]> }[]
  }) => Promise<{
    name?: string
    createWritable: () => Promise<{ write: (data: Blob) => Promise<void>; close: () => Promise<void> }>
  }>
}

function pickerTypes(name: string): { description: string; accept: Record<string, string[]> }[] | undefined {
  const lower = name.toLowerCase()
  if (lower.endsWith('.svg')) return [{ description: 'SVG Vector', accept: { 'image/svg+xml': ['.svg'] } }]
  if (lower.endsWith('.png')) return [{ description: 'PNG Image', accept: { 'image/png': ['.png'] } }]
  if (lower.endsWith('.tif') || lower.endsWith('.tiff'))
    return [{ description: 'TIFF Image', accept: { 'image/tiff': ['.tif', '.tiff'] } }]
  if (lower.endsWith('.pdf')) return [{ description: 'PDF Document', accept: { 'application/pdf': ['.pdf'] } }]
  if (lower.endsWith('.tsv')) return [{ description: 'TSV Table', accept: { 'text/tab-separated-values': ['.tsv'] } }]
  if (lower.endsWith('.csv')) return [{ description: 'CSV Table', accept: { 'text/csv': ['.csv'] } }]
  if (lower.endsWith('.json')) return [{ description: 'JSON File', accept: { 'application/json': ['.json'] } }]
  if (lower.endsWith('.py')) return [{ description: 'Python Script', accept: { 'text/x-python': ['.py'] } }]
  if (lower.endsWith('.ijm')) return [{ description: 'ImageJ Macro', accept: { 'text/plain': ['.ijm'] } }]
  if (lower.endsWith('.fcs')) return [{ description: 'Flow Cytometry Standard', accept: { 'application/octet-stream': ['.fcs'] } }]
  if (lower.endsWith('.pzfx')) return [{ description: 'GraphPad Prism XML', accept: { 'application/xml': ['.pzfx'] } }]
  return undefined
}

function fallbackBrowserDownload(name: string, blob: Blob) {
  const a = document.createElement('a')
  a.href = URL.createObjectURL(blob)
  a.download = name
  a.click()
  setTimeout(() => URL.revokeObjectURL(a.href), 1000)
}

export function download(name: string, value: string | Blob) {
  const blob = typeof value === 'string' ? new Blob([value], { type: 'text/plain' }) : value
  if (isTauriRuntime()) {
    void (
      typeof value === 'string'
        ? Promise.resolve(new TextEncoder().encode(value))
        : value.arrayBuffer().then((buf) => new Uint8Array(buf))
    )
      .then((bytes) => invokeSaveExportFile(name, bytes))
      .then((result) => {
        if (result === 'cancelled') return
        if (!result) throw Error()
        const short = result.path.split(/[\\/]/).slice(-2).join('/')
        window.dispatchEvent(new CustomEvent('pixelogy-export', { detail: 'Saved · ' + short }))
      })
      .catch(() =>
        window.dispatchEvent(
          new CustomEvent('pixelogy-export', { detail: 'Export failed. Check desktop file access.' }),
        ),
      )
    return
  }
  const picker = (typeof window !== 'undefined' ? (window as SavePickerWindow) : undefined)?.showSaveFilePicker
  // Only invoke native browser folder picker when a user gesture is active and not in headless automation
  if (picker && !navigator.webdriver) {
    void picker({ suggestedName: name, types: pickerTypes(name) })
      .then(async (handle) => {
        const writable = await handle.createWritable()
        await writable.write(blob)
        await writable.close()
        window.dispatchEvent(
          new CustomEvent('pixelogy-export', { detail: 'Saved · ' + (handle.name || name) }),
        )
      })
      .catch((err: unknown) => {
        if (err && typeof err === 'object' && 'name' in err && (err as { name?: string }).name === 'AbortError')
          return
        fallbackBrowserDownload(name, blob)
      })
    return
  }
  fallbackBrowserDownload(name, blob)
}

export function copy(value: string, notify: (text: string) => void) {
  if (typeof navigator === 'undefined' || !navigator.clipboard?.writeText) {
    notify('Clipboard unavailable. Select the text to copy.')
    return
  }
  navigator.clipboard.writeText(value).then(
    () => notify('Copied to clipboard'),
    () => notify('Clipboard unavailable. Select the text to copy.'),
  )
}
