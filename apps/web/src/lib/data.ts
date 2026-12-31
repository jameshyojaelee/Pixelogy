import {
  computeHistogramWasm,
  decodeBytesWasm,
  detectBlotPolarityWasm,
  detectSaturationWasm,
  generateFixtureWasm,
  initPixelogyWasm,
  listFixturesWasm,
  runAssayWasm,
  runBlotDensitometryWasm,
  runColocalizationWasm,
  runColonyAssayWithMaskWasm,
  runCytofluorogram2dWasm,
  runNcTranslocationWasm,
  type NcTranslocationCell,
  type Punctum,
  runExtractCellTableWasm,
  runHistologyDeconvolutionWasm,
  runReviewer2AuditWasm,
  runScratchWoundWithMasksWasm,
  runSegmentationWasm,
  runSpheroidAssayWithMaskWasm,
  type BlotDensitometryReport,
  type BlotPolarityReport,
  type CellRecord,
  type ColocalizationResult,
  type ColonyPlateReport,
  type Cytofluorogram2D,
  type DecodedImageResult,
  type DecodedPlane,
  type HistogramResult,
  type HistologyAnalysisResult,
  type JournalPresetId,
  type Reviewer2AuditReport,
  type SaturationReport,
  type ScratchWoundSeriesReport,
  type SegmentationResult,
  type SpatialRipleyResult,
  type SpheroidResult,
  type StainPreset,
} from '@pixelogy/data'
import {
  WASM_FIXTURE_IDS,
  clamp,
  effectivePixelSize,
  extraModes,
  fixtures,
  median,
  lightBackground,
  modes,
  realSamples,
  stats,
  visibleSamples,
  type ColonyWellSpec,
  type Dataset,
  type ExtraMode,
  type Roi,
  type Samples,
  type Stage,
} from './model'
import { applyBlotLaneAdjustments, deconvolvePixels } from './scientific'
import { detect as fallbackDetect, roiMask, wells } from './measure'
import { syntheticFallback } from './syntheticFallback'
import { extractVideoFramesFromBlob, isSupportedVideoFile } from './video'
import { base64ToBytes, invokeOpenImagePath, osiVaultReadBytes } from './desktop-bridge'
import { importRoiFile, type InteropRoi, type RoiFileKind } from './roi-interop'

export async function readRoiFile(
  bytes: Uint8Array,
  kind: RoiFileKind,
  d: Pick<Dataset, 'width' | 'height'>,
): Promise<{ rois: InteropRoi[]; skipped: number; message: string }> {
  if (kind !== 'qupath') {
    const ready = await ensureWasmReady()
    if (!ready) throw Error('ImageJ/Fiji ROI decoder requires WebAssembly support.')
  }
  return importRoiFile(bytes, kind, d)
}

export async function readRoi(buffer: ArrayBuffer, d: Pick<Dataset, 'width' | 'height'>): Promise<InteropRoi[]> {
  const result = await readRoiFile(new Uint8Array(buffer), 'fiji-roi', d)
  return result.rois
}

let wasmReadyPromise: Promise<boolean> | null = null
const fixtureCache = new Map<number, Dataset>()

export async function ensureWasmReady(): Promise<boolean> {
  if (!wasmReadyPromise) {
    wasmReadyPromise = (async () => {
      try {
        await initPixelogyWasm()
        const list = await listFixturesWasm()
        return list.length >= 5
      } catch {
        return false
      }
    })()
  }
  return wasmReadyPromise
}

function classify(name: string, n: number, rgb: boolean, luminance = 0) {
  const dna = /dna|agarose|digest/i.test(name)
  const mode =
    /\.dcm$|\.nii(?:\.gz)?$|ivis|micro[-_]?ct|preclinical|tumor|manuscript/i.test(name)
      ? extraModes[2]
      : /\.avi$|\.mp4$|\.webm$|\.mov$|\.ogv$|arena|behavior|beat|casa|miniscope|kinetics/i.test(name)
        ? extraModes[0]
        : /frangi|vessel|comet|spine|myelin|mito|vesicle|nanoparticle|tem|sem|plant|root|leaf|droplet|contact[-_]?angle/i.test(
              name,
            )
          ? extraModes[1]
          : /blot|western|gel|kda|chemi|emsa|dige|cytokine|tlc/i.test(name) || dna
            ? modes[0]
            : /assay|spheroid|colony|scratch|wound|kirby|plaque|elispot|fluorospot|hemocyto|trypan|transwell|organoid/i.test(
                  name,
                )
              ? modes[4]
              : n >= 6 || /qptiff/i.test(name)
                ? modes[2]
                : rgb
                  ? luminance < 0.25
                    ? modes[1]
                    : luminance >= 0.45 ||
                        /histology|pathology|ihc|trichrome|picrosirius|stereology|\.(?:svs|ndpi|mrxs)/i.test(
                          name,
                        )
                      ? modes[3]
                      : modes[1]
                  : /histology|pathology|stereology|\.(?:svs|ndpi|mrxs)/i.test(name)
                    ? modes[3]
                    : modes[1]
  return { mode, dna }
}

function autoContrastMax(samples: Samples, min: number, ceiling: number): number {
  const st = stats(samples, ceiling)
  if (!Number.isFinite(ceiling)) return Math.max(st.high, min + 1)
  const stride = Math.max(1, Math.floor(samples.length / 16384))
  const sampled: number[] = []
  for (let i = 0; i < samples.length; i += stride) {
    const v = samples[i]!
    if (Number.isFinite(v)) sampled.push(v)
  }
  if (sampled.length === 0) return Math.max(st.high, min + 1)
  sampled.sort((a, b) => a - b)
  const p998 = sampled[Math.min(sampled.length - 1, Math.floor(sampled.length * 0.998))]!
  return p998 > min ? p998 : Math.max(st.high, min + 1)
}

function unpackPlanes(
  planesInput: DecodedPlane[],
  width: number,
  height: number,
  targetT = 0,
): { planes: Samples[][]; rgb: boolean; channelIndices: number[] } {
  const byZ = new Map<number, Map<number, Samples>>()
  let rgb = false
  for (const plane of planesInput) {
    const info = plane.meta
    if (info.t !== targetT || info.width !== width || info.height !== height) continue
    const raw = plane.pixels
    const z = info.z
    const n = info.samples_per_pixel
    if (raw.length !== width * height * n) throw Error('Unsupported pixel layout')
    let zMap = byZ.get(z)
    if (!zMap) {
      zMap = new Map()
      byZ.set(z, zMap)
    }
    rgb ||= n === 3 || n === 4
    // Fourth interleaved sample is alpha. Independent C planes are never dropped.
    const channels = n === 4 ? 3 : n
    for (let j = 0; j < channels; j++) {
      const c = info.c * channels + j
      if (zMap.has(c)) throw Error('Repeated channel coordinates. Select a single field first.')
      const out =
        raw instanceof Int16Array || raw instanceof Float32Array
          ? new Float32Array(width * height)
          : new Uint16Array(width * height)
      if (
        n === 1 &&
        ((out instanceof Uint16Array && raw instanceof Uint16Array) ||
          (out instanceof Float32Array && raw instanceof Float32Array))
      ) {
        out.set(raw)
      } else {
        for (let k = 0; k < out.length; k++) out[k] = raw[k * n + j]!
      }
      zMap.set(c, out)
    }
  }
  const zIndices = [...byZ.keys()].sort((a, b) => a - b)
  if (zIndices.length === 0) {
    throw Error('Incomplete co-registered stack at this timepoint.')
  }
  const channelIndices = [...byZ.get(zIndices[0]!)!.keys()].sort((a, b) => a - b)
  if (channelIndices.length === 0) {
    throw Error('Incomplete co-registered stack at this timepoint.')
  }
  const planes: Samples[][] = []
  for (const z of zIndices) {
    const zMap = byZ.get(z)!
    if (zMap.size !== channelIndices.length) {
      throw Error('Incomplete co-registered stack at this timepoint.')
    }
    const slice: Samples[] = []
    for (const c of channelIndices) {
      const samples = zMap.get(c)
      if (!samples) throw Error('Incomplete co-registered stack at this timepoint.')
      slice.push(samples)
    }
    planes.push(slice)
  }
  return { planes, rgb, channelIndices }
}

function decodedToDataset(decoded: DecodedImageResult, name: string): Dataset {
  const metadata = decoded.summary
  const width = metadata.size_x
  const height = metadata.size_y
  const matchingPlanes = decoded.planes.filter((p) => p.meta.width === width && p.meta.height === height)
  const presentTs = [...new Set(matchingPlanes.map((p) => p.meta.t))].sort((a, b) => a - b)
  if (presentTs.length === 0) throw Error('Incomplete co-registered stack at this timepoint.')
  const { planes, rgb, channelIndices } = unpackPlanes(matchingPlanes, width, height, presentTs[0]!)
  const timepoints = [planes]
  for (let ti = 1; ti < presentTs.length; ti++) {
    const next = unpackPlanes(matchingPlanes, width, height, presentTs[ti]!)
    if (
      next.planes.length !== planes.length ||
      next.planes[0].length !== planes[0].length ||
      next.channelIndices.some((c, idx) => c !== channelIndices[idx])
    ) {
      throw Error('Inconsistent Z or C dimensions across time.')
    }
    timepoints.push(next.planes)
  }
  const missingCompanions =
    presentTs.length < metadata.size_t ||
    planes.length < metadata.size_z ||
    (!rgb && channelIndices.length < metadata.size_c)
  const names = channelIndices.map(
    (ci, i) => (rgb ? ['Red', 'Green', 'Blue'][i] : metadata.channels[ci]?.name) || 'Channel ' + (ci + 1),
  )
  const cal = metadata.calibration
  // Common TIFF print resolutions describe the page, not a microscope calibration.
  const printDpi = cal?.source === 'tiff_resolution_inch' && [72,96,150,300,600].some(dpi => Math.abs(25400/dpi - (cal.size_x ?? 0)) < 1e-5)
  const isMicronUnit =
    cal?.unit != null &&
    /^(um|µm|μm|micron|microns|micrometer|micrometers)$/i.test(cal.unit.trim())
  const pixelSize =
    !printDpi && cal?.size_x && cal.size_x > 0 && cal.size_x === cal.size_y && isMicronUnit
      ? cal.size_x
      : undefined
  const pixelSizeZ =
    !printDpi && cal?.size_z != null && Number.isFinite(cal.size_z) && cal.size_z > 0 && isMicronUnit
      ? cal.size_z
      : undefined
  const ceiling = planes[0][0] instanceof Float32Array ? Infinity : 2 ** metadata.effective_bit_depth - 1
  const [r, g, b] = planes[0]
  const luminance =
    rgb && r && g && b
      ? median(Float32Array.from(r, (v, i) => 0.2126 * v + 0.7152 * g[i]! + 0.0722 * b[i]!))
      : 0
  const white = Number.isFinite(ceiling) ? ceiling : 1
  const dtHours = cal?.time_increment_s && cal.time_increment_s > 0 ? cal.time_increment_s / 3600 : undefined
  const classified = classify(name, names.length, rgb, luminance / white)
  // Keep native RGB balance. High-depth fluorescence may supply narrower acquisition windows.
  const fullDisplayRange =
    rgb && (!!decoded.pngDisplayAlpha || classified.mode === modes[3] || ceiling === 255)
  const midZ = Math.floor(planes.length / 2)
  const displayMins = fullDisplayRange
    ? names.map(() => 0)
    : channelIndices.map((ci) => metadata.channels[ci]?.display_min ?? 0)
  const windows = fullDisplayRange
    ? names.map(() => white)
    : channelIndices.map((ci, i) => {
        const min = displayMins[i] ?? 0
        const explicit = metadata.channels[ci]?.display_max
        if (explicit != null && explicit > min) return explicit
        if (classified.mode === modes[1] || classified.mode === modes[2]) {
          return autoContrastMax(visibleSamples(planes[midZ]![i]!, decoded.pngDisplayAlpha), min, ceiling)
        }
        return white
      })
  return {
    name,
    rgb,
    timepoints,
    dtHours,
    sourceDtype:
      metadata.buffer_dtype === 'int16'
        ? 'i16'
        : !Number.isFinite(ceiling)
          ? 'f32'
          : 'u' + metadata.effective_bit_depth,
    ...classified,
    planes,
    ...(decoded.pngDisplayAlpha && { pngDisplayAlpha: decoded.pngDisplayAlpha }),
    names,
    ceiling,
    pixelSize,
    ...(pixelSizeZ !== undefined ? { pixelSizeZ } : {}),
    width,
    height,
    displayMins,
    windows,
    channelColors: channelIndices.map((ci) => metadata.channels[ci]?.color_hex ?? null),
    sha256: decoded.provenance.sha256,
    blake3: decoded.provenance.blake3,
    wasmBacked: true,
    engine: missingCompanions
      ? `Rust WASM · partial companion (${channelIndices.length}/${metadata.size_c} C, ${presentTs.length}/${metadata.size_t} T)`
      : 'Rust WASM',
  }
}

export async function openFixture(n: number): Promise<Dataset> {
  const cached = fixtureCache.get(n)
  if (cached) return cached

  const fixtureId = n === 5 ? 'histology_hdab_v1' : WASM_FIXTURE_IDS[n]
  if (!fixtureId) {
    return syntheticFallback(n)
  }

  try {
    const ready = await ensureWasmReady()
    if (!ready) return syntheticFallback(n)

    const generated = await generateFixtureWasm(fixtureId, { includeCompanions: true })
    const meta = fixtures[n]!
    const gt = generated.groundTruth

    // Assays fixture bundles 6-well colony plate as companion[0] and 13-frame scratch-wound as primary
    if (fixtureId === 'assays_colony_wound_v1' && generated.companions[0]) {
      const plate = generated.companions[0]
      const { planes } = unpackPlanes(plate.planes, plate.summary.size_x, plate.summary.size_y, 0)
      const woundFrames: Samples[] = []
      for (let t = 0; t < generated.summary.size_t; t++) {
        const pl = generated.planes.find((p) => p.meta.t === t && p.meta.c === 0)
        if (pl) {
          const buf = new Uint16Array(pl.pixels.length)
          for (let i = 0; i < pl.pixels.length; i++) buf[i] = pl.pixels[i]!
          woundFrames.push(buf)
        }
      }
      const colonyPlateGt = gt['colony_plate'] as { wells?: ColonyWellSpec[] } | undefined
      const scratchGt = gt['scratch_wound'] as { dt_hours?: number } | undefined
      const colonyWells = colonyPlateGt?.wells
      const ceiling = 2 ** plate.summary.effective_bit_depth - 1
      const ds: Dataset = {
        name: meta.name,
        mode: modes[4],
        sourceDtype: 'u' + plate.summary.effective_bit_depth,
        width: plate.summary.size_x,
        height: plate.summary.size_y,
        names: [plate.summary.channels[0]?.name || '6-Well Colony Plate'],
        planes,
        ceiling,
        pixelSize: plate.summary.calibration.size_x ?? 100,
        fixture: n,
        fixtureId,
        seed: generated.descriptor.seed,
        well: {
          seeded: colonyWells?.[0]?.seeded_cells ?? 250,
          radius: 0.42,
        },
        colonyWells,
        wound: {
          frames: woundFrames,
          width: generated.summary.size_x,
          height: generated.summary.size_y,
          dt: scratchGt?.dt_hours ?? 2,
          pixelSize: generated.summary.calibration.size_x ?? undefined,
        },
        displayMins: [40],
        windows: [250],
        groundTruth: gt,
        sha256: plate.provenance.sha256,
        blake3: plate.provenance.blake3,
        wasmBacked: true,
        engine: 'Rust WASM',
      }
      fixtureCache.set(n, ds)
      return ds
    }

    const { planes, rgb } = unpackPlanes(
      generated.planes,
      generated.summary.size_x,
      generated.summary.size_y,
      0,
    )
    const ceiling = 2 ** generated.summary.effective_bit_depth - 1
    const names = rgb
      ? ['Red', 'Green', 'Blue'].slice(0, planes[0].length)
      : generated.summary.channels.map((c, idx) => c.name || 'Channel ' + (idx + 1))

    // Tune crisp initial display windows for Western blot dilution bands while keeping raw 16-bit unmodified
    const displayMins = rgb
      ? names.map(() => 0)
      : fixtureId === 'western_blot_dilution_v1'
        ? [350, 350, 320]
        : generated.summary.channels.map((c) => c.display_min ?? 0)
    const windows = rgb
      ? names.map(() => ceiling)
      : fixtureId === 'western_blot_dilution_v1'
        ? [18000, 22000, 8200]
        : fixtureId === 'dna_gel_digest_v1'
          ? [24000]
          : generated.summary.channels.map((c) => c.display_max ?? ceiling)

    const ladderRaw = (gt['ladder_bands_kda_y'] ?? gt['ladder_bands_bp_y']) as number[][] | undefined
    const cal = generated.summary.calibration
    const pixelSize = cal?.size_x && cal.size_x > 0 ? cal.size_x : undefined
    const pixelSizeZ =
      cal?.size_z != null && Number.isFinite(cal.size_z) && cal.size_z > 0 ? cal.size_z : undefined

    const ds: Dataset = {
      name: meta.name,
      mode: meta.mode,
      rgb: rgb || meta.mode === modes[3],
      sourceDtype: 'u' + generated.summary.effective_bit_depth,
      width: generated.summary.size_x,
      height: generated.summary.size_y,
      names,
      planes,
      ceiling,
      pixelSize,
      ...(pixelSizeZ !== undefined ? { pixelSizeZ } : {}),
      fixture: n,
      fixtureId,
      seed: generated.descriptor.seed,
      ladder: ladderRaw,
      displayMins,
      windows,
      channelColors: generated.summary.channels.map((c) => c.color_hex),
      groundTruth: gt,
      sha256: generated.provenance.sha256,
      blake3: generated.provenance.blake3,
      dna: fixtureId === 'dna_gel_digest_v1',
      wasmBacked: true,
      engine: 'Rust WASM',
    }
    fixtureCache.set(n, ds)
    return ds
  } catch {
    return syntheticFallback(n)
  }
}

const realSampleCache = new Map<number, Dataset>()

export async function openRealSample(index: number): Promise<Dataset> {
  const cached = realSampleCache.get(index)
  if (cached) return cached
  const spec = realSamples[index]
  if (!spec) return openFixture(0)
  try {
    const res = await fetch(`./${spec.file}`)
    if (!res.ok) throw Error(`Failed to fetch bundled sample ${spec.file} (${res.status})`)
    const buf = await res.arrayBuffer()
    const fileName = spec.file.split('/').pop() ?? `${spec.id}.tif`
    const file = new File([buf], fileName, {
      type: fileName.endsWith('.png') ? 'image/png' : 'image/tiff',
    })
    const decoded = await openSource(file)
    const ds: Dataset = {
      ...decoded,
      name: spec.name,
      mode: spec.mode,
      sampleId: spec.id,
      citation: spec.citation,
      license: spec.license,
      sourceUrl: spec.sourceUrl,
      ...(spec.channelColors ? { channelColors: spec.channelColors } : {}),
    }
    realSampleCache.set(index, ds)
    return ds
  } catch {
    const fallbackIdx = fixtures.findIndex((f) => f.mode === spec.mode)
    return openFixture(fallbackIdx >= 0 ? fallbackIdx : 0)
  }
}

const extraSampleCache = new Map<ExtraMode, Dataset>()

export async function openExtraModeSample(mode: ExtraMode): Promise<Dataset> {
  const cached = extraSampleCache.get(mode)
  if (cached) return cached
  if (mode === extraModes[0]) {
    // Live & Kinetics: expose the 16-slice 4-channel confocal fixture as a 16-frame time-lapse stack
    // so multi-frame ΔF/F0, ratiometric Ch1/Ch2, and live-cell tracking run on real Rust WASM planes.
    const base = await openFixture(2)
    const timepoints = base.planes.map((slice) => [slice])
    const ds: Dataset = {
      ...base,
      name: 'Live 4-Ch Time-Lapse Stack (16 T)',
      mode,
      planes: timepoints[0]!,
      timepoints,
      dtHours: 0.05,
      sampleId: 'extra_live_kinetics',
      citation: 'Pixelogy deterministic 4-ch confocal phantom repurposed as 16-frame kinetics stack',
      license: 'MIT',
    }
    extraSampleCache.set(mode, ds)
    return ds
  }
  if (mode === extraModes[1]) {
    // Morphology, EM & Bioeng: real Broad BBBC039 U2OS Hoechst nuclei (CC0 1.0), authentic DNA content + morphology.
    const base = await openRealSample(2)
    const ds: Dataset = {
      ...base,
      name: 'U2OS Nuclei · Morphology, EM & Bioeng (BBBC039)',
      mode,
      sampleId: 'extra_morphology_hcs',
    }
    extraSampleCache.set(mode, ds)
    return ds
  }
  // Mode 8: Preclinical 3D & Integrity: real NIH protein gel specimen for immediate local integrity & flux inspection.
  const base = await openRealSample(0)
  const ds: Dataset = {
    ...base,
    name: 'Preclinical 3D & Manuscript Integrity Workspace',
    mode,
    sampleId: 'extra_preclinical_integrity',
  }
  extraSampleCache.set(mode, ds)
  return ds
}

export async function openSource(file: File): Promise<Dataset> {
  if (isSupportedVideoFile(file)) {
    const extracted = await extractVideoFramesFromBlob(file, {
      fps: 10,
      maxFrames: 120,
      maxWidth: 640,
      maxHeight: 480,
      grayscale: true,
    })
    const timepoints: Samples[][][] = extracted.planes.map((plane) => {
      const u16 = new Uint16Array(plane.length)
      for (let i = 0; i < plane.length; i++) u16[i] = plane[i]!
      return [[u16]]
    })
    let sha256: string | undefined
    if (crypto.subtle) {
      const buf = await file.arrayBuffer()
      sha256 = Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', buf)), (n) =>
        n.toString(16).padStart(2, '0'),
      ).join('')
    }
    return {
      name: file.name,
      mode: extraModes[0],
      width: extracted.width,
      height: extracted.height,
      names: ['Video Luminance (BT.709)'],
      planes: timepoints[0]!,
      timepoints,
      dtHours: extracted.timeIncrementS / 3600,
      fps: extracted.fps,
      ceiling: 255,
      sourceDtype: 'u8',
      displayMins: [0],
      windows: [255],
      sha256,
      wasmBacked: true,
      engine: `Video Frame Sampler (${extracted.frameCount}f @ ${extracted.fps} fps)`,
    }
  }
  const bytes = await file.arrayBuffer()
  const ready = await ensureWasmReady()
  if (ready) {
    const decoded = await decodeBytesWasm(new Uint8Array(bytes), file.name, { includePngDisplayAlpha: true })
    return decodedToDataset(decoded, file.name)
  }
  const d = basicTiff(bytes, file.name)
  if (crypto.subtle) {
    d.sha256 = Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', bytes)), (n) =>
      n.toString(16).padStart(2, '0'),
    ).join('')
  }
  return d
}

/**
 * Evict in-memory JS dataset caches cleanly under iOS Jetsam memory pressure (`osi:memory-warning`).
 */
export function clearDataCaches(): void {
  fixtureCache.clear()
  realSampleCache.clear()
  extraSampleCache.clear()
}

function bufferToTypedPixels(
  buf: ArrayBuffer,
  dtype: string,
): { dtype: DecodedPlane['meta']['dtype']; pixels: DecodedPlane['pixels'] } {
  const norm = dtype.toLowerCase()
  if (norm === 'uint8' || norm === 'u8') {
    return { dtype: 'uint8', pixels: new Uint8Array(buf) }
  }
  if (norm === 'int16' || norm === 'i16') {
    return { dtype: 'int16', pixels: new Int16Array(buf) }
  }
  if (norm === 'float32' || norm === 'f32') {
    return { dtype: 'float32', pixels: new Float32Array(buf) }
  }
  return { dtype: 'uint16', pixels: new Uint16Array(buf) }
}

/**
 * Open a local file or OME-Zarr directory via `plugin:pixelogy|open_image_path` and stream
 * canonical raw little-endian planes over the `bioimg://` custom URI scheme (preserving
 * Pixelogy's strict Display != Quantification firewall and SHA-256 / BLAKE3 provenance).
 */
export async function openPathFromPlugin(path: string, displayName?: string): Promise<Dataset> {
  const fallbackName = displayName || path.split(/[\\/]/).filter(Boolean).pop() || 'image.tif'
  const loaded = await invokeOpenImagePath(path)
  if (loaded) {
    const planeCoords =
      loaded.provenance.plane_hashes.length > 0
        ? loaded.provenance.plane_hashes.map((ph) => ({
            c: ph.c,
            z: ph.z,
            t: ph.t,
            width: ph.width,
            height: ph.height,
            dtype: ph.dtype,
          }))
        : [
            {
              c: 0,
              z: 0,
              t: 0,
              width: loaded.summary.size_x,
              height: loaded.summary.size_y,
              dtype: loaded.summary.buffer_dtype,
            },
          ]
    const seen = new Set<string>()
    const planes: DecodedPlane[] = []
    let bioimgFetchOk = true

    for (let idx = 0; idx < planeCoords.length; idx++) {
      const coord = planeCoords[idx]!
      const key = `${coord.t}:${coord.z}:${coord.c}`
      if (seen.has(key)) continue
      seen.add(key)

      const url = loaded.plane_url_template
        .replace('{c}', String(coord.c))
        .replace('{z}', String(coord.z))
        .replace('{t}', String(coord.t))
      try {
        const resp = await fetch(url)
        if (!resp.ok) {
          bioimgFetchOk = false
          break
        }
        const buf = await resp.arrayBuffer()
        const headerDtype = resp.headers.get('X-Pixelogy-Dtype') ?? coord.dtype ?? loaded.summary.buffer_dtype
        const headerW = Number(resp.headers.get('X-Pixelogy-Width') ?? coord.width ?? loaded.summary.size_x)
        const headerH = Number(resp.headers.get('X-Pixelogy-Height') ?? coord.height ?? loaded.summary.size_y)
        const headerSpp = Number(resp.headers.get('X-Pixelogy-SamplesPerPixel') ?? 1)
        const headerBits = Number(
          resp.headers.get('X-Pixelogy-BitDepth') ?? loaded.summary.effective_bit_depth,
        )
        const { dtype, pixels } = bufferToTypedPixels(buf, headerDtype)
        planes.push({
          meta: {
            index: idx,
            c: coord.c,
            z: coord.z,
            t: coord.t,
            width: headerW,
            height: headerH,
            samples_per_pixel: Number.isFinite(headerSpp) && headerSpp >= 1 ? headerSpp : 1,
            source_pixel_type: loaded.summary.source_pixel_type as DecodedPlane['meta']['source_pixel_type'],
            effective_bit_depth: Number.isFinite(headerBits)
              ? headerBits
              : loaded.summary.effective_bit_depth,
            dtype,
            len: pixels.length,
            label: loaded.summary.channels[coord.c]?.name ?? null,
          },
          pixels,
        })
      } catch {
        bioimgFetchOk = false
        break
      }
    }

    if (bioimgFetchOk && planes.length > 0) {
      const ds = decodedToDataset(
        {
          summary: loaded.summary,
          provenance: loaded.provenance,
          planes,
        },
        fallbackName,
      )
      return {
        ...ds,
        engine: 'Rust Plugin (bioimg://)',
      }
    }
  }

  // Fallback for environments where bioimg:// is unavailable: read raw file bytes from OSI vault.
  const rawVault = await osiVaultReadBytes(path)
  if (!rawVault) {
    throw Error(`Unable to open path locally: ${fallbackName}`)
  }
  const bytes = base64ToBytes(rawVault.bytesBase64)
  const file = new File([bytes.slice().buffer], fallbackName)
  return openSource(file)
}

// ---------------------------------------------------------------------------
// Real Rust WASM Quantitative Analysis Runners
// ---------------------------------------------------------------------------

export interface WasmAnalysisSnapshot {
  histogram?: HistogramResult
  saturation?: SaturationReport
  blot?: BlotDensitometryReport
  integratedAreas?: number[]
  pixelFallback?: ReturnType<typeof deconvolvePixels>
  blotPolarity?: BlotPolarityReport
  colocalization?: ColocalizationResult
  cytofluorogram?: Cytofluorogram2D
  punctaCount?: number
  puncta?: Punctum[]
  ratios?: NcTranslocationCell[]
  scopeMask?: Uint8Array
  crossNnd?: number
  segmentation?: SegmentationResult
  cellTable?: CellRecord[]
  ripley?: SpatialRipleyResult
  histology?: HistologyAnalysisResult
  colony?: ColonyPlateReport
  colonyMask?: Uint32Array
  spheroid?: SpheroidResult
  spheroidMask?: Uint32Array
  wound?: ScratchWoundSeriesReport
  woundMasks?: Uint8Array[]
  computedBy: 'Rust WASM' | 'JS fallback'
}

const lanesCache = new WeakMap<Dataset['planes'], Map<string, Roi[]>>()

export function stainPresetFor(
  stain: Stage['stain'],
  customMatrix?: Stage['customStainMatrix'],
): StainPreset {
  if (customMatrix) return { preset: 'custom', matrix: customMatrix }
  if (stain === 'H-DAB') return { preset: 'hdab' }
  if (stain === 'H-AEC') return { preset: 'haec' }
  if (stain === 'FastRed/Blue/DAB') return { preset: 'fast_red_fast_blue_dab' }
  return { preset: 'he' }
}

function buildBlotWasmParams(
  dataset: Dataset,
  z: number,
  stage?: Pick<Stage, 'polarity' | 'background'>,
  ch = 0,
): Record<string, unknown> {
  const centers = Array.isArray(dataset.groundTruth?.['lane_centers_x'])
    ? (dataset.groundTruth!['lane_centers_x'] as number[])
    : undefined
  const widthPx =
    typeof dataset.groundTruth?.['lane_width_px'] === 'number'
      ? (dataset.groundTruth!['lane_width_px'] as number)
      : Math.max(16, Math.min(64, Math.round(dataset.width / 8)))
  const isLightBg = lightBackground(dataset, z, stage?.polarity ?? 'Auto', ch)
  return {
    background_radius_px: 50,
    light_background: isLightBg,
    presmooth: true,
    lane_tracking: {
      initial_centers_x: centers ?? null,
      lane_width_px: widthPx,
      max_lateral_shift_px: 20,
      strip_stride_px: 16,
      lambda_slope: 2.0,
      lambda_curvature: 4.0,
    },
  }
}

export async function detectLanesWasm(
  dataset: Dataset,
  z: number,
  stage?: Pick<Stage, 'polarity' | 'background'>,
  ch = 0,
): Promise<Roi[]> {
  const isLightBg = lightBackground(dataset, z, stage?.polarity ?? 'Auto', ch)
  const cacheKey = `${z}:${ch}:${stage?.polarity ?? 'Auto'}:${stage?.background ?? 'Sliding paraboloid'}`
  const slices = lanesCache.get(dataset.planes) ?? new Map<string, Roi[]>()
  const cached = slices.get(cacheKey)
  if (cached) return cached

  try {
    const ready = await ensureWasmReady()
    if (!ready) return fallbackDetect(dataset, z, isLightBg, ch)

    const targetPlane = dataset.planes[z][ch] ?? dataset.planes[z][0]!
    const params = buildBlotWasmParams(dataset, z, stage, ch)
    const report = await runBlotDensitometryWasm(targetPlane, dataset.width, dataset.height, params)

    const rois: Roi[] = []
    for (let i = 0; i < report.lanes.length; i++) {
      const ln = report.lanes[i]!
      const halfW = Math.max(10, Math.round(ln.lane.lane_width_px / 2))
      const x = Math.max(0, Math.round(ln.lane.initial_center_x - halfW))
      const w = Math.min(dataset.width - x, halfW * 2)
      rois.push({ kind: 'Lane', x, y: 0, w, h: dataset.height })

      for (const pk of ln.peaks) {
        const y = Math.max(0, Math.round(pk.center_y - Math.max(8, pk.fwhm * 0.7)))
        const h = Math.min(dataset.height - y, Math.max(14, Math.round(pk.fwhm * 1.4)))
        rois.push({ kind: 'Band', x, y, w, h })
      }
    }
    const finalRois = rois.length >= 2 ? rois : fallbackDetect(dataset, z, isLightBg, ch)
    slices.set(cacheKey, finalRois)
    lanesCache.set(dataset.planes, slices)
    return finalRois
  } catch {
    return fallbackDetect(dataset, z, isLightBg, ch)
  }
}

export async function analyzeDocumentWasm(
  dataset: Dataset,
  stage: Stage,
  activeChannel: number,
  scope?: Roi,
): Promise<WasmAnalysisSnapshot> {
  const safeZ = clamp(stage.z, 0, Math.max(0, dataset.planes.length - 1))
  const ready = await ensureWasmReady()
  if (!ready)
    return {
      computedBy: 'JS fallback',
      pixelFallback:
        dataset.mode === modes[3] && dataset.names.length >= 3
          ? deconvolvePixels(dataset.planes[safeZ]!, stage.stain)
          : undefined,
    }

  const slice = dataset.planes[safeZ] ?? dataset.planes[0]!
  const safeCh = clamp(activeChannel, 0, Math.max(0, slice.length - 1))
  const plane = slice[safeCh] ?? slice[0]!
  const declaredBit = Number.isFinite(dataset.ceiling) ? Math.round(Math.log2(dataset.ceiling + 1)) : 32
  const snapshot: WasmAnalysisSnapshot = { computedBy: 'Rust WASM' }

  try {
    const [histogram, saturation] = await Promise.all([
      computeHistogramWasm(plane, 128),
      detectSaturationWasm(plane, dataset.width, dataset.height, declaredBit),
    ])
    snapshot.histogram = histogram
    snapshot.saturation = saturation
  } catch {
    // non-fatal
  }

  try {
    if (dataset.mode === modes[2] || (dataset.mode === modes[1] && stage.autoGate)) {
      try {
      const nucIdx = clamp(stage.nuclear, 0, slice.length - 1)
      const nucPlane = slice[nucIdx]!
      const bound = Number.isFinite(dataset.ceiling) ? dataset.ceiling : stats(nucPlane, Infinity).high
      const pxUm = effectivePixelSize(dataset, stage) ?? 1.0
      const segParams = {
        compute_cytoplasm_rings: true,
        ring_width_um: stage.ringWidth * pxUm,
        pixel_size_um: pxUm,
        watershed: {
          min_area_px: 12,
          threshold_method: stage.segmentation === 'manual' ? 'otsu' : stage.segmentation,
          manual_threshold: stage.segmentation === 'manual' ? (bound * stage.threshold) / 100 : null,
        },
      }
      const seg = await runSegmentationWasm(nucPlane, dataset.width, dataset.height, segParams)
      snapshot.segmentation = seg

      try {
        snapshot.cellTable = await runExtractCellTableWasm({
          nucLabels: seg.nucleiLabels,
          experimentId: 'unknown',
          biologicalReplicateId: 'unknown',
          technicalReplicateId: 'unknown',
          wholeCellLabels: seg.wholeCellLabels,
          width: dataset.width,
          height: dataset.height,
          pixelSizeUm: pxUm,
          channels: dataset.names.slice(0, slice.length).map((name, idx) => ({
            name,
            data: slice[idx]!,
          })),
        })
      } catch {
        // Optional Phase-B WASM entrypoint
      }

      if (seg.cytoplasmRingLabels) {
        const sigIdx = clamp(stage.signal, 0, Math.max(0, slice.length - 1))
        snapshot.ratios = await runNcTranslocationWasm(slice[sigIdx]!, seg.nucleiLabels, seg.cytoplasmRingLabels)
      }
      } catch {
        // Unavailable compartments must not suppress an independent channel-pair analysis.
      }
    }
    if (dataset.mode === modes[0]) {
      try {
        snapshot.blotPolarity = await detectBlotPolarityWasm(plane, dataset.width, dataset.height)
      } catch {
        // Optional Phase-B WASM entrypoint
      }
      const rawBlot = await runBlotDensitometryWasm(
        plane,
        dataset.width,
        dataset.height,
        buildBlotWasmParams(dataset, safeZ, stage, safeCh),
      )
      const adjusted = applyBlotLaneAdjustments(
        rawBlot,
        plane,
        stage.background,
        lightBackground(dataset, safeZ, stage.polarity, safeCh),
        stage.laneAdjustments,
      )
      snapshot.blot = adjusted.report
      snapshot.integratedAreas = adjusted.integratedAreas
    } else if (dataset.mode === modes[1]) {
      const idxA = clamp(stage.channelA, 0, slice.length - 1)
      const idxB = clamp(stage.channelB, 0, slice.length - 1)
      const mask = scope ? roiMask(scope, dataset.width, dataset.height) : undefined
      snapshot.scopeMask = mask
      if (idxA === idxB) return snapshot
      snapshot.colocalization = await runColocalizationWasm(
        slice[idxA]!,
        slice[idxB]!,
        dataset.width,
        dataset.height,
        { n_permutations: 40, seed: dataset.seed ?? 42 },
        mask,
      )
      try {
        snapshot.cytofluorogram = await runCytofluorogram2dWasm({
          channelA: slice[idxA]!,
          channelB: slice[idxB]!,
          width: dataset.width,
          height: dataset.height,
          bins: 48,
          roiMask: mask,
          costesOverlay: snapshot.colocalization,
        })
      } catch {
        // Optional Phase-B WASM entrypoint
      }
    } else if (dataset.mode === modes[3] && slice.length >= 3) {
      try {
        snapshot.histology = await runHistologyDeconvolutionWasm({
          r: slice[0]!,
          g: slice[1]!,
          b: slice[2]!,
          width: dataset.width,
          height: dataset.height,
          params: {
            preset: stainPresetFor(stage.stain, stage.customStainMatrix),
            tier_1_od: stage.tiers[0],
            tier_2_od: stage.tiers[1],
            tier_3_od: stage.tiers[2],
            segment_nuclei: true,
            um_per_px: effectivePixelSize(dataset, stage) ?? null,
          },
        })
      } catch {
        snapshot.pixelFallback = deconvolvePixels(slice, stage.stain)
      }
    } else if (dataset.mode === modes[4]) {
      const effPx = effectivePixelSize(dataset, stage)
      if (stage.woundView) {
        // Companion wound frames are a different field from the colony plate.
      } else if (stage.spheroid) {
        const pxUm = effPx ?? 1.0
        try {
          const res = await runSpheroidAssayWithMaskWasm({
            brightfield: plane,
            width: dataset.width,
            height: dataset.height,
            pixelSizeUm: pxUm,
          })
          snapshot.spheroid = res.report
          snapshot.spheroidMask = res.labels
        } catch {
          try {
            const res = await runAssayWasm({
              kind: 'spheroid',
              brightfield: Float64Array.from(plane),
              width: dataset.width,
              height: dataset.height,
              pixelSizeUm: pxUm,
            })
            snapshot.spheroid = res as SpheroidResult
          } catch {
            // fallback to JS spheroid
          }
        }
      } else if (stage.layout !== 'Oval ROIs') {
        const wellSpecs = stage.layout === 'Single Dish' ? [] : wells(dataset, stage)
        const wasmWells = wellSpecs.map((w) => ({
          well_id: w.well_id,
          center_x: w.center_x,
          center_y: w.center_y,
          radius_px: w.radius_px,
          dose: w.dose_uM,
          seeded_cells: w.seeded_cells,
          is_control: w.is_control,
        }))
        const polarityParam =
          stage.polarity === 'Dark on light'
            ? 'dark_on_light'
            : stage.polarity === 'Light on dark'
              ? 'light_on_dark'
              : 'auto'
        try {
          const res = await runColonyAssayWithMaskWasm({
            image: plane,
            width: dataset.width,
            height: dataset.height,
            wells: wasmWells.length > 0 ? wasmWells : undefined,
            options: {
              rim_erosion_fraction: stage.rim / 100,
              polarity: polarityParam,
              pixel_size_mm: (effPx ?? 1) / 1000,
            },
          })
          snapshot.colony = res.report
          snapshot.colonyMask = res.labels
        } catch {
          if (dataset.colonyWells && dataset.colonyWells.length > 0 && stage.layout === '6-Well 2×3') {
            const res = await runAssayWasm({
              kind: 'colony',
              image: Float64Array.from(plane),
              width: dataset.width,
              height: dataset.height,
              wells: wasmWells,
              params: { rim_erosion_fraction: stage.rim / 100 },
            })
            snapshot.colony = res as ColonyPlateReport
          }
        }
      }
      if (dataset.wound && dataset.wound.frames.length >= 2) {
        const wHeight =
          dataset.wound.height ?? Math.round(dataset.wound.frames[0]!.length / dataset.wound.width)
        const wOpts = {
          dt_hours: dataset.wound.dt,
          pixel_size_um: stage.pixelSizeOverride ?? dataset.wound.pixelSize ?? dataset.pixelSize ?? 1.0,
        }
        try {
          const res = await runScratchWoundWithMasksWasm({
            frames: dataset.wound.frames,
            width: dataset.wound.width,
            height: wHeight,
            options: wOpts,
          })
          snapshot.wound = res.report
          snapshot.woundMasks = res.frameMasks
        } catch {
          const res = await runAssayWasm({
            kind: 'scratch_wound',
            frames: dataset.wound.frames.map((frame) => Float64Array.from(frame)),
            width: dataset.wound.width,
            height: wHeight,
            params: wOpts,
          })
          snapshot.wound = res as ScratchWoundSeriesReport
        }
      }
    }
  } catch {
    // Graceful partial snapshot
  }

  return snapshot
}

const JOURNAL_TO_WASM_PROFILE: Record<JournalPresetId, string> = {
  nature: 'nature_portfolio',
  cell: 'cell_press',
  science: 'science_aaas',
  jbc: 'jbc_asbmb',
  embo: 'embo_press',
  elife: 'e_life',
  plos: 'plos',
}

export async function runAuditWithWasm(
  dataset: Dataset,
  stage: Stage,
  journalPreset: JournalPresetId = 'nature',
  channel: number,
): Promise<Reviewer2AuditReport | null> {
  const ready = await ensureWasmReady()
  if (!ready) return null

  const modality =
    dataset.mode === modes[0]
      ? dataset.dna
        ? 'dna_gel'
        : 'western_blot'
      : dataset.mode === modes[1] || dataset.mode === modes[2]
        ? 'fluorescence_microscopy'
        : dataset.mode === modes[3]
          ? 'brightfield_histology'
          : 'assay'

  const declaredBit = Number.isFinite(dataset.ceiling) ? Math.round(Math.log2(dataset.ceiling + 1)) : 32
  const auditSlice = dataset.planes[clamp(stage.z, 0, Math.max(0, dataset.planes.length - 1))] ?? dataset.planes[0]!
  const plane = auditSlice[clamp(channel, 0, Math.max(0, auditSlice.length - 1))] ?? auditSlice[0]!
  const effPx = effectivePixelSize(dataset, stage)
  let satCount: number | null = null
  if (Number.isFinite(dataset.ceiling)) {
    try {
      satCount = (await detectSaturationWasm(plane, dataset.width, dataset.height, declaredBit))
        .saturated_pixel_count
    } catch {
      return null
    }
  }

  const profile = JOURNAL_TO_WASM_PROFILE[journalPreset] ?? 'nature_portfolio'
  const laneCount = stage.rois.filter((r) => r.kind === 'Lane').length
  const includedLanes = Array.from({ length: laneCount }, (_, idx) => idx + 1)

  const channels = stage.channels
    .map((c, idx) => ({ c, idx }))
    .filter(({ c }) => c.visible)
    .map(({ c, idx }) => ({
      channel_index: idx,
      channel_name: dataset.names[idx] ?? `Channel ${idx + 1}`,
      display_min: c.min,
      display_max: c.max,
      gamma: c.gamma,
      invert: c.lut.toLowerCase().includes('invert'),
      lut_name: c.lut.toLowerCase(),
      color_hex:
        (
          {
            cyan: '#00FFFF',
            magenta: '#FF00FF',
            yellow: '#FFFF00',
            red: '#FF0000',
            blue: '#0000FF',
            green: '#00FF00',
            grays: '#FFFFFF',
          } as Record<string, string>
        )[c.lut.toLowerCase()] ?? null,
      bg_median: null,
      bg_mad: null,
    }))

  const auditInput = {
    journal_profile: profile,
    is_brightfield: dataset.mode === modes[3],
    strict_cvd: false,
    panels: [
      {
        panel_id: 'panel_main',
        label: journalPreset === 'nature' ? 'a' : 'A',
        modality,
        is_brightfield: dataset.mode === modes[3],
        source_asset_id: dataset.fixtureId ?? dataset.name,
        raw_sha256_verified: Boolean(dataset.sha256),
        comparison_group_id: null,
        inset_parent_id: null,
        source_crop: [0, 0, dataset.width, dataset.height],
        channels,
        quant: {
          is_quantitative: true,
          background_method: null,
          background_radius_px: null,
          threshold_method: null,
          zero_clamped_negatives: false,
          saturated_pixel_count: satCount,
          declared_bit_depth: declaredBit,
        },
        blot:
          dataset.mode === modes[0]
            ? {
                included_lanes: includedLanes,
                lane_source_assets: [],
                splice_divider_after_positions: [],
                splice_disclosed_in_legend: false,
                margin_above_bw: null,
                margin_below_bw: null,
                clipped_by_membrane_edge: false,
                has_mw_ladder_calibration: Boolean(dataset.ladder),
                normalizer_kind: dataset.dna ? 'none' : stage.norm.toLowerCase(),
                hkp_invariance_validated: false,
                hkp_cv: null,
                hkp_anova_p: null,
              }
            : null,
        scale_bar:
          dataset.mode !== modes[0]
            ? {
                present: Boolean(effPx),
                unit: effPx ? 'um' : 'px',
                physical_size_x: effPx ?? null,
                physical_size_y: effPx ?? null,
                length_value: effPx ? 20 : null,
              }
            : null,
        gamma_disclosed_in_legend: false,
        patch_width: null,
        patch_height: null,
        patch_pixels: null,
        patch_u16_pixels: null,
      },
    ],
    // The viewer has no final submission file, comparison group or duplication patches.
    technical_spec: null,
  }

  try {
    return await runReviewer2AuditWasm(auditInput)
  } catch {
    return null
  }
}

// Limited development reader for unsigned mono and f32, one full, uncompressed
// black-is-zero strip. Refuse vendor formats and incomplete stacks without WASM.
function basicTiff(bytes: ArrayBuffer, name: string): Dataset {
  const unavailable = Error(
    'This image needs the Rust codecs. Run npm run build:wasm at the workspace root and restart Vite.',
  )
  if (!/\.tiff?$/i.test(name) || bytes.byteLength < 12) throw unavailable
  const b = new DataView(bytes),
    le = b.getUint16(0) === 0x4949
  const u16 = (p: number) => b.getUint16(p, le),
    u32 = (p: number) => b.getUint32(p, le)
  if ((!le && u16(0) !== 0x4d4d) || u16(2) !== 42) throw unavailable
  const ifd = u32(4),
    n = u16(ifd)
  if (u32(ifd + 2 + n * 12) !== 0) throw unavailable
  const fields = new Map<number, number>()
  for (let j = 0; j < n; j++) {
    const p = ifd + 2 + j * 12,
      tag = u16(p)
    if (u32(p + 4) === 1 && [3, 4].includes(u16(p + 2)))
      fields.set(tag, u16(p + 2) === 3 ? u16(p + 8) : u32(p + 8))
  }
  const width = fields.get(256)!,
    height = fields.get(257)!,
    bits = fields.get(258)!,
    start = fields.get(273)!
  const f32 = bits === 32 && fields.get(339) === 3
  const count = width * height,
    len = (count * bits) / 8
  if (
    !count ||
    !start ||
    len !== fields.get(279) ||
    start + len > bytes.byteLength ||
    (fields.get(259) ?? 1) !== 1 ||
    fields.get(262) !== 1 ||
    (fields.get(277) ?? 1) !== 1 ||
    (fields.get(274) ?? 1) !== 1 ||
    (!f32 && (![8, 16].includes(bits) || (fields.get(339) ?? 1) !== 1))
  )
    throw unavailable
  const a = f32 ? new Float32Array(count) : new Uint16Array(count)
  for (let i = 0; i < count; i++)
    a[i] = f32 ? b.getFloat32(start + 4 * i, le) : bits === 8 ? b.getUint8(start + i) : u16(start + 2 * i)
  return {
    name,
    width,
    height,
    names: ['Channel 1'],
    planes: [[a]],
    ceiling: f32 ? Infinity : 2 ** bits - 1,
    sourceDtype: f32 ? 'f32' : 'u' + bits,
    ...classify(name, 1, false),
    engine: 'Basic TIFF · JS',
  }
}
