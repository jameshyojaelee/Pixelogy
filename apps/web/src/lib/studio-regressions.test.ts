import { describe, expect, it } from 'vitest'
import type { BlotDensitometryReport } from '@pixelogy/data'
import { applyBlotLaneAdjustments } from './scientific'
import { sendBatchToSigCurve, type BatchFileRow } from './batch'
import { isLoopbackOllamaProvider, scrubPrompt } from './ai'
import { stainPresetFor } from './data'
import { audit, quantify } from './measure'
import { effectivePixelSizeZ, initial, modes, type Dataset } from './model'
import { activeRgb255, activeZStackF64, scaleMinVoxelCountForStack } from './v2-assays'
import {
  MANUSCRIPT_DUPLICATION_MAX_DIM,
  downsampleBoxFilter2dF64,
  extractPanelLuminanceF64,
  scaleBBoxToNative,
} from '../components/ManuscriptScannerPanel'
import { applyDisplayGamma, buildVolumeLut, mapVoxelIndex } from '../components/Volume3D'
import { extractLabelCentroids } from '../components/V2PathoMicroPanels'

describe('Volume3D math and LUT regressions', () => {
  it('maps normalized voxel coordinates across all slices without dropping the final slice', () => {
    expect(mapVoxelIndex(0, 2)).toBe(0)
    expect(mapVoxelIndex(0.49, 2)).toBe(0)
    expect(mapVoxelIndex(0.5, 2)).toBe(1)
    expect(mapVoxelIndex(0.99, 2)).toBe(1)
    expect(mapVoxelIndex(1.0, 2)).toBe(1)
  })

  it('applies display gamma matching pixelogy-gpu pow(norm, gamma)', () => {
    expect(applyDisplayGamma(0.5, 2.0)).toBeCloseTo(0.25, 6)
    expect(applyDisplayGamma(0.25, 0.5)).toBeCloseTo(0.5, 6)
    expect(applyDisplayGamma(0.5, 1.0)).toBeCloseTo(0.5, 6)
  })

  it('supports magma, inferno, hi-lo, true blue, and non-zero-floor LUTs', () => {
    const blue = buildVolumeLut('blue')
    expect([blue.lutR[255], blue.lutG[255], blue.lutB[255]]).toEqual([0, 0, 255])

    const inv = buildVolumeLut('grays-inverted')
    expect(inv.nonZeroFloor).toBe(true)
    expect([inv.lutR[0], inv.lutG[0], inv.lutB[0]]).toEqual([255, 255, 255])

    const viridis = buildVolumeLut('viridis')
    expect(viridis.nonZeroFloor).toBe(true)
    expect(viridis.lutB[0]).toBeGreaterThan(50)

    const magma = buildVolumeLut('magma')
    expect(magma.lutR[128]).toBeGreaterThan(150)

    const inferno = buildVolumeLut('inferno')
    expect(inferno.lutR[255]).toBeGreaterThan(240)

    const hilo = buildVolumeLut('hi-lo')
    expect(hilo.nonZeroFloor).toBe(true)
    expect([hilo.lutR[0], hilo.lutG[0], hilo.lutB[0]]).toEqual([0, 0, 255])
    expect([hilo.lutR[255], hilo.lutG[255], hilo.lutB[255]]).toEqual([255, 0, 255])
  })
})

describe('Blot laneAdjustments densitometry integration', () => {
  it('updates peaks, integratedAreas, and total_integrated_area from dx, addedPeaks, and removedPeaks', () => {
    const w = 40
    const h = 40
    const plane = new Uint16Array(w * h)
    // Bright band at x=10..18, y=10..14 (light-on-dark) and second band at x=20..28, y=24..28
    for (let y = 10; y <= 14; y++) {
      for (let x = 10; x <= 18; x++) plane[y * w + x] = 1000
    }
    for (let y = 24; y <= 28; y++) {
      for (let x = 20; x <= 28; x++) plane[y * w + x] = 2000
    }

    const baseReport: BlotDensitometryReport = {
      width: w,
      height: h,
      background_radius_px: 50,
      lane_count: 1,
      lanes: [
        {
          lane: {
            lane_index: 0,
            initial_center_x: 14,
            lane_width_px: 8,
            spine_x: Array(h).fill(14),
            profile: Array(h).fill(0),
            mean_profile: Array(h).fill(0),
          },
          peaks: [
            {
              center_y: 12,
              amplitude: 1000,
              sigma: 2,
              fwhm: 4.7,
              area: 40000,
              snr: 20,
              cluster_y_start: 9,
              cluster_y_end: 15,
              cluster_r_squared: 0.99,
              cluster_rmse: 1,
              cluster_bic: 10,
            },
          ],
          total_integrated_area: 40000,
        },
      ],
    }

    // 1. Removing the auto peak drops peak count and area to 0
    const removed = applyBlotLaneAdjustments(baseReport, plane, 'Sliding paraboloid', false, {
      0: { dx: 0, addedPeaks: [], removedPeaks: [12] },
    })
    expect(removed.report.lanes[0]!.peaks).toHaveLength(0)
    expect(removed.integratedAreas[0]).toBe(0)
    expect(removed.report.lanes[0]!.total_integrated_area).toBe(0)

    // 2. Shifting dx=+10 moves the corridor onto the second band (x=20..28), adding peak at y=26
    const nudgedAndAdded = applyBlotLaneAdjustments(baseReport, plane, 'Sliding paraboloid', false, {
      0: { dx: 10, addedPeaks: [26], removedPeaks: [12] },
    })
    expect(nudgedAndAdded.report.lanes[0]!.peaks).toHaveLength(1)
    expect(nudgedAndAdded.report.lanes[0]!.peaks[0]!.center_y).toBe(26)
    expect(nudgedAndAdded.integratedAreas[0]!).toBeGreaterThan(10000)
    expect(nudgedAndAdded.report.lanes[0]!.total_integrated_area).toBe(nudgedAndAdded.integratedAreas[0])
    // Spine remains unshifted so overlay does not double-shift
    expect(nudgedAndAdded.report.lanes[0]!.lane.initial_center_x).toBe(14)
  })
})

describe('Stereology label centroid extraction', () => {
  it('extracts real centroids and radii from Uint32Array nuclei labels', () => {
    const labels = new Uint32Array(10 * 10)
    // Nucleus 1: 2x2 block at (2..3, 2..3) -> centroid (2.5, 2.5)
    labels[2 * 10 + 2] = 1
    labels[2 * 10 + 3] = 1
    labels[3 * 10 + 2] = 1
    labels[3 * 10 + 3] = 1
    // Nucleus 2: single pixel at (8, 7)
    labels[7 * 10 + 8] = 2

    const centroids = extractLabelCentroids(labels, 10, 10)
    expect(centroids).toHaveLength(2)
    expect(centroids[0]!.x).toBeCloseTo(2.5, 6)
    expect(centroids[0]!.y).toBeCloseTo(2.5, 6)
    expect(centroids[1]!.x).toBeCloseTo(8, 6)
    expect(centroids[1]!.y).toBeCloseTo(7, 6)
    expect(extractLabelCentroids(new Uint32Array(100), 10, 10)).toEqual([])
  })
})

describe('Set Scale (pixelSizeOverride) and Batch Privacy Shield regressions', () => {
  it('propagates pixelSizeOverride into Reviewer #2 audit and spheroid diameter units', () => {
    const plane = new Uint16Array(16 * 16)
    for (let y = 5; y <= 10; y++) {
      for (let x = 5; x <= 10; x++) plane[y * 16 + x] = 40000
    }
    const ds: Dataset = {
      name: 'uncalibrated.tif',
      mode: modes[4],
      width: 16,
      height: 16,
      names: ['BF'],
      planes: [[plane]],
      ceiling: 65535,
      sourceDtype: 'u16',
      engine: 'test',
    }
    const st = { ...initial(ds), spheroid: true, pixelSizeOverride: 2.5 }
    const rules = audit(ds, st)
    const scaleRule = rules.find(([title]) => title === 'Physical scale')
    expect(scaleRule?.[1]).toBe('pass')
    expect(scaleRule?.[2]).toContain('2.5 µm/px')

    const q = quantify(ds, st, 0)
    expect(q.measures['Diameter · µm']).toBeDefined()
  })

  it('threads privacyTier into sendBatchToSigCurve', async () => {
    const mkRow = (id: string, name: string, path: string, val: number): BatchFileRow => ({
      id,
      name,
      path,
      status: 'done',
      mode: modes[1],
      width: 16,
      height: 16,
      dtype: 'u16',
      primaryMetricLabel: 'Mean intensity',
      primaryMetricValue: val.toFixed(1),
      primaryNumeric: val,
      reviewer2Status: 'pass',
      reviewer2Issues: 0,
      durationMs: 5,
      summaryMetrics: {},
    })
    const rows: BatchFileRow[] = [
      mkRow('0', 'ctrl_rep1.tif', 'ctrl/ctrl_rep1.tif', 42.0),
      mkRow('1', 'ctrl_rep2.tif', 'ctrl/ctrl_rep2.tif', 46.0),
      mkRow('2', 'treat_rep1.tif', 'treat/treat_rep1.tif', 84.0),
      mkRow('3', 'treat_rep2.tif', 'treat/treat_rep2.tif', 90.0),
    ]
    const browserAdapter = {
      adapter: {
        enableInboxFile: false,
        readDesktopRuntime: async () => null,
      },
      broadcastTimeoutMs: 10,
    }
    const airgapped = await sendBatchToSigCurve(rows, 'airgapped_local_only', browserAdapter)
    expect(airgapped.delivered).toBe(true)
    expect(airgapped.tier).toBe('local_download')
    expect(airgapped.handoffUrl).toBeUndefined()
    expect(airgapped.downloadArtifacts?.jsonFilename).toContain('.sigcurve-handoff.json')
    expect(airgapped.downloadArtifacts?.pzfxFilename).toContain('.pzfx')
    expect(airgapped.downloadArtifacts?.jsonContent).not.toContain('ctrl_rep1')
    expect(airgapped.downloadArtifacts?.jsonContent).not.toContain('treat_rep1')
    expect(airgapped.downloadArtifacts?.jsonContent).toContain('Condition_1')
    expect(airgapped.downloadArtifacts?.jsonContent).toContain('Sample_1')

    const metricsOnly = await sendBatchToSigCurve(rows, 'metrics_only_redaction', browserAdapter)
    expect(metricsOnly.delivered).toBe(true)
    expect(metricsOnly.tier).toBe('local_download')
    expect(metricsOnly.handoffUrl).toBeUndefined()
    expect(metricsOnly.downloadArtifacts?.jsonContent).not.toContain('ctrl_rep1')
    expect(metricsOnly.downloadArtifacts?.jsonContent).not.toContain('treat/treat_rep1.tif')
    expect(metricsOnly.downloadArtifacts?.jsonContent).toContain('Condition_1')

    const openLocal = await sendBatchToSigCurve(rows, 'open_local_default', browserAdapter)
    expect(openLocal.delivered).toBe(true)
    expect(openLocal.tier).toBe('url_hash')
    expect(openLocal.handoffUrl).toContain('#handoff=z1.')
  })
})

describe('Web UI firewall, ManuscriptScanner, 3D Z-calibration & scrubPrompt regressions', () => {
  it('computes full-res Rec.709 luminance, caps duplication downsampling at >=1024px with area box filter, and rescales bboxes back to native coords', () => {
    expect(MANUSCRIPT_DUPLICATION_MAX_DIM).toBe(1024)

    const w = 512
    const h = 384
    const r = new Uint16Array(w * h).fill(100)
    const g = new Uint16Array(w * h).fill(200)
    const b = new Uint16Array(w * h).fill(50)
    const rgbDs: Dataset = {
      name: 'panel_rgb.png',
      mode: modes[3],
      rgb: true,
      width: w,
      height: h,
      names: ['Red', 'Green', 'Blue'],
      planes: [[r, g, b]],
      ceiling: 255,
      sourceDtype: 'u8',
      engine: 'test',
    }
    const lum = extractPanelLuminanceF64(rgbDs, 0, 0)
    expect(lum).toHaveLength(w * h)
    expect(lum[0]).toBeCloseTo(0.2126 * 100 + 0.7152 * 200 + 0.0722 * 50, 6)

    // Panels <= 1024px MUST NOT be downsampled at all
    const native = downsampleBoxFilter2dF64(lum, w, h, MANUSCRIPT_DUPLICATION_MAX_DIM)
    expect(native.downsampled).toBe(false)
    expect(native.width).toBe(512)
    expect(native.height).toBe(384)
    expect(native.scaleX).toBe(1)
    expect(native.scaleY).toBe(1)

    // Panels > 1024px use exact area-averaging box filter (preserving odd-coordinate impulses that NN drops)
    const bigW = 2048
    const bigH = 1536
    const impulse = new Float64Array(bigW * bigH)
    impulse[1 * bigW + 1] = 1000 // odd pixel (1,1) inside 2x2 block (0..1, 0..1)
    const ds = downsampleBoxFilter2dF64(impulse, bigW, bigH, MANUSCRIPT_DUPLICATION_MAX_DIM)
    expect(ds.downsampled).toBe(true)
    expect(ds.width).toBe(1024)
    expect(ds.height).toBe(768)
    expect(ds.scaleX).toBeCloseTo(2, 6)
    expect(ds.scaleY).toBeCloseTo(2, 6)
    expect(ds.pixels[0]).toBeCloseTo(250, 6) // 1000 / 4 area average!

    const nativeBox = scaleBBoxToNative(
      { x: 100, y: 200, width: 48, height: 32 },
      ds.scaleX,
      ds.scaleY,
      bigW,
      bigH,
    )
    expect(nativeBox).toEqual({ x: 200, y: 400, width: 96, height: 64 })
  })

  it('preserves Display != Quantification firewall when s.detector differs from d.ceiling and maps stainPresetFor', () => {
    const r = new Uint16Array([0, 32768, 65535, 16384])
    const g = new Uint16Array([65535, 16384, 0, 32768])
    const b = new Uint16Array([16384, 16384, 16384, 16384])
    const ihc16: Dataset = {
      name: 'ihc_16bit.tif',
      mode: modes[3],
      rgb: true,
      width: 2,
      height: 2,
      names: ['Red', 'Green', 'Blue'],
      planes: [[r, g, b]],
      ceiling: 65535,
      sourceDtype: 'u16',
      engine: 'test',
    }
    const stageWithLowDisplayDetector = { ...initial(ihc16), detector: 255 }
    // Quantification uses d.ceiling (65535), never s.detector (255)
    const q = quantify(ihc16, stageWithLowDisplayDetector, 0)
    expect(q.summary.clipped).toBe(1) // only the true 65535 pixel, NOT 3 pixels >= 255!
    const rgb255 = activeRgb255(ihc16, 0)
    expect(rgb255.r[1]).toBeCloseTo((32768 / 65535) * 255, 3) // NOT hard-clipped to 255!

    expect(stainPresetFor('H&E')).toEqual({ preset: 'he' })
    expect(stainPresetFor('H-DAB')).toEqual({ preset: 'hdab' })
    expect(stainPresetFor('H-AEC')).toEqual({ preset: 'haec' })
    expect(stainPresetFor('FastRed/Blue/DAB')).toEqual({ preset: 'fast_red_fast_blue_dab' })
  })

  it('preserves native 3D stacks without 128px point decimation, box-averages when capped, scales min_voxel_count, and honors pixelSizeZ', () => {
    const w = 256
    const h = 256
    const depth = 8
    const planes = Array.from({ length: depth }, () => {
      const p = new Uint16Array(w * h)
      p[1 * w + 1] = 4000 // odd coordinate that nearest-neighbor 2x decimation dropped to 0
      return [p]
    })
    const stack3d: Dataset = {
      name: 'confocal_z.ome.tif',
      mode: modes[1],
      width: w,
      height: h,
      names: ['GFP'],
      planes,
      ceiling: 65535,
      sourceDtype: 'u16',
      pixelSize: 0.325,
      engine: 'test',
    }
    // No pixelSizeZ -> effectivePixelSizeZ is undefined (never fabricated as 2.0x or 2.5x dx)
    expect(effectivePixelSizeZ(stack3d)).toBeUndefined()
    expect(effectivePixelSizeZ({ ...stack3d, pixelSizeZ: 0.75 })).toBe(0.75)

    // Default activeZStackF64 preserves full 256x256x8 resolution without 128px decimation
    const nativeStack = activeZStackF64(stack3d, 0)
    expect(nativeStack.downsampled).toBe(false)
    expect(nativeStack.width).toBe(256)
    expect(nativeStack.height).toBe(256)

    // Explicit cap uses area-averaging box filter and scales min_voxel_count proportionally
    const capped = activeZStackF64(stack3d, 0, 128)
    expect(capped.downsampled).toBe(true)
    expect(capped.width).toBe(128)
    expect(capped.volume[0]).toBeCloseTo(1000, 6) // 4000 / 4
    expect(scaleMinVoxelCountForStack(12, capped.scaleX, capped.scaleY, capped.downsampled)).toBe(3)
    expect(scaleMinVoxelCountForStack(12, 1, 1, false)).toBe(12)
  })

  it('preserves scientific units like "(/µm)" and "ΔF /F0" in scrubPrompt while redacting paths and bypassing loopback Ollama', () => {
    const sci =
      'Measure spatial frequency (/µm), cell density (/mm²), calcium ΔF /F0 and ΔF/F0, photon flux (/s/cm²/sr), and OD tiers (0 / 1+ / 2+ / 3+).'
    expect(scrubPrompt(sci)).toBe(sci)

    const withPaths =
      'Compare (/Users/alice/Desktop/Patient 01.tif) and /mnt/storage/lab/blot.ome.tif with ~/Scans/gel.tif, C:\\Users\\Alice\\slide.ndpi, and \\\\nas01\\share\\case1.mrxs at 2.5 (/µm).'
    const scrubbed = scrubPrompt(withPaths)
    expect(scrubbed).not.toContain('alice')
    expect(scrubbed).not.toContain('storage')
    expect(scrubbed).not.toContain('Scans')
    expect(scrubbed).not.toContain('nas01')
    expect(scrubbed).toContain('([REDACTED_PATH])')
    expect(scrubbed).toContain('at 2.5 (/µm).')

    // Local loopback Ollama skips prompt redaction; non-loopback or cloud providers still redact
    expect(isLoopbackOllamaProvider('Ollama', 'http://127.0.0.1:11434')).toBe(true)
    expect(isLoopbackOllamaProvider('Ollama', 'http://localhost:11434')).toBe(true)
    expect(isLoopbackOllamaProvider('Ollama', 'http://192.168.1.50:11434')).toBe(false)
    expect(isLoopbackOllamaProvider('Anthropic', 'https://api.anthropic.com/v1/messages')).toBe(false)
    expect(
      scrubPrompt('Inspect /Users/alice/blot.tif', {
        provider: 'Ollama',
        baseUrl: 'http://127.0.0.1:11434',
      }),
    ).toBe('Inspect /Users/alice/blot.tif')
    expect(
      scrubPrompt('Inspect /Users/alice/blot.tif', {
        provider: 'Anthropic',
      }),
    ).toBe('Inspect [REDACTED_PATH]')
  })
})
