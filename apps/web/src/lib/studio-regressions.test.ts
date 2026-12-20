import { describe, expect, it } from 'vitest'
import type { BlotDensitometryReport } from '@pixelogy/data'
import { applyBlotLaneAdjustments } from './scientific'
import { sendBatchToSigCurve, type BatchFileRow } from './batch'
import { audit, quantify } from './measure'
import { initial, modes, type Dataset } from './model'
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
