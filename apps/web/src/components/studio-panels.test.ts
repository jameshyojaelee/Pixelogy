import { describe, expect, it } from 'vitest'
import {
  applyScaleTransform,
  computeDeterministicPca2D,
  computeSubpopulationSummary,
  pointInPolygon,
  selectCellsInPolygon,
} from './LinkedPlotPanel'
import {
  buildPlateMatrixCsv,
  computeHcsPlateQcPure,
  formatWellId,
  samplePaletteColor,
  summarizePlateQc,
  type PlateWellData,
} from './PlateHeatmapPanel'
import {
  buildFigureStripSceneIR,
  checkColorblindSafeLuts,
  renderFigureStripSvg,
} from './FigureStripComposer'
import { parsePixelogyStudyV1 } from './Workbench'
import type { HcsWellInput } from '@pixelogy/data'

describe('LinkedPlotPanel analytics', () => {
  it('accurately gates cells with exact point-in-polygon ray casting including concave shapes', () => {
    // Concave U-shaped polygon
    const uPoly = [
      { x: 0, y: 0 },
      { x: 100, y: 0 },
      { x: 100, y: 100 },
      { x: 70, y: 100 },
      { x: 70, y: 30 },
      { x: 30, y: 30 },
      { x: 30, y: 100 },
      { x: 0, y: 100 },
    ]
    expect(pointInPolygon(15, 80, uPoly)).toBe(true) // left arm
    expect(pointInPolygon(85, 80, uPoly)).toBe(true) // right arm
    expect(pointInPolygon(50, 15, uPoly)).toBe(true) // bottom bar
    expect(pointInPolygon(50, 70, uPoly)).toBe(false) // concave cutout
    expect(pointInPolygon(120, 50, uPoly)).toBe(false) // outside
    expect(pointInPolygon(0, 50, uPoly)).toBe(true) // boundary edge
    expect(pointInPolygon(5, 5, [{ x: 0, y: 0 }, { x: 10, y: 10 }])).toBe(false) // degenerate

    const points = [
      { cell: { cell_id: 1 }, sx: 15, sy: 80 },
      { cell: { cell_id: 2 }, sx: 50, sy: 70 },
      { cell: { cell_id: 3 }, sx: 85, sy: 80 },
      { cell: { cell_id: 4 }, sx: 50, sy: 15 },
    ]
    const gated = selectCellsInPolygon(points, uPoly)
    expect([...gated].sort((a, b) => a - b)).toEqual([1, 3, 4])
  })

  it('computes deterministic 2D PCA with orthogonal unit loadings and reproducible signs', () => {
    const matrix: number[][] = []
    for (let i = 0; i < 40; i++) {
      const t = (i - 19.5) / 10
      const u = Math.sin(i * 0.7)
      // Strong axis along features 0 & 1, secondary orthogonal axis along feature 2, constant feature 3
      matrix.push([t * 3.0 + 0.1 * u, t * 2.8 - 0.05 * u, u * 1.4, 5.0])
    }
    const run1 = computeDeterministicPca2D(matrix, ['Ch1', 'Ch2', 'Area', 'Const'])
    const run2 = computeDeterministicPca2D(matrix, ['Ch1', 'Ch2', 'Area', 'Const'])

    expect(run1.pc1).toEqual(run2.pc1)
    expect(run1.pc2).toEqual(run2.pc2)
    expect(run1.loadings1).toEqual(run2.loadings1)
    expect(run1.loadings2).toEqual(run2.loadings2)

    // Variance explained ordered & bounded
    expect(run1.varianceExplained[0]).toBeGreaterThan(run1.varianceExplained[1])
    expect(run1.varianceExplained[0] + run1.varianceExplained[1]).toBeLessThanOrEqual(1.0 + 1e-9)

    // Unit norm & orthogonality of PC1 and PC2 eigenvectors
    const norm1 = Math.hypot(...run1.loadings1)
    const norm2 = Math.hypot(...run1.loadings2)
    const dot12 = run1.loadings1.reduce((acc, v, idx) => acc + v * run1.loadings2[idx]!, 0)
    expect(norm1).toBeCloseTo(1.0, 9)
    expect(norm2).toBeCloseTo(1.0, 9)
    expect(Math.abs(dot12)).toBeLessThan(1e-9)
    // Constant column carries zero loading
    expect(Math.abs(run1.loadings1[3]!)).toBeLessThan(1e-12)
  })

  it('applies Linear, Log10, Asinh transforms and computes subpopulation medians & IQRs', () => {
    expect(applyScaleTransform(100, 'Linear')).toBe(100)
    expect(applyScaleTransform(100, 'Log10')).toBeCloseTo(2, 9)
    expect(applyScaleTransform(0, 'Log10')).toBeCloseTo(-6, 9)
    expect(applyScaleTransform(5, 'Asinh', 5)).toBeCloseTo(Math.asinh(1), 9)

    const summary = computeSubpopulationSummary([10, 20, 30, 40, 50], [1, 2, 3, 4, 5], 10)
    expect(summary.n).toBe(5)
    expect(summary.pctOfTotal).toBeCloseTo(50, 9)
    expect(summary.xMedian).toBeCloseTo(30, 9)
    expect(summary.xIqr).toBeCloseTo(20, 9)
    expect(summary.yMedian).toBeCloseTo(3, 9)
    expect(summary.yIqr).toBeCloseTo(2, 9)
  })
})

describe('PlateHeatmapPanel HCS QC parity', () => {
  it('matches pixelogy_engine::hcs::compute_hcs_plate_qc for Z-prime, SSMD, S/B, and well scoring', () => {
    const posVals = [100, 102, 98, 100]
    const negVals = [10, 11, 9, 10]
    const wells: HcsWellInput[] = [
      ...negVals.map((v, r) => ({
        well_id: formatWellId(r, 0),
        row: r,
        col: 0,
        role: 'negative_control' as const,
        value: v,
      })),
      { well_id: formatWellId(0, 5), row: 0, col: 5, role: 'sample', value: 55 },
      { well_id: formatWellId(1, 5), row: 1, col: 5, role: 'sample', value: 95 },
      ...posVals.map((v, r) => ({
        well_id: formatWellId(r, 11),
        row: r,
        col: 11,
        role: 'positive_control' as const,
        value: v,
      })),
    ]

    const report = computeHcsPlateQcPure(wells)
    const sdPosExpected = Math.sqrt(8 / 3)
    const sdNegExpected = Math.sqrt(2 / 3)
    const zPrimeExpected = 1.0 - (3.0 * (sdPosExpected + sdNegExpected)) / 90.0
    const ssmdExpected = 90.0 / Math.sqrt(sdPosExpected ** 2 + sdNegExpected ** 2)

    expect(report.mean_pos).toBeCloseTo(100.0, 12)
    expect(report.mean_neg).toBeCloseTo(10.0, 12)
    expect(report.sd_pos).toBeCloseTo(sdPosExpected, 12)
    expect(report.sd_neg).toBeCloseTo(sdNegExpected, 12)
    expect(report.z_prime).toBeCloseTo(zPrimeExpected, 12)
    expect(report.ssmd).toBeCloseTo(ssmdExpected, 12)
    expect(report.signal_to_background).toBeCloseTo(10.0, 12)
    expect(report.verdict).toBe('excellent')

    const midSample = report.wells.find((w) => w.well_id === 'A06')!
    expect(midSample.pct_activity).toBeCloseTo(50.0, 12)
    expect(midSample.z_score_vs_neg).toBeCloseTo(45.0 / sdNegExpected, 12)

    const plateWells: PlateWellData[] = wells.map((w) => ({
      ...w,
      cellCount: 42,
      meanIntensity: w.value,
      focusScore: 1,
      saturatedFraction: 0,
      qcFlags: [],
    }))
    const summary = summarizePlateQc(plateWells, report)
    expect(summary.posCvPct).toBeCloseTo((100 * sdPosExpected) / 100, 9)
    expect(summary.negCvPct).toBeCloseTo((100 * sdNegExpected) / 10, 9)
    expect(summary.hitCount).toBe(2)

    const csv = buildPlateMatrixCsv(
      plateWells,
      '96',
      new Map(report.wells.map((sw) => [sw.well_id, sw])),
    )
    expect(csv).toContain('Row,01,02,03,04,05,06,07,08,09,10,11,12')
    expect(csv).toContain('A06,sample,55.0000')
  })

  it('formats 96-well and 384-well IDs and samples colorblind-safe palettes', () => {
    expect(formatWellId(0, 0)).toBe('A01')
    expect(formatWellId(7, 11)).toBe('H12')
    expect(formatWellId(15, 23)).toBe('P24')
    expect(samplePaletteColor(0, 'Viridis')).toBe('rgb(68,1,84)')
    expect(samplePaletteColor(1, 'Cividis')).toBe('rgb(253,234,69)')
    expect(samplePaletteColor(0.5, 'RdBu')).toBe('rgb(247,247,247)')
  })
})

describe('FigureStripComposer FigureSceneIR & inset_callouts', () => {
  it('generates validated FigureSceneIR JSON with inset_callouts, scale bars, and editable SVG', () => {
    const { scene, preflight, zoomFactor, panelTitles } = buildFigureStripSceneIR({
      figureId: 'fig_test_strip',
      title: 'Confocal Dual-Channel Inset',
      sourceAssetId: 'confocal_4ch_3d_v1',
      widthPx: 1200,
      heightPx: 1200,
      channelNames: ['DAPI', 'GFP'],
      channelLuts: ['Cyan', 'Magenta'],
      umPerPx: 0.25,
      journalPreset: 'nature',
      columnSpan: 'double',
      template: 'channel_strip_inset',
      labelCase: 'lowercase_bold',
      fontPt: 8,
      insetRoiPx: { x: 300, y: 240, size: 300 },
    })

    expect(scene.schemaVersion).toBe('figure-scene-ir-v1')
    expect(scene.losslessOnly).toBe(true)
    expect(scene.widthMm).toBe(183)
    expect(zoomFactor).toBeCloseTo(4.0, 6)
    expect(scene.panels.map((p) => p.label)).toEqual(['a', 'b', 'c', 'd'])
    expect(scene.insetCallouts).toHaveLength(1)
    expect(scene.inset_callouts).toEqual(scene.insetCallouts)

    const callout = scene.inset_callouts[0]!
    expect(callout.parentPanelId).toBe('panel_merge')
    expect(callout.insetPanelId).toBe('panel_inset')
    expect(callout.cropRectPx).toEqual({ x: 300, y: 240, width: 300, height: 300 })
    expect(callout.connectorLines).toBe(true)

    const mergePanel = scene.panels.find((p) => p.panelId === 'panel_merge')!
    const insetPanel = scene.panels.find((p) => p.panelId === 'panel_inset')!
    expect(mergePanel.scaleBar).toBeDefined()
    expect(insetPanel.scaleBar).toBeDefined()
    expect(insetPanel.scaleBar!.physicalLength).toBeLessThan(mergePanel.scaleBar!.physicalLength)
    expect(preflight.passed).toBe(true)

    const svg = renderFigureStripSvg(scene, {
      widthPx: 1200,
      heightPx: 1200,
      panelTitles,
    })
    expect(svg).toContain('width="183mm"')
    expect(svg).toContain('<g id="inset_callouts">')
    expect(svg).toContain('<line ')
    expect(svg).toContain('stroke-dasharray="1.1 0.8"')
  })

  it('flags Red+Green LUTs as non-colorblind-safe and switches panel labels for PLOS-PACE', () => {
    expect(checkColorblindSafeLuts(['Red', 'Green']).safe).toBe(false)
    expect(checkColorblindSafeLuts(['Magenta', 'Cyan']).safe).toBe(true)

    const { scene, preflight } = buildFigureStripSceneIR({
      title: 'PLOS Before/After',
      sourceAssetId: 'img_1',
      widthPx: 1024,
      heightPx: 1024,
      channelNames: ['Ch1', 'Ch2'],
      channelLuts: ['Red', 'Green'],
      umPerPx: 0.5,
      journalPreset: 'plos',
      columnSpan: 'double',
      template: 'before_after_split',
      labelCase: 'uppercase_bold',
      fontPt: 8,
      insetRoiPx: { x: 200, y: 200, size: 256 },
    })
    expect(scene.panels.map((p) => p.label)).toEqual(['A', 'B', 'C'])
    expect(scene.inset_callouts[0]?.parentPanelId).toBe('panel_restored')
    const cvdCheck = preflight.checks.find((c) => c.id === 'colorblind')!
    expect(cvdCheck.passed).toBe(false)
    expect(preflight.passed).toBe(false)
  })
})

describe('pixelogy-study-v1 parser validation', () => {
  it('validates schema_version and rejects malformed study files', () => {
    expect(() => parsePixelogyStudyV1('{"schema_version":"unknown"}')).toThrow(/pixelogy-study-v1/)
    const valid = JSON.stringify({
      schema_version: 'pixelogy-study-v1',
      study_id: 'demo_1',
      title: 'Demo Study',
      description: 'Test',
      created_utc: '2026-01-01T00:00:00Z',
      updated_utc: '2026-01-01T00:00:00Z',
      software_version: '0.3.0',
      sources: [],
      display_states: [],
      roi_sets: [],
      active_gates: [],
      plot_layouts: [],
      ruo_flags: {
        research_use_only: true,
        not_for_clinical_diagnosis: true,
        disclaimer: 'RUO',
        display_quant_firewall_verified: true,
      },
      tables: [],
    })
    const parsed = parsePixelogyStudyV1(valid)
    expect(parsed.study_id).toBe('demo_1')
  })
})
