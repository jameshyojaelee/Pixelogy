import { describe, expect, it } from 'vitest'
import {
  SigCurveHandoffV1Schema,
  type CellRecord,
  type EmsaResult,
  type FrapReport,
  type IvisFluxReport,
} from '@pixelogy/data'
import {
  activeTimeStackF32,
  activeZStackF64,
  buildEmsaSigCurveHandoff,
  buildFrapSigCurveHandoff,
  buildIvisSigCurveHandoff,
  rasterizeRoiMask,
  roiToIvisGeometry,
} from './v2-assays'
import { buildGatedExportTable, evaluateGateTree, type Gate } from './gates'
import { initial, modes, type Dataset, type Roi } from './model'
import { fcs, parseStrictScalarMetric } from '../components/Bridges'
import { ports } from '../components/Shell'
import { shiftPlane2d } from '../components/AnalysisControls'

function makeDataset(width: number, height: number, depth = 4, frames = 0): Dataset {
  const names = ['DAPI', 'CD3', 'PanCK']
  const planes = Array.from({ length: depth }, () => names.map(() => new Uint16Array(width * height)))
  const timepoints =
    frames > 0
      ? Array.from({ length: frames }, () =>
          Array.from({ length: depth }, () => names.map(() => new Uint16Array(width * height))),
        )
      : undefined
  return {
    name: 'test_stack.tif',
    mode: modes[1],
    width,
    height,
    names,
    planes,
    timepoints,
    ceiling: 65535,
    sourceDtype: 'u16',
    engine: 'test',
  }
}

describe('Wave 2 Metrology, Downsampling, Bridges & Gate Export Regressions', () => {
  it('returns exact scaleX, scaleY, and downsampled flags from activeZStackF64 and activeTimeStackF32', () => {
    const large3d = makeDataset(512, 256, 4)
    const zDown = activeZStackF64(large3d, 0, 128)
    expect(zDown.width).toBe(128)
    expect(zDown.height).toBe(64)
    expect(zDown.scaleX).toBeCloseTo(4, 6)
    expect(zDown.scaleY).toBeCloseTo(4, 6)
    expect(zDown.downsampled).toBe(true)

    const small3d = makeDataset(64, 48, 3)
    const zNative = activeZStackF64(small3d, 0, 128)
    expect(zNative.width).toBe(64)
    expect(zNative.height).toBe(48)
    expect(zNative.scaleX).toBe(1)
    expect(zNative.scaleY).toBe(1)
    expect(zNative.downsampled).toBe(false)

    const largeTime = makeDataset(384, 192, 1, 8)
    const tDown = activeTimeStackF32(largeTime, 0, 0, 96, 40)
    expect(tDown.width).toBe(96)
    expect(tDown.height).toBe(48)
    expect(tDown.scaleX).toBeCloseTo(4, 6)
    expect(tDown.scaleY).toBeCloseTo(4, 6)
    expect(tDown.downsampled).toBe(true)
    expect(tDown.isDemo).toBe(false)

    const singleFrame = makeDataset(384, 192, 1, 0)
    const tSingle = activeTimeStackF32(singleFrame, 0, 0, 96, 40)
    expect(tSingle.scaleX).toBe(1)
    expect(tSingle.scaleY).toBe(1)
    expect(tSingle.downsampled).toBe(false)
    expect(tSingle.isDemo).toBe(true)
  })

  it('wraps EMSA, FRAP, and IVIS SigCurve exports in valid SigCurveHandoffV1Schema envelopes', () => {
    const emsaRes = {
      fit: { kd: 4.2, hill_n: 1.1, r_squared: 0.992, b_max: 0.98 },
      lanes: [
        { concentration_nm: 0, bound_fraction: 0.02, fitted_fraction: 0.01 },
        { concentration_nm: 5, bound_fraction: 0.55, fitted_fraction: 0.54 },
        { concentration_nm: 50, bound_fraction: 0.95, fitted_fraction: 0.96 },
      ],
      sigcurve_dose_nm: [0, 5, 50],
      sigcurve_response: [0.02, 0.55, 0.95],
    } as unknown as EmsaResult
    const emsaEnv = buildEmsaSigCurveHandoff('EMSA Gel', emsaRes)
    expect(SigCurveHandoffV1Schema.parse(emsaEnv).protocol).toBe('sigcurve-handoff-v1')
    expect(emsaEnv.tables[0]!.kind).toBe('xy')
    expect(emsaEnv.tables[0]!.columns).toHaveLength(3)

    const frapRep = {
      time_s: [0, 1, 2, 5, 10],
      full_scale_normalized: [1.0, 0.1, 0.35, 0.65, 0.78],
      fitted_curve: [1.0, 0.1, 0.36, 0.64, 0.77],
      mobile_fraction: 0.78,
      t_half_s: 3.1,
    } as unknown as FrapReport
    const frapEnv = buildFrapSigCurveHandoff('FRAP GFP', frapRep)
    expect(SigCurveHandoffV1Schema.parse(frapEnv).protocol).toBe('sigcurve-handoff-v1')
    expect(frapEnv.tables[0]!.columns[0]!.values).toEqual([0, 1, 2, 5, 10])

    const ivisRep = {
      rois: [
        {
          id: 'tumor_1',
          label: 'Tumor 1',
          group: 'Treated',
          is_background: false,
          total_flux_p_s: 1.5e7,
          net_total_flux_p_s: 1.4e7,
          average_radiance: 3.2e5,
        },
        {
          id: 'bg',
          label: 'Background',
          group: null,
          is_background: true,
          total_flux_p_s: 1.0e6,
          net_total_flux_p_s: 0,
          average_radiance: 1.0e4,
        },
      ],
    } as unknown as IvisFluxReport
    const ivisEnv = buildIvisSigCurveHandoff('IVIS Cohort', ivisRep)
    expect(SigCurveHandoffV1Schema.parse(ivisEnv).protocol).toBe('sigcurve-handoff-v1')
    expect(ivisEnv.tables[0]!.rowTitles).toEqual(['Tumor 1'])
  })

  it('strictly parses scalar bridge metrics and rejects compound values', () => {
    expect(parseStrictScalarMetric('42.5%')).toEqual({ value: 42.5, unit: '%' })
    expect(parseStrictScalarMetric(' -3.14e-2 um ')).toEqual({ value: -0.0314, unit: 'um' })
    expect(parseStrictScalarMetric('128')).toEqual({ value: 128, unit: undefined })

    // Compound strings that parseFloat would silently corrupt MUST be rejected
    expect(parseStrictScalarMetric('4 L · 12 B')).toBeNull()
    expect(parseStrictScalarMetric('512 × 512 px')).toBeNull()
    expect(parseStrictScalarMetric('12 / 40')).toBeNull()
    expect(parseStrictScalarMetric('10 um / 20 um')).toBeNull()
    expect(parseStrictScalarMetric('N/A')).toBeNull()
  })

  it('stops probing :47851 as pStash in Shell ports and exports marker channels in FlowCyto FCS', async () => {
    expect(ports[0]).toBe(47841)
    expect(ports[1]).toBe(47831)
    expect(ports[2]).toBeNull()
    expect(ports).not.toContain(47851)

    const cells: CellRecord[] = [
      {
        cell_id: 1,
        centroid_x_px: 10,
        centroid_y_px: 20,
        centroid_x_um: 5,
        centroid_y_um: 10,
        area_um2: 50,
        nucleus_area_um2: 20,
        circularity: 0.9,
        nc_area_ratio: 0.4,
        intensities: {
          DAPI: {
            whole_cell: { mean: 100, median: 100, integrated: 5000, pixel_count: 50 },
            nucleus: { mean: 150, median: 150, integrated: 3000, pixel_count: 20 },
            cytoplasm: { mean: 66, median: 66, integrated: 2000, pixel_count: 30 },
          },
          CD3: {
            whole_cell: { mean: 800, median: 800, integrated: 40000, pixel_count: 50 },
            nucleus: { mean: 100, median: 100, integrated: 2000, pixel_count: 20 },
            cytoplasm: { mean: 1266, median: 1266, integrated: 38000, pixel_count: 30 },
          },
        },
      } as unknown as CellRecord,
    ]
    const blob = fcs([], 0.5, undefined, cells, ['DAPI', 'CD3'])
    const headerText = new TextDecoder('latin1').decode(new Uint8Array(await blob.arrayBuffer()))
    expect(headerText).toContain('Mean_DAPI')
    expect(headerText).toContain('Mean_CD3')
    expect(headerText).toContain('NuclearArea_um2')
  })

  it('maps Oval -> ellipse and Polygon/Freehand -> polygon for IVIS and rasterizes ROI masks for FRAP', () => {
    const oval: Roi = { kind: 'Oval', x: 10, y: 20, w: 40, h: 20 }
    expect(roiToIvisGeometry(oval)).toEqual({ shape: 'ellipse', cx: 30, cy: 30, rx_px: 20, ry_px: 10 })

    const poly: Roi = {
      kind: 'Freehand',
      x: 0,
      y: 0,
      w: 10,
      h: 10,
      points: [
        [2, 2],
        [8, 2],
        [8, 8],
        [2, 8],
      ],
    }
    expect(roiToIvisGeometry(poly)).toEqual({
      shape: 'polygon',
      vertices: [
        [2, 2],
        [8, 2],
        [8, 8],
        [2, 8],
      ],
    })

    const mask = rasterizeRoiMask(poly, 12, 12)
    expect(mask[5 * 12 + 5]).toBe(1)
    expect(mask[0]).toBe(0)
  })

  it('exports active child Gate Tree node channel, feature, and cut in buildGatedExportTable', () => {
    const ds = makeDataset(32, 32, 1)
    ds.pixelSize = 0.5
    const st = { ...initial(ds), signal: 0, gateFeature: 'Marker channel intensity' as const }
    const mkCell = (id: number, dapi: number, cd3: number, circ: number): CellRecord =>
      ({
        cell_id: id,
        centroid_x_px: id * 5,
        centroid_y_px: id * 5,
        centroid_x_um: id * 2.5,
        centroid_y_um: id * 2.5,
        area_um2: 40,
        nucleus_area_um2: 18,
        circularity: circ,
        nc_area_ratio: 0.45,
        intensities: {
          DAPI: { whole_cell: { mean: dapi, median: dapi, integrated: dapi * 10, pixel_count: 10 } },
          CD3: { whole_cell: { mean: cd3, median: cd3, integrated: cd3 * 10, pixel_count: 10 } },
          PanCK: { whole_cell: { mean: 10, median: 10, integrated: 100, pixel_count: 10 } },
        },
      }) as unknown as CellRecord

    const cells = [
      mkCell(1, 500, 100, 0.5),
      mkCell(2, 600, 900, 0.9),
      mkCell(3, 700, 950, 0.95),
    ]
    const ratios = new Map<number, number>()
    const tree = [
      {
        id: 'root',
        parentId: null,
        label: 'DAPI+',
        feature: 'Marker channel intensity' as const,
        channel: 0,
        preset: 'Manual' as const,
        cut: 400,
      },
      {
        id: 'child',
        parentId: 'root',
        label: 'CD3+ Circ',
        feature: 'Circularity' as const,
        channel: 1,
        preset: 'Manual' as const,
        cut: 0.8,
      },
    ]
    const results = evaluateGateTree(cells, ratios, ds.names, tree)
    const childNode = results.find((r) => r.node.id === 'child')!
    const rootGate = {
      rows: cells.map((c) => ({ cell: c, marker: c.intensities['DAPI']!.whole_cell.mean, value: c.intensities['DAPI']!.whole_cell.mean })),
      min: 500,
      max: 700,
      cut: 400,
      positive: new Set([1, 2, 3]),
      negative: new Set<number>(),
      valid: 3,
      fallback: false,
    } as Gate

    const table = buildGatedExportTable(ds, st, rootGate, childNode.positive, childNode, ratios)
    expect(table.columns).toContain('Mean_C2')
    expect(table.columns).toContain('Circularity_GateValue')
    expect(table.rows).toHaveLength(2)
    // Threshold column MUST equal childNode.cut (0.8), NOT rootGate.cut (400)
    expect(table.rows[0]![8]).toBeCloseTo(0.8, 6)
    // Mean_C2 column MUST be CD3 mean (900), NOT DAPI mean (600)
    expect(table.rows[0]![6]).toBeCloseTo(900, 6)
    // GateValue column MUST be circularity (0.9)
    expect(table.rows[0]![7]).toBeCloseTo(0.9, 6)
  })

  it('performs true bilinear subpixel shifting in shiftPlane2d', () => {
    // 4x1 ramp [0, 10, 20, 30] shifted by dx = +0.5 samples x - 0.5
    const plane = new Float32Array([0, 10, 20, 30])
    const shifted = shiftPlane2d(plane, 4, 1, 0.5, 0)
    expect(shifted[0]).toBeCloseTo(0, 5)
    expect(shifted[1]).toBeCloseTo(5, 5)
    expect(shifted[2]).toBeCloseTo(15, 5)
    expect(shifted[3]).toBeCloseTo(25, 5)
  })
})
