import { describe, expect, it } from 'vitest'
import { buildQuantificationCsv, csvEscape } from './osi-handoff'
import { initial, modes, type Dataset } from './model'
import type { Session } from '../studio'

function makeSession(overrides?: Partial<Dataset>, wasmSnap?: Session['wasmSnap']): Session {
  const width = 64
  const height = 64
  const plane = new Uint16Array(width * height).fill(1000)
  const d: Dataset = {
    name: 'histology_sample.tif',
    mode: modes[3], // Histology
    width,
    height,
    ceiling: 65535,
    sourceDtype: 'u16',
    pixelSize: 0.5,
    names: ['Red', 'Green', 'Blue'],
    planes: [[plane, plane, plane]],
    engine: 'pixelogy-wasm',
    sha256: 'a'.repeat(64),
    ...overrides,
  }
  const s = initial(d)
  return {
    d,
    s,
    ch: 0,
    scope: 'Full',
    wasmSnap,
  } as unknown as Session
}

describe('osi-handoff (P0-PX-6 & OSI v2 contracts)', () => {
  it('neutralizes CSV formula injection while preserving signed numeric literals', () => {
    expect(csvEscape('=SUM(A1:A5)')).toBe("'=SUM(A1:A5)")
    expect(csvEscape('+cmd|/c calc')).toBe("'+cmd|/c calc")
    expect(csvEscape('@alert')).toBe("'@alert")
    expect(csvEscape('-3.1415')).toBe('-3.1415')
    expect(csvEscape('-1.2e-5')).toBe('-1.2e-5')
  })

  it('emits machine-readable numeric CSV (no % or "6 / 8" display strings) + companion osi-handoff-v2 tableJson', () => {
    const v = makeSession(
      { name: '=EvilFormulaSample.tif', pixelSize: 0.5 },
      {
        histology: {
          report: {
            preset: { preset: 'hdab' },
            width: 64,
            height: 64,
            white_point_rgb: [255, 255, 255],
            stain_names: ['Hematoxylin', 'DAB', 'Residual'],
            stain_matrix: [
              [0.65, 0.7, 0.29],
              [0.27, 0.57, 0.78],
              [0.71, 0.42, 0.56],
            ],
            condition_number: 2.5,
            reconstruction_rmse: 0.01,
            tissue_area_px: 2000,
            tissue_fraction: 0.488,
            positive_area_px: 500,
            positive_area_pct: 25.0,
            pixel_tier_counts: [1500, 200, 200, 100],
            pixel_h_score: 45.0,
            nuclei_count: 40,
            nuclear_tier_counts: [20, 10, 5, 5],
            nuclear_positive_pct: 50.0,
            nuclear_h_score: 87.5,
            allred_proportion_score: 4,
            allred_intensity_score: 2,
            allred_score: 6,
            mean_stain1_od_tissue: 0.3,
            mean_stain2_od_tissue: 0.2,
            um_per_px: 0.5,
            calibration_source: 'calibrated',
            tissue_area_mm2: 0.0005,
            positive_area_mm2: 0.000125,
            nuclei_per_mm2: 80000,
          },
          stain1Od: new Float32Array(64 * 64),
          stain2Od: new Float32Array(64 * 64),
          stain3Od: new Float32Array(64 * 64),
          tissueMask: new Uint8Array(64 * 64),
          nucleiLabels: new Uint32Array(64 * 64),
          tierMask: new Uint8Array(64 * 64),
        },
      } as unknown as Session['wasmSnap'],
    )

    const pkg = buildQuantificationCsv(v)
    expect(pkg.tableJson.protocol).toBe('osi-handoff-v2')
    expect(pkg.tableJson.payloadContract).toBe('osi.table.measurements/1')
    expect(pkg.tableJson.um_per_px).toBe(0.5)
    expect(pkg.tableJson.styleContract.paletteId).toBe('okabe-ito')
    expect(pkg.csv).toContain('um_per_px')
    expect(pkg.csv).toContain('biological_replicate_id')
    expect(pkg.csv).toContain("'=EvilFormulaSample.tif")
    // Must NEVER contain formatted display strings like "25.0%" or "6 / 8" in numeric CSV!
    expect(pkg.csv).not.toContain('%')
    expect(pkg.csv).not.toContain('6 / 8')
    const allredRow = pkg.tableJson.rows.find((r) => r.Metric === 'allred_score')
    expect(allredRow?.Numeric_Value).toBe(6)
    const mm2Row = pkg.tableJson.rows.find((r) => r.Metric === 'tissue_area_mm2')
    expect(mm2Row?.Numeric_Value).toBeCloseTo(0.0005, 8)
    expect(mm2Row?.Status).toBe('measured')
  })

  it('refuses physical mm2 metrics cleanly when image is uncalibrated', () => {
    const v = makeSession(
      { pixelSize: undefined },
      {
        histology: {
          report: {
            preset: { preset: 'he' },
            width: 64,
            height: 64,
            white_point_rgb: [255, 255, 255],
            stain_names: ['Hematoxylin', 'Eosin', 'Residual'],
            stain_matrix: [
              [0.65, 0.7, 0.29],
              [0.07, 0.99, 0.11],
              [0.27, 0.57, 0.78],
            ],
            condition_number: 2.1,
            reconstruction_rmse: 0.01,
            tissue_area_px: 1000,
            tissue_fraction: 0.24,
            positive_area_px: 0,
            positive_area_pct: 0,
            pixel_tier_counts: [1000, 0, 0, 0],
            pixel_h_score: 0,
            nuclei_count: 10,
            nuclear_tier_counts: [10, 0, 0, 0],
            nuclear_positive_pct: 0,
            nuclear_h_score: 0,
            allred_proportion_score: 0,
            allred_intensity_score: 0,
            allred_score: 0,
            mean_stain1_od_tissue: 0.2,
            mean_stain2_od_tissue: 0.1,
            um_per_px: null,
            calibration_source: 'uncalibrated',
            tissue_area_mm2: null,
            positive_area_mm2: null,
            nuclei_per_mm2: null,
          },
          stain1Od: new Float32Array(64 * 64),
          stain2Od: new Float32Array(64 * 64),
          stain3Od: new Float32Array(64 * 64),
          tissueMask: new Uint8Array(64 * 64),
          nucleiLabels: new Uint32Array(64 * 64),
          tierMask: new Uint8Array(64 * 64),
        },
      } as unknown as Session['wasmSnap'],
    )

    const pkg = buildQuantificationCsv(v)
    expect(pkg.tableJson.um_per_px).toBeNull()
    expect(pkg.tableJson.calibrationSource).toBe('uncalibrated')
    const mm2Row = pkg.tableJson.rows.find((r) => r.Metric === 'tissue_area_mm2')
    expect(mm2Row?.Numeric_Value).toBeNull()
    expect(mm2Row?.Status).toBe('refused')
  })
})
