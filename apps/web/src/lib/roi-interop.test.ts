import { describe, expect, it } from 'vitest'
import { encodeImageJRoiWasm, encodeImageJRoiZipWasm, RecipeV1Schema } from '@pixelogy/data'
import { transpileRecipeToPython } from '@pixelogy/core'
import {
  exportRoisToFiji,
  exportRoisToQuPathGeoJson,
  imageJRoiToStudio,
  importRoiFile,
  MAX_ROI_FILE_BYTES,
  parseQuPathGeoJson,
  roiFileKind,
  type InteropRoi,
} from './roi-interop'
import { readRoi, readRoiFile } from './data'
import { combineRoisBoolean, measure, pointInRoiPolygon, roiMask } from './measure'
import { extraModes, initial, modes, type Dataset, type Roi } from './model'
import { buildSessionRecipe } from '../studio'

function makeDataset(mode: Dataset['mode'], width = 64, height = 64): Dataset {
  return {
    name: 'test_sample.tif',
    mode,
    width,
    height,
    names: ['Ch1'],
    planes: [[new Uint16Array(width * height).fill(1000)]],
    ceiling: 65535,
    sourceDtype: 'u16',
    engine: 'test',
  }
}

describe('QuPath GeoJSON import and export', () => {
  it('imports Polygon with interior holes into subtractPoints compatible with measure.ts', () => {
    const geojson = JSON.stringify({
      type: 'FeatureCollection',
      features: [
        {
          type: 'Feature',
          id: 'qp-ann-001',
          geometry: {
            type: 'Polygon',
            plane: { c: 1, z: 2, t: 0 },
            coordinates: [
              [
                [0, 0],
                [10, 0],
                [10, 10],
                [0, 10],
                [0, 0],
              ],
              [
                [3, 3],
                [7, 3],
                [7, 7],
                [3, 7],
                [3, 3],
              ],
            ],
          },
          properties: {
            objectType: 'annotation',
            name: 'Tumor Core',
            classification: {
              name: 'Tumor',
              color: [220, 40, 80],
            },
          },
        },
      ],
    })

    const rois = parseQuPathGeoJson(geojson)
    expect(rois).toHaveLength(1)
    const roi = rois[0]!
    expect(roi.kind).toBe('Polygon')
    expect(roi.name).toBe('Tumor Core')
    expect(roi.color).toBe('#DC2850')
    expect(roi.points).toHaveLength(4)
    expect(roi.subtractPoints).toHaveLength(1)
    expect(roi.subtractPoints![0]).toHaveLength(4)
    expect(roi.interop).toMatchObject({
      source: 'qupath',
      id: 'qp-ann-001',
      objectType: 'annotation',
      classification: 'Tumor',
      c: 2,
      z: 3,
      t: 1,
    })

    // Exact hole-aware measurement parity with measure.ts (10*10 - 4*4 = 84 px)
    const plane = new Uint16Array(12 * 12).fill(5)
    expect(measure(plane, 12, roi)).toMatchObject({ n: 84, sum: 420, mean: 5 })
    expect(pointInRoiPolygon(5, 5, roi)).toBe(false)
    expect(pointInRoiPolygon(1.5, 1.5, roi)).toBe(true)

    // Round-trip export preserves interior hole ring, id, classification, color, and plane
    const exported = exportRoisToQuPathGeoJson(rois)
    expect(exported.type).toBe('FeatureCollection')
    expect(exported.features).toHaveLength(1)
    const feat = exported.features[0]!
    expect(feat.id).toBe('qp-ann-001')
    expect(feat.geometry.type).toBe('Polygon')
    expect(feat.geometry.plane).toEqual({ c: 1, z: 2, t: 0 })
    const rings = feat.geometry.coordinates as [number, number][][]
    expect(rings).toHaveLength(2)
    expect(rings[0]![0]).toEqual(rings[0]!.at(-1))
    expect(rings[1]![0]).toEqual(rings[1]!.at(-1))
    expect(feat.properties).toEqual({
      objectType: 'annotation',
      name: 'Tumor Core',
      classification: { name: 'Tumor', color: [220, 40, 80] },
    })
  })

  it('imports MultiPolygon, LineString, Point, MultiPoint, single Feature, and raw Geometry', () => {
    const fc = JSON.stringify({
      type: 'FeatureCollection',
      features: [
        {
          type: 'Feature',
          id: 'mp-1',
          geometry: {
            type: 'MultiPolygon',
            coordinates: [
              [
                [
                  [0, 0],
                  [20, 0],
                  [20, 20],
                  [0, 20],
                  [0, 0],
                ],
                [
                  [5, 5],
                  [10, 5],
                  [10, 10],
                  [5, 10],
                  [5, 5],
                ],
              ],
              [
                [
                  [30, 0],
                  [40, 0],
                  [40, 10],
                  [30, 10],
                  [30, 0],
                ],
              ],
            ],
          },
          properties: {
            objectType: 'detection',
            classification: { name: 'Stroma', color: [0, 158, 115] },
          },
        },
        {
          type: 'Feature',
          geometry: {
            type: 'LineString',
            coordinates: [
              [2, 3],
              [18, 15],
            ],
          },
          properties: { name: 'ScaleLine' },
        },
        {
          type: 'Feature',
          geometry: {
            type: 'LineString',
            coordinates: [
              [1, 1],
              [10, 5],
              [20, 2],
            ],
          },
          properties: { name: 'VesselPath' },
        },
        {
          type: 'Feature',
          geometry: {
            type: 'MultiPoint',
            coordinates: [
              [4.25, 5.75],
              [12.5, 14.5],
            ],
          },
          properties: { name: 'NucleiCenters' },
        },
      ],
    })

    const rois = parseQuPathGeoJson(fc)
    expect(rois).toHaveLength(6)
    expect(rois[0]!.kind).toBe('Polygon')
    expect(rois[0]!.subtractPoints).toHaveLength(1)
    expect(rois[0]!.name).toBe('Stroma')
    expect(rois[0]!.color).toBe('#009E73')
    expect(rois[0]!.interop?.objectType).toBe('detection')
    expect(rois[0]!.interop?.id).toBe('mp-1')
    expect(rois[1]!.kind).toBe('Polygon')
    expect(rois[1]!.subtractPoints).toBeUndefined()
    expect(rois[1]!.interop?.id).toBeUndefined()

    expect(rois[2]!.kind).toBe('Line')
    expect([rois[2]!.x, rois[2]!.y, rois[2]!.w, rois[2]!.h]).toEqual([2, 3, 16, 12])

    // Multi-segment LineString has zero enclosed area in Studio and exports back as LineString
    expect(measure(new Uint16Array(30 * 30).fill(1), 30, rois[3]!).n).toBe(0)
    expect(rois[4]!.kind).toBe('Oval')
    expect(rois[4]!.points).toEqual([[4.25, 5.75]])
    expect(rois[5]!.points).toEqual([[12.5, 14.5]])

    const exported = exportRoisToQuPathGeoJson(rois)
    expect(exported.features[2]!.geometry).toEqual({
      type: 'LineString',
      coordinates: [
        [2, 3],
        [18, 15],
      ],
    })
    expect(exported.features[3]!.geometry).toEqual({
      type: 'LineString',
      coordinates: [
        [1, 1],
        [10, 5],
        [20, 2],
      ],
    })
    expect(exported.features[4]!.geometry).toEqual({ type: 'Point', coordinates: [4.25, 5.75] })

    // Single Feature and bare Geometry are also accepted
    const single = parseQuPathGeoJson(
      JSON.stringify({
        type: 'Feature',
        geometry: { type: 'Point', coordinates: [7, 8] },
        properties: { name: 'SingleDot' },
      }),
    )
    expect(single).toHaveLength(1)
    expect(single[0]!.name).toBe('SingleDot')

    const rawGeom = parseQuPathGeoJson(
      JSON.stringify({
        type: 'Polygon',
        coordinates: [
          [
            [0, 0],
            [5, 0],
            [5, 5],
            [0, 5],
            [0, 0],
          ],
        ],
      }),
    )
    expect(rawGeom).toHaveLength(1)
    expect(rawGeom[0]!.kind).toBe('Polygon')
  })

  it('exports Studio Rectangle, Oval (64-vertex smooth polygon), Line, and boolean-subtracted Polygon', () => {
    const base: Roi = {
      kind: 'Rectangle',
      name: 'Outer',
      x: 0,
      y: 0,
      w: 16,
      h: 16,
      color: '#0072B2',
    }
    const cut: Roi = { kind: 'Rectangle', x: 4, y: 4, w: 6, h: 6 }
    const withHole = combineRoisBoolean(base, cut, 'subtract', 20, 20)
    const oval: Roi = { kind: 'Oval', name: 'Nucleus', x: 10, y: 20, w: 30, h: 20, color: '#E69F00' }
    const line: Roi = { kind: 'Line', name: 'Axis', x: 2, y: 3, w: 10, h: 5 }

    const fc = exportRoisToQuPathGeoJson([base, oval, line, withHole])
    expect(fc.features).toHaveLength(4)

    // Rect -> 4-corner closed ring (5 coordinates)
    const rectCoords = fc.features[0]!.geometry.coordinates as [number, number][][]
    expect(rectCoords[0]).toHaveLength(5)

    // Oval -> 64-vertex smooth closed polygon (65 coordinates)
    expect(fc.features[1]!.geometry.type).toBe('Polygon')
    const ovalCoords = fc.features[1]!.geometry.coordinates as [number, number][][]
    expect(ovalCoords[0]).toHaveLength(65)
    expect(ovalCoords[0]![0]).toEqual(ovalCoords[0]![64])

    // Line -> LineString
    expect(fc.features[2]!.geometry).toEqual({
      type: 'LineString',
      coordinates: [
        [2, 3],
        [12, 8],
      ],
    })

    // Polygon with hole -> Polygon with exterior + interior hole ring
    expect(fc.features[3]!.geometry.type).toBe('Polygon')
    const holeCoords = fc.features[3]!.geometry.coordinates as [number, number][][]
    expect(holeCoords).toHaveLength(2)
    const reimported = parseQuPathGeoJson(JSON.stringify(fc))
    expect(roiMask(reimported[3]!, 20, 20)).toEqual(roiMask(withHole, 20, 20))
  })

  it('strictly rejects malformed, non-finite, unclosed, empty, or oversized GeoJSON inputs', () => {
    expect(() => parseQuPathGeoJson('{not valid json')).toThrow(/not valid JSON/)
    expect(() =>
      parseQuPathGeoJson(JSON.stringify({ type: 'FeatureCollection', features: [] })),
    ).toThrow(/contains no regions/)
    expect(() =>
      parseQuPathGeoJson(
        JSON.stringify({
          type: 'Polygon',
          coordinates: [
            [
              [0, 0],
              [10, 0],
              [10, 10],
              [0, 10],
            ],
          ],
        }),
      ),
    ).toThrow(/not closed/)
    expect(() =>
      parseQuPathGeoJson(
        JSON.stringify({
          type: 'Polygon',
          coordinates: [[]],
        }),
      ),
    ).toThrow(/at least 4/)
    expect(() =>
      parseQuPathGeoJson(
        JSON.stringify({
          type: 'Point',
          coordinates: [null, 5],
        }),
      ),
    ).toThrow(/finite x and y/)
    expect(() =>
      parseQuPathGeoJson(
        JSON.stringify({
          type: 'Feature',
          geometry: null,
          properties: {},
        }),
      ),
    ).toThrow(/no geometry/)
    expect(() =>
      parseQuPathGeoJson(
        JSON.stringify({
          type: 'UnsupportedShape',
          coordinates: [0, 0],
        }),
      ),
    ).toThrow(/unsupported geometry/)

    const huge = ' '.repeat(MAX_ROI_FILE_BYTES + 1)
    expect(() => parseQuPathGeoJson(huge)).toThrow(/larger than 64 MB/)
  })
})

describe('Fiji .roi and RoiSet.zip Studio interop round-trip', () => {
  it('supports all Fiji ROI types via readRoi and importRoiFile including coordinates > 32,767 px', async () => {
    const bigImage = { width: 60_000, height: 60_000 }
    const studioRois: InteropRoi[] = [
      { kind: 'Rectangle', name: 'Rect1', x: 10, y: 20, w: 40, h: 30, color: '#0072B2' },
      { kind: 'Oval', name: 'Oval1', x: 100, y: 120, w: 50, h: 60, color: '#E69F00' },
      { kind: 'Line', name: 'Line1', x: 5, y: 5, w: 40_000, h: 20_000, color: '#009E73' },
      {
        kind: 'Polygon',
        name: 'BigPoly',
        x: 0,
        y: 0,
        w: 50_000,
        h: 45_000,
        color: '#CC79A7',
        points: [
          [100.5, 200.25],
          [50_000, 200.25],
          [25_000, 45_000.5],
        ],
        interop: { source: 'fiji', c: 2, z: 3, t: 4, position: 1 },
      },
      {
        kind: 'Freehand',
        name: 'Free1',
        x: 10,
        y: 10,
        w: 30,
        h: 30,
        points: [
          [10, 10],
          [40, 15],
          [35, 40],
          [12, 38],
        ],
      },
      {
        kind: 'Wand',
        name: 'Traced1',
        x: 20,
        y: 20,
        w: 10,
        h: 10,
        points: [
          [20, 20],
          [30, 20],
          [30, 30],
          [20, 30],
        ],
      },
      {
        kind: 'Polygon',
        name: 'RingWithHole',
        x: 0,
        y: 0,
        w: 40,
        h: 40,
        points: [
          [0, 0],
          [40, 0],
          [40, 40],
          [0, 40],
        ],
        subtractPoints: [
          [
            [10, 10],
            [30, 10],
            [30, 30],
            [10, 30],
          ],
        ],
      },
      { kind: 'Oval', name: 'PointMarker', x: 48_000, y: 41_000, w: 1, h: 1, points: [[48_000.5, 41_000.25]] },
    ]

    // Single ROI exports as .roi
    const singleExport = await exportRoisToFiji([studioRois[3]!])
    expect(singleExport.extension).toBe('.roi')
    expect(singleExport.count).toBe(1)
    const viaReadRoi = await readRoi(singleExport.bytes.slice().buffer, makeDataset(modes[1], 60_000, 60_000))
    expect(viaReadRoi).toHaveLength(1)
    expect(viaReadRoi[0]!.kind).toBe('Polygon')
    expect(viaReadRoi[0]!.name).toBe('BigPoly')
    expect(viaReadRoi[0]!.color).toBe('#CC79A7')
    expect(viaReadRoi[0]!.points).toEqual([
      [100.5, 200.25],
      [50_000, 200.25],
      [25_000, 45_000.5],
    ])
    expect(viaReadRoi[0]!.interop).toMatchObject({ source: 'fiji', c: 2, z: 3, t: 4 })

    // Multiple ROIs export as RoiSet.zip
    const zipExport = await exportRoisToFiji(studioRois)
    expect(zipExport.extension).toBe('.zip')
    expect(zipExport.count).toBe(studioRois.length)
    expect(await roiFileKind('RoiSet.zip', async () => zipExport.bytes)).toBe('fiji-zip')

    const imported = await importRoiFile(zipExport.bytes, 'fiji-zip', bigImage)
    expect(imported.skipped).toBe(0)
    expect(imported.rois).toHaveLength(studioRois.length)
    expect(imported.rois.map((r) => r.name)).toEqual(studioRois.map((r) => r.name))
    expect(imported.rois[6]!.subtractPoints).toHaveLength(1)
    expect(imported.rois[7]!.points).toEqual([[48_000.5, 41_000.25]])
  })

  it('distinguishes non-ROI zip files, skips out-of-bounds ROIs, and decodes PolyLine/Point via WASM', async () => {
    const fakeZip = new Uint8Array([0x50, 0x4b, 0x03, 0x04, 0, 0, 0, 0])
    expect(await roiFileKind('licor_archive.zip', async () => fakeZip)).toBeNull()
    expect(await roiFileKind('annotations.geojson', async () => new Uint8Array())).toBe('qupath')
    expect(await roiFileKind('single.roi', async () => new Uint8Array())).toBe('fiji-roi')

    const polyLineBytes = await encodeImageJRoiWasm({
      name: 'CurvedPath',
      roi_type: 'PolyLine',
      coordinates: [
        [2, 2],
        [10, 8],
        [22, 4],
      ],
    })
    const ds = makeDataset(modes[1], 32, 32)
    const parsedLine = await readRoiFile(polyLineBytes, 'fiji-roi', ds)
    expect(parsedLine.rois).toHaveLength(1)
    expect(parsedLine.rois[0]!.interop?.fijiType).toBe('PolyLine')

    // Zip with one in-bounds and one out-of-bounds ROI reports skipped count
    const mixedZip = await encodeImageJRoiZipWasm([
      { name: 'Inside', roi_type: 'Rect', left: 2, top: 2, right: 12, bottom: 12 },
      { name: 'Outside', roi_type: 'Rect', left: 500, top: 500, right: 520, bottom: 520 },
    ])
    const mixed = await importRoiFile(mixedZip, 'fiji-zip', { width: 64, height: 64 })
    expect(mixed.rois).toHaveLength(1)
    expect(mixed.rois[0]!.name).toBe('Inside')
    expect(mixed.skipped).toBe(1)
    expect(mixed.message).toContain('Skipped 1 outside the image')

    // Non-finite coordinate from JSON is rejected
    expect(() =>
      imageJRoiToStudio({
        name: 'Bad',
        roi_type: 'Polygon',
        version: 228,
        top: 0,
        left: 0,
        bottom: 10,
        right: 10,
        coordinates: [[NaN, 1]],
        bounds_f32: null,
        subpixel_resolution: true,
        draw_offset: false,
        stroke_width: 0,
        stroke_color: 0,
        fill_color: 0,
        subtype: 0,
        options: 0,
        position: 0,
        c_position: 0,
        z_position: 0,
        t_position: 0,
        shape_roi_path: null,
      }),
    ).toThrow(/not finite/)
  })
})

describe('studio.ts buildSessionRecipe canonical ordering', () => {
  it('emits blot.detectLanes before blot.quantifyBands and transpiles cleanly', () => {
    const d = makeDataset(modes[0])
    const s = initial(d)
    const recipe = buildSessionRecipe({ d, s, ch: 0, createdAt: '2026-12-29T00:00:00.000Z' })
    expect(() => RecipeV1Schema.parse(recipe)).not.toThrow()

    const ops = recipe.steps.map((step) => step.op)
    const detectIdx = ops.indexOf('blot.detectLanes')
    const quantifyIdx = ops.indexOf('blot.quantifyBands')
    expect(detectIdx).toBeGreaterThan(-1)
    expect(quantifyIdx).toBeGreaterThan(detectIdx)
    expect(recipe.steps[quantifyIdx]!.inputs).toContain('lanes')

    const py = transpileRecipeToPython(recipe)
    expect(py.code.indexOf('lanes = [')).toBeGreaterThan(-1)
    expect(py.code.indexOf('for _ln in lanes:')).toBeGreaterThan(py.code.indexOf('lanes = ['))
  })

  it('emits segment.threshold before quant.singleCellTable and transpiles cleanly', () => {
    const d = makeDataset(extraModes[1])
    const s = initial(d)
    const recipe = buildSessionRecipe({ d, s, ch: 0, createdAt: '2026-12-29T00:00:00.000Z' })
    expect(() => RecipeV1Schema.parse(recipe)).not.toThrow()

    const ops = recipe.steps.map((step) => step.op)
    const threshIdx = ops.indexOf('segment.threshold')
    const tableIdx = ops.indexOf('quant.singleCellTable')
    expect(threshIdx).toBeGreaterThan(-1)
    expect(tableIdx).toBeGreaterThan(threshIdx)
    expect(recipe.steps[tableIdx]!.inputs).toContain('segment')

    const py = transpileRecipeToPython(recipe)
    expect(py.code.indexOf('labels = measure.label(binary_mask)')).toBeGreaterThan(-1)
    expect(py.code.indexOf('regionprops_table(labels')).toBeGreaterThan(
      py.code.indexOf('labels = measure.label(binary_mask)'),
    )
  })
})
