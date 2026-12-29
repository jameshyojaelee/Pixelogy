import { runSmartTissueWandWasm } from '@pixelogy/data'
import { expect, it } from 'vitest'
import {
  combineRoisBoolean,
  hitRoi,
  magicWandRegion,
  measure,
  polygonBounds,
  roiMask,
  wandOutlineFromRuns,
} from './measure'
import type { Roi } from './model'

it.each<[string, string[]]>([
  ['solid', ['00000', '01110', '01110', '01110', '00000']],
  ['thin', ['11111']],
  ['ring', ['11111', '10001', '10001', '10001', '11111']],
  ['diagonal', ['100', '010', '001']],
  ['one', ['1']],
  ['two holes', ['11111', '10101', '11111']],
])('measures the pixels selected by the wand (%s)', (_, rows) => {
  const width = rows[0]!.length
  const expected = Array.from(rows.join(''), Number)
  const plane = Uint16Array.from(expected, bit => bit ? 7 : 999)
  const seed = expected.indexOf(1)
  const selection = magicWandRegion(plane, width, rows.length, seed % width, Math.floor(seed / width), 1)
  const wand: Roi = JSON.parse(JSON.stringify(selection))
  const count = expected.filter(Boolean).length
  expect(wand.name).toBe(`Wand (${count} px)`)
  expect(measure(plane, width, wand)).toMatchObject({ n: count, sum: 7 * count, mean: 7 })
  expect(Array.from(roiMask(wand, width, rows.length))).toEqual(expected)
  const second = Float32Array.from(expected, (_, i) => i + 0.25)
  const sum = expected.reduce((acc, bit, i) => acc + bit * second[i]!, 0)
  expect(measure(second, width, wand).sum).toBe(sum)
  for (const [i, bit] of expected.entries()) {
    expect(hitRoi(wand, i % width + 0.5, Math.floor(i / width) + 0.5, 0)).toBe(Boolean(bit))
  }
})

it('excludes a disconnected island of the same intensity', () => {
  const plane = Uint16Array.of(7, 7, 999, 7, 7)
  const wand = magicWandRegion(plane, 5, 1, 4, 0, 1)!
  expect(Array.from(roiMask(wand, 5, 1))).toEqual([0, 0, 0, 1, 1])
})

it('keeps sloped edges in existing or edited wands', () => {
  const roi: Roi = { kind: 'Wand', x: 0, y: 0, w: 3, h: 2, points: [[0, 0], [3, 0], [0, 2]] }
  expect(Array.from(roiMask(roi, 3, 2))).toEqual([1, 1, 0, 1, 0, 0])
  expect(measure(Uint16Array.of(1, 2, 3, 4, 5, 6), 3, roi).sum).toBe(7)
})

it('does not measure a hole after a wand corner collapses the outer ring', () => {
  const plane = Uint16Array.from('1111110001100011000111111', bit => bit === '1' ? 7 : 999)
  const wand = magicWandRegion(plane, 5, 5, 0, 0, 1)!
  const points = wand.points!.map(([x, y]): [number, number] => x === 5 && y === 5 ? [0, 0] : [x, y])
  const edited = { ...wand, ...polygonBounds(points, 5, 5), points }
  expect(hitRoi(edited, 2.5, 2.5, 0)).toBe(false)
  expect(roiMask(edited, 5, 5)).toEqual(new Uint8Array(25))
  expect(measure(plane, 5, edited)).toMatchObject({ n: 0, sum: 0 })
})

it('preserves the original hole and removes just one border pixel after subtraction', () => {
  const plane = Uint16Array.from('1111110001100011000111111', bit => bit === '1' ? 7 : 999)
  const wand = magicWandRegion(plane, 5, 5, 0, 0, 1)!
  const cut: Roi = { kind: 'Rectangle', x: 2, y: 0, w: 1, h: 1 }
  const polygon = combineRoisBoolean(wand, cut, 'subtract', 5, 5)
  expect(polygon.kind).toBe('Polygon')
  expect(roiMask(polygon, 5, 5)).toEqual(Uint8Array.from('1101110001100011000111111', Number))
  expect(measure(plane, 5, polygon)).toMatchObject({ n: 15, sum: 105, mean: 7 })
})

it.each(['Polygon', 'Freehand', 'Wand'] as const)('matches hits for overlapping sloped holes in a %s', kind => {
  const roi: Roi = {
    kind, x: 0, y: 0, w: 6, h: 5, points: [[0, 0], [6, 0], [6, 5], [0, 5]],
    subtractPoints: [[[0.5, 1], [5.5, 1], [3, 5]], [[1, 2], [7, 2], [2, 6]]],
  }
  const expected = Uint8Array.from({ length: 30 }, (_, i) =>
    Number(hitRoi(roi, i % 6 + 0.5, Math.floor(i / 6) + 0.5, 0)),
  )
  expect(roiMask(roi, 6, 5)).toEqual(expected)
  const count = expected.reduce((a, b) => a + b, 0)
  expect(measure(Uint16Array.from(expected), 6, roi)).toMatchObject({ n: count, sum: count })
})

it('accepts exactly 400,000 selected pixels and refuses a partial fill one pixel over', () => {
  const plane = new Uint16Array(1000 * 401).fill(999)
  plane.fill(7, 0, 400_000)
  const wand = magicWandRegion(plane, 1000, 401, 0, 0, 1)!
  expect(measure(plane, 1000, wand)).toMatchObject({ n: 400_000, sum: 2_800_000 })
  plane[400_000] = 7
  expect(magicWandRegion(plane, 1000, 401, 0, 0, 1)).toBeNull()
})

it('subtracts every covered pixel when the cut contains an existing wand hole', () => {
  const plane = new Uint16Array(12 * 12).fill(7)
  plane[5 * 12 + 5] = 999
  const wand = magicWandRegion(plane, 12, 12, 0, 0, 1)!
  const cut: Roi = { kind: 'Rectangle', x: 4, y: 4, w: 3, h: 3 }
  const result = combineRoisBoolean(wand, cut, 'subtract', 12, 12)
  const expected = Uint8Array.from(plane, (_, i) => {
    const x = i % 12, y = Math.floor(i / 12)
    return x >= 4 && x < 7 && y >= 4 && y < 7 ? 0 : 1
  })
  expect(measure(plane, 12, wand).n).toBe(143)
  expect(measure(plane, 12, result)).toMatchObject({ n: 135, sum: 945 })
  expect(roiMask(result, 12, 12)).toEqual(expected)
  expect(hitRoi(result, 5.5, 5.5, 0)).toBe(false)
})

it.each<[string, (x: number, y: number) => boolean, [number, number]]>([
  ['band', (x, y) => x >= 20 && x < 60 && y >= 30 && y < 38, [40, 34]],
  ['disk', (x, y) => (x - 40) ** 2 + (y - 40) ** 2 <= 400, [40, 40]],
  ['background', (x, y) => (x - 40) ** 2 + (y - 40) ** 2 > 400, [2, 2]],
])('measures the pixels selected by the WASM tissue wand (%s)', async (_, bright, seed) => {
  const w = 96, h = 72
  const plane = Uint16Array.from({ length: w * h }, (_, i) => bright(i % w, Math.floor(i / w)) ? 20000 : 2000)
  const res = await runSmartTissueWandWasm([plane], w, h, [seed], { tolerance: 1.81, edge_weight: 0.65, fill_holes: true })
  const expected = new Uint8Array(w * h)
  for (let r = 0; r < res.mask_rle.length; r += 2) {
    expected.fill(1, res.mask_rle[r]!, res.mask_rle[r]! + res.mask_rle[r + 1]!)
  }
  const roi: Roi = {
    kind: 'Polygon', x: res.bbox_x, y: res.bbox_y, w: res.bbox_w, h: res.bbox_h,
    ...wandOutlineFromRuns(res.mask_rle, w, h),
  }
  expect(measure(plane, w, roi).n).toBe(res.area_px)
  expect(roiMask(roi, w, h)).toEqual(expected)
})

it('keeps what lies in the holes of a wand when that wand is subtracted', () => {
  const plane = new Uint16Array(144).fill(7)
  for (const i of [2 * 12 + 3, 5 * 12 + 5, 5 * 12 + 6, 6 * 12 + 6, 9 * 12 + 9]) plane[i] = 999
  const wand = magicWandRegion(plane, 12, 12, 0, 0, 1)!
  const frame: Roi = { kind: 'Rectangle', x: 0, y: 0, w: 12, h: 12 }
  const result = combineRoisBoolean(frame, wand, 'subtract', 12, 12)
  expect(roiMask(result, 12, 12)).toEqual(Uint8Array.from(plane, value => value === 999 ? 1 : 0))
  expect(measure(plane, 12, result)).toMatchObject({ n: 5, sum: 5 * 999 })
  for (let i = 0; i < 144; i++) {
    expect(hitRoi(result, i % 12 + 0.5, Math.floor(i / 12) + 0.5, 0)).toBe(plane[i] === 999)
  }
})
