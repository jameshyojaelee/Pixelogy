import {
  decodeImageJRoiWasm,
  decodeImageJRoiZipWasm,
  encodeImageJRoiWasm,
  encodeImageJRoiZipWasm,
  sniffFormatWasm,
  type ImageJRoi,
  type ImageJRoiType,
} from '@pixelogy/data'
import { isPolygonRoi, pointInPolygon, roiMask } from './measure'
import { clamp, type Roi } from './model'

/** Source fields that Studio does not edit but writes back on export. */
export type RoiInteropMeta = {
  source: 'qupath' | 'fiji'
  id?: string
  objectType?: string
  classification?: string
  /** The QuPath object had no name, so Studio shows its class instead. */
  unnamed?: boolean
  fijiType?: ImageJRoiType
  strokeWidth?: number
  /** One-based stack positions, as in ImageJ. */
  position?: number
  c?: number
  z?: number
  t?: number
}
export type InteropRoi = Roi & { interop?: RoiInteropMeta }

type Point = [number, number]
type Region = { points: Point[]; holes: Point[][] }

export const MAX_ROI_FILE_BYTES = 64 * 1024 * 1024
export const MAX_IMPORT_ROIS = 20_000
export const MAX_IMPORT_VERTICES = 2_000_000
const MAX_COMPOSITE_RINGS = 20_000
const MAX_MASK_PIXELS = 64_000_000
const OVAL_VERTICES = 64

// ---------------------------------------------------------------------------
// Studio geometry
// ---------------------------------------------------------------------------

function box(points: readonly Point[]) {
  let x0 = Infinity,
    y0 = Infinity,
    x1 = -Infinity,
    y1 = -Infinity
  for (const [x, y] of points) {
    x0 = Math.min(x0, x)
    y0 = Math.min(y0, y)
    x1 = Math.max(x1, x)
    y1 = Math.max(y1, y)
  }
  const x = Math.floor(x0),
    y = Math.floor(y0)
  return { x, y, w: Math.max(1, Math.ceil(x1) - x), h: Math.max(1, Math.ceil(y1) - y) }
}

function polygonRoi(points: Point[], holes: Point[][] = [], kind: Roi['kind'] = 'Polygon'): Roi {
  return { kind, ...box(points), points, ...(holes.length ? { subtractPoints: holes } : {}) }
}

// Studio lines sample whole pixels. Exact ends stay in `points` for export.
function lineRoi([x1, y1]: Point, [x2, y2]: Point): Roi {
  const x = Math.round(x1),
    y = Math.round(y1)
  const whole = [x1, y1, x2, y2].every(Number.isInteger)
  return {
    kind: 'Line',
    x,
    y,
    w: Math.round(x2) - x,
    h: Math.round(y2) - y,
    ...(whole ? {} : { points: [[x1, y1], [x2, y2]] }),
  }
}

function lineEnds(r: Roi): [Point, Point] {
  const [a, b] = r.points ?? []
  if (
    r.points?.length === 2 &&
    Math.round(a![0]) === r.x &&
    Math.round(a![1]) === r.y &&
    Math.round(b![0]) === r.x + r.w &&
    Math.round(b![1]) === r.y + r.h
  )
    return [a!, b!]
  return [[r.x, r.y], [r.x + r.w, r.y + r.h]]
}

// Studio has no open path. Walking out and back draws the same line and encloses
// no pixels, so an open path never gains a false area measurement.
function openPathRoi(path: Point[]): Roi {
  if (path.length === 2) return lineRoi(path[0]!, path[1]!)
  return polygonRoi([...path, ...path.slice(1, -1).reverse()])
}

function openPath(r: Roi): Point[] | null {
  const p = r.points
  if (!p || !isPolygonRoi(r) || r.subtractPoints?.length || p.length < 4 || p.length % 2) return null
  const half = p.length / 2
  for (let i = 1; i < half; i++) {
    const a = p[i]!,
      b = p[p.length - i]!
    if (a[0] !== b[0] || a[1] !== b[1]) return null
  }
  return p.slice(0, half + 1)
}

// A point is a 1 px oval over the pixel that contains it, with its exact position in `points`.
function pointRoi([x, y]: Point): Roi {
  return { kind: 'Oval', x: Math.floor(x), y: Math.floor(y), w: 1, h: 1, points: [[x, y]] }
}

function markerPoint(r: Roi): Point | null {
  if (r.kind !== 'Oval' || r.w !== 1 || r.h !== 1 || r.points?.length !== 1) return null
  const [x, y] = r.points[0]!
  return Math.floor(x) === r.x && Math.floor(y) === r.y ? [x, y] : [r.x + 0.5, r.y + 0.5]
}

function signedArea(ring: readonly Point[]) {
  let sum = 0
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++)
    sum += ring[j]![0] * ring[i]![1] - ring[i]![0] * ring[j]![1]
  return sum / 2
}

function interiorPoint(ring: readonly Point[]): Point | null {
  const ys = [...new Set(ring.map((p) => p[1]))].sort((a, b) => a - b)
  let y = NaN,
    tallest = 0
  for (let i = 1; i < ys.length; i++) {
    if (ys[i]! - ys[i - 1]! > tallest) {
      tallest = ys[i]! - ys[i - 1]!
      y = (ys[i]! + ys[i - 1]!) / 2
    }
  }
  const xs: number[] = []
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const [xi, yi] = ring[i]!,
      [xj, yj] = ring[j]!
    if (yi > y !== yj > y) xs.push(xi + ((xj - xi) * (y - yi)) / (yj - yi))
  }
  xs.sort((a, b) => a - b)
  let best: Point | null = null,
    widest = 0
  for (let i = 0; i + 1 < xs.length; i += 2) {
    if (xs[i + 1]! - xs[i]! > widest) {
      widest = xs[i + 1]! - xs[i]!
      best = [(xs[i]! + xs[i + 1]!) / 2, y]
    }
  }
  return best
}

// Even-odd nesting of rings that do not cross: outlines, their holes, islands in holes.
function groupRings(rings: Point[][]): Region[] {
  if (rings.length > MAX_COMPOSITE_RINGS) throw Error('This composite region has too many parts.')
  const placed: { ring: Point[]; b: ReturnType<typeof box>; region?: Region }[] = []
  const regions: Region[] = []
  const sorted = rings
    .map((ring) => ({ ring, area: Math.abs(signedArea(ring)) }))
    .filter(({ area }) => area > 0)
    .sort((a, b) => b.area - a.area)
  for (const { ring } of sorted) {
    const at = interiorPoint(ring)
    if (!at) continue
    const [x, y] = at
    const around = placed.filter(
      ({ ring: outer, b }) =>
        x > b.x && x < b.x + b.w && y > b.y && y < b.y + b.h && pointInPolygon(x, y, outer),
    )
    const parent = around.at(-1)?.region
    if (around.length % 2 && parent) {
      parent.holes.push(ring)
      placed.push({ ring, b: box(ring) })
    } else {
      const region: Region = { points: ring, holes: [] }
      regions.push(region)
      placed.push({ ring, b: box(ring), region })
    }
  }
  return regions
}

// Exact pixel-edge rings of a mask. Pixels that touch only at a corner stay separate.
function maskRings(mask: Uint8Array, w: number, h: number, x0: number, y0: number): Point[][] {
  const at = (x: number, y: number) => x >= 0 && y >= 0 && x < w && y < h && mask[y * w + x] === 1
  const dx = [1, 0, -1, 0],
    dy = [0, 1, 0, -1]
  const stride = w + 1
  const edges = new Uint8Array(stride * (h + 1)) // outgoing edge directions per corner
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      if (!at(x, y)) continue
      if (!at(x, y - 1)) edges[y * stride + x]! |= 1
      if (!at(x + 1, y)) edges[y * stride + x + 1]! |= 2
      if (!at(x, y + 1)) edges[(y + 1) * stride + x + 1]! |= 4
      if (!at(x - 1, y)) edges[(y + 1) * stride + x]! |= 8
    }
  const rings: Point[][] = []
  for (let start = 0; start < edges.length; start++) {
    // The first corner reached in scan order always has an east-going edge or, for a hole, a south one.
    while (edges[start]) {
      let dir = [0, 1, 2, 3].find((d) => edges[start]! & (1 << d))!
      const first = dir
      let i = start
      const ring: Point[] = []
      do {
        edges[i]! &= ~(1 << dir)
        i += dx[dir]! + dy[dir]! * stride
        if (i === start) break
        const next = [(dir + 1) % 4, dir, (dir + 3) % 4].find((d) => edges[i]! & (1 << d))!
        if (next !== dir) ring.push([x0 + (i % stride), y0 + Math.floor(i / stride)])
        dir = next
      } while (true)
      if (dir !== first) ring.push([x0 + (start % stride), y0 + Math.floor(start / stride)])
      rings.push(ring)
    }
  }
  return rings
}

function retracesAnEdge(ring: readonly Point[]) {
  const seen = new Set<string>()
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    if (seen.has(`${ring[i]},${ring[j]}`)) return true
    seen.add(`${ring[j]},${ring[i]}`)
  }
  return false
}

/**
 * Polygon parts that other tools read the same way as Studio. Studio subtracts each hole on
 * its own, so holes may overlap, leave the outline, or be joined by a bridge. QuPath and Fiji
 * would fill those pixels again. Such regions are redrawn from their exact pixel mask.
 */
function regionsOf(r: Roi): Region[] {
  const points = r.points!
  const holes = (r.subtractPoints ?? []).filter((hole) => hole.length >= 3)
  const plain = [{ points, holes }]
  if (!holes.length) return plain
  const b = box(points)
  // Studio cannot open an image this large, so its holes were not edited here.
  if (b.w * b.h > MAX_MASK_PIXELS) return plain
  const shift = (ring: Point[], x: number, y: number) => ring.map(([px, py]): Point => [px - x, py - y])
  const free = roiMask({ kind: 'Polygon', x: 0, y: 0, w: b.w, h: b.h, points: shift(points, b.x, b.y) }, b.w, b.h)
  let nested = !holes.some(retracesAnEdge)
  for (const hole of holes) {
    const hb = box(hole)
    const x0 = Math.max(b.x, hb.x),
      y0 = Math.max(b.y, hb.y)
    const w = Math.min(b.x + b.w, hb.x + hb.w) - x0,
      h = Math.min(b.y + b.h, hb.y + hb.h) - y0
    if (hb.x < b.x || hb.y < b.y || hb.x + hb.w > b.x + b.w || hb.y + hb.h > b.y + b.h) nested = false
    if (w <= 0 || h <= 0) continue
    const cut = roiMask({ kind: 'Polygon', x: 0, y: 0, w, h, points: shift(hole, x0, y0) }, w, h)
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++) {
        if (!cut[y * w + x]) continue
        const i = (y0 - b.y + y) * b.w + (x0 - b.x + x)
        if (!free[i]) nested = false
        free[i] = 0
      }
  }
  return nested ? plain : groupRings(maskRings(free, b.w, b.h, b.x, b.y))
}

function ovalPoints(r: Roi): Point[] {
  return Array.from({ length: OVAL_VERTICES }, (_, i): Point => {
    const a = (i / OVAL_VERTICES) * 2 * Math.PI
    return [r.x + (r.w / 2) * (1 + Math.cos(a)), r.y + (r.h / 2) * (1 + Math.sin(a))]
  })
}

function rectPoints({ x, y, w, h }: Roi): Point[] {
  return [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]
}

const title = (r: Roi, i: number) => r.name || `${r.kind} ${i + 1}`

// ---------------------------------------------------------------------------
// QuPath GeoJSON
// ---------------------------------------------------------------------------

const DEFAULT_CLASS_COLOR: [number, number, number] = [255, 189, 68]
type Json = Record<string, unknown>
const isObject = (v: unknown): v is Json => typeof v === 'object' && v !== null && !Array.isArray(v)

function bad(reason: string): never {
  throw Error('Invalid GeoJSON: ' + reason)
}

function rgbToHex(value: unknown): string | undefined {
  if (!Array.isArray(value) || value.length < 3) return undefined
  const rgb = value.slice(0, 3) as unknown[]
  if (!rgb.every((v) => typeof v === 'number' && Number.isInteger(v) && v >= 0 && v <= 255)) return undefined
  return '#' + (rgb as number[]).map((v) => v.toString(16).padStart(2, '0')).join('').toUpperCase()
}

function hexToRgb(hex: string | undefined): [number, number, number] | null {
  const match = /^#([0-9a-f]{6})$/i.exec(hex ?? '')
  if (!match) return null
  const n = parseInt(match[1]!, 16)
  return [n >> 16, (n >> 8) & 255, n & 255]
}

const text = (v: unknown) => (typeof v === 'string' && v.trim() ? v.trim().slice(0, 256) : undefined)

function qupathMeta(feature: Json | undefined, geometry: Json) {
  const props = isObject(feature?.properties) ? feature.properties : {}
  const cls = isObject(props.classification) ? props.classification : {}
  const classification =
    text(cls.name) ??
    text(Array.isArray(cls.names) ? cls.names.filter((n) => typeof n === 'string').join(': ') : undefined)
  // QuPath before 0.4 stored a packed integer.
  const packed = typeof cls.colorRGB === 'number' ? cls.colorRGB : undefined
  const color =
    rgbToHex(cls.color) ??
    (packed !== undefined ? rgbToHex([(packed >> 16) & 255, (packed >> 8) & 255, packed & 255]) : undefined) ??
    rgbToHex(props.color)
  const name = text(props.name)
  const plane = isObject(geometry.plane) ? geometry.plane : {}
  // QuPath counts planes from 0 and writes c = -1 for "all channels".
  const index = (v: unknown) => (typeof v === 'number' && Number.isInteger(v) && v >= 0 ? v + 1 : undefined)
  const interop: RoiInteropMeta = { source: 'qupath' }
  const id = text(feature?.id) ?? (typeof feature?.id === 'number' ? String(feature.id) : undefined)
  const objectType = text(props.objectType) ?? text(props.object_type)
  const [c, z, t] = [index(plane.c), index(plane.z), index(plane.t)]
  if (id) interop.id = id
  if (objectType) interop.objectType = objectType
  if (classification) interop.classification = classification
  if (!name) interop.unnamed = true
  if (c) interop.c = c
  if (z) interop.z = z
  if (t) interop.t = t
  const label = name ?? classification
  return { ...(label ? { name: label } : {}), ...(color ? { color } : {}), interop }
}

/** Read QuPath GeoJSON (a FeatureCollection, Feature, bare geometry, or legacy feature array). */
export function parseQuPathGeoJson(source: string): InteropRoi[] {
  if (source.length > MAX_ROI_FILE_BYTES) bad('the file is larger than 64 MB.')
  let root: unknown
  try {
    root = JSON.parse(source.replace(/^\uFEFF/, ''))
  } catch {
    bad('the file is not valid JSON.')
  }
  const rois: InteropRoi[] = []
  let vertices = 0

  function position(v: unknown): Point {
    if (!Array.isArray(v) || v.length < 2 || !Number.isFinite(v[0]) || !Number.isFinite(v[1]))
      bad('every position needs finite x and y numbers.')
    if (++vertices > MAX_IMPORT_VERTICES) bad(`more than ${MAX_IMPORT_VERTICES.toLocaleString('en')} vertices.`)
    return [v[0] as number, v[1] as number]
  }
  function list(v: unknown, min: number, what: string): unknown[] {
    if (!Array.isArray(v) || v.length < min) bad(`${what} needs at least ${min} item${min === 1 ? '' : 's'}.`)
    return v
  }
  function ring(v: unknown): Point[] {
    const points = list(v, 4, 'a polygon ring').map(position)
    const last = points.pop()!
    if (last[0] !== points[0]![0] || last[1] !== points[0]![1]) bad('a polygon ring is not closed.')
    if (new Set(points.map(String)).size < 3) bad('a polygon ring needs three different vertices.')
    return points
  }
  function polygon(v: unknown): Roi {
    const [outer, ...holes] = list(v, 1, 'a polygon').map(ring)
    return polygonRoi(outer!, holes)
  }
  function shapes(g: Json, depth: number): Roi[] {
    switch (g.type) {
      case 'Polygon':
        return [polygon(g.coordinates)]
      case 'MultiPolygon':
        return list(g.coordinates, 1, 'a MultiPolygon').map(polygon)
      case 'LineString':
        return [openPathRoi(list(g.coordinates, 2, 'a LineString').map(position))]
      case 'MultiLineString':
        return list(g.coordinates, 1, 'a MultiLineString').map((line) =>
          openPathRoi(list(line, 2, 'a LineString').map(position)),
        )
      case 'Point':
        return [pointRoi(position(g.coordinates))]
      case 'MultiPoint':
        return list(g.coordinates, 1, 'a MultiPoint').map((p) => pointRoi(position(p)))
      case 'GeometryCollection':
        if (depth > 4) bad('geometry collections are nested too deeply.')
        return list(g.geometries, 1, 'a GeometryCollection').flatMap((child) =>
          isObject(child) ? shapes(child, depth + 1) : bad('a geometry is not an object.'),
        )
      default:
        return bad(`unsupported geometry type "${String(g.type).slice(0, 40)}".`)
    }
  }
  function add(geometry: unknown, feature?: Json) {
    if (!isObject(geometry)) bad('a feature has no geometry.')
    const { interop, ...label } = qupathMeta(feature, geometry)
    shapes(geometry, 0).forEach((shape, i) => {
      if (rois.length >= MAX_IMPORT_ROIS) bad(`more than ${MAX_IMPORT_ROIS.toLocaleString('en')} regions.`)
      // Only one part can keep the object ID.
      const { id, ...rest } = interop
      rois.push({ ...shape, ...label, interop: id && !i ? { ...rest, id } : rest })
    })
  }
  function addFeature(v: unknown) {
    if (!isObject(v) || v.type !== 'Feature') bad('a collection item is not a Feature.')
    add(v.geometry, v)
  }

  if (Array.isArray(root)) root.forEach(addFeature)
  else if (!isObject(root)) bad('the top level must be an object.')
  else if (root.type === 'FeatureCollection') {
    if (!Array.isArray(root.features)) bad('the FeatureCollection has no features list.')
    root.features.forEach(addFeature)
  } else if (root.type === 'Feature') addFeature(root)
  else add(root)
  if (!rois.length) bad('it contains no regions.')
  return rois
}

export type QuPathFeature = {
  type: 'Feature'
  id: string
  geometry: { type: string; coordinates: unknown; plane?: { c: number; z: number; t: number } }
  properties: {
    objectType: string
    name?: string
    classification?: { name: string; color: [number, number, number] }
  }
}
export type QuPathFeatureCollection = { type: 'FeatureCollection'; features: QuPathFeature[] }

function uuid(): string {
  // randomUUID exists only on HTTPS and localhost.
  if (crypto.randomUUID) return crypto.randomUUID()
  const b = crypto.getRandomValues(new Uint8Array(16))
  b[6] = (b[6]! & 15) | 64
  b[8] = (b[8]! & 63) | 128
  const hex = Array.from(b, (v) => v.toString(16).padStart(2, '0')).join('')
  return hex.replace(/^(.{8})(.{4})(.{4})(.{4})(.{12})$/, '$1-$2-$3-$4-$5')
}

function geoJsonGeometry(r: Roi): QuPathFeature['geometry'] {
  const closed = (ring: Point[]) => [...ring, ring[0]!]
  const marker = markerPoint(r)
  if (marker) return { type: 'Point', coordinates: marker }
  if (r.kind === 'Line') return { type: 'LineString', coordinates: lineEnds(r) }
  const path = openPath(r)
  if (path) return { type: 'LineString', coordinates: path }
  if (!isPolygonRoi(r))
    return { type: 'Polygon', coordinates: [closed(r.kind === 'Oval' ? ovalPoints(r) : rectPoints(r))] }
  const parts = regionsOf(r).map(({ points, holes }) => [points, ...holes].map(closed))
  return parts.length === 1
    ? { type: 'Polygon', coordinates: parts[0] }
    : { type: 'MultiPolygon', coordinates: parts }
}

const hasPixels = (geometry: QuPathFeature['geometry']) =>
  geometry.type !== 'MultiPolygon' || (geometry.coordinates as unknown[]).length > 0

/** Write Studio regions as a QuPath FeatureCollection in source pixel coordinates. */
export function exportRoisToQuPathGeoJson(rois: readonly InteropRoi[]): QuPathFeatureCollection {
  const used = new Set<string>()
  const features = rois.flatMap((r, i): QuPathFeature[] => {
    const geometry = geoJsonGeometry(r)
    if (!hasPixels(geometry)) return []
    const meta = r.interop
    if (meta && (meta.c || meta.z || meta.t))
      geometry.plane = { c: (meta.c || 0) - 1, z: Math.max(0, (meta.z || 0) - 1), t: Math.max(0, (meta.t || 0) - 1) }
    const id = meta?.source === 'qupath' && meta.id && !used.has(meta.id) ? meta.id : uuid()
    used.add(id)
    const unnamed = meta?.unnamed && (r.name ?? undefined) === meta.classification
    // An object that QuPath left unclassified stays unclassified.
    const classification = meta?.classification ?? (meta?.source === 'qupath' ? undefined : title(r, i))
    return [
      {
        type: 'Feature',
        id,
        geometry,
        properties: {
          objectType: meta?.objectType ?? 'annotation',
          ...(unnamed ? {} : { name: title(r, i) }),
          ...(classification
            ? { classification: { name: classification, color: hexToRgb(r.color) ?? DEFAULT_CLASS_COLOR } }
            : {}),
        },
      },
    ]
  })
  return { type: 'FeatureCollection', features }
}

// ---------------------------------------------------------------------------
// ImageJ / Fiji
// ---------------------------------------------------------------------------

const OPEN_TYPES: ImageJRoiType[] = ['PolyLine', 'FreeLine', 'Angle']

// `shape_roi_path` holds java.awt.geom.PathIterator segments in absolute pixels.
function compositeShapes(path: readonly number[]): Roi[] {
  const rings: Point[][] = []
  const open: Roi[] = []
  let current: Point[] = []
  function finish(closed: boolean) {
    const a = current[0],
      b = current.at(-1)
    const loops = a && b && current.length > 2 && a[0] === b[0] && a[1] === b[1]
    if (loops) current.pop()
    if (current.length >= 3 && (closed || loops)) rings.push(current)
    else if (current.length >= 2) open.push(openPathRoi(current))
    current = []
  }
  for (let i = 0; i < path.length; ) {
    const type = path[i++]!
    const size = [2, 2, 4, 6, 0][type]
    if (size === undefined || i + size > path.length) throw Error('Invalid ImageJ ROI: malformed composite path.')
    const c = path.slice(i, i + size)
    i += size
    if (type === 0) {
      finish(false)
      current = [[c[0]!, c[1]!]]
    } else if (type === 4) finish(true)
    else {
      const from = current.at(-1)
      if (!from) throw Error('Invalid ImageJ ROI: malformed composite path.')
      if (type === 1) current.push([c[0]!, c[1]!])
      else {
        const curve: Point[] = [from]
        for (let k = 0; k < c.length; k += 2) curve.push([c[k]!, c[k + 1]!])
        let length = 0
        for (let k = 1; k < curve.length; k++)
          length += Math.hypot(curve[k]![0] - curve[k - 1]![0], curve[k]![1] - curve[k - 1]![1])
        const steps = clamp(Math.ceil(1.5 * Math.sqrt(length)), 8, 128)
        for (let s = 1; s <= steps; s++) {
          const u = s / steps
          let level = curve
          while (level.length > 1)
            level = level
              .slice(1)
              .map(([x, y], k): Point => [
                level[k]![0] + (x - level[k]![0]) * u,
                level[k]![1] + (y - level[k]![1]) * u,
              ])
          current.push(level[0]!)
        }
      }
    }
  }
  finish(false)
  return [...groupRings(rings).map(({ points, holes }) => polygonRoi(points, holes)), ...open]
}

/** Studio regions for one ImageJ ROI. Multi-point and composite selections can give several. */
export function imageJRoiToStudio(ij: ImageJRoi): InteropRoi[] {
  const points = ij.coordinates
  const numbers = [...points.flat(), ...(ij.bounds_f32 ?? []), ...(ij.shape_roi_path ?? [])]
  // JSON carries a non-finite float as null.
  if (!numbers.every((v) => Number.isFinite(v))) throw Error('Invalid ImageJ ROI: a coordinate is not finite.')
  let shapes: Roi[] = []
  if (ij.shape_roi_path?.length) shapes = compositeShapes(ij.shape_roi_path)
  else if (ij.roi_type === 'Rect' || ij.roi_type === 'Oval') {
    const [x, y, w, h] = ij.bounds_f32 ?? [ij.left, ij.top, ij.right - ij.left, ij.bottom - ij.top]
    if (w > 0 && h > 0) shapes = [{ kind: ij.roi_type === 'Oval' ? 'Oval' : 'Rectangle', x, y, w, h }]
  } else if (ij.roi_type === 'Point') shapes = points.map(pointRoi)
  else if (ij.roi_type === 'Line' || OPEN_TYPES.includes(ij.roi_type)) {
    if (points.length >= 2) shapes = [openPathRoi(points)]
  } else if (points.length >= 3)
    shapes = [
      polygonRoi(points, [], ij.roi_type === 'Freehand' ? 'Freehand' : ij.roi_type === 'Traced' ? 'Wand' : 'Polygon'),
    ]
  const interop: RoiInteropMeta = {
    source: 'fiji',
    ...(OPEN_TYPES.includes(ij.roi_type) ? { fijiType: ij.roi_type } : {}),
    ...(ij.stroke_width > 0 && ij.roi_type !== 'Point' ? { strokeWidth: ij.stroke_width } : {}),
    ...(ij.position > 0 ? { position: ij.position } : {}),
    ...(ij.c_position > 0 ? { c: ij.c_position } : {}),
    ...(ij.z_position > 0 ? { z: ij.z_position } : {}),
    ...(ij.t_position > 0 ? { t: ij.t_position } : {}),
  }
  const color = ij.stroke_color
    ? '#' + (ij.stroke_color & 0xffffff).toString(16).padStart(6, '0').toUpperCase()
    : undefined
  return shapes.map((shape) => ({
    ...shape,
    ...(ij.name ? { name: ij.name } : {}),
    ...(color ? { color } : {}),
    interop: { ...interop },
  }))
}

function compositePath(regions: Region[]): number[] {
  const out: number[] = []
  for (const { points, holes } of regions)
    for (const ring of [points, ...holes]) {
      ring.forEach(([x, y], i) => out.push(i ? 1 : 0, x, y))
      out.push(4)
    }
  return out
}

/** ImageJ form of one Studio region, or null when nothing is left of it. */
export function studioRoiToImageJ(r: InteropRoi, index = 0): Partial<ImageJRoi> | null {
  const meta = r.interop
  const rgb = hexToRgb(r.color)
  const common: Partial<ImageJRoi> = {
    name: title(r, index),
    stroke_color: rgb ? (0xff000000 | (rgb[0] << 16) | (rgb[1] << 8) | rgb[2]) >>> 0 : 0,
    stroke_width: meta?.strokeWidth ?? 0,
    position: meta?.position ?? 0,
    c_position: meta?.c ?? 0,
    z_position: meta?.z ?? 0,
    t_position: meta?.t ?? 0,
  }
  const marker = markerPoint(r)
  if (marker) return { ...common, roi_type: 'Point', coordinates: [marker] }
  if (r.kind === 'Line') return { ...common, roi_type: 'Line', coordinates: lineEnds(r) }
  const path = openPath(r)
  if (path) return { ...common, roi_type: meta?.fijiType ?? 'PolyLine', coordinates: path }
  if (!isPolygonRoi(r)) {
    const roi_type = r.kind === 'Oval' ? 'Oval' : 'Rect'
    const { x, y, w, h } = r
    return [x, y, w, h].every(Number.isInteger)
      ? { ...common, roi_type, left: x, top: y, right: x + w, bottom: y + h }
      : { ...common, roi_type, bounds_f32: [x, y, w, h] }
  }
  const regions = regionsOf(r)
  if (!regions.length) return null
  if (regions.length === 1 && !regions[0]!.holes.length)
    return {
      ...common,
      roi_type: r.kind === 'Freehand' ? 'Freehand' : r.kind === 'Wand' ? 'Traced' : 'Polygon',
      coordinates: regions[0]!.points,
    }
  const { x, y, w, h } = box(regions.flatMap((region) => region.points))
  return {
    ...common,
    roi_type: 'Rect',
    left: x,
    top: y,
    right: x + w,
    bottom: y + h,
    shape_roi_path: compositePath(regions),
  }
}

/** One region gives a `.roi` file. Several give a `RoiSet.zip`. */
export async function exportRoisToFiji(
  rois: readonly InteropRoi[],
): Promise<{ bytes: Uint8Array; extension: '.roi' | '.zip'; count: number }> {
  const encoded = rois.map(studioRoiToImageJ).filter((r) => r !== null)
  if (!encoded.length) throw Error('There are no regions to export.')
  return encoded.length === 1
    ? { bytes: await encodeImageJRoiWasm(encoded[0]!), extension: '.roi', count: 1 }
    : { bytes: await encodeImageJRoiZipWasm(encoded), extension: '.zip', count: encoded.length }
}

// ---------------------------------------------------------------------------
// Files
// ---------------------------------------------------------------------------

export type RoiFileKind = 'fiji-roi' | 'fiji-zip' | 'qupath'

/** Region format of a file, or null for an image. A `.zip` is a ROI set only if it holds `.roi` files. */
export async function roiFileKind(
  name: string,
  readBytes: () => Promise<Uint8Array>,
): Promise<RoiFileKind | null> {
  if (/\.geojson$/i.test(name)) return 'qupath'
  if (/\.roi$/i.test(name)) return 'fiji-roi'
  if (!/\.zip$/i.test(name)) return null
  const { format } = await sniffFormatWasm(await readBytes(), name)
  return format === 'image_j_roi_zip' ? 'fiji-zip' : null
}

function onImage(r: Roi, width: number, height: number) {
  if (r.kind === 'Line')
    return [r.x, r.x + r.w].every((x) => x >= 0 && x <= width) && [r.y, r.y + r.h].every((y) => y >= 0 && y <= height)
  return r.x < width && r.y < height && r.x + r.w > 0 && r.y + r.h > 0
}

/** Decode a region file and keep the regions that fall on a `width` x `height` image. */
export async function importRoiFile(
  bytes: Uint8Array,
  kind: RoiFileKind,
  image: { width: number; height: number },
): Promise<{ rois: InteropRoi[]; skipped: number; message: string }> {
  if (bytes.byteLength > MAX_ROI_FILE_BYTES) throw Error('This region file is larger than 64 MB.')
  let found: InteropRoi[] = []
  if (kind === 'qupath') found = parseQuPathGeoJson(new TextDecoder().decode(bytes))
  else {
    const decoded = kind === 'fiji-zip' ? await decodeImageJRoiZipWasm(bytes) : [await decodeImageJRoiWasm(bytes)]
    let vertices = 0
    for (const ij of decoded) {
      vertices += ij.coordinates.length + (ij.shape_roi_path?.length ?? 0) / 3
      if (vertices > MAX_IMPORT_VERTICES) throw Error('This Fiji file has too many vertices.')
      for (const roi of imageJRoiToStudio(ij)) found.push(roi)
      if (found.length > MAX_IMPORT_ROIS) throw Error('This Fiji file has too many regions.')
    }
    if (!found.length) throw Error('This Fiji file contains no usable regions.')
  }
  const { width, height } = image
  const rois = found.filter((r) => onImage(r, width, height))
  const skipped = found.length - rois.length
  if (!rois.length)
    throw Error(
      found.length === 1
        ? 'ROI lies outside the source image'
        : `All ${found.length} ROIs lie outside the source image`,
    )
  const count = rois.length
  const message =
    (kind === 'qupath'
      ? `Imported ${count} ROI${count === 1 ? '' : 's'} from QuPath GeoJSON`
      : `Imported ${count} Fiji ROI${count === 1 ? '' : 's'}`) +
    (skipped ? `. Skipped ${skipped} outside the image.` : '')
  return { rois, skipped, message }
}
