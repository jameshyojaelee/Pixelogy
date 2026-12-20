import type { BlotDensitometryReport, SpatialRipleyResult } from '@pixelogy/data'
import type { Samples, Stage } from './model'

export function percentile(sorted: ArrayLike<number>, fraction: number) {
  const rank = fraction * (sorted.length - 1)
  const left = Math.floor(rank)
  return sorted[left] + (sorted[Math.ceil(rank)] - sorted[left]) * (rank - left)
}

export function contrastWindow(a: Samples, ceiling: number) {
  const sorted = a.filter(Number.isFinite).sort()
  if (!sorted.length) return {}
  const integer = a instanceof Uint16Array
  const step = integer ? 1 : Math.max(1e-7, (sorted.at(-1)! - sorted[0]) / 1000)
  const round = (v: number) => (integer ? Math.round(v) : v)
  const min = Math.min(ceiling - step, round(percentile(sorted, 0.001)))
  const max = Math.min(ceiling, Math.max(min + step, round(percentile(sorted, 0.999))))
  return { min, max }
}

// Same column vectors, white calibration and OD floors as pixelogy-engine/histology.rs.
// A pixel score is available without the watershed. Never infer nuclei from pixel counts.
export function deconvolvePixels(slice: Samples[], stain: Stage['stain']) {
  const cross = (a: number[], b: number[]) => [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ]
  const h = [0.65, 0.704, 0.286],
    dab = [0.268, 0.57, 0.776],
    aec = [0.2743, 0.6796, 0.6803]
  const presets = {
    'H&E': [h, [0.072, 0.99, 0.105], dab],
    'H-DAB': [h, dab, [0.711, 0.423, 0.562]],
    'H-AEC': [h, aec, cross(h, aec)],
    'FastRed/Blue/DAB': [
      [0.213939, 0.851127, 0.47794],
      [0.748903, 0.606242, 0.267311],
      [0.268148, 0.570314, 0.776427],
    ],
  }
  const [a, b, c] = presets[stain].map((v) => v.map((x) => x / Math.hypot(...v)))
  const inv = [cross(b, c), cross(c, a), cross(a, b)]
  const det = inv[0].reduce((sum, x, i) => sum + x * a[i], 0)
  const white = slice
    .slice(0, 3)
    .map((p) => Math.max(1, percentile(p.filter(Number.isFinite).sort(), 0.99) || 1))
  const od = (x: number, j: number) =>
    Number.isFinite(x) ? Math.max(0, -Math.log10(Math.max(1e-6, Math.max(x, 0.001) / white[j]))) : 0
  const n = slice[0].length,
    planes = inv.map(() => new Float32Array(n))
  let tissue = 0,
    positive = 0,
    weighted = 0
  for (let i = 0; i < n; i++) {
    const r = od(slice[0][i], 0),
      g = od(slice[1][i], 1),
      blue = od(slice[2][i], 2)
    for (let j = 0; j < 3; j++)
      planes[j][i] = Math.max(0, (inv[j][0] * r + inv[j][1] * g + inv[j][2] * blue) / det)
    if (r * r + g * g + blue * blue < 0.08 ** 2) continue
    tissue++
    const t = planes[1][i]
    if (t >= 0.1) {
      positive++
      weighted += t >= 0.6 ? 3 : t >= 0.3 ? 2 : 1
    }
  }
  const percent = (100 * positive) / tissue
  const proportion = percent < 1 ? 1 : percent < 10 ? 2 : percent < 33 ? 3 : percent <= 66 ? 4 : 5
  return {
    stain1Od: planes[0],
    stain2Od: planes[1],
    stain3Od: planes[2],
    tissue,
    positive,
    percent,
    score: (100 * weighted) / tissue,
    allred: positive ? proportion + Math.round(weighted / positive) : 0,
  }
}

// Conditional CSR: n uniform locations per simulation, rectangular observation window.
// Rank 2 and 78 among 79 simulations give a pointwise 95% interval including the observation.
// Translation correction is analytic for a rectangle, so no FFT is required for the null.
export function csrEnvelope(result: SpatialRipleyResult, w: number, h: number, seed: number) {
  const n = result.count_a
  if (n < 2 || n > 1500) return
  const radii = result.curve.map((p) => p.radius_um)
  const step = radii[0],
    max2 = radii.at(-1)! ** 2
  const rng = () => {
    seed = (Math.imul(1664525, seed) + 1013904223) >>> 0
    return seed / 4294967296
  }
  const simulated = radii.map(() => new Float64Array(79))
  for (let k = 0; k < 79; k++) {
    const xs = Float64Array.from({ length: n }, () => rng() * w)
    const ys = Float64Array.from({ length: n }, () => rng() * h)
    const bins = new Float64Array(radii.length)
    for (let i = 0; i < n; i++)
      for (let j = 0; j < i; j++) {
        const dx = Math.abs(xs[i] - xs[j]),
          dy = Math.abs(ys[i] - ys[j])
        const d2 = dx * dx + dy * dy
        if (d2 > max2) continue
        const bin = Math.max(0, Math.ceil(Math.sqrt(d2) / step) - 1)
        bins[bin] += 2 / ((1 - dx / w) * (1 - dy / h))
      }
    let pairs = 0
    radii.forEach((r, i) => {
      pairs += bins[i]
      simulated[i][k] = Math.sqrt((w * h * pairs) / (Math.PI * n * (n - 1))) - r
    })
  }
  result.curve.forEach((p, i) => {
    const sorted = simulated[i].sort()
    p.envelope_low_l = sorted[1]
    p.envelope_high_l = sorted[77]
  })
}

// Keep the Rust peak calls fixed to compare baseline methods on the same bands.
// Alternate methods integrate signed raw lane profiles within the fitted peak clusters.
function buildLaneProfile(
  plane: Samples,
  width: number,
  height: number,
  spineX: number[],
  laneWidthPx: number,
  dx: number,
  method: Stage['background'],
  dark: boolean,
) {
  const profile = new Float64Array(height)
  const bg = new Float64Array(height)
  const sign = dark ? -1 : 1
  const half = laneWidthPx / 2
  const wPx = Math.max(1, Math.round(laneWidthPx))
  for (let y = 0; y < height; y++) {
    const left = Math.max(0, Math.min(width - 1, Math.round(spineX[y]! + dx - half)))
    const right = Math.max(left + 1, Math.min(width, left + wPx))
    const border: number[] = []
    for (let x = left; x < right; x++) {
      const val = plane[y * width + x]! * sign
      profile[y] += val / (right - left)
      if (x - left < 2 || right - x <= 2) border.push(val)
    }
    bg[y] = percentile(
      border.sort((a, b) => a - b),
      0.5,
    )
  }
  if (method === 'Rolling ball') {
    // Non-flat morphological opening of the 1-D mean profile with a radius-50 semicircle.
    let lo = Infinity,
      hi = -Infinity
    for (const value of profile) {
      lo = Math.min(lo, value)
      hi = Math.max(hi, value)
    }
    const cap = Float64Array.from(
      { length: 101 },
      (_, i) => (Math.sqrt(2500 - (i - 50) ** 2) * (hi - lo)) / 255,
    )
    bg.fill(-Infinity)
    for (let y = 0; y < height; y++) {
      let center = Infinity
      const start = Math.max(0, y - 50),
        end = Math.min(height - 1, y + 50)
      for (let i = start; i <= end; i++) center = Math.min(center, profile[i]! - cap[i - y + 50]!)
      for (let i = start; i <= end; i++) bg[i] = Math.max(bg[i]!, center + cap[i - y + 50]!)
    }
  }
  return { profile, bg }
}

function integrateBandWindow(
  profile: Float64Array,
  bg: Float64Array,
  start: number,
  end: number,
  lastEnd: number,
  laneWidthPx: number,
  method: Stage['background'],
): number {
  const linearBaseline = method === 'Valley-to-valley' || method === 'Sliding paraboloid'
  let sum = 0
  for (let y = Math.max(start, lastEnd + 1); y <= end; y++) {
    const base = linearBaseline
      ? profile[start]! + ((profile[end]! - profile[start]!) * (y - start)) / Math.max(1, end - start)
      : bg[y]!
    sum += (profile[y]! - base) * laneWidthPx
  }
  return sum
}

/**
 * Apply user blot lane edits (`dx` corridor nudge, `addedPeaks`, `removedPeaks`)
 * directly into densitometry peaks, lane profiles, and integrated totals so
 * Peak Summary, Quant fold-change bars, Standard Curve, and Paired TPN stay exact.
 */
export function applyBlotLaneAdjustments(
  report: BlotDensitometryReport,
  plane: Samples,
  method: Stage['background'],
  dark: boolean,
  laneAdjustments?: Stage['laneAdjustments'],
): { report: BlotDensitometryReport; integratedAreas: number[] } {
  const { width, height } = report
  const integratedAreas: number[] = []
  const lanes = report.lanes.map((entry, idx) => {
    const { lane, peaks, total_integrated_area } = entry
    const adj = laneAdjustments?.[idx]
    const dx = adj?.dx ?? 0
    const removed = adj?.removedPeaks ?? []
    const added = adj?.addedPeaks ?? []
    const hasEdits = dx !== 0 || removed.length > 0 || added.length > 0

    if (!hasEdits && method === 'Sliding paraboloid') {
      integratedAreas.push(total_integrated_area)
      return entry
    }

    const { profile, bg } = buildLaneProfile(
      plane,
      width,
      height,
      lane.spine_x,
      lane.lane_width_px,
      dx,
      method,
      dark,
    )

    const keptPeaks = peaks.filter((pk) => !removed.some((ry) => Math.abs(ry - pk.center_y) <= 10))

    const manualPeaks = added.map((ay) => {
      const cy = Math.max(0, Math.min(height - 1, Math.round(ay)))
      let start = cy
      let end = cy
      const maxHalf = 16
      while (start > Math.max(0, cy - maxHalf) && profile[start - 1]! <= profile[start]!) start--
      while (end < Math.min(height - 1, cy + maxHalf) && profile[end + 1]! <= profile[end]!) end++
      if (end - start < 6) {
        start = Math.max(0, cy - 4)
        end = Math.min(height - 1, cy + 4)
      }
      const span = Math.max(1, end - start)
      const localBase =
        method === 'Rolling ball' || method === 'Lane border median'
          ? bg[cy]!
          : profile[start]! + ((profile[end]! - profile[start]!) * (cy - start)) / span
      const amplitude = Math.max(0, profile[cy]! - localBase)
      const area = Math.max(0, integrateBandWindow(profile, bg, start, end, -1, lane.lane_width_px, method))
      return {
        center_y: ay,
        amplitude,
        sigma: Math.max(1, span / 2.355),
        fwhm: Math.max(4, span),
        area,
        snr: amplitude > 0 ? 5 : 0,
        cluster_y_start: start,
        cluster_y_end: end,
        cluster_r_squared: 1,
        cluster_rmse: 0,
        cluster_bic: 0,
      }
    })

    const combined = [...keptPeaks, ...manualPeaks].sort((a, b) => a.center_y - b.center_y)

    let totalArea = 0
    let updatedPeaks = combined
    if (dx === 0 && method === 'Sliding paraboloid') {
      totalArea = combined.reduce((acc, pk) => acc + pk.area, 0)
    } else {
      let last = -1
      updatedPeaks = combined.map((pk) => {
        let start = Math.max(0, pk.cluster_y_start)
        let end = Math.min(height - 1, pk.cluster_y_end)
        if (method === 'Valley-to-valley') {
          while (start > 0 && profile[start - 1]! < profile[start]!) start--
          while (end < height - 1 && profile[end + 1]! < profile[end]!) end++
        }
        const area = integrateBandWindow(profile, bg, start, end, last, lane.lane_width_px, method)
        last = Math.max(last, end)
        totalArea += area
        return { ...pk, area }
      })
    }

    integratedAreas.push(totalArea)
    const nextLane =
      dx !== 0
        ? (() => {
            let minP = Infinity
            for (const val of profile) if (val < minP) minP = val
            return {
              ...lane,
              mean_profile: Array.from(profile),
              profile: Array.from(profile, (v) => v - minP),
            }
          })()
        : lane

    return {
      lane: nextLane,
      peaks: updatedPeaks,
      total_integrated_area: totalArea,
    }
  })

  return {
    report: { ...report, lanes },
    integratedAreas,
  }
}

export function integrateLanes(
  report: BlotDensitometryReport,
  plane: Samples,
  method: Stage['background'],
  dark: boolean,
  laneAdjustments?: Stage['laneAdjustments'],
) {
  return applyBlotLaneAdjustments(report, plane, method, dark, laneAdjustments).integratedAreas
}
