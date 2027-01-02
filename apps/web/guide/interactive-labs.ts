/**
 * Small interactive instruments for the guide: two pipeline demos, the assay guardrail preview and
 * the same-clock benchmark replay. All numbers shown are computed here from the simulated pixels,
 * except benchmark times, which are passed in from the audited data.
 */

import { onFirstView, reducedMotion } from './motion'

/* ---------------------------------------------------------------- shared helpers */

interface Theme {
  well: string
  panel: string
  lift: string
  line: string
  rim: string
  text: string
  sub: string
  muted: string
  focus: string
  link: string
  green: string
  amber: string
  red: string
  mono: string
  sans: string
}

function readTheme(el: HTMLElement): Theme {
  const css = getComputedStyle(el)
  const v = (name: string, fallback: string) => css.getPropertyValue(name).trim() || fallback
  return {
    well: v('--well', '#09090b'),
    panel: v('--panel', '#111214'),
    lift: v('--lift', '#18191c'),
    line: v('--line', 'rgba(255,255,255,0.08)'),
    rim: v('--rim', 'rgba(255,255,255,0.14)'),
    text: v('--text', '#f3f4f6'),
    sub: v('--sub', '#c4c5c8'),
    muted: v('--muted', '#999ba1'),
    focus: v('--focus', '#38bdf8'),
    link: v('--link', '#38bdf8'),
    green: v('--green', '#53c69d'),
    amber: v('--amber', '#edb664'),
    red: v('--red', '#ff8291'),
    mono: v('--font-mono', 'ui-monospace, monospace'),
    sans: v('--font-sans', 'system-ui, sans-serif'),
  }
}

type Painter = (ctx: CanvasRenderingContext2D, width: number, height: number, theme: Theme) => void

/** Keeps a canvas crisp: backing store follows element size, pixel ratio and page theme. */
function mountCanvas(canvas: HTMLCanvasElement, paint: Painter): { redraw(): void; destroy(): void } {
  const ctx = canvas.getContext('2d')
  let frame = 0
  const draw = () => {
    frame = 0
    const width = canvas.clientWidth
    const height = canvas.clientHeight
    if (!ctx || width === 0 || height === 0) return
    const dpr = Math.min(3, Math.max(1, window.devicePixelRatio || 1))
    const bw = Math.round(width * dpr)
    const bh = Math.round(height * dpr)
    if (canvas.width !== bw || canvas.height !== bh) {
      canvas.width = bw
      canvas.height = bh
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
    ctx.clearRect(0, 0, width, height)
    paint(ctx, width, height, readTheme(canvas))
  }
  const redraw = () => {
    if (!frame) frame = requestAnimationFrame(draw)
  }
  const ro = typeof ResizeObserver === 'undefined' ? null : new ResizeObserver(redraw)
  ro?.observe(canvas)
  const mo = new MutationObserver(redraw)
  mo.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] })
  draw()
  return {
    redraw,
    destroy() {
      ro?.disconnect()
      mo.disconnect()
      if (frame) cancelAnimationFrame(frame)
    },
  }
}

function prng(seed: number): () => number {
  let a = seed >>> 0
  return () => {
    a = (a + 0x6d2b79f5) >>> 0
    let t = a
    t = Math.imul(t ^ (t >>> 15), t | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}
const normalFrom = (rand: () => number) =>
  Math.sqrt(-2 * Math.log(rand() + 1e-9)) * Math.cos(Math.PI * 2 * rand())

const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v))
const count = new Intl.NumberFormat('en-US')

/** Turns a width x height field of RGBA words into an image that can be scaled onto a canvas. */
function raster(w: number, h: number, colour: (k: number) => number): HTMLCanvasElement {
  const el = document.createElement('canvas')
  el.width = w
  el.height = h
  const c = el.getContext('2d')
  if (!c) return el
  const image = c.createImageData(w, h)
  const words = new Uint32Array(image.data.buffer)
  for (let k = 0; k < words.length; k += 1) words[k] = colour(k)
  c.putImageData(image, 0, 0)
  return el
}
const grey = (v: number) => {
  const g = clamp(Math.round(v), 0, 255)
  return ((255 << 24) | (g << 16) | (g << 8) | g) >>> 0
}
const MAGENTA = 0xffff00ff

function setRange(input: HTMLInputElement, value: number): void {
  input.value = String(value)
  const lo = Number(input.min)
  const hi = Number(input.max)
  input.style.setProperty('--fill', String((Number(input.value) - lo) / (hi - lo)))
}

function element<T extends HTMLElement>(root: ParentNode, name: string): T {
  return root.querySelector<T>(`[data-lab="${name}"]`) as T
}

function press(root: ParentNode, attribute: string, value: string): void {
  root.querySelectorAll<HTMLButtonElement>(`[${attribute}]`).forEach((b) => {
    b.setAttribute('aria-pressed', String(b.getAttribute(attribute) === value))
  })
}

/* ---------------------------------------------------------------- demo A: hidden clipping */

const CW = 300
const CH = 84
const CEILING = 4095
const PEDESTAL = 120
const LOADS = [1, 2, 4, 6, 8, 12]

const CLIPPER = `
<div class="how-demo-head">
  <div><h3>Hidden 12-bit clipping</h3><p>Six bands, loaded 1× to 12×. Raise the exposure and compare what the preview shows with what the detector recorded.</p></div>
  <div class="segmented" role="group" aria-label="Clipping view">
    <button type="button" data-view="display" aria-pressed="true">8-bit preview</button>
    <button type="button" data-view="raw" aria-pressed="false">Raw + HiLo</button>
  </div>
</div>
<canvas class="how-demo-canvas" data-lab="canvas" role="img"></canvas>
<label class="plate-slider"><span>Exposure</span><input class="param-range" data-lab="gain" type="range" min="0.4" max="4" step="0.05" /><output data-lab="gain-out"></output></label>
<dl class="how-demo-readout">
  <div data-lab="clip-cell"><dt>Clipped raw pixels</dt><dd data-lab="clip"></dd></div>
  <div data-lab="fold-cell"><dt>12× band measures as</dt><dd data-lab="fold"></dd></div>
</dl>
<p class="how-demo-verdict" data-lab="verdict" aria-live="polite"></p>`

interface Exposure {
  raw: Uint16Array
  clipped: number
  clippedBands: number
  fold: number
}

/** Exposes the same band pattern at a given gain and measures it the way a densitometer would. */
export function exposeBands(gain: number): Exposure {
  const rand = prng(611)
  const raw = new Uint16Array(CW * CH)
  const pitch = CW / LOADS.length
  const sums = LOADS.map(() => 0)
  const sizes = LOADS.map(() => 0)
  const hit = LOADS.map(() => false)
  let clipped = 0
  for (let y = 0; y < CH; y += 1) {
    for (let x = 0; x < CW; x += 1) {
      const lane = Math.min(LOADS.length - 1, Math.floor(x / pitch))
      const dx = (x - (lane + 0.5) * pitch) / (pitch * 0.33)
      const dy = (y - CH / 2 - 1.5 * Math.sin(x / 11)) / 11
      const shape = 1 / ((1 + Math.abs(dx) ** 9) * (1 + Math.abs(dy) ** 4))
      const signal = PEDESTAL + gain * 205 * LOADS[lane]! * shape
      const value = Math.round(signal + normalFrom(rand) * Math.sqrt(signal * 1.1))
      const v = clamp(value, 0, CEILING)
      raw[y * CW + x] = v
      if (v >= CEILING) {
        clipped += 1
        hit[lane] = true
      }
      if (Math.abs(dx) < 0.7 && Math.abs(dy) < 0.7) {
        sums[lane]! += v - PEDESTAL
        sizes[lane]! += 1
      }
    }
  }
  const mean = (i: number) => sums[i]! / sizes[i]!
  return {
    raw,
    clipped,
    clippedBands: hit.filter(Boolean).length,
    fold: mean(LOADS.length - 1) / mean(0),
  }
}

function initClipper(root: HTMLElement): () => void {
  root.innerHTML = CLIPPER
  const canvas = element<HTMLCanvasElement>(root, 'canvas')
  const input = element<HTMLInputElement>(root, 'gain')
  let gain = 2.2
  let view: 'display' | 'raw' = 'display'
  let data = exposeBands(gain)

  const surface = mountCanvas(canvas, (ctx, width, height, theme) => {
    const { raw } = data
    let lo = CEILING
    let hi = 0
    for (const v of raw) {
      if (v < lo) lo = v
      if (v > hi) hi = v
    }
    // The preview rescales to whatever range is present, which is how clipping gets hidden.
    const from = view === 'display' ? lo : 0
    const to = view === 'display' ? hi : CEILING
    const image = raster(CW, CH, (k) => {
      const v = raw[k]!
      if (view === 'raw' && v >= CEILING) return MAGENTA
      return grey((255 * (v - from)) / (to - from || 1))
    })
    const imageHeight = Math.round(height * 0.5)
    ctx.imageSmoothingQuality = 'high'
    ctx.drawImage(image, 0, 0, width, imageHeight)

    // Histogram of the same pixels, log counts.
    const bins = 96
    const hist = new Uint32Array(bins)
    for (const v of raw) {
      const t = (v - from) / (to - from || 1)
      hist[Math.min(bins - 1, Math.max(0, Math.floor(t * bins)))]! += 1
    }
    const top = imageHeight + 14
    const base = height - 22
    const peak = Math.log1p(Math.max(...hist))
    const left = 12
    const span = width - 24
    const bar = span / bins
    for (let i = 0; i < bins; i += 1) {
      const h = (Math.log1p(hist[i]!) / peak) * (base - top)
      const isClip = view === 'raw' && i === bins - 1 && data.clipped > 0
      ctx.fillStyle = isClip ? theme.red : theme.muted
      ctx.globalAlpha = isClip ? 1 : 0.62
      ctx.fillRect(left + i * bar, base - h, Math.max(1, bar - 0.75), h)
    }
    ctx.globalAlpha = 1
    ctx.strokeStyle = theme.rim
    ctx.lineWidth = 1
    ctx.beginPath()
    ctx.moveTo(left, base + 0.5)
    ctx.lineTo(left + span, base + 0.5)
    ctx.stroke()
    ctx.font = `11px ${theme.mono}`
    ctx.fillStyle = theme.muted
    ctx.textBaseline = 'top'
    ctx.textAlign = 'left'
    ctx.fillText('0', left, base + 6)
    ctx.textAlign = 'right'
    ctx.fillText(view === 'raw' ? '4095 ceiling' : '255', left + span, base + 6)
    ctx.textAlign = 'center'
    ctx.fillText(view === 'raw' ? '12-bit raw value' : '8-bit display value', left + span / 2, base + 6)
  })

  const sync = () => {
    data = exposeBands(gain)
    setRange(input, gain)
    const label = `${gain.toFixed(2)}×`
    input.setAttribute('aria-valuetext', label)
    element(root, 'gain-out').textContent = label
    press(root, 'data-view', view)
    const clean = data.clipped === 0
    element(root, 'clip').textContent = count.format(data.clipped)
    element(root, 'clip-cell').className = clean ? 'is-ok' : 'is-clip'
    element(root, 'fold').textContent = `${data.fold.toFixed(1)}×`
    element(root, 'fold-cell').className = Math.abs(data.fold - 12) < 0.6 ? 'is-ok' : 'is-clip'
    const verdict = element(root, 'verdict')
    verdict.className = `how-demo-verdict ${clean ? 'is-ok' : view === 'raw' ? 'is-clip' : 'is-warn'}`
    const bands = `${data.clippedBands} band${data.clippedBands === 1 ? '' : 's'}`
    verdict.textContent = clean
      ? 'No pixel reaches the ceiling. These bands can be quantified.'
      : view === 'raw'
        ? `${bands} at the 4095 ceiling, shown in magenta. Re-acquire at a shorter exposure.`
        : `The preview looks normal, but ${bands} hit the detector ceiling. Switch to Raw + HiLo to see where.`
    canvas.setAttribute(
      'aria-label',
      `Six simulated bands and their histogram, ${view === 'raw' ? 'raw 12-bit values with clipped pixels marked' : 'auto-scaled 8-bit preview'}.`,
    )
    surface.redraw()
  }
  input.addEventListener('input', () => {
    gain = Number(input.value)
    sync()
  })
  root.addEventListener('click', (event) => {
    const button = (event.target as HTMLElement).closest<HTMLElement>('[data-view]')
    if (!button) return
    view = button.dataset.view === 'raw' ? 'raw' : 'display'
    sync()
  })
  sync()
  return surface.destroy
}

/* ---------------------------------------------------------------- demo B: Hann tile blending */

const TILE = 512

const HANN = `
<div class="how-demo-head">
  <div><h3>Overlap tiles, Hann blended</h3><p>A network sees less context near the edge of each 512 px tile. Widen the overlap and watch the seam between two tiles.</p></div>
</div>
<canvas class="how-demo-canvas" data-lab="canvas" role="img"></canvas>
<label class="plate-slider"><span>Overlap</span><input class="param-range" data-lab="overlap" type="range" min="0" max="96" step="4" /><output data-lab="overlap-out"></output></label>
<dl class="how-demo-readout">
  <div data-lab="cut-cell"><dt>Hard-cut seam step</dt><dd data-lab="cut"></dd></div>
  <div data-lab="blend-cell"><dt>Hann seam step</dt><dd data-lab="blend"></dd></div>
  <div data-lab="sum-cell"><dt>Hann weight sum</dt><dd data-lab="sum"></dd></div>
  <div><dt>Extra pixels computed</dt><dd data-lab="cost"></dd></div>
</dl>
<p class="how-demo-verdict" data-lab="verdict" aria-live="polite"></p>`

export interface BlendProfile {
  /** Positions relative to the seam, in pixels. */
  x: number[]
  truth: number[]
  cut: number[]
  blend: number[]
  weightA: number[]
  weightB: number[]
  cutStep: number
  blendStep: number
  sumMin: number
  sumMax: number
}

/** Two neighbouring tile predictions with a small offset each and an error that grows at the edge. */
export function blendTiles(overlap: number, reach = 110): BlendProfile {
  const half = overlap / 2
  const out: BlendProfile = {
    x: [],
    truth: [],
    cut: [],
    blend: [],
    weightA: [],
    weightB: [],
    cutStep: 0,
    blendStep: 0,
    sumMin: Infinity,
    sumMax: -Infinity,
  }
  const truthAt = (x: number) => 0.5 + 0.09 * Math.sin(x / 37) + 0.05 * Math.sin(x / 17 + 1)
  for (let i = -reach; i < reach; i += 1) {
    const x = i + 0.5
    const truth = truthAt(x)
    const a = truth + 0.055 + 0.07 * Math.exp(-Math.max(0, half - x) / 14)
    const b = truth - 0.045 - 0.06 * Math.exp(-Math.max(0, x + half) / 14)
    const t = overlap === 0 ? (x < 0 ? 0 : 1) : clamp((x + half) / overlap, 0, 1)
    const wb = Math.sin((Math.PI / 2) * t) ** 2
    const wa = Math.cos((Math.PI / 2) * t) ** 2
    out.x.push(x)
    out.truth.push(truth)
    out.cut.push(x < 0 ? a : b)
    out.blend.push(wa * a + wb * b)
    out.weightA.push(wa)
    out.weightB.push(wb)
    out.sumMin = Math.min(out.sumMin, wa + wb)
    out.sumMax = Math.max(out.sumMax, wa + wb)
  }
  // Largest jump between neighbouring pixels that the real signal does not have.
  const step = (series: number[]) => {
    let worst = 0
    for (let i = 1; i < series.length; i += 1) {
      const real = out.truth[i]! - out.truth[i - 1]!
      worst = Math.max(worst, Math.abs(series[i]! - series[i - 1]! - real))
    }
    return worst * 100
  }
  out.cutStep = step(out.cut)
  out.blendStep = step(out.blend)
  return out
}

function initHann(root: HTMLElement): () => void {
  root.innerHTML = HANN
  const canvas = element<HTMLCanvasElement>(root, 'canvas')
  const input = element<HTMLInputElement>(root, 'overlap')
  let overlap = 32
  let data = blendTiles(overlap)
  const rows = 26
  const grainSource = prng(97)
  const grain = Float32Array.from({ length: data.x.length * rows }, () => (grainSource() - 0.5) * 0.05)

  const surface = mountCanvas(canvas, (ctx, width, height, theme) => {
    const n = data.x.length
    const strip = (series: number[]) =>
      raster(n, rows, (k) => grey(255 * (series[k % n]! * 1.25 - 0.14 + grain[k]!)))
    const label = 15
    const stripHeight = Math.round((height * 0.52 - label * 2 - 8) / 2)
    ctx.font = `11px ${theme.sans}`
    ctx.textBaseline = 'middle'
    ctx.textAlign = 'left'
    let y = 0
    for (const [name, series] of [
      ['Hard cut', data.cut],
      ['Hann blend', data.blend],
    ] as const) {
      ctx.fillStyle = theme.sub
      ctx.fillText(name, 12, y + label / 2 + 1)
      ctx.imageSmoothingEnabled = true
      ctx.drawImage(strip(series), 0, y + label, width, stripHeight)
      y += label + stripHeight + 4
    }

    // Weight curves.
    const top = y + 16
    const base = height - 20
    const px = (i: number) => (i / (n - 1)) * width
    const py = (w: number) => base - w * (base - top)
    if (overlap > 0) {
      const l = ((110 - overlap / 2) / 220) * width
      ctx.fillStyle = theme.focus
      ctx.globalAlpha = 0.1
      ctx.fillRect(l, top, (overlap / 220) * width, base - top)
      ctx.globalAlpha = 1
    }
    const curve = (values: number[], colour: string, widthPx: number) => {
      ctx.strokeStyle = colour
      ctx.lineWidth = widthPx
      ctx.beginPath()
      values.forEach((w, i) => (i === 0 ? ctx.moveTo(px(i), py(w)) : ctx.lineTo(px(i), py(w))))
      ctx.stroke()
    }
    curve(data.weightA, theme.link, 1.75)
    curve(data.weightB, theme.amber, 1.75)
    curve(
      data.weightA.map((w, i) => w + data.weightB[i]!),
      theme.green,
      2.25,
    )
    ctx.strokeStyle = theme.rim
    ctx.lineWidth = 1
    ctx.beginPath()
    ctx.moveTo(0, base + 0.5)
    ctx.lineTo(width, base + 0.5)
    ctx.stroke()
    ctx.textBaseline = 'middle'
    ctx.fillStyle = theme.green
    ctx.textAlign = 'center'
    ctx.fillText('Sum of weights = 1', width / 2, top - 8)
    ctx.fillStyle = theme.link
    ctx.textAlign = 'left'
    ctx.fillText('Tile A weight', 12, base + 11)
    ctx.fillStyle = theme.amber
    ctx.textAlign = 'right'
    ctx.fillText('Tile B weight', width - 12, base + 11)
  })

  const sync = () => {
    data = blendTiles(overlap)
    setRange(input, overlap)
    input.setAttribute('aria-valuetext', `${overlap} pixels`)
    element(root, 'overlap-out').textContent = `${overlap} px`
    element(root, 'cut').textContent = `${data.cutStep.toFixed(1)}%`
    element(root, 'cut-cell').className = 'is-clip'
    element(root, 'blend').textContent = `${data.blendStep.toFixed(1)}%`
    const smooth = data.blendStep < 1.5
    element(root, 'blend-cell').className = smooth ? 'is-ok' : 'is-clip'
    const lo = data.sumMin.toFixed(3)
    const hi = data.sumMax.toFixed(3)
    element(root, 'sum').textContent = lo === hi ? lo : `${lo} to ${hi}`
    element(root, 'sum-cell').className = lo === '1.000' && hi === '1.000' ? 'is-ok' : 'is-clip'
    const cost = (TILE / (TILE - overlap)) ** 2 - 1
    element(root, 'cost').textContent = `+${(cost * 100).toFixed(0)}%`
    const verdict = element(root, 'verdict')
    verdict.className = `how-demo-verdict ${smooth ? 'is-ok' : 'is-warn'}`
    verdict.textContent =
      overlap === 0
        ? 'No overlap leaves nothing to blend, so both methods show the same seam.'
        : smooth
          ? 'The seam is spread across the overlap and no longer reads as an edge.'
          : 'The overlap is too narrow to hide the difference between tiles.'
    canvas.setAttribute(
      'aria-label',
      `Seam between two simulated tiles at ${overlap} pixels of overlap, hard cut above and Hann blended below, with weight curves.`,
    )
    surface.redraw()
  }
  input.addEventListener('input', () => {
    overlap = Number(input.value)
    sync()
  })
  sync()
  return surface.destroy
}

/** Fills `container` with the two pipeline demos. Returns a cleanup function. */
export function initPipelineDemos(container: HTMLElement | null): () => void {
  if (!container) return () => undefined
  const make = (id: string) => {
    const el = document.createElement('section')
    el.className = 'how-demo'
    el.dataset.demo = id
    container.appendChild(el)
    return el
  }
  const a = make('clipping')
  const b = make('hann')
  const stops = [initClipper(a), initHann(b)]
  return () => {
    stops.forEach((stop) => stop())
    a.remove()
    b.remove()
  }
}

/* ---------------------------------------------------------------- guardrail preview */

export type GuardrailAssay = 'blot' | 'splice' | 'duplication' | 'nuclei'

export interface GuardrailState {
  /** Which preview to draw. Default 'blot'. */
  assay?: GuardrailAssay
  /** Relative exposure, 0.25 to 4. Used by 'blot'. */
  exposure?: number
  /** Display gamma. Anything but 1 raises INT-002. */
  gamma?: number
  /** Whether a visible divider marks the splice. Used by 'splice'. */
  spliceDivider?: boolean
  /** Whether the second panel reuses a region of the first. Used by 'duplication'. */
  duplicated?: boolean
  /** Detection threshold, 0 to 1. Used by 'nuclei'. */
  threshold?: number
  /** Minimum distance between seeds in pixels, 2 to 30. Used by 'nuclei'. */
  seedDistance?: number
  /** Draws the on-device badge. Default true. */
  airGapped?: boolean
}

export interface GuardrailFinding {
  /** Integrity rule id, or null for advice that is not a rule. */
  rule: string | null
  level: 'pass' | 'warn' | 'fail'
  message: string
}

const LANES = [0.34, 0.52, 0.8, 1, 0.9, 0.62, 1.32, 0.46]

interface Blob {
  x: number
  y: number
  r: number
  a: number
}
const GW = 200
const GH = 112

/** 18 nuclei, four of them in touching pairs, plus dim debris that is not nuclei. */
const CELLS: Blob[] = (() => {
  const rand = prng(41)
  const cells: Blob[] = [
    { x: 52, y: 38, r: 8.5, a: 0.82 },
    { x: 66, y: 43, r: 8, a: 0.74 },
    { x: 132, y: 70, r: 8.5, a: 0.9 },
    { x: 145, y: 62, r: 8, a: 0.78 },
  ]
  let tries = 0
  while (cells.length < 18 && tries < 4000) {
    tries += 1
    const c = { x: 13 + rand() * (GW - 26), y: 13 + rand() * (GH - 26), r: 7 + rand() * 2.5, a: 0.5 + rand() * 0.45 }
    if (cells.every((o) => Math.hypot(o.x - c.x, o.y - c.y) > o.r + c.r + 5)) cells.push(c)
  }
  return cells
})()
const DEBRIS: Blob[] = (() => {
  const rand = prng(8)
  return Array.from({ length: 16 }, () => ({
    x: 8 + rand() * (GW - 16),
    y: 8 + rand() * (GH - 16),
    r: 2.4 + rand(),
    a: 0.13 + rand() * 0.12,
  })).filter((d) => CELLS.every((c) => Math.hypot(c.x - d.x, c.y - d.y) > c.r + 6))
})()

const CELL_FIELD: Float32Array = (() => {
  const field = new Float32Array(GW * GH)
  const rand = prng(5)
  for (let y = 0; y < GH; y += 1) {
    for (let x = 0; x < GW; x += 1) {
      let v = 0
      for (const c of CELLS) {
        const d = Math.hypot(x - c.x, y - c.y) / c.r
        if (d < 2) v = Math.max(v, c.a * (1 - 0.3 * d * d) * (1 / (1 + Math.exp((d - 1) * 9))))
      }
      for (const c of DEBRIS) {
        const d = Math.hypot(x - c.x, y - c.y) / c.r
        if (d < 2.4) v = Math.max(v, c.a * Math.exp(-d * d))
      }
      field[y * GW + x] = v + 0.035 + normalFrom(rand) * 0.006 + 0.012 * Math.sin(x * 0.9) * Math.sin(y * 0.8)
    }
  }
  return field
})()

/** Plain local-maximum detection: above `threshold`, and brightest within `distance` pixels. */
export function detectSeeds(threshold: number, distance: number): Array<{ x: number; y: number }> {
  const found: Array<{ x: number; y: number; v: number }> = []
  for (let y = 2; y < GH - 2; y += 1) {
    for (let x = 2; x < GW - 2; x += 1) {
      const v = CELL_FIELD[y * GW + x]!
      if (v < threshold) continue
      let top = true
      for (let j = -1; j <= 1 && top; j += 1) {
        for (let i = -1; i <= 1; i += 1) {
          if ((i || j) && CELL_FIELD[(y + j) * GW + x + i]! > v) {
            top = false
            break
          }
        }
      }
      if (top) found.push({ x, y, v })
    }
  }
  found.sort((a, b) => b.v - a.v)
  const kept: typeof found = []
  for (const p of found) {
    if (kept.every((q) => Math.hypot(q.x - p.x, q.y - p.y) >= distance)) kept.push(p)
  }
  return kept
}

/** A lane counts as clipped once its plateau sits within sensor noise of the ceiling. */
const laneClips = (level: number, exposure: number) => exposure * (0.07 + 0.8 * level) >= 0.958

/** The rule checks behind the preview, so the page can list the same findings beside it. */
export function evaluateGuardrails(state: GuardrailState): GuardrailFinding[] {
  const findings: GuardrailFinding[] = []
  const assay = state.assay ?? 'blot'
  if (assay === 'blot') {
    const clipped = LANES.filter((l) => laneClips(l, state.exposure ?? 1)).length
    findings.push(
      clipped
        ? {
            rule: 'INT-001',
            level: 'fail',
            message: `${clipped} of 8 lanes ${clipped === 1 ? 'reaches the detector ceiling and is' : 'reach the detector ceiling and are'} excluded from quantification.`,
          }
        : { rule: 'INT-001', level: 'pass', message: 'No lane reaches the detector ceiling.' },
    )
    if ((state.exposure ?? 1) < 0.45) {
      findings.push({ rule: null, level: 'warn', message: 'Faint lanes sit close to background at this exposure.' })
    }
  } else if (assay === 'splice') {
    findings.push(
      state.spliceDivider
        ? { rule: 'INT-004', level: 'pass', message: 'The splice between lanes 4 and 5 is marked with a divider.' }
        : { rule: 'INT-004', level: 'fail', message: 'Background breaks between lanes 4 and 5 with no divider.' },
    )
  } else if (assay === 'duplication') {
    findings.push(
      (state.duplicated ?? true)
        ? { rule: 'INT-009', level: 'fail', message: 'Panel B repeats a region of panel A, flipped left to right.' }
        : { rule: 'INT-009', level: 'pass', message: 'No region repeats between the two panels.' },
    )
  } else {
    const { matched, extra, missed } = scoreSeeds(state)
    const ok = extra === 0 && missed === 0
    const parts = [
      missed ? `${missed} nuclei missed or merged` : '',
      extra ? `${extra} false or split seed${extra === 1 ? '' : 's'}` : '',
    ].filter(Boolean)
    findings.push({
      rule: null,
      level: ok ? 'pass' : 'warn',
      message: ok
        ? `All ${matched} nuclei found once each.`
        : `${matched} of ${CELLS.length} nuclei found: ${parts.join(', ')}.`,
    })
  }
  const gamma = state.gamma ?? 1
  if (Math.abs(gamma - 1) > 0.005) {
    findings.push({
      rule: 'INT-002',
      level: 'warn',
      message: `Display gamma ${gamma.toFixed(2)} must be disclosed. Raw measurements are unchanged.`,
    })
  }
  return findings
}

function scoreSeeds(state: GuardrailState) {
  const seeds = detectSeeds(state.threshold ?? 0.34, state.seedDistance ?? 10)
  const taken = new Set<number>()
  const good = seeds.map((s) => {
    let best = -1
    let bestD = Infinity
    CELLS.forEach((c, i) => {
      const d = Math.hypot(c.x - s.x, c.y - s.y)
      if (d < c.r && d < bestD) {
        bestD = d
        best = i
      }
    })
    if (best === -1 || taken.has(best)) return -1
    taken.add(best)
    return best
  })
  return {
    seeds,
    good,
    matched: taken.size,
    extra: good.filter((g) => g === -1).length,
    missed: CELLS.length - taken.size,
  }
}

function paintGuardrail(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  theme: Theme,
  state: GuardrailState,
): void {
  const assay = state.assay ?? 'blot'
  const gamma = state.gamma ?? 1
  const tone = (v: number) => 255 * clamp(v, 0, 1) ** gamma
  ctx.imageSmoothingQuality = 'high'
  ctx.font = `600 11px ${theme.sans}`
  ctx.textBaseline = 'middle'

  const tag = (text: string, x: number, y: number, colour: string, align: 'left' | 'center' = 'center') => {
    const w = ctx.measureText(text).width + 14
    const left = clamp(align === 'center' ? x - w / 2 : x, 6, width - w - 6)
    ctx.fillStyle = 'rgba(9, 9, 11, 0.86)'
    ctx.beginPath()
    ctx.roundRect(left, y - 10, w, 20, 4)
    ctx.fill()
    ctx.strokeStyle = colour
    ctx.lineWidth = 1
    ctx.stroke()
    ctx.fillStyle = colour
    ctx.textAlign = 'left'
    ctx.fillText(text, left + 7, y + 0.5)
  }
  // Overlay inks sit on image pixels, not on the page, so they do not follow the page theme.
  const RED = '#ff8291'
  const GREEN = '#53c69d'
  const CYAN = '#38bdf8'

  if (assay === 'blot' || assay === 'splice') {
    const iw = 320
    const ih = Math.max(40, Math.round((320 * height) / width))
    const rand = prng(23)
    const exposure = assay === 'blot' ? (state.exposure ?? 1) : 0.85
    const pitch = iw / LANES.length
    const centre = ih * 0.52
    const image = raster(iw, ih, (k) => {
      const x = k % iw
      const y = Math.floor(k / iw)
      const lane = Math.floor(x / pitch)
      const level = assay === 'splice' ? 0.55 + 0.35 * Math.sin(lane * 1.9 + 1) ** 2 : LANES[lane]!
      const dx = (x + 0.5 - (lane + 0.5) * pitch) / (pitch * 0.36)
      const dy = (y - centre - 1.6 * Math.cos((dx * Math.PI) / 2)) / (ih * 0.085)
      const shape = 1 / ((1 + Math.abs(dx) ** 8) * (1 + Math.abs(dy) ** 3.4))
      const offset = assay === 'splice' && x >= iw / 2 ? 0.115 : 0
      const noise = normalFrom(rand) * 0.014
      const v = 0.07 * exposure + offset + noise + level * exposure * 0.8 * shape
      if (assay === 'blot' && v >= 1) return MAGENTA
      return grey(tone(v))
    })
    ctx.drawImage(image, 0, 0, width, height)
    const laneWidth = width / LANES.length
    if (assay === 'blot') {
      ctx.textAlign = 'center'
      LANES.forEach((level, i) => {
        const clipped = laneClips(level, exposure)
        ctx.fillStyle = clipped ? RED : 'rgba(243, 244, 246, 0.78)'
        ctx.textAlign = 'center'
        ctx.fillText(clipped ? '×' : String(i + 1), (i + 0.5) * laneWidth, height - 14)
        if (!clipped) return
        ctx.strokeStyle = RED
        ctx.lineWidth = 1.5
        ctx.strokeRect(i * laneWidth + 3, height * 0.34, laneWidth - 6, height * 0.38)
      })
      const first = LANES.findIndex((l) => laneClips(l, exposure))
      if (first >= 0) tag('INT-001', (first + 0.5) * laneWidth, height * 0.34 - 15, RED)
    } else if (state.spliceDivider) {
      ctx.strokeStyle = '#f3f4f6'
      ctx.lineWidth = 2
      ctx.beginPath()
      ctx.moveTo(width / 2, 0)
      ctx.lineTo(width / 2, height)
      ctx.stroke()
      tag('Divider shown', width / 2, 20, GREEN)
    } else {
      ctx.setLineDash([5, 4])
      ctx.strokeStyle = RED
      ctx.lineWidth = 1.5
      ctx.strokeRect(width / 2 - 13, 34, 26, height - 46)
      ctx.setLineDash([])
      tag('INT-004', width / 2, 20, RED)
    }
  } else if (assay === 'duplication') {
    const gap = 10
    const pw = (width - gap) / 2
    const iw = 150
    const ih = Math.round((iw * height) / pw)
    const panel = (seed: number) => {
      const r = prng(seed)
      return Array.from({ length: 15 }, () => ({
        x: r() * iw,
        y: r() * ih,
        r: 6 + r() * 4,
        a: 0.4 + r() * 0.5,
      }))
    }
    const box = { x: iw * 0.16, y: ih * 0.26, w: iw * 0.46, h: ih * 0.5 }
    const target = { x: iw * 0.44, y: ih * 0.34 }
    const a = panel(301)
    const inBox = (x: number, y: number, o: { x: number; y: number }) =>
      x >= o.x && x < o.x + box.w && y >= o.y && y < o.y + box.h
    const value = (blobs: Blob[], x: number, y: number) => {
      let v = 0.05
      for (const b of blobs) {
        const d = Math.hypot(x - b.x, (y - b.y) * 1.12) / b.r
        if (d < 2) v = Math.max(v, (b.a * (1 - 0.25 * d * d)) / (1 + Math.exp((d - 1) * 9)))
      }
      return v
    }
    const b = panel(977)
    const copied = state.duplicated ?? true
    const noise = prng(77)
    const left = raster(iw, ih, (k) => grey(tone(value(a, k % iw, Math.floor(k / iw)) + normalFrom(noise) * 0.015)))
    const right = raster(iw, ih, (k) => {
      const x = k % iw
      const y = Math.floor(k / iw)
      const v =
        copied && inBox(x, y, target)
          ? value(a, box.x + box.w - 1 - (x - target.x), box.y + (y - target.y))
          : value(b, x, y)
      return grey(tone(v + normalFrom(noise) * 0.015))
    })
    ctx.drawImage(left, 0, 0, pw, height)
    ctx.drawImage(right, pw + gap, 0, pw, height)
    const s = pw / iw
    if (copied) {
      ctx.strokeStyle = RED
      ctx.lineWidth = 1.75
      ctx.strokeRect(box.x * s, box.y * s, box.w * s, box.h * s)
      ctx.strokeRect(pw + gap + target.x * s, target.y * s, box.w * s, box.h * s)
      ctx.setLineDash([4, 4])
      ctx.beginPath()
      ctx.moveTo((box.x + box.w) * s, (box.y + box.h / 2) * s)
      ctx.lineTo(pw + gap + target.x * s, (target.y + box.h / 2) * s)
      ctx.stroke()
      ctx.setLineDash([])
      tag('INT-009', width / 2, ((box.y + target.y + box.h) / 2) * s, RED)
    }
    ctx.textAlign = 'left'
    ctx.fillStyle = '#f3f4f6'
    ctx.fillText('A', 10, 16)
    ctx.fillText('B', pw + gap + 10, 16)
  } else {
    const image = raster(GW, GH, (k) => grey(tone(CELL_FIELD[k]! * 1.05)))
    // Fit the whole field, and fill the margins with its own background level.
    const s = Math.min(width / GW, height / GH)
    const margin = Math.round(tone(0.037))
    ctx.fillStyle = `rgb(${margin}, ${margin}, ${margin})`
    ctx.fillRect(0, 0, width, height)
    const ox = (width - GW * s) / 2
    const oy = (height - GH * s) / 2
    ctx.drawImage(image, ox, oy, GW * s, GH * s)
    const { seeds, good } = scoreSeeds(state)
    seeds.forEach((p, i) => {
      const cell = good[i] === -1 ? null : CELLS[good[i]!]!
      const x = ox + (cell ? cell.x : p.x) * s
      const y = oy + (cell ? cell.y : p.y) * s
      ctx.strokeStyle = cell ? CYAN : RED
      ctx.lineWidth = 1.75
      ctx.beginPath()
      ctx.arc(x, y, (cell ? cell.r + 1.5 : 4.5) * s, 0, Math.PI * 2)
      ctx.stroke()
      ctx.fillStyle = ctx.strokeStyle
      ctx.beginPath()
      ctx.arc(ox + p.x * s, oy + p.y * s, 2, 0, Math.PI * 2)
      ctx.fill()
    })
    CELLS.forEach((c, i) => {
      if (good.includes(i)) return
      ctx.setLineDash([4, 4])
      ctx.strokeStyle = '#edb664'
      ctx.lineWidth = 1.75
      ctx.beginPath()
      ctx.arc(ox + c.x * s, oy + c.y * s, (c.r + 1.5) * s, 0, Math.PI * 2)
      ctx.stroke()
      ctx.setLineDash([])
    })
  }

  if (state.airGapped ?? true) {
    const text = 'On device'
    const w = ctx.measureText(text).width + 32
    const x = width - w - 8
    const y = 8
    ctx.fillStyle = 'rgba(9, 9, 11, 0.86)'
    ctx.beginPath()
    ctx.roundRect(x, y, w, 22, 4)
    ctx.fill()
    ctx.strokeStyle = GREEN
    ctx.lineWidth = 1.5
    ctx.stroke(new Path2D(`M${x + 13} ${y + 5}l5 2v4c0 3-2 5-5 6c-3-1-5-3-5-6v-4z`))
    ctx.fillStyle = GREEN
    ctx.textAlign = 'left'
    ctx.fillText(text, x + 24, y + 11.5)
  }
}

/**
 * Live preview for the assay and integrity sandbox. `update(state)` redraws and returns the
 * findings. `stateGetter` supplies the state for the first paint and for resize or theme changes.
 */
export function initGuardrailCanvas(
  canvasEl: HTMLCanvasElement | null,
  stateGetter: () => GuardrailState,
): { update(state?: GuardrailState): GuardrailFinding[]; destroy(): void } {
  if (!canvasEl) {
    return { update: (state) => evaluateGuardrails(state ?? stateGetter()), destroy: () => undefined }
  }
  const surface = mountCanvas(canvasEl, (ctx, width, height, theme) =>
    paintGuardrail(ctx, width, height, theme, stateGetter()),
  )
  let pending: GuardrailState | null = null
  const paintNow = () => {
    if (!pending) return
    const state = pending
    pending = null
    const ctx = canvasEl.getContext('2d')
    const width = canvasEl.clientWidth
    const height = canvasEl.clientHeight
    if (!ctx || !width || !height) return
    ctx.clearRect(0, 0, width, height)
    paintGuardrail(ctx, width, height, readTheme(canvasEl), state)
  }
  const update = (state: GuardrailState = stateGetter()) => {
    const findings = evaluateGuardrails(state)
    canvasEl.setAttribute('role', 'img')
    canvasEl.setAttribute('aria-label', `Simulated preview. ${findings.map((f) => f.message).join(' ')}`)
    if (!pending) requestAnimationFrame(paintNow)
    pending = state
    return findings
  }
  update()
  return { update, destroy: surface.destroy }
}

/* ---------------------------------------------------------------- same-clock replay */

/** One audited task. Field names match `single_task_cpu_speedups.tasks` in the benchmark JSON. */
export interface ClockTask {
  id: string
  label: string
  ref_library?: string
  pixelogy_ms: number
  ref_cli_ms: number
  /** Warm in-process reference time. Null where it was not measured. */
  ref_inproc_ms?: number | null
  parity_short?: string
}

const formatMs = (ms: number) =>
  ms < 1000 ? `${ms < 10 ? ms.toFixed(1) : ms.toFixed(0)} ms` : `${(ms / 1000).toFixed(ms < 10000 ? 2 : 1)} s`

const formatRatio = (r: number) => (r >= 10 ? r.toFixed(1) : r.toFixed(2))

/**
 * Replays audited one-thread timings on a shared clock. Readers can switch between a fresh Python
 * process and a warm one. The warm case is where Python is often faster, and it is shown as such.
 */
export function initSameClockReplay(
  container: HTMLElement | null,
  seriesData: readonly ClockTask[],
): { replay(): void; destroy(): void } {
  const tasks = seriesData.filter((t) => t.pixelogy_ms > 0 && t.ref_cli_ms > 0)
  if (!container || tasks.length === 0) return { replay: () => undefined, destroy: () => undefined }

  let scale: 'log' | 'linear' = 'log'
  let against: 'fresh' | 'warm' = 'fresh'
  const root = document.createElement('div')
  root.className = 'clock-panel'
  root.innerHTML = `
<div class="clock-head">
  <div class="clock-face"><output class="clock-time" data-lab="time">0 ms</output><span>1 CPU thread per task</span></div>
  <div class="clock-tools">
    <div class="segmented" role="group" aria-label="Python timing">
      <button type="button" data-against="fresh" aria-pressed="true">Fresh process</button><button type="button" data-against="warm" aria-pressed="false">Warm Python</button>
    </div>
    <div class="segmented" role="group" aria-label="Time axis">
      <button type="button" data-scale="log" aria-pressed="true">Log</button><button type="button" data-scale="linear" aria-pressed="false">Linear</button>
    </div>
    <button type="button" class="plate-btn" data-lab="replay">Replay ↻</button>
  </div>
</div>
<div class="clock-key"><span class="is-pixelogy">Pixelogy CLI</span><span class="is-reference" data-lab="key"></span></div>
<ol class="clock-rows" data-lab="rows"></ol>
<div class="clock-axis" data-lab="axis" aria-hidden="true"></div>
<p class="clock-note" data-lab="note"></p>`
  container.appendChild(root)

  const rowsEl = element<HTMLOListElement>(root, 'rows')
  const rows = tasks.map((task) => {
    const li = document.createElement('li')
    li.className = 'clock-row'
    li.innerHTML =
      '<div class="clock-label"><strong></strong><small></small></div>' +
      '<div class="clock-track"><i class="clock-bar is-pixelogy"></i><i class="clock-bar is-reference"></i></div>' +
      '<div class="clock-result"><strong></strong><small></small></div>'
    const pick = (q: string) => li.querySelector(q) as HTMLElement
    pick('.clock-label strong').textContent = task.label
    pick('.clock-label small').textContent = [task.ref_library, task.parity_short].filter(Boolean).join(', ')
    rowsEl.appendChild(li)
    return {
      task,
      li,
      own: pick('.clock-bar.is-pixelogy'),
      ref: pick('.clock-bar.is-reference'),
      ratio: pick('.clock-result strong'),
      times: pick('.clock-result small'),
    }
  })

  const refOf = (t: ClockTask) => (against === 'fresh' ? t.ref_cli_ms : (t.ref_inproc_ms ?? null))
  const bounds = () => {
    const all = tasks.flatMap((t) => [t.pixelogy_ms, refOf(t) ?? t.pixelogy_ms])
    const max = Math.max(...all)
    if (scale === 'linear') return { lo: 0, hi: max * 1.02 }
    return { lo: 10 ** Math.floor(Math.log10(Math.min(...all))), hi: 10 ** Math.ceil(Math.log10(max)) }
  }
  const position = (ms: number) => {
    const { lo, hi } = bounds()
    if (scale === 'linear') return clamp(ms / hi, 0, 1)
    return ms <= lo ? 0 : clamp(Math.log(ms / lo) / Math.log(hi / lo), 0, 1)
  }
  const lastFinish = () => Math.max(...tasks.flatMap((t) => [t.pixelogy_ms, refOf(t) ?? 0]))
  const timeAt = (p: number) => {
    const { lo, hi } = bounds()
    return scale === 'linear' ? p * hi : lo * (hi / lo) ** p
  }

  function axis(): void {
    const el = element(root, 'axis')
    el.textContent = ''
    const { lo, hi } = bounds()
    const ticks: number[] = []
    if (scale === 'log') for (let t = lo; t <= hi * 1.001; t *= 10) ticks.push(t)
    else {
      const rough = hi / 4
      const unit = 10 ** Math.floor(Math.log10(rough))
      const step = [1, 2, 5, 10].map((m) => m * unit).find((s) => s >= rough) ?? rough
      for (let t = 0; t <= hi; t += step) ticks.push(t)
    }
    for (const t of ticks) {
      const tick = document.createElement('span')
      tick.textContent =
        t === 0 ? '0' : t < 1000 ? `${Number(t.toPrecision(2))} ms` : `${Number((t / 1000).toPrecision(2))} s`
      tick.style.left = `${position(t) * 100}%`
      el.appendChild(tick)
    }
  }

  function render(progress: number): void {
    const now = timeAt(progress)
    // The clock stops when the last task finishes, not at the end of the axis.
    element(root, 'time').textContent = formatMs(Math.min(now, lastFinish()))
    for (const row of rows) {
      const ref = refOf(row.task)
      const own = row.task.pixelogy_ms
      row.own.style.setProperty('--at', String(position(Math.min(now, own))))
      row.ref.style.setProperty('--at', String(ref === null ? 0 : position(Math.min(now, ref))))
      row.ref.hidden = ref === null
      const ownDone = now >= own || progress >= 1
      const done = ref !== null && ownDone && (now >= ref || progress >= 1)
      row.own.classList.toggle('is-done', ownDone)
      row.ref.classList.toggle('is-done', ref !== null && (now >= ref || progress >= 1))
      row.li.classList.toggle('is-finished', done || (ref === null && ownDone))
      if (ref === null) {
        row.ratio.textContent = 'Not measured'
        row.ratio.className = 'is-none'
        row.times.textContent = `${formatMs(own)} vs no warm run`
        continue
      }
      const ratio = ref / own
      row.ratio.textContent =
        ratio >= 1 ? `${formatRatio(ratio)}× faster` : `${formatRatio(own / ref)}× slower`
      row.ratio.className = ratio >= 1.05 ? 'is-ok' : ratio >= 0.95 ? 'is-even' : 'is-warn'
      row.times.textContent = `${formatMs(own)} vs ${formatMs(ref)}`
    }
  }

  let frame = 0
  const stop = () => {
    if (frame) cancelAnimationFrame(frame)
    frame = 0
  }
  function replay(): void {
    stop()
    if (reducedMotion()) {
      render(1)
      return
    }
    const started = performance.now()
    const length = scale === 'log' ? 3600 : 5200
    const step = (t: number) => {
      const p = clamp((t - started) / length, 0, 1)
      render(p)
      frame = p < 1 ? requestAnimationFrame(step) : 0
    }
    frame = requestAnimationFrame(step)
  }

  function sync(): void {
    press(root, 'data-scale', scale)
    press(root, 'data-against', against)
    root.dataset.scale = scale
    element(root, 'key').textContent = against === 'fresh' ? 'Python, fresh process' : 'Python, already running'
    const measured = tasks.filter((t) => refOf(t) !== null)
    const slower = measured.filter((t) => (refOf(t) ?? 0) < t.pixelogy_ms).length
    element(root, 'note').textContent =
      against === 'fresh'
        ? 'Each time covers the whole run, including interpreter start-up and imports for Python.'
        : `Python start-up and imports are excluded, while Pixelogy still starts a new process. Python is faster on ${slower} of the ${measured.length} tasks with a warm measurement.`
    axis()
  }

  root.addEventListener('click', (event) => {
    const button = (event.target as HTMLElement).closest('button')
    if (!button) return
    if (button.dataset.scale) scale = button.dataset.scale === 'linear' ? 'linear' : 'log'
    else if (button.dataset.against) against = button.dataset.against === 'warm' ? 'warm' : 'fresh'
    sync()
    replay()
  })

  sync()
  render(1)
  let cancelView: () => void = () => undefined
  if (!reducedMotion()) cancelView = onFirstView(root, replay, 0.35)
  return {
    replay,
    destroy() {
      stop()
      cancelView()
      root.remove()
    },
  }
}
