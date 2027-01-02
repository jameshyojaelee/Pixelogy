/**
 * Motion primitives for the Pixelogy Guide Book.
 *
 * Every helper degrades to an instant state change when the reader prefers reduced motion or the
 * browser lacks the API. Nothing here hides content unless this module is running.
 */

type Dispose = () => void

/** Minimal structural type, so older DOM typings still compile. */
interface ViewTransitionLike {
  ready: Promise<unknown>
  finished: Promise<unknown>
}
type TransitionDocument = Document & {
  startViewTransition?: (update: () => void | Promise<void>) => ViewTransitionLike
}

const EASE_OUT = 'cubic-bezier(0.22, 0.8, 0.24, 1)'
const SELECTED =
  '[aria-pressed="true"], [aria-selected="true"], [aria-checked="true"], [aria-current="true"], .active'

export function reducedMotion(): boolean {
  return (
    typeof window !== 'undefined' &&
    typeof window.matchMedia === 'function' &&
    window.matchMedia('(prefers-reduced-motion: reduce)').matches
  )
}

/** Runs `fn` once, the first time `el` is at least `threshold` visible. Returns a cancel function. */
export function onFirstView(el: Element | null, fn: () => void, threshold = 0.25): Dispose {
  if (!el) return () => undefined
  if (typeof IntersectionObserver === 'undefined') {
    fn()
    return () => undefined
  }
  const io = new IntersectionObserver(
    (entries) => {
      if (!entries.some((entry) => entry.isIntersecting)) return
      io.disconnect()
      fn()
    },
    { threshold },
  )
  io.observe(el)
  return () => io.disconnect()
}

/* ---------------------------------------------------------------- segmented controls */

function attachThumb(group: HTMLElement): Dispose {
  if (group.dataset.thumbReady === '1') return () => undefined
  group.dataset.thumbReady = '1'

  const thumb = document.createElement('span')
  thumb.className = 'seg-thumb'
  thumb.setAttribute('aria-hidden', 'true')
  group.prepend(thumb)
  group.classList.add('has-thumb')

  let last = ''
  const place = () => {
    const active = group.querySelector<HTMLElement>(SELECTED)
    if (!active || active.offsetWidth === 0) {
      thumb.style.opacity = '0'
      last = ''
      return
    }
    const key = [active.offsetLeft, active.offsetTop, active.offsetWidth, active.offsetHeight].join()
    if (key === last) return
    const firstPlacement = last === ''
    last = key
    // The first placement must not slide in from the corner.
    if (firstPlacement && thumb.classList.contains('glide')) thumb.classList.remove('glide')
    thumb.style.opacity = '1'
    thumb.style.width = `${active.offsetWidth}px`
    thumb.style.height = `${active.offsetHeight}px`
    thumb.style.transform = `translate(${active.offsetLeft}px, ${active.offsetTop}px)`
    if (firstPlacement) {
      void thumb.offsetWidth
      if (!reducedMotion()) thumb.classList.add('glide')
    }
  }

  const mo = new MutationObserver((records) => {
    if (records.some((r) => r.target !== thumb)) place()
  })
  mo.observe(group, {
    subtree: true,
    childList: true,
    attributes: true,
    attributeFilter: ['aria-pressed', 'aria-selected', 'aria-checked', 'aria-current', 'class', 'hidden'],
  })
  const ro = typeof ResizeObserver === 'undefined' ? null : new ResizeObserver(place)
  ro?.observe(group)
  place()

  return () => {
    mo.disconnect()
    ro?.disconnect()
    thumb.remove()
    group.classList.remove('has-thumb')
    delete group.dataset.thumbReady
  }
}

/* ---------------------------------------------------------------- page chrome */

function trackScroll(): Dispose {
  const rails = Array.from(document.querySelectorAll<HTMLElement>('.progress-rail'))
  const links = Array.from(
    document.querySelectorAll<HTMLAnchorElement>('.topnav a[href^="#"], a[data-nav-link][href^="#"]'),
  )
  const sections = links
    .map((link) => document.getElementById(decodeURIComponent(link.hash.slice(1))))
    .filter((el, i, all): el is HTMLElement => el !== null && all.indexOf(el) === i)

  let frame = 0
  const update = () => {
    frame = 0
    const doc = document.documentElement
    const range = doc.scrollHeight - doc.clientHeight
    const progress = range > 0 ? Math.min(1, Math.max(0, window.scrollY / range)) : 0
    for (const rail of rails) rail.style.setProperty('--progress', progress.toFixed(4))

    if (links.length === 0) return
    const line = Math.min(180, doc.clientHeight * 0.3)
    let current = ''
    let best = -Infinity
    for (const section of sections) {
      const top = section.getBoundingClientRect().top
      if (top <= line && top > best) {
        best = top
        current = section.id
      }
    }
    for (const link of links) {
      const on = current !== '' && decodeURIComponent(link.hash.slice(1)) === current
      if (link.classList.contains('active') !== on) link.classList.toggle('active', on)
      if (on) link.setAttribute('aria-current', 'true')
      else link.removeAttribute('aria-current')
    }
  }
  const queue = () => {
    if (!frame) frame = requestAnimationFrame(update)
  }
  window.addEventListener('scroll', queue, { passive: true })
  window.addEventListener('resize', queue, { passive: true })
  update()
  return () => {
    window.removeEventListener('scroll', queue)
    window.removeEventListener('resize', queue)
    if (frame) cancelAnimationFrame(frame)
  }
}

function attachReveals(): Dispose {
  const items = Array.from(document.querySelectorAll<HTMLElement>('.reveal'))
  if (reducedMotion() || typeof IntersectionObserver === 'undefined') {
    for (const el of items) el.classList.add('in-view')
    return () => undefined
  }
  // `.reveal` only hides content under this class, so a script failure leaves the page readable.
  document.documentElement.classList.add('motion-ready')
  const io = new IntersectionObserver(
    (entries) => {
      for (const entry of entries) {
        // Anything already scrolled past is shown too, so jumping to an anchor leaves no gaps.
        if (!entry.isIntersecting && entry.boundingClientRect.top > 0) continue
        entry.target.classList.add('in-view')
        io.unobserve(entry.target)
      }
    },
    { rootMargin: '0px 0px -6% 0px', threshold: 0 },
  )
  for (const el of items) io.observe(el)
  return () => io.disconnect()
}

/**
 * Starts segmented-control thumbs, the scroll progress rail, active nav links and `.reveal`.
 * Segmented controls added to the page later are picked up automatically.
 */
export function initMotion(): Dispose {
  const thumbs = new Map<HTMLElement, Dispose>()
  const scan = (root: ParentNode) => {
    root.querySelectorAll<HTMLElement>('.segmented').forEach((group) => {
      if (!thumbs.has(group)) thumbs.set(group, attachThumb(group))
    })
  }
  scan(document)
  const mo = new MutationObserver((records) => {
    for (const record of records) {
      record.addedNodes.forEach((node) => {
        if (!(node instanceof HTMLElement)) return
        if (node.matches('.segmented') && !thumbs.has(node)) thumbs.set(node, attachThumb(node))
        scan(node)
      })
    }
    for (const [group, dispose] of thumbs) {
      if (group.isConnected) continue
      dispose()
      thumbs.delete(group)
    }
  })
  mo.observe(document.body, { childList: true, subtree: true })

  const stopScroll = trackScroll()
  const stopReveal = attachReveals()
  return () => {
    mo.disconnect()
    stopScroll()
    stopReveal()
    thumbs.forEach((dispose) => dispose())
    thumbs.clear()
  }
}

/* ---------------------------------------------------------------- FLIP filter */

const flipRuns = new WeakMap<HTMLElement, { ghosts: HTMLElement[]; animations: Animation[] }>()

const isShown = (el: HTMLElement) => el.isConnected && el.offsetWidth > 0 && el.offsetHeight > 0

/**
 * Animates a grid filter. `applyUpdate` changes which `items` are visible (hidden attribute, class
 * or reordering). Kept cards glide, new cards fade in, and removed cards leave a fading ghost.
 */
export function flipFilter(
  container: HTMLElement,
  items: Iterable<HTMLElement>,
  applyUpdate: () => void,
): void {
  const list = Array.from(items)
  const canAnimate = !reducedMotion() && typeof Element.prototype.animate === 'function'

  // Measure before cancelling, so an interrupted filter continues from where it is on screen.
  const before = new Map<HTMLElement, DOMRect>()
  if (canAnimate) {
    for (const el of list) if (isShown(el)) before.set(el, el.getBoundingClientRect())
  }
  const previous = flipRuns.get(container)
  previous?.animations.forEach((a) => a.cancel())
  previous?.ghosts.forEach((g) => g.remove())
  flipRuns.delete(container)

  if (!canAnimate) {
    applyUpdate()
    return
  }

  const snapshots = new Map<HTMLElement, HTMLElement>()
  for (const el of before.keys()) snapshots.set(el, el.cloneNode(true) as HTMLElement)
  applyUpdate()

  const run = { ghosts: [] as HTMLElement[], animations: [] as Animation[] }
  const frame = container.getBoundingClientRect()
  const viewport = window.innerHeight

  for (const el of list) {
    const from = before.get(el)
    const shown = isShown(el)
    if (shown && from) {
      const to = el.getBoundingClientRect()
      const dx = from.left - to.left
      const dy = from.top - to.top
      if (Math.abs(dx) < 1 && Math.abs(dy) < 1) continue
      run.animations.push(
        el.animate([{ transform: `translate(${dx}px, ${dy}px)` }, { transform: 'none' }], {
          duration: 340,
          easing: EASE_OUT,
        }),
      )
    } else if (shown) {
      run.animations.push(
        el.animate([{ opacity: 0, transform: 'scale(0.97)' }, { opacity: 1, transform: 'none' }], {
          duration: 260,
          easing: EASE_OUT,
        }),
      )
    } else if (from && from.bottom > 0 && from.top < viewport) {
      const ghost = snapshots.get(el)
      if (!ghost) continue
      ghost.removeAttribute('id')
      ghost.querySelectorAll('[id]').forEach((node) => node.removeAttribute('id'))
      ghost.removeAttribute('hidden')
      ghost.classList.add('flip-ghost')
      ghost.setAttribute('aria-hidden', 'true')
      ghost.setAttribute('inert', '')
      ghost.style.width = `${from.width}px`
      ghost.style.height = `${from.height}px`
      ghost.style.left = `${from.left - frame.left - container.clientLeft}px`
      ghost.style.top = `${from.top - frame.top - container.clientTop}px`
      container.appendChild(ghost)
      run.ghosts.push(ghost)
      const fade = ghost.animate(
        [{ opacity: 1, transform: 'none' }, { opacity: 0, transform: 'scale(0.96)' }],
        { duration: 200, easing: 'ease-out', fill: 'forwards' },
      )
      fade.onfinish = () => ghost.remove()
      run.animations.push(fade)
    }
  }
  flipRuns.set(container, run)
}

/* ---------------------------------------------------------------- view transitions */

/** Grows the incoming view from a point. Call from the `onReady` step of a view transition. */
export function circularReveal(x: number, y: number, duration = 460): void {
  const radius = Math.hypot(Math.max(x, innerWidth - x), Math.max(y, innerHeight - y))
  document.documentElement.animate(
    { clipPath: [`circle(0px at ${x}px ${y}px)`, `circle(${radius}px at ${x}px ${y}px)`] },
    { duration, easing: 'cubic-bezier(0.4, 0, 0.2, 1)', pseudoElement: '::view-transition-new(root)' },
  )
}

const activeTransitions = new Map<string, number>()

/**
 * Runs `update` inside a view transition, with `html.vt-<name>` set for its duration.
 * `runViewTransition('theme', …)` opens a circle from `#theme-toggle` unless `onReady` is given.
 * Without support, or under reduced motion, `update` runs at once. `onDone` always runs.
 */
export function runViewTransition(
  name: string,
  update: () => void,
  onReady?: () => void,
  onDone?: () => void,
): Promise<void> {
  const doc = document as TransitionDocument
  if (!doc.startViewTransition || reducedMotion() || document.visibilityState === 'hidden') {
    update()
    onDone?.()
    return Promise.resolve()
  }

  const root = document.documentElement
  const cls = `vt-${name}`
  activeTransitions.set(name, (activeTransitions.get(name) ?? 0) + 1)
  root.classList.add(cls)

  const transition = doc.startViewTransition(() => update())
  transition.ready.then(
    () => {
      if (onReady) {
        onReady()
      } else if (name === 'theme') {
        const box = document.getElementById('theme-toggle')?.getBoundingClientRect()
        circularReveal(box ? box.left + box.width / 2 : innerWidth - 48, box ? box.top + box.height / 2 : 28)
      }
    },
    () => undefined, // Skipped transitions still apply `update`.
  )
  const finish = () => {
    const left = (activeTransitions.get(name) ?? 1) - 1
    activeTransitions.set(name, left)
    if (left <= 0) root.classList.remove(cls)
    onDone?.()
  }
  return transition.finished.then(finish, finish)
}

/* ---------------------------------------------------------------- code highlighting */

const KEYWORDS = new Set(
  (
    'import from as def class return if elif else for while in not and or with try except finally raise ' +
    'lambda yield pass break continue None True False true false null const let var function new await ' +
    'async export macro then fi do done case esac set module load'
  ).split(' '),
)
const TOOLS = new Set(
  'pixelogy pixelogy-hpc npx npm node python python3 pip cargo brew curl sbatch srun claude git docker'.split(' '),
)

// Sticky patterns, tried in order. Left context is checked by hand because older WebKit builds
// reject lookbehind at parse time, which would take the whole module down.
const COMMENT = /(?:#|\/\/)[^\n]*/y
const STRING = /"""[\s\S]*?"""|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'/y
const FLAG = /--?[A-Za-z][\w-]*/y
const NUMBER = /\d+(?:\.\d+)?(?:e[+-]?\d+)?(?!\w)/y
const WORD = /[A-Za-z_][\w-]*/y
const PLAIN = /[\w/:@~-]+|[^]/y

const escapeHtml = (s: string) =>
  s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;')

const span = (cls: string, s: string) => `<span class="${cls}">${escapeHtml(s)}</span>`

/** Escapes `raw` and wraps CLI, Python, MCP/JSON and IJM tokens in `.tok-*` spans. */
export function highlightCode(raw: string): string {
  let out = ''
  let at = 0
  const take = (re: RegExp): string | null => {
    re.lastIndex = at
    return re.exec(raw)?.[0] ?? null
  }
  while (at < raw.length) {
    const before = at === 0 ? '\n' : raw.charAt(at - 1)
    const fresh = /[\s([{,;=:|]/.test(before)
    let text: string | null = null
    let cls = ''
    if (/\s/.test(before) && (text = take(COMMENT))) cls = 'tok-com'
    else if ((text = take(STRING))) cls = /^\s*:/.test(raw.slice(at + text.length)) ? 'tok-flg' : 'tok-str'
    else if (fresh && (text = take(FLAG))) cls = 'tok-flg'
    else if (!/[\w.]/.test(before) && (text = take(NUMBER))) cls = 'tok-num'
    else if (!/[\w./-]/.test(before) && (text = take(WORD))) {
      const next = raw.charAt(at + text.length)
      if (TOOLS.has(text) && next !== '/' && next !== '.') cls = 'tok-fn'
      else if (KEYWORDS.has(text)) cls = 'tok-kw'
      else if (next === '(') cls = 'tok-fn'
    } else if (before === '.' && (text = take(WORD))) {
      cls = raw.charAt(at + text.length) === '(' ? 'tok-fn' : ''
    } else text = take(PLAIN)
    const piece = text ?? raw.charAt(at)
    out += cls ? span(cls, piece) : escapeHtml(piece)
    at += piece.length
  }
  return out
}

/**
 * Replaces the code inside `el` and briefly washes the part of each line that changed.
 * Use it where a control rewrites a command.
 */
export function updateCode(el: HTMLElement, raw: string): void {
  const before = (el.textContent ?? '').split('\n')
  const isEdit = el.textContent !== ''
  el.innerHTML = raw
    .split('\n')
    .map((line, i) => {
      const old = before[i] ?? ''
      if (!isEdit || line === old || line === '') return highlightCode(line)
      const words = line.split(/(\s+)/)
      const oldWords = old.split(/(\s+)/)
      let a = 0
      while (a < words.length && words[a] === oldWords[a]) a += 1
      let b = 0
      while (
        b < words.length - a &&
        b < oldWords.length - a &&
        words[words.length - 1 - b] === oldWords[oldWords.length - 1 - b]
      )
        b += 1
      const mid = words.slice(a, words.length - b).join('')
      if (mid === '') return highlightCode(line)
      return (
        highlightCode(words.slice(0, a).join('')) +
        `<span class="diff-wash">${highlightCode(mid)}</span>` +
        highlightCode(words.slice(words.length - b).join(''))
      )
    })
    .join('\n')
}
