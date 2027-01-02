/**
 * Interactive controller for the Pixelogy v0.3.0 Guide Book.
 *
 * Wires the V1 optical instruments (hero plate, clipping/Hann pipeline demos, guardrail sandbox,
 * same-clock benchmark replay, motion primitives) with grounded content from data.ts, the
 * walkthrough Reader Drawer, Spotlight (Cmd/Ctrl+K) search, inline text highlighting, print
 * sheet mode, and offline media fallback.
 */

import {
  BENCHMARK_TABS,
  buildGuardrailCommand,
  CHOOSER_ROUTES,
  CLI_CATALOG,
  CLOCK_TASKS,
  FAQ_ITEMS,
  FORMAT_CATALOG,
  HONEST_TABLE_ROWS,
  INTEGRITY_RULES,
  MCP_CATALOG,
  MEDIA_CLIPS,
  MIGRATION_ROWS,
  MODEL_ZOO_CATALOG,
  PROOF_FIGURES,
  QUICKSTART_SURFACES,
  SHORTCUT_CATALOG,
  STARTER_FIXTURES,
  WALKTHROUGHS,
  type CatalogEntry,
  type CatalogTabId,
  type Walkthrough,
  type WalkthroughCategory,
} from './data'
import { initHeroPlate } from './hero-plate'
import {
  initGuardrailCanvas,
  initPipelineDemos,
  initSameClockReplay,
  type GuardrailAssay,
  type GuardrailFinding,
} from './interactive-labs'
import {
  flipFilter,
  highlightCode,
  initMotion,
  reducedMotion,
  runViewTransition,
  updateCode,
} from './motion'

/* ------------------------------------------------------------------ Helpers */

const esc = (s: string): string =>
  s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;')

function syncModalInert(): void {
  const readerBackdrop = document.getElementById('reader-backdrop')
  const spotBackdrop = document.getElementById('spotlight-backdrop')
  const readerOpen = Boolean(readerBackdrop && !readerBackdrop.hidden)
  const spotOpen = Boolean(spotBackdrop && !spotBackdrop.hidden)
  const anyOpen = readerOpen || spotOpen

  for (const el of [
    document.getElementById('top'),
    document.getElementById('guide-main'),
    document.querySelector<HTMLElement>('.guide-footer'),
  ]) {
    if (el) el.inert = anyOpen
  }

  if (readerBackdrop) {
    readerBackdrop.inert = spotOpen
  }
}

function syncRovingTabindex(container: HTMLElement | null, itemSelector: string): void {
  if (!container) return
  const items = Array.from(container.querySelectorAll<HTMLElement>(itemSelector))
  if (items.length === 0) return
  let activeIdx = items.findIndex((el) => el.getAttribute('aria-selected') === 'true')
  if (activeIdx < 0) activeIdx = 0
  items.forEach((el, idx) => {
    el.tabIndex = idx === activeIdx ? 0 : -1
  })
}

function wireRovingKeyboard(container: HTMLElement | null, itemSelector: string): void {
  if (!container || container.dataset.rovingWired === '1') return
  container.dataset.rovingWired = '1'
  container.addEventListener('keydown', (e) => {
    const items = Array.from(container.querySelectorAll<HTMLElement>(itemSelector))
    if (items.length === 0) return
    const target = (e.target as HTMLElement | null)?.closest<HTMLElement>(itemSelector)
    const idx = target ? items.indexOf(target) : -1
    if (idx < 0) return

    let nextIdx = -1
    if (e.key === 'ArrowRight' || e.key === 'ArrowDown') {
      nextIdx = (idx + 1) % items.length
    } else if (e.key === 'ArrowLeft' || e.key === 'ArrowUp') {
      nextIdx = (idx - 1 + items.length) % items.length
    } else if (e.key === 'Home') {
      nextIdx = 0
    } else if (e.key === 'End') {
      nextIdx = items.length - 1
    } else {
      return
    }

    e.preventDefault()
    const nextEl = items[nextIdx]
    if (!nextEl) return
    items.forEach((el, i) => {
      el.tabIndex = i === nextIdx ? 0 : -1
    })
    nextEl.focus()
    nextEl.click()
  })
}

function setRangeFill(input: HTMLInputElement): void {
  const lo = Number(input.min)
  const hi = Number(input.max)
  const val = Number(input.value)
  const pct = hi > lo ? (val - lo) / (hi - lo) : 0
  input.style.setProperty('--fill', String(Math.min(1, Math.max(0, pct))))
}

function wireCopyButtons(root: ParentNode = document): void {
  root.querySelectorAll<HTMLButtonElement>('.copy-btn').forEach((btn) => {
    if (btn.dataset.copyWired === '1') return
    btn.dataset.copyWired = '1'
    btn.addEventListener('click', async () => {
      const container = btn.closest('.code-card, .code-block')
      const text = container?.querySelector('pre')?.textContent?.trim() ?? ''
      if (!text) return
      const markCopied = () => {
        const prev = btn.dataset.origLabel ?? btn.textContent ?? 'Copy'
        btn.dataset.origLabel = prev
        btn.textContent = 'Copied!'
        btn.classList.add('copied')
        window.setTimeout(() => {
          btn.textContent = prev
          btn.classList.remove('copied')
        }, 1600)
      }
      try {
        await navigator.clipboard.writeText(text)
        markCopied()
      } catch {
        const ta = document.createElement('textarea')
        ta.value = text
        ta.setAttribute('readonly', '')
        ta.style.position = 'fixed'
        ta.style.opacity = '0'
        document.body.appendChild(ta)
        ta.select()
        document.execCommand('copy')
        ta.remove()
        markCopied()
      }
    })
  })
}

/* ------------------------------------------------------------------ Theme & Print */

function initTheme(): void {
  const root = document.documentElement
  const btn = document.getElementById('theme-toggle')

  const getTheme = (): 'light' | 'dark' =>
    root.getAttribute('data-theme') === 'light' ? 'light' : 'dark'

  const syncButton = () => {
    if (!btn) return
    const current = getTheme()
    btn.textContent = current === 'dark' ? 'Light' : 'Dark'
    btn.setAttribute(
      'aria-label',
      current === 'dark' ? 'Switch to Light Print theme' : 'Switch to Dark Studio theme',
    )
  }

  try {
    const saved = localStorage.getItem('pixelogy:guide-theme') ?? localStorage.getItem('theme')
    if (saved === 'light' || saved === 'dark') {
      root.setAttribute('data-theme', saved)
    } else if (!root.getAttribute('data-theme')) {
      root.setAttribute('data-theme', 'dark')
    }
  } catch {
    if (!root.getAttribute('data-theme')) root.setAttribute('data-theme', 'dark')
  }

  syncButton()

  btn?.addEventListener('click', () => {
    const next = getTheme() === 'dark' ? 'light' : 'dark'
    void runViewTransition('theme', () => {
      root.setAttribute('data-theme', next)
      try {
        localStorage.setItem('pixelogy:guide-theme', next)
      } catch {
        // Ignore storage restrictions
      }
      syncButton()
    })
  })
}

function initMobileMenu(): void {
  const btn = document.getElementById('menu-toggle')
  const nav = document.getElementById('guide-topnav')
  if (!btn || !nav) return

  const setOpen = (open: boolean) => {
    nav.classList.toggle('open', open)
    btn.setAttribute('aria-expanded', String(open))
  }

  btn.addEventListener('click', () => setOpen(!nav.classList.contains('open')))
  nav.querySelectorAll('a').forEach((link) => {
    link.addEventListener('click', () => setOpen(false))
  })
  window.addEventListener('keydown', (e) => {
    const proofDialog = document.getElementById('proof-dialog') as HTMLDialogElement | null
    if (proofDialog?.open) return
    if (e.key === 'Escape' && nav.classList.contains('open')) {
      setOpen(false)
      btn.focus()
    }
  })
}

function initPrintButtons(): void {
  const triggerPrint = (cheatsheetOnly: boolean) => {
    document.body.classList.toggle('print-cheatsheet', cheatsheetOnly)
    document.body.classList.toggle('print-cheatsheet-only', cheatsheetOnly)
    const cleanup = () => {
      document.body.classList.remove('print-cheatsheet', 'print-cheatsheet-only')
      window.removeEventListener('afterprint', cleanup)
    }
    window.addEventListener('afterprint', cleanup)
    window.print()
    window.setTimeout(cleanup, 1200)
  }

  document.querySelectorAll<HTMLButtonElement>('[data-action="print-full"]').forEach((btn) => {
    btn.addEventListener('click', () => triggerPrint(false))
  })
  document.querySelectorAll<HTMLButtonElement>('[data-action="print-cheatsheet"]').forEach((btn) => {
    btn.addEventListener('click', () => triggerPrint(true))
  })
}

/* ------------------------------------------------------------------ Media Theater */

function initMediaTheater(): void {
  const theater = document.getElementById('media-theater')
  const clipsList = document.getElementById('media-clips')
  const video = document.getElementById('media-video') as HTMLVideoElement | null
  const videoSrc = document.getElementById('media-video-src') as HTMLSourceElement | null
  const animImg = document.getElementById('media-anim') as HTMLImageElement | null
  const posterImg = document.getElementById('media-poster') as HTMLImageElement | null
  const caption = document.getElementById('media-caption')
  const staticToggle = document.getElementById('media-static-toggle') as HTMLButtonElement | null
  if (!theater || !clipsList || !video || !videoSrc || !animImg || !posterImg || !caption) return

  let activeId = MEDIA_CLIPS[0]!.id
  let forceStatic = reducedMotion()

  const markOffline = () => {
    theater.classList.add('is-offline')
  }

  const probeMediaAvailability = async (url: string): Promise<boolean> => {
    try {
      const res = await fetch(url, { method: 'HEAD' })
      return res.ok
    } catch {
      return false
    }
  }

  const syncStatic = () => {
    theater.classList.toggle('allow-motion', !forceStatic)
    if (staticToggle) {
      staticToggle.setAttribute('aria-pressed', String(forceStatic))
      staticToggle.textContent = 'Show static poster frame'
    }
    const clip = MEDIA_CLIPS.find((c) => c.id === activeId) ?? MEDIA_CLIPS[0]!
    if (forceStatic) {
      video.pause()
      video.hidden = true
      animImg.hidden = true
      posterImg.hidden = false
      posterImg.classList.remove('is-fallback')
    } else {
      posterImg.classList.add('is-fallback')
      posterImg.hidden = false
      if (clip.kind === 'video') {
        video.hidden = false
        animImg.hidden = true
      } else {
        video.pause()
        video.hidden = true
        if (animImg.getAttribute('src') !== clip.src) {
          animImg.src = clip.src
        }
        animImg.alt = clip.title
        animImg.hidden = false
      }
    }
  }

  const selectClip = (id: string) => {
    const clip = MEDIA_CLIPS.find((c) => c.id === id) ?? MEDIA_CLIPS[0]!
    activeId = clip.id
    theater.classList.remove('is-offline')

    clipsList.querySelectorAll<HTMLButtonElement>('.media-clip').forEach((btn) => {
      const on = btn.dataset.clipId === clip.id
      btn.setAttribute('aria-selected', String(on))
      btn.classList.toggle('active', on)
    })
    syncRovingTabindex(clipsList, '.media-clip')

    caption.textContent = clip.caption
    posterImg.src = clip.poster
    posterImg.alt = `${clip.title} poster frame`

    if (clip.kind === 'video') {
      if (videoSrc.getAttribute('src') !== clip.src) {
        videoSrc.setAttribute('src', clip.src)
        video.poster = clip.poster
        video.load()
      }
      animImg.hidden = true
      video.hidden = forceStatic
    } else {
      video.pause()
      video.hidden = true
      animImg.alt = clip.title
      if (!forceStatic) {
        animImg.src = clip.src
      } else {
        animImg.removeAttribute('src')
      }
      animImg.hidden = forceStatic
    }

    syncStatic()

    void probeMediaAvailability(clip.src).then((ok) => {
      if (!ok && activeId === clip.id) markOffline()
    })
  }

  video.addEventListener('error', markOffline)
  videoSrc.addEventListener('error', markOffline)
  animImg.addEventListener('error', () => {
    if (!forceStatic && animImg.getAttribute('src')) markOffline()
  })
  posterImg.addEventListener('error', () => {
    if (forceStatic) markOffline()
  })

  clipsList.innerHTML = MEDIA_CLIPS.map(
    (clip, idx) => `
      <li role="none">
        <button
          type="button"
          class="media-clip${idx === 0 ? ' active' : ''}"
          role="tab"
          aria-selected="${idx === 0 ? 'true' : 'false'}"
          data-clip-id="${esc(clip.id)}"
        >
          <strong>${esc(clip.title)}</strong>
          <small>${esc(clip.meta)}</small>
          <time>${esc(clip.badge)}</time>
        </button>
      </li>
    `,
  ).join('')

  clipsList.addEventListener('click', (event) => {
    const btn = (event.target as HTMLElement).closest<HTMLButtonElement>('.media-clip')
    if (!btn?.dataset.clipId) return
    selectClip(btn.dataset.clipId)
  })
  wireRovingKeyboard(clipsList, '.media-clip')

  staticToggle?.addEventListener('click', () => {
    forceStatic = !forceStatic
    syncStatic()
  })

  if (typeof window.matchMedia === 'function') {
    const mq = window.matchMedia('(prefers-reduced-motion: reduce)')
    mq.addEventListener('change', (event) => {
      forceStatic = event.matches
      syncStatic()
    })
  }

  selectClip(activeId)
}

/* ------------------------------------------------------------------ Quickstart Switcher */

function initQuickstart(): void {
  const tabs = document.getElementById('quickstart-tabs')
  const panel = document.getElementById('quickstart-panel')
  const fixturesTbody = document.getElementById('fixtures-tbody')

  if (fixturesTbody) {
    fixturesTbody.innerHTML = STARTER_FIXTURES.map(
      (f) => `
        <tr>
          <td><code>${esc(f.id)}</code></td>
          <td>${esc(f.modality)}</td>
          <td>${esc(f.scenario)}</td>
        </tr>
      `,
    ).join('')
  }

  if (!tabs || !panel) return

  tabs.innerHTML = QUICKSTART_SURFACES.map(
    (s, i) =>
      `<button type="button" role="tab" data-qs="${esc(s.id)}" aria-selected="${i === 0 ? 'true' : 'false'}">${esc(s.label)}</button>`,
  ).join('')

  const render = (id: string) => {
    const surface = QUICKSTART_SURFACES.find((s) => s.id === id) ?? QUICKSTART_SURFACES[0]!
    tabs.querySelectorAll<HTMLButtonElement>('[data-qs]').forEach((btn) => {
      btn.setAttribute('aria-selected', String(btn.dataset.qs === surface.id))
    })
    syncRovingTabindex(tabs, '[data-qs]')

    const noteHtml = surface.note
      ? `<div class="callout ${esc(surface.note.tone)}" style="margin-top: 16px"><div class="callout-title">${esc(surface.note.title)}</div><p>${esc(surface.note.body)}</p></div>`
      : ''

    panel.innerHTML = `
      <div>
        <p style="margin-bottom: 14px">${esc(surface.summary)}</p>
        <ol>${surface.steps.map((step) => `<li>${esc(step)}</li>`).join('')}</ol>
        ${noteHtml}
      </div>
      <div>
        ${surface.snippets
          .map(
            (sn) => `
              <div class="code-card">
                <div class="code-head">
                  <span>${esc(sn.title)}</span>
                  <button type="button" class="copy-btn">Copy</button>
                </div>
                <pre><code>${highlightCode(sn.code)}</code></pre>
              </div>
            `,
          )
          .join('')}
      </div>
    `
    wireCopyButtons(panel)
  }

  tabs.addEventListener('click', (e) => {
    const btn = (e.target as HTMLElement).closest<HTMLButtonElement>('[data-qs]')
    if (btn?.dataset.qs) render(btn.dataset.qs)
  })
  wireRovingKeyboard(tabs, '[data-qs]')

  render(QUICKSTART_SURFACES[0]!.id)
}

/* ------------------------------------------------------------------ Workflow Chooser */

function initChooser(openWalkthrough: (id: string) => void): void {
  const list = document.getElementById('chooser-options')
  const panel = document.getElementById('chooser-panel')
  if (!list || !panel) return

  list.innerHTML = CHOOSER_ROUTES.map(
    (r, idx) => `
      <li role="none">
        <button
          type="button"
          class="chooser-option${idx === 0 ? ' active' : ''}"
          role="option"
          aria-selected="${idx === 0 ? 'true' : 'false'}"
          data-route-id="${esc(r.id)}"
        >
          <strong>${esc(r.data)}</strong>
          <small>${esc(r.goal)}</small>
        </button>
      </li>
    `,
  ).join('')

  const select = (id: string) => {
    const route = CHOOSER_ROUTES.find((r) => r.id === id) ?? CHOOSER_ROUTES[0]!
    list.querySelectorAll<HTMLButtonElement>('.chooser-option').forEach((btn) => {
      const on = btn.dataset.routeId === route.id
      btn.setAttribute('aria-selected', String(on))
      btn.classList.toggle('active', on)
    })
    syncRovingTabindex(list, '.chooser-option')

    panel.innerHTML = `
      <div style="display: flex; flex-wrap: wrap; gap: 6px; align-items: center">
        <span class="badge teal">${esc(route.modeLabel)}</span>
        ${route.ruo ? '<span class="badge amber">Research Use Only (RUO)</span>' : ''}
      </div>
      <h3>${esc(route.data)}</h3>
      <p>${esc(route.why)}</p>
      <p><strong>Engine:</strong> ${esc(route.engineNote)}</p>
      <div class="code-card" style="margin: 0">
        <div class="code-head">
          <span>First command</span>
          <button type="button" class="copy-btn">Copy</button>
        </div>
        <pre><code>${highlightCode(route.command)}</code></pre>
      </div>
      <div style="display: flex; flex-wrap: wrap; gap: 10px">
        <button type="button" class="btn btn-primary" data-open-walkthrough="${esc(route.walkthroughId)}">
          Open Walkthrough Reader &rarr;
        </button>
        <a class="btn" href="#${esc(route.walkthroughId)}">Jump to card</a>
      </div>
    `
    wireCopyButtons(panel)
    panel
      .querySelector<HTMLButtonElement>('[data-open-walkthrough]')
      ?.addEventListener('click', () => openWalkthrough(route.walkthroughId))
  }

  list.addEventListener('click', (e) => {
    const btn = (e.target as HTMLElement).closest<HTMLButtonElement>('[data-route-id]')
    if (btn?.dataset.routeId) select(btn.dataset.routeId)
  })
  wireRovingKeyboard(list, '.chooser-option')

  select(CHOOSER_ROUTES[0]!.id)
}

/* ------------------------------------------------------------------ Walkthrough Cards & Thumbnails */

function renderThumbSvg(kind: Walkthrough['thumbKind']): string {
  switch (kind) {
    case 'blot':
      return `<svg viewBox="0 0 320 180" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
        <rect width="320" height="180" fill="#0d0e11"/>
        <rect x="24" y="22" width="272" height="136" rx="6" fill="#17191f" stroke="#2c303a"/>
        <g fill="#d4d7de" opacity="0.88">
          <rect x="44" y="64" width="24" height="9" rx="3"/><rect x="82" y="66" width="24" height="11" rx="3"/>
          <rect x="120" y="65" width="24" height="13" rx="3"/><rect x="158" y="63" width="24" height="15" rx="3"/>
          <rect x="234" y="66" width="24" height="10" rx="3"/>
        </g>
        <rect x="196" y="61" width="24" height="18" rx="3" fill="#ff00ff"/>
        <rect x="192" y="55" width="32" height="30" rx="4" fill="none" stroke="#ff8291" stroke-width="1.5"/>
        <g fill="#6b7280" opacity="0.7">
          <rect x="44" y="114" width="24" height="7" rx="2"/><rect x="82" y="114" width="24" height="7" rx="2"/>
          <rect x="120" y="114" width="24" height="7" rx="2"/><rect x="158" y="114" width="24" height="7" rx="2"/>
          <rect x="196" y="114" width="24" height="7" rx="2"/><rect x="234" y="114" width="24" height="7" rx="2"/>
        </g>
        <text x="208" y="47" text-anchor="middle" fill="#ff8291" font-size="10" font-family="ui-monospace,monospace">INT-001</text>
        <text x="44" y="146" fill="#999ba1" font-size="10" font-family="ui-monospace,monospace">TPN · Viterbi · PCHIP</text>
      </svg>`
    case 'gel':
      return `<svg viewBox="0 0 320 180" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
        <rect width="320" height="180" fill="#0b0d12"/>
        <g fill="#38bdf8" opacity="0.9">
          <rect x="34" y="34" width="20" height="4" rx="1"/><rect x="34" y="50" width="20" height="4" rx="1"/>
          <rect x="34" y="72" width="20" height="4" rx="1"/><rect x="34" y="100" width="20" height="4" rx="1"/>
          <rect x="34" y="132" width="20" height="4" rx="1"/>
        </g>
        <g fill="#53c69d">
          <rect x="78" y="54" width="26" height="6" rx="2"/><rect x="78" y="96" width="26" height="6" rx="2"/>
          <rect x="126" y="70" width="26" height="6" rx="2"/><rect x="174" y="46" width="26" height="6" rx="2"/>
          <rect x="174" y="104" width="26" height="6" rx="2"/><rect x="222" y="84" width="26" height="7" rx="2"/>
        </g>
        <text x="34" y="158" fill="#999ba1" font-size="10" font-family="ui-monospace,monospace">Ladder  EcoRI/BamHI  pStash :47851</text>
      </svg>`
    case 'confocal':
      return `<svg viewBox="0 0 320 180" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
        <rect width="320" height="180" fill="#090a0f"/>
        <circle cx="92" cy="84" r="30" fill="#38bdf8" opacity="0.22" stroke="#38bdf8" stroke-width="1.5"/>
        <circle cx="152" cy="68" r="26" fill="#53c69d" opacity="0.22" stroke="#53c69d" stroke-width="1.5"/>
        <circle cx="212" cy="98" r="32" fill="#e879f9" opacity="0.22" stroke="#e879f9" stroke-width="1.5"/>
        <circle cx="102" cy="78" r="3" fill="#facc15"/><circle cx="144" cy="72" r="3" fill="#facc15"/>
        <circle cx="204" cy="92" r="3" fill="#facc15"/><circle cx="222" cy="106" r="3" fill="#facc15"/>
        <rect x="18" y="138" width="284" height="24" rx="4" fill="#14161d" stroke="#262934"/>
        <line x1="18" y1="150" x2="302" y2="150" stroke="#38bdf8" stroke-width="1.5"/>
        <text x="26" y="132" fill="#999ba1" font-size="10" font-family="ui-monospace,monospace">16-bit Z-Stack · Coloc2 · 3D RL FFT</text>
      </svg>`
    case 'spatial':
      return `<svg viewBox="0 0 320 180" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
        <rect width="320" height="180" fill="#090a0f"/>
        <g opacity="0.85">
          <circle cx="72" cy="62" r="8" fill="#38bdf8"/><circle cx="94" cy="54" r="8" fill="#38bdf8"/>
          <circle cx="88" cy="78" r="8" fill="#38bdf8"/><circle cx="64" cy="84" r="8" fill="#38bdf8"/>
          <circle cx="164" cy="88" r="9" fill="#53c69d"/><circle cx="188" cy="76" r="9" fill="#53c69d"/>
          <circle cx="182" cy="104" r="9" fill="#53c69d"/><circle cx="212" cy="96" r="9" fill="#edb664"/>
          <circle cx="236" cy="74" r="9" fill="#edb664"/><circle cx="242" cy="104" r="9" fill="#e879f9"/>
        </g>
        <path d="M132 24 Q146 90 128 156" fill="none" stroke="#ff8291" stroke-width="1.6" stroke-dasharray="5 4"/>
        <text x="24" y="160" fill="#999ba1" font-size="10" font-family="ui-monospace,monospace">Visium / .h5ad · 16 ONNX · FlowCyto</text>
      </svg>`
    case 'pathology':
      return `<svg viewBox="0 0 320 180" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
        <rect width="320" height="180" fill="#17141a"/>
        <ellipse cx="110" cy="84" rx="68" ry="44" fill="#2a2235" stroke="#818cf8" stroke-width="1.4"/>
        <ellipse cx="222" cy="92" rx="58" ry="38" fill="#2a2235" stroke="#818cf8" stroke-width="1.4"/>
        <g fill="#a16207"><circle cx="88" cy="76" r="6"/><circle cx="116" cy="92" r="7"/><circle cx="208" cy="84" r="6"/><circle cx="238" cy="98" r="7"/></g>
        <g fill="#60a5fa"><circle cx="104" cy="64" r="5"/><circle cx="134" cy="80" r="5"/><circle cx="224" cy="76" r="5"/><circle cx="196" cy="102" r="5"/></g>
        <text x="24" y="160" fill="#edb664" font-size="10" font-family="ui-monospace,monospace">RUO · H-DAB Unmix · Ki-67 · SVS/NDPI</text>
      </svg>`
    case 'plates':
      return `<svg viewBox="0 0 320 180" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
        <rect width="320" height="180" fill="#0c0d11"/>
        <circle cx="96" cy="86" r="52" fill="#16181f" stroke="#38bdf8" stroke-width="1.5"/>
        <g fill="#53c69d"><circle cx="78" cy="68" r="4"/><circle cx="104" cy="64" r="5"/><circle cx="118" cy="88" r="4"/><circle cx="88" cy="102" r="5"/><circle cx="102" cy="112" r="3"/><circle cx="72" cy="90" r="3"/></g>
        <rect x="176" y="34" width="120" height="104" rx="6" fill="#16181f" stroke="#2d313d"/>
        <path d="M222 34 L228 138 M250 34 L244 138" stroke="#edb664" stroke-width="1.6" stroke-dasharray="4 3"/>
        <text x="24" y="162" fill="#999ba1" font-size="10" font-family="ui-monospace,monospace">Colony PE%/SF · ScratchSeg 0.913 IoU</text>
      </svg>`
    case 'live-em':
      return `<svg viewBox="0 0 320 180" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
        <rect width="320" height="180" fill="#0b0c10"/>
        <polyline points="24,116 56,112 78,52 104,88 136,108 168,112 198,46 228,84 264,108 296,112" fill="none" stroke="#53c69d" stroke-width="2"/>
        <polyline points="24,132 72,126 114,96 154,122 204,92 248,124 296,128" fill="none" stroke="#38bdf8" stroke-width="1.6" opacity="0.8"/>
        <text x="24" y="160" fill="#999ba1" font-size="10" font-family="ui-monospace,monospace">dF/F0 · LAP Tracks · Frangi · TEM g-Ratio</text>
      </svg>`
    case 'integrity':
      return `<svg viewBox="0 0 320 180" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
        <rect width="320" height="180" fill="#0b0c10"/>
        <rect x="24" y="28" width="118" height="106" rx="5" fill="#16181f" stroke="#2d313d"/>
        <rect x="178" y="28" width="118" height="106" rx="5" fill="#16181f" stroke="#2d313d"/>
        <rect x="46" y="54" width="54" height="54" fill="none" stroke="#ff8291" stroke-width="1.8"/>
        <rect x="206" y="60" width="54" height="54" fill="none" stroke="#ff8291" stroke-width="1.8"/>
        <line x1="100" y1="81" x2="206" y2="87" stroke="#ff8291" stroke-width="1.5" stroke-dasharray="4 4"/>
        <text x="160" y="158" text-anchor="middle" fill="#ff8291" font-size="10" font-family="ui-monospace,monospace">INT-009 · 8-Dihedral · 0.0% Clean FPR</text>
      </svg>`
    case 'ai-hpc':
      return `<svg viewBox="0 0 320 180" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
        <rect width="320" height="180" fill="#0b0c10"/>
        <rect x="22" y="34" width="96" height="44" rx="6" fill="#151923" stroke="#38bdf8"/>
        <text x="70" y="60" text-anchor="middle" fill="#f3f4f6" font-size="11" font-family="ui-monospace,monospace">58 MCP</text>
        <rect x="22" y="96" width="96" height="44" rx="6" fill="#151923" stroke="#53c69d"/>
        <text x="70" y="122" text-anchor="middle" fill="#f3f4f6" font-size="11" font-family="ui-monospace,monospace">Slurm HPC</text>
        <rect x="176" y="58" width="122" height="58" rx="6" fill="#11221e" stroke="#53c69d" stroke-width="1.6"/>
        <text x="237" y="84" text-anchor="middle" fill="#53c69d" font-size="11" font-family="ui-monospace,monospace">Privacy Shield</text>
        <text x="237" y="102" text-anchor="middle" fill="#999ba1" font-size="9.5" font-family="ui-monospace,monospace">Metrics-Only / Air</text>
        <path d="M118 56 L176 80 M118 118 L176 96" stroke="#38bdf8" stroke-width="1.5" stroke-dasharray="4 3"/>
      </svg>`
    case 'study':
      return `<svg viewBox="0 0 320 180" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
        <rect width="320" height="180" fill="#0b0c10"/>
        <rect x="30" y="30" width="260" height="114" rx="7" fill="#151820" stroke="#2f3442"/>
        <text x="48" y="58" fill="#53c69d" font-size="11" font-family="ui-monospace,monospace">cohort.pixelogy-study/</text>
        <text x="64" y="80" fill="#c4c5c8" font-size="10.5" font-family="ui-monospace,monospace">study.json (SHA-256 + BLAKE3)</text>
        <text x="64" y="100" fill="#38bdf8" font-size="10.5" font-family="ui-monospace,monospace">tables/nuclei.csv · masks/*.tif</text>
        <text x="64" y="120" fill="#edb664" font-size="10.5" font-family="ui-monospace,monospace">recipe.py · macro.ijm</text>
      </svg>`
  }
}

function initWalkthroughs(): {
  open: (id: string) => void
  close: (restoreFocus?: boolean) => void
  isOpen: () => boolean
  resetFilter: () => void
} {
  const grid = document.getElementById('walkthrough-grid')
  const filterBar = document.getElementById('walkthrough-filter-bar')
  const countEl = document.getElementById('walkthrough-count')

  const backdrop = document.getElementById('reader-backdrop')
  const titleEl = document.getElementById('reader-title')
  const surfaceTabs = document.getElementById('reader-surface-tabs')
  const closeBtn = document.getElementById('reader-close')
  const tocEl = document.getElementById('reader-toc')
  const contentEl = document.getElementById('reader-content')

  let currentWalkthrough: Walkthrough | null = null
  let currentSurface: 'studio' | 'cli' | 'python' | 'mcp' = 'studio'
  let lastTrigger: HTMLElement | null = null

  if (grid) {
    grid.innerHTML = WALKTHROUGHS.map(
      (w) => `
        <article class="vignette-card" id="${esc(w.id)}" data-category="${esc(w.category)}">
          <div class="vignette-thumb">${renderThumbSvg(w.thumbKind)}</div>
          <div class="vignette-body">
            <div style="display: flex; align-items: center; justify-content: space-between; gap: 8px">
              <span class="tag">${esc(w.modeTag)}</span>
              <span style="font-size: 12px; color: var(--muted)">${esc(w.readTime)}</span>
            </div>
            <h3>
              <button type="button" class="vignette-open" data-walkthrough-id="${esc(w.id)}">
                ${esc(w.title)}
              </button>
            </h3>
            <p>${esc(w.summary)}</p>
            <div class="vignette-meta">
              ${w.ruo ? '<span class="badge amber">RUO</span>' : ''}
              ${w.badges.map((b) => `<span class="badge">${esc(b)}</span>`).join('')}
            </div>
          </div>
        </article>
      `,
    ).join('')
  }

  const renderReaderBody = () => {
    if (!currentWalkthrough || !titleEl || !tocEl || !contentEl || !surfaceTabs) return
    const w = currentWalkthrough
    titleEl.textContent = w.title

    surfaceTabs.querySelectorAll<HTMLButtonElement>('[data-surface]').forEach((btn) => {
      btn.setAttribute('aria-selected', String(btn.dataset.surface === currentSurface))
    })
    syncRovingTabindex(surfaceTabs, '[data-surface]')

    const surfaceLabel =
      currentSurface === 'studio'
        ? 'Pixelogy Studio'
        : currentSurface === 'cli'
          ? 'pixelogy-hpc CLI'
          : currentSurface === 'python'
            ? 'Python / ImageJ Ejection'
            : 'MCP Tool Call'

    tocEl.innerHTML = `<ol>
      ${w.steps.map((s) => `<li><a href="#reader-${esc(s.id)}">${esc(s.title)}</a></li>`).join('')}
      <li><a href="#reader-recipe">Executable Recipe (${esc(surfaceLabel)})</a></li>
      <li><a href="#reader-output">Expected Output</a></li>
      <li><a href="#reader-pitfalls">Pitfalls &amp; Notes</a></li>
    </ol>`

    contentEl.innerHTML = `
      <div style="display: flex; flex-wrap: wrap; gap: 6px; align-items: center">
        <span class="badge teal">${esc(w.modeTag)}</span>
        ${w.ruo ? '<span class="badge amber">Research Use Only (RUO)</span>' : ''}
        ${w.badges.map((b) => `<span class="badge">${esc(b)}</span>`).join('')}
      </div>
      <p>${esc(w.summary)}</p>
      ${w.ruo ? '<div class="callout rose"><div class="callout-title">Research Use Only (RUO)</div><p>Not cleared for clinical diagnosis. CLI and MCP outputs embed mandatory <code>ruo_notice</code> tags.</p></div>' : ''}
      ${w.steps
        .map(
          (s) => `
            <h3 id="reader-${esc(s.id)}">${esc(s.title)}</h3>
            <p>${esc(s.body)}</p>
          `,
        )
        .join('')}
      <h3 id="reader-recipe">${esc(surfaceLabel)}</h3>
      <div class="code-card">
        <div class="code-head">
          <span>${esc(surfaceLabel)}</span>
          <button type="button" class="copy-btn">Copy</button>
        </div>
        <pre><code>${highlightCode(w.code[currentSurface])}</code></pre>
      </div>
      <h3 id="reader-output">Expected Output</h3>
      <div class="callout teal"><div class="callout-title">Verified Output Contract</div><p>${esc(w.expectedOutput)}</p></div>
      <h3 id="reader-pitfalls">Common Pitfalls &amp; Notes</h3>
      <ul>${w.pitfalls.map((p) => `<li>${esc(p)}</li>`).join('')}</ul>
    `
    wireCopyButtons(contentEl)
  }

  const open = (id: string) => {
    const w = WALKTHROUGHS.find((item) => item.id === id)
    if (!w || !backdrop) return
    if (backdrop.hidden) {
      lastTrigger = document.activeElement as HTMLElement | null
    }
    currentWalkthrough = w
    void runViewTransition('reader', () => {
      renderReaderBody()
      backdrop.hidden = false
      syncModalInert()
      if (contentEl) contentEl.scrollTop = 0
    }).then(() => {
      closeBtn?.focus({ preventScroll: true })
    })
  }

  const close = (restoreFocus = true) => {
    if (!backdrop || backdrop.hidden) return
    void runViewTransition('reader', () => {
      backdrop.hidden = true
      currentWalkthrough = null
      syncModalInert()
    }).then(() => {
      if (restoreFocus) lastTrigger?.focus({ preventScroll: true })
    })
  }

  const resetFilter = () => {
    if (!filterBar || !grid) return
    filterBar.querySelectorAll<HTMLButtonElement>('[data-filter]').forEach((chip) => {
      chip.setAttribute('aria-pressed', String(chip.dataset.filter === 'all'))
    })
    const cards = Array.from(grid.querySelectorAll<HTMLElement>('.vignette-card'))
    for (const card of cards) card.hidden = false
    if (countEl) countEl.textContent = `Showing ${cards.length} of ${cards.length}`
  }

  grid?.addEventListener('click', (e) => {
    const btn = (e.target as HTMLElement).closest<HTMLButtonElement>('[data-walkthrough-id]')
    if (btn?.dataset.walkthroughId) open(btn.dataset.walkthroughId)
  })

  surfaceTabs?.addEventListener('click', (e) => {
    const btn = (e.target as HTMLElement).closest<HTMLButtonElement>('[data-surface]')
    const next = btn?.dataset.surface as 'studio' | 'cli' | 'python' | 'mcp' | undefined
    if (!next) return
    currentSurface = next
    renderReaderBody()
  })
  wireRovingKeyboard(surfaceTabs, '[data-surface]')
  syncRovingTabindex(surfaceTabs, '[data-surface]')

  closeBtn?.addEventListener('click', () => close(true))
  backdrop?.addEventListener('click', (e) => {
    if (e.target === backdrop) close(true)
  })

  // FLIP category filter
  filterBar?.addEventListener('click', (e) => {
    const btn = (e.target as HTMLElement).closest<HTMLButtonElement>('[data-filter]')
    const cat = btn?.dataset.filter as WalkthroughCategory | undefined
    if (!cat || !grid) return

    filterBar.querySelectorAll<HTMLButtonElement>('[data-filter]').forEach((chip) => {
      chip.setAttribute('aria-pressed', String(chip.dataset.filter === cat))
    })

    const cards = Array.from(grid.querySelectorAll<HTMLElement>('.vignette-card'))
    flipFilter(grid, cards, () => {
      let shown = 0
      for (const card of cards) {
        const match = cat === 'all' || card.dataset.category === cat
        card.hidden = !match
        if (match) shown += 1
      }
      if (countEl) countEl.textContent = `Showing ${shown} of ${cards.length}`
    })
  })

  return {
    open,
    close,
    isOpen: () => Boolean(backdrop && !backdrop.hidden),
    resetFilter,
  }
}

/* ------------------------------------------------------------------ Guardrail Lab & Rules Table */

function initGuardrailLab(): void {
  const rulesTbody = document.getElementById('integrity-rules-tbody')
  if (rulesTbody) {
    rulesTbody.innerHTML = INTEGRITY_RULES.map(
      (r) => `
        <tr>
          <th scope="row"><code>${esc(r.id)}</code></th>
          <td><strong>${esc(r.check)}</strong></td>
          <td>${esc(r.detail)}</td>
        </tr>
      `,
    ).join('')
  }

  const canvas = document.getElementById('guardrail-canvas') as HTMLCanvasElement | null
  const feedEl = document.getElementById('guardrail-feed')
  const cliEl = document.getElementById('guardrail-cli')
  const assayTabs = document.getElementById('guardrail-assay-tabs')

  const inExposure = document.getElementById('in-exposure') as HTMLInputElement | null
  const outExposure = document.getElementById('out-exposure')
  const inGamma = document.getElementById('in-gamma') as HTMLInputElement | null
  const outGamma = document.getElementById('out-gamma')
  const inSplice = document.getElementById('in-splice-divider') as HTMLInputElement | null
  const inDuplicated = document.getElementById('in-duplicated') as HTMLInputElement | null
  const inThreshold = document.getElementById('in-threshold') as HTMLInputElement | null
  const outThreshold = document.getElementById('out-threshold')
  const inSeedDist = document.getElementById('in-seed-dist') as HTMLInputElement | null
  const outSeedDist = document.getElementById('out-seed-dist')
  const inAirGapped = document.getElementById('in-airgapped') as HTMLInputElement | null

  const ctrlMap: Record<GuardrailAssay, HTMLElement | null> = {
    blot: document.getElementById('ctrl-blot'),
    splice: document.getElementById('ctrl-splice'),
    duplication: document.getElementById('ctrl-duplication'),
    nuclei: document.getElementById('ctrl-nuclei'),
  }

  let assay: GuardrailAssay = 'blot'

  const getState = () => ({
    assay,
    exposure: Number(inExposure?.value ?? 1),
    gamma: Number(inGamma?.value ?? 1),
    spliceDivider: Boolean(inSplice?.checked),
    duplicated: Boolean(inDuplicated?.checked ?? true),
    threshold: Number(inThreshold?.value ?? 0.34),
    seedDistance: Number(inSeedDist?.value ?? 10),
    airGapped: Boolean(inAirGapped?.checked ?? true),
  })

  const renderFindings = (findings: GuardrailFinding[]) => {
    if (!feedEl) return
    feedEl.innerHTML = findings
      .map((f) => {
        const cls = f.level === 'fail' ? 'is-fail' : f.level === 'warn' ? 'is-warn' : 'is-ok'
        const label = f.rule ?? (f.level === 'pass' ? 'OK' : 'NOTE')
        return `<li class="${cls}"><span>${esc(label)}</span><span>${esc(f.message)}</span></li>`
      })
      .join('')
  }

  const lab = initGuardrailCanvas(canvas, getState)

  const sync = () => {
    const st = getState()
    if (inExposure) setRangeFill(inExposure)
    if (outExposure) outExposure.textContent = `${st.exposure.toFixed(2)}×`
    if (inGamma) setRangeFill(inGamma)
    if (outGamma) outGamma.textContent = st.gamma.toFixed(2)
    if (inThreshold) setRangeFill(inThreshold)
    if (outThreshold) outThreshold.textContent = st.threshold.toFixed(2)
    if (inSeedDist) setRangeFill(inSeedDist)
    if (outSeedDist) outSeedDist.textContent = `${Math.round(st.seedDistance)} px`

    for (const key of ['blot', 'splice', 'duplication', 'nuclei'] as const) {
      const el = ctrlMap[key]
      if (el) el.hidden = key !== assay
    }

    assayTabs?.querySelectorAll<HTMLButtonElement>('[data-assay]').forEach((btn) => {
      btn.setAttribute('aria-pressed', String(btn.dataset.assay === assay))
    })

    const findings = lab.update(st)
    renderFindings(findings)
    if (cliEl) updateCode(cliEl, buildGuardrailCommand(st))
  }

  assayTabs?.addEventListener('click', (e) => {
    const btn = (e.target as HTMLElement).closest<HTMLButtonElement>('[data-assay]')
    const next = btn?.dataset.assay as GuardrailAssay | undefined
    if (!next) return
    assay = next
    sync()
  })

  for (const input of [inExposure, inGamma, inSplice, inDuplicated, inThreshold, inSeedDist, inAirGapped]) {
    input?.addEventListener('input', sync)
    input?.addEventListener('change', sync)
  }

  sync()
}

/* ------------------------------------------------------------------ Benchmarks & Proofs */

function initBenchmarks(): void {
  const tabs = document.getElementById('bench-tabs')
  const metricNote = document.getElementById('bench-metric-note')
  const rowsEl = document.getElementById('bench-rows')
  const footEl = document.getElementById('bench-foot')
  const clockHost = document.getElementById('same-clock-host')
  const proofGrid = document.getElementById('proof-grid')

  const dialog = document.getElementById('proof-dialog') as HTMLDialogElement | null
  const dialogTitle = document.getElementById('proof-dialog-title')
  const dialogImg = document.getElementById('proof-dialog-img') as HTMLImageElement | null
  const dialogCaption = document.getElementById('proof-dialog-caption')
  const dialogClose = document.getElementById('proof-dialog-close')

  if (tabs && rowsEl && footEl) {
    tabs.innerHTML = BENCHMARK_TABS.map(
      (t, i) =>
        `<button type="button" role="tab" data-bench="${esc(t.id)}" aria-selected="${i === 0 ? 'true' : 'false'}">${esc(t.label)}</button>`,
    ).join('')

    const renderTab = (id: string) => {
      const tab = BENCHMARK_TABS.find((t) => t.id === id) ?? BENCHMARK_TABS[0]!
      tabs.querySelectorAll<HTMLButtonElement>('[data-bench]').forEach((btn) => {
        btn.setAttribute('aria-selected', String(btn.dataset.bench === tab.id))
      })
      syncRovingTabindex(tabs, '[data-bench]')
      if (metricNote) metricNote.textContent = tab.metricNote
      rowsEl.innerHTML = tab.rows
        .map(
          (row) => `
            <li class="bench-row${row.isPixelogy ? ' is-pixelogy' : ''}">
              <div>
                <strong>${esc(row.label)}</strong>
                <small>${esc(row.sub)}</small>
              </div>
              <div class="bench-bar" style="--value: ${Math.min(1, Math.max(0.02, row.fraction)).toFixed(4)}"></div>
              <output class="bench-value">${esc(row.valueText)}</output>
            </li>
          `,
        )
        .join('')
      footEl.textContent = tab.footnote
    }

    tabs.addEventListener('click', (e) => {
      const btn = (e.target as HTMLElement).closest<HTMLButtonElement>('[data-bench]')
      if (btn?.dataset.bench) renderTab(btn.dataset.bench)
    })
    wireRovingKeyboard(tabs, '[data-bench]')

    renderTab(BENCHMARK_TABS[0]!.id)
  }

  initSameClockReplay(clockHost, CLOCK_TASKS)

  if (proofGrid) {
    proofGrid.innerHTML = PROOF_FIGURES.map(
      (fig) => `
        <button type="button" class="proof-thumb" data-proof-id="${esc(fig.id)}">
          <img src="${esc(fig.src)}" alt="${esc(fig.title)}" decoding="async" />
          <strong>${esc(fig.title)}</strong>
          <small style="color: var(--muted)">${esc(fig.caption)}</small>
        </button>
      `,
    ).join('')

    proofGrid.querySelectorAll<HTMLImageElement>('img').forEach((img) => {
      img.addEventListener('error', () => {
        const card = img.closest<HTMLButtonElement>('.proof-thumb')
        if (card) {
          img.hidden = true
          card.disabled = true
          const note = document.createElement('span')
          note.className = 'badge'
          note.textContent = 'High-res PNG staged on GitHub Pages'
          card.prepend(note)
        }
      })
    })

    proofGrid.addEventListener('click', (e) => {
      const btn = (e.target as HTMLElement).closest<HTMLButtonElement>('[data-proof-id]')
      if (!btn || btn.disabled) return
      const fig = PROOF_FIGURES.find((f) => f.id === btn.dataset.proofId)
      if (!fig || !dialog || !dialogTitle || !dialogImg || !dialogCaption) return
      dialogTitle.textContent = fig.title
      dialogImg.src = fig.src
      dialogImg.alt = fig.title
      dialogCaption.textContent = fig.caption
      dialog.showModal()
    })

    dialogClose?.addEventListener('click', () => dialog?.close())
    dialog?.addEventListener('click', (e) => {
      if (e.target === dialog) dialog.close()
    })
  }
}

/* ------------------------------------------------------------------ Reference Catalog, Tables & FAQ */

const CATALOG_MAP: Record<CatalogTabId, readonly CatalogEntry[]> = {
  cli: CLI_CATALOG,
  mcp: MCP_CATALOG,
  models: MODEL_ZOO_CATALOG,
  formats: FORMAT_CATALOG,
  shortcuts: SHORTCUT_CATALOG,
}

function initReferenceAndTables(): { selectCatalogTab: (tab: CatalogTabId, query?: string) => void } {
  const honestTbody = document.getElementById('honest-tbody')
  if (honestTbody) {
    honestTbody.innerHTML = HONEST_TABLE_ROWS.map(
      (r) => `
        <tr>
          <th>${esc(r.situation)}</th>
          <td>${esc(r.useInstead)}</td>
          <td>${esc(r.reason)}</td>
        </tr>
      `,
    ).join('')
  }

  const migrationTbody = document.getElementById('migration-tbody')
  if (migrationTbody) {
    migrationTbody.innerHTML = MIGRATION_ROWS.map(
      (r) => `
        <tr>
          <th>${esc(r.legacy)}</th>
          <td><strong>${esc(r.pixelogy)}</strong></td>
          <td>${esc(r.detail)}</td>
        </tr>
      `,
    ).join('')
  }

  const faqList = document.getElementById('faq-list')
  if (faqList) {
    faqList.innerHTML = FAQ_ITEMS.map(
      (f) => `
        <details>
          <summary>${esc(f.q)}</summary>
          <p>${esc(f.a)}</p>
        </details>
      `,
    ).join('')
  }

  const tabs = document.getElementById('catalog-tabs')
  const searchInput = document.getElementById('catalog-search') as HTMLInputElement | null
  const countEl = document.getElementById('catalog-count')
  const listEl = document.getElementById('catalog-list')

  let activeTab: CatalogTabId = 'cli'

  const render = () => {
    if (!listEl) return
    const items = CATALOG_MAP[activeTab]
    const q = (searchInput?.value ?? '').trim().toLowerCase()
    const terms = q ? q.split(/\s+/).filter(Boolean) : []

    const matched =
      terms.length === 0
        ? items
        : items.filter((item) => {
            const hay = `${item.code} ${item.title} ${item.meta} ${item.desc}`.toLowerCase()
            return terms.every((t) => hay.includes(t))
          })

    tabs?.querySelectorAll<HTMLButtonElement>('[data-cat]').forEach((btn) => {
      btn.setAttribute('aria-selected', String(btn.dataset.cat === activeTab))
    })
    syncRovingTabindex(tabs, '[data-cat]')

    if (countEl) countEl.textContent = `${matched.length} of ${items.length}`

    if (matched.length === 0) {
      listEl.innerHTML = `<li class="catalog-item"><strong>No matching entries</strong><span>Try clearing the catalog filter or searching with ⌘K Spotlight.</span></li>`
      return
    }

    listEl.innerHTML = matched
      .map(
        (item) => `
          <li class="catalog-item" style="min-width: 0; max-width: 100%">
            <code style="min-width: 0; max-width: 100%">${esc(item.code)}</code>
            <div style="display: flex; flex-wrap: wrap; gap: 6px; align-items: center; min-width: 0">
              <strong>${esc(item.title)}</strong>
              <span class="badge">${esc(item.meta)}</span>
            </div>
            <span style="min-width: 0; overflow-wrap: anywhere">${esc(item.desc)}</span>
          </li>
        `,
      )
      .join('')
  }

  tabs?.addEventListener('click', (e) => {
    const btn = (e.target as HTMLElement).closest<HTMLButtonElement>('[data-cat]')
    const next = btn?.dataset.cat as CatalogTabId | undefined
    if (!next) return
    activeTab = next
    render()
  })
  wireRovingKeyboard(tabs, '[data-cat]')

  searchInput?.addEventListener('input', render)
  render()

  return {
    selectCatalogTab(tab, query = '') {
      activeTab = tab
      if (searchInput) searchInput.value = query
      render()
    },
  }
}

/* ------------------------------------------------------------------ Inline Page Search (#guide-search + mark.px-mark) */

function initInlineSearch(): { reset: () => void; hasQuery: () => boolean } {
  const input = document.getElementById('guide-search') as HTMLInputElement | null
  const wrap = document.getElementById('guide-search-wrap')
  const clearBtn = document.getElementById('guide-search-clear')
  const bar = document.getElementById('guide-search-bar')
  const summary = document.getElementById('guide-search-summary')
  const chips = document.getElementById('guide-search-chips')
  const resetBtn = document.getElementById('guide-search-reset')
  const sections = Array.from(document.querySelectorAll<HTMLElement>('section.searchable-section[id]'))

  const clearMarks = () => {
    document.querySelectorAll('mark.px-mark').forEach((mark) => {
      const parent = mark.parentNode
      if (!parent) return
      parent.replaceChild(document.createTextNode(mark.textContent ?? ''), mark)
      parent.normalize()
    })
  }

  const highlightElement = (el: HTMLElement, terms: string[]): number => {
    if (terms.length === 0) return 0
    let count = 0
    const escaped = terms.map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'))
    const regex = new RegExp(`(${escaped.join('|')})`, 'gi')
    const walker = document.createTreeWalker(el, NodeFilter.SHOW_TEXT, {
      acceptNode(node) {
        if (!node.nodeValue || !node.nodeValue.trim()) return NodeFilter.FILTER_REJECT
        const parentEl = node.parentElement
        if (!parentEl) return NodeFilter.FILTER_REJECT
        const tag = parentEl.nodeName
        if (
          tag === 'SCRIPT' ||
          tag === 'STYLE' ||
          tag === 'BUTTON' ||
          tag === 'MARK' ||
          tag === 'TEXT' ||
          tag === 'CODE' ||
          parentEl.closest('svg, canvas, .segmented')
        ) {
          return NodeFilter.FILTER_REJECT
        }
        return regex.test(node.nodeValue) ? NodeFilter.FILTER_ACCEPT : NodeFilter.FILTER_REJECT
      },
    })

    const nodes: Text[] = []
    let current = walker.nextNode()
    while (current) {
      nodes.push(current as Text)
      current = walker.nextNode()
    }

    for (const textNode of nodes) {
      const val = textNode.nodeValue ?? ''
      regex.lastIndex = 0
      const frag = document.createDocumentFragment()
      let lastIdx = 0
      let match = regex.exec(val)
      while (match !== null) {
        if (match.index > lastIdx) frag.appendChild(document.createTextNode(val.slice(lastIdx, match.index)))
        const mark = document.createElement('mark')
        mark.className = 'px-mark'
        mark.textContent = match[0]
        frag.appendChild(mark)
        count += 1
        lastIdx = match.index + match[0].length
        if (match.index === regex.lastIndex) regex.lastIndex += 1
        match = regex.exec(val)
      }
      if (lastIdx < val.length) frag.appendChild(document.createTextNode(val.slice(lastIdx)))
      textNode.parentNode?.replaceChild(frag, textNode)
    }
    return count
  }

  const run = (raw: string) => {
    clearMarks()
    const q = raw.trim()
    wrap?.classList.toggle('has-query', q.length > 0)

    if (!q) {
      sections.forEach((sec) => sec.classList.remove('search-hidden'))
      bar?.classList.remove('visible')
      return
    }

    const terms = q
      .toLowerCase()
      .split(/\s+/)
      .filter((t) => t.length > 0)

    const hits: Array<{ id: string; title: string }> = []
    let totalMarks = 0

    for (const sec of sections) {
      const text = (sec.textContent ?? '').toLowerCase()
      const ok = terms.every((t) => text.includes(t))
      sec.classList.toggle('search-hidden', !ok)
      if (!ok) continue
      totalMarks += highlightElement(sec, terms)
      hits.push({ id: sec.id, title: sec.dataset.sectionTitle ?? sec.id })
    }

    if (bar && summary && chips) {
      bar.classList.add('visible')
      chips.textContent = ''
      if (hits.length === 0) {
        summary.textContent = `No sections match "${q}". Try Spotlight (⌘K) to search all 58 MCP tools and 16 ONNX packs.`
      } else {
        const count = Math.max(totalMarks, hits.length)
        summary.textContent = `Found ${count} match${count === 1 ? '' : 'es'} across ${hits.length} section${hits.length === 1 ? '' : 's'} for "${q}":`
        for (const hit of hits) {
          const a = document.createElement('a')
          a.className = 'search-chip'
          a.href = `#${hit.id}`
          a.textContent = hit.title
          chips.appendChild(a)
        }
      }
    }
  }

  const reset = () => {
    if (input) input.value = ''
    run('')
  }

  input?.addEventListener('input', () => run(input.value))
  clearBtn?.addEventListener('click', () => {
    reset()
    input?.focus()
  })
  resetBtn?.addEventListener('click', reset)

  return {
    reset,
    hasQuery: () => Boolean(input && input.value.trim().length > 0),
  }
}

/* ------------------------------------------------------------------ Cmd/Ctrl+K Spotlight */

interface SpotlightItem {
  readonly title: string
  readonly subtitle: string
  readonly kind: string
  readonly search: string
  readonly action: () => void
}

function initSpotlight(
  openWalkthrough: (id: string) => void,
  selectCatalogTab: (tab: CatalogTabId, query?: string) => void,
  closeReader: (restoreFocus?: boolean) => void,
  isReaderOpen: () => boolean,
  inlineSearch: { reset: () => void; hasQuery: () => boolean },
): void {
  const trigger = document.getElementById('spotlight-trigger')
  const backdrop = document.getElementById('spotlight-backdrop')
  const input = document.getElementById('spotlight-input') as HTMLInputElement | null
  const resultsEl = document.getElementById('spotlight-results')
  if (!backdrop || !input || !resultsEl) return

  const jumpTo = (hash: string) => {
    if (isReaderOpen()) closeReader(false)
    inlineSearch.reset()
    const id = hash.replace(/^#/, '')
    const el = document.getElementById(id)
    if (el) el.scrollIntoView({ behavior: reducedMotion() ? 'auto' : 'smooth' })
    history.replaceState(null, '', `#${id}`)
  }

  const items: SpotlightItem[] = [
    ...WALKTHROUGHS.map((w) => ({
      title: w.title,
      subtitle: `${w.modeTag} · ${w.summary}`,
      kind: 'Walkthrough',
      search: `${w.id} ${w.title} ${w.modeTag} ${w.summary} ${w.badges.join(' ')}`.toLowerCase(),
      action: () => openWalkthrough(w.id),
    })),
    ...INTEGRITY_RULES.map((r) => ({
      title: `${r.id}: ${r.check}`,
      subtitle: r.detail,
      kind: 'Integrity',
      search: `${r.id} ${r.check} ${r.detail}`.toLowerCase(),
      action: () => jumpTo('integrity-rules'),
    })),
    ...MODEL_ZOO_CATALOG.map((m) => ({
      title: m.title,
      subtitle: `${m.code} · ${m.meta}`,
      kind: 'ONNX Pack',
      search: `${m.code} ${m.title} ${m.meta} ${m.desc}`.toLowerCase(),
      action: () => {
        selectCatalogTab('models', m.code)
        jumpTo('reference')
      },
    })),
    ...MCP_CATALOG.map((t) => ({
      title: t.code,
      subtitle: `${t.title} — ${t.desc}`,
      kind: 'MCP Tool',
      search: `${t.code} ${t.title} ${t.meta} ${t.desc}`.toLowerCase(),
      action: () => {
        selectCatalogTab('mcp', t.code)
        jumpTo('reference')
      },
    })),
    ...CLI_CATALOG.map((c) => ({
      title: c.code,
      subtitle: c.desc,
      kind: 'CLI',
      search: `${c.code} ${c.title} ${c.meta} ${c.desc}`.toLowerCase(),
      action: () => {
        selectCatalogTab('cli', c.title)
        jumpTo('reference')
      },
    })),
    ...FORMAT_CATALOG.map((f) => ({
      title: f.code,
      subtitle: `${f.title} (${f.meta}) — ${f.desc}`,
      kind: 'Format',
      search: `${f.code} ${f.title} ${f.meta} ${f.desc}`.toLowerCase(),
      action: () => {
        selectCatalogTab('formats', f.title)
        jumpTo('reference')
      },
    })),
    {
      title: '1-Page Printable Lab Cheat Sheet',
      subtitle: 'Shortcuts, INT-001..011, CLI & BioSuite ports on US Letter / A4',
      kind: 'Section',
      search: 'cheat sheet print pdf shortcuts hotkeys lab card'.toLowerCase(),
      action: () => jumpTo('cheatsheet'),
    },
    {
      title: 'Audited v0.3.0 Benchmarks & Same-Clock Replay',
      subtitle: 'BBBC039, BBBC038, DeepLIIF Ki-67, 3D BBBC024, Forensics & 1T CPU speedups',
      kind: 'Section',
      search: 'benchmarks accuracy bbbc039 bbbc038 bbbc024 deepliif ki-67 speedup clock'.toLowerCase(),
      action: () => jumpTo('benchmarks'),
    },
    {
      title: 'Assay & Integrity Guardrail Lab',
      subtitle: 'Interactive INT-001, INT-002, INT-004, INT-009 & Nuclei Seed simulator',
      kind: 'Interactive',
      search: 'guardrail lab sandbox saturation splice duplicate nuclei'.toLowerCase(),
      action: () => jumpTo('guardrail-lab'),
    },
  ]

  let filtered: SpotlightItem[] = items.slice(0, 14)
  let selectedIndex = 0
  let lastFocused: HTMLElement | null = null

  const renderResults = () => {
    const q = input.value.trim().toLowerCase()
    const terms = q ? q.split(/\s+/).filter(Boolean) : []
    filtered =
      terms.length === 0
        ? items.slice(0, 14)
        : items.filter((item) => terms.every((t) => item.search.includes(t))).slice(0, 24)
    selectedIndex = Math.min(selectedIndex, Math.max(0, filtered.length - 1))

    if (filtered.length === 0) {
      input.removeAttribute('aria-activedescendant')
      resultsEl.innerHTML = `<li role="none"><div class="spotlight-item" role="option" aria-selected="false" aria-disabled="true"><div><strong>No matches for "${esc(input.value.trim())}"</strong><small>Try INT-009, pixelogy-nuclei-3d, scan-manuscript, or Visium.</small></div></div></li>`
      return
    }

    resultsEl.innerHTML = filtered
      .map(
        (item, idx) => `
          <li role="none">
            <button
              id="spot-opt-${idx}"
              type="button"
              class="spotlight-item${idx === selectedIndex ? ' active' : ''}"
              role="option"
              aria-selected="${idx === selectedIndex ? 'true' : 'false'}"
              data-spot-idx="${idx}"
            >
              <div>
                <strong>${esc(item.title)}</strong>
                <small style="display: block">${esc(item.subtitle)}</small>
              </div>
              <span>${esc(item.kind)}</span>
            </button>
          </li>
        `,
      )
      .join('')

    const activeId = `spot-opt-${selectedIndex}`
    input.setAttribute('aria-activedescendant', activeId)
    resultsEl.querySelector<HTMLElement>(`#${activeId}`)?.scrollIntoView({ block: 'nearest' })
  }

  const open = () => {
    lastFocused = document.activeElement as HTMLElement | null
    backdrop.hidden = false
    input.setAttribute('aria-expanded', 'true')
    syncModalInert()
    input.value = ''
    selectedIndex = 0
    renderResults()
    input.focus()
  }

  const close = () => {
    if (backdrop.hidden) return
    backdrop.hidden = true
    input.setAttribute('aria-expanded', 'false')
    input.removeAttribute('aria-activedescendant')
    syncModalInert()
    lastFocused?.focus({ preventScroll: true })
  }

  const runSelected = (idx = selectedIndex) => {
    const chosen = filtered[idx]
    if (!chosen) return
    close()
    chosen.action()
  }

  trigger?.addEventListener('click', open)
  backdrop.addEventListener('click', (e) => {
    if (e.target === backdrop) close()
  })
  input.addEventListener('input', () => {
    selectedIndex = 0
    renderResults()
  })
  resultsEl.addEventListener('click', (e) => {
    const btn = (e.target as HTMLElement).closest<HTMLButtonElement>('[data-spot-idx]')
    if (!btn) return
    runSelected(Number(btn.dataset.spotIdx))
  })

  window.addEventListener('keydown', (e) => {
    const proofDialog = document.getElementById('proof-dialog') as HTMLDialogElement | null
    if (proofDialog?.open) return

    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
      e.preventDefault()
      if (backdrop.hidden) open()
      else close()
      return
    }

    if (!backdrop.hidden) {
      if (e.key === 'Escape') {
        e.preventDefault()
        close()
      } else if (e.key === 'ArrowDown') {
        e.preventDefault()
        selectedIndex = filtered.length > 0 ? (selectedIndex + 1) % filtered.length : 0
        renderResults()
      } else if (e.key === 'ArrowUp') {
        e.preventDefault()
        selectedIndex = filtered.length > 0 ? (selectedIndex - 1 + filtered.length) % filtered.length : 0
        renderResults()
      } else if (e.key === 'Enter') {
        e.preventDefault()
        runSelected()
      }
      return
    }

    if (e.key === 'Escape') {
      if (isReaderOpen()) {
        closeReader()
        return
      }
      if (inlineSearch.hasQuery()) {
        inlineSearch.reset()
        ;(document.getElementById('guide-search') as HTMLInputElement | null)?.blur()
      }
      return
    }

    const target = e.target as HTMLElement | null
    const inEditable =
      target?.tagName === 'INPUT' || target?.tagName === 'TEXTAREA' || target?.isContentEditable
    if (!inEditable && e.key === '/') {
      const searchEl = document.getElementById('guide-search') as HTMLInputElement | null
      if (searchEl) {
        e.preventDefault()
        searchEl.focus()
        searchEl.select()
      }
    }
  })
}

/* ------------------------------------------------------------------ Deep-Link Hash Navigation */

function initHashNavigation(
  reader: {
    open: (id: string) => void
    close: (restoreFocus?: boolean) => void
    isOpen: () => boolean
    resetFilter: () => void
  },
  inlineSearch: { reset: () => void; hasQuery: () => boolean },
): void {
  const resolveHash = () => {
    const raw = window.location.hash.slice(1)
    if (!raw) return
    let id = raw
    try {
      id = decodeURIComponent(raw)
    } catch {
      // Keep raw hash if malformed percent-encoding
    }

    const isWalkthrough = WALKTHROUGHS.some((w) => w.id === id)
    if (isWalkthrough) {
      inlineSearch.reset()
      reader.resetFilter()
      const card = document.getElementById(id)
      card?.scrollIntoView({ behavior: reducedMotion() ? 'auto' : 'smooth', block: 'center' })
      reader.open(id)
      return
    }

    const target = document.getElementById(id)
    if (!target) return
    inlineSearch.reset()
    if (reader.isOpen()) reader.close(false)
    target.scrollIntoView({ behavior: reducedMotion() ? 'auto' : 'smooth' })
  }

  window.addEventListener('hashchange', resolveHash)
  resolveHash()
}

/* ------------------------------------------------------------------ Boot */

document.addEventListener('DOMContentLoaded', () => {
  initTheme()
  initMobileMenu()
  initPrintButtons()
  initHeroPlate('hero-plate')
  initMediaTheater()
  initQuickstart()
  initPipelineDemos(document.getElementById('how-demos'))

  const reader = initWalkthroughs()
  initChooser(reader.open)
  initGuardrailLab()
  initBenchmarks()
  const refCatalog = initReferenceAndTables()
  const inlineSearch = initInlineSearch()
  initSpotlight(
    reader.open,
    refCatalog.selectCatalogTab,
    reader.close,
    reader.isOpen,
    inlineSearch,
  )
  initHashNavigation(reader, inlineSearch)

  wireCopyButtons(document)
  initMotion()
})
