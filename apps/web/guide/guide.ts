// Ensure clean trailing slash on /guide (mirrors /download/ behavior without inline scripts for Tauri CSP).
if (/\/guide$/.test(window.location.pathname)) {
  window.location.replace(
    `${window.location.pathname}/${window.location.search}${window.location.hash}`,
  )
}

interface SearchEntry {
  id: string
  title: string
  chapterTitle: string
  text: string
  searchBlob: string
}

function initTheme(): void {
  const root = document.documentElement
  const btn = document.getElementById('theme-toggle')

  const getEffectiveTheme = (): 'light' | 'dark' => {
    const explicit = root.getAttribute('data-theme')
    if (explicit === 'light' || explicit === 'dark') return explicit
    return window.matchMedia && window.matchMedia('(prefers-color-scheme: light)').matches
      ? 'light'
      : 'dark'
  }

  const syncButton = () => {
    if (!btn) return
    const current = getEffectiveTheme()
    btn.textContent = current === 'dark' ? 'Light Print' : 'Dark Studio'
    btn.setAttribute(
      'aria-label',
      current === 'dark' ? 'Switch to Light Print theme' : 'Switch to Dark Studio theme',
    )
  }

  try {
    const saved = localStorage.getItem('pixelogy:guide-theme') ?? localStorage.getItem('theme')
    if (saved === 'light' || saved === 'dark') {
      root.setAttribute('data-theme', saved)
    }
  } catch {
    // Ignore storage access errors in restricted environments.
  }

  syncButton()

  btn?.addEventListener('click', () => {
    const next = getEffectiveTheme() === 'dark' ? 'light' : 'dark'
    root.setAttribute('data-theme', next)
    try {
      localStorage.setItem('pixelogy:guide-theme', next)
    } catch {
      // Ignore storage access errors.
    }
    syncButton()
  })
}

function initMobileDrawer(): { close: () => void } {
  const sidebar = document.getElementById('guide-sidebar')
  const menuBtn = document.getElementById('menu-toggle')
  const backdrop = document.getElementById('drawer-backdrop')

  const setOpen = (open: boolean) => {
    if (!sidebar || !backdrop || !menuBtn) return
    sidebar.classList.toggle('open', open)
    backdrop.hidden = !open
    menuBtn.setAttribute('aria-expanded', String(open))
  }

  menuBtn?.addEventListener('click', () => {
    const isOpen = sidebar?.classList.contains('open') ?? false
    setOpen(!isOpen)
  })

  backdrop?.addEventListener('click', () => setOpen(false))

  sidebar?.querySelectorAll('a[href^="#"]').forEach((link) => {
    link.addEventListener('click', () => setOpen(false))
  })

  window.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') setOpen(false)
  })

  return { close: () => setOpen(false) }
}

function initCopyButtons(): void {
  document.querySelectorAll<HTMLButtonElement>('.copy-btn').forEach((btn) => {
    btn.addEventListener('click', async () => {
      const pre = btn.closest('.code-block')?.querySelector('pre')
      const text = pre?.textContent?.trim() ?? ''
      if (!text) return
      try {
        await navigator.clipboard.writeText(text)
        const prev = btn.textContent
        btn.textContent = 'Copied'
        btn.classList.add('copied')
        window.setTimeout(() => {
          btn.textContent = prev
          btn.classList.remove('copied')
        }, 1600)
      } catch {
        // Fallback selection copy for restricted contexts.
        const ta = document.createElement('textarea')
        ta.value = text
        ta.setAttribute('readonly', '')
        ta.style.position = 'fixed'
        ta.style.opacity = '0'
        document.body.appendChild(ta)
        ta.select()
        document.execCommand('copy')
        ta.remove()
        const prev = btn.textContent
        btn.textContent = 'Copied'
        btn.classList.add('copied')
        window.setTimeout(() => {
          btn.textContent = prev
          btn.classList.remove('copied')
        }, 1600)
      }
    })
  })
}

function initPrintButtons(): void {
  const printAll = document.getElementById('print-guide-btn')
  const printFullBottom = document.getElementById('print-full-handbook')
  const printSheet = document.getElementById('print-cheatsheet-btn')

  const triggerPrint = (cheatsheetOnly: boolean) => {
    document.body.classList.toggle('print-cheatsheet-only', cheatsheetOnly)
    window.print()
  }

  window.addEventListener('afterprint', () => {
    document.body.classList.remove('print-cheatsheet-only')
  })

  printAll?.addEventListener('click', () => triggerPrint(false))
  printFullBottom?.addEventListener('click', () => triggerPrint(false))
  printSheet?.addEventListener('click', () => triggerPrint(true))
}

function buildTocAndScrollSpy(): void {
  const tocList = document.getElementById('toc-list')
  const sidebarLinks = Array.from(
    document.querySelectorAll<HTMLAnchorElement>('.sidebar-link[href^="#"]'),
  )
  const chapters = Array.from(document.querySelectorAll<HTMLElement>('section.chapter[id]'))
  let renderedChapterId = ''
  let tocLinks: HTMLAnchorElement[] = []

  const renderChapterToc = (chapter: HTMLElement) => {
    if (!tocList || chapter.id === renderedChapterId) return
    renderedChapterId = chapter.id
    tocList.textContent = ''

    const h2 = chapter.querySelector<HTMLElement>(':scope > h2')
    const subHeadings = Array.from(chapter.querySelectorAll<HTMLElement>('h3[id]'))
    const items: Array<{ id: string; label: string; sub: boolean }> = []

    if (h2) {
      items.push({ id: chapter.id, label: h2.textContent?.trim() ?? chapter.id, sub: false })
    }
    for (const h3 of subHeadings) {
      items.push({ id: h3.id, label: h3.textContent?.trim() ?? h3.id, sub: true })
    }

    for (const item of items) {
      const li = document.createElement('li')
      const a = document.createElement('a')
      a.className = item.sub ? 'toc-link sub' : 'toc-link'
      a.href = `#${item.id}`
      a.textContent = item.label
      li.appendChild(a)
      tocList.appendChild(li)
    }

    tocLinks = Array.from(tocList.querySelectorAll<HTMLAnchorElement>('.toc-link'))
  }

  const updateFromScroll = () => {
    const offset = 110
    let activeChapterEl = chapters[0]
    for (const ch of chapters) {
      if (ch.getBoundingClientRect().top <= offset) {
        activeChapterEl = ch
      }
    }
    if (!activeChapterEl) return

    renderChapterToc(activeChapterEl)

    sidebarLinks.forEach((link) => {
      link.classList.toggle('active', link.getAttribute('href') === `#${activeChapterEl.id}`)
    })

    const subHeadings = Array.from(activeChapterEl.querySelectorAll<HTMLElement>('h3[id]'))
    let activeHeading = activeChapterEl.id
    for (const h3 of subHeadings) {
      if (h3.getBoundingClientRect().top <= offset + 12) {
        activeHeading = h3.id
      }
    }

    tocLinks.forEach((link) => {
      link.classList.toggle('active', link.getAttribute('href') === `#${activeHeading}`)
    })
  }

  let ticking = false
  window.addEventListener(
    'scroll',
    () => {
      if (ticking) return
      ticking = true
      window.requestAnimationFrame(() => {
        updateFromScroll()
        ticking = false
      })
    },
    { passive: true },
  )

  updateFromScroll()
}

function buildSearchIndex(): SearchEntry[] {
  const entries: SearchEntry[] = []
  const chapters = Array.from(document.querySelectorAll<HTMLElement>('section.chapter[id]'))

  for (const ch of chapters) {
    const chapterTitle = ch.querySelector('h2')?.textContent?.trim() ?? ch.id
    const keywords = ch.dataset.keywords ?? ''
    const leadText = ch.querySelector('p')?.textContent?.trim() ?? ''
    const fullChapterText = (ch.textContent ?? '').replace(/\s+/g, ' ').trim()

    entries.push({
      id: ch.id,
      title: chapterTitle,
      chapterTitle: ch.querySelector('.chapter-kicker')?.textContent?.trim() ?? 'Chapter',
      text: leadText.slice(0, 180),
      searchBlob: `${chapterTitle} ${keywords} ${fullChapterText}`.toLowerCase(),
    })

    const subHeadings = Array.from(ch.querySelectorAll<HTMLElement>('h3[id]'))
    for (const h3 of subHeadings) {
      const title = h3.textContent?.trim() ?? ''
      let snippet = ''
      let sibling = h3.nextElementSibling
      let collected = ''
      while (sibling && sibling.tagName !== 'H3' && collected.length < 480) {
        const piece = (sibling.textContent ?? '').replace(/\s+/g, ' ').trim()
        if (!snippet && piece) snippet = piece
        collected += ` ${piece}`
        sibling = sibling.nextElementSibling
      }
      entries.push({
        id: h3.id,
        title,
        chapterTitle,
        text: snippet.slice(0, 180),
        searchBlob: `${title} ${chapterTitle} ${keywords} ${collected}`.toLowerCase(),
      })
    }
  }
  return entries
}

function initSearch(closeDrawer: () => void): void {
  const trigger = document.getElementById('search-trigger')
  const backdrop = document.getElementById('search-backdrop')
  const input = document.getElementById('search-input') as HTMLInputElement | null
  const resultsEl = document.getElementById('search-results')
  const entries = buildSearchIndex()

  let filtered: SearchEntry[] = entries.slice(0, 8)
  let selectedIdx = 0

  const close = () => {
    if (!backdrop) return
    backdrop.hidden = true
  }

  const navigateTo = (id: string) => {
    close()
    closeDrawer()
    const target = document.getElementById(id)
    if (target) {
      history.replaceState(null, '', `#${id}`)
      target.scrollIntoView({ behavior: 'smooth', block: 'start' })
    }
  }

  const renderResults = () => {
    if (!resultsEl) return
    resultsEl.textContent = ''
    if (filtered.length === 0) {
      const empty = document.createElement('div')
      empty.className = 'search-empty'
      empty.textContent = 'No matching chapters, assays, rules, or CLI commands.'
      resultsEl.appendChild(empty)
      return
    }

    filtered.forEach((entry, idx) => {
      const btn = document.createElement('button')
      btn.type = 'button'
      btn.className = idx === selectedIdx ? 'search-hit selected' : 'search-hit'
      btn.addEventListener('mouseenter', () => {
        selectedIdx = idx
        resultsEl.querySelectorAll('.search-hit').forEach((el, i) => {
          el.classList.toggle('selected', i === selectedIdx)
        })
      })
      btn.addEventListener('click', () => navigateTo(entry.id))

      const titleRow = document.createElement('div')
      titleRow.className = 'search-hit-title'

      const titleSpan = document.createElement('span')
      titleSpan.textContent = entry.title
      const chapSpan = document.createElement('span')
      chapSpan.className = 'search-hit-chapter'
      chapSpan.textContent = entry.chapterTitle

      titleRow.appendChild(titleSpan)
      titleRow.appendChild(chapSpan)
      btn.appendChild(titleRow)

      if (entry.text) {
        const snippet = document.createElement('div')
        snippet.className = 'search-hit-snippet'
        snippet.textContent = entry.text
        btn.appendChild(snippet)
      }
      resultsEl.appendChild(btn)
    })
  }

  const open = () => {
    if (!backdrop || !input) return
    backdrop.hidden = false
    input.value = ''
    filtered = entries.filter((e) => e.chapterTitle.startsWith('Chapter')).slice(0, 9)
    selectedIdx = 0
    renderResults()
    window.setTimeout(() => input.focus(), 0)
  }

  trigger?.addEventListener('click', open)

  backdrop?.addEventListener('click', (e) => {
    if (e.target === backdrop) close()
  })

  input?.addEventListener('input', () => {
    const tokens = input.value
      .trim()
      .toLowerCase()
      .split(/\s+/)
      .filter(Boolean)
    if (tokens.length === 0) {
      filtered = entries.filter((e) => e.chapterTitle.startsWith('Chapter')).slice(0, 9)
    } else {
      filtered = entries
        .filter((e) => tokens.every((tok) => e.searchBlob.includes(tok)))
        .sort((a, b) => {
          const aTitle = tokens.every((tok) => a.title.toLowerCase().includes(tok)) ? 1 : 0
          const bTitle = tokens.every((tok) => b.title.toLowerCase().includes(tok)) ? 1 : 0
          return bTitle - aTitle
        })
        .slice(0, 12)
    }
    selectedIdx = 0
    renderResults()
  })

  input?.addEventListener('keydown', (e) => {
    if (e.key === 'ArrowDown' && filtered.length > 0) {
      e.preventDefault()
      selectedIdx = (selectedIdx + 1) % filtered.length
      renderResults()
    } else if (e.key === 'ArrowUp' && filtered.length > 0) {
      e.preventDefault()
      selectedIdx = (selectedIdx - 1 + filtered.length) % filtered.length
      renderResults()
    } else if (e.key === 'Enter' && filtered[selectedIdx]) {
      e.preventDefault()
      navigateTo(filtered[selectedIdx].id)
    } else if (e.key === 'Escape') {
      e.preventDefault()
      close()
    }
  })

  window.addEventListener('keydown', (e) => {
    const tag = (e.target as HTMLElement | null)?.tagName
    const inInput = tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT'
    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
      e.preventDefault()
      if (backdrop?.hidden) open()
      else close()
    } else if (!inInput && e.key === '/' && backdrop?.hidden) {
      e.preventDefault()
      open()
    } else if (e.key === 'Escape' && backdrop && !backdrop.hidden) {
      close()
    }
  })
}

document.addEventListener('DOMContentLoaded', () => {
  initTheme()
  const { close } = initMobileDrawer()
  initCopyButtons()
  initPrintButtons()
  buildTocAndScrollSpy()
  initSearch(close)
})
