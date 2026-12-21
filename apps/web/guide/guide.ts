// Ensure clean trailing slash on /guide (mirrors /download/ behavior without inline scripts for Tauri CSP).
if (/\/guide$/.test(window.location.pathname)) {
  window.location.replace(
    `${window.location.pathname}/${window.location.search}${window.location.hash}`,
  )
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

function initMobileDrawer(): { close: () => void; isOpen: () => boolean } {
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
    setOpen(!(sidebar?.classList.contains('open') ?? false))
  })

  backdrop?.addEventListener('click', () => setOpen(false))

  sidebar?.querySelectorAll('a[href^="#"]').forEach((link) => {
    link.addEventListener('click', () => setOpen(false))
  })

  return {
    close: () => setOpen(false),
    isOpen: () => sidebar?.classList.contains('open') ?? false,
  }
}

function initCopyButtons(): void {
  document.querySelectorAll<HTMLButtonElement>('.copy-btn').forEach((btn) => {
    btn.addEventListener('click', async () => {
      const pre = btn.closest('.code-block')?.querySelector('pre')
      const text = pre?.textContent?.trim() ?? ''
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

function initPrintButtons(): void {
  const triggerPrint = (cheatsheetOnly: boolean) => {
    document.body.classList.toggle('print-cheatsheet-only', cheatsheetOnly)
    const cleanup = () => {
      document.body.classList.remove('print-cheatsheet-only')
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

function buildTocAndScrollSpy(): () => void {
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
    const visibleChapters = chapters.filter((ch) => !ch.classList.contains('search-hidden'))
    if (visibleChapters.length === 0) return

    const offset = 112
    let activeChapterEl = visibleChapters[0]
    for (const ch of visibleChapters) {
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
  return updateFromScroll
}

function initInlineSearch(
  drawer: { close: () => void; isOpen: () => boolean },
  refreshScrollSpy: () => void,
): void {
  const input = document.getElementById('guide-search') as HTMLInputElement | null
  const wrap = document.getElementById('guide-search-wrap')
  const clearBtn = document.getElementById('guide-search-clear')
  const bar = document.getElementById('guide-search-bar')
  const summary = document.getElementById('guide-search-summary')
  const chips = document.getElementById('guide-search-chips')
  const resetBtn = document.getElementById('guide-search-reset')
  const chapters = Array.from(document.querySelectorAll<HTMLElement>('section.chapter[id]'))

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
        const parentTag = node.parentNode?.nodeName
        if (
          parentTag === 'SCRIPT' ||
          parentTag === 'STYLE' ||
          parentTag === 'BUTTON' ||
          parentTag === 'MARK' ||
          parentTag === 'TEXT'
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
        if (match.index > lastIdx) {
          frag.appendChild(document.createTextNode(val.slice(lastIdx, match.index)))
        }
        const mark = document.createElement('mark')
        mark.className = 'px-mark'
        mark.textContent = match[0]
        frag.appendChild(mark)
        count += 1
        lastIdx = match.index + match[0].length
        if (match.index === regex.lastIndex) regex.lastIndex += 1
        match = regex.exec(val)
      }
      if (lastIdx < val.length) {
        frag.appendChild(document.createTextNode(val.slice(lastIdx)))
      }
      textNode.parentNode?.replaceChild(frag, textNode)
    }
    return count
  }

  const runSearch = (rawQuery: string) => {
    clearMarks()
    const q = rawQuery.trim()
    wrap?.classList.toggle('has-query', q.length > 0)

    if (!q) {
      chapters.forEach((ch) => {
        ch.classList.remove('search-hidden')
        ch.querySelectorAll('.sub-block').forEach((sb) => sb.classList.remove('search-dimmed'))
      })
      bar?.classList.remove('visible')
      refreshScrollSpy()
      return
    }

    const terms = q
      .toLowerCase()
      .split(/\s+/)
      .filter((t) => t.length > 0)

    const matchedChapters: Array<{
      id: string
      num: string
      title: string
      firstSubId?: string
      firstSubTitle?: string
    }> = []
    let totalHighlights = 0

    for (const ch of chapters) {
      const searchable = `${ch.textContent ?? ''} ${ch.dataset.keywords ?? ''}`.toLowerCase()
      const matched = terms.every((t) => searchable.includes(t))
      ch.classList.toggle('search-hidden', !matched)
      if (!matched) continue

      let firstSubId: string | undefined
      let firstSubTitle: string | undefined
      ch.querySelectorAll<HTMLElement>('.sub-block').forEach((sb) => {
        const sbText = (sb.textContent ?? '').toLowerCase()
        const sbMatch = terms.every((t) => sbText.includes(t))
        sb.classList.toggle('search-dimmed', !sbMatch)
        if (sbMatch && !firstSubId) {
          const h3 = sb.querySelector<HTMLElement>('h3[id]')
          if (h3) {
            firstSubId = h3.id
            firstSubTitle = h3.textContent?.trim()
          }
        }
      })

      totalHighlights += highlightElement(ch, terms)
      const h2 = ch.querySelector('h2')
      matchedChapters.push({
        id: ch.id,
        num: ch.dataset.chapterNum ?? '',
        title: h2?.textContent?.trim() ?? ch.id,
        firstSubId,
        firstSubTitle,
      })
    }

    if (bar && summary && chips) {
      bar.classList.add('visible')
      chips.textContent = ''
      if (matchedChapters.length === 0) {
        summary.textContent = `No chapters, assays, rules, or commands match "${q}".`
      } else {
        const hitCount = Math.max(totalHighlights, matchedChapters.length)
        summary.textContent = `Found ${hitCount} match${hitCount === 1 ? '' : 'es'} across ${matchedChapters.length} chapter${matchedChapters.length === 1 ? '' : 's'} for "${q}":`
        for (const hit of matchedChapters) {
          const a = document.createElement('a')
          a.className = 'search-chip'
          a.href = `#${hit.firstSubId ?? hit.id}`
          a.textContent = `${hit.num}. ${hit.title}${hit.firstSubTitle ? ` \u2192 ${hit.firstSubTitle}` : ''}`
          chips.appendChild(a)
        }
      }
    }

    refreshScrollSpy()
  }

  const resetSearch = () => {
    if (input) {
      input.value = ''
      input.focus()
    }
    runSearch('')
  }

  input?.addEventListener('input', () => runSearch(input.value))
  clearBtn?.addEventListener('click', resetSearch)
  resetBtn?.addEventListener('click', resetSearch)

  window.addEventListener('keydown', (e) => {
    const target = e.target as HTMLElement | null
    const inEditable =
      target?.tagName === 'INPUT' || target?.tagName === 'TEXTAREA' || target?.isContentEditable

    if (e.key === 'Escape') {
      if (drawer.isOpen()) {
        drawer.close()
        return
      }
      if (input && input.value) {
        resetSearch()
        input.blur()
      }
      return
    }

    if ((!inEditable && e.key === '/') || ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k')) {
      if (input) {
        e.preventDefault()
        input.focus()
        input.select()
      }
    }
  })
}

document.addEventListener('DOMContentLoaded', () => {
  initTheme()
  const drawer = initMobileDrawer()
  initCopyButtons()
  initPrintButtons()
  const refreshScrollSpy = buildTocAndScrollSpy()
  initInlineSearch(drawer, refreshScrollSpy)
})
