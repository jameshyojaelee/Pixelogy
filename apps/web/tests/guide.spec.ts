import { expect, test } from '@playwright/test'

const MANDATORY_ANCHORS = [
  'quickstart',
  'formats',
  'blot-gel',
  'display-firewall',
  'western-blot-playbook',
  'fluorescence-3d',
  'spatial-ai',
  'pathology-micro-live',
  'integrity-preclinical',
  'integrity-rules',
  'ai-hpc-biosuite',
  'reference',
  'cheatsheet',
] as const

test.describe('Pixelogy Interactive Guide Book (/guide/)', () => {
  test('renders hero plate, all 13 anchors, 10 walkthroughs, guardrail lab, benchmarks, reference catalog, 6-box cheat sheet, and dual themes with 0px overflow', async ({
    page,
  }) => {
    const errors: string[] = []
    page.on('pageerror', (e) => errors.push(e.message))
    page.on('console', (msg) => {
      if (msg.type() === 'error') errors.push(msg.text())
    })

    await page.goto('/guide/')
    await expect(page.getByRole('heading', { name: 'Pixelogy Guide Book' })).toBeVisible()
    await expect(page.locator('html')).toHaveAttribute('data-theme', 'dark')

    // Zero inline <script> blocks (offline Tauri CSP compliance)
    const inlineScripts = await page.evaluate(() =>
      Array.from(document.querySelectorAll('script')).filter((s) => !s.src).length,
    )
    expect(inlineScripts).toBe(0)

    // All 13 mandatory deep-link anchors resolve in DOM
    for (const anchor of MANDATORY_ANCHORS) {
      await expect(page.locator(`#${anchor}`), `anchor #${anchor}`).toHaveCount(1)
    }

    // 10 walkthrough cards, 6-box cheat sheet, 6 FAQ items, 11 integrity rules
    await expect(page.locator('#walkthrough-grid .vignette-card')).toHaveCount(10)
    await expect(page.locator('#lab-cheat-sheet .cheat-box')).toHaveCount(6)
    await expect(page.locator('.faq-list details')).toHaveCount(6)
    await expect(page.locator('#integrity-rules-tbody tr')).toHaveCount(11)

    // Hero optical plate controls (mode, LUT, loupe) update cleanly
    const plate = page.locator('#hero-plate .plate')
    await expect(plate).toBeVisible()
    await expect(plate.locator('[data-plate="t-raw"]')).toContainText('0.00%')
    await plate.locator('[data-plate-lut="hilo"]').click()
    await expect(plate).toHaveAttribute('data-lut', 'hilo')
    await plate.locator('[data-plate-mode="zstack3d"]').click()
    await expect(plate).toHaveAttribute('data-mode', 'zstack3d')
    await expect(plate.locator('[data-plate="z-row"]')).toBeVisible()
    await plate.locator('[data-plate-mode="split"]').click()
    await plate.locator('[data-plate="loupe-toggle"]').click()
    await expect(plate.locator('[data-plate="loupe-toggle"]')).toHaveAttribute('aria-pressed', 'true')
    await plate.locator('[data-plate="loupe-toggle"]').click()

    // Pipeline demos mounted
    await expect(page.locator('#how-demos .how-demo')).toHaveCount(2)

    // Media theater switches clips cleanly
    const secondClip = page.locator('#media-clips .media-clip').nth(1)
    await secondClip.click()
    await expect(secondClip).toHaveAttribute('aria-selected', 'true')
    await expect(page.locator('#media-caption')).toContainText('Pixelogy Studio')

    // Walkthrough filter & Reader Drawer open/close + surface tabs
    await page.locator('#walkthrough-filter-bar [data-filter="blots"]').click()
    await expect(page.locator('#walkthrough-count')).toContainText('Showing 2 of 10')
    await page.locator('#walkthrough-filter-bar [data-filter="all"]').click()
    await expect(page.locator('#walkthrough-count')).toContainText('Showing 10 of 10')

    await page.locator('#western-blot-playbook .vignette-open').click()
    const reader = page.locator('#reader-backdrop')
    await expect(reader).toBeVisible()
    await expect(page.locator('#reader-title')).toContainText('Western Blot Densitometry')
    await page.locator('#reader-surface-tabs [data-surface="cli"]').click()
    await expect(page.locator('#reader-content pre')).toContainText('pixelogy-hpc quantify')
    await page.locator('#reader-close').click()
    await expect(reader).toBeHidden()

    // Guardrail Lab updates live findings & CLI command
    await page.locator('#guardrail-assay-tabs [data-assay="duplication"]').click()
    await expect(page.locator('#guardrail-feed')).toContainText('INT-009')
    await page.locator('#in-duplicated').uncheck()
    await expect(page.locator('#guardrail-feed')).toContainText('No region repeats')
    await page.locator('#guardrail-assay-tabs [data-assay="splice"]').click()
    await expect(page.locator('#guardrail-feed')).toContainText('INT-004')
    await page.locator('#in-splice-divider').check()
    await expect(page.locator('#guardrail-feed')).toContainText('marked with a divider')

    // Benchmark tabs & Same-Clock Replay mounted
    await expect(page.locator('#same-clock-host .clock-row')).toHaveCount(10)
    await page.locator('#bench-tabs [data-bench="vol3d"]').click()
    await expect(page.locator('#bench-rows')).toContainText('Pixelogy 0.3.0 Neural 3D')

    // Reference catalog tabs & search filter
    await page.locator('#catalog-tabs [data-cat="mcp"]').click()
    await expect(page.locator('#catalog-count')).toContainText('58 of 58')
    await page.locator('#catalog-search').fill('scan_manuscript')
    await expect(page.locator('#catalog-list')).toContainText('pixelogy_scan_manuscript')
    await page.locator('#catalog-search').fill('')
    await page.locator('#catalog-tabs [data-cat="models"]').click()
    await expect(page.locator('#catalog-count')).toContainText('22 of 22')

    // Spotlight modal opens, searches, and closes cleanly
    await page.locator('#spotlight-trigger').click()
    await expect(page.locator('#spotlight-backdrop')).toBeVisible()
    await page.locator('#spotlight-input').fill('INT-009')
    await expect(page.locator('#spotlight-results')).toContainText('INT-009')
    await page.keyboard.press('Escape')
    await expect(page.locator('#spotlight-backdrop')).toBeHidden()

    // Inline #guide-search highlights with <mark.px-mark> and resets cleanly
    const searchInput = page.locator('#guide-search')
    await searchInput.fill('InstanSeg')
    await expect(page.locator('#guide-search-bar')).toHaveClass(/visible/)
    await expect(page.locator('#guide-search-summary')).toContainText('InstanSeg')
    expect(await page.locator('mark.px-mark').count()).toBeGreaterThan(0)
    await page.locator('#guide-search-reset').click()
    await expect(page.locator('#guide-search-bar')).not.toHaveClass(/visible/)
    expect(await page.locator('mark.px-mark').count()).toBe(0)

    // FAQ accordion opens cleanly
    const firstFaq = page.locator('.faq-list details').first()
    await firstFaq.locator('summary').click()
    await expect(firstFaq).toHaveAttribute('open', '')

    // Verify 0px horizontal overflow across desktop, laptop, and mobile in both dark & light themes
    for (const [width, height] of [
      [1440, 900],
      [1280, 720],
      [375, 812],
    ]) {
      await page.setViewportSize({ width, height })
      for (let t = 0; t < 2; t += 1) {
        const overflow = await page.evaluate(
          () => document.documentElement.scrollWidth - document.documentElement.clientWidth,
        )
        expect(overflow, `overflow at ${width}x${height} pass ${t}`).toBe(0)
        await page.locator('#theme-toggle').click()
      }
    }

    // Mobile section menu toggles cleanly
    await page.setViewportSize({ width: 375, height: 812 })
    await page.locator('#menu-toggle').click()
    await expect(page.locator('#guide-topnav')).toHaveClass(/open/)
    await page.locator('#guide-topnav a[href="#cheatsheet"]').click()
    await expect(page.locator('#guide-topnav')).not.toHaveClass(/open/)

    expect(errors).toEqual([])
  })

  test('shows graceful offline fallback when staged ./media/ assets are absent (Desktop bundle mode)', async ({
    page,
  }) => {
    await page.route('**/guide/media/**', (route) => route.fulfill({ status: 404, body: '' }))
    await page.goto('/guide/')
    await expect(page.locator('#media-theater')).toHaveClass(/is-offline/)
    await expect(page.locator('#media-theater .media-offline')).toBeVisible()
  })

  test('in-app Workflow guides drawer and /download/ link cleanly to /guide/', async ({ page }) => {
    const errors: string[] = []
    page.on('pageerror', (e) => errors.push(e.message))

    await page.goto('/')
    await page.getByRole('button', { name: 'Workflow guides (?)' }).click()
    const guideLink = page.getByTestId('open-full-guide-link')
    await expect(guideLink).toBeVisible()
    await expect(guideLink).toHaveAttribute('href', /^\.\/guide\/#/)

    await page.goto('/download/')
    const dlGuideLink = page.locator('header.topbar a[href="../guide/"]')
    await expect(dlGuideLink).toBeVisible()
    await expect(dlGuideLink).toHaveText('Guide Book')

    expect(errors).toEqual([])
  })

  test('resolves walkthrough deep-link hash (#blot-gel) into Reader Drawer and section hash (#cheatsheet) cleanly', async ({
    page,
  }) => {
    const errors: string[] = []
    page.on('pageerror', (e) => errors.push(e.message))
    page.on('console', (msg) => {
      if (msg.type() === 'error') errors.push(msg.text())
    })

    await page.goto('/guide/#blot-gel')
    const reader = page.locator('#reader-backdrop')
    await expect(reader).toBeVisible()
    await expect(page.locator('#reader-title')).toContainText('Agarose DNA Gels')
    await expect(page.locator('#guide-main')).toHaveAttribute('inert', '')

    // Close drawer and verify inert clears
    await page.locator('#reader-close').click()
    await expect(reader).toBeHidden()
    await expect(page.locator('#guide-main')).not.toHaveAttribute('inert', '')

    // Hashchange to section anchor keeps drawer closed
    await page.evaluate(() => {
      window.location.hash = '#cheatsheet'
    })
    await expect(reader).toBeHidden()

    expect(errors).toEqual([])
  })
})
