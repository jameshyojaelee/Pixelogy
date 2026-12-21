import { expect, test } from '@playwright/test'

test.describe('Pixelogy Guide Book (/guide/)', () => {
  test('renders all 9 chapters, diagrams, offline figures, search, and dual themes with 0px overflow', async ({
    page,
  }) => {
    const errors: string[] = []
    page.on('pageerror', (e) => errors.push(e.message))

    await page.goto('/guide/')
    await expect(page.getByRole('heading', { name: 'Pixelogy User Guide Book' })).toBeVisible()
    await expect(page.locator('section.chapter')).toHaveCount(9)

    // Verify all 3 bundled offline WebP screenshots/charts loaded cleanly
    const imageStatuses = await page.locator('figure.figure img').evaluateAll((imgs) =>
      imgs.map((el) => {
        const img = el as HTMLImageElement
        return { src: img.getAttribute('src'), complete: img.complete, naturalWidth: img.naturalWidth }
      }),
    )
    expect(imageStatuses.length).toBe(3)
    for (const st of imageStatuses) {
      expect(st.complete).toBe(true)
      expect(st.naturalWidth).toBeGreaterThan(400)
    }

    // Verify 0px horizontal overflow across desktop, laptop, and mobile in both themes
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

    // Verify instant search modal (Cmd/Ctrl+K) finds INT-001 and InstanSeg
    await page.setViewportSize({ width: 1440, height: 900 })
    await page.locator('#search-trigger').click()
    const input = page.locator('#search-input')
    await expect(input).toBeVisible()
    await input.fill('INT-001')
    await expect(page.locator('#search-results .search-hit').first()).toContainText(/Integrity|INT-001/i)
    await input.fill('InstanSeg')
    await expect(page.locator('#search-results .search-hit').first()).toContainText(/ONNX|Spatial/i)
    await page.locator('#search-results .search-hit').first().click()
    await expect(page.locator('#search-backdrop')).toBeHidden()

    // Verify mobile sidebar drawer opens and closes cleanly
    await page.setViewportSize({ width: 375, height: 812 })
    await page.locator('#menu-toggle').click()
    await expect(page.locator('#guide-sidebar')).toHaveClass(/open/)
    await page.locator('#guide-sidebar a[href="#cheatsheet"]').click()
    await expect(page.locator('#guide-sidebar')).not.toHaveClass(/open/)

    expect(errors).toEqual([])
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
})
