import { expect, test } from '@playwright/test'

test.describe('Pixelogy Guide Book (/guide/)', () => {
  test('renders all 9 chapters, 6-box cheat sheet, FAQ, offline figures, live <mark> search, and dual themes with 0px overflow', async ({
    page,
  }) => {
    const errors: string[] = []
    page.on('pageerror', (e) => errors.push(e.message))

    await page.goto('/guide/')
    await expect(page.getByRole('heading', { name: 'Pixelogy User Guide Book' })).toBeVisible()
    await expect(page.locator('section.chapter')).toHaveCount(9)
    await expect(page.locator('#lab-cheat-sheet .cheat-box')).toHaveCount(6)
    await expect(page.locator('.faq-list details')).toHaveCount(6)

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

    // Verify inline live search filters chapters, creates <mark.px-mark> highlights, and resets cleanly
    await page.setViewportSize({ width: 1440, height: 900 })
    const searchInput = page.locator('#guide-search')
    await searchInput.fill('InstanSeg')
    await expect(page.locator('#guide-search-bar')).toHaveClass(/visible/)
    await expect(page.locator('#guide-search-summary')).toContainText('InstanSeg')
    expect(await page.locator('mark.px-mark').count()).toBeGreaterThan(0)
    expect(await page.locator('section.chapter.search-hidden').count()).toBeGreaterThan(0)
    await page.locator('#guide-search-reset').click()
    await expect(page.locator('#guide-search-bar')).not.toHaveClass(/visible/)
    expect(await page.locator('mark.px-mark').count()).toBe(0)
    expect(await page.locator('section.chapter.search-hidden').count()).toBe(0)

    // Verify FAQ accordion opens cleanly
    const firstFaq = page.locator('.faq-list details').first()
    await firstFaq.locator('summary').click()
    await expect(firstFaq).toHaveAttribute('open', '')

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
