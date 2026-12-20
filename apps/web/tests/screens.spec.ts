import fs from 'node:fs'
import { test, expect } from '@playwright/test'

test.use({ deviceScaleFactor: 2, viewport: { width: 1440, height: 900 } })
test('capture the Studio views at 2×', async ({ page }) => {
  test.setTimeout(90000)
  const errors: string[] = []
  page.on('pageerror', (e) => errors.push(e.message))
  const click = (name: string) => page.getByRole('button', { name, exact: true }).first().click()
  const capture = async (name: string) => {
    await page.mouse.move(0, 0)
    await page.evaluate(() => document.fonts.ready)
    await page.evaluate(
      () =>
        new Promise<void>((resolve) => requestAnimationFrame(() => requestAnimationFrame(() => resolve()))),
    )
    expect(await page.evaluate(() => document.documentElement.scrollWidth - innerWidth)).toBe(0)
    await page.screenshot({ path: 'playwright-report/' + name + '.png', animations: 'disabled' })
  }
  await page.goto('/')
  await expect(page.locator('.engine-status')).toContainText('Rust WASM')
  await expect(page.locator('.samples small', { hasText: 'Loading' })).toHaveCount(0)
  await capture('welcome')

  await click('Confocal 4-Ch 3D Z-Stack')
  await expect(page.locator('.quant')).toContainText('Costes p')
  await expect(page.locator('.engine')).toContainText(/webgpu|webgl2|canvas2d/)
  expect(
    await page
      .locator('.quant-body > div')
      .first()
      .evaluate((el) => el.scrollHeight - el.clientHeight),
  ).toBe(0)
  await capture('confocal')
  await click('Home')

  // macOS overlay simulation
  await click('Western Blot Dilution')
  await expect(page.locator('.engine')).toContainText(/webgpu|webgl2|canvas2d/)
  await click('Analysis')
  await expect(page.locator('aside .metrics')).toContainText('Viterbi lanes')
  await capture('blot-light')
  await page.evaluate(() => {
    document.documentElement.classList.add('tauri-macos')
    const controls = document.createElement('div')
    controls.id = 'mac-simulation'
    controls.style.cssText =
      'position:fixed;left:14px;top:16px;display:flex;gap:8px;z-index:10;pointer-events:none'
    for (const color of ['#ff5f57', '#febc2e', '#28c840']) {
      const circle = document.createElement('i')
      circle.style.cssText = 'width:12px;height:12px;border-radius:50%;background:' + color
      controls.append(circle)
    }
    document.body.append(controls)
  })
  await capture('macos-header-sim')
  await page.evaluate(() => {
    document.documentElement.classList.remove('tauri-macos')
    document.getElementById('mac-simulation')?.remove()
  })

  // AI Copilot structured workflow view
  await click('Reviewer #2')
  await expect(page.locator('.score')).toContainText('Rust WASM')
  await page.getByRole('button', { name: 'Ask AI about INT-001' }).click()
  await expect(page.locator('.reply').first()).toContainText('INT-001')
  await expect(page.locator('.lucide-sparkles')).toHaveCount(0)
  const camera = (await page.locator('.camera').boundingBox())!
  const sheet = (await page.locator('.copilot .sheet').boundingBox())!
  expect(camera.x + camera.width).toBeLessThanOrEqual(sheet.x)
  await capture('ai-copilot')
  await page.keyboard.press('Escape')

  // Real H-DAB Histology & Real Gel Blot screenshots if corpus exists
  const hdab = '/tmp/pixelogy-real-data/histology/ihc_hdab.tif'
  if (fs.existsSync(hdab)) {
    await page.locator('input[type=file]').setInputFiles(hdab)
    await expect(page.locator('.image-label')).toContainText('· u8')
    await click('Analysis')
    await expect(page.locator('aside .metrics')).toContainText('152.2')
    await capture('histology-hdab')
  }

  const realGel = '/tmp/pixelogy-real-data/blot/gel.tif'
  if (fs.existsSync(realGel)) {
    await page.locator('input[type=file]').setInputFiles(realGel)
    await expect(page.locator('.image-label')).toContainText('· u8')
    await click('Analysis')
    await expect(page.locator('aside .metrics')).toContainText('Viterbi lanes')
    await capture('blot-real-gel')
  }

  expect(errors).toEqual([])
})
