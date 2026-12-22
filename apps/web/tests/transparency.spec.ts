import { readFile } from 'node:fs/promises'
import { test, expect, type Page } from '@playwright/test'
import { encodePng } from './png'

const load = async (page: Page, name: string, buffer: Buffer) => {
  await page.locator('input[type=file]').setInputFiles({ name, mimeType: 'image/png', buffer })
  await expect(page.locator('.filename')).toContainText(name)
}
/** Three equal stripes: transparent red, half-transparent green, opaque blue. */
const stripes = encodePng(
  24,
  4,
  8,
  Array.from({ length: 24 * 8 }, (_, i) =>
    [[255, 0, 0, 0], [0, 255, 0, 128], [0, 0, 255, 255]][Math.floor((i % 24) / 8)]!,
  ).flat(),
)
const expected = [[0, 0, 0, 0], [0, 255, 0, 128], [0, 0, 255, 255]]

test.beforeEach(({ page }) => page.goto('/'))

test('figure preview and saved PNG match the viewport while raw readouts stay intact', async ({ page }) => {
  await load(page, 'stripes.png', stripes)
  const viewport = () =>
    page.locator('.sensor').evaluate((canvas: HTMLCanvasElement) =>
      [1 / 5, 1 / 2, 4 / 5].map((x) => [
        ...canvas
          .getContext('2d')!
          .getImageData(Math.floor(canvas.width * x), Math.floor(canvas.height / 2), 1, 1).data,
      ]),
    )
  await expect.poll(viewport).toEqual(expected)

  // The hidden stripe still reports its stored value.
  const box = (await page.locator('.sensor').boundingBox())!
  await page.mouse.move(box.x + box.width / 5, box.y + box.height / 2)
  await expect(page.getByText(/Red 255 raw/)).toBeVisible()

  await page.getByRole('button', { name: 'Export', exact: true }).first().click()
  const preview = page.getByAltText('Full frame source preview')
  await expect(preview).toBeVisible()
  const pixels = (url: string) =>
    page.evaluate(async (src) => {
      const img = new Image()
      img.src = src
      await img.decode()
      const canvas = document.createElement('canvas')
      canvas.width = img.naturalWidth
      canvas.height = img.naturalHeight
      const ctx = canvas.getContext('2d')!
      ctx.drawImage(img, 0, 0)
      return [4, 12, 20].map((x) => [...ctx.getImageData(x, 4, 1, 1).data])
    }, url)
  expect(await pixels((await preview.getAttribute('src'))!)).toEqual(expected)

  await page.evaluate(() => Reflect.deleteProperty(window, 'showSaveFilePicker'))
  const saving = page.waitForEvent('download')
  await page.getByRole('button', { name: 'Save preview PNG' }).click()
  const saved = await readFile(await (await saving).path())
  expect(await pixels('data:image/png;base64,' + saved.toString('base64'))).toEqual(expected)
})

test('transparency notices appear only for images with transparent pixels', async ({ page }) => {
  const notices = page.getByText(/stored pixel values/)
  await load(page, 'stripes.png', stripes)
  await expect(notices).toHaveCount(1)
  await page.getByRole('button', { name: 'Export', exact: true }).first().click()
  await expect(notices).toHaveCount(2)
  await page.keyboard.press('Escape')
  await expect(page.getByRole('dialog')).toHaveCount(0)
  await load(page, 'opaque.png', encodePng(4, 4, 8, Array(4 * 4 * 4).fill(255)))
  await expect(notices).toHaveCount(0)
})

test('one transparent pixel does not darken a 16-bit grayscale image', async ({ page }) => {
  const ramp = Array.from({ length: 2001 }, (_, i) => i)
  await load(page, 'opaque-ramp.png', encodePng(69, 1, 16, ramp))
  const max = page.getByLabel('Max value')
  const opaque = Number(await max.inputValue())
  expect(opaque).toBeLessThanOrEqual(2000)
  await load(page, 'corner-ramp.png', encodePng(69, 2, 16, ramp.flatMap((v) => [v, v ? 65535 : 0])))
  // Leaving out one hidden sample can move the percentile by one gray level.
  await expect.poll(async () => Math.abs(Number(await max.inputValue()) - opaque)).toBeLessThanOrEqual(1)
})

test('stain view and its figure preview leave hidden pixels transparent', async ({ page }) => {
  // Left half: hidden dark red. Right half: opaque light purple.
  const halves = Array.from({ length: 24 * 8 }, (_, i) =>
    i % 24 < 12 ? [160, 20, 20, 0] : [200, 170, 230, 255],
  ).flat()
  await load(page, 'halves histology.png', encodePng(24, 4, 8, halves))
  await page.getByRole('button', { name: 'Analysis', exact: true }).first().click()
  await page.getByRole('button', { name: 'Hematoxylin OD' }).click()
  await expect(page.locator('.image-label')).toContainText('OD')
  const alpha = () =>
    page.locator('.sensor').evaluate((canvas: HTMLCanvasElement) =>
      [1 / 4, 3 / 4].map(
        (x) =>
          canvas
            .getContext('2d')!
            .getImageData(Math.floor(canvas.width * x), Math.floor(canvas.height / 2), 1, 1).data[3],
      ),
    )
  await expect.poll(alpha).toEqual([0, 255])
  await page.getByRole('button', { name: 'Export', exact: true }).first().click()
  const preview = page.getByAltText('Full frame source preview')
  await expect(preview).toBeVisible()
  expect(
    await preview.evaluate(async (img: HTMLImageElement) => {
      await img.decode()
      const canvas = document.createElement('canvas')
      canvas.width = img.naturalWidth
      canvas.height = img.naturalHeight
      const ctx = canvas.getContext('2d')!
      ctx.drawImage(img, 0, 0)
      return [6, 18].map((x) => ctx.getImageData(x, 4, 1, 1).data[3])
    }),
  ).toEqual([0, 255])
})
