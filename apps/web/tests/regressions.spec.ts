import { test, expect, type Page } from '@playwright/test'

const click = (p: Page, name: string) => p.getByRole('button', { name, exact: true }).first().click()
const close = async (p: Page) => {
  await p.keyboard.press('Escape')
  await expect(p.getByRole('dialog')).toHaveCount(0)
}
async function open(p: Page, sample = 'Confocal 4-Ch 3D Z-Stack') {
  await click(p, sample)
  await expect(p.locator('.engine')).toContainText(/webgpu|webgl2|canvas2d/)
  await expect(p.locator('.sensor')).not.toHaveCSS('clip-path', 'none')
}

const errors = new Map<Page, string[]>()
test.beforeEach(async ({ page }) => {
  errors.set(page, [])
  page.on('pageerror', (e) => errors.get(page)!.push(e.message))
  await page.goto('/')
})
test.afterEach(({ page }) => {
  expect(errors.get(page)).toEqual([])
  errors.delete(page)
})

test('transparent PNG keeps hidden colors out of the viewport', async ({ page }) => {
  // Three stripes: transparent red, half-transparent green, opaque blue.
  const buffer = Buffer.from(
    'iVBORw0KGgoAAAANSUhEUgAAABgAAAAICAYAAADjoT9jAAAAH0lEQVR4nGP4z8DAgA8DiQa8mOH/f7x41IJRCwa/BQDv/h8QFVFtJwAAAABJRU5ErkJggg==',
    'base64',
  )
  await page.locator('input[type=file]').setInputFiles({ name: 'stripes.png', mimeType: 'image/png', buffer })
  await expect(page.locator('.image-label')).toContainText('24 × 8')
  const pixels = (selector: string) =>
    page.locator(selector).evaluate((canvas: HTMLCanvasElement) => {
      const ctx = canvas.getContext('2d')!
      return [1 / 5, 1 / 2, 4 / 5].map((x) => [
        ...ctx.getImageData(Math.floor(canvas.width * x), Math.floor(canvas.height / 2), 1, 1).data,
      ])
    })
  const expected = [[0, 0, 0, 0], [0, 255, 0, 128], [0, 0, 255, 255]]
  await expect.poll(() => pixels('.sensor')).toEqual(expected)
  await page.getByRole('button', { name: 'Split channels (⇧S)' }).click()
  await expect.poll(() => pixels('.split-tile:last-child canvas')).toEqual(expected)
})

test('theme and wordmark follow the app against opposite OS preferences', async ({ page }) => {
  for (const dark of [true, false]) {
    await page.emulateMedia({ colorScheme: dark ? 'light' : 'dark', reducedMotion: 'reduce' })
    const primary = page.locator('.launch .primary')
    await expect(primary).toHaveCSS('background-image', 'none')
    await expect(primary).toHaveCSS('color', dark ? 'rgb(9, 9, 11)' : 'rgb(250, 250, 250)')
    await expect(primary).toHaveCSS('background-color', dark ? 'rgb(244, 244, 245)' : 'rgb(20, 21, 23)')
    await expect(page.locator('.app')).toHaveCSS(
      'background-color',
      dark ? 'rgb(9, 9, 11)' : 'rgb(247, 247, 245)',
    )
    await expect(page.locator('nav')).toHaveCSS(
      'background-color',
      dark ? 'rgb(17, 18, 20)' : 'rgb(255, 255, 255)',
    )
    await click(page, 'Preferences')
    const pixels = await page.locator('.sheet img').evaluate(async (img: HTMLImageElement) => {
      await img.decode()
      const canvas = document.createElement('canvas')
      canvas.width = img.naturalWidth
      canvas.height = img.naturalHeight
      const ctx = canvas.getContext('2d')!
      ctx.drawImage(img, 0, 0)
      const data = ctx.getImageData(180, 0, 500, canvas.height).data
      for (let i = 0; i < data.length; i += 4) if (data[i + 3] === 255) return [...data.slice(i, i + 3)]
      return []
    })
    expect(pixels).toEqual(dark ? [243, 244, 246] : [17, 18, 20])
    await close(page)
    await click(page, 'AI Studio')
    await expect(page.locator('.sheet')).toHaveCSS(
      'background-color',
      dark ? 'rgb(17, 18, 20)' : 'rgb(255, 255, 255)',
    )
    await expect(page.locator('.lucide-sparkles')).toHaveCount(0)
    await expect(page.locator('.privacy-strip button')).toHaveCount(3)
    await close(page)
    await click(page, dark ? 'Light Print' : 'Dark Studio')
  }
})

test('continuous drags commit once per range, including Z', async ({ page }) => {
  await open(page)
  for (const name of ['Gamma', 'Z slice']) {
    const slider = page.getByRole('slider', { name })
    const original = await slider.inputValue()
    const b = (await slider.boundingBox())!
    await page.mouse.move(b.x + b.width * 0.25, b.y + b.height / 2)
    await page.mouse.down()
    await page.mouse.move(b.x + b.width * 0.85, b.y + b.height / 2, { steps: 8 })
    await page.mouse.up()
    const changed = await slider.inputValue()
    expect(changed).not.toEqual(original)
    await page.keyboard.press('Control+z')
    await expect(slider).toHaveValue(original)
    await expect(page.getByRole('button', { name: 'Undo' })).toBeDisabled()
    await click(page, 'Redo')
    await expect(slider).toHaveValue(changed)
    await click(page, 'Undo')
  }
})

test('zoom and pan in the margin survive quantification and rail resizing', async ({ page }) => {
  await open(page)
  const view = page.locator('.viewport')
  const readout = page.getByTitle('Native pixels')
  const original = await readout.innerText()
  const b = (await view.boundingBox())!
  await page.mouse.move(b.x + 20, b.y + 100)
  await page.mouse.wheel(0, 100)
  await expect(readout).not.toHaveText(original)
  const zoom = await readout.innerText()
  const clip = () => page.locator('.sensor').evaluate((e) => e.style.clipPath)
  const old = await clip()
  await page.mouse.down()
  await page.mouse.move(b.x + 40, b.y + 120, { steps: 4 })
  await page.mouse.up()
  const moved = await clip()
  expect(moved).not.toEqual(old)
  await click(page, 'Quantification')
  await expect(page.locator('.quant-body')).toBeVisible()
  await click(page, 'Toggle project rail')
  await expect(view).not.toHaveCSS('width', b.width + 'px')
  await expect(readout).toHaveText(zoom)
  expect(await clip()).toBe(moved)
})

test('backwards line selects only near the segment, even after losing space keyup', async ({ page }) => {
  await open(page)
  await click(page, 'Line')
  const b = (await page.locator('.viewport').boundingBox())!
  const x = b.x + b.width / 2,
    y = b.y + b.height / 2
  await page.mouse.move(x + 60, y + 60)
  await page.mouse.down()
  await page.mouse.move(x - 60, y - 60, { steps: 6 })
  await page.mouse.up()
  await click(page, 'Select')
  await page.mouse.click(x + 45, y - 45)
  await expect(page.locator('.overlay .Line line')).toHaveCount(1)
  await page.evaluate(() => {
    window.dispatchEvent(new KeyboardEvent('keydown', { code: 'Space' }))
    window.dispatchEvent(new Event('blur'))
  })
  await page.mouse.click(x + 1, y + 1)
  await expect(page.locator('.overlay .chosen line')).toHaveCount(1)
  await page.mouse.click(x + 86, y + 86)
  await expect(page.locator('.overlay .chosen line')).toHaveCount(0)
})

test('Fiji and Unified shortcuts stay distinct with a focused slider and Option digits', async ({ page }) => {
  await open(page)
  await page.getByRole('slider', { name: 'Gamma' }).focus()
  await page.evaluate(() =>
    document.activeElement!.dispatchEvent(
      new KeyboardEvent('keydown', { bubbles: true, altKey: true, key: '™', code: 'Digit2' }),
    ),
  )
  await expect(page.locator('.channels .lucide-eye-off')).toHaveCount(3)
  await page.keyboard.press('Control+k')
  await expect(page.getByRole('dialog', { name: 'Commands' })).toBeVisible()
  await close(page)
  const body = page.locator('.quant-body')
  await page.keyboard.press('k')
  await expect(body).toHaveCount(0)
  await page.keyboard.press('Shift+k')
  await expect(body).toBeVisible()
  await click(page, 'Quantification')
  await click(page, 'Preferences')
  await page.getByRole('switch', { name: 'Fiji Classic Keymap' }).click()
  await close(page)
  await page.keyboard.press('Shift+k')
  await page.keyboard.press('k')
  await expect(body).toHaveCount(0)
  await page.keyboard.press('Control+k')
  await expect(body).toBeVisible()
  await expect(page.getByRole('dialog')).toHaveCount(0)
})

test('Gemini uses native generateContent and every CLI omits the model override', async ({ page }) => {
  const requests: Record<string, unknown>[] = []
  await page.route('https://generativelanguage.googleapis.com/**', async (route) => {
    requests.push({ url: route.request().url(), ...route.request().postDataJSON() })
    await route.fulfill({ json: { candidates: [{ content: { parts: [{ text: 'Gemini reply' }] } }] } })
  })
  const clis = ['claude', 'codex', 'gemini']
  await page.route('http://127.0.0.1:47851/**', async (route) => {
    if (route.request().url().endsWith('/api/ai-cli')) {
      requests.push(route.request().postDataJSON())
      await route.fulfill({ json: { text: 'CLI reply' } })
    } else
      await route.fulfill({
        json: { result: {}, detectedClis: clis.map((cli) => ({ cli, installed: true })) },
      })
  })
  await open(page)
  await click(page, 'AI Studio')
  await click(page, 'Local & API keys')
  await page.getByLabel('Cloud provider').selectOption('Google Gemini')
  await page.getByPlaceholder('API key').fill('test')
  await page.getByPlaceholder('Model ID').fill('test-model')
  await click(page, 'Use Google Gemini')
  await page.getByPlaceholder('Ask Google Gemini').fill('Compare the bands')
  await click(page, 'Send prompt')
  await expect(page.locator('.reply')).toHaveText('Gemini reply')
  expect(requests[0].url).toBe(
    'https://generativelanguage.googleapis.com/v1beta/models/test-model:generateContent',
  )
  expect(JSON.stringify(requests[0].contents)).toContain('Compare the bands')
  await click(page, 'Run Reviewer #2 Nature Audit')
  await expect(page.locator('.reply').last()).toContainText('Preflight flags')
  expect(requests).toHaveLength(1)
  for (const cli of clis) {
    await close(page)
    await click(page, 'AI Studio')
    await click(page, 'Use ' + cli + ' CLI')
    await page.getByPlaceholder(/^Ask /).fill('Review colocalization')
    await click(page, 'Send prompt')
    await expect(page.locator('.reply')).toHaveText('CLI reply')
    expect(requests.at(-1)).toMatchObject({ tool: cli })
    expect(requests.at(-1)).not.toHaveProperty('model')
  }
  expect(requests).toHaveLength(4)
})

test('Claude model picker supports 5.5, 5 series, custom IDs, effort, and 5.6 science notice', async ({
  page,
}) => {
  const requests: Record<string, unknown>[] = []
  await page.route('https://api.anthropic.com/**', async (route) => {
    requests.push({ target: 'anthropic', ...route.request().postDataJSON() })
    await route.fulfill({ json: { content: [{ type: 'text', text: 'Anthropic 5.5 reply' }] } })
  })
  await page.route('http://127.0.0.1:47851/**', async (route) => {
    if (route.request().url().endsWith('/api/ai-cli')) {
      requests.push({ target: 'cli', ...route.request().postDataJSON() })
      await route.fulfill({ json: { text: 'Claude CLI pinned reply' } })
    } else {
      await route.fulfill({
        json: { result: {}, detectedClis: [{ cli: 'claude', installed: true }] },
      })
    }
  })

  await open(page)
  await click(page, 'AI Studio')

  // 1. Configure Claude CLI with Claude Sonnet 5.5 + High effort via AI Studio
  await page.getByLabel('Subscription CLI model').selectOption('claude-sonnet-5-5')
  await page.getByLabel('Subscription CLI effort').selectOption('high')
  await click(page, 'Use claude CLI')
  await page.getByPlaceholder('Ask Claude CLI (Sub)').fill('Check blot saturation')
  await click(page, 'Send prompt')
  await expect(page.locator('.reply').last()).toHaveText('Claude CLI pinned reply')
  expect(requests.at(-1)).toMatchObject({
    target: 'cli',
    tool: 'claude',
    model: 'claude-sonnet-5-5',
    effort: 'high',
  })

  // 2. Switch to Claude Opus 5.6 live inside Copilot -> notice appears -> 1-click pin Opus 5.5
  await page.getByLabel('Copilot model').selectOption('claude-opus-5-6')
  await expect(page.locator('.ai-science-notice')).toContainText('Claude 5.6')
  await page.locator('.ai-science-notice').getByRole('button', { name: 'Opus 5.5' }).click()
  await expect(page.getByLabel('Copilot model')).toHaveValue('claude-opus-5-5')
  await expect(page.locator('.ai-science-notice')).toHaveCount(0)

  // 3. Switch to Claude 5 series (`claude-sonnet-5`) inside Copilot and verify wire payload
  await page.getByLabel('Copilot model').selectOption('claude-sonnet-5')
  await page.getByPlaceholder('Ask Claude CLI (Sub)').fill('Evaluate TPN normalization')
  await click(page, 'Send prompt')
  expect(requests.at(-1)).toMatchObject({
    target: 'cli',
    tool: 'claude',
    model: 'claude-sonnet-5',
    effort: 'high',
  })

  // 4. Direct Anthropic API defaults to claude-sonnet-5-5 and accepts custom model snapshots
  await close(page)
  await click(page, 'AI Studio')
  await click(page, 'Local & API keys')
  await page.getByLabel('Cloud provider').selectOption('Anthropic')
  await expect(page.getByPlaceholder('Model ID')).toHaveValue('claude-sonnet-5-5')
  await page.getByPlaceholder('API key').fill('sk-ant-test')
  await page.getByLabel('Cloud model preset').selectOption('__custom__')
  await page.getByPlaceholder('Model ID').fill('claude-opus-5-20260601')
  await page.getByLabel('Cloud reasoning effort').selectOption('xhigh')
  await click(page, 'Use Anthropic')
  await page.getByPlaceholder('Ask Anthropic').fill('Summarize fluorescence channels')
  await click(page, 'Send prompt')
  await expect(page.locator('.reply').last()).toHaveText('Anthropic 5.5 reply')
  expect(requests.at(-1)).toMatchObject({
    target: 'anthropic',
    model: 'claude-opus-5-20260601',
    thinking: { type: 'adaptive' },
    output_config: { effort: 'xhigh' },
  })
})

test('automatic and manual analysis use separate contours and thresholds', async ({ page }) => {
  await open(page, '12-Plex Spatial Tissue')
  await click(page, 'Analysis')
  await expect(page.locator('aside .metrics')).toContainText('Nuclei (WASM)')
  const cut = page.getByRole('slider', { name: 'Cut %' })
  await expect(cut).toHaveCount(0)
  const mask = page.getByRole('switch', { name: 'Sobel mask contours' })
  await mask.click()
  await click(page, 'Home')
  await open(page, 'Colony & Wound Assays')
  await click(page, 'Analysis')
  await expect(page.getByRole('button', { name: 'Automatic' })).toBeVisible()
  await expect(cut).toHaveCount(0)
  await expect(mask).toHaveCount(0)
  await click(page, 'Manual mask')
  await expect(mask).toHaveAttribute('aria-checked', 'true')
  const count = page.locator('aside .metrics').getByText('Colonies').locator('..').locator('strong')
  const before = await count.innerText()
  await cut.press('Home')
  await expect(count).not.toHaveText(before)
  await click(page, 'Automatic')
  await expect(mask).toHaveCount(0)
})

test('text drags retain native behavior and cancelled file drags dismiss the overlay', async ({ page }) => {
  const events = await page.evaluate(() => {
    const dataTransfer = new DataTransfer()
    dataTransfer.setData('text/plain', 'selected')
    return ['dragover', 'drop'].map((type) =>
      window.dispatchEvent(new DragEvent(type, { dataTransfer, cancelable: true })),
    )
  })
  expect(events).toEqual([true, true])
  await expect(page.locator('.drop')).toHaveCount(0)
  await page.evaluate(() => {
    const dataTransfer = new DataTransfer()
    dataTransfer.items.add(new File(['test'], 'a.tif'))
    window.dispatchEvent(new DragEvent('dragover', { dataTransfer }))
  })
  await expect(page.locator('.drop')).toBeVisible()
  await page.evaluate(() => window.dispatchEvent(new DragEvent('dragend')))
  await expect(page.locator('.drop')).toHaveCount(0)
})

test('offset bands are matched by center and lane indexes clamp after removal', async ({ page }) => {
  await open(page, 'Western Blot Dilution')
  const b = (await page.locator('.viewport').boundingBox())!
  const x = b.x + b.width / 2,
    y = b.y + b.height / 2
  const draw = async (tool: string, left: number, right: number, h: number) => {
    await click(page, tool)
    await page.mouse.move(x + left, y - h)
    await page.mouse.down()
    await page.mouse.move(x + right, y + h, { steps: 4 })
    await page.mouse.up()
  }
  await draw('Lane', -80, 40, 100)
  await draw('Band', -100, 10, 15)
  await draw('Lane', 60, 130, 100)
  await click(page, 'Analysis')
  const lane = page.getByRole('combobox', { name: 'Lane', exact: true })
  const band = page.getByRole('combobox', { name: 'Target band' })
  await expect(lane).toHaveValue('0')
  await expect(band).toHaveValue('0')
  await expect(page.locator('aside .metrics')).not.toContainText('N/A')
  await lane.selectOption({ value: '1' })
  await expect(lane).toHaveValue('1')
  await expect(band).toBeDisabled()
  await click(page, 'ROIs · 3')
  await click(page, 'Remove 3')
  await click(page, 'Analysis')
  await expect(lane).toHaveValue('0')
  await expect(band).toHaveValue('0')
  await expect(page.locator('aside .metrics')).not.toContainText('N/A')
})

test('an undersized figure carries a warning instead of a checkmark', async ({ page }) => {
  await open(page)
  await click(page, 'Export')
  const badge = page.locator('.sheet .tag', { hasText: /Below \d+ dpi/ })
  await expect(badge).toHaveClass(/amber/)
  await expect(badge.locator('.lucide-shield-alert')).toHaveCount(1)
})

test('a delayed ROI read and a stale read error cannot replace newer work', async ({ page }) => {
  await open(page)
  const result = await page.evaluate(async () => {
    const pending: (() => void)[] = []
    for (const fail of [false, true]) {
      const file = new File([], 'slow.roi')
      const value = new DataView(new ArrayBuffer(64))
      value.setUint32(0, 0x496f7574)
      value.setUint8(6, 1)
      value.setUint16(12, 12)
      value.setUint16(14, 12)
      file.arrayBuffer = () =>
        new Promise((resolve, reject) => {
          pending.push(() => (fail ? reject(Error('stale read')) : resolve(value.buffer)))
        })
      const dataTransfer = new DataTransfer()
      dataTransfer.items.add(file)
      window.dispatchEvent(new DragEvent('drop', { dataTransfer }))
    }
    const control = document.querySelector<HTMLButtonElement>('nav [title="Blot & Gel"]')!
    control.click()
    await Promise.resolve()
    pending.forEach((finish) => finish())
    return pending.length
  })
  expect(result).toBe(2)
  await expect(page.locator('.filename')).toContainText('Protein Gel Dilution (NIH)')
  await expect(page.locator('footer')).toContainText('NIH ImageJ (gel.tif)')
  await expect(page.locator('.tabs')).toContainText('ROIs · 0')
  await expect(page.getByText('stale read')).toHaveCount(0)
})

test('all 5 real bundled public specimens open from mode cards with source citations', async ({ page }) => {
  await page.goto('/')
  const cases = [
    ['Protein Gel Dilution (NIH)', 'NIH ImageJ (gel.tif)'],
    ['BPAE Fluorescent Cells (NIH)', 'FluorescentCells.tif'],
    ['U2OS Hoechst Nuclei (BBBC039)', 'Broad BBBC039v1'],
    ['Colonic Glands H-DAB (CMMI)', 'CMMI (ULB) / scikit-image'],
    ['Clonogenic Dish (NIH)', 'Cell_Colony.tif'],
  ] as const
  for (const [name, cite] of cases) {
    await page.locator('nav').getByRole('button', { name: 'Home' }).click()
    await page.getByRole('button', { name }).click()
    await expect(page.locator('.filename')).toContainText(name)
    await expect(page.locator('footer')).toContainText(cite)
    await expect(page.locator('canvas').first()).toBeVisible()
  }
})

test('stalled bridge sockets time out offline and close', async ({ page }) => {
  await page.addInitScript(() => {
    const Native = window.WebSocket
    const closed: string[] = []
    Object.assign(window, { closedPorts: closed })
    window.WebSocket = new Proxy(Native, {
      construct(target, args) {
        const port = new URL(args[0]).port
        if (['47841', '47831', '47851'].includes(port))
          return {
            close() {
              closed.push(port)
            },
          }
        return Reflect.construct(target, args)
      },
    })
  })
  await page.reload()
  await expect(page.locator('footer .led.unknown')).toHaveCount(3)
  await click(page, 'Open BioSuite')
  await expect(page.locator('footer .led.offline')).toHaveCount(3)
  expect(await page.evaluate(() => Reflect.get(window, 'closedPorts').sort())).toEqual([
    '47831',
    '47841',
    '47851',
  ])
})

test('immediate undo cancels pending lane detection', async ({ page }) => {
  await open(page, 'Western Blot Dilution')
  const gamma = page.getByRole('slider', { name: 'Gamma' })
  await gamma.press('ArrowRight')
  await expect(gamma).not.toHaveValue('1')
  await page.evaluate(() => {
    for (const key of ['1', 'z']) window.dispatchEvent(new KeyboardEvent('keydown', { ctrlKey: true, key }))
  })
  await expect(gamma).toHaveValue('1')
  await expect(page.getByRole('button', { name: 'Redo' })).toBeEnabled()
  await expect(page.locator('.overlay g')).toHaveCount(0)
  await expect(page.locator('.tabs .active')).toHaveText('Display')
})

test('an isolated float NaN leaves the other line-profile pixels in place', async ({ page }) => {
  const width = 32
  const bytes = Buffer.alloc(256 + width * width * 4)
  bytes.write('II')
  bytes.writeUInt16LE(42, 2)
  bytes.writeUInt32LE(8, 4)
  const tags = [
    [256, width],
    [257, width],
    [258, 32],
    [259, 1],
    [262, 1],
    [273, 256],
    [277, 1],
    [278, width],
    [279, width * width * 4],
    [339, 3],
  ]
  bytes.writeUInt16LE(tags.length, 8)
  tags.forEach(([tag, value], i) => {
    const pos = 10 + i * 12
    bytes.writeUInt16LE(tag, pos)
    bytes.writeUInt16LE(tag === 273 || tag === 279 ? 4 : 3, pos + 2)
    bytes.writeUInt32LE(1, pos + 4)
    bytes.writeUInt32LE(value, pos + 8)
  })
  for (let i = 0; i < width * width; i++) bytes.writeFloatLE(i === width * 16 + 10 ? NaN : i, 256 + 4 * i)
  await page
    .locator('[type=file]')
    .setInputFiles({ name: 'floating.tif', mimeType: 'image/tiff', buffer: bytes })
  await expect(page.locator('.image-label')).toContainText('f32')
  await click(page, 'Quantification')
  const points = await page.locator('.quant-body .spark polyline').getAttribute('points')
  expect(points).not.toMatch(/NaN|Infinity/)
  expect(points?.trim().split(/\s+/)).toHaveLength(31)
})
