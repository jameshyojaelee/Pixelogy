import { beforeAll, describe, expect, it } from 'vitest'
import { encodePng } from '../../tests/png'
import { ensureWasmReady, openSource } from './data'

const open = (name: string, png: Buffer) => openSource(new File([new Uint8Array(png)], name))
const ramp = Array.from({ length: 2000 }, (_, i) => i)

describe('transparent PNG display windows', () => {
  beforeAll(async () => {
    expect(await ensureWasmReady()).toBe(true)
  })

  it('opens a grayscale ramp the same way with or without a transparent pixel', async () => {
    const opaque = await open('opaque.png', encodePng(50, 1, 16, ramp))
    const corner = await open('corner.png', encodePng(50, 2, 16, ramp.flatMap((v) => [v, v ? 65535 : 0])))
    expect(corner.pngDisplayAlpha?.[0]).toBe(0)
    expect(opaque.windows![0]).toBeLessThan(2000)
    // Dropping one of 2,000 samples can move the 99.8th percentile by one gray level at most.
    expect(Math.abs(corner.windows![0]! - opaque.windows![0]!)).toBeLessThanOrEqual(1)
  })

  it('ignores hidden samples when choosing contrast but keeps them in the raw plane', async () => {
    const samples = ramp.flatMap((v, i) => (i < 1000 ? [65535, 0] : [v, 65535]))
    const d = await open('hidden-bright.png', encodePng(50, 2, 16, samples))
    expect(d.windows![0]).toBeLessThan(2000)
    expect([...d.planes[0]![0]!]).toEqual(ramp.map((v, i) => (i < 1000 ? 65535 : v)))
  })

  it('still picks a usable window when every pixel is transparent', async () => {
    const d = await open('empty.png', encodePng(50, 2, 16, ramp.flatMap((v) => [v, 0])))
    expect(d.windows![0]).toBeGreaterThan(1)
    expect(d.windows![0]).toBeLessThan(2000)
  })

  it('keeps the full range for color PNGs so channel balance does not shift', async () => {
    const samples = ramp.flatMap((v, i) => [v, v >> 1, v >> 2, i ? 65535 : 0])
    const d = await open('color.png', encodePng(50, 4, 16, samples))
    expect(d.windows).toEqual([65535, 65535, 65535])
  })
})
