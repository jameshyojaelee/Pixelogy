import { crc32, deflateSync } from 'node:zlib'

/** Encodes generated samples as a PNG. Channels: 1 gray, 2 gray + alpha, 3 RGB, 4 RGBA. */
export function encodePng(width: number, channels: 1 | 2 | 3 | 4, depth: 8 | 16, samples: ArrayLike<number>) {
  const row = width * channels * (depth / 8)
  const height = samples.length / (width * channels)
  const raw = Buffer.alloc((row + 1) * height)
  for (let i = 0; i < samples.length; i++) {
    const at = Math.floor(i / (width * channels)) + 1 + i * (depth / 8)
    if (depth === 16) raw.writeUInt16BE(samples[i]!, at)
    else raw[at] = samples[i]!
  }
  const chunk = (type: string, data: Buffer) => {
    const body = Buffer.concat([Buffer.from(type), data])
    const out = Buffer.alloc(body.length + 8)
    out.writeUInt32BE(data.length)
    body.copy(out, 4)
    out.writeUInt32BE(crc32(body), body.length + 4)
    return out
  }
  const header = Buffer.alloc(13)
  header.writeUInt32BE(width)
  header.writeUInt32BE(height, 4)
  header[8] = depth
  header[9] = { 1: 0, 2: 4, 3: 2, 4: 6 }[channels]
  return Buffer.concat([
    Buffer.from('89504e470d0a1a0a', 'hex'),
    chunk('IHDR', header),
    chunk('IDAT', deflateSync(raw)),
    chunk('IEND', Buffer.alloc(0)),
  ])
}
