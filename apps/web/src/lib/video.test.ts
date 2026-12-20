import { describe, expect, it } from 'vitest'
import {
  DEFAULT_MAX_VIDEO_FRAMES,
  DEFAULT_VIDEO_SAMPLE_FPS,
  computeVideoSampleTimestamps,
  detectWebCodecsSupport,
  estimateVideoStackBytes,
  extractVideoFramesFromBlob,
  isSupportedVideoFile,
  type VideoElementLike,
  type VideoSamplerAdapter,
} from './video'

interface MockVideoOptions {
  width: number
  height: number
  duration: number
  failLoad?: boolean
  failSeekAt?: number
}

function createMockAdapter(opts: MockVideoOptions): {
  adapter: VideoSamplerAdapter
  revokedUrls: string[]
  seekHistory: number[]
} {
  const revokedUrls: string[] = []
  const seekHistory: number[] = []
  let urlCounter = 0

  const adapter: VideoSamplerAdapter = {
    createObjectURL: () => `blob:mock-video-${++urlCounter}`,
    revokeObjectURL: (url: string) => {
      revokedUrls.push(url)
    },
    createVideoElement: () => {
      const listeners = new Map<string, Set<(ev: Event) => void>>()
      let currentTime = 0
      let readyState = 0
      let src = ''

      const emit = (type: string) => {
        const set = listeners.get(type)
        if (!set) return
        for (const fn of [...set]) {
          fn(new Event(type))
        }
      }

      const el: VideoElementLike = {
        muted: true,
        playsInline: true,
        preload: 'auto',
        crossOrigin: 'anonymous',
        get src() {
          return src
        },
        set src(val: string) {
          src = val
        },
        get currentTime() {
          return currentTime
        },
        set currentTime(t: number) {
          currentTime = t
          seekHistory.push(t)
          queueMicrotask(() => {
            if (opts.failSeekAt !== undefined && Math.abs(t - opts.failSeekAt) < 1e-3) {
              emit('error')
            } else {
              emit('seeked')
            }
          })
        },
        get duration() {
          return opts.duration
        },
        get videoWidth() {
          return opts.width
        },
        get videoHeight() {
          return opts.height
        },
        get readyState() {
          return readyState
        },
        load: () => {
          queueMicrotask(() => {
            if (!src) return
            if (opts.failLoad) {
              emit('error')
            } else {
              readyState = 4
              emit('loadedmetadata')
              emit('loadeddata')
            }
          })
        },
        pause: () => {},
        removeAttribute: (name: string) => {
          if (name === 'src') src = ''
        },
        addEventListener: (type, listener, options) => {
          let set = listeners.get(type)
          if (!set) {
            set = new Set()
            listeners.set(type, set)
          }
          if (options?.once) {
            const wrapped = (ev: Event) => {
              set!.delete(wrapped)
              listener(ev)
            }
            set.add(wrapped)
          } else {
            set.add(listener)
          }
        },
        removeEventListener: (type, listener) => {
          listeners.get(type)?.delete(listener)
        },
      }
      return el
    },
    createSurface: (width: number, height: number) => ({
      width,
      height,
      drawVideoAndReadRgba: (video: VideoElementLike) => {
        const rgba = new Uint8ClampedArray(width * height * 4)
        const frameTag = Math.min(255, Math.round(video.currentTime * 100))
        for (let i = 0; i < width * height; i++) {
          rgba[i * 4] = frameTag // R encodes timestamp * 100
          rgba[i * 4 + 1] = 100 // G
          rgba[i * 4 + 2] = 50 // B
          rgba[i * 4 + 3] = 255 // A (stripped during extraction)
        }
        return rgba
      },
    }),
  }

  return { adapter, revokedUrls, seekHistory }
}

describe('isSupportedVideoFile', () => {
  it('detects supported browser video extensions and MIME types', () => {
    expect(isSupportedVideoFile('cardiomyocyte_beat.mp4')).toBe(true)
    expect(isSupportedVideoFile('/data/run/ARENA_TRACK.WEBM')).toBe(true)
    expect(isSupportedVideoFile('zebrafish.mov')).toBe(true)
    expect(isSupportedVideoFile('clip.ogv')).toBe(true)
    expect(isSupportedVideoFile('recording.m4v')).toBe(true)
    expect(isSupportedVideoFile('unknown.bin', 'video/webm; codecs="vp9"')).toBe(true)
    expect(isSupportedVideoFile(new Blob(['abc'], { type: 'video/mp4' }))).toBe(true)
  })

  it('rejects non-video and Rust-native container formats', () => {
    expect(isSupportedVideoFile('stack.avi')).toBe(false)
    expect(isSupportedVideoFile('scan.dcm')).toBe(false)
    expect(isSupportedVideoFile('volume.nii.gz')).toBe(false)
    expect(isSupportedVideoFile('blot.tif')).toBe(false)
    expect(isSupportedVideoFile('colony.png')).toBe(false)
    expect(isSupportedVideoFile(new Blob(['abc'], { type: 'image/tiff' }))).toBe(false)
  })
})

describe('computeVideoSampleTimestamps', () => {
  it('generates uniform FPS timestamps and exact timeIncrementS', () => {
    const schedule = computeVideoSampleTimestamps(1.0, { fps: 5 })
    expect(schedule.fps).toBe(5)
    expect(schedule.timeIncrementS).toBeCloseTo(0.2, 9)
    expect(schedule.timestampsS).toEqual([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    expect(schedule.truncatedByMaxFrames).toBe(false)
  })

  it('honors startTimeS, endTimeS, and maxFrames guardrails', () => {
    const schedule = computeVideoSampleTimestamps(10.0, {
      fps: 10,
      startTimeS: 2.0,
      endTimeS: 8.0,
      maxFrames: 4,
    })
    expect(schedule.truncatedByMaxFrames).toBe(true)
    expect(schedule.timestampsS).toEqual([2.0, 2.1, 2.2, 2.3])
    expect(schedule.timeIncrementS).toBeCloseTo(0.1, 9)
  })

  it('handles zero-duration clips and rejects invalid inputs', () => {
    const zero = computeVideoSampleTimestamps(0)
    expect(zero.timestampsS).toEqual([0])
    expect(zero.fps).toBe(DEFAULT_VIDEO_SAMPLE_FPS)
    expect(zero.truncatedByMaxFrames).toBe(false)

    expect(() => computeVideoSampleTimestamps(-1)).toThrow(RangeError)
    expect(() => computeVideoSampleTimestamps(Number.NaN)).toThrow(RangeError)
    expect(() => computeVideoSampleTimestamps(2, { fps: 0 })).toThrow(RangeError)
    expect(() => computeVideoSampleTimestamps(2, { maxFrames: 0 })).toThrow(RangeError)
    expect(DEFAULT_MAX_VIDEO_FRAMES).toBeGreaterThanOrEqual(100)
  })
})

describe('detectWebCodecsSupport', () => {
  it('detects absence and presence of VideoDecoder / EncodedVideoChunk / OffscreenCanvas', () => {
    const none = detectWebCodecsSupport({})
    expect(none.supported).toBe(false)
    expect(none.hasVideoDecoder).toBe(false)
    expect(none.hasOffscreenCanvas).toBe(false)

    const full = detectWebCodecsSupport({
      VideoDecoder: function VideoDecoder() {},
      EncodedVideoChunk: function EncodedVideoChunk() {},
      OffscreenCanvas: function OffscreenCanvas() {},
    })
    expect(full.supported).toBe(true)
    expect(full.hasVideoDecoder).toBe(true)
    expect(full.hasEncodedVideoChunk).toBe(true)
    expect(full.hasOffscreenCanvas).toBe(true)
  })
})

describe('extractVideoFramesFromBlob', () => {
  it('extracts uniform RGB planes, preserves timeIncrementS, and revokes object URL', async () => {
    const { adapter, revokedUrls } = createMockAdapter({
      width: 4,
      height: 2,
      duration: 0.4,
    })
    const progressCalls: Array<[number, number]> = []
    const blob = new Blob([new Uint8Array([1, 2, 3, 4])], { type: 'video/mp4' })

    const result = await extractVideoFramesFromBlob(blob, {
      fps: 5,
      adapter,
      onProgress: (done, total) => progressCalls.push([done, total]),
    })

    expect(result.width).toBe(4)
    expect(result.height).toBe(2)
    expect(result.channels).toBe(3)
    expect(result.frameCount).toBe(3) // t = 0.0, 0.2, 0.4
    expect(result.timeIncrementS).toBeCloseTo(0.2, 9)
    expect(result.totalBytes).toBe(4 * 2 * 3 * 3)
    expect(result.truncatedByGuardrail).toBe(false)
    expect(result.decoderBackend).toBe('html-video-canvas')
    expect(progressCalls).toEqual([
      [1, 3],
      [2, 3],
      [3, 3],
    ])
    // Frame 0: t=0 -> R=0, G=100, B=50; Frame 1: t=0.2 -> R=20; Frame 2: t~0.4 -> R=40
    expect(Array.from(result.planes[0]!.slice(0, 3))).toEqual([0, 100, 50])
    expect(Array.from(result.planes[1]!.slice(0, 3))).toEqual([20, 100, 50])
    expect(Array.from(result.planes[2]!.slice(0, 3))).toEqual([40, 100, 50])
    expect(revokedUrls).toHaveLength(1)
  })

  it('supports grayscale BT.709 conversion, aspect-preserving downscale, and memory guardrails', async () => {
    const { adapter } = createMockAdapter({
      width: 16,
      height: 8,
      duration: 1.0,
    })
    const blob = new Blob([new Uint8Array([9, 8, 7])], { type: 'video/webm' })

    // Downscale to maxWidth=8 => 8x4 grayscale = 32 bytes/frame; cap memory to 70 bytes => max 2 frames
    expect(estimateVideoStackBytes(8, 4, 2, true)).toBe(64)
    const result = await extractVideoFramesFromBlob(blob, {
      fps: 10,
      grayscale: true,
      maxWidth: 8,
      maxMemoryBytes: 70,
      adapter,
    })

    expect(result.width).toBe(8)
    expect(result.height).toBe(4)
    expect(result.channels).toBe(1)
    expect(result.frameCount).toBe(2)
    expect(result.truncatedByGuardrail).toBe(true)
    expect(result.totalBytes).toBe(64)
    // Frame 0: R=0, G=100, B=50 => round(0.2126*0 + 0.7152*100 + 0.0722*50) = round(75.13) = 75
    expect(result.planes[0]![0]).toBe(75)
  })

  it('throws when a single frame exceeds maxMemoryBytes and always revokes object URL on error', async () => {
    const { adapter, revokedUrls } = createMockAdapter({
      width: 100,
      height: 100,
      duration: 1.0,
    })
    const blob = new Blob([new Uint8Array([1, 2])], { type: 'video/mp4' })

    await expect(
      extractVideoFramesFromBlob(blob, {
        maxMemoryBytes: 1024,
        adapter,
      }),
    ).rejects.toThrow(/exceeds memory guardrail/i)
    expect(revokedUrls).toHaveLength(1)

    const failing = createMockAdapter({
      width: 4,
      height: 4,
      duration: 1.0,
      failLoad: true,
    })
    await expect(
      extractVideoFramesFromBlob(blob, { adapter: failing.adapter }),
    ).rejects.toThrow(/Video decode error/i)
    expect(failing.revokedUrls).toHaveLength(1)
  })

  it('rejects NaN and unresolved Infinity durations and releases surface/video resources in finally', async () => {
    const blob = new Blob([new Uint8Array([1, 2, 3])], { type: 'video/webm' })

    const nanMock = createMockAdapter({ width: 4, height: 4, duration: Number.NaN })
    await expect(extractVideoFramesFromBlob(blob, { adapter: nanMock.adapter })).rejects.toThrow(
      /non-finite or invalid duration/i,
    )
    expect(nanMock.revokedUrls).toHaveLength(1)

    const infMock = createMockAdapter({ width: 4, height: 4, duration: Number.POSITIVE_INFINITY })
    await expect(extractVideoFramesFromBlob(blob, { adapter: infMock.adapter })).rejects.toThrow(
      /non-finite or invalid duration/i,
    )
    expect(infMock.revokedUrls).toHaveLength(1)

    let paused = false
    let removedSrc = false
    let loadCalls = 0
    let disposedSurface = false
    const surfaceDims = { width: 4, height: 2 }
    const trackedAdapter: VideoSamplerAdapter = {
      ...createMockAdapter({ width: 4, height: 2, duration: 0.2 }).adapter,
      createVideoElement: () => {
        const base = createMockAdapter({ width: 4, height: 2, duration: 0.2 }).adapter.createVideoElement()
        const origLoad = base.load!
        return {
          ...base,
          get src() {
            return base.src
          },
          set src(v: string) {
            base.src = v
          },
          get currentTime() {
            return base.currentTime
          },
          set currentTime(t: number) {
            base.currentTime = t
          },
          get duration() {
            return base.duration
          },
          get videoWidth() {
            return base.videoWidth
          },
          get videoHeight() {
            return base.videoHeight
          },
          get readyState() {
            return base.readyState
          },
          pause: () => {
            paused = true
          },
          removeAttribute: (name: string) => {
            if (name === 'src') {
              removedSrc = true
              base.src = ''
            }
          },
          load: () => {
            loadCalls += 1
            origLoad()
          },
        }
      },
      createSurface: (w, h) => {
        surfaceDims.width = w
        surfaceDims.height = h
        return {
          get width() {
            return surfaceDims.width
          },
          set width(v: number) {
            surfaceDims.width = v
          },
          get height() {
            return surfaceDims.height
          },
          set height(v: number) {
            surfaceDims.height = v
          },
          drawVideoAndReadRgba: () => new Uint8ClampedArray(w * h * 4),
          dispose: () => {
            disposedSurface = true
          },
        }
      },
    }
    const res = await extractVideoFramesFromBlob(blob, { fps: 5, adapter: trackedAdapter })
    expect(res.frameCount).toBe(2)
    expect(paused).toBe(true)
    expect(removedSrc).toBe(true)
    expect(loadCalls).toBe(2) // initial load + teardown load
    expect(disposedSurface).toBe(true)
    expect(surfaceDims).toEqual({ width: 0, height: 0 })
  })
})
