/**
 * Clean-room browser video-stack frame sampler for `.mp4` / `.webm` (and `.mov` / `.ogv`).
 *
 * Uses `HTMLVideoElement` + `OffscreenCanvas` (falling back to `HTMLCanvasElement`)
 * with WebCodecs `VideoDecoder` feature detection, strict frame/memory guardrails,
 * and deterministic uniform-FPS timestamp sampling into raw `Uint8Array` planes
 * (`RGB` or ITU-R BT.709 grayscale) + `timeIncrementS`.
 */

export const DEFAULT_VIDEO_SAMPLE_FPS = 10
export const DEFAULT_MAX_VIDEO_FRAMES = 300
export const DEFAULT_MAX_VIDEO_MEMORY_BYTES = 128 * 1024 * 1024 // 128 MiB
export const DEFAULT_SEEK_TIMEOUT_MS = 10_000

export const SUPPORTED_VIDEO_EXTENSIONS = ['.mp4', '.m4v', '.webm', '.mov', '.ogv'] as const
export const SUPPORTED_VIDEO_MIME_TYPES = [
  'video/mp4',
  'video/webm',
  'video/ogg',
  'video/quicktime',
] as const

export interface WebCodecsCapabilities {
  hasVideoDecoder: boolean
  hasEncodedVideoChunk: boolean
  hasOffscreenCanvas: boolean
  supported: boolean
}

export interface VideoSampleTimestampOptions {
  /** Target sampling rate in frames per second (default: 10). */
  fps?: number
  /** Maximum number of frames to extract (default: 300). */
  maxFrames?: number
  /** Optional clip start time in seconds (default: 0). */
  startTimeS?: number
  /** Optional clip end time in seconds (default: durationS). */
  endTimeS?: number
}

export interface VideoSampleSchedule {
  timestampsS: number[]
  fps: number
  timeIncrementS: number
  durationS: number
  startTimeS: number
  endTimeS: number
  truncatedByMaxFrames: boolean
}

export interface VideoFrameSurface {
  width: number
  height: number
  drawVideoAndReadRgba: (video: VideoElementLike) => Uint8ClampedArray
  dispose?: () => void
}

export interface VideoElementLike {
  src: string
  muted: boolean
  playsInline?: boolean
  preload?: string
  crossOrigin?: string | null
  currentTime: number
  readonly duration: number
  readonly videoWidth: number
  readonly videoHeight: number
  readonly readyState: number
  load?: () => void
  pause?: () => void
  removeAttribute?: (qualifiedName: string) => void
  addEventListener: (
    type: string,
    listener: (ev: Event) => void,
    options?: { once?: boolean },
  ) => void
  removeEventListener: (type: string, listener: (ev: Event) => void) => void
}

export interface VideoSamplerAdapter {
  createVideoElement: () => VideoElementLike
  createObjectURL: (blob: Blob) => string
  revokeObjectURL: (url: string) => void
  createSurface: (width: number, height: number) => VideoFrameSurface
}

export interface VideoExtractOptions extends VideoSampleTimestampOptions {
  /** If true, converts sampled frames to 1-channel BT.709 grayscale; otherwise 3-channel RGB. */
  grayscale?: boolean
  /** Hard memory ceiling in bytes for all extracted raw pixel planes (default: 128 MiB). */
  maxMemoryBytes?: number
  /** Optional max width for aspect-preserving downscaling during canvas draw. */
  maxWidth?: number
  /** Optional max height for aspect-preserving downscaling during canvas draw. */
  maxHeight?: number
  /** Per-frame seek timeout in milliseconds (default: 10000). */
  seekTimeoutMs?: number
  /** Optional progress callback invoked after each sampled frame. */
  onProgress?: (completedFrames: number, totalFrames: number) => void
  /** Optional adapter override for deterministic headless unit testing. */
  adapter?: VideoSamplerAdapter
}

export interface ExtractedVideoStack {
  width: number
  height: number
  channels: 1 | 3
  frameCount: number
  planes: Uint8Array[]
  timestampsS: number[]
  fps: number
  timeIncrementS: number
  durationS: number
  totalBytes: number
  truncatedByGuardrail: boolean
  decoderBackend: 'html-video-canvas' | 'webcodecs'
  webCodecsAvailable: boolean
}

function normalizeMimeType(mime?: string | null): string {
  if (!mime) return ''
  return mime.split(';')[0]!.trim().toLowerCase()
}

function extractLowercaseExtension(filename: string): string {
  const clean = filename.split(/[?#]/)[0]!.trim()
  const base = clean.split(/[/\\]/).pop() ?? ''
  const dot = base.lastIndexOf('.')
  return dot >= 0 ? base.slice(dot).toLowerCase() : ''
}

/**
 * Check whether a file, Blob, or filename represents a browser-decodable video container
 * (`.mp4`, `.m4v`, `.webm`, `.mov`, `.ogv`). Note: `.avi` is decoded directly in Rust/WASM.
 */
export function isSupportedVideoFile(
  fileOrName: File | Blob | string,
  mimeType?: string,
): boolean {
  if (typeof fileOrName === 'string') {
    const ext = extractLowercaseExtension(fileOrName)
    if ((SUPPORTED_VIDEO_EXTENSIONS as readonly string[]).includes(ext)) {
      return true
    }
    const normMime = normalizeMimeType(mimeType)
    return (SUPPORTED_VIDEO_MIME_TYPES as readonly string[]).includes(normMime)
  }

  const blobMime = normalizeMimeType(mimeType ?? fileOrName.type)
  if ((SUPPORTED_VIDEO_MIME_TYPES as readonly string[]).includes(blobMime)) {
    return true
  }

  if ('name' in fileOrName && typeof fileOrName.name === 'string') {
    const ext = extractLowercaseExtension(fileOrName.name)
    if ((SUPPORTED_VIDEO_EXTENSIONS as readonly string[]).includes(ext)) {
      return true
    }
  }

  return false
}

/**
 * Feature-detect browser WebCodecs (`VideoDecoder` / `EncodedVideoChunk`) and `OffscreenCanvas`.
 */
export function detectWebCodecsSupport(
  scope: Record<string, unknown> = globalThis as unknown as Record<string, unknown>,
): WebCodecsCapabilities {
  const hasVideoDecoder = typeof scope['VideoDecoder'] === 'function'
  const hasEncodedVideoChunk = typeof scope['EncodedVideoChunk'] === 'function'
  const hasOffscreenCanvas = typeof scope['OffscreenCanvas'] === 'function'
  return {
    hasVideoDecoder,
    hasEncodedVideoChunk,
    hasOffscreenCanvas,
    supported: hasVideoDecoder && hasEncodedVideoChunk,
  }
}

/**
 * Compute uniform-FPS frame sampling timestamps for a video of `durationS` seconds,
 * honoring `startTimeS`, `endTimeS`, and `maxFrames` guardrails.
 */
export function computeVideoSampleTimestamps(
  durationS: number,
  options: VideoSampleTimestampOptions = {},
): VideoSampleSchedule {
  if (!Number.isFinite(durationS) || durationS < 0) {
    throw new RangeError(`Invalid video duration: ${durationS}`)
  }

  const fps = options.fps ?? DEFAULT_VIDEO_SAMPLE_FPS
  if (!Number.isFinite(fps) || fps <= 0) {
    throw new RangeError(`Sampling FPS must be a positive finite number, got ${fps}`)
  }

  const maxFrames = options.maxFrames ?? DEFAULT_MAX_VIDEO_FRAMES
  if (!Number.isInteger(maxFrames) || maxFrames < 1) {
    throw new RangeError(`maxFrames must be an integer >= 1, got ${maxFrames}`)
  }

  const rawStart = options.startTimeS ?? 0
  if (!Number.isFinite(rawStart) || rawStart < 0) {
    throw new RangeError(`startTimeS must be >= 0, got ${rawStart}`)
  }
  const startTimeS = Math.min(rawStart, durationS)

  const rawEnd = options.endTimeS ?? durationS
  if (!Number.isFinite(rawEnd) || rawEnd < 0) {
    throw new RangeError(`endTimeS must be >= 0, got ${rawEnd}`)
  }
  const endTimeS = Math.max(startTimeS, Math.min(rawEnd, durationS))

  const timeIncrementS = 1 / fps
  const spanS = endTimeS - startTimeS

  if (durationS === 0 || spanS <= 1e-9) {
    return {
      timestampsS: [startTimeS],
      fps,
      timeIncrementS,
      durationS,
      startTimeS,
      endTimeS,
      truncatedByMaxFrames: false,
    }
  }

  // Exact uniform grid spaced by 1/fps within [startTimeS, endTimeS]
  const naturalCount = Math.floor(spanS * fps + 1e-9) + 1
  const truncatedByMaxFrames = naturalCount > maxFrames
  const count = Math.min(naturalCount, maxFrames)

  const timestampsS: number[] = new Array(count)
  for (let i = 0; i < count; i++) {
    const t = startTimeS + i * timeIncrementS
    // Guard against seeking slightly past EOF on browsers that fail to emit `seeked` at exact duration
    const clamped = t > endTimeS ? endTimeS : t
    timestampsS[i] = Number(clamped.toFixed(9))
  }

  return {
    timestampsS,
    fps,
    timeIncrementS,
    durationS,
    startTimeS,
    endTimeS,
    truncatedByMaxFrames,
  }
}

/**
 * Estimate raw extracted pixel buffer size in bytes before allocating planes.
 */
export function estimateVideoStackBytes(
  width: number,
  height: number,
  frameCount: number,
  grayscale = false,
): number {
  const channels = grayscale ? 1 : 3
  return Math.max(0, Math.floor(width)) * Math.max(0, Math.floor(height)) * channels * Math.max(0, Math.floor(frameCount))
}

function resolveTargetDimensions(
  srcW: number,
  srcH: number,
  maxWidth?: number,
  maxHeight?: number,
): { width: number; height: number } {
  let scale = 1
  if (maxWidth && maxWidth > 0 && srcW > maxWidth) {
    scale = Math.min(scale, maxWidth / srcW)
  }
  if (maxHeight && maxHeight > 0 && srcH > maxHeight) {
    scale = Math.min(scale, maxHeight / srcH)
  }
  return {
    width: Math.max(1, Math.round(srcW * scale)),
    height: Math.max(1, Math.round(srcH * scale)),
  }
}

function rgbaToPlane(rgba: Uint8ClampedArray, width: number, height: number, grayscale: boolean): Uint8Array {
  const pixelCount = width * height
  if (rgba.length < pixelCount * 4) {
    throw new Error(`Canvas returned ${rgba.length} RGBA bytes, expected ${pixelCount * 4}`)
  }
  if (grayscale) {
    const out = new Uint8Array(pixelCount)
    for (let i = 0, p = 0; i < pixelCount; i++, p += 4) {
      out[i] = Math.round(0.2126 * rgba[p]! + 0.7152 * rgba[p + 1]! + 0.0722 * rgba[p + 2]!)
    }
    return out
  }
  const out = new Uint8Array(pixelCount * 3)
  for (let i = 0, p = 0, q = 0; i < pixelCount; i++, p += 4, q += 3) {
    out[q] = rgba[p]!
    out[q + 1] = rgba[p + 1]!
    out[q + 2] = rgba[p + 2]!
  }
  return out
}

function createDefaultBrowserAdapter(): VideoSamplerAdapter {
  if (typeof document === 'undefined' || typeof URL === 'undefined' || typeof URL.createObjectURL !== 'function') {
    throw new Error('Browser video frame extraction requires DOM HTMLVideoElement and URL.createObjectURL')
  }
  return {
    createVideoElement: () => {
      const video = document.createElement('video')
      video.muted = true
      video.playsInline = true
      video.preload = 'auto'
      video.crossOrigin = 'anonymous'
      return video as unknown as VideoElementLike
    },
    createObjectURL: (blob: Blob) => URL.createObjectURL(blob),
    revokeObjectURL: (url: string) => URL.revokeObjectURL(url),
    createSurface: (width: number, height: number): VideoFrameSurface => {
      if (typeof OffscreenCanvas !== 'undefined') {
        const offscreen = new OffscreenCanvas(width, height)
        const ctx = offscreen.getContext('2d', { willReadFrequently: true })
        if (!ctx) {
          throw new Error('Failed to acquire 2D context on OffscreenCanvas')
        }
        return {
          width,
          height,
          drawVideoAndReadRgba: (video: VideoElementLike) => {
            ctx.drawImage(video as unknown as CanvasImageSource, 0, 0, width, height)
            return ctx.getImageData(0, 0, width, height).data
          },
          dispose: () => {
            offscreen.width = 0
            offscreen.height = 0
          },
        }
      }
      const canvas = document.createElement('canvas')
      canvas.width = width
      canvas.height = height
      const ctx = canvas.getContext('2d', { willReadFrequently: true })
      if (!ctx) {
        throw new Error('Failed to acquire 2D context on HTMLCanvasElement')
      }
      return {
        width,
        height,
        drawVideoAndReadRgba: (video: VideoElementLike) => {
          ctx.drawImage(video as unknown as CanvasImageSource, 0, 0, width, height)
          return ctx.getImageData(0, 0, width, height).data
        },
        dispose: () => {
          canvas.width = 0
          canvas.height = 0
        },
      }
    },
  }
}

function waitForVideoEvent(
  video: VideoElementLike,
  successEvent: string,
  timeoutMs: number,
  action: () => void,
): Promise<void> {
  return new Promise<void>((resolve, reject) => {
    let settled = false
    const cleanup = () => {
      video.removeEventListener(successEvent, onSuccess)
      video.removeEventListener('error', onError)
      clearTimeout(timer)
    }
    const onSuccess = () => {
      if (settled) return
      settled = true
      cleanup()
      resolve()
    }
    const onError = () => {
      if (settled) return
      settled = true
      cleanup()
      reject(new Error(`Video decode error while awaiting '${successEvent}'`))
    }
    const timer = setTimeout(() => {
      if (settled) return
      settled = true
      cleanup()
      reject(new Error(`Timed out after ${timeoutMs} ms awaiting video '${successEvent}'`))
    }, timeoutMs)

    video.addEventListener(successEvent, onSuccess, { once: true })
    video.addEventListener('error', onError, { once: true })
    try {
      action()
    } catch (err) {
      if (!settled) {
        settled = true
        cleanup()
        reject(err)
      }
    }
  })
}

/**
 * Sample frames uniformly from a browser-decodable video Blob (`.mp4` / `.webm`)
 * into tightly packed raw `Uint8Array` planes (`RGB` or grayscale) with `timeIncrementS`
 * and strict frame-count & memory-budget guardrails.
 */
export async function extractVideoFramesFromBlob(
  blob: Blob,
  options: VideoExtractOptions = {},
): Promise<ExtractedVideoStack> {
  if (!blob || blob.size === 0) {
    throw new Error('Cannot extract video frames from an empty Blob')
  }

  const maxMemoryBytes = options.maxMemoryBytes ?? DEFAULT_MAX_VIDEO_MEMORY_BYTES
  if (!Number.isFinite(maxMemoryBytes) || maxMemoryBytes <= 0) {
    throw new RangeError(`maxMemoryBytes must be positive, got ${maxMemoryBytes}`)
  }

  const seekTimeoutMs = options.seekTimeoutMs ?? DEFAULT_SEEK_TIMEOUT_MS
  const grayscale = options.grayscale ?? false
  const channels: 1 | 3 = grayscale ? 1 : 3
  const webCodecs = detectWebCodecsSupport()
  const adapter = options.adapter ?? createDefaultBrowserAdapter()

  let objectUrl: string | undefined
  let video: VideoElementLike | undefined
  let surface: VideoFrameSurface | undefined

  try {
    objectUrl = adapter.createObjectURL(blob)
    video = adapter.createVideoElement()

    await waitForVideoEvent(video, 'loadeddata', seekTimeoutMs, () => {
      video!.src = objectUrl!
      video!.load?.()
    })
    if (video.readyState < 2) {
      throw new Error(`Video did not decode frame 0 (readyState=${video.readyState})`)
    }

    const srcWidth = video.videoWidth
    const srcHeight = video.videoHeight
    if (!Number.isFinite(srcWidth) || !Number.isFinite(srcHeight) || srcWidth <= 0 || srcHeight <= 0) {
      throw new Error(`Video reported invalid dimensions: ${srcWidth}x${srcHeight}`)
    }

    let rawDuration = video.duration
    if (rawDuration === Number.POSITIVE_INFINITY) {
      try {
        await waitForVideoEvent(video, 'seeked', Math.min(seekTimeoutMs, 2_000), () => {
          video!.currentTime = 1e7
        })
        rawDuration = video.duration
        if (Number.isFinite(rawDuration) && rawDuration >= 0) {
          await waitForVideoEvent(video, 'seeked', seekTimeoutMs, () => {
            video!.currentTime = 0
          })
        }
      } catch {
        // Explicit rejection handled below
      }
    }
    if (!Number.isFinite(rawDuration) || rawDuration < 0) {
      throw new Error(`Video reported non-finite or invalid duration: ${rawDuration}`)
    }

    const { width, height } = resolveTargetDimensions(
      srcWidth,
      srcHeight,
      options.maxWidth,
      options.maxHeight,
    )

    const schedule = computeVideoSampleTimestamps(rawDuration, options)
    const bytesPerFrame = width * height * channels
    if (bytesPerFrame > maxMemoryBytes) {
      throw new Error(
        `Single video frame (${width}x${height}x${channels} = ${bytesPerFrame} bytes) exceeds memory guardrail (${maxMemoryBytes} bytes)`,
      )
    }

    const maxFramesByMemory = Math.max(1, Math.floor(maxMemoryBytes / bytesPerFrame))
    const truncatedByMemory = schedule.timestampsS.length > maxFramesByMemory
    const timestampsS = truncatedByMemory
      ? schedule.timestampsS.slice(0, maxFramesByMemory)
      : schedule.timestampsS
    const truncatedByGuardrail = schedule.truncatedByMaxFrames || truncatedByMemory

    surface = adapter.createSurface(width, height)
    const planes: Uint8Array[] = []

    for (let i = 0; i < timestampsS.length; i++) {
      const targetTime = timestampsS[i]!
      // Clamp slightly shy of EOF when duration > 0 so browsers always resolve the final frame
      const seekTime =
        rawDuration > 0 && targetTime >= rawDuration
          ? Math.max(0, rawDuration - 1e-4)
          : targetTime

      const alreadyAtTarget =
        video.readyState >= 2 && Math.abs(video.currentTime - seekTime) <= 1e-4

      if (!alreadyAtTarget) {
        await waitForVideoEvent(video, 'seeked', seekTimeoutMs, () => {
          video!.currentTime = seekTime
        })
      }

      const rgba = surface.drawVideoAndReadRgba(video)
      planes.push(rgbaToPlane(rgba, width, height, grayscale))
      options.onProgress?.(i + 1, timestampsS.length)
    }

    return {
      width,
      height,
      channels,
      frameCount: planes.length,
      planes,
      timestampsS,
      fps: schedule.fps,
      timeIncrementS: schedule.timeIncrementS,
      durationS: rawDuration,
      totalBytes: planes.length * bytesPerFrame,
      truncatedByGuardrail,
      decoderBackend: 'html-video-canvas',
      webCodecsAvailable: webCodecs.supported,
    }
  } finally {
    try {
      video?.pause?.()
      if (video) {
        if (video.removeAttribute) video.removeAttribute('src')
        else video.src = ''
        video.load?.()
      }
    } finally {
      if (surface) {
        surface.dispose?.()
        surface.width = 0
        surface.height = 0
      }
      if (objectUrl !== undefined) {
        adapter.revokeObjectURL(objectUrl)
      }
    }
  }
}
