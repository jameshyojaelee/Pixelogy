import { LUT_NAMES, cvdModes, srgbToLinear } from './luts.js';
import type { ChannelRenderConfig, PlaneUploadInput, RenderOverlayState, ViewportCamera } from './types.js';

export const BATCH_SIZE = 8;
export type Kind = 'u16' | 'f32';
export interface Scene {
  planes: Map<number, PlaneUploadInput>;
  channels: Map<number, ChannelRenderConfig>;
  overlays: RenderOverlayState;
  camera?: ViewportCamera;
}

function channelSettings(plane: PlaneUploadInput, config: ChannelRenderConfig = plane, hiLo = false) {
  const float = plane.data instanceof Float32Array;
  const {
    displayMin = 0,
    displayMax = float ? 1 : 65535,
    detectorFloor = 0,
    detectorCeiling = float ? 1 : 65535,
    gamma = 1,
    opacity = 1,
    lut = 'grays',
    invert = false,
  } = config;
  const row = LUT_NAMES.indexOf(lut);
  const lo = Math.fround(displayMin),
    hi = Math.fround(displayMax);
  const floor = Math.fround(detectorFloor),
    ceiling = Math.fround(detectorCeiling);
  const gain = Math.fround(gamma),
    alpha = Math.fround(opacity);
  if (
    ![lo, hi, floor, ceiling, gain, alpha].every(Number.isFinite) ||
    lo >= hi ||
    floor >= ceiling ||
    gain <= 0 ||
    alpha < 0 ||
    alpha > 1 ||
    row < 0
  )
    throw new RangeError('Invalid display or detector range');
  return {
    plane,
    lo,
    hi,
    floor,
    ceiling,
    gamma: gain,
    alpha: config.visible === false ? 0 : alpha,
    row,
    invert,
    clip: (!float || config.detectorCeiling !== undefined) && (lut === 'hi-lo' || (config.hiLo ?? hiLo)),
  };
}
export type Layer = ReturnType<typeof channelSettings>;
export interface Batch {
  kind: Kind;
  layers: Layer[];
}
export interface Frame {
  width: number;
  height: number;
  sourceWidth: number;
  sourceHeight: number;
  camera: ViewportCamera;
  overlays: RenderOverlayState;
  batches: Batch[];
}

export function dimensions(width: number, height: number) {
  if (!Number.isSafeInteger(width) || width <= 0 || !Number.isSafeInteger(height) || height <= 0)
    throw new RangeError('Expected positive integer dimensions');
}
export function frame(scene: Scene, width: number, height: number): Frame {
  dimensions(width, height);
  const { planes, overlays } = scene;
  const first = planes.values().next().value;
  const sourceWidth = first?.width ?? 1,
    sourceHeight = first?.height ?? 1;
  if (overlays.sourceAlpha && overlays.sourceAlpha.length !== sourceWidth * sourceHeight)
    throw new RangeError('Source opacity dimensions do not match the image');
  if (
    (overlays.labels && overlays.labels.length !== sourceWidth * sourceHeight) ||
    (overlays.gateColors && overlays.gateColors.length !== 1024)
  )
    throw new RangeError('Label mask or gate palette size mismatch');
  const zoom = Math.min(width / sourceWidth, height / sourceHeight);
  const camera = scene.camera ?? {
    zoom,
    panX: (width - sourceWidth * zoom) / 2,
    panY: (height - sourceHeight * zoom) / 2,
  };
  const batches: Batch[] = [];
  // Stable slots across contrast, solo or channel toggles. No raw re-upload.
  for (const kind of ['u16', 'f32'] as const) {
    let batch: Batch | undefined;
    for (const plane of planes.values()) {
      if (plane.data instanceof Uint16Array !== (kind === 'u16')) continue;
      if (!batch || batch.layers.length === BATCH_SIZE) {
        batch = { kind, layers: [] };
        batches.push(batch);
      }
      batch.layers.push(channelSettings(plane, scene.channels.get(plane.channel), overlays.hiLo));
    }
  }
  return { width, height, sourceWidth, sourceHeight, camera, overlays, batches };
}

// Shared std140/WGSL layout: camera, pass, labels, then 2 vec4 per layer.
export const PARAM_FLOATS = 12 + BATCH_SIZE * 8;
export function parameters(f: Frame, i: number): Float32Array<ArrayBuffer> {
  const { camera: c, overlays: o, batches } = f;
  const batch = batches[i];
  const p = new Float32Array(PARAM_FLOATS);
  p.set([
    c.panX,
    c.panY,
    c.zoom,
    f.height,
    batch?.layers.length ?? 0,
    Number(i === 0),
    ['additive', 'screen', 'max'].indexOf(o.blendMode ?? 'additive'),
    cvdModes.indexOf(o.cvd ?? 'none'),
    Number(!!o.labels),
    Number(o.contours !== false),
    f.sourceWidth,
    f.sourceHeight,
  ]);
  batch?.layers.forEach((l, j) => {
    const halfMid = Math.fround(0.25 * (l.lo + l.hi));
    const halfSpan = Math.fround(0.5 * (l.hi - l.lo));
    p.set(
      [halfMid, halfSpan, l.gamma, l.alpha, l.floor, l.ceiling, l.row, Number(l.invert) + 2 * Number(l.clip)],
      12 + j * 8,
    );
  });
  return p;
}

const defaultGates = new Uint8Array(1024);
for (let i = 1; i < 256; ++i) {
  defaultGates.set(
    [
      [0, 221, 255, 128],
      [255, 168, 0, 128],
      [245, 113, 205, 128],
      [53, 225, 142, 128],
    ][(i - 1) % 4]!,
    4 * i,
  );
}
export function gatePalette(colors: Uint8Array = defaultGates): Float32Array<ArrayBuffer> {
  return Float32Array.from(colors, (v, i) => (i % 4 === 3 ? v / 255 : srgbToLinear(v / 255)));
}
