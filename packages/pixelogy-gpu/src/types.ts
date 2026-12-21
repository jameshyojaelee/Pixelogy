export type GpuBackendKind = 'webgpu' | 'webgl2' | 'canvas2d-fallback';
export type BlendMode = 'additive' | 'screen' | 'max';
export type CvdMode = 'none' | 'deuteranopia' | 'protanopia' | 'tritanopia';
export type ProjectionMode = 'slice' | 'mip' | 'sum' | 'mean' | 'stddev';
export type LutPresetName =
  | 'grays'
  | 'grays-inverted'
  | 'cyan'
  | 'magenta'
  | 'yellow'
  | 'viridis'
  | 'magma'
  | 'inferno'
  | 'fire'
  | 'hi-lo'
  | 'red'
  | 'green'
  | 'blue';

export type Plane = Uint16Array | Float32Array;
export type RGB = readonly [number, number, number];
export type Surface = HTMLCanvasElement | OffscreenCanvas;

export interface ChannelRenderConfig {
  channel: number;
  visible?: boolean;
  lut?: LutPresetName;
  displayMin?: number;
  displayMax?: number;
  gamma?: number;
  invert?: boolean;
  opacity?: number;
  /** Independent of the display window. Float HiLo requires a calibrated ceiling. */
  detectorFloor?: number;
  detectorCeiling?: number;
  hiLo?: boolean;
}

/** Image edge (x,y) maps to (x * zoom + panX, y * zoom + panY) in backing pixels. */
export interface ViewportCamera {
  panX: number;
  panY: number;
  zoom: number;
}

/** One co-registered tile per channel. Treat data as immutable until replaced or cleared. */
export interface PlaneUploadInput {
  channel: number;
  width: number;
  height: number;
  data: Plane;
}

export interface RenderOverlayState {
  hiLo?: boolean;
  cvd?: CvdMode;
  blendMode?: BlendMode;
  /** Immutable row-major display opacity. Fully opaque is 255. */
  sourceAlpha?: Uint8Array;
  /** Immutable row-major cell IDs. Replace the array on change. Zero is background. */
  labels?: Uint32Array;
  contours?: boolean;
  /** Indexed by cell ID. Zero means unassigned. Re-submit after in-place edits. */
  gateLut?: Uint8Array;
  /** 256 immutable sRGB RGBA entries. Alpha controls gate fill. */
  gateColors?: Uint8Array;
}

export interface PixelReadout {
  x: number;
  y: number;
  /** Exact raw values keyed by channel, including hidden planes. */
  values: Record<number, number>;
}

export interface TileRenderer {
  readonly backend: GpuBackendKind;
  /** Last hardware failure, if the renderer degraded. */
  readonly fallbackReason?: string;
  /** No canvas selects headless software. Set backing dimensions on the canvas itself. */
  init(canvas?: Surface): Promise<void>;
  uploadPlane(input: PlaneUploadInput): void;
  /** Atomically replace all active planes, clearing stale channels/dimensions while preserving camera. */
  replacePlanes(inputs: readonly PlaneUploadInput[]): void;
  /** Replace per-channel overrides. Omitted channels use their defaults. */
  setChannels(channels: readonly ChannelRenderConfig[]): void;
  setCamera(camera: ViewportCamera): void;
  setOverlays(state: RenderOverlayState): void;
  /** Draw synchronously. In headless mode return the display bytes. */
  render(): Uint8ClampedArray | void;
  /** Software reference image for the same scene. No GPU readback. */
  renderToPixels(width?: number, height?: number): Uint8ClampedArray;
  /** Source coordinates, independent of zoom or LUT. */
  readPixel(x: number, y: number): PixelReadout | null;
  clear(): void;
  dispose(): void;
}
