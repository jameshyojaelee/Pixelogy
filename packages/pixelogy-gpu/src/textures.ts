import { linearLuts, LUT_NAMES } from './luts.js';
import { gatePalette, type Frame, type Kind } from './scene.js';
import type { Format } from './shaders/shared.js';

export type TextureFormat = Format | 'rgba16float' | 'rgba32float' | 'r32uint' | 'r8uint';
export interface Spec {
  format: TextureFormat;
  width: number;
  height: number;
  layers?: number;
}
type BufferData = Uint8Array | Uint16Array | Uint32Array | Float32Array;
export interface DeviceTextures<T> {
  create(spec: Spec): T;
  write(texture: T, spec: Spec, data: BufferData, layer: number): void;
  destroy(texture: T): void;
}

const emptyMask = new Uint32Array(1);
const emptyGate = new Uint8Array(1);

/** One array per batch. Reuse storage between frames and update only replaced layers.
 * The source tile belongs to the caller. This pool holds only its current channel set. */
export class TexturePool<T> {
  private slots = new Map<string, { spec: Spec; texture: T; sources: unknown[] }>();
  constructor(
    private readonly ops: DeviceTextures<T>,
    private readonly formats: Record<Kind, Format>,
  ) {}

  sync(f: Frame) {
    const live = new Set<string>();
    const get = (
      key: string,
      spec: Spec,
      upload?: (put: (version: unknown, make: () => BufferData, layer?: number) => void) => void,
    ) => {
      live.add(key);
      let slot = this.slots.get(key);
      const old = slot?.spec;
      if (
        !old ||
        old.format !== spec.format ||
        old.layers !== spec.layers ||
        old.width !== spec.width ||
        old.height !== spec.height
      ) {
        if (slot) {
          this.slots.delete(key);
          this.ops.destroy(slot.texture);
        }
        slot = { texture: this.ops.create(spec), spec, sources: [] };
        this.slots.set(key, slot);
      }
      const active = slot!;
      upload?.((version, make, layer = 0) => {
        if (active.sources[layer] === version) return;
        this.ops.write(active.texture, spec, make(), layer);
        active.sources[layer] = version;
      });
      return active.texture;
    };
    const size = { width: f.sourceWidth, height: f.sourceHeight };
    const atlases = f.batches.map((batch, i) =>
      get('planes' + i, { ...size, format: this.formats[batch.kind], layers: batch.layers.length }, (put) => {
        batch.layers.forEach(({ plane }, j) => put(plane.data, () => plane.data, j));
      }),
    );
    const hdr = [0, 1].map((i) =>
      get('hdr' + i, { width: f.width, height: f.height, format: 'rgba16float' }),
    );
    const palettes = get('luts', { width: 256, height: LUT_NAMES.length, format: 'rgba32float' }, (put) =>
      put(linearLuts, () => linearLuts),
    );
    const o = f.overlays;
    const labels = get(
      'labels',
      { ...(o.labels ? size : { width: 1, height: 1 }), format: 'r32uint' },
      (put) => put(o.labels ?? emptyMask, () => o.labels ?? emptyMask),
    );
    const input = o.gateLut?.length ? o.gateLut : emptyGate;
    const width = Math.min(input.length, 2048),
      height = Math.ceil(input.length / width);
    const gates = get('gates', { width, height, format: 'r8uint' }, (put) =>
      put(o.gateLut ? o : emptyGate, () => {
        if (width * height === input.length) return input;
        const padded = new Uint8Array(width * height);
        padded.set(input);
        return padded;
      }),
    );
    const colors = get('colors', { width: 256, height: 1, format: 'rgba32float' }, (put) =>
      put(o.gateColors ?? 'default', () => gatePalette(o.gateColors)),
    );
    for (const [key, slot] of this.slots)
      if (!live.has(key)) {
        this.ops.destroy(slot.texture);
        this.slots.delete(key);
      }
    return { atlases, hdr, palettes, labels, gates, colors };
  }

  clear() {
    for (const slot of this.slots.values()) this.ops.destroy(slot.texture);
    this.slots.clear();
  }
}

export interface Backend {
  draw(f: Frame): void;
  clear?(): void;
  dispose(): void;
}
