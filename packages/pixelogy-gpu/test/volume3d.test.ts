import { describe, expect, it, vi } from 'vitest';
import {
  VOLUME3D_FRAGMENT_GLSL,
  VOLUME3D_FRAGMENT_WGSL,
  VOLUME3D_UNIFORM_FLOATS,
  VOLUME3D_VERTEX_GLSL,
  VOLUME3D_VERTEX_WGSL,
  createVolume3dRenderer,
  raycastPickLabel3d,
  type Volume3dFrameSpec,
  type Volume3dInputVolume,
  type Volume3dRenderMode,
} from '../src/index.js';

function makeLinearLut(): Uint8Array {
  const lut = new Uint8Array(256);
  for (let i = 0; i < 256; i += 1) lut[i] = i;
  return lut;
}

/**
 * Synthetic 32x32x32 3D volume containing two touching spheres:
 * - Sphere 1 (label=1) centered at (x=11, y=16, z=16), radius=5
 * - Sphere 2 (label=2) centered at (x=21, y=16, z=16), radius=5
 * Plus optional Z-stacked spheres when `zStack` is enabled.
 */
function makeTwoSpheresVolume(opts: { zStack?: boolean } = {}): Volume3dInputVolume {
  const vx = 32;
  const vy = 32;
  const nz = 32;
  const n = vx * vy * nz;
  const ch0 = new Uint8Array(n);
  const labels = new Uint32Array(n);

  const s1 = opts.zStack ? { cx: 16, cy: 16, cz: 22, r: 5 } : { cx: 11, cy: 16, cz: 16, r: 5 };
  const s2 = opts.zStack ? { cx: 16, cy: 16, cz: 10, r: 5 } : { cx: 21, cy: 16, cz: 16, r: 5 };

  for (let z = 0; z < nz; z += 1) {
    for (let y = 0; y < vy; y += 1) {
      for (let x = 0; x < vx; x += 1) {
        const idx = z * vx * vy + y * vx + x;
        const d1 = Math.hypot(x - s1.cx, y - s1.cy, z - s1.cz);
        const d2 = Math.hypot(x - s2.cx, y - s2.cy, z - s2.cz);
        if (d1 <= s1.r) {
          labels[idx] = 1;
          ch0[idx] = Math.round(255 * Math.max(0.2, 1 - d1 / (s1.r + 1)));
        } else if (d2 <= s2.r) {
          labels[idx] = 2;
          ch0[idx] = Math.round(255 * Math.max(0.2, 1 - d2 / (s2.r + 1)));
        }
      }
    }
  }

  const lut = makeLinearLut();
  const zero = new Uint8Array(256);
  return {
    vx,
    vy,
    nz,
    channels: [
      {
        data: ch0,
        lutR: zero,
        lutG: lut,
        lutB: lut,
        visible: true,
      },
    ],
    labels,
    labelIntensities: new Float32Array([0, 0.25, 0.9]),
  };
}

function makeBaseSpec(overrides: Partial<Volume3dFrameSpec> = {}): Volume3dFrameSpec {
  return {
    width: 64,
    height: 64,
    yaw: 0,
    pitch: 0,
    zoom: 1.0,
    zScale: 1.0,
    mode: 'segmented_surface',
    clipX: [0, 1],
    clipY: [0, 1],
    clipZ: [0, 1],
    alphaDensity: 2.0,
    isoThreshold: 0.35,
    selectedLabelId: null,
    labelColorMode: 'glasbey',
    showLabels: true,
    ...overrides,
  };
}

describe('Hardware WebGPU / WebGL2 / Canvas2D 3D Volume & Surface Engine', () => {
  it('declares valid WGSL and GLSL ES 3.00 3D texture raymarching shaders covering all 4 modes', () => {
    expect(VOLUME3D_UNIFORM_FLOATS).toBe(36);
    expect(VOLUME3D_VERTEX_WGSL).toContain('@vertex');
    expect(VOLUME3D_FRAGMENT_WGSL).toContain('texture_3d<f32>');
    expect(VOLUME3D_FRAGMENT_WGSL).toContain('texture_3d<u32>');
    expect(VOLUME3D_FRAGMENT_WGSL).toContain('textureSampleLevel(volumeTex');
    expect(VOLUME3D_FRAGMENT_WGSL).toContain('textureLoad(labelTex');
    expect(VOLUME3D_FRAGMENT_WGSL).toContain('blinnPhong');
    expect(VOLUME3D_FRAGMENT_WGSL).toContain('glasbeyColor');
    expect(VOLUME3D_FRAGMENT_WGSL).toContain('viridisColor');

    expect(VOLUME3D_VERTEX_GLSL.startsWith('#version 300 es')).toBe(true);
    expect(VOLUME3D_FRAGMENT_GLSL.startsWith('#version 300 es')).toBe(true);
    expect(VOLUME3D_FRAGMENT_GLSL).toContain('sampler3D uVolumeTex');
    expect(VOLUME3D_FRAGMENT_GLSL).toContain('usampler3D uLabelTex');
  });

  it('falls back to deterministic Canvas2D in headless Node and renders all 4 modes with clip planes & selection highlight', async () => {
    let lastBlitted: Uint8ClampedArray | null = null;
    const mockCanvas = {
      width: 64,
      height: 64,
      getContext: (kind: string) => {
        if (kind === '2d') {
          return {
            createImageData: (w: number, h: number) => ({
              width: w,
              height: h,
              data: new Uint8ClampedArray(w * h * 4),
            }),
            putImageData: (img: { data: Uint8ClampedArray }) => {
              lastBlitted = new Uint8ClampedArray(img.data);
            },
          };
        }
        return null;
      },
    } as unknown as HTMLCanvasElement;

    const renderer = await createVolume3dRenderer(mockCanvas);
    expect(renderer.backend).toBe('canvas2d');

    const vol = makeTwoSpheresVolume();
    renderer.uploadVolume(vol);

    const modes: Volume3dRenderMode[] = ['mip', 'alpha', 'isosurface', 'segmented_surface'];
    for (const mode of modes) {
      const pixels = renderer.render(makeBaseSpec({ mode }));
      expect(pixels).toBeInstanceOf(Uint8ClampedArray);
      expect(pixels!.length).toBe(64 * 64 * 4);
      expect(lastBlitted?.length).toBe(64 * 64 * 4);

      // Center-left sphere should be visibly brighter than dark background (8, 10, 15)
      const leftSphereIdx = (32 * 64 + 27) * 4;
      const lum = pixels![leftSphereIdx]! + pixels![leftSphereIdx + 1]! + pixels![leftSphereIdx + 2]!;
      expect(lum, `Mode ${mode} failed to shade sphere 1`).toBeGreaterThan(60);
    }

    // Selected label ID highlight visibly brightens sphere 1 compared to unselected
    const unsel = renderer.render(makeBaseSpec({ mode: 'segmented_surface', selectedLabelId: null }))!;
    const sel = renderer.render(makeBaseSpec({ mode: 'segmented_surface', selectedLabelId: 1 }))!;
    const pIdx = (32 * 64 + 27) * 4;
    expect(sel[pIdx]! + sel[pIdx + 1]!).toBeGreaterThan(unsel[pIdx]! + unsel[pIdx + 1]!);

    // Intensity color mode produces distinct shading from Glasbey
    const intMode = renderer.render(
      makeBaseSpec({ mode: 'segmented_surface', labelColorMode: 'intensity' }),
    )!;
    const rightIdx = (32 * 64 + 37) * 4;
    expect(intMode[rightIdx]! !== unsel[rightIdx]! || intMode[rightIdx + 1]! !== unsel[rightIdx + 1]!).toBe(
      true,
    );

    renderer.dispose();
  });

  it('picks exact 3D instance label IDs on synthetic touching spheres, respecting clip planes and orbit yaw', async () => {
    const mockCanvas = {
      width: 64,
      height: 64,
      getContext: () => null,
    } as unknown as HTMLCanvasElement;

    const renderer = await createVolume3dRenderer(mockCanvas);
    const sideBySide = makeTwoSpheresVolume({ zStack: false });
    renderer.uploadVolume(sideBySide);

    const spec = makeBaseSpec({ width: 64, height: 64, yaw: 0, pitch: 0, zoom: 1.0 });

    // Left sphere (x=11/32 -> ndcX < 0) vs Right sphere (x=21/32 -> ndcX > 0) vs empty corner
    expect(renderer.pickLabelAt(27, 32, spec)).toBe(1);
    expect(renderer.pickLabelAt(37, 32, spec)).toBe(2);
    expect(renderer.pickLabelAt(2, 2, spec)).toBeNull();

    // Clipping away the left half (clipX = [0.5, 1]) hides sphere 1 while keeping sphere 2
    const clippedSpec = makeBaseSpec({ clipX: [0.5, 1.0] });
    expect(renderer.pickLabelAt(27, 32, clippedSpec)).toBeNull();
    expect(renderer.pickLabelAt(37, 32, clippedSpec)).toBe(2);

    // Z-stacked spheres: sphere 1 at z=22 (front when yaw=0), sphere 2 at z=10 (front when yaw=PI)
    const zStacked = makeTwoSpheresVolume({ zStack: true });
    renderer.uploadVolume(zStacked);
    expect(renderer.pickLabelAt(32, 32, makeBaseSpec({ yaw: 0 }))).toBe(1);
    expect(renderer.pickLabelAt(32, 32, makeBaseSpec({ yaw: Math.PI }))).toBe(2);

    // Direct raycastPickLabel3d matches renderer.pickLabelAt identically
    expect(
      raycastPickLabel3d(
        { vx: zStacked.vx, vy: zStacked.vy, nz: zStacked.nz, labels: zStacked.labels! },
        32,
        32,
        makeBaseSpec({ yaw: Math.PI }),
      ),
    ).toBe(2);

    renderer.dispose();
  });

  it('initializes hardware WebGPU backend when navigator.gpu is present and writes 256-byte-aligned 3D textures', async () => {
    const writeTextureCalls: Array<{ bytesPerRow: number; size: number[] }> = [];
    const submitSpy = vi.fn();
    const destroySpy = vi.fn();

    const mockDevice = {
      createBindGroupLayout: vi.fn(() => ({})),
      createPipelineLayout: vi.fn(() => ({})),
      createShaderModule: vi.fn(({ code }: { code: string }) => ({ code })),
      createRenderPipelineAsync: vi.fn(async () => ({})),
      createBuffer: vi.fn(() => ({ destroy: vi.fn() })),
      createSampler: vi.fn(() => ({})),
      createTexture: vi.fn((desc: { size: number[] }) => ({
        size: desc.size,
        createView: vi.fn(() => ({})),
        destroy: vi.fn(),
      })),
      createBindGroup: vi.fn(() => ({})),
      queue: {
        writeTexture: vi.fn(
          (
            _dest: unknown,
            _data: unknown,
            layout: { bytesPerRow: number },
            size: number[],
          ) => {
            writeTextureCalls.push({ bytesPerRow: layout.bytesPerRow, size });
          },
        ),
        writeBuffer: vi.fn(),
        submit: submitSpy,
      },
      createCommandEncoder: vi.fn(() => ({
        beginRenderPass: vi.fn(() => ({
          setPipeline: vi.fn(),
          setBindGroup: vi.fn(),
          draw: vi.fn(),
          end: vi.fn(),
        })),
        finish: vi.fn(() => ({})),
      })),
      destroy: destroySpy,
    };

    const origDescriptor = Object.getOwnPropertyDescriptor(globalThis, 'navigator');
    Object.defineProperty(globalThis, 'navigator', {
      configurable: true,
      value: {
        gpu: {
          getPreferredCanvasFormat: () => 'bgra8unorm',
          requestAdapter: async () => ({
            requestDevice: async () => mockDevice,
          }),
        },
      },
    });
    const origStage = (globalThis as Record<string, unknown>)['GPUShaderStage'];
    const origBufUsage = (globalThis as Record<string, unknown>)['GPUBufferUsage'];
    const origTexUsage = (globalThis as Record<string, unknown>)['GPUTextureUsage'];
    (globalThis as Record<string, unknown>)['GPUShaderStage'] = { FRAGMENT: 2 };
    (globalThis as Record<string, unknown>)['GPUBufferUsage'] = { UNIFORM: 64, COPY_DST: 8 };
    (globalThis as Record<string, unknown>)['GPUTextureUsage'] = { TEXTURE_BINDING: 4, COPY_DST: 2 };

    try {
      const mockCanvas = {
        width: 64,
        height: 64,
        getContext: (kind: string) =>
          kind === 'webgpu'
            ? {
                configure: vi.fn(),
                unconfigure: vi.fn(),
                getCurrentTexture: () => ({ createView: () => ({}) }),
              }
            : null,
      } as unknown as HTMLCanvasElement;

      const renderer = await createVolume3dRenderer(mockCanvas);
      expect(renderer.backend).toBe('webgpu');

      // Odd width 13 -> 13*4 = 52 bytes unaligned, must be padded to 256-byte row alignment
      const vol = makeTwoSpheresVolume();
      renderer.uploadVolume(vol);
      expect(writeTextureCalls.length).toBe(3);
      for (const call of writeTextureCalls) {
        expect(call.bytesPerRow % 256).toBe(0);
      }

      renderer.render(makeBaseSpec({ mode: 'segmented_surface', selectedLabelId: 1 }));
      expect(submitSpy).toHaveBeenCalledTimes(1);
      expect(renderer.pickLabelAt(27, 32, makeBaseSpec())).toBe(1);

      renderer.dispose();
      expect(destroySpy).toHaveBeenCalledTimes(1);
    } finally {
      if (origDescriptor) {
        Object.defineProperty(globalThis, 'navigator', origDescriptor);
      } else {
        delete (globalThis as Record<string, unknown>)['navigator'];
      }
      (globalThis as Record<string, unknown>)['GPUShaderStage'] = origStage;
      (globalThis as Record<string, unknown>)['GPUBufferUsage'] = origBufUsage;
      (globalThis as Record<string, unknown>)['GPUTextureUsage'] = origTexUsage;
    }
  });
});
