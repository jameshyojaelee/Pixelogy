/// <reference types="@webgpu/types" />
import { PARAM_FLOATS, parameters, type Frame } from './scene.js';
import { TexturePool, type Backend } from './textures.js';
import type { Surface } from './types.js';
import { hardwareFilter, type ShaderOptions } from './shaders/shared.js';
import { compositeWgsl, displayWgsl, vertexWgsl } from './shaders/wgsl.js';

async function pipeline(device: GPUDevice, target: GPUTextureFormat, options?: ShaderOptions) {
  const visibility = GPUShaderStage.FRAGMENT;
  const texture = (
    binding: number,
    sampleType: GPUTextureSampleType,
    viewDimension: GPUTextureViewDimension = '2d',
  ) => ({ binding, visibility, texture: { sampleType, viewDimension } });
  const entries: GPUBindGroupLayoutEntry[] = [
    { binding: 0, visibility, buffer: { type: 'uniform' } },
    texture(1, 'unfilterable-float'),
  ];
  if (options) {
    const linear = hardwareFilter(options);
    const type = options.format === 'r16uint' ? 'uint' : linear ? 'float' : 'unfilterable-float';
    entries.push(texture(2, type, '2d-array'), texture(3, 'unfilterable-float'));
    if (linear) entries.push({ binding: 4, visibility, sampler: { type: 'filtering' } });
  } else entries.push(texture(2, 'uint'), texture(3, 'uint'), texture(4, 'unfilterable-float'));

  const layout = device.createBindGroupLayout({ entries });
  const render = await device.createRenderPipelineAsync({
    layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }),
    vertex: { module: device.createShaderModule({ code: vertexWgsl }), entryPoint: 'vertex' },
    fragment: {
      module: device.createShaderModule({ code: options ? compositeWgsl(options) : displayWgsl }),
      entryPoint: 'fragment',
      targets: [{ format: target }],
    },
  });
  return { render, layout, linear: !!options && hardwareFilter(options) };
}

/** All texture writes use the typed view's own byte range, including subarrays. */
export async function webgpuRenderer(canvas: Surface, lost: (reason: string) => void): Promise<Backend> {
  const gpu = globalThis.navigator?.gpu;
  const adapter = await gpu?.requestAdapter();
  if (!adapter) throw new Error('WebGPU adapter unavailable');
  const optional: GPUFeatureName[] = ['texture-formats-tier1', 'float32-filterable'];
  const device = await adapter.requestDevice({
    requiredFeatures: optional.filter((k) => adapter.features.has(k)),
  });
  let disposed = false;
  try {
    const u16 = device.features.has('texture-formats-tier1') ? 'r16unorm' : 'r16uint';
    const filterFloat = device.features.has('float32-filterable');
    const target = gpu.getPreferredCanvasFormat();
    const [uintPipeline, floatPipeline, display] = await Promise.all([
      pipeline(device, 'rgba16float', { format: u16, filterFloat }),
      pipeline(device, 'rgba16float', { format: 'r32float', filterFloat }),
      pipeline(device, target),
    ]);
    const context = canvas.getContext('webgpu') as GPUCanvasContext | null;
    if (!context) throw new Error('WebGPU context unavailable');
    let configuredWidth = canvas.width;
    let configuredHeight = canvas.height;
    context.configure({ device, format: target, alphaMode: 'opaque' });
    const sampler = device.createSampler({ minFilter: 'linear', magFilter: 'linear' });
    const pool = new TexturePool(
      {
        create({ width, height, layers, format }) {
          if (Math.max(width, height) > device.limits.maxTextureDimension2D)
            throw new RangeError('Tile exceeds WebGPU limits');
          const texture = device.createTexture({
            size: [width, height, layers ?? 1],
            format,
            usage:
              GPUTextureUsage.TEXTURE_BINDING |
              (format === 'rgba16float' ? GPUTextureUsage.RENDER_ATTACHMENT : GPUTextureUsage.COPY_DST),
          });
          return { texture, view: texture.createView({ dimension: layers ? '2d-array' : '2d' }) };
        },
        write({ texture }, { width, height }, data, layer) {
          const bytes = new Uint8Array(data.buffer as ArrayBuffer, data.byteOffset, data.byteLength);
          const bytesPerRow = data.byteLength / height;
          // Pad row stride to 256-byte alignment for Metal/WebKit compatibility on arbitrary widths (e.g. 276px).
          const alignedRow = Math.ceil(bytesPerRow / 256) * 256;
          if (alignedRow === bytesPerRow) {
            device.queue.writeTexture(
              { texture, origin: [0, 0, layer] },
              bytes,
              { bytesPerRow, rowsPerImage: height },
              [width, height, 1],
            );
          } else {
            const padded = new Uint8Array(alignedRow * height);
            for (let y = 0; y < height; y++) {
              padded.set(bytes.subarray(y * bytesPerRow, (y + 1) * bytesPerRow), y * alignedRow);
            }
            device.queue.writeTexture(
              { texture, origin: [0, 0, layer] },
              padded,
              { bytesPerRow: alignedRow, rowsPerImage: height },
              [width, height, 1],
            );
          }
        },
        destroy({ texture }) {
          texture.destroy();
        },
      },
      { u16, f32: 'r32float' },
    );
    const buffers: GPUBuffer[] = [];
    const reset = () => {
      pool.clear();
      for (const buffer of buffers) buffer.destroy();
      buffers.length = 0;
    };
    void device.lost.then((info) => {
      if (!disposed) lost(info.message || 'WebGPU device lost');
    });
    device.addEventListener('uncapturederror', (event) => {
      if (!disposed) lost(event.error.message);
    });

    function draw(f: Frame) {
      if (f.width !== configuredWidth || f.height !== configuredHeight) {
        configuredWidth = f.width;
        configuredHeight = f.height;
        context!.configure({ device, format: target, alphaMode: 'opaque' });
      }
      const { hdr, atlases, palettes, labels, gates, colors } = pool.sync(f);
      const encoder = device.createCommandEncoder();
      const pass = (i: number, pipe: typeof display, output: GPUTextureView, views: GPUTextureView[]) => {
        // Each pass has its own uniform buffer. All writes precede command submission.
        const buffer = (buffers[i] ??= device.createBuffer({
          size: 4 * PARAM_FLOATS,
          usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        }));
        device.queue.writeBuffer(buffer, 0, parameters(f, i));
        const entries: GPUBindGroupEntry[] = [
          { binding: 0, resource: { buffer } },
          ...views.map((resource, j) => ({ binding: j + 1, resource })),
        ];
        if (pipe.linear) entries.push({ binding: 4, resource: sampler });
        const group = device.createBindGroup({ layout: pipe.layout, entries });
        const cmd = encoder.beginRenderPass({
          colorAttachments: [
            {
              view: output,
              loadOp: 'clear',
              clearValue: [0, 0, 0, 0],
              storeOp: 'store',
            },
          ],
        });
        cmd.setPipeline(pipe.render);
        cmd.setBindGroup(0, group);
        cmd.draw(3);
        cmd.end();
      };
      if (!f.batches.length) {
        encoder
          .beginRenderPass({
            colorAttachments: [
              { view: hdr[1]!.view, loadOp: 'clear', clearValue: [0, 0, 0, 0], storeOp: 'store' },
            ],
          })
          .end();
      }
      f.batches.forEach(({ kind }, i) =>
        pass(i, kind === 'u16' ? uintPipeline : floatPipeline, hdr[i % 2]!.view, [
          hdr[1 - (i % 2)]!.view,
          atlases[i]!.view,
          palettes.view,
        ]),
      );
      const n = f.batches.length;
      pass(n, display, context!.getCurrentTexture().createView(), [
        hdr[1 - (n % 2)]!.view,
        labels.view,
        gates.view,
        colors.view,
      ]);
      device.queue.submit([encoder.finish()]);
    }
    return {
      draw,
      clear: reset,
      dispose() {
        disposed = true;
        reset();
        context.unconfigure();
        device.destroy();
      },
    };
  } catch (error) {
    disposed = true;
    device.destroy();
    throw error;
  }
}
